"""Train device taggers on official QALB-2014 train, export to ONNX/INT8, and store FP32 and INT8 top-k predictions
on every evaluation split. One model per call so that a stop loses at most one model.

Usage (fresh kernel): NAMES = ['dev_bigru_s0', ...]; exec(open('code/run_train_off.py').read())
Writes $RC_WORKDIR/.cache/off/{models,onnx,preds}/ and logs/off_train_log.csv
"""
import sys, os, time, pickle, pathlib, collections, csv
sys.path.insert(0, os.path.abspath('code'))
import torch, numpy as np
import tagger as tg
from transformers import AutoTokenizer
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
import gec_core as g

torch.set_num_threads(int(os.environ.get('TRAIN_THREADS', '2')))
W = pathlib.Path(os.environ['RC_WORKDIR']); C = W / '.cache' / 'off'
for d in ['models', 'onnx', 'preds']:
    (C / d).mkdir(parents=True, exist_ok=True)
os.makedirs('logs', exist_ok=True)
P = pickle.load(open(C / 'prep.pkl', 'rb')); S, T = P['S'], P['T']
EV = ['val', 'test', 'test15', 'l2test']
inv_sweet = P['inv']; tid_sweet = {t: i for i, t in enumerate(inv_sweet)}


def gector_tags(ss, tt):
    sp = g.align_words(ss, tt); out = []
    for i, w in enumerate(ss):
        span = (sp[0] + sp[1]) if i == 0 else sp[i + 1]
        if span == [w]: out.append('K')
        elif not span: out.append('D')
        elif len(span) == 1: out.append('R_' + span[0])
        elif span[0] == w and len(span) == 2: out.append('A_' + span[1])
        elif len(span) == 2: out.append('RA_' + span[0] + '_' + span[1])
        else: out.append('R_' + ' '.join(span))
    return out


ALL = {}
for s in range(5):
    ALL[f'dev_bigru_s{s}'] = dict(name=f'dev_bigru_s{s}', enc='asafaya/bert-mini-arabic', head='bigru', scheme='sweet', seed=s, lr=1e-4)
for s in range(3):
    ALL[f'dev_linear_s{s}'] = dict(name=f'dev_linear_s{s}', enc='asafaya/bert-mini-arabic', head='linear', scheme='sweet', seed=s, lr=1e-4)
ALL['gector_mini_s0'] = dict(name='gector_mini_s0', enc='asafaya/bert-mini-arabic', head='linear', scheme='gector', seed=0, lr=1e-4)
EPOCHS = 2; logf = 'logs/off_train_log.csv'


def session(path, threads=2):
    so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=['CPUExecutionProvider'])


def ort_predict(sess, ex, bs=64, k=tg.TOPK):
    out = [None] * len(ex)
    for bi in tg.batches(ex, bs, False):
        ids, am, wi, _ = tg.collate([ex[i] for i in bi])
        lg = torch.from_numpy(sess.run(None, {'input_ids': ids.numpy(), 'attention_mask': am.numpy(), 'word_index': wi.numpy()})[0].astype(np.float32))
        lse = torch.logsumexp(lg, -1); v, ix = lg.topk(min(k, lg.size(-1)), -1)
        for r, i in enumerate(bi):
            n = len(ex[i]['first'])
            out[i] = (ix[r, :n].numpy().astype(np.int32), v[r, :n].numpy().astype(np.float16), lse[r, :n].numpy())
    return out


done = {r['name'] for r in csv.DictReader(open(logf))} if os.path.exists(logf) else set()
for name in NAMES:
    if name in done:
        print('skip', name); continue
    cfg = ALL[name]; tok = AutoTokenizer.from_pretrained(cfg['enc'])
    if cfg['scheme'] == 'sweet':
        inv, TT = inv_sweet, T
    else:
        GT = {k: [gector_tags(ss, tt) for _, ss, tt in v] for k, v in S.items()}
        gc = collections.Counter(t for seq in GT['train'] for t in seq)
        inv = ['K'] + [t for t, _ in gc.most_common(5000) if t != 'K']; TT = GT
    tid = {t: i for i, t in enumerate(inv)}
    ex_tr = tg.encode(tok, [s for _, s, _ in S['train']], [[tid.get(t, 0) for t in x] for x in TT['train']])
    tg.set_seed(cfg['seed']); m = tg.Tagger(cfg['enc'], len(inv), cfg['head'])
    t_train = tg.train(m, ex_tr, EPOCHS, bs=32, lr_enc=cfg['lr'], seed=cfg['seed'], log=lambda msg: print(name, msg, flush=True))
    m.eval(); torch.save(m.state_dict(), C / 'models' / f'{name}.pt')
    exs = {sp: tg.encode(tok, [s for _, s, _ in S[sp]]) for sp in EV}
    pickle.dump(dict(cfg=cfg, inv=inv, preds={sp: tg.predict_topk(m, exs[sp]) for sp in EV}), open(C / 'preds' / f'{name}.pkl', 'wb'))
    # ONNX export + dynamic INT8 quantization; INT8 predictions are what the device ships
    ids, am, wi, _ = tg.collate([exs['val'][0]]); f32 = C / 'onnx' / f'{name}.onnx'; i8 = C / 'onnx' / f'{name}_int8.onnx'
    torch.onnx.export(m, (ids, am, wi), str(f32), input_names=['input_ids', 'attention_mask', 'word_index'], output_names=['logits'],
                      dynamic_axes={'input_ids': {0: 'b', 1: 't'}, 'attention_mask': {0: 'b', 1: 't'}, 'word_index': {0: 'b', 1: 'w'}, 'logits': {0: 'b', 1: 'w'}},
                      opset_version=17, dynamo=False)
    quantize_dynamic(str(f32), str(i8), weight_type=QuantType.QInt8)
    sess = session(i8)
    pickle.dump(dict(cfg=cfg, inv=inv, preds={sp: ort_predict(sess, exs[sp]) for sp in EV}), open(C / 'preds' / f'{name}_int8.pkl', 'wb'))
    new = not os.path.exists(logf)
    with open(logf, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['name', 'enc', 'head', 'scheme', 'seed', 'lr', 'epochs', 'params_M', 'train_sec', 'int8_MB'])
        if new: w.writeheader()
        w.writerow(dict(name=name, enc=cfg['enc'], head=cfg['head'], scheme=cfg['scheme'], seed=cfg['seed'], lr=cfg['lr'], epochs=EPOCHS,
                        params_M=round(sum(p.numel() for p in m.parameters()) / 1e6, 2), train_sec=round(t_train, 1), int8_MB=round(os.path.getsize(i8) / 1e6, 2)))
    print('DONE', name, round(t_train), flush=True)
