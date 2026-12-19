"""Re-run the deployed INT8 device taggers one segment at a time (batch size 1), exactly as the edge client does,
so that the confidences used for calibration and evaluation are a fixed function of each segment. Batched inference
pads the word sequence, and the backward GRU reads the padding first, so a segment's confidences then depend on the
other segments in its batch. Replaces .cache/off/preds/dev_bigru_s*{,_int8}.pkl in place (the batched file is kept as *.batched)."""
import os, sys, pickle, pathlib, time
sys.path.insert(0, os.path.abspath('code'))
import numpy as np, onnxruntime as ort
from transformers import AutoTokenizer
import tagger as tg

W = pathlib.Path(os.environ['RC_WORKDIR']); C = W / '.cache' / 'off'
E = pickle.load(open(C / 'prep_eval.pkl', 'rb')); S = E['S']
OUT = C / 'preds'
tok = AutoTokenizer.from_pretrained('asafaya/bert-mini-arabic')
args = sys.argv[1:]; fp32 = '--fp32' in args; seeds = [int(x) for x in args if x != '--fp32'] or [0, 1, 2, 3, 4]
for s in seeds:
    name = f'dev_bigru_s{s}' + ('' if fp32 else '_int8')
    src = OUT / f'{name}.pkl.batched'
    if not src.exists(): (OUT / f'{name}.pkl').rename(src)
    old = pickle.load(open(src, 'rb'))
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(C / 'onnx' / f'{name}.onnx'), so, providers=['CPUExecutionProvider'])
    preds = {}; t0 = time.time()
    for sp in old['preds']:
        ex = tg.encode(tok, [w for _, w, _ in S[sp]]); out = []
        assert len(ex) == len(old['preds'][sp])
        for e in ex:
            first = e['first'] or [0]
            lg = sess.run(None, {'input_ids': np.array([e['ids']], np.int64), 'attention_mask': np.ones((1, len(e['ids'])), np.int64),
                                 'word_index': np.array([first], np.int64)})[0][0].astype(np.float32)
            n = len(e['first']); lg = lg[:n]
            m = lg.max(-1, keepdims=True); lse = (m + np.log(np.exp(lg - m).sum(-1, keepdims=True)))[:, 0]
            ix = np.argsort(-lg, -1)[:, :tg.TOPK]; v = np.take_along_axis(lg, ix, -1)
            out.append((ix.astype(np.int32), v.astype(np.float16), lse))
        preds[sp] = out
    pickle.dump(dict(cfg=old['cfg'], inv=old['inv'], preds=preds), open(OUT / f'{name}.pkl', 'wb'))
    print(name, round(time.time() - t0), flush=True)
