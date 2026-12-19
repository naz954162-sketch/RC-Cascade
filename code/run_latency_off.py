"""Latency and size of the official-split models on an otherwise idle machine (run after all other jobs).

Device: dev_bigru_s0 and dev_linear_s0 (eager PyTorch FP32, ORT FP32, ORT INT8; one thread).
Server: the published SWEET pipeline (three passes, eager PyTorch FP32; two threads).
Writes exp_off/latency.csv (per segment, batch size 1), exp_off/model_size.csv and exp_off/env.json.
"""
import sys, os, time, json, pickle, pathlib, platform
sys.path.insert(0, os.path.abspath('code'))
import numpy as np, torch, pandas as pd, transformers, onnxruntime as ort
import tagger as tg
from transformers import AutoTokenizer
exec(open('code/sweet_server.py').read())

W = pathlib.Path(os.environ['RC_WORKDIR']); C = W / '.cache' / 'off'
E = pickle.load(open(C / 'prep_eval.pkl', 'rb')); S = E['S']
rng = np.random.default_rng(0); idx = np.sort(rng.choice(len(S['test']), size=300, replace=False))
segs = [S['test'][i][1] for i in idx]; rows, size = [], []


def session(path, th):
    so = ort.SessionOptions(); so.intra_op_num_threads = th; so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=['CPUExecutionProvider'])


for name, key in [('dev_bigru_s0', 'device'), ('dev_linear_s0', 'device_linear')]:
    d = pickle.load(open(C / 'preds' / f'{name}.pkl', 'rb')); cfg, inv = d['cfg'], d['inv']
    m = tg.Tagger(cfg['enc'], len(inv), cfg['head']); m.load_state_dict(torch.load(C / 'models' / f'{name}.pt')); m.eval()
    tok = AutoTokenizer.from_pretrained(cfg['enc']); ex = tg.encode(tok, segs); torch.set_num_threads(1)
    f32, i8 = C / 'onnx' / f'{name}.onnx', C / 'onnx' / f'{name}_int8.onnx'
    size.append(dict(name=name, fp32_MB=round(os.path.getsize(f32) / 2**20, 2), int8_MB=round(os.path.getsize(i8) / 2**20, 2),
                     params_M=round(sum(p.numel() for p in m.parameters()) / 1e6, 2)))
    fns = [('torch_fp32', lambda a, b, c: m(a, b, c))]
    for tag, path in [('ort_fp32', f32), ('ort_int8', i8)]:
        s_ = session(path, 1)
        fns.append((tag, (lambda s: (lambda a, b, c: s.run(None, {'input_ids': a.numpy(), 'attention_mask': b.numpy(), 'word_index': c.numpy()})))(s_)))
    with torch.no_grad():
        for tag, fn in fns:
            for e in ex[:10]:
                fn(*tg.collate([e])[:3])
            for k, e in enumerate(ex):
                a, b, c, _ = tg.collate([e]); t0 = time.perf_counter(); fn(a, b, c)
                rows.append(dict(name=key, runtime=tag, threads=1, seg=int(idx[k]), n_words=len(segs[k]), ms=round((time.perf_counter() - t0) * 1000, 3)))
    print('latency done', name, flush=True)

sw = Sweet(threads=2)
for s in segs[:10]:
    sw.correct([s], bs=1)
for k, s in enumerate(segs):
    t0 = time.perf_counter(); sw.correct([s], bs=1)
    rows.append(dict(name='server', runtime='torch_fp32', threads=2, seg=int(idx[k]), n_words=len(s), ms=round((time.perf_counter() - t0) * 1000, 3)))
npar = sum(p.numel() for _, mm in sw.m.values() for p in mm.parameters())
size.append(dict(name='sweet_server', fp32_MB=round(npar * 4 / 2**20, 2), int8_MB=None, params_M=round(npar / 1e6, 2)))
os.makedirs('exp_off', exist_ok=True)
pd.DataFrame(rows).to_csv('exp_off/latency.csv', index=False); pd.DataFrame(size).to_csv('exp_off/model_size.csv', index=False)
json.dump(dict(pyver=platform.python_version(), torchver=torch.__version__.split('+')[0], hfver=transformers.__version__, ortver=ort.__version__,
               platform=platform.platform(), cpu=os.popen("lscpu | grep 'Model name'").read().strip()), open('exp_off/env.json', 'w'), indent=1)
print(pd.DataFrame(rows).groupby(['name', 'runtime']).ms.describe(percentiles=[0.5, 0.95]).round(2))
