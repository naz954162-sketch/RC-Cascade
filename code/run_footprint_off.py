"""System footprint of the deployed tiers (run on an otherwise idle machine).

Device tier: measured with the stand-alone runtime `code/bench_device_arm.py` (onnxruntime + the `tokenizers`
WordPiece model only, no PyTorch or transformers; encodings verified identical to training on all 7,210 test segments), exactly as it would run on a phone or board. Server tier: SWEET in eager PyTorch (two threads).
Each configuration runs in a fresh process twice; the second run (warm file cache) is reported.
A third process that imports the runtime and tokenizer but loads no model gives the runtime's own memory.
Also computes the offload request payload from the official test segments.
Writes exp_off/footprint.csv and exp_off/payload.csv. Segment text is written only to $TMPDIR (QALB is not redistributed).
"""
import os, sys, json, pickle, pathlib, subprocess, tempfile
import pandas as pd

W = pathlib.Path(os.environ['RC_WORKDIR']); C = W / '.cache' / 'off'
E = pickle.load(open(C / 'prep_eval.pkl', 'rb')); S = E['S']
import numpy as np
rng = np.random.default_rng(0); idx = np.sort(rng.choice(len(S['test']), size=300, replace=False))
tmp = pathlib.Path(tempfile.mkdtemp()); segf = tmp / 'segments.txt'
segf.write_text('\n'.join(' '.join(S['test'][i][1]) for i in idx) + '\n', encoding='utf-8')
env = dict(os.environ)
import glob
VOCAB = glob.glob(os.path.expanduser(os.environ.get('HF_HOME', '~/.cache/huggingface')) + '/hub/models--asafaya--bert-mini-arabic/snapshots/*/vocab.txt')[0]


def last_json(out):
    t = out.stdout; i = t.rfind('{\n')
    if i < 0:
        print(out.stderr[-2000:]); raise SystemExit('child failed')
    return json.loads(t[i:])


rows = []
for name, label in [('dev_bigru_s0_int8', 'Device INT8 (BiGRU head)'), ('dev_bigru_s0', 'Device FP32 (BiGRU head)'), ('dev_linear_s0_int8', 'Device INT8 (linear head)')]:
    for rep in range(2):
        out = subprocess.run([sys.executable, 'code/bench_device_arm.py', '--model', str(C / 'onnx' / f'{name}.onnx'), '--segments', str(segf),
                              '--threads', '1', '--vocab', VOCAB, '--out', str(tmp / f'{name}.csv')], capture_output=True, text=True, env=env)
    r = last_json(out); r.update(tier='device', model=name, label=label); rows.append(r); print(r, flush=True)

RUNTIME_ONLY = r'''
import time, json, resource
t0 = time.perf_counter()
import onnxruntime, numpy, sys
from tokenizers import BertWordPieceTokenizer
tok = BertWordPieceTokenizer(sys.argv[1], lowercase=True, strip_accents=None)
rss = [int(l.split()[1]) / 1024 for l in open('/proc/self/status') if l.startswith('VmRSS')][0]
print(json.dumps(dict(cold_start_s=round(time.perf_counter() - t0, 2), rss_after_load_MB=round(rss, 1), peak_rss_MB=round([int(l.split()[1]) / 1024 for l in open('/proc/self/status') if l.startswith('VmHWM')][0], 1)), indent=1))
'''
for rep in range(2):
    out = subprocess.run([sys.executable, '-c', RUNTIME_ONLY, VOCAB], capture_output=True, text=True, env=env)
r = last_json(out); r.update(tier='runtime', model='onnxruntime+tokenizer', label='Runtime only (no model)'); rows.append(r); print(r, flush=True)

SERVER = r'''
import time, json, resource, sys, numpy as np
t0 = time.perf_counter()
exec(open('code/sweet_server.py').read())
sw = Sweet(threads=2)
rss = [int(l.split()[1]) / 1024 for l in open('/proc/self/status') if l.startswith('VmRSS')][0]
cold = time.perf_counter() - t0
segs = [l.split() for l in open(sys.argv[1], encoding='utf-8') if l.strip()]
for s in segs[:10]:
    sw.correct([s], bs=1)
lat = []
for s in segs:
    t = time.perf_counter(); sw.correct([s], bs=1); lat.append((time.perf_counter() - t) * 1000)
print(json.dumps(dict(cold_start_s=round(cold, 2), rss_after_load_MB=round(rss, 1), peak_rss_MB=round([int(l.split()[1]) / 1024 for l in open('/proc/self/status') if l.startswith('VmHWM')][0], 1),
                      p50_ms=round(float(np.median(lat)), 2), p95_ms=round(float(np.percentile(lat, 95)), 2), threads=2), indent=1))
'''
for rep in range(2):
    out = subprocess.run([sys.executable, '-c', SERVER, str(segf)], capture_output=True, text=True, env=env)
r = last_json(out); r.update(tier='server', model='sweet', label='SWEET server (PyTorch FP32)'); rows.append(r); print(r, flush=True)
os.makedirs('exp_off', exist_ok=True); pd.DataFrame(rows).to_csv('exp_off/footprint.csv', index=False)

# offload payload: one request per deferred segment {"doc": id, "seg": k, "text": source}; response: one tag id and confidence per word
pl = []
for sp in ['test', 'test15', 'l2test']:
    for k, item in enumerate(S[sp]):
        text = ' '.join(item[1])
        req = json.dumps(dict(doc=str(item[0]), seg=k, text=text), ensure_ascii=False).encode('utf-8')
        resp = json.dumps(dict(seg=k, tags=[1234] * len(item[1]), conf=[0.9876] * len(item[1]))).encode('utf-8')
        pl.append(dict(split=sp, words=len(item[1]), text_bytes=len(text.encode('utf-8')), request_bytes=len(req), response_bytes=len(resp)))
pl = pd.DataFrame(pl); pl.to_csv('exp_off/payload.csv', index=False)
print(pl.groupby('split')[['words', 'text_bytes', 'request_bytes', 'response_bytes']].median())
