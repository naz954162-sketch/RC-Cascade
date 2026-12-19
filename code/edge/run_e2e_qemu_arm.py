"""Run the edge client as an AArch64 (ARM64) program under QEMU user-mode emulation against the HTTPS service,
to check that the ARM build of the pipeline (NEON INT8 kernels of ONNX Runtime, ARM tokenizers) produces the same
outputs and deferral decisions as the x86 evaluation. Emulated wall-clock times are not ARM latencies.
Usage: python3 code/edge/run_e2e_qemu_arm.py [shared|ld_tg]   (needs qemu-aarch64-static, an arm64 sysroot with
Python 3.12 at $ARM_ROOT and aarch64 wheels of numpy, onnxruntime, tokenizers at $ARM_SITE)."""
import glob, json, os, subprocess, sys, time, pathlib
import numpy as np, pandas as pd
CFG = sys.argv[1] if len(sys.argv) > 1 else 'shared'; SUF = '' if CFG == 'shared' else '_' + CFG
CPU = sys.argv[2] if len(sys.argv) > 2 else 'cortex-a76'   # emulated core; QEMU's default 'max' enables experimental extensions
PORT = str(8450 + sum(map(ord, CPU)) % 40)
ROOT = pathlib.Path(__file__).resolve().parents[2]; os.chdir(ROOT)
W = pathlib.Path(os.environ['RC_WORKDIR']); C = W / '.cache'; DEP = C / 'deploy'; RUN = C / ('e2e_qemu_arm_' + CPU + SUF); RUN.mkdir(exist_ok=True)
ARM_ROOT = os.environ.get('ARM_ROOT', '/tmp/armroot'); ARM_SITE = os.environ.get('ARM_SITE', '/tmp/armsite')
VOCAB = glob.glob(str(pathlib.Path(os.path.expanduser(os.environ.get('HF_HOME', '~/.cache/huggingface'))) / 'hub/models--asafaya--bert-mini-arabic/snapshots/*/vocab.txt'))[0]
cert, key = RUN / 'cert.pem', RUN / 'key.pem'
subprocess.run(['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '2', '-keyout', str(key), '-out', str(cert),
                '-subj', '/CN=localhost'], check=True, capture_output=True)
srv = subprocess.Popen([sys.executable, 'code/edge/server_https.py', '--cert', str(cert), '--key', str(key), '--host', '127.0.0.1',
                        '--port', PORT, '--threads', '1'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in srv.stdout:
    if 'ready' in line: break
env = dict(os.environ, QEMU_LD_PREFIX=ARM_ROOT, PYTHONPATH=ARM_SITE, PYTHONNOUSERSITE='1')
try:
    t0 = time.time()
    out = subprocess.run(['qemu-aarch64-static', '-cpu', CPU, f'{ARM_ROOT}/usr/bin/python3.12', '-c',
                          'import platform; assert platform.machine() == "aarch64"; import runpy, sys; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")',
                          'code/edge/edge_client.py', '--model', str(C / 'off/onnx/dev_bigru_s0_int8.onnx'), '--vocab', VOCAB,
                          '--artifact', str(DEP / ('artifact.json' if CFG == 'shared' else f'artifact_{CFG}.json')),
                          '--docs', str(DEP / 'test_docs.jsonl'), '--server', f'https://127.0.0.1:{PORT}', '--cafile', str(cert),
                          '--threads', '1', '--out', str(RUN)], capture_output=True, text=True, env=env)
    if out.returncode: print(out.stderr[-3000:]); raise SystemExit('ARM client failed')
finally:
    srv.terminate()
S = json.load(open(RUN / 'summary.json')); seg = pd.read_csv(RUN / 'segments.csv')
ref = json.load(open(DEP / f'test_offline_reference{SUF}.json'))
outs = {str(json.loads(l)['doc']): json.loads(l)['segments'] for l in open(RUN / 'outputs.jsonl', encoding='utf-8')}
x86 = pd.read_csv(f'exp_off/edge_e2e_x86{SUF}_segments.csv')
R = dict(machine=S['machine'], emulated_cpu=CPU, config=CFG, emulated=True, n_docs=S['n_docs'], n_segments=S['n_segments'],
         identical_docs=int(sum(outs[k] == v for k, v in ref['outputs'].items())),
         identical_defer_segments=int((np.array(ref['defer']) == seg.deferred.values.astype(bool)).sum()),
         max_abs_u_diff_vs_x86=float(np.abs(seg.u.values - x86.u.values).max()),
         deferred_share=S['deferred_share'], offloaded_byte_share=S['offloaded_byte_share'], peak_rss_MB=S['peak_rss_MB'],
         emulated_wall_s=S['wall_s'], bytes_sent=S['bytes_sent'], bytes_received=S['bytes_received'], platform=S['platform'])
json.dump(R, open(f'exp_off/edge_qemu_arm64_{CPU}{SUF}.json', 'w'), indent=1); print(json.dumps(R, indent=1))
