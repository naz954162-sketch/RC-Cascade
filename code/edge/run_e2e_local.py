"""Run the complete edge--cloud pipeline on this machine over a real TLS connection (loopback) and check that its
outputs equal those of the experiment code. Writes exp_off/edge_e2e_x86.json and exp_off/edge_e2e_x86_segments.csv.
Run on an otherwise idle machine:  python3 code/edge/run_e2e_local.py
"""
import glob, json, os, socket, ssl, subprocess, sys, time, pathlib
import numpy as np, pandas as pd

CFG = sys.argv[1] if len(sys.argv) > 1 else 'shared'; SUF = '' if CFG == 'shared' else '_' + CFG
ROOT = pathlib.Path(__file__).resolve().parents[2]; os.chdir(ROOT)
W = pathlib.Path(os.environ['RC_WORKDIR']); C = W / '.cache'; DEP = C / 'deploy'; RUN = C / ('e2e_x86' + SUF); RUN.mkdir(exist_ok=True)
VOCAB = glob.glob(str(pathlib.Path(os.path.expanduser(os.environ.get('HF_HOME', '~/.cache/huggingface'))) / 'hub/models--asafaya--bert-mini-arabic/snapshots/*/vocab.txt'))[0]
cert, key = RUN / 'cert.pem', RUN / 'key.pem'
subprocess.run(['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '2', '-keyout', str(key), '-out', str(cert),
                '-subj', '/CN=localhost'], check=True, capture_output=True)
srv = subprocess.Popen([sys.executable, 'code/edge/server_https.py', '--cert', str(cert), '--key', str(key), '--host', '127.0.0.1',
                        '--port', '8443', '--threads', '2'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in srv.stdout:
    if 'ready' in line:
        break
try:
    # TLS handshake + TCP round trip to the service (median of 50 connects)
    ctx = ssl.create_default_context(cafile=str(cert)); ctx.check_hostname = False; rtt = []
    for _ in range(50):
        t0 = time.perf_counter(); s = socket.create_connection(('127.0.0.1', 8443)); s.close(); rtt.append((time.perf_counter() - t0) * 1000)
    out = subprocess.run([sys.executable, 'code/edge/edge_client.py', '--model', str(C / 'off/onnx/dev_bigru_s0_int8.onnx'), '--vocab', VOCAB,
                          '--artifact', str(DEP / ('artifact.json' if CFG == 'shared' else f'artifact_{CFG}.json')), '--docs', str(DEP / 'test_docs.jsonl'), '--server', 'https://127.0.0.1:8443',
                          '--cafile', str(cert), '--threads', '1', '--out', str(RUN)], capture_output=True, text=True)
    if out.returncode:
        print(out.stderr[-3000:]); raise SystemExit('client failed')
finally:
    srv.terminate()
S = json.load(open(RUN / 'summary.json')); seg = pd.read_csv(RUN / 'segments.csv')
ref = json.load(open(DEP / f'test_offline_reference{SUF}.json'))
outs = {str(json.loads(l)['doc']): json.loads(l)['segments'] for l in open(RUN / 'outputs.jsonl', encoding='utf-8')}
same = sum(outs[k] == v for k, v in ref['outputs'].items())
same_defer = int((np.array(ref['defer']) == seg.deferred.values.astype(bool)).sum())
loc, dfr = seg[seg.deferred == 0].e2e_ms, seg[seg.deferred == 1].e2e_ms
S.update(rtt_p50_ms=float(np.median(rtt)), local_p95_ms=float(np.percentile(loc, 95)), deferred_p95_ms=float(np.percentile(dfr, 95)),
         identical_docs=int(same), identical_defer_segments=same_defer, n_ref_docs=len(ref['outputs']), energy_mJ_per_segment=None,
         link='loopback TLS 1.3 on the same host (no propagation delay)', server_threads=2)
json.dump(S, open(f'exp_off/edge_e2e_x86{SUF}.json', 'w'), indent=1); seg.to_csv(f'exp_off/edge_e2e_x86{SUF}_segments.csv', index=False)
print(json.dumps({k: S[k] for k in ['n_docs', 'n_segments', 'deferred_share', 'offloaded_byte_share', 'e2e_p50_ms', 'e2e_mean_ms', 'local_p50_ms',
                                    'deferred_p50_ms', 'deferred_p95_ms', 'roundtrip_p50_ms', 'server_compute_p50_ms', 'doc_p50_ms', 'peak_rss_MB',
                                    'rtt_p50_ms', 'identical_docs', 'identical_defer_segments', 'n_ref_docs']}, indent=1))
