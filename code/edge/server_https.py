"""Correction service of RC-Cascade: the SWEET server tier behind an HTTPS endpoint (Python standard library only
besides PyTorch/transformers for SWEET itself).

POST /correct  body: {"doc": str, "seg": int, "words": [str, ...]}
       reply:  {"seg": int, "tags": [str, ...], "conf": [float, ...]}  -- one tag and one confidence per source word
The reply carries tags and confidences, not corrected text, so the client applies its own gate threshold.
Header X-Compute-Ms reports server compute time.

    python3 server_https.py --cert cert.pem --key key.pem --port 8443 --threads 2
"""
import argparse, json, os, ssl, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
SW = None


class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0)); req = json.loads(self.rfile.read(n))
        t0 = time.perf_counter(); words = req['words']
        (out, conf), = SW.correct([words], bs=1)
        tags = word_tags(words, out)
        body = json.dumps(dict(seg=req.get('seg'), tags=tags, conf=[round(float(c), 4) for c in conf]), ensure_ascii=False).encode('utf-8')
        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(body)))
        self.send_header('X-Compute-Ms', f'{(time.perf_counter() - t0) * 1000:.2f}'); self.end_headers(); self.wfile.write(body)

    def do_GET(self):                                     # health check, used to time the round trip
        body = b'ok'; self.send_response(200); self.send_header('Content-Length', '2'); self.end_headers(); self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--cert', required=True); ap.add_argument('--key', required=True)
    ap.add_argument('--host', default='0.0.0.0'); ap.add_argument('--port', type=int, default=8443); ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    src = open(os.path.join(os.path.dirname(HERE), 'sweet_server.py')).read().split("\ndef run(")[0]
    exec(src)                                    # defines Sweet, word_tags (no data access)
    SW = Sweet(threads=a.threads)
    for _ in range(3):
        SW.correct([['تجربة', 'التشغيل', '.']], bs=1)  # warm-up
    srv = ThreadingHTTPServer((a.host, a.port), H)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx.load_cert_chain(a.cert, a.key)
    srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    print(f'ready on https://{a.host}:{a.port}', flush=True); srv.serve_forever()
