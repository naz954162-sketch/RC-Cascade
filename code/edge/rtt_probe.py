"""Round-trip time to the correction service over its persistent TLS connection (GET /health), printed in ping's
'time=X ms' format so that summarize_run.py can read it. Usage: rtt_probe.py https://HOST[:PORT] [n] [cafile]"""
import http.client, ssl, sys, time, urllib.parse
u = urllib.parse.urlparse(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
ctx = ssl.create_default_context(cafile=sys.argv[3] if len(sys.argv) > 3 else None)
if len(sys.argv) > 3: ctx.check_hostname = False
c = http.client.HTTPSConnection(u.hostname, u.port or 443, context=ctx, timeout=30); c.connect()
for i in range(n + 3):
    t0 = time.perf_counter(); c.request('GET', '/health'); c.getresponse().read(); dt = (time.perf_counter() - t0) * 1000
    if i >= 3: print(f'seq={i - 3} time={dt:.3f} ms')
