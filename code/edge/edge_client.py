"""RC-Cascade edge client: the complete on-device pipeline over a real HTTPS link.

Per document: segment at sentence punctuation (or take given segments), run the INT8 tagger (ONNX Runtime, one
thread, WordPiece tokenizer from the `tokenizers` package), defer a segment when u(x) = 1 - min_j c_j > tau,
send deferred segments to the correction service over one keep-alive TLS connection, and apply every proposed tag
whose confidence reaches lambda. Needs: numpy, onnxruntime, tokenizers (no PyTorch, no transformers).

    python3 edge_client.py --model dev_bigru_s0_int8.onnx --vocab vocab.txt --artifact artifact.json \
        --docs docs.jsonl --server https://SERVER:8443 --cafile cert.pem --out run_dir

docs.jsonl: one JSON object per line, {"doc": id, "segments": [[w1, w2, ...], ...]} or {"doc": id, "text": "..."}.
Writes run_dir/segments.csv (per-segment timings and bytes), run_dir/outputs.jsonl and run_dir/summary.json.
Energy: run under an external power meter and record the summary's wall-clock window (see README).
"""
import argparse, csv, http.client, json, os, platform, ssl, sys, time, urllib.parse
import numpy as np
TOPK = 64
SENT_END = {'.', '؟', '!', '?'}
PUNCT_ATTACHED = '.،؟!?:;؛'


def status(key):
    for l in open('/proc/self/status'):
        if l.startswith(key):
            return int(l.split()[1]) / 1024
    return float('nan')


def segment(words, max_len=60):
    out, cur = [], []
    for w in words:
        cur.append(w)
        if w in SENT_END or (w == '،' and len(cur) >= max_len):
            out.append(cur); cur = []
    if cur:
        out.append(cur)
    return out


def apply_tag(word, tag):
    if tag == 'K': return word
    if tag == 'D': return ''
    if tag.startswith('R|'): return tag[2:]
    _, pd, pi, sd, si = tag.split('|', 4); pd, sd = int(pd), int(sd)
    return word if pd + sd > len(word) else pi + word[pd:len(word) - sd] + si


PUNCT = set('،.؟!?:;؛"\'()-…«»')
GROUPS = ['punct', 'delete', 'morph', 'replace']


def tag_group(tag):
    """Coarse edit type of a tag (same rule as the evaluation code)."""
    if tag == 'D':
        return 'delete'
    body = tag[2:] if tag.startswith('R|') else '|'.join(tag.split('|')[2::2]) if tag.startswith('E|') else tag
    if body and all(ch in PUNCT or ch == ' ' or ch == '|' for ch in body):
        return 'punct'
    return 'replace' if tag.startswith('R|') else 'morph'


class Ranker:
    """Gradient-boosted regression trees exported to JSON: predicted gain of server correction."""
    def __init__(self, spec):
        self.init, self.lr, self.trees = spec['init'], spec['learning_rate'], spec['trees']

    def __call__(self, x):
        out = self.init
        for t in self.trees:
            k = 0
            while t['left'][k] != -1:
                k = t['left'][k] if x[t['feature'][k]] <= t['threshold'][k] else t['right'][k]
            out += self.lr * t['value'][k]
        return out


def seg_features(words, tags, conf, n_pred):
    pm = np.asarray(conf[:n_pred], float); tg = tags[:n_pred]; prop = np.array([t != 'K' for t in tg], bool)
    grp = np.array([tag_group(t) if p else 'keep' for t, p in zip(tg, prop)], dtype=object)
    f = np.zeros(10)
    f[0] = pm.min() if n_pred else 1.0; f[1] = pm.sum() / max(1, n_pred); f[2] = prop.sum()
    f[3] = (prop & (pm < 0.9)).sum(); f[4] = (prop & (pm < 0.6)).sum(); f[5] = len(words)
    f[6] = len(' '.join(words).encode()); f[7] = (1 - pm).sum()
    f[8] = max([0.0] + [1 - c for c, g in zip(pm, grp) if g == 'punct']); f[9] = max([0.0] + [1 - c for c, g in zip(pm, grp) if g == 'morph'])
    return f


class Device:
    def __init__(self, model, vocab, tags, threads=1, max_len=128):
        import onnxruntime as ort
        from tokenizers import BertWordPieceTokenizer
        so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(model, so, providers=['CPUExecutionProvider'])
        self.tok = BertWordPieceTokenizer(vocab, lowercase=True, strip_accents=None, clean_text=True, handle_chinese_chars=True)
        v = self.tok.get_vocab(); self.cls, self.sep, self.unk = v['[CLS]'], v['[SEP]'], v['[UNK]']
        self.tags = tags; self.max_len = max_len

    def __call__(self, words):
        ids, first = [self.cls], []
        for w in words:
            p = self.tok.encode(w, add_special_tokens=False).ids or [self.unk]
            if len(ids) + len(p) >= self.max_len - 1: break
            first.append(len(ids)); ids.extend(p)
        ids.append(self.sep)
        feed = {'input_ids': np.array([ids], np.int64), 'attention_mask': np.ones((1, len(ids)), np.int64),
                'word_index': np.array([first or [0]], np.int64)}
        z = self.sess.run(None, feed)[0][0][:len(first)].astype(np.float64)
        # edit confidence: softmax over the TOPK highest logits (stored as float16), as in calibration
        top = z.argmax(-1); zk = np.sort(z, -1)[:, ::-1][:, :TOPK].astype(np.float16).astype(np.float64)
        zk = zk - zk[:, :1]; conf = 1.0 / np.exp(zk).sum(-1)
        n = len(words); tags = ['K'] * n; c = np.ones(n)
        tags[:len(first)] = [self.tags[i] for i in top]; c[:len(first)] = conf
        self.n_pred = len(first)
        return tags, c


def main():
    ap = argparse.ArgumentParser()
    for k in ['model', 'vocab', 'artifact', 'docs', 'server', 'out']: ap.add_argument('--' + k, required=k != 'server')
    ap.add_argument('--cafile', default=None); ap.add_argument('--threads', type=int, default=1); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    t_start = time.perf_counter(); cpu0 = time.process_time()
    art = json.load(open(a.artifact)); tau, lam = art['tau'], art['lambda']
    typed = art.get('gate') == 'edit-type-aware'; ranker = Ranker(art['ranker']) if 'ranker' in art else None
    lam_g = {g: min(1.01, max(0.0, art['t'] + art['offsets'][g])) for g in GROUPS} if typed else None
    def passes(t, c):
        return c >= (lam_g[tag_group(t)] if typed else lam)
    dev = Device(a.model, a.vocab, art['tag_inventory'] if 'tag_inventory' in art else json.load(open(art['tag_inventory_file'])), a.threads)
    cold = time.perf_counter() - t_start; rss_load = status('VmRSS')
    conn = None
    if a.server:
        u = urllib.parse.urlparse(a.server); ctx = ssl.create_default_context(cafile=a.cafile)
        if a.cafile: ctx.check_hostname = False
        def connect():
            c = http.client.HTTPSConnection(u.hostname, u.port or 443, context=ctx, timeout=60); c.connect(); return c
        conn = connect()
    docs = [json.loads(l) for l in open(a.docs, encoding='utf-8') if l.strip()]
    if a.limit: docs = docs[:a.limit]
    rows, outs = [], []; retries = 0; t_run = time.perf_counter()
    for d in docs:
        segs = d.get('segments') or segment(d['text'].split()); out_doc = []; td0 = time.perf_counter()
        for k, words in enumerate(segs):
            t0 = time.perf_counter(); tags, conf = dev(words); t_dev = (time.perf_counter() - t0) * 1000
            if ranker is not None:
                fx = seg_features(words, tags, conf, dev.n_pred); z = ranker(fx) / max(1.0, fx[6]) * 100.0
                u_x = float(1 / (1 + np.exp(-z)))
            else:
                u_x = 1 - float(conf[:dev.n_pred].min()) if dev.n_pred else 0.0
            deferred = bool(conn) and u_x > tau
            req_b = resp_b = 0; t_net = t_srv = 0.0
            if deferred:
                body = json.dumps(dict(doc=str(d['doc']), seg=k, words=words), ensure_ascii=False).encode('utf-8')
                for attempt in range(6):
                    try:
                        t1 = time.perf_counter()
                        conn.request('POST', '/correct', body=body, headers={'Content-Type': 'application/json'})
                        r = conn.getresponse(); data = r.read(); t_net = (time.perf_counter() - t1) * 1000
                        if r.status != 200: raise RuntimeError('HTTP %d' % r.status)
                        rep = json.loads(data); break
                    except Exception as e:
                        if attempt == 5: raise
                        print('request failed (%s), retrying' % type(e).__name__, file=sys.stderr); retries += 1
                        time.sleep(2 * (attempt + 1))
                        try: conn.close()
                        except Exception: pass
                        conn = connect()
                t_srv = float(r.getheader('X-Compute-Ms', 0)); tags, conf = rep['tags'], np.asarray(rep['conf'])
                req_b, resp_b = len(body), len(data)
            o = [apply_tag(w, t) if (t != 'K' and passes(t, c)) else w for w, t, c in zip(words, tags, conf)]
            o = ' '.join(x for x in o if x).split(); out_doc.append(o)
            rows.append(dict(doc=d['doc'], seg=k, n_words=len(words), bytes=len(' '.join(words).encode('utf-8')), u=round(u_x, 4), deferred=int(deferred),
                             device_ms=round(t_dev, 3), roundtrip_ms=round(t_net, 3), server_compute_ms=round(t_srv, 3),
                             e2e_ms=round((time.perf_counter() - t0) * 1000, 3), req_bytes=req_b, resp_bytes=resp_b))
        outs.append(dict(doc=d['doc'], segments=out_doc, doc_ms=round((time.perf_counter() - td0) * 1000, 3)))
    wall = time.perf_counter() - t_run; cpu = time.process_time() - cpu0
    with open(os.path.join(a.out, 'segments.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.out, 'outputs.jsonl'), 'w', encoding='utf-8') as f:
        for o in outs: f.write(json.dumps(o, ensure_ascii=False) + '\n')
    e2e = np.array([r['e2e_ms'] for r in rows]); dfr = np.array([r['deferred'] for r in rows], bool); by = np.array([r['bytes'] for r in rows])
    docms = np.array([o['doc_ms'] for o in outs])
    S = dict(machine=platform.machine(), platform=platform.platform(), python=platform.python_version(), threads=a.threads,
             server=a.server, tau=tau, lam=lam, n_docs=len(docs), n_segments=len(rows), cold_start_s=round(cold, 3),
             rss_after_load_MB=round(rss_load, 1), peak_rss_MB=round(status('VmHWM'), 1), wall_s=round(wall, 3), cpu_s=round(cpu, 3),
             deferred_share=round(float(dfr.mean()), 4), offloaded_byte_share=round(float(by[dfr].sum() / by.sum()), 4),
             bytes_sent=int(sum(r['req_bytes'] for r in rows)), bytes_received=int(sum(r['resp_bytes'] for r in rows)),
             e2e_p50_ms=round(float(np.median(e2e)), 3), e2e_p95_ms=round(float(np.percentile(e2e, 95)), 3), e2e_mean_ms=round(float(e2e.mean()), 3),
             local_p50_ms=round(float(np.median(e2e[~dfr])), 3) if (~dfr).any() else None,
             deferred_p50_ms=round(float(np.median(e2e[dfr])), 3) if dfr.any() else None,
             roundtrip_p50_ms=round(float(np.median([r['roundtrip_ms'] for r in rows if r['deferred']])), 3) if dfr.any() else None,
             server_compute_p50_ms=round(float(np.median([r['server_compute_ms'] for r in rows if r['deferred']])), 3) if dfr.any() else None,
             doc_p50_ms=round(float(np.median(docms)), 3), doc_p95_ms=round(float(np.percentile(docms, 95)), 3),
             request_retries=retries, t_start_unix=time.time() - wall, t_end_unix=time.time())
    json.dump(S, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1); print(json.dumps(S, indent=1))


if __name__ == '__main__':
    main()
