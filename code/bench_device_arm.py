"""Stand-alone device benchmark for ARM boards and phones (Raspberry Pi 4/5, Jetson, Android via Termux).

Needs only: python3, numpy, onnxruntime and the `tokenizers` package (with --vocab vocab.txt of asafaya/bert-mini-arabic);
without --vocab it falls back to transformers.AutoTokenizer, which pulls in a much larger Python stack.
Copy to the device: this file, the exported model `dev_bigru_s0_int8.onnx` (and optionally `dev_bigru_s0.onnx`),
and a plain-text file with one source segment per line (any Arabic text; QALB text may not be redistributed,
so use your licensed copy or your own text).

    python3 bench_device_arm.py --model dev_bigru_s0_int8.onnx --segments segments.txt --threads 1 --out arm_latency.csv

Reports cold start, resident memory and per-segment latency (p50/p95). For energy, run it under an external
USB power meter (Raspberry Pi) or `adb shell dumpsys batterystats` (Android) and divide the measured energy
by the number of segments; record the idle power first and subtract it.
"""
import argparse, csv, json, platform, resource, time
import numpy as np


def rss_mb():
    try:
        for l in open('/proc/self/status'):
            if l.startswith('VmRSS'):
                return int(l.split()[1]) / 1024
    except OSError:
        return float('nan')


class WordPiece:
    """Minimal wrapper so the lightweight `tokenizers` WordPiece model answers like a transformers tokenizer."""
    def __init__(self, vocab):
        from tokenizers import BertWordPieceTokenizer
        self.t = BertWordPieceTokenizer(vocab, lowercase=True, strip_accents=None, clean_text=True, handle_chinese_chars=True)
        v = self.t.get_vocab(); self.cls_token_id, self.sep_token_id, self.unk_token_id = v['[CLS]'], v['[SEP]'], v['[UNK]']

    def encode(self, w, add_special_tokens=False):
        return self.t.encode(w, add_special_tokens=add_special_tokens).ids


def load_tokenizer(vocab, name):
    if vocab:
        return WordPiece(vocab)
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


def encode(tok, words, max_len=128):
    """Same encoding as code/tagger.py: sub-word ids plus the index of each word's first sub-word."""
    ids, first = [tok.cls_token_id], []
    for w in words:
        p = tok.encode(w, add_special_tokens=False) or [tok.unk_token_id]
        if len(ids) + len(p) >= max_len - 1:
            break
        first.append(len(ids)); ids.extend(p)
    ids.append(tok.sep_token_id)
    return (np.array([ids], dtype=np.int64), np.ones((1, len(ids)), dtype=np.int64), np.array([first or [0]], dtype=np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--segments', required=True)
    ap.add_argument('--tokenizer', default='asafaya/bert-mini-arabic'); ap.add_argument('--vocab', default=None); ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--n', type=int, default=300); ap.add_argument('--out', default='arm_latency.csv')
    a = ap.parse_args()
    t0 = time.perf_counter()
    import onnxruntime as ort
    tok = load_tokenizer(a.vocab, a.tokenizer)
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(a.model, so, providers=['CPUExecutionProvider'])
    cold = time.perf_counter() - t0; rss_load = rss_mb()
    segs = [l.split() for l in open(a.segments, encoding='utf-8') if l.strip()][: a.n]
    feeds = [dict(zip(['input_ids', 'attention_mask', 'word_index'], encode(tok, s))) for s in segs]
    for f in feeds[:10]:
        sess.run(None, f)
    lat = []
    for f in feeds:
        t = time.perf_counter(); sess.run(None, f); lat.append((time.perf_counter() - t) * 1000)
    peak = [int(l.split()[1]) / 1024 for l in open('/proc/self/status') if l.startswith('VmHWM')][0]
    with open(a.out, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['seg', 'n_words', 'ms'])
        for k, (s, ms) in enumerate(zip(segs, lat)):
            w.writerow([k, len(s), round(ms, 3)])
    print(json.dumps(dict(machine=platform.machine(), platform=platform.platform(), processor=platform.processor(),
                          ort=ort.__version__, threads=a.threads, n=len(lat), cold_start_s=round(cold, 2),
                          rss_after_load_MB=round(rss_load, 1), peak_rss_MB=round(peak, 1),
                          p50_ms=round(float(np.median(lat)), 2), p95_ms=round(float(np.percentile(lat, 95)), 2)), indent=1))


if __name__ == '__main__':
    main()
