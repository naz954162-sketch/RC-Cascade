"""Device-tier predictions on every evaluation split, computed by the AArch64 build (run under QEMU or on an ARM
board), in the format of the evaluation code, so that the calibration and evaluation can be repeated on ARM
confidences. Usage (ARM Python): predict_arm.py model.onnx vocab.txt segments_words.json base_preds.pkl out.pkl"""
import json, pickle, sys, numpy as np, onnxruntime as ort
from tokenizers import BertWordPieceTokenizer
model, vocab, segf, base, out = sys.argv[1:6]
TOPK, MAXLEN = 64, 128
tok = BertWordPieceTokenizer(vocab, lowercase=True, strip_accents=None, clean_text=True, handle_chinese_chars=True)
v = tok.get_vocab(); CLS, SEP, UNK = v['[CLS]'], v['[SEP]'], v['[UNK]']
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
sess = ort.InferenceSession(model, so, providers=['CPUExecutionProvider'])
segs = json.load(open(segf, encoding='utf-8')); old = pickle.load(open(base, 'rb')); preds = {}
for sp, S in segs.items():
    res = []
    for words in S:
        ids, first = [CLS], []
        for w in words:
            p = tok.encode(w, add_special_tokens=False).ids or [UNK]
            if len(ids) + len(p) >= MAXLEN - 1: break
            first.append(len(ids)); ids.extend(p)
        ids.append(SEP)
        lg = sess.run(None, {'input_ids': np.array([ids], np.int64), 'attention_mask': np.ones((1, len(ids)), np.int64),
                             'word_index': np.array([first or [0]], np.int64)})[0][0].astype(np.float32)[:len(first)]
        m = lg.max(-1, keepdims=True); lse = (m + np.log(np.exp(lg - m).sum(-1, keepdims=True)))[:, 0]
        ix = np.argsort(-lg, -1)[:, :TOPK]; val = np.take_along_axis(lg, ix, -1)
        res.append((ix.astype(np.int32), val.astype(np.float16), lse))
    assert len(res) == len(old['preds'][sp]); preds[sp] = res; print(sp, len(res), flush=True)
pickle.dump(dict(cfg=old['cfg'], inv=old['inv'], preds=preds), open(out, 'wb'))
