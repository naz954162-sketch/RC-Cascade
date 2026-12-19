"""Server tier: the published SWEET text-editing pipeline of Alhafni & Habash (ACL 2025), run as released
(CAMeL-Lab/text-editing-qalb14-nopnx twice, then CAMeL-Lab/text-editing-qalb14-pnx once; AraBERTv02 encoders, MIT).

The subword-edit application below re-implements SubwordEdit.apply / is_applicable, resolve_merges and the
detokenizer of github.com/CAMeL-Lab/text-editing (MIT licence, (c) 2025 New York University Abu Dhabi) so that no
downloaded code is executed. Output punctuation is tokenized as in that repository's pnx_tokenize.

Per source word w_i we record the final rewrite span (by word alignment of source and final output) and an edit
confidence: the minimum, over the three passes, of the top-edit probability of every subword that descends from w_i.
A word-level gate then applies w_i's rewrite iff its confidence reaches lambda (monotone in lambda).
"""
import re, sys, os, unicodedata, pickle, pathlib, time
sys.path.insert(0, os.path.abspath('code'))
import numpy as np, torch
import torch.nn.functional as F
from transformers import BertTokenizer, BertForTokenClassification
import gec_core as g

_OPS = re.compile(r'I_\[.*?\]+|A_\[.*?\]+|R_\[.*?\]+|K\*|D\*|.')


def _keep_star(sub, ops, j):
    rem = ops[j:]; ins = [x for x in rem if x.startswith('I') or x.startswith('A')]
    return sub if len(ins) == len(rem) else sub[: -(len(rem) - len(ins))]


def _del_star(sub, ops, j):
    rem = ops[j:]; ins = [x for x in rem if x.startswith('I') or x.startswith('A')]
    return len(sub) if len(ins) == len(rem) else len(sub[: -(len(rem) - len(ins))])


def applicable(subword, edit):
    s = subword.replace('##', ''); ops = _OPS.findall(edit)
    core = [e for e in ops if not e.startswith('A') and not e.startswith('M') and not e.startswith('I')]
    if edit == 'K' or edit.startswith('KA'):
        return True
    if len(s) < len(core):
        return False
    idx = 0
    for i, e in enumerate(core):
        if e.startswith('R') or e in ('K', 'D'):
            idx += 1
        elif e in ('K*', 'D*'):
            if i == len(core) - 1:
                idx += len(s[idx:]); break
            idx = len(s[: -len(core[i + 1:])])
    return idx >= len(s)


def apply_edit(subword, edit):
    if edit == 'K':
        return subword
    if edit.startswith('KA') or edit.startswith('DA'):
        ins = [re.sub(r'A_\[(.*?)\]', r'\1', op) for op in re.findall(r'A_\[.*?\]+', edit)]
        return subword + ' ' + ' '.join(ins) if edit.startswith('KA') else ''.join(ins)
    s = subword.replace('##', ''); ops = _OPS.findall(edit); out = ''; idx = 0
    for i, e in enumerate(ops):
        if e == 'K':
            out += s[idx] if idx < len(s) else ''; idx += 1
        elif e == 'D':
            idx += 1
        elif e.startswith('I'):
            out += re.sub(r'I_\[(.*?)\]', r'\1', e)
        elif e.startswith('A'):
            t = re.sub(r'A_\[(.*?)\]', r'\1', e); out += (' ' + t) if i else (t + ' ')
        elif e == 'K*':
            k = _keep_star(s[idx:], ops, i + 1); idx += len(k); out += k
        elif e == 'D*':
            idx += _del_star(s[idx:], ops, i + 1)
        elif e.startswith('R'):
            out += re.sub(r'R_\[(.*?)\]', r'\1', e); idx += 1
    return '##' + out if '##' in subword else out


def rewrite(subwords, edits):
    sent = [apply_edit(s, e) if applicable(s, e) else s for s, e in zip(subwords, edits)]
    merged = []
    for s, e in zip(sent, edits):
        if e.startswith('M') and merged:
            merged[-1] = merged[-1] + s
        else:
            merged.append(s)
    out = []
    for s in merged:
        if s.startswith('##') and out:
            out[-1] = out[-1] + s.replace('##', '')
        else:
            out.append(s)
    return ' '.join(out)


_PUNCT = ''.join(ch for ch in map(chr, range(0x20, 0x2E80)) if unicodedata.category(ch)[0] in 'PS')
_PNX = re.compile(r'([' + re.escape(_PUNCT) + r'])(?!\d)')
_DIG = str.maketrans('٠١٢٣٤٥٦٧٨٩', '0123456789')


def pnx_tokenize(line):
    line = re.sub(' +', ' ', _PNX.sub(r' \1 ', line.strip()))
    return (line.translate(_DIG) if re.search(r'\d', line) else line).strip()


class Sweet:
    def __init__(self, threads=2):
        torch.set_num_threads(threads)
        self.m = {}
        for k in ['nopnx', 'pnx']:
            name = f'CAMeL-Lab/text-editing-qalb14-{k}'
            self.m[k] = (BertTokenizer.from_pretrained(name), BertForTokenClassification.from_pretrained(name).eval())

    def _pass(self, key, batch_words):
        tok, model = self.m[key]
        enc = tok(batch_words, is_split_into_words=True, return_tensors='pt', padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            pr = F.softmax(model(**enc).logits, -1)
        conf, ids = pr.max(-1); outs = []
        for b, words in enumerate(batch_words):
            wid = enc.word_ids(b); keep = [j for j, w in enumerate(wid) if w is not None]
            subs = tok.convert_ids_to_tokens(enc['input_ids'][b][keep])
            edits = [model.config.id2label[int(ids[b, j])] for j in keep]
            wc = np.ones(len(words))
            for j in keep:
                wc[wid[j]] = min(wc[wid[j]], float(conf[b, j]))
            outs.append((rewrite(subs, edits).split(), wc))
        return outs

    @staticmethod
    def _prov(src, out):
        """Index of the source word each output word descends from (alignment spans; leading insertions -> 0)."""
        sp = g.align_words(src, out); prov = []
        for i, span in enumerate(sp):
            prov += [max(0, i - 1)] * len(span)
        return prov

    def correct(self, segs, bs=32):
        order = np.argsort([len(s) for s in segs]); res = [None] * len(segs)
        for st in range(0, len(segs), bs):
            idx = order[st:st + bs]; cur = [list(segs[i]) or ['.'] for i in idx]
            conf = [np.ones(len(c)) for c in cur]; prov = [list(range(len(c))) for c in cur]
            for key in ['nopnx', 'nopnx', 'pnx']:
                outs = self._pass(key, cur)
                nxt, nprov = [], []
                for b, (o, wc) in enumerate(outs):
                    for j, c in enumerate(wc):  # words of the current input map to source words via prov
                        conf[b][prov[b][j]] = min(conf[b][prov[b][j]], c)
                    if not o: o = []
                    p = self._prov(cur[b], o) if o else []
                    nprov.append([prov[b][k] for k in p]); nxt.append(o if o else [''])
                cur, prov = nxt, nprov
            for b, i in enumerate(idx):
                final = pnx_tokenize(' '.join(cur[b])).split()
                res[i] = (final, conf[b][:len(segs[i])])
        return res


def word_tags(src, out):
    """Per-source-word derived tags for the rewrite src -> out (same tag language as the device tagger)."""
    sp = g.align_words(src, out); lead = sp[0]
    return [g.derive_tag(w, (lead + sp[1]) if i == 0 else sp[i + 1]) for i, w in enumerate(src)]


def run(splits=('val', 'test', 'test15', 'l2test')):
    W = pathlib.Path(os.environ['RC_WORKDIR']); C = W / '.cache' / 'off'
    E = pickle.load(open(C / 'prep_eval.pkl', 'rb')); sw = Sweet(); out = {}
    for sp in splits:
        segs = [s for _, s, _ in E['S'][sp]]; t0 = time.time(); r = sw.correct(segs)
        out[sp] = [dict(out=o, tags=word_tags(s, o), conf=c) for s, (o, c) in zip(segs, r)]
        print(sp, len(segs), 'segments', round(time.time() - t0), 's', flush=True)
        pickle.dump(out, open(C / 'preds' / 'sweet_server.pkl', 'wb'))
    return out
