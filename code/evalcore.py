"""Turn stored top-k predictions into calibrated edit proposals, system outputs and losses."""
import pickle, pathlib, os
import numpy as np
import gec_core as g
import riskctl as rc

W = pathlib.Path(os.environ.get('RC_WORKDIR', '..'))
PRED_DIR = os.environ.get('PRED_DIR', 'preds')
PUNCT = set('،.؟!?:;؛"\'()-…«»')


def tag_group(tag):
    """Coarse edit type used for group-wise calibration."""
    if tag == 'D':
        return 'delete'
    body = tag[2:] if tag.startswith('R|') else '|'.join(tag.split('|')[2::2]) if tag.startswith('E|') else tag
    if body and all(c in PUNCT or c == ' ' or c == '|' for c in body):
        return 'punct'
    if tag.startswith('R|'):
        return 'replace'
    return 'morph'


GROUPS = ['punct', 'delete', 'morph', 'replace']


class Run:
    """Predictions of one trained model, flattened to word level for one split."""

    def __init__(self, name, split, segs, gold_tags, T=1.0, preds=None):
        d = preds if preds is not None else pickle.load(open(W / '.cache' / PRED_DIR / f'{name}.pkl', 'rb'))
        self.name, self.inv = name, d['inv']
        self.keep_id = self.inv.index('K')
        P = d['preds'][split]
        self.seg_len = np.array([len(s) for s in segs])
        self.n_pred = np.array([len(p[0]) for p in P])  # words that fit in MAX_LEN
        ids = np.concatenate([p[0] for p in P]); vals = np.concatenate([p[1] for p in P]); lse = np.concatenate([p[2] for p in P])
        self.ids, self.vals, self.lse = ids, vals, lse
        self.seg_of = np.repeat(np.arange(len(P)), self.n_pred)
        self.pos = np.concatenate([np.arange(n) for n in self.n_pred])
        gold = []
        for k, n in enumerate(self.n_pred):
            gold.extend(gold_tags[k][:n])
        self.gold = np.array(gold, dtype=object)
        self.gold_keep = self.gold == 'K'
        self.set_T(T)

    def set_T(self, T):
        self.T = T
        Pk = rc.softmax_topk(self.vals, None, T)
        self.top = self.ids[:, 0]
        self.pmax = Pk[:, 0]
        kp = np.where(self.ids == self.keep_id, Pk, 0).sum(1)
        self.pkeep = kp
        self.prop = self.top != self.keep_id  # proposes an edit
        self.ptag = np.array([self.inv[i] for i in self.top], dtype=object)
        self.correct = self.ptag == self.gold
        self.conf = self.pmax.copy()  # edit confidence (before group recalibration)
        self.group = np.array([tag_group(t) if p else 'keep' for t, p in zip(self.ptag, self.prop)], dtype=object)
        return self

    def gold_index(self):
        tid = {t: i for i, t in enumerate(self.inv)}
        gi = np.array([tid.get(t, -1) for t in self.gold])
        pos = np.full(len(gi), -1)
        for c in range(self.ids.shape[1]):
            pos = np.where((pos < 0) & (self.ids[:, c] == gi), c, pos)
        return pos

    def apply_platt(self, params):
        c = self.pmax.copy()
        for grp, (a, b) in params.items():
            m = self.group == grp
            c[m] = 1 / (1 + np.exp(-(a * rc.logit(self.pmax[m]) + b)))
        self.conf = c
        return self

    # ---- segment-level quantities
    def seg_reduce(self, values, fill, how):
        out = np.full(len(self.n_pred), fill, dtype=float)
        if how == 'max':
            np.maximum.at(out, self.seg_of, values)
        elif how == 'min':
            np.minimum.at(out, self.seg_of, values)
        else:
            np.add.at(out, self.seg_of, values)
        return out

    def oc_max_conf(self):
        """Per segment: max confidence over proposals that land on a gold-KEEP word (-1 if none).
        Segment over-correction loss at threshold lam is 1{lam <= this value}."""
        v = np.where(self.prop & self.gold_keep, self.conf, -1.0)
        return self.seg_reduce(v, -1.0, 'max')

    def uncertainty(self):
        """Segment deferral score: 1 - min over words of the top-tag probability."""
        return 1.0 - self.seg_reduce(self.pmax, 1.0, 'min')

    def outputs(self, segs, lam, mask=None):
        """Apply proposals with conf >= lam; returns list of output word lists."""
        apply = self.prop & (self.conf >= lam)
        outs = [list(s) for s in segs]
        for k in np.where(apply)[0]:
            s = self.seg_of[k]
            if mask is not None and not mask[s]:
                continue
            outs[s][self.pos[k]] = g.apply_tag(segs[s][self.pos[k]], self.ptag[k])
        return [' '.join(w for w in o if w).split() for o in outs]
