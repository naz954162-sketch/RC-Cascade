"""Revision experiments (JSA major revision): recall--privacy trade-off and calibration size.

Usage (fresh kernel): exec(open('code/experiments_rev.py').read())

1. Edit-type-aware gate (TG). Each edit group g (punct, delete, morph, replace) gets its own threshold
   lambda_g(t) = clip(t + d_g, 0, 1.01). The offsets d_g are chosen on the design documents F; the single scalar t
   is then fitted on C2 by conformal risk control. Because every lambda_g is non-decreasing in t, the
   document over-correction loss (an over-correcting proposal of any group passes its threshold) is
   non-increasing in t, so Proposition 2 applies unchanged with t in place of lambda.
2. Learned deferral ranking (LD). A gradient-boosted regressor, trained on F only, predicts for each segment the
   gain in word-level utility (TP - 2 FP, an F0.5-style weighting) of the server output over the device output from
   device-side features; segments are ranked by predicted gain per byte and offloaded under the byte budget of
   Section 4.5. Any fixed score keeps Proposition 1, because the deferral loss stays monotone in tau.
3. Calibration size: empirical (heuristic), CRC and RCPS-HB gates over document-level re-splits for
   n2 in {25, 50, 100, 255}, with the realized loss and the word-level F0.5 at the selected threshold.
Writes exp_off/tradeoff.csv, exp_off/tradeoff_validity.csv, exp_off/calsize.csv.
"""
import time
exec(open('code/experiments_off.py').read())
from sklearn.ensemble import GradientBoostingRegressor

GRP = ['punct', 'delete', 'morph', 'replace']
TGRID = np.round(np.arange(-0.60, 1.6101, 0.01), 2)      # t grid; at t = 1.61 every lambda_g >= 1.01 (no edit)
DGRID = np.round(np.arange(-0.30, 0.3001, 0.05), 2)       # offset grid searched on F
WB = {sp: seg_bytes(SEGS[sp]) for sp in SEGS}


# ---------------------------------------------------------------- group-wise quantities
def group_m(run):
    """Per segment and group: max confidence over proposals of that group that land on a gold-KEEP word (-1 if none)."""
    out = np.full((len(run.n_pred), len(GRP)), -1.0)
    for j, gname in enumerate(GRP):
        v = np.where(run.prop & run.gold_keep & (run.group == gname), run.conf, -1.0)
        np.maximum.at(out[:, j], run.seg_of, v)
    return out


def cascade_gm(dev_run, srv_run, defer):
    return np.where(defer[:, None], group_m(srv_run), group_m(dev_run)) if srv_run is not None else group_m(dev_run)


def tg_loss(GM, t, d):
    """Segment loss at scalar t for offsets d: 1 if any group's over-correcting max confidence reaches its threshold."""
    lam = np.clip(t + d, 0, 1.01)
    return (GM >= lam[None, :]).any(1).astype(float)


def tg_loss_grid(GM, d):
    """(n_seg, len(TGRID)) loss matrix."""
    lam = np.clip(TGRID[:, None] + d[None, :], 0, 1.01)            # (T, G)
    return (GM[:, None, :] >= lam[None, :, :]).any(2).astype(float)


def tg_t(GM, d, alpha, doc, rule='crc'):
    L = doc_mean(tg_loss_grid(GM, d), doc)
    if rule == 'crc':
        t, _ = rc.crc_threshold(L, TGRID, alpha); return t
    if rule == 'emp':
        ok = np.where(L.mean(0) <= alpha)[0]; return TGRID[ok[0]] if len(ok) else TGRID[-1]
    n = L.shape[0]; Rh = L.mean(0); t = TGRID[-1]
    for j in range(len(TGRID) - 1, -1, -1):
        if _hb_pvalue(Rh[j], alpha, n) <= 0.1: t = TGRID[j]
        else: break
    return t


def outputs_thr(run, segs, thr_word, mask=None):
    apply = run.prop & (run.conf >= thr_word)
    outs = [list(s) for s in segs]
    for k in np.where(apply)[0]:
        s = run.seg_of[k]
        if mask is not None and not mask[s]:
            continue
        outs[s][run.pos[k]] = g.apply_tag(segs[s][run.pos[k]], run.ptag[k])
    return [' '.join(w for w in o if w).split() for o in outs]


def word_thr(run, t, d):
    if not hasattr(run, '_gidx'):
        gi = np.full(len(run.group), len(GRP)); 
        for j, gname in enumerate(GRP): gi[run.group == gname] = j
        run._gidx = gi
    lam = np.r_[np.clip(t + d, 0, 1.01), 2.0]
    return lam[run._gidx]


def tg_outputs(dev_run, srv_run, segs, t, d, defer):
    od = outputs_thr(dev_run, segs, word_thr(dev_run, t, d))
    if srv_run is None:
        return od
    os_ = outputs_thr(srv_run, segs, word_thr(srv_run, t, d))
    return [s if x else o for o, s, x in zip(od, os_, defer)]


def tag_f05(dev_run, srv_run, idx_seg, t, d, defer):
    """Vectorized tag-level F0.5 of the cascade on the segments idx_seg (design objective; no text rewriting)."""
    tp = fp = fn = 0.0
    for run, use in [(dev_run, ~defer), (srv_run, defer)]:
        if run is None:
            continue
        sel = np.isin(run.seg_of, idx_seg[use[idx_seg]])
        thr = word_thr(run, t, d)[sel]
        ap = run.prop[sel] & (run.conf[sel] >= thr); ok = run.correct[sel] & ~run.gold_keep[sel]
        tp += (ap & ok).sum(); fp += (ap & ~run.correct[sel]).sum(); fn += ((~run.gold_keep[sel]) & ~(ap & ok)).sum()
    P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
    return 1.25 * P * R / (0.25 * P + R) if P + R else 0.0


def tg_design(dev, srv, defer_val, alpha):
    """Choose offsets d on F by coordinate ascent of tag-level F0.5 at the empirical F-risk alpha threshold."""
    F = IDX['F']; sv = srv.val if srv is not None else None
    GM = cascade_gm(dev.val, sv, defer_val)
    def util(d):
        t = tg_t(GM[F], d, alpha, VDOC[F], rule='emp')
        return tag_f05(dev.val, sv, F, t, d, defer_val)
    d = np.zeros(len(GRP)); best = util(d)
    for _ in range(2):
        for j in range(len(GRP)):
            for v in DGRID:
                if np.isclose(v, d[j]):
                    continue
                c = d.copy(); c[j] = v; u = util(c)
                if u > best + 1e-6:
                    best, d = u, c
    return d, best


# ---------------------------------------------------------------- learned deferral ranking
def seg_features(run, segs):
    n = len(run.n_pred); f = np.zeros((n, 10))
    pm = run.pmax; lowp = (pm < 0.9) & run.prop; vlow = (pm < 0.6) & run.prop
    f[:, 0] = run.seg_reduce(pm, 1.0, 'min'); f[:, 1] = run.seg_reduce(pm, 0, 'sum') / np.maximum(1, run.n_pred)
    f[:, 2] = run.seg_reduce(run.prop.astype(float), 0, 'sum'); f[:, 3] = run.seg_reduce(lowp.astype(float), 0, 'sum')
    f[:, 4] = run.seg_reduce(vlow.astype(float), 0, 'sum'); f[:, 5] = run.seg_len
    f[:, 6] = seg_bytes(segs); f[:, 7] = run.seg_reduce(1 - pm, 0, 'sum')
    f[:, 8] = run.seg_reduce(np.where(run.group == 'punct', 1 - pm, 0), 0, 'max')
    f[:, 9] = run.seg_reduce(np.where(run.group == 'morph', 1 - pm, 0), 0, 'max')
    return f


def seg_utility(run):
    tp = run.prop & run.correct & ~run.gold_keep; fp = run.prop & ~run.correct
    return run.seg_reduce((tp.astype(float) - 2 * fp), 0, 'sum')


def fit_ranker(dev, srv, seed):
    F = IDX['F']; X = seg_features(dev.val, SEGS['val'])[F]
    y = (seg_utility(srv.val) - seg_utility(dev.val))[F]
    m = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed).fit(X, y)
    return m


def ld_score(model, run, segs, per_byte=True):
    """Predicted deferral gain (per byte by default), squashed to (0, 1) by a fixed monotone map."""
    pred = model.predict(seg_features(run, segs))
    z = pred / np.maximum(1.0, seg_bytes(segs)) * 100.0 if per_byte else pred
    return 1 / (1 + np.exp(-z))


def tau_bytes(score_cal, beta, doc, w):
    D = (score_cal[:, None] > TAUS[None, :]).astype(float) * w[:, None]
    D = doc_mean(D, doc) / doc_mean(w[:, None], doc)
    tau, _ = rc.crc_threshold(D, TAUS, beta)
    return tau


# ---------------------------------------------------------------- one configuration on one evaluation split
def run_config(dev, srv, model, alpha, beta, rank, gate, sp, d_cache):
    """rank in {'u', 'ld'}; gate in {'shared', 'tg'}; byte budget beta (0 = no deferral)."""
    c1, c2 = IDX['C1'], IDX['C2']; segs, refs = SEGS[sp], REFS[sp]
    if beta > 0:
        sv = dev.val.uncertainty() if rank == 'u' else ld_score(model, dev.val, SEGS['val'], rank == 'ld')
        se = dev.ev.uncertainty() if rank == 'u' else ld_score(model, dev.ev, segs, rank == 'ld')
        tau = tau_bytes(sv[c1], beta, VDOC[c1], WB['val'][c1]); dv = sv > tau; de = se > tau
        sv_, se_ = srv.val, srv.ev
    else:
        tau = 1.0; dv = np.zeros(len(dev.val.n_pred), bool); de = np.zeros(len(dev.ev.n_pred), bool); sv_ = se_ = None
    if gate == 'shared':
        mv = cascade_m(dev.val, sv_, dv) if sv_ is not None else seg_m(dev.val)
        lam = crc_lam(mv[c2], alpha, doc=VDOC[c2]); hyp = system_output(dev.ev, se_, segs, lam, de) if se_ is not None else dev.ev.outputs(segs, lam)
        thr = dict(lam=lam)
    else:
        key = (rank, beta, alpha)
        if key not in d_cache:
            d_cache[key] = tg_design(dev, sv_ is not None and srv or None, dv, alpha)[0]
        d = d_cache[key]
        GMv = cascade_gm(dev.val, sv_, dv); t = tg_t(GMv[c2], d, alpha, VDOC[c2])
        hyp = tg_outputs(dev.ev, se_, segs, t, d, de); thr = dict(t=t, **{f'd_{k}': v for k, v in zip(GRP, d)})
    return hyp, de, tau, thr


def exp_tradeoff(seeds, alphas=(0.10, 0.20), betas=(0.0, 0.05, 0.10, 0.20, 0.30), splits=('test',),
                 m2_alpha=0.20, m2_betas=(0.0, 0.10, 0.20, 0.30), tag=''):
    rows = []
    for s in seeds:
        t0 = time.time()
        dev = Tier(f'dev_bigru_s{s}_int8'); srv = Tier('sweet'); model = fit_ranker(dev, srv, s); d_cache = {}
        for sp in splits:
            if sp != 'test':
                dev = Tier(f'dev_bigru_s{s}_int8', ev_split=sp); srv = Tier('sweet', ev_split=sp)
            segs, refs = SEGS[sp], REFS[sp]
            for a in alphas:
                for b in betas:
                    for rank, gate in [('u', 'shared'), ('u', 'tg'), ('ldg', 'shared'), ('ldg', 'tg'), ('ld', 'shared'), ('ld', 'tg')]:
                        if b == 0 and rank != 'u':
                            continue
                        hyp, de, tau, thr = run_config(dev, srv, model, a, b, rank, gate, sp, d_cache)
                        r = dict(seed=s, split=sp, alpha=a, beta_bytes=b, rank=rank, gate=gate, tau=tau, **thr,
                                 **evaluate(segs, refs, doc=DOCS[sp], hyps=hyp), defer=de.mean(), offload=offload_bytes(segs, de),
                                 doc_bytes=doc_wrate(de, DOCS[sp], WB[sp]))
                        if sp == 'test' and np.isclose(a, m2_alpha) and any(np.isclose(b, x) for x in m2_betas) and (gate == 'tg' or rank == 'u'):
                            r.update(m2_score(sp, hyp))
                        rows.append(r)
                pd.DataFrame(rows).to_csv(OUT / f'tradeoff{tag}.csv', index=False)
        print('tradeoff seed', s, round(time.time() - t0), flush=True)
        pd.DataFrame(rows).to_csv(OUT / f'tradeoff{tag}.csv', index=False)
    return pd.DataFrame(rows)


def exp_tradeoff_validity(seeds, n_rep=200, alphas=(0.10, 0.20), beta=0.20):
    """Guarantee check of the new variants over document-level re-splits of C2 + QALB-2014 test (F and C1 fixed):
    realized loss of the type-aware gate (offsets from F) and realized byte share of the learned ranking."""
    rows = []
    for s in seeds:
        dev = Tier(f'dev_bigru_s{s}_int8'); srv = Tier('sweet'); model = fit_ranker(dev, srv, s)
        c1, C2 = IDX['C1'], IDX['C2']; off = VDOC.max() + 1
        sv = ld_score(model, dev.val, SEGS['val']); se = ld_score(model, dev.ev, SEGS['test'])
        tau = tau_bytes(sv[c1], beta, VDOC[c1], WB['val'][c1])
        dv = sv > tau; de = se > tau
        doc = np.concatenate([VDOC[C2], DOCS['test'] + off]); w = np.concatenate([WB['val'][C2], WB['test']])
        GM = np.concatenate([cascade_gm(dev.val, srv.val, dv)[C2], cascade_gm(dev.ev, srv.ev, de)])
        sc = np.concatenate([sv[C2], se]); o = np.argsort(doc, kind='stable'); doc, w, GM, sc = doc[o], w[o], GM[o], sc[o]
        ds = {a: tg_design(dev, srv, dv, a)[0] for a in alphas}
        n2 = len(np.unique(VDOC[C2])); rng = np.random.default_rng(2100 + s)
        # byte-budget validity of the learned ranking: re-split C1 + test
        doc1 = np.concatenate([VDOC[c1], DOCS['test'] + off]); w1 = np.concatenate([WB['val'][c1], WB['test']]); s1 = np.concatenate([sv[c1], se])
        o1 = np.argsort(doc1, kind='stable'); doc1, w1, s1 = doc1[o1], w1[o1], s1[o1]; n1 = len(np.unique(VDOC[c1]))
        for rep in range(n_rep):
            ud = rng.permutation(np.unique(doc)); cal = np.where(np.isin(doc, ud[:n2]))[0]; te = np.where(np.isin(doc, ud[n2:]))[0]
            for a in alphas:
                t = tg_t(GM[cal], ds[a], a, doc[cal]); rows.append(dict(seed=s, rep=rep, what='TG loss', target=a, value=doc_rate(tg_loss(GM[te], t, ds[a]), doc[te])))
            ud1 = rng.permutation(np.unique(doc1)); cal1 = np.where(np.isin(doc1, ud1[:n1]))[0]; te1 = np.where(np.isin(doc1, ud1[n1:]))[0]
            tb = tau_bytes(s1[cal1], beta, doc1[cal1], w1[cal1])
            rows.append(dict(seed=s, rep=rep, what='LD byte share', target=beta, value=doc_wrate(s1[te1] > tb, doc1[te1], w1[te1])))
        print('tradeoff validity seed', s, flush=True)
        pd.DataFrame(rows).to_csv(OUT / 'tradeoff_validity.csv', index=False)
    return pd.DataFrame(rows)


def exp_calsize(seeds, sizes=(25, 50, 100, 255), n_rep=200, alpha=0.10, beta=HEAD_B):
    """Heuristic (empirical) vs CRC vs RCPS-HB gate at realistic calibration sizes; F0.5 of the selected lambda on
    QALB-2014 test is read from a per-seed lambda -> F0.5 curve (tau fixed from C1)."""
    rows = []; segs, refs = SEGS['test'], REFS['test']
    for s in seeds:
        dev = Tier(f'dev_bigru_s{s}_int8'); srv = Tier('sweet')
        tau = crc_tau(dev.val.uncertainty()[IDX['C1']], beta, doc=VDOC[IDX['C1']]); de = dev.ev.uncertainty() > tau
        curve = {}
        for lam in LAMS:
            sc = g.score(segs, system_output(dev.ev, srv.ev, segs, lam, de), refs); curve[lam] = (sc['F05'], sc['R'])
        C2 = IDX['C2']; off = VDOC.max() + 1
        doc = np.concatenate([VDOC[C2], DOCS['test'] + off])
        dv = np.concatenate([dev.val.uncertainty()[C2], dev.ev.uncertainty()]) > tau
        m = np.where(dv, np.concatenate([seg_m(srv.val)[C2], seg_m(srv.ev)]), np.concatenate([seg_m(dev.val)[C2], seg_m(dev.ev)]))
        o = np.argsort(doc, kind='stable'); doc, m = doc[o], m[o]; rng = np.random.default_rng(3100 + s)
        for n2 in sizes:
            for rep in range(n_rep):
                ud = rng.permutation(np.unique(doc)); cal = np.where(np.isin(doc, ud[:n2]))[0]; te = np.where(np.isin(doc, ud[n2:]))[0]
                for meth, fn in [('heuristic', emp_lam), ('CRC', crc_lam), ('RCPS-HB', rcps_hb_lam)]:
                    lam = fn(m[cal], alpha, doc=doc[cal]); lam = LAMS[np.argmin(np.abs(LAMS - lam))]
                    rows.append(dict(seed=s, n2=n2, rep=rep, method=meth, alpha=alpha, lam=lam, risk=doc_rate(lam <= m[te], doc[te]),
                                     F05=curve[lam][0], R=curve[lam][1]))
        print('calsize seed', s, flush=True)
        pd.DataFrame(rows).to_csv(OUT / 'calsize.csv', index=False)
    return pd.DataFrame(rows)
