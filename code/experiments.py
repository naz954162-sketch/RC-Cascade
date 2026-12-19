"""All evaluation experiments. Reads stored predictions, writes results/exp/*.csv (the results ledger sources).

Usage: exec(open('code/experiments.py').read()); run_all(device_seeds=[0..4], server='server_medium_s0')
Splits: val is split by a fixed seed into F (50%, temperature fitting), C1 (25%, deferral threshold),
C2 (25%, risk threshold). Test is never used for fitting.
"""
import sys, os, pickle, pathlib, itertools
sys.path.insert(0, os.path.abspath('code'))
import numpy as np, pandas as pd
import gec_core as g, riskctl as rc, evalcore as ec

W = pathlib.Path(os.environ['RC_WORKDIR'])
OUT = pathlib.Path(os.environ.get('EXP_OUT', 'exp')); OUT.mkdir(exist_ok=True)
E = pickle.load(open(W / '.cache' / os.environ.get('PREP_EVAL', 'prep_eval.pkl'), 'rb'))
SEGS = {k: [s for _, s, _ in v] for k, v in E['S'].items()}
REFS = {k: [t for _, _, t in v] for k, v in E['S'].items()}
TAGS = E['T']
LAMS = np.round(np.arange(0, 1.0101, 0.01), 2)
TAUS = np.round(np.arange(0, 1.0001, 0.005), 3)

DOCS = {k: np.array([d for d, _, _ in v]) for k, v in E['S'].items()}
VDOC = DOCS['val']
# document-level split of validation (revision): F 50%, C1 25%, C2 25% of documents
_r = np.random.default_rng(2026)
_ud = _r.permutation(np.unique(VDOC)); nd = len(_ud)
_dF, _d1, _d2 = set(_ud[:nd // 2]), set(_ud[nd // 2: 3 * nd // 4]), set(_ud[3 * nd // 4:])
IDX = dict(F=np.where(np.isin(VDOC, list(_dF)))[0], C1=np.where(np.isin(VDOC, list(_d1)))[0], C2=np.where(np.isin(VDOC, list(_d2)))[0])


def doc_mean(L, doc):
    """Average a (n_seg, grid) loss matrix within documents -> (n_doc, grid); segments of a document are contiguous."""
    _, start = np.unique(doc, return_index=True); start = np.sort(start)
    cnt = np.diff(np.r_[start, len(doc)])
    return np.add.reduceat(L, start, axis=0) / cnt[:, None]


def doc_rate(x, doc):
    """Per-document average of a segment-level 0/1 vector, then mean over documents (the certified quantity)."""
    return float(doc_mean(np.asarray(x, float)[:, None], doc).mean())


def load(name, split, gold=None):
    gt = gold if gold is not None else TAGS[split]
    return ec.Run(name, split, SEGS[split], gt)


def fit_T(run_val):
    gi = run_val.gold_index(); m = np.isin(run_val.seg_of, IDX['F'])
    return rc.nll_temperature([run_val.vals[m]], [run_val.lse[m]], [gi[m]])


class Tier:
    """A calibrated model on val (for calibration) and on an evaluation split."""

    def __init__(self, name, ev_split='test', T=None, gold_ev=None):
        self.val = load(name, 'val')
        # RC-Cascade uses the raw INT8 confidences (T=1); T='fit' fits a global temperature (analysis/ablation only)
        self.T = fit_T(self.val) if T == 'fit' else (1.0 if T is None else T)
        self.val.set_T(self.T)
        self.ev = load(name, ev_split, gold_ev); self.ev.set_T(self.T)
        self.split = ev_split


def seg_m(run):
    return run.oc_max_conf()


def cascade_m(dev, srv, defer):
    """Per-segment max over-correcting confidence of the active tier."""
    return np.where(defer, seg_m(srv), seg_m(dev))


def _dm(M, doc):
    return doc_mean(M, doc) if doc is not None else M


def crc_tau(u_cal, beta, doc=None):
    D = _dm((u_cal[:, None] > TAUS[None, :]).astype(float), doc)
    tau, _ = rc.crc_threshold(D, TAUS, beta)
    return tau


def crc_lam(m_cal, alpha, doc=None):
    L = _dm((LAMS[None, :] <= m_cal[:, None]).astype(float), doc)
    lam, _ = rc.crc_threshold(L, LAMS, alpha)
    return lam


def rcps_lam(m_cal, alpha, doc=None, delta=0.1):
    """High-probability variant (RCPS with a Hoeffding bound, Bates et al. 2021): P(risk <= alpha) >= 1 - delta."""
    L = _dm((LAMS[None, :] <= m_cal[:, None]).astype(float), doc)
    ucb = L.mean(0) + np.sqrt(np.log(1 / delta) / (2 * L.shape[0]))
    ok = np.where(ucb <= alpha)[0]
    return LAMS[ok[0]] if len(ok) else LAMS[-1]


def emp_lam(m_cal, alpha, doc=None):
    """Plain empirical threshold (no finite-sample correction) -- ablation / heuristic baseline."""
    L = _dm((LAMS[None, :] <= m_cal[:, None]).astype(float), doc).mean(0)
    ok = np.where(L <= alpha)[0]
    return LAMS[ok[0]] if len(ok) else LAMS[-1]


def emp_tau(u_cal, beta, doc=None):
    D = _dm((u_cal[:, None] > TAUS[None, :]).astype(float), doc).mean(0)
    ok = np.where(D <= beta)[0]
    return TAUS[ok[0]] if len(ok) else TAUS[-1]


def system_output(dev_run, srv_run, segs, lam, defer):
    out_d = dev_run.outputs(segs, lam)
    if srv_run is None or defer is None:
        return out_d
    out_s = srv_run.outputs(segs, lam)
    return [s if d else o for o, s, d in zip(out_d, out_s, defer)]


def evaluate(segs, refs, hyps, extra=None):
    sc = g.score(segs, hyps, refs)
    row = dict(P=sc['P'], R=sc['R'], F05=sc['F05'], seg_oc=sc['seg_oc'], tok_oc=sc['tok_oc'])
    if extra:
        row.update(extra)
    return row


def rc_cascade(dev, srv, alpha, beta, use_crc=True, ev=True):
    """Calibrate on val (C1, C2) and return (tau, lam, defer_mask_ev, m_ev)."""
    u_c1 = dev.val.uncertainty()[IDX['C1']]
    tau = (crc_tau if use_crc else emp_tau)(u_c1, beta, doc=VDOC[IDX['C1']]) if srv is not None else 1.0
    dv = dev.val.uncertainty() > tau
    m_val = cascade_m(dev.val, srv.val, dv) if srv is not None else seg_m(dev.val)
    fn = {'rcps': rcps_lam, 'rcps_hb': (lambda *a, **k: rcps_hb_lam(*a, **k))}.get(use_crc, crc_lam if use_crc else emp_lam)
    lam = fn(m_val[IDX['C2']], alpha, doc=VDOC[IDX['C2']])
    de = dev.ev.uncertainty() > tau if srv is not None else np.zeros(len(dev.ev.n_pred), bool)
    m_ev = cascade_m(dev.ev, srv.ev, de) if srv is not None else seg_m(dev.ev)
    return tau, lam, de, m_ev


# ------------------------------------------------------------------ experiments
ALPHAS = [0.05, 0.10, 0.15, 0.20]
BETAS = [0.10, 0.20, 0.30]
HEAD_A, HEAD_B = 0.10, 0.20


def offload_bytes(segs, defer):
    tot = sum(len(' '.join(s).encode()) for s in segs)
    off = sum(len(' '.join(s).encode()) for s, d in zip(segs, defer) if d)
    return off / tot


def exp_main(seeds, server, gector_seeds, int8=True):
    rows = []
    srv = Tier(server)
    sp = 'test'; segs, refs = SEGS[sp], REFS[sp]
    rows.append(dict(system='Server tagger (argmax)', seed=0, **evaluate(segs, refs, doc=DOCS['test'], hyps=srv.ev.outputs(segs, 0.0)), defer=1.0, offload=1.0))
    for s in gector_seeds:
        gr = ec.Run(f'gector_mini_s{s}' + ('_int8' if int8 else ''), sp, segs, [['K'] * len(x) for x in segs])
        rows.append(dict(system='GECToR-style tagger (argmax)', seed=s, **evaluate(segs, refs, doc=DOCS['test'], hyps=gr.outputs(segs, 0.0)), defer=0.0, offload=0.0))
    for s in seeds:
        dev = Tier(f'dev_bigru_s{s}' + ('_int8' if int8 else ''))
        rows.append(dict(system='Device tagger (argmax)', seed=s, T=dev.T, **evaluate(segs, refs, doc=DOCS['test'], hyps=dev.ev.outputs(segs, 0.0)), defer=0.0, offload=0.0))
        # fixed gate tuned for F0.5 on F (selective correction baseline)
        f_segs = [SEGS['val'][i] for i in IDX['F']]; f_refs = [REFS['val'][i] for i in IDX['F']]
        best = (-1, 0)
        for lam in np.round(np.arange(0, 1.0001, 0.05), 2):
            hyp = dev.val.outputs(SEGS['val'], lam); f = g.score(f_segs, [hyp[i] for i in IDX['F']], f_refs)['F05']
            if f > best[0]:
                best = (f, lam)
        rows.append(dict(system='Fixed confidence gate', seed=s, lam=best[1], **evaluate(segs, refs, doc=DOCS['test'], hyps=dev.ev.outputs(segs, best[1])), defer=0.0, offload=0.0))
        # heuristic cascade: raw softmax (T=1), empirical thresholds
        dev_raw = Tier(f'dev_bigru_s{s}' + ('_int8' if int8 else ''), T=1.0); srv_raw = Tier(server, T=1.0)
        tau, lam, de, m_ev = rc_cascade(dev_raw, srv_raw, HEAD_A, HEAD_B, use_crc=False)
        hyp = system_output(dev_raw.ev, srv_raw.ev, segs, lam, de)
        rows.append(dict(system='Heuristic cascade', seed=s, alpha=HEAD_A, beta=HEAD_B, tau=tau, lam=lam,
                         **evaluate(segs, refs, doc=DOCS['test'], hyps=hyp), defer=de.mean(), offload=offload_bytes(segs, de), word_risk=(lam <= m_ev).mean()))
        for a, b in itertools.product(ALPHAS, BETAS):
            tau, lam, de, m_ev = rc_cascade(dev, srv, a, b)
            hyp = system_output(dev.ev, srv.ev, segs, lam, de)
            rows.append(dict(system='RC-Cascade', seed=s, alpha=a, beta=b, tau=tau, lam=lam, **evaluate(segs, refs, doc=DOCS['test'], hyps=hyp),
                             defer=de.mean(), doc_defer=doc_rate(de, DOCS['test']), offload=offload_bytes(segs, de), word_risk=(lam <= m_ev).mean()))
        for a in [0.05, HEAD_A]:  # high-probability variant (delta = 0.1)
            tau, lam, de, m_ev = rc_cascade(dev, srv, a, HEAD_B, use_crc='rcps')
            hyp = system_output(dev.ev, srv.ev, segs, lam, de)
            rows.append(dict(system='RC-Cascade (RCPS)', seed=s, alpha=a, beta=HEAD_B, tau=tau, lam=lam, **evaluate(segs, refs, doc=DOCS['test'], hyps=hyp),
                             defer=de.mean(), doc_defer=doc_rate(de, DOCS['test']), offload=offload_bytes(segs, de), word_risk=(lam <= m_ev).mean()))
        for a in ALPHAS:  # device-only risk control
            tau, lam, de, m_ev = rc_cascade(dev, None, a, 0.0)
            rows.append(dict(system='RC-Device (no deferral)', seed=s, alpha=a, beta=0.0, lam=lam,
                             **evaluate(segs, refs, doc=DOCS['test'], hyps=dev.ev.outputs(segs, lam)), defer=0.0, offload=0.0, word_risk=(lam <= m_ev).mean()))
        print('main done seed', s, flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / 'main_systems.csv', index=False)
    return df


def exp_validity(seeds, server, n_rep=200, int8=True):
    """Exchangeable re-splits of the pooled val-calibration + test segments."""
    srv = Tier(server); rows = []
    for s in seeds:
        dev = Tier(f'dev_bigru_s{s}' + ('_int8' if int8 else ''))
        u = np.concatenate([dev.val.uncertainty()[np.r_[IDX['C1'], IDX['C2']]], dev.ev.uncertainty()])
        md = np.concatenate([seg_m(dev.val)[np.r_[IDX['C1'], IDX['C2']]], seg_m(dev.ev)])
        ms = np.concatenate([seg_m(srv.val)[np.r_[IDX['C1'], IDX['C2']]], seg_m(srv.ev)])
        n1, n2 = len(IDX['C1']), len(IDX['C2']); N = len(u)
        rng = np.random.default_rng(100 + s)
        for rep in range(n_rep):
            p = rng.permutation(N); c1, c2, te = p[:n1], p[n1:n1 + n2], p[n1 + n2:]
            for b in BETAS + [0.0]:
                tau = crc_tau(u[c1], b) if b > 0 else 1.0
                d = u > tau
                m = np.where(d, ms, md)
                for a in ALPHAS:
                    lam = crc_lam(m[c2], a)
                    rows.append(dict(seed=s, rep=rep, alpha=a, beta=b, lam=lam, tau=tau,
                                     risk=float((lam <= m[te]).mean()), defer=float(d[te].mean())))
        print('validity done seed', s, flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / 'validity.csv', index=False)
    return df


def exp_shift(seeds, server, int8=True):
    """Calibrate on val; evaluate realised risk on the (mildly shifted) test split and on L2 learner text."""
    rows = []
    for sp in [k for k in ['test', 'test15', 'l2test'] if k in SEGS]:
        srv = Tier(server, ev_split=sp)
        for s in seeds:
            dev = Tier(f'dev_bigru_s{s}' + ('_int8' if int8 else ''), ev_split=sp)
            for a in ALPHAS:
                for b in [0.0, HEAD_B]:
                    tau, lam, de, m_ev = rc_cascade(dev, srv if b > 0 else None, a, b)
                    rows.append(dict(split=sp, seed=s, alpha=a, beta=b, lam=lam, risk=doc_rate(lam <= m_ev, DOCS[sp]), seg_risk=float((lam <= m_ev).mean()), defer=float(de.mean()), doc_defer=doc_rate(de, DOCS[sp])))
    df = pd.DataFrame(rows); df.to_csv(OUT / 'shift.csv', index=False)
    return df


def reliability(conf, correct, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1); out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 20:
            out.append(dict(bin_lo=lo, conf=float(conf[m].mean()), acc=float(correct[m].mean()), n=int(m.sum())))
    return out


def exp_calibration(seeds, server):
    rows, rel = [], []
    for s in seeds:
        for prec in ['fp32', 'int8']:
            name = f'dev_bigru_s{s}' + ('_int8' if prec == 'int8' else '')
            for cal in ['raw', 'TS']:
                t = Tier(name, T=1.0 if cal == 'raw' else 'fit')
                r = t.ev; m = r.prop
                rows.append(dict(model='device', seed=s, precision=prec, calib=cal, T=t.T,
                                 ece=rc.ece(r.conf[m], r.correct[m]), n_edits=int(m.sum()), edit_acc=float(r.correct[m].mean()),
                                 brier=float(((r.conf[m] - r.correct[m]) ** 2).mean())))
                if s == 0:
                    rel += [dict(model='device', precision=prec, calib=cal, **b) for b in reliability(r.conf[m], r.correct[m])]
    for cal in ['raw', 'TS']:
        t = Tier(server, T=1.0 if cal == 'raw' else 'fit'); r = t.ev; m = r.prop
        rows.append(dict(model='server', seed=0, precision='fp32', calib=cal, T=t.T, ece=rc.ece(r.conf[m], r.correct[m]),
                         n_edits=int(m.sum()), edit_acc=float(r.correct[m].mean()), brier=float(((r.conf[m] - r.correct[m]) ** 2).mean())))
        rel += [dict(model='server', precision='fp32', calib=cal, **b) for b in reliability(r.conf[m], r.correct[m])]
    # cross-precision transfer: lambda calibrated on FP32 confidences, deployed on INT8 confidences
    tr = []
    for s in seeds:
        f32 = Tier(f'dev_bigru_s{s}'); i8 = Tier(f'dev_bigru_s{s}_int8')
        for a in ALPHAS:
            lam32 = crc_lam(seg_m(f32.val)[IDX['C2']], a, doc=VDOC[IDX['C2']]); lam8 = crc_lam(seg_m(i8.val)[IDX['C2']], a, doc=VDOC[IDX['C2']])
            tr.append(dict(seed=s, alpha=a, lam_fp32=lam32, lam_int8=lam8,
                           risk_fp32cal_on_int8=doc_rate(lam32 <= seg_m(i8.ev), DOCS['test']), risk_int8cal_on_int8=doc_rate(lam8 <= seg_m(i8.ev), DOCS['test'])))
    pd.DataFrame(rows).to_csv(OUT / 'calibration.csv', index=False)
    pd.DataFrame(rel).to_csv(OUT / 'reliability.csv', index=False)
    pd.DataFrame(tr).to_csv(OUT / 'precision_transfer.csv', index=False)


def exp_ablation(seeds, server, a=HEAD_A, b=HEAD_B):
    """Ablation evaluated on the validation F documents (never used for thresholds); the test split is not used."""
    rows = []; F = IDX['F']; segs = [SEGS['val'][i] for i in F]; refs = [REFS['val'][i] for i in F]; dF = VDOC[F]
    pdir = W / '.cache' / ec.PRED_DIR
    mk = lambda n, T=None: Tier(n, ev_split='val', T=T)
    srv = mk(server); srv_ts = mk(server, 'fit')
    for s in seeds:
        variants = {
            'Full RC-Cascade': (mk(f'dev_bigru_s{s}_int8'), srv, True),
            '+ temperature scaling': (mk(f'dev_bigru_s{s}_int8', 'fit'), srv_ts, True),
            'w/o finite-sample correction': (mk(f'dev_bigru_s{s}_int8'), srv, False),
            'w/o deferral (device only)': (mk(f'dev_bigru_s{s}_int8'), None, True),
            'w/o INT8 (FP32 device)': (mk(f'dev_bigru_s{s}'), srv, True),
        }
        if (pdir / f'dev_linear_s{s}_int8.pkl').exists():
            variants['w/o BiGRU head (linear)'] = (mk(f'dev_linear_s{s}_int8'), srv, True)
        for name, (dev, sv, crc) in variants.items():
            tau, lam, de, m_ev = rc_cascade(dev, sv, a, b if sv is not None else 0.0, use_crc=crc)
            hyp = system_output(dev.ev, sv.ev if sv is not None else None, SEGS['val'], lam, de if sv is not None else None)
            rows.append(dict(variant=name, seed=s, tau=tau, lam=lam, **evaluate(segs, refs, [hyp[i] for i in F], doc=dF),
                             defer=float(de[F].mean()), word_risk=doc_rate(lam <= m_ev[F], dF)))
        dev = variants['Full RC-Cascade'][0]
        tau = crc_tau(dev.val.uncertainty()[IDX['C1']], b, doc=VDOC[IDX['C1']]); de = dev.ev.uncertainty() > tau
        hyp = system_output(dev.ev, srv.ev, SEGS['val'], 0.0, de)
        rows.append(dict(variant='w/o edit gate (lambda=0)', seed=s, tau=tau, lam=0.0, **evaluate(segs, refs, [hyp[i] for i in F], doc=dF),
                         defer=float(de[F].mean()), word_risk=doc_rate((0.0 <= cascade_m(dev.ev, srv.ev, de))[F], dF)))
        print('ablation done seed', s, flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / 'ablation.csv', index=False)
    return df


def exp_sensitivity(seeds, server, n_rep=200):
    """Calibration-set size and temperature sensitivity (device INT8, cascade at HEAD_B)."""
    srv = Tier(server); rows, trows = [], []
    for s in seeds:
        dev = Tier(f'dev_bigru_s{s}_int8')
        tau = crc_tau(dev.val.uncertainty()[IDX['C1']], HEAD_B, doc=VDOC[IDX['C1']])
        dv = dev.val.uncertainty() > tau; de = dev.ev.uncertainty() > tau
        mval = cascade_m(dev.val, srv.val, dv)[IDX['C2']]; mev = cascade_m(dev.ev, srv.ev, de)
        rng = np.random.default_rng(7 + s); d2 = VDOC[IDX['C2']]; ud = np.unique(d2)
        for n in [25, 50, 100, 200, 400, len(ud)]:
            for rep in range(n_rep if n < len(ud) else 1):
                sub = np.where(np.isin(d2, rng.choice(ud, size=n, replace=False)))[0]
                for a in [0.05, 0.10]:
                    lam = crc_lam(mval[sub], a, doc=d2[sub])
                    rows.append(dict(seed=s, n_cal=n, rep=rep, alpha=a, lam=lam, risk=doc_rate(lam <= mev, DOCS['test'])))
        if s == 0:
            for T in [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6]:
                d2 = Tier(f'dev_bigru_s{s}_int8', T=T); r = d2.ev; m = r.prop
                tau2, lam2, de2, m2 = rc_cascade(d2, srv, HEAD_A, HEAD_B)
                hyp = system_output(d2.ev, srv.ev, SEGS['test'], lam2, de2)
                trows.append(dict(T=T, ece=rc.ece(r.conf[m], r.correct[m]), lam=lam2, risk=doc_rate(lam2 <= m2, DOCS['test']),
                                  defer=float(de2.mean()), **evaluate(SEGS['test'], REFS['test'], hyp)))
    pd.DataFrame(rows).to_csv(OUT / 'ncal.csv', index=False)
    pd.DataFrame(trows).to_csv(OUT / 'temp_sens.csv', index=False)


def gold_groups(sp):
    """Gold edit type per word, aligned with Run word order."""
    return [[ec.tag_group(t) if t != 'K' else 'keep' for t in tg] for tg in TAGS[sp]]


def per_type_recall(run, lam, segs_gold_groups, defer=None, srv=None):
    """Recall of gold edits by type: a gold-edit word counts as recovered when the applied tag equals the gold tag."""
    out = {}
    def rec(r, mask_seg):
        ok = r.prop & (r.conf >= lam) & r.correct
        return ok, mask_seg[r.seg_of]
    ok_d, md = rec(run, ~defer if defer is not None else np.ones(len(run.n_pred), bool))
    ok = ok_d & md
    if srv is not None:
        ok_s, ms = rec(srv, defer)
        ok = ok | (ok_s & ms)
    gg = np.concatenate([np.array(x[:n], dtype=object) for x, n in zip(segs_gold_groups, run.n_pred)])
    for grp in ec.GROUPS:
        m = gg == grp
        out[grp] = float(ok[m].mean()) if m.any() else float('nan')
        out['n_' + grp] = int(m.sum())
    return out


def exp_pertype(seeds, server):
    gg = gold_groups('test'); srv = Tier(server); rows = []
    rows.append(dict(system='Server tagger (argmax)', seed=0, **per_type_recall(srv.ev, 0.0, gg)))
    for s in seeds:
        dev = Tier(f'dev_bigru_s{s}_int8')
        rows.append(dict(system='Device tagger (argmax)', seed=s, **per_type_recall(dev.ev, 0.0, gg)))
        for a in [0.05, HEAD_A]:
            tau, lam, de, _ = rc_cascade(dev, srv, a, HEAD_B)
            rows.append(dict(system=f'RC-Cascade (alpha={a})', seed=s, **per_type_recall(dev.ev, lam, gg, de, srv.ev)))
    pd.DataFrame(rows).to_csv(OUT / 'pertype.csv', index=False)


def exp_guarantee_vs_heuristic(seeds, server, n_rep=200, sizes=(50, 100, 200, 400, 800, None)):
    """CRC vs empirical (heuristic) thresholds: realised risk and how often a single calibration
    split exceeds the target, over exchangeable re-splits and calibration-set sizes."""
    srv = Tier(server); rows = []
    for s in seeds:
        dev = Tier(f'dev_bigru_s{s}_int8')
        sel = np.r_[IDX['C1'], IDX['C2']]
        u = np.concatenate([dev.val.uncertainty()[sel], dev.ev.uncertainty()])
        md = np.concatenate([seg_m(dev.val)[sel], seg_m(dev.ev)]); ms = np.concatenate([seg_m(srv.val)[sel], seg_m(srv.ev)])
        n1, n2full = len(IDX['C1']), len(IDX['C2']); N = len(u); rng = np.random.default_rng(500 + s)
        for n2 in sizes:
            n2 = n2full if n2 is None else n2
            for rep in range(n_rep):
                p = rng.permutation(N); c1, c2, te = p[:n1], p[n1:n1 + n2], p[n1 + n2:]
                for method in ['CRC', 'empirical']:
                    tau = (crc_tau if method == 'CRC' else emp_tau)(u[c1], HEAD_B); d = u > tau; m = np.where(d, ms, md)
                    for a in [0.05, 0.10]:
                        lam = (crc_lam if method == 'CRC' else emp_lam)(m[c2], a)
                        rows.append(dict(seed=s, n2=n2, rep=rep, method=method, alpha=a, risk=float((lam <= m[te]).mean()),
                                         defer=float(d[te].mean())))
        print('guarantee done seed', s, flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / 'guarantee_vs_heuristic.csv', index=False)
    return df


def exp_gector_rows(seeds):
    """Append GECToR-style baseline rows (INT8, argmax) to main_systems.csv."""
    segs, refs = SEGS['test'], REFS['test']; rows = []
    for s in seeds:
        gr = ec.Run(f'gector_mini_s{s}_int8', 'test', segs, [['K'] * len(x) for x in segs])
        rows.append(dict(system='GECToR-style tagger (argmax)', seed=s, **evaluate(segs, refs, doc=DOCS['test'], hyps=gr.outputs(segs, 0.0)), defer=0.0, offload=0.0))
    m = pd.read_csv(OUT / 'main_systems.csv'); m = m[m.system != 'GECToR-style tagger (argmax)']
    m = pd.concat([m, pd.DataFrame(rows)], ignore_index=True); m.to_csv(OUT / 'main_systems.csv', index=False)
    return pd.DataFrame(rows)


def system_hyps(seed, server, a=None, b=None, name=None):
    """Test hypotheses of a named system for one seed (used for subset scoring and statistics)."""
    segs = SEGS['test']
    if name == 'Device tagger (argmax)':
        return Tier(f'dev_bigru_s{seed}_int8').ev.outputs(segs, 0.0)
    if name == 'Server tagger (argmax)':
        return Tier(server).ev.outputs(segs, 0.0)
    if name == 'GECToR-style tagger (argmax)':
        return ec.Run(f'gector_mini_s{seed}_int8', 'test', segs, [['K'] * len(x) for x in segs]).outputs(segs, 0.0)
    if name == 'Fixed confidence gate':
        m = pd.read_csv(OUT / 'main_systems.csv'); lam = float(m[(m.system == name) & (m.seed == seed)].lam.iloc[0])
        return Tier(f'dev_bigru_s{seed}_int8').ev.outputs(segs, lam)
    if name == 'Heuristic cascade':
        d, s_ = Tier(f'dev_bigru_s{seed}_int8', T=1.0), Tier(server, T=1.0)
        tau, lam, de, _ = rc_cascade(d, s_, HEAD_A, HEAD_B, use_crc=False); return system_output(d.ev, s_.ev, segs, lam, de)
    d, s_ = Tier(f'dev_bigru_s{seed}_int8'), Tier(server)
    tau, lam, de, _ = rc_cascade(d, s_, a, b); return system_output(d.ev, s_.ev, segs, lam, de)


def exp_llm_subset(server, seed=0):
    """Score every system on the LLM subset (seed 0 models)."""
    import json
    sub = np.load(W / '.cache' / os.environ.get('LLM_SUBSET', 'llm_subset.npy')); L = [json.loads(l) for l in open(OUT / 'llm_outputs.jsonl')]
    out = {r['seg']: r for r in L}; sub = np.array([i for i in sub if int(i) in out])
    segs = [SEGS['test'][i] for i in sub]; refs = [REFS['test'][i] for i in sub]
    import re
    PUNCT_RE = re.compile(r'([\u060C\u061B\u061F.!?:;,"\u00AB\u00BB()\[\]])')
    def qalb_tok(words):
        # QALB text separates punctuation into tokens; apply the same preprocessing to free-form LLM output
        return PUNCT_RE.sub(r' \1 ', ' '.join(words)).split()
    rows = [dict(system='Prompted LLM (Qwen2.5-1.5B)', n_segments=len(sub), **evaluate(segs, refs, doc=DOCS['test'][sub], hyps=[qalb_tok(out[int(i)]['out']) for i in sub]),
                 latency_ms=float(np.median([out[int(i)]['ms'] for i in sub])))]
    for name in ['Device tagger (argmax)', 'Server tagger (argmax)', 'GECToR-style tagger (argmax)', 'Fixed confidence gate', 'Heuristic cascade']:
        h = system_hyps(seed, server, name=name)
        rows.append(dict(system=name, n_segments=len(sub), **evaluate(segs, refs, doc=DOCS['test'][sub], hyps=[h[i] for i in sub])))
    for a, b in [(0.05, 0.20), (0.10, 0.20), (0.20, 0.20)]:
        h = system_hyps(seed, server, a, b)
        rows.append(dict(system=f'RC-Cascade a={a:.2f} b={b:.2f}', n_segments=len(sub), **evaluate(segs, refs, doc=DOCS['test'][sub], hyps=[h[i] for i in sub])))
    df = pd.DataFrame(rows); df.to_csv(OUT / 'llm_subset_scores.csv', index=False); return df


def exp_stats(server, seed=0, n_boot=2000):
    """Paired bootstrap of F0.5 differences and exact McNemar on segment over-correction, RC-Cascade (0.10, 0.20) vs each baseline."""
    from scipy.stats import binomtest
    segs, refs = SEGS['test'], REFS['test']
    def per_seg(h):
        tp = np.zeros(len(segs)); fp = np.zeros(len(segs)); fn = np.zeros(len(segs)); oc = np.zeros(len(segs), bool)
        for k, (s, x, r) in enumerate(zip(segs, h, refs)):
            H, G = g.edits(s, x), g.edits(s, r); tp[k] = len(H & G); fp[k] = len(H - G); fn[k] = len(G - H)
            gs = {e[0] for e in G}; oc[k] = any(e[0] not in gs for e in H)
        return tp, fp, fn, oc
    def f05(tp, fp, fn):
        P = tp.sum() / max(1, tp.sum() + fp.sum()); R = tp.sum() / max(1, tp.sum() + fn.sum()); return 1.25 * P * R / (0.25 * P + R) if P + R else 0
    ours = per_seg(system_hyps(seed, server, HEAD_A, HEAD_B)); rng = np.random.default_rng(1)
    # cluster (document-level) bootstrap: resample documents, sum their edit counts
    D = DOCS['test']; ud, inv = np.unique(D, return_inverse=True)
    dsum = lambda v: np.bincount(inv, weights=v, minlength=len(ud))
    idx = rng.integers(0, len(ud), size=(n_boot, len(ud)))
    rows = []
    for key, name in [('Dev', 'Device tagger (argmax)'), ('Srv', 'Server tagger (argmax)'), ('Gec', 'GECToR-style tagger (argmax)'),
                      ('Fix', 'Fixed confidence gate'), ('Heur', 'Heuristic cascade')]:
        base = per_seg(system_hyps(seed, server, name=name))
        d0 = f05(*ours[:3]) - f05(*base[:3])
        O = [dsum(x) for x in ours[:3]]; B = [dsum(x) for x in base[:3]]
        bs = np.array([f05(O[0][i], O[1][i], O[2][i]) - f05(B[0][i], B[1][i], B[2][i]) for i in idx])
        p_boot = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
        b01 = int((ours[3] & ~base[3]).sum()); b10 = int((~ours[3] & base[3]).sum())
        p_mc = binomtest(min(b01, b10), b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
        rows.append(dict(key=key, baseline=name, dF=d0, ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), p_boot=p_boot,
                         oc_ours=ours[3].mean(), oc_base=base[3].mean(), n01=b01, n10=b10, p_mcnemar=p_mc))
    df = pd.DataFrame(rows)
    for col in ['p_boot', 'p_mcnemar']:  # Holm correction
        order = np.argsort(df[col].values); adj = np.empty(len(df)); run = 0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (len(df) - rank) * df[col].values[i])); adj[i] = run
        df[col + '_holm'] = adj
        df[col + '_fmt'] = ['$<$0.001' if x < 0.001 else f'{x:.3f}' for x in adj]
    df.to_csv(OUT / 'stats.csv', index=False); return df


# ================================================================== revision: document-level evaluation
def _pool(dev, srv):
    """Pooled calibration (C1+C2) and test segments with document ids (test ids offset to stay unique)."""
    sel = np.r_[IDX['C1'], IDX['C2']]
    off = VDOC.max() + 1
    doc = np.concatenate([VDOC[sel], DOCS['test'] + off])
    u = np.concatenate([dev.val.uncertainty()[sel], dev.ev.uncertainty()])
    md = np.concatenate([seg_m(dev.val)[sel], seg_m(dev.ev)])
    ms = np.concatenate([seg_m(srv.val)[sel], seg_m(srv.ev)])
    # keep segments of a document contiguous: sort by doc id, stable
    o = np.argsort(doc, kind='stable')
    return doc[o], u[o], md[o], ms[o]


def _doc_split(doc, n1_docs, n2_docs, rng):
    ud = rng.permutation(np.unique(doc))
    d1, d2, dt = ud[:n1_docs], ud[n1_docs:n1_docs + n2_docs], ud[n1_docs + n2_docs:]
    return [np.where(np.isin(doc, x))[0] for x in (d1, d2, dt)]


def exp_validity(seeds, server, n_rep=200, int8=True):
    """Exchangeable re-splits at the DOCUMENT level of the pooled calibration + test documents."""
    srv = Tier(server); rows = []
    n1 = len(np.unique(VDOC[IDX['C1']])); n2 = len(np.unique(VDOC[IDX['C2']]))
    for s in seeds:
        dev = Tier(f'dev_bigru_s{s}' + ('_int8' if int8 else ''))
        doc, u, md, ms = _pool(dev, srv); rng = np.random.default_rng(100 + s)
        for rep in range(n_rep):
            c1, c2, te = _doc_split(doc, n1, n2, rng)
            for b in BETAS + [0.0]:
                tau = crc_tau(u[c1], b, doc=doc[c1]) if b > 0 else 1.0
                d = u > tau; m = np.where(d, ms, md)
                for a in ALPHAS:
                    for meth, fn in [('CRC', crc_lam), ('RCPS', rcps_lam)]:
                        lam = fn(m[c2], a, doc=doc[c2])
                        rows.append(dict(seed=s, rep=rep, method=meth, alpha=a, beta=b, lam=lam, tau=tau,
                                         risk=doc_rate(lam <= m[te], doc[te]), seg_risk=float((lam <= m[te]).mean()),
                                         defer=doc_rate(d[te], doc[te])))
        print('validity done seed', s, flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / 'validity.csv', index=False)
    return df


def exp_guarantee_vs_heuristic(seeds, server, n_rep=200, sizes=(25, 50, 100, 200, 400, None)):
    """CRC vs RCPS vs empirical thresholds over document-level re-splits and calibration sizes (documents)."""
    srv = Tier(server); rows = []
    n1 = len(np.unique(VDOC[IDX['C1']])); n2full = len(np.unique(VDOC[IDX['C2']]))
    for s in seeds:
        dev = Tier(f'dev_bigru_s{s}_int8'); doc, u, md, ms = _pool(dev, srv); rng = np.random.default_rng(500 + s)
        for n2 in sizes:
            n2 = n2full if n2 is None else n2
            for rep in range(n_rep):
                c1, c2, te = _doc_split(doc, n1, n2, rng)
                for meth in ['CRC', 'RCPS', 'empirical']:
                    tau = (emp_tau if meth == 'empirical' else crc_tau)(u[c1], HEAD_B, doc=doc[c1]); d = u > tau; m = np.where(d, ms, md)
                    for a in [0.05, 0.10]:
                        lam = {'CRC': crc_lam, 'RCPS': rcps_lam, 'empirical': emp_lam}[meth](m[c2], a, doc=doc[c2])
                        rows.append(dict(seed=s, n2=n2, rep=rep, method=meth, alpha=a, risk=doc_rate(lam <= m[te], doc[te]),
                                         defer=doc_rate(d[te], doc[te])))
        print('guarantee done seed', s, flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / 'guarantee_vs_heuristic.csv', index=False)
    return df


_evaluate_seg = evaluate


def evaluate(segs, refs, hyps, extra=None, doc=None):
    """Segment-level corpus metrics plus the per-document over-correction rate (certified quantity)."""
    row = _evaluate_seg(segs, refs, hyps, extra)
    if doc is not None:
        oc = []
        for s, h, r in zip(segs, hyps, refs):
            H, G = g.edits(s, h), g.edits(s, r); gs = {e[0] for e in G}; oc.append(any(e[0] not in gs for e in H))
        row['doc_oc'] = doc_rate(np.array(oc), doc)
    return row


# ================================================================== revision 2: byte-weighted offload budget, document-level statistics
def seg_bytes(segs):
    return np.array([len(' '.join(s).encode()) for s in segs], float)


def doc_wrate(x, doc, w):
    """Per-document byte-weighted average of a 0/1 vector, then mean over documents."""
    num = doc_mean((np.asarray(x, float) * w)[:, None], doc); den = doc_mean(w[:, None], doc)
    return float((num / den).mean())


def crc_tau_bytes(u_cal, beta, doc, w):
    """Deferral threshold whose document-level loss is the share of the document's BYTES that is offloaded."""
    D = (u_cal[:, None] > TAUS[None, :]).astype(float) * w[:, None]
    D = doc_mean(D, doc) / doc_mean(w[:, None], doc)
    tau, _ = rc.crc_threshold(D, TAUS, beta)
    return tau


def rc_cascade_bytes(dev, srv, alpha, beta):
    c1 = IDX['C1']; w1 = seg_bytes([SEGS['val'][i] for i in c1])
    tau = crc_tau_bytes(dev.val.uncertainty()[c1], beta, VDOC[c1], w1)
    dv = dev.val.uncertainty() > tau; de = dev.ev.uncertainty() > tau
    m_val = cascade_m(dev.val, srv.val, dv); m_ev = cascade_m(dev.ev, srv.ev, de)
    lam = crc_lam(m_val[IDX['C2']], alpha, doc=VDOC[IDX['C2']])
    return tau, lam, de, m_ev


def exp_bytes(seeds, server, n_rep=200):
    """Byte-budget variant: test quality/risk/offload, and realized byte share over document-level re-splits."""
    srv = Tier(server); segs, refs = SEGS['test'], REFS['test']; wt = seg_bytes(segs); rows = []; vrows = []
    sel = np.r_[IDX['C1'], IDX['C2']]; wv = seg_bytes(SEGS['val'])
    for s in seeds:
        dev = Tier(f'dev_bigru_s{s}_int8')
        for a in [0.10, 0.20]:
            tau, lam, de, m_ev = rc_cascade_bytes(dev, srv, a, HEAD_B)
            hyp = system_output(dev.ev, srv.ev, segs, lam, de)
            rows.append(dict(system='RC-Cascade (byte budget)', seed=s, alpha=a, beta=HEAD_B, tau=tau, lam=lam,
                             **evaluate(segs, refs, doc=DOCS['test'], hyps=hyp), defer=de.mean(), doc_defer=doc_rate(de, DOCS['test']),
                             doc_bytes=doc_wrate(de, DOCS['test'], wt), offload=offload_bytes(segs, de)))
        # validity of the byte budget over document-level re-splits of pooled calibration + test
        off = VDOC.max() + 1; doc = np.concatenate([VDOC[sel], DOCS['test'] + off])
        u = np.concatenate([dev.val.uncertainty()[sel], dev.ev.uncertainty()]); w = np.concatenate([wv[sel], wt])
        o = np.argsort(doc, kind='stable'); doc, u, w = doc[o], u[o], w[o]
        n1 = len(np.unique(VDOC[IDX['C1']])); rng = np.random.default_rng(900 + s)
        for rep in range(n_rep):
            ud = rng.permutation(np.unique(doc)); c1 = np.where(np.isin(doc, ud[:n1]))[0]; te = np.where(np.isin(doc, ud[n1:]))[0]
            for b in [0.1, 0.2, 0.3]:
                t_b = crc_tau_bytes(u[c1], b, doc[c1], w[c1]); t_s = crc_tau(u[c1], b, doc=doc[c1])
                vrows.append(dict(seed=s, rep=rep, beta=b, bytes_bytebudget=doc_wrate(u[te] > t_b, doc[te], w[te]),
                                  bytes_segbudget=doc_wrate(u[te] > t_s, doc[te], w[te]), segs_segbudget=doc_rate(u[te] > t_s, doc[te])))
        print('bytes done seed', s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'byte_budget.csv', index=False); pd.DataFrame(vrows).to_csv(OUT / 'byte_validity.csv', index=False)
    return pd.DataFrame(rows), pd.DataFrame(vrows)


def exp_stats_doc(server, seeds=(0, 1, 2, 3, 4), n_boot=1000):
    """Document-level inference for every seed: cluster bootstrap of F0.5 and of the document OC rate, and a
    Wilcoxon signed-rank test on paired per-document OC rates. RC-Cascade (0.10, 0.20) vs baselines, and
    RC-Cascade (0.20, 0.20) vs the device tagger (quality-parity check)."""
    from scipy.stats import wilcoxon
    segs, refs = SEGS['test'], REFS['test']; D = DOCS['test']; ud, inv = np.unique(D, return_inverse=True)
    dsum = lambda v: np.bincount(inv, weights=v, minlength=len(ud)); nseg = dsum(np.ones(len(segs)))
    def per_doc(h):
        tp = np.zeros(len(segs)); fp = np.zeros(len(segs)); fn = np.zeros(len(segs)); oc = np.zeros(len(segs))
        for k, (s, x, r) in enumerate(zip(segs, h, refs)):
            H, G = g.edits(s, x), g.edits(s, r); tp[k] = len(H & G); fp[k] = len(H - G); fn[k] = len(G - H)
            gs = {e[0] for e in G}; oc[k] = any(e[0] not in gs for e in H)
        return dsum(tp), dsum(fp), dsum(fn), dsum(oc) / nseg
    def f05(tp, fp, fn):
        P = tp.sum() / max(1, tp.sum() + fp.sum()); R = tp.sum() / max(1, tp.sum() + fn.sum()); return 1.25 * P * R / (0.25 * P + R) if P + R else 0
    rows = []
    for s in seeds:
        rng = np.random.default_rng(10 + s); idx = rng.integers(0, len(ud), size=(n_boot, len(ud)))
        ours = {a: per_doc(system_hyps(s, server, a, HEAD_B)) for a in [HEAD_A, 0.20]}
        comps = [('Dev', 'Device tagger (argmax)', HEAD_A), ('DevHi', 'Device tagger (argmax)', 0.20), ('Srv', 'Server tagger (argmax)', HEAD_A),
                 ('Fix', 'Fixed confidence gate', HEAD_A), ('Heur', 'Heuristic cascade', HEAD_A)] + ([('Gec', 'GECToR-style tagger (argmax)', HEAD_A)] if s == 0 else [])
        cache = {}
        for key, name, a in comps:
            if name not in cache: cache[name] = per_doc(system_hyps(s, server, name=name))
            O, B = ours[a], cache[name]
            bf = np.array([f05(O[0][i], O[1][i], O[2][i]) - f05(B[0][i], B[1][i], B[2][i]) for i in idx])
            doc_d = O[3] - B[3]; bo = doc_d[idx].mean(1)
            nz = doc_d != 0; p_w = wilcoxon(O[3][nz], B[3][nz]).pvalue if nz.sum() > 0 else 1.0   # exact test for few differing documents; 1.0 only if identical
            rows.append(dict(seed=s, key=key, baseline=name, alpha=a, dF=f05(*O[:3]) - f05(*B[:3]), F_lo=np.percentile(bf, 2.5), F_hi=np.percentile(bf, 97.5),
                             p_F=min(1.0, 2 * min((bf <= 0).mean(), (bf >= 0).mean())), dOC=doc_d.mean(), OC_lo=np.percentile(bo, 2.5), OC_hi=np.percentile(bo, 97.5), p_wilcoxon=p_w))
        print('stats done seed', s, flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / 'stats_doc.csv', index=False); return df


def exp_oracle_server(seeds, alpha=0.20, betas=(0.1, 0.2, 0.3)):
    """Upper bound on what deferral can add: the server tier is replaced by the reference (an error-free server),
    thresholds fitted exactly as in RC-Cascade (its over-correction confidence is -1, i.e. it never over-corrects)."""
    segs, refs = SEGS['test'], REFS['test']; rows = []
    for s in seeds:
        dev = Tier(f'dev_bigru_s{s}_int8')
        for b in betas:
            c1 = IDX['C1']; tau = crc_tau(dev.val.uncertainty()[c1], b, doc=VDOC[c1])
            dv = dev.val.uncertainty() > tau; de = dev.ev.uncertainty() > tau
            m_val = np.where(dv, -1.0, seg_m(dev.val))
            lam = crc_lam(m_val[IDX['C2']], alpha, doc=VDOC[IDX['C2']])
            out_d = dev.ev.outputs(segs, lam); hyp = [r if d else o for o, r, d in zip(out_d, refs, de)]
            rows.append(dict(seed=s, alpha=alpha, beta=b, lam=lam, **evaluate(segs, refs, doc=DOCS['test'], hyps=hyp), defer=de.mean()))
        print('oracle server done seed', s, flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / 'oracle_server.csv', index=False); return df


# ---------------------------------------------------------------- revision 2: tighter (alpha, delta) bound, naive gate, adverse shift
def _hb_pvalue(rhat, alpha, n):
    """Hoeffding-Bentkus p-value for H0: risk > alpha, losses in [0,1] (Bates et al. 2021)."""
    from scipy.stats import binom
    r = min(rhat, alpha)
    def kl(a, b):
        a = np.clip(a, 1e-12, 1 - 1e-12); b = np.clip(b, 1e-12, 1 - 1e-12)
        return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))
    p_h = np.exp(-n * kl(r, alpha)); p_b = np.e * binom.cdf(np.ceil(n * rhat), n, alpha)
    return float(min(p_h, p_b))


def rcps_hb_lam(m_cal, alpha, doc=None, delta=0.1):
    """(alpha, delta) gate with the Hoeffding-Bentkus bound, scanned from the most conservative lambda downwards
    (fixed-sequence testing, valid because the loss is monotone)."""
    L = _dm((LAMS[None, :] <= m_cal[:, None]).astype(float), doc); n = L.shape[0]; Rh = L.mean(0)
    lam = LAMS[-1]
    for j in range(len(LAMS) - 1, -1, -1):
        if _hb_pvalue(Rh[j], alpha, n) <= delta: lam = LAMS[j]
        else: break
    return lam


def exp_revision2(seeds, server, n_rep=200, sizes=(25, 50, 100, 200, 400, None)):
    """(i) Hoeffding vs Hoeffding-Bentkus (alpha, delta) gates vs CRC over calibration sizes;
    (ii) a gate calibrated on device-only losses but deployed in the cascade; (iii) adverse shift:
    calibrate on the low-edit-rate half of the calibration documents, test on the L2 essays."""
    srv = Tier(server); rows, nrows, srows = [], [], []
    n1 = len(np.unique(VDOC[IDX['C1']])); n2full = len(np.unique(VDOC[IDX['C2']]))
    for s in seeds:
        dev = Tier(f'dev_bigru_s{s}_int8'); doc, u, md, ms = _pool(dev, srv); rng = np.random.default_rng(1300 + s)
        for n2 in sizes:
            n2 = n2full if n2 is None else n2
            for rep in range(n_rep if n2 < n2full else n_rep // 2):
                c1, c2, te = _doc_split(doc, n1, n2, rng)
                tau = crc_tau(u[c1], HEAD_B, doc=doc[c1]); d = u > tau; m = np.where(d, ms, md)
                for a in [0.05, 0.10, 0.20]:
                    for meth, fn in [('CRC', crc_lam), ('RCPS-H', rcps_lam), ('RCPS-HB', rcps_hb_lam)]:
                        lam = fn(m[c2], a, doc=doc[c2])
                        rows.append(dict(seed=s, n2=n2, rep=rep, method=meth, alpha=a, lam=lam, risk=doc_rate(lam <= m[te], doc[te])))
                    if n2 == n2full:  # naive: gate fitted on device-only losses, deployed in the cascade
                        lam_dev = crc_lam(md[c2], a, doc=doc[c2])
                        nrows.append(dict(seed=s, rep=rep, alpha=a, lam_naive=lam_dev, risk_naive=doc_rate(lam_dev <= m[te], doc[te]),
                                          lam_comp=crc_lam(m[c2], a, doc=doc[c2])))
        # adverse shift: calibration documents with below-median edit rate; test on L2 essays
        er = np.array([np.mean([t != 'K' for t in tg]) if len(tg) else 0 for tg in E['T']['val']])
        der = pd.Series(er).groupby(VDOC).mean()
        low = set(der[der <= der.median()].index)
        c1 = np.array([i for i in IDX['C1'] if VDOC[i] in low]); c2 = np.array([i for i in IDX['C2'] if VDOC[i] in low])
        dl = Tier(f'dev_bigru_s{s}_int8', ev_split='l2test'); sl = Tier(server, ev_split='l2test')
        tau = crc_tau(dev.val.uncertainty()[c1], HEAD_B, doc=VDOC[c1]); dv = dev.val.uncertainty() > tau; de = dl.ev.uncertainty() > tau
        mv = cascade_m(dev.val, srv.val, dv); me = cascade_m(dl.ev, sl.ev, de)
        for a in [0.05, 0.10, 0.20]:
            for meth, fn in [('CRC', crc_lam), ('RCPS-HB', rcps_hb_lam)]:
                lam = fn(mv[c2], a, doc=VDOC[c2]); srows.append(dict(seed=s, alpha=a, method=meth, lam=lam, risk_l2=doc_rate(lam <= me, DOCS['l2test'])))
        print('revision2 done seed', s, flush=True)
    for nm, r in [('rcps_compare', rows), ('naive_gate', nrows), ('adverse_shift', srows)]:
        pd.DataFrame(r).to_csv(OUT / f'{nm}.csv', index=False)
    return [pd.DataFrame(r) for r in (rows, nrows, srows)]


def exp_rcps_hb_rows(seeds, server):
    """Re-score the RCPS rows of the main comparison with the Hoeffding-Bentkus bound."""
    srv = Tier(server); segs, refs = SEGS['test'], REFS['test']; rows = []
    for s in seeds:
        dev = Tier(f'dev_bigru_s{s}_int8')
        for a in [0.05, HEAD_A]:
            tau, lam, de, m_ev = rc_cascade(dev, srv, a, HEAD_B, use_crc='rcps_hb')
            hyp = system_output(dev.ev, srv.ev, segs, lam, de)
            rows.append(dict(system='RC-Cascade (RCPS)', seed=s, alpha=a, beta=HEAD_B, tau=tau, lam=lam, **evaluate(segs, refs, doc=DOCS['test'], hyps=hyp),
                             defer=de.mean(), doc_defer=doc_rate(de, DOCS['test']), offload=offload_bytes(segs, de), word_risk=(lam <= m_ev).mean()))
        print('rcps-hb done seed', s, flush=True)
    m = pd.read_csv(OUT / 'main_systems.csv'); m = m[m.system != 'RC-Cascade (RCPS)']
    m = pd.concat([m, pd.DataFrame(rows)]); m.to_csv(OUT / 'main_systems.csv', index=False); return pd.DataFrame(rows)
