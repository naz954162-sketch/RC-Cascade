"""Experiments on the official QALB splits with the published SWEET pipeline as the server tier.

Usage (fresh kernel): exec(open('code/experiments_off.py').read())
Environment set here: PREP_EVAL=off/prep_eval.pkl, PRED_DIR=off/preds, EXP_OUT=exp_off.
Splits: val = QALB-2014 dev (F/C1/C2 by document), test = QALB-2014 test, test15 = QALB-2015 L1 test,
l2test = QALB-2015 L2 test. M2 = official NUS M2 scorer (Python 3 port in code/m2py3) at document level.
"""
import os, sys, subprocess, tempfile, pickle
os.environ.update(PREP_EVAL='off/prep_eval.pkl', PRED_DIR='off/preds', EXP_OUT=os.environ.get('EXP_OUT_OFF', 'exp_off'))
exec(open('code/experiments.py').read())
EVS = ['test', 'test15', 'l2test']
DOCF = pickle.load(open(W / '.cache' / 'off' / 'docs.pkl', 'rb'))


# ------------------------------------------------------------------ server tier: SWEET as a word-level Run
class SweetRun(ec.Run):
    def __init__(self, split, segs, gold_tags):
        d = pickle.load(open(W / '.cache' / 'off' / 'preds' / 'sweet_server.pkl', 'rb'))[split]
        self.name = 'sweet'; self.seg_len = np.array([len(s) for s in segs]); self.n_pred = self.seg_len.copy()
        self.seg_of = np.repeat(np.arange(len(segs)), self.n_pred); self.pos = np.concatenate([np.arange(n) for n in self.n_pred])
        self.ptag = np.array([t for r in d for t in r['tags']], dtype=object)
        self.conf = np.concatenate([np.asarray(r['conf'], float) for r in d]); self.pmax = self.conf.copy()
        self.gold = np.array([t for gt in gold_tags for t in gt], dtype=object); self.gold_keep = self.gold == 'K'
        self.prop = self.ptag != 'K'; self.correct = self.ptag == self.gold; self.T = 1.0
        self.group = np.array([ec.tag_group(t) if p else 'keep' for t, p in zip(self.ptag, self.prop)], dtype=object)
        assert len(self.ptag) == len(self.gold) == len(self.conf)

    def set_T(self, T):
        return self


def load(name, split, gold=None):
    gt = gold if gold is not None else TAGS[split]
    return SweetRun(split, SEGS[split], gt) if name == 'sweet' else ec.Run(name, split, SEGS[split], gt)


# ------------------------------------------------------------------ official M2 scoring at document level
def m2_score(split, hyps):
    """Join segment outputs into documents (segments partition each source document) and run the official M2 scorer."""
    docs = {}
    for d, h in zip(DOCS[split], hyps):
        docs.setdefault(d, []).extend(h)
    n = len(DOCF['src'][split]); lines = [' '.join(docs.get(i, DOCF['src'][split][i])) for i in range(n)]
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, encoding='utf8') as f:
        f.write('\n'.join(lines) + '\n'); fn = f.name
    env = dict(os.environ, PYTHONPATH=os.path.abspath('code/m2py3')); env.pop('PYTHONSAFEPATH', None)
    r = subprocess.run([sys.executable, 'code/m2py3/m2scorer.py', fn, DOCF['m2'][split]], capture_output=True, text=True, timeout=7200, env=env)
    os.unlink(fn); vals = {}
    for line in r.stdout.splitlines():
        k, _, v = line.partition(':')
        if v.strip():
            vals[k.strip()] = float(v)
    return dict(m2_P=vals.get('Precision'), m2_R=vals.get('Recall'), m2_F05=vals.get('F_0.5'))


# ------------------------------------------------------------------ tier-specific gates: per-segment loss for a (lam_d, lam_s) pair
def outputs2(dev_run, srv_run, segs, lam_d, lam_s, defer):
    out_d = dev_run.outputs(segs, lam_d)
    if srv_run is None:
        return out_d
    out_s = srv_run.outputs(segs, lam_s)
    return [s if d else o for o, s, d in zip(out_d, out_s, defer)]


GL = np.round(np.r_[np.arange(0.30, 1.0, 0.05), 1.01], 2)  # gate grid for the joint search


def pareto_stage1(dev, srv, tau):
    """Pareto Testing (Laufer-Goldshtein et al., ICLR 2023), stage 1: on the design documents F, estimate the
    document over-correction risk and the F0.5 of every tier-specific gate pair (lam_d, lam_s) and keep the
    Pareto front (low risk, high F0.5). Losses on C2 are stored for stage 2."""
    F, C2 = IDX['F'], IDX['C2']; dv = dev.val.uncertainty() > tau
    md, ms = seg_m(dev.val), seg_m(srv.val)
    segsF = [SEGS['val'][i] for i in F]; refsF = [REFS['val'][i] for i in F]
    OD = {l: dev.val.outputs(SEGS['val'], l) for l in GL}; OS = {l: srv.val.outputs(SEGS['val'], l) for l in GL}
    rows = []
    for ld in GL:
        for ls in GL:
            loss = np.where(dv, ls <= ms, ld <= md).astype(float)
            hyp = [OS[ls][i] if dv[i] else OD[ld][i] for i in F]
            rows.append(dict(ld=ld, ls=ls, riskF=doc_rate(loss[F], VDOC[F]), U=g.score(segsF, hyp, refsF)['F05'], lossC2=loss[C2]))
    rows.sort(key=lambda r: (r['riskF'], -r['U'])); front, best = [], -1
    for r in rows:
        if r['U'] > best:
            front.append(r); best = r['U']
    return front


def pareto_select(front, alpha, delta=0.1):
    """Stage 2: fixed-sequence Hoeffding-Bentkus tests on C2 documents, from the safest front member upwards;
    returns the valid pair with the highest stage-1 F0.5 (trivial gate if none is valid)."""
    C2 = IDX['C2']; n2 = len(np.unique(VDOC[C2])); valid = []
    for r in front:
        Rh = doc_mean(r['lossC2'][:, None], VDOC[C2]).mean()
        if _hb_pvalue(Rh, alpha, n2) <= delta:
            valid.append(r)
        else:
            break
    if not valid:
        return 1.01, 1.01, len(front), 0
    pick = max(valid, key=lambda r: r['U'])
    return pick['ld'], pick['ls'], len(front), len(valid)


# ------------------------------------------------------------------ main comparison on the official test sets
M2_ALL = {'test'}  # every system scored with M2 on QALB-2014 test; head systems on the other test sets
M2_HEAD = {'Device tagger (argmax)', 'Server SWEET (argmax)', 'Fixed confidence gate', 'RC-Cascade', 'RC-Cascade-PT'}


def m2_wanted(system, sp, a=None, b=None):
    """Official M2 for the key operating points (each call scores a whole test set, ~1 min on this CPU)."""
    if b is not None and not np.isclose(b, HEAD_B):
        return False
    key = {'Server SWEET (argmax)': True, 'Device tagger (argmax)': True, 'GECToR-style tagger (argmax)': sp == 'test',
           'Fixed confidence gate': sp == 'test', 'Heuristic cascade': sp == 'test',
           'RC-Cascade': a is not None and (np.isclose(a, 0.20) or (sp == 'test' and np.isclose(a, 0.10))),
           'RC-Cascade (RCPS-HB)': sp == 'test' and a is not None and a >= 0.10,
           'RC-Cascade-PT': sp == 'test' and a is not None and np.isclose(a, 0.20),
           'RC-Device (no deferral)': sp == 'test' and a is not None and np.isclose(a, 0.20)}
    return key.get(system, False)


def _row(system, sp, seed, hyp, segs, refs, m2, **kw):
    r = dict(system=system, split=sp, seed=seed, **evaluate(segs, refs, doc=DOCS[sp], hyps=hyp), **kw)
    if m2 and m2_wanted(system, sp, kw.get('alpha'), kw.get('beta')):
        r.update(m2_score(sp, hyp))
    return r


def exp_main_off(seeds, gector_seeds=(0,), splits=EVS, m2=True, alphas=(0.05, 0.10, 0.20), beta=HEAD_B, tag=''):
    rows = []
    for s in seeds:
        dev0 = Tier(f'dev_bigru_s{s}_int8'); srv0 = Tier('sweet')
        tau_s = crc_tau(dev0.val.uncertainty()[IDX['C1']], beta, doc=VDOC[IDX['C1']])
        front = pareto_stage1(dev0, srv0, tau_s)
        pts = {a: pareto_select(front, a) for a in alphas}
        # fixed gate tuned for F0.5 on F
        fs = [SEGS['val'][i] for i in IDX['F']]; fr = [REFS['val'][i] for i in IDX['F']]; best = (-1, 0)
        for lam in np.round(np.arange(0, 1.0001, 0.05), 2):
            h = dev0.val.outputs(SEGS['val'], lam); f = g.score(fs, [h[i] for i in IDX['F']], fr)['F05']
            best = max(best, (f, lam))
        for sp in splits:
            segs, refs = SEGS[sp], REFS[sp]
            dev = Tier(f'dev_bigru_s{s}_int8', ev_split=sp); srv = Tier('sweet', ev_split=sp)
            if s == seeds[0]:
                rows.append(_row('Server SWEET (argmax)', sp, 0, srv.ev.outputs(segs, 0.0), segs, refs, m2, defer=1.0, offload=1.0))
                for gs in gector_seeds:
                    gr = ec.Run(f'gector_mini_s{gs}_int8', sp, segs, [['K'] * len(x) for x in segs])
                    rows.append(_row('GECToR-style tagger (argmax)', sp, gs, gr.outputs(segs, 0.0), segs, refs, m2, defer=0.0, offload=0.0))
            rows.append(_row('Device tagger (argmax)', sp, s, dev.ev.outputs(segs, 0.0), segs, refs, m2, defer=0.0, offload=0.0))
            rows.append(_row('Fixed confidence gate', sp, s, dev.ev.outputs(segs, best[1]), segs, refs, m2, lam=best[1], defer=0.0, offload=0.0))
            tau, lam, de, m_ev = rc_cascade(dev, srv, HEAD_A, beta, use_crc=False)
            rows.append(_row('Heuristic cascade', sp, s, system_output(dev.ev, srv.ev, segs, lam, de), segs, refs, m2, alpha=HEAD_A, beta=beta, tau=tau, lam=lam,
                             defer=de.mean(), doc_defer=doc_rate(de, DOCS[sp]), offload=offload_bytes(segs, de)))
            for a in alphas:
                tau, lam, de, m_ev = rc_cascade(dev, srv, a, beta)
                rows.append(_row('RC-Cascade', sp, s, system_output(dev.ev, srv.ev, segs, lam, de), segs, refs, m2, alpha=a, beta=beta, tau=tau, lam=lam,
                                 defer=de.mean(), doc_defer=doc_rate(de, DOCS[sp]), offload=offload_bytes(segs, de)))
                tau, lam, de, m_ev = rc_cascade(dev, srv, a, beta, use_crc='rcps_hb')
                rows.append(_row('RC-Cascade (RCPS-HB)', sp, s, system_output(dev.ev, srv.ev, segs, lam, de), segs, refs, m2, alpha=a, beta=beta, tau=tau, lam=lam,
                                 defer=de.mean(), doc_defer=doc_rate(de, DOCS[sp]), offload=offload_bytes(segs, de)))
                ld, ls, nf, nv = pts[a]; de = dev.ev.uncertainty() > tau_s
                rows.append(_row('RC-Cascade-PT', sp, s, outputs2(dev.ev, srv.ev, segs, ld, ls, de), segs, refs, m2, alpha=a, beta=beta, tau=tau_s, lam=ld, lam_s=ls,
                                 n_front=nf, n_valid=nv, defer=de.mean(), doc_defer=doc_rate(de, DOCS[sp]), offload=offload_bytes(segs, de)))
                tau, lam, de, m_ev = rc_cascade(dev, None, a, 0.0)
                rows.append(_row('RC-Device (no deferral)', sp, s, dev.ev.outputs(segs, lam), segs, refs, m2, alpha=a, beta=0.0, lam=lam, defer=0.0, offload=0.0))
            for b in (0.1, 0.3, 0.5):  # offload budget sweep (segment budget) and byte budget at the head budget
                for a in (0.10, 0.20):
                    tau, lam, de, m_ev = rc_cascade(dev, srv, a, b)
                    rows.append(_row('RC-Cascade', sp, s, system_output(dev.ev, srv.ev, segs, lam, de), segs, refs, False, alpha=a, beta=b, tau=tau, lam=lam,
                                     defer=de.mean(), doc_defer=doc_rate(de, DOCS[sp]), offload=offload_bytes(segs, de)))
            for a in (0.10, 0.20):
                tau, lam, de, m_ev = rc_cascade_bytes(dev, srv, a, beta)
                rows.append(_row('RC-Cascade (byte budget)', sp, s, system_output(dev.ev, srv.ev, segs, lam, de), segs, refs, False, alpha=a, beta=beta,
                                 tau=tau, lam=lam, defer=de.mean(), doc_defer=doc_rate(de, DOCS[sp]), offload=offload_bytes(segs, de),
                                 doc_bytes=doc_wrate(de, DOCS[sp], seg_bytes(segs))))
            pd.DataFrame(rows).to_csv(OUT / f'main_off{tag}.csv', index=False)
            print('main_off seed', s, sp, 'rows', len(rows), flush=True)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ validity: re-split C2 and QALB-2014 test documents (F and C1 fixed)
def exp_validity_off(seeds, n_rep=200, alphas=(0.05, 0.10, 0.20), beta=HEAD_B, delta=0.1):
    rows = []
    for s in seeds:
        dev = Tier(f'dev_bigru_s{s}_int8', ev_split='test'); srv = Tier('sweet', ev_split='test')
        tau = crc_tau(dev.val.uncertainty()[IDX['C1']], beta, doc=VDOC[IDX['C1']])
        front = pareto_stage1(dev, srv, tau)
        C2 = IDX['C2']; off = VDOC.max() + 1
        doc = np.concatenate([VDOC[C2], DOCS['test'] + off])
        dv = np.concatenate([dev.val.uncertainty()[C2], dev.ev.uncertainty()]) > tau
        md = np.concatenate([seg_m(dev.val)[C2], seg_m(dev.ev)]); ms = np.concatenate([seg_m(srv.val)[C2], seg_m(srv.ev)])
        m = np.where(dv, ms, md)
        FL = [np.where(dv, r['ls'] <= ms, r['ld'] <= md).astype(float) for r in front]
        n2 = len(np.unique(VDOC[C2])); rng = np.random.default_rng(700 + s)
        for rep in range(n_rep):
            ud = rng.permutation(np.unique(doc)); c2 = np.where(np.isin(doc, ud[:n2]))[0]; te = np.where(np.isin(doc, ud[n2:]))[0]
            for a in alphas:
                for meth, fn in [('CRC', crc_lam), ('RCPS-HB', rcps_hb_lam)]:
                    lam = fn(m[c2], a, doc=doc[c2])
                    rows.append(dict(seed=s, rep=rep, method=meth, alpha=a, risk=doc_rate(lam <= m[te], doc[te])))
                valid = []
                for k, r in enumerate(front):
                    Rh = doc_mean(FL[k][c2][:, None], doc[c2]).mean()
                    if _hb_pvalue(Rh, a, n2) <= delta: valid.append(k)
                    else: break
                if valid:
                    k = max(valid, key=lambda j: front[j]['U']); risk = doc_rate(FL[k][te], doc[te])
                else:
                    risk = 0.0
                rows.append(dict(seed=s, rep=rep, method='PT', alpha=a, risk=risk, trivial=not valid))
        print('validity_off seed', s, flush=True)
        pd.DataFrame(rows).to_csv(OUT / 'validity_off.csv', index=False)
    return pd.DataFrame(rows)


_fit_T_orig = fit_T


def fit_T(run_val):
    """Temperature scaling applies to the device tagger only (the published server exposes probabilities, not logits)."""
    return 1.0 if isinstance(run_val, SweetRun) else _fit_T_orig(run_val)


def exp_m2_extra(seeds, splits=EVS, cfgs=((0.10, 0.5), (0.20, 0.5)), tag=''):
    """Official M2 for the larger offload budgets and for RC-Device (added after the main run)."""
    rows = []
    for s in seeds:
        for sp in splits:
            segs, refs = SEGS[sp], REFS[sp]
            dev = Tier(f'dev_bigru_s{s}_int8', ev_split=sp); srv = Tier('sweet', ev_split=sp)
            for a, b in cfgs:
                tau, lam, de, m_ev = rc_cascade(dev, srv, a, b)
                hyp = system_output(dev.ev, srv.ev, segs, lam, de)
                rows.append(dict(**_row('RC-Cascade', sp, s, hyp, segs, refs, False, alpha=a, beta=b, tau=tau, lam=lam,
                                 defer=de.mean(), doc_defer=doc_rate(de, DOCS[sp]), offload=offload_bytes(segs, de)), **m2_score(sp, hyp)))
            tau, lam, de, m_ev = rc_cascade(dev, None, 0.20, 0.0)
            hyp = dev.ev.outputs(segs, lam)
            rows.append(dict(**_row('RC-Device (no deferral)', sp, s, hyp, segs, refs, False, alpha=0.20, beta=0.0, lam=lam, defer=0.0, offload=0.0), **m2_score(sp, hyp)))
            pd.DataFrame(rows).to_csv(OUT / f'm2_extra{tag}.csv', index=False)
            print('m2 extra', s, sp, flush=True)
    return pd.DataFrame(rows)


def exp_grid_off(seeds, alphas=(0.05, 0.10, 0.15, 0.20), betas=(0.1, 0.2, 0.3, 0.4, 0.5), splits=('test',)):
    """Word-level (alpha, beta) grid on the official test set (no M2): heatmap and cost-quality curve."""
    rows = []
    for s in seeds:
        for sp in splits:
            segs, refs = SEGS[sp], REFS[sp]
            dev = Tier(f'dev_bigru_s{s}_int8', ev_split=sp); srv = Tier('sweet', ev_split=sp)
            for b in betas:
                for a in alphas:
                    tau, lam, de, m_ev = rc_cascade(dev, srv, a, b)
                    rows.append(_row('RC-Cascade', sp, s, system_output(dev.ev, srv.ev, segs, lam, de), segs, refs, False, alpha=a, beta=b,
                                     tau=tau, lam=lam, defer=de.mean(), offload=offload_bytes(segs, de)))
            for a in alphas:
                tau, lam, de, m_ev = rc_cascade(dev, None, a, 0.0)
                rows.append(_row('RC-Device (no deferral)', sp, s, dev.ev.outputs(segs, lam), segs, refs, False, alpha=a, beta=0.0, lam=lam, defer=0.0, offload=0.0))
        pd.DataFrame(rows).to_csv(OUT / 'grid_off.csv', index=False)
        print('grid seed', s, flush=True)
    return pd.DataFrame(rows)


def exp_gector_off(gs=0, splits=EVS):
    """GECToR-style baseline (B3) on the three official test sets; M2 on QALB-2014 test only."""
    rows = []
    for sp in splits:
        segs, refs = SEGS[sp], REFS[sp]
        gr = ec.Run(f'gector_mini_s{gs}_int8', sp, segs, [['K'] * len(x) for x in segs])
        rows.append(_row('GECToR-style tagger (argmax)', sp, gs, gr.outputs(segs, 0.0), segs, refs, True, defer=0.0, offload=0.0))
        pd.DataFrame(rows).to_csv(OUT / 'main_off_gector.csv', index=False)
        print('gector', sp, flush=True)
    return pd.DataFrame(rows)
