"""Official-split experiment CSVs (exp_off/) -> pgfplots .dat files (figures read only these). Never edit .dat by hand.

Usage: python make_figures_off.py <exp_off_dir> <out_dir>
"""
import sys, pathlib
import numpy as np, pandas as pd

EXP = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else 'exp')
OUT = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else '../paper/figures/data'); OUT.mkdir(parents=True, exist_ok=True)
HEAD_A, HEAD_B = 0.10, 0.20


def w(df, name):
    df.to_csv(OUT / f'{name}.dat', sep=' ', index=False, float_format='%.6g')


def box(x):
    q = np.percentile(x, [5, 25, 50, 75, 95])
    return dict(lw=q[0], lq=q[1], med=q[2], uq=q[3], uw=q[4], mean=float(np.mean(x)))


# F2 reliability
rel = pd.read_csv(EXP / 'reliability.csv')
for (mdl, prec, cal), d in rel.groupby(['model', 'precision', 'calib']):
    w(d[['conf', 'acc', 'n']], f'rel_{mdl}_{prec}_{cal}')

# F3 ECE bars (mean, std over seeds)
cal = pd.read_csv(EXP / 'calibration.csv')
e = cal.groupby(['model', 'precision', 'calib']).ece.agg(['mean', 'std']).reset_index().fillna(0)
rows = []
for (mdl, prec), d in e.groupby(['model', 'precision'], sort=False):
    d = d.set_index('calib')
    rows.append(dict(group={'device': 'Device', 'server': 'Server'}[mdl] + '~' + prec.upper(),
                     raw=d.loc['raw', 'mean'], raw_sd=d.loc['raw', 'std'], ts=d.loc['TS', 'mean'], ts_sd=d.loc['TS', 'std']))
eb = pd.DataFrame(rows); eb['x'] = range(len(eb)); w(eb, 'ece_bars')

# F4/F5 validity boxes: CRC over re-splits of C2 and QALB-2014 test documents (validity_off.csv)
vo = pd.read_csv(EXP / 'validity_off.csv')
v = vo[vo.method == 'CRC']
rows = [dict(alpha=a, **box(d.risk)) for a, d in v.groupby('alpha')]
w(pd.DataFrame(rows), 'validity_risk')
v_all = pd.read_csv(EXP / 'validity.csv'); vd = v_all[v_all.method == 'CRC'] if 'method' in v_all else v_all
rows = [dict(beta=b, **box(d.defer)) for b, d in vd[(vd.beta > 0) & np.isclose(vd.alpha, HEAD_A)].groupby('beta')]
w(pd.DataFrame(rows), 'validity_defer')
viol = v.assign(above=lambda d: d.risk > d.alpha).groupby('alpha').above.mean().rename('frac_above').reset_index()
w(viol, 'validity_frac_above')
rows = []
for a, d in vo.groupby('alpha'):
    r = dict(alpha=a)
    for meth, k in [('CRC', 'crc'), ('RCPS-HB', 'rcps'), ('PT', 'pt')]:
        dd = d[d.method == meth]; r[k + '_mean'] = dd.risk.mean(); r[k + '_above'] = (dd.risk > a).mean(); r[k + '_p95'] = np.percentile(dd.risk, 95)
    rows.append(r)
w(pd.DataFrame(rows), 'viol_methods')

# F6 shift: exchangeable mean vs fixed test vs L2
sh = pd.read_csv(EXP / 'shift.csv')
ex = v.groupby('alpha').risk.agg(['mean', 'std']).reset_index().rename(columns={'mean': 'exch', 'std': 'exch_sd'})
for sp in ['test', 'test15', 'l2test']:
    d = sh[(sh.split == sp) & np.isclose(sh.beta, HEAD_B)].groupby('alpha').risk.agg(['mean', 'std']).reset_index()
    ex = ex.merge(d.rename(columns={'mean': sp, 'std': sp + '_sd'}), on='alpha')
w(ex.fillna(0), 'shift_risk')

# F7/F8/F13 from main systems
m = pd.read_csv(EXP / 'main_off.csv'); m = m[m.split == 'test'].replace({'Server SWEET (argmax)': 'Server tagger (argmax)'})
m = m[m.system != 'RC-Cascade (byte budget)']
m = m.assign(oc=m.doc_oc)
agg = m.groupby(['system', 'alpha', 'beta'], dropna=False)[['F05', 'P', 'R', 'oc', 'defer', 'offload']].agg(['mean', 'std']).reset_index()
agg.columns = ['_'.join(c).strip('_') for c in agg.columns]
for b in sorted(m.beta.dropna().unique()):
    d = agg[(agg.system == 'RC-Cascade') & (agg.beta == b)].sort_values('alpha')
    if len(d):
        w(d[['alpha', 'F05_mean', 'F05_std', 'oc_mean', 'defer_mean', 'P_mean', 'R_mean']], f'pareto_rc_b{int(round(b*100)):02d}')
d = agg[agg.system == 'RC-Device (no deferral)'].sort_values('alpha')
w(d[['alpha', 'F05_mean', 'F05_std', 'oc_mean', 'P_mean', 'R_mean']], 'pareto_rcdev')
BASEF = {'Device tagger (argmax)': 'base_device', 'Server tagger (argmax)': 'base_server', 'GECToR-style tagger (argmax)': 'base_gector',
         'Fixed confidence gate': 'base_fixed', 'Heuristic cascade': 'base_heur'}
for sysname, fn in BASEF.items():
    d = agg[agg.system == sysname]
    if len(d):
        w(d[['F05_mean', 'oc_mean', 'defer_mean']], fn)
# cost-quality and heatmap from the full word-level (alpha, beta) grid (grid_off.csv)
gr = pd.read_csv(EXP / 'grid_off.csv')
ga = gr.groupby(['system', 'alpha', 'beta'])[['F05', 'doc_oc', 'defer']].mean().reset_index()
rc_, dv_ = ga[ga.system == 'RC-Cascade'], ga[ga.system == 'RC-Device (no deferral)']
rows = []
for b in [0.0] + sorted(rc_.beta.unique()):
    src = dv_ if b == 0.0 else rc_[np.isclose(rc_.beta, b)]
    r10 = src[np.isclose(src.alpha, 0.10)]; r20 = src[np.isclose(src.alpha, 0.20)]
    rows.append(dict(beta=b, defer=float(r10.defer.iloc[0]) if b > 0 else 0.0, F05_a10=float(r10.F05.iloc[0]), F05_a20=float(r20.F05.iloc[0])))
w(pd.DataFrame(rows), 'cost_quality')
ref_ = agg[agg.system.isin(['Device tagger (argmax)', 'Server tagger (argmax)'])]
w(pd.DataFrame(dict(defer=ref_.defer_mean, F05=ref_.F05_mean)), 'cost_ref')
w(rc_.rename(columns={'F05': 'F05_mean', 'defer': 'defer_mean', 'doc_oc': 'oc_mean'}).sort_values(['beta', 'alpha'])[['alpha', 'beta', 'F05_mean', 'defer_mean', 'oc_mean']], 'heat_f05')

# F9/F10/F11 latency
lat_p = EXP / 'latency.csv'
if lat_p.exists():
    lat = pd.read_csv(lat_p)
    rows = []
    for (n, rt), d in lat.groupby(['name', 'runtime']):
        rows.append(dict(name=n, runtime=rt, **box(d.ms), p95=float(np.percentile(d.ms, 95))))
    lb = pd.DataFrame(rows)
    LBL = {('device', 'torch_fp32'): 'Dev.~PyTorch~FP32', ('device', 'ort_fp32'): 'Dev.~ORT~FP32', ('device', 'ort_int8'): 'Dev.~ORT~INT8',
           ('device_linear', 'ort_int8'): 'Dev.~linear~INT8', ('server', 'torch_fp32'): 'SWEET~server~FP32'}
    lb['label'] = [LBL.get((a, b), '') for a, b in zip(lb.name, lb.runtime)]
    lb = lb[lb.label != ''].reset_index(drop=True); lb['x'] = range(len(lb))
    lb['ep'] = lb.p95 - lb.med; lb['em'] = lb.med - lb.lw
    w(lb, 'latency_box')
    # latency vs length (median per word-count bin)
    lat['bin'] = pd.cut(lat.n_words, [0, 10, 20, 30, 45, 60, 200], labels=[5, 15, 25, 37, 52, 80]).astype(float)
    for (n, rt), d in lat.groupby(['name', 'runtime']):
        q = d.groupby('bin').ms.median().reset_index()
        w(q, f'scal_{n}_{rt}')
    # expected latency vs RTT, eq. (latency): E[t] = t_d + pi*(RTT + t_s)
    med = lat.groupby(['name', 'runtime']).ms.median()
    td = med.get(('device', 'ort_int8')); ts = med.get(('server', 'torch_fp32'))
    if td is not None and ts is not None:
        dfr = m[(m.system == 'RC-Cascade') & np.isclose(m.alpha, HEAD_A)].groupby('beta').defer.mean()
        rtt = np.array([10, 20, 50, 100, 150, 200, 300])
        cols = dict(rtt=rtt, device=np.full(len(rtt), td), server=ts + rtt)
        for b, pi in dfr.items():
            cols[f'rc_b{int(round(b*100)):02d}'] = td + pi * (rtt + ts)
        w(pd.DataFrame(cols), 'latency_rtt')

# F12 ablation
ab_p = EXP / 'ablation.csv'
if ab_p.exists():
    ab = pd.read_csv(ab_p)
    full = ab[ab.variant == 'Full RC-Cascade'].set_index('seed')
    rows = []
    for vname, d in ab.groupby('variant', sort=False):
        d = d.set_index('seed')
        dF = (d.F05 - full.F05.reindex(d.index)) * 100; dR = (d.word_risk - full.word_risk.reindex(d.index)) * 100
        rows.append(dict(variant=vname, dF=dF.mean(), dF_sd=dF.std(), dR=dR.mean(), dR_sd=dR.std(), defer=d.defer.mean()))
    a = pd.DataFrame(rows); a = a[a.variant != 'Full RC-Cascade'].reset_index(drop=True); a['x'] = range(len(a))
    a['variant'] = a.variant.str.replace('(lambda=0)', '($\\lambda$=0)', regex=False).str.replace(' ', '~')
    w(a.fillna(0), 'ablation_delta')

# F14 n_cal
gh = pd.read_csv(EXP / 'guarantee_vs_heuristic.csv'); rcp = pd.read_csv(EXP / 'rcps_compare.csv')
src = {'crc': gh[gh.method == 'CRC'], 'rcps': rcp[rcp.method == 'RCPS-HB'], 'emp': gh[gh.method == 'empirical']}
for k, dd in src.items():
    for a, d in dd.groupby('alpha'):
        q = d.groupby('n2').risk.agg(['mean', 'std', lambda x: np.percentile(x, 95), lambda x: (x > a).mean()]).reset_index()
        q.columns = ['n_cal', 'mean', 'std', 'p95', 'frac_above']
        w(q.fillna(0), f'ncal_{k}_a{int(round(a*100)):02d}')

# F15 per-type radar
pt_p = EXP / 'pertype.csv'
if pt_p.exists():
    pt = pd.read_csv(pt_p).groupby('system')[['punct', 'delete', 'morph', 'replace']].mean().reset_index()
    order = ['Device tagger (argmax)', 'RC-Cascade (alpha=0.05)', 'RC-Cascade (alpha=0.1)', 'Server tagger (argmax)']
    pt = pt.set_index('system').loc[[o for o in order if o in set(pt.system)]].reset_index()
    pt['system'] = pt.system.str.replace('alpha=0.1)', 'alpha=0.10)').str.replace('alpha=', '$\\alpha$=').str.replace(' ', '~')
    w(pt, 'pertype')
    # long form for grouped bars: one row per error type, one column per system
    lt = pt.set_index('system')[['punct', 'delete', 'morph', 'replace']].T.reset_index().rename(columns={'index': 'etype'})
    lt.columns = ['etype'] + [f's{i}' for i in range(len(lt.columns) - 1)]; lt['x'] = range(len(lt))
    w(lt, 'pertype_bars')
print('figure data written to', OUT)
