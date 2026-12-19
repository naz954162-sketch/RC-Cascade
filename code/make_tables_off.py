"""Official-split experiment CSVs (exp_off/) -> LaTeX table bodies and number macros (paper/generated/).

Usage: python make_tables_off.py <results_dir> <paper_dir>
Never type numbers by hand: every macro and table cell below is read from a CSV written by the experiment code.
Rows of the related-work tables are sorted by ascending reference number, read from <paper_dir>/main.aux.
"""
import sys, re, json, pathlib
import numpy as np, pandas as pd

R = pathlib.Path(sys.argv[1]); PAPER = pathlib.Path(sys.argv[2])
EXP = R / 'exp_off'; DATA = R / 'data'; AUD = R / 'audit'
GEN = PAPER / 'generated'; GEN.mkdir(exist_ok=True)
HEAD_A, HEAD_B = 0.10, 0.20
ledger = []


def refnum():
    aux = PAPER / 'main.aux'
    return {k: int(n) for k, n in re.findall(r'\\bibcite\{([^}]+)\}\{\{?(\d+)\}', aux.read_text())} if aux.exists() else {}


RN = refnum()


def macro(name, value, src):
    ledger.append(dict(macro=name, value=value, source=src))
    return f'\\newcommand{{\\{name}}}{{{value}}}\n'


def pm(mean, sd, k=1, scale=100):
    if sd is None or (isinstance(sd, float) and np.isnan(sd)):
        return f'{mean*scale:.{k}f}'
    return f'{mean*scale:.{k}f}$\\pm${sd*scale:.{k}f}'


f3 = lambda x: f'{x:.3f}'
p1 = lambda x: f'{100*x:.1f}'
thou = lambda x: f'{int(x):,}'.replace(',', '{,}')
rd = lambda name: pd.read_csv(EXP / name) if (EXP / name).exists() else None
N = ''

# ------------------------------------------------------------------ data, environment, cost
ds = pd.read_csv(DATA / 'off_data_stats.csv').set_index('split')
orc = pd.read_csv(DATA / 'off_oracle_tag_bound.csv').set_index('split')
meta = json.load(open(DATA / 'off_tag_inventory_meta.json'))
for sp, key in [('train', 'Train'), ('val', 'Val'), ('test', 'Test'), ('test15', 'TestFifteen'), ('l2test', 'Ltwo')]:
    N += macro('nDoc' + key, thou(ds.loc[sp, 'docs']), 'off_data_stats.csv')
    N += macro('n' + key + 'Seg', thou(ds.loc[sp, 'segments']), 'off_data_stats.csv')
    N += macro('er' + key, p1(ds.loc[sp, 'edit_rate']), 'off_data_stats.csv')
for sp, key in [('test', 'Test'), ('test15', 'TestFifteen'), ('l2test', 'Ltwo')]:
    N += macro('oracle' + key, f3(orc.loc[sp, 'F05']), 'off_oracle_tag_bound.csv')
N += macro('nTags', thou(meta['n_tags']), 'off_tag_inventory_meta.json')
sw = {k.strip().lower(): float(v) for k, v in re.findall(r'^([A-Za-z_.0-9 ]+?)\s*:\s*([0-9.]+)\s*$', (EXP / 'sweet_test14_docs_m2.txt').read_text(), re.M)}
N += macro('sweetDocFF', f"{100*sw['f_0.5']:.1f}", 'sweet_test14_docs_m2.txt')
tl = pd.read_csv(R / 'logs' / 'off_train_log.csv').drop_duplicates('name', keep='last').set_index('name')
N += macro('devTrainMin', f"{tl.loc[[n for n in tl.index if n.startswith('dev_bigru')],'train_sec'].mean()/60:.0f}", 'off_train_log.csv')
N += macro('nDevSeeds', str(sum(n.startswith('dev_bigru') for n in tl.index)), 'off_train_log.csv')
env = json.load(open(EXP / 'env.json')) if (EXP / 'env.json').exists() else {}
for k in ['pyver', 'torchver', 'hfver', 'ortver']:
    if k in env:
        N += macro(k, env[k], 'env.json')
size = rd('model_size.csv'); lat = rd('latency.csv'); med = p95 = None
if size is not None:
    size = size.set_index('name')
    N += macro('devIntMB', f"{size.loc['dev_bigru_s0','int8_MB']:.1f}", 'model_size.csv')
    N += macro('devFpMB', f"{size.loc['dev_bigru_s0','fp32_MB']:.1f}", 'model_size.csv')
    N += macro('devParams', f"{size.loc['dev_bigru_s0','params_M']:.1f}", 'model_size.csv')
    N += macro('srvParams', f"{size.loc['sweet_server','params_M']:.0f}", 'model_size.csv')
    N += macro('srvMB', f"{size.loc['sweet_server','fp32_MB']:.0f}", 'model_size.csv')
if lat is not None:
    med = lat.groupby(['name', 'runtime']).ms.median(); p95 = lat.groupby(['name', 'runtime']).ms.quantile(0.95)
    N += macro('devLatMs', f"{med[('device','ort_int8')]:.2f}", 'latency.csv')
    N += macro('devLatPns', f"{p95[('device','ort_int8')]:.2f}", 'latency.csv')
    N += macro('devLatFp', f"{med[('device','ort_fp32')]:.2f}", 'latency.csv')
    N += macro('devLatTorch', f"{med[('device','torch_fp32')]:.2f}", 'latency.csv')
    N += macro('linLatMs', f"{med[('device_linear','ort_int8')]:.2f}", 'latency.csv')
    N += macro('srvLatMs', f"{med[('server','torch_fp32')]:.0f}", 'latency.csv')
    N += macro('srvLatPns', f"{p95[('server','torch_fp32')]:.0f}", 'latency.csv')
    N += macro('speedupOrt', f"{med[('device','ort_fp32')]/med[('device','ort_int8')]:.1f}", 'latency.csv')
    N += macro('speedupTorch', f"{med[('device','torch_fp32')]/med[('device','ort_int8')]:.1f}", 'latency.csv')
    N += macro('speedupSrv', f"{med[('server','torch_fp32')]/med[('device','ort_int8')]:.0f}", 'latency.csv')

# ------------------------------------------------------------------ system footprint (stand-alone device runtime, SWEET server) and offload payload
fp = rd('footprint.csv'); plo = rd('payload.csv')
if fp is not None:
    fp = fp.set_index('model')
    g = lambda m, c: fp.loc[m, c]
    N += macro('fpRtRss', f"{g('onnxruntime+tokenizer','rss_after_load_MB'):.0f}", 'footprint.csv')
    N += macro('fpDevRss', f"{g('dev_bigru_s0_int8','rss_after_load_MB'):.0f}", 'footprint.csv')
    N += macro('fpDevPeak', f"{g('dev_bigru_s0_int8','peak_rss_MB'):.0f}", 'footprint.csv')
    N += macro('fpDevCold', f"{g('dev_bigru_s0_int8','cold_start_s'):.2f}", 'footprint.csv')
    N += macro('fpDevModel', f"{g('dev_bigru_s0_int8','rss_after_load_MB')-g('onnxruntime+tokenizer','rss_after_load_MB'):.0f}", 'footprint.csv')
    N += macro('fpFpModel', f"{g('dev_bigru_s0','rss_after_load_MB')-g('onnxruntime+tokenizer','rss_after_load_MB'):.0f}", 'footprint.csv')
    N += macro('fpDevPfifty', f"{g('dev_bigru_s0_int8','p50_ms'):.2f}", 'footprint.csv')
    N += macro('fpDevPns', f"{g('dev_bigru_s0_int8','p95_ms'):.2f}", 'footprint.csv')
    N += macro('fpSrvRss', f"{g('sweet','rss_after_load_MB'):.0f}", 'footprint.csv')
    N += macro('fpSrvPeak', f"{g('sweet','peak_rss_MB'):.0f}", 'footprint.csv')
    N += macro('fpSrvCold', f"{g('sweet','cold_start_s'):.1f}", 'footprint.csv')
    N += macro('fpPeakRatio', f"{g('sweet','peak_rss_MB')/g('dev_bigru_s0_int8','peak_rss_MB'):.0f}", 'footprint.csv')
    sz = pd.read_csv(EXP / 'model_size.csv').set_index('name')
    FR = [('onnxruntime+tokenizer', 'Device runtime only (no model)', '--', 1), ('dev_bigru_s0_int8', 'Device, INT8, BiGRU head (deployed)', sz.loc['dev_bigru_s0', 'int8_MB'], 1),
          ('dev_linear_s0_int8', 'Device, INT8, linear head', sz.loc['dev_linear_s0', 'int8_MB'], 1), ('dev_bigru_s0', 'Device, FP32, BiGRU head', sz.loc['dev_bigru_s0', 'fp32_MB'], 1),
          ('sweet', 'Server, SWEET, PyTorch FP32', sz.loc['sweet_server', 'fp32_MB'], 2)]
    F = ['\\begin{table*}[t]\n\\centering\n\\caption{Memory and start-up footprint of the two tiers (one process per configuration).}\\label{tab:footprint}\n\\footnotesize\n',
         '\\begin{tabular}{@{}l c c c c c@{}}\n\\toprule\n',
         'Configuration & Threads & Model file (MB) & Resident after load (MB) & Peak resident (MB) & Cold start (s) \\\\\n\\midrule\n']
    for m, lab, mb, th in FR:
        mbs = mb if isinstance(mb, str) else f'{mb:.1f}'
        lt = '--' if pd.isna(g(m, 'p50_ms')) else f"{g(m,'p50_ms'):.2f} / {g(m,'p95_ms'):.2f}"
        F.append(f"{lab} & {th} & {mbs} & {g(m,'rss_after_load_MB'):.0f} & {g(m,'peak_rss_MB'):.0f} & {g(m,'cold_start_s'):.2f} \\\\\n")
    F.append('\\bottomrule\n\\end{tabular}\n\\end{table*}\n')
    open(GEN / 'tab_footprint.tex', 'w').write(''.join(F))
if plo is not None:
    t = plo[plo.split == 'test']
    N += macro('plTextMed', f"{t.text_bytes.median():.0f}", 'payload.csv'); N += macro('plReqMed', f"{t.request_bytes.median():.0f}", 'payload.csv')
    N += macro('plRespMed', f"{t.response_bytes.median():.0f}", 'payload.csv'); N += macro('plReqPns', f"{t.request_bytes.quantile(0.95):.0f}", 'payload.csv')
    N += macro('plReqMedLt', f"{plo[plo.split=='l2test'].request_bytes.median():.0f}", 'payload.csv')

# ------------------------------------------------------------------ main comparison (all three official test sets)
mo = pd.read_csv(EXP / 'main_off.csv')
_mx = sorted(EXP.glob('m2_extra*.csv'))
mx = pd.concat([pd.read_csv(f) for f in _mx]) if _mx else None
SRV, DEV, GEC = 'Server SWEET (argmax)', 'Device tagger (argmax)', 'GECToR-style tagger (argmax)'


def sel(name, sp='test', a=None, b=None, src=None):
    d = (mo if src is None else src)
    d = d[(d.system == name) & (d.split == sp)]
    if a is not None: d = d[np.isclose(d.alpha, a)]
    if b is not None: d = d[np.isclose(d.beta, b)]
    return d


def mean(name, col, sp='test', a=None, b=None):
    d = sel(name, sp, a, b)
    if col.startswith('m2') and (not len(d) or d[col].isna().all()) and mx is not None:
        d = sel(name, sp, a, b, mx)
    if col not in d:
        return (np.nan, np.nan, 0)
    d = d[col].dropna()
    return (d.mean(), d.std() if len(d) > 1 else np.nan, len(d)) if len(d) else (np.nan, np.nan, 0)


SPK = [('test', ''), ('test15', 'Ff'), ('l2test', 'Lt')]
for sp, sk in SPK:
    for nm, key in [(DEV, 'DevArg'), (SRV, 'SrvArg'), ('Fixed confidence gate', 'Fix'), (GEC, 'Gec')]:
        if not len(sel(nm, sp)):
            continue
        N += macro('f' + key + sk, f3(mean(nm, 'F05', sp)[0]), 'main_off.csv')
        N += macro('oc' + key + sk, p1(mean(nm, 'doc_oc', sp)[0]), 'main_off.csv')
        N += macro('p' + key + sk, f3(mean(nm, 'P', sp)[0]), 'main_off.csv')
        v = mean(nm, 'm2_F05', sp)[0]
        if not np.isnan(v):
            N += macro('mF' + key + sk, f'{100*v:.1f}', 'main_off.csv')
            N += macro('mP' + key + sk, f"{100*mean(nm,'m2_P',sp)[0]:.1f}", 'main_off.csv')
            N += macro('mR' + key + sk, f"{100*mean(nm,'m2_R',sp)[0]:.1f}", 'main_off.csv')
    for a, b, key in [(0.05, 0.20, 'Lo'), (0.10, 0.20, 'Head'), (0.20, 0.20, 'Hi'), (0.20, 0.10, 'HiA'), (0.20, 0.30, 'HiB'),
                      (0.20, 0.50, 'HiC'), (0.10, 0.50, 'HeadC'), (0.10, 0.30, 'HeadB')]:
        if not len(sel('RC-Cascade', sp, a, b)):
            continue
        for col, mk, fmt in [('F05', 'fRC', f3), ('doc_oc', 'ocRC', p1), ('P', 'pRC', f3), ('R', 'rRC', f3), ('defer', 'dRC', p1),
                             ('offload', 'offRC', p1), ('doc_defer', 'ddRC', p1)]:
            N += macro(mk + key + sk, fmt(mean('RC-Cascade', col, sp, a, b)[0]), 'main_off.csv')
        v = mean('RC-Cascade', 'm2_F05', sp, a, b)[0]
        if not np.isnan(v):
            N += macro('mFRC' + key + sk, f'{100*v:.1f}', 'main_off.csv / m2_extra.csv')
            N += macro('mPRC' + key + sk, f"{100*mean('RC-Cascade','m2_P',sp,a,b)[0]:.1f}", 'main_off.csv / m2_extra.csv')
            N += macro('mRRC' + key + sk, f"{100*mean('RC-Cascade','m2_R',sp,a,b)[0]:.1f}", 'main_off.csv / m2_extra.csv')
    for a, key in [(0.05, 'Lo'), (0.10, 'Head'), (0.20, 'Hi')]:
        N += macro('fDev' + key + sk, f3(mean('RC-Device (no deferral)', 'F05', sp, a)[0]), 'main_off.csv')
        N += macro('ocDev' + key + sk, p1(mean('RC-Device (no deferral)', 'doc_oc', sp, a)[0]), 'main_off.csv')
        for nm, mk in [('RC-Cascade (RCPS-HB)', 'Hb'), ('RC-Cascade-PT', 'Pt')]:
            N += macro('f' + mk + key + sk, f3(mean(nm, 'F05', sp, a, HEAD_B)[0]), 'main_off.csv')
            N += macro('oc' + mk + key + sk, p1(mean(nm, 'doc_oc', sp, a, HEAD_B)[0]), 'main_off.csv')
    N += macro('fHeur' + sk, f3(mean('Heuristic cascade', 'F05', sp)[0]), 'main_off.csv')
    N += macro('ocHeur' + sk, p1(mean('Heuristic cascade', 'doc_oc', sp)[0]), 'main_off.csv')
    for a, key in [(0.10, 'Head'), (0.20, 'Hi')]:
        N += macro('fByte' + key + sk, f3(mean('RC-Cascade (byte budget)', 'F05', sp, a)[0]), 'main_off.csv')
        N += macro('ocByte' + key + sk, p1(mean('RC-Cascade (byte budget)', 'doc_oc', sp, a)[0]), 'main_off.csv')
        N += macro('offByte' + key + sk, p1(mean('RC-Cascade (byte budget)', 'offload', sp, a)[0]), 'main_off.csv')
        N += macro('dByte' + key + sk, p1(mean('RC-Cascade (byte budget)', 'defer', sp, a)[0]), 'main_off.csv')
N += macro('nMainSeeds', str(mo[mo.system == 'RC-Cascade'].seed.nunique()), 'main_off.csv')
# share of the server's word F0.5 recovered, and gain of deferral over the device-only gate (test)
N += macro('shareSrvHiC', f"{100*mean('RC-Cascade','F05','test',0.2,0.5)[0]/mean(SRV,'F05')[0]:.0f}", 'main_off.csv')
N += macro('gainDeferHi', f"{100*(mean('RC-Cascade','F05','test',0.2,0.2)[0]-mean('RC-Device (no deferral)','F05','test',0.2)[0]):.1f}", 'main_off.csv')
N += macro('costHbHi', f"{100*(mean('RC-Cascade','F05','test',0.2,0.2)[0]-mean('RC-Cascade (RCPS-HB)','F05','test',0.2,0.2)[0]):.1f}", 'main_off.csv')
N += macro('gainDeferHiC', f"{100*(mean('RC-Cascade','F05','test',0.2,0.5)[0]-mean('RC-Device (no deferral)','F05','test',0.2)[0]):.1f}", 'main_off.csv')

# ------------------------------------------------------------------ validity (re-splits that move test documents into calibration)
vo = rd('validity_off.csv')
if vo is not None:
    N += macro('nRep', str(int(vo.rep.nunique())), 'validity_off.csv')
    for meth, mk in [('CRC', 'Crc'), ('RCPS-HB', 'Hb'), ('PT', 'Pt')]:
        for a, ak in [(0.05, 'Five'), (0.10, 'Ten'), (0.20, 'Twenty')]:
            d = vo[(vo.method == meth) & np.isclose(vo.alpha, a)]
            N += macro('vo' + mk + ak, f3(d.risk.mean()), 'validity_off.csv')
            N += macro('voAbove' + mk + ak, p1((d.risk > a).mean()), 'validity_off.csv')
v_all = rd('validity.csv')
if v_all is not None:
    v = v_all[v_all.method == 'CRC'] if 'method' in v_all else v_all
    for b, key in [(0.1, 'One'), (0.2, 'Two'), (0.3, 'Three')]:
        d = v[np.isclose(v.beta, b) & np.isclose(v.alpha, HEAD_A)]
        if len(d):
            N += macro('defMean' + key, f3(d.defer.mean()), 'validity.csv')
rcp = rd('rcps_compare.csv')
if rcp is not None:
    fn2 = rcp.n2.max(); N += macro('nCalFull', str(int(fn2)), 'rcps_compare.csv')
    for a, ak in [(0.05, 'Five'), (0.10, 'Ten'), (0.20, 'Twenty')]:
        for n2, nk in [(25, 'TwentyFive'), (50, 'Fifty'), (100, 'Hundred'), (fn2, 'Full')]:
            for meth, mk in [('CRC', 'Crc'), ('RCPS-HB', 'Hb'), ('RCPS-H', 'H')]:
                d = rcp[(rcp.n2 == n2) & (rcp.method == meth) & np.isclose(rcp.alpha, a)]
                N += macro(f'rc{mk}{nk}{ak}', f3(d.risk.mean()), 'rcps_compare.csv')
                N += macro(f'rcAbove{mk}{nk}{ak}', p1((d.risk > a).mean()), 'rcps_compare.csv')
                N += macro(f'rcTriv{mk}{nk}{ak}', p1((d.lam > 1.0).mean()), 'rcps_compare.csv')
ng = rd('naive_gate.csv')
if ng is not None:
    for a, ak in [(0.05, 'Five'), (0.10, 'Ten'), (0.20, 'Twenty')]:
        d = ng[np.isclose(ng.alpha, a)]
        N += macro('naive' + ak, f3(d.risk_naive.mean()), 'naive_gate.csv'); N += macro('naiveAbove' + ak, p1((d.risk_naive > a).mean()), 'naive_gate.csv')
adv = rd('adverse_shift.csv')
if adv is not None:
    for a, ak in [(0.05, 'Five'), (0.10, 'Ten'), (0.20, 'Twenty')]:
        for meth, mk in [('CRC', 'Crc'), ('RCPS-HB', 'Hb')]:
            d = adv[np.isclose(adv.alpha, a) & (adv.method == meth)]
            N += macro(f'adv{mk}{ak}', f3(d.risk_l2.mean()), 'adverse_shift.csv'); N += macro(f'advMax{mk}{ak}', f3(d.risk_l2.max()), 'adverse_shift.csv')
gh = rd('guarantee_vs_heuristic.csv')
if gh is not None:
    for n2, key in [(25, 'TwentyFive'), (50, 'Fifty'), (100, 'Hundred')]:
        for meth, mk in [('CRC', 'Crc'), ('empirical', 'Emp')]:
            d = gh[(gh.n2 == n2) & (gh.method == meth) & np.isclose(gh.alpha, HEAD_A)]
            N += macro('gh' + mk + key, f3(d.risk.mean()), 'guarantee_vs_heuristic.csv')
            N += macro('ghAbove' + mk + key, p1((d.risk > HEAD_A).mean()), 'guarantee_vs_heuristic.csv')
sh = rd('shift.csv')
if sh is not None:
    for sp, key in [('test', 'Test'), ('test15', 'TestFifteen'), ('l2test', 'Ltwo')]:
        for a, ak in [(0.05, 'Five'), (0.10, 'Ten'), (0.20, 'Twenty')]:
            d = sh[(sh.split == sp) & np.isclose(sh.beta, HEAD_B) & np.isclose(sh.alpha, a)]
            if len(d):
                N += macro('shift' + key + ak, f3(d.risk.mean()), 'shift.csv')
cal = rd('calibration.csv')
if cal is not None:
    cg = cal.groupby(['model', 'precision', 'calib']).ece.mean()
    for (mdl, prec, c), key in [(('device', 'int8', 'raw'), 'eceIntRaw'), (('device', 'int8', 'TS'), 'eceIntTS'),
                                (('device', 'fp32', 'raw'), 'eceFpRaw'), (('device', 'fp32', 'TS'), 'eceFpTS'), (('server', 'fp32', 'raw'), 'eceSrvRaw')]:
        if (mdl, prec, c) in cg.index:
            N += macro(key, f3(cg[(mdl, prec, c)]), 'calibration.csv')
    d = cal[(cal.model == 'device') & (cal.calib == 'TS') & (cal.precision == 'int8')]
    N += macro('tempDev', f"{d['T'].mean():.2f}", 'calibration.csv')
tr = rd('precision_transfer.csv')
if tr is not None:
    d = tr[np.isclose(tr.alpha, HEAD_A)]
    N += macro('xferRisk', f3(d.risk_fp32cal_on_int8.mean()), 'precision_transfer.csv')
    N += macro('xferRiskInt', f3(d.risk_int8cal_on_int8.mean()), 'precision_transfer.csv')
pt = rd('pertype.csv')
if pt is not None:
    ptm = pt.groupby('system')[['punct', 'delete', 'morph', 'replace']].mean()
    rc_name = 'RC-Cascade (alpha=0.1)'
    for col, key in [('punct', 'Punct'), ('morph', 'Morph'), ('delete', 'Del'), ('replace', 'Repl')]:
        N += macro('rec' + key + 'Dev', p1(ptm.loc[DEV, col]), 'pertype.csv'); N += macro('rec' + key + 'RC', p1(ptm.loc[rc_name, col]), 'pertype.csv')
        srv_name = [s for s in ptm.index if s.startswith('Server')]
        if srv_name:
            N += macro('rec' + key + 'Srv', p1(ptm.loc[srv_name[0], col]), 'pertype.csv')
ab = rd('ablation.csv')
if ab is not None:
    for vn, key in [('Full RC-Cascade', 'Full'), ('w/o edit gate (lambda=0)', 'NoGate'), ('w/o deferral (device only)', 'NoDefer'),
                    ('w/o BiGRU head (linear)', 'Linear'), ('w/o INT8 (FP32 device)', 'Fp'), ('+ temperature scaling', 'Ts'),
                    ('w/o finite-sample correction', 'NoFs')]:
        d = ab[ab.variant == vn]
        if len(d):
            N += macro('ablF' + key, f3(d.F05.mean()), 'ablation.csv'); N += macro('ablOC' + key, p1(d.doc_oc.mean()), 'ablation.csv')
            N += macro('ablD' + key, p1(d.defer.mean()), 'ablation.csv')
bv = rd('byte_validity.csv')
if bv is not None:
    d = bv[np.isclose(bv.beta, HEAD_B)]
    N += macro('bvByteMean', f3(d.bytes_bytebudget.mean()), 'byte_validity.csv'); N += macro('bvSegMean', f3(d.bytes_segbudget.mean()), 'byte_validity.csv')
    N += macro('bvByteAbove', p1((d.bytes_bytebudget > HEAD_B).mean()), 'byte_validity.csv'); N += macro('bvSegAbove', p1((d.bytes_segbudget > HEAD_B).mean()), 'byte_validity.csv')
ors = rd('oracle_server.csv')
if ors is not None:
    for b, bk in [(0.1, 'One'), (0.2, 'Two'), (0.3, 'Three')]:
        d = ors[np.isclose(ors.beta, b)]
        N += macro('orF' + bk, f3(d.F05.mean()), 'oracle_server.csv'); N += macro('orOC' + bk, p1(d.doc_oc.mean()), 'oracle_server.csv')
sd = rd('stats_doc.csv')
if sd is not None:
    for key, d in sd.groupby('key'):
        N += macro('sdF' + key, f"{d.dF.mean()*100:+.1f}", 'stats_doc.csv')
        N += macro('sdFci' + key, f"[{d.F_lo.min()*100:+.1f}, {d.F_hi.max()*100:+.1f}]", 'stats_doc.csv')
        N += macro('sdOC' + key, f"{d.dOC.mean()*100:+.1f}", 'stats_doc.csv')
        N += macro('sdOCci' + key, f"[{d.OC_lo.min()*100:+.1f}, {d.OC_hi.max()*100:+.1f}]", 'stats_doc.csv')
        pw = d.p_wilcoxon.max(); N += macro('sdPw' + key, '$<$0.001' if pw < 0.001 else f'{pw:.3f}', 'stats_doc.csv')
        pf = d.p_F.max(); N += macro('sdPf' + key, '$<$0.001' if pf < 0.001 else f'{pf:.3f}', 'stats_doc.csv')
# calibrated tag-level loss L (shift.csv) against output-level OC_doc (main_off.csv), same seed, split and target
if sh is not None:
    rc = mo[(mo.system == 'RC-Cascade') & np.isclose(mo.beta, HEAD_B)][['split', 'seed', 'alpha', 'doc_oc']]
    jj = rc.merge(sh[np.isclose(sh.beta, HEAD_B)][['split', 'seed', 'alpha', 'risk']], on=['split', 'seed', 'alpha'])
    N += macro('nLossPairs', str(len(jj)), 'shift.csv + main_off.csv'); N += macro('nLossGe', str(int((jj.risk >= jj.doc_oc).sum())), 'shift.csv + main_off.csv')
open(GEN / 'numbers.tex', 'w').write(N)

# ------------------------------------------------------------------ Table: reported results (related work)
rv = pd.read_csv(AUD / 'reported_values.csv')
rv['rn'] = rv.key.map(lambda k: RN.get(k, 999)); rv = rv.sort_values(['rn', 'system'], kind='stable')
L = ['\\begin{table*}[t]\n\\centering\n\\caption{Results reported by prior Arabic GEC work (values as published).}\\label{tab:rwquant}\n\\footnotesize\n',
     '\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}l l l l r r r r l@{}}\n\\toprule\n',
     'Ref. & System & Test set & Protocol & $P$ & $R$ & $F_{0.5}$ & $F_1$ & Reported cost \\\\\n\\midrule\n']
for _, r in rv.iterrows():
    L.append(f"\\cite{{{r.key}}} & {r.system} & {r.dataset} & {r.setting} & {r.P:.1f} & {r.R:.1f} & {r.F05:.1f} & {r.F1:.1f} & {r.runtime} \\\\\n")
L.append('\\bottomrule\n\\end{tabular}}\n\\end{table*}\n')
open(GEN / 'tab_rwquant.tex', 'w').write(''.join(L))

# ------------------------------------------------------------------ Table: capability matrix (related work)
rq = pd.read_csv(AUD / 'rwqual.csv'); rq['rn'] = rq.key.map(lambda k: RN.get(k, 999)); rq = rq.sort_values('rn', kind='stable')
SYM = {'y': '$\\checkmark$', 'x': '$\\times$', 'p': '$\\circ$'}
Q = ['\\begin{table*}[t]\n\\centering\n\\caption{Capability comparison with the closest prior work.}\\label{tab:rwqual}\n\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n',
     '\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}l l l c c c c c c l@{}}\n\\toprule\n',
     'Ref. & Venue & Technique & Arabic & CPU/edge & Calibrated & OC bound & Offload & Quantized & Key limitation \\\\\n',
     ' & & & & latency & confidence & (stated $\\alpha$) & budget & deployment & \\\\\n\\midrule\n']
for _, r in rq.iterrows():
    Q.append(f"\\cite{{{r.key}}} & {r.venue} & {r.technique} & " + ' & '.join(SYM[r[c]] for c in ['arabic', 'edge', 'calib', 'ocbound', 'offload', 'quant']) + f' & {r.limitation} \\\\\n')
Q.append('RC-Cascade & -- & Risk-controlled cascade & ' + ' & '.join(['$\\checkmark$', '$\\circ$', '$\\circ$', '$\\checkmark$', '$\\checkmark$', '$\\checkmark$']) + ' & Exchangeability; CPU only \\\\\n\\bottomrule\n\\end{tabular}}\n\\end{table*}\n')
open(GEN / 'tab_rwqual.tex', 'w').write(''.join(Q))


# ------------------------------------------------------------------ Table: comparison on QALB-2014 test (word level + official M2)
def cell(name, col, a=None, b=None, sp='test', scale=100, k=1):
    mu, sd, n = mean(name, col, sp, a, b)
    return '--' if n == 0 else pm(mu, sd if n > 1 else None, k, scale)


def latc(key):
    return f"{med[key]:.2f}" if med is not None and key in med.index else '--'


BASE = [('Alhafni_2025', DEV, 'Device tagger (B1)', 'device', ('device', 'ort_int8')),
        ('Alhafni_2025', SRV, 'SWEET server (B2)', 'server', ('server', 'torch_fp32')),
        ('Omelianchuk_2020', GEC, 'GECToR-style tagger (B3)', 'device', None),
        ('Omelianchuk_2020', 'Fixed confidence gate', 'Fixed confidence gate (B4)', 'device', ('device', 'ort_int8')),
        ('Gupta_2024', 'Heuristic cascade', 'Heuristic cascade (B5)', 'dev.+srv.', None)]
BASE = sorted(BASE, key=lambda r: RN.get(r[0], 999))
COLS = ['P', 'R', 'F05', 'doc_oc', 'defer', 'offload', 'm2_P', 'm2_R', 'm2_F05']
T = ['\\begin{table*}[t]\n\\centering\n\\caption{Comparison on QALB-2014 test (mean$\\pm$sd over device seeds, \\%; B5 uses $\\alpha=0.10$, $\\beta=0.20$; $\\mathbb{E}[t]$ at zero RTT).}\\label{tab:sota}\n\\scriptsize\n\\setlength{\\tabcolsep}{2.4pt}\n',
     '\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}l l l c c c c c c c c c c@{}}\n\\toprule\n',
     ' & & & \\multicolumn{4}{c}{Word-level edits} & \\multicolumn{2}{c}{Offload} & \\multicolumn{3}{c}{Official M2 (documents)} & Latency \\\\\n',
     '\\cmidrule(lr){4-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-12}\n',
     'Based on & System & Tier & $P$ & $R$ & $F_{0.5}$ & OC$_\\mathrm{doc}$ & $\\pi$ & bytes & $P$ & $R$ & $F_{0.5}$ & $\\mathbb{E}[t]$ (ms) \\\\\n\\midrule\n']
for key, name, label, tier, lk in BASE:
    if not len(sel(name)):
        continue
    lv = latc(lk) if lk else '--'
    if name == 'Heuristic cascade' and med is not None:
        lv = f"{med[('device','ort_int8')] + mean(name,'defer')[0]*med[('server','torch_fp32')]:.1f}"
    T.append(f"\\cite{{{key}}} & {label} & {tier} & " + ' & '.join(cell(name, c) for c in COLS) + f" & {lv} \\\\\n")
T.append('\\midrule\n')
dl = latc(('device', 'ort_int8'))
VAR = [('RC-Device (no deferral)', '$\\alpha$=0.20, no deferral (B6)', 0.20, None, 'device'),
       ('RC-Cascade', '$\\alpha$=0.10, $\\beta$=0.20', 0.10, 0.20, 'dev.+srv.'), ('RC-Cascade', '$\\alpha$=0.20, $\\beta$=0.20', 0.20, 0.20, 'dev.+srv.'),
       ('RC-Cascade', '$\\alpha$=0.10, $\\beta$=0.50', 0.10, 0.50, 'dev.+srv.'), ('RC-Cascade', '$\\alpha$=0.20, $\\beta$=0.50', 0.20, 0.50, 'dev.+srv.'),
       ('RC-Cascade (RCPS-HB)', 'RCPS-HB, $\\alpha$=0.20, $\\beta$=0.20', 0.20, 0.20, 'dev.+srv.'),
       ('RC-Cascade-PT', 'Pareto testing, $\\alpha$=0.20, $\\beta$=0.20', 0.20, 0.20, 'dev.+srv.'),
       ('RC-Cascade (byte budget)', 'byte budget, $\\alpha$=0.20, $\\beta$=0.20', 0.20, None, 'dev.+srv.')]
for name, lab, a, b, tier in VAR:
    if not len(sel(name, 'test', a, b)):
        continue
    pi = mean(name, 'defer', 'test', a, b)[0]
    et = f"{med[('device','ort_int8')] + pi*med[('server','torch_fp32')]:.1f}" if med is not None else '--'
    T.append(f"-- & RC-Cascade: {lab} & {tier} & " + ' & '.join(cell(name, c, a, b) for c in COLS) + f" & {et} \\\\\n")
T.append('\\bottomrule\n\\end{tabular}}\n\\end{table*}\n')
open(GEN / 'tab_sota.tex', 'w').write(''.join(T))

# ------------------------------------------------------------------ Table: generalization to QALB-2015 (L1 and L2)
GR = [(SRV, 'SWEET server (B2)', None, None), (DEV, 'Device tagger (B1)', None, None), ('Fixed confidence gate', 'Fixed confidence gate (B4)', None, None),
      ('Heuristic cascade', 'Heuristic cascade (B5)', None, None), ('RC-Device (no deferral)', 'RC-Device, $\\alpha$=0.20 (B6)', 0.20, None),
      ('RC-Cascade', 'RC-Cascade, $\\alpha$=0.20, $\\beta$=0.20', 0.20, 0.20), ('RC-Cascade', 'RC-Cascade, $\\alpha$=0.20, $\\beta$=0.50', 0.20, 0.50)]
G = ['\\begin{table}[t]\n\\centering\n\\caption{Transfer to the QALB-2015 test sets (\\%).}\\label{tab:gen}\n\\scriptsize\n\\setlength{\\tabcolsep}{2.2pt}\n',
     '\\begin{tabular}{@{}l c c c c c c c c@{}}\n\\toprule\n',
     ' & \\multicolumn{4}{c}{QALB-2015 L1 (native)} & \\multicolumn{4}{c}{QALB-2015 L2 (learners)} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n',
     'System & $F_{0.5}$ & OC$_\\mathrm{doc}$ & $\\pi$ & M2 $F_{0.5}$ & $F_{0.5}$ & OC$_\\mathrm{doc}$ & $\\pi$ & M2 $F_{0.5}$ \\\\\n\\midrule\n']
for name, lab, a, b in GR:
    cells = []
    for sp in ['test15', 'l2test']:
        cells += [cell(name, c, a, b, sp) if c != 'defer' else cell(name, c, a, b, sp) for c in ['F05', 'doc_oc', 'defer']]
        mu = mean(name, 'm2_F05', sp, a, b)[0]; cells.append('--' if np.isnan(mu) else f'{100*mu:.1f}')
    G.append(f"{lab} & " + ' & '.join(cells) + ' \\\\\n')
G.append('\\bottomrule\n\\end{tabular}\n\\end{table}\n')
open(GEN / 'tab_gen.tex', 'w').write(''.join(G))

# ------------------------------------------------------------------ Table: ablation (design documents F)
if ab is not None:
    ORDER = ['Full RC-Cascade', 'w/o finite-sample correction', 'w/o deferral (device only)', 'w/o BiGRU head (linear)',
             'w/o INT8 (FP32 device)', 'w/o edit gate (lambda=0)', '+ temperature scaling']
    full = ab[ab.variant == 'Full RC-Cascade'].set_index('seed')
    A = ['\\begin{table}[t]\n\\centering\n\\caption{Ablation at $\\alpha=0.10$, $\\beta=0.20$ on the design documents $\\mathcal{F}$ ($\\Delta$: paired over seeds).}\\label{tab:ablation}\n\\scriptsize\n\\setlength{\\tabcolsep}{2.4pt}\n',
         '\\begin{tabular}{@{}l c c c c c c@{}}\n\\toprule\n',
         'Variant & Seeds & $F_{0.5}$ (\\%) & $\\Delta F_{0.5}$ & OC$_\\mathrm{doc}$ (\\%) & $\\Delta$OC & $\\pi$ (\\%) \\\\\n\\midrule\n']
    for vn in ORDER:
        d = ab[ab.variant == vn].set_index('seed')
        if not len(d):
            continue
        dF = (d.F05 - full.F05.reindex(d.index)) * 100; dO = (d.doc_oc - full.doc_oc.reindex(d.index)) * 100
        lab = vn.replace('lambda', '$\\lambda$')
        if vn == '+ temperature scaling':
            A.append('\\midrule\n')
        sdv = lambda s: s.std() if len(s) > 1 else None
        A.append(f"{lab} & {len(d)} & {pm(d.F05.mean(), sdv(d.F05))} & " + ('--' if vn == 'Full RC-Cascade' else f"{dF.mean():+.1f}") +
                 f" & {pm(d.doc_oc.mean(), sdv(d.doc_oc))} & " + ('--' if vn == 'Full RC-Cascade' else f"{dO.mean():+.1f}") + f" & {pm(d.defer.mean(), sdv(d.defer))} \\\\\n")
    A.append('\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    open(GEN / 'tab_ablation.tex', 'w').write(''.join(A))
pd.DataFrame(ledger).to_csv(AUD / 'results_ledger_macros.csv', index=False)
print('tables and', len(ledger), 'macros written')
