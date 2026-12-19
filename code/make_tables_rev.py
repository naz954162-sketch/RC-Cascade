"""Revision tables, macros and figure data (from exp_off/tradeoff*.csv, calsize.csv, tradeoff_validity.csv,
edge_e2e_*.json). Usage: python make_tables_rev.py <results_dir> <paper_dir>"""
import sys, json, glob, pathlib
import numpy as np, pandas as pd

R = pathlib.Path(sys.argv[1]); PAPER = pathlib.Path(sys.argv[2]); EXP = R / 'exp_off'; GEN = PAPER / 'generated'
FD = PAPER / 'figures' / 'data'; N = ''; led = []


def macro(name, value, src):
    global N
    led.append(dict(macro=name, value=value, source=src)); N += f'\\newcommand{{\\{name}}}{{{value}}}\n'


f3 = lambda x: f'{x:.3f}'; p1 = lambda x: f'{100*x:.1f}'
pm = lambda s: f'{100*s.mean():.1f}$\\pm${100*s.std():.1f}' if len(s) > 1 else f'{100*s.mean():.1f}'

# ------------------------------------------------------------------ recall--privacy trade-off
fs = sorted(EXP.glob('tradeoff_s*.csv'))
if fs:
    T = pd.concat([pd.read_csv(f) for f in fs]); T = T[T.split == 'test']
    VAR = [('u', 'shared', 'Uncertainty ranking, shared gate'), ('u', 'tg', 'Uncertainty ranking, type-aware gate'),
           ('ld', 'tg', 'Learned ranking, type-aware gate')]
    KEY = {('u', 'shared'): 'Base', ('u', 'tg'): 'Tg', ('ldg', 'tg'): 'Lg', ('ld', 'tg'): 'Lb', ('ldg', 'shared'): 'LgS', ('ld', 'shared'): 'LbS'}
    BK = {0.0: 'Zero', 0.05: 'Five', 0.10: 'Ten', 0.20: 'Twenty', 0.30: 'Thirty'}
    sel = lambda a, b, r, g_: T[np.isclose(T.alpha, a) & np.isclose(T.beta_bytes, b) & (T['rank'] == r) & (T.gate == g_)]
    for a, ak in [(0.10, 'A'), (0.20, 'B')]:
        for (r, g_), k in KEY.items():
            for b, bk in BK.items():
                d = sel(a, b, r, g_)
                if not len(d):
                    continue
                pre = f'to{k}{ak}{bk}'
                macro(pre + 'F', f3(d.F05.mean()), 'tradeoff.csv'); macro(pre + 'R', f3(d.R.mean()), 'tradeoff.csv')
                macro(pre + 'Oc', p1(d.doc_oc.mean()), 'tradeoff.csv'); macro(pre + 'By', p1(d.offload.mean()), 'tradeoff.csv')
                macro(pre + 'Pi', p1(d.defer.mean()), 'tradeoff.csv')
                if 'm2_F05' in d and d.m2_F05.notna().any():
                    macro(pre + 'Mf', f'{100*d.m2_F05.mean():.1f}', 'tradeoff.csv'); macro(pre + 'Mr', f'{100*d.m2_R.mean():.1f}', 'tradeoff.csv')
                    macro(pre + 'Mp', f'{100*d.m2_P.mean():.1f}', 'tradeoff.csv')
    # table (alpha = 0.20)
    L = ['\\begin{table*}[t]\n\\centering\n\\caption{\\hl{Recall--privacy trade-off on QALB-2014 test ($\\alpha=0.20$, byte budget $\\beta$; mean$\\pm$sd over five device seeds, \\%).}}\\label{tab:tradeoff}\n\\scriptsize\n\\setlength{\\tabcolsep}{2.6pt}\n',
         '\\begin{tabular}{@{}c l c c c c c c c c@{}}\n\\toprule\n',
         ' & & \\multicolumn{2}{c}{Offload} & \\multicolumn{3}{c}{Word-level edits} & \\multicolumn{3}{c}{Official M2} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\n',
         '$\\beta$ & Deferral ranking and gate & bytes & $\\pi$ & $R$ & $F_{0.5}$ & OC$_\\mathrm{doc}$ & $P$ & $R$ & $F_{0.5}$ \\\\\n\\midrule\n']
    for b in [0.0, 0.10, 0.20, 0.30]:
        first = True
        for r, g_, lab in VAR:
            d = sel(0.20, b, r, g_)
            if not len(d):
                continue
            m2 = [pm(d[c].dropna()) if d[c].notna().any() else '--' for c in ['m2_P', 'm2_R', 'm2_F05']] if 'm2_F05' in d else ['--'] * 3
            lab2 = lab if b > 0 else lab.replace('Uncertainty ranking, ', 'No deferral, ')
            L.append(f"{f'{b:.2f}' if first else ''} & {lab2} & {pm(d.offload)} & {pm(d.defer)} & {pm(d.R)} & {pm(d.F05)} & {pm(d.doc_oc)} & " + ' & '.join(m2) + ' \\\\\n')
            first = False
        L.append('\\midrule\n' if b < 0.30 else '')
    L.append('\\bottomrule\n\\end{tabular}\n\\end{table*}\n')
    (GEN / 'tab_tradeoff.tex').write_text(''.join(L))
    # frontier figure data: M2 F0.5 vs offloaded bytes (alpha = 0.20)
    for r, g_ in [('u', 'shared'), ('u', 'tg'), ('ld', 'tg')]:
        rows = []
        for b in [0.0, 0.10, 0.20, 0.30]:
            d = sel(0.20, b, 'u' if b == 0 else r, g_ if b > 0 or r == 'u' else 'tg')
            if len(d) and 'm2_F05' in d and d.m2_F05.notna().any():
                rows.append(dict(bytes=100 * d.offload.mean(), m2=100 * d.m2_F05.mean(), m2r=100 * d.m2_R.mean(), F=d.F05.mean()))
        pd.DataFrame(rows).to_csv(FD / f'frontier_{r}_{g_}.dat', sep='\t', index=False)
    mo = pd.read_csv(EXP / 'main_off.csv'); mo = mo[mo.split == 'test']
    dv = mo[mo.system == 'Device tagger (argmax)']; sv = mo[mo.system == 'Server SWEET (argmax)']
    macro('frDevF', f'{100*dv.m2_F05.mean():.1f}', 'main_off.csv'); macro('frDevR', f'{100*dv.m2_R.mean():.1f}', 'main_off.csv')
    g0 = sel(0.20, 0.30, 'u', 'shared').m2_F05.mean(); g1 = sel(0.20, 0.30, 'ld', 'tg').m2_F05.mean()
    macro('gapClosed', f'{round(100*g1, 1) - round(100*g0, 1):.1f}', 'tradeoff.csv')   # difference of the displayed values
    # recall gain of the type-aware gate (alpha 0.20, beta 0.20) and the bytes saved by learned ranking at equal M2
    for b, bk in BK.items():
        d0, d1 = sel(0.20, b, 'u', 'shared'), sel(0.20, b, 'u', 'tg')
        if len(d0) and len(d1):
            macro(f'tgGainR{bk}', f'{100*(d1.R.mean()-d0.R.mean()):+.1f}', 'tradeoff.csv'); macro(f'tgGainF{bk}', f'{100*(d1.F05.mean()-d0.F05.mean()):+.1f}', 'tradeoff.csv')

tv = EXP / 'tradeoff_validity.csv'
if tv.exists():
    V = pd.read_csv(tv)
    for a, ak in [(0.10, 'Ten'), (0.20, 'Twenty')]:
        d = V[(V.what == 'TG loss') & np.isclose(V.target, a)]
        macro('tvTg' + ak, f3(d.value.mean()), 'tradeoff_validity.csv'); macro('tvTgAbove' + ak, p1((d.value > a).mean()), 'tradeoff_validity.csv')
    d = V[V.what == 'LD byte share']; macro('tvLd', f3(d.value.mean()), 'tradeoff_validity.csv'); macro('tvLdAbove', p1((d.value > d.target).mean()), 'tradeoff_validity.csv')

vo = pd.read_csv(EXP / 'validity_off.csv'); d = vo[(vo.method == 'CRC') & np.isclose(vo.alpha, 0.10)]
macro('voPctCrcTen', f'{d.risk.quantile(0.95):.3f}', 'validity_off.csv')

sd = pd.read_csv(EXP / 'stats_doc.csv'); h = sd[sd.key == 'Heur']; dif = h[h.dF.abs() > 1e-12]
macro('heurSame', str(int((h.dF.abs() <= 1e-12).sum())), 'stats_doc.csv'); macro('heurDiff', str(len(dif)), 'stats_doc.csv')
macro('heurFlo', f'{-100*dif.dF.max():.1f}', 'stats_doc.csv'); macro('heurFhi', f'{-100*dif.dF.min():.1f}', 'stats_doc.csv')
macro('heurOClo', f'{-100*dif.dOC.max():.1f}', 'stats_doc.csv'); macro('heurOChi', f'{-100*dif.dOC.min():.1f}', 'stats_doc.csv')
macro('heurPmax', f'{dif.p_wilcoxon.max():.3f}', 'stats_doc.csv')

# ------------------------------------------------------------------ calibration size
cs = EXP / 'calsize.csv'
if cs.exists():
    C = pd.read_csv(cs)
    M = [('heuristic', 'Heuristic (empirical)'), ('CRC', 'CRC'), ('RCPS-HB', 'RCPS-HB ($\\delta=0.1$)')]
    L = ['\\begin{table}[t]\n\\centering\n\\caption{\\hl{Gate selection with few calibration documents ($\\alpha=0.10$, $\\beta=0.20$, 200 re-splits for each of five seeds; word $F_{0.5}$ on QALB-2014 test at the selected threshold).}}\\label{tab:calsize}\n\\scriptsize\n\\setlength{\\tabcolsep}{2.2pt}\n',
         '\\begin{tabular}{@{}c l c c c@{}}\n\\toprule\n',
         '$n_2$ & Gate rule & Mean $L$ & Draws $L>\\alpha$ (\\%) & Word $F_{0.5}$ (\\%) \\\\\n\\midrule\n']
    for n2 in sorted(C.n2.unique()):
        for k, (m, lab) in enumerate(M):
            d = C[(C.n2 == n2) & (C.method == m)]
            L.append(f"{n2 if k == 0 else ''} & {lab} & {d.risk.mean():.3f} & {100*(d.risk > d.alpha).mean():.1f} & {100*d.F05.mean():.1f} \\\\\n")
            nk = {25: 'TwentyFive', 50: 'Fifty', 100: 'Hundred', 255: 'Full'}.get(int(n2), str(n2)); mk = {'heuristic': 'Heu', 'CRC': 'Crc', 'RCPS-HB': 'Hb'}[m]
            macro(f'cs{mk}{nk}L', f3(d.risk.mean()), 'calsize.csv'); macro(f'cs{mk}{nk}Above', p1((d.risk > d.alpha).mean()), 'calsize.csv')
            macro(f'cs{mk}{nk}F', f'{100*d.F05.mean():.1f}', 'calsize.csv')
        L.append('\\midrule\n' if n2 != C.n2.max() else '')
    L.append('\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    (GEN / 'tab_calsize.tex').write_text(''.join(L))

# ------------------------------------------------------------------ end-to-end edge--cloud runs
E2E = sorted(EXP.glob('edge_e2e_*.json'))
rows = [json.load(open(f)) | dict(_file=f.stem) for f in E2E]
ROWS = [('edge_e2e_x86', 'Xeon VM, 1 thread; $\\beta=0.20$ seg.', 'Loopback TLS'),
        ('edge_e2e_x86_ld_tg', 'Xeon VM, 1 thread; $\\beta=0.30$ bytes$^\\ast$', 'Loopback TLS'),
        ('edge_e2e_arm64_cloud', 'Arm64 cloud VM (Neoverse), 1 thread', 'Internet'),
        ('edge_e2e_pi', 'Raspberry Pi [model], 1 thread', 'Wi-Fi'),
        ('edge_e2e_android', 'Android phone [model], 1 thread', 'LTE/5G')]
L = ['\\begin{table*}[t]\n\\centering\n\\caption{\\hl{End-to-end edge--cloud measurement on QALB-2014 test (968 documents; $\\alpha=0.20$, offload budget per row; $^\\ast$learned ranking and type-aware gate; n/m: not measurable on a virtual machine).}}\\label{tab:e2e}\n\\scriptsize\n\\setlength{\\tabcolsep}{2.3pt}\n',
     '\\begin{tabular}{@{}l l c c c c c c c c@{}}\n\\toprule\n',
     ' & & RTT & \\multicolumn{3}{c}{Per-segment latency, p50 / p95 (ms)} & Document & Peak & Sent / recv. & Energy \\\\\n\\cmidrule(lr){4-6}\n',
     'Edge device & Link & p50 (ms) & local & deferred & all & p50 (ms) & RSS (MB) & per doc. (kB) & per seg. (mJ) \\\\\n\\midrule\n']
for key, dev, link in ROWS:
    r = next((x for x in rows if x['_file'] == key), None)
    if r is None:
        L.append(f'{dev} & {link} & \\todo & \\todo & \\todo & \\todo & \\todo & \\todo & \\todo & \\todo \\\\\n'); continue
    e = r.get('energy_mJ_per_segment'); en = f'{e:.1f}' if e is not None else 'n/m'
    L.append(f"{dev} & {link} & {r.get('rtt_p50_ms', 0):.2f} & {r['local_p50_ms']:.2f} / {r['local_p95_ms']:.2f} & {r['deferred_p50_ms']:.0f} / {r['deferred_p95_ms']:.0f} & "
             f"{r['e2e_p50_ms']:.2f} / {r['e2e_p95_ms']:.1f} & {r['doc_p50_ms']:.1f} & {r['peak_rss_MB']:.0f} & "
             f"{r['bytes_sent']/r['n_docs']/1000:.2f} / {r['bytes_received']/r['n_docs']/1000:.2f} & {en} \\\\\n")
    if key == 'edge_e2e_x86_ld_tg':
        macro('eeLdLocal', f"{r['local_p50_ms']:.2f}", r['_file']); macro('eeLdShare', p1(r['deferred_share']), r['_file'])
        macro('eeLdBytes', p1(r['offloaded_byte_share']), r['_file']); macro('eeLdAll', f"{r['e2e_p50_ms']:.2f}", r['_file'])
        macro('eeLdMean', f"{r['e2e_mean_ms']:.1f}", r['_file']); macro('eeLdIdent', str(r.get('identical_docs', '--')), r['_file'])
        macro('eeLdDoc', f"{r['doc_p50_ms']:.1f}", r['_file']); macro('eeLdDef', f"{r['deferred_p50_ms']:.0f}", r['_file'])
    if key == 'edge_e2e_x86':
        macro('eeLocal', f"{r['local_p50_ms']:.2f}", r['_file']); macro('eeDef', f"{r['deferred_p50_ms']:.0f}", r['_file'])
        macro('eeDefP', f"{r['deferred_p95_ms']:.0f}", r['_file']); macro('eeAll', f"{r['e2e_p50_ms']:.2f}", r['_file'])
        macro('eeMean', f"{r['e2e_mean_ms']:.1f}", r['_file']); macro('eeDoc', f"{r['doc_p50_ms']:.1f}", r['_file'])
        macro('eeRss', f"{r['peak_rss_MB']:.0f}", r['_file']); macro('eeShare', p1(r['deferred_share']), r['_file'])
        macro('eeBytes', p1(r['offloaded_byte_share']), r['_file']); macro('eeRtt', f"{r.get('rtt_p50_ms', 0):.2f}", r['_file'])
        macro('eeSrv', f"{r['server_compute_p50_ms']:.0f}", r['_file']); macro('eeTls', f"{r['roundtrip_p50_ms']-r['server_compute_p50_ms']:.0f}", r['_file'])
        macro('eeIdent', str(r.get('identical_docs', '--')), r['_file']); macro('eeNdocs', str(r['n_docs']), r['_file'])
        macro('eeSentKb', f"{r['bytes_sent']/r['n_docs']/1000:.2f}", r['_file'])
L.append('\\bottomrule\n\\end{tabular}\n\\end{table*}\n')
(GEN / 'tab_e2e.tex').write_text(''.join(L))
ac = EXP / 'arm_calibration.csv'
if ac.exists():
    A = pd.read_csv(ac); X = A[A.core == 'x86'].set_index('alpha'); Q = A[(A.core != 'x86') & (A.thresholds == 'x86 thresholds')]
    dL = max(abs(r.test_L - X.loc[r.alpha, 'test_L']) for r in Q.itertuples()); dF = max(abs(r.F05 - X.loc[r.alpha, 'F05']) for r in Q.itertuples())
    Rf = A[A.thresholds == 'refit on this core']; dl = max(abs(r.lam - X.loc[r.alpha, 'lam']) for r in Rf.itertuples())
    macro('armdL', f'{dL:.3f}', ac.name); macro('armdF', f'{100*dF:.2f}', ac.name); macro('armdLam', f'{dl:.2f}', ac.name)
for suf, k in [('_cortex-a76', 'Arm'), ('_neoverse-n2', 'ArmNtwo')]:
    f = EXP / f'edge_qemu_arm64{suf}.json'
    if f.exists():
        q = json.load(open(f))
        macro(k + 'Ident', str(q['identical_docs']), f.name); macro(k + 'DeferIdent', str(q['identical_defer_segments']), f.name)
        macro(k + 'Nseg', str(q['n_segments']), f.name); macro(k + 'Udiff', f"{q['max_abs_u_diff_vs_x86']:.3f}", f.name)
        macro(k + 'Rss', f"{q['peak_rss_MB']:.0f}", f.name)
(GEN / 'rev_numbers.tex').write_text(N)
pd.DataFrame(led).to_csv(R / 'audit' / 'results_ledger_rev.csv', index=False)
print('rev macros', len(led))
