"""Remaining official-split experiments (after exp_main_off). Each step writes its CSV before the next starts."""
import time, glob
exec(open('code/experiments_off.py').read())
S5, SRV = [0, 1, 2, 3, 4], 'sweet'
t0 = time.time()
m = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(OUT / 'main_off_s*.csv'))) + sorted(glob.glob(str(OUT / 'main_off_gector.csv')))])
srv_rows = m[m.system.isin(['Server SWEET (argmax)', 'GECToR-style tagger (argmax)'])].drop_duplicates(subset=['system', 'split', 'seed'])
m = pd.concat([m[~m.system.isin(['Server SWEET (argmax)', 'GECToR-style tagger (argmax)'])], srv_rows])
m.to_csv(OUT / 'main_off.csv', index=False)
m[m.split == 'test'].replace({'Server SWEET (argmax)': 'Server tagger (argmax)'}).to_csv(OUT / 'main_systems.csv', index=False)
print('main rows', len(m), round(time.time() - t0), flush=True)
STEPS = [('validity_off', lambda: exp_validity_off(S5)),
         ('revision2', lambda: exp_revision2(S5, SRV, sizes=(25, 50, 100, 200, None))),
         ('guarantee', lambda: exp_guarantee_vs_heuristic(S5, SRV, sizes=(25, 50, 100, 200, None))),
         ('validity', lambda: exp_validity(S5, SRV)),
         ('ablation', lambda: exp_ablation(S5, SRV)),
         ('calibration', lambda: exp_calibration(S5, SRV)),
         ('pertype', lambda: exp_pertype(S5, SRV)),
         ('shift', lambda: exp_shift(S5, SRV)),
         ('bytes', lambda: exp_bytes(S5, SRV)),
         ('stats_doc', lambda: exp_stats_doc(SRV)),
         ('oracle_server', lambda: exp_oracle_server(S5))]
for name, fn in STEPS:
    if name in globals().get('SKIP', ()):
        continue
    try:
        fn(); print('done', name, round(time.time() - t0), flush=True)
    except Exception as e:
        import traceback; print('FAILED', name, repr(e), flush=True); traceback.print_exc()
