"""Effect of ARM INT8 kernels on the calibrated system (seed 0). For each emulated core: (i) thresholds fitted on x86
confidences applied to ARM confidences, (ii) thresholds refitted on ARM confidences of the same calibration documents.
Writes exp_off/arm_calibration.csv."""
import os, pathlib, numpy as np, pandas as pd
os.chdir(pathlib.Path(__file__).resolve().parents[1]); exec(open('code/experiments_off.py').read())
C = W / '.cache' / 'off'; rows = []
for core, d in [('x86', 'off/preds'), ('cortex-a76', 'off/preds_arm_a76'), ('neoverse-n2', 'off/preds_arm_n2')]:
    for f in (C / 'preds').iterdir():
        t = C / d.split('/')[1] / f.name
        if d != 'off/preds' and not t.exists(): os.link(f, t)
for a in (0.10, 0.20):
    ec.PRED_DIR = 'off/preds'; dx = Tier('dev_bigru_s0_int8'); srv = Tier('sweet')
    tx, lx, _, _ = rc_cascade(dx, srv, a, 0.20)
    for core, d in [('x86', 'off/preds'), ('cortex-a76', 'off/preds_arm_a76'), ('neoverse-n2', 'off/preds_arm_n2')]:
        ec.PRED_DIR = d; dv = Tier('dev_bigru_s0_int8')
        for mode in ['x86 thresholds', 'refit on this core']:
            if mode == 'x86 thresholds': tau, lam = tx, lx
            else: tau, lam, _, _ = rc_cascade(dv, srv, a, 0.20)
            de = dv.ev.uncertainty() > tau; m = cascade_m(dv.ev, srv.ev, de)
            sc = g.score(SEGS['test'], system_output(dv.ev, srv.ev, SEGS['test'], lam, de), REFS['test'])
            rows.append(dict(alpha=a, core=core, thresholds=mode, tau=tau, lam=lam, test_L=doc_rate(m >= lam, DOCS['test']),
                             defer=de.mean(), F05=sc['F05'], R=sc['R']))
df = pd.DataFrame(rows).drop_duplicates(['alpha', 'core', 'tau', 'lam']); df.to_csv('exp_off/arm_calibration.csv', index=False)
print(df.round(4).to_string())
