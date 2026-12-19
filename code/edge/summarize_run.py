"""Turn one edge run into the row file the paper's end-to-end table is built from.

    python3 code/edge/summarize_run.py --run run_pi_wifi --name pi --ping ping_pi.txt \
        --idle_w 2.71 --run_w 3.42 [--reference deploy/test_offline_reference.json]

--name: pi | android (row of Table e2e); --ping: output of `ping -c 100 SERVER`; --idle_w / --run_w: mean power (W)
idle and during the run from the power log (Android: derive from current_now x voltage_now). Writes
exp_off/edge_e2e_<name>.json; then run code/make_tables_rev.py to rebuild the table."""
import argparse, json, re, numpy as np, pandas as pd
ap = argparse.ArgumentParser()
for k in ['run', 'name', 'ping']: ap.add_argument('--' + k, required=True)
ap.add_argument('--idle_w', type=float); ap.add_argument('--run_w', type=float); ap.add_argument('--reference'); ap.add_argument('--out', default='exp_off')
a = ap.parse_args()
S = json.load(open(f'{a.run}/summary.json')); seg = pd.read_csv(f'{a.run}/segments.csv')
rtts = [float(x) for x in re.findall(r'time[=<]([\d.]+) ?ms', open(a.ping).read())]
loc, dfr = seg[seg.deferred == 0].e2e_ms, seg[seg.deferred == 1].e2e_ms
S.update(rtt_p50_ms=float(np.median(rtts)), local_p95_ms=float(np.percentile(loc, 95)), deferred_p95_ms=float(np.percentile(dfr, 95)) if len(dfr) else None)
if a.idle_w is not None and a.run_w is not None:
    S['energy_mJ_per_segment'] = (a.run_w - a.idle_w) * S['wall_s'] / S['n_segments'] * 1000
if a.reference:
    ref = json.load(open(a.reference))
    outs = {str(json.loads(l)['doc']): json.loads(l)['segments'] for l in open(f'{a.run}/outputs.jsonl', encoding='utf-8')}
    S['identical_docs'] = sum(outs.get(k) == v for k, v in ref['outputs'].items())
json.dump(S, open(f'{a.out}/edge_e2e_{a.name}.json', 'w'), indent=1); print(json.dumps(S, indent=1))
