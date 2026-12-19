"""Export the deployment files for one device model: the calibration artifact (tau, lambda, targets, model hash,
tag inventory) and the evaluation documents in the client's JSONL format (written to a local, non-shared folder,
because QALB text may not be redistributed).

    python3 export_artifact.py --seed 0 --alpha 0.20 --beta 0.20 --out deploy/
"""
import argparse, hashlib, json, os, pickle, pathlib, sys
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--alpha', type=float, default=0.20)
ap.add_argument('--beta', type=float, default=0.20); ap.add_argument('--out', default='deploy'); ap.add_argument('--split', default='test'); ap.add_argument('--pred_dir', default='off/preds')
ap.add_argument('--config', default='shared', choices=['shared', 'ld_tg'])   # ld_tg: learned ranking + type-aware gate, byte budget
a = ap.parse_args()
os.chdir(pathlib.Path(__file__).resolve().parents[2])           # results/ root
exec(open('code/experiments_off.py').read())
ec.PRED_DIR = a.pred_dir                                  # device confidences computed one segment at a time, as deployed
dev = Tier(f'dev_bigru_s{a.seed}_int8'); srv = Tier('sweet')
if a.config == 'shared':
    tau, lam, de, m_ev = rc_cascade(dev, srv, a.alpha, a.beta); extra = {}
else:
    exec(open('code/experiments_rev.py').read().split("\nif __name__")[0])
    model = fit_ranker(dev, srv, a.seed)
    hyp_ld, de, tau, thr = run_config(dev, srv, model, a.alpha, a.beta, 'ld', 'tg', a.split, {})
    lam = None
    trees = [dict(left=t.tree_.children_left.tolist(), right=t.tree_.children_right.tolist(), feature=t.tree_.feature.tolist(),
                  threshold=t.tree_.threshold.tolist(), value=t.tree_.value[:, 0, 0].tolist()) for t in model.estimators_[:, 0]]
    extra = dict(rank='learned gain per byte', gate='edit-type-aware', budget='bytes', t=float(thr['t']),
                 offsets={g: float(thr[f'd_{g}']) for g in GRP},
                 ranker=dict(init=float(model.init_.constant_[0][0]), learning_rate=model.learning_rate, trees=trees))
C = W / '.cache' / 'off'; onnx = C / 'onnx' / f'dev_bigru_s{a.seed}_int8.onnx'
inv = pickle.load(open(C / 'preds' / f'dev_bigru_s{a.seed}.pkl', 'rb'))['inv']
os.makedirs(a.out, exist_ok=True)
art = dict(tau=float(tau), **{'lambda': None if lam is None else float(lam)}, alpha=a.alpha, beta=a.beta, **extra, delta=None, rule='CRC (sequential, document level)',
           model_file=onnx.name, model_sha256=hashlib.sha256(open(onnx, 'rb').read()).hexdigest(),
           server='SWEET (CAMeL-Lab/text-editing-qalb14-nopnx x2, -pnx x1)', tag_inventory=list(inv))
json.dump(art, open(os.path.join(a.out, 'artifact.json' if a.config == 'shared' else f'artifact_{a.config}.json'), 'w'), ensure_ascii=False)
docs = {}
for d, s in zip(DOCS[a.split], SEGS[a.split]):
    docs.setdefault(int(d), []).append(s)
with open(os.path.join(a.out, f'{a.split}_docs.jsonl'), 'w', encoding='utf-8') as f:
    for d, segs in docs.items():
        f.write(json.dumps(dict(doc=d, segments=segs), ensure_ascii=False) + '\n')
# offline reference outputs of the same thresholds, to check the deployed pipeline against the experiment code
hyp = system_output(dev.ev, srv.ev, SEGS[a.split], lam, de) if a.config == 'shared' else hyp_ld
ref = {}
for d, h in zip(DOCS[a.split], hyp):
    ref.setdefault(int(d), []).append(h)
json.dump(dict(defer=[bool(x) for x in de], outputs={str(k): v for k, v in ref.items()}), open(os.path.join(a.out, f'{a.split}_offline_reference' + ('' if a.config == 'shared' else f'_{a.config}') + '.json'), 'w'), ensure_ascii=False)
print(json.dumps(dict(tau=float(tau), lam=lam, n_docs=len(docs), deferred=float(de.mean())), indent=1))
