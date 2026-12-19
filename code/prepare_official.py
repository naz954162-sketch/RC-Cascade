"""Official QALB splits (QALB 0.9.1 release, as shipped in CAMeL-Lab/arabic-gec): segment, derive edit tags, build inventory.

Train: QALB-2014 L1 train (reference-aligned segmentation; references are available at training time).
Calibration/design: QALB-2014 L1 dev. Test: QALB-2014 L1 test, QALB-2015 L1 test, QALB-2015 L2 test.
Evaluation segments are cut from the source text only (stage S1).
Outputs (under $RC_WORKDIR/.cache/off/): prep.pkl (train+eval, for training), prep_eval.pkl (eval splits),
docs.pkl (document-level source/reference text and M2 paths); data/off_data_stats.csv, data/off_oracle_tag_bound.csv.
"""
import sys, os, pathlib, pickle, collections, json
import pandas as pd
sys.path.insert(0, os.path.abspath('code')); import gec_core as g

W = pathlib.Path(os.environ['RC_WORKDIR']); C = W / '.cache' / 'off'; C.mkdir(parents=True, exist_ok=True)
Q = pathlib.Path(os.environ.get('QALB_DIR', '/tmp/agec/data/gec/QALB-0.9.1-Dec03-2021-SharedTasks/data'))
FILES = {'train': '2014/train/QALB-2014-L1-Train', 'val': '2014/dev/QALB-2014-L1-Dev', 'test': '2014/test/QALB-2014-L1-Test',
         'test15': '2015/test/QALB-2015-L1-Test', 'l2test': '2015/test/QALB-2015-L2-Test'}


def read(k):
    src = open(Q / f'{FILES[k]}.sent.no_ids', encoding='utf8').read().split('\n')
    cor = open(Q / f'{FILES[k]}.cor.no_ids', encoding='utf8').read().split('\n')
    src, cor = [s for s in src if s.strip()], [c for c in cor]
    cor = cor[:len(src)]
    assert len(src) == len(cor), k
    return [s.split() for s in src], [c.split() for c in cor]


D = {k: read(k) for k in FILES}
S = {}
for k, (src, cor) in D.items():
    seg = g.segment_pair if k == 'train' else g.segment_source_only
    S[k] = [(di, ss, tt) for di, (s, c) in enumerate(zip(src, cor)) for ss, tt in seg(s, c)]


def tags_for(ss, tt):
    sp = g.align_words(ss, tt); lead = sp[0]
    return [g.derive_tag(w, (lead + sp[1]) if i == 0 else sp[i + 1]) for i, w in enumerate(ss)]


T = {k: [tags_for(ss, tt) for _, ss, tt in v] for k, v in S.items()}
cnt = collections.Counter(t for seq in T['train'] for t in seq)
MC = 5; inv = ['K'] + sorted([t for t, c in cnt.items() if c >= MC and t != 'K'], key=lambda t: -cnt[t]); tid = {t: i for i, t in enumerate(inv)}
EV = ['val', 'test', 'test15', 'l2test']
pickle.dump(dict(S=S, T=T, inv=inv, cnt=dict(cnt)), open(C / 'prep.pkl', 'wb'))
pickle.dump(dict(S={k: S[k] for k in EV}, T={k: T[k] for k in EV}, inv=inv), open(C / 'prep_eval.pkl', 'wb'))
pickle.dump(dict(src={k: D[k][0] for k in EV}, cor={k: D[k][1] for k in EV}, m2={k: str(Q / f'{FILES[k]}.m2') for k in EV}), open(C / 'docs.pkl', 'wb'))


def oracle(k):
    hyps = [' '.join(o for o in [g.apply_tag(w, t if t in tid else 'K') for w, t in zip(ss, tg)] if o).split() for (_, ss, tt), tg in zip(S[k], T[k])]
    return g.score([s for _, s, _ in S[k]], hyps, [t for _, _, t in S[k]])


os.makedirs('data', exist_ok=True)
pd.DataFrame([dict(split=k, docs=len(D[k][0]), segments=len(v), words=sum(len(s) for _, s, _ in v),
                   edit_rate=sum(sum(t != 'K' for t in tg) for tg in T[k]) / sum(len(s) for _, s, _ in v)) for k, v in S.items()]).to_csv('data/off_data_stats.csv', index=False)
pd.DataFrame([dict(split=k, **{m: oracle(k)[m] for m in ['P', 'R', 'F05']}) for k in EV]).to_csv('data/off_oracle_tag_bound.csv', index=False)
json.dump(dict(min_count=MC, n_tags=len(inv), source='QALB 0.9.1 (CAMeL-Lab/arabic-gec data/gec)'), open('data/off_tag_inventory_meta.json', 'w'))
print(pd.read_csv('data/off_data_stats.csv').to_string()); print(pd.read_csv('data/off_oracle_tag_bound.csv').round(4).to_string()); print('tags', len(inv))
