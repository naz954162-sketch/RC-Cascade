import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'code'))
import gec_core as g, riskctl as rc

def test_tags_roundtrip():
    assert g.apply_tag('ليضهر', g.derive_tag('ليضهر', ['ليظهر'])) == 'ليظهر'
    assert g.apply_tag('لوكان', g.derive_tag('لوكان', ['لو', 'كان'])) == 'لو كان'
    assert g.derive_tag('x', []) == 'D' and g.derive_tag('a', ['a']) == 'K'

def test_edits_and_score():
    s, t = 'a b c d'.split(), 'a x c d e'.split()
    assert g.edits(s, t) == {(2, 'x'), (4, 'd e')}
    assert abs(g.score([s], [t], [t])['F05'] - 1) < 1e-9

def test_crc_threshold_monotone():
    lams = np.round(np.arange(0, 1.0101, 0.01), 2)
    m = np.random.default_rng(0).uniform(-1, 1, 2000)
    L = (lams[None, :] <= m[:, None]).astype(float)
    lam, _ = rc.crc_threshold(L, lams, 0.1)
    assert (lam <= m).mean() <= 0.1 + 0.02
