"""Core utilities: word alignment, data-derived edit tags, segmentation, edit-level scoring.

All functions are deterministic. Edit tags follow the data-derived idea of
Alhafni & Habash (2025): a tag describes the character-level transformation of one
source word into its aligned target span, abstracted as prefix/suffix rewrites so the
same tag applies to many words.
"""
from functools import lru_cache

SENT_END = {'.', '؟', '!', '?'}
KEEP = 'K'
DELETE = 'D'


@lru_cache(maxsize=1_000_000)
def char_ed(a: str, b: str) -> int:
    """Plain Levenshtein distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    return 2.0 * char_ed(a, b) / max(len(a), len(b))


def align_words(src, tgt):
    """Weighted Levenshtein word alignment.

    Returns spans: list of length len(src)+1. spans[0] holds target words inserted
    before the first source word; spans[i+1] holds the target words that replace
    source word i (its substitute plus any words inserted directly after it).
    An empty list means the source word is deleted.
    """
    n, m = len(src), len(tgt)
    INF = float('inf')
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    B = [[None] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            d = D[i][j]
            if d == INF:
                continue
            if i < n and j < m:
                c = d + sub_cost(src[i], tgt[j])
                if c < D[i + 1][j + 1]:
                    D[i + 1][j + 1] = c; B[i + 1][j + 1] = 'S'
            if i < n:
                c = d + 1.0
                if c < D[i + 1][j]:
                    D[i + 1][j] = c; B[i + 1][j] = 'D'
            if j < m:
                c = d + 1.0
                if c < D[i][j + 1]:
                    D[i][j + 1] = c; B[i][j + 1] = 'I'
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        b = B[i][j]
        ops.append(b)
        if b == 'S':
            i -= 1; j -= 1
        elif b == 'D':
            i -= 1
        else:
            j -= 1
    ops.reverse()
    spans = [[] for _ in range(n + 1)]
    i = j = 0
    for op in ops:
        if op == 'S':
            spans[i + 1].append(tgt[j]); i += 1; j += 1
        elif op == 'D':
            i += 1
        else:  # insertion attaches to the previous source word (or the leading slot)
            spans[i].append(tgt[j]); j += 1
    return spans


def derive_tag(word: str, span) -> str:
    """Abstract the transformation word -> ' '.join(span) as a prefix/suffix rewrite."""
    out = ' '.join(span)
    if out == word:
        return KEEP
    if not span:
        return DELETE
    # longest common substring anchors the rewrite
    best = (0, 0, 0)
    for a in range(len(word)):
        for b in range(len(out)):
            k = 0
            while a + k < len(word) and b + k < len(out) and word[a + k] == out[b + k]:
                k += 1
            if k > best[0]:
                best = (k, a, b)
    k, a, b = best
    if k == 0:
        return 'R|' + out
    pre_del, pre_ins = a, out[:b]
    suf_del, suf_ins = len(word) - (a + k), out[b + k:]
    return f'E|{pre_del}|{pre_ins}|{suf_del}|{suf_ins}'


def apply_tag(word: str, tag: str) -> str:
    """Apply a tag to a source word. Returns the output string ('' = deletion)."""
    if tag == KEEP:
        return word
    if tag == DELETE:
        return ''
    if tag.startswith('R|'):
        return tag[2:]
    # GECToR-style word-level tags (baseline)
    if tag.startswith('R_'):
        return tag[2:]
    if tag.startswith('A_'):
        return word + ' ' + tag[2:]
    if tag.startswith('RA_'):
        return ' '.join(tag[3:].split('_', 1))
    _, pd, pi, sd, si = tag.split('|', 4)
    pd, sd = int(pd), int(sd)
    if pd + sd > len(word):
        return word  # tag not applicable: keep
    return pi + word[pd:len(word) - sd] + si


def segment_pair(src, tgt, max_len=60):
    """Split an aligned document into sentence-level (src, tgt) pairs.

    Cuts after a source sentence-final punctuation mark that is kept unchanged, and
    after a kept comma when a segment exceeds max_len words. The leading insertion slot
    is attached to the first segment.
    """
    spans = align_words(src, tgt)
    segs = []
    cur_s, cur_t = [], list(spans[0])
    for i, w in enumerate(src):
        cur_s.append(w); cur_t.extend(spans[i + 1])
        kept = spans[i + 1] == [w]
        if kept and (w in SENT_END or (w == '،' and len(cur_s) >= max_len)):
            segs.append((cur_s, cur_t)); cur_s, cur_t = [], []
    if cur_s:
        segs.append((cur_s, cur_t))
    elif cur_t and segs:
        segs[-1] = (segs[-1][0], segs[-1][1] + cur_t)
    return segs


def edits(src, out):
    """Edit set of an output relative to its source: {(slot, replacement_string)}.

    slot 0 = insertion before the first word; slot i+1 = source word i.
    """
    spans = align_words(src, out)
    E = set()
    if spans[0]:
        E.add((0, ' '.join(spans[0])))
    for i, w in enumerate(src):
        s = ' '.join(spans[i + 1])
        if s != w:
            E.add((i + 1, s))
    return E


def score(srcs, hyps, refs, beta=0.5):
    """Corpus-level edit P/R/F_beta plus over-correction statistics.

    Over-correction: a hypothesis edit at a slot where the reference makes no edit.
    seg_oc = fraction of segments with >= 1 over-correction;
    tok_oc = over-corrections / number of reference-unchanged slots.
    """
    tp = fp = fn = 0
    oc_tokens = keep_slots = oc_segs = 0
    for s, h, r in zip(srcs, hyps, refs):
        H, G = edits(s, h), edits(s, r)
        tp += len(H & G); fp += len(H - G); fn += len(G - H)
        gslots = {e[0] for e in G}
        oc = sum(1 for e in H if e[0] not in gslots)
        oc_tokens += oc
        keep_slots += (len(s) + 1) - len(gslots)
        oc_segs += oc > 0
    P = tp / (tp + fp) if tp + fp else 1.0
    R = tp / (tp + fn) if tp + fn else 1.0
    b2 = beta * beta
    F = (1 + b2) * P * R / (b2 * P + R) if P + R else 0.0
    return dict(P=P, R=R, F05=F, tp=tp, fp=fp, fn=fn,
                seg_oc=oc_segs / max(1, len(srcs)), tok_oc=oc_tokens / max(1, keep_slots))


def segment_source_only(src, tgt, max_len=60):
    """Reference-free segmentation for deployment and evaluation (revision after review):
    cut after every source sentence-final punctuation token, and after a source comma once a segment
    exceeds max_len words. The cut points depend on the source text only; the aligned reference spans
    are attached afterwards for scoring."""
    spans = align_words(src, tgt)
    segs = []
    cur_s, cur_t = [], list(spans[0])
    for i, w in enumerate(src):
        cur_s.append(w); cur_t.extend(spans[i + 1])
        if w in SENT_END or (w == '،' and len(cur_s) >= max_len):
            segs.append((cur_s, cur_t)); cur_s, cur_t = [], []
    if cur_s:
        segs.append((cur_s, cur_t))
    elif cur_t and segs:
        segs[-1] = (segs[-1][0], segs[-1][1] + cur_t)
    return segs
