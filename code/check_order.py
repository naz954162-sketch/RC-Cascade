"""Check that figures, tables and references are numbered in order of first citation."""
import re, sys, pathlib
P = pathlib.Path(sys.argv[1]); main = (P/'main.tex').read_text()
def expand(t):
    return re.sub(r'\\input\{([^}]+)\}', lambda m: expand((P/(m.group(1) if m.group(1).endswith('.tex') else m.group(1)+'.tex')).read_text()) if (P/(m.group(1) if m.group(1).endswith('.tex') else m.group(1)+'.tex')).exists() else '', t)
body = expand(main.split('\\begin{document}')[1])
body = re.sub(r'(?<!\\)%.*', '', body)
aux = (P/'main.aux').read_text()
num = {m.group(1): m.group(2) for m in re.finditer(r'\\newlabel\{([^}]+)\}\{\{([^}]*)\}', aux)}
for pre in ['fig', 'tab', 'eq', 'sec', 'alg']:
    seen = []
    for m in re.finditer(r'\\[cC]ref\{([^}]+)\}', body):
        for k in m.group(1).split(','):
            k = k.strip()
            if k.startswith(pre+':') and k not in seen: seen.append(k)
    defined = [k for k in num if k.startswith(pre+':') and '@' not in k]
    if pre in ('fig', 'tab'):
        order = [num.get(k, '?') for k in seen]
        print(pre, 'first-citation order:', list(zip(seen, order)))
        print('  uncited:', [k for k in defined if k not in seen])
        try:
            ints = [int(o) for o in order]; print('  OK' if ints == sorted(ints) else '  OUT OF ORDER')
        except ValueError: print('  undefined numbers')
    elif pre == 'eq':
        print('eq uncited:', [k for k in defined if k not in seen])
cites = []
for m in re.finditer(r'\\cite[pt]?\{([^}]+)\}', body):
    for k in m.group(1).split(','):
        k = k.strip()
        if k not in cites: cites.append(k)
bib = {m.group(1): int(m.group(2)) for m in re.finditer(r'\\bibcite\{([^}]+)\}\{\{(\d+)\}', aux)}
o = [bib.get(k, -1) for k in cites]
print('refs cited', len(cites), 'in bib', len(bib), 'order OK' if o == sorted(o) else 'ORDER', o[:50])
