"""python score_kind.py FILE...: how well the filled leaves tell short requests from long ones. A request is short if more than half of the chance of its leaves belongs to texts that end within twelve tokens."""
import json, math, sys
for f in sys.argv[1:]:
    S = {}
    for r in map(json.loads, open(f)): w = [(math.exp(l[0]), l[2] < 12 or l[1]) for l in r['leaves']]; S.setdefault(r['long'], []).append(sum(a for a, b in w if b) / sum(a for a, _ in w))
    for long, x in sorted(S.items()): x.sort(); print(f, 'LONG' if long else 'short', len(x), 'requests, called right', sum((v <= .5) == long for v in x), '(%.0f%%)' % (100 * sum((v <= .5) == long for v in x) / len(x)), '| smallest', [round(v, 2) for v in x[:6]], 'median', round(x[len(x) // 2], 2), 'largest', [round(v, 2) for v in x[-6:]])
