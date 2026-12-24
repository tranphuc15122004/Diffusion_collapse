"""Does the opening of an open-ended text decide how different the whole text is? Pairs of drafts of the same prompt, 30 development prompts of InfiniteChats, LLaDA, chat, 128 tokens, 2 seeds (budget: 1), our arms and the partner's development arms.
distance = 1 - cosine similarity (BGE-M3) of the full texts; shared opening = number of equal words from the start. usage: python -m experiments.reach_dev.pool.lfcode.opening_and_text"""
import collections, json, re
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.lfcode.night_tables import interval, lines
from src.metrics.h1_h2 import per_sample_fourgram_repeat
from src.metrics.knowledge import classify_open_outcome_symmetric

N = Path(__file__).parent / 'night'; BINS = ((0, 0), (1, 1), (2, 3), (4, 7), (8, 999))
words = lambda t: [w for w in (re.sub(r'^\W+|\W+$', '', x).lower() for x in (t or '').split()) if w]
valid = lambda t: classify_open_outcome_symmetric((t or '').strip()) == 'substantive' and per_sample_fourgram_repeat((t or '').strip()) < .05


def shared(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]: n += 1
    return n


def pairs():
    sims = {f: json.loads((N / f).read_text()) for f in ('open_dev_sims.json', 'open_dev_sims_open.json', 'partner_sims.json', 'night_sims.json')}; k = lambda r: f"{r['arm']}|{r['seed']}|{r['id']}"
    src = [(r, sims['open_dev_sims.json'][k(r)]) for r in lines(N.parent.parent / 'm3lf/open_dev.jsonl.gz')] + [(r, sims['open_dev_sims_open.json'][k(r)]) for r in lines(N / 'open_dev_open.gz')] + [(r, sims['partner_sims.json'][k(r)]) for r in lines(N / 'partner_open.gz') if r['arm'] != 'official_taps']  # TAPS: this file holds the run before its fix
    src += [(r, sims['night_sims.json'][f"night_dev|infchat|{k(r)}"]) for r in lines(N / 'night_cells.jsonl.gz') if r['folder'] == 'night_dev' and r['data'] == 'infchat']
    for r, S in src:
        t, ok = [words(x) for x in r['texts']], [valid(x) for x in r['texts']]
        for i in range(8):
            for j in range(i): yield r['arm'], r['id'], r['seed'], shared(t[i], t[j]), 1 - S[i][j], ok[i] and ok[j], t[i] == t[j]


P = list(pairs()); arms = sorted({p[0] for p in P}); ids = sorted({p[1] for p in P}); part = lambda n: next(b for b in BINS if b[0] <= n <= b[1])
print('arm | pairs with the same first word | mean distance: all valid pairs, same first word, other first word | share of valid pairs')
for a in arms:
    A = [p for p in P if p[0] == a]; V = [p for p in A if p[5]]; m = lambda c: np.mean([p[4] for p in V if c(p)]) if any(c(p) for p in V) else np.nan
    print(f'{a:16s} {np.mean([p[3] > 0 for p in V]) if V else np.nan:.2f} | {m(lambda p: 1):.3f} {m(lambda p: p[3] > 0):.3f} {m(lambda p: p[3] == 0):.3f} | {len(V) / len(A):.2f}')
V = [p for p in P if p[5] and p[0] != 'official_srd']; cell = collections.defaultdict(lambda: collections.defaultdict(list))
for a, q, s, n, d, _, same in V: cell[a, q, s][part(n)].append(d)
print('\ndistance by shared opening (words), pooled over orders; mean of prompts [95% interval over prompts], prompts')
for b in BINS:
    per = [np.mean([x for (a, i, s), c in cell.items() if i == q for x in c.get(b, ())]) if any(i == q and b in c for (a, i, s), c in cell.items()) else np.nan for q in ids]; v = np.array([x for x in per if x == x]); print(b, '%.3f [%.3f, %.3f]' % interval(v), len(v))
g = collections.defaultdict(list)  # inside one cell (same order, prompt, seed): other first word minus same first word
for (a, q, s), c in cell.items():
    x, y = [d for b, v in c.items() if b[0] == 0 for d in v], [d for b, v in c.items() if b[0] > 0 for d in v]
    if x and y: g[q].append(np.mean(x) - np.mean(y))
v = np.array([np.mean(x) for x in g.values()]); print('\ninside one cell: other first word minus same first word %.3f [%.3f, %.3f]' % interval(v), len(v), 'prompts')
print('\nwhere the gain over another order comes from: change of the mean distance = share of same-first-word pairs (composition) + distance inside each kind of pair')
for new in ('open', 'budget'):
    for old in ('lfstart2', 'm3', 'tlc10', 'egi_paper', 'official_tlc'):
        out = []
        for q in ids:
            A, B = ([p for p in V if p[0] == z and p[1] == q and p[2] in {p[2] for p in V if p[0] == 'budget'} | ({101, 202} if new == 'open' else set())] for z in (new, old))
            if not A or not B: continue
            w = [np.mean([p[3] > 0 for p in X]) for X in (A, B)]; mid = lambda same: [np.mean([p[4] for p in X if (p[3] > 0) == same]) if any((p[3] > 0) == same for p in X) else np.nan for X in (A, B)]; s, o = mid(True), mid(False)
            s = [np.nanmean(s) if x != x else x for x in s]; o = [np.nanmean(o) if x != x else x for x in o]
            if any(x != x for x in s + o): s = [x if x == x else y for x, y in zip(s, o)]; o = [x if x == x else y for x, y in zip(o, s)]
            total = np.mean([p[4] for p in A]) - np.mean([p[4] for p in B]); comp = (w[0] - w[1]) * ((s[0] + s[1]) / 2 - (o[0] + o[1]) / 2); out.append((total, comp, total - comp))
        out = np.array(out); print(f'{new:7s} - {old:14s} {len(out)} prompts | total %+.3f [%+.3f, %+.3f]' % interval(out[:, 0]), '| fewer equal openings %+.3f [%+.3f, %+.3f]' % interval(out[:, 1]), '| rest %+.3f [%+.3f, %+.3f]' % interval(out[:, 2]))
