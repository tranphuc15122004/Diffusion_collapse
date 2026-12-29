"""Three points raised by the reviews of 29/12/2026, recomputed from stored drafts of the locked versions. No model runs and nothing here is used to choose a new version.
usage, from the project root: PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore experiments/reach_dev/pool/next/recheck.py"""
import collections, gzip, json, re, tarfile
from math import comb
import numpy as np
from src.metrics.knowledge import _match_entity, clean_qa_prediction, is_refusal, normalize_text
P = 'experiments/reach_dev/pool/'; SEEDS = (404, 505, 606, 707, 808); rng = np.random.default_rng(0)
Q = {r['id']: r for r in map(json.loads, open('data/frozen/coverageqa.jsonl'))}
def U(g, m): return sum(1 - comb(len(g) - c, m) / comb(len(g), m) for c in collections.Counter(g).values()) if m else 0.
def ci(v):  # v: one number for each question
    v = np.array(v); b = v[rng.integers(len(v), size=(20000, len(v)))].mean(1); return f'{v.mean():+.3f} [{np.quantile(b, .025):+.3f}, {np.quantile(b, .975):+.3f}]'
ok = lambda g: [x for x in g if x is not None]
print('=== 1. Replay: does the gain of drawing early depend on the token being visible? (early minus late when visible) minus (early minus late when hidden)')
T = collections.defaultdict(lambda: collections.defaultdict(list))
with tarfile.open(P + 'scout_run/ket_qua_1card_2026-12-29/ket_qua_1card.tar.gz') as f:
    for r in map(json.loads, f.extractfile('ket_qua_1card/cells.jsonl')):
        if r['data'] == 'T': T[r['model']][r['id']].append([ok(r['conditions'][a]['groups']) for a in ('early_visible', 'late_visible', 'early_hidden', 'late_hidden')])
sign = np.array([1, -1, -1, 1])
for m, D in T.items():
    raw, acc, mat = [], [], []
    for cells in D.values():
        raw.append(np.mean([sign @ [len(set(g)) for g in c] for c in cells])); acc.append(np.mean([sign @ [12.5 * len(g) for g in c] for c in cells])); mat.append(np.mean([sign @ [U(g, min(map(len, c))) for g in c] for c in cells]))
    print(f'  {m:5s} {len(D)} questions | different answers {ci(raw)} | at equal numbers of right drafts {ci(mat)} | accuracy, points {ci(acc)}')
C = collections.defaultdict(dict)
with gzip.open(P + 'lfcode/night/b200/gop/cells_slim.jsonl.gz', 'rt') as f:
    for r in map(json.loads, f):
        if r['data'] == 'covtest' and r['prompt_mode'] == 'chat_template' and r['model'] in ('llada', 'dream') and r['arm'] in ('openfirst', 'det_post', 'egi_paper'): C[r['model'], r['arm']][r['id'], r['seed']] = (r['texts'], r['groups'])
ids = sorted({i for i, _ in C['llada', 'openfirst']}); rest = [i for i in ids if Q[i]['category'] != 'country']
print(f'=== 2. Without the {len(ids) - len(rest)} questions about countries ({len(rest)} left): SCOUT minus the other')
def compare(G, m, other, which):
    d, a = [], []
    for i in which:
        x, y = ([ok(G[m, k][i, s]) for s in SEEDS] for k in ('openfirst', other))
        d.append(np.mean([U(g, min(len(g), len(h))) - U(h, min(len(g), len(h))) for g in x for h in y])); a.append(12.5 * (np.mean([len(g) for g in x]) - np.mean([len(h) for h in y])))
    return f'at equal numbers of right drafts {ci(d)} | accuracy {ci(a)}'
old = {k: {c: v[1] for c, v in d.items()} for k, d in C.items()}
for m in ('llada', 'dream'):
    for o in ('det_post', 'egi_paper'): print(f'  {m:5s} {o:9s} all: {compare(old, m, o, ids)}'); print(f'  {"":15s} no countries: {compare(old, m, o, rest)}')
print('=== 3. The matcher returns the first group that fits. How many accepted names does it send to another group, and what changes when an exact name wins?')
def first(p, item, exact):
    p = normalize_text(clean_qa_prediction(p))
    if exact:
        for k, g in enumerate(item['answers']):
            if any(normalize_text(a) == p for a in g): return k
        fits = [(len(normalize_text(a)), -k) for k, g in enumerate(item['answers']) for a in g if _match_entity(p, a, item['category'])]
        return -max(fits)[1] if fits else None
    return next((k for k, g in enumerate(item['answers']) if any(_match_entity(p, a, item['category']) for a in g)), None)
wrong, total, qs, shared = 0, 0, set(), 0
for i in ids:
    where = collections.defaultdict(set)
    for k, g in enumerate(Q[i]['answers']):
        for a in g: where[normalize_text(a)].add(k)
    shared += sum(len(v) > 1 for v in where.values())
    for k, g in enumerate(Q[i]['answers']):
        for a in g:
            total += 1
            if first(a, Q[i], False) != k: wrong += 1; qs.add(i)
print(f'  {wrong} of {total} accepted names of the {len(ids)} questions go to another group ({len(qs)} questions); {shared} names stand in two groups of one question')
new, moved = {}, collections.Counter()
for k, d in C.items():
    new[k] = {}
    for c, (texts, g) in d.items():
        v = [None if x is None else first(t, Q[c[0]], True) for t, x in zip(texts, g)]; new[k][c] = v; moved[k] += sum(a != b for a, b in zip(v, g))
for m in ('llada', 'dream'):
    for a in ('det_post', 'egi_paper', 'openfirst'):
        n = lambda G: np.mean([len(set(ok(g))) for g in G[m, a].values()]); print(f'  {m:5s} {a:9s} different answers {n(old):.3f} -> {n(new):.3f} | drafts whose group changes {moved[m, a]} of {8 * len(C[m, a])}')
    print('   ', m, 'against EGI:', compare(new, m, 'egi_paper', ids)); print('   ', m, 'against Det:', compare(new, m, 'det_post', ids))
