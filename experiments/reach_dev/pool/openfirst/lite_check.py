"""Can OpenFirst be made shorter without losing its scores? Check of the proposal "OpenFirst-Lite": 8 options, the list as the only question, no open/closed gate, no order of its own.

Parts 1 to 3: expected values on development questions (see dev_table.py), at the mean Recall@8 of the locked version. Part 4: finished runs on the open-ended test prompts, seeds 404 and 505; it describes the locked
variants and must not be used to choose a new one.
usage: python -m experiments.reach_dev.pool.openfirst.lite_check      needs the local archives in lfcode/night"""
import collections, gzip, json
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.lfcode.five_seeds import bad
from experiments.reach_dev.pool.openfirst.dev_table import KEYS, LOCKED, ROWS, THREE, law, mean, minus, soft, table

COV, OWN = ([k for k in KEYS if k[1] == d] for d in ('dev50', 'newq2'))
CELLS = Path(__file__).parents[1] / 'lfcode/night/b200/gop/cells_slim.jsonl.gz'


def equal(f):
    """the exponent at which the table f(exponent) has the mean Recall@8 of the locked version"""
    lo, hi = 0., 20.
    for _ in range(18):
        w = (lo + hi) / 2; lo, hi = (w, hi) if mean(table(f(w)), 2) >= mean(LOCKED, 2) else (lo, w)
    return lo


def line(name, ask, most=16):
    f = lambda w: law(.25, w, ask, most); w = equal(f); t = table(f(w)); return mean(t, 0), f'   {name:34s} exponent {w:5.2f}: {minus(t, 0)} | {minus(t, 0, COV)} | {minus(t, 0, OWN)}'


def no_gate(w, ask, most, words):
    """an option whose completion has not ended gets s = 0; token counts are not stored, so a completion of `words` words or more counts as not ended"""
    def q(r):
        s = np.mean([r['s'][a][:most] for a in ask], 0).copy(); s[[len(x.split()) >= words for x in r['text'][:most]]] = 0.; return soft(.25 * np.log(np.maximum(r['p'][:most], 1e-12)) + w * s)
    return q


def open_text():
    rng, D = np.random.default_rng(0), collections.defaultdict(lambda: collections.defaultdict(list))
    for l in gzip.open(CELLS, 'rt'):
        r = json.loads(l)
        if r['data'] == 'inftest' and r['model'] in ('llada', 'dream') and int(r['seed']) in (404, 505): D[r['model'], r['arm']][r['id']].append(np.mean([bad(t) for t in r['texts']]))
    for m in ('llada', 'dream'):
        A = {a: {i: np.mean(v) for i, v in D[m, a].items()} for a in ('openfirst', 'lead', 'opendet', 'lfstart2', 'm3', 'det_post')}; print(f'   {m:6s}', ', '.join('%s %.1f%%' % (a, np.mean(list(v.values()))) for a, v in A.items()))
        for a, b in (('opendet', 'openfirst'), ('lead', 'lfstart2')):
            d = np.array([A[a][i] - A[b][i] for i in sorted(A[a])]); x = d[rng.integers(0, len(d), (20000, len(d)))].mean(1); print('          %s minus %s: %+.1f [%+.1f; %+.1f]' % (a, b, d.mean(), *np.percentile(x, [2.5, 97.5])))


if __name__ == '__main__':
    print('Acc minus the locked version at the same mean Recall@8: all | 50 questions of CoverageQA | 120 of our own'); print('1. one question instead of three, 16 options')
    print('\n'.join(x for _, x in sorted((line(a, (a,)) for a in ROWS[KEYS[0]][0]['s'] if a != 'wrong'), reverse=True)))
    print('2. fewer options')
    for n, ask in (('three questions', THREE), ('conditions', ('conditions',)), ('list both ways', ('list both ways',))): print('\n'.join(line(f'{n}, {m} options', ask, m)[1] for m in (8, 12, 16)))
    print('3. no gate on closed questions: change against the same table with every option judged')
    for n, ask, m in (('three questions', THREE, 16), ('conditions', ('conditions',), 16), ('list both ways', ('list both ways',), 8)):
        w = equal(lambda w: law(.25, w, ask, m)); a = table(law(.25, w, ask, m)); print(f'   {n}, {m} options:', '; '.join('%d words: Acc %+.2f, Recall@8 %+.2f' % (c, *(np.mean([(b[k][:, j] - a[k][:, j]).mean() for k in KEYS]) for j in (0, 2))) for c in (6, 8) for b in [table(no_gate(w, ask, m, c))]))
    print('4. broken drafts on 50 open-ended test prompts'); open_text()
