"""Joins the ratings with the key and prints what PREREG.md fixes; writes rate.json. From the project root: PYTHONPATH=$PWD python -W ignore -m experiments.reach_dev.pool.next.rate.score RESULT_FOLDER_OF_THIS_PACKAGE [key.json.gz texts.jsonl]"""
import collections, gzip, json, sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.next.rate import pack
from experiments.reach_dev.pool.next.rate.data import ARMS, MODELS
from src.metrics.h1_h2 import per_sample_fourgram_repeat
from src.metrics.knowledge import classify_open_outcome_symmetric
HERE = Path(__file__).parent; JUDGES = ('prometheus', 'skywork')


def ci(x, n=10000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; b = np.random.default_rng(0).choice(x, (n, len(x))).mean(1); return [float(x.mean()), *map(float, np.percentile(b, [2.5, 97.5]))]


def main(folder, key=HERE / 'key.json.gz', texts=HERE / 'texts.jsonl'):
    K = json.load(gzip.open(key, 'rt')); T = {t['id']: t['text'] for t in map(json.loads, open(texts, encoding='utf-8'))}; V, forced = {j: {} for j in JUDGES}, collections.Counter()
    for r in pack.rows(Path(folder) / 'cells.jsonl'):
        if r['data'] == 'texts':
            for x in r['rates']: V[r['model']][x['id']] = x['score']; forced[r['model']] += bool(x.get('forced'))
    for j in JUDGES: assert set(V[j]) == set(T), (j, len(V[j]), len(T))
    for i, t in T.items():
        if not t: V['prometheus'][i] = 1
    words = {i: len(t.split()) for i, t in T.items()}; usable = {i: classify_open_outcome_symmetric(t) == 'substantive' and per_sample_fourgram_repeat(t) < .05 for i, t in T.items()}
    G = collections.defaultdict(dict)  # (model, arm) -> prompt -> list of batches
    for k, ids in K.items(): m, a, s, q = k.split('|'); G[m, a].setdefault(q, []).append(ids)
    out = dict(forced=dict(forced), texts=len(T))
    for m in MODELS:
        qs = sorted(G[m, 'twig'])
        for a in (*ARMS, 'twig'):
            row = dict(words=float(np.mean([np.mean([words[i] for b in G[m, a][q] for i in b]) for q in qs])))
            for j in JUDGES:
                v = V[j]; mean = lambda a, ok=lambda i: True: [np.nanmean([np.mean(x) if (x := [v[i] for i in b if ok(i)]) else np.nan for b in G[m, a][q]]) if any(ok(i) for b in G[m, a][q] for i in b) else np.nan for q in qs]
                row[j] = dict(mean=float(np.mean(mean(a))), usable=float(np.nanmean(mean(a, usable.get))))
                if a == 'twig': continue
                row[j]['gap'] = ci(np.subtract(mean('twig'), mean(a))); row[j]['gap_usable'] = ci(np.subtract(mean('twig', usable.get), mean(a, usable.get))); win, near = [], []
                for q in qs:
                    A, B = ([i for b in G[m, z][q] for i in b] for z in ('twig', a)); x, y, w, u = (np.array([f[i] for i in I], float) for f, I in ((v, A), (v, B), (words, A), (words, B)))
                    w1 = (x[:, None] > y) + .5 * (x[:, None] == y); close = np.minimum(w[:, None], u) >= .8 * np.maximum(w[:, None], u); close &= np.maximum(w[:, None], u) > 0
                    win.append(100 * w1.mean()); near.append(100 * w1[close].mean() if close.any() else np.nan)
                row[j].update(win=ci(win), win_near=ci(near), prompts_near=int(np.sum(~np.isnan(near))))
            out[f'{m} {a}'] = row
    (Path(folder) / 'rate.json').write_text(json.dumps(out, indent=1)); f = lambda v, k: f'{v[0]:+.{k}f} [{v[1]:+.{k}f}, {v[2]:+.{k}f}]'; print('forced', dict(forced), 'of', len(T))
    for j in JUDGES:
        for m in MODELS:
            print(f'\n{j}, {m}: mean | words | TWIG minus it | TWIG wins % | wins %, similar length (prompts) | TWIG minus it, usable drafts')
            for a in ('twig', *ARMS):
                r = out[f'{m} {a}']; x = r[j]; print(f"{a:10s} {x['mean']:7.3f} {r['words']:5.1f}" + ('' if a == 'twig' else f"  {f(x['gap'], 3)}  {f(x['win'], 1)}  {f(x['win_near'], 1)} ({x['prompts_near']})  {f(x['gap_usable'], 3)}"))
    return out


if __name__ == '__main__': main(*sys.argv[1:4])
