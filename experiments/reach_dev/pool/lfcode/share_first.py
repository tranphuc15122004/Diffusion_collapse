"""How much of the difference between two drafts is tied to their first token. Descriptive; no model is run.

The drafts are independent and these arms write the first token in step 1, so two drafts that happen to start with the same token are distributed like two drafts that were made to share it. Per question:
    independent   mean difference over all pairs of drafts
    repeated      for every draft that has a partner (another draft with the same first token): mean difference to its partners
    worst         the same over all drafts, where a draft without a partner counts as 1, the largest difference there is. Rare first tokens may well lead to answers that differ more than two independent drafts do, so nothing
                  smaller would be a bound
Every question has the same weight. Printed: 1 - worst / independent, a crude lower bound of the share tied to the first token; 1 - repeated / independent on the questions that have partners, which describes repeated tokens only;
and the support, the part of the drafts that have a partner. For 1 - cosine there is no useful largest value and the bound is left out. This says where the differences lie once the first token is written first. It says nothing about why another order gives fewer answers.
Differences: another answer text; among right drafts only, another right answer; for open-ended text, 1 - cosine (BGE-M3), within one cell.
usage: python -m experiments.reach_dev.pool.lfcode.share_first cells.jsonl.gz sims.json data arm [arm ...]"""
import collections, gzip, json, re, sys
import numpy as np

norm = lambda t: re.sub(r'[^\w ]+', '', (t or '').lower()).strip()


def text(a, i, b, j): return float(norm(a['texts'][i]) != norm(b['texts'][j]))


def right(a, i, b, j):
    x, y = a['groups'][i], b['groups'][j]; return None if x is None or y is None else float(x != y)


def meaning(a, i, b, j): return 1 - a['sim'][i][j] if a is b else None  # similarities are stored within a cell


def question(cells, diff):
    """cells of one question, all seeds: (independent, repeated, worst, support); repeated is nan without any partner"""
    D = [(c, i) for c in cells for i in range(len(c['texts']))]; every, same, used = [], collections.defaultdict(list), set()
    for m in range(len(D)):
        for n in range(m):
            (a, i), (b, j) = D[m], D[n]; d = diff(a, i, b, j)
            if d is None: continue
            every.append(d); used |= {m, n}
            if a['head'][i] == b['head'][j]: same[m].append(d); same[n].append(d)
    if not every: return None
    v = [np.mean(x) for x in same.values()]; e = np.mean(every); return e, np.mean(v) if v else np.nan, (sum(v) + len(used) - len(v)) / len(used), len(v) / len(used)


def share(rows, diff, draws=20000, seed=0):
    G = collections.defaultdict(list)
    for r in rows: G[r['id']].append(r)
    x = np.array([v for v in (question(c, diff) for _, c in sorted(G.items())) if v]); rng = np.random.default_rng(seed)
    def part(z, k):  # 1 - ratio of the means, 95% bootstrap interval over questions
        b = z[rng.integers(0, len(z), (draws, len(z)))].mean(1); s = z.mean(0); lo, hi = np.percentile(1 - b[:, k] / b[:, 0], [2.5, 97.5]); return float(1 - s[k] / s[0]), float(lo), float(hi)
    has = x[~np.isnan(x[:, 1])]
    return dict(independent=float(x[:, 0].mean()), low=None if diff is meaning else part(np.delete(x, 1, 1), 1), repeated=part(has, 1), support=float(x[:, 3].mean()), n=len(x), n_repeated=len(has))


def main(cells, sims, data, *arms):
    R = [r for r in map(json.loads, filter(str.strip, gzip.open(cells, 'rt'))) if r['data'] == data and r['arm'] in arms]; Z = json.load(open(sims)); out = {}
    for m in ('llada', 'dream'):
        for a in arms:
            X = [dict(r, sim=Z.get(f"{r['folder']}|{r['data']}|{r['arm']}|{r['seed']}|{r['id']}")) for r in R if (r.get('model') or 'llada') == m and r['arm'] == a]
            if len({r['id'] for r in X}) < 10: continue
            for name, d in ((('another meaning', meaning),) if X[0]['sim'] else (('another answer', text), ('another right answer', right))):
                v = out[m, a, name] = share(X, d); f = lambda t: '%.0f%% [%.0f; %.0f]' % tuple(100 * z for z in t) if t else '-'
                print(f"{m:6s} {a:10s} {name:22s} independent {v['independent']:.3f} | tied to the first token, at least {f(v['low'])} (n={v['n']}) | on repeated first tokens {f(v['repeated'])} (n={v['n_repeated']}) | drafts with a partner {100 * v['support']:.0f}%")
    return out


if __name__ == '__main__':
    main(*sys.argv[1:])
