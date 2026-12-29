"""How much does the short version of OpenFirst lose against the locked one (lfcode/openfirst.py)? Development data only: 50 questions of CoverageQA and 120 of our own, both models.

Parts 1 to 3 are expected values, not runs: a draft is taken to give the answer that its first token was completed to in the stored self-checks. Parts 4 and 5 use real development runs.
usage: python -m experiments.reach_dev.pool.openfirst.dev_table [example]      needs the local archive lfcode/night/nhap_2026-12-24.tgz"""
import collections, gzip, json, sys, tarfile
from pathlib import Path
import numpy as np
from src.metrics.knowledge import match_coverageqa_group

FILES = tarfile.open(Path(__file__).parents[1] / 'lfcode/night/nhap_2026-12-24.tgz'); NAMES = {Path(n).name: n for n in FILES.getnames()}
KEYS = [(m, d) for d in ('dev50', 'newq2') for m in ('llada', 'dream')]; THREE = ('conditions', 'dialog', 'list both ways'); CAP = 6.9; rng = np.random.default_rng(0)
lines = lambda name: [json.loads(x) for x in gzip.open(FILES.extractfile(NAMES[name]), 'rt') if x.strip()]
soft = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()


def rows():
    out = {k: [] for k in KEYS}
    for m, name in (('llada', 'check_probe.gz'), ('dream', 'check_probe_dream.gz')):
        for r in lines(name):
            o = r['options'][:16]; g = [match_coverageqa_group(x['text'], r['answers'], r['category']) if x['text'] else None for x in o]; ids = {v: i for i, v in enumerate(dict.fromkeys(v for v in g if v is not None))}
            out[m, r['data']].append(dict(id=r['id'], text=[x['text'] for x in o], p=np.array([x['p'] for x in o]), right=np.array([ids.get(v, -1) for v in g]), n=len(r['answers']), s={k: np.clip(np.array(v[:len(o)], float), -CAP, CAP) for k, v in r['score'].items()}))
    return out


ROWS = rows(); BOOT = {k: rng.integers(0, len(v), (4000, len(v))) for k, v in ROWS.items()}


def law(power, sharp, ask=('conditions',), most=16):
    """q proportional to p^power exp(sharp * mean log-odds)"""
    return lambda r: soft(power * np.log(np.maximum(r['p'][:most], 1e-12)) + sharp * np.mean([r['s'][k][:most] for k in ask], 0))


def table(q):
    """per group: questions x (accuracy, different right answers among eight independent drafts, Recall@8)"""
    def one(r):
        w = q(r); g = r['right'][:len(w)]; v = np.bincount(g[g >= 0], w[g >= 0]) if (g >= 0).any() else np.zeros(1); u = (1 - (1 - np.minimum(v, 1)) ** 8).sum()
        return 100 * v.sum(), u, 100 * u / r['n']
    return {k: np.array([one(r) for r in ROWS[k]]) for k in KEYS}


LOCKED = table(law(.25, 2.5, THREE)); mean = lambda t, j, keys=KEYS: np.mean([t[k][:, j].mean() for k in keys])


def minus(t, j, keys=KEYS):
    d = np.mean([(t[k][:, j] - LOCKED[k][:, j])[BOOT[k]].mean(1) for k in keys], 0)
    return '%+.1f [%+.1f; %+.1f]' % (mean(t, j, keys) - mean(LOCKED, j, keys), *np.percentile(d, [2.5, 97.5]))


def show(name, t):
    print(f'{name:44s}' + '  '.join('%5.1f/%.2f/%4.1f' % tuple(t[k].mean(0)) for k in KEYS) + '  | %.1f/%.2f/%.1f' % tuple(mean(t, j) for j in range(3)) + '  Acc ' + minus(t, 0))


def equal(power, ask):
    """as sharp as gives the mean Recall@8 of the locked law"""
    lo, hi = 0., 14.
    for _ in range(14):
        w = (lo + hi) / 2; lo, hi = (w, hi) if mean(table(law(power, w, ask)), 2) >= mean(LOCKED, 2) else (lo, w)
    return lo


def pairs():
    """a right and a wrong first token of the same question: how often does the score put the right one above?"""
    def auc(v, ok):
        a, b = v[ok], v[~ok]; return np.mean((a[:, None] > b[None]) + .5 * (a[:, None] == b[None])) if len(a) and len(b) else np.nan
    for name, f in (('confidence', lambda r: r['p']), ('one question', lambda r: r['s']['conditions']), ('three questions', lambda r: np.mean([r['s'][k] for k in THREE], 0))):
        print(f'   {name:41s}' + '  '.join('%-15s' % ('%.0f%%' % (100 * np.nanmean([auc(f(r), r['right'] >= 0) for r in ROWS[k]]))) for k in KEYS))


def order():
    """4. real runs on Dream, same table of first tokens: the first 16 cells from the left (ftl) or not (ftf)"""
    D = collections.defaultdict(dict)
    for r in lines('dopen_cells.gz'):
        if r['data'] == 'dev50' and r['model'] == 'dream':
            ok = [g for g in r['groups'] if g is not None]; D[r['arm']][r['id']] = np.array([100 * len(ok) / 8, len(set(ok)), 100 * len(set(ok)) / r['gold_count']])
    d = np.array([D['ftl'][i] - D['ftf'][i] for i in sorted(set(D['ftl']) & set(D['ftf']))]); b = d[rng.integers(0, len(d), (8000, len(d)))].mean(1)
    print(f'\n4. the first 16 cells from the left, minus free order (Dream, {len(d)} questions, real runs):', '; '.join('%s %+.2f [%+.2f; %+.2f]' % (n, x, *np.percentile(b[:, j], [2.5, 97.5])) for j, (n, x) in enumerate(zip(('Acc', 'answers', 'Recall@8'), d.mean(0)))))


def open_ended():
    """5. thirty open-ended requests, real runs with eight first tokens in proportion to p^(1/4); every pair of drafts is reweighted to equal shares"""
    from experiments.reach_dev.pool.m3lf.open_text import clean, classify_open_outcome_symmetric, per_sample_fourgram_repeat, score
    sims = json.load(FILES.extractfile(NAMES['dopen_sims.json'])); print('\n5. open-ended requests: SVP with first tokens in proportion to p^(1/4) (real runs), and the same drafts reweighted to equal shares')
    for m, arm in (('llada', 'open_b4'), ('dream', 'ftl')):
        pair = []
        for r in lines('dopen_cells.gz'):
            if (r['data'], r['model'], r['arm']) != ('infchat', m, arm) or not all(r['opening']): continue
            s = np.array(sims[f"{r['folder']}|infchat|{arm}|{r['seed']}|{r['id']}"]); good = np.array([classify_open_outcome_symmetric(clean(t)) == 'substantive' and per_sample_fourgram_repeat(clean(t)) < .05 for t in r['texts']]); real = score(r['texts'], s)['svp']; o = [x[0] for x in r['opening']]
            u = 1 / o[0][2] / np.array([x[3] for x in o]); W = np.outer(u, u); iu = np.triu_indices(8, 1); pair.append((real, real if o[0][2] < 2 else (((1 - s) * np.outer(good, good))[iu] * W[iu]).sum() / W[iu].sum()))
        e = np.array(pair); d = e[:, 1] - e[:, 0]; b = d[rng.integers(0, len(d), (5000, len(d)))].mean(1); print('   %-6s %d prompts: %.3f -> %.3f, difference %+.3f [%+.3f; %+.3f]' % (m, len(e), *e.mean(0), d.mean(), *np.percentile(b, [2.5, 97.5])))


def example(key, name):
    r = next(r for r in ROWS[key] if r['id'] == name); q, u = law(0, 4)(r), soft(np.log(r['p']) / .6); t = [table(lambda x, w=w: w if x is r else law(0, 4)(x))[key][[x is r for x in ROWS[key]]][0] for w in (u, q)]
    print(f'\n{" ".join(key)} {name}: accuracy {t[0][0]:.0f} -> {t[1][0]:.0f}, different right answers in eight drafts {t[0][1]:.2f} -> {t[1][1]:.2f} (left: the first token drawn at temperature .6)')
    for a, p, g, s, v in zip(r['text'], r['p'], r['right'], r['s']['conditions'], q): print(f'   {a:28s} p {p:.3f}   s {s:+.1f}   q {v:.2f}   {"right" if g >= 0 else "wrong"}')


if __name__ == '__main__':
    if sys.argv[1:] == ['example']:
        example(('llada', 'newq2'), 'newr_165'); example(('dream', 'newq2'), 'newr_164'); raise SystemExit
    print('Acc / different right answers / Recall@8, expected; last columns: mean of the four groups, and Acc minus the locked version with its 95% interval'); print(' ' * 44 + '  '.join('%-15s' % ' '.join(k) for k in KEYS))
    print('1. what is left out'); show('locked: p^(1/4), three questions', LOCKED); a = equal(0, THREE); show(f'without p (exp({a:.1f} s))', table(law(0, a, THREE))); short = table(law(0, 4)); show('short: without p, one question, exp(4 s)', short); show('short, 8 first tokens instead of 16', table(law(0, 4, most=8)))
    for d, n in (('dev50', 'CoverageQA, 50'), ('newq2', 'our own, 120')): k = [x for x in KEYS if x[1] == d]; print(f'   short minus locked, {n} questions, both models: Acc {minus(short, 0, k)}, answers {minus(short, 1, k)}, Recall@8 {minus(short, 2, k)}')
    print('   without any check:'); show('   the model\'s own law, temperature .6', table(law(1 / .6, 0))); show('   the model\'s own law, temperature 1', table(law(1, 0))); show('   equal shares', table(law(0, 0)))
    print('2. which question, without p, as sharp as gives the Recall@8 of the locked version')
    for k in ('conditions', 'letter', 'correct', 'fact', 'shots', 'dialog', 'true', 'list both ways'): w = equal(0, (k,)); show(f'   {k}, exp({w:.1f} s)', table(law(0, w, (k,))))
    print('   right first token scored above a wrong one, share of pairs inside a question'); pairs()
    print('3. how sharp')
    for w in (2, 3, 4, 5, 6): show(f'   exp({w} s)', table(law(0, w)))
    order(); open_ended()
