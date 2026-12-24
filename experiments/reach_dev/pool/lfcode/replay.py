"""Replay of the first token on the 115 new questions (now development data): law of step 0 from probe0.npz, correctness and answer group of each first token from stored draws.
Same first token gives the same answer in 98-99% of stored pairs, so the first token stands for the answer. usage: python -m experiments.reach_dev.pool.lfcode.replay"""
import collections, gzip, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
MODES = {'unified_fewshot': 'fewshot', 'chat_template': 'chat'}


def load():
    z = np.load(HERE / 'probe0.npz')
    seen, verdict, live = collections.defaultdict(collections.Counter), {}, collections.defaultdict(list)
    for mode, short in MODES.items():
        files = [HERE.parent / f'lf2plus/newq_{short}.jsonl.gz'] + ([HERE.parent / 'm3lf/newq_fewshot.jsonl.gz'] if short == 'fewshot' else [])
        for r in (json.loads(l) for f in files for l in gzip.open(f, 'rt')):
            if r['arm'] == 'list8':
                continue
            for h, g in zip(r['head'], r['groups']):
                seen[mode, r['id'], h][g] += 1
            live[mode, r['id'], r['arm']].append((100 * np.mean([g is not None for g in r['groups']]), len({g for g in r['groups'] if g is not None}), len(set(r['head'])), r['gold_count']))
            if r.get('verdicts'):
                verdict.setdefault((mode, r['id']), {}).update({int(k): v for k, v in r['verdicts'].items()})
    return z, seen, verdict, live


def table(z, seen, verdict, mode, q):
    """Nucleus tokens of question q in id order: law, share correct, answer group, model's own yes-probability, number of stored draws."""
    p, i = z[f'newq|{mode}|{q}|p'][0], z[f'newq|{mode}|{q}|i'][0]
    i, p = i[p > 0], p[p > 0].astype(float)
    o = np.argsort(i); i, p = i[o], p[o] / p.sum()
    y, g, n = np.zeros(len(i)), np.full(len(i), -1), np.zeros(len(i), int)
    for k, t in enumerate(i.tolist()):
        c = seen.get((mode, q, t)) or seen.get(('chat_template' if mode == 'unified_fewshot' else 'unified_fewshot', q, t)) or {}
        n[k] = sum(c.values()); ok = {a: b for a, b in c.items() if a is not None}
        if ok:
            y[k], g[k] = sum(ok.values()) / n[k], max(ok, key=ok.get)
    c = np.array([verdict.get((mode, q), {}).get(t, .5) for t in i.tolist()])
    return p, y, g, c, n


def play(w, y, g, spread, rng, R=300, K=8):
    """Expected accuracy (%), distinct correct answers and distinct first tokens of K draws from the shared law w."""
    u = (rng.random((R, 1)) + np.arange(K)) / K if spread else rng.random((R, K))
    cdf = np.cumsum(w / w.sum()); cdf[-1] = 1
    h = np.searchsorted(cdf, u, side='right').clip(max=len(w) - 1)
    ok = rng.random(h.shape) < y[h]
    return 100 * (w @ y) / w.sum(), np.mean([len(set(a[b].tolist())) for a, b in zip(g[h], ok)]), np.mean([len(set(a)) for a in h.tolist()])


def boot(d, rng, n=4000):
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return f'{d.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]'


if __name__ == '__main__':
    z, seen, verdict, live = load()
    for mode in MODES:
        Q = sorted({k[1] for k in live if k[0] == mode}); rng = np.random.default_rng(1)
        T = {q: table(z, seen, verdict, mode, q) for q in Q}
        print(f'\n== {mode}: {len(Q)} questions, nucleus size median {np.median([len(T[q][0]) for q in Q]):.0f}, law without a stored draw {np.mean([T[q][0][T[q][4] == 0].sum() for q in Q]):.3f}, entropy {np.mean([-(T[q][0] * np.log2(T[q][0])).sum() for q in Q]):.2f} bits')
        L = {a: np.array([np.mean(live[mode, q, a], 0)[:3] for q in Q]) for a in ('det', 'm3', 'tlc_off32', 'lfstart2', 'egi_paper', 'lf0_vs')}
        for a, v in L.items():
            print(f'  live   {a:28s} acc {v[:, 0].mean():5.1f}  groups {v[:, 1].mean():.2f}  first tokens {v[:, 2].mean():.2f}')
        for name, law, spread in (('q, independent', lambda p, c: p, 0), ('q, codes', lambda p, c: p, 1), ('q^.75, codes', lambda p, c: p**.75, 1), ('q^.5, codes', lambda p, c: p**.5, 1),
                                  ('q x yes, codes', lambda p, c: p * c, 1), ('q^.75 x yes, codes', lambda p, c: p**.75 * c, 1), ('q^.5 x yes, codes (LF0)', lambda p, c: p**.5 * c, 1), ('q^.25 x yes, codes', lambda p, c: p**.25 * c, 1)):
            if 'yes' in name and not verdict:
                continue
            v = np.array([play(law(T[q][0], T[q][3]), T[q][1], T[q][2], spread, rng) for q in Q]); a, b = L['lfstart2'], L['egi_paper']
            print(f'  replay {name:28s} acc {v[:, 0].mean():5.1f}  groups {v[:, 1].mean():.2f}  first tokens {v[:, 2].mean():.2f} | - lfstart2: acc {boot(v[:, 0] - a[:, 0], rng)} groups {boot(v[:, 1] - a[:, 1], rng)} | - EGI: groups {boot(v[:, 1] - b[:, 1], rng)}')
