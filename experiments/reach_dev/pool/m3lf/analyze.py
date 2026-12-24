"""PREREG.md, short answers: paired comparisons on the 115 new questions. usage: python -m experiments.reach_dev.pool.m3lf.analyze file.jsonl.gz [more files]"""
import collections, gzip, json, sys
from math import comb
import numpy as np

SUBJECTS = ('m3_lf', 'tlc_lf', 'lfstart2')
hit = lambda r: [g for g in r['groups'] if g is not None]
acc = lambda r: 12.5 * len(hit(r))
grp = lambda r: len(set(hit(r)))
rec = lambda r: 100 * grp(r) / r['gold_count']


def equal(a, b):  # distinct answers at the same number of correct draws, expected over random subsets
    x, y = hit(a), hit(b); k = min(len(x), len(y))
    e = lambda h: sum(1 - comb(len(h) - n, k) / comb(len(h), k) for n in collections.Counter(h).values()) if k else 0.
    return e(x) - e(y)


def main(files):
    D = {}
    for f in files:
        for l in gzip.open(f, 'rt'):
            r = json.loads(l) if l.strip() else {}
            if r.get('groups') is not None and r['id'].startswith('new'):
                D[r['prompt_mode'], r['arm'], r['seed'], r['id']] = r
    prompts = sorted({k[0] for k in D}); qs = sorted({k[3] for k in D}); seeds = sorted({k[2] for k in D}); arms = sorted({k[1] for k in D} - {'list8'})
    arms = [a for a in arms if all((p, a, s, q) in D for p in prompts for s in seeds for q in qs)]
    print(len(qs), 'questions, seeds', seeds, 'prompts', prompts, '| complete arms', arms)
    I = np.random.default_rng(0).integers(0, len(qs), (20000, len(qs)))
    for use in [[p] for p in prompts] + ([prompts] if len(prompts) > 1 else []):
        cells = [(p, s) for p in use for s in seeds]
        print('\n==', ' + '.join(use))
        for a in arms:
            R = [D[p, a, s, q] for p, s in cells for q in qs]
            print(f'{a:10s} accuracy {np.mean([*map(acc, R)]):6.2f}  recall {np.mean([*map(rec, R)]):6.2f}  groups {np.mean([*map(grp, R)]):5.2f}  seconds {np.mean([r["seconds"] for r in R]):.1f}')

        def ci(a, b, f):
            v = np.array([np.mean([f(D[p, a, s, q], D[p, b, s, q]) for p, s in cells]) for q in qs]); lo, hi = np.percentile(v[I].mean(1), [2.5, 97.5])
            return f'{v.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]'
        minus = lambda f: lambda x, y: f(x) - f(y)
        for a in SUBJECTS:
            for b in arms:
                if a in arms and a != b:
                    print(f'{a:8s} - {b:10s} accuracy {ci(a, b, minus(acc))} | recall {ci(a, b, minus(rec))} | groups {ci(a, b, minus(grp))} | equal-hit {ci(a, b, equal)}')


if __name__ == '__main__':
    main(sys.argv[1:])
