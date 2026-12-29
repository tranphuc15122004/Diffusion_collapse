"""Where SCOUT loses answers, on the 50 CoverageQA development questions (stored lists; no model is run, no test question is read).
usage, from the project root: PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore experiments/reach_dev/pool/next/look.py"""
import gzip, json, re, tarfile
from pathlib import Path
import numpy as np
from src.metrics.knowledge import match_coverageqa_group as match
tar = tarfile.open('experiments/reach_dev/pool/lfcode/night/nhap_2026-12-24.tgz'); names = {Path(n).name: n for n in tar.getnames()}
norm = lambda t: ' '.join(re.sub(r'[^\w\s]', ' ', (t or '').lower()).split()); ASKS = ('conditions', 'dialog', 'list both ways')
def load():
    Q = {}
    for m, f in (('llada', 'check_probe.gz'), ('dream', 'check_probe_dream.gz')):
        Q[m] = []
        for r in map(json.loads, gzip.open(tar.extractfile(names[f]), 'rt')):
            if r['data'] != 'dev50': continue
            o = r['options'][:16]; g = [match(x['text'], r['answers'], r['category']) if x['text'] else None for x in o]; t = [norm(x['text']) or f'#{i}' for i, x in enumerate(o)]
            Q[m].append(dict(id=r['id'], n=len(r['answers']), p=np.array([x['p'] for x in o]), S={k: np.clip(np.array(v[:len(o)], float), -6.9, 6.9) for k, v in r['score'].items()}, t=t, g=g, right=np.array([x is not None for x in g])))
            Q[m][-1]['s'] = np.mean([Q[m][-1]['S'][a] for a in ASKS], 0)
    return Q
if __name__ == '__main__':
    Q = load()
    for m in Q:
        X = Q[m]; print('=====', m, len(X), 'questions | list length', {k: sum(len(x['p']) == k for x in X) for k in sorted({len(x['p']) for x in X})})
        print('share of right openings by rank 1-4, 5-8, 9-12, 13-16:', [round(100 * float(np.mean(np.concatenate([x['right'][a:a + 4] for x in X]))), 1) for a in (0, 4, 8, 12)], '| probability held by the list', round(float(np.mean([x['p'].sum() for x in X])), 3), '| p of rank 16', np.round(np.percentile([x['p'][-1] for x in X if len(x['p']) == 16], [25, 50, 75]), 5))
        new = np.zeros(16)
        for x in X:
            seen = set()
            for i, g in enumerate(x['g']):
                if g is not None and g not in seen: new[i] += 1 / len(X); seen.add(g)
        print('new right answers found up to rank 4, 8, 12, 16:', np.round(np.cumsum(new)[[3, 7, 11, 15]], 2), '| accepted answers of a question, median', np.median([x['n'] for x in X]))
        s, r = np.concatenate([x['s'] for x in X]), np.concatenate([x['right'] for x in X])
        for a, b in ((-7, -3), (-3, -1), (-1, 0), (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 7)):
            k = (s >= a) & (s < b); print(f'   check {a:+d} to {b:+d}: {k.sum():4d} openings, right {100 * r[k].mean() if k.any() else 0:5.1f}%, the model says {100 * np.mean(1 / (1 + np.exp(-s[k]))) if k.any() else 0:5.1f}%')
        lost = []
        for x in X:  # split of the shortfall: right answers of the list, what SCOUT expects to give, what an even spread over the same mass would give
            w = np.log(np.maximum(x['p'], 1e-12)) / 4 + 2.5 * x['s']; w = np.exp(w - w.max()); w /= w.sum(); mass = {}
            for v, g in zip(w, x['g']):
                if g is not None: mass[g] = mass.get(g, 0) + v
            a, J = sum(mass.values()), len(mass); lost.append((J, a, sum(1 - (1 - min(v, 1)) ** 8 for v in mass.values()), J * (1 - (1 - a / J) ** 8) if J else 0, J * (1 - (1 - 1 / J) ** 8) if J else 0, sum(min(1, 8 * v) for v in mass.values()), max(mass.values(), default=0) / a if a > 0 else np.nan))
        v = np.nanmean(lost, 0); print('right answers in the list %.2f | SCOUT: Acc %.1f%%, answers %.2f | same Acc spread evenly over the right ones: %.2f | perfect check: %.2f | share of the favourite among right drafts %.2f' % (v[0], 100 * v[1], v[2], v[3], v[4], v[6]))
