"""Offline screen of laws for the first token, on the 50 CoverageQA development questions only (stored lists and self-checks, no model is run, no test data is read).
Every law keeps eight independent drafts from one table per question and uses nothing beyond what SCOUT already computes (first-token logit, tentative answer, check score).
usage, from the project root: PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore experiments/reach_dev/pool/next/screen.py"""
import gzip, json, re, tarfile, itertools
from pathlib import Path
import numpy as np
from src.metrics.knowledge import match_coverageqa_group as match

tar = tarfile.open('experiments/reach_dev/pool/lfcode/night/nhap_2026-12-24.tgz'); names = {Path(n).name: n for n in tar.getnames()}
norm = lambda t: ' '.join(re.sub(r'[^\w\s]', ' ', (t or '').lower()).split())
Q = {}
for m, f in (('llada', 'check_probe.gz'), ('dream', 'check_probe_dream.gz')):
    Q[m] = []
    for line in gzip.open(tar.extractfile(names[f]), 'rt'):
        r = json.loads(line)
        if r['data'] != 'dev50': continue
        o = r['options'][:16]; g = [match(x['text'], r['answers'], r['category']) if x['text'] else None for x in o]
        S = np.array([np.clip(np.array(r['score'][a][:len(o)], float), -6.9, 6.9) for a in ('conditions', 'dialog', 'list both ways')])
        t = [norm(x['text']) or f'#{i}' for i, x in enumerate(o)]
        Q[m].append(dict(p=np.array([x['p'] for x in o]), s=S.mean(0), lo=S.min(0), same=np.array([t.count(u) for u in t], float), g=g))

sig = lambda x: 1 / (1 + np.exp(-x))
def table(x, fam, a, b):
    lp = np.log(np.maximum(x['p'], 1e-12)); s = x['s']
    if fam == 'scout':      w = .25 * lp + a * s                                        # a = beta
    elif fam == 'merge':    w = .25 * lp + a * s - b * np.log(x['same'])                # openings with the same tentative answer share their weight
    elif fam == 'flat':     w = b * lp + a * s - np.log(x['same'])                      # any logit temperature, one weight per answer
    elif fam == 'yes':      w = .25 * lp + a * np.log(sig(s)) - b * np.log(x['same'])   # probability that the check says yes
    elif fam == 'gate':     w = np.where(s >= min(a, s.max()), b * lp - np.log(x['same']), -np.inf)   # uniform over verified answers
    elif fam == 'near':     w = np.where(s >= s.max() - a, b * lp - np.log(x['same']), -np.inf)
    elif fam == 'cautious': w = .25 * lp + a * x['lo'] - b * np.log(x['same'])          # least favourable of the three ways of asking
    w = np.exp(w - w.max()); return w / w.sum()

def run(m, fam, a, b):
    """per question: accuracy (%) and expected number of different right answers in eight drafts"""
    out = []
    for x in Q[m]:
        w = table(x, fam, a, b); mass = {}
        for v, g in zip(w, x['g']):
            if g is not None: mass[g] = mass.get(g, 0) + v
        out.append((100 * sum(mass.values()), sum(1 - (1 - min(v, 1)) ** 8 for v in mass.values())))
    return np.array(out)

B = [0, .5, 1, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.5, 4, 5, 6]
GRID = dict(scout=(B, [0]), merge=(B, [.25, .5, .75, 1]), flat=(B, [0, .1, .25, .5, 1]), yes=([1, 2, 3, 5, 8, 12, 20], [0, .5, 1]), gate=([-4, -2, -1, 0, 1, 2, 3, 4], [0, .1, .25, .5]), near=([.5, 1, 2, 3, 4, 6, 8, 10], [0, .1, .25, .5]), cautious=(B, [0, .5, 1]))
R = {(f, a, b): {m: run(m, f, a, b) for m in Q} for f, (A, Bs) in GRID.items() for a, b in itertools.product(A, Bs)}
base = R['scout', 2.5, 0]; rng = np.random.default_rng(0); D = rng.integers(0, 50, (10000, 50))
print('questions', {m: len(v) for m, v in Q.items()}); print('SCOUT now  ', ' | '.join(f'{m} Acc {base[m][:, 0].mean():.2f} #Ans {base[m][:, 1].mean():.3f}' for m in Q))
def best(rows, idx):  # the law with most answers among those whose accuracy is not below SCOUT on either model, on these questions
    ok = [k for k in rows if all(R[k][m][idx, 0].mean() >= base[m][idx, 0].mean() - 1e-9 for m in Q)]
    return max(ok, key=lambda k: sum(R[k][m][idx, 1].mean() - base[m][idx, 1].mean() for m in Q)) if ok else None
for f in GRID:
    rows = [k for k in R if k[0] == f]; k = best(rows, np.arange(50))
    if k is None: print(f'{f:9s} none keeps accuracy'); continue
    # honest estimate: choose the constants on 25 questions, read them on the other 25, 200 random halves
    held = {m: [] for m in Q}
    for i in range(200):
        perm = np.random.default_rng(i).permutation(50); c = best(rows, perm[:25]) or ('scout', 2.5, 0)
        for m in Q: held[m].append((R[c][m][perm[25:]] - base[m][perm[25:]]).mean(0))
    text = []
    for m in Q:
        d = R[k][m] - base[m]; lo, hi = np.percentile(d[D, 1].mean(1), [2.5, 97.5]); h = np.mean(held[m], 0)
        text.append(f'{m}: Acc {d[:, 0].mean():+.2f} #Ans {d[:, 1].mean():+.3f} [{lo:+.3f},{hi:+.3f}] | held-out Acc {h[0]:+.2f} #Ans {h[1]:+.3f}')
    print(f'{f:9s} a={k[1]} b={k[2]} ||', ' || '.join(text))
