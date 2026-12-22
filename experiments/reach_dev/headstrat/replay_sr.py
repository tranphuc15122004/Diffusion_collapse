"""Offline replay of head-only repulsion variants on the logging pass (seeds 1414/1515; selection data, not confirmation).

Head-only repulsion leaves every draw's canvas and commit step unchanged until it commits position 0, so the law each
draw sees at its commit step is the logged one. Draws are processed in commit-step order (ties by draw index, the
cascade); each sees the heads committed before it.
  sr_full : paper penalty g*count on logits (g = 64/7), then T=0.6 and top-p 0.95 (support may move to the tail)
  sr_nuc  : same penalty, but support restricted to the untilted T=0.6 top-p 0.95 nucleus
  none    : untilted law (iid control)
Usage: python replay_sr.py LOGDIR CELLDIR... > replay_sr.txt
"""
import glob, json, sys
from pathlib import Path
import numpy as np
from replay import head_law, outcome_table, M

G = 64.0 / 7
R = 100


def tilted(raw, counts, variant):
    if variant == 'none':
        return head_law(raw, 0.6)
    logit = np.log(np.maximum(raw, 1e-30)) - G * counts
    q = head_law(np.exp(logit - logit.max()), 0.6)
    if variant == 'sr_nuc':
        q = np.where(head_law(raw, 0.6) > 0, np.exp((logit - logit.max()) / 0.6), 0.0)
        q /= q.sum()
    return q


def replay(z, row, table, variant, rng):
    commit = [int(np.nonzero(z['masked'][:, d])[0].max()) for d in range(M)]
    order = sorted(range(M), key=lambda d: (commit[d], d))
    codes = np.full((R, M), -1)
    for r in range(R):
        taken = []
        for d in order:
            ids, raw = z['ids'][commit[d], d], z['raw'][commit[d], d].astype(float)
            counts = np.array([taken.count(int(t)) for t in ids], dtype=float)
            q = tilted(raw, counts, variant)
            h = int(ids[rng.choice(len(ids), p=q)])
            taken.append(h)
            c = table.get((row['id'], h))
            if c:
                keys = list(c)
                g = keys[rng.choice(len(keys), p=np.array([c[k] for k in keys]) / sum(c.values()))]
                codes[r, d] = -1 if g is None else hash((row['id'], g)) % (1 << 30)
    hits = (codes >= 0).sum(1)
    s = np.sort(codes, axis=1)
    groups = ((s[:, 1:] != s[:, :-1]) & (s[:, 1:] >= 0)).sum(1) + (s[:, 0] >= 0)
    return hits.mean() / M * 100, groups.mean(), groups.mean() / row['gold_count'] * 100


def main():
    logdir, cell_dirs = sys.argv[1], sys.argv[1:]
    table = outcome_table(cell_dirs)
    rows = {}
    for f in sorted(glob.glob(f'{logdir}/*.json')):
        r = json.loads(Path(f).read_text())
        rows[(r['seed'], r['id'], r['arm'])] = (r, f[:-5] + '.npz')
    keys = sorted({(s, i) for s, i, _ in rows})
    rng = np.random.default_rng(42)
    for host in ('lfstart2', 'prefix17', 'tlc10', 'det'):
        for variant in ('none', 'sr_nuc', 'sr_full'):
            vals = np.array([replay(np.load(rows[(*k, host)][1]), rows[(*k, host)][0], table, variant, rng) for k in keys])
            acc, grp, rec = vals.mean(0)
            print(f'{host:9s} {variant:8s} acc {acc:6.2f}  groups {grp:.3f}  recall {rec:5.2f}', flush=True)


if __name__ == '__main__':
    main()
