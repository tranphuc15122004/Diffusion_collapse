"""Offline head-law replay on the logging pass (PREREG_LOGGING.md). Grid and rules fixed before the logs exist.

For each logged draw: the commit step of position 0 and the head law there (top-128 raw probs) are fixed and do not
depend on the head uniform. A variant changes only (a) the head law: q ∝ raw^(1/T_head) then top-p 0.95, (b) the
vocabulary order used by the inverse CDF, (c) how the 8 head uniforms are coupled. Each head token is mapped to the
question's empirical (correct group | head) distribution from every observed cell (unseen head = wrong).
Expectations are taken over R uniform replicates, so the replay has no seed noise beyond the logged laws.

Usage: python replay.py LOGDIR CELLDIR... > replay.txt
"""
import collections, glob, json, sys
from pathlib import Path
import numpy as np

HOSTS = ['lfstart2', 'prefix17']
TEMPS = [0.5, 0.6, 0.775, 1.0]
ORDERS = ['id', 'prior', 'twoend']
COUPLINGS = ['iid', 'jitter', 'shared']
TOP_P, BASE_T, R, M = 0.95, 0.6, 400, 8
GROUP_IDS = {}
GATE_GROUPS, GATE_ACC = 1.80, -1.5


def head_law(raw, temp):
    """raw: (K,) probs over the logged ids. Returns sampling probs after temperature and top-p (nucleus incl. crossing)."""
    q = np.where(raw > 0, raw, 0.0) ** (1.0 / temp)
    q /= q.sum()
    order = np.argsort(-q, kind='stable')
    cum = np.cumsum(q[order])
    keep = order[:int(np.searchsorted(cum, TOP_P, side='left')) + 1]
    out = np.zeros_like(q)
    out[keep] = q[keep]
    return out / out.sum()


def outcome_table(cell_dirs):
    """(question, head id) -> Counter of group (None = wrong), from every observed draw."""
    table = collections.defaultdict(collections.Counter)
    for d in cell_dirs:
        for f in glob.glob(f'{d}/*.json'):
            r = json.loads(Path(f).read_text())
            for ids, g in zip(r['ids'], r['groups']):
                table[(r['id'], ids[0])][g] += 1
    return table


def vocab_rank(ids0, raw0, order):
    """Rank per token id for the inverse CDF. ids0/raw0: step-0 head law of the cell (same for all draws)."""
    prior = [int(i) for i in ids0[np.argsort(-raw0, kind='stable')]]
    if order == 'id':
        return lambda ids: np.argsort(ids, kind='stable')
    if order == 'prior':
        seq = prior
    else:  # two-ended: top-1 first, top-2 last, rest by prior in between
        seq = [prior[0]] + prior[2:] + [prior[1]]
    rank = {t: i for i, t in enumerate(seq)}
    return lambda ids: np.argsort([rank.get(int(t), len(seq) + int(t)) for t in ids], kind='stable')


def uniforms(rng, coupling):
    if coupling == 'iid':
        return rng.random((R, M))
    perm = np.argsort(rng.random((R, M)), axis=1)
    v = rng.random((R, M)) if coupling == 'jitter' else np.repeat(rng.random((R, 1)), M, axis=1)
    return (perm + v) / M


def replay_cell(z, row, table, temp, order, coupling, rng):
    masked = z['masked']
    commit = [int(np.nonzero(masked[:, d])[0].max()) for d in range(M)]
    sort_by = vocab_rank(z['ids'][0, 0], z['raw'][0, 0].astype(float), order)
    u = uniforms(rng, coupling)
    drawn = []
    for d in range(M):
        ids, raw = z['ids'][commit[d], d], z['raw'][commit[d], d].astype(float)
        q = head_law(raw, temp)
        perm = sort_by(ids)
        cdf = np.cumsum(q[perm])
        heads = ids[perm][np.minimum(np.searchsorted(cdf, u[:, d] * cdf[-1], side='right'), len(ids) - 1)]
        drawn.append(heads)
    codes = np.full((R, M), -1)
    for d in range(M):
        w = rng.random(R)
        for h in np.unique(drawn[d]):
            c = table.get((row['id'], int(h)))
            if not c:
                continue
            keys = list(c)
            cdf = np.cumsum([c[x] for x in keys]) / sum(c.values())
            sel = drawn[d] == h
            pick = np.minimum(np.searchsorted(cdf, w[sel], side='right'), len(keys) - 1)
            codes[sel, d] = [-1 if keys[j] is None else GROUP_IDS.setdefault((row['id'], keys[j]), len(GROUP_IDS))
                             for j in pick]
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
    observed = {}
    for arm in ['det', 'tlc10', 'egi'] + HOSTS:
        acc = [np.mean([g is not None for g in rows[(s, i, arm)][0]['groups']]) * 100 for s, i in keys]
        grp = [len({g for g in rows[(s, i, arm)][0]['groups'] if g is not None}) for s, i in keys]
        observed[arm] = (np.mean(acc), np.mean(grp))
        print(f'observed {arm:9s} acc {observed[arm][0]:6.2f}  groups {observed[arm][1]:.3f}  cells {len(keys)}')
    det_acc = observed['det'][0]
    print(f'\nreplay (R={R}); gate: groups >= {GATE_GROUPS} and acc - det >= {GATE_ACC}')
    rng = np.random.default_rng(42)
    results = []
    for host in HOSTS:
        zs = {k: np.load(rows[(*k, host)][1]) for k in keys}
        for temp in TEMPS:
            for order in ORDERS:
                for coupling in COUPLINGS:
                    vals = np.array([replay_cell(zs[k], rows[(*k, host)][0], table, temp, order, coupling, rng)
                                     for k in keys])
                    acc, grp, rec = vals.mean(0)
                    ok = grp >= GATE_GROUPS and acc - det_acc >= GATE_ACC
                    results.append((host, temp, order, coupling, acc, grp, rec, ok))
                    print(f'{host:9s} T={temp:<5} {order:6s} {coupling:6s} acc {acc:6.2f} (det {acc - det_acc:+5.2f})'
                          f'  groups {grp:.3f}  recall {rec:5.2f}  {"PASS" if ok else ""}', flush=True)
    passing = [r for r in results if r[-1]]
    print(f'\n{len(passing)} of {len(results)} variants pass the gate')
    for r in sorted(passing, key=lambda r: -r[5])[:5]:
        print('  ', r[:7])


if __name__ == '__main__':
    main()
