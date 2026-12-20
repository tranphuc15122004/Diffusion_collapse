"""Rebuild results_tables/all_arms_<split>.csv from every local per-question cell (folders and archives).

Needs the raw results, which are not in git. One row per arm; cells are de-duplicated on (arm, seed, question).
Deltas are paired on the (seed, question) pairs shared with the baseline, averaged within question.
"""
import csv, json, tarfile, zlib
from collections import defaultdict
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPLIT = json.loads((ROOT.parents[1] / 'configs/split_manifest.json').read_text())['splits']['coverageqa']


def read(payload, where, cells, clash):
    try:
        r = json.loads(payload)
        groups, gold = r['groups'], int(r['gold_count'])
        key = (str(r['arm']), int(r['seed']), str(r['id']))
    except (ValueError, KeyError, TypeError):
        return
    if not isinstance(groups, list) or len(groups) != 8 or not gold:
        return
    split = next((s for s in ('dev_touched', 'val_unseen', 'test_unseen') if key[2] in SPLIT[s]), None)
    if split is None:
        return
    old = cells[split].setdefault(key, (groups, gold, where))
    if old[0] != groups:
        clash[(split, key[0])].add(key[1:])


def scan():
    cells, clash, broken = defaultdict(dict), defaultdict(set), []
    for f in sorted(ROOT.rglob('*.json')):
        if f.parent.name in ('cells', 'direct404', 'strat_cells'):
            read(f.read_bytes(), f.parent.parent.name if f.parent.name != 'strat_cells' else 'strat', cells, clash)
    for f in sorted([*ROOT.rglob('*.tgz'), *ROOT.rglob('*.tar.gz')]):
        try:
            with tarfile.open(f) as tar:
                for m in tar:
                    parts = m.name.split('/')
                    if m.isfile() and m.name.endswith('.json') and len(parts) > 1 and parts[-2] in ('cells', 'direct404'):
                        read(tar.extractfile(m).read(), parts[-3] if len(parts) > 2 else f.name.split('.')[0], cells, clash)
        except (tarfile.TarError, EOFError, OSError, zlib.error):
            broken.append(f.name)
    return cells, clash, broken


def expected(groups, k):
    hits = [g for g in groups if g is not None]
    H = len(hits)
    return 0.0 if k == 0 else sum(1 - comb(H - hits.count(v), k) / comb(H, k) for v in set(hits))


def mean(values):
    return sum(values) / len(values)


def by_question(pairs):
    q = defaultdict(list)
    for question, value in pairs:
        q[question].append(value)
    return mean([mean(v) for v in q.values()]) if q else None


def acc(c):
    return 100 * mean([g is not None for g in c[0]])


def recall(c):
    return 100 * len({g for g in c[0] if g is not None}) / c[1]


def row(arm, mine, base, clashes):
    out = {'arm': arm, 'questions': len({q for _, q in mine}), 'seeds': ' '.join(map(str, sorted({s for s, _ in mine}))),
           'cells': len(mine), 'acc': by_question((q, acc(c)) for (s, q), c in mine.items()),
           'recall': by_question((q, recall(c)) for (s, q), c in mine.items()),
           'rerun_mismatch_cells': clashes, 'runs': ' '.join(sorted({c[2] for c in mine.values()}))}
    for name in ('det', 'egi', 'tlc10'):
        ref = base.get(name, {})
        common = [k for k in mine if k in ref]
        out[f'n_vs_{name}'] = len(common)
        out[f'dAcc_{name}'] = by_question((k[1], acc(mine[k]) - acc(ref[k])) for k in common)
        out[f'dRecall_{name}'] = by_question((k[1], recall(mine[k]) - recall(ref[k])) for k in common)
        eh = []
        for k in common:
            a, b = mine[k][0], ref[k][0]
            n = min(sum(g is not None for g in a), sum(g is not None for g in b))
            eh.append((k[1], expected(a, n) - expected(b, n)))
        out[f'dEH_{name}'] = by_question(eh)
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}


def main():
    cells, clash, broken = scan()
    (ROOT / 'results_tables').mkdir(exist_ok=True)
    for split, found in cells.items():
        arms = defaultdict(dict)
        for (arm, seed, question), c in found.items():
            arms[arm][(seed, question)] = c
        rows = [row(a, m, arms, len(clash.get((split, a), ()))) for a, m in sorted(arms.items())]
        with open(ROOT / f'results_tables/all_arms_{split}.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print(split, 'arms', len(rows), 'cells', len(found), 'arms with mismatched reruns', sum(r['rerun_mismatch_cells'] > 0 for r in rows))
    print('unreadable archives', len(broken), broken[:8])


if __name__ == '__main__':
    main()
