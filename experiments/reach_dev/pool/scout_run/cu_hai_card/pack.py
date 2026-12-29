"""Counts what has been computed and puts it into one file, also when the run is not finished.
usage: python -m experiments.reach_dev.pool.scout_run.pack ket_qua_1      writes BANG.md, status.json and ket_qua_1.tar.gz into that folder"""
import collections, hashlib, json, sys, tarfile
from pathlib import Path
from statistics import mean
from experiments.reach_dev.pool.scout_batch import plan
from experiments.reach_dev.pool.scout_batch.report import gap
from . import order

FILES = {'cells.jsonl': lambda card: [c for k in plan.SIZES if k != 'C' for c in order.cells(k, card)], 'timing.jsonl': lambda card: order.cells('C', card), 'mini.jsonl': order.mini}
PAIRS = {'covtest': [('llada2_openfirst', 'llada2_det'), ('llada2_openfirst', 'llada2_ord20')],
         'R': [('hot_b', 'hot_b_plus_1'), ('hot_b', 'lead')], **{k: [('hot_j', 'hot_j_plus_1'), ('hot_j', 'lead'), ('hot_j', 'hot_first')] for k in ('E', 'A')}}


def rows(path):
    if path.exists():
        with path.open(encoding='utf-8') as f:
            for line in f:
                if line.endswith('\n'):  # the last line may have been cut when the run was stopped
                    yield json.loads(line)


def main(out='ket_qua'):
    out, have, sums, sets = Path(out), {}, collections.defaultdict(list), collections.defaultdict(dict)
    card = order.part(out)
    for name in FILES:
        have[name] = set()
        for r in rows(out / name):
            key = plan.key(r)
            if key in have[name]:
                continue
            have[name].add(key)
            m, level, arm, seed, i = key
            for a, x in (r['conditions'] if level == 'T' else {arm: r}).items():
                hit = [g for g in x['groups'] if g is not None]
                sums[m, level, a].append((100 * len(hit) / len(x['groups']), len(set(hit)), 100 * len(set(hit)) / r['gold_count']))
                sets[m, level, i, seed][a] = x['groups']
    want = {n: set(f(card)) for n, f in FILES.items()}
    missing = collections.Counter(f'{c[1]} {c[0]}' for n in FILES for c in want[n] - have[n])
    state = dict(complete=not missing, have=sum(map(len, have.values())), need=sum(map(len, want.values())), missing=dict(missing))
    text = ['# Kết quả tạm tính trên máy', '', f"{state['have']}/{state['need']} ô", '', '| Mô hình | Mức | Nhánh | Ô | Acc (%) | #Ans | Recall@8 (%) |', '|---|---|---|---:|---:|---:|---:|']
    text += [f'| {m} | {k} | {a} | {len(v)} | {mean(x[0] for x in v):.2f} | {mean(x[1] for x in v):.3f} | {mean(x[2] for x in v):.2f} |' for (m, k, a), v in sorted(sums.items())]
    text += ['', '## Chênh lệch #Ans ở cùng số lượt đúng', '', 'Khoảng 95% bốc lại theo câu, sau khi lấy trung bình các seed. Ở mức A và E chỉ tính câu tách muộn.', '', '| Mô hình | Mức | So sánh | Câu | Chênh lệch | Ô có ít nhất hai lượt đúng ở cả hai nhánh |', '|---|---|---|---:|---:|---:|']
    for m, level in sorted({k[:2] for k in sets}):
        for a, b in PAIRS.get(level, []):
            by, rich, n = collections.defaultdict(list), 0, 0
            for (mm, kk, i, s), g in sets.items():
                if (mm, kk) == (m, level) and a in g and b in g and (level not in ('A', 'E') or int(plan.items()[i]['word']) > 1):
                    d, two = gap(g[a], g[b])
                    by[i].append(d)
                    rich, n = rich + two, n + 1
            if by:
                import numpy as np
                v = np.array([mean(by[i]) for i in sorted(by)])
                lo, hi = np.quantile(np.random.default_rng(2027).choice(v, (4000, len(v))).mean(1), [.025, .975])
                text.append(f'| {m} | {level} | {a} − {b} | {len(v)} | {v.mean():+.3f} [{lo:.3f}, {hi:.3f}] | {rich}/{n} |')
    (out / 'BANG.md').write_text('\n'.join(text) + '\n', encoding='utf-8')
    (out / 'status.json').write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding='utf-8')
    names = [*FILES, 'BANG.md', 'status.json', 'pilot.txt', 'models.json', 'failed.json', 'workers.log', 'package.sha256', 'audit.json', 'summary.csv', 'matched.csv', 'trajectory.csv', 'BANG_SCOUT.md']
    there = [out / n for n in names if (out / n).exists()] + [p for p in (Path('SHA256SUMS'), Path(f"scout{'_' + card if card else ''}.log")) if p.exists()]
    target = out / f'{out.name}.tar.gz'
    with tarfile.open(out / 'pack.tmp', 'w:gz', compresslevel=4) as t:
        for p in there:
            t.add(p, arcname=f'{out.name}/{p.name}')
    (out / 'pack.tmp').replace(target)
    print(f"Đã gói {state['have']}/{state['need']} ô vào {target} ({target.stat().st_size / 1e6:.1f} MB)", flush=True)
    return state


if __name__ == '__main__':
    main(*sys.argv[1:2])
