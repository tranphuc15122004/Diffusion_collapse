"""Counts what has been computed, makes provisional tables and puts everything into one file, also when the run is not finished.
usage: python -m experiments.reach_dev.pool.scout_run.pack ket_qua_1card      writes BANG.md, status.json and <folder>.tar.gz into that folder

SCOUT is the version that searches for the token at which its tentative answers part. "cố định" is SCOUT fixed at token 1; where the search stays at token 1 both are the same drafts.
On CoverageQA, InfChat, PopQA and the 40 questions the drafts of the fixed version are stored on another machine, so there only questions whose place moved are counted here."""
import collections, json, sys, tarfile
from pathlib import Path
from statistics import mean
from experiments.reach_dev.pool.scout_batch.report import gap
from . import order

PAIRS = {  # what the registration compares; the difference is that of distinct right answers at an equal number of right drafts, and of accuracy
    'E': [('scout', 'fixed'), ('scout', 'det_post'), ('scout', 'egi_paper'), ('scout', 'egi_check'), ('hot_j', 'hot_first'), ('hot_j', 'lead'), ('hot_j', 'hot_j_plus_1')],
    'covsentence': [('scout', 'openfirst'), ('scout', 'det_post'), ('scout', 'egi_paper'), ('scout', 'egi_check')]}


def rows(path):
    if path.exists():
        with path.open(encoding='utf-8') as f:
            for line in f:
                if line.endswith('\n'):  # the last line may have been cut when the run was stopped
                    yield json.loads(line)


def views(r):
    """arm -> marks of eight drafts; what the registration calls the fixed version is added for the questions of E"""
    level, arm = r['data'], r['arm']
    if level == 'T':
        return {a: x['groups'] for a, x in r['conditions'].items()}
    if r.get('same') or 'groups' not in r:
        return {}
    out = {arm: r['groups']}
    if level == 'E' and arm == 'scout':
        out['fixed'] = r['fixed']['groups'] if r.get('fixed') else r['groups']
    return out


def main(out='ket_qua_1card'):
    import numpy as np
    out = Path(out)
    late = {i for i, r in order.questions('E').items() if int(r['word']) > 1}
    have, sums, sets, moved = set(), collections.defaultdict(list), collections.defaultdict(dict), collections.defaultdict(set)
    for r in rows(out / 'cells.jsonl'):
        k = (r['model'], r['data'], r['arm'], r['seed'], r['id'])
        if k in have:
            continue
        have.add(k)
        m, level, arm, seed, i = k
        if arm == 'scout':
            moved[m, level].update([i] if r.get('moved') else [])
        half = '' if level != 'E' else ' tách muộn' if i in late else ' tách ở token 1'
        for a, g in views(r).items():
            hit = [x for x in g if x is not None]
            sums[m, level + half, a].append((100 * len(hit) / len(g), len(set(hit)), 100 * len(set(hit)) / r['gold_count'] if r.get('gold_count') else 0))
            sets[m, level + half, i, seed][a] = g
    want = {c for b, _ in order.BLOCKS for c in order.cells(b)}
    missing = collections.Counter(f'{c[1]} {c[0]}' for c in want - have)
    state = dict(complete=not missing, have=len(have & want), need=len(want), missing=dict(missing))
    text = ['# Kết quả tạm tính trên máy', '', f"{state['have']}/{state['need']} ô", '',
            'Trên CoverageQA, InfChat, PopQA và 40 câu chẩn đoán, nhánh `scout` chỉ gồm những câu mà nó chuyển vị trí; các câu còn lại trùng bản cố định đã lưu nên không chạy lại (riêng CoverageQA seed 404 chạy đủ).', '',
            '| Mô hình | Tập | Nhánh | Ô | Acc (%) | #Ans | Recall@8 (%) |', '|---|---|---|---:|---:|---:|---:|']
    text += [f'| {m} | {k} | {a} | {len(v)} | {mean(x[0] for x in v):.2f} | {mean(x[1] for x in v):.3f} | {mean(x[2] for x in v):.2f} |' for (m, k, a), v in sorted(sums.items())]
    text += ['', '## Số câu SCOUT chuyển khỏi token 1', '', '| Mô hình | Tập | Câu chuyển |', '|---|---|---:|'] + [f'| {m} | {k} | {len(v)} |' for (m, k), v in sorted(moved.items())]
    text += ['', '## Chênh lệch, lấy trung bình các seed theo câu rồi bốc lại theo câu (95%)', '', '| Mô hình | Tập | So sánh | Câu | #Ans ở cùng số lượt đúng | Acc (điểm) |', '|---|---|---|---:|---:|---:|']
    for m, level in sorted({(k[0], k[1]) for k in sets}):
        for a, b in PAIRS.get(level.split(' ')[0], []):
            by = collections.defaultdict(list)
            for (mm, kk, i, s), g in sets.items():
                if (mm, kk) == (m, level) and a in g and b in g:
                    acc = lambda x: 100 * mean(v is not None for v in x)
                    by[i].append((gap(g[a], g[b])[0], acc(g[a]) - acc(g[b])))
            if by:
                v = np.array([np.mean(by[i], 0) for i in sorted(by)])
                q = np.quantile(np.random.default_rng(2027).choice(v, (4000, len(v)), axis=0).mean(1), [.025, .975], axis=0)
                text.append(f'| {m} | {level} | {a} − {b} | {len(v)} | {v[:, 0].mean():+.3f} [{q[0, 0]:.3f}, {q[1, 0]:.3f}] | {v[:, 1].mean():+.2f} [{q[0, 1]:.2f}, {q[1, 1]:.2f}] |')
    (out / 'BANG.md').write_text('\n'.join(text) + '\n', encoding='utf-8')
    (out / 'status.json').write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding='utf-8')
    names = ['cells.jsonl', 'BANG.md', 'status.json', 'sims.json', 'models.json', 'failed.json', 'workers.log', 'package.sha256']
    there = [out / n for n in names if (out / n).exists()] + [p for p in (Path('SHA256SUMS'), Path('scout.log')) if p.exists()]
    target = out / f'{out.name}.tar.gz'
    with tarfile.open(out / 'pack.tmp', 'w:gz', compresslevel=4) as t:
        for p in there:
            t.add(p, arcname=f'{out.name}/{p.name}')
    (out / 'pack.tmp').replace(target)
    print(f"Đã gói {state['have']}/{state['need']} ô vào {target} ({target.stat().st_size / 1e6:.1f} MB)", flush=True)
    return state


if __name__ == '__main__':
    main(*sys.argv[1:2])
