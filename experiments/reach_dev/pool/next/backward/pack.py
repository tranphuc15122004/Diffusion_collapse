"""Counts what has been computed and puts everything into one file, also when the run is not finished. Nothing is scored here: the reference answers are not on this machine.
usage: python -m experiments.reach_dev.pool.next.backward.pack ket_qua_xuoi_nguoc"""
import collections, json, statistics, sys, tarfile
from pathlib import Path
from . import plan


def rows(path):
    if path.exists():
        with path.open(encoding='utf-8') as f:
            for line in f:
                if line.endswith('\n'): yield json.loads(line)  # the last line may have been cut when the run was stopped


def main(out='ket_qua_xuoi_nguoc'):
    out = Path(out); have, spent = set(), collections.defaultdict(list)
    for r in rows(out / 'cells.jsonl'):
        have.add((r['model'], r['data'], r['arm'], r['seed'], r['id']))
        if 'seconds' in r: spent[r['model'], r['data'], r['arm']].append(sum(r['seconds']))
    want = {c for h, _ in plan.BLOCKS for c in plan.cells(h)} | set(plan.smoke()); missing = collections.Counter(f'{c[1]} {c[0]}' for c in want - have); state = dict(complete=not missing, have=len(have & want), need=len(want), missing=dict(missing))
    text = ['# Tiến độ', '', f"{state['have']}/{state['need']} ô. Máy này không có đáp án nên chưa có điểm; điểm được chấm sau khi gửi tệp về.", '', '| Mô hình | Nửa | Việc | Ô | Giây mỗi ô, trung vị |', '|---|---|---|---:|---:|'] + [f'| {m} | {h} | {a} | {len(v)} | {statistics.median(v):.2f} |' for (m, h, a), v in sorted(spent.items())]
    (out / 'BANG.md').write_text('\n'.join(text) + '\n', encoding='utf-8'); (out / 'status.json').write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding='utf-8')
    there = [out / n for n in ('cells.jsonl', 'BANG.md', 'status.json', 'models.json', 'failed.json', 'workers.log', 'package.sha256') if (out / n).exists()] + [p for p in (Path('SHA256SUMS'), Path('scout.log')) if p.exists()]; target = out / f'{out.name}.tar.gz'
    with tarfile.open(out / 'pack.tmp', 'w:gz', compresslevel=4) as t:
        for p in there: t.add(p, arcname=f'{out.name}/{p.name}')
    (out / 'pack.tmp').replace(target); print(f"Đã gói {state['have']}/{state['need']} ô vào {target} ({target.stat().st_size / 1e6:.1f} MB)", flush=True); return state


if __name__ == '__main__': main(*sys.argv[1:2])
