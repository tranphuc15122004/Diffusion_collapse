"""Counts what has been computed and puts everything into one file, also when the run is not finished. gold.json stays out of it. usage: python -m experiments.reach_dev.pool.next.blank.pack ket_qua_o_trong"""
import collections, json, sys, tarfile
from pathlib import Path
from . import plan


def rows(path):
    if path.exists():
        with path.open(encoding='utf-8') as f:
            for line in f:
                if line.endswith('\n'): yield json.loads(line)  # the last line may have been cut when the run was stopped


def main(out='ket_qua_o_trong'):
    out = Path(out); have = {tuple(r[k] for k in ('model', 'data', 'arm', 'seed', 'id')) for r in rows(out / 'cells.jsonl')}; want = {c for l in plan.cells() for c in l}
    missing = collections.Counter(' '.join(c[:3]) for c in want - have); state = dict(have=len(have & want), need=len(want), missing=dict(missing), needed={k: n for k, n in missing.items() if k.split()[0] in plan.TWO})
    (out / 'status.json').write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding='utf-8'); names = 'cells.jsonl long_sims.jsonl timing.jsonl KET_QUA.md summary.json status.json models.json failed.json workers.log package.sha256'.split()
    there = [out / n for n in names if (out / n).exists()] + [p for p in (Path('SHA256SUMS'), Path('scout.log')) if p.exists()]; target = out / f'{out.name}.tar.gz'
    with tarfile.open(out / 'pack.tmp', 'w:gz', compresslevel=4) as t:
        for p in there: t.add(p, arcname=f'{out.name}/{p.name}')
    (out / 'pack.tmp').replace(target); print(f"Đã gói {state['have']}/{state['need']} ô vào {target} ({target.stat().st_size / 1e6:.1f} MB)", flush=True); return state


if __name__ == '__main__': main(*sys.argv[1:2])
