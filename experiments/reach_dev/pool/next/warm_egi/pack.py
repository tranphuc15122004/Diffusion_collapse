"""Puts everything into one file, also when the run is not finished. usage: python -m experiments.reach_dev.pool.next.warm_egi.pack ket_qua_kiem_egi"""
import json, sys, tarfile
from pathlib import Path
from experiments.reach_dev.pool.next.control.pack import rows
from . import plan


def main(out='ket_qua_kiem_egi'):
    out = Path(out); want = set(plan.cells()[0]); have = {tuple(r[k] for k in ('model', 'data', 'arm', 'seed', 'id')) for r in rows(out / 'cells.jsonl')} & want; state = dict(have=len(have), need=len(want)); (out / 'status.json').write_text(json.dumps(state), encoding='utf-8')
    there = [p for p in (*(out / n for n in 'cells.jsonl status.json models.json failed.json workers.log package.sha256'.split()), Path('SHA256SUMS'), Path('scout.log')) if p.exists()]; target = out / f'{out.name}.tar.gz'
    with tarfile.open(out / 'pack.tmp', 'w:gz', compresslevel=4) as t:
        for p in there: t.add(p, arcname=f'{out.name}/{p.name}')
    (out / 'pack.tmp').replace(target); print(f"Đã gói {state['have']}/{state['need']} ô vào {target} ({target.stat().st_size / 1e6:.1f} MB)", flush=True); return state


if __name__ == '__main__': main(*sys.argv[1:2])
