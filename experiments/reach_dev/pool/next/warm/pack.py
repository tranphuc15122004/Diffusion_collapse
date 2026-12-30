"""Counts what has been computed and puts everything into one file, also when the run is not finished. usage: python -m experiments.reach_dev.pool.next.warm.pack ket_qua_prefix_t1"""
import collections, json, sys, tarfile
from pathlib import Path
from experiments.reach_dev.pool.next.control.pack import rows
from . import plan


def main(out='ket_qua_prefix_t1'):
    out, key, state = Path(out), lambda r: tuple(r[k] for k in ('model', 'data', 'arm', 'seed', 'id')), {}
    for name, file, want in (('trial', 'trial.jsonl', plan.trial()), ('cells', 'cells.jsonl', [c for l in plan.cells() for c in l]), ('timing', 'timing.jsonl', plan.clock())):
        want, have = set(want), {key(r) for r in rows(out / file)}; state[name] = dict(have=len(have & want), need=len(want), missing=dict(collections.Counter(' '.join(c[:3]) for c in want - have)))
    (out / 'status.json').write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding='utf-8'); names = 'trial.jsonl cells.jsonl timing.jsonl status.json models.json failed.json workers.log package.sha256'.split()
    there = [out / n for n in names if (out / n).exists()] + [p for p in (Path('SHA256SUMS'), Path('scout.log')) if p.exists()]; target = out / f'{out.name}.tar.gz'
    with tarfile.open(out / 'pack.tmp', 'w:gz', compresslevel=4) as t:
        for p in there: t.add(p, arcname=f'{out.name}/{p.name}')
    (out / 'pack.tmp').replace(target); print(f"Đã gói {state['cells']['have']}/{state['cells']['need']} ô và {state['timing']['have']}/{state['timing']['need']} ô đo giờ vào {target} ({target.stat().st_size / 1e6:.1f} MB)", flush=True); return state


if __name__ == '__main__': main(*sys.argv[1:2])
