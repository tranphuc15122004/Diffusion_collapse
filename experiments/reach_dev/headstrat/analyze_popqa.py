"""PREREG_POPQA.md analysis. Input: file with 'ROW id stratum arm hits heads' lines from popqa_job.py::slim."""
import sys
import numpy as np
from analyze import boot

ARMS = ['lf_hnr', 'det', 'lfstart2', 'tlc10', 'sr_det']
rows = {}
for line in open(sys.argv[1]):
    if line.startswith('ROW '):
        _, i, stratum, arm, hits, heads = line.split()
        rows[(i, arm)] = (int(hits), int(heads), stratum)
ids = sorted({i for i, _ in rows})
assert len(rows) == 500 and len(ids) == 100, (len(rows), len(ids))
acc = {a: np.array([100 * rows[(i, a)][0] / 8 for i in ids]) for a in ARMS}
hit = {a: np.array([100.0 * (rows[(i, a)][0] > 0) for i in ids]) for a in ARMS}
for a in ARMS:
    print(f'{a:9s} acc {acc[a].mean():6.2f}  any@8 {hit[a].mean():6.2f}  heads {np.mean([rows[(i, a)][1] for i in ids]):.2f}')
for a, b in [('lf_hnr', 'lfstart2'), ('lf_hnr', 'det'), ('lf_hnr', 'tlc10'), ('lf_hnr', 'sr_det'), ('lfstart2', 'det'), ('sr_det', 'det')]:
    for name, v in (('acc', acc), ('any@8', hit)):
        m, lo, hi, up, down = boot(v[a] - v[b])
        print(f'  {a:8s} - {b:8s} {name:5s} {m:+7.2f}  [{lo:+.2f}, {hi:+.2f}]  up {up} down {down}')
