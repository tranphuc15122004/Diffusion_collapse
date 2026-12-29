"""Runs PREREG_POSITION.md with the runner of lfcode/b200.py: several workers on one card, finished cells are kept, a second start goes on where the first one stopped.
usage: python -u -m experiments.reach_dev.pool.position.run out          environment: GPUS, WORKERS, MODELS_DIR, NO_DOWNLOAD, as for lfcode/b200.py
NEED=21 (GB kept for one worker, default 23)          more than one machine: ONLY=dream (one model), SHARE=0/2 (part 0 of 2 of the cells)"""
import os, sys
from experiments.reach_dev.pool.lfcode import b200
from experiments.reach_dev.pool.position import plan


def main(out='ket_qua'):
    base, idle = plan.base, {plan.base.SCORER[0]}  # no open-ended text here, so no scoring model
    plan.install()
    only, share = os.environ.get('ONLY'), os.environ.get('SHARE')
    if only:
        idle |= {base.MODELS[m][0] for m in base.TWO if m != only}
        base.TWO, b200.REFERENCE = (only,), {only: b200.REFERENCE[only]}
        base.LEVELS = [(title, [((only,), *p[1:]) for p in parts]) for title, parts in base.LEVELS]
    if share:
        (k, n), cells = map(int, share.split('/')), base.cells
        base.cells = lambda: [[c for i, c in enumerate(level) if i % n == k] for level in cells()]
    b200.HERE, b200.NEED, b200.SPARE = __package__ + '.', float(os.environ.get('NEED') or b200.NEED), 0.  # the worker and the report of this folder
    find, say = b200.local, b200.note
    b200.local = lambda repo, rev: '(không cần)' if repo in idle else find(repo, rev)
    b200.note = lambda *a: say(*(x.replace('BANG_B200', 'BANG_VI_TRI').replace('ket_qua_b200', 'ket_qua_vi_tri') if isinstance(x, str) else x for x in a))
    b200.main(out)


if __name__ == '__main__':
    main(*sys.argv[1:2])
