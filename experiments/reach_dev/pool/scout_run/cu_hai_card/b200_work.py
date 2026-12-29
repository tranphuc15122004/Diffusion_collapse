"""One model per process. LLaDA2.0-mini runs inside mini/, which holds the code of commit d3a80d0 unchanged; the other models use the worker of scout_batch."""
import os, sys
from pathlib import Path


def main(name, path):
    if name != 'llada2_mini':
        from experiments.reach_dev.pool.scout_batch import b200_work
        return b200_work.main(name, path)
    top, path = Path(__file__).resolve().parents[4], str(Path(path).resolve())
    os.chdir(top / 'mini')
    os.execve(sys.executable, [sys.executable, '-u', '-m', 'experiments.reach_dev.pool.supplement_3090.worker_3090', name, path],
              dict(os.environ, PYTHONPATH=f"{top / 'mini'}:{top / 'deps'}"))


if __name__ == '__main__':
    main(*sys.argv[1:3])
