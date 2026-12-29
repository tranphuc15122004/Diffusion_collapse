"""The worker that run.py starts: lfcode/b200_work.py with the additions of arms.py. usage: python -m experiments.reach_dev.pool.qampari.b200_work model path"""
import sys

if __name__ == '__main__':
    from experiments.reach_dev.pool.lfcode import b200_work
    from experiments.reach_dev.pool.qampari import arms
    arms.install()
    b200_work.main(*sys.argv[1:3])
