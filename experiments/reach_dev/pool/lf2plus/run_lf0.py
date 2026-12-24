"""LFstart2 with the first token opened at step 0, before any stop token exists (PREREG_LF0.md). Everything else is run_lf2.main."""
from unittest.mock import patch
from src import rcd_sampler
from experiments.reach_dev.leftloop import policy
from experiments.reach_dev.pool.lf2plus import run_lf2

run_lf2.HEAD = {'lf0': (False, 1., False), 'lf0_ss': (True, .5, False), 'lf0_vs': (True, .5, True)}  # strat, power, verdict
run_lf2.ARMS = [*run_lf2.HEAD]
plain = policy.sample


def open_first(solve):
    calls = []

    def f(**kw):
        if not calls:  # first step only: position 0 joins the pair, its partner is still chosen by LFstart2
            assert (kw['mask_pos'][:, 0] == 0).all()
            u = kw['u_rows'].clone()
            u[:, 0] += 32.
            kw = dict(kw, u_rows=u)
        calls.append(1)
        return solve(**kw)
    return f


def sample(*args):
    with patch.object(rcd_sampler, '_solve_uniform_k_batch', open_first(rcd_sampler._solve_uniform_k_batch)):
        row = plain(*args)
    assert all(o[0] == 1 for o in row['order']), 'first token not opened at the first step'  # steps are numbered from 1
    return row


policy.sample = sample
main = run_lf2.main
if __name__ == '__main__':
    main()
