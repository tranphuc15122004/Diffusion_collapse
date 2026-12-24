"""Second set of runs for the paper (PREREG_FINAL.md, 2026-12-24), both models, only on the two test sets the paper reports. CoverageQA test: `budget` without one of its parts, and the first-token measurements. InfChat test: the coordinated baseline and LFstart2.
Generation, prompts and scoring are those of run_parts.py and run_night.py. budget.py, budget_weights.json, opening.py and repulse.py stay as locked; `budget` itself is not run again.
usage: python -u -m experiments.reach_dev.pool.lfcode.run_final plan part      plan: PLANS below, part 0 or 1"""
import sys
from experiments.reach_dev.pool.lfcode import run_night as night, run_parts as parts

T, OPEN, CUT, LOG = night.T, 'sr lfstart2', 'budget_indep budget_nocheck budget_nolook budget_det', 'hand gold log_det'
PLANS = {}
for m, t, turn in (('llada', '', ' turn'), ('dream', '_dream', '')):
    PLANS[f'{m}_check'] = [(f'final_check{t}', 'newq2', T, [1], LOG + turn, None, 1), (f'final_check{t}', 'infchat', T, [101], 'sr sr_lf0 lfstart2', 'dev_touched', 1)]
    PLANS[f'{m}_final'] = [s for s in parts.PLANS[f'{m}_parts'] if s[1] == 'covtest'] + [  # the first run's test part, in case a cell of it is still missing
        (f'final_open{t}', 'inftest', T, [404], OPEN, None, 0), (f'final_cut{t}', 'covtest', T, [404], CUT, None, 0), (f'final_mech{t}', 'covtest', T, [1], LOG + turn, None, 0),
        (f'final_open{t}', 'inftest', T, [505], OPEN, None, 0), (f'final_cut{t}', 'covtest', T, [505], CUT, None, 0)]


if __name__ == '__main__':
    night.PLANS, night.generate = PLANS, parts.generate
    night.main(*sys.argv[1:3])
