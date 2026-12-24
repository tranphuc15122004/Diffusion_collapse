"""Reference arms only (the M3 combination was dropped on 2026-12-23): LFstart2 and the baselines on short prompts and open-ended text. usage: python -u -m experiments.reach_dev.pool.m3lf.run_base part parts"""
import sys
from experiments.reach_dev.pool.m3lf import run_many as m

O = '--data infchat --prompt chat_template --seeds 101 202'
m.STAGES = [('m3lf', '--data short --prompt chat_template --seeds 101 202 --arms lfstart2 m3'),
            ('m3lf_parity', '--data infchat --prompt chat_template --seeds 101 --arms egi_paper tlc_off32 --split dev_touched --limit 2'),
            ('m3lf', O + ' --arms lfstart2 det egi_paper tlc_off32 --split val_unseen'), ('m3lf', O + ' --arms det --split dev_touched'),
            ('m3lf', O + ' --arms m3 tlc10 --split val_unseen')]
if __name__ == '__main__':
    m.main(*sys.argv[1:3])
