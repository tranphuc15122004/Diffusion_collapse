"""Runs the opening (opening.py) next to the reference arms. One process per card, model kept loaded (m3lf/run_many.py). Finished cells are skipped.
usage: python -u -m experiments.reach_dev.pool.lfcode.run_open plan part parts      plans: PLANS below"""
import hashlib, json, sys
from pathlib import Path
from unittest.mock import patch
import torch
from experiments.reach_dev.pool.lfcode import run_split
from experiments.reach_dev.pool.lfcode.opening import ARMS, Opening
from experiments.reach_dev.pool.lfcode.split import Check
from experiments.reach_dev.pool.m3lf import policy, run, run_base, run_many, run_ref

POOL = Path(__file__).parents[1]
FRESH = {'newq2': POOL / 'newq2/newq2.jsonl', 'newopen': POOL / 'newopen/newopen.jsonl'}
O, C = '--data infchat --prompt chat_template --seeds 101 202', '--data %s --prompt %s --seeds %s --arms %s'
F, T = 'unified_fewshot', 'chat_template'
BASE = 'open lfstart2 egi_paper tlc_off32 m3 det'
ABLATE = 'open_once open_nocheck open_indep open_det codes'
REST = [('lfcode_dev', O + ' --arms open --split dev_touched'), ('lfcode_final', C % ('newopen', T, 1, 'open lfstart2 egi_paper tlc_off32 m3')),
        ('lfcode_final', C % ('short', T, '101 202', 'open lfstart2 m3')),
        ('m3lf_covdev', C % ('newq', T, '101 202', 'open lfstart2')),  # the partner's 30 DEV questions: all seven official baselines have scores there
        ('lfcode_newq', C % ('newq', T, 1, ABLATE)), ('lfcode_newq', C % ('newq', F, 1, ABLATE)), *run_base.m.STAGES]
PLANS = {
    'dev': [('lfcode_newq', C % ('newq', F, 1, 'open')), ('lfcode_newq', C % ('newq', T, 1, 'open')), ('lfcode_dev', O + ' --arms open --split dev_touched'),
            ('lfcode_dev', O + ' --arms split codes --split dev_touched'), *run_base.m.STAGES],
    **{f'final_{n}': [('lfcode_final', C % ('newq2', mode, 1, BASE) + f' --limit 120 --part {i} 5') for i in range(4)] + REST  # PREREG.md: one card per prompt, one fifth of the questions on Modal
       for n, mode in (('chat', T), ('few', F))},
}
plain, load = run_split.generate, run.load


def generate(model, tok, proto, table, seen, item, seed, arm, data, mode):
    if arm not in ARMS:
        row = plain(model, tok, proto, table, seen, item, seed, arm, data, mode)
    else:
        g = torch.Generator(device=model.device).manual_seed(int.from_bytes(hashlib.sha256(f"{item['id']}|{seed}|codes".encode()).digest()[:7], 'big'))
        judge = Check(model, tok, item.get('question') or item['query'], seen)
        s = Opening(seen, g, judge, **ARMS[arm])
        with patch.object(policy, 'lfstart2', lambda: s):
            row = plain(model, tok, proto, table, seen, item, seed, 'lfstart2', data, mode)
        row = dict(row, arm=arm, opening=s.log, mass=s.mass, check_rows=judge.rows, yes={' '.join(map(str, k)): {str(t): round(p, 4) for t, p in v.p.items()} for k, v in judge.by_prefix.items()})
    if data == 'newq2':  # run.generate scores only the first new set
        from src.metrics.knowledge import match_coverageqa_group
        row.update(gold_count=len(item['answers']), groups=[match_coverageqa_group(x, item['answers'], item.get('category')) for x in row['texts']])
    return row


def fresh(data):
    return [dict(json.loads(l), split=data) for l in open(FRESH[data])] if data in FRESH else load(data)


def setup():
    run.SIZE.update(newq2=(64, 32), newopen=(128, 64))
    run_ref.generate, run.ARMS, run.load = generate, [*run.ARMS, *run_split.ARMS, *ARMS], fresh


if __name__ == '__main__':
    setup(); main = run.main
    run.main = lambda argv, **kw: main(argv[:-3] if argv.count('--part') == 2 else argv, **kw)  # a stage's own share of the questions wins over the card's
    run_many.STAGES = PLANS[sys.argv[1]]
    run_many.main(*sys.argv[2:4])
