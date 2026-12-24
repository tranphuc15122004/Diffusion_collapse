"""Runs of roster.py for both models: development questions first, then the locked runs of PREREG_ROSTER.md. Program, prompts, seeds and scoring are those of run_night.py and run_parts.py.
usage: python -u -m experiments.reach_dev.pool.lfcode.run_roster plan part"""
import sys, time
from unittest.mock import patch
from experiments.reach_dev.pool.lfcode import roster, run_night as night, run_open, run_parts as parts
from experiments.reach_dev.pool.m3lf import policy

T = night.T
# one part removed at a time. alone: no shared canvas, only the answers of the draft's own canvas. list: no answers of the own canvas, only the shared list. free: the list ends when the model's likeliest next token is a stop token. nocheck: no Yes/No question, the likelihood of the first token takes its place. det: Det instead of LFstart2 after the opening
ARMS = {'roster': {}, 'roster_alone': dict(shared=False), 'roster_list': dict(own=False), 'roster_free': dict(free=True), 'roster_nocheck': dict(check=False), 'roster_det': dict(host='det')}
PROBE = {f'loop{o}_{s}': dict(only=True, odds=o, same=s) for o in (.33, .5) for s in (.98, .95)}  # development: lines without drafts
CUTS, PLANS = 'roster_alone roster_list roster_free roster_nocheck', {}
for m, t, turn in (('llada', '', ' turn'), ('dream', '_dream', '')):
    PLANS[f'{m}_rtry'] = [(f'roster_try{t}', 'dev50', T, [1], ' '.join(ARMS), None, 2), (f'roster_try{t}', 'infchat', T, [101], 'roster', 'dev_touched', 2)]
    PLANS[f'{m}_rloop'] = [(f'roster_loop{t}', 'dev50', T, [1], ' '.join(PROBE), None, 0)]
    PLANS[f'{m}_rdev'] = [(f'roster_dev{t}', 'dev50', T, [1], 'roster', None, 0), (f'roster_dev{t}', 'infchat', T, [101], 'roster', 'dev_touched', 0)]
    PLANS[f'{m}_rtest'] = [(f'roster{t}', 'covtest', T, [404], 'roster', None, 0), (f'roster{t}', 'inftest', T, [404], 'roster', None, 0), (f'roster{t}', 'covtest', T, [505], 'roster', None, 0),
                           (f'final_open{t}', 'inftest', T, [404], 'sr lfstart2', None, 0), (f'roster_cut{t}', 'covtest', T, [404], CUTS, None, 0), (f'roster{t}', 'inftest', T, [505], 'roster', None, 0),
                           (f'final_open{t}', 'inftest', T, [505], 'sr lfstart2', None, 0), (f'final_mech{t}', 'covtest', T, [1], 'hand gold log_det' + turn, None, 0)]  # final_*: the runs of PREREG_FINAL.md that stay, in their own folders


def generate(model, tok, proto, table, seen, item, seed, arm, data, mode):
    if arm not in ARMS and arm not in PROBE: return parts.generate(model, tok, proto, table, seen, item, seed, arm, data, mode)
    from src.data_utils import format_prompt
    from src.metrics.knowledge import match_coverageqa_group
    from experiments.reach_dev.pool.lf2plus.probe import judge_all
    from experiments.reach_dev.pool.m3plus.verdict import Verdict
    o, start = {**ARMS, **PROBE}[arm], time.monotonic(); canvas = roster.Canvas(model, tok); verdict = Verdict(model, tok, item.get('question') or item['query'], seen); asked = []
    def yes(texts): asked.extend(texts); return [round(float(c or 0), 4) for c in judge_all(verdict, [canvas.enc(t)[:roster.MOST + 2] for t in texts])]
    lines, log = canvas.lines(canvas.enc(format_prompt(item, proto, mode=mode, tokenizer=tok)), yes if o.get('check', True) else None, **{k: v for k, v in o.items() if k in ('own', 'shared', 'free', 'odds', 'same')})
    if o.get('only'): return dict(id=item['id'], seed=seed, arm=arm, data=data, prompt_mode=mode, split=item['split'], lines=lines, log=log, list_rows=canvas.rows, check_rows=len(asked), seconds=time.monotonic() - start)
    take = [*range(len(lines))] + [0] * (roster.K - len(lines)) if lines else []; plan = [canvas.enc(lines[i][0])[:roster.MOST + 2] for i in take] or [[]] * roster.K
    s = roster.Openings(seen, plan, host=o.get('host', 'lfstart2')); extra = time.monotonic() - start
    with patch.object(policy, 'lfstart2', lambda: s):
        row = run_open.plain(model, tok, proto, table, seen, item, seed, 'lfstart2', data, mode)
    row = dict(row, arm=arm, lines=lines, take=take, log=log, list_rows=canvas.rows, check_rows=len(asked), extra=round(extra, 3), seconds=row['seconds'] + extra)
    if 'answers' in item: row.update(gold_count=len(item['answers']), groups=[match_coverageqa_group(x, item['answers'], item.get('category')) if x else None for x in row['texts']])
    return row


if __name__ == '__main__':
    night.PLANS, night.generate = PLANS, generate
    night.main(*sys.argv[1:3])
