"""Runs of PREREG_PARTS.md (2026-12-24, daytime), for both models: baselines whose drafts look at each other (repulse.py), the request for a list, and `budget` with one part removed.
The program, the prompts, the seeds and the scoring are those of run_night.py; this file only adds arms and plans. budget.py, budget_weights.json and opening.py stay as locked.
usage: python -u -m experiments.reach_dev.pool.lfcode.run_parts plan part      plan: PLANS below, part 0 or 1"""
import hashlib, json, sys
from pathlib import Path
from unittest.mock import patch
import torch
from src import llada_sampler as llada
from experiments.reach_dev.pool.lfcode import opening, run_night as night, run_open
from experiments.reach_dev.pool.lfcode.budget import Budget, Look
from experiments.reach_dev.pool.lfcode.repulse import Repulsion, dream_count
from experiments.reach_dev.pool.lfcode.split import Check
from experiments.reach_dev.pool.m3lf import policy, run

# sr: the published method. sr_x: the same with stop tokens not counted, the paper's other version. sr_lf*: its penalty on the order of LFstart2, where the first token is written while the penalty is still on, stop tokens not counted. sr_lf0: no penalty, must give LFstart2 (check only)
SR = {'sr': dict(order='own'), 'sr_x': dict(order='own', exempt=True), 'sr_lf64': dict(order='host', exempt=True), 'sr_lf16': dict(order='host', exempt=True, strength=16.), 'sr_lf0': dict(order='host', exempt=True, strength=0.)}
# one part of `budget` removed. indep: every draft draws its own code, so the law of a single draft is unchanged. nocheck: no Yes/No question, the weight of log p refitted alone on the same development questions as
# budget_weights.json (fit_budget.fit). det: the confidence order of Det instead of LFstart2 after the opening. det_solver: that order with the opening switched off, must give Det (check only)
PARTS = {'budget_indep': {}, 'budget_nocheck': {}, 'budget_det': dict(host='det'), 'det_solver': dict(host='det')}
P_ONLY = dict(p=.5644, token=0., whole=0.)
T, CHECKS = night.T, 'budget budget_nolook budget_indep budget_nocheck budget_det sr sr_x sr_lf64 sr_lf16 sr_lf0 lfstart2 det_solver det list8'
BASES, CUT = 'sr sr_x sr_lf64 sr_lf16', 'budget_det budget_indep budget_nocheck'
PLANS = {f'{m}_try': [(f'parts_try{t}', 'newq2', T, [1], CHECKS, None, 1)] for m, t in (('llada', ''), ('dream', '_dream'))} | {
    f'{m}_parts': [(f'parts_test{t}', 'covtest', T, [404], 'list8', None, 0), (f'parts_test{t}', 'covtest', T, [404, 505], BASES, None, 0), (f'parts_dev{t}', 'newq2', T, [1], CUT + more, None, 120)]
    for m, t, more in (('llada', '', ''), ('dream', '_dream', ' budget_nolook'))}
base = night.generate


def generate(model, tok, proto, table, seen, item, seed, arm, data, mode):
    if arm not in SR and arm not in PARTS:
        return base(model, tok, proto, table, seen, item, seed, arm, data, mode)
    from src.data_utils import format_prompt
    from src.metrics.knowledge import match_coverageqa_group
    g = torch.Generator(device=model.device).manual_seed(int.from_bytes(hashlib.sha256(f"{item['id']}|{seed}|codes".encode()).digest()[:7], 'big')); a = model, tok, proto, table, seen, item, seed
    if arm in SR:
        steps, dream, own = run.SIZE[data][1], opening.MASK != 126336, SR[arm]['order'] == 'own'
        r = Repulsion(seen, g, steps=steps, block=32 if own and not dream else None, count=dream_count(steps) if own and dream else None, **SR[arm])
        decoder = dict(alg='maskgit_plus', rank_temperature=1., rank_apply_top_p=False) | ({} if dream else dict(block_length=32))  # the released decoder: blocks of 32 as the authors recommend; Dream has no blocks
        with r:
            if own:
                with patch.object(llada, 'generate_llada_batch', lambda *x, plain=llada.generate_llada_batch, **k: plain(*x, **dict(k, **decoder))):
                    row = run_open.plain(*a, 'det', data, mode)
            else:
                row = run_open.plain(*a, 'lfstart2', data, mode)
        off = r.off + int((r.canvas.cpu() != torch.tensor(row['ids'])).sum())
        if off: raise RuntimeError(f'turns were not the real ones: {off} tokens')
        row = dict(row, arm=arm, moved=r.moved, drawn=r.drawn)
    else:
        fit = json.loads((night.HERE / 'budget_weights.json').read_text()); question = item.get('question') or item['query']; blind = arm == 'budget_nocheck'
        judge = Check(model, tok, question, seen); look = Look(model, tok, question, tok(format_prompt(item, proto, mode=mode, tokenizer=tok), add_special_tokens=False)['input_ids'], seen)
        s = Budget(seen, g, (lambda prefix, tokens: [.5] * len(tokens)) if blind else judge, None if blind else look, gap=fit['gap'], weights=P_ONLY if blind else fit['full'], **PARTS[arm])
        if arm == 'budget_indep': s.u = torch.rand(opening.K, generator=g, device=model.device, dtype=torch.float64).tolist()
        if arm == 'det_solver': s.on, s.u = [False] * opening.K, [0.] * opening.K
        with patch.object(policy, 'lfstart2', lambda: s):
            row = run_open.plain(*a, 'lfstart2', data, mode)
        row = dict(row, arm=arm, opening=s.log, mass=s.mass, check_rows=judge.rows, look_rows=look.rows)
    if 'answers' in item:
        row.update(gold_count=len(item['answers']), groups=[match_coverageqa_group(x, item['answers'], item.get('category')) if x else None for x in row['texts']])
    return row


if __name__ == '__main__':
    night.PLANS, night.generate = PLANS, generate
    night.main(*sys.argv[1:3])
