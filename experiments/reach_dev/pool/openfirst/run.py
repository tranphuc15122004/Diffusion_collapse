"""Runs openfirst.py on both models. Program, prompts, seeds, budget and scoring are those of lfcode/run_first.py; this file adds two arms and the development plans. Finished cells are skipped.
usage: python -u -m experiments.reach_dev.pool.openfirst.run plan part      plan: PLANS below, part 0 or 1"""
import contextlib, hashlib, math, sys, time
import torch
from src import llada_sampler as llada, model_loader as ml
from experiments.reach_dev.pool.lfcode import opening, run_first as first, run_night as night
from experiments.reach_dev.pool.lfcode.budget import Look
from experiments.reach_dev.pool.m3lf import policy, run
from experiments.reach_dev.pool.openfirst.openfirst import OpenFirst, Opened

OTHER = first.generate
ARMS = {'open_lf': 'lfstart2', 'open_det': 'det'}  # what writes the rest of the draft: LFstart2, or the standard order (most confident cell first)
PLANS = {f'{m}_dev': [(f'open_dev{t}', 'dev50', night.T, [1], ' '.join(ARMS), None, 0), (f'open_dev{t}', 'infchat', night.T, [101], ' '.join(ARMS), 'dev_touched', 0)] for m, t in (('llada', ''), ('dream', '_dream'))}


def generate(model, tok, proto, table, seen, item, seed, arm, data, mode):
    if arm not in ARMS:
        return OTHER(model, tok, proto, table, seen, item, seed, arm, data, mode)
    from src.data_utils import format_prompt, strip_generation_text
    from src.metrics.knowledge import match_coverageqa_group
    from src.metrics.trajectory import safe_decode_ids
    from experiments.reach_dev.pool.m3plus.verdict import TAIL
    from experiments.reach_dev.rollout import ARMS as HOST
    cells, steps = run.SIZE[data]; lf = ARMS[arm] == 'lfstart2'; start = time.monotonic()
    prompt = tok(format_prompt(item, proto, mode=mode, tokenizer=tok), add_special_tokens=False)['input_ids']
    question = (item.get('question') or item['query']).replace(TAIL, '').strip().rstrip('.') + '.'
    with torch.inference_mode():
        o = OpenFirst(Look.wrap(model), tok, question, prompt, cells, opening.MASK, opening.STOPS)
    left = steps - math.ceil(o.rows / 8)  # list and check are paid out of the same budget
    draws = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(f"{item['id']}|{seed}|codes".encode()).digest()[:7], 'big')); offset = int.from_bytes(hashlib.sha256(item['id'].encode()).digest()[:4], 'big') % 100000
    heads = o.draw(8, draws); prompts = [prompt + [v] for v in heads]
    opts = dict(alg='strict_tpp', temperature=.6, top_p=.95, rank_temperature=.6, rank_apply_top_p=not lf, exclude_mask_logit=True, rcd_role_table=table, seed=42 + (seed - 42) * 10000000 + 100 * offset)
    with policy.lfstart2() if lf else contextlib.nullcontext():
        out = llada.generate_llada_batch(model, Opened(tok, prompts), [''] * 8, max_new_tokens=2 * left, steps=left, **dict(opts, **HOST['rcd05' if lf else 'det']))
    ids = [[v] + r for v, r in zip(heads, out['gen_ids'].tolist())]
    if out['nfe'] != left or len(ids) != 8 or any(len(r) != 2 * left + 1 or opening.MASK in r for r in ids) or seen['x'][:, :len(prompt) + 1].tolist() != prompts:
        raise RuntimeError('unexpected sampling schedule')
    texts = [strip_generation_text(safe_decode_ids(tok, r, skip_special_tokens=False), item['dataset']) for r in ids]
    row = dict(id=item['id'], seed=seed, arm=arm, data=data, prompt_mode=mode, split=item['split'], seconds=time.monotonic() - start, texts=texts, ids=ids, order=[[0] + r for r in out['unmask_steps'].tolist()], look_rows=o.rows, closed=o.closed,
               options=dict(tokens=o.tokens, answers=o.answers, s=[round(v, 3) for v in o.s.tolist()], q=[round(v, 5) for v in o.q.tolist()]))
    if 'answers' in item:
        row.update(gold_count=len(item['answers']), groups=[match_coverageqa_group(x, item['answers'], item.get('category')) if x else None for x in texts])
    return row


if __name__ == '__main__':
    first.generate = generate  # first.counted calls it and adds the cost of the cell
    llada.sample_candidates_and_rank_stats = ml.sample_candidates_and_rank_stats = first.lean
    night.PLANS, night.generate, torch.empty = PLANS, first.counted, first.room
    night.main(*sys.argv[1:3])
