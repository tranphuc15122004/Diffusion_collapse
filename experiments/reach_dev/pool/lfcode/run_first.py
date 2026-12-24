"""Runs first.py next to the reference arms, on both models. Program, prompts, seeds and scoring are those of run_night.py; this file adds arms and plans.
usage: python -u -m experiments.reach_dev.pool.lfcode.run_first plan part      plan: PLANS below, part 0 or 1"""
import contextlib, hashlib, inspect, io, math, sys, time
from unittest.mock import patch
import torch
from src import llada_sampler as llada, model_loader as ml
from experiments.reach_dev.pool.lfcode import first, openfirst, run_night as night, run_open, run_parts as parts
from experiments.reach_dev.pool.lfcode.budget import Look
from experiments.reach_dev.pool.m3lf import policy, run

# ftl: the method (constants chosen offline on 170 opened questions per model). lead: its order alone, every token at the reference law. firstl: its order and the first undecided token at temperature 1, no check.
# ftf, first, first_ask: development versions without the order of the first 16 cells; ftl_det: the confidence order of Det after the first 16 cells
ARMS = {'ftl': dict(heat=4., ask=True, power=1.5, lead=16), 'lead': dict(lead=16), 'firstl': dict(heat=1., lead=16), 'ftl_det': dict(heat=4., ask=True, power=1.5, lead=16, host='det'),
        'ftf': dict(heat=4., ask=True, power=1.5, ends=False), 'first': dict(heat=1.), 'first_ask': dict(heat=2., ask=True, ends=False), 'ftl_all': dict(heat=4., ask=True, power=1.5, lead=16, ends=False), 'ftl_b1': dict(heat=4., ask=True, power=1.5, lead=16, bare=1.)}
# openfirst: the method (openfirst.py), and what it is compared with. beta0: the same table without the model's judgement, everything else kept (options, flatness, open or closed, canvas, steps, order).
# nocheck: no judgement and the model's own law of the first token, temperature 1. opendet: the same table, then the confidence order of Det for all other cells
# open_b1: open-ended requests at temperature 1. (In the development folder of LLaDA the InfChat cells named openfirst are this version and those named open_b4 are the method: the choice was made there.)
OPENERS = {'openfirst': {}, 'beta0': dict(power=0.), 'nocheck': dict(check=False, heat=1.), 'opendet': {}, 'open_b1': dict(bare=1.), 'open_b4': dict(bare=4.)}
# daedal: the released code as the partner runs it. daedal_free: the same, but a position is chosen by the likeliest token it could take, not by the token just drawn for it
DAEDAL = {'daedal': None, 'daedal_free': ('torch.gather(confidences, dim=-1, index=predicted_tokens.unsqueeze(-1)).squeeze(-1)', 'confidences.max(dim=-1).values')}
T = night.T
MAIN = 'openfirst'  # the locked method, see PREREG_FIRST.md
PLANS = {}
for m, t in (('llada', ''), ('dream', '_dream')):
    PLANS[m + '_ftry'] = [(f'first_try{t}', 'newq2', T, [1], 'first first_ask daedal daedal_free', None, 2), (f'first_try{t}', 'infchat', T, [101], 'first_ask', 'dev_touched', 1)]
    PLANS[m + '_dev2'] = [(f'first_dev{t}', 'dev50', T, [1], 'ftf', None, 0), (f'first_dev{t}', 'dev50', T, [1], 'daedal first', None, 0), (f'first_dev{t}', 'dev50', T, [1], 'daedal_free', None, 0)]
    PLANS[m + '_dev3'] = [(f'first_dev{t}', 'dev50', T, [1], 'ftl lead', None, 0), (f'first_dev{t}', 'dev50', T, [1], 'daedal', None, 0)]
    PLANS[m + '_open3'] = [(f'first_dev{t}', 'infchat', T, [101], 'ftl_b1 ftl', 'dev_touched', 0)]
    PLANS[m + '_dev4'] = [(f'first_dev{t}', 'dev50', T, [1], MAIN, None, 0)] + ([(f'first_dev{t}', 'infchat', T, [101], 'openfirst open_b4', 'dev_touched', 0)] if m == 'llada' else [])  # Dream: ftl and ftl_b1 have the same law on open-ended requests
    PLANS[m + '_dev5'] = [(f'first_dev{t}', 'infchat', T, [101], 'open_b4 open_b1', 'dev_touched', 0)]
    PLANS[m + '_smoke'] = [(f'first_dev{t}', 'dev50', T, [1], 'beta0 nocheck opendet', None, 3)]
    # the one run on the two test sets
    PLANS[m + '_test1'] = [(f'first_test{t}', 'covtest', T, [404, 505], MAIN, None, 0), (f'first_test{t}', 'covtest', T, [404, 505], 'daedal', None, 0)]
    PLANS[m + '_test2'] = [(f'first_test{t}', 'inftest', T, [404, 505], MAIN, None, 0)]
    PLANS[m + '_test3'] = [(f'first_test{t}', 'covtest', T, [404], 'beta0 nocheck lead opendet', None, 0), (f'first_test{t}', 'covtest', T, [505], 'beta0 nocheck lead opendet', None, 0), (f'final_open{t}', 'inftest', T, [404, 505], 'lfstart2', None, 0)]
    PLANS[m + '_mech'] = [(f'final_mech{t}', 'covtest', T, [1], 'hand gold log_det' + (' turn' if m == 'llada' else ''), None, 0)]  # part C of PREREG_FINAL.md, not run before
    PLANS[m + '_open2'] = [(f'first_dev{t}', 'infchat', T, [101], 'ftf first', 'dev_touched', 0)]
    PLANS[m + '_fdev'] = [(f'first_dev{t}', 'dev50', T, [1], 'first_ask first', None, 0), (f'first_dev{t}', 'dev50', T, [1], 'daedal daedal_free', None, 0)]
    PLANS[m + '_fopen'] = [(f'first_dev{t}', 'infchat', T, [101], 'first_ask first', 'dev_touched', 0)]
    PLANS[m + '_fmore'] = [(f'first_dev{t}', 'newq2', T, [1], 'first_ask first', None, 120), (f'first_dev{t}', 'dev50', T, [1], 'egi_paper', None, 0)]


@torch.inference_mode()
def daedal(model, tok, proto, item, seed, arm, data, mode):
    from src.data_utils import format_prompt, strip_generation_text
    from src.official_baselines import adapters
    n, steps = run.SIZE[data]; mod = adapters._load_daedal_module(); go, change = mod.generate, DAEDAL[arm]; start = time.monotonic()
    if change:
        text = inspect.getsource(go); assert text.count(change[0]) == 1; space = dict(mod.__dict__); exec(compile(text.replace(*change), arm, 'exec'), space); go = space['generate']
    offset = int.from_bytes(hashlib.sha256(item['id'].encode()).digest()[:4], 'big') % 100000
    with patch.object(mod, 'generate', go), contextlib.redirect_stdout(io.StringIO()):
        out = adapters.generate_official_baseline_batch(model, tok, [format_prompt(item, proto, mode=mode, tokenizer=tok)] * 8, arch='llada', alg='official_daedal', block_length=32, max_new_tokens=n, steps=steps, temperature=.6, top_p=.95,
                                                        rank_temperature=.6, exclude_mask_logit=True, mask_token_id=run.MASK, stop_token_ids=run.STOPS, seed=42 + (seed - 42) * 10000000 + 100 * offset)
    return dict(id=item['id'], seed=seed, arm=arm, data=data, prompt_mode=mode, split=item['split'], seconds=time.monotonic() - start, nfe=out['nfe'], texts=[strip_generation_text(x, item['dataset']) for x in out['texts']], ids=out['gen_ids'].tolist())


def generate(model, tok, proto, table, seen, item, seed, arm, data, mode):
    if arm not in ARMS and arm not in DAEDAL and arm not in OPENERS:
        return parts.generate(model, tok, proto, table, seen, item, seed, arm, data, mode)
    from src.data_utils import format_prompt
    from src.metrics.knowledge import match_coverageqa_group
    if arm in DAEDAL:
        row = daedal(model, tok, proto, item, seed, arm, data, mode)
    elif arm in OPENERS:
        n, steps = run.SIZE[data]; prompt = tok(format_prompt(item, proto, mode=mode, tokenizer=tok), add_special_tokens=False)['input_ids']; start = time.monotonic()
        with torch.inference_mode(): t = openfirst.Table(model, tok, item.get('question') or item['query'], prompt, n, **OPENERS[arm])
        less = math.ceil(t.rows / 8); g = torch.Generator(device=model.device).manual_seed(int.from_bytes(hashlib.sha256(f"{item['id']}|{seed}|codes".encode()).digest()[:7], 'big')); det = arm == 'opendet'; spent = time.monotonic() - start
        s = openfirst.OpenFirst(seen, g, t, **(dict(lead=0, host='det') if det else {})); rank = dict(rank_apply_top_p=True) if det else {}  # Det as in the partner's table: positions ranked after the top-p cut
        with patch.object(policy, 'lfstart2', lambda: s), patch.dict(run.SIZE, {data: (n - 2 * less, steps - less)}), patch.object(llada, 'generate_llada_batch', lambda *a, plain=llada.generate_llada_batch, **k: plain(*a, **dict(k, **rank))):
            row = run_open.plain(model, tok, proto, table, seen, item, seed, 'lfstart2', data, mode)
        if t.tokens and any(o[0] != min(o) or x[0] != l[0][1] for o, x, l in zip(row['order'], row['ids'], s.log)): raise RuntimeError('the first token is not the one the table gave in step 1')
        row = dict(row, arm=arm, seconds=row['seconds'] + spent, opening=s.log, look_rows=t.rows, saved_rows=8 * less, kind=t.kind, options=dict(tokens=t.tokens, p=[round(x, 5) for x in t.p], odds=[round(x, 3) for x in t.odds or []], w=[round(float(x), 5) for x in t.w] if t.tokens else [], said=[tok.decode(a) for a in t.answers]))
    else:
        g = torch.Generator(device=model.device).manual_seed(int.from_bytes(hashlib.sha256(f"{item['id']}|{seed}|codes".encode()).digest()[:7], 'big')); ask = ARMS[arm].get('ask')
        look = Look(model, tok, item.get('question') or item['query'], tok(format_prompt(item, proto, mode=mode, tokenizer=tok), add_special_tokens=False)['input_ids'], seen) if ask else None
        s = first.First(seen, g, **dict(ARMS[arm], ask=look)); n, steps = run.SIZE[data]; less = first.PASSES if ask else 0
        with patch.object(policy, 'lfstart2', lambda: s), patch.dict(run.SIZE, {data: (n - 2 * less, steps - less)}):
            row = run_open.plain(model, tok, proto, table, seen, item, seed, 'lfstart2', data, mode)
        row = dict(row, arm=arm, opening=s.log, look_rows=look.rows if ask else 0, saved_rows=8 * less, options={' '.join(map(str, k)): {str(a): round(b, 4) for a, b in d.items()} for k, d in s.known.items()})
    if 'answers' in item:
        row.update(gold_count=len(item['answers']), groups=[match_coverageqa_group(x, item['answers'], item.get('category')) if x else None for x in row['texts']])
    return row


def room(*size, plain=torch.empty, **kw):
    """night.main keeps 5.5 GB for the run. When a neighbour on the card leaves less, keep what is left (free or already cached by this process) but for 0.8 GB, which CUDA itself needs."""
    if size == (int(5.5e9),):
        left = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        size = (min(size[0], left - int(8e8)),); print('room for the run: %.1f GB' % (size[0] / 1e9), flush=True)
    return plain(*size, **kw)


def counted(model, *a):
    """What a cell really costs: calls of the model, sequences and tokens that went through it."""
    c = dict(calls=0, sequences=0, tokens=0)

    def tally(_, args, kw):
        x = args[0] if args else kw['input_ids']
        c['calls'] += 1; c['sequences'] += len(x); c['tokens'] += x.numel()
    hook = model.register_forward_pre_hook(tally, with_kwargs=True)
    try:
        return dict(generate(model, *a), cost=c)
    finally:
        hook.remove()


def lean(logits, full=llada.sample_candidates_and_rank_stats, **kw):
    """The sampler's own function, two drafts at a time: same laws, less temporary memory. Other people's programs share the cards."""
    parts = [full(x, **kw) for x in logits.split(2)]
    return {k: torch.cat([p.pop(k) for p in parts]) for k in list(parts[0])}


if __name__ == '__main__':
    llada.sample_candidates_and_rank_stats = ml.sample_candidates_and_rank_stats = lean
    night.PLANS, night.generate, torch.empty = PLANS, counted, room
    night.main(*sys.argv[1:3])
