"""Models and arms of PREREG_B200.md. The method and every arm that also ran on the A30 cards come unchanged from run_first.py.
This file adds the partner's other baselines, the controls, the Base models and the left-to-right models."""
import contextlib, hashlib, importlib.machinery, importlib.util, io, sys, time
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import torch
from src import llada_sampler as llada, model_loader as ml
from src.official_baselines import adapters
from experiments.reach_dev.pool.lfcode import first, opening, openfirst, run_first, run_open
from experiments.reach_dev.pool.lfcode.b200_plan import LEFT as LEFT_TO_RIGHT, MODELS, PLAIN
from experiments.reach_dev.pool.lfcode.budget import Look
from experiments.reach_dev.pool.m3lf import policy, run

OFFICIAL = {  # the partner's settings, configs/official_baselines_b200.yaml; the last two raise the one temperature that EGI has
    'tct': dict(alg='official_tct', official_thres=.9, tlc_tpos=.1, block_length=32), 'eoser': dict(alg='official_eoser', eoser_min_gamma=.4, block_length=32), 'srd': dict(alg='official_srd'),
    'taps': dict(alg='official_taps', taps_sigma=.15, taps_psi=1., taps_start=.05, taps_until=.95, block_length=32),
    'egi_i15': dict(alg='egi_paper', egi_init_temp=1.5, egi_entropy_temp=1.), 'egi_i30': dict(alg='egi_paper', egi_init_temp=3., egi_entropy_temp=1.)}
HEATS = {'t09': .9, 't12': 1.2, 't15': 1.5}  # sampling temperature of a baseline, written arm~t09
run_first.OPENERS.update(of_p1=dict(power=1.), of_p5=dict(power=5.), of_h2=dict(heat=2.), of_h8=dict(heat=8.))  # the method with another weight of the self-check or another flatness
WHEN, HOT = {f'when{s}': s for s in (1, 4, 8, 16, 24, 32)}, {f'hot{j}': j for j in range(4)}
LEFT = {'ar06': .6, 'ar10': 1.}


class When(first.First):
    """The confidence order of Det with every token law unchanged. Only the step in which the first token is written is set by hand."""
    def __init__(self, seen, generator, at):
        super().__init__(seen, generator, host='det')
        self.at, self.step = at, 0

    def tokens(self, original):
        draw = super().tokens(original)

        def f(logits, **kw):
            self.step += 1
            return draw(logits, **kw)
        return f

    def order(self, solve):
        def f(**kw):
            u = kw['m_rows'] * 1e5  # the most confident positions, as in Det
            still = self.seen['x'][:, -self.n] == opening.MASK  # as long as the first cell is open it is column 0
            u[still, 0] += 1e6 * ((self.step == self.at) - (self.step < self.at))
            return solve(**dict(kw, u_rows=u, eta=0., floor_mode='none'))
        return f


class Hot(first.First):
    """The order of `lead`. The content tokens of ONE cell are drawn from p^(1/4) of the 8 likeliest; a stop token keeps its probability there, and every other cell keeps the reference law."""
    def __init__(self, seen, generator, at):
        super().__init__(seen, generator, heat=4., lead=16)
        self.at = at

    def tokens(self, original):
        def f(logits, **kw):
            out, self.n = original(logits, **kw), logits.shape[1]
            x0 = out['x0'].clone()
            for k, row in enumerate(self.seen['x'][:, -self.n:].tolist()):
                before = row[:self.at]
                if row[self.at] == opening.MASK and opening.MASK not in before and not set(before) & set(opening.STOPS):
                    v, w, offered = self.law(out['sample_probs'][k, self.at], out['raw_probs'][k, self.at], before)
                    u = torch.rand(1, generator=self.g, device=w.device, dtype=w.dtype) * w.sum()
                    i = int(torch.searchsorted(w.cumsum(0), u, right=True).clamp_max(len(v) - 1))
                    x0[k, self.at] = v[i]
                    self.log[k].append((self.at, int(v[i]), offered, round(float(w[i]), 4)))
            out['x0'] = x0
            for name in ('raw', 'sample', 'rank'):
                out[f'chosen_{name}_probs'] = out[f'{name}_probs'].gather(-1, x0[..., None])[..., 0]
            return out
        return f


class Text:
    """A tokenizer whose chat format is plain text, for models that were never taught a chat format."""
    def __init__(self, tok):
        self.tok, self.decode = tok, tok.decode

    def __call__(self, *a, **kw):
        return self.tok(*a, **kw)

    def apply_chat_template(self, turns, **_):
        out = ''
        for t in turns:
            c = t['content']
            if t['role'] == 'assistant':
                out += f' {c}\n'
            else:
                out += (c if c.startswith('Question:') else f'Question: {c}') + '\nAnswer:' + ('\n' if 'Proposed answers:' in c else '')
        return out


class BaseTable(openfirst.Table):
    """The table of the method for a Base model: same options, checks and constants. The questions are asked as plain text, and an answer also ends at a line break, as in the partner's few-shot scoring."""
    def __init__(self, model, tok, *a, **kw):
        super().__init__(model, Text(tok), *a, **kw)

    def finish(self, tokens):
        return [a[:next((i for i, t in enumerate(a) if '\n' in self.tok.decode([t])), len(a))] for a in super().finish(tokens)]


def setup(name, path):
    """Loads one model on the visible card and sets the constants of its family, step by step as run_night.main does."""
    from src.data_utils import load_protocol
    from src.rcd_sampler import build_role_lookup_table
    proto, load, mode = load_protocol('configs/r6_protocol.yaml'), ml.load_model_and_tokenizer, MODELS[name][2]
    if name in LEFT_TO_RIGHT:
        model, tok = load(str(path), proto, False, precision='bf16')
        run_open.setup()
        run.SIZE.update(dev50=(64, 32), covtest=(64, 32), inftest=(128, 64))
        return SimpleNamespace(name=name, model=model, tok=tok, proto=proto, mode=mode, seen={}, table=None)
    if name.startswith('dream'):  # run_open_dream.main sets every constant of this family and would then start; here it only sets them
        from experiments.reach_dev.pool.lfcode import run_open_dream as dream
        start, run.main = run.main, lambda *a, **k: None
        dream.main([])
        run.main, Look.wrap = start, dream.Shifted
    else:
        run_open.setup()
    run.SIZE.update(dev50=(64, 32), covtest=(64, 32), inftest=(128, 64))
    if mode == PLAIN:
        openfirst.Table = BaseTable
    for m in (llada, ml):  # the sampler's own function, two drafts and one rank row at a time, as in the run on the A30 cards
        m.sample_candidates_and_rank_stats = lambda logits, full=run_first.lean, **kw: full(logits, **{**kw, 'rank_chunk_size': 1})
    open_daedal()
    model, tok = load(str(path), proto, True, precision='bf16')
    assert next(model.parameters()).dtype == torch.bfloat16
    table, seen = build_role_lookup_table(tok, model.config.vocab_size, list(run.STOPS), mask_token_id=run.MASK, device=model.device), {}
    model.register_forward_pre_hook(lambda m, args, kw: seen.__setitem__('x', args[0] if args else kw['input_ids']), with_kwargs=True)
    return SimpleNamespace(name=name, model=model, tok=tok, proto=proto, mode=mode, seen=seen, table=table)


def open_daedal():
    """DAEDAL's file imports `datasets` for a class that is never used here; a machine without that package gets an empty stand-in while the file is read."""
    missing = importlib.util.find_spec('datasets') is None
    if missing:
        sys.modules['datasets'] = empty = ModuleType('datasets')
        empty.Dataset, empty.__spec__ = object, importlib.machinery.ModuleSpec('datasets', None)
    adapters._load_daedal_module()
    if missing:
        del sys.modules['datasets']


noise = lambda item, seed: 42 + (seed - 42) * 10000000 + 100 * (int.from_bytes(hashlib.sha256(item['id'].encode()).digest()[:4], 'big') % 100000)


@torch.no_grad()
def official(kit, item, seed, arm, data):
    from src.data_utils import format_prompt, strip_generation_text
    n, steps = run.SIZE[data]
    with contextlib.redirect_stdout(io.StringIO()):
        out = adapters.generate_official_baseline_batch(kit.model, kit.tok, [format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok)] * 8, arch='llada', max_new_tokens=n, steps=steps, temperature=.6, top_p=.95,
                                                        rank_temperature=.6, exclude_mask_logit=True, mask_token_id=run.MASK, stop_token_ids=run.STOPS, seed=noise(item, seed), **OFFICIAL[arm])  # for Dream the adapter gets arch='dream' from run_open_dream
    return dict(nfe=out['nfe'], texts=[strip_generation_text(x, item['dataset']) for x in out['texts']], ids=out['gen_ids'].tolist())


@torch.no_grad()
def left_to_right(kit, item, seed, arm, data):
    """Plain sampling: this temperature, top-p .95, nothing else (the defaults some models ship, such as top-k 20 or a repetition penalty, are switched off)."""
    from src.data_utils import format_prompt, strip_generation_text
    n, tok = run.SIZE[data][0], kit.tok
    x = torch.tensor(tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=tok), add_special_tokens=kit.mode == PLAIN)['input_ids'], device=kit.model.device).expand(8, -1)
    torch.manual_seed(noise(item, seed))
    y = kit.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n, do_sample=True, temperature=LEFT[arm], top_p=.95, top_k=0, repetition_penalty=1., pad_token_id=tok.pad_token_id)[:, x.shape[1]:].tolist()
    stops = kit.model.generation_config.eos_token_id
    stops = {*(stops if isinstance(stops, list) else [stops]), tok.eos_token_id}
    y = [r[:next((i for i, t in enumerate(r) if t in stops), len(r))] for r in y]
    return dict(texts=[strip_generation_text(tok.decode(r, skip_special_tokens=True), item['dataset']) for r in y], ids=y)


def controlled(kit, item, seed, arm, data):
    g = torch.Generator(device=kit.model.device).manual_seed(int.from_bytes(hashlib.sha256(f"{item['id']}|{seed}|codes".encode()).digest()[:7], 'big'))
    s, rank = (When(kit.seen, g, WHEN[arm]), dict(rank_apply_top_p=True)) if arm in WHEN else (Hot(kit.seen, g, HOT[arm]), {})  # Det as in the partner's table: positions ranked after the top-p cut
    with patch.object(policy, 'lfstart2', lambda: s), patch.object(llada, 'generate_llada_batch', lambda *a, plain=llada.generate_llada_batch, **k: plain(*a, **dict(k, **rank))):
        row = run_open.plain(kit.model, kit.tok, kit.proto, kit.table, kit.seen, item, seed, 'lfstart2', data, kit.mode)
    if arm in WHEN and any(o[0] - min(o) + 1 != WHEN[arm] for o in row['order']):
        raise RuntimeError(f"first token written in steps {[o[0] - min(o) + 1 for o in row['order']]}")
    return dict(row, opening=s.log)


def generate(kit, item, seed, arm, data):
    """One question, eight drafts. Returns the row that is stored."""
    from src.metrics.knowledge import match_coverageqa_group
    base, _, change = arm.partition('~')
    cost = dict(calls=0, sequences=0, tokens=0)

    def tally(_, args, kw):
        x = args[0] if args else kw['input_ids']
        cost['calls'] += 1; cost['sequences'] += len(x); cost['tokens'] += x.numel()
    with contextlib.ExitStack() as ctx:
        ctx.callback(kit.model.register_forward_pre_hook(tally, with_kwargs=True).remove)
        if change == 's64':  # one token per step
            ctx.enter_context(patch.dict(run.SIZE, {data: (run.SIZE[data][0],) * 2}))
        elif change:
            heat = dict(temperature=HEATS[change], rank_temperature=HEATS[change])  # the draw of the tokens and the ranking of the positions
            for where, name in ((llada, 'generate_llada_batch'), (adapters, 'generate_official_baseline_batch')):
                ctx.enter_context(patch.object(where, name, lambda *a, plain=getattr(where, name), **k: plain(*a, **dict(k, **heat))))
        torch.cuda.synchronize(); start = time.monotonic()
        if base in LEFT: row = left_to_right(kit, item, seed, base, data)
        elif base in OFFICIAL: row = official(kit, item, seed, base, data)
        elif base in WHEN or base in HOT: row = controlled(kit, item, seed, base, data)
        else: row = run_first.generate(kit.model, kit.tok, kit.proto, kit.table, kit.seen, item, seed, base, data, kit.mode)
        seconds = time.monotonic() - start
    if len(row['texts']) != 8:
        raise RuntimeError(f"{len(row['texts'])} drafts")
    row = dict(row, id=item['id'], seed=seed, arm=arm, data=data, model=kit.name, prompt_mode=kit.mode, split=item['split'], seconds=round(seconds, 3), cost=cost)
    if 'answers' in item:
        row.update(gold_count=len(item['answers']), groups=[match_coverageqa_group(x, item['answers'], item.get('category')) if x else None for x in row['texts']])
    return row
