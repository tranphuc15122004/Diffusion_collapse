"""Additions to the arms of lfcode/b200_arms.py for PREREG_POSITION.md. OpenFirst, EGI and every arm that already ran are used as they are.

egi_check               EGI with the check of OpenFirst. EGI writes one token before all others, in the cell whose entropy on the empty canvas is highest. Here this token is drawn from softmax(z/4 + 2.5 s), as OpenFirst draws
                        its first token: the same list of at most 16 tokens, the same two completion passes, the same three questions, the same budget. A draft that EGI's own draw ends in this cell keeps its stop token.
                        Every later step is EGI's own code.
when28, when30, when31  the arms when1 ... when32 at three more steps
Every row also says where the accepted answers of its question part, in the tokens of the model that wrote it.
"""
import collections, contextlib, inspect, itertools, json, math
from unittest.mock import patch
import torch
from src import llada_sampler as llada, model_loader as ml
from src.official_baselines import adapters, egi_paper
from experiments.reach_dev.pool.lfcode import b200_arms, openfirst, opening, run_first, run_night
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.position.plan import FILE, FORTY

MOST_ROWS = 4 * openfirst.MOST + 3  # what a full list costs: the empty canvas, two passes and two questions for each token, the list of answers in two directions
SWAP = ('torch.argmax(scores, dim=-1, keepdim=True)', 'torch.full((bsz, 1), CELL, device=device)'), ('toks, probs = _sample_from_logits(', 'toks, probs = START(')


class Place(openfirst.Table):
    """The table of OpenFirst for another cell. `at` counts from 0; at = 0 gives the table of OpenFirst itself."""
    at = None

    def pick(self, z):
        """EGI's choice, the cell with the highest entropy at temperature 1, among the cells that are still there when a full list has been paid for"""
        p = z[:len(z) - 2 * math.ceil(MOST_ROWS / 8)].softmax(-1)
        return int((-torch.special.xlogy(p, p).sum(-1)).argmax())

    def run(self, rows):
        z = super().run(rows)
        if self.at is None:  # the first call is the empty canvas. openfirst.Table reads its first cell, so the chosen cell is moved there
            y = z[0, len(self.prompt):].float().clone()
            y[:, opening.MASK] = -torch.inf
            self.at = self.pick(y)
            z = z.roll(-self.at, 1)
        return z

    def finish(self, tokens):
        """two greedy passes, as in openfirst.Table: the first writes the leftmost open cell, the second all others"""
        n = max(openfirst.LENGTH, self.at + 1)
        x = [[opening.MASK] * self.at + [t] + [opening.MASK] * (n - self.at - 1) for t in tokens]
        for j in (1, 2):
            for b in range(0, len(x), 8):
                z = self.run([self.prompt + r for r in x[b:b + 8]])[:, len(self.prompt):].float()
                z[..., opening.MASK] = -torch.inf
                for r, best in zip(x[b:b + 8], z.argmax(-1).tolist()):
                    if j == 2:
                        r[:] = [v if t == opening.MASK else t for t, v in zip(r, best)]
                    else:
                        i = r.index(opening.MASK)
                        r[i] = best[i]
        return [r[:next((i for i, t in enumerate(r) if t in opening.STOPS), n)][:openfirst.SHOWN] for r in x]


def started(table):
    """EGI's generation code with two expressions of its first step replaced: which cell is written, and what is drawn for it"""
    def start(logits, **kw):
        own, p = egi_paper._sample_from_logits(logits, **kw)
        if not table.tokens:  # fewer than two tokens to choose from: EGI's own draw
            return own, p
        u = torch.rand(len(own), generator=kw['generator'], device=own.device, dtype=torch.float64)  # one number for each draft; no draft reads another
        i = torch.searchsorted(table.w.to(own.device).cumsum(0), u, right=True).clamp_max(len(table.tokens) - 1)
        return torch.where(torch.isin(own, own.new_tensor(run.STOPS)), own, own.new_tensor(table.tokens)[i]), p
    text = inspect.getsource(egi_paper.generate_egi_paper_batch)
    for old, new in SWAP:
        if text.count(old) != 1:
            raise RuntimeError(f'EGI code has changed: {old}')
        text = text.replace(old, new)
    space = dict(vars(egi_paper), CELL=table.at, START=start)
    exec(compile('from __future__ import annotations\n' + text, 'egi_check', 'exec'), space)
    return space['generate_egi_paper_batch']


def generate(model, tok, proto, table, seen, item, seed, arm, data, mode, plain=run_first.generate):
    if arm != 'egi_check':
        return plain(model, tok, proto, table, seen, item, seed, arm, data, mode)
    from src.data_utils import format_prompt
    n, steps = run.SIZE[data]
    prompt = tok(format_prompt(item, proto, mode=mode, tokenizer=tok), add_special_tokens=False)['input_ids']
    with torch.inference_mode():
        t = Place(model, tok, item.get('question') or item['query'], prompt, n)
    less = math.ceil(t.rows / 8)
    with patch.object(adapters, 'generate_egi_paper_batch', started(t)), patch.dict(run.SIZE, {data: (n - 2 * less, steps - less)}):
        row = plain(model, tok, proto, table, seen, item, seed, 'egi_paper', data, mode)
    if any(o[t.at] != 1 or o.count(1) != 1 for o in row['order']) or t.tokens and any(x[t.at] not in (*t.tokens, *run.STOPS) for x in row['ids']):
        raise RuntimeError('the first step did not write the chosen cell from the list')
    return dict(row, place=t.at + 1, kind=t.kind, look_rows=t.rows, saved_rows=8 * less,
                options=dict(tokens=t.tokens, p=[round(x, 5) for x in t.p], odds=[round(x, 3) for x in t.odds or []], w=[round(float(x), 5) for x in t.w] if t.tokens else [], said=[tok.decode(a) for a in t.answers]))


def parting(tok, answers):
    """{place: number of pairs}: for every two accepted answers the first token, counted from 1, in which their first spellings differ"""
    ids = [tok(a[0], add_special_tokens=False)['input_ids'] for a in answers]
    return dict(sorted(collections.Counter(next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y))) + 1 for x, y in itertools.combinations(ids, 2)).items()))


def place(pairs):
    """the place where most pairs of answers part; the earlier one if two places are as common. Keys may be text, as json stores them"""
    return min(((-n, int(k)) for k, n in pairs.items()), default=(0, 1))[1]


@contextlib.contextmanager
def tables():
    """`src` after 88c5279 drops the probability tables when positions are ranked as in Det; the arms that change the order of Det read them. With older code this changes nothing."""
    name = 'sample_candidates_and_rank_stats'
    if 'keep_full_probs' not in inspect.getsource(llada):
        yield
        return
    with contextlib.ExitStack() as s:
        for m in (llada, ml):
            s.enter_context(patch.object(m, name, lambda logits, full=getattr(m, name), **kw: full(logits, **{**kw, 'keep_full_probs': True})))
        yield


def install():
    """makes the runner of lfcode know the new arms and the forty questions"""
    b200_arms.WHEN.update(when28=28, when30=30, when31=31)
    run_first.generate = generate
    run.SIZE.update({FORTY: (64, 32)})
    load, whole = run_night.load, b200_arms.generate
    run_night.load = lambda data: [json.loads(l) for l in open(FILE)] if data == FORTY else load(data)

    def cell(kit, item, seed, arm, data):
        with tables():
            row = whole(kit, item, seed, arm, data)
        return dict(row, parting=parting(kit.tok, item['answers'])) if 'answers' in item else row
    b200_arms.generate = cell
