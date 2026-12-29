"""SCOUT at the first token that still holds a choice, and one control. The formula, its two constants, the three questions of the self-check and the decoder are those of the locked version (lfcode/openfirst.py), which runs here unchanged.

scout    1. Build the table of openings for token 1, as the locked version does.
         2. If at least .95 of its weight belongs to tentative answers whose first content word is the same, there is nothing left to choose here: write that word and build the table for the token behind it.
            The same if the nucleus holds one single token and no end of text: write it and look one token further.
         3. At the first token where this is not so, act as the locked version does: draw this token for each draft from the table in step 1, then write the rest.
         Every sequence of the search is paid from the same budget. A quarter of the decoding steps is always kept for writing: a table that would cost more is not built, and the usual sampler goes on from there.
         The words already written stand behind the prompt, for the table, for the self-check and for the decoder. If the search stays at token 1, the drafts are those of the locked version, token for token.
hidden   the first token is drawn as in the arm opendet (table of SCOUT, then the order of Det) but shown to the model only in the last step. It removes one thing from SCOUT: that the rest of the answer can follow the opening.
"""
import collections, hashlib, math
from types import SimpleNamespace
from unittest.mock import patch
import torch
from src import llada_sampler as llada
from src.data_utils import decode_ids_clipped_at_stop, format_prompt, strip_generation_text
from src.metrics.knowledge import clean_qa_prediction, normalize_text
from experiments.reach_dev.pool.confirm.arms import codes, written
from experiments.reach_dev.pool.lfcode import b200_arms as core, openfirst, opening, run_first, run_open
from experiments.reach_dev.pool.m3lf import policy, run
from experiments.reach_dev.pool.position.arms import tables

NEED, FAR = .95, 16  # share of the weight on one word, the same .95 as the nucleus; the search ends inside the 16 cells that SCOUT writes from the left
MODE = dict(both=False, skip=False)  # both: also decode the version fixed at token 1 when the search has moved on; skip: no drafts when it has not, because they are stored


class Dear(Exception):
    """the table would leave less than a quarter of the steps for writing"""


def content(text):
    """the first word of a tentative answer after the clean-up of the scorer, without an article"""
    return next((w for w in normalize_text(clean_qa_prediction(text)).split() if w not in ('a', 'an', 'the')), '')


class Token(openfirst.Table):
    """the table of SCOUT for the token behind `before`; with nothing before it, the locked table"""
    def __init__(self, model, tok, question, prompt, n, before=(), room=None):
        self.before, self.room = list(before), room
        super().__init__(model, tok, question, [*prompt, *before], n - len(before))

    def run(self, rows):
        z = super().run(rows)
        if self.rows == 1:  # the look at the empty cells
            y = z[0, len(self.prompt)].float().clone()
            y[opening.MASK] = -torch.inf
            p, o = y.softmax(-1).topk(512)
            inside = [t for t, w, b in zip(o.tolist(), p.tolist(), (p.cumsum(0) - p).tolist()) if b < .95 and w > 0]
            self.ends, self.sole = any(t in opening.STOPS for t in inside), [t for t in inside if t not in opening.STOPS]
            n = min(len(self.sole), openfirst.MOST)
            if self.room is not None and n > 1 and 3 + 4 * n > self.room:
                raise Dear
        return z

    def judge(self, say):
        return super().judge([self.tok.decode([*self.before, *a]).strip().rstrip('.') or '-' for a in self.answers] if self.before else say)


def settled(t):
    """(word, its share of the weight, the tokens that write it) if the tentative answers agree on their first word, else None"""
    said, weight = [content(t.tok.decode(a)) for a in t.answers], collections.Counter()
    for s, w in zip(said, t.w.tolist()):
        weight[s] += w
    word, share = weight.most_common(1)[0]
    if share < NEED or not word:
        return None
    ids = t.answers[max((k for k, s in enumerate(said) if s == word), key=lambda k: float(t.w[k]))]
    for n in range(1, len(ids) + 1):
        now = t.tok.decode(ids[:n])
        if content(now) == word and (n == len(ids) or not t.tok.decode(ids[:n + 1])[len(now):][:1].isalnum()):
            break
    return word, share, ids[:n]


def walk(kit, item, data):
    """the prompt, the tokens that are settled, the table of the token at which SCOUT acts, the table of token 1, and what was seen on the way"""
    n, steps = run.SIZE[data]
    prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']
    question, room = item.get('question') or item['query'], 8 * (steps - steps // 4)
    before, spent, path, first = [], 0, [], None
    while True:
        try:
            t = Token(kit.model, kit.tok, question, prompt, n, before, None if first is None else room - spent)
        except Dear:
            t = SimpleNamespace(tokens=[], p=[], odds=None, answers=[], w=None, kind='dear', rows=1)
        first, spent, new, word, share = first or t, spent + t.rows, [], None, None
        if t.kind == 'decided' and len(t.sole) == 1 and not t.ends:
            new = t.sole
        elif t.kind == 'closed' and (s := settled(t)):
            word, share, new = s
        path.append(dict(at=len(before) + 1, kind=t.kind, rows=t.rows, options=len(t.tokens), word=word, share=share and round(share, 4), written=new))
        if not new or len(before) + len(new) >= FAR or spent >= room:
            break
        before += new
    if t is not first:
        t.rows = spent
    return prompt, before, t, first, path


class Behind:
    """a tokenizer that puts the settled tokens behind one prompt; everything else is the tokenizer itself"""
    def __init__(self, tok, text, before):
        self.tok, self.text, self.before = tok, text, list(before)

    def __getattr__(self, name):
        return getattr(self.tok, name)

    def __call__(self, x, *a, **kw):
        out = self.tok(x, *a, **kw)
        if x == self.text:
            return {'input_ids': [*out['input_ids'], *self.before]}
        if isinstance(x, list) and x and all(t == self.text for t in x):
            ids, mask = out['input_ids'], out['attention_mask']
            more = torch.tensor(self.before, dtype=ids.dtype).expand(len(x), -1)
            return {'input_ids': torch.cat([ids, more], 1), 'attention_mask': torch.cat([mask, torch.ones_like(more, dtype=mask.dtype)], 1)}
        return out


def write(kit, item, seed, data, table, before):
    """the locked decoder, started behind the settled tokens with a table that is already paid for"""
    tok = Behind(kit.tok, format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), before) if before else kit.tok
    with tables(), patch.object(openfirst, 'Table', lambda *a, **k: table):
        row = run_first.generate(kit.model, tok, kit.proto, kit.table, kit.seen, {k: v for k, v in item.items() if k != 'answers'}, seed, 'openfirst', data, kit.mode)
    if before:
        ids = [[*before, *x] for x in row['ids']]
        row = dict(row, ids=ids, order=[[0] * len(before) + o for o in row['order']], texts=[strip_generation_text(decode_ids_clipped_at_stop(kit.tok, x, run.STOPS), item['dataset']) for x in ids])
    return row


@torch.inference_mode()
def scout(kit, item, seed, data):
    _, before, t, first, path = walk(kit, item, data)
    found = dict(place=len(before) + 1, moved=bool(before), path=path, before=before)
    if MODE['skip'] and not before:
        return dict(found, texts=[''] * 8, ids=[[]] * 8, order=[[]] * 8, same=True, kind=t.kind, look_rows=t.rows)
    steps = run.SIZE[data][1]
    row = dict(write(kit, item, seed, data, t, before), **found, sequences=t.rows + 8 * (steps - math.ceil(t.rows / 8)))  # what this version costs, without the fixed one below
    if MODE['both'] and before:
        row['fixed'] = write(kit, item, seed, data, first, [])
    return row


class Hidden(openfirst.OpenFirst):
    """opendet, but the opening is kept back until the last step"""
    def __init__(self, seen, generator, table, last):
        super().__init__(seen, generator, table, lead=0, host='det')
        self.last, self.kept = last, None

    def tokens(self, original):
        draw = super().tokens(original)

        def f(logits, **kw):
            out = draw(logits, **kw)
            x0 = out['x0'].clone()
            if self.step == 1:
                self.kept = x0[:, 0].clone()
            x0[:, 0] = self.kept
            return written(out, x0)
        return f

    def order(self, solve):
        def f(**kw):  # as in b200_arms.When
            u = kw['m_rows'] * 1e5
            still = self.seen['x'][:, -self.n] == opening.MASK
            u[still, 0] += 1e6 * ((self.step == self.last) - (self.step < self.last))
            return solve(**dict(kw, u_rows=u, eta=0., floor_mode='none'))
        return f


@torch.inference_mode()
def hidden(kit, item, seed, data):
    n, steps = run.SIZE[data]
    prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']
    t = openfirst.Table(kit.model, kit.tok, item.get('question') or item['query'], prompt, n)
    less = math.ceil(t.rows / 8)
    s = Hidden(kit.seen, codes(kit, item, seed), t, steps - less)
    with tables(), patch.object(policy, 'lfstart2', lambda: s), patch.dict(run.SIZE, {data: (n - 2 * less, steps - less)}), \
            patch.object(llada, 'generate_llada_batch', lambda *a, plain=llada.generate_llada_batch, **k: plain(*a, **dict(k, rank_apply_top_p=True))):
        row = run_open.plain(kit.model, kit.tok, kit.proto, kit.table, kit.seen, {k: v for k, v in item.items() if k != 'answers'}, seed, 'lfstart2', data, kit.mode)
    if any(o[0] != max(o) for o in row['order']) or [x[0] for x in row['ids']] != s.kept.tolist():
        raise RuntimeError('the opening was not kept until the last step')
    return dict(row, opening=s.log, kind=t.kind, look_rows=t.rows, saved_rows=8 * less)


OWN = dict(scout=scout, hidden=hidden)


def install():
    """makes the runner know the two arms. To be called after the additions of position, confirm and qampari"""
    usual = core.controlled
    core.HOT.update(dict.fromkeys(OWN))
    core.controlled = lambda kit, item, seed, arm, data: OWN[arm](kit, item, seed, data) if arm in OWN else usual(kit, item, seed, arm, data)
