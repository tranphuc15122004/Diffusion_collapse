"""The jobs of the final run (PREREG.md), one function for each. All of them read the question and nothing else; the accepted answers are in gold.json, which no program with a model opens.

tree       the method: the tree of complete answers from the left (orders/core.py, unchanged), and one check of every answer
controls   the same tree in the usual order of a diffusion model (sure), with one token for each read (step), and with another nucleus (n90, n99); one check of all their answers
sample     answers written from the left by sampling, with the same number of rows, and the same check: is the tree needed?
lists      eight requests for five answers, and the same check
t1_*, b_*  Det, but the time of one token is set by hand: written as early as possible, drawn then but shown to the model only in the last step, or drawn and written in the last step
other arms the frozen code of the paper"""
import contextlib, hashlib, math, random, time
from types import SimpleNamespace
from unittest.mock import patch
import torch
from src.data_utils import decode_ids_clipped_at_stop, format_prompt, strip_generation_text
from experiments.reach_dev.pool.confirm import arms as confirm
from experiments.reach_dev.pool.confirm.plan import ASK, TAIL
from experiments.reach_dev.pool.lfcode import b200_arms as core, opening
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.next import branch as B
from experiments.reach_dev.pool.next.orders import core as orders
from experiments.reach_dev.pool.position import arms as position
from experiments.reach_dev.pool.qampari.plan import ASK as SHORT
LIMIT, BLOCK, LEFT = 112, 32, ('qwen', 'llama')
TIMED = {f'{c}_{t}': (c, t) for c in ('t1', 'b') for t in ('early', 'hidden', 'late')}


def request(kit, q, seed):
    """the question as every arm gets it. Passages: at most 96 tokens of each, in an order that depends on question and seed alone, as in scout_batch/arms.py"""
    if 'query' in q: return dict(id=q['id'], split='test', dataset='infinity_chat100', query=q['query'])
    text = q['question']
    if q.get('evidence'):
        docs = sorted(q['evidence'], key=lambda d: hashlib.sha256(f"{q['id']}|{seed}|{d['pid']}".encode()).hexdigest())
        text = '\n'.join(kit.tok.decode(kit.tok(d['text'], add_special_tokens=False)['input_ids'][:96]) for d in docs) + '\n\n' + text
    return dict(id=q['id'], split='test', dataset='coverageqa', question=text)


# ------------------------------------------------------------------------------------------------------------- one way to read rows and to check answers for each family
class Window:
    """logits of the first cells only; the caller asks for the slice behind the prompt and gets them"""
    def __init__(self, z): self.z = z
    def __getitem__(self, _): return self.z


class Masked:
    """LLaDA and Dream, also the Base models: a question in plain text there, and an answer ends at a line break too"""
    def __init__(self, kit, item):
        self.kit, self.net = kit, B.Net(kit.model); plain = kit.mode == core.PLAIN; self.tok = core.Text(kit.tok) if plain else kit.tok; self.stops = opening.STOPS
        if plain:
            if not hasattr(kit, 'breaks'): kit.breaks = tuple(t for t in range(len(kit.tok)) if t not in opening.STOPS and '\n' in kit.tok.decode([t]))
            self.stops = (opening.STOPS[0], *kit.breaks, opening.STOPS[-1])
        self.prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']; self.text = item.get('question') or item['query']
    rows = property(lambda s: s.net.rows)
    calls = property(lambda s: s.net.calls)
    def __call__(self, rows): return self.net(rows)
    def check(self, say): return B.Ask(self.net, self.tok, self.text).checks(('conditions~',), say)['conditions~']


class Other:
    """what the three families below share: B.Ask for the words of the check, and the counters"""
    def __init__(self, kit, item):
        self.kit, self.tok, self.stops, self.rows, self.calls = kit, kit.tok, opening.STOPS, 0, 0; self.text = item.get('question') or item['query']; self.ask = B.Ask(None, kit.tok, self.text)
        self.prompt = kit.tok(format_prompt(item, kit.proto, mode='chat_template', tokenizer=kit.tok), add_special_tokens=False)['input_ids']
    def turns(self, say): return [self.ask.chat([(r, c.replace('{q}', self.ask.q).replace('{a}', a)) for r, c in B.CONDITIONS]) for a in say]
    def count(self, n): self.rows += n; self.calls += 1


class LeftToRight(Other):
    """an autoregressive model can read the law of the next token only: every other empty cell is flat, so each token costs one more read"""
    def last(self, rows):
        at, most = [len(r) - 1 for r in rows], max(map(len, rows)); x = torch.tensor([r + [self.stops[0]] * (most - len(r)) for r in rows], device=self.kit.model.device); self.count(len(rows))
        return self.kit.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[torch.arange(len(rows)), at].float()  # nothing on the right can reach a position on its left

    def __call__(self, rows):
        n = len(self.prompt); at = [r.index(opening.MASK, n) for r in rows]; z = self.last([r[:i] for r, i in zip(rows, at)]); out = torch.zeros(len(rows), B.SHOWN, z.shape[-1], device=z.device); out[torch.arange(len(rows)), [i - n for i in at]] = z; return Window(out)

    def check(self, say):
        rows, out = self.turns(say), []
        for k in range(0, len(rows), 8): out += self.ask.lean(self.last(rows[k:k + 8])).tolist()
        return [round(x, 3) for x in out]


class Sdar(Other):
    """SDAR: the partner's program (block_scout/sdar.py) reads blocks of 32 cells; the 16 cells of the tree are the first half of the first block"""
    def __init__(self, kit, item):
        from experiments.reach_dev.pool.block_scout import sdar
        super().__init__(kit, item); self.b = sdar.Batch(kit, item)

    def __call__(self, rows):
        self.count(len(rows)); n = len(self.prompt); return Window(torch.cat([self.b.block([r[n:] + [opening.MASK] * (BLOCK - B.CELLS) for r in rows[k:k + 8]])[:, :B.SHOWN] for k in range(0, len(rows), 8)]))

    def check(self, say):
        out = []
        for ids in self.turns(say): pad = (-len(ids)) % BLOCK; x = torch.tensor([[self.tok.pad_token_id] * pad + ids + [opening.MASK, opening.STOPS[0]]], device=self.b.device); self.count(1); out.append(round(float(self.ask.lean(self.b.forward(x, pad, 2)[0, 0])), 3))
        return out


class Mini(Other):
    """LLaDA2.0-mini: the partner's program (supplement_3090/supplement_arms.py), blocks of 32 cells"""
    def read(self, rows):
        from experiments.reach_dev.pool.supplement_3090 import supplement_arms as partner
        self.count(len(rows)); return partner._llada2_forward(self.kit.model, rows)

    def __call__(self, rows):
        n = len(self.prompt); pad = [self.tok.pad_token_id] * ((-n) % BLOCK); full = [pad + r + [opening.MASK] * (BLOCK - B.CELLS) for r in rows]; n += len(pad)
        return Window(torch.cat([self.read(full[k:k + 8])[:, n:n + B.SHOWN].float() for k in range(0, len(full), 8)]))

    def check(self, say): return [round(float(self.ask.lean(self.read([r + [opening.MASK, opening.STOPS[0]]])[0, -2])), 3) for r in self.turns(say)]


def reader(kit, item): return dict(sdar=Sdar, mini=Mini).get(kit.name, LeftToRight if kit.name in LEFT else Masked)(kit, item)


# ------------------------------------------------------------------------------------------------------------- trees and other sources of complete answers
class OneByOne:
    """only the first empty cell of a row may be used: every token costs a read of its own"""
    def __init__(self, net): self.net = net
    def __call__(self, rows):
        z = self.net(rows)[:, len(self.net.prompt):len(self.net.prompt) + B.SHOWN].float().clone()
        for k, r in enumerate(rows): z[k, r.index(opening.MASK, len(self.net.prompt)) - len(self.net.prompt) + 1:] = 0.
        return Window(z)


def grown(net, rule='left', nucleus=.95, limit=LIMIT):
    with patch.object(B, 'NUCLEUS', nucleus), patch.object(opening, 'STOPS', tuple(net.stops)): return orders.grow(OneByOne(net) if rule == 'step' else net, net.prompt, 'left' if rule == 'step' else rule, limit)


class Answers:
    """different texts of one question, each checked once"""
    def __init__(self, net): self.net, self.say = net, {}
    def text(self, t):
        t = t.strip().rstrip('.'); return self.say.setdefault(t, len(self.say)) if B.key(t) not in ('', '-') else None
    def of(self, found):
        out = []
        for f in found:
            j = self.text(self.net.kit.tok.decode(f['ids'])) if f['ended'] else None
            if j is not None: out.append([j, round(f['logp'], 4), f['used'], len(f['ids'])])
        return out
    def row(self, **more): return dict(say=list(self.say), marks=self.net.check(list(self.say)) if self.say else [], rows=self.net.rows, calls=self.net.calls, **more)


def tree(kit, item, seed):
    net = reader(kit, item); A = Answers(net); found = grown(net); return A.row(trees=dict(left=A.of(found)), unended=sum(not f['ended'] for f in found))


def controls(kit, item, seed):
    net = reader(kit, item); A, out, used = Answers(net), {}, {}
    for name, how in dict(sure=('sure', .95), step=('step', .95), n90=('left', .90), n99=('left', .99)).items(): before = net.rows; out[name] = A.of(grown(net, *how)); used[name] = net.rows - before
    return A.row(trees=out, used=used)


def sample(kit, item, seed):
    """the same reads as the tree, but at a choice one token is drawn (temperature 1, the same nucleus) and the text goes on alone. No row is saved when two texts pass the same place"""
    net = reader(kit, item); A, texts, live, stops = Answers(net), {}, [], set(net.stops); g, n, used = random.Random(int(hashlib.sha256(f"{item['id']}|{seed}|sample".encode()).hexdigest()[:14], 16)), len(net.prompt), 0
    while used < LIMIT:
        live += [()] * (min(B.WIDE, LIMIT - used) - len(live)); take, live = live[:LIMIT - used], []; used += len(take)
        z = net([net.prompt + list(p) + [opening.MASK] * (B.CELLS - len(p)) for p in take])[:, n:n + B.SHOWN].float().clone(); z[..., opening.MASK] = -torch.inf; w, v = z.softmax(-1).topk(B.TOP)
        for p, ws, vs in zip(take, w.tolist(), v.tolist()):
            text, fresh = list(p), True
            while True:
                i = len(text)
                if i == B.SHOWN: break  # twelve tokens without an end
                mass, some = 0., []
                for x, t in zip(ws[i], vs[i]):
                    if mass >= B.NUCLEUS: break
                    mass += x; some.append((t, x))
                ends = [t for t, _ in some if t in stops]; choices = len(some) - max(0, len(ends) - 1)
                if choices > 1 and not fresh: live.append(tuple(text)); break  # words were written since this row was read
                t = g.choices([t for t, _ in some], [x for _, x in some])[0]
                if t in stops:
                    j = A.text(kit.tok.decode(text))
                    if j is not None: texts[j] = texts.get(j, 0) + 1
                    break
                text.append(t); fresh = False
                if choices > 1:
                    if len(text) < B.SHOWN: live.append(tuple(text))
                    break
    return A.row(counts=[[j, c] for j, c in texts.items()])


def lists(kit, item, seed, known=None):
    """known: lists that an earlier run has written for this question; they are only checked"""
    if known is None:
        ask = dict(item, question=item['question'].replace(SHORT, '').replace(TAIL, '').strip() + ' ' + ASK['ask_list']); row = core.generate(kit, ask, seed, 'det_post', 'covtest')
        known = [confirm.five(decode_ids_clipped_at_stop(kit.tok, r, run.STOPS)) for r in row['ids']]
    A, n = Answers(reader(kit, item)), {}
    for l in known:
        for t in l:
            j = A.text(t)
            if j is not None: n[j] = n.get(j, 0) + 1
    return A.row(counts=[[j, c] for j, c in n.items()], lists=known)


# ------------------------------------------------------------------------------------------------------------- the time of one token
class Timed(core.When):
    """Det, but `cell` (from 0) is written in step `cell` + 1 or in the last step. Everything in front of it is written first, one cell a step from the left; no other cell in front of it and not the cell itself may be taken by
    confidence. hidden: the token is the one that the usual law draws in step `cell` + 1, but it is written in the last step. Up to step `cell` the three ways are the same program"""
    def __init__(self, seen, generator, cell, way, steps):
        super().__init__(seen, generator, cell + 1 if way == 'early' else steps); self.cell, self.way, self.draft = cell, way, None

    def tokens(self, original):
        draw = super().tokens(original)
        def f(logits, **kw):
            out = draw(logits, **kw)
            if self.step == self.cell + 1: self.draft = out['x0'][:, self.cell].clone()
            if self.way != 'hidden' or self.step != self.at: return out
            x0 = out['x0'].clone(); x0[:, self.cell] = self.draft; return confirm.written(out, x0)
        return f

    def order(self, solve):
        def f(**kw):
            u = kw['m_rows'] * 1e5; still = self.seen['x'][:, -self.n:] == opening.MASK
            for k in range(len(u)):
                if self.step <= self.cell: before = int(still[k, :self.cell].sum()); u[k, 0] += 1e6; u[k, 1:before + 1] -= 1e6
                elif bool(still[k, self.cell]): u[k, 0] += 1e6 if self.step == self.at else -1e6
            return solve(**dict(kw, u_rows=u, eta=0., floor_mode='none'))
        return f


def timed(kit, item, seed, arm, b, data='covtest'):
    where, way = TIMED[arm]; cell = 0 if where == 't1' else b - 1; s = Timed(kit.seen, confirm.codes(kit, item, seed), cell, way, run.SIZE[data][1])
    with position.tables(): row = confirm.write(kit, item, seed, data, s, rank_apply_top_p=True)
    when = [[x - min(o) + 1 for x in o] for o in row['order']]
    if any(o[cell] != s.at or o[:cell] != list(range(1, cell + 1)) for o in when) or way != 'late' and [x[cell] for x in row['ids']] != s.draft.tolist(): raise RuntimeError(f'the cells were not written when they should: {[o[:cell + 1] for o in when]}')
    return dict(texts=row['texts'], ids=[x[:16] for x in row['ids']], cell=cell + 1)


# ------------------------------------------------------------------------------------------------------------- one cell of the plan
def sync(kit):
    if kit.model.device.type == 'cuda': torch.cuda.synchronize()


def block(kit, item, seed, arm):
    from experiments.reach_dev.pool.block_scout import sdar
    row = sdar.generate(kit, item, seed, dict(det_post='det', openfirst='scout')[arm], 'dev50'); return dict(texts=row['texts'], cost=row['cost'], kind=row['kind'])


@torch.inference_mode()
def generate(kit, q, seed, arm):
    item = request(kit, q, seed); data = 'inftest' if 'query' in q else 'covtest'; sync(kit); start = time.monotonic()
    if arm in ('tree', 'controls', 'sample'): row = globals()[arm](kit, item, seed)
    elif arm == 'lists': row = lists(kit, item, seed, (q.get('lists') or {}).get(kit.name))
    elif arm in TIMED: row = timed(kit, item, seed, arm, q['b'][kit.name], data)
    elif arm == 'listonly':
        with position.tables(): row = confirm.listonly(kit, item, seed, data)
        row = dict(texts=row['texts'], kind=row['kind'])
    elif kit.name == 'sdar': row = block(kit, item, seed, arm)
    else: r = core.generate(kit, item, seed, arm, data); row = dict(texts=r['texts'], cost=r['cost'], kind=r.get('kind'), place=r.get('place'), options=r.get('options'))
    sync(kit); return dict(row, seconds=round(time.monotonic() - start, 3))


def setup(name, path):
    """one model on the visible card, by the frozen loaders"""
    if name in ('sdar', 'mini'):
        from experiments.reach_dev.pool.block_scout import run as partner, sdar
        from experiments.reach_dev.pool.supplement_3090 import supplement_arms as more
        for file, code in partner.CHECKS[name].items():
            if hashlib.sha256(open(f'{path}/{file}', 'rb').read()).hexdigest() != code: raise RuntimeError(f'{file} is not the file of {partner.MODELS[name]}')
        kit = partner.setup(name, path); opening.MASK, opening.STOPS = (sdar.MASK, tuple(sdar.STOPS)) if name == 'sdar' else (more.LLADA2_MASK, (more.LLADA2_STOP,)); return SimpleNamespace(**dict(vars(kit), name=name, mode='chat_template'))
    kit = core.setup(name, path); position.install()
    if name in LEFT:
        ends = kit.model.generation_config.eos_token_id; ends = {*(ends if isinstance(ends, list) else [ends]), kit.tok.eos_token_id}; opening.STOPS = tuple(sorted(ends)); opening.MASK = kit.model.config.vocab_size - 1  # a number that no text uses; it never reaches the model
    return kit
