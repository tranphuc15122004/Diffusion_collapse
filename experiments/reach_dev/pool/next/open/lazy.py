"""The same drafts with fewer reads. A row of the canvas is not read in a step whose outcome cannot change its text:
    done     a stop has been written and every cell before it is full. Written cells never change, and the text ends at the stop.
    leaf     all cells written in this step belong to the leaf that the draft drew, so their words are known.
    twin     another row of this step holds the same canvas, so both are read as one: the model gives equal rows equal laws. It is the only cache that is exact here. The usual one (keep the prompt, read the new words only)
             changes the laws, because the prompt sees every cell behind it.
With `leave` the decoder is also left (Ended) as soon as all eight drafts are `done`: its other steps read nothing and still sample from 126,000 words for every cell.
The decoder runs unchanged; it gets made-up logits for such rows. `done` holds for every decoder that keeps what it has written (SCOUT, EGI, Det), so the comparison of cost gives it to all of them."""
import contextlib
from types import SimpleNamespace
from unittest.mock import patch
import torch
from experiments.reach_dev.pool.lfcode import opening
from experiments.reach_dev.pool.next.open import thrift


class Ended(Exception):
    """every draft has its last word; .rows holds the canvas"""
    def __init__(self, rows): self.rows = rows


@contextlib.contextmanager
def lazy(model, size, writer=lambda: None, cost=None, leave=False):
    """size: (cells, steps); writer(): the object with .pick and .table once a leaf has been drawn; cost: gets the rows offered and the rows read"""
    n, steps = size; quota, plain, stops = -(-n // steps), model.forward, opening.STOPS; cost = {} if cost is None else cost; cost.update(rows=0, read=0); seen = {}

    def over(row):
        end = next((i for i, t in enumerate(row) if t in stops), None)
        return end is not None and opening.MASK not in row[:end]

    def idle(row, k):
        if over(row): return True
        w = writer(); pick = getattr(w, 'pick', None)
        return pick is not None and sum(t == opening.MASK and p >= 0 for t, p in zip(row, w.table.paths[pick[k]])) >= quota

    def forward(input_ids=None, attention_mask=None, **kw):
        x = input_ids
        if 'shape' not in seen and len(x) == opening.K:  # the first step: eight equal rows that end in an empty canvas (SCOUT's is a little shorter than the budget)
            row = x[0].tolist(); free = next((i for i, t in enumerate(reversed(row)) if t != opening.MASK), len(row))
            if n // 2 < free <= n and bool((x == x[:1]).all()): seen.update(shape=x.shape, n=free)
        if x.shape != seen.get('shape'): return plain(x, attention_mask=attention_mask, **kw)
        now = x[:, -seen['n']:].tolist()
        if leave and all(map(over, now)): raise Ended(now)
        live = [k for k, row in enumerate(now) if not idle(row, k)]; first = {tuple(now[k]): k for k in reversed(live)}; need = sorted(first.values()); thrift.IDLE.update(set(range(len(x))) - set(live)); cost['rows'] += len(x); cost['read'] += len(need)
        if len(need) == len(x): out = plain(x, attention_mask=attention_mask, **kw); seen['size'] = out.logits.shape[-1]; return out
        if need:
            cut = lambda v: v[need] if torch.is_tensor(v) and v.dim() and len(v) == len(x) else v
            part = plain(x[need], attention_mask=cut(attention_mask), **{a: cut(v) for a, v in kw.items()}).logits; seen['size'] = part.shape[-1]
        full = torch.zeros((*x.shape, seen['size']), dtype=getattr(model, 'dtype', torch.float32), device=x.device); full[..., 5] = 40.  # all of the chance on one harmless word: the sampler wants a proper law
        if need: full = full.to(part.dtype); full[live] = part[[need.index(first[tuple(now[k])]) for k in live]]
        return SimpleNamespace(logits=full)

    with patch.object(model, 'forward', forward): yield cost
