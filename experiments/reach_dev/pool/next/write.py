"""Drafts from a table of complete answers. Each draft draws one answer, alone.
    straight   the answer is the draft: the tree has written it to its end, with every branch token in view of the tokens behind it. Nothing is decoded.
    draft      for comparison: the draft writes the tokens of its answer up to the last branch point, one a step from the left; those behind it, and all others, come from the locked decoder of SCOUT
               (lfcode/openfirst.py, run_first.py), which runs here unchanged."""
import hashlib
from types import SimpleNamespace
from unittest.mock import patch
import torch
from src.data_utils import format_prompt
from experiments.reach_dev.pool.lfcode import openfirst, opening, run_first
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.position.arms import tables


def path(found):
    """the tokens a draft has to write itself: up to the last branch point; an end that was one of several choices is written too"""
    last = max(found['at'], default=0)
    return (list(found['ids']) + [opening.STOPS[-1]])[:last]


def answers(rows, listed, q):
    """what the locked runner reads from a table. listed: entries of branch.merge; q: the chance of each"""
    keep = [(a, float(w)) for a, w in zip(listed, q) if w > 0 and path(a)]
    s = sum(w for _, w in keep)
    return SimpleNamespace(paths=[path(a) for a, _ in keep], tokens=[path(a)[0] for a, _ in keep], answers=[a['ids'] for a, _ in keep], p=[a['p'] for a, _ in keep], odds=None, kind='tree', rows=rows,
                           w=torch.tensor([w / s for _, w in keep], dtype=torch.float64))


class Write(openfirst.OpenFirst):
    def tokens(self, original):
        def f(logits, **kw):
            out = original(logits, **kw)
            self.n, self.step, t = logits.shape[1], self.step + 1, self.table
            if self.step == 1:
                u = torch.rand(opening.K, generator=self.g, device=logits.device, dtype=torch.float64)
                i = torch.searchsorted(t.w.to(logits.device).cumsum(0), u, right=True).clamp_max(len(t.paths) - 1).tolist()
                ends = [x in opening.STOPS for x in out['x0'][:, 0].tolist()]  # a draft that the reference sampler ends right there keeps that end, as in SCOUT
                self.pick = [-1 if e else j for e, j in zip(ends, i)]
                self.log = [[(0, int(out['x0'][k, 0]) if j < 0 else t.paths[j][0], len(t.paths), None if j < 0 else round(float(t.w[j]), 4))] for k, j in enumerate(self.pick)]
            todo = [(k, t.paths[j][self.step - 1]) for k, j in enumerate(self.pick) if j >= 0 and len(t.paths[j]) >= self.step]
            self.on = [False] * opening.K
            if todo:
                x0 = out['x0'].clone()
                for k, v in todo:
                    x0[k, self.step - 1] = v
                out['x0'] = x0
                for name in ('raw', 'sample', 'rank'):
                    out[f'chosen_{name}_probs'] = out[f'{name}_probs'].gather(-1, x0[..., None])[..., 0]
            return out
        return f


def straight(kit, item, seed, table):
    """eight drafts without decoding. The random numbers come from the id and the seed, as in the locked runner, on the processor: every machine draws the same"""
    g = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(f"{item['id']}|{seed}|codes".encode()).digest()[:7], 'big'))
    u = torch.rand(opening.K, generator=g, dtype=torch.float64); i = torch.searchsorted(table.w.cumsum(0), u, right=True).clamp_max(len(table.answers) - 1).tolist()
    return dict(ids=[list(table.answers[j]) for j in i], texts=[kit.tok.decode(table.answers[j]).strip() for j in i], pick=i, kind=table.kind, look_rows=table.rows, calls=table.calls)


def draft(kit, item, seed, data, table, used=0):
    """eight drafts by the locked runner, with this table (None: the locked SCOUT; used: rows that were read before it and count in the budget)"""
    item = {k: v for k, v in item.items() if k != 'answers'}
    go = lambda: run_first.generate(kit.model, kit.tok, kit.proto, kit.table, kit.seen, item, seed, 'openfirst', data, kit.mode)
    with tables():
        if table is None:
            def heavier(*a, plain=openfirst.Table, **k):
                t = plain(*a, **k); t.rows += used; return t
            with patch.object(openfirst, 'Table', heavier):
                return go()
        writers = []
        def new(*a, **k):
            writers.append(Write(*a, **k)); return writers[-1]
        with patch.object(openfirst, 'Table', lambda *a, **k: table), patch.object(openfirst, 'OpenFirst', new):
            row = go()
    for x, j in zip(row['ids'], writers[0].pick):
        if j >= 0 and any(p not in (-1, t) for t, p in zip(x, table.paths[j])):  # -1: a cell that this leaf leaves open
            raise RuntimeError('a draft did not write the answer it drew')
    return dict(row, pick=writers[0].pick)
