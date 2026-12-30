"""lead goes to the code it was always run with. egi_lead differs from TWIG in one thing: the table of leaves holds the first token of EGI (src/official_baselines/egi_paper.py) in place of the leaves of the tree."""
import time
import torch
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.next.final import arms as before
from experiments.reach_dev.pool.next.open import leaves as L
from experiments.reach_dev.pool.next.unified import arms as U
from experiments.reach_dev.pool.lfcode import opening
HEAT, NUCLEUS = .9, .95  # egi_init_temp and top_p of the baseline


def first(kit, item, cells):
    """the law of EGI's first step on the empty canvas: (cell of the largest entropy, tokens, their chances)"""
    net = before.reader(kit, item); z = net([net.prompt + [opening.MASK] * cells])[0, len(net.prompt):].float().clone(); z[:, opening.MASK] = -torch.inf
    p = z.softmax(-1); at = int((-torch.special.xlogy(p, p).sum(-1)).argmax()); w, v = (z[at] / HEAT).softmax(-1).sort(descending=True)
    n = 1 + int((w.cumsum(0)[:-1] <= NUCLEUS).sum()); keep = w[:n] > 0; w, v = w[:n][keep], v[:n][keep]; return at, v.tolist(), (w.double() / w.double().sum()).tolist()


def table(kit, item, cells):
    """a leaf for each token: open cells in front of it, no check"""
    at, tokens, p = first(kit, item, cells); return [dict(ids=[t], path=[-1] * at + [t], text='', logp=float(torch.tensor(w, dtype=torch.float64).log()), odds=0., ended=False) for t, w in zip(tokens, p)], at


@torch.inference_mode()
def generate(kit, q, seed, arm, seeds=()):
    if arm != 'egi_lead': return U.generate(kit, q, seed, arm, seeds)
    item = before.request(kit, q, seed); data = 'inftest' if 'query' in q else 'covtest'; U.sync(kit); start = time.monotonic()
    with U.quick(kit):
        found, at = table(kit, item, run.SIZE[data][0]); torch.manual_seed(seed); row = L.drafts(kit, item, seed, data, found, False, skip=True)
    U.sync(kit); return dict(texts=row['texts'], cell=at, options=len(found), firsts=[found[j]['ids'][0] for j in row['pick']], reads=row['reads'], seconds=round(time.monotonic() - start, 3))


setup = U.setup
