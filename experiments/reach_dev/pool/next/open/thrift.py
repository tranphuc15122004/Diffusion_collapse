"""The sampler's own numbers, computed only where they are used. In every step the decoder prepares a token and its chances for each cell of the canvas, but it can write in empty cells only. Written cells are left out here, and so are
the rows that lazy.py did not read. The words stay the same: torch.multinomial draws one exponential number for every cell and every word and takes the largest p / e; the same numbers are drawn here, for all cells, in the same order.
only_here() is for TWIG alone: every other method keeps the code it was run with. same() compares both ways on the machine it runs on; if a single draw differs, the old sampler stays."""
import contextlib
from unittest.mock import patch
import torch
import torch.distributions as dists
from src import llada_sampler as llada, model_loader as ml
from experiments.reach_dev.pool.lfcode import opening
IDLE = set()  # rows with made-up logits in the current step (lazy.py): all of the chance on word 5


def pick(p, e):
    """what Categorical(probs=p).sample() returns when the exponential numbers of torch.multinomial are e"""
    return (p / p.sum(-1, keepdim=True) / e).argmax(-1)


def draw(logits, empty, idle=(), *, temperature, top_p, rank_temperature=None, rank_apply_top_p=True, keep_full_probs=True):
    """empty: which cells can still be written. Two drafts share one call of the random numbers, as in run_first.lean"""
    B, n, V = logits.shape; zero = lambda *s, t=torch.float32: torch.zeros(*s, dtype=t, device=logits.device)
    out = {k: zero(B, n) for k in ('chosen_raw_probs', 'chosen_sample_probs', 'chosen_rank_probs', 'max_prob', 'margin', 'neg_entropy', 'tok_entropy_bits')}; out['x0'] = zero(B, n, t=torch.long)
    if keep_full_probs: out.update({k: zero(B, n, V) for k in ('raw_probs', 'sample_probs', 'rank_probs')})
    for a in range(0, B, 2):
        e = torch.empty(min(2, B - a) * n, V, device=logits.device).exponential_(1).view(-1, n, V)
        for k in range(a, min(a + 2, B)):
            if k in idle:
                out['x0'][k] = 5
                for s in ('chosen_raw_probs', 'chosen_sample_probs', 'chosen_rank_probs', 'max_prob', 'margin'): out[s][k] = 1.
                if keep_full_probs:
                    for s in ('raw_probs', 'sample_probs', 'rank_probs'): out[s][k, :, 5] = 1.
                continue
            at = empty[k].nonzero()[:, 0]
            if not len(at): continue
            z = logits[k, at].float(); sample, rank = llada.compute_rank_distribution_probs(z, temperature=temperature, top_p=top_p, rank_temperature=rank_temperature, rank_apply_top_p=rank_apply_top_p); raw = z.softmax(-1); x = pick(sample, e[k - a, at]); top = rank.topk(2, -1).values
            out['x0'][k, at] = x; out['max_prob'][k, at] = top[:, 0]; out['margin'][k, at] = top[:, 0] - top[:, 1]; out['neg_entropy'][k, at] = torch.special.xlogy(rank, rank).sum(-1); out['tok_entropy_bits'][k, at] = -(torch.special.xlogy(sample, sample) / 0.6931471805599453).sum(-1)
            for s, p in (('raw', raw), ('sample', sample), ('rank', rank)):
                out[f'chosen_{s}_probs'][k, at] = p.gather(-1, x[:, None])[:, 0]
                if keep_full_probs: out[f'{s}_probs'][k, at] = p
    return out


def same(device, n=64, V=20000):
    """does torch draw here as `pick` says?"""
    p = (torch.randn(n, V, generator=torch.Generator().manual_seed(0)) * 2).softmax(-1).to(device); keep = torch.random.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        for s in range(4):
            torch.manual_seed(s); a = dists.Categorical(probs=p).sample(); u = torch.rand(3, device=device); torch.manual_seed(s); e = torch.empty(n, V, device=device).exponential_(1); b = pick(p, e)
            if not torch.equal(a, b) or not torch.equal(u, torch.rand(3, device=device)): return False
        return True
    finally:
        torch.random.set_rng_state(keep[0])
        if keep[1] is not None: torch.cuda.set_rng_state_all(keep[1])


def swapped(plain, seen):
    def f(logits, *, rank_chunk_size=None, **kw):
        x = seen.get('x'); n = logits.shape[1]
        if kw['temperature'] <= 0 or len(logits) != opening.K or x is None or len(x) != len(logits) or x.shape[1] < n: return plain(logits, rank_chunk_size=rank_chunk_size, **kw)
        return draw(logits, x[:, -n:] == opening.MASK, IDLE, **kw)
    return f


@contextlib.contextmanager
def only_here(model, seen):
    """the new sampler inside this block, the old one everywhere else"""
    hook = model.register_forward_pre_hook(lambda *a: IDLE.clear())
    try:
        with patch.object(llada, 'sample_candidates_and_rank_stats', swapped(llada.sample_candidates_and_rank_stats, seen)), patch.object(ml, 'sample_candidates_and_rank_stats', swapped(ml.sample_candidates_and_rank_stats, seen)): yield
    finally: hook.remove(); IDLE.clear()


def install(model, seen, device):
    """seen['x'] is the canvas of the last read (b200_arms.setup)"""
    model.register_forward_pre_hook(lambda *a: IDLE.clear())  # lazy.py fills it again inside the read
    if not same(device): print('thrift.py: torch draws in another way here, the old sampler stays', flush=True); return False
    for m in (llada, ml): m.sample_candidates_and_rank_stats = swapped(m.sample_candidates_and_rank_stats, seen)
    return True
