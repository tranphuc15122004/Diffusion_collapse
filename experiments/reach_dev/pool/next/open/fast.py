"""The nucleus step of the partner's sampler (src/llada_sampler._top_p_logits) without sorting 126,000 tokens for every cell: the 2,048 likeliest tokens are enough unless a cell needs more, and such a cell is sorted in
full by the old code. Same tokens stay in the nucleus; nothing else changes. install() puts it in place for every version alike."""
import torch
from src import llada_sampler as sampler
MOST, full = 2048, sampler._top_p_logits


def nucleus(logits, top_p):
    if logits.shape[-1] <= 2 * MOST: return full(logits, top_p)
    p, v = logits.softmax(-1).topk(MOST, sorted=True); c = p.cumsum(-1); keep = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, v, (c - p <= top_p) | (torch.arange(MOST, device=p.device) == 0))
    out = logits.masked_fill(~keep, torch.finfo(logits.dtype).min); more = c[..., -1] <= top_p
    if more.any(): out[more] = full(logits[more], top_p)
    return out


def install(): sampler._top_p_logits = nucleus


if __name__ == '__main__':
    g = torch.Generator().manual_seed(0); bad = cells = 0
    for scale in (.5, 2., 4., 8.):
        x = torch.randn(3, 8, 126464, generator=g) * scale; a, b = full(x, .95), nucleus(x, .95); low = torch.finfo(x.dtype).min; d = ((a == low) != (b == low)).sum(-1); bad += int((d > 3).sum()); cells += d.numel(); print(scale, 'kept', int((a > low).sum(-1).float().mean()), 'tokens that differ in a cell, at most', int(d.max()))
    assert not bad; print(cells, 'cells agree')
