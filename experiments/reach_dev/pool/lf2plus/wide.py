"""Fill, judge, spread: how the eight first tokens are chosen at step 0 of LFstart2.
    1. candidates   the TOP most likely first tokens under the model's own law at the all-mask canvas
    2. fill         each candidate's answer is completed left to right by argmax on a short canvas (probe2.fill)
    3. judge        c = P(yes | question, whole answer), the model's own Yes/No
    4. spread       distinct answers from the best score down, as many as possible while their mean c stays at or above the floor;
                    floor = mean c under the law the model would have sampled from; draws left over repeat from the best
Then every draw goes on as LFstart2 with its first token fixed. No answer key, no training, no constant fitted per question.
"""
import re
import torch
from experiments.reach_dev.pool.lf2plus.probe import cut, judge_all
from experiments.reach_dev.pool.lf2plus.probe2 import fill
MASK = 126336
key = lambda s: re.sub(r'[^\w ]', '', s.lower()).strip()


def spread(keys, c, q, p, mix=0., n=8):
    """indices of the n first tokens; keys = normalised answers (sorted by p), c = P(yes), q = sampling law, p = raw law"""
    c = [0. if x is None else x for x in c]
    floor = sum(a * b for a, b in zip(q, c)) / max(sum(q), 1e-9)
    first = {}
    for i, k in enumerate(keys):
        if k:
            first.setdefault(k, i)
    if not first:
        return [0] * n, floor
    s = [max(a, 1e-4) * b ** mix for a, b in zip(c, p)]
    rep = sorted(first.values(), key=lambda i: -s[i])[:n]
    m = len(rep)
    pick = lambda m: [rep[j % m] for j in range(n)]
    while m > 1 and sum(c[i] for i in pick(m)) / n < floor:
        m -= 1
    return pick(m), floor


def make_wide(original, seen, generator, model, tok, verdict, top=16, passes=2, length=16, mix=0., log=None):
    def f(logits, **kw):
        out = original(logits, **kw)
        L = logits.shape[1]
        if not (seen['x'][:, -L:] == MASK).all():
            return out
        keep = seen['x']
        law = logits[0, 0].float().softmax(-1)
        law[MASK] = 0
        p, ids = law.topk(top)
        q = out['sample_probs'][0, 0][ids].tolist()
        snaps, used = fill(model, keep[0, :-L], ids, length, passes)
        answers = [cut(i) for i in snaps[-2 if len(snaps) > passes else -1]]
        texts = [tok.decode(a) for a in answers]
        c = judge_all(verdict, answers)
        pick, floor = spread([key(t) for t in texts], c, q, p.tolist(), mix)
        seen['x'] = keep
        perm = torch.randperm(len(pick), generator=generator, device=generator.device).tolist()
        x0 = out['x0'].clone()
        x0[:, 0] = ids[torch.tensor([pick[j] for j in perm], device=ids.device)]
        out['x0'] = x0
        for name in ('raw', 'sample', 'rank'):
            out[f'chosen_{name}_probs'] = out[f'{name}_probs'].gather(-1, x0[..., None])[..., 0]
        if log is not None:
            log.update(heads=ids.tolist(), p=[round(v, 5) for v in p.tolist()], q=[round(v, 5) for v in q], fills=texts, yes=c, pick=pick, floor=round(floor, 4), fill_passes=used)
        return out
    return f


if __name__ == '__main__':  # self-check of the division rule
    q = [.7, .3, 0, 0]
    assert spread(['a', 'b', 'c', 'd'], [.9, .9, .9, .9], q, [.6, .2, .1, .1])[0] == [0, 1, 2, 3, 0, 1, 2, 3]  # all good: spread
    assert set(spread(['a', 'b', 'c', 'd'], [.9, .1, .1, .1], [1, 0, 0, 0], [.6, .2, .1, .1])[0]) == {0}  # only one good: stay
    assert set(spread(['a', 'a', 'c', ''], [.9, .9, .9, .9], q, [.6, .2, .1, .1])[0]) == {0, 2}  # same answer counted once, empty never used
    assert spread(['', ''], [None, None], [.5, .5], [.5, .5])[0] == [0] * 8
    r = torch.Generator().manual_seed(0)
    for _ in range(500):  # the mean judgement never falls below that of the model's own law when the best answer reaches it
        c, q = torch.rand(16, generator=r).tolist(), torch.rand(16, generator=r).softmax(0).tolist()
        i, fl = spread([str(j) for j in range(16)], c, q, q)
        assert sum(c[j] for j in i) / 8 >= fl - 1e-9
    print('spread ok')
