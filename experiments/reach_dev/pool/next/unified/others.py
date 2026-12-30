"""What stands behind an unfinished leaf in the models that are not LLaDA-8B or Dream: their own usual decoder writes on. The leaf is known before decoding starts, so its cells are written first.
    qwen, llama    plain sampling from the left, temperature .6 and top-p .95: the settings of the autoregressive baseline (b200_arms.left_to_right)
    sdar, mini     64 cells in blocks of 32, two cells a step, in the order of SCOUT's first block: the partner's programs (block_scout/sdar.py, supplement_3090/supplement_arms.py) with the leaf in place of their first token"""
import torch
from src.data_utils import strip_generation_text
from experiments.reach_dev.pool.lfcode import b200_arms as core, opening
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.next.open import leaves as L
AR, BLOCKS, SIDE, LEAD = ('qwen', 'llama'), ('sdar', 'mini'), 32, 16


def upto(row): return row[:next((i for i, t in enumerate(row) if t in opening.STOPS), len(row))]
def said(kit, item, rows): return [strip_generation_text(kit.tok.decode(upto(r), skip_special_tokens=True), item['dataset']) for r in rows]


def sampled(kit, net, item, seed, paths, n):
    torch.manual_seed(core.noise(item, seed)); out, read = [], 0
    for p in paths:
        if p and p[-1] in opening.STOPS: out.append(p); continue
        x = torch.tensor([net.prompt + p], device=kit.model.device); y = kit.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n - len(p), do_sample=True, temperature=.6, top_p=.95, top_k=0, repetition_penalty=1., pad_token_id=kit.tok.pad_token_id)[0, x.shape[1]:].tolist()
        out.append(p + y); read += len(y)
    return out, read


def blocks(kit, net, item, seed, paths, n):
    """paths: the tokens of the leaf that each draft drew, with its end if it has one"""
    from experiments.reach_dev.pool.supplement_3090 import supplement_arms as partner
    sdar, dev = kit.name == 'sdar', kit.model.device; rng = torch.Generator(device=dev).manual_seed(partner._det_seed(item, seed)); read = 0
    prompt = net.b.prompt if sdar else [kit.tok.pad_token_id] * ((-len(net.prompt)) % SIDE) + net.prompt; rows = [[opening.MASK] * n for _ in paths]
    over = lambda r: opening.MASK not in upto(r) and len(upto(r)) < len(r)
    for at in range(0, n, SIDE):
        for _ in range(SIDE // 2):
            if all(map(over, rows)): return rows, read
            x = [prompt + r[:at + SIDE] for r in rows]; read += len(x); z = (net.b.forward(torch.tensor(x, device=dev), net.b.pad, SIDE) if sdar else partner._llada2_forward(kit.model, x)[:, -SIDE:].float()).clone(); z[..., opening.MASK] = -torch.inf
            word, p = partner._sample_top_p(z.flatten(0, 1), .6, .95, rng); sure = (p.gather(1, word[:, None])[:, 0] if sdar else p.amax(-1)).view(len(rows), SIDE).tolist(); word = word.view(len(rows), SIDE).tolist()
            for r, path, w, s in zip(rows, paths, word, sure):
                free = [i for i in range(SIDE) if r[at + i] == opening.MASK]; leaf = [i for i in free if at + i < len(path)]
                if not at and not leaf and free[0] < LEAD and not any(t in opening.STOPS for t in r[:free[0]]): take = [free[0], *sorted((i for i in free if i >= LEAD), key=lambda i: -s[i])][:2]
                else: take = [*leaf, *sorted((i for i in free if i not in leaf and (at or i >= LEAD or any(t in opening.STOPS for t in path + r))), key=lambda i: -s[i])][:2]
                for i in take: r[at + i] = path[at + i] if at + i < len(path) else w[i]
    if any(opening.MASK in r for r in rows): raise RuntimeError('an open cell is left')
    return rows, read


def drafts(kit, net, item, seed, data, found, use_odds):
    t = L.table(found, use_odds); pick = L.drawn(kit, item, seed, t); paths, n = [[x for x in t.paths[j] if x >= 0] for j in pick], run.SIZE[data][0]
    rows, read = (paths, 0) if all(found[j]['ended'] for j in pick) else (sampled if kit.name in AR else blocks)(kit, net, item, seed, paths, n)
    if any(r[:len(p)] != p for r, p in zip(rows, paths)): raise RuntimeError('the decoder did not write the leaves that were drawn')
    return dict(texts=said(kit, item, rows), pick=pick, reads=dict(rows=len(pick) * run.SIZE[data][1], read=read))
