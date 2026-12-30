"""The jobs of the unified TWIG (PREREG.md). They read the question and nothing else; the accepted answers are in gold.json, which no program with a model opens.

twig       the method, one rule for every request (open/leaves.py): the tree on the decoder's own canvas, one check of every finished answer, unfinished branches at the floor, eight independent draws from p x odds. A drawn
           finished answer is the draft; behind an unfinished branch the usual decoder writes on. One tree serves every seed of a question; only the draws and what is written on differ
only_p     the same leaves, drawn by p: without the check
only_odds  the same leaves, drawn by the odds: without the tree's chances
rows32, rows64   the method with fewer reads for the tree
tree_sure        the same method with a tree in the usual order of a diffusion model, the surest cell first (orders/core.py)
tree_step        the same method with one token for each read
tree_n90, _n99   the same method with another nucleus
no_tree          the same method, but the leaves are samples from the left, with as many reads; a leaf weighs as often as it was sampled
qwen, llama, sdar, mini   the same tree and check; behind an unfinished branch their own decoder writes on (others.py)
every other arm  final/arms.py, unchanged, with the sampler it was run with. What makes the decoder faster (open/fast.py, thrift.py, lazy.py) is switched on inside our arms only"""
import contextlib, hashlib, math, random, time
from unittest.mock import patch
import torch
from experiments.reach_dev.pool.lfcode import opening
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.next import branch as B
from experiments.reach_dev.pool.next.final import arms as before
from experiments.reach_dev.pool.next.orders import core as orders
from experiments.reach_dev.pool.next.unified import others
from experiments.reach_dev.pool.next.open import fast, leaves as L, thrift
LIMIT = dict(twig=112, only_p=112, only_odds=112, rows32=32, rows64=64, tree_sure=112, tree_step=112, tree_n90=112, tree_n99=112, no_tree=112)
for _set, _size in dict(covtest=(64, 32), inftest=(128, 64)).items(): run.SIZE.setdefault(_set, _size)  # the loaders of SDAR and LLaDA2.0-mini do not fill it in
PASSAGES = ('qp', 'pairs')  # the seed gives the order of the passages, so every seed has its own tree


def anyorder(net, cells, limit):
    """the tree in the order of the surest cell. An unfinished leaf may have open cells between its words"""
    rest = []
    with patch.object(B, 'CELLS', cells): done = orders.grow(net, net.prompt, 'sure', limit, rest=rest)
    cut = [dict(ids=[t for t in s if t >= 0], path=[opening.STOPS[-1] if t == orders.END else t for t in s[:s.index(orders.END) + 1 if orders.END in s else max(i for i, t in enumerate(s) if t >= 0) + 1]], logp=p, ended=False) for s, p in rest]
    return [f for f in done if f['ended']] + sorted(cut + [f for f in done if not f['ended']], key=lambda f: -f['logp'])


def samples(net, item, cells, limit):
    """the reads of the tree, but at a choice one token is drawn (temperature 1, the same nucleus) and the text goes on alone (final/arms.py, sample)"""
    g, n, live, used, count = random.Random(int(hashlib.sha256(f"{item['id']}|0|sample".encode()).hexdigest()[:14], 16)), len(net.prompt), [], 0, {}
    note = lambda text, ended: count.__setitem__((tuple(text), ended), count.get((tuple(text), ended), 0) + 1)
    while used < limit:
        live += [()] * (min(B.WIDE, limit - used) - len(live)); take, live = live[:limit - used], live[limit - used:]; used += len(take)
        z = net([net.prompt + list(p) + [opening.MASK] * (cells - len(p)) for p in take])[:, n:n + B.SHOWN].float().clone(); z[..., opening.MASK] = -torch.inf; w, v = z.softmax(-1).topk(B.TOP)
        for p, ws, vs in zip(take, w.tolist(), v.tolist()):
            text, fresh = list(p), True
            while True:
                i = len(text)
                if i == B.SHOWN: note(text, False); break
                mass, some = 0., []
                for x, t in zip(ws[i], vs[i]):
                    if mass >= B.NUCLEUS: break
                    mass += x; some.append((t, x))
                ends = [t for t, _ in some if t in opening.STOPS]; choices = len(some) - max(0, len(ends) - 1)
                if choices > 1 and not fresh: live.append(tuple(text)); break  # words were written since this row was read
                t = g.choices([t for t, _ in some], [x for _, x in some])[0]
                if t in opening.STOPS: note(text, True); break
                text.append(t); fresh = False
                if choices > 1 and len(text) < B.SHOWN: live.append(tuple(text)); break
    for p in live:
        if p: note(p, False)
    return [dict(ids=list(t), logp=math.log(c), ended=e) for (t, e), c in count.items() if t]


def grow(kit, net, item, cells, limit, arm):
    if kit.name in others.AR + others.BLOCKS: return L.grow(net, net.prompt, B.CELLS, limit)  # these read their own canvas (final/arms.py): the block of 32 cells, or the next token
    if arm == 'tree_sure': return anyorder(net, cells, limit)
    if arm == 'no_tree': return samples(net, item, cells, limit)
    if arm == 'tree_step': return L.grow(before.OneByOne(net), net.prompt, cells, limit)
    with patch.object(B, 'NUCLEUS', dict(tree_n90=.9, tree_n99=.99).get(arm, B.NUCLEUS)): return L.grow(net.net, net.prompt, cells, limit, model=kit.model)


def leaves(kit, item, cells, limit, arm='twig'):
    """L.one_rule for the chat models; the Base models get the question in plain text and may end an answer at a line break"""
    net = before.reader(kit, item)
    with patch.object(opening, 'STOPS', tuple(net.stops)): found = grow(kit, net, item, cells, limit, arm)
    tree = net.rows
    for f in found: f['text'] = kit.tok.decode(f['ids']).strip()
    found = [f for f in found if B.key(f['text']) not in ('', '-') or 'path' in f]; say = list(dict.fromkeys(f['text'].rstrip('.') for f in found if f['ended'])); marks = dict(zip(say, net.check(say))) if say else {}
    for f in found: f['odds'] = marks[f['text'].rstrip('.')] if f['ended'] else -B.CAP
    return found, dict(tree=tree, all=net.rows, calls=net.calls), net


def law(found, arm):
    if arm != 'only_odds': return found
    return [dict(f, logp=0.) for f in found]


def twig(kit, item, seeds, arm, data):
    found, cost, net = leaves(kit, item, run.SIZE[data][0], LIMIT[arm], arm); out = dict(drafts={}, reads={}, cost=cost)
    if not found: found = [dict(ids=[], path=[-1], text='', logp=0., odds=-B.CAP, ended=False)]  # the tree ended in empty answers only: nothing is fixed, the usual decoder writes the whole draft
    use = arm != 'only_p'; t = L.table(law(found, arm), use); w = t.w.tolist(); out.update(ended=round(sum(x for x, f in zip(w, found) if f['ended']), 5), leaves=len(found), finished=[[f['text'], round(f['logp'], 4), f['odds']] for f in found if f['ended']])
    for s in seeds:
        torch.manual_seed(s); row = others.drafts(kit, net, item, s, data, law(found, arm), use) if kit.name in others.AR + others.BLOCKS else L.drafts(kit, item, s, data, law(found, arm), use, skip=True); out['drafts'][str(s)], out['reads'][str(s)] = row['texts'], row['reads']
    return out


def sync(kit):
    if kit.model.device.type == 'cuda': torch.cuda.synchronize()


def quick(kit):
    """the same .95 nucleus without sorting 126,000 words for every cell, and no sampling where nothing can be written"""
    out = contextlib.ExitStack(); out.enter_context(patch.object(fast.sampler, '_top_p_logits', fast.nucleus))
    if getattr(kit, 'thrifty', False): out.enter_context(thrift.only_here(kit.model, kit.seen))
    return out


@torch.inference_mode()
def generate(kit, q, seed, arm, seeds):
    if arm not in LIMIT: return before.generate(kit, q, seed, arm)
    item = before.request(kit, q, seed); data = 'inftest' if 'query' in q else 'covtest'; sync(kit); start = time.monotonic()
    with quick(kit): row = twig(kit, item, seeds, arm, data)
    sync(kit); return dict(row, seconds=round(time.monotonic() - start, 3))


def setup(name, path):
    kit = before.setup(name, path); kit.thrifty = name in ('llada', 'dream', 'llada_base', 'dream_base') and thrift.same(kit.model.device)
    if name in ('llada', 'dream') and not kit.thrifty: print('torch draws in another way on this card: TWIG keeps the old sampler', flush=True)
    if name == 'mini':  # its turns may end with this token as well; the run before took it for a word
        more = kit.tok.convert_tokens_to_ids('<|role_end|>'); assert isinstance(more, int) and more != kit.tok.unk_token_id, more; opening.STOPS = tuple(dict.fromkeys((*opening.STOPS, more)))
    return kit
