"""One question: three trees of complete answers of equal size that differ in the law of the first token (usual, first of eight lines, mean of eight lines), then the self-check of every answer, read behind the answer as
usual (two wordings) and written before it (the second wording). Prompts only, no reference answer is on the machine that runs this."""
import time
import torch
from src.data_utils import format_prompt
from experiments.reach_dev.pool.next import branch as B
from experiments.reach_dev.pool.next.lines import core
from experiments.reach_dev.pool.next.orders import core as tree
from experiments.reach_dev.pool.qampari.plan import ASK
LIMIT = 112  # rows of every tree; those that read the lines are counted


@torch.inference_mode()
def one(kit, r):
    item = dict(id=r['id'], split='dev', dataset='coverageqa', question=f"{r['question']} {ASK}"); clock = [time.time()]
    def lap(): clock.append(time.time()); return round(clock[-1] - clock[-2], 3)
    prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']; net = B.Net(kit.model); ask = B.Ask(net, kit.tok, item['question']); bare = B.Ask(net, kit.tok, r['question']); bare.q = r['question'].strip()
    many, first = core.lines(net, bare); used = net.rows; seconds, trees, say, ids = [lap()], {}, {}, []
    for name, law in (('usual', None), ('first', first), ('lines', many)):
        found = tree.grow(net if law is None else core.Root(net, len(prompt), law), prompt, 'left', LIMIT - (used if law is not None else 0)); seconds.append(lap()); trees[name] = []
        for f in found:
            text = kit.tok.decode(f['ids']).strip().rstrip('.') or '-'
            if f['ended'] and B.key(text) not in ('', '-'):
                if text not in say: say[text] = len(say); ids.append(f['ids'])
                trees[name].append([say[text], round(f['logp'], 4), f['used'], len(f['ids'])])
    texts = list(say); marks = ask.checks(('conditions~', 'dialog~'), texts) if texts else {}; seconds.append(lap()); both = core.verdict(net, ask, ids) if ids else []; seconds.append(lap())
    top = many.exp().topk(24); usual = net([prompt + [B.opening.MASK] * B.CELLS])[0, len(prompt)].float(); usual[B.opening.MASK] = -torch.inf; usual = usual.softmax(-1)
    return dict(trees=trees, say=texts, marks=marks, verdict=both, opening=[[kit.tok.decode([t]), round(p, 5), round(float(first[t].exp()), 5), round(float(usual[t]), 5)] for t, p in zip(top.indices.tolist(), top.values.tolist())], seconds=seconds, rows=net.rows, calls=net.calls)
