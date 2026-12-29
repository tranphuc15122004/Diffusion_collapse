"""One question: what the backward order says about the answers of the stored tree of gop3. Prompts only, no reference answer is on the machine that runs this. The tree is not grown again."""
import time
import torch
from src.data_utils import format_prompt
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.next import branch as B, method as M
from experiments.reach_dev.pool.next.backward import core
from experiments.reach_dev.pool.qampari.plan import ASK


@torch.inference_mode()
def one(kit, r, left, again=False):
    """left: the finished answers of the stored tree as tokens, the likeliest first. again: the tree is grown once more, to see that this machine gives the same"""
    item = dict(id=r['id'], split='dev', dataset='coverageqa', question=f"{r['question']} {ASK}"); clean = lambda t: t.strip().rstrip('.') or '-'; clock = [time.time()]
    def lap(): clock.append(time.time()); return round(clock[-1] - clock[-2], 3)
    prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']; net = B.Net(kit.model)
    if again:
        root, known = M.begin(kit, item['question'], prompt, run.SIZE['dev50'][0])[1:3]; found = B.grow(net, prompt, root, 112, known, kit.tok, (16, 32))[0]; return dict(tree=[[f['ids'], round(f['logp'], 4)] for f in found if f['ended']], seconds=[lap()])
    answers = [(list(a), clean(kit.tok.decode(a))) for a in left]; cells = core.places(kit.tok, prompt, r['question']); lap()
    marks = B.Ask(net, kit.tok, item['question']).checks(('conditions~',), [t for _, t in answers])['conditions~']; seconds, count = [lap()], [net.rows]
    back = core.read(net, prompt, cells, answers); seconds.append(lap()); count.append(net.rows); seen, blind = core.usual(net, prompt, cells, answers); seconds.append(lap()); count.append(net.rows); more = core.again(net, prompt, answers); seconds.append(lap()); count.append(net.rows)
    return dict(say=[t for _, t in answers], marks=marks, **back, masked=kit.tok.decode([prompt[k] for k, _ in cells]), seen=seen, blind=blind, again=more, seconds=seconds, rows=count, calls=net.calls)
