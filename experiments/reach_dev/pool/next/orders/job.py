"""One question: three trees of complete answers from the same model with the same number of rows; only the rule that names the next cell differs. Then one check of every answer that any tree has found.
Prompts only, no reference answer is on the machine that runs this."""
import time
import torch
from src.data_utils import format_prompt
from experiments.reach_dev.pool.next import branch as B
from experiments.reach_dev.pool.next.orders import core
from experiments.reach_dev.pool.qampari.plan import ASK
LIMIT = 112  # rows of every tree, as in the version that passed


@torch.inference_mode()
def one(kit, r):
    item = dict(id=r['id'], split='dev', dataset='coverageqa', question=f"{r['question']} {ASK}"); clock = [time.time()]
    def lap(): clock.append(time.time()); return round(clock[-1] - clock[-2], 3)
    prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']; net, trees, say, seconds, rows = B.Net(kit.model), {}, {}, [], []
    for rule in core.RULES:
        before = net.rows; found = core.grow(net, prompt, rule, LIMIT); rows.append(net.rows - before); seconds.append(lap()); trees[rule] = []
        for f in found:
            text = kit.tok.decode(f['ids']).strip().rstrip('.') or '-'
            if f['ended'] and B.key(text) not in ('', '-'): trees[rule].append([say.setdefault(text, len(say)), round(f['logp'], 4), f['used'], len(f['ids'])])
    texts = list(say); marks = B.Ask(net, kit.tok, item['question']).checks(('conditions~',), texts)['conditions~'] if texts else []; seconds.append(lap())
    return dict(trees=trees, say=texts, marks=marks, seconds=seconds, rows=rows, calls=net.calls)
