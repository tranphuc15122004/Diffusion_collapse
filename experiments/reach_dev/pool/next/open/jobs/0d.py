"""Seconds of each part of the unified rule on short development questions: the tree, the check one answer at a time, the check of the whole list. out/0d_MODEL.jsonl"""
import json, time
import torch
from src.data_utils import format_prompt
from experiments.reach_dev.pool.next.open import fast, leaves as L
from experiments.reach_dev.pool.qampari.plan import ASK
fast.install()


@torch.inference_mode()
def main(kit, name):
    def clock(): torch.cuda.synchronize(); return time.time()
    with open(f'out/0d_{name}.jsonl', 'w') as f:
        for q in list(map(json.loads, open('questions_dev.jsonl')))[:22]:
            text = f"{q['question']} {ASK}"; item = dict(id=q['id'], split='dev', dataset='coverageqa', question=text); prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']; net = L.B.Net(kit.model)
            a = clock(); found = L.grow(net, prompt, 64, 112); b = clock(); rows = net.rows; say = list(dict.fromkeys(kit.tok.decode(x['ids']).strip().rstrip('.') for x in found if x['ended']))
            say = [s for s in say if L.B.key(s) not in ('', '-')]; ask = L.B.Ask(net, kit.tok, text)
            if say: ask.checks(['conditions~'], say)
            c = clock()
            if say: ask.side(say, 2)
            d = clock(); f.write(json.dumps(dict(id=q['id'], answers=len(say), tree=round(b - a, 3), single=round(c - b, 3), list=round(d - c, 3), tree_rows=rows)) + '\n'); f.flush()
