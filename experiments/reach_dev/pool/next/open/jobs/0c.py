"""PREREG_LEAVES.md, addition 6: four other ways to check the finished answers of the stored trees. Reads questions and answers of the tree, no labels. out/0c_MODEL.jsonl"""
import json, time
from pathlib import Path
import torch
from experiments.reach_dev.pool.next import branch as B
from experiments.reach_dev.pool.qampari.plan import ASK
BLANK = 'Name something.'


@torch.inference_mode()
def main(kit, name):
    B.Net.each.__defaults__ = (9600,); path = Path(f'out/0c_{name}.jsonl'); done = {json.loads(l)['id'] for l in open(path)} if path.exists() else set()
    with open(path, 'a') as f:
        for q in map(json.loads, open('checks_dev.jsonl')):
            if q['model'] != name or q['id'] in done: continue
            start = time.time(); net = B.Net(kit.model); ask = B.Ask(net, kit.tok, f"{q['question']} {ASK}"); say = q['say']; one = ask.checks(['conditions~', 'dialog~'], say); rows = net.rows; side = ask.side(say, 2)
            blank = B.Ask(net, kit.tok, BLANK).checks(['conditions~'], say)['conditions~']
            f.write(json.dumps(dict(id=q['id'], conditions=one['conditions~'], dialog=one['dialog~'], list=side, blank=blank, seconds=round(time.time() - start, 2))) + '\n'); f.flush()
