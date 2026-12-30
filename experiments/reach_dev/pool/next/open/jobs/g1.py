"""Can the model itself tell a short request from a long one? The same canvas of 128 cells for both kinds, so that its size gives nothing away. For the 16 likeliest leaves of a tree of 32 rows: the chance, whether it has
ended, and how many tokens the text has once the rest is filled in by two reads. out/g1_MODEL.jsonl"""
import json, math, os, time
from pathlib import Path
import torch
from src.data_utils import format_prompt
from experiments.reach_dev.pool.next.open import leaves as L
from experiments.reach_dev.pool.qampari.plan import ASK


@torch.inference_mode()
def main(kit, name):
    many = int(os.environ.get('MANY', 150)); short = [json.loads(l) for l in open('questions_dev.jsonl')][-many:]
    items = [dict(id=q['id'], split='dev', dataset='infinity_chat', query=q['query']) for q in map(json.loads, open('open_dev.jsonl'))] + [dict(id=q['id'], split='dev', dataset='coverageqa', question=f"{q['question']} {ASK}") for q in short]
    with open(f'out/g1_{name}.jsonl', 'w') as f:
        for item in items:
            start = time.time(); prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']; net = L.B.Net(kit.model)
            found = sorted(L.grow(net, prompt, 128, 32), key=lambda x: -x['logp'])[:16]; cut = [x for x in found if not x['ended']]
            for x, ids in zip(cut, L.fill(net, prompt, [x['ids'] for x in cut], 128)): x['size'] = len(ids)
            f.write(json.dumps(dict(id=item['id'], long='query' in item, leaves=[[round(x['logp'], 4), int(x['ended']), x.get('size', len(x['ids']))] for x in found], rows=net.rows, seconds=round(time.time() - start, 2))) + '\n'); f.flush()
