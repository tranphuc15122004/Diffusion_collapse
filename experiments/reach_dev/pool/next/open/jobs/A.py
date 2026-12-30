"""Real model: the first prompts of a0 again, without the reads that cannot change a word. Compares the texts with the stored ones. out/A_MODEL.jsonl"""
import json, time
import torch
from experiments.reach_dev.pool.lfcode import b200_arms as core
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.next.open import fast, leaves as L
from experiments.reach_dev.pool.next.open.lazy import lazy
from src.data_utils import format_prompt
fast.install()


@torch.inference_mode()
def main(kit, name):
    Q = {q['id']: q['query'] for q in map(json.loads, open('open_dev.jsonl'))}; S = list(map(json.loads, open(f'out/a0_{name}.jsonl'))); R = [r for a, k in (('san', 2), ('openfirst', 2), ('egi', 1)) for r in [r for r in S if r['arm'] == a][:k]]
    with open(f'out/A_{name}.jsonl', 'w') as f:
        for r in R:
            item = dict(id=r['id'], split='dev', dataset='infinity_chat', query=Q[r['id']]); start = time.time(); tree = 0.
            if r['arm'] == 'san':
                prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']; found, _ = L.one_rule(kit, prompt, item['query'], run.SIZE['infchat'][0]); tree = time.time() - start
                row = L.drafts(kit, item, r['seed'], 'infchat', found, skip=True); cost = row['reads']
            else:
                with lazy(kit.model, run.SIZE['infchat']) as cost: row = core.generate(kit, item, r['seed'], r['arm'], 'infchat')
            f.write(json.dumps(dict(id=r['id'], arm=r['arm'], same=sum(a == b for a, b in zip(row['texts'], r['texts'])), cost=dict(cost), before=r['seconds'], tree=round(tree, 1), seconds=round(time.time() - start, 1), pairs=[[a, b] for a, b in zip(row['texts'], r['texts']) if a != b]), ensure_ascii=False) + '\n'); f.flush()
