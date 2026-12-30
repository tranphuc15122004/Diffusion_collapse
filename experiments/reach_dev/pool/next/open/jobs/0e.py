"""PREREG_LEAVES.md, addition 7: the unified rule with the tree on a shorter canvas. Open prompts on 16, 32 and 128 cells, short questions on 32. No drafts here, only leaves. out/0e_MODEL.jsonl"""
import json, math, time
from pathlib import Path
import torch
from src.data_utils import format_prompt
from experiments.reach_dev.pool.next.open import leaves as L
from experiments.reach_dev.pool.qampari.plan import ASK


@torch.inference_mode()
def main(kit, name):
    path = Path(f'out/0e_{name}.jsonl'); done = {(r['id'], r['cells']) for r in map(json.loads, open(path))} if path.exists() else set()
    work = [(q['id'], c, q['query'], dict(id=q['id'], split='dev', dataset='infinity_chat', query=q['query'])) for q in map(json.loads, open('open_dev.jsonl')) for c in (32, 16, 128)]
    short = [(q['id'], f"{q['question']} {ASK}") for q in map(json.loads, open('questions_dev.jsonl'))][:150]; work += [(i, 32, t, dict(id=i, split='dev', dataset='coverageqa', question=t)) for i, t in short]
    with open(path, 'a') as f:
        for i, cells, text, item in work:
            if (i, cells) in done: continue
            prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']; torch.cuda.synchronize(); start = time.time(); found, cost = L.one_rule(kit, prompt, text, cells); torch.cuda.synchronize(); s = round(time.time() - start, 2)
            ended, cut = [x for x in found if x['ended']], [x for x in found if not x['ended']]
            f.write(json.dumps(dict(id=i, long='query' in item, cells=cells, tokens=len(prompt), leaves=[[x['text'], round(x['logp'], 4), x['odds'], 1, len(x['ids']), x['used']] for x in ended], open=[round(sum(math.exp(x['logp']) for x in cut), 5), len(cut)], top=[[x['text'], round(x['logp'], 3)] for x in cut[:12]], cost=cost, seconds=s), ensure_ascii=False) + '\n'); f.flush()
