"""Development QAMPARI questions: every leaf of the tree with its chance, its text and the mark of the self-check, on 16 cells and on the decoder's 64. The laws are compared on the Mac, where the answers are."""
import json, os, time
from pathlib import Path
import torch
from src.data_utils import format_prompt
from experiments.reach_dev.pool.next.open import leaves as L
from experiments.reach_dev.pool.qampari.plan import ASK
MANY, CELLS = int(os.environ.get('MANY', 150)), tuple(map(int, os.environ.get('CELLS', '64').split(',')))


@torch.inference_mode()
def main(kit, name):
    path = Path(f'out/a1_{name}.jsonl'); done = {(r['id'], r['cells']) for r in map(json.loads, open(path))} if path.exists() else set()
    with open(path, 'a') as f:
        for q in list(map(json.loads, open('questions_dev.jsonl')))[:MANY]:
            text = f"{q['question']} {ASK}"; item = dict(id=q['id'], split='dev', dataset='coverageqa', question=text); prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']
            for cells in CELLS:
                if (q['id'], cells) in done: continue
                start = time.time(); found, cost = L.judged(kit, prompt, text, cells, 112, 64)
                f.write(json.dumps(dict(id=q['id'], cells=cells, leaves=[[x['text'], round(x['logp'], 4), x['odds'], int(x['ended']), len(x['ids']), x['used']] for x in found], cost=cost, seconds=round(time.time() - start, 2)), ensure_ascii=False) + '\n'); f.flush()
