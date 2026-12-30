"""Is the faster tree the same tree, and how much faster is it? Short questions on 64 cells and open prompts on 128. out/0f_MODEL.jsonl"""
import json, time
import torch
from src.data_utils import format_prompt
from experiments.reach_dev.pool.next.open import leaves as L
from experiments.reach_dev.pool.qampari.plan import ASK


@torch.inference_mode()
def main(kit, name):
    def clock(): torch.cuda.synchronize(); return time.time()
    work = [(q['id'], 64, dict(id=q['id'], split='dev', dataset='coverageqa', question=f"{q['question']} {ASK}")) for q in list(map(json.loads, open('questions_dev.jsonl')))[:9]] + [(q['id'], 128, dict(id=q['id'], split='dev', dataset='infinity_chat', query=q['query'])) for q in list(map(json.loads, open('open_dev.jsonl')))[:5]]
    with open(f'out/0f_{name}.jsonl', 'w') as f:
        for i, cells, item in work:
            prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']; out, s = [], []
            for model, wide in ((None, 16), (kit.model, 16), (kit.model, 32)):
                net = L.B.Net(kit.model); a = clock(); found = L.grow(net, prompt, cells, 112, wide, model=model); s.append(round(clock() - a, 3)); out.append({tuple(x['ids']): x['logp'] for x in found})
            net = L.B.Net(kit.model); a = clock(); net([prompt + [L.opening.MASK] * cells] * 16); one = round(clock() - a, 3)
            gap = lambda A, B: (len(set(A) ^ set(B)), max((abs(A[k] - B[k]) for k in set(A) & set(B)), default=0.))
            f.write(json.dumps(dict(id=i, cells=cells, tokens=len(prompt), leaves=len(out[0]), seconds=dict(before=s[0], few=s[1], few32=s[2], one_call=one), few=gap(out[0], out[1]), few32=gap(out[0], out[2]))) + '\n'); f.flush()
