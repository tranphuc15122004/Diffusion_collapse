"""Control for A.py: nothing is left out, but the eight rows are read four at a time. If the texts change as much as in A.py, the change comes from rounding and not from the reads that were left out. out/B_MODEL.jsonl"""
import json
from types import SimpleNamespace
from unittest.mock import patch
import torch
from experiments.reach_dev.pool.lfcode import opening
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.next.open import fast, leaves as L
from src.data_utils import format_prompt
fast.install()


@torch.inference_mode()
def main(kit, name):
    Q = {q['id']: q['query'] for q in map(json.loads, open('open_dev.jsonl'))}; R = [r for r in map(json.loads, open(f'out/a0_{name}.jsonl')) if r['arm'] == 'san'][:3]
    with open(f'out/B_{name}.jsonl', 'w') as f:
        for r in R:
            item = dict(id=r['id'], split='dev', dataset='infinity_chat', query=Q[r['id']]); prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']
            found, _ = L.one_rule(kit, prompt, item['query'], run.SIZE['infchat'][0]); plain = kit.model.forward
            def halves(input_ids=None, attention_mask=None, **kw):
                x = input_ids; cut = lambda v, a, b: v[a:b] if torch.is_tensor(v) and v.dim() and len(v) == len(x) else v
                if len(x) != opening.K: return plain(x, attention_mask=attention_mask, **kw)
                return SimpleNamespace(logits=torch.cat([plain(x[a:a + 4], attention_mask=cut(attention_mask, a, a + 4), **{k: cut(v, a, a + 4) for k, v in kw.items()}).logits for a in (0, 4)]))
            with patch.object(kit.model, 'forward', halves): row = L.drafts(kit, item, r['seed'], 'infchat', found)
            f.write(json.dumps(dict(id=r['id'], arm='halves', same=sum(a == b for a, b in zip(row['texts'], r['texts'])))) + '\n'); f.flush()
