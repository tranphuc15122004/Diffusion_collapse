"""First trial on real weights: six questions of half A, the locked SCOUT and the light version, and the tree on the thirty open-ended development prompts. Only to see that every step works."""
import json, time
from pathlib import Path
import torch
from src.data_utils import format_prompt
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.next import branch as B, method as M, write as W
from experiments.reach_dev.pool.qampari.plan import ASK
RULE = M.LIGHT

@torch.inference_mode()
def main(kit, name):
    rows = [r for r in map(json.loads, open('questions_dev.jsonl')) if r['half'] == 'A'][:6]
    with open(f'out/b0_{name}.jsonl', 'w') as f:
        for r in rows:
            item = dict(id=r['id'], split='dev', dataset='coverageqa', question=f"{r['question']} {ASK}")
            for arm in ('scout', 'branch'):
                t = time.time(); row = W.draft(kit, item, 1, 'dev50', None) if arm == 'scout' else M.drafts(kit, item, 1, 'dev50', RULE)
                f.write(json.dumps(dict(id=r['id'], question=r['question'], arm=arm, texts=row['texts'], kind=row['kind'], look_rows=row['look_rows'], seconds=round(time.time() - t, 2), pick=row.get('pick'), table=row.get('table'), options=row.get('options')), ensure_ascii=False) + '\n'); f.flush()
        for r in map(json.loads, open('open_dev.jsonl')):
            item = dict(id=r['id'], split='dev', dataset='infinity_chat', query=r['query']); prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']
            net, n = B.Net(kit.model), run.SIZE['infchat'][0]; tree = B.grow(net, prompt, B.look(net, prompt, n), 128); f.write(json.dumps(dict(id=r['id'], arm='open', short=M.begin(kit, r['query'], prompt, n)[0], finished=[[kit.tok.decode(x['ids']), x['used']] for x in tree if x['ended']], long=sum(not x['ended'] for x in tree)), ensure_ascii=False) + '\n'); f.flush()
