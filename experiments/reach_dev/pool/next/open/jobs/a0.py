"""Open-ended development prompts: eight real drafts of 128 tokens from every version. out/a0_MODEL.jsonl"""
import json, math, os, time
from pathlib import Path
import torch
from src.data_utils import format_prompt
from experiments.reach_dev.pool.lfcode import b200_arms as core
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.next.open import fast, leaves as L
from experiments.reach_dev.pool.next.open.lazy import lazy
fast.install()
ARMS, SEEDS, FILE, OUT = ('laN', 'openfirst', 'egi', 'laN_p'), (1,), 'open_dev.jsonl', 'a0'


@torch.inference_mode()
def one(kit, item, seed, arm, trees):
    if arm in ('openfirst', 'egi', 'det_post'):
        with lazy(kit.model, run.SIZE['infchat']) as cost: return dict(core.generate(kit, item, seed, arm, 'infchat'), reads=cost)
    n, cells = run.SIZE['infchat'][0], 16 if arm in ('cu', 'la16') else run.SIZE['infchat'][0]
    if arm not in ('tatca', 'san') and (item['id'], cells) not in trees:
        prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']; start = time.time()
        trees[item['id'], cells] = (*L.judged(kit, prompt, item['query'], cells, 112), round(time.time() - start, 2))
    if arm == 'san' and (item['id'], 'san') not in trees:  # the unified rule
        prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']; start = time.time()
        trees[item['id'], 'san'] = (*L.one_rule(kit, prompt, item['query'], cells), round(time.time() - start, 2))
    if arm == 'tatca':  # every branch, nothing to fill and nothing to check
        prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']; net = L.B.Net(kit.model); start = time.time(); found = [dict(f, odds=0., text='') for f in L.grow(net, prompt, cells, 112)]; trees[item['id'], 'all'] = (found, dict(tree=net.rows, all=net.rows, calls=net.calls, lost=0.), round(time.time() - start, 2))
    found, cost, seconds = trees[item['id'], dict(tatca='all', san='san').get(arm, cells)]
    if arm == 'cu': found = [f for f in found if f['ended']]
    if not found: return core.generate(kit, item, seed, 'openfirst', 'infchat')  # the locked rule: no ended answer, SCOUT writes
    t = L.table(found, arm not in ('laN_p', 'tatca')); row = L.drafts(kit, item, seed, 'infchat', found, arm not in ('laN_p', 'tatca'), skip=True); w = t.w.tolist()
    return dict(row, tree=dict(cost=cost, seconds=seconds, ended=sum(x for x, f in zip(w, found) if f['ended']), leaves=len(found), effective=math.exp(-sum(x * math.log(x) for x in w if x > 0)), top=sorted(([round(x, 4), round(f['logp'], 3), f['odds'], int(f['ended']), kit.tok.decode(f['ids'])] for x, f in zip(w, found)), key=lambda r: -r[0])[:12]))


def main(kit, name, arms=None, seeds=SEEDS, file=FILE, out=OUT):
    arms = arms or ('san', 'openfirst', 'egi')
    path = Path(f'out/{out}_{name}.jsonl'); done = {(r['id'], r['seed'], r['arm']) for r in map(json.loads, open(path))} if path.exists() else set(); trees = {}
    with open(path, 'a') as f:
        for seed in seeds:
            for q in list(map(json.loads, open(file)))[:int(os.environ.get('MANY', 999))]:
                item = dict(id=q['id'], split='dev', dataset='infinity_chat', query=q['query'])
                for arm in arms:
                    if (q['id'], seed, arm) in done: continue
                    start = time.time(); row = one(kit, item, seed, arm, trees)
                    f.write(json.dumps(dict(id=q['id'], seed=seed, arm=arm, texts=row['texts'], tree=row.get('tree'), kind=row.get('kind'), reads=row.get('reads'), seconds=round(time.time() - start, 2)), ensure_ascii=False) + '\n'); f.flush()
