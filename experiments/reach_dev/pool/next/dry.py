"""Dry run on this computer with a made-up model that knows five answers and their probabilities: the search, the table and the locked decoder with the new writer, without any real weights.
usage, from the project root: PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore experiments/reach_dev/pool/next/dry.py"""
import collections, math, types
import torch
from src import llada_sampler as llada, model_loader as ml
from src.data_utils import load_protocol, format_prompt
from src.rcd_sampler import build_role_lookup_table
from experiments.reach_dev.pool.lfcode import b200_arms, opening, run_first, run_open
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.next import branch as B, write as W
EOT, MASK = 126348, 126336
ANS = {'gdoc': .40, 'gmeet': .25, 'gsheet': .15, 'zoom': .12, 'zip': .08}

class Tok:  # one token for each character
    chat_template, name_or_path, all_special_ids, padding_side = 'x', 'made-up', [126081, EOT], 'left'
    eos_token_id = pad_token_id = 126081
    def one(self, s): return [ord(c) % 200 for c in s]
    def __call__(self, s, add_special_tokens=False, return_tensors=None, padding=False, **k):
        if isinstance(s, str): return {'input_ids': self.one(s), 'attention_mask': [1] * len(s)}
        ids = [self.one(x) for x in s]; return {'input_ids': torch.tensor(ids), 'attention_mask': torch.ones(len(ids), len(ids[0]), dtype=torch.long)}
    def decode(self, ids, skip_special_tokens=False, **k): return ''.join(chr(i) for i in ([ids] if isinstance(ids, int) else [int(i) for i in ids]) if i < 200)
    def batch_decode(self, x, **k): return [self.decode(r) for r in x]
    def convert_ids_to_tokens(self, ids): return [chr(i) if i < 200 else '' for i in ids]
    def __len__(self): return 126464
    def apply_chat_template(self, turns, **k): return ''.join(f"[{t['role'][0]}]{t['content']}" for t in turns) + '[a]'

class Model(torch.nn.Module):
    def __init__(self): super().__init__(); self.w = torch.nn.Parameter(torch.zeros(1)); self.config = types.SimpleNamespace(vocab_size=126464)
    device = torch.device('cpu')
    def forward(self, input_ids, attention_mask=None, **k):
        z = torch.full((*input_ids.shape, 126464), -30.)
        for r, row in enumerate(input_ids.tolist()):
            s = max(i for i in range(len(row) - 2) if row[i:i + 3] == [ord('['), ord('a'), ord(']')]) + 3; known = row[s:]
            fit = {a: p for a, p in ANS.items() if all(t == MASK or (t == ord(a[i]) if i < len(a) else t in (EOT, 126081)) for i, t in enumerate(known))} or ANS
            for i, t in enumerate(known):
                law = collections.Counter()
                for a, p in fit.items(): law[ord(a[i]) if i < len(a) else EOT] += p
                total = sum(law.values())
                for v, p in law.items(): z[r, s + i, v] = math.log(p / total)
        return types.SimpleNamespace(logits=z)

run_open.setup(); run.SIZE.update(dev50=(24, 24), covtest=(24, 24))
for m in (llada, ml): m.sample_candidates_and_rank_stats = lambda logits, full=run_first.lean, **kw: full(logits, **{**kw, 'rank_chunk_size': 1})
model, tok, seen = Model(), Tok(), {}
model.register_forward_pre_hook(lambda m, a, k: seen.__setitem__('x', a[0] if a else k['input_ids']), with_kwargs=True)
proto = load_protocol('configs/r6_protocol.yaml')
kit = types.SimpleNamespace(name='llada', model=model, tok=tok, proto=proto, mode='chat_template', seen=seen, table=build_role_lookup_table(tok, 126464, list(run.STOPS), mask_token_id=run.MASK, device='cpu'))
item = dict(id='made-up', split='dev', dataset='coverageqa', question='Name an app.')
with torch.inference_mode():
    prompt = tok(format_prompt(item, proto, mode='chat_template', tokenizer=tok))['input_ids']; net = B.Net(model)
    listed = B.merge(B.grow(net, prompt, B.look(net, prompt, 24), 32)[0], tok); print([(a['text'], round(a['p'], 3), a['at'], W.path(a)) for a in listed])
    t = W.answers(net.rows, listed, B.share([.9, .8, .7, .5, .2], 8, .2)); print('q', [round(float(x), 3) for x in t.w], 'rows', t.rows)
    seen_texts = collections.Counter()
    for seed in range(3):
        row = W.draft(kit, item, seed, 'dev50', t); seen_texts.update(row['texts']); print(seed, row['texts'], row['pick'], 'first token in step', {o[0] - min(o) + 1 for o in row['order']})
    print('all texts are answers of the table:', set(seen_texts) <= set(ANS), dict(seen_texts))
    row = W.draft(kit, item, 0, 'dev50', None); print('locked SCOUT', row['texts'], row['kind'], row['look_rows'])
