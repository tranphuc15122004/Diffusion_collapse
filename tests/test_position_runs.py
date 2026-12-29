"""experiments/reach_dev/pool/position on a tiny random model, CPU only: every arm runs, the new arm does what it says, the old code is used unchanged.
Each model family sets constants of the whole process, so each one is tested in a process of its own."""
import functools
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

V, MASK, STOPS = 600, 599, (597, 598)  # openfirst.Table looks at the 512 likeliest tokens


class Tok:
    """word pieces with their space in front, as in the real tokenizers: 'New York' -> 'New', ' York'"""
    chat_template, padding_side, pad_token_id, eos_token_id, mask_token_id, vocab_size, all_special_ids, name_or_path = 'x', 'left', 0, STOPS[0], MASK, V, [*STOPS, MASK], 'tiny'

    def __init__(self):
        self.id, self.text = {}, {0: ''}

    def one(self, piece):
        if piece not in self.id:
            self.id[piece] = 1 + len(self.id) % 590  # the 591st word shares its number with the first one; harmless here
            self.text.setdefault(self.id[piece], piece)
        return self.id[piece]

    def __call__(self, x, return_tensors=None, **_):
        many = isinstance(x, (list, tuple))
        rows = [[self.one(p) for p in re.findall(r' ?\w+|[^\w]', t)] for t in (x if many else [x])]
        if return_tensors:
            t = torch.tensor(rows)
            return dict(input_ids=t, attention_mask=torch.ones_like(t))
        return dict(input_ids=rows if many else rows[0])

    def decode(self, ids, **_):
        return ''.join('<|endoftext|>' if int(i) in STOPS else self.text.get(int(i), '') for i in ids)

    def batch_decode(self, x, **_):
        return [self.decode(r) for r in x]

    def convert_ids_to_tokens(self, ids):
        return [self.text.get(int(i), f'<{int(i)}>') for i in ids]

    def apply_chat_template(self, turns, **_):
        return ''.join(f"[{t['role']}] {t['content']}\n" for t in turns) + '[assistant] §'


class Net(torch.nn.Module):
    """Random logits that depend on the whole text. From the third cell of the answer on a stop token is likely; the second cell is the flattest one, so EGI starts there."""
    def __init__(self, tok, shifted):
        super().__init__()
        torch.manual_seed(0)
        self.e, self.o, self.config = torch.nn.Embedding(V, 24), torch.nn.Linear(24, V), NS(vocab_size=V, mask_token_id=MASK)
        self.start, self.shifted = tok.one('§'), shifted

    device = property(lambda s: s.e.weight.device)

    def forward(self, input_ids=None, *_, **__):
        x = input_ids
        h = self.e(x).float()
        z = torch.nn.functional.linear(h + 3 * h.mean(1, keepdim=True), self.o.weight.float(), self.o.bias.float())
        cell = torch.arange(x.shape[1]) - (x.shape[1] - 1 - (x == self.start).int().flip(1).argmax(1))[:, None] - 1
        z = z * torch.where(cell == 1, 1.5, 4.)[..., None]
        z[..., STOPS[0]] += torch.where(cell >= 2, 25., -8.)
        return NS(logits=(z.roll(-1, 1) if self.shifted else z).to(torch.bfloat16))


def fake(name):
    """b200_arms.setup with the tiny model in the place of the real one"""
    from src import llada_sampler as llada, model_loader as ml
    from experiments.reach_dev.pool.lfcode import opening, run_open_dream, split
    from experiments.reach_dev.pool.m3lf import run
    from experiments.reach_dev.pool.m3plus import verdict
    tok = Tok()
    [tok.one(w) for y in ('Yes', 'No') for w in (y, ' ' + y, y.lower(), ' ' + y.lower())]
    net = Net(tok, name == 'dream').eval().to(torch.bfloat16)
    run_open_dream.MASK, run_open_dream.STOPS, run_open_dream.EOS, run_open_dream.words = MASK, STOPS, STOPS[0], lambda t: ([1], [5])
    for m in (run, opening, split, verdict):
        m.MASK, m.STOPS = MASK, STOPS
    verdict.EOS = STOPS[0]
    llada.generate_llada_batch = functools.partial(llada.generate_llada_batch, mask_token_id=MASK, stop_token_ids=STOPS)
    ml.load_model_and_tokenizer = lambda *a, **k: (net, tok)
    torch.cuda.synchronize = lambda *a: None


def check(name):
    from unittest.mock import patch
    fake(name)
    from src.official_baselines import egi_paper
    from experiments.reach_dev.pool.lfcode import b200_arms, openfirst, run_night
    from experiments.reach_dev.pool.position import arms, plan
    arms.install()
    kit = b200_arms.setup(name, 'nowhere')
    items = {d: run_night.load(d) for d in (plan.FORTY, plan.COV)}
    assert len(items[plan.FORTY]) == 40 and len(items[plan.COV]) == 95
    # every arm of the plan, one question of each data set that it runs on; and two old arms, to see that nothing around them has changed
    for _, parts in plan.LEVELS:
        for _, (data,), names, seeds in parts:
            for arm in names.split() + ['opendet', 'when1']:
                row = b200_arms.generate(kit, items[data][3], seeds[0], arm, data)
                assert len(row['texts']) == len(row['groups']) == 8 and row['cost']['sequences'] <= 256 and row['arm'] == arm and row['data'] == data, arm
                assert sum(row['parting'].values()) == len(items[data][3]['answers']) * (len(items[data][3]['answers']) - 1) // 2
                if arm.startswith('when'):
                    assert all(o[0] - min(o) + 1 == int(arm[4:]) for o in row['order']), arm
                if arm == 'egi_check':
                    n = 64 - 2 * -(-row['look_rows'] // 8)
                    assert row['kind'] == 'closed' and row['place'] == 2 and all(len(x) == n for x in row['ids']) and row['cost']['sequences'] == row['look_rows'] + 8 * (n // 2) and len(row['options']['tokens']) == 16
    q = items[plan.COV][3]
    prompt = kit.tok(kit.tok.apply_chat_template([dict(role='user', content=q['question'])]))['input_ids']
    with torch.inference_mode():
        a = openfirst.Table(kit.model, kit.tok, q['question'], prompt, 64)
        with patch.object(arms.Place, 'pick', lambda self, z: 0):
            b = arms.Place(kit.model, kit.tok, q['question'], prompt, 64)
        c = arms.Place(kit.model, kit.tok, q['question'], prompt, 64)
    assert (a.tokens, a.p, a.odds, a.answers, a.kind, a.rows) == (b.tokens, b.p, b.odds, b.answers, b.kind, b.rows) and torch.equal(a.w, b.w) and a.odds  # read in the first cell it is the table of OpenFirst
    # EGI chooses the same cell, and with an empty list the changed code gives EGI's own drafts
    opts = dict(arch=name, max_new_tokens=64, steps=32, seed=7, mask_token_id=MASK, stop_token_ids=STOPS)
    text = [kit.tok.apply_chat_template([dict(role='user', content=q['question'])])] * 8
    own = egi_paper.generate_egi_paper_batch(kit.model, kit.tok, text, **opts)
    assert set(own['egi_step1_positions']) == {c.at}
    c.tokens = []
    assert torch.equal(arms.started(c)(kit.model, kit.tok, text, **opts)['gen_ids'], own['gen_ids'])
    # the draw follows the law of the list, and a stop token that EGI draws is kept
    b.tokens, z = [11, 12, 13], torch.full((20000, V), -30.)
    b.w = torch.tensor([.6, .3, .1], dtype=torch.float64)
    z[:, 50], z[:, STOPS[0]] = 1., 1.
    first = {}
    with patch.object(arms.inspect, 'getsource', lambda f: 'def generate_egi_paper_batch():\n    torch.argmax(scores, dim=-1, keepdim=True)\n    toks, probs = _sample_from_logits(\n        1)\n'):
        first['draw'] = arms.started(b).__globals__['START']
    t, _ = first['draw'](z, temperature=.9, top_p=.95, generator=torch.Generator().manual_seed(3))
    share = [float((t == k).float().mean()) for k in (STOPS[0], 11, 12, 13)]
    assert max(abs(x - y) for x, y in zip(share, (.5, .3, .15, .05))) < .015, share
    print(name, 'ok')


@pytest.mark.parametrize('name', ['llada', 'dream'])
def test_arms(name):
    r = subprocess.run([sys.executable, '-W', 'ignore', __file__, name], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    assert r.returncode == 0, r.stderr[-3000:]


def test_parting():
    from experiments.reach_dev.pool.position.arms import parting, place
    tok = Tok()
    assert parting(tok, [['New York'], ['New Jersey'], ['New Mexico', 'x']]) == {2: 3}
    assert parting(tok, [['New York'], ['New Jersey'], ['Texas']]) == {1: 2, 2: 1} and place({'1': 2, '2': 1}) == 1 and place({'1': 1, '2': 1}) == 1 and place({2: 3, 1: 1}) == 2
    assert parting(tok, [['United States'], ['United States of America']]) == {3: 1} and place({}) == 1


def test_report():
    """made-up cells whose differences are known: heat adds two answers where the answers part, one more at token 1 of the early questions, and the check adds 25 points to EGI"""
    from experiments.reach_dev.pool.position import b200_report as rep
    part = {'a': {'1': 3}, 'b': {'1': 2, '2': 1}, 'c': {'2': 3}, 'd': {'3': 1}, 'e': {'4': 3}, 'f': {'6': 1}}
    row = lambda data, arm, i, n, right=None, seed=909, **k: dict(data=data, model='llada', arm=arm, seed=seed, id=i, gold_count=4, groups=[*range(n), *[0] * ((right or n) - n), *[None] * (8 - (right or n))], **k)
    k = {i: rep.place(p) for i, p in part.items()}
    assert k == dict(a=1, b=1, c=2, d=3, e=4, f=6)
    rows = [row(rep.FORTY, a, i, 1 + (2 + (k[i] == 1) if a == f'hot{k[i] - 1}' else 0), seed=s, parting=part[i]) for a in rep.LEVELS[0][1][0][2].split() for i in part for s in (909, 1010)]
    rows += [row(rep.COV, a, i, 1, 2 + 2 * (a == 'egi_check'), s, parting=q, place=1 + (i == 'y')) for a in ('egi_check', 'egi_paper') for i, q in (('x', {'1': 3, '2': 1}), ('y', {'1': 1}), ('z', {})) for s in (404, 505)]
    text = rep.tables(rep.Cells(rows))
    assert '1: 2, 2: 1, 3: 1, 4: 1, 6: 1' in text  # where the answers part, and how many questions
    assert '3 câu tách ở token 2 đến 4: làm phẳng đúng chỗ tách +2,00 [2,00; 2,00], làm phẳng token 1 +0,00 [0,00; 0,00], hiệu **+2,00 [2,00; 2,00]**' in text
    assert '2 câu tách ở token 1: làm phẳng token 1 +3,00 [3,00; 3,00], trung bình làm phẳng token 2 đến 4 +0,00 [0,00; 0,00], hiệu **+3,00 [3,00; 3,00]**' in text
    assert '(2 câu có từ hai đáp án): 87,5%, 12,5%, 0,0%, 0,0%' in text and '1: 67%, 2: 33%' in text
    assert '| EGI + tự chấm trừ EGI | 2 | +25,00 [25,00; 25,00] | +0,00 [0,00; 0,00] | +0,00 [0,00; 0,00] |' in text


def test_split():
    """two machines share the work: every cell exactly once, and one model alone leaves the other out"""
    code = '''
import os
from experiments.reach_dev.pool.lfcode import b200
from experiments.reach_dev.pool.position import run
b200.main = lambda out: print(*(f"{'|'.join(map(str, c))}" for level in b200.plan.cells() for c in level), sep="\\n")
run.main("x")
'''
    out = [subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1], env=dict(os.environ, **e)).stdout.split() for e in ({}, dict(SHARE='0/2'), dict(SHARE='1/2'), dict(ONLY='llada'), dict(ONLY='dream', SHARE='0/2'), dict(ONLY='dream', SHARE='1/2'))]
    assert len(out[0]) == len(set(out[0])) == 3530 and sorted(out[1] + out[2]) == sorted(out[0]) == sorted(out[3] + out[4] + out[5]) and abs(len(out[1]) - len(out[2])) < 3
    assert all(c.startswith('llada') for c in out[3])


def test_plan():
    from experiments.reach_dev.pool.position.plan import FORTY
    code = 'from experiments.reach_dev.pool.position import plan as p; p.install(); print(*map(len, p.base.cells())); print(len(p.base.ids("%s")), len(p.base.ids("covtest")), *p.base.MODELS)' % FORTY
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    assert r.stdout.split() == ['1440', '950', '1140', '40', '95', 'llada', 'dream'], r.stderr[-2000:]


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    check(sys.argv[1])
