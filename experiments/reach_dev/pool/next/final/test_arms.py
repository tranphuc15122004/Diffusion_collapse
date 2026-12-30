"""Checks of arms.py on a made-up model whose laws are known (fake.py); no weights and no card. From the project root:
PYTHONPATH=. python -W ignore -m experiments.reach_dev.pool.next.final.test_arms llada|dream|qwen|sdar|mini [tree|times|bare|old|rest|others|long]      parts, so that they can run side by side"""
import math, sys, types
from collections import Counter
from unittest.mock import patch
import torch
from src.data_utils import load_protocol
from experiments.reach_dev.pool.lfcode import b200_arms as core, opening
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.next import branch as B, fake
from experiments.reach_dev.pool.next.final import arms
from experiments.reach_dev.pool.next.orders import job
LAW = {'abel': .30, 'abba': .25, 'cairo': .20, 'oslo': .15, 'rome': .10}  # two answers part at token 2
SHORT = 'Name a town. ' + arms.SHORT
Q = dict(id='x1', question=SHORT, b=dict(llada=3, dream=3)); P = dict(Q, evidence=[dict(pid=str(k), text=f'town {k} is old') for k in range(3)])


def law_of(row, name): return {row['say'][j]: math.exp(l) for j, l, *_ in row['trees'][name]}
def close(a, b): assert a.keys() == b.keys() and all(abs(a[k] - b[k]) < 2e-3 for k in a), (a, b)


def make(name):
    if name in ('llada', 'dream'): kit = fake.kit(name, LAW); arms.position.install(); return kit
    fake.KINDS.update(qwen=((151643, 151645), 151935, 151936), sdar=((151645, 151643), 151669, 151936), mini=((156892, 156892), 156895, 157184)); model, tok = fake.make(name, LAW); plain = model.forward
    def forward(input_ids, logits_to_keep=0, **k):
        if name != 'qwen': return types.SimpleNamespace(logits=plain(input_ids).logits[:, -logits_to_keep:])
        rows = [r[:next((i for i, t in enumerate(r) if t in fake.KINDS['qwen'][0]), len(r))] for r in input_ids.tolist()]; z = torch.full((len(rows), input_ids.shape[1], 151936), -30.)  # one law, behind the last token that was sent
        for k, r in enumerate(rows):
            more = plain(torch.tensor([r + [151935] * 16])).logits[0, len(r)]; mark = plain(torch.tensor([r + [151935, 151643]])).logits[0, len(r)]; z[k, len(r) - 1] = more if more.max() > -29 else mark
        return types.SimpleNamespace(logits=z)
    model.forward = forward; opening.MASK, opening.STOPS = fake.KINDS[name][1], (fake.KINDS[name][0] if name != 'mini' else (156892,)); return types.SimpleNamespace(name=name, model=model, tok=tok, proto=load_protocol('configs/r6_protocol.yaml'), mode='chat_template')


torch.cuda.synchronize = lambda *a: None  # the frozen code waits for the card; there is none here


def main(name, part='tree'):
    kit = make(name); run.SIZE.update(covtest=(16, 8))  # a short canvas: the made-up model is slow
    if part != 'tree': return globals()[part](kit, name)
    t = arms.generate(kit, Q, 0, 'tree'); close(law_of(t, 'left'), LAW); assert len(t['marks']) == len(t['say']) == 5 and t['rows'] <= 112 + 5; print(name, 'tree', law_of(t, 'left'), 'rows', t['rows'], 'calls', t['calls'], 'seconds', t['seconds'])
    if name in ('llada', 'dream'):
        old = job.one(kit, dict(id='x1', question='Name a town.')); close({old['say'][j]: math.exp(l) for j, l, *_ in old['trees']['left']}, law_of(t, 'left')); same = dict(zip(old['say'], old['marks'])); assert all(same[a] == m for a, m in zip(t['say'], t['marks'])); print('   the same answers, chances and marks as the program that was tested on the development questions')
    c = arms.generate(kit, Q, 0, 'controls'); [close(law_of(c, k), LAW) for k in ('sure', 'step', 'n99')]; print('   controls, rows:', c['used']); assert c['used']['step'] >= t['rows'] - 5
    s = arms.generate(kit, Q, 0, 'sample'); n = sum(k for _, k in s['counts']); print('   sample:', {s['say'][j]: k for j, k in s['counts']}, 'of', n); assert set(s['say']) <= set(LAW) and n > 10 and s['rows'] <= 112 + len(s['say'])
    if name == 'llada':  # a Base model: plain text, an answer ends at a line break
        kit.mode = core.PLAIN; r = arms.reader(kit, arms.request(kit, Q, 0)); assert r.prompt == kit.tok(f"{kit.proto['prompts']['qa_fewshot_prefix'].rstrip()}\n\nQuestion: {SHORT}\nAnswer:")['input_ids'] and 10 in r.stops and opening.STOPS == (r.stops[0], r.stops[-1]); print('   Base: stops', len(r.stops))


def times(kit, name, cells=((P, 1201),)):
    for cell, seed in cells:
        R = {a: arms.generate(kit, cell, seed, a) for a in arms.TIMED}; b = 2
        assert all(x[:b] == y[:b] == z[:b] for x, y, z in zip(*(R['b_' + w]['ids'] for w in ('early', 'hidden', 'late')))); assert [x[2] for x in R['b_early']['ids']] == [x[2] for x in R['b_hidden']['ids']] and [x[0] for x in R['t1_early']['ids']] == [x[0] for x in R['t1_hidden']['ids']]
    print('times: the cells in front of b are the same in the three ways, and the hidden token is the early one')


def bare(kit, name): times(kit, name, ((Q, 1301),))  # without passages


def old(kit, name):
    from experiments.reach_dev.pool.confirm import arms as confirm
    core.WHEN['when8'] = 8; item = arms.request(kit, Q, 1301)
    with arms.position.tables(): one, two = (core.generate(kit, item, 1301, a, 'covtest') for a in ('when1', 'when8')); three = confirm.planted(kit, item, 1301, 'covtest', 8)
    assert [r['ids'] for r in (one, three, two)] == [arms.timed(kit, item, 1301, 't1_' + w, 3)['ids'] for w in ('early', 'hidden', 'late')]; print('times: token 1 gives the drafts of the older arms when1, blind1 and the one that writes it last')


def rest(kit, name):
    known = arms.generate(kit, dict(Q, lists={kit.name: [['Rome', 'oslo'], ['rome.', 'cairo']]}), 404, 'lists'); assert known['counts'] == [[0, 1], [1, 1], [2, 1], [3, 1]] and arms.generate(kit, Q, 909, 'lists')['lists']; run.SIZE.update(covtest=(64, 32))
    for a in ('listonly', 'openfirst'): r = arms.generate(kit, Q, 909, a); assert len(r['texts']) == 8; print('  ', a, Counter(r['texts']).most_common(3), r['seconds'])



def others(kit, name):
    """the questions of the package carry no accepted answers: every other arm must run without them (TAPS needs the table of token vectors, which the made-up model does not have)"""
    for a in ('det_post', 'egi_paper', 'egi_check', 'daedal', 'tlc_off32', 'tct', 'eoser'): r = arms.generate(kit, Q, 909, a); assert len(r['texts']) == 8 and r['cost']['calls'] > 0; print('  ', a, Counter(r['texts']).most_common(2), r['cost'])


def long(kit, name):
    run.SIZE.update(inftest=(24, 12)); q = dict(id='x2', query='Write a line about towns.'); r = arms.generate(kit, q, 0, 'tree'); print('   open prompt:', len(r['say']), 'answers, rows', r['rows'])

if __name__ == '__main__': main(*sys.argv[1:3])
