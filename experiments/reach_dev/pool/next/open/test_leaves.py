"""Checks of leaves.py on a made-up model whose laws are known (fake.py). PYTHONPATH=. python -W ignore -m experiments.reach_dev.pool.next.open.test_leaves llada|dream"""
import json, math, os, runpy, sys, tempfile
from collections import Counter
from pathlib import Path
import torch
from experiments.reach_dev.pool.lfcode import opening
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.next import branch as B, fake
from experiments.reach_dev.pool.next.open import leaves as L, thrift
from experiments.reach_dev.pool.next.orders import core
torch.cuda.synchronize = lambda *a: None
LAW = {'abel': .30, 'abba': .22, 'cairo': .18, 'oslo is a town by the sea': .16, 'rome has seven old hills': .14}


def main(name, part, *more):
    kit = fake.kit(name, LAW); net = B.Net(kit.model); prompt = kit.tok('[u]Name a town.[a]')['input_ids']; run.SIZE.update(infchat=(32, 16), dev50=(32, 16))
    if part != 'tree': return globals()[part](kit, name, *more)
    for limit in (1, 2, 4, 112):
        a = [(tuple(f['ids']), round(f['logp'], 6)) for f in L.grow(net, prompt, 16, limit) if f['ended']]; b = [(tuple(f['ids']), round(f['logp'], 6)) for f in core.grow(net, prompt, 'left', limit) if f['ended']]
        full = L.grow(net, prompt, 16, limit); assert sorted(a) == sorted(b), (limit, a, b)
        total = sum(math.exp(f['logp']) for f in full); assert abs(total - 1) < 2e-3, total; heads = [tuple(f['ids']) for f in full if not f['ended']]
        assert not any(x != y and y[:len(x)] == x for x in heads for y in heads); print(name, 'rows', limit, 'ended', len(a), 'open', len(heads), 'total', round(total, 4))
    found, cost = L.judged(kit, prompt, 'Name a town.', 32, 112); law = Counter()
    for f in found: law[f['text']] += math.exp(f['logp'])
    assert all(abs(law[k] - v) < 2e-3 for k, v in LAW.items()), law; print('   filled texts carry their chances:', {k: round(v, 3) for k, v in law.items()}, cost)
    row = L.drafts(kit, dict(id='x', split='dev', dataset='coverageqa', question='Name a town.'), 1, 'dev50', found); print('   drafts:', Counter(row['texts'])); assert set(row['texts']) <= set(LAW), row['texts']
    many = Counter(t for s in range(4) for t in L.drafts(kit, dict(id='x', split='dev', dataset='coverageqa', question='Name a town.'), s, 'dev50', found, False)['texts']); print('   32 drafts of p alone:', {k: round(v / 32, 2) for k, v in many.items()})
    head = torch.nn.Module(); plain, box = kit.model.forward, {}; head.forward = lambda h: h  # the made-up model has no output layer: its last step stands in for one
    kit.model.get_output_embeddings = lambda: head; kit.model.forward = lambda input_ids, *a, **k: type('O', (), dict(logits=head.forward(plain(input_ids, *a, **k).logits)))()
    for limit in (2, 112):
        a, b = ([(tuple(f['ids']), round(f['logp'], 6), f['ended']) for f in L.grow(B.Net(kit.model), prompt, 32, limit, model=m)] for m in (None, kit.model)); assert a == b, (a, b)
    print(name, 'TREE PASSED')


def job(kit, name, which):
    """one job of the package from its file: a1, or one version of a0; the second run must find everything done"""
    run.SIZE.update(infchat=(24, 12)); here = Path.cwd(); files = here / 'experiments/reach_dev/pool/next/open/jobs'
    with tempfile.TemporaryDirectory() as d:
        Path(d, 'configs').symlink_to(here / 'configs'); Path(d, 'out').mkdir(); os.chdir(d); j = which if which in ('a1', 'g1') else 'a0'
        Path('questions_dev.jsonl').write_text(json.dumps(dict(id='q', question='Name a town.')) + '\n'); Path('open_dev.jsonl').write_text(json.dumps(dict(id='o', query='Name a town.')) + '\n')
        for _ in 1, 2: runpy.run_path(str(files / f'{j}.py'))['main'](kit, name, *(() if j != 'a0' else ((which,), (1,))))
        rows = [json.loads(l) for l in open(f'out/{j}_{name}.jsonl')]; os.chdir(here)
    print(name, which, [r.get('cells') or (Counter(r['texts']), r['kind'], r['tree'] and r['tree']['cost']) for r in rows]); assert len(rows) == (1 if j == 'a0' else 2); print('JOB PASSED')


def same(kit, name, which, s=1):
    """lazy.py: every version gives the same drafts with fewer reads"""
    from experiments.reach_dev.pool.lfcode import b200_arms as arms
    from experiments.reach_dev.pool.next.open.lazy import lazy
    run.SIZE.update(dev50=(24, 12)); s = int(s); item = dict(id='x', split='dev', dataset='coverageqa', question='Name a town.'); prompt = kit.tok('[u]Name a town.[a]')['input_ids']; found, _ = L.one_rule(kit, prompt, 'Name a town.', 24)
    for f in found: f['odds'] = 0.  # finished and unfinished leaves both get drawn
    cut = lambda ids: [r[:next((i for i, t in enumerate(r) if t in opening.STOPS), len(r))] for r in ids]
    if which == 'leaves':
        a, b = (L.drafts(kit, item, s, 'dev50', found, skip=k) for k in (False, True)); assert a['texts'] == b['texts'] and cut(a['ids']) == cut(b['ids']), (a['texts'], b['texts']); cost = b['reads']
    else:
        a = arms.generate(kit, item, s, which, 'dev50')
        with lazy(kit.model, run.SIZE['dev50']) as cost: b = arms.generate(kit, item, s, which, 'dev50')
        assert a['texts'] == b['texts'], (a['texts'], b['texts'])
    print(name, which, s, cost, len(set(b['texts'])), 'different texts', end=' ')
    print('SAME PASSED')


def quick(kit, name, kind, seed, *ids):
    """drafts(skip=True), with the sampler of thrift.py, against the decoder run to its end with the old one, text by text and token by token. kind: ended (the marks of the check) or mixed (finished and unfinished leaves both get drawn)"""
    run.SIZE.update(dev50=(16, 8)); item = dict(id='x', split='dev', dataset='coverageqa', question='Name a town.'); prompt = kit.tok('[u]Name a town.[a]')['input_ids']; found, _ = L.one_rule(kit, prompt, 'Name a town.', 16); n = Counter()
    for f in found: f['odds'] = 0. if kind == 'mixed' else f['odds']
    cut = lambda ids: [r[:next((i for i, t in enumerate(r) if t in opening.STOPS), len(r))] for r in ids]
    for s in (int(seed),):
        for i in ids or ('x',):
            a = L.drafts(kit, dict(item, id=i), s, 'dev50', found); assert thrift.install(kit.model, kit.seen, 'cpu'); b = L.drafts(kit, dict(item, id=i), s, 'dev50', found, skip=True); assert a['texts'] == b['texts'] and a['pick'] == b['pick'] and cut(a['ids']) == cut(b['ids']), (a, b)
            n['no decoder' if all(found[j]['ended'] for j in a['pick']) else 'decoder'] += 1; n['rows read'] += b['reads']['read']; n['rows offered'] += b['reads']['rows']
    print(name, kind, dict(n), 'QUICK PASSED')


main(*sys.argv[1:])
