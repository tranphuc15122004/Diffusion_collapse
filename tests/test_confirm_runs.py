"""experiments/reach_dev/pool/confirm on a tiny random model, CPU only: the cut is the partner's cut, nothing else about a baseline changes, the plan holds the registered cells, the tables say what they should.
ROOT=/folder runs the same checks on an unpacked archive; the archive of the rest does not hold the questions of the finished sets, so nothing can be run on them there. Each model family sets constants of the whole process, so each one is tested in a process of its own."""
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

ROOT = Path(os.environ.get('ROOT') or Path(__file__).resolve().parents[1])
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
REST = not (ROOT / 'experiments/reach_dev/pool/newq2/newq2.jsonl').exists()
FINISHED = ('newq2rest', 'newopen', 'popqa', 'parts')  # sets that only finished levels use


def check(name):
    import test_position_runs as tiny
    tiny.Net.get_input_embeddings = lambda self: self.e
    plain, push = tiny.Net.forward, []

    def forward(self, *a, **k):
        """no two tokens with the same score: at the edge of the top-p set the partner's sort keeps either of two equal ones, and so may a run. push: (cell of the answer, token, what is added to its score)"""
        out = plain(self, *a, **k)
        out.logits = out.logits.float() + 1e-4 * torch.arange(tiny.V)
        if push:
            x = a[0] if a else k['input_ids']
            cell = torch.arange(x.shape[1]) - (x.shape[1] - 1 - (x == self.start).int().flip(1).argmax(1))[:, None] - 1
            for c, v, by in push:
                here = cell == c
                out.logits[..., v] += by * (here.roll(-1, 1) if self.shifted else here)
        return out
    tiny.Net.forward = forward
    tiny.fake(name)
    from src.official_baselines import adapters
    from experiments.reach_dev.pool.confirm import arms, plan
    from experiments.reach_dev.pool.lfcode import b200_arms, run_night
    from experiments.reach_dev.pool.m3lf import run
    assert Path(adapters.__file__).is_relative_to(ROOT) and Path(arms.__file__).is_relative_to(ROOT)
    arms.install()
    kit = b200_arms.setup(name, 'nowhere')
    frame = [*kit.tok(plan.FRAME)['input_ids'], *kit.tok(' the')['input_ids']]  # known before the small vocabulary is full
    real, asked = adapters.generate_official_baseline_batch, []

    def spy(*a, **k):
        asked.append(k)
        return real(*a, **k)
    adapters.generate_official_baseline_batch = spy
    items = {}
    for d, n in {plan.COV: 95, plan.INF: 50, plan.NEWQ: 63, plan.NEWO: 60, plan.ONE: 200, plan.PART: 39, plan.SENT: 95}.items():
        if REST and d in FINISHED:
            with pytest.raises(FileNotFoundError):
                run_night.load(d)
            continue
        items[d] = run_night.load(d)
        assert len(items[d]) == n, d
    for a, b in zip(items[plan.COV], items[plan.SENT]):
        assert a['id'] == b['id'] and a['answers'] == b['answers'] and b['question'].endswith(plan.SAY) and b['question'][:-len(plan.SAY)] + plan.TAIL == a['question']
    full, lean, other = adapters._nucleus_filter_logits, arms.Cut.__call__, 0

    class Whole(arms.Cut):
        """the partner's function on every cell of the canvas; also checks the lean one cell by cell"""
        def __call__(self, logits, temperature, top_p):
            z = full(logits, temperature, top_p)
            quick, x = lean(self, logits, temperature, top_p), self.seen['x'][:, -z.shape[1]:]
            open_ = x == run.MASK
            open_ &= open_.cumsum(1) <= 32
            assert open_.any() and torch.equal(quick[open_], z[open_])
            assert torch.equal(quick[~open_], logits.float()[~open_])
            return z
    for data, names, seed in ((plan.COV, list(plan.CUT), 404), (plan.INF, ['tlc_topp'], 505)):
        q = items[data][3]
        for arm in names:
            asked.clear()
            raw = b200_arms.generate(kit, q, seed, plan.CUT[arm], data)
            cut = b200_arms.generate(kit, q, seed, arm, data)
            with patch.object(arms, 'Cut', Whole):
                slow = b200_arms.generate(kit, q, seed, arm, data)
            assert cut['ids'] == slow['ids'] and cut['arm'] == arm and cut['cut']['steps'] > 0 and len(cut['texts']) == 8, arm
            assert len(asked) == 3 and 'enforce_top_p' not in asked[0] and asked[1].pop('enforce_top_p') is True and asked[1] == asked[0], arm  # same prompt settings, seed and parameters
            assert set(cut) - {'cut'} == set(raw) and cut['cost'].keys() == raw['cost'].keys()
            other += cut['ids'] != raw['ids']
    assert other >= 4, other  # the cut does change drafts here
    for data, parts in plan.SPEC.items():
        for arm, seed in ((a, s[0]) for names, s in parts for a in names if data in items):
            row = b200_arms.generate(kit, items[data][3], seed, arm, data)
            assert len(row['texts']) == 8 and row['data'] == data and row['arm'] == arm and row['cost']['sequences'] <= (512 if data == plan.NEWO else 256), arm
            assert ('parting' in row) == (data == plan.PART) and (data != plan.ONE or row['gold_count'] == 1 and set(row['groups']) <= {0, None})
            if arm.startswith('hot') and arm != 'hota':  # one broad draw for each draft that has not ended before this cell, and it was written
                j = int(arm[3])
                assert all(len(l) == (not set(x[:j]) & set(run.STOPS)) and (not l or l[0][0] == j and x[j] == l[0][1]) for x, l in zip(row['ids'], row['opening'])), arm
            if arm == 'egi_check':
                assert row['place'] >= 1 and row['look_rows'] > 1
    new_arms(kit, b200_arms, arms, plan, run, items, push, frame)
    # a hotter baseline: the released program and the cut get the same temperature, the rest stays
    from src.data_utils import format_prompt
    q = items[plan.COV][3]
    for arm in plan.HOT.split():
        cool, heat = arm.partition('~')[0], {'t09': .9, 't12': 1.2}[arm[-3:]]
        asked.clear()
        for a in (cool, arm):
            row = b200_arms.generate(kit, q, 404, a, plan.COV)
        assert row['arm'] == arm and asked[1] == dict(asked[0], temperature=heat, rank_temperature=heat) and asked[1]['enforce_top_p'] is True, arm
    # another request: the model reads the question with the new sentence, the answers are scored as before
    for arm, say in plan.ASK.items():
        row = b200_arms.generate(kit, q, 404, arm, plan.COV)
        want = kit.tok(format_prompt(dict(q, question=q['question'].replace(plan.TAIL, say)), kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']
        assert say not in q['question'] and kit.seen['x'][0, :-64].tolist() == list(want) and row['arm'] == arm and row['gold_count'] == len(q['answers']) and row['cost']['sequences'] == 256, arm
        assert (arm == 'ask_list') == ('lists' in row) and (arm != 'ask_list' or all(x in l or not l and x == '' for x, l in zip(row['texts'], row['lists'])))
    adapters.generate_official_baseline_batch = real
    # the partner's own arm calls the released code with the same settings
    try:
        from experiments.reach_dev.pool.supplement_3090 import supplement_arms
    except ImportError:
        print(name, 'ok (without the partner\'s file)')
        return
    seen = []

    def theirs(*a, **k):
        seen.append(k)
        raise KeyboardInterrupt
    q = items[plan.COV][3]
    for arm in plan.CUT:
        adapters.generate_official_baseline_batch = spy
        asked.clear()
        b200_arms.generate(kit, q, 404, arm, plan.COV)
        adapters.generate_official_baseline_batch = theirs
        try:
            supplement_arms._make_top_p_official(kit, q, 404, arm, plan.COV)
        except KeyboardInterrupt:
            pass
        a, b = dict(asked[-1]), dict(seen[-1])
        a['arch'] = name  # run_open_dream sets it on the way for Dream
        assert {k: v for k, v in a.items()} == {k: v for k, v in b.items()}, (arm, a, b)
    print(name, 'ok')


def new_arms(kit, b200_arms, arms, plan, run, items, push, frame):
    """first tokens that are planted, hidden or drawn from the usual law, and the broad draw after "One example is" """
    q, stops, seen = items[plan.COV][3], set(run.STOPS), []
    hook = kit.model.register_forward_pre_hook(lambda m, a, k: seen.append((a[0] if a else k['input_ids']).clone()), with_kwargs=True)

    def cell(arm, data=plan.COV, seed=404):
        seen.clear()
        return b200_arms.generate(kit, q if data == plan.COV else items[data][3], seed, arm, data)
    head = lambda r: [x[0] for x in r['ids']]
    early = cell('when1')
    blind = cell('blind1')
    assert head(blind) == head(early) and blind['cost'] == early['cost'] and len(seen) == 32 and all((x[:, -64] == run.MASK).all() for x in seen)  # the same first tokens, and the model never sees them
    late = cell('when32')
    again = cell('seen32')
    assert head(again) == head(late) and again['before'] == late['texts'] and again['cost']['sequences'] == 512 and all((x[:, -64] != run.MASK).all() for x in seen[33:]) and again['ids'] != late['ids']
    fork = cell('fork')
    assert fork['look_rows'] == 1 and fork['cost']['sequences'] == 249 and fork['kind'] == 'closed' and not fork['options']['odds'] and all(t in (*fork['options']['tokens'], *stops) for t in head(fork))
    p = np.array(fork['options']['p'])
    assert np.allclose(fork['options']['w'], p / p.sum(), atol=1e-4)  # the model's own law, neither flattened nor checked
    alone, whole = cell('listonly'), cell('openfirst')
    if whole['kind'] == 'closed':
        assert alone['cost']['sequences'] == whole['look_rows'] == alone['look_rows'] and all(any(x == s.strip() or not x for s in whole['options']['said']) for x in alone['texts'])
    # hota: no frame, no broad draw; with the frame it comes in cell 4, or in cell 5 behind an article
    assert not any(cell('hota', plan.SENT)['opening'])
    write = [(j, t, 90.) for j, t in enumerate(frame[:3])] + [(j, s, -90.) for j in (3, 4) for s in run.STOPS]
    for by, at in ((-90., 3), (90., 4)):
        push[:] = [*write, (3, frame[3], by), (4, frame[3], -90.)]
        row = cell('hota', plan.SENT)
        assert all(x[:3] == frame[:3] for x in row['ids']) and all(len(l) == 1 and l[0][0] == at and x[at] == l[0][1] != frame[3] and l[0][2] <= 8 for x, l in zip(row['ids'], row['opening'])) and row['cost']['sequences'] == 256
        assert all((x[3] == frame[3]) == (at == 4) for x in row['ids'])
        usual = cell('lead', plan.SENT)
        assert [x[:at] for x in usual['ids']] == [x[:at] for x in row['ids']] and len({x[at] for x in row['ids']}) > 1
    push.clear()
    hook.remove()
    # what a full sentence is scored by: the accepted answer that it names first
    item = dict(answers=[['Rome'], ['New York City', 'New York'], ['York']])
    say = lambda x: arms.named(x, item)
    assert [say(x) for x in ('One example is York, not Rome.', 'One example is New York City.', 'One example is Rome.', 'Rome', 'One example is Paris.', '', 'I do not know.')] == [2, 1, 0, 0, None, None, None]


@pytest.mark.parametrize('name', ['llada', 'dream'])
def test_arms(name):
    r = subprocess.run([sys.executable, '-W', 'ignore', __file__, name], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-3000:]


def test_cut_is_the_partners():
    """flat rows, whose top-p set is larger than what the lean version looks at first, and sharp ones"""
    from src.official_baselines import adapters
    from experiments.reach_dev.pool.confirm import arms
    from experiments.reach_dev.pool.m3lf import run
    g = torch.Generator().manual_seed(1)
    z = torch.randn(4, 50, 3000, generator=g) * torch.tensor([.01, 1., 5., 20.])[:, None, None]
    x = torch.randint(0, 100, (4, 70), generator=g)
    x[:, 25:68] = run.MASK
    out, want = arms.Cut({'x': x})(z.to(torch.bfloat16), .6, .95), adapters._nucleus_filter_logits(z.to(torch.bfloat16), .6, .95)
    cell = x[:, -50:] == run.MASK
    cell &= cell.cumsum(1) <= 32
    assert int(cell.sum()) == 4 * 32 and torch.equal(out[cell], want[cell]) and (want[0] > -torch.inf).sum(-1).min() > 512 and (want[3] > -torch.inf).sum(-1).max() < 50
    assert torch.equal(out[~cell], z.to(torch.bfloat16).float()[~cell])


def test_ties():
    """scores in bfloat16 are often equal. Then both versions keep the same number of tokens with the same scores"""
    from src.official_baselines import adapters
    from experiments.reach_dev.pool.confirm import arms
    from experiments.reach_dev.pool.m3lf import run
    z = (torch.randn(8, 32, 2000, generator=torch.Generator().manual_seed(2)) * 2).round() * 1.5
    x = torch.full((8, 32), run.MASK)
    out, want = arms.Cut({'x': x})(z, .6, .95), adapters._nucleus_filter_logits(z, .6, .95)
    assert not torch.equal(out, want) and torch.equal(out.sort(-1).values, want.sort(-1).values)


def test_lists():
    from experiments.reach_dev.pool.confirm.arms import five
    want = ['Iron', 'Copper', '3M', '49ers', '2001 A Space Odyssey']
    assert five('1. Iron\n2) Copper\n\n- 3M\n* 49ers\n(5) 2001 A Space Odyssey\n6. Zinc') == want and five('Iron, Copper, 3M, 49ers, 2001 A Space Odyssey, Zinc') == want
    assert five('Here are five metals:\n1. Iron\n2. Copper') == ['Iron', 'Copper'] == five('Metals:\nIron, Copper')
    assert five('Iron\nIron\nCopper') == ['Iron', 'Copper'] and five(' \n') == [] and five('Iron') == ['Iron']


SIZES = [1710, 1260, 1140, 760, 380, 760, 1140, 780, 2280, 760, 200, 960, 2000]
LEFT = [2, 3, 4, 5]  # S, S2, F, T


@pytest.mark.skipif(REST, reason='the archive of the rest cannot list the finished sets')
def test_plan():
    code = '''
import json
from experiments.reach_dev.pool.confirm import plan as p
from experiments.reach_dev.pool.lfcode.run_night import load
own = {p.ONE: "data/frozen/popqa_stratified.jsonl", p.PART: p.POOL + "confirm/parts.jsonl"}
p.install(done="")
c = p.base.cells()
size = [len(x) for x in c]
same = all(p.base.ids(d) == [r["id"] for r in p.lines(f)] for d, f in own.items()) and p.base.ids(p.SENT) == p.base.ids(p.COV)
costs = all(p.base.cost(*x[:3]) > 0 for y in c for x in y)
p.install("b2a, B2c", "")
print(json.dumps(dict(size=size, unique=len({y for x in c for y in x}), ids=p.base.ids(p.NEWQ), loaded=[r["id"] for r in load(p.NEWQ)], open=len(p.base.ids(p.NEWO)), same=same, costs=costs, models=list(p.base.MODELS), less=[len(x) for x in p.base.cells()], left={d for x in p.base.cells() for _, d, *_ in x} & {p.NEWQ, p.NEWO} == set())))
'''
    r = subprocess.run([sys.executable, '-W', 'ignore', '-c', code], capture_output=True, text=True, cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)))
    v = json.loads(r.stdout)
    assert v['size'] == SIZES and v['unique'] == sum(SIZES) == 14130 and v['same'] and v['costs'] and v['models'] == ['llada', 'dream'] and v['open'] == 60
    assert v['ids'] == v['loaded'] and len(set(v['ids'])) == 63 and {'newr_023', 'newr_010'} <= set(v['ids'])
    assert v['left'] and v['less'] == [n for k, n in enumerate(SIZES) if k not in (1, 11)]


def test_rest():
    """what starts without any option: the four levels that are left, whole, all of them on the 95 published test questions, and no cell of a finished level, whatever is typed for SKIP"""
    code = '''
import json
from experiments.reach_dev.pool.confirm import plan as p
out = {}
for skip in ("", "B2a M3", "T"):
    p.install(skip)
    out[skip] = [[p.code(t), len(c), len(set(c))] for (t, _), c in zip(p.base.LEVELS, p.base.cells())]
p.install()
left = {c for l in p.base.cells() for c in l}
gone = {(d, a) for t, parts in p.LEVELS if p.code(t) in p.DONE.split() for _, (d,), arms, _ in parts for a in arms.split()}
p.install(done="")
try:
    p.base.cells(); whole = True
except FileNotFoundError:
    whole = False
print(json.dumps(dict(out=out, unique=len(left), again=sum(c[1:3] in gone for c in left), finished=len(p.DONE.split()), sets=sorted({c[1] for c in left}), whole=whole)))
'''
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    v = json.loads(subprocess.run([sys.executable, '-W', 'ignore', '-c', code], capture_output=True, text=True, cwd=ROOT, env=env).stdout)
    want = [[c, SIZES[k], SIZES[k]] for c, k in zip(('S', 'S2', 'F', 'T'), LEFT)]
    assert v['out'] == {'': want, 'B2a M3': want, 'T': want[:3]}
    assert v['unique'] == sum(SIZES[k] for k in LEFT) == 3040 and v['again'] == 0 and v['finished'] == 9 == len(SIZES) - len(LEFT)
    assert v['sets'] == ['covsentence', 'covtest'] and v['whole'] == (not REST)  # without the lock the archive would stop for want of the questions
    for skip, why in ((['B3'], 'SKIP có mã lạ: b3'), (['N', 'D'], 'SKIP có mã lạ: d, n'), (['S2'], 'SKIP phải chừa lại ít nhất một mức có OpenFirst (S2)'), (['B2a', 'S2', 'B2c', 'M3'], 'SKIP phải chừa lại')):
        r = subprocess.run([sys.executable, '-m', 'experiments.reach_dev.pool.confirm.plan', *skip], capture_output=True, text=True, cwd=ROOT, env=env)
        assert r.returncode and why in r.stderr, skip


def test_rest_table():
    """the table of the last run holds its own levels, each exactly as in the table of everything, and names those that are left out"""
    from experiments.reach_dev.pool.confirm import b200_report as rep, plan as p
    new, old = made_up(rep)
    gone = {(d, a) for t, parts in p.LEVELS if p.code(t) in p.DONE.split() for _, (d,), arms, _ in parts for a in arms.split()}
    last = [r for r in new if (r['data'], r['arm']) not in gone]
    assert len(last) == 3040
    part = lambda rows: {x.partition('\n')[0]: x for x in rep.Tables(rows, old, {}).write().split('\n## ')}
    few, whole = part(last), part(new)
    assert len(few) == 5 and len(whole) == 13 and all(whole[k].strip() == v.strip() for k, v in few.items() if k[0] != '#')
    text = '\n'.join(few.values())
    assert 'đã chạy xong ở lượt trước: B1, B2a, M3, M4, M5, M6, B1_ext, M8, B2c.' in text and 'đã chạy xong ở lượt trước' not in '\n'.join(whole.values()) and 'chưa đủ' not in text and 'mới có' not in text
    assert len(part([])) == 5  # nothing finished yet: the levels that are left still have their places


PLACES = [1] * 3 + [2] * 14 + [3] * 12 + [4] * 8 + [6] * 2


def made_up(rep):
    """cells whose numbers are known: OpenFirst gives 5 right drafts with 3 answers; the baselines 4 right drafts with 2 answers; a cut adds one right draft of an old answer; heat takes two right drafts away;
    with one right answer OpenFirst has 4 right drafts and the others 4, but 2 on rare topics; a wide draw adds two answers at the token where answers part and none elsewhere. In a full sentence a wide first token adds nothing, in the usual form
    one answer; EGI with the check does better there than OpenFirst. A first token that is chosen last gives one answer, also when the rest is written again"""
    from experiments.reach_dev.pool.confirm import plan as p
    base = dict(openfirst=(5, 3), det_post=(4, 2), egi_paper=(2, 2), daedal=(4, 2), tct=(4, 2), tlc_off32=(4, 2), eoser=(4, 2), taps=(4, 2), ask_any=(4, 2), ask_rare=(2, 2), ask_list=(6, 4),
                lead=(4, 2), hot0=(4, 3), hota=(4, 4), egi_check=(5, 4), opendet=(5, 3), nocheck=(4, 3), fork=(4, 3), when1=(4, 3), when32=(4, 1), blind1=(2, 2), seen32=(4, 1))
    cell = lambda right, n: [*range(n), *[0] * (right - n), *[None] * (8 - right)]
    test = [f'c{i:02d}' for i in range(95)]
    ids = {p.COV: test, p.SENT: test, p.NEWQ: ['newr_023', 'newr_010', *(f'q{i}' for i in range(61))], p.ONE: [f'popqa_{s}_{i:03d}' for s in ('head', 'tail') for i in range(100)], p.PART: [f'part_{i:02d}' for i in range(39)],
           p.INF: [f'p{k}' for k in range(50)], p.NEWO: [f'newopen_{k:03d}' for k in range(60)]}
    open_ = lambda a: dict(v=dict(svp=.2 if a == 'openfirst' else .1, distinct=4., both_valid=.9, distance=.2, rep4=.001))

    def values(data, arm, i):
        a, _, heat = arm.partition('~')
        if data in (p.INF, p.NEWO):
            return open_(a)
        if data == p.ONE:
            right = 4 if a == 'openfirst' or 'head' in i else 2
            return dict(groups=[0] * right + [None] * (8 - right), gold_count=1)
        if data == p.PART:
            at = PLACES[ids[data].index(i)]
            g = cell(4, 2 + 2 * (a == f'hot{at - 1}'))
            return dict(groups=g, gold_count=20, parting={'1': 1, str(at): 30})
        right, n = base[p.CUT.get(a, a)]
        if data == p.SENT and a == 'hot0':
            n = 2
        right += (a in p.CUT) - 2 * bool(heat)
        g = cell(right, n)
        return dict(groups=g, gold_count=10, texts=['One example is x y.'] * 8, **(dict(lists=[['x'] * 5] * 8, list_groups=[[0, 1, 2, None, None]] * 8) if a == 'ask_list' else dict(opening=[[[3, 9, 8, .1]]] * 6 + [[]] * 2) if a == 'hota' else {}))
    row = lambda m, data, a, s, i: dict(model=m, data=data, arm=a, seed=s, id=i, **values(data, a, i))
    new = [row(m, data, a, s, i) for _, parts in p.LEVELS for models, (data,), arms, seeds in parts for m in models for a in arms.split() for s in seeds for i in ids[data]]
    old = [row(m, p.COV, a, s, i) for m in rep.MODEL for a in ('openfirst', 'det_post', 'egi_paper', *p.CUT.values()) for s in (404, 505, 606) for i in ids[p.COV]]
    old += [row(m, p.COV, a, s, i) for m in rep.MODEL for a in ('lead', 'hot0', 'opendet', 'nocheck', 'when1', 'when32', 'egi_check') for s in (404, 505) for i in ids[p.COV]]
    old += [row(m, p.INF, a, s, i) for m in rep.MODEL for a in ('openfirst', 'tlc_off32') for s in (404, 505) for i in ids[p.INF]]
    return new, old


def test_report():
    from experiments.reach_dev.pool.confirm import b200_report as rep, plan as p
    new, old = made_up(rep)
    assert len(new) == 14130
    timing = [dict(model=m, arm=a, seconds=s + k, cost=dict(sequences=n)) for m in rep.MODEL for a, s, n in (('openfirst', 3., 250), ('listonly', 1., 60)) for k in range(3)]
    T = rep.Tables(new, old, {}, timing)
    text = T.write()
    c = T.data[f'cut {p.COV}']['llada']
    assert c['means']['openfirst'] == dict(acc=62.5, recall=30., groups=3.) and c['means']['tct_topp'] == dict(acc=62.5, recall=20., groups=2.) and c['above on both'] == []
    assert np.allclose(c['gaps']['tct_topp-tct']['acc'], 12.5) and np.allclose(c['gaps']['openfirst-eoser_topp']['recall'], 10)
    q = T.data[p.NEWQ]['dream']
    assert list(q['tests'].values()) == [True] * 3 and np.allclose(q['gaps']['openfirst-egi_paper']['acc'], 37.5) and set(T.data[p.NEWO]['dream']['tests'].values()) == {True}
    assert '62 câu, bỏ newr_023 (62)' in text and '61 câu, bỏ cả newr_010 (61)' in text and 'chỉ các prompt chưa từng chạy (19)' in text and 'chưa đủ' not in text and 'mới có' not in text
    o = T.data[p.ONE]['llada']
    assert o['Cả 200 câu']['means']['openfirst'] == dict(acc=50., any=100.) and np.isclose(o['Cả 200 câu']['gaps']['openfirst-det_post']['acc'][0], 12.5) and np.allclose(o['100 câu về chủ đề phổ biến']['gaps']['openfirst-egi_paper']['acc'], 0)
    assert np.allclose(o['100 câu về chủ đề ít gặp']['gaps']['openfirst-egi_paper']['acc'], 25) and o['tests'] == {'H-M3': True}
    a = T.data['ask']['dream']
    assert a['above on both'] == ['ask_list'] and a['one list'] == dict(lines=5., right=60., different=3.) and np.allclose(a['gaps']['ask_rare-det_post']['acc'], -25) and 'bằng hoặc hơn OpenFirst: Det, liệt kê 5 rồi rút 1.' in text
    h = T.data['heat']['llada']
    assert h['above on both'] == [] and len(h['means']) == 7 and h['means']['tlc_topp~t12'] == dict(acc=37.5, recall=20., groups=2.) and 'TLC, có cắt, T=1,2' in text
    x = T.data[p.PART]['llada']
    assert {k: v['n'] for k, v in x['matrix'].items()} == {1: 3, 2: 14, 3: 12, 4: 8, 5: 2} and x['matrix'][3]['added'] == [0, 0, 2, 0] and x['matrix'][5]['added'] == [0] * 4 and x['matrix'][1]['added'] == [2, 0, 0, 0]
    assert x['n'] == 34 and x['tests'] == {'H-M5a': True, 'H-M5b': True} and np.allclose(x['contrasts']['own-first'], 2) and np.allclose(x['contrasts']['first-lead'], 0) and np.allclose(x['contrasts']['own-lead equal'], 2)
    # full sentences
    x = T.data[p.SENT]['llada']
    assert x['tests'] == {'H-S1': True, 'H-S2': True, 'H-S3': True} and np.allclose(x['plain-sentence'], 1) and x['form'] == dict(frame=100., words=5., broad=75.) and np.allclose(x['gaps']['hota-lead']['groups'], 2)
    x = T.data[f'methods {p.SENT}']['llada']
    assert x['above on both'] == ['egi_check'] and np.allclose(x['gaps']['openfirst-egi_check']['groups'], -1) and np.allclose(x['change']['egi_check']['groups'], 0) and set(x['change']) == {'openfirst', 'det_post', 'egi_paper', 'egi_check'}
    # the first token on the test questions
    assert np.allclose(T.data['fork']['llada']['gaps']['openfirst-fork']['acc'], 12.5) and np.allclose(T.data['fork']['llada']['gaps']['fork-det_post']['groups'], 1)
    x = T.data['two']['dream']
    assert x['tests'] == {'H-T': True} and np.allclose(x['gaps']['seen32-when1']['equal'], -2) and np.allclose(x['gaps']['when32-seen32']['groups'], 0) and np.allclose(x['gaps']['blind1-when1']['acc'], -25)
    assert T.data['clock']['llada openfirst'] == dict(n=3, seconds=4., sequences=250.) and 'Dream-v0-Instruct-7B, chỉ rút từ danh sách | 3 | 2,00 | 60,00' in text
    # a baseline that is at least as good on both measures is named, and the criterion fails
    for r in new:
        if r['arm'] == 'daedal_topp':
            r['groups'] = [0, 1, 2, 3, 3, 3, None, None]
    T = rep.Tables(new, old, {})
    assert 'bằng hoặc hơn OpenFirst: DAEDAL, có cắt. Tiêu chí B1 **không đạt**' in T.write() and T.data[f'cut {p.COV}']['dream']['above on both'] == ['daedal_topp']


@pytest.mark.parametrize('half', [0, 1])
def test_missing_cells(half):
    """one cell of each part that may be read only when it is complete is missing: not one number of it is written"""
    from experiments.reach_dev.pool.confirm import b200_report as rep, plan as p
    new, old = made_up(rep)
    todo = [(d, k) for d, parts in p.SPEC.items() for k in range(len(parts))]
    assert len(todo) == 6
    for data, part in todo[half::2]:
        arms, seeds = p.SPEC[data][part]
        k = next(i for i, r in enumerate(new) if r['data'] == data and r['model'] == 'llada' and r['arm'] in arms)
        T = rep.Tables(new[:k] + new[k + 1:], old, {})
        need, text = rep.SIZE[data] * len(arms) * len(seeds), T.write()
        got = T.data[f'methods {data}' if part else data]
        assert f'mới có {need - 1}/{need} ô' in text and got['llada'] == {} and got['dream'], (data, part)
    # a run that was stopped in the middle of a level still gives a table
    assert 'Chưa đo.' in rep.Tables(new[:4000 + 5000 * half], old, {}).write() and rep.Tables([], old, {}).write()


if __name__ == '__main__':
    check(sys.argv[1])
