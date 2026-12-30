"""python -m experiments.reach_dev.pool.next.unified.test_unified llada|dream arms|base     arms.py on a made-up model
python -m ... x score      score.py on the finished cells and made-up drafts of ours, against a count by hand"""
import json, math, sys, tempfile
from pathlib import Path
from unittest.mock import patch
import torch


def arms(name):
    from experiments.reach_dev.pool.m3lf import run
    from experiments.reach_dev.pool.next.final import test_arms as T
    from experiments.reach_dev.pool.next.open import leaves as L
    from experiments.reach_dev.pool.next.unified import arms as U
    from src.data_utils import format_prompt
    kit = T.make(name); run.SIZE.update(covtest=(32, 16), inftest=(32, 16)); q = T.Q; item = U.before.request(kit, q, 0)
    prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']; a, _ = L.one_rule(kit, prompt, item['question'], 32); b = U.leaves(kit, item, 32, 112)[0]
    assert [(f['text'], f['logp'], f['odds'], f['ended']) for f in a] == [(f['text'], f['logp'], f['odds'], f['ended']) for f in b]; print(name, 'the locked rule, leaf by leaf:', [(f['text'], round(f['logp'], 2), f['odds']) for f in b])
    r = U.generate(kit, q, 0, 'twig', (404, 505)); assert set(r['drafts']) == {'404', '505'} and all(len(t) == 8 and all(x.strip() for x in t) for t in r['drafts'].values()); json.dumps(r, allow_nan=False)
    one = U.generate(kit, q, 0, 'twig', (505,)); assert one['drafts']['505'] == r['drafts']['505']; print(name, 'a seed gives the same drafts alone and with others')
    for arm in ('only_p', 'only_odds', 'rows32'): assert len(U.generate(kit, q, 0, arm, (404,))['drafts']['404']) == 8
    with patch.object(U, 'leaves', lambda *x: ([dict(f, ended=False, odds=-6.9) for f in a], dict(tree=1, all=1, calls=1), None)): r = U.generate(kit, q, 0, 'twig', (404,)); assert r['ended'] == 0 and len(r['drafts']['404']) == 8  # nothing finished: every draft is written on
    l = U.generate(kit, dict(id='x2', query='Name a town.'), 0, 'twig', (404,)); assert len(l['drafts']['404']) == 8; print(name, 'ARMS PASSED')


def apart(name):
    """the fast sampler works inside our arms only: before, between and after them every other method has the old code and the old drafts"""
    from src import llada_sampler as llada, model_loader as ml
    from experiments.reach_dev.pool.m3lf import run
    from experiments.reach_dev.pool.next.final import test_arms as T
    from experiments.reach_dev.pool.next.open import thrift as H
    from experiments.reach_dev.pool.next.unified import arms as U
    kit = T.make(name); run.SIZE.update(covtest=(16, 8)); now = lambda: (llada._top_p_logits, llada.sample_candidates_and_rank_stats, ml.sample_candidates_and_rank_stats, len(kit.model._forward_pre_hooks)); old = now(); others = ('det_post', 'openfirst', 'egi_paper')
    a = [U.before.generate(kit, T.Q, 909, x)['texts'] for x in others]; found = [dict(f, ended=False, odds=-6.9) for f in U.leaves(kit, U.before.request(kit, T.Q, 0), 16, 112)[0]]; drew, plain = [], H.draw; H.draw = lambda *x, **k: drew.append(1) or plain(*x, **k); out = []
    with patch.object(U, 'leaves', lambda *x: (found, dict(tree=1, all=1, calls=1), None)):
        for kit.thrifty in (False, True): out.append(U.generate(kit, T.Q, 0, 'twig', (404, 505))['drafts']); assert bool(drew) == kit.thrifty and now() == old
    assert out[0] == out[1]; n = len(drew); assert a == [U.generate(kit, T.Q, 909, x, (909,))['texts'] for x in others] and len(drew) == n and now() == old; print(name, 'steps of TWIG through the new sampler', n, 'APART PASSED')


def thrift(name):
    """llada:openfirst:SEED. The decoder with the old sampler, with the new one, and with rows left out too (lazy.py): the same tokens in the same order, on a made-up model whose laws are random and depend on the whole canvas"""
    import hashlib
    from types import SimpleNamespace
    from experiments.reach_dev.pool.lfcode import b200_arms as core, opening
    from experiments.reach_dev.pool.m3lf import run
    from experiments.reach_dev.pool.next.final import test_arms as T
    from experiments.reach_dev.pool.next.open import fast, lazy as Z, thrift as H
    from experiments.reach_dev.pool.next.unified import arms as U
    family, arm, seed = name.split(':'); kit = T.make(family); V = kit.model.config.vocab_size; run.SIZE.update(covtest=(16, 8)); fast.install(); item = U.before.request(kit, T.Q, 0); ends = list(opening.STOPS); roll = -1 if family == 'dream' else 0
    def forward(input_ids=None, attention_mask=None, **k):
        z = torch.full((*input_ids.shape, V), -20.)
        for r, row in enumerate(input_ids.tolist()): g = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(repr(row).encode()).digest()[:7], 'big')); z[r, :, 97:123] = torch.randn(len(row), 26, generator=g) * 1.5; z[r, :, ends[-1]] = torch.randn(len(row), generator=g) - 1
        return SimpleNamespace(logits=z.roll(roll, 1))
    kit.model.forward = forward; go = lambda: core.generate(kit, item, int(seed), arm, 'covtest'); same = lambda a, b: a['ids'] == b['ids'] and a.get('order') == b.get('order') and a['texts'] == b['texts']
    a = go(); assert H.install(kit.model, kit.seen, 'cpu'); drew, plain = [], H.draw; H.draw = lambda *x, **k: drew.append(1) or plain(*x, **k); b = go(); assert drew or arm not in ('openfirst', 'det_post'); assert same(a, b), (a['texts'], b['texts'])
    if arm in core.OFFICIAL or arm == 'daedal': return print(name, 'official code, not touched', 'THRIFT PASSED')
    with Z.lazy(kit.model, (16, 8)) as cost: c = go()
    cut = lambda ids: [r[:next((i for i, t in enumerate(r) if t in opening.STOPS), len(r))] for r in ids]; assert a['texts'] == c['texts'] and cut(a['ids']) == cut(c['ids']), (a['texts'], c['texts'])
    print(name, len(set(a['texts'])), 'different texts; steps through the new sampler', len(drew), '; rows', cost, 'THRIFT PASSED')


LAWS = {'abel': .30, 'abba': .25, 'cairo': .20, 'oslo': .15, 'rome': .10}  # the law of the made-up model (final/test_arms.py)
def ways(name):
    """llada:ARM or dream:ARM. A tree grown in another way gives the made-up law too; its drafts are answers; with every leaf unfinished (few rows) the decoder writes on and keeps what the leaf holds, cell by cell"""
    from collections import Counter
    from experiments.reach_dev.pool.m3lf import run
    from experiments.reach_dev.pool.next.final import test_arms as T
    from experiments.reach_dev.pool.next.unified import arms as U
    family, arm = name.split(':'); kit = T.make(family); run.SIZE.update(covtest=(24, 12)); item = U.before.request(kit, T.Q, 0); found, cost, _ = U.leaves(kit, item, 24, 112, arm); law = Counter()
    for f in found: law[f['text'] if f['ended'] else '…'] += math.exp(f['logp'])
    total = sum(law.values()); law = {k: v / total for k, v in law.items()}; print(name, {k: round(v, 3) for k, v in law.items()}, cost); assert set(law) <= {*LAWS, '…'} and cost['tree'] <= 112 and (arm == 'no_tree' or all(abs(law[k] - v) < .02 for k, v in LAWS.items()))
    a = U.generate(kit, T.Q, 0, arm, (404, 505)); assert all(t in LAWS for v in a['drafts'].values() for t in v), a['drafts']
    with patch.dict(U.LIMIT, {arm: 2 if arm != 'tree_step' else 3}): b = U.generate(kit, T.Q, 0, arm, (404, 505))
    few = U.leaves(kit, item, 24, 2 if arm != 'tree_step' else 3, arm)[0]; assert U.L.drafts(kit, item, 404, 'covtest', few)['texts'] == b['drafts']['404']  # the decoder run to its last step, as with a draft that fills the canvas
    json.dumps([a, b], allow_nan=False); assert b['ended'] < 1 and all(t in LAWS for v in b['drafts'].values() for t in v) and all(v['read'] for v in b['reads'].values()), b; print(name, 'open leaves:', b['leaves'] - len(b['finished']), Counter(b['drafts']['404']), 'WAYS PASSED')


def empty(name):
    """a tree without a leaf: the usual decoder writes every draft whole. And the canvas of a model whose loader does not name it"""
    from experiments.reach_dev.pool.m3lf import run
    from experiments.reach_dev.pool.supplement_3090.datasets import SIZE
    from experiments.reach_dev.pool.next.final import test_arms as T
    from experiments.reach_dev.pool.next.unified import arms as U
    assert run.SIZE['covtest'] == (64, 32) == SIZE['covtest'] and run.SIZE['inftest'] == (128, 64); family, _, arm = name.partition(':'); kit = T.make(family)
    if family in ('llada', 'dream', 'qwen'): run.SIZE.update(covtest=(24, 12))
    if family == 'qwen': kit.model.generate = lambda input_ids, max_new_tokens, **k: torch.cat([input_ids, torch.tensor([kit.tok('rome')['input_ids'] + [U.opening.STOPS[0]]])], 1)
    with patch.object(U, 'grow', lambda *x: []): r = U.generate(kit, T.Q, 0, arm or 'twig', (404,))
    json.dumps(r, allow_nan=False); assert r['ended'] == 0 and len(r['drafts']['404']) == 8 and all(t in LAWS for t in r['drafts']['404']), r['drafts']; print(name, r['drafts']['404'], r['reads'], 'EMPTY PASSED')


def others(name):
    """sdar, mini, qwen: the tree of the method on the model's own canvas, and its own decoder behind an unfinished branch"""
    from collections import Counter
    from types import SimpleNamespace
    from experiments.reach_dev.pool.m3lf import run
    from experiments.reach_dev.pool.next.final import test_arms as T
    from experiments.reach_dev.pool.next.unified import arms as U
    kit = T.make(name)
    def generate(input_ids, max_new_tokens, **k):  # plain sampling with the made-up law
        x = input_ids
        for _ in range(max_new_tokens):
            x = torch.cat([x, torch.multinomial(kit.model.forward(x).logits[:, -1].softmax(-1), 1)], 1)
            if x[0, -1] in U.opening.STOPS: break
        return x
    if name == 'qwen': kit.model.generate = generate
    a = U.generate(kit, T.Q, 0, 'twig', (404, 505)); assert all(t in LAWS for v in a['drafts'].values() for t in v) and not any(v['read'] for v in a['reads'].values()), a
    with patch.dict(U.LIMIT, twig=2): b = U.generate(kit, T.Q, 0, 'twig', (404, 505)); c = U.generate(kit, T.Q, 0, 'twig', (505,))
    json.dumps([a, b], allow_nan=False); assert all(t in LAWS for v in b['drafts'].values() for t in v) and b['ended'] < 1 and all(v['read'] for v in b['reads'].values()) and b['drafts']['505'] == c['drafts']['505'], b['drafts']; print(name, Counter(a['drafts']['404']), Counter(b['drafts']['404']), b['reads'], 'OTHERS PASSED')


def base(name):
    from experiments.reach_dev.pool.lfcode import b200_arms as core, opening
    from experiments.reach_dev.pool.m3lf import run
    from experiments.reach_dev.pool.next.final import test_arms as T
    from experiments.reach_dev.pool.next.unified import arms as U
    kit = T.make(name); run.SIZE.update(covtest=(32, 16)); kit.mode = core.PLAIN; before = opening.STOPS; T_ = type(kit.tok); one = T_.one; T_.one = lambda self, s: one(self, s if '[a]' in s or len(s) < 12 else s + '[a]')  # the made-up model looks for this mark
    r = U.generate(kit, T.Q, 0, 'twig', (404,)); assert len(r['drafts']['404']) == 8 and opening.STOPS == before; print(name, 'BASE PASSED', r['drafts']['404'][:3], 'ended', r['ended'])


def score(_):
    import gzip, random
    import numpy as np
    from experiments.reach_dev.pool.next.final.score import Gold
    from experiments.reach_dev.pool.next.unified import plan, score as S
    gold = json.loads(Path('gold.json').read_text()); rng = random.Random(0); g = Gold(gold)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); rows = [json.loads(l) for l in gzip.open('have.jsonl.gz', 'rt')]; told = {}; [told.setdefault((r['data'], r['id']), r['texts']) for r in rows if r.get('texts')]; mine, sims = [], []
        for m, s, a, k, i in [c for l in plan.cells()[:4] for c in l]:
            say = told.get((s, i)) or ['nothing at all', 'Rome']; dr = {str(x): [rng.choice(say) for _ in range(8)] for x in plan.seeds(s, k)}; mine.append(dict(model=m, data=s, arm=a, seed=k, id=i, drafts=dr, reads={x: dict(rows=256, read=100) for x in dr}, cost=dict(tree=112, all=140, calls=9), ended=.9, leaves=50, finished=[]))
            if s == 'inftest': sims += [dict(key=f'{m}|{a}|{x}|{i}', sim=np.eye(8).tolist()) for x in dr]
        (d / 'cells.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows + mine)); (d / 'long_sims.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in sims)); (d / 'timing.jsonl').write_text(''.join(json.dumps(dict(model=m, data=s, arm=a, seconds=1.5, cost=dict(sequences=256))) + '\n' for m, s, a, *_ in plan.clock()))
        R = S.main(d); out = R.out['sets']['q']['twig']
        for m in plan.TWO:  # by hand
            acc, n = [], []
            for r in mine:
                if (r['model'], r['data'], r['arm']) == (m, 'q', 'twig'): h = [[g('q', r['id'], t) for t in v] for v in r['drafts'].values()]; acc.append(np.mean([[x is not None for x in v] for v in h]) * 100); n.append(np.mean([len(set(v) - {None}) for v in h]))
            assert len(acc) == 496 and abs(np.mean(acc) - out[m]['acc']) < 1e-9 and abs(np.mean(n) - out[m]['answers']) < 1e-9
        text = (d / 'KET_QUA.md').read_text(); assert all(x in text for x in ('Infinity-Chat', 'lấy mẫu thay cho cây', 'mỗi lần đọc một token', 'SDAR', 'LLaDA2.0-mini', 'chỉ odds', 'Dòng đọc cho cây', 'câu dài dev: giây', '| TAPS | 1.50 / 256 | 1.50 / 256 |', 'Qwen')) and 'bản cũ' not in text and 'cây cũ' not in text; assert not any(a in plan.GONE for d in R.out['sets'].values() for a in d); print('SCORE PASSED', len(text), 'characters')


if __name__ == '__main__': globals()[sys.argv[2]](sys.argv[1])
