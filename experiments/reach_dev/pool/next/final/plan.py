"""What runs, in which order. python -m experiments.reach_dev.pool.next.final.plan      checks the plan and prints its size"""
import collections, functools, hashlib, json
from experiments.reach_dev.pool.lfcode import b200_plan as base
from experiments.reach_dev.pool.block_scout.run import MODELS as BLOCKS_
TWO = ('llada', 'dream')
MODELS = {**{m: base.MODELS[m] for m in (*TWO, 'dream_base', 'llada_base', 'qwen', 'llama')}, **{m: (*BLOCKS_[m], 'chat_template') for m in ('sdar', 'mini')}}  # only the first two are needed; the run goes on without the others
MAIN, OLD = 'det_post egi_paper egi_check openfirst', {'qampari': 'simple', 'qampari_shared': 'shared'}  # OLD: the names of two sets in the run of 28 December; what is found there is not written again
TIMES = 't1_early t1_hidden t1_late b_early b_hidden b_late'
LEVELS = [  # title, [(models, sets, arms, seeds)]. Seed 0: nothing is drawn. With passages the seed gives their order
    ('phương pháp chính, mọi tập', [(TWO, 'covtest q', 'tree', (0,)), (TWO, 'simple shared popqa sentence inftest', 'tree', (0,)), (TWO, 'qp', 'tree', (909,)), (TWO, 'pairs', 'tree', (1201, 1301))]),
    ('496 câu mới, các phương pháp khác', [(TWO, 'q', MAIN + ' daedal tlc_off32', (909, 1010))]),
    ('thời điểm viết ô rẽ nhánh', [(TWO, 'pairs', TIMES, (1201, 1301))]),
    ('đối chứng của cây', [(TWO, 'covtest q', 'controls sample', (0,)), (TWO, 'covtest', 'lists', (404,)), (TWO, 'q', 'lists', (909,))]),
    ('câu có đoạn văn, và ô còn thiếu của hai tập cũ', [(TWO, 'qp', MAIN, (909,)), (TWO, 'simple shared', MAIN, (909,))]),
    ('mô hình khác', [(('dream_base', 'llada_base'), 'covtest', 'tree', (0,)), (('qwen', 'llama'), 'covtest q', 'tree', (0,)), (('qwen', 'llama'), 'q', 'ar06', (909, 1010)), (('sdar',), 'covtest q', 'tree', (0,)), (('sdar',), 'q', 'det_post openfirst', (909,)), (('mini',), 'covtest', 'tree', (0,))]),
    ('496 câu mới, ba phương pháp phụ', [(TWO, 'q', 'tct taps eoser', (909,))])]
CLOCK = (TWO, 'clock', MAIN + ' listonly tree', (0,))  # the last step: one worker alone on a card


@functools.cache
def questions():
    out = collections.defaultdict(dict)
    for q in sorted(map(json.loads, open('questions.jsonl', encoding='utf-8')), key=lambda q: hashlib.sha256(q['id'].encode()).hexdigest()): out[q['set']][q['id']] = q
    return dict(out)


def spread(models, sets, arms, seeds): return [(m, d, a, s, i) for d in sets.split() for s in seeds for i in questions()[d] for a in arms.split() for m in models]
def cells(): return [list(dict.fromkeys(c for part in parts for c in spread(*part))) for _, parts in LEVELS]
def smoke(): return list({c[:3]: c for level in cells() for c in reversed(level)}.values())
def cost(model, data, arm): return {'controls': 14, 'tree': 5, 'sample': 5, 'lists': 9}.get(arm, 8) * (.4 if model in ('qwen', 'llama') and arm != 'tree' else 1)  # seconds, roughly; shares out the work


def check():
    every, n = cells(), collections.Counter(); flat = [c for l in every for c in l]; assert len(flat) == len(set(flat)), 'a cell stands in the plan twice'
    if any({'answers', 'gold', 'category'} & set(q) for d in questions().values() for q in d.values()): raise SystemExit('questions.jsonl holds accepted answers')
    for (title, _), l in zip(LEVELS, every): print(f'{len(l):6} ô  {title}')
    print(f'{len(flat):6} ô, và {len(spread(*CLOCK))} ô đo giờ'); return flat


if __name__ == '__main__': check()
