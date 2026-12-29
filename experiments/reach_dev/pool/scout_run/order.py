"""What runs, in which order. One card, two models. No GPU needed to read this file.
python -m experiments.reach_dev.pool.scout_run.order      checks the plan and prints its size

Arms of earlier runs keep their names: openfirst is SCOUT fixed at token 1, det_post confidence order, lead the same sampler from left to right. scout and hidden are in moving.py.
Nothing in this plan was run before, with one exception: the 95 cells per model of block M repeat stored drafts on purpose, to show that SCOUT is unchanged where its search stays at token 1."""
import hashlib, json
from functools import lru_cache
from pathlib import Path
from experiments.reach_dev.pool.confirm.plan import ONE, SENT, lines
from experiments.reach_dev.pool.lfcode import b200_plan as base
from experiments.reach_dev.pool.position.plan import FILE as FORTY_FILE, FORTY
from experiments.reach_dev.pool.scout_batch import plan as batch

MODELS, SEEDS = ('llada', 'dream'), (404, 505, 606, 707, 808)
EARLY, LATE = ('lead', 'hot_first', 'hot_j', 'det_post', 'scout', 'egi_paper'), ('lead', 'hot_first', 'hot_j', 'hot_j_plus_1', 'det_post', 'scout', 'egi_paper', 'egi_check')
FULL = {(base.COV, 404), *((SENT, s) for s in SEEDS)}  # here SCOUT writes drafts for every question; elsewhere only where its search has moved on, because the other drafts are stored
BLOCKS = [('M', 'SCOUT trên 95 câu test: chỗ nào giữ nguyên, chỗ nào đổi'), ('S', 'cả câu "One example is …"'), ('D', '40 câu chẩn đoán'), ('H', 'giấu token mở đầu tới bước cuối'),
          ('N', 'SCOUT ở các seed còn lại và Infinity-Chat'), ('E1', '201 cặp câu QAMPARI có đoạn văn, seed 1201'), ('T', 'viết sớm hay muộn, cùng một lịch'), ('P', 'PopQA'), ('E2', '201 cặp câu, seed 1301')]
MAIN = 'P'  # the last block of the main part


@lru_cache(None)
def pairs():
    """{pair: (question whose answers part at token 1, question whose answers part later)}, both with five passages"""
    docs, out = {r['id']: r['evidence'] for r in lines(Path(__file__).with_name('early.jsonl'))}, {}
    for i, r in batch.items().items():
        if r.get('pair') and r['split'] == 'main':
            out.setdefault(r['pair'], [None, None])[int(r['word']) > 1] = dict(r, evidence=r.get('evidence') or docs[i])
    return out


@lru_cache(None)
def questions(level):
    """id -> question, as the arms expect it. Sets of earlier runs are loaded by the worker itself"""
    return {r['id']: r for p in pairs().values() for r in p}


def ids(level):
    if level in (base.COV, SENT, 'T'):
        return base.ids(base.COV)
    return base.ids(level) if level == base.INF else [r['id'] for r in lines({FORTY: FORTY_FILE, ONE: 'data/frozen/popqa_stratified.jsonl'}[level])]


def matched(seed):
    turn = sorted(pairs().values(), key=lambda p: hashlib.sha256(f"scout|{p[1]['id']}".encode()).hexdigest())
    return [(m, 'E', a, seed, r['id']) for p in turn for r, arms in ((p[1], LATE), (p[0], EARLY)) for a in arms for m in MODELS]


def cells(block):
    grid = lambda level, arms, seeds: [(m, level, a, s, i) for s in seeds for i in ids(level) for a in arms.split() for m in MODELS]
    return {'M': lambda: grid(base.COV, 'scout', SEEDS[:1]), 'S': lambda: grid(SENT, 'scout openfirst det_post egi_paper egi_check', (505, 606)), 'D': lambda: grid(FORTY, 'scout', (909, 1010)),
            'H': lambda: grid(base.COV, 'hidden', SEEDS[:2]), 'N': lambda: grid(base.COV, 'scout', SEEDS[1:]) + grid(base.INF, 'scout', SEEDS), 'E1': lambda: matched(1201), 'E2': lambda: matched(1301),
            'T': lambda: grid('T', 'timing_grid', (1201, 1301)), 'P': lambda: grid(ONE, 'scout', (909,))}[block]()


def smoke():
    """the first cell of every arm on every set and model: a broken arm shows within minutes. These cells belong to the plan and are not run again"""
    seen = {}
    for block, _ in BLOCKS:
        for c in cells(block):
            seen.setdefault(c[:3], c)
    return list(seen.values())


def cost(model, level, arm):
    """rough seconds of one cell, only to share the work between the two models"""
    return {'E': 12, 'T': 18}.get(level, 4)


def check():
    p = pairs()
    assert len(p) == 201 and all(a and b and int(a['L']) == int(a['D']) == 1 < min(int(b['L']), int(b['D'])) and a['j_L'] == b['j_L'] == b['L'] and a['j_D'] == b['j_D'] == b['D'] and len(a['evidence']) == len(b['evidence']) == 5 for a, b in p.values())
    all_ = [c for b, _ in BLOCKS for c in cells(b)]
    assert len(all_) == len(set(all_)), 'a cell appears twice'
    assert set(smoke()) <= set(all_) and len(questions('E')) == 402
    for b, title in BLOCKS:
        print(f'{b:3} {len(cells(b)):6} ô  {title}')
    print(f'{len(all_)} ô, trong đó {len(smoke())} ô chạy trước để tự kiểm')
    return all_


if __name__ == '__main__':
    check()
