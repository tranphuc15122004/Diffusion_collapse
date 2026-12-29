"""What runs, in which order: the development questions of gop3 that the tree answers, on LLaDA and Dream, once. Half A first. No reference answer and no test question is in this package.
python -m experiments.reach_dev.pool.next.backward.plan      checks the plan and prints its size"""
import functools, hashlib, json
from pathlib import Path
MODELS, BLOCKS = ('llada', 'dream'), [('A', 'nửa A, để chọn bản'), ('B', 'nửa B, để xác nhận bản đã chọn')]
lines = lambda p: [json.loads(l) for l in open(p, encoding='utf-8')]


@functools.cache
def left(model): return {r['id']: r['say'] for r in lines(f'left_{model}.jsonl')}
@functools.cache
def rows(half): return {r['id']: r for r in sorted((r for r in lines('questions_dev.jsonl') if r['half'] == half), key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())}
def cells(half): return [(m, half, 'backward', 0, i) for i in rows(half) for m in MODELS if i in left(m)]
def smoke(): return [(m, 'A', 'again', 0, i) for m in MODELS for i in [i for i in rows('A') if i in left(m)][:6]] + [c for h, _ in BLOCKS for c in cells(h)[:2]]  # the stored tree once more on six questions, and two cells of each half
def cost(model, half, arm): return 8  # seconds of one question, as gop3 measured; the scheduler opens one more worker only while each has more than 240 of these left


def check():
    every = [c for h, _ in BLOCKS for c in cells(h)] + [c for c in smoke() if c[2] == 'again']; assert len(every) == len(set(every)) and not set(rows('A')) & set(rows('B')) and not list(Path('.').glob('*test*'))
    assert all(set(r) == {'id', 'half', 'question'} for r in lines('questions_dev.jsonl')) and all(set(r) == {'id', 'say'} and len(r['say']) > 1 for m in MODELS for r in lines(f'left_{m}.jsonl'))  # prompts, and what the model itself has written
    for h, title in BLOCKS: print(f'{h} {len(cells(h)):5} ô  {title}')
    print(f'{len(every)} ô'); return every


if __name__ == '__main__': check()
