"""What runs, in which order: the 626 development questions of gop3 on LLaDA and Dream, once. Half A first. No reference answer and no test question is in this package.
python -m experiments.reach_dev.pool.next.twoway.plan      checks the plan and prints its size"""
import hashlib, json
from pathlib import Path
MODELS, BLOCKS = ('llada', 'dream'), [('A', '301 câu nửa A, để chọn bản'), ('B', '325 câu nửa B, để xác nhận bản đã chọn')]
lines = lambda p: [json.loads(l) for l in open(p, encoding='utf-8')]


def rows(half): return {r['id']: r for r in sorted((r for r in lines('questions_dev.jsonl') if r['half'] == half), key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())}
def cells(half): return [(m, half, 'twoway', 0, i) for i in rows(half) for m in MODELS]
def smoke(): return [(m, 'A', 'again', 0, i) for i in list(rows('A'))[:6] for m in MODELS] + [c for h, _ in BLOCKS for c in cells(h)[:2]]  # the stored tree once more on six questions, and one question of each half
def cost(model, half, arm): return 2


def check():
    every = [c for h, _ in BLOCKS for c in cells(h)] + [c for c in smoke() if c[2] == 'again']; assert len(every) == len(set(every)); assert not set(rows('A')) & set(rows('B')) and not list(Path('.').glob('*test*'))
    assert all(set(r) == {'id', 'half', 'question'} for r in lines('questions_dev.jsonl')) and all(set(r) == {'id', 'say'} for m in MODELS for r in lines(f'left_{m}.jsonl'))  # prompts, and what the model itself has written
    for h, title in BLOCKS: print(f'{h} {len(cells(h)):5} ô  {title}')
    print(f'{len(every)} ô'); return every


if __name__ == '__main__': check()
