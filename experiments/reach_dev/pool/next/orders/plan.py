"""What runs, in which order: the development questions of gop3 that the tree answers, on LLaDA and Dream, once. No reference answer and no test question is in this package.
python -m experiments.reach_dev.pool.next.orders.plan      checks the plan and prints its size"""
import functools, hashlib, json
from pathlib import Path
MODELS, BLOCKS = ('llada', 'dream'), [('A', 'nửa A'), ('B', 'nửa B')]
lines = lambda p: [json.loads(l) for l in open(p, encoding='utf-8')]


@functools.cache
def short(): return {m: set(v) for m, v in json.loads(Path('short.json').read_text()).items()}
@functools.cache
def rows(half): return {r['id']: r for r in sorted((r for r in lines('questions_dev.jsonl') if r['half'] == half), key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())}
def cells(half): return [(m, half, 'orders', 0, i) for i in rows(half) for m in MODELS if i in short()[m]]
def smoke(): return [c for h, _ in BLOCKS for c in cells(h)[:4]]
def cost(model, half, arm): return 8  # seconds of one question, roughly; the scheduler opens one more worker only while each has more than 240 of these left


def check():
    every = [c for h, _ in BLOCKS for c in cells(h)]; assert len(every) == len(set(every)) and not set(rows('A')) & set(rows('B')) and not list(Path('.').glob('*test*')) and all(set(r) == {'id', 'half', 'question'} for r in lines('questions_dev.jsonl'))
    for h, title in BLOCKS: print(f'{h} {len(cells(h)):5} ô  {title}')
    print(f'{len(every)} ô'); return every


if __name__ == '__main__': check()
