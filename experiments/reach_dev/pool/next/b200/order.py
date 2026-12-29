"""What runs, in which order. One card, two models, prompts only: no reference answer is in this package, everything is scored on another computer.
python -m experiments.reach_dev.pool.next.b200.order      checks the plan and prints its size

stage.json says which of the two runs this is.
gop    development questions only. For each: drafts of the locked SCOUT and of the light versions with their time, the tree of answers, the judgements. Half A is for the choice of the version, half B for its confirmation.
       The run does not know the version: what is stored is enough to compute any of them. A1 comes first, so that a first look is possible early.
test   after half B is passed: the chosen version (rule) once on the two test sets with the seeds of the paper, and on the 95 questions behind "One example is" with their two seeds"""
import hashlib, json, os
from pathlib import Path

HERE, ROOT = Path(__file__).parent, Path('.')
STAGE = json.loads((HERE / 'stage.json').read_text())
MODELS, SEEDS = ('llada', 'dream'), dict(covtest=(404, 505, 606, 707, 808), inftest=(404, 505, 606, 707, 808), covsentence=(505, 606))
lines = lambda p: [json.loads(l) for l in open(p, encoding='utf-8')]
FILES = {'A': 'questions_dev.jsonl', 'B': 'questions_dev.jsonl', 'open': 'open_dev.jsonl', 'covtest': 'covtest_prompts.jsonl', 'inftest': 'inftest_prompts.jsonl', 'covsentence': 'covsentence_prompts.jsonl'}
BLOCKS = {'gop': [('A1', '150 câu nửa A, để chọn bản'), ('O', '30 câu mở: cây đáp án'), ('A2', '151 câu còn lại của nửa A, để chọn bản'), ('B', '325 câu nửa B, để xác nhận bản đã chọn'), ('D', 'đối chứng: giải mã tiếp sau điểm rẽ')],
          'test': [('T', 'bản mới trên hai tập test'), ('S', 'bản mới trên câu "One example is …"')]}[STAGE['what']]


ALL = BLOCKS
MODE = os.getenv('BRANCH_MODE', 'full')
if MODE not in ('fast', 'full', 'smoke'):
    raise ValueError('Invalid mode for this stage')
if MODE in ('fast', 'smoke') and STAGE['what'] == 'gop':
    BLOCKS = ALL[:1]


def rows(level):
    """id -> prompt"""
    R = [r for r in lines(ROOT / FILES[level]) if r.get('half', level) == level]
    if level in ('A','B','covtest','inftest','covsentence'): R = sorted(R, key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())
    return {r['id']: r for r in R}


def planned(block):
    grid = lambda level, arm, seed, part=slice(None): [(m, level, arm, seed, i) for i in list(rows(level))[part] for m in MODELS]
    return {'A1': lambda: grid('A', 'lists', 1402, slice(150)), 'O': lambda: grid('open', 'tree', 0), 'A2': lambda: grid('A', 'lists', 1402, slice(150, None)), 'B': lambda: grid('B', 'lists', 1401), 'D': lambda: grid('A', 'decode', 1402, slice(150)),
            'T': lambda: grid('covtest', 'branch', 0) + grid('inftest', 'branch', 0), 'S': lambda: grid('covsentence', 'branch', 0)}[block]()


def cells(block):
    group = planned(block)
    if MODE == 'fast' and STAGE['what'] == 'test':
        # IDs alone decide membership. The same CoverageQA questions appear in both wordings.
        ids = {level: set(sorted(rows(level), key=lambda q: hashlib.sha256(q.encode()).digest())[:n])
               for level, n in [('covtest', 10), ('inftest', 5), ('covsentence', 10)]}
        return [c for c in group if c[4] in ids[c[1]]]
    if MODE != 'smoke':
        return group
    first = {}
    for c in group:
        first.setdefault(c[:3], c)
    return list(first.values())


def smoke():
    """the first cell of every arm on every set and model: a broken arm shows within minutes. These cells belong to the plan and are not run again"""
    seen = {}
    for b, _ in BLOCKS:
        for c in cells(b): seen.setdefault(c[:3], c)
    return list(seen.values())


def cost(model, level, arm):
    """rough seconds of one cell, only to share the work between the two models"""
    return {'lists': 8, 'tree': 1, 'decode': 5}.get(arm, 1)


def check():
    expected = {'A1':300, 'O':60, 'A2':302, 'B':650, 'D':300, 'T':290, 'S':190}
    print('Mode', MODE, '| stage', STAGE['what'])
    for b, _ in ALL:
        if len(set(planned(b))) != expected[b]:
            raise ValueError(f'Invalid plan for {b}')
    all_ = [c for b, _ in BLOCKS for c in cells(b)]; assert len(all_) == len(set(all_)), 'a cell appears twice'; assert set(smoke()) <= set(all_)
    for f in set(FILES.values()):
        if (ROOT / f).exists(): assert all(set(r) <= {'id', 'half', 'question', 'query'} for r in lines(ROOT / f)), f  # nothing but the prompt
    if STAGE['what'] == 'test': assert {'gate', 'rows', 'most', 'judge', 'write'} <= set(STAGE['rule'])
    else: assert not set(rows('A')) & set(rows('B')) and not list(ROOT.glob('*test*'))
    for b, title in BLOCKS: print(f'{b:3} {len(cells(b)):6} ô  {title}')
    print(f'{len(all_)} ô, trong đó {len(smoke())} ô chạy trước để tự kiểm'); return all_


if __name__ == '__main__': check()
