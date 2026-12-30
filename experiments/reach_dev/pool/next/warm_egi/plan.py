"""The check of TWIG on the drafts EGI has already written. python -m experiments.reach_dev.pool.next.warm_egi.plan      checks the plan and prints its size"""
import functools, gzip, json
from experiments.reach_dev.pool.next.final import plan as before
TWO = before.TWO; MODELS = {m: before.MODELS[m] for m in TWO}; ARM = 'check_egi_paper'
SEEDS, SIZE = dict(q=(909, 1010), covtest=(404, 505, 606, 707, 808)), dict(q=496, covtest=95)
TITLES = ('phép kiểm trên bản nháp EGI có sẵn',)


@functools.cache
def questions(): Q = before.questions(); assert set(Q) == set(SIZE); return Q


@functools.cache
def saved():
    with gzip.open('saved.jsonl.gz', 'rt', encoding='utf-8') as f: return {(r['model'], r['data'], r['seed'], r['id']): r['texts'] for r in map(json.loads, f)}


def cells(): return [[(m, d, ARM, s, i) for d in SEEDS for s in SEEDS[d] for i in questions()[d] for m in TWO]]
def cost(model, data, arm): return .5


def check():
    Q, flat = questions(), cells()[0]; assert len(flat) == len(set(flat)) == 2934 and {s: len(Q[s]) for s in SIZE} == SIZE
    assert saved().keys() == {(m, d, s, i) for m, d, a, s, i in flat} and all(len(t) == 8 for t in saved().values())
    if any(set(q) - {'set', 'id', 'question'} for d in Q.values() for q in d.values()): raise SystemExit('questions.jsonl holds more than questions')
    print(f'{len(flat):6} ô  {TITLES[0]}'); return flat


if __name__ == '__main__': check()
