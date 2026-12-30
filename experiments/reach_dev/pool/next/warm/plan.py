"""What runs, in which order. python -m experiments.reach_dev.pool.next.warm.plan      checks the plan and prints its size"""
import collections, functools, gzip, json
from experiments.reach_dev.pool.next.final import plan as before
TWO = before.TWO; MODELS = {m: before.MODELS[m] for m in TWO}
SEEDS, SIZE = dict(q=(909, 1010), covtest=(404, 505, 606, 707, 808)), dict(q=496, covtest=95)
TRIAL = 'same06 lead prefix_t1 prefix_t1_first12 prefix_t1_checked twig'; CLOCK = 'twig lead prefix_t1 prefix_t1_checked'
TITLES = ('Prefix ở nhiệt độ 1, và phép kiểm', 'phép kiểm trên bản nháp Prefix có sẵn')


@functools.cache
def questions():
    """dev: the first two development questions; clock:1 and clock:2: all 24, once for each round"""
    Q = before.questions(); assert set(Q) == {'q', 'covtest', 'clock'}; out = {s: Q[s] for s in SIZE}
    out['dev'] = dict(list(Q['clock'].items())[:2]); out['clock:1'] = out['clock:2'] = Q['clock']; return out


@functools.cache
def saved():
    """drafts of Prefix that exist already"""
    with gzip.open('saved.jsonl.gz', 'rt', encoding='utf-8') as f: return {(r['model'], r['data'], r['seed'], r['id']): r['texts'] for r in map(json.loads, f)}


def spread(data, arms, seeds): return [(m, data, a, s, i) for s in seeds for i in questions()[data] for a in arms.split() for m in TWO]
def trial(): return spread('dev', TRIAL, (909,))
def cells(): return [[c for d, s in SEEDS.items() for c in spread(d, a, s)] for a in ('prefix_t1', 'check_lead')]
def clock(): return [c for k in (1, 2) for c in spread(f'clock:{k}', CLOCK, (909,))]
def cost(model, data, arm): return dict(prefix_t1=8, prefix_t1_first12=12, prefix_t1_checked=8, lead=6, same06=20, twig=3, check_lead=.5)[arm]  # seconds, roughly; shares out the work


def check():
    Q = questions(); every = cells(); flat = [c for l in every for c in l]; n = collections.Counter(c[2] for c in flat); assert len(flat) == len(set(flat)) and n == dict(prefix_t1=2934, check_lead=2934) and len(clock()) == 384 and {s: len(Q[s]) for s in SIZE} == SIZE and len(Q['clock:1']) == 24
    assert saved().keys() == {(m, d, s, i) for m, d, a, s, i in every[1]} and all(len(t) == 8 for t in saved().values())
    if any(set(q) - {'set', 'id', 'question'} for d in Q.values() for q in d.values()): raise SystemExit('questions.jsonl holds more than questions')
    print(f'{len(trial()):6} ô  chạy thử trên câu phát triển')
    for t, l in zip(TITLES, every): print(f'{len(l):6} ô  {t}')
    print(f'{len(clock()):6} ô  đo giờ, và 8 lượt làm nóng máy'); return flat


if __name__ == '__main__': check()
