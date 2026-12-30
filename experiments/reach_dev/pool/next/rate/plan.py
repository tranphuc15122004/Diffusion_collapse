"""Two jobs. (1) Two published open judges rate the long drafts that are already there: plan and texts only, no word on which method wrote which text. (2) The second seed of three samplers on the 496 QAMPARI questions.
python -m experiments.reach_dev.pool.next.rate.plan      checks the plan and prints its size"""
import functools, json
from experiments.reach_dev.pool.next.final import plan as before
CHAT = ('llada', 'dream')
JUDGES = dict(skywork=('Skywork/Skywork-Reward-V2-Llama-3.1-8B', 'cba2f842f3f1af2f1b2f0d35e794d789976390c5', 'judge'), prometheus=('prometheus-eval/prometheus-7b-v2.0', '66ffb1fc20beebfb60a3964a957d9011723116c5', 'judge'))
MODELS = {**{m: before.MODELS[m] for m in CHAT}, **JUDGES}; TWO = tuple(MODELS)  # TWO: the models that have to finish
BATCH = 32
TITLES = ('EOSER, TAPS, TCT: seed thứ hai trên 496 câu QAMPARI', 'Skywork-Reward-V2 chấm câu trả lời dài', 'Prometheus 2 chấm câu trả lời dài')


@functools.cache
def texts(): return [json.loads(l) for l in open('texts.jsonl', encoding='utf-8')]


@functools.cache
def questions():
    """as final/plan.py, and the batches of texts as a set of their own. The file is sorted by length, so a batch needs little padding"""
    T = texts(); return {**before.questions(), 'texts': {f'b{k // BATCH:04d}': T[k:k + BATCH] for k in range(0, len(T), BATCH)}}


seeds = lambda data, seed: (seed,)
def cells(): return [before.spread(CHAT, 'q', 'eoser taps tct', (1010,)), *([(j, 'texts', 'rate', 0, b) for b in questions()['texts']] for j in JUDGES)]
def smoke(): return list({c[:3]: c for level in cells() for c in reversed(level)}.values())
def cost(model, data, arm): return dict(skywork=1, prometheus=12).get(model) or dict(eoser=1.4, taps=.7, tct=.4)[arm]  # seconds, roughly; shares out the work


def check():
    T = texts(); flat = [c for l in cells() for c in l]; assert len(flat) == len(set(flat)) == 2976 + 2 * len(questions()['texts'])
    assert all(set(t) == {'id', 'query', 'text'} for t in T) and len({t['id'] for t in T}) == len({(t['query'], t['text']) for t in T}) == len(T)
    if any({'answers', 'gold', 'category'} & set(q) for d in before.questions().values() for q in d.values()): raise SystemExit('questions.jsonl holds accepted answers')
    for t, l in zip(TITLES, cells()): print(f'{len(l):6} ô  {t}')
    print(f'{len(T):6} văn bản khác nhau, mỗi ô chấm {BATCH} văn bản'); return flat


LEVELS = [(t, None) for t in TITLES]
if __name__ == '__main__': check()
