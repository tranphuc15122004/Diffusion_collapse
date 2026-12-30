"""Two controls (PREREG.md). lead: what TWIG uses to write on, from an empty canvas. egi_lead: the first token of EGI, then what TWIG uses to write on.
python -m experiments.reach_dev.pool.next.control.plan      checks the plan and prints its size"""
from experiments.reach_dev.pool.next.final import plan as before
TWO = ('llada', 'dream'); MODELS = {m: before.MODELS[m] for m in TWO}
questions, spread = before.questions, before.spread
LEVELS = [  # the seeds 404 and 505 of lead on inftest are there since 26 December
    ('câu dài: EGI + viết tiếp', [(TWO, 'inftest', 'egi_lead', (404, 505, 606, 707, 808))]),
    ('câu dài: Prefix, ba seed còn thiếu', [(TWO, 'inftest', 'lead', (606, 707, 808))]),
    ('496 câu QAMPARI: Prefix', [(TWO, 'q', 'lead', (909, 1010))])]
SIZES = (500, 300, 1984)


seeds = lambda data, seed: (seed,)
def cells(): return [[c for part in parts for c in spread(*part)] for _, parts in LEVELS]
def smoke(): return list({c[:3]: c for level in cells() for c in reversed(level)}.values())
def cost(model, data, arm): return 42 if data == 'inftest' else 13  # seconds, with seven programs on the card; shares out the work


def check():
    every = cells(); flat = [c for l in every for c in l]; assert len(flat) == len(set(flat)) and tuple(map(len, every)) == SIZES, [len(l) for l in every]
    if any({'answers', 'gold', 'category'} & set(q) for d in questions().values() for q in d.values()): raise SystemExit('questions.jsonl holds accepted answers')
    for (title, _), l in zip(LEVELS, every): print(f'{len(l):6} ô  {title}')
    return flat


if __name__ == '__main__': check()
