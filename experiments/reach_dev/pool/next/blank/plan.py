"""The cells that no run has written yet: SRD on the 496 QAMPARI questions, and TWIG on Infinity-Chat with the two Base models. python -m experiments.reach_dev.pool.next.blank.plan      checks the plan and prints its size"""
from experiments.reach_dev.pool.next.final.plan import MODELS as ALL, questions, spread
from experiments.reach_dev.pool.next.unified.plan import FIVE
CHAT, BASE = ('llada', 'dream'), ('dream_base', 'llada_base')
TWO, OURS = CHAT + BASE, ('twig',)  # TWO: the models that have to finish
MODELS, SEEDS = {m: ALL[m] for m in TWO}, dict(inftest=FIVE)
LEVELS = [('TWIG, câu dài, mô hình Base', [(BASE, 'inftest', 'twig', (0,))]), ('SRD, 496 câu QAMPARI', [(CHAT, 'q', 'srd', (909,))])]  # SRD is greedy: one seed, as on CoverageQA
seeds = lambda data, seed: SEEDS[data] if seed == 0 else (seed,)
def cells(): return [[c for part in parts for c in spread(*part)] for _, parts in LEVELS]
def smoke(): return list({c[:3]: c for level in cells() for c in reversed(level)}.values())
def cost(model, data, arm): return 25 if arm == 'twig' else .3


def check():
    flat = [c for l in cells() for c in l]; assert len(flat) == len(set(flat)) == 1092
    if any({'answers', 'gold', 'category'} & set(q) for d in questions().values() for q in d.values()): raise SystemExit('questions.jsonl holds accepted answers')
    for (title, _), l in zip(LEVELS, cells()): print(f'{len(l):6} ô  {title}')
    return flat


if __name__ == '__main__': check()
