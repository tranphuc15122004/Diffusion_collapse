"""Additions to the arms of confirm/arms.py for PREREG_QAMPARI.md: the two sets of QAMPARI, the authors' way of scoring, and one arm. Every other arm is used as it is.

own      hot0 with the broad draw in another cell: the one in which the accepted answers of the question part, in the tokens of the model that writes (position/arms.py). It reads the accepted answers to find the cell, so it is a diagnosis and no method.
Every row of the two sets holds `groups` by the authors' exact match, `usual` by the scorer of CoverageQA, and for the shared openings the places where accepted answers part."""
from collections import Counter
from experiments.reach_dev.pool.qampari.joint import FIRST
from experiments.reach_dev.pool.confirm import arms as confirm
from experiments.reach_dev.pool.lfcode import b200_arms, run_night
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.position.arms import parting, place
from experiments.reach_dev.pool.qampari.plan import ASK, SHARED, SIMPLE, questions
from experiments.reach_dev.pool.qampari.questions import plain

REACH = 16  # cells that `lead` writes one by one from the left


def exact(text, item):
    """the accepted answer that has the text as one of its names, or None"""
    said = plain(text or '')
    return next((k for k, names in enumerate(item['answers']) if said and said in map(plain, names)), None)


def install():
    confirm.install()
    run.SIZE.update({SIMPLE: (64, 32), SHARED: (64, 32)})
    b200_arms.HOT.update({f'hot{j}': j for j in range(REACH)})
    load, whole = run_night.load, b200_arms.generate
    run_night.load = lambda data: [dict(r, question=f"{r['question']} {ASK}", dataset='coverageqa', split=r['part']) for r in questions(data)] if data in (SIMPLE, SHARED) else load(data)

    def cell(kit, item, seed, arm, data):
        pairs = parting(kit.tok, item['answers']) if arm == 'own' or data == SHARED else None
        row = whole(kit, item, seed, f'hot{min(place(pairs), REACH) - 1}' if arm == 'own' else arm, data)
        if data in (SIMPLE, SHARED):
            row.update(usual=row['groups'], groups=[exact(x, item) for x in row['texts']])
        if data == SHARED:
            b = place(pairs)
            if (b == 1) != (item['id'] in FIRST):
                raise RuntimeError('QAMPARI tokenizer mismatch for ' + item['id'])
            row['parting'] = pairs
            # The modal reference prefix, with first appearance breaking ties.
            prefixes = Counter(tuple(kit.tok(g[0], add_special_tokens=False)['input_ids'][:b-1])
                               for g in item['answers'])
            prefix = prefixes.most_common(1)[0][0]
            row['reference_prefix'] = list(prefix)
            row['prefix_hits'] = [len(prefix)==b-1 and tuple(x[:b-1])==prefix for x in row['ids']]
        return dict(row, arm=arm)
    b200_arms.generate = cell
