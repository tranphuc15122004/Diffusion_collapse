"""What runs, in which order. python -m experiments.reach_dev.pool.next.unified.plan      checks the plan and prints its size"""
import collections
from experiments.reach_dev.pool.next.final import plan as before
from experiments.reach_dev.pool.next.final.plan import MODELS, TWO, questions, spread
FIVE, OURS = (404, 505, 606, 707, 808), ('twig', 'only_p', 'only_odds', 'rows32', 'rows64', 'tree_sure', 'tree_step', 'tree_n90', 'tree_n99', 'no_tree')
SEEDS = dict(covtest=FIVE, q=(909, 1010), simple=(909, 1010), shared=(909, 1010), popqa=(909, 1010), sentence=(505, 606), inftest=FIVE, clock=(909,))  # the seeds of the other methods. One cell of ours writes the drafts of all of them
BASE = ('dream_base', 'llada_base')
NEW = [('TWIG thống nhất, mọi tập', [(TWO, 'covtest q', 'twig', (0,)), (TWO, 'inftest', 'twig', (0,)), (TWO, 'simple shared popqa sentence', 'twig', (0,)), (TWO, 'qp', 'twig', (909,)), (TWO, 'pairs', 'twig', (1201, 1301))]),
       ('bỏ từng phần của TWIG', [(TWO, 'covtest q', 'only_p only_odds rows32 rows64', (0,))]),
       ('dựng cây cách khác', [(TWO, 'covtest q', 'no_tree tree_sure tree_step tree_n90 tree_n99', (0,))]),
       ('TWIG ở mô hình khác', [(BASE, 'covtest', 'twig', (0,)), (('sdar', 'qwen', 'llama'), 'covtest q', 'twig', (0,)), (('mini',), 'covtest', 'twig', (0,))])]
GONE = ('tree', 'controls', 'sample')  # the version before of TWIG and its controls: not run, not copied, not scored
OLD = [(t, [(m, d, ' '.join(a for a in arms.split() if a not in GONE), s) for m, d, arms, s in parts]) for t, parts in before.LEVELS]
LEVELS = NEW + [(t, [p for p in parts if p[2]]) for t, parts in OLD]
RIVALS = 'openfirst egi_paper det_post daedal tlc_off32 tct eoser taps srd'
CLOCK = [(TWO, 'clock', 'twig', (0,)), (TWO, 'clock', RIVALS + ' egi_check', (909,)), (TWO, 'clocklong', 'twig', (0,)), (TWO, 'clocklong', RIVALS, (909,))]  # every method in one session, one seed; the other methods with the code of their results
seeds = lambda data, seed: SEEDS.get(data, (909,)) if seed == 0 else (seed,)


def cells():
    seen, out = set(), []
    for _, parts in LEVELS: out.append([c for part in parts for c in spread(*part) if c not in seen and not seen.add(c)])
    return out


def smoke(): return list({c[:3]: c for level in cells() for c in reversed(level)}.values())
def cost(model, data, arm): return (4 if data == 'inftest' else 1) * dict(twig=3, only_p=9, only_odds=2, rows32=2, rows64=2, tree_sure=5, tree_step=14, tree_n90=3, tree_n99=4, no_tree=5).get(arm, 0) or before.cost(model, data, arm)
def clock(): return [c for part in CLOCK for c in spread(*part)]


def check():
    every, n = cells(), questions(); flat = [c for l in every for c in l]; assert len(flat) == len(set(flat))
    if any({'answers', 'gold', 'category'} & set(q) for d in n.values() for q in d.values()): raise SystemExit('questions.jsonl holds accepted answers')
    for (title, _), l in zip(LEVELS, every): print(f'{len(l):6} ô  {title}')
    print(f'{len(flat):6} ô, trong đó {sum(c[2] in OURS for c in flat)} ô TWIG mới; {len(clock())} ô đo giờ. Ô nào lượt cũ (b200_cuoi) đã chạy thì được chép sang.'); return flat


if __name__ == '__main__': check()
