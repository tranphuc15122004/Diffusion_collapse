"""What runs, in which order and on which card. The cells of scout_batch are taken as they are; LLaDA2.0-mini is added. No GPU needed.
Card 1 runs LLaDA and LLaDA2.0-mini, card 2 runs Dream, so no card loads a model it does not need and neither waits for the other.

python -m experiments.reach_dev.pool.scout_run.order   checks that nothing is missing and nothing runs twice"""
import re
from experiments.reach_dev.pool.scout_batch import plan

MINI = 'llada2_mini'
REPO = ('inclusionAI/LLaDA2.0-mini', 'dad945cac317da394b390f82c7b40691d8a881ed', 'chat_template')  # 32.5 GB
CODE = 'b9cac6e6f46473ed6aa5785ac57c1931ae8a68499b1149cf9e5c39b12015f47f'  # SHA-256 of its modeling_llada2_moe.py; versions before 9 February 2026 treat the attention mask differently
MINI_ARMS, MINI_SEEDS = ('llada2_det', 'llada2_ord20', 'llada2_openfirst'), (404, 505)
CARDS = {'1': ('llada', MINI), '2': ('dream',), '': ('llada', 'dream', MINI)}  # '': everything on one card
FIRST = ('P-A', 'P-Q', 'R')
ORDER = [('E', 1201), ('A', 1201), ('B', 1201), ('F', None), ('T', None), ('Q', 1201), ('E', 1301)]  # None: every seed. C (timing) follows, alone on the card
EXTRA = [('A', 1301), ('B', 1301), ('Q', 1301), ('A', 1409), ('B', 1409)]  # more seeds, after everything else; package 2 may take the card before them


def part(out):
    """ket_qua_1 -> '1', ket_qua_2 -> '2', any other folder -> '' """
    return m[1] if (m := re.search(r'_([12])$', str(out))) else ''


def cells(level, card='', seed=None):
    return [c for c in plan.cells(level) if c[0] in CARDS[card] and seed in (None, c[3])]


def mini(card=''):
    return [(MINI, 'covtest', a, s, i) for s in MINI_SEEDS for i in plan.base.ids('covtest') for a in MINI_ARMS] if MINI in CARDS[card] else []


def smoke(card=''):
    """the first cell of every arm on every model: a broken arm shows within minutes. They belong to the plan and are not run again"""
    seen = {}
    for level in plan.SIZES:
        if level != 'C':
            for c in cells(level, card):
                seen.setdefault(c[:3], c)
    return list(seen.values())


def sparse(pilot, level):
    """fewer than 4 of the 40 pilot questions have two right drafts in both arms, on every model of this card"""
    hits = [int(n) for n in re.findall(rf'^{level} \w+ m>=2 (\d+)/40', pilot, re.M)]
    return bool(hits) and max(hits) < 4


def arrange(pilot, blocks=ORDER):
    """levels whose pilot has too few right drafts go to the end; the rest keeps its order"""
    last = ({'A', 'B'} if sparse(pilot, 'P-A') else set()) | ({'Q'} if sparse(pilot, 'P-Q') else set())
    return [b for b in blocks if b[0] not in last] + [b for b in blocks if b[0] in last]


def check():
    plan.check()
    want = [c for k in plan.SIZES for c in plan.cells(k)]
    todo = lambda card: [c for k in FIRST for c in cells(k, card)] + [c for k, s in ORDER + EXTRA for c in cells(k, card, s)] + cells('C', card) + mini(card)
    one, two, both = todo('1'), todo('2'), todo('')
    assert len(one + two) == len(set(one + two)) == len(both) and set(one + two) == set(both) == set(want) | set(mini())
    assert len(set(mini())) == len(mini()) == 3 * 2 * 95 and set(smoke('1')) | set(smoke('2')) == set(smoke()) < set(want)
    print(f'Card 1: {len(one)} jobs ({", ".join(CARDS["1"])}) | card 2: {len(two)} jobs ({", ".join(CARDS["2"])})')
    print(f'First the {len(smoke())} arms once each, then', ' '.join(FIRST), '| LLaDA2.0-mini |', ' '.join(f'{k}{s or ""}' for k, s in ORDER), '| C |', ' '.join(f'{k}{s}' for k, s in EXTRA))


if __name__ == '__main__':
    check()
