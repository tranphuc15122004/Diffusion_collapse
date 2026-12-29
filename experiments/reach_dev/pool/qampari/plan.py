"""What PREREG_QAMPARI.md runs, in the form of lfcode/b200_plan.py. Plain Python, no GPU needed.
usage: python -m experiments.reach_dev.pool.qampari.plan [codes to leave out]      prints the size of every level"""
import re, sys
from experiments.reach_dev.pool.confirm.plan import TAIL, code, cost, lines
from experiments.reach_dev.pool.lfcode import b200_plan as base

SIMPLE, SHARED = 'qampari', 'qampari_shared'  # the 500 simple test questions; the 86 questions whose accepted answers share their opening
FILE = 'experiments/reach_dev/pool/qampari/questions.jsonl'  # written by questions.py from the released files
ASK = f'Give only one answer. {TAIL}'  # follows every question
LEVELS = [
    ('Q2: 86 câu QAMPARI có đáp án chung phần mở đầu', [(base.TWO, (SHARED,), 'lead hot0 own', (909, 1010)), (base.TWO, (SHARED,), 'openfirst det_post', (909,))]),
    ('Q1: 500 câu đơn của QAMPARI test', [(base.TWO, (SIMPLE,), 'openfirst det_post egi_paper daedal tlc_off32', (909,))])]
SPEC = {}  # for each set its parts (arms, seeds)
for _, _parts in LEVELS:
    for _, (_data,), _arms, _seeds in _parts:
        SPEC.setdefault(_data, []).append((_arms.split(), _seeds))


def questions(data):
    return [r for r in lines(FILE) if r['simple' if data == SIMPLE else 'shared']]


def install(skip=''):
    """puts this plan in the place of the one of lfcode/b200_plan.py: two models, two levels, no timing step. skip: a level to leave out, 'Q1' or 'Q2'"""
    out, known = {c.upper() for c in re.split(r'[\s,]+', skip) if c}, {code(t) for t, _ in LEVELS}
    if out - known or out == known:
        raise SystemExit(f"SKIP chỉ nhận một trong các mã: {', '.join(sorted(known))}")
    ids = base.ids
    base.ids = lambda data: [r['id'] for r in questions(data)] if data in (SIMPLE, SHARED) else ids(data)
    base.cost, base.MODELS = cost, {m: base.MODELS[m] for m in base.TWO}
    base.LEVELS, base.TIMED = [x for x in LEVELS if code(x[0]) not in out], ((), '', {})


if __name__ == '__main__':
    install(' '.join(sys.argv[1:]))
    for (title, _), c in zip(base.LEVELS, base.cells()):
        print(f'{len(c):6d} ô  {sum(base.cost(*x[:3]) for x in c) / 60 / 3.4:4.0f} phút  {title}')  # six workers did 3.4 times the work of one on 28 December
    print(f'{sum(map(len, base.cells()))} ô, chưa kể nạp mô hình và tự kiểm')
