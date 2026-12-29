"""What PREREG_POSITION.md runs, in the form of lfcode/b200_plan.py. Plain Python, no GPU needed.
usage: python -m experiments.reach_dev.pool.position.plan      prints the size of every level"""
import json
from experiments.reach_dev.pool.lfcode import b200_plan as base

FORTY, COV = 'shared_prefix', base.COV  # the partner's forty questions, unchanged; the 95 test questions
FILE = 'experiments/reach_dev/pool/supplement_3090/data/shared_prefix_40.jsonl'
LEVELS = [
    ('Đáp án tách nhau ở đâu thì làm phẳng ở đó: 40 câu', [(base.TWO, (FORTY,), 'lead hot0 hot1 hot2 hot3 openfirst det_post egi_paper egi_check', (909, 1010))]),
    ('Cùng bộ tự chấm, đặt ở ô có entropy cao nhất', [(base.TWO, (COV,), 'egi_check', (404, 505, 606, 707, 808))]),
    ('Ghi token đầu ở bước 28, 30, 31', [(base.TWO, (COV,), 'when28 when30 when31', (404, 505))])]


def install():
    """puts this plan in the place of the one of lfcode/b200_plan.py: two models, three levels, no timing step"""
    ids = base.ids
    base.ids = lambda data: [json.loads(l)['id'] for l in open(FILE)] if data == FORTY else ids(data)
    base.MODELS = {m: base.MODELS[m] for m in base.TWO}
    base.LEVELS, base.TIMED = LEVELS, ((), '', {})


if __name__ == '__main__':
    install()
    for (title, _), c in zip(LEVELS, base.cells()):
        print(f'{len(c):6d} ô  {sum(base.cost(*x[:3]) for x in c) / 3600:5.1f} giờ một card A30  {title}')
