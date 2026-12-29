"""What PREREG_CONFIRM.md runs, in the form of lfcode/b200_plan.py. Plain Python, no GPU needed.
usage: python -m experiments.reach_dev.pool.confirm.plan [codes to leave out]      prints the size of every level"""
import hashlib, json, re, sys
from experiments.reach_dev.pool.lfcode import b200_plan as base

POOL = 'experiments/reach_dev/pool/'
COV, INF, NEWQ, NEWO = base.COV, base.INF, 'newq2rest', 'newopen'  # the two test sets of the paper; the 63 questions and the 60 open-ended prompts that were kept back
ONE, PART = 'popqa', 'parts'  # 200 questions of PopQA, each with one right answer; 39 new questions that name an opening for the answers
SENT = 'covsentence'  # the 95 test questions, answered in a full sentence
CUT = {'daedal_topp': 'daedal', 'tct_topp': 'tct', 'tlc_topp': 'tlc_off32', 'eoser_topp': 'eoser', 'taps_topp': 'taps'}  # a baseline with the top-p cut -> the arm of the main run
TAIL = 'Only provide the answer without explanation or punctuation.'  # how every question of CoverageQA ends
ASK = {  # confidence order (det_post) with another request after the question
    'ask_any': f'If several answers are correct, choose one of them at random. {TAIL}',
    'ask_rare': f'Choose a correct answer that few people would give. {TAIL}',
    'ask_list': 'Give five different correct answers, one per line, without explanation.'}  # a draft then gives one of its five answers, drawn at random
FRAME = 'One example is'  # in SENT the last sentence of a question is replaced by this request, so accepted answers part at the token after the frame
SAY = f'Answer in one full sentence that starts with "{FRAME}".'
HOT = ' '.join(f'{a}~{t}' for a in ('daedal_topp', 'tct_topp', 'tlc_topp') for t in ('t09', 't12'))
LEVELS = [  # code: title. The codes are those of PREREG_CONFIRM.md. N and D of that file were withdrawn before any run: every cell that is still to run uses a published question
    ('B1: DAEDAL, TCT, TLC với cùng mức cắt top-p, CoverageQA test', [(base.TWO, (COV,), 'daedal_topp tct_topp tlc_topp', (404, 505, 606))]),
    ('B2a: 63 câu hỏi để dành', [(base.TWO, (NEWQ,), 'openfirst det_post egi_paper daedal tlc_off32', (909, 1010))]),
    ('S: trả lời bằng cả câu, rút rộng ở token nào', [(base.TWO, (SENT,), 'lead hot0 hota', (404, 505))]),
    ('S2: trả lời bằng cả câu, các phương pháp', [(base.TWO, (SENT,), 'openfirst det_post egi_paper egi_check', (404,))]),
    ('F: token đầu theo luật gốc, rồi giải mã như thường, CoverageQA test', [(base.TWO, (COV,), 'fork', (404, 505))]),
    ('T: chọn token đầu sớm hay muộn, phần sau có thấy nó hay không, CoverageQA test', [(base.TWO, (COV,), 'blind1 seen32', (404, 505))]),
    ('M4: dặn trong prompt, CoverageQA test', [(base.TWO, (COV,), ' '.join(ASK), (404, 505))]),
    ('M5: 39 câu nêu sẵn phần mở đầu của đáp án', [(base.TWO, (PART,), 'lead hot0 hot1 hot2 hot3', (909, 1010))]),
    ('M6: DAEDAL, TCT, TLC có cắt top-p, nhiệt độ 0,9 và 1,2, CoverageQA test', [(base.TWO, (COV,), HOT, (404, 505))]),
    ('B1_ext: EOSER, TAPS với cùng mức cắt top-p, CoverageQA test', [(base.TWO, (COV,), 'eoser_topp taps_topp', (404, 505))]),
    ('M8: TLC với cùng mức cắt top-p, InfChat test', [(base.TWO, (INF,), 'tlc_topp', (404, 505))]),
    ('B2c: 60 prompt mở để dành', [(base.TWO, (NEWO,), 'openfirst det_post egi_paper tlc_off32', (909, 1010))]),
    ('M3: 200 câu chỉ có một đáp án đúng', [(base.TWO, (ONE,), 'openfirst det_post egi_paper daedal tlc_off32', (909,))])]
DONE = 'B1 B2a M3 M4 M5 M6 B1_ext M8 B2c'  # complete since 28 December 2026, 11,090 cells: locked, never started again. The archive of the rest does not hold the questions that only these levels use
SPEC = {}  # the sets that are read only when they are complete: for each its parts (arms, seeds), and each part is read by itself
for _, _parts in LEVELS:
    for _, (_data,), _arms, _seeds in _parts:
        if _data not in (COV, INF):
            SPEC.setdefault(_data, []).append((_arms.split(), _seeds))
CLOCK = (base.TWO, 'openfirst listonly', {'dev50': 12})  # the last step: one worker alone on the card
SECONDS = {  # one cell, one worker alone on the B200, mean of the two models: short answers, open-ended text. The cut is counted as a tenth more
    'openfirst': (7.3, 13.), 'det_post': (3.6, 11.6), 'egi_paper': (2.3, 5.5), 'tlc_off32': (1.7, 3.9), 'daedal': (1., 18.9), 'tct': (.7, 6.2), 'taps': (1.9, 6.3), 'eoser': (3., 6.1), 'egi_check': (6., 13.), 'seen32': (7.2, 23.)}


def lines(path):
    return [json.loads(l) for l in open(path, encoding='utf8') if l.strip()]


def cost(model, data, arm):
    a = arm.partition('~')[0]
    return SECONDS.get(CUT.get(a, a), SECONDS['det_post'])[data in (INF, NEWO, 'infchat')] * (1.1 if a in CUT else 1.)


def code(title):
    return title.partition(':')[0]


def install(skip='', done=DONE):
    """puts this plan in the place of the one of lfcode/b200_plan.py: two models, the levels that are still to run. skip: codes of more levels to leave out, for example 'T'.
    done='' brings the finished levels back, for the tests and for a table of everything"""
    out, done = ({c.lower() for c in re.split(r'[\s,]+', x) if c} for x in (skip, done))
    known = {code(title).lower() for title, _ in LEVELS}
    if out - known:
        raise SystemExit(f'SKIP có mã lạ: {", ".join(sorted(out - known))}. Các mã: {", ".join(code(title) for title, _ in LEVELS if code(title).lower() not in done)}')
    ids = base.ids
    own = {NEWQ: lambda: sorted((r['id'] for r in lines(POOL + 'newq2/newq2.jsonl')), key=lambda i: hashlib.sha256(i.encode()).hexdigest())[120:],  # as in run_night.load
           NEWO: lambda: [r['id'] for r in lines(POOL + 'newopen/newopen.jsonl')],
           ONE: lambda: [r['id'] for r in lines('data/frozen/popqa_stratified.jsonl')],
           PART: lambda: [r['id'] for r in lines(POOL + 'confirm/parts.jsonl')], SENT: lambda: ids(COV)}
    base.ids = lambda data: own[data]() if data in own else ids(data)
    base.cost = cost
    base.MODELS = {m: base.MODELS[m] for m in base.TWO}
    base.LEVELS, base.TIMED = [x for x in LEVELS if code(x[0]).lower() not in out | done], CLOCK
    method = [code(title) for title, parts in LEVELS if code(title).lower() not in done and any('openfirst' in arms.split() for _, _, arms, _ in parts)]
    if out.issuperset(c.lower() for c in method):
        raise SystemExit(f'SKIP phải chừa lại ít nhất một mức có OpenFirst ({", ".join(method)}), bước tự kiểm cần nó.')


if __name__ == '__main__':
    install(' '.join(sys.argv[1:]))
    whole = 0.
    for (title, _), c in zip(base.LEVELS, base.cells()):
        t = sum(base.cost(*x[:3]) for x in c) / 60 / 3.2  # seven workers did 3.2 times the work of one
        whole += t
        print(f'{len(c):6d} ô  {t:5.0f} phút, cộng dồn {whole:4.0f}  {title}')
    print(f'{sum(map(len, base.cells()))} ô, chưa kể nạp mô hình, tự kiểm và bước đo thời gian')
