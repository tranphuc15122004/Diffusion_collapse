"""What PREREG_B200.md runs, in order: models, data, arms, seeds. Plain Python, no GPU needed.
usage: python -m experiments.reach_dev.pool.lfcode.b200_plan          prints the size of every level"""
import json
from pathlib import Path

CHAT, PLAIN = 'chat_template', 'unified_fewshot'
MODELS = {  # Hugging Face name, revision, prompt
    'llada': ('GSAI-ML/LLaDA-8B-Instruct', '08b83a6feb34df1a6011b80c3c00c7563e963b07', CHAT),
    'dream': ('Dream-org/Dream-v0-Instruct-7B', '05334cb9faaf763692dcf9d8737c642be2b2a6ae', CHAT),
    'dream_base': ('Dream-org/Dream-v0-Base-7B', '6572adb5535263e4d1a337b56942ba48b6dee2a9', PLAIN),
    'qwen_base': ('Qwen/Qwen2.5-7B', 'd149729398750b98c0af14eb82c78cfe92750796', PLAIN),
    'qwen': ('Qwen/Qwen2.5-7B-Instruct', 'a09a35458c702b33eeacc393d103063234e8bc28', CHAT),
    'llada_base': ('GSAI-ML/LLaDA-8B-Base', '0f2787f2d87eac5eed8a087d5ecd24277e6255b2', PLAIN),
    'llama_base': ('meta-llama/Llama-3.1-8B', 'd04e592bb4f6aa9cfee91e2e20afa771667e1d4b', PLAIN),
    'llama': ('meta-llama/Llama-3.1-8B-Instruct', '0e9e39f249a16976918f6564b8830bc894c89659', CHAT)}
SCORER = ('BAAI/bge-m3', '5617a9f61b028005a4858fdac845db406aefb181')
TWO, LEFT = ('llada', 'dream'), ('qwen', 'qwen_base', 'llama', 'llama_base')
COV, INF = 'covtest', 'inftest'
TEN = 'openfirst det_post egi_paper tlc_off32 daedal tct taps eoser m3 lfstart2'  # with srd: the eleven of the main table. srd is deterministic, one seed
PARTS = 'beta0 nocheck lead opendet'
LEVELS = [  # title, [(models, data, arms, seeds)]
    ('Bảng chính seed 606, và các ô baseline còn thiếu', [
        (TWO, (COV, INF), TEN + ' srd', (606,)), (TWO, (COV,), 'tct taps eoser', (404, 505)), (('dream',), (COV,), 'tlc_off32', (404, 505)), (TWO, (INF,), 'det_post tlc_off32 daedal tct taps eoser', (404, 505))]),
    ('Dream Base, hai seed', [(('dream_base',), (COV, INF), TEN + ' srd', (404,)), (('dream_base',), (COV, INF), TEN, (505,))]),
    ('Bảng chính, seed 707 và 808', [(TWO, (COV, INF), TEN, (707, 808))]),
    ('Bỏ từng phần, và vì sao là token đầu', [
        (TWO, (COV,), PARTS, (606, 707, 808)), (('dream_base',), (COV,), PARTS, (404, 505)), (TWO, (INF,), 'nocheck lead opendet', (404, 505)),
        (TWO, (COV,), 'when1 when4 when8 when16 when24 when32 hot0 hot1 hot2 hot3', (404, 505))]),
    ('Mô hình sinh từ trái sang phải', [(LEFT, (COV, INF), 'ar06 ar10', (404, 505, 606, 707, 808))]),
    ('Dream Base, thêm ba seed', [(('dream_base',), (COV, INF), TEN, (606, 707, 808))]),
    ('Câu ngắn, và baseline với gấp đôi số bước', [(TWO, ('short',), TEN + ' srd', (101,)), (TWO, ('short',), TEN, (202,)), (TWO, (COV,), 'det_post~s64 egi_paper~s64 tlc_off32~s64 lfstart2~s64', (404, 505))]),
    ('Đường đánh đổi khi đổi nhiệt độ', [
        (TWO, (COV,), ' '.join(f'{a}~{t}' for t in ('t09', 't12', 't15') for a in ('det_post', 'tlc_off32', 'lfstart2')) + ' egi_i15 egi_i30 of_p1 of_p5 of_h2 of_h8', (404, 505))]),
    ('LLaDA Base, và câu dev của hai bản Base', [
        (('llada_base',), (COV, INF), TEN + ' srd', (404,)), (('llada_base',), (COV, INF), TEN, (505,)), (('dream_base', 'llada_base'), ('dev50',), 'openfirst beta0 lfstart2 det_post egi_paper tlc_off32 daedal', (1,))])]
TIMED = (TWO, TEN + ' srd', {'dev50': 12, 'infchat': 4})  # the last step: one worker alone on the card


def ids(data):
    S = json.loads(Path('configs/split_manifest.json').read_text())['splits']
    if data == 'short':
        return [json.loads(l)['id'] for l in open('data/short_answer_suite.jsonl') if l.strip()]
    name = 'coverageqa' if data in (COV, 'dev50') else 'infinity_chat100'
    return S[name]['test_unseen'] if data in (COV, INF) else S[name]['dev_touched'] + S[name]['val_unseen']


def cells():
    """one list for each level: (model, data, arm, seed, id), all arms of a question together"""
    out = []
    for _, parts in LEVELS:
        out.append(list(dict.fromkeys((m, d, a, s, i) for models, data, arms, seeds in parts for s in seeds for d in data for i in ids(d) for a in arms.split() for m in models)))
    return out


def cost(model, data, arm):
    """rough seconds on an A30, only used to share the work and to guess when it ends"""
    s = 20. if data in (INF, 'infchat') else 6.
    if model in LEFT:
        return s / 5
    return s * (2 if arm.endswith('~s64') else .4 if arm in ('daedal', 'srd') else 1)


if __name__ == '__main__':
    for (title, _), c in zip(LEVELS, cells()):
        print(f'{len(c):6d} ô  {sum(cost(*x[:3]) for x in c) / 3600:5.1f} giờ A30  {title}')
