"""Checks the predictions of PREDICT_ABLATION.md against the real runs. Two readings: the recorded one (a prediction is right when it lies inside the 95% interval of the real value, bootstrap over questions, mean of the two seeds), and a stricter one added afterwards (predicted minus real, paired by question, so the differences between questions drop out).
usage: python -m experiments.reach_dev.pool.lfcode.predict_check folder [out.md]"""
import collections, gzip, json, sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.lfcode import paper_tables as pt, run_night
from experiments.reach_dev.pool.lfcode.night_tables import interval
from src.metrics.knowledge import match_coverageqa_group

SAID = {'openfirst': dict(llada=(63.80, 1.89), dream=(67.98, 2.25)), 'beta0': dict(llada=(47.1, 2.32), dream=(43.2, 2.48)), 'nocheck': dict(llada=(56.0, 1.82), dream=(54.0, 1.97)), 'lead': dict(llada=(59.2, 1.45), dream=(59.0, 1.55))}
LAW = {'openfirst': ('làm phẳng và tự chấm', lambda p, w: w), 'beta0': ('làm phẳng, bỏ tự chấm', lambda p, w: p ** .25), 'nocheck': ('luật gốc, T = 1', lambda p, w: p), 'lead': ('luật gốc, T = 0,6', lambda p, w: p ** (1 / .6))}
TITLE = dict(llada='LLaDA', dream='Dream')
vn = lambda x, d, s='': f'{round(x, d) + 0.:{s}.{d}f}'.replace('.', ',').replace('-', '−')


def guesses(folder):
    """per model and arm: question -> (accuracy, right groups in eight drafts) that the opening table gives; a question whose answer was decided by one option has that option only"""
    gold, out = {r['id']: r for r in run_night.load('covtest')}, collections.defaultdict(dict)
    for t in map(json.loads, filter(str.strip, gzip.open(Path(folder) / 'first_tables.jsonl.gz', 'rt'))):
        if t['data'] != 'covtest' or t['arm'] != 'openfirst' or not t.get('said'): continue
        q = gold[t['id']]; g = [match_coverageqa_group(s.strip(), q['answers'], q.get('category')) if s.strip() else None for s in t['said']]
        for arm, (_, law) in LAW.items():
            v = law(np.array(t['p'], float), np.array(t['w'], float)); pi = collections.defaultdict(float)
            for x, y in zip(g, v / v.sum()): pi[x] += y
            pi.pop(None, None); out[t['model'], arm][t['id']] = 100 * sum(pi.values()), sum(1 - (1 - y) ** 8 for y in pi.values())
    return out


def main(folder, out=None):
    C, P = pt.load(folder)[1], guesses(folder); lines, right, close, done, miss = ['| Bản | Luật của token đầu | Mô hình | Đại lượng | Dự đoán đã ghi | Thật [khoảng 95%] | Trong khoảng | Dự đoán trừ thật, theo từng câu |', '|---|---|---|---|---|---|---|---|'], 0, 0, 0, collections.defaultdict(list)
    for arm, by in SAID.items():
        for m, said in by.items():
            for j, (guess, (k, name, d)) in enumerate(zip(said, (('acc', 'Acc', 1), ('groups', 'số đáp án', 2)))):
                cells, mine = C[m].get(arm) or {}, P[m, arm]; head = f'| `{arm}` | {LAW[arm][0]} | {TITLE[m]} | {name} | {vn(guess, d)} |'
                again = float(np.mean([x[j] for x in mine.values()])); assert len(mine) == 95 and abs(again - guess) < (.06 if j == 0 else .006), (arm, m, k, len(mine), again, guess)  # the recorded numbers come out of the same table; they had been rounded twice
                if len(cells) < 95: lines.append(f'{head} chưa đủ ô ({len(cells)}/95) | – | – |'); continue
                ids = sorted(cells); real = np.array([np.mean([x[k] for x in cells[i]]) for i in ids]); mid, lo, hi = interval(real); ok = lo <= guess <= hi; gap = interval(np.array([mine[i][j] for i in ids]) - real); near = gap[1] <= 0 <= gap[2]
                if arm != 'openfirst': done += 1; right += ok; close += near; miss[k].append(abs(gap[0]))
                lines.append(f"{head} {vn(mid, d)} [{vn(lo, d)}; {vn(hi, d)}] | {'có' if ok else '**không**'} | {'' if near else '**'}{vn(gap[0], d, '+')} [{vn(gap[1], d, '+')}; {vn(gap[2], d, '+')}]{'' if near else '**'} |")
    lines += ['', f'Không kể `openfirst` (đã chạy trước khi ghi dự đoán): {right} trên {done} ô nằm trong khoảng; {close} trên {done} ô không lệch rõ khi so theo từng câu.' + (f" Lệch trung bình {vn(np.mean(miss['acc']), 1)} điểm Acc và {vn(np.mean(miss['groups']), 2)} đáp án." if done else ''), '', 'In đậm: khoảng của độ lệch không chứa 0, tức dự đoán lệch thật.']
    text = '\n'.join(lines) + '\n'; print(text)
    if out: Path(out).write_text(text)


if __name__ == '__main__':
    main(*sys.argv[1:])
