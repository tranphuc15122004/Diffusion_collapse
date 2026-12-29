"""The table of LLaDA2.0-mini, read by PREREG_MINI.md. Counts from the marks in the cells and once more from the texts.
usage, at the root of the repository: python -m experiments.reach_dev.pool.llada2_mini.bang [cells.jsonl(.gz) ...]     writes KET_QUA_MINI.md next to this file; several files are joined, each cell counts once"""
import collections, glob, gzip, json, sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.scout_batch.report import gap
from src.metrics.knowledge import match_coverageqa_group

HERE = Path(__file__).resolve().parent
ARMS = {'llada2_det': 'Det', 'llada2_ord20': 'ord20', 'llada2_openfirst': 'OpenFirst'}
RUNS = 'experiments/reach_dev/colab_runs/llada2_mini_20261229/*/cells.jsonl.gz'
FIRST = {'llada2_det': (66.89, 7.08, .83, 256, 64.57), 'llada2_ord20': (67.02, 8.70, .99, 256, 65.53), 'llada2_openfirst': (67.15, 8.94, 1.34, 286.8, 108.61)}  # the partner's report, 94 questions


def main(files):
    cells = {}
    for f in files:
        with (gzip.open if f.endswith('.gz') else open)(f, 'rt', encoding='utf-8') as h:
            for l in h:
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                cells[r['arm'], r['seed'], r['id']] = r
    gold = {r['id']: r for r in map(json.loads, open('data/frozen/coverageqa.jsonl', encoding='utf-8'))}
    seeds, other, drafts = sorted({k[1] for k in cells}), 0, 0
    for r in cells.values():
        again = [match_coverageqa_group(t, gold[r['id']]['answers'], gold[r['id']].get('category')) if t else None for t in r['texts']]
        other, drafts = other + sum(a != b for a, b in zip(again, r['groups'])), drafts + len(again)
    acc = lambda g: 100 * np.mean([x is not None for x in g])
    ans = lambda g: len({x for x in g if x is not None})
    text = ['# LLaDA2.0-mini trên CoverageQA test', '', f'{len(cells)} ô. Chấm lại từ văn bản: {other} trong {drafts} bản nháp khác điểm lưu trong ô.', '',
            '| Lượt | Bản | Câu | Acc (%) | Recall@8 (%) | #Ans | Chuỗi mỗi câu | Giây mỗi câu |', '|---|---|---:|---:|---:|---:|---:|---:|']
    text += [f'| seed 404, RTX 3090 (báo cáo của partner) | {ARMS[a]} | 94 | ' + ' | '.join(map(str, v)) + ' |' for a, v in FIRST.items()]
    for s in seeds:
        for a, name in ARMS.items():
            v = [r for k, r in cells.items() if k[:2] == (a, s)]
            if v:
                text.append(f"| seed {s}, A100 | {name} | {len(v)} | {np.mean([acc(r['groups']) for r in v]):.2f} | {np.mean([100 * ans(r['groups']) / r['gold_count'] for r in v]):.2f} | "
                            f"{np.mean([ans(r['groups']) for r in v]):.2f} | {np.mean([r['cost']['sequences'] for r in v]):.1f} | {np.mean([r['seconds'] for r in v]):.1f} |")
    text += ['', '## Chênh lệch ở seed 505, khoảng 95% lấy mẫu lại theo câu', '', '| So | Câu | Acc (điểm) | Recall@8 (điểm) | #Ans | #Ans ở cùng số bản đúng |', '|---|---:|---:|---:|---:|---:|']
    main_pair = None
    for a, b in (('llada2_openfirst', 'llada2_det'), ('llada2_openfirst', 'llada2_ord20')):
        ids = sorted(i for x, s, i in cells if x == a and s == 505 and (b, 505, i) in cells)
        if not ids:
            continue
        rows = []
        for i in ids:
            x, y = cells[a, 505, i]['groups'], cells[b, 505, i]['groups']
            rows.append((acc(x) - acc(y), 100 * (ans(x) - ans(y)) / cells[a, 505, i]['gold_count'], ans(x) - ans(y), gap(x, y)[0]))
        v = np.array(rows, float)
        draws = v[np.random.default_rng(2027).integers(0, len(v), (20000, len(v)))].mean(1)
        low, high = np.percentile(draws, [2.5, 97.5], axis=0)
        text.append(f'| {ARMS[a]} − {ARMS[b]} | {len(v)} | ' + ' | '.join(f'{m:+.2f} [{l:.2f}, {h:.2f}]' for m, l, h in zip(v.mean(0), low, high)) + ' |')
        main_pair = main_pair or (len(v), low)
    if main_pair:
        n, low = main_pair
        ok = low[3] > 0 and low[0] > -3
        text += ['', f"Quy tắc đã chốt (cận dưới của #Ans ở cùng số bản đúng lớn hơn 0 và cận dưới của Acc lớn hơn −3 điểm): **{'ĐẠT' if ok else 'KHÔNG ĐẠT'}**" + ('' if n == 95 else f' (tạm tính, mới có {n}/95 câu)') + '.']
    (HERE / 'KET_QUA_MINI.md').write_text('\n'.join(text) + '\n', encoding='utf-8')
    print('\n'.join(text))


if __name__ == '__main__':
    main(sys.argv[1:] or sorted(glob.glob(RUNS)))
