"""Tables of PREREG_PARTS.md. Written before any cell of the plan was read.
usage: python -m experiments.reach_dev.pool.lfcode.parts_report folder        folder: night/ with parts_cells.jsonl.gz (new cells) next to night_cells.jsonl.gz and test_base.jsonl.gz"""
import sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.lfcode.night_tables import CLOSED, acc, compare, equal, grp, interval, lines, rec, units

HERE = Path(__file__).parent
SRS = 'sr', 'sr_x', 'sr_lf64', 'sr_lf16'
TEST = ('budget', *SRS, 'list8', 'lfstart2', 'egi_paper', 'm3', 'det_post')
DEV = ('budget', 'budget_indep', 'budget_nocheck', 'budget_det', 'budget_nolook', 'lfstart2', 'det', 'm3', 'egi_paper')
NAME = {'budget': '**`budget`**', 'sr': 'Self-Repulsion, bản gốc', 'sr_x': 'Self-Repulsion, không đếm token kết thúc', 'sr_lf64': 'Self-Repulsion trên LFstart2, cường độ 64', 'sr_lf16': 'Self-Repulsion trên LFstart2, cường độ 16', 'list8': 'Hỏi thẳng 8 đáp án', 'lfstart2': 'LFstart2', 'egi_paper': 'EGI', 'm3': 'M3',
        'det_post': 'Det', 'det': 'Det', 'budget_indep': 'bỏ phối hợp', 'budget_nocheck': 'bỏ tự chấm', 'budget_det': 'bỏ thứ tự của LFstart2', 'budget_nolook': 'bỏ nhìn trước đáp án'}
MAIN = {'budget_indep': 'recall', 'budget_nocheck': 'acc', 'budget_det': 'recall', 'budget_nolook': 'acc'}  # what each part must move to count as contributing
vn = lambda x, k=2: f'{round(float(x), k) + 0.:.{k}f}'.replace('.', ',').replace('-', '−')
gap = lambda x, k=2: (lambda t: f'**{t}** ' if x[1] > 0 or x[2] < 0 else t + ' ')(('+' if x[0] >= 0 else '') + vn(x[0], k)) + f'[{vn(x[1], k)}; {vn(x[2], k)}]'


def rows(folder):
    """one row per model, question set, arm, seed and question; the first file that has it wins"""
    folder, seen, out = Path(folder), set(), []
    sources = [(folder / 'parts_cells.jsonl.gz', {}), (folder / 'night_cells.jsonl.gz', {}), (folder / 'test_base.jsonl.gz', dict(model='llada', data='covtest', prompt_mode='chat_template')), (HERE / 'final_llada.jsonl.gz', dict(model='llada')), (HERE / 'final_dream.jsonl.gz', dict(model='dream'))]
    for path, fixed in sources:
        for r in lines(path) if path.exists() else ():
            r = {**r, **fixed}; r['model'] = r.get('model') or 'llada'; k = r['model'], r['data'], r['prompt_mode'], r['arm'], r['seed'], r['id']
            if r['data'] in ('covtest', 'newq2') and r['prompt_mode'] == 'chat_template' and k not in seen: seen.add(k); out.append(r)
    return out


def table(D, arms, ref='budget'):
    m = lambda a, n: np.mean([np.mean([x[n] for x in u]) for u in D[a].values()])
    print('| Nhánh | câu × seed | Acc | Recall@8 | Đáp án đúng khác nhau | giây mỗi câu |\n|---|---|---|---|---|---|')
    for a in arms:
        if a in D: print(f"| {NAME[a]} | {len(D[a])} × {np.mean([len(u) for u in D[a].values()]):.0f} | {vn(m(a, 'acc'))} | {vn(m(a, 'recall'))} | {vn(m(a, 'groups'))} | {vn(np.median([x['row'].get('seconds') or np.nan for u in D[a].values() for x in u]), 1)} |")
    print(f'\n| `{ref}` trừ | Acc | Recall@8 | Đáp án đúng khác nhau | Ở cùng số lượt đúng |\n|---|---|---|---|---|'); C = {}
    for a in arms:
        if a in D and a != ref: n, C[a] = compare(D, ref, a, CLOSED, equal); print(f'| {NAME[a]} ({n} câu) | ' + ' | '.join(gap(C[a][k]) for k in ('acc', 'recall', 'groups', 'equal-hit')) + ' |')
    return C


def factorial(D):
    """order (Det, LFstart2) x opening (none, that of budget)"""
    ids = sorted(set.intersection(*(set(D[a]) for a in ('det', 'lfstart2', 'budget_det', 'budget')))); v = {a: {n: np.array([np.mean([x[n] for x in D[a][i]]) for i in ids]) for n in CLOSED} for a in ('det', 'lfstart2', 'budget_det', 'budget')}
    print(f'\nBảng 2 × 2, {len(ids)} câu\n\n| Mức tăng | Acc | Recall@8 | Đáp án đúng khác nhau |\n|---|---|---|---|')
    say = lambda t, f: print(f'| {t} | ' + ' | '.join(gap(interval(f(n))) for n in CLOSED) + ' |')
    say('Đổi thứ tự, không có phần mở đầu (LFstart2 − Det)', lambda n: v['lfstart2'][n] - v['det'][n]); say('Đổi thứ tự, đã có phần mở đầu (`budget` − `budget_det`)', lambda n: v['budget'][n] - v['budget_det'][n])
    say('Thêm phần mở đầu trên Det (`budget_det` − Det)', lambda n: v['budget_det'][n] - v['det'][n]); say('Thêm phần mở đầu trên LFstart2 (`budget` − LFstart2)', lambda n: v['budget'][n] - v['lfstart2'][n])
    say('Phần chồng nhau (dòng 1 − dòng 2)', lambda n: v['lfstart2'][n] - v['det'][n] - v['budget'][n] + v['budget_det'][n]); total = v['budget']['recall'] - v['det']['recall']; order = (v['lfstart2']['recall'] - v['det']['recall'] + v['budget']['recall'] - v['budget_det']['recall']) / 2
    I = np.random.default_rng(0).integers(0, len(ids), (20000, len(ids))); s = order[I].mean(1) / total[I].mean(1)
    print(f"\nPhần của thứ tự trong mức tăng Recall@8 so với Det, trung bình hai cách cộng: {vn(100 * order.mean() / total.mean(), 0)}% [{vn(100 * np.percentile(s, 2.5), 0)}; {vn(100 * np.percentile(s, 97.5), 0)}]")


def main(folder):
    R = rows(folder); f = lambda r: dict(acc=acc(r), recall=rec(r), groups=grp(r), row=r); V = {}
    for model in ('llada', 'dream'):
        D = units([r for r in R if r['model'] == model and r['data'] == 'covtest'], f); print(f'\n# {model}: A. CoverageQA test\n'); C = table(D, TEST)
        for a in (*SRS, 'list8'):
            if a not in C: continue
            c = C[a]; V[model, a] = 'budget bị vượt' if c['acc'][0] <= 0 and c['recall'][0] <= 0 else 'budget hơn về Recall' if c['recall'][1] > 0 else 'đổi Acc lấy Recall' if c['acc'][1] > 0 else 'chưa phân định'
        if 'sr_lf64' in D:
            print('\n| Trên cùng thứ tự LFstart2 | Acc | Recall@8 | Đáp án đúng khác nhau | Ở cùng số lượt đúng |\n|---|---|---|---|---|')
            for a in ('sr_lf64', 'sr_lf16', 'budget'):
                if a in D: _, c = compare(D, a, 'lfstart2', CLOSED, equal); print(f'| {NAME[a]} trừ LFstart2 | ' + ' | '.join(gap(c[k]) for k in ('acc', 'recall', 'groups', 'equal-hit')) + ' |')
        if any(a in D for a in SRS):  # the penalty is on in the first three quarters of a block: 12 of 16 steps in LLaDA's blocks, 24 of 32 on a whole canvas
            print('\n| Token đầu | bước ghi (trung vị) | ghi khi phép phạt còn bật | số token đầu khác nhau trong 8 |\n|---|---|---|---|')
            for a in (*SRS, 'lfstart2', 'budget'):
                X = [x['row'] for u in D.get(a, {}).values() for x in u if x['row'].get('order')]; on = 12 if model == 'llada' and a in ('sr', 'sr_x') else 24
                if X: s = np.array([o[0] for r in X for o in r['order']]); print(f"| {NAME[a]} | {vn(np.median(s), 0)} | {vn(100 * (s <= on).mean(), 0)}% | {vn(np.mean([len(set(r['head'])) for r in X]))} |")
        have = {r['id'] for r in R if r['model'] == model and r['data'] == 'newq2' and r['arm'] == 'budget_det'}
        if not have: continue
        D = units([r for r in R if r['model'] == model and r['data'] == 'newq2' and r['seed'] == 1 and r['id'] in have], f); print(f'\n# {model}: B. bỏ từng phần, câu dev\n'); C = table(D, DEV)
        for a, n in MAIN.items():
            if a in C: V[model, a] = f"{'có đóng góp' if C[a][n][1] > 0 else 'chưa thấy đóng góp'} ({dict(acc='Acc', recall='Recall@8')[n]} {gap(C[a][n])})"
        factorial(D)
    print('\n# Đọc theo quy tắc đã khoá'); print('\n'.join(f'- {m}, {NAME[a]}: {t}' for (m, a), t in V.items()))


if __name__ == '__main__':
    main(sys.argv[1])
