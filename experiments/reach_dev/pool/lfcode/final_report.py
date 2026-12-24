"""Tables and locked reading rules of PREREG_FINAL.md, parts A and B (part C: mech_report.py), only on the two test sets the paper reports. Written before any cell of that plan existed.
usage: python -m experiments.reach_dev.pool.lfcode.final_report folder      folder: night/ with final_cells.jsonl.gz and final_sims.json next to the files that parts_report.py reads"""
import json, sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.lfcode.night_tables import CLOSED, acc, equal, grp, interval, lines, rec, units
from experiments.reach_dev.pool.lfcode.parts_report import MAIN, factorial, gap, vn
from experiments.reach_dev.pool.lfcode.parts_report import NAME as PART
from experiments.reach_dev.pool.m3lf.open_text import score

MODELS, OPEN = ('llada', 'dream'), ('svp', 'distinct', 'both_valid', 'rep4', 'words')
NAME = {'budget': '`budget`', 'sr': 'Self-Repulsion', 'sr_x': 'Self-Repulsion, không đếm token kết thúc', 'sr_lf64': 'Self-Repulsion trên LFstart2', 'lfstart2': 'LFstart2', 'egi_paper': 'EGI', 'm3': 'M3', 'det_post': 'Det', 'tlc_off32': 'TLC'}
SOURCES = [('final_cells.jsonl.gz', {}), ('parts_cells.jsonl.gz', {}), ('night_cells.jsonl.gz', {}), ('test_base.jsonl.gz', dict(model='llada', data='covtest', prompt_mode='chat_template'))]


def everything(folder):
    """one row per model, data set, method, seed and question, chat prompt only; the first file that has it wins"""
    seen, out = set(), []
    for name, fixed in SOURCES:
        for r in lines(Path(folder) / name) if (Path(folder) / name).exists() else ():
            r = {**r, **fixed}; r['model'] = r.get('model') or 'llada'; k = r['model'], r['data'], r['arm'], r['seed'], r['id']
            if r['prompt_mode'] == 'chat_template' and k not in seen: seen.add(k); out.append(r)
    return out


closed = lambda r: dict(acc=acc(r), recall=rec(r), groups=grp(r), row=r)


def full(R, model, data, n, f, seeds=None):
    """units of one data set, methods that have at least n questions only"""
    D = units([r for r in R if r['model'] == model and r['data'] == data and (seeds is None or r['seed'] in seeds)], f); return {a: q for a, q in D.items() if len(q) >= n}


def diff(D, a, b, names, pair=None):
    """a - b for every question both have, averaged over seeds first"""
    m = lambda z, q, n: np.nanmean([x[n] for x in D[z][q]]); out = {q: {n: m(a, q, n) - m(b, q, n) for n in names} for q in sorted(set(D[a]) & set(D[b]))}
    if pair:
        for q in out: out[q]['equal-hit'] = np.mean([pair(x['row'], y['row']) for x in D[a][q] for y in D[b][q]])
    return out


def pool(parts):
    """mean of the models' differences, question by question"""
    ids = sorted(set.intersection(*map(set, parts))); return {q: {n: np.mean([p[q][n] for p in parts]) for n in parts[0][q]} for q in ids}


ci = lambda d, n: interval([d[q][n] for q in sorted(d)])
mean = lambda D, a, n: float(np.nanmean([np.nanmean([x[n] for x in u]) for u in D[a].values()]))


def share(Ds, det='det_post'):
    """part of the order in the Recall@8 gained over Det: (LFstart2 - Det) / (budget - Det), pooled over the models given"""
    o, t = (pool([diff(D, a, det, ['recall']) for D in Ds]) for a in ('lfstart2', 'budget')); ids = sorted(set(o) & set(t)); x, y = (np.array([d[q]['recall'] for q in ids]) for d in (o, t))
    I = np.random.default_rng(0).integers(0, len(ids), (20000, len(ids))); s = 100 * x[I].mean(1) / y[I].mean(1); return float(100 * x.mean() / y.mean()), *map(float, np.percentile(s, [2.5, 97.5]))


def closed_part(D, title, arms, V=None):
    """D: {model: units}. Means per model, then `budget` minus every method: each model and pooled"""
    print(f'\n## {title}\n\n| Phương pháp | ' + ' | '.join(f'{m} Acc | {m} Recall@8 | {m} đáp án đúng khác nhau' for m in D) + ' |\n|---|' + '---|' * 3 * len(D))
    for a in arms:
        if all(a in D[m] for m in D): print(f'| {NAME[a]} | ' + ' | '.join(vn(mean(D[m], a, n)) for m in D for n in CLOSED) + ' |')
    print('\n| `budget` trừ | Mô hình | Acc | Recall@8 | Đáp án đúng khác nhau | Ở cùng số lượt đúng |\n|---|---|---|---|---|---|'); C = {}
    for a in arms[1:]:
        if not all(a in D[m] and 'budget' in D[m] for m in D): continue
        P = {m: diff(D[m], 'budget', a, CLOSED, equal) for m in D}; P['gộp'] = pool(list(P.values()))
        for m, d in P.items(): C[a, m] = {n: ci(d, n) for n in (*CLOSED, 'equal-hit')}; print(f'| {NAME[a]} | {m} ({len(d)} câu) | ' + ' | '.join(gap(C[a, m][n]) for n in (*CLOSED, 'equal-hit')) + ' |')
    if all('det_post' in D[m] and 'lfstart2' in D[m] and 'budget' in D[m] for m in D):
        for m, Ds in [(m, [D[m]]) for m in D] + [('gộp', list(D.values()))]:
            order = ci(pool([diff(x, 'lfstart2', 'det_post', ['recall']) for x in Ds]), 'recall'); C['order', m] = order; C['share', m] = s = share(Ds); print(f"\n{m}: chỉ đổi thứ tự (LFstart2 − Det) Recall@8 {gap(order)}; phần của thứ tự trong mức tăng so với Det {vn(s[0], 0)}% [{vn(s[1], 0)}; {vn(s[2], 0)}]")
    return C


def main(folder):
    R = everything(folder); N = Path(folder); S = {}
    for name in ('final_sims.json', 'night_sims.json'):
        if (N / name).exists(): S = {**json.loads((N / name).read_text()), **S}
    key = lambda r: f"{r.get('folder')}|{r['data']}|{r['arm']}|{r['seed']}|{r['id']}"; V = {}
    print('# A. Văn bản mở, InfChat test'); OP = {m: full([r for r in R if key(r) in S] if S else [], m, 'inftest', 50, lambda r: score(r['texts'], S[key(r)])) for m in MODELS}
    for m, D in OP.items():
        if 'budget' not in D: continue
        print(f'\n{m}\n\n| Phương pháp | prompt × seed | SVP | số văn bản khác nhau | cặp hợp lệ | lặp cụm bốn từ | số từ |\n|---|---|---|---|---|---|---|')
        for a in ('budget', 'sr', 'lfstart2', 'm3', 'egi_paper'):
            if a in D: print(f"| {NAME[a]} | {len(D[a])} × {np.mean([len(u) for u in D[a].values()]):.0f} | {vn(mean(D, a, 'svp'), 4)} | {vn(mean(D, a, 'distinct'))} | {vn(mean(D, a, 'both_valid'), 3)} | {vn(mean(D, a, 'rep4'), 4)} | {vn(mean(D, a, 'words'), 1)} |")
        for a in ('sr', 'lfstart2', 'm3', 'egi_paper'):
            if a in D: d = diff(D, 'budget', a, OPEN); x = ci(d, 'svp'); V[f'A {m} budget - {a} SVP'] = x[1] > 0; print(f"- `budget` trừ {NAME[a]}: SVP {gap(x, 4)}, số văn bản khác nhau {gap(ci(d, 'distinct'))}, lặp {gap(ci(d, 'rep4'), 4)}, số từ {gap(ci(d, 'words'), 1)}")
    print('\n# B. Bỏ từng phần của `budget`, CoverageQA test, seed 404 và 505'); Test = {m: full(R, m, 'covtest', 95, closed, (404, 505)) for m in MODELS}; arms = [a for a in (*MAIN, 'lfstart2', 'det') if all(a in Test[m] for m in MODELS)]
    for m, D in [*Test.items(), ('gộp', None)]:
        if not arms: continue
        print(f'\n## {m}\n\n| `budget` trừ | Acc của bản đó | Recall@8 của bản đó | Acc | Recall@8 | Đáp án đúng khác nhau | Ở cùng số lượt đúng |\n|---|---|---|---|---|---|---|')
        for a in arms:
            d = diff(D, 'budget', a, CLOSED, equal) if D else pool([diff(x, 'budget', a, CLOSED, equal) for x in Test.values()]); c = {n: ci(d, n) for n in (*CLOSED, 'equal-hit')}; at = [vn(np.mean([mean(x, a, n) for x in ([D] if D else Test.values())])) for n in ('acc', 'recall')]
            print(f"| {PART.get(a, NAME.get(a, a))} | {at[0]} | {at[1]} | " + ' | '.join(gap(c[n]) for n in (*CLOSED, 'equal-hit')) + ' |')
            if a in MAIN: V[f"B {m}: {PART[a]} có đóng góp ({dict(acc='Acc', recall='Recall@8')[MAIN[a]]})"] = c[MAIN[a]][1] > 0
        if D and all(a in D for a in ('det', 'lfstart2', 'budget_det')): factorial(D)
    closed_part({m: full(R, m, 'covtest', 95, closed) for m in MODELS}, 'Bảng chính, có số gộp hai mô hình', ('budget', 'egi_paper', 'm3', 'det_post', 'lfstart2', 'sr', 'sr_x', 'sr_lf64', 'sr_lf16'))
    print('\n# Tiêu chí'); [print(f"- {k}: {'ĐẠT' if v else 'KHÔNG'}") for k, v in V.items()]; return V


if __name__ == '__main__':
    main(sys.argv[1])
