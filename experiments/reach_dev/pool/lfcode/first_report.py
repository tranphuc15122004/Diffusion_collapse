"""Reads the criteria of PREREG_FIRST.md from the test cells, each model on its own; every number comes from the functions that also fill the paper's tables.
usage: python -m experiments.reach_dev.pool.lfcode.first_report folder [out.md]        folder: night/"""
import sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.lfcode import final_report as fr, paper_tables as pt, share_first as sf
from experiments.reach_dev.pool.lfcode.night_tables import CLOSED, equal, partner

M, PARTNERS = pt.MAIN, ('b0_det', 'egi_paper', 'official_tlc', 'official_tct', 'official_taps', 'official_eoser', 'official_srd', 'official_daedal'); OWN = {'det_post': 'Det', 'egi_paper': 'EGI', 'tlc_off32': 'TLC', 'm3': 'M3', 'daedal': 'DAEDAL'}
show = lambda x, k=2: f"{x[0]:+.{k}f} [{x[1]:.{k}f}; {x[2]:.{k}f}]".replace('.', ',').replace('-', '−')
num = lambda x, k=2: f'{x:.{k}f}'.replace('.', ',')


def main(folder, out=None):
    R, C, O = pt.load(folder); P = partner(); rows = []
    for m, b in pt.MODELS:
        def top(D, k, theirs, s):  # best mean of any baseline: the partner's averages and our own runs
            v = {f'{a} (partner)': s * P[m][a][theirs] for a in PARTNERS if P[m].get(a) and P[m][a].get(theirs) is not None}; v.update({f'{n} (chạy lại)': fr.mean(D[m], a, k) for a, n in OWN.items() if a in D[m]}); a = max(v, key=v.get); return a, v[a]
        for code, D, k, theirs, s, q in (('T1', C, 'acc', 'cov_acc', 100, 2), ('T2', C, 'recall', 'cov_recall', 100, 2), ('T3', O, 'svp', 'inf_svp', 1, 4)):
            if M not in D[m]: rows.append((b, code, 'chưa đủ ô', None)); continue
            a, v = top(D, k, theirs, s); x = fr.mean(D[m], M, k); rows.append((b, code, f'{num(x, q)}, cao nhất trong baseline {num(v, q)} ({a})', x > v))
        if M in C[m]:
            d = {a: pt.diff(C[m], M, a, CLOSED, equal) for a in ('egi_paper', 'm3', 'det_post', 'lfstart2', 'daedal', 'tlc_off32') if a in C[m]}
            t4 = {a: fr.ci(d[a], 'recall') for a in ('egi_paper', 'm3', 'det_post') if a in d}; rows.append((b, 'T4', '; '.join(f'{OWN[a]} {show(v)}' for a, v in t4.items()), len(t4) == 3 and all(v[1] > 0 for v in t4.values())))
            v = fr.ci(d['det_post'], 'acc'); rows.append((b, 'T5', f'Acc trừ Det {show(v)}', v[1] >= -3))
        if M in O[m]: v = fr.mean(O[m], M, 'rep4'); rows.append((b, 'T6', num(v, 4), v < .02))
        if M in C[m]: t7 = {a: fr.ci(d[a], 'equal-hit') for a in ('m3', 'det_post') if a in d}; rows.append((b, 'T7', '; '.join(f'{OWN[a]} {show(v)}' for a, v in t7.items()), len(t7) == 2 and all(v[1] > 0 for v in t7.values())))
        D = fr.full(R, m, 'covtest', 95, fr.closed, (404, 505))
        for a, k, name in (('beta0', 'acc', 'tự chấm: bản đầy đủ − beta0, Acc'), ('lead', 'recall', 'luật riêng của token đầu: bản đầy đủ − lead, Recall@8'), ('opendet', 'acc', 'thứ tự phần còn lại: bản đầy đủ − opendet, Acc')):
            if a in D and M in D: v = fr.ci(fr.diff(D, M, a, CLOSED), k); rows.append((b, name, show(v), v[1] > 0 or v[2] < 0))
        if 'lead' in C[m]: v = sf.share([x['row'] for u in C[m]['lead'].values() for x in u], sf.text)['low']; rows.append((b, 'M5', 'ít nhất %.0f%% [%.0f; %.0f]' % tuple(100 * x for x in v), v[1] > .5))
    text = '\n'.join(['| Mô hình | Tiêu chí | Kết quả | |', '|---|---|---|---|'] + [f"| {b} | {c} | {t} | {'–' if ok is None else 'đạt' if ok else '**không**'} |" for b, c, t, ok in rows]); print(text)
    if out: Path(out).write_text(text + '\n')
    return rows


if __name__ == '__main__':
    main(*sys.argv[1:])
