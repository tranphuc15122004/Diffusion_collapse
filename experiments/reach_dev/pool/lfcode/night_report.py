"""Fills the tables of TONG_HOP_2026-12-24.md from the night's cells, so that no number is copied by hand. Text between <!-- auto:NAME --> and <!-- /auto --> is replaced; everything else is left alone.
usage: python -m experiments.reach_dev.pool.lfcode.night_report folder report.md        folder as for night_tables"""
import contextlib, io, json, re, sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.lfcode.night_tables import CLOSED, OPEN, acc, compare, equal, grp, lines, partner, rec, report, score, units, finished

SHOW = {'budget': '**`budget` (bản chính)**', 'open': '`open` (bản mở đầu đầu tiên)', 'lfstart2': 'LFstart2 (chỉ đổi thứ tự)', 'lf_hnr': 'HNR (đối chứng)', 'm3': 'M3', 'egi_paper': 'EGI', 'tlc_off32': 'TLC', 'det': 'Det, chọn vị trí trước khi cắt top-p', 'det_post': 'Det, chọn vị trí sau khi cắt top-p (như partner)'}
OFFICIAL = {'egi_paper': 'EGI', 'official_daedal': 'DAEDAL', 'official_tlc': 'TLC', 'official_tct': 'TCT', 'official_taps': 'TAPS', 'b0_det': 'Det', 'official_eoser': 'EOSER', 'official_srd': 'SRD'}
# one row per method for the main table: label, own arm on the same questions, name in the partner's Phase C table (a dagger marks a number taken from there)
ROWS = (('**`budget`**', 'budget', None), ('LFstart2', 'lfstart2', None), ('M3', 'm3', None), ('EGI', 'egi_paper', 'egi_paper'), ('TLC', 'tlc_off32', 'official_tlc'), ('Det', 'det_post', 'b0_det'), ('DAEDAL', None, 'official_daedal'), ('TCT', None, 'official_tct'), ('TAPS', None, 'official_taps'),
        ('EOSER', None, 'official_eoser'), ('SRD', None, 'official_srd'))
RULE = {'T1': 'Recall@8 hơn từng baseline chạy cùng câu', 'T2': 'Acc không kém M3 và Det quá 3 điểm', 'T3': 'Acc hơn EGI', 'T4': 'SVP trên InfChat hơn EGI và M3', 'T5': 'Trung bình Recall@8 và SVP hơn cả tám baseline của partner', 'T6': 'Lặp 4-gram dưới 0,02'}
vn = lambda x, k=2: f'{round(x, k) + 0.:.{k}f}'.replace('.', ',').replace('-', '−')  # + 0. turns a rounded -0 into 0
gap = lambda x, k=2: (lambda t: f'**{t}** ' if x[1] > 0 or x[2] < 0 else t + ' ')(('+' if x[0] >= 0 else '') + vn(x[0], k)) + f'[{vn(x[1], k)}; {vn(x[2], k)}]'
mean = lambda D, a, n: float(np.nanmean([np.nanmean([x[n] for x in u]) for u in D[a].values()]))
best = lambda v, top, k=2: f'**{vn(v, k)}**' if v == top else vn(v, k)


def blocks(folder):
    folder = Path(folder); new = finished(list(lines(folder / 'night_cells.jsonl.gz'))); S = json.loads((folder / 'night_sims.json').read_text()); base = [dict(r, model='llada', data='covtest') for r in lines(folder / 'test_base.jsonl.gz')]; key = lambda r: f"{r['folder']}|inftest|{r['arm']}|{r['seed']}|{r['id']}"; out = {}
    with contextlib.redirect_stdout(io.StringIO()): V = report(folder)
    both = {}
    for m in ('llada', 'dream'):
        cov = units([r for r in new + base if r.get('model') == m and r['data'] == 'covtest'], lambda r: dict(acc=acc(r), recall=rec(r), groups=grp(r), row=r)); inf = units([r for r in new if r.get('model') == m and r['data'] == 'inftest' and key(r) in S], lambda r: score(r['texts'], S[key(r)])); P = partner()[m]
        for name, D, cols, heads, off, pair in (('cov', cov, (('acc', 2), ('recall', 2), ('groups', 2)), ('Acc', 'Recall@8', 'Đáp án đúng khác nhau'), lambda p: (100 * p['cov_acc'], 100 * p['cov_recall'], p['cov_groups']), equal), ('inf', inf, (('svp', 4), ('distinct', 2), ('rep4', 4)), ('SVP', 'Số cụm khác nhau', 'Lặp 4-gram'), lambda p: (p['inf_svp'], p['inf_dk_greedy'], p['inf_rep4']), None)):
            if 'budget' not in D: out[f'{m}_{name}'] = 'Chưa có số.'; continue
            arms = [a for a in SHOW if a in D]; unit = 'câu' if name == 'cov' else 'prompt'; val = {a: [mean(D, a, n) for n, _ in cols] for a in arms}; top = [max(v[i] for v in val.values()) for i in range(3)]; low = name == 'inf'
            t = [f'| Phương pháp | {" | ".join(heads)} |', '|---|---|---|---|'] + [f'| {SHOW[a]} | ' + ' | '.join(vn(v, k) if low and i == 2 else best(v, top[i], k) for i, (v, (_, k)) in enumerate(zip(val[a], cols))) + ' |' for a in arms]
            t += ['', f'Bảng Phase C của partner, cùng {len(D["budget"])} {unit}, chỉ so được bằng trung bình:', '', f'| Baseline chính thức | {" | ".join(heads)} |', '|---|---|---|---|'] + [f'| {OFFICIAL[a]} | ' + ' | '.join(vn(v, k) for v, (_, k) in zip(off(P[a]), cols)) + ' |' for a in sorted(OFFICIAL, key=lambda a: -off(P[a])[1 if name == 'cov' else 0])]
            t += ['', f'`budget` trừ từng phương pháp, cùng {unit} (trong ngoặc là khoảng tin cậy 95%; chữ đậm: khoảng không chứa 0):', '', f'| So với | {" | ".join(heads)}' + (' | Đáp án khác nhau ở cùng số lượt đúng |' if pair else ' |'), '|---' * (4 + bool(pair)) + '|']
            for a in ('egi_paper', 'm3', 'tlc_off32', 'det', 'det_post', 'lfstart2', 'lf_hnr', 'open'):
                if a in D: _, C = compare(D, 'budget', a, CLOSED if pair else OPEN, pair); t.append(f'| {SHOW[a].split(" (")[0]} | ' + ' | '.join(gap(C[n], k) for n, k in cols) + (f' | {gap(C["equal-hit"])} |' if pair else ' |'))
            out[f'{m}_{name}'] = '\n'.join(t)
        both[m] = cov, inf, P
    cells = {label: [(mean(D, own, n), False, k) if own in D else (f * P[off][key], True, k) if off else None for m in both for cov, inf, P in [both[m]] for D, n, key, f, k in ((cov, 'acc', 'cov_acc', 100, 2), (cov, 'recall', 'cov_recall', 100, 2), (inf, 'svp', 'inf_svp', 1, 3))] for label, own, off in ROWS}
    top = [max(c[i][0] for c in cells.values() if c[i]) for i in range(6)]
    out['main'] = '\n'.join(['| Phương pháp | LLaDA Acc | LLaDA Recall@8 | LLaDA SVP | Dream Acc | Dream Recall@8 | Dream SVP |', '|---' * 7 + '|'] + [f'| {label} | ' + ' | '.join('–' if x is None else best(x[0], top[i], x[2]) + ('†' if x[1] else '') for i, x in enumerate(c)) + ' |' for label, c in cells.items()])
    t = ['| `budget` trừ | Mô hình | Acc | Recall@8 | SVP |', '|---|---|---|---|---|']
    for a in ('egi_paper', 'm3', 'det_post'):
        for m, (cov, inf, _) in both.items():
            if a in cov: t.append(f'| {dict(egi_paper="EGI", m3="M3", det_post="Det")[a]} | {dict(llada="LLaDA", dream="Dream")[m]} | {gap(compare(cov, "budget", a, CLOSED, equal)[1]["acc"])} | {gap(compare(cov, "budget", a, CLOSED, equal)[1]["recall"])} | {gap(compare(inf, "budget", a, OPEN)[1]["svp"], 3) if a in inf else "chưa chạy"} |')
    out['main_gap'] = '\n'.join(t)
    t = ['| Baseline | Mô hình | Acc: tự chạy / partner | Recall@8: tự chạy / partner | SVP: tự chạy / partner |', '|---|---|---|---|---|']
    for label, own, off in ROWS:
        for m, (cov, inf, P) in both.items():
            if own in cov and off: t.append(f"| {label} | {dict(llada='LLaDA', dream='Dream')[m]} | {vn(mean(cov, own, 'acc'))} / {vn(100 * P[off]['cov_acc'])} | {vn(mean(cov, own, 'recall'))} / {vn(100 * P[off]['cov_recall'])} | {vn(mean(inf, own, 'svp'), 3) if own in inf else '–'} / {vn(P[off]['inf_svp'], 3)} |")
    out['repro'] = '\n'.join(t)
    say = lambda v: {True: 'ĐẠT', False: '**TRƯỢT**', None: 'chưa có số'}[v]; det = {m: any(r['arm'] == 'det' and r['data'] == 'covtest' and r.get('model') == m for r in new + base) for m in ('llada', 'dream')}  # T2 names Det as well
    out['criteria'] = '\n'.join(['| Tiêu chí khoá trước | LLaDA `budget` | LLaDA `open` | Dream `budget` | Dream `open` |', '|---|---|---|---|---|'] + [f'| {t}. {RULE[t]} | ' + ' | '.join(say(V[m].get(f'{a} {t}')) + (' so với M3; Det chưa chạy theo cặp' if t == 'T2' and V[m].get(f'{a} {t}') and not det[m] else '') for m in ('llada', 'dream') for a in ('budget', 'open')) + ' |' for t in RULE])
    return out


if __name__ == '__main__':
    path = Path(sys.argv[2]); text = path.read_text(); B = blocks(sys.argv[1])
    for n, b in B.items():
        text, k = re.subn(rf'(<!-- auto:{n} -->\n).*?(<!-- /auto -->)', lambda g: g[1] + b + '\n' + g[2], text, flags=re.S); print(n, 'filled' if k == 1 else f'markers found: {k}', len(b.splitlines()), 'lines')
    path.write_text(text)
