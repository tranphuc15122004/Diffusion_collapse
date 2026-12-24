"""Recomputes from the raw cells the numbers that are typed by hand in the summary, and looks each of them up in the text. Tables between `auto` marks are filled by night_report.py and are not repeated here.
usage: python -m experiments.reach_dev.pool.lfcode.check_summary folder summary.md"""
import contextlib, io, json, re, sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.lfcode.final import short
from experiments.reach_dev.pool.lfcode.night_extras import listed  # noqa: the list table is recomputed below with the same functions
from experiments.reach_dev.pool.lfcode.night_tables import CLOSED, NEAR, OPEN, compare, interval, lines, partner, report, units
from experiments.reach_dev.pool.m3lf.analyze import acc, equal, grp, rec
from experiments.reach_dev.pool.m3lf.open_text import score

HERE = Path(__file__).parent


def vn(x, k=2, sign=False):
    return (f'{x:+.{k}f}' if sign else f'{x:.{k}f}').replace('-', '−').replace('.', ',')


def main(folder, summary):
    folder, text, bad = Path(folder), Path(summary).read_text(), []
    body = re.sub(r'<!-- auto:.*?<!-- /auto -->', '', text, flags=re.S); body = re.sub(r'(\d) (?:điểm Recall|điểm Acc|điểm|từ|đáp án) \[', r'\1 [', body)  # a unit may stand between a value and its interval
    def look(label, *want):
        for w in want:
            ok = w in body; print('ok     ' if ok else 'MISSING', label, '|', w)
            if not ok: bad.append((label, w))
    span = lambda v, k=2, flip=False, sign=False: '{} [{}; {}]'.format(*(vn(x, k, sign and i == 0) for i, x in enumerate((-v[0], -v[2], -v[1]) if flip else v)))
    R = list(lines(folder / 'night_cells.jsonl.gz')); S = json.loads((folder / 'night_sims.json').read_text()); [r.setdefault('model', 'llada') for r in R]
    base = [dict(r, model='llada', data='covtest') for r in lines(folder / 'test_base.jsonl.gz')]; closed = lambda r: dict(acc=acc(r), recall=rec(r), groups=grp(r), row=r); C, F = {}, {}
    for m in ('llada', 'dream'):
        cov = [r for r in R + base if r['model'] == m and r['data'] == 'covtest']; C[m] = units(cov, closed); C[m, 'shared'] = units([r for r in cov if r['seed'] in (404, 505)], closed)
        F[m] = units([r for r in R if r['model'] == m and r['data'] == 'inftest'], lambda r: score(r['texts'], S[f"{r['folder']}|inftest|{r['arm']}|{r['seed']}|{r['id']}"]))
    mean = lambda D, a, n: np.nanmean([np.nanmean([x[n] for x in u]) for u in D[a].values()])
    def pooled(o, n, shared=''):
        D = [C[(m, 'shared') if shared else m] for m in ('llada', 'dream')]; f = lambda d, a, q: np.mean([x[n] for x in d[a][q]]); return interval([np.mean([f(d, 'budget', q) - f(d, o, q) for d in D]) for q in sorted(D[0]['budget'])])
    diff = lambda D, a, o, n: compare(D, a, o, OPEN if n in OPEN else CLOSED, None if n in OPEN else equal)[1][n]

    look('recall over EGI', span(diff(C['llada'], 'budget', 'egi_paper', 'recall')), span(diff(C['dream'], 'budget', 'egi_paper', 'recall')))
    look('accuracy over EGI', *(vn(diff(C[m], 'budget', 'egi_paper', 'acc')[0], 1) for m in ('llada', 'dream')))
    look('svp', *(vn(mean(F[m], 'budget', 'svp'), 3) for m in ('llada', 'dream'))); look('rep4', *(vn(mean(F[m], 'budget', 'rep4'), 4) for m in ('llada', 'dream')))
    look('pooled, accuracy over M3', span(pooled('m3', 'acc'))); look('pooled, recall over EGI', span(pooled('egi_paper', 'recall'))); look('pooled, shared seeds', span(pooled('egi_paper', 'recall', 'shared'), sign=True))
    look('shared seeds, LLaDA, recall over EGI', span(diff(C['llada', 'shared'], 'budget', 'egi_paper', 'recall')))
    look('equal hit against EGI', span(diff(C['llada'], 'budget', 'egi_paper', 'equal-hit'), sign=True), span(diff(C['dream'], 'budget', 'egi_paper', 'equal-hit'), sign=True))
    look('words against EGI', *(span(diff(F[m], 'budget', 'egi_paper', 'words'), 1, flip=True) for m in ('llada', 'dream')))
    look('HNR', vn(mean(C['llada'], 'lf_hnr', 'recall')), span(diff(C['llada'], 'budget', 'lf_hnr', 'acc'), 1)); look('open, recall', *(vn(mean(C[m], 'open', 'recall')) for m in ('llada', 'dream')))
    with contextlib.redirect_stdout(io.StringIO()): V, W = report(folder), report(folder, NEAR)
    same = V == W; print('ok     ' if same else 'MISSING', 'criteria without the three near-duplicate questions are the same'); same or bad.append('NEAR'); print('       criteria', V)
    P = partner()['dream']; worse = sorted(a for a, p in P.items() if 100 * p['cov_acc'] > mean(C['dream'], 'budget', 'acc')); print('       baselines above budget in accuracy: Dream', worse, 'LLaDA', [a for a, p in partner()['llada'].items() if 100 * p['cov_acc'] > mean(C['llada'], 'budget', 'acc')]); look('their recall', vn(min(100 * P[a]['cov_recall'] for a in worse), 1), vn(max(100 * P[a]['cov_recall'] for a in worse), 1))

    for m, data, arm in (('llada', 'covtest', 'budget'), ('llada', 'inftest', 'budget'), ('dream', 'covtest', 'budget'), ('dream', 'inftest', 'budget')):
        X, Y = ([r for r in R if r['model'] == m and r['data'] == data and r['arm'] == a] for a in (arm, 'm3')); t = lambda Z: vn(np.median([r['seconds'] for r in Z]), 1)
        look(f'cost {m} {data}', f"| {vn(np.mean([r['check_rows'] for r in X]), 1)} | {vn(np.mean([r['look_rows'] for r in X]), 1)} | {t(X)} s | {t(Y)} s |")
    look('EGI seconds, Dream', *(f"{vn(np.median([r['seconds'] for r in R if r['model'] == 'dream' and r['data'] == d and r['arm'] == 'egi_paper']), 1)} s" for d in ('covtest', 'inftest')))

    old = {'llada': list(lines(HERE / 'final_llada.jsonl.gz')), 'dream': list(lines(HERE / 'final_dream.jsonl.gz'))}
    for m in ('llada', 'dream'):
        D = units([r for r in R + [dict(r, model=m, data='newq2', folder='night_dev') for r in old[m]] if r['model'] == m and r['data'] == 'newq2' and r['prompt_mode'] == 'chat_template' and r['seed'] == 1 and r['folder'].startswith('night_dev')], closed); X = [u[0]['row'] for u in D['list8'].values()]; n = [sum(bool((t or '').strip()) for t in r['texts']) for r in X]
        look(f'list, {m}', f"| {vn(np.mean(n), 1)} | {vn(100 * sum(8 * acc(r) / 100 for r in X) / sum(n), 1)}% | {vn(mean(D, 'list8', 'recall'), 1)} | {vn(mean(D, 'list8', 'groups'))} | {vn(np.median([r['seconds'] for r in X]), 1)} s |")
        look(f'budget, {m}, dev', f"| 8 | {vn(mean(D, 'budget', 'acc'), 1)}% | {vn(mean(D, 'budget', 'recall'), 1)} | {vn(mean(D, 'budget', 'groups'))} | {vn(np.median([u[0]['row']['seconds'] for u in D['budget'].values()]), 1)} s |"); look(f'budget - list, {m}', span(diff(D, 'budget', 'list8', 'recall'), 1))
        look(f'short lists, {m}', f'{sum(x <= 1 for x in n)} trong 120' if m == 'llada' else f'{sum(x == 0 for x in n)} trong 120')
        if m == 'llada':
            for a in ('budget', 'budget_nolook', 'lfstart2'): look(f'ablation {a}', *(vn(mean(D, a, k), 1) for k in ('acc', 'recall')))
            for o in ('budget_nolook', 'lfstart2'): look(f'budget - {o}', f"Acc {span(diff(D, 'budget', o, 'acc'), 1, sign=True)}; Recall {span(diff(D, 'budget', o, 'recall'), 1, sign=True)}")
            look('open without the check', span(diff(D, 'open', 'open_nocheck', 'acc'), 1)); look('open without the check, recall', span(diff(D, 'open', 'open_nocheck', 'recall'), 2, flip=True)); look('open, independent drafts', span(diff(D, 'open', 'open_indep', 'recall'), 1))
        items = {r['id']: r for r in map(json.loads, filter(str.strip, open('data/short_answer_suite.jsonl')))}; H = units([r for r in R if r['model'] == m and r['data'] == 'short'], lambda r: short(r, items)); f = lambda a: vn(mean(H, a, 'compliance'), 1); d = compare(H, 'budget', 'm3', ('compliance',))[1]['compliance']
        look(f'short prompts, {m}', f('budget') + '%'); print('       M3', f('m3'), 'difference', span(d, 1)); m == 'llada' and look('short prompts, difference', span(d, 1, flip=True)); m == 'dream' and look('short prompts, M3 Dream', f('m3') + '%')
    print('\nnot found:', bad or 'none'); return bad


if __name__ == '__main__':
    sys.exit(bool(main(*sys.argv[1:3])))
