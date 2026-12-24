"""Everything of the night that is not the test: development and fresh questions, open-ended development prompts, short answers. Description only, no criterion of PREREG_BUDGET.md.
usage: python -m experiments.reach_dev.pool.lfcode.night_extras folder [section ...]       folder as for night_tables; sections: dev list fresh covdev open short; newopen (reserve prompts, partly generated, still unread) only when asked for by name"""
import json, sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.lfcode.final import short, table
from experiments.reach_dev.pool.lfcode.night_tables import interval, lines
from experiments.reach_dev.pool.m3lf.analyze import acc, equal, grp, rec
from experiments.reach_dev.pool.m3lf.open_text import score

HERE = Path(__file__).parent
CLOSED = {'acc': acc, 'recall': rec, 'groups': grp}; NAMES = ('svp', 'distinct', 'both_valid', 'distance', 'rep4', 'words')


def tree(rows, f=lambda r: r):
    D = {}
    for r in rows: D.setdefault(r['arm'], {}).setdefault(r['id'], {})[r['prompt_mode'], r['seed']] = f(r)
    return D


def listed(model, rows):
    """one request for eight answers (arm list8) against eight drafts, same 120 opened questions, chat prompt, seed 1"""
    D = {}
    for r in rows: D.setdefault(r['arm'], {})[r['id']] = r
    if 'list8' not in D: return
    given = lambda r: sum(bool((t or '').strip()) for t in r['texts']); ids = sorted(set.intersection(*(set(D[a]) for a in D if len(D[a]) >= 100))); print(f'\n== {model}, {len(ids)} opened questions, chat: eight answers asked for in one text against eight drafts\narm | answers given | right among those given | all eight slots right | Recall@8 | different right answers | median seconds')
    for a in ('budget', 'open', 'lfstart2', 'tlc_off32', 'm3', 'egi_paper', 'det', 'list8'):
        if a in D and all(q in D[a] for q in ids):
            X = [D[a][q] for q in ids]; print(f"{a:10s} {np.mean([*map(given, X)]):.2f} | {100 * np.sum([8 * acc(r) / 100 for r in X]) / np.sum([*map(given, X)]):.2f} | {np.mean([*map(acc, X)]):.2f} | {np.mean([*map(rec, X)]):.2f} | {np.mean([*map(grp, X)]):.2f} | {np.median([r['seconds'] for r in X]):.1f}")
            if a != 'list8': print('    minus list8: recall %+.2f [%+.2f, %+.2f]' % interval([rec(D[a][q]) - rec(D['list8'][q]) for q in ids]), '| different right answers %+.2f [%+.2f, %+.2f]' % interval([grp(D[a][q]) - grp(D['list8'][q]) for q in ids]))


def main(folder, want):
    folder = Path(folder); R = list(lines(folder / 'night_cells.jsonl.gz')); S = json.loads((folder / 'night_sims.json').read_text()); on = lambda s: not want or s in want
    for r in R: r.setdefault('model', 'llada')
    old = {'llada': list(lines(HERE / 'final_llada.jsonl.gz')), 'dream': list(lines(HERE / 'final_dream.jsonl.gz'))}
    for m in ('llada', 'dream'):
        for mode in ('chat_template', 'unified_fewshot'):
            new = [r for r in R if r['model'] == m and r['data'] == 'newq2' and r['prompt_mode'] == mode and r['folder'].startswith('night_dev') and r['arm'] not in ('hand',)]; D = tree(new + [r for r in old[m] if r['prompt_mode'] == mode])
            if on('dev') and 'budget' in D: print(f'\n== {m}, 120 opened questions, {mode}: budget minus each'); table(D, 'budget', CLOSED, {'equal-hit': equal})
            fresh = [r for r in R if r['model'] == m and r['folder'] == 'night_fresh' and r['prompt_mode'] == mode]
            if on('fresh') and fresh:
                D = tree(fresh); full = {q for q in D.get('budget', {}) if all(q in D[a] for a in D)}
                if len(full) >= 20: print(f'\n== {m}, questions never opened before, {mode}: {len(full)} finished in every arm'); table({a: {q: u for q, u in v.items() if q in full} for a, v in D.items()}, 'budget', CLOSED, {'equal-hit': equal})
        if on('list'): listed(m, [r for r in R if r['model'] == m and r['data'] == 'newq2' and r['prompt_mode'] == 'chat_template' and r['folder'].startswith('night_dev')] + [r for r in old[m] if r['prompt_mode'] == 'chat_template' and r['seed'] == 1])
        brief = [r for r in R if r['model'] == m and r['data'] == 'short']
        if on('short') and brief:
            items = {r['id']: r for r in map(json.loads, filter(str.strip, open('data/short_answer_suite.jsonl')))}; D = tree(brief, lambda r: short(r, items)); print(f'\n== {m}, 24 short-answer prompts')
            table(D, 'budget' if 'budget' in D else 'open', {n: (lambda s, n=n: s[n]) for n in ('compliance', 'too_long', 'rep4', 'words', 'strings')}, show='{:.3f}', d='{:+.3f} [{:+.3f}, {:+.3f}]')
    cov = [r for r in R if r['folder'] == 'm3lf_covdev']
    if on('covdev') and cov: print('\n== llada, 30 DEV questions of CoverageQA, chat'); table(tree(cov), 'budget' if any(r['arm'] == 'budget' for r in cov) else 'open', CLOSED, {'equal-hit': equal})
    if on('open') or 'newopen' in want:
        for data in (['infchat'] if on('open') else []) + (['newopen'] if 'newopen' in want else []):
            text = [(r, S.get(f"{r['folder']}|{data}|{r['arm']}|{r['seed']}|{r['id']}")) for r in R if r['data'] == data and r['model'] == 'llada' and 'smoke' not in r['folder']]
            if data == 'infchat':
                sims = json.loads((folder / 'open_dev_sims.json').read_text()); text += [(r, sims.get(f"{r['arm']}|{r['seed']}|{r['id']}")) for r in lines(HERE.parent / 'm3lf/open_dev.jsonl.gz') if r['data'] == 'infchat']; dev = {r['id'] for r, _ in text if r['arm'] == 'open'}; text = [(r, s) for r, s in text if r['id'] in dev]
            D = {}
            for r, s in text:
                if s: D.setdefault(r['arm'], {}).setdefault(r['id'], {})[r['seed']] = score(r['texts'], s)
            for subject in ('budget', 'open'):
                if subject in D: print(f'\n== llada, open-ended, {data}: {subject} minus each'); table(D, subject, {n: (lambda s, n=n: s[n]) for n in NAMES}, show='{:.4f}', d='{:+.4f} [{:+.4f}, {:+.4f}]')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
