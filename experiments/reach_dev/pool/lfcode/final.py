"""Scores of the split opening against the baselines, paired by question or prompt (PREREG.md). Closed questions: accuracy, Recall@8, distinct correct answers, equal-hit.
Open-ended text: the partner's SVP, clusters, valid texts. Short prompts: share of answers that obey the prompt, repetition. usage: python -m experiments.reach_dev.pool.lfcode.final subject cells.gz [cells.gz ...] [--sims a.json ...] [--split dev_touched] """
import argparse, gzip, json
import numpy as np
from experiments.reach_dev.pool.m3lf.analyze import acc, equal, grp, rec
from experiments.reach_dev.pool.m3lf.open_text import key, score
from src.metrics.h1_h2 import per_sample_fourgram_repeat
from src.metrics.short_answer import evaluate_short_answer_compliance

OPEN, B = ('infchat', 'newopen'), 20000


def read(files):
    for f in files:
        for l in gzip.open(f, 'rt'):
            if l.strip():
                yield json.loads(l)


def interval(v, seed=0):
    I = np.random.default_rng(seed).integers(0, len(v), (B, len(v))); m = np.nanmean(v[I], 1)
    return np.nanmean(v), *np.nanpercentile(m, [2.5, 97.5])


def short(r, items):
    e = [evaluate_short_answer_compliance(t or '', items[r['id']]) for t in r['texts']]
    return dict(compliance=100 * np.mean([x['compliant'] for x in e]), too_long=100 * np.mean([x['overshoot'] for x in e]), rep4=np.mean([per_sample_fourgram_repeat(t or '') for t in r['texts']]),
                words=np.mean([x['word_len'] for x in e]), strings=len({t.strip().lower() for t in r['texts']}))


def table(D, subject, scores, pair={}, show='{:.2f}', d='{:+.2f} [{:+.2f}, {:+.2f}]', skip=()):
    """D[arm][unit][cell] = row; a unit is a question or prompt, a cell is (prompt mode, seed). Every arm is compared on the cells it shares with the subject."""
    arms = sorted(set(D) - set(skip), key=lambda a: (a != subject, a)); out = {}
    for a in arms:
        cells = [r for u in D[a].values() for r in u.values()]
        print(f'{a:14s} {len(D[a]):4d} x {len(cells) / len(D[a]):.1f} ', '  '.join(f'{n} {show.format(np.nanmean([f(r) for r in cells]))}' for n, f in scores.items()))
    for a in arms[1:]:
        both = {u: [c for c in D[subject].get(u, {}) if c in D[a][u]] for u in D[a]}
        both = {u: c for u, c in both.items() if c}; line = []
        for n, f in [*((n, lambda x, y, f=f: f(x) - f(y)) for n, f in scores.items()), *pair.items()]:
            v = np.array([np.nanmean([f(D[subject][u][c], D[a][u][c]) for c in cs]) for u, cs in both.items()])
            out[a, n] = interval(v); line.append(f'{n} ' + d.format(*out[a, n]))
        print(f'  - {a:12s} {len(both)} units | ', ' | '.join(line))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('subject'); ap.add_argument('files', nargs='+'); ap.add_argument('--sims', nargs='*', default=[]); ap.add_argument('--split', nargs='*')
    ap.add_argument('--arms', nargs='*')
    a = ap.parse_args(); rows = [r for r in read(a.files) if (not a.split or r['split'] in a.split) and (not a.arms or r['arm'] in (a.subject, *a.arms))]
    closed, opened, sims, brief = {}, {}, {}, {}
    items = {r['id']: r for r in map(json.loads, filter(str.strip, open('data/short_answer_suite.jsonl')))}
    for s in a.sims:
        sims.update(json.load(open(s)))
    for r in rows:
        if r.get('groups') is not None:
            for mode in (r['prompt_mode'], 'both prompts'):
                closed.setdefault(mode, {}).setdefault(r['arm'], {}).setdefault(r['id'], {})[r['prompt_mode'], r['seed']] = r
        elif r['data'] == 'short':
            brief.setdefault(r['arm'], {}).setdefault(r['id'], {})[r['seed']] = short(r, items)
        elif r['data'] in OPEN and key(r) in sims:
            opened.setdefault(r['data'], {}).setdefault(r['arm'], {}).setdefault(r['id'], {})[r['seed']] = score(r['texts'], sims[key(r)])
    for mode, D in closed.items():
        print('\n== closed questions,', mode); table(D, a.subject, {'acc': acc, 'recall': rec, 'groups': grp}, {'equal-hit': equal})
    for data, D in opened.items():
        names = ('svp', 'distinct', 'both_valid', 'distance', 'rep4', 'words')
        print('\n== open-ended,', data); table(D, a.subject, {n: (lambda s, n=n: s[n]) for n in names}, show='{:.4f}', d='{:+.4f} [{:+.4f}, {:+.4f}]')
    if a.subject in brief:
        print('\n== short prompts'); table(brief, a.subject, {n: (lambda s, n=n: s[n]) for n in ('compliance', 'too_long', 'rep4', 'words', 'strings')}, show='{:.3f}', d='{:+.3f} [{:+.3f}, {:+.3f}]')


if __name__ == '__main__':
    main()
