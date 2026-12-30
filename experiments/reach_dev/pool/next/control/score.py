"""Scores the two controls against TWIG by PREREG.md and writes KET_QUA.md and summary.json.
usage, from the project root: python -m experiments.reach_dev.pool.next.control.score RESULT_FOLDER TWIG_FOLDER OUT_FOLDER
RESULT_FOLDER is ket_qua_doi_chung, TWIG_FOLDER is ket_qua_twig. Neither they nor the runs of 26 December are in the repository.

Seeds are averaged first. Intervals: 95% bootstrap over questions or prompts, each model on its own."""
import collections, gzip, json, sys
from pathlib import Path
import numpy as np
from src.metrics.h1_h2 import per_sample_fourgram_repeat as repeats
from src.metrics.knowledge import classify_open_outcome_symmetric as kind
from experiments.reach_dev.pool.m3lf.open_text import score as parts
from experiments.reach_dev.pool.next.unified import pack, score as unified
HERE = Path(__file__).resolve().parent; NIGHT = HERE.parents[1] / 'lfcode/night/b200/gop'; TWO, MODELS, ci = unified.TWO, unified.MODELS, unified.ci
NAMES = dict(det_post='Det', egi_paper='EGI', lead='Prefix', egi_lead='EGI + viết tiếp', twig='TWIG')
SHORT = ('Acc', 'Pass@8', '#Ans', 'R@8', 'cùng số câu đúng'); LONG = ('SVP', 'cặp dùng được', 'khoảng cách', 'số ý', 'lặp', 'số từ', 'bản hỏng (%)')
say = lambda x, n=3: f'{x[0]:+.{n}f} [{x[1]:+.{n}f}, {x[2]:+.{n}f}]'
table = lambda head, rows: ['| ' + ' | '.join(head) + ' |', '|---|' + '---:|' * (len(head) - 1), *('| ' + ' | '.join(r) + ' |' for r in rows), '']


def short(folder, twig):
    D = unified.Data(twig, HERE.parent / 'unified'); ids = D.ids['q']; out = {}
    for r in pack.rows(folder / 'cells.jsonl'):
        if r['data'] == 'q': D.drafts['q', r['model'], r['arm'], r['id']][r['seed']] = [D.gold('q', r['id'], t) for t in r['texts']]
    passed = lambda c: 100 * np.mean([any(g is not None for g in b) for b in c.drafts])
    for m in TWO:
        C = {a: D.all('q', m, a) for a in ('det_post', 'lead', 'twig')}; assert all(len(c) == 496 and all(len(x.drafts) == 2 for x in c.values()) for c in C.values())
        for a, c in C.items(): v = np.mean([x.v for x in c.values()], 0); out[f'{m} {a}'] = [v[0], float(np.mean([passed(x) for x in c.values()])), v[1], v[2]]
        for a, b in (('twig', 'lead'), ('lead', 'det_post')):
            G = [[(d := C[a][i].v - C[b][i].v)[0], passed(C[a][i]) - passed(C[b][i]), d[1], d[2], C[a][i].same(C[b][i])] for i in ids]; out[f'{m} {a} - {b}'] = [ci(x) for x in np.array(G).T]
    return out


def long(folder, twig):
    V = collections.defaultdict(lambda: collections.defaultdict(dict)); out = {}; usable = lambda t: kind(t) == 'substantive' and repeats(t) < .05
    def put(m, a, seed, i, texts, sim): x = parts(texts, sim); V[m, a][i][int(seed)] = [*(x[k] for k in ('svp', 'both_valid', 'distance', 'distinct', 'rep4', 'words')), 100 - 100 * np.mean([usable((t or '').strip()) for t in texts])]
    old = json.loads((NIGHT / 'sims.json').read_text()); new, tree = ({r['key']: r['sim'] for r in pack.rows(f / 'long_sims.jsonl')} for f in (folder, twig))
    with gzip.open(NIGHT / 'cells_slim.jsonl.gz', 'rt') as f:
        for r in map(json.loads, f):
            if r['data'] == 'inftest' and r['model'] in TWO and r['arm'] in ('det_post', 'egi_paper', 'lead'): put(r['model'], r['arm'], r['seed'], r['id'], r['texts'], old['|'.join((r['model'], 'inftest', r['arm'], str(r['seed']), r['id']))])
    for r in pack.rows(folder / 'cells.jsonl'):
        if r['data'] == 'inftest': put(r['model'], r['arm'], r['seed'], r['id'], r['texts'], new['|'.join((r['model'], r['arm'], str(r['seed']), r['id']))])
    for r in pack.rows(twig / 'cells.jsonl'):
        if r['data'] == 'inftest' and r['arm'] == 'twig' and r['model'] in TWO:
            for s, t in r['drafts'].items(): put(r['model'], 'twig', s, r['id'], t, tree['|'.join((r['model'], 'twig', s, r['id']))])
    mean = lambda d: np.array([[np.nan if np.isnan(c).all() else np.nanmean(c) for c in np.array(list(d[i].values()), float).T] for i in sorted(d)])
    for m in TWO:
        for a in NAMES: assert len(V[m, a]) == 50 and all(sorted(x) == [404, 505, 606, 707, 808] for x in V[m, a].values()), (m, a)
        X = {a: mean(V[m, a]) for a in NAMES}; out.update({f'{m} {a}': np.nanmean(x, 0).tolist() for a, x in X.items()})
        for a, b in (('twig', 'lead'), ('twig', 'egi_lead'), ('egi_lead', 'egi_paper'), ('egi_lead', 'lead'), ('lead', 'det_post')): d = X[a] - X[b]; out[f'{m} {a} - {b}'] = [ci(c[~np.isnan(c)]) for c in d.T]
    return out


def main(folder, twig, to):
    folder, twig, to = map(Path, (folder, twig, to)); s = json.loads((folder / 'status.json').read_text()); A, B = short(folder, twig), long(folder, twig); to.mkdir(parents=True, exist_ok=True)
    T = ['# Kết quả hai lượt đối chứng', '', f"Cách đọc ghi trước trong PREREG.md. Đủ {s['have']}/{s['need']} ô. Trong ngoặc vuông: bootstrap 95% theo câu hỏi, từng mô hình riêng. Bản nháp hỏng: không trả lời được, hoặc lặp từ 5% 4-gram trở lên.", '']
    for title, R, names, digits in (('## 1. Prefix trên 496 câu QAMPARI', A, SHORT, (2, 2, 3, 2, 3)), ('## 2. Infinity-Chat, 50 yêu cầu', B, LONG, (3, 3, 3, 2, 3, 0, 1))):
        T += [title, ''] + table(['', *names[:len(R['llada twig'])]], [[f'{MODELS[k.split()[0]]}, {NAMES[k.split()[1]]}', *(f'{x + 1e-9:.{n}f}' for x, n in zip(v, digits))] for k, v in R.items() if ' - ' not in k])
        T += table(['Hiệu', *names], [[f"{MODELS[(w := k.split())[0]]}, {NAMES[w[1]]} trừ {NAMES[w[3]]}", *(say(x, n) for x, n in zip(v, digits))] for k, v in R.items() if ' - ' in k])
    (to / 'KET_QUA.md').write_text('\n'.join(T), encoding='utf-8'); (to / 'summary.json').write_text(json.dumps(dict(short=dict(names=SHORT, **A), long=dict(names=LONG, **B)), ensure_ascii=False, indent=1), encoding='utf-8'); print('\n'.join(T))


if __name__ == '__main__': main(*sys.argv[1:4])
