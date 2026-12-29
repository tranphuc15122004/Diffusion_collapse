"""Scores what the B200 sent back, by PREREG.md, against p x odds and SCOUT from the last run. The reference answers are on this computer only. From the project root:
PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore -m experiments.reach_dev.pool.next.rivals.score FILE.tar.gz ket_qua_thu_tu.tar.gz"""
import collections, json, math, sys, tarfile
from math import comb
import numpy as np
from experiments.reach_dev.pool.next import choose as C
from experiments.reach_dev.pool.next.backward.bundle import STORED
from experiments.reach_dev.pool.next.orders import score as S
from experiments.reach_dev.pool.next.rivals.plan import ARMS, SEEDS
from experiments.reach_dev.pool.next.rivals.bundle import HERE
from experiments.reach_dev.pool.next.twoway.score import ci
K, TIMES = 8, 200


def rows(path):
    with tarfile.open(path) as t:
        read = lambda end: t.extractfile(next(n for n in t.getnames() if n.endswith(end))).read().decode()
        if read('/package.sha256').strip() != json.loads((HERE / 'package.json').read_text())['manifest']: raise SystemExit('these rows come from another package')
        return [json.loads(l) for l in read('/cells.jsonl').split('\n') if l.strip()]


def unlike(hits, m): return sum(1 - comb(len(hits) - c, m) / comb(len(hits), m) for c in collections.Counter(hits).values()) if m else 0.


def main(path, trees):
    R, T = {(r['model'], r['arm'], r['seed'], r['id']): r['texts'] for r in rows(path)}, S.rows(trees); W, late = {}, None
    for m in C.MODELS:
        s = S.Side(T, m); ids, late = s.ids, s.late; lost = [1 for a in ARMS for x in SEEDS for i in ids if (m, a, x, i) not in R]; w = W[m] = dict(tree=s.w['left'], scout=s.base); law, old, size = {}, {}, {}
        if lost: raise SystemExit(f'{m} is not complete: {len(lost)} missing')
        for half in 'AB':
            C.open_half(half); d = C.Data(STORED[half], m, set(C.GOLD)); new = {r['id']: r for r in T if r['model'] == m and r['data'] == half}
            for n, i in enumerate(d.ids):
                size[i] = d.size[n]; a = list(S.listed(new[i], 'left').values()) if i in new else []; old[i] = [g for g in (C.right(i, t) for t in d.S[i]['texts']) if g >= 0]
                if a: q = np.log([x[0] for x in a]) + np.array([x[2] for x in a]); q = np.exp(q - q.max()); law[i] = q / q.sum(), np.array([C.right(i, x[3]) for x in a])
            for a in ARMS:
                for x in SEEDS:
                    for i in d.ids: g = [C.right(i, t) if t else -1 for t in R[m, a, x, i]]; R[m, a, x, i] = [y for y in g if y >= 0]
        rng = np.random.default_rng(0); mine = {i: [[int(y) for y in g if y >= 0] for g in law[i][1][rng.choice(len(law[i][0]), (TIMES, K), p=law[i][0])]] if i in law else [old[i]] for i in ids}
        for a in ARMS:
            w[a] = np.array([np.mean([(100 * len(h) / K, len(set(h)), 100 * len(set(h)) / size[i]) for h in (R[m, a, x, i] for x in SEEDS)], 0) for i in ids])
            w['same ' + a] = np.array([np.mean([unlike(g, k) - unlike(h, k) for h in (R[m, a, x, i] for x in SEEDS) for g in mine[i] for k in [min(len(g), len(h))]]) for i in ids])
    both = lambda f, u=slice(None): np.mean([f(W[m])[u] for m in W], 0); say = lambda v, level=.95: '%+.3f [%+.3f, %+.3f]' % tuple(ci(v, level)); names = dict(det_post='Det', egi_paper='EGI', egi_check='EGI + check', scout='SCOUT', tree='p x odds')
    for title, u in (('all questions', np.ones(len(late), bool)), ('two accepted answers share the first word', late)):
        print(f'{title}, {int(u.sum())}: accuracy, different right answers, recall at 8 on LLaDA | Dream'); [print(f'   {n:12}', ' | '.join('%5.2f %.3f %5.2f' % tuple(W[m][a][u].mean(0)) for m in W)) for a, n in names.items()]
        for a in ('det_post', 'egi_paper', 'egi_check', 'scout'): print(f'   p x odds - {names[a]}:', ' | '.join(f'{k} {say(both(lambda w: w["tree"] - w[a], u)[:, j])}' for j, k in enumerate(C.MEASURES)))
    for a in ARMS: print(f'different answers at the same number of right drafts, p x odds - {names[a]}:', say(both(lambda w: w['same ' + a])), '| by model', ' | '.join('%+.3f' % W[m]['same ' + a].mean() for m in W))
    more = lambda a: bool(ci(both(lambda w: w['tree'] - w[a])[:, 1], .95)[1] > 1e-9 and min((W[m]['tree'] - W[m][a])[:, 1].mean() for m in W) > 0)
    ok = {'1 more different right answers than Det and EGI': more('det_post') and more('egi_paper'), '2 accuracy not below Det where answers part later': bool(min((W[m]['tree'] - W[m]['det_post'])[late, 0].mean() for m in W) >= 0), '3 more different right answers than EGI + check': more('egi_check'), '4 less repetition than EGI': bool(ci(both(lambda w: w['same egi_paper']), .95)[1] > 1e-9)}
    [print(('YES ' if v else 'NO  '), k) for k, v in ok.items()]; print('p x odds may replace SCOUT:', all(list(ok.values())[:3]))


if __name__ == '__main__': main(*sys.argv[1:3])
