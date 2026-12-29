"""Scores what the B200 sent back, by PREREG.md. The reference answers are on this computer only. From the project root:
PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore -m experiments.reach_dev.pool.next.lines.score choose|confirm FILE.tar.gz      confirm opens half B once, for the version that choose has written down"""
import json, math, sys, tarfile
import numpy as np
from experiments.reach_dev.pool.next import choose as C
from experiments.reach_dev.pool.next.branch import key
from experiments.reach_dev.pool.next.law import Lists
from experiments.reach_dev.pool.next.backward.bundle import STORED, stored
from experiments.reach_dev.pool.next.lines.bundle import HERE
from experiments.reach_dev.pool.next.twoway.score import above, ci
WAYS = dict(base=('usual', None), lines=('lines', None), verdict=('usual', 'verdict'), both=('lines', 'verdict'), first=('first', None), dialog=('usual', 'dialog'), **{'first+dialog': ('first', 'dialog')})
TRIED, RIVAL = ('lines', 'verdict', 'both'), dict(lines='first', verdict='dialog', both='first+dialog')


def rows(path):
    with tarfile.open(path) as t:
        read = lambda end: t.extractfile(next(n for n in t.getnames() if n.endswith(end))).read().decode()
        if read('/package.sha256').strip() != json.loads((HERE / 'package.json').read_text())['manifest']: raise SystemExit('these rows come from another package')
        return [json.loads(l) for l in read('/cells.jsonl').split('\n') if l.strip()]


def listed(r, way):
    """{answer: [chance, best single chance, mark, text]}; spellings of one answer are added up, the mark is that of the likeliest spelling"""
    tree, more = WAYS[way]; out = {}; second = dict(verdict=lambda j: r['verdict'][j][0] - r['verdict'][j][1] + r['verdict'][j][2], dialog=lambda j: r['marks']['dialog~'][j]).get(more, lambda j: 0.)
    for j, logp, _, _ in r['trees'][tree]:
        v = out.setdefault(key(r['say'][j]), [0., -math.inf, 0., '']); p = math.exp(logp); v[0] += p
        if p > v[1]: v[1:] = p, r['marks']['conditions~'][j] + second(j), r['say'][j]
    return out


class Side:
    """one model on one half that is open"""
    def __init__(self, R, m, half):
        d = C.Data(STORED[half], m, set(C.GOLD)); new = {r['id']: r for r in R if r['model'] == m and r['data'] == half}; lost = set(stored(m, half)) - set(new); self.scout, self.w, self.found, self.rank = np.array(d.base), {}, {}, {}
        if lost: raise SystemExit(f'{m} {half} is not complete: {len(lost)} missing')
        for way in WAYS:
            X = [(n, s) for n, i in enumerate(d.ids) if i in new for s in [listed(new[i], way)] if s]; at = np.array([n for n, _ in X]); T = Lists([[C.right(d.ids[n], a[3]) for a in s.values()] for n, s in X])
            a, k = T.value(T.soft(T.pad([[math.log(a[0]) + a[2] for a in s.values()] for _, s in X]))); out, seen = np.array(d.real, float), np.zeros(len(d.ids)); out[at] = np.stack([a, k, 100 * k / d.size[at]], 1); seen[at] = T.hot.max(1).sum(1); self.w[way], self.found[way] = out, seen
            marks = [(np.array([x[2] for x in s.values()]), T.right[r][T.on[r]]) for r, (_, s) in enumerate(X)]; self.rank[way] = np.mean([above(x, y) for x, y in marks if y.any() and not y.all()])


def main(do, path):
    R, half = rows(path), dict(choose='A', confirm='B')[do]; chosen, opened = HERE / 'chosen.json', HERE / 'B_opened.json'
    if do == 'confirm':
        pick = json.loads(chosen.read_text())['version']
        if not pick: raise SystemExit('nothing was chosen on half A; half B stays closed')
        opened.write_text(json.dumps(dict(version=pick)))
    C.open_half(half); D = {m: Side(R, m, half) for m in C.MODELS}; line = lambda f: ' | '.join(f(s) for s in D.values())
    print(f'half {half}, {len(C.GOLD)} questions. Accuracy, different right answers, recall at 8 on LLaDA | Dream || right answers in the tree || a right answer above a wrong one by the marks alone\n   {"SCOUT":13}', line(lambda s: '%5.2f %.3f %5.2f' % tuple(s.scout.mean(0))))
    for w in WAYS: print(f'   {w:13}', line(lambda s: '%5.2f %.3f %5.2f' % tuple(s.w[w].mean(0))), '||', line(lambda s: '%.3f' % s.found[w].mean()), '||', line(lambda s: '%.3f' % s.rank[w]))
    pool = lambda a, b, level: ' | '.join('%s %+.3f [%+.3f, %+.3f]' % (n, *ci(np.mean([s.w[a] - s.w[b] for s in D.values()], 0)[:, k], level)) for k, n in enumerate(C.MEASURES)); print('\nboth models together, 95%')
    for w in TRIED: print(f'   {w} - base:', pool(w, 'base', .95)); print(f'   {w} - {RIVAL[w]}:', pool(w, RIVAL[w], .95))
    if do == 'choose':
        z = {}
        for w in TRIED: g = [s.w[w] - s.w['base'] for s in D.values()]; z[w] = min(v[:, k].mean() / max(v[:, k].std(ddof=1) / len(v) ** .5, 1e-9) for v in g for k in (0, 2))
        best = max(z, key=z.get); best = best if z[best] > 0 else None; chosen.write_text(json.dumps(dict(version=best, weakest=z))); return print('\nweakest of the four gains, in standard errors:', {k: round(float(v), 2) for k, v in z.items()}, '\nchosen:', best or 'nothing, half B stays closed')
    g = [s.w[pick] - s.w['base'] for s in D.values()]; both = np.mean(g, 0); fine = [ci(both[:, k], .975)[1] > 1e-9 and min(v[:, k].mean() for v in g) > 0 for k in (0, 2)]; print(f'\n{pick} - base, 97.5%:', pool(pick, 'base', .975)); print('accuracy and recall both higher:', fine, '->', 'TAKEN' if all(fine) else 'NOT TAKEN')
    print('owed to the diffusion model (more different right answers than', RIVAL[pick] + '):', bool(ci(np.mean([s.w[pick] - s.w[RIVAL[pick]] for s in D.values()], 0)[:, 1], .95)[1] > 1e-9))


if __name__ == '__main__': main(*sys.argv[1:3])
