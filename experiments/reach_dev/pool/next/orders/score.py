"""Scores what the B200 sent back, by PREREG.md. The reference answers are on this computer only. From the project root:
PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore -m experiments.reach_dev.pool.next.orders.score FILE.tar.gz"""
import json, math, sys, tarfile
import numpy as np
from experiments.reach_dev.pool.next import choose as C
from experiments.reach_dev.pool.next.branch import key
from experiments.reach_dev.pool.next.law import Lists
from experiments.reach_dev.pool.next.backward.bundle import STORED, stored
from experiments.reach_dev.pool.next.orders.bundle import HERE
from experiments.reach_dev.pool.next.twoway.score import above, ci
TRIED, CONTROLS = ['open'], ['left', 'sure']; LIMIT = 112
FIRST = '9b63ae1508fdb7572fe44ff72168ffae0b22b4c7cf4b7e2c52f0886eda636d37'  # b200_thu_tu: the same job with fewer workers


def shared(g):
    """do two accepted answers begin with the same word? Then the first cell cannot tell them apart"""
    first = [w[0] for w in (C.plain(a[0]).split() for a in g['answers']) if w]; return len(set(first)) < len(first)


def rows(path):
    with tarfile.open(path) as t:
        read = lambda end: t.extractfile(next(n for n in t.getnames() if n.endswith(end))).read().decode(); mark = [json.loads((HERE / 'package.json').read_text())['manifest'], FIRST]
        if read('/package.sha256').strip() not in mark: raise SystemExit('these rows come from another package')
        return [json.loads(l) for l in read('/cells.jsonl').split('\n') if l.strip()]


def listed(r, version):
    """{answer: [chance, best single chance, its log odds of Yes]}: spellings of one answer are added up, the mark is that of the likeliest spelling; a mixture is the mean over its orders, each with its share of the rows"""
    out, rules = {}, version.split('+')
    for rule in rules:
        for j, logp, used, _ in r['trees'][rule]:
            if used <= LIMIT // len(rules):
                v = out.setdefault(key(r['say'][j]), [0., -math.inf, 0., r['say'][j]]); p = math.exp(logp) / len(rules); v[0] += p
                if p > v[1]: v[1:] = p, r['marks'][j], r['say'][j]
    return out


class Side:
    """one model on both halves"""
    def __init__(self, R, m):
        self.w, self.base, self.found, self.late, self.rank, self.ids = {v: [] for v in TRIED + CONTROLS}, [], {v: [] for v in TRIED + CONTROLS}, [], {v: [] for v in TRIED + CONTROLS}, []
        for half in 'AB':
            C.open_half(half); d = C.Data(STORED[half], m, set(C.GOLD)); new = {r['id']: r for r in R if r['model'] == m and r['data'] == half}; lost = set(stored(m, half)) - set(new)
            if lost: raise SystemExit(f'{m} {half} is not complete: {len(lost)} missing')
            self.base += list(d.base); self.ids += d.ids; self.late += [shared(C.GOLD[i]) for i in d.ids]
            for v in self.w:
                at, S = [n for n, i in enumerate(d.ids) if i in new], []; S = [listed(new[d.ids[n]], v) for n in at]; keep = [k for k, s in enumerate(S) if s]; at, S = [at[k] for k in keep], [S[k] for k in keep]
                T = Lists([[C.right(d.ids[n], a[3]) for a in s.values()] for n, s in zip(at, S)]); q = T.soft(T.pad([[math.log(a[0]) + a[2] for a in s.values()] for s in S])); a, k = T.value(q)
                out, seen = np.array(d.real, float), np.full(len(d.ids), 0.); out[at] = np.stack([a, k, 100 * k / d.size[at]], 1); seen[at] = T.hot.max(1).sum(1); self.w[v] += list(out); self.found[v] += list(seen)
                for r, s in enumerate(S):
                    y = T.right[r][T.on[r]]
                    if y.any() and not y.all(): self.rank[v].append(above(np.log([x[0] for x in s.values()]), y))
        self.base, self.late = np.array(self.base), np.array(self.late); self.w = {v: np.array(x) for v, x in self.w.items()}; self.found = {v: np.array(x) for v, x in self.found.items()}


def main(path):
    R = rows(path); D = {m: Side(R, m) for m in C.MODELS}; assert D['llada'].ids == D['dream'].ids; late = D['llada'].late
    old = [(m, h, i, a) for m in C.MODELS for h in 'AB' for i, a in stored(m, h).items()]; new = {(r['model'], r['id']): r for r in R}; print('answers of the stored left tree that the left tree finds again: %.2f' % np.mean([np.mean([x['key'] in {key(t) for t in (new[m, i]['say'][j] for j, *_ in new[m, i]['trees']['left'])} for x in a]) for m, h, i, a in old]))
    print('seconds of a tree, median, in the order left, sure, open:', {m: [round(float(x), 2) for x in np.median([r['seconds'][:3] for r in R if r['model'] == m], 0)] for m in C.MODELS})
    print(f'\n{len(late)} questions, {late.sum()} with two accepted answers that begin with the same word. Accuracy, different right answers, recall at 8 on LLaDA | Dream || right answers in the tree || a right answer above a wrong one by p alone')
    print('   %-11s' % 'SCOUT', ' | '.join('%5.2f %.3f %5.2f' % tuple(s.base.mean(0)) for s in D.values()))
    for v in TRIED + CONTROLS: print('   %-11s' % v, ' | '.join('%5.2f %.3f %5.2f' % tuple(s.w[v].mean(0)) for s in D.values()), '||', ' | '.join('%.3f' % s.found[v].mean() for s in D.values()), '||', ' | '.join('%.3f' % np.mean(s.rank[v]) for s in D.values()))
    gain = lambda a, b: np.mean([s.w[a] - s.w[b] for s in D.values()], 0); say = lambda g, level=.95: ' | '.join('%s %+.3f [%+.3f, %+.3f]' % (n, *ci(g[:, k], level)) for k, n in enumerate(C.MEASURES))
    print('\n1. against the usual order of a diffusion model (sure), both models together, 95%'); [print('   %-11s' % v, say(gain(v, 'sure'))) for v in ['left'] + TRIED]
    print('\n2. against the order of an autoregressive model (left), both models together, 95%'); kept = None
    for v in TRIED:
        g = gain(v, 'left'); fine = all((s.w[v] - s.w['left']).mean(0)[[0, 2]].min() >= 0 for s in D.values()) and ci(g[:, 1])[1] > 1e-9; kept = kept or (v if fine else None); print('   %-11s' % v, say(g), '| kept' if fine else '')
        for name, u in (('two begin with the same word', late), ('none do', ~late)): print('      %-32s' % name, say(g[u]))
        print('      right answers in the tree %+.3f [%+.3f, %+.3f]' % ci(np.mean([s.found[v] - s.found['left'] for s in D.values()], 0)))
    print('\nkept:', kept or 'nothing; the order of an autoregressive model is as good')


if __name__ == '__main__': main(sys.argv[1])
