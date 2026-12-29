"""Scores what the B200 sent back, by PREREG.md. The reference answers are on this computer only. From the project root:
PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore -m experiments.reach_dev.pool.next.twoway.score choose|confirm FILE.tar.gz

choose    half A: what each direction brings, and the version that the rule takes (written to chosen.json). Rows of half B are counted, not opened
confirm   opens half B for that one version. X16 was confirmed on the same questions, so the intervals are at 97.5% instead of 95%"""
import json, sys, tarfile, time
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.next import choose as C
from experiments.reach_dev.pool.next.law import Lists
from experiments.reach_dev.pool.next.b200.score import equal
HERE = C.N / 'twoway'; STORED = dict(A=C.N / 'b200/gop', B=C.N / 'b200/gop_B'); CAP = 6.9
NOW = ('left', 'c+l', 1); VERSIONS = [(s, 'c+l', 1) for s in ('left', 'both')] + [(s, k, t) for s in ('left', 'both') for k in ('b+l', 'c+b+l') for t in (1, 3, 10)]  # search, checks, scale of the way back
title = lambda v: f"{ {'left': 'one order ', 'both': 'four orders'}[v[0]]:11s} {v[1]:6s}" + (f' back/{v[2]}' if 'b' in v[1] else '')


def rows(path):
    with tarfile.open(path) as t:
        read = lambda end: t.extractfile(next(n for n in t.getnames() if n.endswith(end))).read().decode(); mark = json.loads((HERE / 'package.json').read_text())['manifest']
        if read('/package.sha256').strip() != mark: raise SystemExit('these rows come from another package')
        return [json.loads(l) for l in read('/cells.jsonl').split('\n') if l.strip()]


class Side:
    """one model on one half: the stored list of X16 and the list of the four orders, with the same three checks"""
    def __init__(self, m, half, new):
        self.d = C.Data(STORED[half], m, set(C.GOLD)); d = self.d; J = {r['id']: r for r in map(json.loads, open(STORED[half] / f'a2_{m}.jsonl'))}; self.new = [new[i] for i in d.ids]; self.lists = {}
        cut = lambda v: np.clip(v, -CAP, CAP); old = d.lists['X16']; stored = dict(zip(old['at'].tolist(), range(len(old['at']))))
        for name in ('left', 'both'):
            at, say, p, c, l, b = [], [], [], [], [], []
            for n, (i, r) in enumerate(zip(d.ids, self.new)):
                if not d.short[n] or name == 'left' and n not in stored or name == 'both' and len(r['list']) < 2: continue  # the locked SCOUT answers
                if name == 'left': k = stored[n]; v = J[i]['lists']['X16']; t = [J[i]['say'][j] for j in v['at']]; w = old['p'][k][:len(t)]; one, odds = v['even']['conditions~'], v['odds'][:4]
                else: t = [a['text'] for a in r['list']]; w = np.log([a['p'] for a in r['list']]); one, odds = r['even']['conditions~'], r['odds']
                way = np.array([sum(r['back'][C.key(x)][0]) for x in t]); at.append(n); say.append(t); p.append(w); c.append(cut(np.array(one))); l.append(cut(np.mean(odds, 0))); b.append(way - way.mean())
            T = Lists([[C.right(d.ids[n], x) for x in t] for n, t in zip(at, say)]); self.lists[name] = dict(at=np.array(at), say=say, T=T, p=T.pad(p, 0.), c=T.pad(c, 0.), l=T.pad(l, 0.), b=T.pad(b, 0.))

    def judged(self, v): l = self.lists[v[0]]; return sum(dict(c=l['c'], l=l['l'], b=np.clip(l['b'] / v[2], -CAP, CAP))[k] for k in v[1].split('+')) / len(v[1].split('+'))
    def share(self, v): l = self.lists[v[0]]; return l['T'].soft(l['p'] / 4 + 2.5 * self.judged(v))

    def worth(self, v):
        """accuracy, different right answers, recall at 8 of every question: exact expectations over eight independent drafts; the locked SCOUT where there is no list"""
        l, out = self.lists[v[0]], np.array(self.d.real); a, k = l['T'].value(self.share(v)); out[l['at']] = np.stack([a, k, 100 * k / self.d.size[l['at']]], 1); return out

    def pool(self, name):
        """different right answers in the list of every question"""
        l, out = self.lists[name], np.zeros(len(self.d.ids)); T = l['T']; out[l['at']] = T.hot.max(1).sum(1); return out


def ci(v, level=.95): g = np.random.default_rng(0); b = v[g.integers(len(v), size=(10000, len(v)))].mean(1); return v.mean(), *np.quantile(b, [(1 - level) / 2, (1 + level) / 2])
def se(v): return max(v.std(0, ddof=1) / len(v) ** .5, 1e-9)
def ranks(x): return np.argsort(np.argsort(x))
def above(s, y): a, b = s[y], s[~y]; return np.mean((a[:, None] > b[None]) + .5 * (a[:, None] == b[None]))


def load(R, half):
    want = {r['id'] for r in map(json.loads, open(C.N / 'questions_dev.jsonl')) if r['half'] == half}; lost = {m: len(want - {r['id'] for r in R if r['model'] == m and r['data'] == half and r['arm'] == 'twoway'}) for m in C.MODELS}
    if any(lost.values()): raise SystemExit(f'half {half} is not complete, nothing is scored: missing {lost}')
    C.open_half(half); return {m: Side(m, half, {r['id']: r for r in R if r['model'] == m and r['data'] == half and r['arm'] == 'twoway'}) for m in C.MODELS}


def same(R):
    """the stored tree against the one that was made again on this machine"""
    for m in C.MODELS:
        A, J = ({r['id']: r for r in map(json.loads, open(STORED['A'] / f'{k}_{m}.jsonl'))} for k in ('a1', 'a2')); X = [r for r in R if r['model'] == m and r['arm'] == 'again' and r['short'] and 'X16' in J[r['id']]['lists']]
        old = [[J[r['id']]['say'][j] for j in J[r['id']]['lists']['X16']['at']] for r in X]; new = [[a['text'] for a in r['list']] for r in X]; gap = [abs(x - y) for r, o, n in zip(X, old, new) if o == n for x, y in zip(np.ravel(J[r['id']]['lists']['X16']['odds'][:4]), np.ravel(r['odds']))]
        print(f'{m}: stored tree made again on {len(X)} questions, {sum(o == n for o, n in zip(old, new))} lists are the same, largest change of a mark {max(gap, default=0):.2f}')


def parts(D):
    """what each direction brings, before any choice"""
    for m, s in D.items():
        a, b = s.pool('left'), s.pool('both'); extra = np.array([r['note']['extra'] for r in s.new if r.get('note')]); print(f'\n== {m}: {len(s.d.ids)} questions, a list in {len(s.lists["left"]["at"])} (one order) and {len(s.lists["both"]["at"])} (four orders), both from at most 112 rows')
        print('   search: right answers in the list %.3f with one order, %.3f with four; four minus one %+.3f [%+.3f, %+.3f]' % (a.mean(), b.mean(), *ci(b - a)), f'| more in {np.sum(b > a)} questions, fewer in {np.sum(b < a)} | the orders disagree: median {np.median(extra):.2f}, nine tenths of the questions below {np.quantile(extra, .9):.2f}')
        l = s.lists['left']; T = l['T']; y = T.right & T.on; use = [r for r in range(T.n) if y[r].any() and (T.on[r] & ~y[r]).any()]; many = [r for r in range(T.n) if T.on[r].sum() > 3]
        for name, v in (('log chance of the usual order', l['p']), ('conditions', l['c']), ('list', l['l']), ('conditions and list (now)', s.judged(NOW)), ('the way back', l['b']), ('list and the way back /3', s.judged(('left', 'b+l', 3)))):
            q = np.array([above(v[r][T.on[r]], y[r][T.on[r]]) for r in use]); print('   check:  %-30s ranks a right answer above a wrong one %.3f [%.3f, %.3f] | rank correlation with the usual order %+.2f | spread in a question %.2f' % (name, *ci(q), np.mean([np.corrcoef(ranks(v[r][T.on[r]]), ranks(l['p'][r][T.on[r]]))[0, 1] for r in many]), np.mean([v[r][T.on[r]].std() for r in many])))


def table(D):
    base = {m: s.worth(NOW) for m, s in D.items()}; out = []
    for v in VERSIONS:
        w = {m: s.worth(v) for m, s in D.items()}; t = [(w[m] - base[m])[:, k].mean() / se((w[m] - base[m])[:, k]) for m in D for k in (0, 2)] if v != NOW else [0.]; out.append((min(t), v))
        print(f'   {title(v)}', ' | '.join('%s Acc %5.2f answers %.3f R@8 %.2f' % (m, *w[m].mean(0)) for m in D), '| weakest of the four gains over X16 %+.2f s.e.' % min(t) if v != NOW else '| X16')
    return out


def choose(R):
    print('rows of half B, not opened:', sum(r['data'] == 'B' for r in R)); same(R); D = load(R, 'A'); parts(D); print('\nversions on half A (SCOUT: ' + ', '.join('%s Acc %.2f answers %.3f R@8 %.2f' % (m, *s.d.base.mean(0)) for m, s in D.items()) + ')'); T = table(D); top, v = max(T)
    took = v if top >= 1 else NOW; (HERE / 'chosen.json').write_text(json.dumps(dict(version=took, weakest=round(float(top), 3), time=time.strftime('%d/%m/%Y %H:%M'))))
    print('\ntaken:', title(took), '(X16 stays: no version is at least one s.e. above it in accuracy and in recall at 8 on both models)' if took == NOW else ''); return took


def confirm(R):
    v = tuple(json.loads((HERE / 'chosen.json').read_text())['version']); mark = HERE / 'B_opened.json'
    if v == NOW: raise SystemExit('X16 stays; half B is not opened')
    if mark.exists() and tuple(json.loads(mark.read_text())['version']) != v: raise SystemExit('half B has already been opened for another version')
    if len({(r['model'], r['id']) for r in R if r['data'] == 'B'}) < 650: raise SystemExit('half B is not complete; it stays closed')
    if not mark.exists(): mark.write_text(json.dumps(dict(version=v, time=time.strftime('%d/%m/%Y %H:%M:%S'))))
    D, passed, g = load(R, 'B'), True, np.random.default_rng(1); print('version:', title(v))
    for m, s in D.items():
        w, old, base = s.worth(v), s.worth(NOW), s.d.base; print(f'\n== {m}, {len(s.d.ids)} questions of half B\n' + '\n'.join('   %-6s Acc %5.2f answers %.3f R@8 %.2f' % (n, *x.mean(0)) for n, x in (('SCOUT', base), ('X16', old), ('new', w)))); low = []
        for k, name in enumerate(C.MEASURES): a = ci((w - base)[:, k], .975); low.append(a[1]); print('   %-24s new minus SCOUT %+.3f [%+.3f, %+.3f] at 97.5%% | new minus X16 %+.3f [%+.3f, %+.3f] at 95%%' % (name, *a, *ci((w - old)[:, k])))
        l, q, level = s.lists[v[0]], s.share(v), []
        for r, n in enumerate(l['at']):  # eight real drafts of SCOUT against eight draws of the new version, twenty times, at equal numbers of right drafts
            a = [k for k in (C.right(s.d.ids[n], t) for t in s.d.S[s.d.ids[n]]['texts']) if k >= 0]; name = np.where(l['T'].right[r], l['T'].hot[r].argmax(-1), -1); x = []
            for _ in range(20): b = [int(name[j]) for j in g.choice(l['T'].a, C.K, p=q[r]) if name[j] >= 0]; e = min(len(a), len(b)); x.append(equal(b, e) - equal(a, e))
            level.append(np.mean(x))
        print('   different right answers at equal numbers of right drafts: %+.3f [%+.3f, %+.3f]' % ci(np.array(level))); here = low[0] > 0 and low[2] > 0 and (w - old)[:, 0].mean() > 0 and (w - old)[:, 2].mean() > 0; passed &= here; print('   this model:', 'PASSES' if here else 'does not pass')
    print('\nACCEPTED' if passed else '\nX16 stays'); return passed


if __name__ == '__main__': {'choose': choose, 'confirm': confirm}[sys.argv[1]](rows(sys.argv[2]))
