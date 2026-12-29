"""Scores what the B200 sent back, by PREREG.md. The reference answers are on this computer only. From the project root:
PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore -m experiments.reach_dev.pool.next.backward.score choose|confirm FILE.tar.gz

choose    half A: what the backward order knows, against the usual order on the same answers, and the version that the rule takes (written to chosen.json). Rows of half B are counted, not opened
confirm   opens half B for that one version. X16 was confirmed on the same questions, so the intervals against SCOUT are at 97.5% instead of 95%

Both models answer the same questions. Where an interval decides, the gain of a question is its mean over the two models, and questions are drawn again"""
import json, sys, tarfile, time
import numpy as np
from experiments.reach_dev.pool.next import choose as C
from experiments.reach_dev.pool.next.law import Lists
from experiments.reach_dev.pool.next.b200.score import equal
from experiments.reach_dev.pool.next.backward.bundle import HERE, STORED, stored
from experiments.reach_dev.pool.next.twoway.score import above, ci, ranks, se
WAYS = ('steps', 'whole')
VERSIONS = ['sqrt(p x steps)', 'p x steps', 'sqrt(p x whole)', 'p x whole', 'p x odds'] + [f'{v} x odds' for v in ('sqrt(p x steps)', 'p x steps', 'sqrt(p x whole)', 'p x whole')]  # in this order: the first one within half a standard error of the best is taken
CONTROLS = ['sqrt(p x usual)', 'p x usual', 'sqrt(p x usual) x odds', 'p x usual x odds', 'sqrt(p x again)', 'p x again', 'sqrt(p)', 'sqrt(p) x odds', 'p']  # same answers, same formula, only one factor differs; never taken. usual: PMI of Holtzman et al.; again: DiSE
usual = lambda v: next((v.replace(w, 'usual') for w in WAYS if w in v), None)


def rows(path):
    with tarfile.open(path) as t:
        read = lambda end: t.extractfile(next(n for n in t.getnames() if n.endswith(end))).read().decode(); mark = json.loads((HERE / 'package.json').read_text())['manifest']
        if read('/package.sha256').strip() != mark: raise SystemExit('these rows come from another package')
        return [json.loads(l) for l in read('/cells.jsonl').split('\n') if l.strip()]


class Side:
    """one model on one half: every finished answer of the stored tree with what the two orders say about it"""
    def __init__(self, m, half, new):
        self.d = d = C.Data(STORED[half], m, set(C.GOLD)); S = stored(m, half); self.at = np.array([n for n, i in enumerate(d.ids) if i in S]); self.new, self.say = [new[d.ids[n]] for n in self.at], [S[d.ids[n]] for n in self.at]
        assert all([a['text'] for a in v] == r['say'] for v, r in zip(self.say, self.new)), 'the answers are not those of the stored tree'
        self.T = T = Lists([[C.right(d.ids[n], a['text']) for a in v] for n, v in zip(self.at, self.say)]); self.x = dict(p=T.pad([np.log([a['p'] for a in v]) for v in self.say], 0.), odds=T.pad([r['marks'] for r in self.new], 0.), usual=T.pad([np.subtract(r['seen'], r['blind']) for r in self.new], 0.), blind=T.pad([r['blind'] for r in self.new], 0.), again=T.pad([r['again'] for r in self.new], 0.))
        for w in WAYS: self.x[w] = T.pad([[sum(a[w]) - sum(r['empty'][s][w]) for a, s in zip(r['answer'], r['of'])] for r in self.new], 0.)
        self.many = np.zeros(len(d.ids), bool); self.many[self.at] = T.hot.max(1).sum(1) > 1  # two or more right answers in the tree: the questions that the paper is about
        l = d.lists['X16']; self.old = d.worth('X16', l['T'].soft(l['p'] / 4 + 2.5 * d.judged('X16', 'conditions~+list:4')))

    def share(self, v):
        """the chance of every answer in one draft; v is the formula as it is written"""
        x, root = self.x, v[v.index('(') + 1:v.index(')')].split(' x ') if 'sqrt' in v else []; rest = v.split(') x ')[1:] if root else v.split(' x '); return self.T.soft(sum((x[k] / 2 for k in root), 0.) + sum((x[k] for k in rest), 0.))

    def worth(self, v): out = np.array(self.d.real); a, k = self.T.value(self.share(v)); out[self.at] = np.stack([a, k, 100 * k / self.d.size[self.at]], 1); return out


def load(R, half):
    new = {m: {r['id']: r for r in R if r['model'] == m and r['data'] == half and r['arm'] == 'backward'} for m in C.MODELS}; lost = {m: len(set(stored(m, half)) - set(new[m])) for m in C.MODELS}
    if any(lost.values()): raise SystemExit(f'half {half} is not complete, nothing is scored: missing {lost}')
    C.open_half(half); return {m: Side(m, half, new[m]) for m in C.MODELS}


def sound(R, D):
    """is this the machine and the text that we think it is"""
    Q = {r['id']: r['question'] for r in map(json.loads, open(C.N / 'questions_dev.jsonl'))}; print('masked text is the question itself in %d of %d rows' % (sum(r['masked'].strip() == Q[r['id']].strip() for r in R if 'masked' in r), sum('masked' in r for r in R)))
    for m, s in D.items():
        J = {r['id']: r for r in map(json.loads, open(STORED['A'] / f'a2_{m}.jsonl'))}; A = {r['id']: r for r in map(json.loads, open(STORED['A'] / f'a1_{m}.jsonl'))}; gap = [abs(x - J[r['id']]['one']['conditions'][J[r['id']]['say'].index(t)]) for r in s.new for t, x in zip(r['say'], r['marks']) if t in J[r['id']]['say']]
        X = [r for r in R if r['model'] == m and r['arm'] == 'again']; same = [({tuple(a) for a, _ in r['tree']}, {tuple(f['ids']) for f in A[r['id']]['tree'] if f['ended']}) for r in X]; sec = np.array([r['seconds'] for r in s.new]); use = np.array([np.diff([0, *r['rows']]) for r in s.new])
        print(f'{m}: stored tree made again on {len(X)} questions, {np.mean([len(a & b) / len(a | b) for a, b in same] or [0]):.2f} of the answers are the same | marks against the stored ones: median change {np.median(gap):.2f} | chance read one token a row against the tree: median change %.2f | seconds and rows, median: check %.2f (%d), backward %.2f (%d), usual order %.2f (%d), DiSE %.2f (%d)' % (np.median(np.concatenate([np.abs(np.subtract(r['seen'], [a['best'] for a in v])) for r, v in zip(s.new, s.say)])), *np.stack([np.median(sec, 0), np.median(use, 0)], 1).ravel()))


def parts(D):
    """what each order knows, before any choice"""
    even = lambda w: np.exp(-np.sum(w * np.log(np.maximum(w, 1e-30)))) / len(w)
    for m, s in D.items():
        T, x = s.T, s.x; y = T.right & T.on; use = [r for r in range(T.n) if y[r].any() and (T.on[r] & ~y[r]).any()]; print(f'\n== {m}: {len(s.d.ids)} questions, {T.n} answered from the tree with {T.on.sum(1).mean():.1f} answers each, {use and len(use)} with a right and a wrong one, {s.many.sum()} with two or more right ones')
        for name, k in (('p, the usual order', 'p'), ('the model checks the answer', 'odds'), ('BACKWARD, in steps', 'steps'), ('BACKWARD, all at once', 'whole'), ('usual order by Bayes (PMI)', 'usual'), ('once more, all in view (DiSE)', 'again')):
            q = np.array([above(x[k][r][T.on[r]], y[r][T.on[r]]) for r in use]); many = [r for r in range(T.n) if (T.on[r] & (x['usual'][r] != 0)).sum() > 3]
            print('   %-32s a right answer above a wrong one %.3f [%.3f, %.3f] | spread in a question %.2f | rank correlation with how often the answer comes without the question %+.2f' % (name, *ci(q), np.mean([x[k][r][T.on[r]].std() for r in many]), np.mean([np.corrcoef(ranks(x[k][r][T.on[r]]), ranks(x['blind'][r][T.on[r]]))[0, 1] for r in many])))
        q = np.array([above(x['steps'][r][T.on[r]], y[r][T.on[r]]) - above(x['usual'][r][T.on[r]], y[r][T.on[r]]) for r in use]); print('   what the order brings to the ranking, backward minus usual: %+.3f [%+.3f, %+.3f]' % ci(q))
        two = [(r, [np.logaddexp.reduce(x['p'][r][T.hot[r, :, g] > 0]) for g in np.flatnonzero(T.hot[r].any(0))], [x['steps'][r][T.hot[r, :, g] > 0].max() for g in np.flatnonzero(T.hot[r].any(0))]) for r in range(T.n) if s.many[s.at[r]]]; soft = lambda v: np.exp(np.array(v) - np.logaddexp.reduce(v)); a, b = (np.array([even(soft(v[k])) for v in two]) for k in (1, 2))
        print('   how evenly right answers share (1: all alike), %d questions: forward %.2f, backward %.2f; backward minus forward %+.2f [%+.2f, %+.2f]' % (len(two), a.mean(), b.mean(), *ci(b - a)))


def guard(D, W): return np.concatenate([(W[m] - s.d.base)[s.many] for m, s in D.items()]).mean(0)  # the gain where the tree holds two or more right answers, both models together
def together(D, f): return np.mean([f(m, s) for m, s in D.items()], 0)  # the gain of every question, its mean over the two models
def say(name, g, level=.95): print(f'   {name:46s}', ' | '.join('%s %+.3f [%+.3f, %+.3f]' % (n, *ci(g[:, k], level)) for k, n in enumerate(C.MEASURES)))


def table(D):
    line = lambda name, W, more='': print(f'   {name:24s}', ' | '.join('%5.2f %.3f %5.2f' % tuple(W[m].mean(0)) for m in D), '||', ' | '.join('%5.1f %.2f %5.2f' % tuple(W[m][D[m].many].mean(0)) for m in D), more); print('\nall questions: accuracy, different right answers, recall at 8 on LLaDA | Dream || the same on the questions with two or more right answers in the tree'); out = {}
    line('SCOUT', {m: s.d.base for m, s in D.items()}); line('X16', {m: s.old for m, s in D.items()})
    for v in VERSIONS + CONTROLS:
        W = {m: s.worth(v) for m, s in D.items()}; weak = min((W[m] - s.d.base)[:, k].mean() / se((W[m] - s.d.base)[:, k]) for m, s in D.items() for k in (0, 2)); fine = guard(D, W)[:2].min() >= 0; out[v] = weak, fine
        line(v, W, f'| weakest gain over SCOUT {weak:+.2f} s.e.' + ('' if fine else ' | loses to SCOUT where several answers are right') + (' (control)' if v in CONTROLS else ''))
    return out


def order(D, v):
    """the same formula with the same number read in the usual order"""
    if usual(v):
        print(f'   what the order brings: {v} minus {usual(v)}'); [say('   ' + m, s.worth(v) - s.worth(usual(v))) for m, s in D.items()]; say('   both together', together(D, lambda m, s: s.worth(v) - s.worth(usual(v))))


def take(T):
    """the first of VERSIONS within half a standard error of the best, among those that beat SCOUT in all four means and lose nothing where several answers are right; None: X16 stays"""
    good = {v: T[v][0] for v in VERSIONS if T[v][0] > 0 and T[v][1]}; return next((v for v in good if good[v] >= max(good.values()) - .5), None)


def choose(R):
    print('rows of half B, not opened:', sum(r['data'] == 'B' for r in R)); D = load(R, 'A'); sound(R, D); parts(D); T = table(D); print(); [order(D, v) for v in VERSIONS if usual(v)]; v = take(T); (HERE / 'chosen.json').write_text(json.dumps(dict(version=v, time=time.strftime('%d/%m/%Y %H:%M'))))
    print('\ntaken:', v or 'nothing; X16 stays and half B is not opened'); return v


def confirm(R):
    v = json.loads((HERE / 'chosen.json').read_text())['version']; mark = HERE / 'B_opened.json'
    if v is None: raise SystemExit('X16 stays; half B is not opened')
    if mark.exists() and json.loads(mark.read_text())['version'] != v: raise SystemExit('half B has already been opened for another version')
    if any(set(stored(m, 'B')) - {r['id'] for r in R if r['data'] == 'B' and r['model'] == m} for m in C.MODELS): raise SystemExit('half B is not complete; it stays closed')
    if not mark.exists(): mark.write_text(json.dumps(dict(version=v, time=time.strftime('%d/%m/%Y %H:%M:%S'))))
    D, g, passed = load(R, 'B'), np.random.default_rng(1), True; W = {m: s.worth(v) for m, s in D.items()}; print('version:', v)
    for m, s in D.items():
        w, base = W[m], s.d.base; print(f'\n== {m}, {len(s.d.ids)} questions of half B, {s.many.sum()} with two or more right answers in the tree\n' + '\n'.join('   %-6s %5.2f %.3f %5.2f || %5.1f %.2f %5.2f' % (n, *x.mean(0), *x[s.many].mean(0)) for n, x in (('SCOUT', base), ('X16', s.old), ('new', w)))); say('new minus SCOUT, 95%', w - base); say('new minus X16, 95%', w - s.old); q, level = s.share(v), []
        for r, n in enumerate(s.at):  # eight real drafts of SCOUT against eight draws of the new version, twenty times, at equal numbers of right drafts
            a = [k for k in (C.right(s.d.ids[n], t) for t in s.d.S[s.d.ids[n]]['texts']) if k >= 0]; name = np.where(s.T.right[r], s.T.hot[r].argmax(-1), -1); x = []
            for _ in range(20): b = [int(name[j]) for j in g.choice(s.T.a, C.K, p=q[r]) if name[j] >= 0]; e = min(len(a), len(b)); x.append(equal(b, e) - equal(a, e))
            level.append(np.mean(x))
        print('   different right answers at equal numbers of right drafts: %+.3f [%+.3f, %+.3f]' % ci(np.array(level))); passed &= bool(((w - base).mean(0) > 0).all())
    new, old = together(D, lambda m, s: W[m] - s.d.base), together(D, lambda m, s: W[m] - s.old); many = guard(D, W); print('\n== both models together'); say('new minus SCOUT, 97.5%', new, .975); say('new minus X16, 95%', old); print('   where several answers are right, new minus SCOUT: %+.1f %+.2f %+.2f' % tuple(many))
    checks = {'every mean above SCOUT on both models': passed, 'different right answers and recall above SCOUT, interval above 0': all(ci(new[:, k], .975)[1] > 0 for k in (1, 2)), 'nothing lost where several answers are right': many[:2].min() >= 0, 'X16 is not clearly better': all(ci(old[:, k])[2] >= 0 for k in (0, 2))}
    parts(D); print(); order(D, v); print(); [print('   yes' if ok else '   NO ', name) for name, ok in checks.items()]; print('\nACCEPTED' if all(checks.values()) else '\nX16 stays'); return all(checks.values())


if __name__ == '__main__': {'choose': choose, 'confirm': confirm}[sys.argv[1]](rows(sys.argv[2]))
