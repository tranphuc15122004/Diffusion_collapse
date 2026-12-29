"""Choice of the new version on half A, by amendments 5 to 7 of PREREG_BRANCH.md: accuracy AND recall at 8 have to rise on both models, then the fewest calls of the model. Only the formula p^alpha e^(beta s) with the constants of
SCOUT can be chosen; two other laws are shown beside it. Values are exact expectations over eight independent drafts, from the
stored lists and judgements; SCOUT is taken from its real drafts or from its own list, whichever is higher. Only the answers of half A are read. Half B is opened once, by b200/score.py, when the version is fixed.
usage, from the project root: PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore experiments/reach_dev/pool/next/choose.py judges|controls|choose [folder]"""
import itertools, json, sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.next.branch import cut, key, plain, verdict
from experiments.reach_dev.pool.next.law import K, Lists, fit, sig
N = Path('experiments/reach_dev/pool/next'); MODELS = ('llada', 'dream'); MEASURES = ('accuracy', 'different right answers', 'recall at 8')
ROWS = dict(S16=16, R16=16, T16=48, T32=48, X16=112)  # new rows, at most, that make the list behind the rows of SCOUT's test: SCOUT's other eight openings, or the tree. The number in the name is the size of the list
JUDGES = ('conditions+dialog+list:2', 'conditions~+dialog~+list:2', 'list:2', 'list:4', 'list:8', 'list:16', 'conditions~+list:4', 'conditions~+list:8')  # ~: the same check in one call (branch.Ask.single, even)
LIGHT, FAST = ('T16', 'conditions~+dialog~+list:2', 'G1'), ('T16', 'list:8', 'G1')
GOLD, WHICH = {}, {}
right = lambda i, t: WHICH[i].get(plain(t), -1)


def open_half(half):
    GOLD.clear(); WHICH.clear(); GOLD.update({r['id']: r for r in map(json.loads, open(N / 'gold_dev.jsonl')) if r['half'] == half})
    WHICH.update({i: {plain(n): k for k, names in reversed(list(enumerate(r['answers']))) for n in names} for i, r in GOLD.items()})


def drawn(i, texts):
    """accuracy, different right answers and recall of real drafts"""
    g = [k for k in (right(i, t) for t in texts) if k >= 0]; return 100 * len(g) / len(texts), len(set(g)), 100 * len(set(g)) / len(GOLD[i]['answers'])


class Data:
    """what one model has stored, for the questions that both models have finished"""
    def __init__(self, folder, m, ids):
        read = lambda k: {r['id']: r for r in map(json.loads, open(folder / f'{k}_{m}.jsonl')) if r['id'] in ids} if (folder / f'{k}_{m}.jsonl').exists() else {}
        A, S, J, self.new = read('a1'), read('s1'), read('a2'), read('n1'); self.ids = sorted(ids); self.size = np.array([len(GOLD[i]['answers']) for i in self.ids]); self.S = S
        self.kind = np.array([A[i]['kind'] for i in self.ids]); self.short = np.array([A[i]['short'] for i in self.ids]); self.real = np.array([drawn(i, S[i]['texts']) for i in self.ids]); self.lists = {}
        for L in ROWS:
            X = [(n, J[i]['lists'][L]) for n, i in enumerate(self.ids) if L in J[i]['lists']]
            if not X: continue
            p, head, price = [], [], []
            for n, v in X:
                a, mass = A[self.ids[n]], {}; stop = cut(ROWS[L], a['ends'][L[1:]] if L != 'S16' else None); size = [J[self.ids[n]]['size'][j] for j in v['at']]
                price.append((a['test'] + (min(stop, a['rounds'][-1]) if L != 'S16' else 16), 3 + (sum(x < stop for x in a['rounds'][:-1]) if L != 'S16' else 2), len(size), len(set(size))))
                for t, w in ((f['text'], np.exp(f['logp'])) for f in a['tree'] if f['ended'] and f['used'] <= stop) if L != 'S16' else zip(a['scout']['said'], a['scout']['p']): mass[key(t)] = mass.get(key(t), 0.) + w
                p.append([mass.get(key(J[self.ids[n]]['say'][j]), 1e-9) for j in v['at']]); one = {key(f['text']): f['ids'][0] for f in reversed(sorted(a['tree'], key=lambda f: -f['logp'])) if f['ended']} if L != 'S16' else {}
                head.append([one.get(key(J[self.ids[n]]['say'][j]), -1 - j) for j in v['at']])  # the first token of every answer
            T = Lists([[right(self.ids[n], J[self.ids[n]]['say'][j]) for j in v['at']] for n, v in X]); self.lists[L] = dict(at=np.array([n for n, _ in X]), T=T, p=T.pad([np.log(x) for x in p], 0.), head=head, price=np.array(price), raw=[({k: [o[j] for j in v['at']] for k, o in J[self.ids[n]]['one'].items()} | v['even'], v['odds']) for n, v in X])
        w = np.array(self.real)  # SCOUT's own table, exactly as locked
        for n, i in enumerate(self.ids):
            if self.kind[n] == 'closed':
                mass = {}
                for t, q in zip(A[i]['scout']['said'], A[i]['scout']['w']): mass[right(i, t)] = mass.get(right(i, t), 0.) + q
                mass.pop(-1, 0); ans = sum(1 - (1 - min(q, 1)) ** K for q in mass.values()); w[n] = 100 * sum(mass.values()), ans, 100 * ans / self.size[n]
        self.table = w; self.base = np.where(self.real.mean(0) >= w.mean(0), self.real, w)  # the higher of the two, for each measure

    def judged(self, L, how):
        l = self.lists[L]; return l['T'].pad([verdict(one, o, how) for one, o in l['raw']], 0.)

    def worth(self, L, q, gate='G1'):
        """the three measures of a version for every question; where it has no list, the locked SCOUT answers"""
        l, out = self.lists[L], np.array(self.real); a, d = l['T'].value(q); n = l['at']; v = np.stack([a, d, 100 * d / self.size[n]], 1); use = self.short[n] | (gate == 'G2') & (L != 'S16'); out[n[use]] = v[use]; return out


def cost(D, L, how):
    """rows and calls of the model for a request that the version answers itself, on average: the test, the tree, the check. A list in several orders is one call, two beyond eight orders; a check with one row for each
    answer is one call for each length of an answer, and with rows of one length (~) one call for every 24 answers"""
    out = []
    for d in D.values():
        l = d.lists[L]; rows, calls, n, sizes = l['price'][d.short[l['at']]].T; many = [int(k) for _, _, k in (h.partition(':') for h in how.split('+')) if k]; even = how.count('~'); single = len(how.split('+')) - len(many) - even
        out.append((rows + sum(many) + n * (single + even), calls + sum(1 + (k > 8) for k in many) + sizes * single + np.ceil(n / 24) * even))
    return np.concatenate(out, 1).mean(1)


def chances(T, p, s, r):
    """the chances q of a rule, for all questions at once"""
    return T.soft(p / r['T'] + r['beta'] * s) if 'beta' in r else T.bar(s, r['gamma']) if 'gamma' in r else T.cover(np.where(T.on, sig(r['a'] * s + r['b']), 0.), r['lam'], r['K'])


def calibrated(D, L, s, prior):
    """the chance of being right for every candidate, from one regression for both models that never saw the question (five folds)"""
    out, w = {m: np.zeros(v.shape) for m, v in s.items()}, []; fold = {m: D[m].lists[L]['at'] % 5 for m in D}
    for f in range(5):
        S, P, R, W = [], [], [], []
        for m in D:
            l = D[m].lists[L]; on = l['T'].on & (fold[m] != f)[:, None]; S.append(s[m][on]); P.append(l['p'][on]); R.append(l['T'].right[on]); W.append((np.ones(on.shape) / l['T'].on.sum(1, keepdims=True))[on])
        c = fit([np.concatenate(S)] + ([np.concatenate(P)] if prior else []), np.concatenate(R) * 1., np.concatenate(W)); w.append(c)
        for m in D: k = fold[m] == f; out[m][k] = sig(c[0] * s[m][k] + (c[1] * D[m].lists[L]['p'][k] if prior else 0) + c[-1])
    return out, np.mean(w, 0)


def versions(D):
    for L, how in itertools.product([L for L in ROWS if all(L in d.lists for d in D.values())], JUDGES):
        s = {m: d.judged(L, how) for m, d in D.items()}; rows, calls = cost(D, L, how); T = {m: d.lists[L]['T'] for m, d in D.items()}
        laws = [('formula', 'p^(1/4) e^(2.5 s)', 0, dict(T=4., beta=2.5), {m: T[m].soft(D[m].lists[L]['p'] / 4 + 2.5 * s[m]) for m in D})] + [('bar', f'gamma {g}', 1, dict(gamma=g), {m: T[m].bar(s[m], g) for m in D}) for g in (.1, .15, .2, .3, .5, .8, 1.2)]
        r, w = calibrated(D, L, s, False); laws += [('cover', f'K {k} lam {lam}', 4, dict(K=k, lam=lam, a=float(w[0]), b=float(w[-1])), {m: T[m].cover(r[m], lam, k) for m in D}) for k, lam in itertools.product((3, 4, 6, 8), (0, .1, .2, .4, .8, 1.5, 3))]
        for (kind, law, fitted, numbers, q), gate in itertools.product(laws, ('G1', 'G2') if L != 'S16' and (L, how) == LIGHT[:2] else ('G1',)):  # G2 only to show it
            each = {m: d.worth(L, q[m], gate) for m, d in D.items()}; gain = {m: each[m] - D[m].base for m in D}
            t = {m: gain[m].mean(0) / np.maximum(gain[m].std(0, ddof=1) / len(gain[m]) ** .5, 1e-9) for m in D}
            yield dict(list=L, judge=how, gate=gate, kind=kind, law=law, fitted=fitted, numbers=numbers, rows=rows, calls=calls, mean={m: each[m].mean(0) for m in D}, gain={m: gain[m].mean(0) for m in D}, t=t, worst=min(t[m][k] for m in D for k in (0, 2)), both=all(gain[m].mean(0)[k] > 0 for m in D for k in (0, 2)))


def show(v): return f"{v['list']:4s}{v['gate']} {v['judge']:27s}{v['law']:19s}{v['rows']:4.0f} rows {v['calls']:2.0f} calls | " + ' | '.join(f"{m} %.2f %.3f %.2f (%+.2f %+.3f %+.2f)" % (*v['mean'][m], *v['gain'][m]) for m in v['mean']) + f" | weakest gain {v['worst']:+.2f} s.e."


def controls(D):
    """the questions a reviewer will ask, from the same stored lists: accuracy, different right answers, recall at 8"""
    how, L = LIGHT[1], LIGHT[0]
    for m, d in D.items():
        print(f'== {m}, {len(d.ids)} questions'); l, T = d.lists[L], d.lists[L]['T']; s, z = d.judged(L, how), d.lists[L]['p']; line = lambda name, v: print(f'   {name:74s} %6.2f  %.3f  %.2f' % tuple(v.mean(0)))
        line('SCOUT, real drafts', d.real); line("SCOUT, its own table", d.table)
        for name, q in (('light: tree, check, formula', T.soft(z / 4 + 2.5 * s)), ('without the check: tree, p^(1/4), the power law of published work', T.soft(z / 4)), ('without the check: tree, p', T.soft(z)), ('without the model\'s own chances: e^(2.5 s)', T.soft(2.5 * s)), ('the favourite alone', T.soft(1e6 * (z / 4 + 2.5 * s))), ('even shares among the answers marked Yes', T.soft(np.where(s > 0, 0., -60.) + 1e-3 * s)), ('even shares among all answers of the tree', T.soft(0. * s))): line(name, d.worth(L, q))
        if 'S16' in d.lists: S = d.lists['S16']; line('without the tree: SCOUT\'s sixteen quick answers, written as they are', d.worth('S16', S['T'].soft(S['p'] / 4 + 2.5 * d.judged('S16', how)))); line('without the tree and the check: even shares among SCOUT\'s openings', d.worth('S16', S['T'].soft(0. * S['p'])))
        for name, x in (('the eight best answers once', z / 4 + 2.5 * s), ('the eight likeliest answers once, as in leaf enumeration', z)):
            top = np.argsort(-np.where(T.on, x, -np.inf), 1)[:, :K]; out = np.array(d.real)
            for r, n in enumerate(l['at']): g = [int(T.hot[r, j].argmax()) for j in top[r] if T.on[r, j] and T.right[r, j]]; c = min(K, int(T.on[r].sum())); out[n] = 100 * len(g) / c, len(set(g)), 100 * len(set(g)) / d.size[n]
            line('for reference, drafts that are not independent: ' + name, out)


def places(D):
    """what the branch points bring. An answer is hidden from token 1 when another answer of the tree starts with the same token: SCOUT has to treat the two as one, the tree parts them where they part"""
    L, how = LIGHT[:2]
    for m, d in D.items():
        l, T = d.lists[L], d.lists[L]['T']; gain = (d.worth(L, T.soft(l['p'] / 4 + 2.5 * d.judged(L, how))) - d.real)[l['at']]; use = d.short[l['at']]; shared = [[h.count(x) > 1 for x in h] for h in l['head']]; late = np.array([any(v) for v in shared])
        mixed = np.mean([any(h[j] == h[k] and T.right[r, j] and not T.right[r, k] for j in range(len(h)) for k in range(len(h))) for r, h in enumerate(l['head'])])
        print(f'== {m}: some answers part behind token 1 in {100 * late.mean():.0f}% of {len(late)} questions; {100 * np.mean([x for v in shared for x in v]):.0f}% of all answers are hidden from token 1; in {100 * mixed:.0f}% of the questions a right and a wrong answer share it')
        sure = d.kind[l['at']] == 'decided'; print(f'   token 1 is certain in {(d.kind == "decided").sum()} of {len(d.ids)} questions: there SCOUT decides nothing, and the tree finds two answers in {(sure & use).sum()}')
        for name, k in (('answers part behind token 1', late & use), ('   of these, token 1 is certain', sure & use), ('all answers part at token 1', ~late & use)):
            if k.sum() > 1: print(f'   {name}: {k.sum()} questions, light minus SCOUT %+.2f (s.e. %.2f) accuracy, %+.3f (%.3f) answers, %+.2f (%.2f) recall' % tuple(np.stack([gain[k].mean(0), gain[k].std(0, ddof=1) / k.sum() ** .5], 1).ravel()))


def light(D):
    """real drafts and time of the light versions, all measured in the same pass"""
    for m, d in D.items():
        if len(d.new) < len(d.ids): continue
        sec = np.array([d.S[i]['seconds'] for i in d.ids]); print(f'== {m}: real drafts, {len(d.ids)} questions, one seed\n   SCOUT   %.2f  %.3f  %.2f | seconds, median %.2f, mean %.2f | 256 rows' % (*d.real.mean(0), np.median(sec), sec.mean()))
        for name in ('light', 'fast'):
            X = [d.new[i][name] for i in d.ids]; own = np.array([x['kind'] == 'tree' for x in X]); v = np.array([drawn(i, x['texts']) if o else r for i, x, o, r in zip(d.ids, X, own, d.real)]); t = np.array([x['seconds'] for x in X]); g = v - d.real; se = g.std(0, ddof=1) / len(g) ** .5
            print(f'   {name:6s}  %.2f  %.3f  %.2f | seconds, median %.2f, mean %.2f | rows %.0f, calls %.0f where the tree answers ({own.sum()} questions) | minus SCOUT %+.2f (s.e. %.2f), %+.3f (%.3f), %+.2f (%.2f)' % (*v.mean(0), np.median(t), t.mean(), *np.mean([[x['rows'], x['calls']] for x in X if x['kind'] == 'tree'] or [[0, 0]], 0), *np.stack([g.mean(0), se], 1).ravel()))


if __name__ == '__main__':
    what, folder = sys.argv[1] if len(sys.argv) > 1 else 'choose', Path(sys.argv[2]) if len(sys.argv) > 2 else N / 'gpu/out'
    open_half('A'); has = lambda f: {json.loads(l)['id'] for l in open(folder / f)} if (folder / f).exists() else set(); ids = set(GOLD) & set.intersection(*(has(f'{k}_{m}.jsonl') for k in ('a1', 's1', 'a2') for m in MODELS)); D = {m: Data(folder, m, ids) for m in MODELS}
    for m, d in D.items(): print(f"{m}: {len(d.ids)} questions, short by SCOUT's test {d.short.sum()}, " + ', '.join(f"{L} {len(l['at'])}" for L, l in d.lists.items()) + ' with two answers | SCOUT %.2f %.3f %.2f in real drafts, %.2f %.3f %.2f in its table' % (*d.real.mean(0), *d.table.mean(0)))
    if what == 'judges':
        for L, how in itertools.product(ROWS, ('conditions', 'conditions~', 'dialog', 'dialog~', 'list:1', *JUDGES)):
            v = {}
            for m, d in D.items():
                if L not in d.lists: continue
                T, s = d.lists[L]['T'], d.judged(L, how); v[m] = np.mean([np.mean((s[r][T.right[r]][:, None] > s[r][T.on[r] & ~T.right[r]]) + .5 * (s[r][T.right[r]][:, None] == s[r][T.on[r] & ~T.right[r]])) for r in range(T.n) if T.right[r].any() and (T.on[r] & ~T.right[r]).any()]) * 100
            print(f'  {L} {how:28s}', ' '.join(f'{m} {x:5.1f}' for m, x in v.items()))
        sys.exit()
    if what == 'controls': controls(D); places(D); light(D); sys.exit()
    V = list(versions(D)); ours = [v for v in V if v['kind'] == 'formula' and v['list'] != 'S16' and v['gate'] == 'G1']; good = [v for v in ours if v['both']]; print(len(ours), "versions with SCOUT's formula on complete answers,", len(good), 'of them raise accuracy and recall on both models')
    for v in sorted(ours, key=lambda v: -v['worst'])[:8]: print('  ' + show(v))
    for name, x in (('light', LIGHT), ('fast', FAST)): print(f'  {name}:', show(next(v for v in ours if (v['list'], v['judge'], v['gate']) == x)))
    print('  light, if the tree alone decided (G2):', show(next(v for v in V if v['kind'] == 'formula' and v['gate'] == 'G2')))
    for kind in ('bar', 'cover'): print(f'  only to show, best {kind}:', show(max((v for v in V if v['kind'] == kind and v['list'] != 'S16' and v['gate'] == 'G1'), key=lambda v: v['worst'])))
    best = max(good, key=lambda v: v['worst'], default=None); pick = min((v for v in good if v['worst'] >= best['worst'] - .5), key=lambda v: (round(v['calls']), -v['worst'])) if best else None
    if not pick: print('NO version raises both accuracy and recall on both models. SCOUT stays.'); sys.exit()
    print('THE RULE TAKES', show(pick)); (folder / 'picked.json').write_text(json.dumps(dict(gate=pick['gate'], rows=ROWS[pick['list']], most=int(pick['list'][1:]), judge=pick['judge'], **pick['numbers'], write='straight'), indent=1))
