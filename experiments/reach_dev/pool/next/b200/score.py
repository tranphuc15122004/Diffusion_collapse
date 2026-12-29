"""Scores what the B200 sent back. The reference answers are on this computer only. From the project root:
PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore -m experiments.reach_dev.pool.next.b200.score gop|confirm FILE.tar.gz

gop       spreads the rows of half A into the files that choose.py reads (folder b200/gop), and shows what decoding behind the branch point adds. Rows of half B are counted, not opened
confirm   opens half B, once, for the version in next/rule.json, by amendments 5 to 7 of PREREG_BRANCH.md"""
import collections, json, sys, tarfile, time
from math import comb
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.next import choose as C
N = C.N; MODELS = C.MODELS; HERE = N / 'b200'


def rows(path):
    with tarfile.open(path) as t:
        name = next(n for n in t.getnames() if n.endswith('/cells.jsonl'))
        R = [json.loads(l) for l in t.extractfile(name).read().decode().split('\n')[:-1]]
    return list({(r['model'], r['data'], r['arm'], r['seed'], r['id']): r for r in R}.values())


def spread(R, half, folder):
    folder.mkdir(exist_ok=True)
    for m in MODELS:
        for k in ('a1', 's1', 'n1', 'a2'): (folder / f'{k}_{m}.jsonl').write_text(''.join(json.dumps(r[k], ensure_ascii=False) + '\n' for r in R if r['model'] == m and r['data'] == half and k in r))


def light(R, folder=HERE / 'gop'):
    print('rows:', dict(collections.Counter(f"{r['data']} {r['arm']} {r['model']}" for r in R))); spread(R, 'A', folder); C.open_half('A')
    for m in MODELS:
        two = [r for r in R if r['model'] == m and r['arm'] == 'tree']; print(f"{m}: open-ended prompts that the test leaves to SCOUT: {sum(not r['short'] for r in two)} of {len(two)}")
        for limit in (48, 112): print(f"{m}: open-ended prompts with two finished answers in {limit} rows: {sum(len({C.key(t) for t, used in r['finished'] if used <= limit} - {''}) > 1 for r in two)} of {len(two)}")
        new = {r['id']: r['n1']['light'] for r in R if r['model'] == m and r['data'] == 'A' and 'n1' in r}; X = [r for r in R if r['model'] == m and r['arm'] == 'decode' and not r.get('same') and r['id'] in new and new[r['id']]['kind'] == 'tree']
        if X:
            a, b = (np.array([C.drawn(r['id'], t) for r, t in zip(X, T)]) for T in ([r['texts'] for r in X], [new[r['id']]['texts'] for r in X])); g = a - b
            print(f'   {len(X)} questions, decoded behind the branch point %.2f %.3f %.2f in %.2f s | written straight %.2f %.3f %.2f in %.2f s | decoding adds %+.2f (s.e. %.2f) %+.3f (%.3f) %+.2f (%.2f)' % (*a.mean(0), np.median([r['seconds'] for r in X]), *b.mean(0), np.median([new[r['id']]['seconds'] for r in X]), *np.stack([g.mean(0), g.std(0, ddof=1) / len(g) ** .5], 1).ravel()))
    print('now: choose.py judges | controls | choose', folder)


def ci(v): rng = np.random.default_rng(0); b = v[rng.integers(len(v), size=(10000, len(v)))].mean(1); return v.mean(), np.quantile(b, .025), np.quantile(b, .975)
def equal(g, m): return sum(1 - comb(len(g) - c, m) / comb(len(g), m) for c in collections.Counter(g).values()) if m else 0.  # different right answers among m of the right drafts g, taken without looking


def confirm(R):
    rule, mark = json.loads((N / 'rule.json').read_text()), HERE / 'B_opened.json'
    if mark.exists() and json.loads(mark.read_text())['rule'] != rule: raise SystemExit('half B has already been opened for another version')
    if len({(r['model'], r['id']) for r in R if r['data'] == 'B'}) < 650: raise SystemExit('half B is not complete; it stays closed')
    if not mark.exists(): mark.write_text(json.dumps(dict(rule=rule, time=time.strftime('%d/%m/%Y %H:%M:%S')), indent=1))
    folder = HERE / 'gop_B'; spread(R, 'B', folder); C.open_half('B'); L = {(16, 16): 'R16', (48, 16): 'T16', (48, 32): 'T32', (112, 16): 'X16'}[rule['rows'], rule['most']]; passed, rng = True, np.random.default_rng(1)
    for m in MODELS:
        d = C.Data(folder, m, set(C.GOLD)); l = d.lists[L]; T = l['T']; q = C.chances(T, l['p'], d.judged(L, rule['judge']), rule); new = d.worth(L, q, rule['gate']); g = new - d.base; own = d.short[l['at']] | (rule['gate'] == 'G2')
        print(f"== {m}: {len(d.ids)} questions, {own.sum()} answered from the tree\n   SCOUT        %.2f  %.3f  %.2f in real drafts, %.2f  %.3f  %.2f in its table\n   new version  %.2f  %.3f  %.2f" % (*d.real.mean(0), *d.table.mean(0), *new.mean(0)))
        for k, name in enumerate(C.MEASURES): print(f'   new minus SCOUT, {name}: %+.3f [%+.3f, %+.3f]' % ci(g[:, k]))
        level = []  # what is left at equal numbers of right drafts: SCOUT's eight against eight draws of the new version, twenty times
        for r in np.flatnonzero(own):
            i = d.ids[l['at'][r]]; a = [k for k in (C.right(i, t) for t in d.S[i]['texts']) if k >= 0]; name = np.where(T.right[r], T.hot[r].argmax(-1), -1); v = []
            for _ in range(20): b = [int(name[j]) for j in rng.choice(T.a, C.K, p=q[r]) if name[j] >= 0]; n = min(len(a), len(b)); v.append(equal(b, n) - equal(a, n))
            level.append(np.mean(v))
        print('   different right answers at equal numbers of right drafts: %+.3f [%+.3f, %+.3f]' % ci(np.array(level)))
        here = ci(g[:, 1])[1] > 0 and ci(g[:, 2])[1] > 0 and g[:, 0].mean() > 0; passed &= here; print('   this model:', 'PASSES' if here else 'does not pass', '| accuracy', 'is higher beyond doubt' if ci(g[:, 0])[1] > 0 else 'is higher, but the interval holds zero' if g[:, 0].mean() > 0 else 'is not higher')
    C.light({m: C.Data(folder, m, set(C.GOLD)) for m in MODELS}); print('ACCEPTED' if passed else 'SCOUT stays'); (HERE / 'passed.json').write_text(json.dumps(dict(passed=bool(passed), rule=rule), indent=1)); return passed


if __name__ == '__main__': R = rows(sys.argv[2]); confirm(R) if sys.argv[1] == 'confirm' else light(R)
