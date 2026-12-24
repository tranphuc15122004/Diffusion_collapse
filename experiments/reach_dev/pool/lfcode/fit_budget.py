"""Development data only (235 opened questions, both prompts). Fits the chance that an option is right from the numbers of peek_probe.py and replays ways to divide eight drafts over the options.
A first token stands for its answer: its label is the share of stored drafts with this first token that were right; a token never drawn gets the label of its greedy completion.
usage: python -m experiments.reach_dev.pool.lfcode.fit_budget peek.json"""
import collections, gzip, json, sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.lfcode import replay as R
from experiments.reach_dev.pool.lfcode.budget import divide as by_gap
from src.metrics.knowledge import match_coverageqa_group

HERE, POOL = Path(__file__).parent, Path(__file__).parents[1]
GOLD = {r['id']: r for f in ('newq/newq.jsonl', 'newq2/newq2.jsonl') for r in map(json.loads, open(POOL / f))}


def divide(c, n, rest, theta):
    """the ratio rule of the first draft of this version: options with chance >= theta x the best chance"""
    return by_gap([0. if x >= theta * max(c) else -9. for x in np.asarray(c) + 1e-9 * (np.asarray(c) == max(c))], n, rest, 1.) if len(c) else []


lg = lambda x: np.log(np.clip(x, 1e-4, 1 - 1e-4) / (1 - np.clip(x, 1e-4, 1 - 1e-4)))


def drafts():
    seen = collections.defaultdict(collections.Counter)
    for f in ('lf2plus/newq_chat.jsonl.gz', 'lf2plus/newq_fewshot.jsonl.gz', 'lfcode/dev_newq.jsonl.gz', 'lfcode/final_llada.jsonl.gz'):
        for r in map(json.loads, gzip.open(POOL / f, 'rt')):
            if r['arm'] != 'list8' and r.get('groups') is not None:
                for h, g in zip(r['head'], r['groups']): seen[r['id'], h][g] += 1
    return seen


def nucleus(p, top_p=.95):
    c = np.cumsum(p); return p[:np.searchsorted(c, top_p) + 1]


def load(path):
    seen, out = drafts(), []
    for r in json.load(open(path)):
        if r['data'] == 'infchat': continue
        q = GOLD[r['id']]; p = dict(zip(r['ids'], r['p'])); inside = set(r['ids'][:len(nucleus(np.array(r['p'])))])
        k = [i for i, t in enumerate(r['heads']) if t in inside][:8]
        y, g, n = [], [], []
        for i in k:
            c = seen.get((r['id'], r['heads'][i]), {}); ok = {a: b for a, b in c.items() if a is not None}; m = sum(c.values())
            if m: y.append(sum(ok.values()) / m); g.append(max(ok, key=ok.get) if ok else -1)
            else: a = match_coverageqa_group(r['fill'][i], q['answers'], q['category']); y.append(float(a is not None)); g.append(-1 if a is None else a)
            n.append(m)
        a = [r['again'][i] for i in k]
        out.append(dict(id=r['id'], data=r['data'], mode=r['mode'], p=np.array([p[r['heads'][i]] for i in k]), token=np.array([r['token'][i] for i in k]), whole=np.array([r['whole'][i] or 0. for i in k]),
                        first=np.array([x[0] if x else 0. for x in a]), least=np.array([min(x) if x else 0. for x in a]), many=np.array([len(x) for x in a]), fill=[r['fill'][i] for i in k], y=np.array(y), g=np.array(g), n=np.array(n)))
    return out


FEATURES = {'log p': lambda d: np.log(d['p']), 'yes token': lambda d: lg(d['token']), 'yes whole': lambda d: lg(d['whole']), 'first again': lambda d: np.where(d['many'] > 1, lg(d['first']), 0.), 'least again': lambda d: np.where(d['many'] > 1, lg(d['least']), 0.)}


def auc(v, y):
    a, b = v[y], v[~y]; return float(np.mean([(t > b).mean() + .5 * (t == b).mean() for t in a]))


def fit(X, y, l=1e-2, n=60):
    """logistic regression on soft labels"""
    X = np.c_[np.ones(len(X)), X]; w = np.zeros(X.shape[1])
    for _ in range(n):
        p = 1 / (1 + np.exp(-X @ w)); w -= np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + l * np.eye(len(w)), X.T @ (p - y) + l * w)
    return w


def matrix(D, names): return np.concatenate([np.stack([FEATURES[n](d) for n in names], 1) for d in D])


def chance(d, names, w): return 1 / (1 + np.exp(-(w[0] + np.stack([FEATURES[n](d) for n in names], 1) @ w[1:])))


def score(D, rule, R_=60):
    """accuracy, distinct right answers, distinct first tokens, per question"""
    out = []
    for d in D:
        w = np.maximum(np.asarray(rule(d), float), 0); out.append(R.play(w / w.sum(), d['y'], d['g'], 1, np.random.default_rng(7), R=R_))
    return np.array(out)


def reference(d):  # LFstart2's own first-token law: temperature .6, top-p .95
    w = d['p'] ** (1 / .6); w = w / w.sum(); o = np.argsort(-w); k = np.searchsorted(np.cumsum(w[o]), .95) + 1; z = np.zeros_like(w); z[o[:k]] = w[o[:k]]; return z


def choose(D, names=('log p', 'yes token', 'yes whole')):
    """The most spread setting whose replayed accuracy is at least that of LFstart2's own first-token law in each of the four cells (two question sets x two prompts), weights always
    from the other question set. The rule was fixed before the last quarter of the probe was read, for the ratio form; the gap form replaced the ratio form afterwards, because on open-ended
    development prompts the ratio form opened 1.9 first tokens of 8 (there no option has a high chance of being "right"). Then the weights are refitted on all 235 questions."""
    A, B = [d for d in D if d['data'] == 'newq'], [d for d in D if d['data'] == 'newq2']
    y = lambda S: np.concatenate([d['y'] for d in S]); f = lambda S, n: fit(matrix(S, n), y(S)); W = dict(newq=f(B, names), newq2=f(A, names))
    cells = [(a, m) for a in ('newq', 'newq2') for m in ('unified_fewshot', 'chat_template')]; part = lambda c: [d for d in D if (d['data'], d['mode']) == c]
    ref = [score(part(c), reference).mean(0) for c in cells]; print('LFstart2 own law ', ' | '.join(f'{r[0]:.1f} {r[1]:.2f}' for r in ref)); pick = None
    for gap in (.8, 1., 1.2, 1.4, 1.6, 1.8):
        r = [score(part(c), lambda d: by_gap(list(np.log(chance(d, names, W[d['data']])) - np.log1p(-chance(d, names, W[d['data']]))), 8, 1., gap)).mean(0) for c in cells]; ok = all(a[0] >= b[0] for a, b in zip(r, ref))
        print(f'GAP {gap}           ', ' | '.join(f'{x[0]:.1f} {x[1]:.2f}' for x in r), 'ok' if ok else ''); pick = gap if ok else pick
    full, short = f(D, names), f(D, names[:2]); n = lambda w: dict(zip(('p', 'token', 'whole'), [round(float(v), 4) for v in w[1:]] + [0.] * (4 - len(w))))
    return dict(gap=pick or .8, full=n(full), no_look=n(short))


if __name__ == '__main__' and sys.argv[2:]:
    out = choose(load(sys.argv[1])); print(out); Path(sys.argv[2]).write_text(json.dumps(out)); raise SystemExit
if __name__ == '__main__':
    D = load(sys.argv[1]); A, B = [d for d in D if d['data'] == 'newq'], [d for d in D if d['data'] == 'newq2']
    Y = {k: np.concatenate([d['y'] for d in v]) for k, v in (('newq', A), ('newq2', B))}
    print(len(A), len(B), 'question-prompts; options right', {k: round(float(v.mean()), 3) for k, v in Y.items()}, 'options never drawn', round(float(np.mean(np.concatenate([d['n'] for d in D]) == 0)), 3))
    sets = [('log p', 'yes token'), ('log p', 'yes whole'), ('log p', 'yes token', 'yes whole'), ('log p', 'first again'), ('log p', 'yes token', 'first again'), ('log p', 'yes token', 'least again'),
            ('log p', 'yes token', 'yes whole', 'first again'), ('log p', 'yes token', 'yes whole', 'least again'), tuple(FEATURES)]
    for n in FEATURES: print(f'{n:12s} AUC newq {auc(matrix(A, [n])[:, 0], Y["newq"] > .5):.3f} newq2 {auc(matrix(B, [n])[:, 0], Y["newq2"] > .5):.3f}')
    W = {}
    for s in sets:
        a, b = fit(matrix(A, s), Y['newq']), fit(matrix(B, s), Y['newq2']); W[s] = dict(newq=b, newq2=a)  # weights used on a set come from the other set
        z = lambda d, w: np.c_[np.ones(len(matrix(d, s))), matrix(d, s)] @ w
        print(f'{" + ".join(s):52s} AUC, weights from the other questions: newq {auc(z(A, b), Y["newq"] > .5):.3f} newq2 {auc(z(B, a), Y["newq2"] > .5):.3f} | weights {np.round((a + b) / 2, 2)}')
    rules = {'first version: p^.5 yes^4': lambda d: d['p'] ** .5 * d['token'] ** 4, 'p^.5 yes^6': lambda d: d['p'] ** .5 * d['token'] ** 6}
    def same(d, c, th):  # one draft per answer: options with the same completed answer count once
        key = [''.join(x for x in t.lower() if x.isalnum()) for t in d['fill']]; best = {}
        for i in np.argsort(-c): best.setdefault(key[i], i)
        keep = np.array([best[key[i]] == i for i in range(len(c))]); return divide(list(np.where(keep, c, 0)), 8, 1., th)
    for s in sets:
        for th in (.7, .75, .8, .85, .9): rules[f'divide {" + ".join(s)} {th}'] = lambda d, s=s, th=th: divide(list(chance(d, s, W[s][d['data']])), 8, 1., th)
    for th in (.7, .75, .8, .85): rules[f'divide, one per answer, all but again {th}'] = lambda d, th=th, s=sets[2]: same(d, chance(d, s, W[s][d['data']]), th)
    P = {n: score(D, f) for n, f in rules.items()}; part = lambda data, mode: np.array([d['data'] == data and d['mode'] == mode for d in D])
    print('\nrule | newq few-shot, chat | newq2 few-shot, chat | all: accuracy, distinct right answers')
    for n, v in sorted(P.items(), key=lambda x: -x[1][:, 0].mean()):
        print(f'{n:66s}', ' | '.join(f'{v[part(a, m)][:, 0].mean():.1f} {v[part(a, m)][:, 1].mean():.2f}' for a in ('newq', 'newq2') for m in ('unified_fewshot', 'chat_template')), f'| {v[:, 0].mean():.1f} {v[:, 1].mean():.2f}')
