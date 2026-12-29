"""Checks of the new version that need no real model: the law, the independence of the drafts, the tree, the budget, and what leaves this computer. Prints one line for each check.
usage, from the project root: PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore experiments/reach_dev/pool/next/verify.py"""
import collections, itertools, json, math, random, tarfile, types
import numpy as np, torch
from experiments.reach_dev.pool.lfcode import opening
from experiments.reach_dev.pool.next import branch as B, method as M, write as W
rng = np.random.default_rng(7); K = 8; done = []
def check(name, ok, note=''): done.append(ok); print(('ok   ' if ok else 'FAIL ') + name + (f'  ({note})' if note else ''))

# 1. the law: expected number of different right answers of K independent drafts
D = lambda q, r: float(np.sum(np.array(r) * (1 - (1 - np.array(q)) ** K)))
gain = []
for _ in range(300):
    r = rng.beta(.5, 1.5, rng.integers(2, 33)); q = np.array(B.share(list(r), K, 0.)); best = D(q, r)
    others = [np.ones(len(r)) / len(r), r / r.sum(), (r == r.max()) * 1., *(rng.dirichlet(np.ones(len(r)) * a) for a in (.1, .5, 1, 3) for _ in range(20))]
    gain.append(best - max(D(o / o.sum(), r) for o in others))
check('the law gives the most different right answers among 80 random laws, equal shares, shares by r and the favourite alone, on 300 lists', min(gain) >= -1e-9, f'smallest lead {min(gain):.4f}')
r = [.9, .8, .5, .2]; q = B.share(r, K, 0.); hits = np.zeros(4); n = 40000
draws = np.array([rng.choice(4, K, p=q) for _ in range(n)]); right = rng.random((n, 4)) < np.array(r); seen = np.stack([(draws == a).any(1) for a in range(4)], 1)
check('its formula agrees with simulated drafts', abs((seen & right).sum(1).mean() - D(q, r)) < .02, f'formula {D(q, r):.3f}, simulated {(seen & right).sum(1).mean():.3f}')
s = list(rng.normal(0, 2, 12)); a, b = np.array(M.bar(s, 2.5 / 7)), np.array(B.share([math.exp(2.5 * (x - max(s))) for x in s], K, 0.))
check('the one-constant form is the same law when the chance of being right grows as exp(beta s)', np.abs(a - b).max() < 1e-6)
wrong = [D(B.share(list(np.clip(r + rng.normal(0, .25, 12), .02, .98)), K, 0.), r) - D(np.eye(12)[np.argmax(r + rng.normal(0, .25, 12))], r) for r in rng.beta(.5, 1.5, (400, 12))]
check('with a judge that errs by .25 on average it still beats taking the favourite', np.mean(wrong) > 0, f'+{np.mean(wrong):.2f} answers')

# 2. independence: the writer draws every draft with its own number
paths = [[10 + i, 5] for i in range(4)]; t = types.SimpleNamespace(paths=paths, tokens=[p[0] for p in paths], w=torch.tensor(q, dtype=torch.float64)); picks = []
for seed in range(3000):
    w = W.Write(types.SimpleNamespace(), torch.Generator().manual_seed(seed), t)
    out = lambda logits, **k: dict(x0=torch.full((K, 4), 99), **{f'{n}_probs': torch.ones(K, 4, 200) / 200 for n in ('raw', 'sample', 'rank')}, **{f'chosen_{n}_probs': torch.zeros(K, 4) for n in ('raw', 'sample', 'rank')})
    x = w.tokens(out)(torch.zeros(K, 4, 200))['x0']; picks.append(w.pick); assert [int(v) for v in x[:, 0]] == [paths[j][0] for j in w.pick]
P = np.array(picks); f = np.stack([(P == a).mean(0) for a in range(4)], 1); sd = np.sqrt(np.array(q) * (1 - np.array(q)) / len(P)).max()
check('every draft follows the table', np.abs(f - np.array(q)).max() < 5 * sd, f'largest gap {np.abs(f - np.array(q)).max():.3f}, expected spread {sd:.3f}')
pairs = [np.mean([(P[:, i] == a) & (P[:, j] == a) for a in range(4)], 1) for i, j in itertools.combinations(range(K), 2)]; gap = max(np.abs(p - np.array(q) ** 2).max() for p in pairs)
check('no two drafts know of each other (28 pairs)', gap < 5 * sd, f'largest gap to independence {gap:.3f}')

# 3. the tree against full enumeration on random made-up languages
MASK, STOP = opening.MASK, opening.STOPS[-1]
class Net:  # knows some answers and their chances; every masked cell shows its law given the words that stand. blur: a cell whose left neighbour is masked gives this much of its chance to three words that mean nothing
    def __init__(self, law, blur=0.): self.law, self.rows, self.blur = law, 0, blur
    def __call__(self, rows):
        self.rows += len(rows); z = torch.full((len(rows), len(rows[0]), 126464), -40.)
        for i, x in enumerate(rows):
            fit = {a: p for a, p in self.law.items() if all(t == MASK or t == (a[j] if j < len(a) else STOP) for j, t in enumerate(x))}; s = sum(fit.values())
            for j in range(len(x)):
                c = collections.Counter()
                for a, p in fit.items(): c[a[j] if j < len(a) else STOP] += p / s
                if self.blur and j and x[j - 1] == MASK and STOP in c:
                    c = collections.Counter({v: p * (1 - self.blur) for v, p in c.items()}); c.update({v: self.blur / 3 for v in (71, 72, 73)})
                for v, p in c.items(): z[i, j, v] = math.log(p)
        return z
def tree(net, limit=64): return B.grow(net, [], B.look(net, [], 16), limit)[0]
bad = 0; late = 0
for trial in range(40):
    g = random.Random(trial); stem = [g.randrange(50, 60) for _ in range(g.choice([0, 0, 1, 2, 3]))]; words = {tuple(stem + [g.randrange(1, 40) for _ in range(g.randint(1, 4))]) for _ in range(g.randint(2, 7))}
    p = np.random.default_rng(trial).dirichlet(np.ones(len(words)) * 4); law = dict(zip(sorted(words), p)); found = {tuple(f['ids']): f for f in tree(Net(law)) if f['ended']}
    first = min(next((j for j in range(8) if (a[j] if j < len(a) else -1) != (b[j] if j < len(b) else -1)), 9) for a, b in itertools.combinations(law, 2)) + 1; late += first > 1
    for a, f in found.items(): bad += a not in law or abs(math.exp(f['logp']) - law[a]) > 1e-3
    lost = [law[a] for a in law if a not in found]; bad += sum(x > .1 for x in lost); places = {f['at'][0] for f in found.values() if f['at']}; bad += len(found) > 1 and min(places) != first
check('the tree finds the answers with their right chances and the true branch point', bad == 0, f'40 made-up questions, in {late} of them the answers part behind token 1')
class Tok:
    def decode(self, ids): return ' '.join(map(str, ids))
g, differ, early, wrong, saved = np.random.default_rng(3), 0, 0, 0, []
for trial in range(40):
    law = {}
    while len(law) < 60: law[tuple(int(x) for x in g.integers(0, 4 + trial % 9, g.integers(1, 6)))] = float(g.gamma(.7))
    s = sum(law.values()); law = {a: p / s for a, p in law.items() if not any(a != b and b[:len(a)] == a for b in law)}; net = Net(law); root = B.look(net, [], 16); short = lambda t: [(x['text'], round(x['p'], 6)) for x in t]
    some = [p for p in sorted({a[:k] for a in law for k in (1, 2) if len(a) > k}) if g.random() < .3]; known = {p: net([list(p) + [MASK] * (16 - len(p))])[0, :B.SHOWN] for p in some}  # rows that were read before
    deep, ends, rounds = B.grow(Net(law), [], root, 112, known, Tok(), (16, 32))
    for n, most in ((16, 16), (48, 16), (48, 32), (112, 16)):
        own = Net(law); t, end, calls = B.grow(own, [], root, n, known, Tok(), (most,)); stop = B.cut(n, ends[most]); differ += short(B.merge([dict(f) for f in deep], Tok(), limit=stop, most=most)) != short(B.merge(t, Tok(), most=most))
        differ += own.rows != min(stop, rounds[-1]) or len(calls) - 1 != sum(x < stop for x in rounds[:-1]); early += end[most] is not None and end[most] < n
    B.NUCLEUS = .99999; own = Net(law); t, end, _ = B.grow(own, [], root, 10 ** 4, {}, Tok(), (16,)); full = Net(law); B.grow(full, [], root, 10 ** 4); B.NUCLEUS = .95  # no cell is cut, so that the list can be compared with full enumeration
    best = sorted(law, key=lambda a: -law[a])[:16]; wrong += {x['text'] for x in B.merge(t, Tok(), most=16)} != {Tok().decode(a) for a in best}; saved.append(own.rows / full.rows)
check('the stored tree, cut where a version stops, is the tree that the version itself grows, with the same rows and calls', differ == 0, f'{differ} of 160 lists differ; {early} stopped before their limit')
check('when the search stops, its list holds the sixteen likeliest answers of all', wrong == 0, f'40 made-up questions with up to 60 answers, {100 * np.mean(saved):.0f}% of the rows that the whole tree takes')
law = {(9, 5, 6): .5, (9, 7): .3, (8, 4, 3, 2): .2}; clear, dim = ({tuple(f['ids']): (round(math.exp(f['logp']), 3), f['at']) for f in tree(Net(law, b)) if f['ended']} for b in (0., .3))
check('a cell counts as a branch point only when the words on its left are in view: a model that hesitates without them changes nothing', clear == dim == {a: (p, (1, 2) if a[0] == 9 else (1,)) for a, p in law.items()}, str(dim))

# 4. the light version on a made-up model whose marks depend on every token it reads
from experiments.reach_dev.pool.lfcode import openfirst
from experiments.reach_dev.pool.next import fake
from src.data_utils import format_prompt
class Sealed(dict):
    """a request whose labels cannot be read without an error"""
    def __getitem__(self, k): assert k not in SECRET, f'the method reads {k}'; return super().__getitem__(k)
    def get(self, k, d=None): assert k not in SECRET, f'the method reads {k}'; return super().get(k, d)
SECRET = {'answers', 'gold', 'category', 'groups'}; ask = dict(split='dev', dataset='coverageqa', question='Name one letter. Give only one answer.')
for family in ('llada', 'dream'):
    kit = fake.kit(family, {'a': .4, 'b': .25, 'c': .15, 'd': .12, 'e': .08}); gap, texts, count = 0., [], collections.Counter()
    for i in range(3):
        item = dict(ask, id=f'x{i}', question=f'Name one letter, case {i}. Give only one answer.'); prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']
        with torch.inference_mode(): old = openfirst.Table(kit.model, kit.tok, item['question'], prompt, 16)
        new, _ = M.table(kit, item, 'dev50', M.LIGHT); q = dict(zip(new.note['said'], new.w.tolist())); gap = max([gap] + [abs(q[kit.tok.decode(x)] - float(w)) for x, w in zip(old.answers, old.w)])
    check(f'{family}: when every answer is one token long the light version is SCOUT itself, on real SCOUT code', gap < 2e-3, f'largest gap between the two tables {gap:.4f}')
    # the model may see other chances for token 1 on a short canvas than on the decoder's own: SCOUT and the tree have to take them from the same row
    from experiments.reach_dev.pool.m3lf import run
    class ByCanvas(dict):
        cells = 0
        def items(self): return super().items() if self.cells > 16 else dict(a=.1, b=.1, c=.2, d=.3, e=.3).items()
    own = ByCanvas(a=.4, b=.25, c=.15, d=.12, e=.08); kit = fake.kit(family, own); run.SIZE.update(dev50=(24, 12)); plain_forward = type(kit.model.model if hasattr(kit.model, 'model') else kit.model); old_forward = plain_forward.forward
    def forward(self, input_ids, *a, **k):
        r = input_ids[0].tolist(); own.cells = len(r) - 3 - max(i for i in range(len(r) - 2) if r[i:i + 3] == [ord('['), ord('a'), ord(']')]); return old_forward(self, input_ids, *a, **k)
    plain_forward.forward = forward; item = dict(ask, id='z'); prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']
    with torch.inference_mode(): old = openfirst.Table(kit.model, kit.tok, item['question'], prompt, 24)
    new, _ = M.table(kit, item, 'dev50', M.LIGHT); q = dict(zip(new.note['said'], new.w.tolist())); gap = max(abs(q[kit.tok.decode(x)] - float(w)) for x, w in zip(old.answers, old.w)); plain_forward.forward = old_forward
    check(f'{family}: the same holds when the model gives token 1 other chances on a short canvas', gap < 2e-3, f'largest gap {gap:.4f}')
    # one certain token at the first cell: SCOUT decides nothing there
    kit = fake.kit(family, {'gdoc': .4, 'gmeet': .35, 'gsheet': .25}); t, _ = M.table(kit, dict(ask, id='s'), 'dev50', M.LIGHT)
    check(f'{family}: where token 1 is certain and the answers part behind it, the tree answers', t is not None and set(t.note['said']) == {'gdoc', 'gmeet', 'gsheet'} and {a[0] for a in t.note['at']} == {2}, f"branch point at token {sorted({a[0] for a in t.note['at']}) if t is not None else '-'}")
    kit = fake.kit(family, {'abcdefghijklmnop': .97, 'zz': .03}); item = dict(ask, id='l'); left = M.table(kit, item, 'dev50', M.LIGHT); two = [W.draft(kit, item, 5, 'dev50', None, used)['texts'] for used in (0, 2)]
    check(f'{family}: a certain token that opens a long text is left to SCOUT, and the two rows of the test change none of its drafts', left == (None, 0) and two[0] == two[1])
    kit = fake.kit(family, {'pq': 1.}); left = M.table(kit, dict(ask, id='o'), 'dev50', M.LIGHT); check(f'{family}: a question with one short answer is left to SCOUT', left == (None, 2), f'{left[1]} rows on top')
    kit = fake.kit(family, {'gdoc': .4, 'gmeet': .25, 'gsheet': .15, 'zoom': .12, 'zip': .08}); item = dict(ask, id='y'); begin = M.begin; t, _ = M.table(kit, item, 'dev50', M.LIGHT)
    M.begin = lambda *a: (lambda b: (*b[:2], {}, *b[3:]))(begin(*a)); u, _ = M.table(kit, item, 'dev50', M.LIGHT); M.begin = begin; same = [t.note[k] == u.note[k] for k in ('said', 'p', 'at', 's', 'q')]
    check(f'{family}: the tree takes the rows of the test over; reading them again gives the same table', all(same) and t.rows < u.rows, f'{t.rows} rows and {t.calls} calls instead of {u.rows} and {u.calls}')
    a, b = B.Net(kit.model), B.Net(kit.model); x, y = (B.Ask(n, kit.tok, 'Name one letter.') for n in (a, b)); one, two = x.checks(('conditions', 'dialog'), list('abcde')), y.checks(('conditions~', 'dialog~'), list('abcde')); long = B.Net(kit.model); B.Ask(long, kit.tok, 'Name one letter.').checks(('conditions~', 'dialog~'), ['a', 'bcd', 'efghi'])
    check(f'{family}: rows of one length are the same rows when the answers are equally long, and one call for each check when they are not', list(one.values()) == list(two.values()) and a.calls == b.calls == long.calls == 2)
    runs = [M.drafts(kit, x, 7, 'dev50', M.LIGHT) for x in (item, Sealed(item, answers=[['gdoc']], gold=['zip'], category='x', groups=[1]), dict(item, answers=[['wrong']], gold=[0]))]
    check(f'{family}: sealed labels are never touched, and false labels change nothing', all(r['texts'] == runs[0]['texts'] and r['table'] == runs[0]['table'] for r in runs), f"places where the text branches: {sorted({x for v in runs[0]['table']['at'] for x in v})}")
    t, _ = M.table(kit, item, 'dev50', M.LIGHT); picks = np.array([W.straight(kit, item, seed, t)['pick'] for seed in range(3000)]); f = np.stack([(picks == a).mean(0) for a in range(len(t.answers))], 1); w = t.w.numpy(); sd = np.sqrt(w * (1 - w) / len(picks)).max()
    pairs = max(np.abs(np.mean([(picks[:, i] == a) & (picks[:, j] == a) for a in range(len(w))], 1) - w ** 2).max() for i, j in itertools.combinations(range(K), 2))
    check(f'{family}: drafts written straight follow the table and do not know of each other', np.abs(f - w).max() < 5 * sd and pairs < 5 * sd, f'largest gap to the table {np.abs(f - w).max():.3f}, to independence {pairs:.3f}, expected spread {sd:.3f}')

# 5. budget and data
most = 17 + 112 + 16 + 16 + 2; check('at most 256 rows for a request', most <= 256 and M.LIGHT['rows'] + 17 + 34 == 99 and M.FAST['rows'] + 17 + 8 == 73, f'light at most 99, fast at most 73, the deepest version {most}, SCOUT 256')
gold = [json.loads(l) for l in open('experiments/reach_dev/pool/next/gold_dev.jsonl')]; test = json.load(open('configs/split_manifest.json'))['splits']['coverageqa']['test_unseen']; quiz = {r['id']: r['question'] for r in map(json.loads, open('data/frozen/coverageqa.jsonl'))}; half = {r['id']: r['half'] for r in gold}
for path, halves in (('b200/b200_gop3.tar.gz', 'AB'),):
    with tarfile.open('experiments/reach_dev/pool/next/' + path) as f: names = {m.name: f.extractfile(m).read() for m in f.getmembers() if m.isfile()}
    data = {n: [json.loads(l) for l in b.decode().splitlines()] for n, b in names.items() if n.endswith('.jsonl')}; fields = {k for R in data.values() for r in R for k in r}; blob = b'\n'.join(b for n, b in names.items() if not n.endswith(('.py', '.sh')))
    check(f'{path}: the data hold prompts and nothing else, and no test question', fields <= {'id', 'half', 'question', 'query'} and not any(quiz[i].encode() in blob for i in test) and not [n for n in names if 'gold' in n or n.endswith(('.csv', '.parquet'))], f'{len(names)} files, fields {sorted(fields)}')
    asked = [r for n, R in data.items() if n.endswith('questions_dev.jsonl') for r in R]; check(f'{path}: only the halves it needs', {half[r['id']] for r in asked} == set(halves) and len(asked) == sum(h in halves for h in half.values()), f'{len(asked)} questions')
check('the two halves do not overlap', len(half) == len(gold) and not {r['question'] for r in map(json.loads, open('experiments/reach_dev/pool/next/questions_dev.jsonl')) if r['half'] == 'A'} & {r['question'] for r in map(json.loads, open('experiments/reach_dev/pool/next/questions_dev.jsonl')) if r['half'] == 'B'}, str(dict(collections.Counter(half.values()))))
print('ALL FINE' if all(done) else 'SOMETHING FAILS')
