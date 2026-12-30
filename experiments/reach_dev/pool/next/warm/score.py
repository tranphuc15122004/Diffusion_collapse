"""Scores the study of PREREG.md from saved drafts. Without the folder of the B200 run it writes the parts that need no new draft.
usage, from the project root: python -m experiments.reach_dev.pool.next.warm.score OUT TWIG_FOLDER CONTROL_FOLDER [ket_qua_prefix_t1 [ket_qua_kiem_egi]]

One batch of eight drafts, or eight draws from a law over a pool, becomes a Unit: the chance of n right drafts and the number of different right answers expected among m of them.
Two decoders are compared over every pair of seeds, two ways of choosing from the same drafts on the same batch. Intervals: bootstrap over questions, 10,000 times, both models together."""
import collections, csv, functools, gzip, hashlib, json, sys, tarfile
from math import comb
from pathlib import Path
import numpy as np
from src.metrics.knowledge import clean_qa_prediction, is_refusal, normalize_text
from experiments.reach_dev.acl2027_revision import check_replay as old
from experiments.reach_dev.pool.next.branch import key
from experiments.reach_dev.pool.next.control.pack import rows
from experiments.reach_dev.pool.next.final.score import Gold, unlike
HERE = Path(__file__).resolve().parent; NIGHT = HERE.parents[1] / 'lfcode/night/b200'; COLAB = HERE.parents[2] / 'colab_runs/vi_tri_20261227/ket_qua_vi_tri/cells.jsonl'
TWO, MODELS, CAP, K = ('llada', 'dream'), dict(llada='LLaDA', dream='Dream', pooled='hai mô hình'), 6.9, 8
SEEDS = dict(q=(909, 1010), covtest=(404, 505, 606, 707, 808)); SETS = dict(q='QAMPARI', covtest='CoverageQA')
NAMES = dict(twig='TWIG', lead='Prefix', prefix_t1='Prefix T=1', det_post='Det', egi_paper='EGI', nocheck='chỉ token đầu T=1', when1='Det, ô 1 viết trước', no_tree='lấy mẫu thay cho cây', tree_sure='cây theo thứ tự tự tin', tlc_off32='TLC', egi_check='EGI, kiểm ở token đầu', only_p='TWIG bỏ phép kiểm', leaf_p='lá đã xong: p', leaf_std='lá đã xong: p × odds', leaf_one='lá đã xong: chỉ phạt',
             **{f'{a}{t}': f'{n}, {u}' for a, n in (('lead', 'Prefix'), ('prefix_t1', 'Prefix T=1'), ('egi_paper', 'EGI')) for t, u in (('_neutral', 'rút lại đều'), ('_checked', 'rút lại theo phép kiểm'))})
MEASURES = 'acc pass8 distinct recall8 beyond_first p0 p1 p2'.split(); GAPS = [*MEASURES, 'matched', 'eligible', 'fixed2']


class Unit:
    def __init__(self, n, a, two, v): self.n, self.a, self.two, self.v = n, a, two, v
    @staticmethod
    def mean(U): return Unit(*(np.mean([getattr(u, k) for u in U], 0) for k in ('n', 'a', 'two', 'v')))


def batch(groups, size):
    """eight drafts that were written; groups: number of the accepted answer or None"""
    c = tuple(sorted(collections.Counter(g for g in groups if g is not None).values())); return counted(c, len(groups), size)


@functools.lru_cache(None)
def counted(c, k, size):
    n, d = sum(c), len(c); return Unit(np.eye(K + 1)[n], np.array([unlike(c, min(n, m)) for m in range(K + 1)]), unlike(c, 2) if n > 1 else 0., np.array([100 * n / k, n > 0, d, 100 * d / size, max(d - 1, 0), d == 0, d == 1, d > 1], float))


def law(weights, groups, size, k=K):
    """k independent draws with replacement, exactly"""
    w = np.asarray(weights, float); assert (w >= 0).all() and w.sum() > 0; w = w / w.sum(); r = collections.defaultdict(float)
    for x, g in zip(w, groups):
        if g is not None: r[g] += x
    r = np.array(list(r.values())); a = min(1., r.sum()) if len(r) else 0.; n = np.array([comb(k, j) * a ** j * (1 - a) ** (k - j) for j in range(k + 1)]); d = np.array([(1 - (1 - r / a) ** m).sum() if a else 0. for m in range(k + 1)])
    p0, one = (1 - a) ** k, float(((1 - a + r) ** k - (1 - a) ** k).sum()) if a else 0.; D = float((1 - (1 - r) ** k).sum()) if a else 0.
    return Unit(n, np.array([n @ d[np.minimum(np.arange(k + 1), m)] for m in range(k + 1)]), float(n[2:].sum() * d[2]), np.array([100 * a, 1 - p0, D, 100 * D / size, D - 1 + p0, p0, one, 1 - p0 - one]))


def gap(x, y): t, u = x.n[2:].sum(), y.n[2:].sum(); return np.array([*(x.v - y.v), y.n @ x.a - x.n @ y.a, t * u, x.two * u - y.two * t])  # at the smaller number of right drafts of each pair
def across(X, Y): return gap(Unit.mean(list(X.values())), Unit.mean(list(Y.values())))  # every pair of seeds
def within(X, Y): assert X.keys() == Y.keys(); return np.mean([gap(X[s], Y[s]) for s in X], 0)


@functools.lru_cache(None)
def shares(n, times=10000): r = np.random.default_rng(0).integers(0, n, (times, n)); return np.stack([np.bincount(x, minlength=n) for x in r]).astype(float) / n


def ci(v, level=.95, times=10000): v = np.asarray(v, float); lo, hi = np.quantile(shares(len(v), times) @ v, [(1 - level) / 2, (1 + level) / 2]); return [float(v.mean()), float(lo), float(hi)]
def ratio(a, b):  # a difference among the pairs that can show one
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not b.sum(): return [np.nan] * 3
    W = shares(len(a)); low = W @ b; return [float(a.sum() / b.sum()), *map(float, np.quantile((W @ a)[low > 0] / low[low > 0], [.025, .975]))]
say = lambda x, n=3: 'không tính được' if np.isnan(x[0]) else f'{x[0]:+.{n}f} [{x[1]:+.{n}f}, {x[2]:+.{n}f}]'


def whole(t, answers):
    """an answer counts only if the full cleaned text is one of its names"""
    p = normalize_text(clean_qa_prediction(t or '')); return None if not p or is_refusal(t) else next((k for k, names in enumerate(answers) if p in {normalize_text(n) for n in names} - {''}), None)


class Data:
    def __init__(self, twig, control, new=None, egi=None):
        self.gold = Gold(json.loads((HERE.parent / 'unified/gold.json').read_text(encoding='utf-8'))); g = self.gold.g; self.ids = {s: sorted(g[s]) for s in SETS}; self.topic = {i: x['category'] for i, x in g['covtest'].items()}
        self.texts, self.marks, self.tree, self.pairs, self.late, self.new = collections.defaultdict(dict), {}, {}, {}, collections.defaultdict(dict), Path(new) if new else None
        keep = {'covtest': 'det_post egi_paper lead tlc_off32 nocheck when1 det_post~t12 det_post~t15 egi_i30 tlc_off32~t15'}
        def put(r): k = r['data'], r['model'], r['arm'], r['id']; assert r['seed'] not in self.texts[k] and len(r['texts']) == 8, k; self.texts[k][r['seed']] = r['texts']
        with gzip.open(NIGHT / 'gop/cells_slim.jsonl.gz', 'rt', encoding='utf-8') as f:
            for r in map(json.loads, f):
                if r['data'] == 'covtest' and r['model'] in TWO and r['arm'] in keep['covtest'].split(): put(r)
        for r in rows(Path(control) / 'cells.jsonl'):
            if r['data'] == 'q' and r['arm'] == 'lead': put(r)
        for r in rows(Path(twig) / 'cells.jsonl'):
            s, m, a, i = (r[k] for k in ('data', 'model', 'arm', 'id'))
            if m not in TWO: continue
            if s == 'pairs' and 'texts' in r: self.pairs[m, i, r['seed'], a] = r
            elif s == 'q' and a in ('det_post', 'egi_paper', 'tlc_off32', 'egi_check'): put(r)
            elif s in SETS and a in ('twig', 'no_tree', 'only_p', 'tree_sure'): self.texts[s, m, a, i] = {int(k): v for k, v in r['drafts'].items()}; self.tree[s, m, a, i] = {k: r[k] for k in ('leaves', 'finished', 'ended', 'cost')}
        for r in rows(COLAB):
            if r['data'] == 'covtest' and r['arm'] == 'egi_check' and r['model'] in TWO: put(r)
        for r in (r for f in (new, egi) if f for r in rows(Path(f) / 'cells.jsonl')):
            k = r['data'], r['model'], r['id'], r['seed']
            a = dict(prefix_t1='prefix_t1', check_lead='lead', check_egi_paper='egi_paper')[r['arm']]
            if a == 'prefix_t1': put(r)
            T = self.texts[r['data'], r['model'], a, r['id']][r['seed']]
            if hashlib.sha256(repr(T).encode()).hexdigest()[:16] != r['digest'] or len(r['marks']) != 8 or (a, *k) in self.marks: raise SystemExit(f'phép kiểm không khớp bản nháp: {a} {k}')
            self.marks[a, *k] = r['marks']
        self.memo = {}

    def groups(self, s, i, texts, strict=False):
        def one(t):
            k = s, i, t, strict
            if k not in self.memo: self.memo[k] = whole(t, self.gold.g[s][i]['answers']) if strict else self.gold(s, i, t)
            return self.memo[k]
        return [one(t) for t in texts]
    def size(self, s, i): return len(self.gold.g[s][i]['answers'])

    def arm(self, s, m, a, seeds=None, strict=False):
        """question -> seed -> Unit"""
        base, _, how = a.partition('_neutral') if a.endswith('_neutral') else a.partition('_checked') if a.endswith('_checked') else (a, '', None); out = {}
        for i in self.ids[s]:
            n = self.size(s, i)
            if a.startswith('leaf_'):
                f = self.tree[s, m, 'twig', i]['finished']
                if not f: continue
                p, c = np.array([x[1] for x in f]), np.clip([x[2] for x in f], -CAP, CAP); z = p + dict(leaf_p=0 * c, leaf_std=c, leaf_one=np.minimum(c, 0))[a]; out[i] = {0: law(np.exp(z - z.max()), self.groups(s, i, [x[0] for x in f], strict), n)}; continue
            T = {k: t for k, t in self.texts.get((s, m, base, i), {}).items() if k in (seeds or SEEDS[s])}
            if not T: return {}
            if how is None: out[i] = {k: batch(self.groups(s, i, t, strict), n) for k, t in T.items()}; continue
            if any((base, s, m, i, k) not in self.marks for k in T): return {}
            out[i] = {k: law(weights(self.marks[base, s, m, i, k]) if a.endswith('_checked') else np.ones(8), self.groups(s, i, t, strict), n) for k, t in T.items()}
        return out


def weights(marks): return np.exp(np.clip([-CAP if x is None else x for x in marks], -CAP, CAP))
def same_pool(a, b): f = lambda x: x.replace('_neutral', '').replace('_checked', ''); return f(a) == f(b) or a.startswith('leaf_') and b.startswith('leaf_')


class Book:
    def __init__(self, D, out): self.D, self.out, self.csv, self.text, self.cache = D, Path(out), collections.defaultdict(list), [], {}
    def arm(self, s, m, a, seeds=None, strict=False):
        k = s, m, a, seeds, strict
        if k not in self.cache: self.cache[k] = self.D.arm(s, m, a, seeds, strict)
        return self.cache[k]
    def gaps(self, s, a, b, ids=None, seeds=None, strict=False):
        """model -> array questions × GAPS, and the pooled one"""
        A = {m: (self.arm(s, m, a, seeds, strict), self.arm(s, m, b, seeds, strict)) for m in TWO}
        if not all(x and y for x, y in A.values()): return None
        if a == 'when1' or b == 'when1': A = {m: tuple({i: {k: u for k, u in v.items() if k in (404, 505)} for i, v in x.items()} for x in t) for m, t in A.items()}
        ids = [i for i in ids or self.D.ids[s] if all(i in x and i in y for x, y in A.values())]; f = within if same_pool(a, b) else across
        G = {m: np.array([f(x[i], y[i]) for i in ids]) for m, (x, y) in A.items()}; G['pooled'] = np.mean(list(G.values()), 0); return ids, G
    def add(self, *lines): self.text += lines
    def table(self, head, body): self.add('', '| ' + ' | '.join(head) + ' |', '|---' + '|---:' * (len(head) - 1) + '|', *('| ' + ' | '.join(map(str, r)) + ' |' for r in body), '')
    def save(self):
        self.out.mkdir(parents=True, exist_ok=True)
        for name, body in self.csv.items():
            head = list(dict.fromkeys(k for r in body for k in r))
            with (self.out / f'{name}.csv').open('w', newline='', encoding='utf-8') as f: w = csv.DictWriter(f, head); w.writeheader(); w.writerows(body)
        (self.out / 'KET_QUA.md').write_text('\n'.join(self.text) + '\n', encoding='utf-8')


def means(R):
    R.add('## 1. Trung bình từng cách viết', '', 'LLaDA / Dream. "Có câu đúng" là tỉ lệ bộ tám bản nháp có ít nhất một câu đúng; "đáp án thêm" là số đáp án đúng khác nhau ngoài đáp án đầu. #Ans = có câu đúng + đáp án thêm.')
    for s, title in SETS.items():
        body = []
        for a in [x for x in NAMES if not x.startswith('leaf_')]:
            V = {m: np.mean([Unit.mean(list(u.values())).v for u in R.arm(s, m, a).values()], 0) for m in TWO if R.arm(s, m, a)}
            for m, v in V.items(): R.csv['main'].append(dict(dataset=s, model=m, arm=a, seeds=len(next(iter(R.arm(s, m, a).values()))), **dict(zip(MEASURES, v.round(5)))))
            if len(V) == 2: body.append([NAMES[a], *(' / '.join(f'{V[m][k]:.{n}f}' for m in TWO) for k, n in ((0, 2), (2, 3), (1, 3), (4, 3), (3, 2)))])
        R.add('', f'### {title}'); R.table(['', 'Acc', '#Ans', 'Có câu đúng', 'Đáp án thêm', 'R@8'], body)


CONTRASTS = [('twig', 'prefix_t1'), ('twig', 'lead'), ('prefix_t1', 'lead'), ('nocheck', 'lead'), ('prefix_t1_neutral', 'prefix_t1'), ('prefix_t1_checked', 'prefix_t1_neutral'), ('prefix_t1_checked', 'prefix_t1'), ('lead_neutral', 'lead'), ('lead_checked', 'lead_neutral'), ('lead_checked', 'lead'),
             ('twig', 'prefix_t1_checked'), ('twig', 'lead_checked'), ('egi_paper_neutral', 'egi_paper'), ('egi_paper_checked', 'egi_paper_neutral'), ('egi_paper_checked', 'egi_paper'), ('twig', 'egi_paper_checked'), ('twig', 'egi_check'), ('nocheck', 'prefix_t1'), ('twig', 'only_p'), ('twig', 'no_tree'), ('twig', 'det_post'), ('twig', 'egi_paper'), ('when1', 'det_post'), ('when1', 'lead'), ('twig', 'tree_sure'), ('twig', 'tlc_off32'), ('leaf_p', 'prefix_t1'), ('leaf_p', 'lead'), ('twig', 'leaf_p'), ('leaf_std', 'leaf_p'), ('leaf_one', 'leaf_p'), ('leaf_one', 'leaf_std')]


def compare(R):
    R.add('## 2. Hiệu giữa các cách viết', '', 'Khoảng 95% trong ngoặc vuông. "Cùng số câu đúng": #Ans khi hai bên có cùng số bản nháp đúng. "So được": tỉ lệ cặp có từ hai bản nháp đúng ở cả hai bên; các cặp còn lại tính là hoà.')
    for s, title in SETS.items():
        body = []
        for a, b in CONTRASTS:
            x = R.gaps(s, a, b)
            if not x: continue
            ids, G = x
            for m, g in G.items():
                c, r = [ci(v) for v in g.T], ratio(g[:, 8], g[:, 9])
                R.csv['paired'].append(dict(dataset=s, model=m, left=a, right=b, questions=len(ids), **{f'{k}{t}': round(v, 5) for k, z in zip(GAPS, c) for t, v in zip(('', '_lo', '_hi'), z)}, **{f'matched_if_eligible{t}': round(v, 5) for t, v in zip(('', '_lo', '_hi'), r)}))
                R.csv['first_hits'].append(dict(dataset=s, model=m, left=a, right=b, distinct=round(c[2][0], 5), from_first=round(c[1][0], 5), from_more=round(c[4][0], 5), first_lo=round(c[1][1], 5), first_hi=round(c[1][2], 5), more_lo=round(c[4][1], 5), more_hi=round(c[4][2], 5)))
                R.csv['eligibility'].append(dict(dataset=s, model=m, left=a, right=b, eligible=round(c[9][0], 5), matched=round(c[8][0], 5), matched_if_eligible=round(r[0], 5), fixed_two=round(c[10][0], 5)))
                body.append([f'{NAMES[a]} − {NAMES[b]}, {MODELS[m]}', say(c[0], 2), say(c[2]), say(c[1]), say(c[4]), say(c[8]), f'{100 * c[9][0]:.0f}%'])
        R.add('', f'### {title}'); R.table(['', 'Acc', '#Ans', 'phần có câu đúng', 'phần đáp án thêm', 'Cùng số câu đúng', 'So được'], body)
    for name, f in (('verifier', lambda r: r['left'].endswith(('_checked', '_neutral')) or r['right'].endswith('_checked')), ('finished', lambda r: 'leaf_' in r['left'] + r['right']), ('openings', lambda r: {'nocheck', 'when1'} & {r['left'], r['right']})): R.csv[name] = [r for r in R.csv['paired'] if f(r)]


def primary(R):
    if not R.D.new: return
    R.add('## 0. Hai so sánh chính, ghi trước khi chạy', '', 'TWIG trừ Prefix T=1, trung bình hai mô hình, khoảng 97,5%.', '')
    for s, k, t in (('q', 2, '#Ans'), ('covtest', 8, '#Ans khi cùng số bản nháp đúng')):
        g = R.gaps(s, 'twig', 'prefix_t1')[1]; c = ci(g['pooled'][:, k], .975); R.csv['primary'].append(dict(dataset=s, measure=GAPS[k], estimate=c[0], lo=c[1], hi=c[2]))
        R.add(f"- {SETS[s]}, {t}: {say(c)}. {'TWIG hơn.' if c[1] > 0 else 'Prefix T=1 hơn.' if c[2] < 0 else 'Chưa phân biệt được.'} Từng mô hình: " + '; '.join(f'{MODELS[m]} {say(ci(g[m][:, k]))}' for m in TWO) + '.')
    R.add('')


def member(rows4, gold, size):
    """early minus late at token 1 and at b, at the smallest number of right drafts of the four conditions"""
    U = {a: batch(g, size) for a, g in rows4.items()}; m = min(int(u.n.argmax()) for u in U.values()); d = {a: np.array([u.v[2], u.a[m] if m > 1 else 0., u.v[0]]) for a, u in U.items()}
    return d['t1_early'] - d['t1_late'], d['b_early'] - d['b_late'], float(m > 1)


def timing(R):
    """A3: 201 pairs of questions with passages; one member's answers share an opening of b - 1 tokens, the other's part at token 1"""
    D, g = R.D, R.D.gold.g['pairs']; at = collections.defaultdict(dict); [at[x['pair']].__setitem__('shared' if x['late'] else 'partner', i) for i, x in g.items()]; pairs, arms = sorted(at), ('t1_early', 't1_late', 'b_early', 'b_late'); assert len(D.pairs) == 9648 and len(pairs) == 201 and all(len(v) == 2 for v in at.values()); bad = 0
    out, both = {}, []
    for m in TWO:
        X = []
        for p in pairs:
            per = []
            for seed in (1201, 1301):
                V = {}
                for side, i in at[p].items():
                    r = {a: D.pairs[m, i, seed, a] for a in (*arms, 't1_hidden', 'b_hidden')}; assert all(len(x['texts']) == 8 for x in r.values()); b = r['b_early']['cell']; bad += r['b_late']['cell'] != b or r['t1_early']['cell'] != 1
                    for x, y in (('t1_early', 't1_hidden'), ('b_early', 'b_hidden')): c = r[x]['cell'] - 1; bad += c < 16 and [z[c] for z in r[x]['ids']] != [z[c] for z in r[y]['ids']]
                    V[side] = member({a: D.groups('pairs', i, r[a]['texts']) for a in arms}, None, D.size('pairs', i)); V[side + ' b'] = b
                bad += V['shared b'] != V['partner b']; s, q = V['shared'], V['partner']; per.append([*s[0], *s[1], *q[0], *q[1], *((s[1] - q[1]) + (q[0] - s[0])), s[2], q[2]])
            X.append(np.mean(per, 0))
        out[m] = np.array(X)
    out['pooled'] = np.mean([out[m] for m in TWO], 0); body = []; names = ['câu chung đầu, viết sớm ở token 1', 'câu chung đầu, viết sớm ở ô tách b', 'câu đối chứng, viết sớm ở token 1', 'câu đối chứng, viết sớm ở ô b', 'tương tác']
    for m, x in out.items():
        for j, n in enumerate(names):
            c = [ci(x[:, 3 * j + k]) for k in range(3)]; e = x[:, 15 if j < 2 else 16].mean() if j < 4 else np.nan; body.append([f'{MODELS[m]}, {n}', say(c[0]), say(c[1]), say(c[2], 2), '' if j == 4 else f'{100 * e:.0f}%'])
            R.csv['timing_pairs'].append(dict(model=m, contrast=n, pairs=len(x), **{f'{k}{t}': round(v, 5) for k, z in zip(('distinct', 'matched', 'acc'), c) for t, v in zip(('', '_lo', '_hi'), z)}, eligible=round(float(e), 5)))
    R.add('## 3. Viết ô rẽ nhánh sớm hay muộn, 201 cặp câu có đoạn văn', '', 'Hiệu "viết sớm trừ viết muộn". Tương tác lớn hơn 0: viết sớm chỉ giúp khi đúng ô mà các đáp án tách nhau. ' + (f'CẢNH BÁO: {bad} chỗ dữ liệu không khớp thiết kế.' if bad else 'Dữ liệu khớp thiết kế ở mọi ô.')); R.table(['', '#Ans', 'Cùng số câu đúng', 'Acc', 'So được'], body); R.bad = bad


def replay(R):
    """the CoverageQA intervention: token 1 drawn early or late, shown to the rest of the text or not"""
    ids, cells = old.read_archive(); topic = R.D.topic; body = []
    def common(b, two=False): m = min(map(len, b)); return [old.rarefy(g, 2 if two else m) if m > 1 else 0. for g in b]
    def rows4(m, i): return [cells[m, i, s] for s in old.SEEDS]
    pick = np.random.default_rng(0)
    def row(name, f, some=ids):
        W = np.array([[f(m, i) for i in some] for m in TWO])
        for m, v in zip((*TWO, 'pooled'), (*W, W.mean(0))): c = ci(v, times=20000); R.csv['replay'].append(dict(model=m, contrast=name, questions=len(some), estimate=round(c[0], 5), lo=round(c[1], 5), hi=round(c[2], 5))); body.append([f'{name}, {MODELS[m]}', len(some), say(c)])
    act = lambda d: d[0] - d[1] - d[2] + d[3]; far = [i for i in ids if topic[i] != 'country']; assert len(far) == 47
    row('tương tác, cùng số câu đúng', lambda m, i: np.mean([act(common(b)) for b in rows4(m, i)])); row('tương tác, luôn hai câu đúng', lambda m, i: np.mean([act(common(b, True)) for b in rows4(m, i)])); row('tương tác, bỏ câu về quốc gia', lambda m, i: np.mean([act(common(b)) for b in rows4(m, i)]), far)
    def two(x, y): d = common([x, y]); return d[0] - d[1]
    for n, j in (('rút sớm trừ rút muộn', 1), ('cho thấy trừ giấu', 2)): row(n + ', cùng seed', lambda m, i, j=j: np.mean([two(b[0], b[j]) for b in rows4(m, i)])); row(n + ', chéo seed', lambda m, i, j=j: np.mean([two(a[0], b[j]) for a, b in (rows4(m, i), rows4(m, i)[::-1])]))
    R.add('## 4. Can thiệp vào token đầu trên CoverageQA'); R.table(['', 'Câu', 'Hiệu #Ans'], body)


def stops(R):
    """what stands next to the first cell when it is written last"""
    E, C, body = dict(llada=(126081, 126348), dream=(151643, 151645)), dict(llada=62, dream=61), []; V = collections.defaultdict(list)
    with tarfile.open(old.ARCHIVE, 'r|gz') as t:
        for f in t:
            if f.name != 'ket_qua_1card/cells.jsonl': continue
            for l in t.extractfile(f):
                if b'timing_grid' not in l: continue
                r = json.loads(l)
                if r['data'] != 'T': continue
                m = r['model']; per = []
                for d, ids in enumerate(r['conditions']['donor']['ids']):
                    p = [x for s in r['schedule'][:31] for x in s[d]]; assert len(p) == len(set(p)) == C[m] and 0 not in p and len(ids) == 64; h = [x for x in p if ids[x] in E[m]]; per.append([1 in p, 1 in h, len(h), len(p) - len(h), min(h) + 1 if h else np.nan])
                a = np.array(per, float); V[m, r['id']].append([*a[:, :4].mean(0), np.nan if np.isnan(a[:, 4]).all() else np.nanmean(a[:, 4]), np.isnan(a[:, 4]).mean(), r['trajectory'][0][0][0], r['trajectory'][31][0][0], r['trajectory'][31][0][3]])
    names = ['ô 2 đã viết', 'ô 2 là dấu dừng', 'số dấu dừng đã viết', 'số token khác đã viết', 'dấu dừng sớm nhất ở ô', 'không có dấu dừng', 'entropy của ô 1 ở bước 1', 'entropy của ô 1 ở bước 32', 'xác suất các token đầu đúng ở bước 32']; I = R.D.ids['covtest']; X = {m: np.array([np.nanmean(V[m, i], 0) for i in I]) for m in TWO}; assert all(len(V[m, i]) == 2 for m in TWO for i in I)
    for j, n in enumerate(names):
        c = {m: ci(X[m][~np.isnan(X[m][:, j]), j]) for m in TWO}; body.append([n, *(f'{c[m][0]:.3f} [{c[m][1]:.3f}, {c[m][2]:.3f}]' for m in TWO)]); [R.csv['replay_stops'].append(dict(model=m, measure=n, mean=round(c[m][0], 5), lo=round(c[m][1], 5), hi=round(c[m][2], 5))) for m in TWO]
    for a, b in ((1, 7), (1, 8)):
        z = {}
        for m in TWO: x, y = (np.unique(X[m][:, j].round(9), return_inverse=True) for j in (a, b)); x, y = (np.array([(np.cumsum(n := np.bincount(u))[k] - (n[k] - 1) / 2) for k in u], float) for _, u in (x, y)); W = shares(len(x)); W = np.vstack([np.full(len(x), 1 / len(x)), W]); mx, my = W @ x, W @ y; c = (W @ (x * y) - mx * my) / np.sqrt((W @ x ** 2 - mx ** 2) * (W @ y ** 2 - my ** 2)); z[m] = float(c[0]), *map(float, np.nanquantile(c[1:], [.025, .975]))
        n = f'tương quan hạng: {names[a]} với {names[b]}'; body.append([n, *(f'{z[m][0]:.2f} [{z[m][1]:.2f}, {z[m][2]:.2f}]' for m in TWO)]); [R.csv['replay_stops'].append(dict(model=m, measure=n, mean=round(z[m][0], 5), lo=round(z[m][1], 5), hi=round(z[m][2], 5))) for m in TWO]
    R.add('## 5. Khi ô 1 được viết cuối cùng, quanh nó đã có gì', '', 'Trung bình 95 câu, 2 seed, 8 bản nháp. Chỉ mô tả, không chứng minh dấu dừng gây ra hiện tượng.'); R.table(['', 'LLaDA', 'Dream'], body)


def search(R):
    body = []
    for s in SETS:
        for a in ('twig', 'no_tree', 'tree_sure'):
            for m in TWO:
                T = [R.D.tree[s, m, a, i] for i in R.D.ids[s]]; v = np.array([[t['leaves'], len(t['finished']), len({key(x[0]) for x in t['finished']}), bool(t['finished']), t['ended'], t['cost']['tree'], t['cost']['all']] for t in T], float); names = 'kept_paths finished different_finished any_finished mass_finished rows_search rows_all'.split()
                R.csv['search_pools'].append(dict(dataset=s, model=m, arm=a, **{f'{n}_{k}': round(float(f(v[:, j])), 4) for j, n in enumerate(names) for k, f in (('mean', np.mean), ('median', np.median), ('min', np.min), ('max', np.max))})); body.append([f'{SETS[s]}, {NAMES[a]}, {MODELS[m]}', f'{np.median(v[:, 1]):.0f}', f'{np.median(v[:, 2]):.0f}', f'{100 * v[:, 3].mean():.1f}%', f'{v[:, 5].mean():.0f}', f'{v[:, 6].mean():.0f}'])
    R.add('## 6. Kho đáp án tìm được', '', 'Trung vị theo câu hỏi. Lấy mẫu độc lập chỉ lưu các đường khác nhau, nên không biết số đường trước khi gộp.'); R.table(['', 'Đường đã xong', 'Đáp án khác nhau', 'Câu có đáp án xong', 'Hàng đọc để tìm', 'Tổng hàng đọc'], body)


def failures(R):
    lost = collections.defaultdict(set); want = {'det_post~t12': 3, 'det_post~t15': 6, 'egi_i30': 4, 'tlc_off32~t15': 2}
    for k in json.loads((NIGHT / 'goc/failed.json').read_text()):
        p = k.split('|')
        if len(p) == 5 and p[0] == 'dream' and p[1] == 'covtest' and p[2] in want and int(p[3]) not in R.D.texts.get(('covtest', 'dream', p[2], p[4]), {}): lost[p[2]].add((p[4], int(p[3])))
    assert {a: len(v) for a, v in lost.items()} == want, lost; T, body = R.arm('covtest', 'dream', 'twig'), []
    for a, gone in lost.items():
        have = {i: {k: batch(R.D.groups('covtest', i, t), R.D.size('covtest', i)) for k, t in R.D.texts.get(('covtest', 'dream', a, i), {}).items()} for i in R.D.ids['covtest']}; full = {i: dict(v) for i, v in have.items()}; [full[i].__setitem__(k, batch([None] * 8, R.D.size('covtest', i))) for i, k in gone]; row = [a, len(gone)]
        for tag, X in (('có sẵn', have), ('tính hỏng là sai', full)):
            X = {i: v for i, v in X.items() if v}; v = np.mean([Unit.mean(list(u.values())).v for u in X.values()], 0); g = ci([across(T[i], X[i])[8] for i in X]); row += [f'{v[0]:.2f}', f'{v[2]:.3f}', say(g)]; R.csv['failures'].append(dict(arm=a, view=tag, failed=len(gone), batches=sum(map(len, X.values())), questions=len(X), acc=round(v[0], 4), pass8=round(v[1], 5), distinct=round(v[2], 5), twig_minus_matched=round(g[0], 5), lo=round(g[1], 5), hi=round(g[2], 5)))
        body.append(row)
    R.add('## 7. 15 lô hỏng của Dream trên CoverageQA', '', 'Ba cột đầu chỉ dùng lô có sẵn; ba cột sau tính mỗi lô hỏng là tám câu sai.'); R.table(['', 'Lô hỏng', 'Acc', '#Ans', 'TWIG hơn, cùng số câu đúng', 'Acc', '#Ans', 'TWIG hơn, cùng số câu đúng'], body)


def robust(R):
    """leave one topic out, one seed, one seed less, whole names"""
    pairs = [('twig', 'prefix_t1'), ('twig', 'lead'), ('prefix_t1', 'lead'), ('prefix_t1_checked', 'prefix_t1_neutral'), ('lead_checked', 'lead_neutral'), ('egi_paper_checked', 'egi_paper_neutral'), ('twig', 'prefix_t1_checked'), ('twig', 'lead_checked'), ('twig', 'egi_paper_checked')]; topic = R.D.topic; count = collections.Counter(topic.values()); assert dict(count) == dict(country=48, physic=23, athlete=10, chemical=8, park=4, instrument=2), count; body = []
    for s in SETS:
        views = [(f'chỉ seed {k}', dict(seeds=(k,))) for k in SEEDS[s]] + ([(f'bỏ seed {k}', dict(seeds=tuple(x for x in SEEDS[s] if x != k))) for k in SEEDS[s]] + [(f'bỏ chủ đề {t}', dict(ids=[i for i in R.D.ids[s] if topic[i] != t])) for t in count] + [('khớp nguyên câu', dict(strict=True))] if s == 'covtest' else [])
        for a, b in pairs:
            x = R.gaps(s, a, b)
            if not x: continue
            base = {m: g.mean(0) for m, g in x[1].items()}; seen = collections.defaultdict(list)
            for name, o in views:
                ids, G = R.gaps(s, a, b, **o)
                for m, g in G.items():
                    for k in (0, 2, 8): c = ci(g[:, k]); R.csv['robustness'].append(dict(dataset=s, model=m, left=a, right=b, view=name, questions=len(ids), seeds=' '.join(map(str, o.get('seeds', SEEDS[s]))), measure=GAPS[k], estimate=round(c[0], 5), full=round(base[m][k], 5), change=round(c[0] - base[m][k], 5), lo=round(c[1], 5), hi=round(c[2], 5), eligible=round(g[:, 9].mean(), 4), sign_change=bool(c[0] * base[m][k] < 0))); m == 'pooled' and seen[k].append((c[0], name, c))
            for k in (2, 8): lo, hi = min(seen[k]), max(seen[k]); body.append([f"{SETS[s]}, {NAMES[a]} − {NAMES[b]}, {'#Ans' if k == 2 else 'cùng số câu đúng'}", f"{base['pooled'][k]:+.3f}", f'{lo[0]:+.3f} ({lo[1]})', f'{hi[0]:+.3f} ({hi[1]})', next((say(c) for _, n, c in seen[k] if n == 'khớp nguyên câu'), '')])
    R.add('## 8. Kiểm tra độ bền', '', 'Trung bình hai mô hình. Thấp nhất và cao nhất trong các cách xem: từng seed, bỏ từng seed, bỏ từng chủ đề, chấm khớp nguyên câu.'); R.table(['', 'Đầy đủ', 'Thấp nhất', 'Cao nhất', 'Khớp nguyên câu'], body)


def chosen(groups, marks, size, name, times=2048):
    """eight of sixteen drafts without replacement: uniform, in proportion to the odds, the eight best"""
    s = np.log(weights(marks)); z = np.random.default_rng(int.from_bytes(__import__('hashlib').sha256(f'0|{name}'.encode()).digest()[:8], 'big')).gumbel(size=(times, 16)); G = np.array([-1 if g is None else g for g in groups]); out = {}
    for rule, x in (('uniform', z), ('weighted', z + s), ('top', s[None])):
        pick = np.argsort(-x, 1, kind='stable')[:, :8]; c = collections.Counter(tuple(sorted(collections.Counter(r[r >= 0].tolist()).values())) for r in np.sort(G[pick], 1)) ; U = [(counted(k, 8, size), n) for k, n in c.items()]; w = np.array([n for _, n in U], float) / sum(c.values()); out[rule] = Unit(*(np.tensordot(w, np.array([getattr(u, k) for u, _ in U]), 1) for k in ('n', 'a', 'two', 'v')))
    return out


def sixteen(R, times=2048):
    D, S = R.D, SEEDS['covtest']; two = [(a, b) for j, a in enumerate(S) for b in S[j + 1:]]; body = []; T = dict(uniform='rút đều', weighted='theo phép kiểm', top='tám bản điểm cao nhất')
    for a in ('prefix_t1', 'lead', 'egi_paper'):
        if (a, 'covtest', 'llada', D.ids['covtest'][0], S[0]) not in D.marks: continue
        X = {m: [{p: chosen(sum((D.groups('covtest', i, D.texts['covtest', m, a, i][k]) for k in p), []), sum((D.marks[a, 'covtest', m, i, k] for k in p), []), D.size('covtest', i), f'{m}|{a}|{i}|{p}', times) for p in two} for i in D.ids['covtest']] for m in TWO}
        for view, some in (('mười cặp seed', two), ('hai cặp rời nhau', [(404, 505), (606, 707)])):
            for x, y in (('weighted', 'uniform'), ('top', 'uniform'), ('top', 'weighted')):
                G = {m: np.array([np.mean([gap(q[p][x], q[p][y]) for p in some], 0) for q in X[m]]) for m in TWO}; G['pooled'] = np.mean(list(G.values()), 0)
                for m, g in G.items():
                    c = [ci(g[:, k]) for k in (0, 2, 8)]; R.csv['selection16'].append(dict(source=a, model=m, view=view, left=x, right=y, **{f'{n}{t}': round(v, 5) for n, z in zip(('acc', 'distinct', 'matched'), c) for t, v in zip(('', '_lo', '_hi'), z)}))
                    if view[0] == 'm': body.append([f'{NAMES[a]}, {MODELS[m]}: {T[x]} − {T[y]}', say(c[0], 2), say(c[1]), say(c[2])])
    if body: R.add('## 9. Chọn 8 trong 16 bản nháp, không hoàn lại (CoverageQA)', '', 'Tốn gấp đôi số bản nháp phải viết.'); R.table(['', 'Acc', '#Ans', 'Cùng số câu đúng'], body)


def pools(R):
    """four, eight or sixteen drafts, then eight draws with replacement"""
    D, body = R.D, []
    for s in SETS:
        S = SEEDS[s]; two = [(a, b) for j, a in enumerate(S) for b in S[j + 1:]]
        for a in ('prefix_t1', 'lead', 'egi_paper'):
            if (a, s, 'llada', D.ids[s][0], S[0]) not in D.marks: continue
            for size in (4, 8, 16):
                for how in ('neutral', 'checked'):
                    V, G = {}, {}
                    for m in TWO:
                        T = R.arm(s, m, 'twig'); v, g = [], []
                        for i in D.ids[s]:
                            P = [(D.groups(s, i, D.texts[s, m, a, i][k]), D.marks[a, s, m, i, k]) for k in S]; P = [(sum((P[S.index(k)][0] for k in p), []), sum((P[S.index(k)][1] for k in p), [])) for p in two] if size == 16 else [(x[:size], y[:size]) for x, y in P]
                            u = Unit.mean([law(weights(y) if how == 'checked' else np.ones(len(x)), x, D.size(s, i)) for x, y in P]); v.append(u.v); g.append(gap(Unit.mean(list(T[i].values())), u))
                        V[m], G[m] = np.mean(v, 0), np.array(g)
                    g = np.mean(list(G.values()), 0); c = {n: ci(g[:, k]) for n, k in (('acc', 0), ('distinct', 2), ('matched', 8))}; read = 32 * size + (size if how == 'checked' else 0)
                    R.csv['cost_curve'].append(dict(dataset=s, source=a, drafts=size, choice=how, rows_nominal=read, estimated=size != 8, **{f'{m}_{n}': round(V[m][k], 5) for m in TWO for n, k in (('acc', 0), ('distinct', 2))}, **{f'twig_minus_{n}{t}': round(v, 5) for n, z in c.items() for t, v in zip(('', '_lo', '_hi'), z)})); body.append([f"{SETS[s]}, {NAMES[a]}, {size} bản, {'theo phép kiểm' if how == 'checked' else 'rút đều'}", read, ' / '.join(f'{V[m][0]:.2f}' for m in TWO), ' / '.join(f'{V[m][2]:.3f}' for m in TWO), say(c['distinct']), say(c['matched'])])
    if body: R.add('## 9b. Kho 4, 8, 16 bản nháp rồi rút tám lần có hoàn lại', '', 'Số hàng là số danh nghĩa: 32 hàng mỗi bản nháp, thêm tối đa một hàng kiểm. Kho 4 và 16 suy ra từ các bộ tám bản đã viết, không đo giờ riêng.'); R.table(['', 'Hàng', 'Acc', '#Ans', 'TWIG hơn, #Ans', 'TWIG hơn, cùng số câu đúng'], body)


def clock(R):
    if not R.D.new: return
    V = collections.defaultdict(list); [V[r['model'], r['arm']].append((r['seconds'], r['passed']['rows'], (r['check'] or {}).get('seconds', 0.), r['passed']['calls'], r['gigabytes'] or 0.)) for r in rows(R.D.new / 'timing.jsonl')]; body = []
    for m in TWO:
        for a in ('twig', 'lead', 'prefix_t1', 'prefix_t1_checked'):
            if V[m, a]: v = np.array(V[m, a]); q = np.quantile(v[:, 0], [.5, .25, .75]); R.csv['cost'].append(dict(model=m, arm=a, runs=len(v), seconds_median=q[0], q25=q[1], q75=q[2], p90=np.quantile(v[:, 0], .9), seconds_mean=v[:, 0].mean(), calls=v[:, 3].mean(), peak_gb=v[:, 4].max(), rows=v[:, 1].mean(), check_seconds=v[:, 2].mean())); body.append([f'{MODELS[m]}, {NAMES[a]}', len(v), f'{q[0]:.2f} [{q[1]:.2f}, {q[2]:.2f}]', f'{np.quantile(v[:, 0], .9):.2f}', f'{v[:, 1].mean():.0f}', f'{v[:, 4].max():.0f}'])
    if body: R.add('## 10. Thời gian cho tám câu trả lời', '', 'Trung vị và khoảng giữa 50%, một tiến trình trên một card.'); R.table(['', 'Lượt', 'Giây', 'p90', 'Hàng qua mô hình', 'GB cao nhất'], body)


def record(R, twig, control, new, egi, more):
    """what was read, what is missing, and the two decisions"""
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); D, need, lost = R.D, {}, []
    for s in SETS:
        for a in ('twig', 'lead', 'det_post', 'egi_paper', 'egi_check', 'tlc_off32', 'no_tree', 'tree_sure', 'only_p', 'prefix_t1', *(('nocheck', 'when1') if s == 'covtest' else ())):
            for m in TWO: n = 2 if a == 'when1' else len(SEEDS[s]); have = sum(len(D.texts.get((s, m, a, i), {})) for i in D.ids[s]); need[f'{s} {m} {a}'] = dict(have=have, need=n * len(D.ids[s])); have == n * len(D.ids[s]) or lost.append(dict(block=f'{s} {m} {a}', missing=n * len(D.ids[s]) - have, reason='chờ gói b200_prefix_t1' if a == 'prefix_t1' else 'thiếu trong bản lưu', disposition='chạy' if a == 'prefix_t1' else 'không tính'))
            if a in ('prefix_t1', 'lead', 'egi_paper'):
                for m in TWO: k = sum(x[:3] == (a, s, m) for x in D.marks); k == len(SEEDS[s]) * len(D.ids[s]) or lost.append(dict(block=f'{s} {m} phép kiểm trên {a}', missing=len(SEEDS[s]) * len(D.ids[s]) - k, reason='chờ gói ' + ('b200_kiem_egi' if a == 'egi_paper' else 'b200_prefix_t1'), disposition='chạy'))
    for x, why in (('mọi so sánh với SCOUT (openfirst, beta0, opendet)', 'tác giả bỏ ngày 31/12'), ('201 cặp câu mới', 'kế hoạch hoãn, chỉ chạy nếu cần khẳng định rộng hơn'), ('SRD trên CoverageQA, 64/95 và 62/95', 'hai lượt chạy khác nhau; bài dùng lượt B200; chưa đối chiếu từng câu với lượt kia')): lost.append(dict(block=x, missing='', reason=why, disposition='không chạy'))
    none = [i for m in TWO for s in SETS for i in D.ids[s] if not D.tree[s, m, 'twig', i]['finished']]; lost.append(dict(block='câu không có lá nào xong (QAMPARI, LLaDA)', missing=len(none), reason='không so được trên lá đã xong', disposition='bỏ khỏi riêng phép so đó, giữ ở mọi phép so khác'))
    files = [Path(twig) / 'cells.jsonl', Path(control) / 'cells.jsonl', NIGHT / 'gop/cells_slim.jsonl.gz', NIGHT / 'goc/failed.json', old.ARCHIVE, HERE.parent / 'unified/gold.json', HERE / 'score.py', HERE / 'arms.py', *([Path(new) / x for x in ('cells.jsonl', 'timing.jsonl', 'trial.jsonl', 'status.json')] if new else []), *([Path(egi) / 'cells.jsonl'] if egi else [])]; audit = {}
    for f in more:
        with tarfile.open(f) as t:
            for x in t:
                if x.name.endswith('/cells.jsonl'): c = collections.Counter(f"{r['data']} {r['model']} {r['arm']} seed {r['seed']}" for r in map(json.loads, t.extractfile(x)) if r['data'] in ('q', 'popqa', 'covtest')); audit[Path(f).name] = dict(sorted(c.items()))
    here = {Path(twig): 'ket_qua_twig', Path(control): 'ket_qua_doi_chung', **({Path(new): 'ket_qua_prefix_t1'} if new else {}), **({Path(egi): 'ket_qua_kiem_egi'} if egi else {})}; root = HERE.resolve().parents[4]
    names = {f'{here[Path(f).parent]}/{Path(f).name}' if Path(f).parent in here else str(Path(f).resolve().relative_to(root)): f for f in files}; assert len(names) == len(files)
    plan = Path('docs/twig_experiments_2026-12-30/protocol.json'); (R.out / 'manifest.json').write_text(json.dumps(dict(protocol=sha(plan), files={n: sha(f) for n, f in names.items()}, blocks=need, later_runs=audit), ensure_ascii=False, indent=1), encoding='utf-8'); R.csv['missing'] = lost
    T = ['# Báo cáo lượt chạy', '', f"Bảng số: KET_QUA.md. Mã băm và số ô: manifest.json. Mục thiếu: missing.csv ({len(lost)} dòng).", '', '## Hai câu hỏi chính', '']
    T += [f"- {SETS[r['dataset']]}, {r['measure']}: {r['estimate']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}], {'ủng hộ TWIG' if r['lo'] > 0 else 'ủng hộ Prefix T=1' if r['hi'] < 0 else 'chưa phân biệt được'}" for r in R.csv['primary']] or ['Chưa có: cần kết quả gói b200_prefix_t1.']
    T += ['', '## Khác kế hoạch', '', '- Không so với SCOUT, theo quyết định của tác giả ngày 31/12. Phép kiểm trên bản nháp EGI chạy ở gói riêng b200_kiem_egi.', '- Mã nằm ở experiments/reach_dev/pool/next/warm thay cho acl2027_revision/controls.', '- Còn chờ: tác giả thứ hai chạy lại score.py trong một phiên mới và so các tệp csv.']; (R.out / 'run_report.md').write_text('\n'.join(T) + '\n', encoding='utf-8')


def main(out, twig, control, new=None, egi=None):
    R = Book(Data(twig, control, new, egi), out); R.out.mkdir(parents=True, exist_ok=True); R.add('# Kế hoạch 30/12: kết quả' + ('' if new else ', phần chỉ dùng số liệu đã có'), ''); [f(R) for f in (primary, means, compare, timing, replay, stops, search, failures, robust, sixteen, pools, clock)]; record(R, twig, control, new, egi, sorted(Path('acl2027_paper/ket_qua_b200').glob('ket_qua_*_3012.tar.gz'))); R.save(); print('\n'.join(R.text))


if __name__ == '__main__': main(*sys.argv[1:6])
