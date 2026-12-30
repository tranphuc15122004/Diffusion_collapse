"""The only program of the package that opens the accepted answers (gold.json). It runs after the last cell is finished, computes every number of PREREG.md and writes KET_QUA.md and summary.json.
usage: python -m experiments.reach_dev.pool.next.final.score ket_qua_cuoi

The method draws eight answers independently from a known law q. Its accuracy, number of different right answers and recall at 8 are exact expectations over these draws. Numbers at equal numbers of right drafts, and the check with
real draws, use 200 draws of eight. All other arms are scored from the drafts they wrote, seeds averaged first."""
import collections, functools, gzip, hashlib, json, math, sys
from math import comb
from pathlib import Path
import numpy as np
from src.metrics.knowledge import match_coverageqa_group
from experiments.reach_dev.pool.confirm import arms as confirm
from experiments.reach_dev.pool.next.branch import key
from experiments.reach_dev.pool.next.final import pack
from experiments.reach_dev.pool.qampari.questions import plain
K, DRAWS, CAP, TWO = 8, 200, 6.9, ('llada', 'dream')
NAMES = dict(tree='p × odds', det_post='Det', egi_paper='EGI', egi_check='EGI + phép kiểm', openfirst='SCOUT', daedal='DAEDAL', tlc_off32='TLC', tct='TCT', eoser='EOSER', taps='TAPS', srd='SRD', lead='trái trước, không kiểm', ord20='Ord20', ar06='AR, nhiệt độ .6', ar10='AR, nhiệt độ 1')
MODELS = dict(llada='LLaDA', dream='Dream', dream_base='Dream Base', llada_base='LLaDA Base', qwen='Qwen (AR)', llama='Llama (AR)', sdar='SDAR', mini='LLaDA2.0-mini')
SETS = [('q', '496 câu QAMPARI chưa ai mở (tập chính)'), ('covtest', '95 câu CoverageQA'), ('qp', '496 câu đó, kèm đoạn văn'), ('simple', '500 câu QAMPARI đơn'), ('shared', '86 câu QAMPARI chung đầu'), ('pairs:late', '201 câu tách muộn, có đoạn văn'), ('pairs:early', '201 câu ghép cặp, tách ở token 1'),
        ('popqa', '200 câu PopQA, một đáp án'), ('sentence', '95 câu CoverageQA, trả lời cả câu')]


class Gold:
    """which accepted answer does a text name? One rule for each set: CoverageQA and PopQA by the released matcher of CoverageQA, a sentence by confirm.named, QAMPARI by the released comparison of names"""
    def __init__(self, answers): self.g, self.names = answers, {}

    def __call__(self, s, i, t):
        g = self.g[s][i]
        if not (t or '').strip(): return None
        if s == 'sentence': return confirm.named(t, g)
        if s in ('covtest', 'popqa'): return match_coverageqa_group(t, g['answers'], g.get('category'))
        if (s, i) not in self.names:
            d = self.names[s, i] = {}
            for k, names in enumerate(g['answers']):
                for n in names: d.setdefault(plain(n), k)
            d.pop('', None)
        return self.names[s, i].get(plain(t))


# ------------------------------------------------------------------------------------------------------------- one question
@functools.lru_cache(None)
def unlike(counts, m): n = sum(counts); return sum(1 - comb(n - c, m) / comb(n, m) for c in counts) if m else 0.  # different answers expected among m of the right drafts


class Cell:
    """one question under one arm: accuracy, different right answers, recall at 8; and for comparisons at equal numbers of right drafts, how often there are m right drafts and how many answers m of them hold"""
    def __init__(self, drafts, size, exact=None):
        """drafts: lists of eight, the number of the accepted answer or None"""
        right = [tuple(sorted(collections.Counter(g for g in d if g is not None).values())) for d in drafts]; self.drafts, self.size = drafts, size
        self.v = np.array(exact) if exact is not None else np.mean([(100 * sum(c) / len(d), len(c), 100 * len(c) / size) for c, d in zip(right, drafts)], 0); self.drawn = np.mean([(100 * sum(c) / len(d), len(c)) for c, d in zip(right, drafts)], 0)
        self.n = np.bincount([sum(c) for c in right], minlength=K + 1)[:K + 1] / len(right); self.a = np.array([np.mean([unlike(c, min(sum(c), m)) for c in right]) for m in range(K + 1)])

    def same(self, other): return float(other.n @ self.a - self.n @ other.a)
    def at(self, k): return float(np.mean([sum(1 - comb(len(d) - c, k) / comb(len(d), k) for c in collections.Counter(g for g in d if g is not None).values()) for d in self.drafts]))


def merged(cells): c = Cell([d for x in cells for d in x.drafts], cells[0].size, np.mean([x.v for x in cells], 0)); return c


def answers(row, name=None, limit=112):
    """[(log weight before the check, log odds of Yes, text)]: spellings of one answer are added up, the mark is that of the likeliest spelling"""
    out = {}
    for j, x, *used in (row['trees'][name] if name else [[j, math.log(c)] for j, c in row['counts']]):
        if used and used[0] > limit: continue
        v = out.setdefault(key(row['say'][j]), [0., -math.inf, 0., '']); v[0] += math.exp(x)
        if x > v[1]: v[1:] = x, row['marks'][j], row['say'][j]
    return [(math.log(p), s, t) for p, _, s, t in out.values()]


LAWS = dict(tree=lambda p, s: p + s, p=lambda p, s: p, odds=lambda p, s: s, scout=lambda p, s: p / 4 + 2.5 * np.clip(s, -CAP, CAP))


def soft(x): x = np.exp(x - np.max(x)); return x / x.sum()


def drawn(q, groups, size, name, k=K):
    """a Cell for eight independent draws from q"""
    mass = collections.defaultdict(float); [mass.__setitem__(g, mass[g] + w) for g, w in zip(groups, q) if g is not None]; m = np.minimum(np.array(list(mass.values()) or [0.]), 1.); found = float((1 - (1 - m) ** K).sum())
    rng = np.random.default_rng(int(hashlib.sha256(name.encode()).hexdigest()[:12], 16)); c = Cell([[groups[j] for j in row] for row in rng.choice(len(q), (DRAWS, K), p=q)], size, (100 * m.sum(), found, 100 * found / size)); c.m = m; return c


# ------------------------------------------------------------------------------------------------------------- everything
class Data:
    def __init__(self, folder, home='.'):
        home = Path(home); self.gold = Gold(json.loads((home / 'gold.json').read_text(encoding='utf-8'))); g = self.gold.g; self.drafts, self.rows, self.steps, self.direct = collections.defaultdict(dict), collections.defaultdict(dict), {}, {}
        self.ids = {s: sorted(v) for s, v in g.items()}; self.ids.update({f'pairs:{n}': sorted(i for i, x in g['pairs'].items() if x['late'] == late) for n, late in (('late', True), ('early', False))}); self.memo = {}
        with gzip.open(home / 'stored.jsonl.gz', 'rt', encoding='utf-8') as f:
            for r in map(json.loads, f):
                if r['arm'] == 'direct': self.direct[r['set'], r['model'], r['id']] = r['w'], r['hits']; continue
                self.drafts[r['set'], r['model'], r['arm'], r['id']][r['seed']] = r['hits']
                if 'steps' in r: self.steps[r['model'], r['id'], r['seed']] = r['steps']
        for r in pack.rows(Path(folder) / 'cells.jsonl'):
            s, m, a, i = r['data'], r['model'], r['arm'], r['id']
            if 'texts' in r and s != 'inftest': self.drafts[s, m, a, i][r['seed']] = [self.gold(s, i, t) for t in r['texts']]
            if 'say' in r: self.rows[s, m, a, i][r['seed']] = r
            o = r.get('options')
            if a == 'openfirst' and r.get('kind') == 'closed' and o and o.get('w') and (s, m, i) not in self.direct: self.direct[s, m, i] = o['w'], [self.gold(s, i, t) for t in o['said']]

    def size(self, s, i): return len(self.gold.g[s][i]['answers'])

    def scout(self, s, m, i, seed=None):
        """what the method does where the tree holds no finished answer. For a model without SCOUT drafts: its plain samples"""
        for a in ('openfirst', 'ar06', 'det_post'):
            d = self.drafts.get((s, m, a, i))
            if d: return Cell([d[seed]] if seed in d else list(d.values()), self.size(s, i))

    def cell(self, s, m, a, i):
        """arm names: an arm that wrote drafts; tree, or tree with a law (tree/p), a number of rows (tree@32), another tree (controls:sure); sample, lists; direct"""
        if (s, m, a, i) not in self.memo: self.memo[s, m, a, i] = self.make(s.partition(':')[0], m, a, i)
        return self.memo[s, m, a, i]

    def make(self, s, m, a, i):
        d = self.drafts.get((s, m, a, i))
        if d: return Cell(list(d.values()), self.size(s, i))
        if a == 'direct':
            o = self.direct.get((s, m, i)); return drawn(np.array(o[0]) / sum(o[0]), o[1], self.size(s, i), f'{m}{i}direct') if o else self.scout(s, m, i)
        arm, _, name = a.partition(':'); arm, _, limit = arm.partition('@'); arm, _, law = arm.partition('/'); R = self.rows.get((s, m, arm, i))
        if not R: return None
        out = []
        for seed, r in R.items():
            v = answers(r, name or ('left' if arm == 'tree' else None), int(limit or 112))
            if v: out.append(drawn(soft(LAWS[law or 'tree'](np.array([x[0] for x in v]), np.array([x[1] for x in v]))), [self.gold(s, i, x[2]) for x in v], self.size(s, i), f'{m}{i}{seed}'))
            else: out.append(self.scout(s, m, i, seed))
        return None if None in out else out[0] if len(out) == 1 else merged(out)

    def all(self, s, m, a, ids=None): return {i: c for i in (ids or self.ids[s]) for c in [self.cell(s, m, a, i)] if c is not None}


@functools.lru_cache(None)
def picks(n): return np.random.default_rng(0).integers(n, size=(10000, n))
def ci(v): v = np.asarray(v, float); lo, hi = np.quantile(v[picks(len(v))].mean(1), [.025, .975]); return [float(v.mean()), float(lo), float(hi)]
say = lambda c, d=2: f'{c[0]:+.{d}f} [{c[1]:+.{d}f}, {c[2]:+.{d}f}]'


class Report:
    def __init__(self, data): self.d, self.text, self.out = data, [], dict(sets={}, compare={}, rules={})
    def add(self, *lines): self.text += lines
    def table(self, head, rows): self.add('', '| ' + ' | '.join(head) + ' |', '|---' + '|---:' * (len(head) - 1) + '|', *('| ' + ' | '.join(map(str, r)) + ' |' for r in rows), '')

    def means(self, title, s, arms, models=TWO, ids=None, names={}):
        """one line for each arm, if it is there for every model; a line that lacks questions says so"""
        rows, want = [], len(ids or self.d.ids[s])
        for a in arms:
            C = [self.d.all(s, m, a, ids) for m in models]
            if not all(C): continue
            v = [np.mean([c.v for c in x.values()], 0) for x in C]; self.out['sets'].setdefault(title, {})[a] = {m: dict(acc=float(x[0]), answers=float(x[1]), recall=float(x[2]), questions=len(c)) for m, x, c in zip(models, v, C)}
            short = min(map(len, C)); rows.append([names.get(a) or NAMES.get(a, a), *(f'{x[0]:.2f} / {x[1]:.{3 if x[1] < 1 else 2}f} / {x[2]:.2f}' for x in v)] + ([] if short == want else [])); rows[-1][0] += '' if short == want else f' ({short}/{want} câu)'
        if rows: self.table(['Acc / số đáp án đúng khác nhau / R@8', *(MODELS[m] for m in models)], rows)
        return len(rows)

    def gap(self, s, a, b, models=TWO, ids=None):
        """a minus b, question by question; the models are averaged for each question. None where an arm is missing"""
        A, B = [self.d.all(s, m, a, ids) for m in models], [self.d.all(s, m, b, ids) for m in models]; both = [i for i in (ids or self.d.ids[s]) if all(i in x for x in A + B)]
        if len(both) < 2: return None
        v = np.array([[[*(x[i].v - y[i].v), x[i].same(y[i])] for i in both] for x, y in zip(A, B)]); g = dict(zip(('acc', 'answers', 'recall', 'same'), map(ci, v.mean(0).T))); g['by_model'] = {m: dict(zip(('acc', 'answers', 'recall', 'same'), map(float, x.mean(0)))) for m, x in zip(models, v)}; g['questions'] = len(both); return g

    def gaps(self, s, a, others, models=TWO, ids=None, names={}, tag=''):
        rows = []
        for b in others:
            g = self.gap(s, a, b, models, ids)
            if g: self.out['compare'][f'{s}{tag} | {"+".join(models)} | {a} - {b}'] = g; rows.append([names.get(b) or NAMES.get(b, b), say(g['acc']), say(g['answers'], 3), say(g['recall']), say(g['same'], 3), ' / '.join(f"{x['answers']:+.3f}" for x in g['by_model'].values())])
        if rows: self.table([f'{names.get(a) or NAMES.get(a, a)} trừ', 'Acc', 'Số đáp án', 'R@8', 'Số đáp án khi cùng số bản nháp đúng', 'Số đáp án, từng mô hình'], rows)

    def rule(self, name, ok, note=''): self.out['rules'][name] = None if ok is None else bool(ok); self.add(f"- **{'CHƯA ĐỦ SỐ' if ok is None else 'ĐẠT' if ok else 'KHÔNG ĐẠT'}** {name}{': ' + note if note else ''}")


def rules(R, s, first):
    G = {b: R.gap(s, 'tree', b) for b in ('det_post', 'egi_paper', 'egi_check', 'openfirst')}; more = lambda g: g['answers'][1] > 0 and min(x['answers'] for x in g['by_model'].values()) > 0; there = all(G.values())
    R.rule(f'{first}1. {s}: nhiều đáp án đúng khác nhau hơn Det, EGI, EGI + phép kiểm, SCOUT', all(map(more, G.values())) if there else None, '; '.join(f"{NAMES[b]} {say(g['answers'], 3)}" for b, g in G.items() if g))
    d = G['det_post']; R.rule(f'{first}2. {s}: Acc trung bình không thấp hơn Det ở từng mô hình', min(x['acc'] for x in d['by_model'].values()) >= 0 if d else None, ' | '.join(f"{MODELS[m]} {x['acc']:+.2f}" for m, x in d['by_model'].items()) if d else '')
    R.rule(f'{first}3. {s}: nhiều đáp án hơn Det khi cùng số bản nháp đúng', d['same'][1] > 0 if d else None, (f"Det {say(d['same'], 3)}" if d else '') + (f"; so với EGI (chỉ báo cáo) {say(G['egi_paper']['same'], 3)}" if G['egi_paper'] else ''))


def times(R):
    """criterion 6. The measure is the number of different right answers; the bootstrap is over the 201 pairs"""
    D, g = R.d, R.d.gold.g['pairs']; at = {side: {g[i]['pair']: i for i in D.ids[f'pairs:{side}']} for side in ('late', 'early')}; pairs = sorted(at['late']); W = {}
    for side in at:
        for c in ('t1', 'b'):
            for w in ('early', 'hidden', 'late'): W[side, c, w] = [np.array([x.v if x else [np.nan] * 3 for p in pairs for x in [D.cell('pairs:' + side, m, f'{c}_{w}', at[side][p])]], float) for m in TWO]
    whole = ~np.isnan(np.stack([x[:, 1] for v in W.values() for x in v])).any(0); n = int(whole.sum()); mean = lambda *k: np.mean(W[k], 0)[whole]
    if n < 2: return R.rule('6. Viết muộn làm mất đáp án ở đúng ô rẽ nhánh', None)
    R.table([f'Số đáp án đúng khác nhau, {n} cặp câu (LLaDA / Dream)', 'viết sớm', 'chọn sớm, hiện muộn', 'chọn và viết muộn', 'sớm trừ muộn, hai mô hình', 'Acc, sớm trừ muộn'],
            [[f"{dict(late='đáp án tách ở b', early='đáp án tách ở token 1')[side]}; hoãn {dict(t1='token 1', b='token b')[c]}", *(' / '.join(f'{x[whole, 1].mean():.3f}' for x in W[side, c, w]) for w in ('early', 'hidden', 'late')), say(ci((mean(side, c, 'early') - mean(side, c, 'late'))[:, 1]), 3), say(ci((mean(side, c, 'early') - mean(side, c, 'late'))[:, 0]))] for side in at for c in ('t1', 'b')])
    lost = lambda side, c, w='late': (mean(side, c, 'early') - mean(side, c, w))[:, 1]; one, two = ci(lost('late', 'b')), ci(lost('late', 'b') - lost('early', 'b') + lost('early', 't1') - lost('late', 't1')); hidden = {side + ' ' + c: ci(lost(side, c, 'hidden')) for side in at for c in ('t1', 'b')}
    R.out['times'] = dict(pairs=n, means={' '.join(k): [x[whole].mean(0).tolist() for x in v] for k, v in W.items()}, late_b=one, interaction=two, hidden=hidden); R.add('Chọn sớm nhưng hiện muộn, mất bao nhiêu đáp án: ' + '; '.join(f'{k} {say(v, 3)}' for k, v in hidden.items()) + '.')
    if D.steps:
        for side, k in (('late', 1), ('early', 0)): R.add(f"Det tự viết ô rẽ nhánh ở bước trung bình ({dict(late='câu tách ở b', early='câu tách ở token 1')[side]}): " + ', '.join(f"{MODELS[m]} {np.mean([np.mean(v[k]) for (x, i, _), v in D.steps.items() if x == m and i in set(D.ids['pairs:' + side])]):.1f}" for m in TWO) + ' trên 32.')
    R.rule('6a. Hoãn ô b làm mất đáp án ở câu tách tại b', one[1] > 0, say(one, 3)); R.rule('6b. Mất nhiều nhất khi hoãn đúng ô rẽ nhánh của câu (tổng hai chênh lệch)', two[1] > 0, say(two, 3))


def main(folder, home='.'):
    D = Data(folder, home); R = Report(D); folder = Path(folder); status = json.loads((folder / 'status.json').read_text()) if (folder / 'status.json').exists() else {}; arms = 'tree openfirst egi_check egi_paper det_post daedal tlc_off32 tct eoser taps srd lead'.split(); base = arms[1:5]
    R.add('# Kết quả lần chạy cuối của p × odds', '', f"Quy tắc ghi trước trong PREREG.md. Đã có {status.get('have', '?')}/{status.get('need', '?')} ô. Khoảng trong ngoặc vuông: bootstrap 95% theo câu hỏi, trung bình LLaDA và Dream. p × odds: kỳ vọng đúng của tám lần rút độc lập.", '')
    if status.get('missing'): R.add(f"Thiếu: {status['missing']}", '')
    R.add('## 1. Tiêu chí đã khóa', ''); rules(R, 'q', ''); rules(R, 'covtest', '4.'); g = R.gap('q', 'tree', 'controls:sure'); R.rule('5. q: cây trái trước hơn cây theo thứ tự thường dùng của dLLM', g['answers'][1] > 0 if g else None, say(g['answers'], 3) if g else ''); R.add('', '## 2. Thời điểm viết ô rẽ nhánh'); times(R)
    R.add('', '## 3. Từng tập câu hỏi')
    for s, title in SETS:
        R.add('', f'### {title}'); R.means(s, s, arms); R.gaps(s, 'tree', base)
    R.add('', '## 4. Bỏ từng phần, và cách khác để có đáp án'); names = {'tree/p': 'chỉ p', 'tree/odds': 'chỉ odds', 'tree/scout': 'hằng số của SCOUT', **{f'tree@{n}': f'{n} hàng' for n in (16, 32, 64)}, 'controls:sure': 'cây, thứ tự thường của dLLM', 'controls:step': 'cây, mỗi lượt đọc viết một token', 'controls:n90': 'cây, nucleus .90', 'controls:n99': 'cây, nucleus .99', 'sample': 'lấy mẫu thay cho cây', 'lists': 'xin danh sách 5 đáp án', 'direct': 'rút thẳng từ đáp án thử của SCOUT'}
    for s in ('q', 'covtest'): R.add('', f'### {dict(SETS)[s]}'); R.means(s + ', variants', s, ['tree', *names], names=names); R.gaps(s, 'tree', names, names=names)
    R.add('', '## 5. Mô hình khác')
    for s in ('covtest', 'q'):
        for m in list(MODELS)[2:]:
            if D.all(s, m, 'tree'): R.add('', f'### {MODELS[m]}, {dict(SETS)[s]}'); R.means(f'{s}, {m}', s, ['tree', 'openfirst', 'egi_paper', 'det_post', 'ord20', 'ar06', 'ar10'], (m,)); R.gaps(s, 'tree', ['openfirst', 'egi_paper', 'det_post', 'ar06', 'ar10'], (m,))
    R.add('', '## 6. Chia nhỏ CoverageQA'); g = D.gold.g['covtest']
    for t, f in (('giống câu dev', lambda x: x['near']), ('không giống câu dev', lambda x: not x['near']), ('không phải câu về quốc gia', lambda x: x['category'] != 'country')): ids = [i for i in D.ids['covtest'] if f(g[i])]; R.add('', f'### {len(ids)} câu {t}'); R.means('covtest, ' + t, 'covtest', ['tree', *base], ids=ids); R.gaps('covtest', 'tree', base, ids=ids, tag=', ' + t)
    R.add('', '## 7. Số bản nháp K'); ks = (1, 2, 4, 8, 16, 32); rows = []; R.out['drafts'] = {}
    for s in ('q', 'covtest'):
        for a in ['tree', *base]:
            C = [D.all(s, m, a) for m in TWO]
            if not all(C): continue
            line = [[np.mean([(1 - (1 - c.m) ** k).sum() if a == 'tree' and hasattr(c, 'm') else c.at(min(k, K)) for c in x.values()]) if k <= K or a == 'tree' else None for x in C] for k in ks]; R.out['drafts'][f'{s} {a}'] = [[None if v is None else float(v) for v in x] for x in line]; rows.append([f'{s}, {NAMES[a]}', *(' / '.join(f'{v:.3f}' for v in x) if x[0] is not None else 'chỉ có 8 bản nháp' for x in line)])
    if rows: R.table(['Số đáp án đúng khác nhau (LLaDA / Dream)', *(f'K = {k}' for k in ks)], rows)
    R.add('', '## 8. Cây và phép rút'); rows = []; R.out['tree'] = {}
    for (s, m) in dict.fromkeys((k[0], k[1]) for k in D.rows if k[2] == 'tree'):
        T = [r for (x, y, a, _), v in D.rows.items() if (x, y, a) == (s, m, 'tree') for r in v.values()]; full = [r for r in T if answers(r, 'left')]; C = D.all(s, m, 'tree') if s != 'inftest' else {}; right = [len({D.gold(s, r['id'], t) for _, _, t in answers(r, 'left')} - {None}) for r in full] if s != 'inftest' else []
        o = R.out['tree'][f'{s} {m}'] = dict(trees=len(T), no_answer=len(T) - len(full), rows=float(np.mean([r['rows'] for r in T])), most_rows=max(r['rows'] for r in T), answers=float(np.mean([len(answers(r, 'left')) for r in T])), right=sum(right) / len(T), exact=np.mean([c.v[:2] for c in C.values()], 0).tolist() if C else None, drawn=np.mean([c.drawn for c in C.values()], 0).tolist() if C else None)
        rows.append([f'{s}, {MODELS[m]}', o['no_answer'], f"{o['rows']:.0f} ({o['most_rows']})", f"{o['answers']:.1f}", f"{o['right']:.2f}", 'SCOUT trả lời' if not C else f"{o['exact'][0]:.2f} / {o['exact'][1]:.3f}", 'SCOUT trả lời' if not C else f"{o['drawn'][0]:.2f} / {o['drawn'][1]:.3f}"])
    if rows: R.table(['Tập, mô hình', 'Câu cây không có đáp án', 'Hàng, trung bình (lớn nhất)', 'Đáp án trong cây', 'Đáp án đúng trong cây', 'Kỳ vọng: Acc / số đáp án', 'Rút thật 200 lần'], rows)
    clock = collections.defaultdict(list); [clock[r['model'], r['arm']].append(r['seconds']) for r in pack.rows(folder / 'timing.jsonl')]
    if clock:
        R.out['seconds'] = {' '.join(k): float(np.median(v)) for k, v in clock.items()}; there = [a for a in ('tree', 'listonly', 'openfirst', 'egi_check', 'egi_paper', 'det_post') if all((m, a) in clock for m in TWO)]
        R.add('', '## 9. Thời gian, một tiến trình một card, trung vị trên 24 câu dev'); R.table(['Giây cho tám bản nháp', *(MODELS[m] for m in TWO)], [[NAMES.get(a, 'SCOUT, rút thẳng'), *(f'{np.median(clock[m, a]):.2f}' for m in TWO)] for a in there])
    (folder / 'KET_QUA.md').write_text('\n'.join(R.text) + '\n', encoding='utf-8'); (folder / 'summary.json').write_text(json.dumps(R.out, ensure_ascii=False, indent=1), encoding='utf-8'); print('\n'.join(l for l in R.text if l.startswith('- **')), flush=True); return R


if __name__ == '__main__': main(*sys.argv[1:3])
