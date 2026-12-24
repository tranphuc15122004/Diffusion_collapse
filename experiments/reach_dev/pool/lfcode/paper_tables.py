"""The paper's tables, computed from the cells: Markdown with Vietnamese notes and LaTeX (booktabs) with English captions, both printed from the same numbers. Only the two test sets the paper reports: CoverageQA test (95 questions) and Infinity-Chat test (50 prompts). A table whose runs are not finished is left out and named at the end.
usage: python -m experiments.reach_dev.pool.lfcode.paper_tables folder out.md out.tex        folder: night/"""
import collections, json, sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.lfcode import final_report as fr, mech_report, parts_report as pr, share_first as sf
from experiments.reach_dev.pool.lfcode.night_tables import CLOSED, equal, interval, partner
from experiments.reach_dev.pool.m3lf.open_text import score

MODELS = (('llada', 'LLaDA'), ('dream', 'Dream'))
MAIN = 'openfirst'  # run_first.OPENERS
fr.SOURCES.insert(0, ('first_cells.jsonl.gz', {}))  # the runs of run_first.py come first; final_report.py itself is locked
# arm: Vietnamese name, English name. The macros are defined at the top of the LaTeX file, so the method can be renamed in one place
NAME = {MAIN: ('**Bản mới**', r'\ours'), 'beta0': ('bỏ tự chấm, giữ mọi thứ khác', '-- self-check, everything else kept'), 'nocheck': ('không có bảng, token đầu ở nhiệt độ 1', '-- table (first token at temperature 1)'), 'lead': ('token đầu theo luật gốc (chỉ đổi thứ tự)', '-- law of the first token (order only)'),
        'opendet': ('cùng token đầu, phần còn lại theo thứ tự của Det', '-- answer order (same first token, then Det)'), 'lfstart2': ('LFstart2 (chỉ đổi thứ tự)', r'\orderonly{} (order only)'),
        'm3': ('M3', r'\mthree'), 'egi_paper': ('EGI', 'EGI'), 'tlc_off32': ('TLC', 'TLC'), 'det_post': ('Det', 'Confidence order (Det)'), 'daedal': ('DAEDAL (chạy lại)', 'DAEDAL (our run of the released code)'), 'official_daedal': ('DAEDAL', 'DAEDAL'), 'official_tct': ('TCT', 'TCT'),
        'official_taps': ('TAPS', 'TAPS'), 'official_eoser': ('EOSER', 'EOSER'), 'official_srd': ('SRD (tất định)', 'SRD (deterministic)')}
PARTNER = {'tlc_off32': 'official_tlc', 'det_post': 'b0_det'}  # partner's averages used where we have no cells of our own
AGAINST = ('egi_paper', 'm3', 'tlc_off32', 'daedal', 'det_post', 'lfstart2')  # methods with cells of our own, so that differences can be taken question by question
timed = lambda R: {m: fr.full(R, m, 'newq2', 120, fr.closed, (1,)) for m, _ in MODELS}  # development questions, only for the seconds of methods whose test runs used other hardware
n = lambda v, k=2, mark='': None if v is None or not np.isfinite(v) else dict(v=float(v), k=k, mark=mark)
d = lambda x, k=2: None if x is None else dict(d=tuple(map(float, x)), k=k)


def show(c, tex):
    if c is None: return '--' if tex else '–'
    if isinstance(c, str): return c
    if isinstance(c, tuple): return c[tex]
    f = lambda x, sign=False: (lambda s: s.replace('-', '$-$') if tex else s.replace('.', ',').replace('-', '−'))(f"{round(x, c['k']) + 0.:{'+' if sign else ''}.{c['k']}f}")
    bold = lambda s: rf'\textbf{{{s}}}' if tex else f'**{s}**'
    if 'd' in c:
        v, lo, hi = c['d']; s = f(v, True); return (bold(s) if lo > 0 or hi < 0 else s) + (f' [{f(lo)}, {f(hi)}]' if tex else f' [{f(lo)}; {f(hi)}]')
    s = f(c['v']); s = bold(s) if c.get('best') else s; return s + ((r'$^\dagger$' if tex else '†') if c['mark'] else '')


def best(rows, columns, low=()):
    """marks the best value of each column"""
    for j in columns:
        cells = [r[1][j] for r in rows if len(r) > 1 and isinstance(r[1][j], dict)]
        if cells: pick = min if j in low else max; top = pick(round(c['v'], c['k']) for c in cells); [c.update(best=True) for c in cells if round(c['v'], c['k']) == top]
    return rows


class Out:
    def __init__(self): self.md, self.tex, self.missing = [], [], []

    def table(self, label, title, caption, head, rows, note='', wide=False, over=None):
        """title: Vietnamese; caption: English; head: column names, a pair (vi, en) or one string; rows: ((vi, en), cells) or ((vi, en),) for a heading row; over: [(name, number of columns)] above the head"""
        pick = lambda x, i: x if isinstance(x, str) else x[i]; flat = [h for name, k in over for h in [pick(name, 0)] * k] if over else None
        self.md += [f'\n### Bảng {len(self.tex) + 1}. {title}\n', '| ' + ' | '.join([pick(head[0], 0)] + [(flat[i] + ' ' if flat else '') + pick(h, 0) for i, h in enumerate(head[1:])]) + ' |', '|---' * len(head) + '|']
        self.md += ['| ' + ' | '.join([pick(r[0], 0)] + [show(c, 0) for c in r[1]]) + ' |' if len(r) > 1 else f'| *{pick(r[0], 0)}* |' + ' |' * (len(head) - 1) for r in rows] + ([f'\n{note}'] if note else [])
        star = '*' if wide else ''; t = [rf'\begin{{table{star}}}[t]', r'\centering\footnotesize\setlength{\tabcolsep}{4pt}', r'\begin{adjustbox}{max width=\linewidth}', rf"\begin{{tabular}}{{l{'r' * (len(head) - 1)}}}", r'\toprule']
        if over:
            at, rules = 2, []
            for _, k in over: rules.append(rf'\cmidrule(lr){{{at}-{at + k - 1}}}'); at += k
            t += [' & ' + ' & '.join(rf'\multicolumn{{{k}}}{{c}}{{{pick(name, 1)}}}' for name, k in over) + r' \\', ''.join(rules)]
        t += [' & '.join(pick(h, 1) for h in head) + r' \\', r'\midrule']
        for i, r in enumerate(rows):
            if len(r) == 1: t += ([r'\midrule'] if i else []) + [rf'\multicolumn{{{len(head)}}}{{l}}{{\textit{{{pick(r[0], 1)}}}}} \\']
            else: t.append(' & '.join([pick(r[0], 1)] + [show(c, 1) for c in r[1]]) + r' \\')
        self.tex.append('\n'.join(t + [r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', rf'\caption{{{caption}}}', rf'\label{{tab:{label}}}', rf'\end{{table{star}}}']))


def load(folder):
    R = fr.everything(folder); N, S = Path(folder), {}
    for f in ('first_sims.json', 'final_sims.json', 'night_sims.json'):
        if (N / f).exists(): S = {**json.loads((N / f).read_text()), **S}
    key = lambda r: f"{r.get('folder')}|{r['data']}|{r['arm']}|{r['seed']}|{r['id']}"; O = {}
    for m, _ in MODELS: O[m] = fr.full([r for r in R if key(r) in S], m, 'inftest', 50, lambda r: dict(score(r['texts'], S[key(r)]), row=r, sim=S[key(r)]))
    return R, {m: fr.full(R, m, 'covtest', 95, fr.closed) for m, _ in MODELS}, O


def diff(D, a, b, names, pair=None):
    """a - b question by question, seeds averaged first. The comparison at equal hits pairs the same seed of the same question, then averages the seeds; the older reports paired every seed with every seed"""
    out = fr.diff(D, a, b, names)
    if pair:
        for q in out:
            A, B = ({x['row']['seed']: x['row'] for x in D[z][q]} for z in (a, b)); common = sorted(set(A) & set(B))
            if not common: raise ValueError(f'no common seed: {a}, {b}, {q}')
            out[q]['equal-hit'] = float(np.mean([pair(A[s], B[s]) for s in common]))
    return out


def seconds(D, a, also=()):
    """median on the A30 cards only; other hardware is not comparable. A method that ran elsewhere on these questions is timed on `also`: other questions, same canvas and steps"""
    v = [x['row']['seconds'] for u in D.get(a, {}).values() for x in u if 'A30' in str(x['row'].get('backend')) and x['row'].get('seconds')]; return float(np.median(v)) if v else seconds(also, a) if also else None


def main_table(out, C, O, R):
    P, Dev = partner(), timed(R); rows = []; blocks = [(('Phương pháp so sánh', 'Baselines'), ('det_post', 'official_eoser', 'official_srd', 'official_taps', 'official_tct', 'official_daedal', 'tlc_off32', 'egi_paper')), (('Cùng luật token, chỉ đổi thứ tự', 'Same token law, other order'), ('m3', 'lfstart2')), (('Bản mới', 'This paper'), (MAIN,))]
    for title, arms in blocks:
        part = []
        for a in arms:
            cells = []
            for m, _ in MODELS:
                p = P[m].get(PARTNER.get(a, a)); c, o = a in C[m], a in O[m]; f = lambda own, D, k, theirs, q, s=1: n(fr.mean(D[m], a, k), q) if own else n(s * p[theirs], q, '†') if p and p.get(theirs) is not None else None
                cells += [f(c, C, 'acc', 'cov_acc', 2, 100), f(c, C, 'recall', 'cov_recall', 2, 100), f(c, C, 'groups', 'cov_groups', 2), f(o, O, 'svp', 'inf_svp', 3), f(o, O, 'rep4', 'inf_rep4', 3), n(seconds(C[m], a, Dev[m]) or np.nan, 1)]
            if any(cells): part.append((NAME[a], cells))
        if part: rows += [(title,), *part]
    out.table('main', 'Kết quả chính trên tập test', r'Main results. Closed questions: CoverageQA test (95 questions); open requests: Infinity-Chat test (50 prompts). Every method draws eight independent drafts and sends at most 256 (closed) or 512 (open) sequences through the model per question; the self-check of \ours{} is inside this budget; two seeds (four for TLC, EGI and \orderonly{} on LLaDA). Acc: share of correct drafts (\%); R@8: macro recall of the gold answers (\%); \#Ans: different correct answers in eight drafts; SVP: probability that two drafts are both valid times their semantic distance; Rep: repeated 4-grams; s: median seconds per closed question on one A30 (EGI, TLC and \orderonly{} on LLaDA: timed on development questions with the same canvas and steps). $^\dagger$: average of a run of the official code on the same questions, without per-question intervals.',
              [('Phương pháp', 'Method')] + ['Acc', 'R@8', ('số đáp án', r'\#Ans'), 'SVP', ('lặp', 'Rep'), ('giây', 's')] * 2, best(rows, (0, 1, 2, 3, 6, 7, 8, 9)), '† Số trung bình của partner, cùng bộ câu, không có khoảng tin cậy theo cặp. Giây: trung vị mỗi câu hỏi đóng trên một card A30. Đậm: cao nhất cột, chưa nói gì về ý nghĩa thống kê (xem Bảng 2). "–": không có hoặc không áp dụng.', True, [(b, 6) for _, b in MODELS])


def beats(out, C, O):
    """the best baseline of every column, each model on its own"""
    P = partner(); rows = []; own = {'tlc_off32': 'official_tlc', 'det_post': 'b0_det', 'daedal': 'official_daedal', 'egi_paper': 'egi_paper'}
    for k, theirs, q, s, D, vi, en in (('acc', 'cov_acc', 2, 100, C, 'Acc', 'Acc'), ('recall', 'cov_recall', 2, 100, C, 'Recall@8', 'R@8'), ('groups', 'cov_groups', 2, 1, C, 'số đáp án đúng khác nhau', r'\#Ans'), ('svp', 'inf_svp', 3, 1, O, 'SVP', 'SVP')):
        cells = []
        for m, _ in MODELS:
            B = {a: s * v[theirs] for a, v in P[m].items() if a in (*NAME, 'official_tlc', 'b0_det') and v.get(theirs) is not None}
            for a in ('egi_paper', 'tlc_off32', 'det_post', 'daedal', 'm3'):
                if a in D[m]: B[a] = max(fr.mean(D[m], a, k), B.pop(own.get(a), -np.inf) if own.get(a) != a else B.get(a, -np.inf))  # the better of the two runs of a baseline
            top = max(B, key=B.get); cells += [n(fr.mean(D[m], MAIN, k), q), n(B[top], q), NAME.get(top, NAME.get({v: k for k, v in own.items()}.get(top), (top, top)))]
        rows.append(((vi, en), cells))
    out.table('best', 'So với baseline mạnh nhất ở từng thước đo', r'\ours{} against the strongest baseline of each measure (M3 included), each model on its own.', [('Thước đo', 'Measure')] + [('bản mới', r'\ours'), ('baseline cao nhất', 'best baseline'), ('là', 'which')] * 2, rows, 'Nếu một baseline có cả số của partner lẫn số chạy lại, lấy số cao hơn.', True, [(b, 3) for _, b in MODELS])


def paired(out, C, O):
    rows = []
    for a in AGAINST:
        for m, b in MODELS:
            if a in C[m] and MAIN in C[m]:
                q = diff(C[m], MAIN, a, CLOSED, equal); s = fr.ci(fr.diff(O[m], MAIN, a, ('svp',)), 'svp') if a in O[m] and MAIN in O[m] else None
                rows.append((tuple(f'{x}, {b}' for x in NAME[a]), [d(fr.ci(q, 'acc')), d(fr.ci(q, 'recall')), d(fr.ci(q, 'equal-hit')), d(s, 3)]))
    out.table('paired', 'Bản mới trừ từng phương pháp, cùng câu, tập test', r'\ours{} minus each method on the same test questions, with 95\% bootstrap intervals over questions (20{,}000 samples). \#Ans at equal hits compares the number of different correct answers after subsampling both methods to the same number of correct drafts, on the same question and seed. Bold: the interval excludes zero.',
              [('Bản mới trừ', r'\ours{} minus'), 'Acc', 'R@8', ('số đáp án ở cùng số lượt đúng', r'\#Ans at equal hits'), 'SVP'], rows, 'Đậm: khoảng tin cậy 95% không chứa 0.', True)


def pooled(out, C, O):
    rows = []
    for a in AGAINST:
        if all(a in C[m] and MAIN in C[m] for m, _ in MODELS):
            q = fr.pool([diff(C[m], MAIN, a, CLOSED, equal) for m, _ in MODELS]); o = fr.ci(fr.pool([fr.diff(O[m], MAIN, a, ('svp',)) for m, _ in MODELS]), 'svp') if all(a in O[m] and MAIN in O[m] for m, _ in MODELS) else None
            rows.append((NAME[a], [*(d(fr.ci(q, k)) for k in ('acc', 'recall', 'equal-hit')), d(o, 3)]))
    out.table('pooled', 'Bản mới trừ từng phương pháp, gộp hai mô hình, tập test', r'\ours{} minus each method on the test questions, averaged over the two models question by question, with 95\% bootstrap intervals over questions.', [('Bản mới trừ', r'\ours{} minus'), 'Acc', 'R@8', ('số đáp án ở cùng số lượt đúng', r'\#Ans at equal hits'), 'SVP'], rows, wide=True)


def plain(c):
    """an interval that is not a difference: no sign, never bold"""
    v, lo, hi = c['d']; k = c['k']; vi = lambda x: pr.vn(x, k); en = lambda x: f'{x:.{k}f}'.replace('-', '$-$'); return f'{vi(v)} [{vi(lo)}; {vi(hi)}]', f'{en(v)} [{en(lo)}, {en(hi)}]'


def cuts(out, R):
    """one part of the method removed at a time, on the seeds all variants share"""
    rows = []
    for m, b in MODELS:
        D = fr.full(R, m, 'covtest', 95, fr.closed, (404, 505)); rows.append(((b, b),))
        for a in (MAIN, 'beta0', 'nocheck', 'lead', 'lfstart2', 'opendet', 'det_post'):
            if a not in D: continue
            q = None if a == MAIN else fr.diff(D, a, MAIN, CLOSED); name = {MAIN: ('Bản mới, đầy đủ', r'\ours{} (full)'), 'lfstart2': ('bỏ cả việc viết phần đầu trước (LFstart2)', r'-- answer written first (\orderonly)'), 'det_post': ('bỏ hết (Det)', '-- everything (Det)')}.get(a, NAME[a])
            X = [x['row'] for u in D[a].values() for x in u]; heads = np.mean([len(set(r['head'])) for r in X]) if all('head' in r for r in X) else np.nan
            rows.append((name, [n(fr.mean(D, a, 'acc')), n(fr.mean(D, a, 'recall')), n(fr.mean(D, a, 'groups')), n(heads, 1), d(fr.ci(q, 'acc')) if q else None, d(fr.ci(q, 'recall')) if q else None]))
    if len(rows) < 6: raise KeyError('ablation')
    out.table('ablation', 'Bỏ dần từng phần của bản mới', r'Removing the parts of \ours{} one after the other: CoverageQA test, the same two seeds for every variant. First tokens: different first tokens in eight drafts. Differences are variant minus full method, with 95\% intervals over questions.', [('Bản', 'Variant'), 'Acc', 'R@8', ('số đáp án', r'\#Ans'), ('số token đầu khác nhau', 'First tokens'), ('Acc so với bản đầy đủ', r'$\Delta$Acc'), ('R@8 so với bản đầy đủ', r'$\Delta$R@8')], rows, 'Tập test, seed 404 và 505.', True)


def mechanism(out, folder):
    N = Path(folder); old = mech_report.main('dev50', N / 'night_cells.jsonl.gz', N / 'stop_kind_rows.json'); T = mech_report.main('covtest', N / 'final_cells.jsonl.gz', *sorted(N.glob('mech_rows*.json'))) if list(N.glob('mech_rows*.json')) else None; both = [T, old] if T else [old]
    pc = lambda x: plain(d(tuple(100 * v for v in x), 0)); f = {'M1': lambda x: plain(d(x, 1)), 'M2': pc, 'M3': lambda x: plain(d(x, 2)), 'right kept': pc, 'M4': pc}
    name = {'M1': ('Bước Det ghi token đầu (trên 32)', 'Step at which Det writes the first token (of 32)'), 'M2': ('Lựa chọn còn lại lúc đó, % so với canvas trống', r'Options left by then (\% of the empty canvas)'), 'M3': ('Giải mã thật / chỉ đặt tay dấu kết thúc (tỉ số)', 'Real decoding over hand-placed stops (ratio)'),
            'right kept': ('Từ mở đầu đúng còn lại, %', r'Correct first tokens left (\%)'), 'M4': ('Phần đúng còn lại trừ phần lựa chọn còn lại (điểm %)', 'Correct minus all options left (points)')}
    rows = [(name[k], [f[k](X[m][k]) for X in both for m, _ in MODELS]) for k in ('M1', 'M2', 'M3', 'right kept', 'M4')] + [((('Số từ mở đầu đúng khác nhau trong 8 bản nháp độc lập trên canvas trống (ước tính)'), 'Correct first tokens in 8 independent drafts (expected)'), [plain(d(X[m]['info']['expected_in_8_drafts'], 2)) for X in both for m, _ in MODELS])]
    out.table('mechanism', 'Token đầu trong giải mã theo độ tự tin', r'The first token under confidence order (Det)' + (r'. Left: the 95 test questions, checks fixed in advance; right: the 50 development questions on which the pattern was first seen.' if T else r' on 50 development questions.') + r' 95\% intervals over questions.', [('', '')] + [('LLaDA', 'LLaDA'), ('Dream', 'Dream')] * len(both), rows,
              ('Bốn kiểm tra khoá trước (95 câu test): ' + '; '.join(f"{b}: " + ', '.join(f"{k} {'đạt' if v else '**không đạt**'}" for k, v in T[m]['passed'].items()) for m, b in MODELS) + '.') if T else '50 câu dev.', True, ([(('95 câu test,', '95 test questions'), 2)] if T else []) + [(('50 câu dev,', '50 development questions'), 2)])


def tied(out, C, O):
    """part M5 of PREREG_FIRST.md: how much of the difference between drafts is tied to their first token"""
    rows, held = [], []; pc = lambda v: plain(d(tuple(100 * x for x in v), 0))
    for m, b in MODELS:
        X = [x['row'] for u in C[m]['lead'].values() for x in u]; Y = [dict(x['row'], sim=x['sim']) for u in O[m][MAIN].values() for x in u]
        for t, rs, f in ((('câu hỏi đóng, khác câu trả lời', 'closed, another answer'), X, sf.text), (('câu hỏi đóng, khác đáp án đúng', 'closed, another correct answer'), X, sf.right), (('văn bản mở, khác nghĩa', 'open, another meaning'), Y, sf.meaning)):
            v = sf.share(rs, f); rows.append((tuple(f'{b}, {z}' for z in t), [n(v['independent']), pc(v['low']) if v['low'] else None, pc(v['repeated']), n(100 * v['support'], 0)]))
            if f is sf.text: held.append(f"{b} {'đạt' if v['low'][1] > .5 else '**không đạt**'}")
    out.table('tied', 'Khác biệt giữa hai bản nháp gắn với token đầu tới đâu', r'How much of the difference between two independent drafts is tied to their first token (\%, 95\% intervals over questions). Closed questions: order only, every token keeps its law; open requests: \ours{}. At least: a crude lower bound in which a draft that shares its first token with no other draft counts as entirely different. Repeated tokens: only drafts that share it.',
              [('', ''), ('mức khác nhau giữa hai bản độc lập', 'difference, independent'), ('gắn với token đầu, ít nhất', 'tied to the first token, at least'), ('trên các token lặp lại', 'repeated first tokens'), ('bản nháp có bạn cùng token, %', r'drafts with a partner (\%)')], rows, f"M5 (cận dưới của số \"ít nhất\" trên 50%, câu hỏi đóng, khác câu trả lời): {', '.join(held)}.", True)


def quality(out, folder):
    N = Path(folder); files = [p for p in sorted(N.glob('blind_open_*.json')) if any(a == MAIN for v in json.loads(p.read_text())['items'].values() for _, a, *_ in v)]
    if not files: raise KeyError('blind_open')
    rows = []
    for p in files:
        J = json.loads(p.read_text()); X = collections.defaultdict(dict)
        for i, items in J['items'].items():
            for (m, a, *_), s in zip(items, J['scores'][i]): X[m, a][i] = s
        rows.append(((f"Người chấm: {J['judge']}", f"Judge: {J['judge']}"),)); arms = [a for a in (MAIN, 'lfstart2', 'm3', 'egi_paper') if ('llada', a) in X]
        for a in arms:
            cells = [n(np.mean([*X[m, a].values()])) for m, _ in MODELS]; ids = sorted(set.intersection(*(set(X[m, z]) for m, _ in MODELS for z in (MAIN, a))))
            rows.append((NAME[a], cells + [None if a == MAIN else d(interval([np.mean([X[m, MAIN][i] - X[m, a][i] for m, _ in MODELS]) for i in ids]))]))
    out.table('quality', 'Chất lượng văn bản mở, chấm mù thang 1–5', r'Blind quality ratings (1--5) of open-ended drafts: 50 test prompts, one random draft per prompt, method and model; method and model names hidden.', [('Phương pháp', 'Method'), 'LLaDA', 'Dream', ('bản mới trừ, gộp', r'\ours{} minus, pooled')], rows)


def cost(out, C, O, R):
    """what went through the model, counted by a hook on the model itself (run_first.counted)"""
    rows, Dev = [], timed(R); mean = lambda X, f: float(np.mean([f(r) for r in X]))
    for m, b in MODELS:
        for D, t, base in ((C, ('câu hỏi đóng', 'closed'), 32), (O, ('văn bản mở', 'open'), 64)):
            X = [x['row'] for u in D[m][MAIN].values() for x in u]
            rows.append((tuple(f'{b}, {z}' for z in t), [n(8 * base, 0), n(mean(X, lambda r: r['cost']['sequences']), 0), n(mean(X, lambda r: r['look_rows']), 0), n(base, 0), n(mean(X, lambda r: r['cost']['calls']), 0), *(n(seconds(D[m], a, Dev[m] if D is C else ()) or np.nan, 1) for a in ('egi_paper', 'm3', 'lfstart2', MAIN))]))
    out.table('cost', 'Chi phí cho một câu hỏi, tám bản nháp', r'Cost of eight drafts, counted on the model itself. Sequences: rows sent through the model. The sequences of the self-check are taken off the decoding steps. They run in batches of at most eight, so the model is called more often. Seconds: median per question on one A30.',
              [('', ''), ('số chuỗi, baseline', 'sequences, baselines'), ('số chuỗi, bản mới', r'sequences, \ours'), ('trong đó tự chấm', 'of these self-check'), ('số lần gọi, baseline', 'calls, baselines'), ('số lần gọi, bản mới', r'calls, \ours'), 'EGI (s)', 'M3 (s)', 'LFstart2 (s)', ('bản mới (s)', r'\ours{} (s)')], rows, 'Số chuỗi không vượt baseline; số lần gọi mô hình thì nhiều hơn, vì phần tự chấm chạy theo lô nhỏ.', True)


def build(folder):
    out = Out(); R, C, O = load(folder)
    for f, a in ((main_table, (C, O, R)), (beats, (C, O)), (paired, (C, O)), (pooled, (C, O)), (cuts, (R,)), (mechanism, (folder,)), (tied, (C, O)), (quality, (folder,)), (cost, (C, O, R))):
        k = len(out.md), len(out.tex)
        try: f(out, *a)
        except (KeyError, FileNotFoundError, TypeError, ValueError) as e: del out.md[k[0]:], out.tex[k[1]:]; out.missing.append(f'{f.__name__} ({type(e).__name__}: {e})')
    return out


if __name__ == '__main__':
    o = build(sys.argv[1]); Path(sys.argv[2]).write_text('\n'.join(o.md) + '\n')
    Path(sys.argv[3]).write_text('% generated by paper_tables.py; needs \\usepackage{booktabs,adjustbox}\n\\newcommand{\\ours}{\\textsc{OpenFirst}}\n\\newcommand{\\orderonly}{\\textsc{LFstart}}\n\\newcommand{\\mthree}{M3}\n\n' + '\n\n'.join(o.tex) + '\n'); print(len(o.tex), 'tables; not finished:', o.missing or 'none')
