"""Final tables of the paper: the locked A30 run (seeds 404, 505) joined with the B200 run (606, 707, 808), as fixed in PREREG_B200.md. Every number is read from the cells; none is typed by hand except the pass/fail marks of the locked two-seed reading.
usage: python -m experiments.reach_dev.pool.lfcode.five_seeds merged b200 outdir
merged: output of b200_merge.py (cells_slim.jsonl.gz, sims.json) with its numbers in bang_gop.json; b200: the unpacked archive (timing.jsonl). Writes tables_5seeds.md, paper_tables_5seeds.tex, fig_plane_5seeds and fig_story (PNG, PDF) into outdir"""
import collections, json, sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.lfcode import b200_report as R
from experiments.reach_dev.pool.lfcode.final_report import pool
from experiments.reach_dev.pool.lfcode.night_tables import interval
from experiments.reach_dev.pool.m3lf.open_text import classify_open_outcome_symmetric as kind, per_sample_fourgram_repeat as repeat

TWO, BASES, FIVE = ('llada', 'dream'), ('dream_base', 'llada_base'), (404, 505, 606, 707, 808)
SHORT = {'llada': 'LLaDA', 'dream': 'Dream', 'dream_base': 'Dream Base', 'llada_base': 'LLaDA Base'}
RIVALS, ORDER = ['det_post', 'eoser', 'srd', 'taps', 'tct', 'daedal', 'tlc_off32', 'egi_paper'], ['m3', 'lfstart2']
NAME = {'det_post': ('Det', 'Confidence order (Det)'), 'srd': ('SRD (tất định)', 'SRD (deterministic)'), 'm3': ('M3', r'\mthree'), 'lfstart2': ('LFstart2 (chỉ đổi thứ tự)', r'\orderonly{} (order only)'), 'openfirst': ('**OpenFirst**', r'\ours')}
PARTS = {'openfirst': ('OpenFirst, đầy đủ', r'\ours{} (full)'), 'beta0': ('bỏ tự chấm', '-- self-check'), 'nocheck': ('không có bảng, token đầu ở nhiệt độ 1', '-- table (first token at temperature 1)'), 'lead': ('token đầu theo luật gốc', '-- law of the first token'),
         'opendet': ('cùng token đầu, phần còn lại theo thứ tự của Det', '-- left-to-right start (same first token, then Det)'), 'lfstart2': ('chỉ đổi thứ tự (LFstart2)', r'\orderonly{} alone'), 'det_post': ('bỏ hết (Det)', 'Confidence order (Det)')}
LOCKED = {'llada': (1, 1, 1, 0, 1, 1, 1), 'dream': (0, 1, 1, 1, 1, 1, 1)}  # T1-T7 on seeds 404 and 505, BANG_CUOI_2026-12-24.md
bad = lambda t: 100. * (kind(R.clean(t)) != 'substantive' or repeat(R.clean(t)) >= .05)


class Page:
    """one language: numbers, bold, tables"""
    def __init__(self, tex):
        self.tex, self.out = tex, []

    def num(self, x, k=2):
        return ('--' if self.tex else '–') if x is None or np.isnan(x) else f'{x:.{k}f}' if self.tex else R.num(x, k)

    def bold(self, s, on=True):
        return s if not on else rf'\textbf{{{s}}}' if self.tex else f'**{s}**'

    def gap(self, x, k=2):
        """difference with its interval; bold when the interval leaves out 0"""
        if x is None:
            return self.num(None)
        sign = lambda s: s.replace('-', '$-$') if self.tex else R.vn(s)
        return f"{self.bold(sign(f'{x[0]:+.{k}f}'), x[1] > 0 or x[2] < 0)} [{sign(f'{x[1]:.{k}f}')}{',' if self.tex else ';'} {sign(f'{x[2]:.{k}f}')}]"

    def name(self, a):
        return NAME[a][self.tex] if a in NAME else R.NAME[a]

    def best(self, rows, k):
        """columns of numbers, the highest one in bold"""
        cols = list(zip(*rows)); top = [max((v for v in c if v is not None and not np.isnan(v)), default=None) for c in cols]
        return [[self.bold(self.num(v, k[j]), top[j] is not None and v is not None and k[j] >= 0 and round(v, k[j]) == round(top[j], k[j]) and j not in self.plain) for j, v in enumerate(r)] for r in rows]

    def table(self, title, label, head, rows, groups=None, spec=None):
        """rows: lists of strings, or one string for a line across the table; groups: names over the columns and how many each spans; spec: LaTeX column types"""
        n = len(head)
        if not self.tex:
            self.out += [f'### {title}', '', '| ' + ' | '.join(head) + ' |', '|' + '---|' * n] + ['| ' + ' | '.join([f'*{r}*'] + [''] * (n - 1) if isinstance(r, str) else r) + ' |' for r in rows] + ['']
            return
        top = [] if not groups else [' & '.join([''] + [rf'\multicolumn{{{w}}}{{c}}{{{g}}}' for g, w in groups]) + r' \\', ''.join(rf'\cmidrule(lr){{{2 + sum(w for _, w in groups[:i])}-{1 + sum(w for _, w in groups[:i + 1])}}}' for i in range(len(groups)))]
        body = [('' if i == 0 else r'\midrule' + '\n') + rf'\multicolumn{{{n}}}{{l}}{{\textit{{{r}}}}} \\' if isinstance(r, str) else ' & '.join(r).replace('%', r'\%') + r' \\' for i, r in enumerate(rows)]
        self.out += [r'\begin{table*}[t]', r'\centering\footnotesize\setlength{\tabcolsep}{4pt}', r'\begin{adjustbox}{max width=\linewidth}', rf"\begin{{tabular}}{{{spec or 'l' + 'r' * (n - 1)}}}", r'\toprule', *top, ' & '.join(head) + r' \\', r'\midrule', *body, r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', rf'\caption{{{title}}}', rf'\label{{tab:{label}}}', r'\end{table*}', '']


class Numbers:
    def __init__(self, merged, b200):
        merged = Path(merged); rows = R.read(merged / 'cells_slim.jsonl.gz'); self.D = json.loads((merged / 'bang_gop.json').read_text()); self.T = R.Tables(rows, json.loads((merged / 'sims.json').read_text()), {}, []); self.timing = R.read(Path(b200) / 'timing.jsonl')
        self.C = {m: self.T.units(m, 'covtest') for m in TWO}; O = {m: self.T.units(m, 'inftest') for m in TWO}; self.pooled = {}
        for a in R.BASE:
            x, y = pool([R.diff(self.C[m], 'openfirst', a, R.CLOSED, R.equal) for m in TWO]), pool([R.diff(O[m], 'openfirst', a, R.OPEN) for m in TWO]); self.pooled[a] = [R.ci(x, 'acc'), R.ci(x, 'recall'), R.ci(x, 'equal-hit'), R.ci(y, 'svp')]
        self.broken = {(m, seeds): self.spoiled(m, seeds) for m in SHORT for seeds in (FIVE, FIVE[:2])}; self.start = {m: self.opening(m) for m in SHORT}; self.first = {(m, a): self.heads(m, a) for m in TWO for a in PARTS}

    def spoiled(self, m, seeds):
        """share of open-ended drafts that are empty, a refusal or repetitive, and the difference to the full method"""
        U = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in self.T.R[m, 'inftest']:
            if r['seed'] in seeds: U[r['arm']][r['id']].append(np.mean([bad(t) for t in r['texts']]))
        U = {a: {i: np.mean(v) for i, v in q.items()} for a, q in U.items() if len(q) >= 50}
        return {a: (np.mean(list(q.values())), None if a == 'openfirst' or 'openfirst' not in U else interval([q[i] - U['openfirst'][i] for i in sorted(q)])) for a, q in U.items()}

    def heads(self, m, a):
        """different first tokens in the eight drafts of a question"""
        Q = collections.defaultdict(list); [Q[r['id']].append(len(set(r['head']))) for r in self.T.R[m, 'covtest'] if r['arm'] == a and r.get('head')]; return np.mean([np.mean(v) for v in Q.values()])

    def opening(self, m):
        """Det: is the first token undecided (not the same in every draft of every seed), and when is it written"""
        H, S = collections.defaultdict(list), collections.defaultdict(list)
        for r in self.T.R[m, 'covtest']:
            if r['arm'] == 'det_post' and r.get('order') and r.get('head'): H[r['id']] += r['head']; S[r['id']] += [o[0] for o in r['order']]
        free = [i for i in H if len(set(H[i])) > 1]; return len(free), 100 * np.mean([np.mean([s >= 31 for s in S[i]]) for i in free]), np.mean([np.mean(S[i]) for i in free])


def write(p, N):
    D, say = N.D, lambda vi, en: en if p.tex else vi
    col = ['Acc', 'R@8', say('số đáp án', r'\#Ans'), 'SVP', say('lặp', 'Rep')]; keys, digits = ('acc', 'recall', 'groups', 'svp', 'rep4'), (2, 2, 2, 3, 3)

    def main(models, title, label):
        p.plain = {4, 9}; arms = RIVALS + ORDER + ['openfirst']; cells = p.best([[D[m]['means'].get(a, {}).get(k) for m in models for k in keys] for a in arms], digits * 2)
        rows = [say('Phương pháp so sánh', 'Baselines')] + [[p.name(a)] + c for a, c in zip(arms, cells)]; rows.insert(1 + len(RIVALS), say('Cùng luật token, chỉ đổi thứ tự', 'Same token law, other order')); rows.insert(len(rows) - 1, say('Phương pháp chính', 'This paper'))
        p.table(title, label, [say('Phương pháp', 'Method')] + ([f'{SHORT[m]} {c}' for m in models for c in col] if not p.tex else col * 2), rows, [(SHORT[m], 5) for m in models])

    main(TWO, say('Bảng 1. Kết quả chính, 5 seed', r'Main results, five seeds. Closed questions: CoverageQA test (95 questions); open requests: Infinity-Chat test (50 prompts). Every method draws eight independent drafts and sends at most 256 (closed) or 512 (open) sequences through the model, except TCT and DAEDAL, which set their own number of steps. \#Ans: different correct answers in eight drafts. Rep: repeated 4-grams. Bold: highest mean; intervals are in Table~\ref{tab:paired}.'), 'main')
    main(BASES, say('Bảng 2. Hai model Base (Dream Base 5 seed, LLaDA Base 2 seed)', r'Base models, few-shot prompt, all constants unchanged. Dream Base: five seeds; LLaDA Base: two seeds.'), 'base')
    arms = ['egi_paper', 'm3', 'tlc_off32', 'daedal', 'tct', 'srd', 'taps', 'eoser', 'det_post', 'lfstart2']; rows = []
    for title, f in [(SHORT[m], lambda a, m=m: [D[m]['closed'][a]['acc'], D[m]['closed'][a]['recall'], D[m]['closed'][a]['equal-hit'], D[m]['open'][a]]) for m in TWO] + [(say('Gộp LLaDA và Dream', 'LLaDA and Dream, averaged question by question'), lambda a: N.pooled[a])] + [(SHORT[m], lambda a, m=m: [D[m]['closed'][a]['acc'], D[m]['closed'][a]['recall'], D[m]['closed'][a]['equal-hit'], D[m]['open'][a]]) for m in BASES]:
        rows += [title] + [[p.name(a)] + [p.gap(x, 2 if j < 3 else 3) for j, x in enumerate(f(a))] for a in arms]
    p.table(say('Bảng 3. OpenFirst trừ từng phương pháp, cùng câu', r'\ours{} minus each method on the same questions, with 95\% bootstrap intervals over questions (20{,}000 samples). \#Ans at equal hits compares the number of different correct answers after subsampling both methods to the same number of correct drafts. Bold: the interval leaves out 0.'), 'paired', [say('OpenFirst trừ', r'\ours{} minus'), 'Acc', 'R@8', say('số đáp án ở cùng số lượt đúng', r'\#Ans at equal hits'), 'SVP'], rows)
    rows = []
    for m in TWO:
        rows.append(SHORT[m]); less = {a: R.diff(N.C[m], a, 'openfirst', R.CLOSED) for a in PARTS if a != 'openfirst'}; B = N.broken[m, FIVE[:2]]
        for a in PARTS:
            v = [R.mean(N.C[m], a, k) for k in R.CLOSED]; d = [None, None] if a == 'openfirst' else [R.ci(less[a], 'acc'), R.ci(less[a], 'recall')]; b = B.get(a, (None, None))
            rows.append([PARTS[a][p.tex], *(p.num(x) for x in v), p.num(N.first[m, a], 1), *(p.gap(x) for x in d), p.num(b[0], 1), p.gap(b[1], 1)])
    p.table(say('Bảng 4. Bỏ từng phần. Câu hỏi đóng 5 seed, văn bản mở 2 seed', r'Removing the parts of \ours{}. Closed questions: five seeds; First tokens: different first tokens in eight drafts; broken drafts: Infinity-Chat test, two seeds, share of drafts that are empty, a refusal or repetitive. Differences are variant minus full method, with 95\% intervals over questions. Open requests are never self-checked, so the first variant does not apply there.'), 'ablation',
            [say('Bản', 'Variant'), 'Acc', 'R@8', say('số đáp án', r'\#Ans'), say('số token đầu khác nhau', 'First tokens'), say('Acc so với bản đầy đủ', r'$\Delta$Acc'), say('R@8 so với bản đầy đủ', r'$\Delta$R@8'), say('bản nháp hỏng, %', r'Broken (\%)'), say('hỏng so với bản đầy đủ', r'$\Delta$Broken')], rows)
    steps = [('lead', None, say('luật gốc, nhiệt độ 0,6', r'usual law, $T{=}0.6$')), ('beta0', 'lead', say('đổi thành p^(1/4)', r'$p^{1/4}$')), ('openfirst', 'beta0', say('nhân thêm exp(2,5·s), tức là OpenFirst', r'$p^{1/4}e^{2.5s}$ (\ours)'))]; rows = []
    for m in TWO:
        rows.append(SHORT[m])
        for a, before, label in steps:
            d = [None, None] if before is None else [R.ci(R.diff(N.C[m], a, before, R.CLOSED), k) for k in ('acc', 'groups')]; rows.append([label, p.num(R.mean(N.C[m], a, 'acc')), p.gap(d[0]), p.num(R.mean(N.C[m], a, 'groups')), p.gap(d[1])])
    p.table(say('Bảng 4b. Hai thừa số của công thức, thêm từng cái một', r'The two factors of Equation~\ref{eq:open}, added one at a time (CoverageQA test, five seeds). Every variant writes the first 16 tokens from left to right; the first one keeps the full canvas and all 32 steps. Changes are against the row above, with 95\% bootstrap intervals over questions.'), 'factors', [say('Luật rút token đầu', 'Law of the first token'), 'Acc', say('Acc so với dòng trên', r'$\Delta$Acc'), say('số đáp án', r'\#Ans'), say('số đáp án so với dòng trên', r'$\Delta$\#Ans')], rows)
    three = [f'{SHORT[m]} {c}' if not p.tex else c for m in TWO for c in ('Acc', 'R@8', say('số đáp án', r'\#Ans'))]
    p.table(say('Bảng 5a. Ép bước viết token đầu, luật của mọi token giữ nguyên', r'Confidence order (Det) with every token law unchanged; only the step in which the first token is written is set by hand (of 32 steps). Two seeds.'), 'when', [say('bước viết token đầu', 'Step of the first token')] + three, [[str(s)] + [p.num(D[m]['when'][f'when{s}'][k]) for m in TWO for k in R.CLOSED] for s in (1, 4, 8, 16, 24, 32)], [(SHORT[m], 3) for m in TWO])
    p.table(say('Bảng 5b. Làm phẳng đúng một ô, trừ bản không làm phẳng', r'Flattening the law of exactly one position to $p^{1/4}$, minus the same decoder without flattening. Only the first position buys new correct answers.'), 'hot', [say('ô được làm phẳng', 'Position')] + [f'{SHORT[m]}, {c}' for m in TWO for c in ('Acc', say('số đáp án', r'\#Ans'))], [[str(j + 1)] + [p.gap(D[m]['hot'][f'hot{j}'][k]) for m in TWO for k in ('acc', 'groups')] for j in range(4)])
    order = ['openfirst', 'of_p1', 'of_p5', 'of_h2', 'of_h8', None, 'det_post', 'det_post~t09', 'det_post~t12', 'det_post~t15', 'det_post~s64', None, 'egi_paper', 'egi_i15', 'egi_i30', 'egi_paper~s64', None, 'tlc_off32', 'tlc_off32~t09', 'tlc_off32~t12', 'tlc_off32~t15', 'tlc_off32~s64', None, 'lfstart2', 'lfstart2~t09', 'lfstart2~t12', 'lfstart2~t15', 'lfstart2~s64']
    en = {'of_p1': 'exponent 1 instead of 2.5', 'of_p5': 'exponent 5', 'of_h2': r'$p^{1/2}$ instead of $p^{1/4}$', 'of_h8': r'$p^{1/8}$', 'egi_i15': 'EGI, initial temperature 1.5', 'egi_i30': 'EGI, initial temperature 3', 't09': '$T=0.9$', 't12': '$T=1.2$', 't15': '$T=1.5$', 's64': '64 steps (twice the budget)'}
    label = lambda a: (p.name(a) if '~' not in a else f"{p.name(a.split('~')[0]).split(' (')[0]}, {en[a.split('~')[1]]}") if a in NAME or a in R.BASE or '~' in a else en[a]
    p.table(say('Bảng 6. Đổi nhiệt độ hoặc gấp đôi số bước', r'Other settings, CoverageQA test: temperature of the baselines, twice the number of steps (512 sequences, twice the budget of \ours), and other constants of \ours. The settings of the paper were fixed before; nothing was chosen from this table.'), 'trade', [say('Bản', 'Setting')] + three, [[say(R.name(a), label(a))] + [p.num(D[m]['trade'].get(a, {}).get(k)) for m in TWO for k in R.CLOSED] for a in order if a], [(SHORT[m], 3) for m in TWO])
    rows = []
    for a, b in (('dream', 'qwen'), ('dream_base', 'qwen_base'), ('llada', 'llama'), ('llada_base', 'llama_base')):
        for t in ('ar06', 'ar10'):
            x = D['left'][f'{a}|{b}|{t}']; M = x['means']; rows.append([f"{SHORT[a]}, Det", f"{R.MODEL[b]}, {say(R.name(t), '$T=' + dict(ar06='0.6', ar10='1.0')[t] + '$')}", *(f"{p.num(M['d'][k])} / {p.num(M['l'][k])}" for k in R.CLOSED), p.gap(x['equal-hit'])])
    p.table(say('Bảng 7. Mô hình khuếch tán (Det) so với mô hình viết từ trái sang phải', r'Diffusion models under confidence order against left-to-right models, CoverageQA test (diffusion / left-to-right). Last column: difference in \#Ans at equal hits.'), 'left', [say('Khuếch tán', 'Diffusion'), say('Trái sang phải', 'Left to right'), 'Acc', 'R@8', say('số đáp án', r'\#Ans'), say('số đáp án ở cùng số lượt đúng', r'\#Ans at equal hits')], rows, spec='llrrrr')
    sizes = (1, 2, 4, 8, 16, 24, 40); rows = []
    for m in TWO:
        rows += [SHORT[m]] + [[p.name(a)] + [p.num(x, 1) for x in D[m]['curve'][a]] for a in ('openfirst', 'egi_paper', 'lfstart2', 'tlc_off32', 'daedal', 'det_post')]
    p.table(say('Bảng 8. Recall khi lấy K bản nháp', r'Recall@$K$ for $K$ independent drafts, computed from the same 40 drafts per question.'), 'curve', [say('Phương pháp', 'Method')] + [f'K={k}' if not p.tex else f'$K={k}$' for k in sizes], rows)
    G = collections.defaultdict(list); [G[r['model'], r['data'], r['arm']].append((r['seconds'], r['cost']['calls'], r['cost']['sequences'])) for r in N.timing]; rows = []
    for a in ['openfirst', 'lfstart2', 'm3', 'det_post', 'egi_paper', 'tlc_off32', 'daedal', 'tct', 'taps', 'eoser', 'srd']:
        rows.append([p.name(a)] + [p.num(f, k) for m in TWO for d in ('dev50', 'infchat') for v in [G[m, d, a]] for f, k in ((np.median([x[0] for x in v]), 1), (np.mean([x[2] for x in v]), 0))])
    p.table(say('Bảng 9. Chi phí cho tám bản nháp, chạy một mình trên card B200 (giây: trung vị; chuỗi: trung bình; 12 câu ngắn và 4 yêu cầu mở của tập dev)', r'Cost of eight drafts, one method at a time on one B200: median seconds and mean number of sequences sent through the model (12 closed and 4 open development requests).'), 'cost', [say('Phương pháp', 'Method')] + (['s', 'seq.'] * 4 if p.tex else [f'{SHORT[m]} {d}, {x}' for m in TWO for d in ('câu ngắn', 'văn bản mở') for x in ('giây', 'chuỗi')]), rows, [(f'{SHORT[m]}, {d}', 2) for m in TWO for d in ('closed', 'open')])
    if not p.tex:
        calls = lambda m, a: np.mean([r['cost']['calls'] for r in N.T.R[m, 'covtest'] if r['arm'] == a and 'calls' in (r.get('cost') or {})]); slow = ' và '.join(f"{p.num(max(x[0] for x in G[m, 'dev50', 'openfirst']), 0)} giây ({SHORT[m]})" for m in TWO)
        p.out += [f"Lượt đo đầu tiên của OpenFirst sau khi nạp mô hình mất {slow} để khởi động, nên bảng dùng trung vị. Số lượt gọi mô hình cho một câu CoverageQA: " + '; '.join(f"{SHORT[m]} OpenFirst {p.num(calls(m, 'openfirst'), 1)}, Det {p.num(calls(m, 'det_post'), 1)}" for m in TWO) + '.', '']
        p.table('Bảng 10. 24 câu ngắn của partner: tỉ lệ tuân thủ (cần ≥ 0,85)', '', ['Phương pháp'] + [SHORT[m] for m in TWO], [[p.name(a)] + [p.num(D[m]['short'][a][0], 3) for m in TWO] for a in ['openfirst', 'lfstart2', 'm3'] + RIVALS])
        crit = ['T1 Acc cao nhất', 'T2 Recall@8 cao nhất', 'T3 SVP cao nhất', 'T4 Recall@8 hơn EGI, M3 và Det, cận dưới > 0', 'T5 Acc không kém Det quá 3 điểm, cận dưới', 'T6 lặp dưới 0,02', 'T7 ở cùng số lượt đúng, nhiều đáp án hơn M3 và Det, cận dưới > 0']; mark = lambda ok: 'đạt' if ok else '**không**'
        p.table('Bảng 11. Tiêu chí khoá trước', '', ['Tiêu chí', 'LLaDA 2 seed', 'LLaDA 5 seed', 'Dream 2 seed', 'Dream 5 seed', 'Dream Base 5 seed', 'LLaDA Base 2 seed'], [[c, *(mark(x) for m in TWO for x in (LOCKED[m][j], list(D[m]['criteria'].values())[j])), *(mark(list(D[m]['criteria'].values())[j]) for m in BASES)] for j, c in enumerate(crit)])
        ours = lambda m: D[m]['trade']['openfirst']; beaten = lambda m, pick: not any(v['acc'] >= ours(m)['acc'] and v['recall'] >= ours(m)['recall'] for a, v in D[m]['trade'].items() if pick(a)); gain = lambda x: f"{p.gap(x)}, {mark(x[1] > 0)}"
        p.table('Bảng 12. Các kiểm tra khoá trước khác của lượt B200', '', ['Kiểm tra'] + [SHORT[m] for m in TWO], [
            ['Recall@8 khi viết token đầu ở bước 1 trừ khi viết ở bước 32, cận dưới > 0'] + [gain(D[m]['when1-when32']['recall']) for m in TWO],
            *([f'Số đáp án khi làm phẳng ô 1 trừ khi làm phẳng ô {j}, cận dưới > 0'] + [gain(list(D[m]['hot0-other'].values())[j - 2]) for m in TWO] for j in (2, 3, 4)),
            ['Không baseline nào, ở nhiệt độ nào, có cả Acc lẫn Recall@8 bằng hoặc hơn OpenFirst'] + [mark(beaten(m, lambda a: '~t' in a or a.startswith('egi_i') or a in RIVALS + ORDER)) for m in TWO],
            ['Như trên, với baseline được gấp đôi số bước (chỉ mô tả)'] + ['đúng' if beaten(m, lambda a: a.endswith('~s64')) else '**sai**' for m in TWO],
            ['Câu ngắn: tuân thủ ≥ 0,85 và lặp < 0,02'] + [f"{p.num(D[m]['short']['openfirst'][0], 3)}, {mark(D[m]['short']['openfirst'][0] >= .85 and D[m]['short']['openfirst'][1] < .02)}" for m in TWO]])
        there = lambda m, k: '{0}% [{1}; {2}]'.format(*(R.num(x, 1) for x in D[m]['there'][k]))
        p.out += ['Cặp cách mở đầu đúng và sai được xếp đúng thứ tự (CoverageQA test, tính từ bảng lập trước khi viết): ' + '; '.join(f"{SHORT[m]} xác suất {there(m, 'by p')}, tự chấm {there(m, 'by check')}" for m in SHORT) + '.', '']
        p.out += ['Det viết token đầu lúc nào (CoverageQA, những câu mà token đầu còn phân vân): ' + '; '.join(f'{SHORT[m]} {n} câu, {R.num(late, 0)}% số bản nháp viết ở hai bước cuối, bước trung bình {R.num(step, 1)}' for m, (n, late, step) in N.start.items()) + '.', '',
                  'Bản nháp hỏng trên InfChat, mọi seed: ' + '; '.join(f'{SHORT[m]}: ' + ', '.join(f"{p.name(a).strip('*').split(' (')[0]} {R.num(N.broken[m, FIVE][a][0], 1)}%" for a in ('openfirst', 'lfstart2', 'm3', 'egi_paper', 'tlc_off32', 'det_post')) for m in SHORT) + '.', '']


def figure(N, out):
    """accuracy against Recall@8 on the closed questions, one panel per model, every method run by us on the same questions"""
    from experiments.reach_dev.pool.lfcode.night_figures import GRAY, INK, MUTED, clean, plt
    from experiments.reach_dev.pool.lfcode.paper_figures import TITLE, save, spread
    ours = {'openfirst': ('#257de0', 'OpenFirst', 'this paper'), 'lfstart2': ('#00b894', 'LFstart', 'this paper, order only')}; fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.2)); todo = []
    for ax, m in zip(axes, TWO):
        at = {a: (N.D[m]['means'][a]['acc'], N.D[m]['means'][a]['recall']) for a in RIVALS + ORDER + ['openfirst']}
        for a, p in at.items(): ax.plot(*p, 'o', ms=12 if a in ours else 9, color=ours[a][0] if a in ours else GRAY, mec='white', mew=1.5, zorder=4 if a in ours else 3)
        X, Y = zip(*at.values()); px, py = .1 * (max(X) - min(X)), .12 * (max(Y) - min(Y)); ax.set_xlim(min(X) - px, max(X) + 2.4 * px); ax.set_ylim(min(Y) - py, max(Y) + py); clean(ax)
        ax.set_title(TITLE[m], loc='left', fontsize=11.5, color=INK, pad=10); ax.set_xlabel('Accuracy (%)'); ax.set_ylabel('Recall@8 (%)'); todo.append((ax, [(*p, ours[a][1] if a in ours else R.NAME[a], int(a in ours)) for a, p in at.items()]))
    marks = [plt.Line2D([], [], ls='', marker='o', ms=9, mec='white', color=c, label=l) for c, _, l in ours.values()] + [plt.Line2D([], [], ls='', marker='o', ms=9, mec='white', color=GRAY, label='baseline')]
    fig.legend(handles=marks, loc='lower center', ncol=3, frameon=False, fontsize=9, labelcolor=MUTED, handletextpad=.3, columnspacing=1.8); fig.tight_layout(rect=(0, .07, 1, 1)); fig.canvas.draw(); [spread(l, ax) for ax, l in todo]; save(fig, out, 'fig_plane_5seeds')


def story(N, out):
    """from the standard decoder (Det) to OpenFirst, one panel per model on the same axes: accuracy against the number of different correct answers in eight drafts. Every other method is a gray dot; only the most diverse baseline and two accurate ones are named"""
    from experiments.reach_dev.pool.lfcode.night_figures import GRAY, INK, MUTED, clean, plt
    from experiments.reach_dev.pool.lfcode.paper_figures import TITLE, save, spread
    blue, named = '#257de0', {'openfirst': 'OpenFirst', 'det_post': 'Det', 'egi_paper': 'EGI', 'daedal': 'DAEDAL', 'srd': 'SRD'}; fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.2), sharex=True, sharey=True); todo = []
    for ax, m in zip(axes.flat, TWO + BASES):
        at = {a: np.array([N.D[m]['means'][a]['acc'], N.D[m]['means'][a]['groups']]) for a in RIVALS + ORDER + ['openfirst']}; start, end = at['det_post'], at['openfirst']
        for a, p in at.items(): ax.plot(*p, 'o', ms=11 if a == 'openfirst' else 8, color={'openfirst': blue, 'det_post': INK}.get(a, GRAY), mec='white', mew=1.4, zorder=4 if a in ('openfirst', 'det_post') else 3)
        clean(ax); ax.set_xlim(44, 72); ax.set_ylim(.4, 3); ax.set_title({**TITLE, 'dream_base': 'Dream-v0-Base-7B', 'llada_base': 'LLaDA-8B-Base'}[m], loc='left', fontsize=11, color=INK, pad=8)
        todo.append((ax, start, end, [(*p, named.get(a, ''), int(a in ('openfirst', 'det_post'))) for a, p in at.items()] + [(*(start + f * (end - start)), '', 0) for f in np.linspace(.2, .8, 9)]))  # the unnamed points keep the labels off the dots and off the arrow
    [ax.set_xlabel('Accuracy (%)') for ax in axes[1]]; [ax.set_ylabel('Different correct answers in 8 drafts') for ax in axes[:, 0]]
    marks = [plt.Line2D([], [], ls='', marker='o', ms=9, mec='white', color=c, label=l) for c, l in ((INK, 'standard decoder (Det)'), (blue, 'OpenFirst'), (GRAY, 'the other methods'))]
    fig.legend(handles=marks, loc='lower center', ncol=3, frameon=False, fontsize=9, labelcolor=MUTED, handletextpad=.3, columnspacing=1.8); fig.tight_layout(rect=(0, .045, 1, 1)); fig.canvas.draw()
    for ax, start, end, points in todo:
        spread(points, ax); [x.remove() for x in list(ax.texts) if not x.get_text()]; ax.annotate('', end, start, arrowprops=dict(arrowstyle='-|>', color=blue, lw=1.8, shrinkA=6, shrinkB=7), zorder=2)
    save(fig, out, 'fig_story')


def run(merged, b200, out):
    N = Numbers(merged, b200); vi, en = Page(0), Page(1); figure(N, out); story(N, out)
    for p in (vi, en): write(p, N)
    head = ['% generated by five_seeds.py; needs \\usepackage{booktabs,adjustbox}', r'\newcommand{\ours}{\textsc{OpenFirst}}', r'\newcommand{\orderonly}{\textsc{LFstart}}', r'\newcommand{\mthree}{M3}', '']
    (Path(out) / 'tables_5seeds.md').write_text('\n'.join(vi.out)); (Path(out) / 'paper_tables_5seeds.tex').write_text('\n'.join(head + en.out)); print(len(vi.out), 'lines', len(en.out))


if __name__ == '__main__':
    run(*sys.argv[1:])
