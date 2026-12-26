"""Final tables of the paper: the locked A30 run (seeds 404, 505) joined with the B200 run (606, 707, 808), as fixed in PREREG_B200.md. Every number is read from the cells; none is typed by hand except the pass/fail marks of the locked two-seed reading.
usage: python -m experiments.reach_dev.pool.lfcode.five_seeds merged b200 outdir
merged: output of b200_merge.py (cells_slim.jsonl.gz, sims.json) with its numbers in bang_gop.json; b200: the unpacked archive (timing.jsonl). Tables 1 to 12 are made here, 13 to 35 in rest_tables.py, the figures in figures_5seeds.py. Writes tables_5seeds.md, paper_tables_5seeds.tex and the figures (PNG, PDF) into outdir"""
import collections, json, re, sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.lfcode import b200_report as R
from experiments.reach_dev.pool.lfcode.final_report import pool
from experiments.reach_dev.pool.lfcode.night_tables import interval
from experiments.reach_dev.pool.m3lf.open_text import classify_open_outcome_symmetric as kind, per_sample_fourgram_repeat as repeat

TWO, BASES, FIVE = ('llada', 'dream'), ('dream_base', 'llada_base'), (404, 505, 606, 707, 808)
SHORT = {'llada': 'LLaDA', 'dream': 'Dream', 'dream_base': 'Dream Base', 'llada_base': 'LLaDA Base'}
RIVALS, TRIALS = ['det_post', 'eoser', 'srd', 'taps', 'tct', 'daedal', 'tlc_off32', 'egi_paper'], ['m3', 'lfstart2']  # TRIALS: our own trial versions, no baselines; they are in no table and count only in the checks that were locked with them
NAME = {'det_post': ('Det', 'Confidence order (Det)'), 'srd': ('SRD (tất định)', 'SRD (deterministic)'), 'openfirst': ('**OpenFirst**', r'\ours')}
PARTS = {'openfirst': ('OpenFirst, đầy đủ', r'\ours{} (full)'), 'beta0': ('T = 4, không tự chấm', r'$T{=}4$, no check'), 'nocheck': ('T = 1, không tự chấm', r'$T{=}1$, no check'), 'lead': ('T = 0,6, không tự chấm (luật gốc)', r'$T{=}0.6$, no check (usual law)'),
         'opendet': ('cùng token đầu, phần còn lại theo thứ tự của Det', 'Same first token, rest in confidence order'), 'det_post': ('bỏ hết (Det)', 'Confidence order (Det)')}
LOCKED = {'llada': (1, 1, 1, 0, 1, 1, 1), 'dream': (0, 1, 1, 1, 1, 1, 1)}  # T1-T7 on seeds 404 and 505, BANG_CUOI_2026-12-24.md
half = lambda x: x + np.copysign(1e-9, x)  # ties are rounded away from zero in every table: 11.25 is printed as 11.3
bad = lambda t: 100. * (kind(R.clean(t)) != 'substantive' or repeat(R.clean(t)) >= .05)


class Page:
    """one language: numbers, bold, tables"""
    def __init__(self, tex):
        self.tex, self.out, self.toc = tex, [], {}

    def num(self, x, k=2):
        return ('--' if self.tex else '–') if x is None or np.isnan(x) else f'{half(x):.{k}f}' if self.tex else R.num(half(x), k)

    def bold(self, s, on=True):
        return s if not on else rf'\textbf{{{s}}}' if self.tex else f'**{s}**'

    def gap(self, x, k=2):
        """difference with its interval; bold when the interval leaves out 0"""
        if x is None:
            return self.num(None)
        sign = lambda s: s.replace('-', '$-$') if self.tex else R.vn(s); clear = x[1] > 1e-9 or x[2] < -1e-9; x = [half(v) for v in x]  # an interval that ends exactly at 0 does not leave it out
        return f"{self.bold(sign(f'{x[0]:+.{k}f}'), clear)} [{sign(f'{x[1]:.{k}f}')}{',' if self.tex else ';'} {sign(f'{x[2]:.{k}f}')}]"

    def name(self, a):
        return NAME[a][self.tex] if a in NAME else R.NAME[a]

    def best(self, rows, k):
        """columns of numbers, the highest one in bold"""
        cols = list(zip(*rows)); top = [max((v for v in c if v is not None and not np.isnan(v)), default=None) for c in cols]
        return [[self.bold(self.num(v, k[j]), top[j] is not None and v is not None and k[j] >= 0 and round(half(v), k[j]) == round(half(top[j]), k[j]) and j not in self.plain) for j, v in enumerate(r)] for r in rows]

    def table(self, title, label, head, rows, groups=None, spec=None):
        """rows: lists of strings, or one string for a line across the table; groups: names over the columns and how many each spans; spec: LaTeX column types"""
        n = len(head)
        if not self.tex:
            name, _, rest = title.partition('. '); head_, _, note = rest.partition('. '); line = f'{name}. {head_}'; self.toc[name.split()[1]] = re.sub(r'[^\w\- ]', '', line.lower()).replace(' ', '-')  # the anchor GitHub gives this heading
            self.out += [f'### {line}', '', *([note.rstrip('.') + '.', ''] if note else []), '| ' + ' | '.join(head) + ' |', '|' + '---|' * n] + ['| ' + ' | '.join([f'*{r}*'] + [''] * (n - 1) if isinstance(r, str) else r) + ' |' for r in rows] + ['']
            return
        top = [] if not groups else [' & '.join([''] + [rf'\multicolumn{{{w}}}{{c}}{{{g}}}' for g, w in groups]) + r' \\', ''.join(rf'\cmidrule(lr){{{2 + sum(w for _, w in groups[:i])}-{1 + sum(w for _, w in groups[:i + 1])}}}' for i in range(len(groups)) if groups[i][0])]
        body = [('' if i == 0 else r'\midrule' + '\n') + rf'\multicolumn{{{n}}}{{l}}{{\textit{{{r}}}}} \\' if isinstance(r, str) else ' & '.join(r).replace('%', r'\%') + r' \\' for i, r in enumerate(rows)]
        self.out += [r'\begin{table*}[t]', r'\centering\footnotesize\setlength{\tabcolsep}{4pt}', r'\begin{adjustbox}{max width=\linewidth}', rf"\begin{{tabular}}{{{spec or 'l' + 'r' * (n - 1)}}}", r'\toprule', *top, ' & '.join(head) + r' \\', r'\midrule', *body, r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', rf'\caption{{{title}}}', rf'\label{{tab:{label}}}', r'\end{table*}', '']


class Numbers:
    def __init__(self, merged, b200):
        merged = Path(merged); rows = R.read(merged / 'cells_slim.jsonl.gz'); self.D = json.loads((merged / 'bang_gop.json').read_text()); self.T = R.Tables(rows, json.loads((merged / 'sims.json').read_text()), {}, []); self.timing = R.read(Path(b200) / 'timing.jsonl')
        self.C = {m: self.T.units(m, 'covtest') for m in TWO}; O = {m: self.T.units(m, 'inftest') for m in TWO}; self.pooled = {}
        for a in R.BASE:
            x, y = pool([R.diff(self.C[m], 'openfirst', a, R.CLOSED, R.equal) for m in TWO]), pool([R.diff(O[m], 'openfirst', a, R.OPEN) for m in TWO]); self.pooled[a] = [R.ci(x, 'acc'), R.ci(x, 'recall'), R.ci(x, 'equal-hit'), R.ci(y, 'svp')]
        self.broken = {(m, seeds): self.spoiled(m, seeds) for m in SHORT for seeds in (FIVE, FIVE[:2])}; self.start = {m: self.opening(m) for m in SHORT}; self.first = {(m, a): self.heads(m, a) for m in TWO for a in PARTS}
        self.unchecked = {m: 50 - len({r['id'] for r in self.T.R[m, 'inftest'] if r['arm'] == 'openfirst' and r['kind'] == 'closed'}) for m in TWO}  # open requests without a short answer to check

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
        p.plain = {4, 9}; arms = RIVALS + ['openfirst']; cells = p.best([[D[m]['means'].get(a, {}).get(k) for m in models for k in keys] for a in arms], digits * 2)
        rows = [say('Phương pháp so sánh', 'Baselines')] + [[p.name(a)] + c for a, c in zip(arms, cells)]; rows.insert(len(rows) - 1, say('Phương pháp chính', 'This paper'))
        p.table(title, label, [say('Phương pháp', 'Method')] + ([f'{SHORT[m]} {c}' for m in models for c in col] if not p.tex else col * 2), rows, [(SHORT[m], 5) for m in models])

    main(TWO, say('Bảng 1. Kết quả chính, 5 seed. EOSER, TAPS, TCT, DAEDAL và TLC chạy bằng mã gốc của tác giả, rút token ở T = 0,6 và không cắt top-p. Det, EGI và OpenFirst cắt ở top-p 0,95. SRD luôn lấy token khả dĩ nhất nên chỉ chạy một lần. SVP: khoảng cách nghĩa trung bình giữa hai bản nháp của một yêu cầu mở, cặp nào có bản hỏng thì tính 0 (Bảng 13b)', r'Main results, five seeds. Closed questions: CoverageQA test (95 questions); open requests: Infinity-Chat test (50 prompts). Every method draws eight independent drafts and sends at most 256 (closed) or 512 (open) sequences through the model, except TCT and DAEDAL, which set their own number of steps. The released code of EOSER, TAPS, TCT, DAEDAL and TLC samples at $T{=}0.6$ without a top-$p$ cut; Det, EGI and \ours{} cut at $0.95$; SRD takes the likeliest token, so one run stands for all seeds. Acc: correct drafts (\%). R@8: gold answers found by eight drafts (\%). \#Ans: different correct answers in eight drafts. SVP: mean cosine distance between two drafts of an open request, 0 for a pair with a broken draft. Rep: repeated 4-grams. Bold: highest mean; intervals are in Table~\ref{tab:paired}.'), 'main')
    main(BASES, say('Bảng 2. Hai mô hình Base. Dream Base 5 seed, LLaDA Base 2 seed', r'Base models, few-shot prompt, all constants unchanged. Dream Base: five seeds; LLaDA Base: two seeds.'), 'base')
    arms = ['egi_paper', 'tlc_off32', 'daedal', 'tct', 'srd', 'taps', 'eoser', 'det_post']; rows = []
    for title, f in [(SHORT[m], lambda a, m=m: [D[m]['closed'][a]['acc'], D[m]['closed'][a]['recall'], D[m]['closed'][a]['equal-hit'], D[m]['open'][a]]) for m in TWO] + [(say('Gộp LLaDA và Dream', 'LLaDA and Dream, averaged question by question'), lambda a: N.pooled[a])] + [(SHORT[m], lambda a, m=m: [D[m]['closed'][a]['acc'], D[m]['closed'][a]['recall'], D[m]['closed'][a]['equal-hit'], D[m]['open'][a]]) for m in BASES]:
        rows += [title] + [[p.name(a)] + [p.gap(x, 2 if j < 3 else 3) for j, x in enumerate(f(a))] for a in arms]
    p.table(say('Bảng 3. OpenFirst trừ từng phương pháp, cùng câu', r'\ours{} minus each method on the same questions, with 95\% bootstrap intervals over questions (20{,}000 samples). \#Ans at equal hits compares the number of different correct answers after subsampling both methods to the same number of correct drafts. Bold: the interval leaves out 0.'), 'paired', [say('OpenFirst trừ', r'\ours{} minus'), 'Acc', 'R@8', say('số đáp án ở cùng số lượt đúng', r'\#Ans at equal hits'), 'SVP'], rows)
    rows = []
    for m in TWO:
        rows.append(SHORT[m]); less = {a: R.diff(N.C[m], a, 'openfirst', R.CLOSED) for a in PARTS if a != 'openfirst'}; B = N.broken[m, FIVE[:2]]
        for a in PARTS:
            v = [R.mean(N.C[m], a, k) for k in R.CLOSED]; d = [None, None] if a == 'openfirst' else [R.ci(less[a], 'acc'), R.ci(less[a], 'recall')]; b = B.get(a, (None, None))
            rows.append([PARTS[a][p.tex], *(p.num(x) for x in v), p.num(N.first[m, a], 1), *(p.gap(x) for x in d), p.num(b[0], 1), p.gap(b[1], 1)])
    p.table(say('Bảng 4. Bỏ từng phần. Câu hỏi đóng 5 seed, văn bản mở 2 seed (bản T = 4 không tự chấm chỉ chạy với câu hỏi đóng). Bản T = 1 và T = 0,6 không tốn lượt chạy để tự chấm nên canvas dài hơn: 62 và 64 ô, các bản khác thường 46', rf'Removing the parts of \ours{{}}. Closed questions: five seeds; First tokens: different first tokens in eight drafts; broken drafts: Infinity-Chat test, two seeds, share of drafts that are empty, a refusal or repetitive. Differences are variant minus full method, with 95\% intervals over questions. The variants with $T{{=}}1$ and $T{{=}}0.6$ pay for no check and write on 62 and 64 positions, the others mostly on 46. The variant with $T{{=}}4$ and no check was not run on open requests, where it equals the full method on {N.unchecked["llada"]} (LLaDA) and {N.unchecked["dream"]} (Dream) of the 50 prompts.'), 'ablation',
            [say('Bản', 'Variant'), 'Acc', 'R@8', say('số đáp án', r'\#Ans'), say('số token đầu khác nhau', 'First tokens'), say('Acc so với bản đầy đủ', r'$\Delta$Acc'), say('R@8 so với bản đầy đủ', r'$\Delta$R@8'), say('bản nháp hỏng, %', r'Broken (\%)'), say('hỏng so với bản đầy đủ', r'$\Delta$Broken')], rows)
    steps = [('det_post', None, say('Det: token đầu viết gần cuối, T = 0,6', r'Confidence order (Det), $T{=}0.6$')), ('lead', 'det_post', say('viết token đầu trước, T = 0,6', r'First token first, $T{=}0.6$')), ('beta0', 'lead', say('viết token đầu trước, T = 4', r'First token first, $T{=}4$')), ('openfirst', 'beta0', say('viết token đầu trước, T = 4, có tự chấm (OpenFirst)', r'First token first, $T{=}4$, with the check (\ours)'))]; rows = []
    for m in TWO:
        rows.append(SHORT[m])
        for a, before, label in steps:
            d = [None, None] if before is None else [R.ci(R.diff(N.C[m], a, before, R.CLOSED), k) for k in ('acc', 'groups')]; rows.append([label, p.num(R.mean(N.C[m], a, 'acc')), p.gap(d[0]), p.num(R.mean(N.C[m], a, 'groups')), p.gap(d[1])])
    p.table(say('Bảng 4b. Từ Det tới OpenFirst, từng bước', r'From confidence order to \ours{}, step by step (CoverageQA test, five seeds): the order of writing, the temperature of the first token, the check. Acc: correct drafts (\%); \#Ans: different correct answers in eight drafts. The last three rows write the first 16 tokens from left to right; the first two keep the full canvas and all 32 steps, the others have the shorter canvas of \ours{}. Changes are against the row above, with 95\% bootstrap intervals over questions.'), 'factors', [say('Bộ giải mã', 'Decoder'), 'Acc', say('Acc so với dòng trên', r'$\Delta$Acc'), say('số đáp án', r'\#Ans'), say('số đáp án so với dòng trên', r'$\Delta$\#Ans')], rows)
    three = [f'{SHORT[m]} {c}' if not p.tex else c for m in TWO for c in ('Acc', 'R@8', say('số đáp án', r'\#Ans'))]
    p.table(say('Bảng 5a. Ép bước viết token đầu. Luật của mọi token giữ nguyên, 2 seed', r'Confidence order (Det) with every token law unchanged; only the step in which the first token is written is set by hand (of 32 steps). Two seeds.'), 'when', [say('bước viết token đầu', 'Step of the first token')] + three, [[str(s)] + [p.num(D[m]['when'][f'when{s}'][k]) for m in TWO for k in R.CLOSED] for s in (1, 4, 8, 16, 24, 32)], [(SHORT[m], 3) for m in TWO])
    rows = []
    for m in TWO:
        U = {'lead': N.C[m]['lead'], **{a: q for a, q in N.T.units(m, 'covtest', FIVE[:2]).items() if a.startswith('hot')}}; rows.append(SHORT[m])
        for a, label in [('lead', say('không ô nào', 'none'))] + [(f'hot{j}', str(j + 1)) for j in range(4)]:
            v, d = [R.mean(U, a, k) for k in R.CLOSED], [None, None] if a == 'lead' else [D[m]['hot'][a][k] for k in ('acc', 'groups')]; assert d[0] is None or abs(d[1][0] - v[2] + R.mean(U, 'lead', 'groups')) < 1e-9
            rows.append([label, p.num(v[0]), p.gap(d[0]), p.num(v[1]), p.num(v[2]), p.gap(d[1])])
    p.table(say('Bảng 5b. Nhiệt độ 4 ở đúng một ô. CoverageQA test, chỉ làm phẳng tám token khả dĩ nhất của ô đó. Dòng đầu là bản đối chiếu: viết token đầu trước, mọi ô giữ T = 0,6 (5 seed; bốn dòng còn lại 2 seed)', r'Temperature 4 at exactly one position (its eight likeliest tokens), CoverageQA test. The first row of each model writes the first token first and keeps the usual temperature everywhere (five seeds; the other rows two); the differences are against it. Only the first position raises the number of different correct answers.'), 'hot', [say('ô có nhiệt độ 4', 'Position with $T=4$'), 'Acc', say('Acc so với dòng đầu', r'$\Delta$Acc'), 'R@8', say('số đáp án', r'\#Ans'), say('số đáp án so với dòng đầu', r'$\Delta$\#Ans')], rows)
    order = ['openfirst', 'of_p1', 'of_p5', 'of_h2', 'of_h8', None, 'det_post', 'det_post~t09', 'det_post~t12', 'det_post~t15', 'det_post~s64', None, 'egi_paper', 'egi_i15', 'egi_i30', 'egi_paper~s64', None, 'tlc_off32', 'tlc_off32~t09', 'tlc_off32~t12', 'tlc_off32~t15', 'tlc_off32~s64']
    own = {'of_p1': 'β = 1', 'of_p5': 'β = 5', 'of_h2': 'T = 2', 'of_h8': 'T = 8'}; en = {**{a: rf"\ours, ${v.replace(' = ', '{=}').replace('β', chr(92) + 'beta')}$" for a, v in own.items()}, 'egi_i15': 'EGI, initial temperature 1.5', 'egi_i30': 'EGI, initial temperature 3', 't09': '$T=0.9$', 't12': '$T=1.2$', 't15': '$T=1.5$', 's64': '64 steps (twice the budget)'}
    label = lambda a: (p.name(a) if '~' not in a else f"{p.name(a.split('~')[0]).split(' (')[0]}, {en[a.split('~')[1]]}") if a in NAME or a in R.BASE or '~' in a else en[a]
    p.table(say('Bảng 6. Đổi nhiệt độ hoặc gấp đôi số bước', r'Other settings, CoverageQA test: temperature of the baselines, twice the number of steps (512 sequences, twice the budget of \ours), and other constants of \ours. The settings of the paper were fixed before; nothing was chosen from this table.'), 'trade', [say('Bản', 'Setting')] + three, [[say(f'OpenFirst, {own[a]}' if a in own else R.name(a), label(a))] + [p.num(D[m]['trade'].get(a, {}).get(k)) for m in TWO for k in R.CLOSED] for a in order if a], [(SHORT[m], 3) for m in TWO])
    rows = []
    for a, b in (('dream', 'qwen'), ('dream_base', 'qwen_base'), ('llada', 'llama'), ('llada_base', 'llama_base')):
        A, B, both = N.T.units(a, 'covtest'), N.T.units(b, 'covtest'), ('ar06', 'ar10'); rows.append(say(f'{SHORT[a]} và {R.MODEL[b]}', f'{SHORT[a]} and {R.MODEL[b]}'))
        rows += [[f"{R.MODEL[b]}, {say(R.name(t), '$T=' + dict(ar06='0.6', ar10='1.0')[t] + '$')}", *(p.num(R.mean(B, t, k)) for k in R.CLOSED), p.num(None), p.num(None)] for t in both]
        for d in ('det_post', 'openfirst'):
            x = [R.ci(R.diff({'d': A[d], 'l': B[t]}, 'd', 'l', R.CLOSED, R.equal), 'equal-hit') for t in both]; assert d == 'openfirst' or np.allclose(x, [D['left'][f'{a}|{b}|{t}']['equal-hit'] for t in both])
            rows.append([f'{SHORT[a]}, {p.name(d)}', *(p.num(R.mean(A, d, k)) for k in R.CLOSED), *map(p.gap, x)])
    p.table(say('Bảng 7. Mô hình khuếch tán so với mô hình viết từ trái sang phải. CoverageQA test, từng cặp cùng cỡ. Hai cột cuối: số đáp án khác nhau hơn kém mô hình viết từ trái sang phải bao nhiêu khi lấy cùng số bản đúng', r'Diffusion models against left-to-right models of the same size (CoverageQA test). Last two columns: \#Ans at equal hits, minus that of the left-to-right model at $T=0.6$ and at $T=1$.'), 'left', [say('Mô hình, cách sinh', 'Model, decoder'), 'Acc', 'R@8', say('số đáp án', r'\#Ans'), say('cùng số bản đúng, so với T = 0,6', r'Equal hits, vs.\ $T=0.6$'), say('so với T = 1,0', r'vs.\ $T=1$')], rows)
    sizes = (1, 2, 4, 8, 16, 24, 40); rows = []
    for m in TWO:
        rows += [SHORT[m]] + [[p.name(a)] + [p.num(x, 1) for x in D[m]['curve'][a]] for a in ('openfirst', 'egi_paper', 'tlc_off32', 'daedal', 'det_post')]
    p.table(say('Bảng 8. Recall khi lấy K bản nháp. CoverageQA test, tính trên mọi cách chọn K trong 40 bản nháp của mỗi câu, nên cột K=8 hơi khác Bảng 1', r'Recall@$K$ for $K$ independent drafts (CoverageQA test), averaged over all ways to choose $K$ of the 40 drafts of a question, so the column $K=8$ differs slightly from Table~\ref{tab:main}.'), 'curve', [say('Phương pháp', 'Method')] + [f'K={k}' if not p.tex else f'$K={k}$' for k in sizes], rows)
    G = collections.defaultdict(list); [G[r['model'], r['data'], r['arm']].append((r['seconds'], r['cost']['calls'], r['cost']['sequences'])) for r in N.timing]; rows = []
    for a in ['openfirst', 'det_post', 'egi_paper', 'tlc_off32', 'daedal', 'tct', 'taps', 'eoser', 'srd']:
        rows.append([p.name(a)] + [p.num(f, k) for m in TWO for d in ('dev50', 'infchat') for v in [G[m, d, a]] for f, k in ((np.median([x[0] for x in v]), 1), (np.mean([x[2] for x in v]), 0))])
    p.table(say('Bảng 9. Chi phí cho tám bản nháp. Mỗi phương pháp chạy một mình trên card B200, 12 câu ngắn và 4 yêu cầu mở của tập dev; giây là trung vị, chuỗi là trung bình', r'Cost of eight drafts, one method at a time on one B200: median seconds and mean number of sequences sent through the model (12 closed and 4 open development requests).'), 'cost', [say('Phương pháp', 'Method')] + (['s', 'seq.'] * 4 if p.tex else [f'{SHORT[m]} {d}, {x}' for m in TWO for d in ('câu ngắn', 'văn bản mở') for x in ('giây', 'chuỗi')]), rows, [(f'{SHORT[m]}, {d}', 2) for m in TWO for d in ('closed', 'open')])
    if not p.tex:
        calls = lambda m, a: np.mean([r['cost']['calls'] for r in N.T.R[m, 'covtest'] if r['arm'] == a and 'calls' in (r.get('cost') or {})]); slow = ' và '.join(f"{p.num(max(x[0] for x in G[m, 'dev50', 'openfirst']), 0)} giây ({SHORT[m]})" for m in TWO)
        p.out += [f"Lượt đo đầu tiên của OpenFirst sau khi nạp mô hình mất {slow} để khởi động, nên bảng dùng trung vị. Số lượt gọi mô hình cho một câu CoverageQA: " + '; '.join(f"{SHORT[m]} OpenFirst {p.num(calls(m, 'openfirst'), 1)}, Det {p.num(calls(m, 'det_post'), 1)}" for m in TWO) + '.', '']
    p.table(say('Bảng 10. 24 câu ngắn của partner. Tỉ lệ bản nháp đúng độ dài và khuôn dạng được yêu cầu (cần ≥ 0,85) và lặp 4-gram (cần < 0,02), 2 seed', r'Short requests: 24 prompts (one-line titles, one-sentence answers, single entities, numbers, lists of three), two seeds. Compliance: share of drafts that keep the requested length and format and, where only one answer is possible, give it. The levels fixed before the run are .85 or more for compliance and less than .02 for repeated 4-grams (Rep).'), 'short',
            [say('Phương pháp', 'Method')] + ([f'{SHORT[m]}, {c}' for m in TWO for c in ('tuân thủ', 'lặp')] if not p.tex else ['Compliance', 'Rep'] * 2), [[p.name(a)] + [p.num(D[m]['short'][a][j], 3) for m in TWO for j in (0, 1)] for a in ['openfirst'] + RIVALS], [(SHORT[m], 2) for m in TWO])
    crit = [('T1 Acc cao nhất', 'T1 highest Acc'), ('T2 Recall@8 cao nhất', 'T2 highest R@8'), ('T3 SVP cao nhất', 'T3 highest SVP'), ('T4 Recall@8 hơn EGI, M3 và Det, cận dưới > 0', 'T4 R@8 above EGI, the earlier variant and Det, lower end $>0$'), ('T5 Acc không kém Det quá 3 điểm, cận dưới', 'T5 Acc at most 3 points below Det, lower end'), ('T6 lặp dưới 0,02', 'T6 Rep below .02'), ('T7 ở cùng số lượt đúng, nhiều đáp án hơn M3 và Det, cận dưới > 0', r'T7 \#Ans at equal hits above the earlier variant and Det, lower end $>0$')]; mark = lambda ok: say('đạt' if ok else '**không**', 'yes' if ok else r'\textbf{no}')
    seeds = lambda k: say(f'{k} seed', {2: 'two seeds', 5: 'five seeds'}[k])
    first = json.loads(Path('results/official_baselines_b200/phase_c/official_baselines_summary.json').read_text())['models']; srd, then = 100 * first['dream']['official_srd']['cov_acc'], R.mean(N.T.units('dream', 'covtest', FIVE[:2]), 'openfirst', 'acc')
    assert not LOCKED['dream'][0] and then < srd and all(D[m]['means']['openfirst'][k] > max(s * v[j] for v in first[m].values()) for m in TWO for k, j, s in (('acc', 'cov_acc', 100), ('recall', 'cov_recall', 100), ('svp', 'inf_svp', 1))), 'the note of this table says so'
    p.table(say(f'Bảng 11. Tiêu chí khoá trước. Giữ nguyên câu chữ lúc khoá; M3 là một bản chạy thử, không phải baseline của bài. Hai cột LLaDA và Dream 2 seed so với các số baseline có lúc đó, gồm cả số của partner: trên Dream, SRD của partner được Acc {p.num(srd)}, cao hơn {p.num(then)} của OpenFirst, nên T1 không đạt. Các cột khác so với baseline mình chạy lại; tính cả số của partner thì T1 tới T3 của LLaDA và Dream 5 seed vẫn đạt', rf'Criteria fixed before the test run. The earlier variant is a decoder of ours that was tried before \ours{{}} and is in no other table. Highest: highest mean among all methods; lower end: of the 95\% interval. The two-seed columns of LLaDA and Dream use the baseline numbers available at that time, the first run in Table~\ref{{tab:phasec}} included: on Dream, SRD reached an Acc of {p.num(srd)} there, above the {p.num(then)} of \ours{{}}, so T1 does not hold. The other columns use the runs of Tables~\ref{{tab:main}} and~\ref{{tab:base}}; with the first run counted as well, T1 to T3 still hold with five seeds on LLaDA and Dream.'), 'criteria', [say('Tiêu chí', 'Criterion')] + [f'{SHORT[m]}{say(" ", ", ")}{seeds(k)}' for m in TWO for k in (2, 5)] + [f'{SHORT[m]}{say(" ", ", ")}{seeds(k)}' for m, k in zip(BASES, (5, 2))],
            [[c[p.tex], *(mark(x) for m in TWO for x in (LOCKED[m][j], list(D[m]['criteria'].values())[j])), *(mark(list(D[m]['criteria'].values())[j]) for m in BASES)] for j, c in enumerate(crit)])
    ours = lambda m: D[m]['trade']['openfirst']; beaten = lambda m, pick: not any(v['acc'] >= ours(m)['acc'] and v['recall'] >= ours(m)['recall'] for a, v in D[m]['trade'].items() if pick(a)); gain = lambda x: f"{p.gap(x)}, {mark(x[1] > 0)}"
    p.table(say('Bảng 12. Các kiểm tra khoá trước khác của lượt B200', r'Other checks fixed before the second run (three more seeds and the interventions), with the measured difference and whether the check holds.'), 'checks', [say('Kiểm tra', 'Check')] + [SHORT[m] for m in TWO], [
        [say('Recall@8 khi viết token đầu ở bước 1 trừ khi viết ở bước 32, cận dưới > 0', 'R@8 with the first token written at step 1 minus at step 32, lower end $>0$')] + [gain(D[m]['when1-when32']['recall']) for m in TWO],
        *([say(f'Số đáp án khi đặt nhiệt độ 4 ở ô 1 trừ khi đặt ở ô {j}, cận dưới > 0', rf'\#Ans with $T{{=}}4$ at position 1 minus at position {j}, lower end $>0$')] + [gain(list(D[m]['hot0-other'].values())[j - 2]) for m in TWO] for j in (2, 3, 4)),
        [say('Không baseline nào, ở nhiệt độ nào, có cả Acc lẫn Recall@8 bằng hoặc hơn OpenFirst', r'No baseline, at any temperature, reaches both the Acc and the R@8 of \ours')] + [mark(beaten(m, lambda a: '~t' in a or a.startswith('egi_i') or a in RIVALS + TRIALS)) for m in TWO],
        [say('Như trên, với baseline được gấp đôi số bước (chỉ mô tả)', 'The same when the baselines get twice the number of steps (descriptive)')] + [say('đúng', 'yes') if beaten(m, lambda a: a.endswith('~s64')) else say('**sai**', r'\textbf{no}') for m in TWO],
        [say('Câu ngắn: tuân thủ ≥ 0,85 và lặp < 0,02', r'Short requests: compliance $\ge .85$ and Rep $<.02$')] + [f"{p.num(D[m]['short']['openfirst'][0], 3)}, {mark(D[m]['short']['openfirst'][0] >= .85 and D[m]['short']['openfirst'][1] < .02)}" for m in TWO]])


GUIDE = [('OpenFirst so với mọi baseline', '1 3 15 26'), ('Hai mô hình Base', '2 21'), ('Bỏ hoặc thêm từng phần', '4 4b 21 22'), ('Vì sao là token đầu', '5a 5b 18 19 20'), ('Danh sách token đầu, tự chấm, và đoán trước kết quả', '16 17'), ('Văn bản mở, SVP và chất lượng', '13 13b 14 22 25'), ('Lấy thêm bản nháp', '8 23 24 27'), ('Mô hình viết từ trái sang phải', '7 25'), ('Câu có ít hay nhiều đáp án chuẩn', '35a 35b'),
         ('Hằng số chọn thế nào', '29 30 31 32'), ('Nhiệt độ khác, gấp đôi số bước', '6'), ('Chi phí', '9 28'), ('Câu ngắn và các tiêu chí khoá trước', '10 11 12'), ('Thí nghiệm của partner', '33 34')]


def guide(p):
    """which table answers which question, with links to the headings"""
    listed = {n for _, k in GUIDE for n in k.split()}; assert listed == set(p.toc), listed ^ set(p.toc)
    return ['| Muốn xem | Bảng |', '|---|---|'] + [f"| {q} | {', '.join(f'[{n}](#{p.toc[n]})' for n in k.split())} |" for q, k in GUIDE] + ['']


def run(merged, b200, out):
    from experiments.reach_dev.pool.lfcode.figures_5seeds import draw_all
    from experiments.reach_dev.pool.lfcode.rest_tables import Rest, write_rest
    Path(out).mkdir(parents=True, exist_ok=True)
    N = Numbers(merged, b200); X = Rest(N, Path(merged).resolve().parents[1]); vi, en = Page(0), Page(1); draw_all(N, X, out)
    for p in (vi, en): write(p, N); write_rest(p, X)
    vi.out = guide(vi) + vi.out
    head = ['% generated by five_seeds.py; needs \\usepackage{booktabs,adjustbox}', r'\newcommand{\ours}{\textsc{OpenFirst}}', '']
    (Path(out) / 'tables_5seeds.md').write_text('\n'.join(vi.out)); (Path(out) / 'paper_tables_5seeds.tex').write_text('\n'.join(head + en.out)); print(len(vi.out), 'lines', len(en.out))


if __name__ == '__main__':
    run(*sys.argv[1:])
