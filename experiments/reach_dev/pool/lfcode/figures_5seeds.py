"""The figures of the paper besides the method figure, drawn from the same numbers as the tables. English labels, PNG and PDF. five_seeds.run calls draw_all.
One meaning per color everywhere: blue is OpenFirst, gray is a baseline, dark is the usual decoder (Det). Two colors stand for the two models where OpenFirst is not shown.
Sizes are in inches at the width of a two-column page (7.6 inches here, 6.3 in print), so the smallest text prints at about 7 points."""
from pathlib import Path
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from experiments.reach_dev.pool.lfcode.five_seeds import BASES, RIVALS, TWO
from experiments.reach_dev.pool.lfcode.night_figures import INK, MUTED, plt
from experiments.reach_dev.pool.lfcode.paper_figures import spread

BLUE, GRAY, PALE, EDGE, CARD, SKY, LINE = '#257de0', '#9aa1a9', '#c3c9d0', '#dfe4ea', '#f6f8fa', '#eef5fd', '#e2e6eb'
MODEL = {'llada': ('LLaDA Instruct', '#00897b', 'o'), 'dream': ('Dream Instruct', '#d1700f', 's'), 'dream_base': ('Dream Base', '#6a4fc4', 'D'), 'llada_base': ('LLaDA Base', '#b03a86', '^')}
SHORT = {'openfirst': 'OpenFirst', 'det_post': 'Det', 'eoser': 'EOSER', 'srd': 'SRD', 'taps': 'TAPS', 'tct': 'TCT', 'daedal': 'DAEDAL', 'tlc_off32': 'TLC', 'egi_paper': 'EGI'}
FONT = {'font.family': ['Arial', 'Helvetica', 'DejaVu Sans'], 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold', 'pdf.fonttype': 42}
ANSWERS = 'Different correct answers in 8 drafts'
CLEAR = dict(fc=CARD, ec='none', pad=1.2)  # behind a label that would sit on a grid line


class Sheet:
    """a white page measured in inches, with rounded cards on it"""
    def __init__(self, w, h): self.w, self.h, self.fig = w, h, plt.figure(figsize=(w, h))

    def box(self, x, y, w, h, face=CARD, edge=EDGE, lw=1., r=.08, z=0):
        self.fig.add_artist(FancyBboxPatch((x / self.w, y / self.h), w / self.w, h / self.h, boxstyle=f'round,pad=0,rounding_size={r / self.w}', mutation_aspect=self.w / self.h, fc=face, ec=edge, lw=lw, transform=self.fig.transFigure, zorder=z))

    def text(self, x, y, s, size=9, color=INK, **k): return self.fig.text(x / self.w, y / self.h, s, fontsize=size, color=color, **{'va': 'center', 'zorder': 3, **k})

    def card(self, x, y, w, h, title, sub='', left=.42, right=.14, low=.42, head=.56, ours=False, small=8.8):
        """a card with a title, a line under it, and axes in the rest"""
        self.box(x, y, w, h, *((SKY, BLUE, 1.5) if ours else ()))
        self.text(x + .13, y + h - .2, title, 10.5, fontweight='bold'); self.text(x + .13, y + h - .4, sub, small, MUTED)
        ax = self.fig.add_axes(((x + left) / self.w, (y + low) / self.h, (w - left - right) / self.w, (h - low - head) / self.h)); ax.set_facecolor('none'); ax.spines[:].set_visible(False)
        ax.grid(True, color=LINE, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0, labelsize=8.5, colors=MUTED, pad=3); ax.xaxis.label.set(fontsize=9, color=MUTED); ax.yaxis.label.set(fontsize=9, color=MUTED); return ax

    def key(self, x, y, items, gap=.2):
        """marks with their names in one row; returns nothing, stops at no edge"""
        r = self.fig.canvas.get_renderer()
        for style, name in items:
            self.fig.add_artist(plt.Line2D([x / self.w], [y / self.h], ls='', transform=self.fig.transFigure, **{'marker': 'o', 'ms': 7, 'mec': 'white', **style})); t = self.text(x + .1, y - .005, name, 8.8, MUTED); x = t.get_window_extent(r).x1 / self.fig.dpi + gap


def dot(ax, x, y, strong=False, color=None, ms=None, **k): ax.plot(x, y, **{'ls': '', 'marker': 'o', 'ms': ms or (11 if strong else 7.5), 'color': color or (BLUE if strong else GRAY), 'mec': 'white', 'mew': 1.3, 'zorder': 5 if strong else 3, **k})


def save(fig, out, name):
    for e in ('png', 'pdf'): fig.savefig(Path(out) / f'{name}.{e}', facecolor='white', dpi=220, **({'metadata': {'CreationDate': None}} if e == 'pdf' else {}))
    plt.close(fig)


def note(ax, s, at, dx, dy, ha='center', size=9, color=MUTED, bold=False, **k): ax.annotate(s, at, (dx, dy), textcoords='offset points', ha=ha, va='center', fontsize=size, color=color, fontweight='bold' if bold else 'normal', zorder=6, **k)


def arrow(ax, a, b, color, lw=1.8, shrink=(5, 7), **k): ax.annotate('', b, a, arrowprops=dict(arrowstyle='-|>', color=color, lw=lw, shrinkA=shrink[0], shrinkB=shrink[1], mutation_scale=12, **k), zorder=4)


def labels(todo):
    """names at the nearest free place, after the axes have their final size"""
    for ax, points in todo:
        spread(points, ax)
        [t.set_color(BLUE) for t in ax.texts if t.get_text() == 'OpenFirst']


def teaser(N, X, out):
    """one test question, eight drafts of the usual decoder and of OpenFirst, with the averages over the whole test set"""
    m, q, seed = 'dream', 'covqa_014', 404; tile = {'Iron': ('Fe', 26, '#66727f'), 'Nickel': ('Ni', 28, '#1f8a5b'), 'Titanium': ('Ti', 22, '#6a4fc4'), 'Manganese': ('Mn', 25, '#b03a86'), 'Copper': ('Cu', 29, '#b8651b')}
    said = {a: next(r['texts'] for r in N.T.R[m, 'covtest'] if r['id'] == q and r['arm'] == a and r['seed'] == seed) for a in ('det_post', 'openfirst')}; ask = X.gold[q]['question'].split('. ')[0] + '.'
    s = Sheet(7.6, 2.75); s.text(.08, 2.58, f'“{ask}”', 10.5, style='italic'); s.text(7.52, 2.58, MODEL[m][0], 9, MUTED, ha='right'); s.text(1.36, 2.27, 'eight independent drafts', 8.8, MUTED); s.text(6.55, 2.27, 'average of 95 questions', 8.8, MUTED, ha='center')
    for y, a, name, sub in ((1.17, 'det_post', 'Usual decoder', 'confidence order'), (.08, 'openfirst', 'OpenFirst', 'this paper')):
        ours = a == 'openfirst'; s.box(.05, y, 7.5, .98, *((SKY, BLUE, 1.6) if ours else ())); s.text(.2, y + .59, name, 11, BLUE if ours else INK, fontweight='bold'); s.text(.2, y + .37, sub, 8.8, MUTED)
        for k, t in enumerate(said[a]):
            sym, num, c = tile[t]; x = 1.36 + k * .545; s.box(x, y + .18, .50, .62, c, c, 0, .05, 2); s.text(x + .04, y + .72, num, 5.5, 'white', ha='left'); s.text(x + .25, y + .52, sym, 13, 'white', ha='center', fontweight='bold'); s.text(x + .25, y + .28, t, 6.4, 'white', ha='center')
        v = N.D[m]['means'][a]
        for x, big, small in ((6.12, f"{v['acc']:.0f}%", 'correct'), (6.98, f"{v['groups']:.1f}", 'different correct\nanswers')): s.text(x, y + .62, big, 17, BLUE if ours else INK, fontweight='bold', ha='center'); s.text(x, y + .28, small, 8, MUTED, ha='center', linespacing=1.05)
    save(s.fig, out, 'fig_teaser')


def story(N, X, out):
    """accuracy against the number of different correct answers on four models, with an arrow from Det to OpenFirst"""
    s, x = Sheet(7.6, 2.9), .05
    for k, m in enumerate(TWO + BASES):
        at = {a: np.array([N.D[m]['means'][a]['acc'], N.D[m]['means'][a]['groups']]) for a in RIVALS + ['openfirst']}; a, b = at['det_post'], at['openfirst']; w = 1.75 + .26 * (k == 0)
        ax = s.card(x, .34, w, 2.51, MODEL[m][0], f'answers ×{b[1] / a[1]:.1f}, accuracy {b[0] - a[0]:+.1f}', left=.3 + .26 * (k == 0), right=.1, low=.42, head=.55, small=8.1); x += w + .08
        ax.set_xlim(44, 72); ax.set_ylim(.4, 3.1); ax.set_xticks([50, 60, 70]); ax.set_yticks([1, 2, 3]); ax.set_xlabel('Accuracy (%)', labelpad=2); ax.set_ylabel('Different correct answers' if k == 0 else '', labelpad=3)
        for i, p in at.items(): dot(ax, *p, i == 'openfirst', INK if i == 'det_post' else None, None if i == 'openfirst' else 6.5)
        arrow(ax, a, b, BLUE)
        for i, (name, c, bold) in {'openfirst': ('OpenFirst', BLUE, 1), 'det_post': ('Det', INK, 1), 'egi_paper': ('EGI', MUTED, 0), 'daedal': ('DAEDAL', MUTED, 0)}.items(): note(ax, name, at[i], *NEAR[m][i], size=9 if bold else 8.4, color=c, bold=bold)
    s.key(.2, .16, [(dict(color=INK), 'usual decoder (Det)'), (dict(color=BLUE, ms=9), 'OpenFirst'), (dict(color=GRAY), 'published baselines')]); save(s.fig, out, 'fig_story')


NEAR = {'llada': dict(openfirst=(0, 13), det_post=(-7, -3, 'right'), egi_paper=(0, 10), daedal=(7, 3, 'left')), 'dream': dict(openfirst=(8, 13, 'right'), det_post=(0, -11), egi_paper=(2, 10), daedal=(2, -11)),
        'dream_base': dict(openfirst=(0, 13), det_post=(6, 5, 'left'), egi_paper=(-7, 3, 'right'), daedal=(-12, -3, 'right')), 'llada_base': dict(openfirst=(-9, 0, 'right'), det_post=(-7, -2, 'right'), egi_paper=(7, 4, 'left'), daedal=(3, -10))}  # where each name sits, in points from its mark


def plane(N, X, out):
    """accuracy against Recall@8; the shaded corner is where a method would be better than OpenFirst on both"""
    s, todo = Sheet(7.6, 3.4), []
    for k, m in enumerate(TWO):
        at = {a: (N.D[m]['means'][a]['acc'], N.D[m]['means'][a]['recall']) for a in RIVALS + ['openfirst']}; ax = s.card(.05 + k * 3.79, .05, 3.71, 3.3, MODEL[m][0], 'CoverageQA test, 95 questions, mean of five seeds', left=.5, right=.12); U, V = zip(*at.values()); dx, dy = max(U) - min(U), max(V) - min(V); o = at['openfirst']
        assert not any(p[0] >= o[0] and p[1] >= o[1] for a, p in at.items() if a != 'openfirst'); ax.set_xlim(min(U) - .08 * dx, max(U) + .40 * dx); ax.set_ylim(min(V) - .12 * dy, max(V) + .24 * dy); ax.add_patch(Rectangle(o, 99, 99, fc=BLUE, alpha=.10, lw=0, zorder=1)); ax.set_xlabel('Accuracy (%)', labelpad=2); ax.set_ylabel('Recall@8 (%)', labelpad=3)
        ax.text((o[0] + ax.get_xlim()[1]) / 2, (o[1] + ax.get_ylim()[1]) / 2, 'better on both:\nno method', fontsize=8.2, color=BLUE, ha='center', va='center', linespacing=1.2)
        for a, p in at.items(): dot(ax, *p, a == 'openfirst', INK if a == 'det_post' else None)
        todo.append((ax, [(*p, SHORT[a], int(a == 'openfirst')) for a, p in at.items()]))
    s.fig.canvas.draw(); labels(todo); save(s.fig, out, 'fig_plane_5seeds')


def path(N, X, out):
    """from Det to OpenFirst, step by step: what each part does to accuracy and to diversity"""
    s = Sheet(7.6, 3.3)
    for k, m in enumerate(TWO):
        P = [np.array(value(N, m, a)) for a in ('det_post', 'lead', 'beta0', 'openfirst')]; ax = s.card(.05 + k * 3.79, .05, 3.71, 3.2, MODEL[m][0], 'CoverageQA test, five seeds', left=.5, right=.12)
        ax.set_xlim(43, 76); ax.set_ylim(.7, 3.1); ax.set_xticks([45, 50, 55, 60, 65, 70, 75]); ax.set_yticks([1, 1.5, 2, 2.5, 3]); ax.set_xlabel('Accuracy (%)', labelpad=2); ax.set_ylabel(ANSWERS, labelpad=3)
        for a, b, c in zip(P, P[1:], ('#7b848e', '#7b848e', BLUE)): arrow(ax, a, b, c, 2.4 if c == BLUE else 1.8)
        for i, p in enumerate(P): dot(ax, *p, i == 3, (INK, '#7b848e', '#7b848e', None)[i], None if i == 3 else 8)
        note(ax, 'Det', P[0], *PLACE[m][0], size=9.5, color=INK, bold=True); note(ax, 'OpenFirst', P[3], *PLACE[m][3], size=9.5, color=BLUE, bold=True)
        for i, words in enumerate(('the first token\nis written first', 'its temperature\ngoes to 4', 'the check\nis added')): note(ax, words, P[i] + PLACE[m][4 + i][0] * (P[i + 1] - P[i]), *PLACE[m][4 + i][1:], color=BLUE if i == 2 else MUTED, linespacing=1.15)
    save(s.fig, out, 'fig_path')


PLACE = {'llada': ((-8, -5, 'right'), None, None, (10, -4, 'left'), (.5, 9, -2, 'left'), (.5, -8, -9, 'right'), (.5, 9, 9, 'left')), 'dream': ((-1, -12, 'center'), None, None, (10, 3, 'left'), (.5, 4, -14, 'left'), (.42, -9, -8, 'right'), (.5, 9, 10, 'left'))}  # names of the marks, then for each arrow how far along it the words sit


def value(N, m, a): v = N.D[m]['means'].get(a) or {k: float(np.mean([np.mean([x[k] for x in u]) for u in N.T.units(m, 'covtest')[a].values()])) for k in ('acc', 'groups')}; return v['acc'], v['groups']


def first(N, X, out):
    """two interventions on Det: in which step the first token is written, and at which position the temperature is raised"""
    s = Sheet(7.6, 3.0); ax = s.card(.05, .05, 4.05, 2.9, 'When the first token is written', 'every token keeps its usual distribution', left=.5, right=.62); steps = [1, 4, 8, 16, 24, 32]
    ax.axvspan(30.4, 33, color='#e9edf1', zorder=0, lw=0); ax.text(29.8, .89, 'Det writes it here', fontsize=8.8, color=MUTED, ha='right', va='center', bbox=CLEAR)
    for m in TWO: _, c, mark = MODEL[m]; y = [N.D[m]['when'][f'when{k}']['groups'] for k in steps]; ax.plot(steps, y, color=c, lw=2, zorder=3); dot(ax, steps, y, color=c, marker=mark, ms=7); ax.text(33.6, y[-1] + (.035 if m == 'llada' else -.035), MODEL[m][0].split()[0], fontsize=9, color=INK, va='center')
    ax.set_xlim(-.5, 33); ax.set_ylim(.7, 1.75); ax.set_xticks(steps); ax.set_yticks([.8, 1, 1.2, 1.4, 1.6]); ax.set_xlabel('Step that writes the first token (of 32)', labelpad=2); ax.set_ylabel('Different correct answers', labelpad=3)
    ax = s.card(4.18, .05, 3.37, 2.9, 'Where temperature 4 is applied', 'one position at a time, all others unchanged', left=.5, right=.12); ax.axhline(0, color='#aab1b9', lw=1, zorder=1)
    for m, dx in zip(TWO, (-.11, .11)):
        _, c, mark = MODEL[m]; v = np.array([N.D[m]['hot'][f'hot{k}']['groups'] for k in range(4)]); x = np.arange(1, 5) + dx; ax.vlines(x, v[:, 1], v[:, 2], color=c, lw=2, zorder=3); dot(ax, x, v[:, 0], color=c, marker=mark, ms=7.5)
    ax.set_xlim(.5, 4.5); ax.set_ylim(-.3, 1.25); ax.set_xticks([1, 2, 3, 4]); ax.set_yticks([0, .5, 1], ['0', '+0.5', '+1']); ax.set_xlabel('Position in the draft', labelpad=2); ax.set_ylabel('Change in correct answers', labelpad=3); ax.grid(axis='x', visible=False)
    s.key(5.75, 2.03, [(dict(color=MODEL[m][1], marker=MODEL[m][2]), MODEL[m][0].split()[0]) for m in TWO], gap=.22); save(s.fig, out, 'fig_first_token')


def laws(N, X, out):
    """what the list of first tokens predicts against what eight real drafts gave"""
    s, G = Sheet(7.6, 3.55), {'acc': [], 'groups': []}; checked = lambda a: a.startswith('of_') or a == 'openfirst'
    for m in TWO + BASES:
        for a in X.said[m]:
            if a in X.C2[m]:
                for k, v in X.against(m, a, X.C2[m]).items(): G[k].append((m, a, v[0], v[1]))
    for j, (k, title, lim, ticks, gap) in enumerate((('acc', 'Accuracy (%)', (38, 80), (40, 50, 60, 70, 80), '{:.1f} points'), ('groups', ANSWERS, (1.1, 3.5), (1.5, 2, 2.5, 3), '{:.2f} answers'))):
        off = np.mean([abs(said - real[0]) for _, _, said, real in G[k]]); ax = s.card(.05 + j * 3.79, .36, 3.71, 3.14, title, f'{len(G[k])} runs, mean gap ' + gap.format(off), left=.46, right=.14); ax.plot(lim, lim, color='#aab1b9', lw=1.2, zorder=1); ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_xticks(ticks); ax.set_yticks(ticks); ax.set_xlabel('Predicted before any draft is written', labelpad=2); ax.set_ylabel('Measured on eight drafts', labelpad=3)
        for m, a, said, real in G[k]: c = BLUE if checked(a) else '#6d757e'; ax.vlines(said, real[1], real[2], color=c, lw=1, alpha=.28, zorder=2); dot(ax, said, real[0], color=c, marker=MODEL[m][2], ms=7.5 if a != 'openfirst' else 9.5, zorder=4 if checked(a) else 3)
    s.key(.2, .17, [(dict(color=BLUE), 'with the check'), (dict(color='#6d757e'), 'without')]); s.key(2.5, .17, [(dict(color='white', mec='#6d757e', marker=MODEL[m][2], ms=6.5), MODEL[m][0]) for m in TWO + BASES]); save(s.fig, out, 'fig_predicted'); return {k: float(np.mean([abs(said - real[0]) for _, _, said, real in v])) for k, v in G.items()}


def more(N, X, out):
    """different correct answers when more drafts are drawn"""
    s, K = Sheet(7.6, 3.3), [1, 2, 4, 8, 16, 24, 40]; style = {'openfirst': (BLUE, 2.6), 'egi_paper': ('#5b636c', 1.8), 'tlc_off32': (GRAY, 1.5), 'daedal': (GRAY, 1.5), 'det_post': (INK, 2)}
    for j, m in enumerate(TWO):
        ax = s.card(.05 + j * 3.79, .05, 3.71, 3.2, MODEL[m][0], '8 drafts of OpenFirst hold more than 40 of Det', left=.42, right=.78); Y = {a: [np.nanmean(list(X.answers(m, a, k).values())) for k in K] for a in style}; end = sorted((y[-1], a) for a, y in Y.items()); at = []
        for v, a in end: at.append(max(v, at[-1] + .25) if at else v)
        shift = max(0, at[-1] - end[-1][0]) / 2 if at else 0
        for (v, a), y in zip(end, at): ax.text(44, y - shift, SHORT[a], fontsize=9.5 if a in ('openfirst', 'det_post') else 9, color=BLUE if a == 'openfirst' else INK if a == 'det_post' else MUTED, fontweight='bold' if a in ('openfirst', 'det_post') else 'normal', va='center', clip_on=False)
        for a, (c, lw) in style.items(): ax.plot(K, Y[a], color=c, lw=lw, zorder=4 if a == 'openfirst' else 3, solid_capstyle='round'); dot(ax, K, Y[a], color=c, ms=6.5 if a == 'openfirst' else 5, zorder=5 if a == 'openfirst' else 3, mew=1)
        o, d = Y['openfirst'][3], Y['det_post'][-1]; assert o > d; ax.plot([8, 40], [o, o], color=BLUE, lw=1, ls=(0, (3, 3)), zorder=2); ax.annotate(f'8 drafts: {o:.2f}', (8, o), (-7, 9), textcoords='offset points', ha='right', fontsize=9, color=BLUE, fontweight='bold'); ax.annotate(f'40 drafts: {d:.2f}', (40, d), (2, -23 if m == 'llada' else -18), textcoords='offset points', ha='right', fontsize=9, color=INK, fontweight='bold')
        ax.set_xscale('log', base=2); ax.set_xlim(.92, 42); ax.set_ylim(.2, 4.05); ax.set_xticks(K, K); ax.minorticks_off(); ax.set_yticks([1, 2, 3, 4]); ax.set_xlabel('Number of drafts', labelpad=2); ax.set_ylabel('Different correct answers', labelpad=3)
    save(s.fig, out, 'fig_more_drafts')


def sweep(N, X, out):
    """every setting that was run: the baselines at higher temperatures, OpenFirst at other values of beta and T"""
    s = Sheet(7.6, 3.4); lines = (('det_post', ('det_post', 'det_post~t09', 'det_post~t12', 'det_post~t15'), INK, 'Det'), ('tlc_off32', ('tlc_off32', 'tlc_off32~t09', 'tlc_off32~t12', 'tlc_off32~t15'), GRAY, 'TLC'), ('egi_paper', ('egi_paper', 'egi_i15', 'egi_i30'), '#5b636c', 'EGI'), ('openfirst', ('of_p1', 'openfirst', 'of_p5'), BLUE, 'OpenFirst'))
    for j, m in enumerate(TWO):
        T = N.D[m]['trade']; ax = s.card(.05 + j * 3.79, .05, 3.71, 3.3, MODEL[m][0], 'filled marks: the settings of the main table', left=.42, right=.12); ax.set_xlim(-2, 93); ax.set_ylim(0, 3); ax.set_xticks([0, 20, 40, 60, 80]); ax.set_yticks([0, 1, 2, 3]); note(ax, 'higher temperature', (47, .2), 0, 0, size=8.6, bbox=CLEAR); arrow(ax, (58, .4), (36, .4), '#aab1b9', 1.4, (0, 0)); ax.set_xlabel('Accuracy (%)', labelpad=2); ax.set_ylabel(ANSWERS, labelpad=3)
        for a, arms, c, name in lines:
            P = np.array([[T[x]['acc'], T[x]['groups']] for x in arms]); ax.plot(*P.T, color=c, lw=2.4 if a == 'openfirst' else 1.6, zorder=4 if a == 'openfirst' else 3)
            for x, p in zip(arms, P): dot(ax, *p, x == 'openfirst', c if x == a else 'white', None if x == 'openfirst' else 7, mec='white' if x == a else c, zorder=6 if a == 'openfirst' else 5)
            i, *place = SWEEP[m][a]; note(ax, name, P[i], *place, size=9.5, color=c if a != 'tlc_off32' else MUTED, bold=True)
        P = np.array([[T[x]['acc'], T[x]['groups']] for x in ('of_p1', 'of_p5')]); [ax.annotate(t, p, d, textcoords='offset points', fontsize=8.6, color=BLUE, ha=h, va='center') for t, p, d, h in ((r'$\beta=1$', P[0], (-3, 11), 'center'), (r'$\beta=5$', P[1], (9, -2), 'left'))]
    save(s.fig, out, 'fig_sweep')


SWEEP = {'llada': {'det_post': (0, 8, -8, 'left'), 'tlc_off32': (3, 0, -12, 'center'), 'egi_paper': (0, -2, 12, 'center'), 'openfirst': (1, 11, 2, 'left')}, 'dream': {'det_post': (0, 9, -7, 'left'), 'tlc_off32': (1, 2, -12, 'center'), 'egi_paper': (0, 0, 12, 'center'), 'openfirst': (1, 11, 4, 'left')}}


def opened(N, X, out):
    """open requests: how different the drafts are, and how many of them are broken"""
    s = Sheet(7.6, 3.3); V = {m: {a: X.detail(m, a) for a in RIVALS + ['openfirst']} for m in TWO}; order = sorted(RIVALS + ['openfirst'], key=lambda a: np.mean([V[m][a][0] for m in TWO])); y = {a: k for k, a in enumerate(order)}
    for j, (title, sub, f, lim, ticks, fmt) in enumerate((('How different the drafts are', 'SVP, higher is better', lambda v: v[0], (-.008, .205), (0, .05, .1, .15, .2), '{:.2f}'), ('How many drafts are broken', 'empty, a refusal or repetitive; lower is better', lambda v: v[5] + v[6] + v[7], (-1.4, 37), (0, 10, 20, 30), '{:.0f}%'))):
        ax = s.card(.05 + j * 3.98, .36, 3.9 if j == 0 else 3.52, 2.89, title, sub, left=.86 if j == 0 else .22, right=.18, low=.32); ax.set_ylim(-.6, len(order) - .4); ax.set_xlim(*lim); ax.set_xticks(ticks, [fmt.format(t) for t in ticks]); ax.set_yticks(range(len(order)), [SHORT[a] for a in order] if j == 0 else [''] * len(order)); ax.grid(axis='y', visible=False); ax.axhspan(y['openfirst'] - .46, y['openfirst'] + .46, color=BLUE, alpha=.10, lw=0, zorder=0)
        if j == 0: [t.set(fontsize=9.5 if a == 'openfirst' else 9, color=BLUE if a == 'openfirst' else INK, fontweight='bold' if a == 'openfirst' else 'normal') for a, t in zip(order, ax.get_yticklabels())]
        for a in order:
            v = [f(V[m][a]) for m in TWO]; c = BLUE if a == 'openfirst' else GRAY; up = .22 if abs(v[0] - v[1]) < .03 * (lim[1] - lim[0]) else 0; ax.plot(v, [y[a] + up, y[a] - up], color=c, lw=2, alpha=.45, zorder=2)
            for m, x, z in zip(TWO, v, (up, -up)): dot(ax, x, y[a] + z, color=c, marker=MODEL[m][2], ms=8.5 if a == 'openfirst' else 7)
    s.key(.2, .17, [(dict(color='#6d757e', marker=MODEL[m][2]), MODEL[m][0]) for m in TWO]); save(s.fig, out, 'fig_open')


def draw_all(N, X, out):
    with plt.rc_context(FONT): return [f(N, X, out) for f in (teaser, story, plane, path, first, laws, more, sweep, opened)]
