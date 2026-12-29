"""The method figure: one development question, with the two terms of the formula and the law they give. One meaning of color in all three panels: is the answer right. English labels, PNG and PDF.
usage: python -m experiments.reach_dev.pool.openfirst.figure outdir [short]      needs the same local archive as dev_table.py. Without `short`: the version behind the results"""
import sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.lfcode.figures_5seeds import FONT
from experiments.reach_dev.pool.lfcode.night_figures import INK, MUTED, plt
from experiments.reach_dev.pool.openfirst.dev_table import ROWS, THREE, law

KEY, NAME, QUESTION = ('llada', 'newq2'), 'newr_165', 'Name an American car brand.'
BLUE, RED, GRAY = '#257de0', '#d0483e', '#a9aeb5'


def main(out, short=False):
    r = next(x for x in ROWS[KEY] if x['id'] == NAME); ask = ('conditions',) if short else THREE; q, p, s = law(*((0, 4) if short else (.25, 2.5)), ask)(r), r['p'], np.mean([r['s'][k] for k in ask], 0)
    keep = [i for i in range(len(p)) if i < 5 or q[i] >= .05]; rest = [i for i in range(len(p)) if i not in keep]; y = np.arange(len(keep) + 1)[::-1]
    color = [BLUE if r['right'][i] >= 0 else RED for i in keep] + [GRAY]
    fig, ax = plt.subplots(1, 3, figsize=(8.2, 2.9), sharey=True, gridspec_kw=dict(wspace=.16)); P, S, Q = ([*v[keep], x] for v, x in ((p, p[rest].sum()), (s, np.nan), (q, q[rest].sum())))
    for a, v, c, title, sub in ((ax[0], P, color, *(('1  List', 'confidence in the first token, $p$') if short else ("The model's guess", r'softmax$\,(z)$'))), (ax[1], S, color, *(('2  Check', r'$s=\log P(\mathrm{Yes})-\log P(\mathrm{No})$') if short else ("The model's check", '$s$, mean log-odds of Yes'))), (ax[2], Q, color, *(('3  Open', r'chance to open a draft, $q\propto e^{4s}$') if short else ('OpenFirst', r'softmax$\,(z/4+2.5\,s)$')))):
        a.barh(y, np.nan_to_num(v), height=.62, color=c); a.text(0, 1.17, title, transform=a.transAxes, fontsize=11.5, fontweight='bold', color=INK); a.text(0, 1.045, sub, transform=a.transAxes, fontsize=9, color=MUTED)
        a.spines[['top', 'right', 'bottom']].set_visible(False); a.spines['left'].set_color('#c9cdd2'); a.tick_params(length=0, labelbottom=False, labelsize=10, colors=INK)
    ax[0].set_yticks(y, [r['text'][i] for i in keep] + [f'{len(rest)} others']); ax[0].set_xlim(0, max(P) * 1.25); ax[2].set_xlim(0, max(Q) * 1.25); m = np.nanmax(np.abs(S)); ax[1].set_xlim(-m * 1.35, m * .85); ax[1].spines['left'].set_position(('data', 0))
    for yy, a, b, c in zip(y, P, S, Q):
        ax[0].text(a + .006, yy, f'{a:.2f}', va='center', fontsize=9, color=INK); ax[2].text(c + .006, yy, f'{c:.2f}', va='center', fontsize=9, color=INK)
        if np.isfinite(b): ax[1].text(b + (.15 if b > 0 else -.15), yy, f'{b:+.1f}'.replace('-', '\N{MINUS SIGN}'), va='center', ha='left' if b > 0 else 'right', fontsize=9, color=INK)
        else: ax[1].text(.15, yy, f'{s[rest].min():+.1f} to {s[rest].max():+.1f}'.replace('-', '\N{MINUS SIGN}'), va='center', fontsize=9, color=MUTED)
    fig.text(.005, .985, f'“{QUESTION}”', fontsize=10.5, style='italic', color=INK, va='top'); fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=l) for c, l in ((BLUE, 'correct answer'), (RED, 'wrong answer'))], loc='upper right', bbox_to_anchor=(.995, 1.02), ncol=2, frameon=False, fontsize=9.5, labelcolor=MUTED, handlelength=.9, handleheight=.9, handletextpad=.5, columnspacing=1.6); fig.subplots_adjust(left=.155, right=.985, top=.70, bottom=.02)
    for e in ('png', 'pdf'): fig.savefig(Path(out) / f"fig_method{'_short' if short else ''}.{e}", dpi=220)
    print({r['text'][i]: (f'{p[i]:.2f}', f'{s[i]:+.1f}', f'{q[i]:.2f}') for i in keep}, 'others: p %.2f, q %.2f' % (p[rest].sum(), q[rest].sum()))


def cards(out):
    with plt.rc_context(FONT): draw(out)


def draw(out):
    """the formula as a picture: what confidence order writes, then the guess, plus the check, gives what OpenFirst draws. One row per first token, one meaning of color"""
    import gzip, json
    from matplotlib.patches import FancyBboxPatch
    from src.metrics.knowledge import match_coverageqa_group
    r = next(x for x in ROWS[KEY] if x['id'] == NAME); q, p, s = law(.25, 2.5, THREE)(r), np.array(r['p']), np.mean([r['s'][k] for k in THREE], 0); keep = [i for i in range(len(p)) if i < 5 or q[i] >= .05]; rest = [i for i in range(len(p)) if i not in keep]
    det = next(x for x in map(json.loads, gzip.open(Path(__file__).parents[1] / 'lfcode' / 'final_llada.jsonl.gz', 'rt')) if x['id'] == NAME and x['arm'] == 'det' and x['prompt_mode'] == 'chat_template')

    def expect(w):  # share of correct drafts and different correct answers in eight independent drafts
        g = {}
        for k, x in zip(r['right'], w / w.sum()): g[k] = g.get(k, 0) + x
        g.pop(-1, None); return 100 * sum(g.values()), sum(1 - (1 - x) ** 8 for x in g.values())
    usual, ours = expect(p ** (1 / .6)), expect(q); y = np.arange(len(keep) + 1)[::-1]; right = [bool(r['right'][i] >= 0) for i in keep]; color = [BLUE if k else RED for k in right] + [GRAY]
    P, S, Q = ([*v[keep], x] for v, x in ((p, p[rest].sum()), (s, np.nan), (q, q[rest].sum()))); minus = lambda v: v.replace('-', '\N{MINUS SIGN}')
    wide, high = 8.2, 4.6; fig = plt.figure(figsize=(wide, high)); box = lambda x, y0, w, h, fc, ec, lw=1.1, z=0, r=.014: fig.add_artist(FancyBboxPatch((x, y0), w, h, boxstyle=f'round,pad=0,rounding_size={r}', mutation_aspect=wide / high, fc=fc, ec=ec, lw=lw, transform=fig.transFigure, zorder=z))
    LINE, CARD, SKY = '#dfe4ea', '#f6f8fa', '#eef5fd'; W, H, low, base, top = .245, .455, .155, .035, .755; left = (.175, .4575, .74); m = np.nanmax(np.abs(S))
    fig.text(.012, .955, f'“{QUESTION}”', fontsize=13.5, style='italic', color=INK, va='center'); fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=l) for c, l in ((BLUE, 'correct answer'), (RED, 'wrong answer'))], loc='center right', bbox_to_anchor=(.99, .955), ncol=2, frameon=False, fontsize=10, labelcolor=MUTED, handlelength=.9, handleheight=.9, handletextpad=.5, columnspacing=1.6)
    # the real drafts
    box(.012, .81, .973, .085, CARD, LINE); fig.text(.026, .8525, 'Confidence order, eight drafts', fontsize=10.5, fontweight='bold', color=INK, va='center'); x0, w, gap = .318, .0755, .0075
    for k, (t, g) in enumerate(zip(det['texts'], det['groups'])): x = x0 + k * (w + gap); c = BLUE if g is not None else RED; box(x, .828, w, .049, 'white', c, 1.1, 2, .010); fig.text(x + w / 2, .8515, t, fontsize=10, color=INK, ha='center', va='center', zorder=3)
    # the three cards
    for x, edge, face in zip(left, (LINE, LINE, BLUE), (CARD, CARD, SKY)): box(x, base, W, top - base, face, edge, 1.1 if edge != BLUE else 1.7)
    for x, v, title, sub in zip(left, (P, S, Q), ('The model guesses', 'The model checks', 'OpenFirst draws'), (r'softmax$\,(z)$', r'$s=\log P(\mathrm{Yes})-\log P(\mathrm{No})$', r'softmax$\,(z/4+2.5\,s)$')):
        a = fig.add_axes((x + .012, low, W - .024, H)); a.set_facecolor('none'); a.set_ylim(-.6, len(y) - .4); [a.axhline(k + .5, color='#e3e7ec', lw=.7, zorder=0) for k in y[1:]]; a.barh(y, np.nan_to_num(v), height=.58, color=color, zorder=3); a.spines[:].set_visible(False); a.set_xticks([]); a.set_yticks([])
        a.set_xlim((-m * 1.5, m * 1.25) if v is S else (0, max(v) * 1.3)); a.axvline(0, color='#b9c0c8', lw=1, zorder=4); strong = v is Q
        for yy, b in zip(y, v):
            if not np.isfinite(b): a.text(.2, yy, minus(f'{s[rest].min():+.1f} to {s[rest].max():+.1f}'), va='center', fontsize=9, color=MUTED); continue
            t = minus(f'{b:+.1f}') if v is S else f'{100 * b:.0f}%'; a.text(b + (.2 if b > 0 else -.2) if v is S else b + max(v) * .025, yy, t, va='center', ha='right' if v is S and b < 0 else 'left', fontsize=10.5 if strong and b >= .05 else 9.5, fontweight='bold' if strong and b >= .05 else 'normal', color=INK if not strong or b >= .05 else MUTED)
        fig.text(x + .014, top - .038, title, fontsize=12.5, fontweight='bold', color=BLUE if strong else INK, va='center'); fig.text(x + .014, top - .096, sub, fontsize=9.5, color=MUTED, va='center'); fig.add_artist(plt.Line2D((x + .014, x + W - .014), (.139, .139), color=LINE if not strong else '#bcd7f7', lw=1, transform=fig.transFigure))
        if v is P:
            for yy, i in zip(y, [*keep, None]): fig.text(x - .012, low + H * (yy + .6) / (len(y) + .2), r['text'][i] if i is not None else f'{len(rest)} others', ha='right', va='center', fontsize=11, color=MUTED if i is None else INK)
    for x, (k, n), t in ((left[0], usual, 'expected in 8 drafts at $T=0.6$'), (left[2], ours, 'expected in 8 drafts')):
        c = BLUE if n is ours[1] else INK; fig.text(x + .014, .101, f'{k:.0f}% correct, {n:.1f} different', fontsize=10, fontweight='bold', color=c, va='center'); fig.text(x + .014, .060, t, fontsize=9, color=MUTED, va='center')
    fig.text(left[1] + .014, .101, 'asked once per question,', fontsize=9.5, color=MUTED, va='center'); fig.text(left[1] + .014, .060, 'before any draft is written', fontsize=9.5, color=MUTED, va='center')
    for x, t in (((left[0] + W + left[1]) / 2, '+'), ((left[1] + W + left[2]) / 2, '=')): fig.text(x, low + H / 2, t, fontsize=22, fontweight='bold', color='#8a929b', ha='center', va='center')
    for e in ('png', 'pdf'): fig.savefig(Path(out) / f'fig_method.{e}', dpi=220)
    print({r['text'][i]: (f'{p[i]:.3f}', f'{s[i]:+.2f}', f'{q[i]:.3f}') for i in keep}, 'others: p %.3f, q %.3f' % (p[rest].sum(), q[rest].sum()), 'usual %.1f%% %.2f, ours %.1f%% %.2f' % (*usual, *ours))


if __name__ == '__main__':
    main(sys.argv[1], True) if 'short' in sys.argv[2:] else cards(sys.argv[1])
