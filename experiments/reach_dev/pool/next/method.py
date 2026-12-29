"""The light version: SCOUT's formula on complete answers, from the prompt alone.

    1. find    branch.grow writes from the left. Where one token is likely it is written; where several are likely the text branches. This gives complete answers a, each with its probability p. The likeliest branch
               is read first, and the search stops when the sixteen likeliest answers are known, at the latest after 48 rows.
    2. check   the model judges every complete answer with SCOUT's own checks: s. Rows of one check are made equally long with end tokens, so that one call reads them all.
    3. draw    q in proportion to p^(1/4) e^(2.5 s), SCOUT's formula with SCOUT's constants. Each of the eight drafts draws one answer, with its own random number, and none sees another.
    Behind the last branch point nothing is left to choose and the answer is already written to its end, so no draft is decoded again (write 'straight').
    SCOUT's own test comes first (17 rows, gate G1): are the answers short? The tree starts from these rows and does not read them again. Where one token is certain at the first cell SCOUT has nothing to decide and makes no test; the answers may still part behind it, so here the same
    test is made on that one token (3 rows). Long texts, and requests for which the tree finishes fewer than two answers, are left to the locked SCOUT, which answers them as before.

rule: dict(gate, rows, most, judge, write) with T, beta (SCOUT's formula), or gamma, or K, lam, a, b (coverage laws, for comparison). Gate G2: without SCOUT's test, the tree alone decides.
Reads the question and the id (for the random numbers) and nothing else of a request: verify.py runs it with false labels and with sealed ones."""
import math
import torch
from src.data_utils import format_prompt
from experiments.reach_dev.pool.lfcode import openfirst
from experiments.reach_dev.pool.m3lf import run
from experiments.reach_dev.pool.next import branch as B, write as W
LIGHT = dict(gate='G1', rows=48, most=16, judge='conditions~+dialog~+list:2', T=4., beta=2.5, write='straight')
FAST = dict(LIGHT, judge='list:8')  # the list alone, in eight reading orders: 8 rows in one call instead of 34 in three


class Short(Exception):
    """raised where the locked table has seen that the answers are short"""


class Start(openfirst.Table):
    calls, root = 0, None

    def run(self, rows):
        """as in the locked table; what the rows show is kept for the tree: the empty canvas, and the openings on sixteen masks, alone and with the word that follows"""
        z, n, m = super().run(rows), len(self.prompt), openfirst.opening.MASK
        if self.root is None:
            self.root, self.known = z[0, n:n + B.SHOWN].clone(), {}
            return z
        for r, row in enumerate(rows):
            p = tuple(t for t in row[n:] if t != m)
            if p and row[n:] == [*p] + [m] * (B.CELLS - len(p)) and not set(p) & set(openfirst.opening.STOPS):
                self.known[p] = z[r, n:n + B.SHOWN].clone()
        return z

    def finish(self, tokens):
        self.calls += 1
        if self.calls == 2:
            raise Short
        return super().finish(tokens)


def bar(s, gamma):
    """q = max(0, 1 - exp(-gamma (s - s*))), s* so that the chances add up to one"""
    top = max(s); lo, hi = top - 60 / gamma, top
    for _ in range(80):
        mid = (lo + hi) / 2
        if sum(1 - math.exp(-gamma * max(x - mid, 0.)) for x in s) > 1: lo = mid
        else: hi = mid
    q = [1 - math.exp(-gamma * max(x - lo, 0.)) for x in s]; t = sum(q)
    return [x / t for x in q] if t > 1e-9 else [float(x == top) / s.count(top) for x in s]


def chances(p, s, rule):
    if 'beta' in rule: return B.formula(p, s, rule['T'], rule['beta'])
    if 'gamma' in rule: return bar(s, rule['gamma'])
    return B.share([1 / (1 + math.exp(-(rule['a'] * x + rule['b']))) for x in s], rule['K'], rule['lam'])


def begin(kit, text, prompt, n):
    """(are the answers short, what the model shows on the empty canvas, what it shows behind the openings read here, rows read, those of them that SCOUT does not read itself)"""
    t = Start.__new__(Start)
    try:
        t.__init__(kit.model, kit.tok, text, prompt, n)
    except Short:
        return True, t.root, t.known, t.rows, 0
    if t.kind == 'open':
        return False, t.root, t.known, t.rows, 0
    z, own = t.root[0].float().clone(), t.rows  # one certain token: the test of SCOUT, two greedy passes, on this token
    z[[openfirst.opening.MASK, *openfirst.opening.STOPS]] = -torch.inf
    said = openfirst.Table.finish(t, [int(z.argmax())])[0]
    return len(said) < openfirst.SHOWN, t.root, t.known, t.rows, t.rows - own


@torch.inference_mode()
def table(kit, item, data, rule):
    """(table for the drafts, 0), or (None, rows already used): the locked SCOUT answers this request, with those rows taken off its budget"""
    prompt = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=False)['input_ids']; text = item.get('question') or item['query']
    net, before, extra, n = B.Net(kit.model), 0, 0, run.SIZE[data][0]
    if rule['gate'] == 'G1':
        short, root, known, before, extra = begin(kit, text, prompt, n)
        if not short:
            return None, 0  # long answers. The locked version reads the same rows itself; the two rows on a certain token fit into the decoding step that it gives up for its look, so its drafts stay the same
    else:
        root, known = B.look(net, prompt, n), {}
    listed = B.merge(B.grow(net, prompt, root, rule['rows'], known, kit.tok, (rule['most'],))[0], kit.tok, most=rule['most'])
    if len(listed) < 2:
        return None, extra + net.rows
    ask, say, judge = B.Ask(net, kit.tok, text), [a['text'] for a in listed], rule.get('judge') or f"list:{rule['orders']}"; checks = [h.partition(':') for h in judge.split('+')]
    one = ask.checks([n for n, _, _ in checks if n != 'list'], say)
    s = B.verdict(one, ask.side(say, max([int(m) for n, _, m in checks if n == 'list'], default=0)), judge); p = [a['p'] for a in listed]; q = chances(p, s, rule)
    out = W.answers(before + net.rows, listed, q); out.calls = net.calls + (3 if before else 0)
    out.note = dict(said=say, p=[round(x, 5) for x in p], at=[list(a['at']) for a in listed], s=[round(x, 3) for x in s], q=[round(x, 5) for x in q], rows=out.rows, calls=out.calls)
    return out, 0


def drafts(kit, item, seed, data, rule):
    """eight drafts of the new version"""
    t, used = table(kit, item, data, rule); row = W.straight(kit, item, seed, t) if t is not None and rule.get('write') == 'straight' else W.draft(kit, item, seed, data, t, used)
    return dict(row, arm='branch', table=getattr(t, 'note', None))
