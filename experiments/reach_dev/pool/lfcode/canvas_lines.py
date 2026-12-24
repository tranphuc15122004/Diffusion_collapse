"""Development questions only. One canvas holds a numbered list with one line per draft. Every line is chosen: the model proposes answers for it (its likeliest first tokens after the lines already written), completes each, says Yes or No to each on its own, and the best new one is written.
Stores every proposal, so that rules for choosing and dividing can be replayed without a GPU.
usage: python -u -m experiments.reach_dev.pool.lfcode.canvas_lines plan part"""
import sys, time
import torch
from experiments.reach_dev.pool.lfcode import opening, run_night as night, run_parts as parts
from experiments.reach_dev.pool.lfcode.budget import Look
from src.metrics.knowledge import normalize_text

LINES, MOST, WIDTH, LABEL, CUT = 8, 10, 24, '%d.', ' ...'
# k: proposals per line. write yes: the new proposal with the highest Yes; likely: the likeliest first token among the new proposals whose Yes is at least R x the highest. same text: only equal texts are repeats; words: also the same words in another order, with or without something behind them
ARMS = {'lines4': dict(k=4), 'lines8': dict(k=8), 'likely9': dict(k=8, write='likely', R=.9, same='words'), 'likely8': dict(k=8, write='likely', R=.8, same='words'), 'yes_words': dict(k=8, same='words'),
        'own': dict(k=8, same='words', own=.9, n=12), 'own_likely': dict(k=8, same='words', own=.9, n=12, write='likely', R=.9)}  # own: the answers a draft offers on its own canvas are written first, those whose Yes is at least own x the highest; n: lines on the canvas
PLANS = {}
for m, t in (('llada', ''), ('dream', '_dream')):
    PLANS[f'{m}_ltry'] = [(f'lines_try{t}', 'dev50', night.T, [1], ' '.join(ARMS), None, 2), (f'lines_try{t}', 'infchat', night.T, [101], 'lines8', 'dev_touched', 1)]
    PLANS[f'{m}_linf'] = [(f'lines_cut{t}', 'infchat', night.T, [101], 'lines8', 'dev_touched', 0)]
    PLANS[f'{m}_lvar'] = [(f'lines_dev{t}', 'dev50', night.T, [1], 'likely9 yes_words', None, 0)]
    PLANS[f'{m}_lown'] = [(f'lines_dev{t}', 'dev50', night.T, [1], 'own', None, 0)]
    PLANS[f'{m}_ldev'] = [(f'lines_dev{t}', 'dev50', night.T, [1], 'lines8', None, 0), (f'lines_dev{t}', 'newq2', night.T, [1], 'lines8', None, 60), (f'lines_dev{t}', 'infchat', night.T, [101], 'lines8', 'dev_touched', 10)]


class Lines:
    def __init__(self, model, tok): self.net, self.tok, self.device, self.rows, self.breaks = Look.wrap(model), tok, model.device, 0, {}

    def ends(self, t):
        if t not in self.breaks: self.breaks[t] = t in opening.STOPS or '\n' in self.tok.decode([t])
        return self.breaks[t]

    def law(self, row, at):
        self.rows += 1; z = self.net(torch.tensor([row], device=self.device)).logits[0, at].float(); z[opening.MASK] = -torch.inf
        return z.log_softmax(-1)

    def propose(self, x, k):
        """the k likeliest first tokens of the next line (content tokens of the nucleus), each completed greedily from left to right: (tokens, log p of the first token, log p of the whole line)"""
        p = self.law(x + [opening.MASK] * WIDTH, len(x)); q, o = p.exp().topk(200); keep = []
        for t, inside in zip(o.tolist(), (q.cumsum(0) - q < .95).tolist()):
            if (inside or not keep) and not self.ends(t) and self.tok.decode([t]).strip(): keep.append(t)
            if len(keep) == k: break
        item, lp, going = [[t] for t in keep], [float(p[t]) for t in keep], list(range(len(keep))); first = list(lp)
        while going and len(item[going[0]]) < MOST:
            n = len(item[going[0]]); row = torch.tensor([x + item[i] + [opening.MASK] * (WIDTH - n) for i in going], device=self.device); self.rows += len(going)
            z = self.net(row).logits[:, len(x) + n].float(); z[:, opening.MASK] = -torch.inf; v, b = z.log_softmax(-1).max(-1); on = []
            for i, a, t in zip(going, v.tolist(), b.tolist()):
                lp[i] += a
                if not self.ends(t): item[i].append(t); on.append(i)
            going = on
        return [(self.tok.decode(i, skip_special_tokens=True).strip(), i, a, b) for i, a, b in zip(item, first, lp)]

    def run(self, prompt, yes, k, n=LINES, write='yes', R=.9, same='text', own=0):
        """yes(texts) -> P(Yes) for each. Returns the lines and, per line, all proposals [text, first, whole, yes]"""
        x, out, log, known, used = list(prompt), [], [], {}, []
        def repeats(a, b): a, b = normalize_text(a).split(), normalize_text(b).split(); m = min(len(a), len(b)); return a == b or same == 'words' and sorted(a[:m]) == sorted(b[:m])
        first = []
        if own:
            P = self.propose(x, k); t = list(dict.fromkeys(t for t, *_ in P if normalize_text(t))); known.update(zip(t, yes(t) if t else [])); log.append([[t, round(a, 3), round(b, 3), known.get(t)] for t, _, a, b in P])
            for t in sorted(known, key=lambda t: -known[t]):
                if known[t] >= own * max(known.values()) and not any(repeats(t, u) for u in used): used.append(t); out.append([t, known[t]]); first.append(self.tok(' ' + t, add_special_tokens=False)['input_ids'])
        for j, i in enumerate(first[:n]): x += self.tok(('\n' if j else '') + LABEL % (j + 1), add_special_tokens=False)['input_ids'] + i + (self.tok(CUT, add_special_tokens=False)['input_ids'] if len(i) >= MOST else [])
        for j in range(len(first), n):
            x += self.tok(('\n' if j else '') + LABEL % (j + 1), add_special_tokens=False)['input_ids']; P = self.propose(x, k)
            new = list(dict.fromkeys(t for t, *_ in P if normalize_text(t) and t not in known)); known.update(zip(new, yes(new) if new else []))
            log.append([[t, round(a, 3), round(b, 3), known.get(t)] for t, _, a, b in P]); fresh = [(known[t], a, t, i) for t, i, a, _ in P if normalize_text(t) and not any(repeats(t, u) for u in used)]
            if not fresh: break  # nothing new to say
            if same == 'words': fresh = [f for f in fresh if not any(len(normalize_text(g[2]).split()) < len(normalize_text(f[2]).split()) and repeats(f[2], g[2]) for g in fresh)]  # the plain answer, not the one with something behind it
            top = max(f[0] for f in fresh); c, _, t, i = max(fresh, key=lambda f: f[0]) if write == 'yes' else max((f for f in fresh if f[0] >= R * top), key=lambda f: f[1])
            used.append(t); out.append([t, c]); x += i + (self.tok(CUT, add_special_tokens=False)['input_ids'] if len(i) >= MOST else [])  # a line that was cut is marked, or the next one continues its sentence
        return out, log


@torch.inference_mode()
def generate(model, tok, proto, table, seen, item, seed, arm, data, mode):
    if arm not in ARMS: return parts.generate(model, tok, proto, table, seen, item, seed, arm, data, mode)
    from src.data_utils import format_prompt
    from experiments.reach_dev.pool.lf2plus.probe import judge_all
    from experiments.reach_dev.pool.m3plus.verdict import Verdict
    t0 = time.monotonic(); enc = lambda s: tok(s, add_special_tokens=False)['input_ids']; w = Lines(model, tok); v = Verdict(model, tok, item.get('question') or item['query'], seen); asked = []
    def yes(texts): asked.extend(texts); return [round(float(a or 0), 4) for a in judge_all(v, [enc(t)[:12] for t in texts])]
    out, log = w.run(enc(format_prompt(item, proto, mode=mode, tokenizer=tok)), yes, **ARMS[arm])
    return dict(id=item['id'], seed=seed, arm=arm, data=data, prompt_mode=mode, split=item['split'], seconds=time.monotonic() - t0, answers=item.get('answers'), category=item.get('category'), lines=out, log=log, rows=w.rows, checks=len(asked))


if __name__ == '__main__':
    night.PLANS, night.generate = PLANS, generate
    night.main(*sys.argv[1:3])
