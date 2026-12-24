"""Development questions only (newq, the 120 opened ones of newq2, the 50 dev and validation questions of CoverageQA). How many right answers does a model give when its drafts are written on one canvas, as items of a list that cannot stop early?
Layouts   left    the list is written left to right, an item ends at a line break or a stop token, the next label is then put on the canvas; the future stays open
          slots   all labels are on the canvas from the start with AHEAD masks behind each; one new item begins per pass, begun items go on in parallel, the unused masks of a finished item are deleted
Request   same    the question as every other method gets it            ask   the question asks for N different answers
Every answer gets the model's own Yes probability (alone, and once for all answers in one pass); the first-token options of `budget` are measured on the same questions.
usage: python -u -m experiments.reach_dev.pool.lfcode.canvas_probe plan part"""
import sys, time
import torch
from experiments.reach_dev.pool.lfcode import run_night as night, run_parts as parts
from experiments.reach_dev.pool.lfcode.budget import Look
from experiments.reach_dev.pool.lfcode.split import Check
from experiments.reach_dev.pool.m3lf import run

AHEAD, WIDTH, MOST = 4, 24, 10
VARIANTS = {'same_dot_left': ('same', '%d.', 'left', 12), 'same_answer_left': ('same', 'Answer %d:', 'left', 12), 'ask_dot_left': ('ask', '%d.', 'left', 12),
            'same_dot_slots': ('same', '%d.', 'slots', 8), 'same_answer_slots': ('same', 'Answer %d:', 'slots', 8), 'ask_dot_slots': ('ask', '%d.', 'slots', 8)}
KEEP = dict(newq2=('same_dot_left', 'ask_dot_left'), dev50=('same_dot_left', 'ask_dot_left'), newq=('same_dot_left', 'ask_dot_left'), infchat=('same_dot_left', 'same_answer_left', 'ask_dot_left'))  # after 21 questions: `slots` fills the masks in front of the next label with chatter, and the two labels do the same on short answers
PLANS = {f'{m}_{k}': [(f'canvas_{k}{t}', d, night.T, [seed], 'canvas_probe', split, n) for d, n, split, seed in L] for m, t in (('llada', ''), ('dream', '_dream'))
         for k, L in (('try', [('newq2', 2, None, 1)]), ('probe', [('newq2', 120, None, 1), ('dev50', 0, None, 1), ('infchat', 0, 'dev_touched', 101)]))} | {
    f'{m}_sr': [(f'canvas_sr{t}', 'dev50', night.T, [1], 'sr', None, 0), (f'canvas_sr{t}', 'newq2', night.T, [1], 'sr', None, 120)] for m, t in (('llada', ''), ('dream', '_dream'))}  # the coordinated baseline on the same development questions


class Writer:
    def __init__(self, model, tok):
        self.net, self.tok, self.device, self.rows, self.breaks = Look.wrap(model), tok, model.device, 0, {}

    def ends(self, t):
        if t not in self.breaks: self.breaks[t] = t in run.STOPS or '\n' in self.tok.decode([t])
        return self.breaks[t]

    def law(self, row, at):
        self.rows += 1; z = self.net(torch.tensor([row], device=self.device)).logits[0, at].float(); z[:, run.MASK] = -torch.inf
        return z.log_softmax(-1)

    def pick(self, p, first):
        """likeliest token; an item may not end before it has begun"""
        v, i = p.topk(40)
        for a, t in zip(v.tolist(), i.tolist()):
            if not (first and (self.ends(t) or not self.tok.decode([t]).strip())): return t, a
        return i[0].item(), v[0].item()

    def left(self, pre, label, n):
        x, out = list(pre), []
        for k in range(n):
            x += self.tok(('\n' if k else '') + label % (k + 1), add_special_tokens=False)['input_ids']; item, lp = [], []
            while len(item) < MOST:
                t, a = self.pick(self.law(x + item + [run.MASK] * WIDTH, [len(x) + len(item)])[0], not item)
                if item and self.ends(t): break
                item.append(t); lp.append(round(a, 4))
            x += item; out.append((item, lp))
        return out

    def slots(self, pre, label, n):
        sep = [self.tok(('\n' if k else '') + label % (k + 1), add_special_tokens=False)['input_ids'] for k in range(n)]; item, lp, done, begun = [[] for _ in sep], [[] for _ in sep], [False] * n, 0
        while not all(done):
            row, at = list(pre), []
            for k in range(n):
                row += sep[k] + item[k]; at.append(len(row)); row += [] if done[k] else [run.MASK] * AHEAD
            todo = [k for k in range(min(begun + 1, n)) if not done[k]]; p = self.law(row + list(run.STOPS[::-1]), [at[k] for k in todo]); begun = min(begun + 1, n)
            for k, q in zip(todo, p):
                t, a = self.pick(q, not item[k])
                if item[k] and self.ends(t): done[k] = True
                else: item[k].append(t); lp[k].append(round(a, 4)); done[k] = len(item[k]) >= MOST
        return list(zip(item, lp))


@torch.inference_mode()
def probe(model, tok, proto, seen, item, mode, data):
    from src.data_utils import format_prompt
    from experiments.reach_dev.pool.lf2plus.probe import judge_all
    from experiments.reach_dev.pool.m3plus.verdict import TAIL, Verdict, YES, NO
    from experiments.reach_dev.pool.m3plus import verdict as V
    enc = lambda s: tok(s, add_special_tokens=False)['input_ids']; chat = lambda s: enc(tok.apply_chat_template([{'role': 'user', 'content': s}], tokenize=False, add_generation_prompt=True))
    question = item.get('question') or item['query']; core = question.replace(TAIL, '').strip().rstrip('.'); w = Writer(model, tok); pre = enc(format_prompt(item, proto, mode=mode, tokenizer=tok)); out, clock = {}, {}
    for name, (request, label, layout, n) in ((k, VARIANTS[k]) for k in KEEP[data]):
        t0, r0 = time.monotonic(), w.rows; p = pre if request == 'same' else chat(f'{core}. Give {n} different correct answers, one per line, without explanation.')
        out[name] = [(tok.decode(i, skip_special_tokens=True).strip(), a) for i, a in getattr(w, layout)(p, label, n)]; clock[name] = [round(time.monotonic() - t0, 3), w.rows - r0]
    # the options `budget` sees at the empty canvas
    law = w.law(pre + [run.MASK] * run.SIZE[data][0], [len(pre)])[0]; q, o = law.exp().topk(200); keep = (q.cumsum(0) - q < .95).tolist(); heads = [t for t, k in zip(o.tolist(), keep) if k and t not in run.STOPS][:8]
    look = Look(model, tok, question, pre, seen); whole = look([], heads); token = Check(model, tok, question, seen)([], heads)
    options = [dict(id=t, text=tok.decode(look.fills[((), t)]).strip(), p=round(float(law[t].exp()), 6), token=round(float(a), 4), whole=round(float(b), 4)) for t, a, b in zip(heads, token, whole)]
    texts = list(dict.fromkeys([t for v in out.values() for t, _ in v if t] + [d['text'] for d in options if d['text']])); ids = {t: enc(t)[:12] for t in texts}; first = {t: round(float(law[i[0]]), 4) for t, i in ids.items()}
    verdict = Verdict(model, tok, question, seen); yes = dict(zip(texts, judge_all(verdict, [ids[t] for t in texts]))); together = {}
    for a in range(0, len(texts), 16):  # all answers in one question, read in one pass
        part = texts[a:a + 16]; row = chat(f'Question: {core}.\nProposed answers:\n' + '\n'.join(f'{k + 1}. {t}' for k, t in enumerate(part)) + '\nFor each proposed answer, write its number and Yes if it is correct or No if it is not.'); at = []
        for k in range(len(part)): row += enc(('\n' if k else '') + f'{k + 1}.'); at.append(len(row)); row += [run.MASK]
        z = w.net(torch.tensor([row + list(run.STOPS[::-1])], device=model.device)).logits[0, at].float(); together.update(zip(part, torch.sigmoid(z[:, V.YES].logsumexp(-1) - z[:, V.NO].logsumexp(-1)).tolist()))
    return dict(variants=out, clock=clock, options=options, yes=yes, together={k: round(v, 4) for k, v in together.items()}, first=first)


def generate(model, tok, proto, table, seen, item, seed, arm, data, mode):
    if arm != 'canvas_probe': return parts.generate(model, tok, proto, table, seen, item, seed, arm, data, mode)
    t0 = time.monotonic(); r = probe(model, tok, proto, seen, item, mode, data)
    return dict(id=item['id'], seed=seed, arm=arm, data=data, prompt_mode=mode, split=item['split'], seconds=time.monotonic() - t0, answers=item.get('answers'), category=item.get('category'), **r)


if __name__ == '__main__':
    night.PLANS, night.generate = PLANS, generate
    night.main(*sys.argv[1:3])
