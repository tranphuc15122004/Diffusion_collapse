"""Development questions only (the 120 opened ones of newq2, the 50 dev and validation questions of CoverageQA). Which way of asking tells right answers from wrong ones best, on both models?
Up to sixteen first-token options per question are completed as in budget.Look and judged by eight questions, one row each, and by three questions that show the other options too. Also stored: what the model would write after each option.
usage: python -u -m experiments.reach_dev.pool.lfcode.check_probe plan part"""
import sys, time
import torch
from experiments.reach_dev.pool.lfcode import run_night as night, run_parts as parts
from experiments.reach_dev.pool.lfcode.budget import Look
from experiments.reach_dev.pool.m3lf import run

PLANS = {f'{m}_check': [(f'check_probe{t}', 'dev50', night.T, [1], 'check_probe', None, 0), (f'check_probe{t}', 'newq2', night.T, [1], 'check_probe', None, 120)] for m, t in (('llada', ''), ('dream', '_dream'))}
Q = 'Question: {q}\nProposed answer: {a}\n'
SHOTS = ''.join(f'Question: {q}\nProposed answer: {a}\nIs the proposed answer correct? {y}\n\n' for q, a, y in (('Name a planet of the solar system that has rings.', 'Saturn', 'Yes'), ('Name a landlocked country in South America.', 'Peru', 'No'),
                 ('Name a metal that is liquid at room temperature.', 'Mercury', 'Yes'), ('Name a novel written by Jane Austen.', 'Jane Eyre', 'No')))
# name: (messages with {q} and {a}, tokens that speak for the answer, tokens against)
ASK = {'correct': ([('user', Q + 'Is the proposed answer correct? Answer Yes or No.')], 'Yes', 'No'),
       'wrong': ([('user', Q + 'Is the proposed answer wrong? Answer Yes or No.')], 'No', 'Yes'),
       'true': ([('user', Q + 'The proposed answer is correct. True or False?')], 'True', 'False'),
       'letter': ([('user', Q + 'Is the proposed answer (A) correct or (B) incorrect? Reply with A or B.')], 'A', 'B'),
       'conditions': ([('user', Q + 'Check every condition in the question. Does the proposed answer meet all of them? Answer Yes or No.')], 'Yes', 'No'),
       'shots': ([('user', SHOTS + Q + 'Is the proposed answer correct? Answer Yes or No.')], 'Yes', 'No'),
       'dialog': ([('user', '{q}'), ('assistant', '{a}'), ('user', 'Is your answer correct? Answer Yes or No.')], 'Yes', 'No'),
       'fact': ([('user', 'Someone was asked: {q}\nThey said: {a}\nIs this factually right? Answer Yes or No.')], 'Yes', 'No')}


MOST = 16  # options looked at; the method uses the first eight


@torch.inference_mode()
def probe(model, tok, proto, seen, item, mode, data):
    from src.data_utils import format_prompt
    from experiments.reach_dev.pool.m3plus.verdict import TAIL
    enc = lambda s: tok(s, add_special_tokens=False)['input_ids']; net = Look.wrap(model); dev = model.device; question = item.get('question') or item['query']; q = question.replace(TAIL, '').strip().rstrip('.') + '.'
    chat = lambda turns: enc(tok.apply_chat_template([dict(role=r, content=c) for r, c in turns], tokenize=False, add_generation_prompt=True))
    pre = enc(format_prompt(item, proto, mode=mode, tokenizer=tok)); z = net(torch.tensor([pre + [run.MASK] * run.SIZE[data][0]], device=dev)).logits[0, len(pre)].float(); z[run.MASK] = -torch.inf; law = z.softmax(-1)
    v, o = law.topk(300); keep = (v.cumsum(0) - v < .95).tolist(); heads = [t for t, k in zip(o.tolist(), keep) if k and t not in run.STOPS][:MOST]
    look = Look(model, tok, question, pre, seen); whole = [w for i in range(0, len(heads), 4) for w in look([], heads[i:i + 4])]
    options = [dict(id=t, text=tok.decode(look.fills[((), t)]).strip(), p=round(float(law[t]), 6), whole=round(float(w), 4)) for t, w in zip(heads, whole)]; say = [o['text'].rstrip('.') or '-' for o in options]
    side = lambda w: sorted({t[0] for t in (enc(x) for x in (w, ' ' + w, w.lower(), ' ' + w.lower())) if len(t) == 1}); score = {}
    def ask(rows, yes, no):
        out, by = [None] * len(rows), {}
        for i, r in enumerate(rows): by.setdefault(len(r), []).append(i)
        for ix in by.values():
            for b in range(0, len(ix), 8):
                z = net(torch.tensor([rows[i] for i in ix[b:b + 8]], device=dev)).logits[:, -2].float()
                for i, d in zip(ix[b:b + 8], (z[:, side(yes)].logsumexp(-1) - z[:, side(no)].logsumexp(-1)).tolist()): out[i] = round(d, 3)
        return out
    for name, (turns, yes, no) in ASK.items():
        score[name] = ask([chat([(r, c.replace('{q}', q).replace('{a}', a)) for r, c in turns]) + [run.MASK, run.STOPS[0]] for a in say], yes, no)
    # one option judged with all the others in sight; and all of them in one pass, listed in both directions
    uniq = list(dict.fromkeys(say)); score['in sight'] = ask([chat([('user', f'Question: {q}\nPossible answers: ' + '; '.join(uniq) + f'.\nProposed answer: {a}\nIs the proposed answer correct? Answer Yes or No.')]) + [run.MASK, run.STOPS[0]] for a in say], 'Yes', 'No')
    both = []
    for part in (uniq, uniq[::-1]):
        row = chat([('user', f'Question: {q}\nProposed answers:\n' + '\n'.join(f'{k + 1}. {t}' for k, t in enumerate(part)) + '\nFor each proposed answer, write its number and Yes if it is correct or No if it is not.')]); at = []
        for k in range(len(part)): row += enc(('\n' if k else '') + f'{k + 1}.'); at.append(len(row)); row += [run.MASK]
        z = net(torch.tensor([row + [run.STOPS[0]]], device=dev)).logits[0, at].float(); both.append(dict(zip(part, (z[:, side('Yes')].logsumexp(-1) - z[:, side('No')].logsumexp(-1)).tolist())))
    score['list'] = [round(both[0][a], 3) for a in say]; score['list both ways'] = [round((both[0][a] + both[1][a]) / 2, 3) for a in say]; after = []
    for part in torch.tensor([pre + [t] + [run.MASK] * 15 for t in heads], device=dev).split(4):
        z = net(part).logits[:, len(pre) + 1].float(); z[:, run.MASK] = -torch.inf; p = z.softmax(-1); v, i = p.topk(6)
        after += [dict(stop=round(float(p[k, list(run.STOPS)].sum()), 4), next=[(t, tok.decode([t]), round(a, 4)) for a, t in zip(v[k].tolist(), i[k].tolist())]) for k in range(len(part))]
    return dict(options=options, score=score, after=after)


def generate(model, tok, proto, table, seen, item, seed, arm, data, mode):
    if arm != 'check_probe': return parts.generate(model, tok, proto, table, seen, item, seed, arm, data, mode)
    t0 = time.monotonic(); r = probe(model, tok, proto, seen, item, mode, data)
    return dict(id=item['id'], seed=seed, arm=arm, data=data, prompt_mode=mode, split=item['split'], seconds=time.monotonic() - t0, answers=item.get('answers'), category=item.get('category'), **r)


if __name__ == '__main__':
    night.PLANS, night.generate = PLANS, generate
    night.main(*sys.argv[1:3])
