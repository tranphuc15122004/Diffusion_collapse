"""Four more ways of checking a tentative answer, on the stored development candidates. No draft is decoded, no gold answer is on the machine."""
import json, sys, time, torch
from transformers import AutoModel, AutoTokenizer
TAIL = ' Only provide the answer without explanation or punctuation.'
MODELS = dict(llada=('GSAI-ML/LLaDA-8B-Instruct', '08b83a6feb34df1a6011b80c3c00c7563e963b07', 126336, (126081, 126348), 0),
              dream=('Dream-org/Dream-v0-Instruct-7B', '05334cb9faaf763692dcf9d8737c642be2b2a6ae', 151666, (151643, 151645), 1))
Q = 'Question: {q}\nProposed answer: {a}\n'
ASKS = dict(base='Check every condition in the question. Does the proposed answer meet all of them? Answer Yes or No.',
            strict='Be strict. Is at least one condition of the question violated by the proposed answer? Answer Yes or No.',
            grade='A student gave this answer on an exam. Grade it: is it fully correct? Answer Yes or No.')
rows = [json.loads(l) for l in open('items.jsonl')]
for name, (hub, rev, mask, stops, shift) in MODELS.items():
    tok = AutoTokenizer.from_pretrained(hub, revision=rev, trust_remote_code=True)
    net = AutoModel.from_pretrained(hub, revision=rev, trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()
    enc = lambda s: tok(s, add_special_tokens=False)['input_ids']
    chat = lambda turns: enc(tok.apply_chat_template([dict(role=r, content=c) for r, c in turns], tokenize=False, add_generation_prompt=True))
    yes, no = (sorted({t[0] for t in (enc(v) for v in (w, ' ' + w, w.lower(), ' ' + w.lower())) if len(t) == 1}) for w in ('Yes', 'No'))
    @torch.no_grad()
    def logits(batch):  # rows of equal length, no padding
        z = net(torch.tensor(batch, device='cuda')).logits.float()
        return z.roll(1, 1) if shift else z
    def each(rows_, read):
        same, out = {}, [None] * len(rows_)
        for i, r in enumerate(rows_): same.setdefault(len(r), []).append(i)
        for ix in same.values():
            for b in range(0, len(ix), 16):
                z = logits([rows_[i] for i in ix[b:b + 16]])
                for k, i in enumerate(ix[b:b + 16]): out[i] = read(z[k], i)
        return out
    lean = lambda rows_: each(rows_, lambda z, i: max(-6.9, min(6.9, float(z[-2, yes].logsumexp(-1) - z[-2, no].logsumexp(-1)))))
    ask = lambda text: chat([('user', text)]) + [mask, stops[0]]
    start = time.time()
    with open(f'scores_{name}.jsonl', 'w') as out:
        for r in (x for x in rows if x['model'] == name):
            q = r['q'].replace(TAIL, '').strip().rstrip('.') + '.'; say = r['say']; s = {}
            for k, a in ASKS.items(): s[k] = lean([ask(Q.format(q=q, a=x) + a) for x in say])
            s['strict'] = [-v for v in s['strict']]
            # recall: one short fact written by two greedy passes on 24 masks, then the judgement with the fact in view
            head = [chat([('user', f'Question: {q}\nState one short fact about "{x}" that decides whether it answers the question.')]) for x in say]
            fill = [[mask] * 24 for _ in say]
            for p in (1, 2):
                def best(z, i):
                    z = z[len(head[i]):].clone(); z[:, mask] = -torch.inf; return z.argmax(-1).tolist()
                got = each([h + f for h, f in zip(head, fill)], best)
                for f, g in zip(fill, got):
                    if p == 1: f[:12] = g[:12]
                    else: f[12:] = [v if t == mask else t for t, v in zip(f[12:], g[12:])]
            facts = [tok.decode(f[:next((i for i, t in enumerate(f) if t in stops), 24)]).strip() for f in fill]
            s['recall'] = lean([ask(Q.format(q=q, a=x) + f'Note: {n}\n' + ASKS['base']) for x, n in zip(say, facts)])
            # pmi: the answer's tokens under the question against under an empty request
            ids = [enc(x) or enc('-') for x in say]
            def like(user):
                heads = chat([('user', user)])
                return each([heads + [mask] * len(i) + [stops[0]] for i in ids], lambda z, k: float(sum(z[len(heads) + j].log_softmax(-1)[t] for j, t in enumerate(ids[k])) / len(ids[k])))
            s['pmi'] = [a - b for a, b in zip(like(q), like('Name something.'))]
            out.write(json.dumps(dict(model=name, id=r['id'], score=s, facts=facts)) + '\n'); out.flush()
            print(name, r['id'], round(time.time() - start), 's', flush=True)
    del net; torch.cuda.empty_cache()
print('DONE')
