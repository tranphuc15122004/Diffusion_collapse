"""Development data only (115 questions of newq, the 120 opened ones of newq2, 30 open-ended dev prompts). For the 12 likeliest first tokens at the empty canvas:
    p          the model's own law                                  token   P(yes | question, first token)
    fill       the answer after two greedy passes on 16 masks       whole   P(yes | question, that answer)
    again      P(a_j | the rest of the answer) for every token a_j  (hide one token of the filled answer and predict it from both sides)
usage: python -u -m experiments.reach_dev.pool.lfcode.peek_probe out.json"""
import hashlib, json, os, sys, time
from pathlib import Path
import torch

TOP, LENGTH, STOP, PAD = 12, 16, 126348, 126081


@torch.inference_mode()
def main(out):
    from src.data_utils import load_protocol, format_prompt
    from src.model_loader import load_model_and_tokenizer
    from experiments.reach_dev.pool.lfcode import run_open
    from experiments.reach_dev.pool.lfcode.split import Check
    from experiments.reach_dev.pool.lf2plus.probe import cut, judge_all
    from experiments.reach_dev.pool.lf2plus.probe2 import fill
    from experiments.reach_dev.pool.m3plus.verdict import Verdict
    from experiments.reach_dev.pool.m3lf import run
    run_open.setup()
    proto = load_protocol('configs/r6_protocol.yaml')
    snap = Path(os.environ['HF_HUB_CACHE']) / 'models--GSAI-ML--LLaDA-8B-Instruct' / 'snapshots' / run.REV
    model, tok = load_model_and_tokenizer(str(snap), proto, True, precision='bf16', revision=run.REV)
    seen = {}
    model.register_forward_pre_hook(lambda m, args, kw: seen.__setitem__('x', args[0] if args else kw['input_ids']), with_kwargs=True)
    order = lambda R: sorted(R, key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())
    jobs = [('newq', m, order(run.load('newq'))) for m in ('chat_template', 'unified_fewshot')] + [('newq2', m, order(run.load('newq2'))[:120]) for m in ('chat_template', 'unified_fewshot')]
    jobs += [('infchat', 'chat_template', order(r for r in run.load('infchat') if r['split'] == 'dev_touched'))]
    res, t0 = [], time.time()
    law = lambda z: z.float().index_fill(-1, torch.tensor([run.MASK], device=z.device), -torch.inf).softmax(-1)
    for data, mode, items in jobs:
        for item in items:
            question = item.get('question') or item['query']
            pre = torch.tensor(tok(format_prompt(item, proto, mode=mode, tokenizer=tok), add_special_tokens=False)['input_ids'], device=model.device)
            x = torch.cat((pre, torch.full((run.SIZE[data][0],), run.MASK, device=pre.device)))[None]
            p, ids = law(model(x).logits[0, len(pre)]).topk(200)
            heads = [i for i in ids.tolist() if i not in (STOP, PAD)][:TOP]
            token = Check(model, tok, question, seen)([], heads)
            snaps, _ = fill(model, pre, torch.tensor(heads, device=pre.device), LENGTH, 2)
            answers = [cut(s) for s in snaps[1]]
            whole = judge_all(Verdict(model, tok, question, {}), answers)
            rows, at = [], []
            for k, a in enumerate(answers):
                for j in range(len(a)):
                    rows.append(a[:j] + [run.MASK] + a[j + 1:] + [STOP] + [PAD] * (LENGTH - len(a) - 1)); at.append((k, j))
            again = [[0.] * len(a) for a in answers]
            for i in range(0, len(rows), 16):
                c = torch.cat((pre.expand(len(rows[i:i + 16]), -1), torch.tensor(rows[i:i + 16], device=pre.device)), 1)
                z = model(c).logits[:, len(pre):]
                for r, (k, j) in enumerate(at[i:i + 16]):
                    again[k][j] = round(float(law(z[r, j])[answers[k][j]]), 5)
            res.append(dict(id=item['id'], data=data, mode=mode, ids=ids.tolist(), p=[round(v, 6) for v in p.tolist()], heads=heads, token=[round(float(v), 4) for v in token], answers=answers,
                            fill=[tok.decode(a) for a in answers], whole=whole, again=again))
        print(data, mode, len(res), round(time.time() - t0), flush=True)
        Path(out).write_text(json.dumps(res))
    print('PEEK_DONE', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
