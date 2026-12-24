"""How should the answer be filled in before the model judges it? Same questions and first tokens as probe.py (exploratory).
    seq64 / seq16   leftmost masked token by argmax, one per pass, on a canvas of 64 or 16 masks; the fill after 1, 2, 3 and all passes is judged
    list8           control: the model is asked once for eight different answers. usage: probe2.py table out.json prompt [part parts]"""
import gzip, json, os, re, sys, time
from pathlib import Path
import torch

STOPS = (126081, 126348)


def fill(model, prompt, heads, length, passes=8, mask=126336):
    """rows filled left to right; returns the tokens after every pass, each completed by the argmax of the positions still masked"""
    x = torch.cat((prompt.expand(len(heads), -1), torch.full((len(heads), length), mask, device=prompt.device)), 1)
    n = prompt.numel()
    x[:, n] = heads
    snaps, done, used = [], torch.zeros(len(heads), dtype=torch.bool, device=prompt.device), 0
    for k in range(1, passes + 1):
        z = torch.cat([model(b).logits[:, n:n + 13] for b in x.split(8)])
        z[..., mask] = -torch.inf
        best = z.argmax(-1)
        now = x[:, n:n + 13].clone()
        snaps.append(torch.where(now == mask, best, now).tolist())
        used += 1
        x[~done, n + k] = best[~done, k]
        done |= torch.isin(x[:, n + k], torch.tensor(STOPS, device=x.device))
        if done.all():
            break
    now = x[:, n:n + 13].clone()
    snaps.append(torch.where(now == mask, torch.full_like(now, STOPS[0]), now).tolist())
    return snaps, used


@torch.inference_mode()
def main(table, out, prompt_mode, part=0, parts=1):
    from src.data_utils import load_protocol, load_frozen_dataset, format_prompt
    from src.model_loader import load_model_and_tokenizer
    from src.metrics.knowledge import match_coverageqa_group
    from experiments.reach_dev.pool.m3plus.verdict import Verdict, TAIL
    from experiments.reach_dev.pool.lf2plus.probe import cut, judge_all
    from experiments.reach_dev.pool.lf2plus.run_lf2 import REV, MASK
    p = Path(table)
    T = [json.loads(f.read_text()) for f in sorted(p.glob('*.json'))] if p.is_dir() else [json.loads(l) for l in gzip.open(p, 'rt') if l.strip()]
    T = [r for r in T if r['prompt_mode'] == prompt_mode][part::parts]
    items = {r['id']: r for r in load_frozen_dataset('coverageqa', allowed_ids={r['id'] for r in T})}
    proto = load_protocol('configs/r6_protocol.yaml')
    snap = Path(os.environ['HF_HUB_CACHE']) / 'models--GSAI-ML--LLaDA-8B-Instruct' / 'snapshots' / REV
    model, tok = load_model_and_tokenizer(str(snap), proto, True, precision='bf16', revision=REV)
    enc = lambda s: torch.tensor(tok(s, add_special_tokens=False)['input_ids'], device=model.device)
    res = []
    for r in T:
        item, rec, v = items[r['id']], dict(id=r['id']), None
        v = Verdict(model, tok, item['question'], {})
        prompt, heads = enc(format_prompt(item, proto, mode=prompt_mode, tokenizer=tok)), torch.tensor(r['heads'], device=model.device)
        for length in (64, 16):
            t0 = time.time()
            snaps, used = fill(model, prompt, heads, length)
            sec = time.time() - t0
            for name, s in (('1', snaps[0]), ('2', snaps[min(1, len(snaps) - 1)]), ('3', snaps[min(2, len(snaps) - 1)]), ('all', snaps[-1])):
                a = [cut(i) for i in s]
                rec[f'seq{length}_{name}'] = dict(text=[tok.decode(i) for i in a], yes=judge_all(v, a))
            rec[f'seq{length}_cost'] = dict(passes=used, seconds=round(sec, 2))
        core = item['question'].replace(TAIL, '').strip().rstrip('.')
        x = enc(tok.apply_chat_template([{'role': 'user', 'content': f'{core}. Give 8 different correct answers, one per line, without numbering or explanation.'}], tokenize=False, add_generation_prompt=True))
        n = x.numel()
        x = torch.cat((x, torch.full((64,), MASK, device=x.device)))[None]
        for _ in range(64):  # LLaDA's own greedy low-confidence decoding, one token per step
            z = model(x).logits[0].float(); z[:, MASK] = -torch.inf
            c, best = z.softmax(-1).max(-1)
            i = c.masked_fill(x[0] != MASK, -1).argmax()
            x[0, i] = best[i]
        lines = [re.sub(r'^[\s\d.)*-]+', '', l).strip() for l in re.split(r'\n|,|;', tok.decode(x[0, n:].tolist(), skip_special_tokens=True))]
        lines = [l for l in lines if l][:8]
        rec['list8'] = dict(text=lines, group=[match_coverageqa_group(l, item['answers'], item.get('category')) for l in lines])
        res.append(rec)
        print('FILLED', r['id'], flush=True)
    Path(out).write_text(json.dumps(res, ensure_ascii=False))


if __name__ == '__main__':
    main(*sys.argv[1:4], *map(int, sys.argv[4:]))
