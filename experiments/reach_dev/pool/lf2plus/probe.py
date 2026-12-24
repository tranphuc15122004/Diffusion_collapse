"""Candidate table at step 0 (exploratory, 50 dev/val questions). For the top-32 first tokens of the model's own law:
    open   P(yes | question, first token + 3 masks), the signal of lf0_vs
    text1  answer filled by one extra forward (argmax of the all-mask canvas given the first token), full1 = P(yes | that whole answer)
    label  LFstart2 run with this first token forced at step 0: text, matched gold group, final = P(yes | that whole answer)
Every way of dividing eight draws over first tokens can then be replayed without the model. usage: probe.py out --seeds 1 --prompt P [--part i n]"""
import argparse, hashlib, json, os, time
from pathlib import Path
from unittest.mock import patch
import torch

TOP, STOPS = 32, (126081, 126348)


def cut(ids):
    ids = list(ids)
    return ids[:next((i for i, t in enumerate(ids) if t in STOPS), len(ids))][:12]


def judge_all(verdict, answers):
    """P(yes) for whole answers, batched by length because the model takes no padding."""
    from experiments.reach_dev.pool.m3plus.verdict import YES, NO, MASK, EOS
    todo, out = {}, {}
    for a in answers:
        if a:
            todo.setdefault(len(a), set()).add(tuple(a))
    for group in todo.values():
        group = sorted(group)
        for i in range(0, len(group), 8):
            x = torch.tensor([verdict.pre + list(a) + verdict.post + [MASK, EOS] for a in group[i:i + 8]], device=verdict.model.device)
            z = verdict.model(x).logits[:, -2].float()
            out.update(zip(group[i:i + 8], torch.sigmoid(z[:, YES].logsumexp(-1) - z[:, NO].logsumexp(-1)).tolist()))
    return [round(out[tuple(a)], 4) if a else None for a in answers]


@torch.inference_mode()
def main(argv=None, on_item=lambda: None):
    from src import llada_sampler as llada
    from src.data_utils import load_protocol, load_frozen_dataset
    from src.model_loader import load_model_and_tokenizer
    from src.rcd_sampler import build_role_lookup_table
    from experiments.reach_dev.headstrat.run_hnr import use_prompt, check_prompt
    from experiments.reach_dev.pool.m3plus.verdict import Verdict
    from experiments.reach_dev.pool.lf2plus.run_lf0 import sample
    from experiments.reach_dev.pool.lf2plus.run_lf2 import REV, MASK
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path); ap.add_argument('--seeds', type=int, nargs=1, required=True); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--part', type=int, nargs=2, default=[0, 1]); ap.add_argument('--prompt', choices=['unified_fewshot', 'chat_template'], required=True)
    a = ap.parse_args(argv)
    use_prompt(a.prompt)
    split = json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']
    allowed = {i for s in ('dev_touched', 'val_unseen') for i in split[s]}
    assert len(allowed) == 50 and not allowed & set(split['test_unseen'])
    items = sorted(load_frozen_dataset('coverageqa', allowed_ids=allowed), key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())[:a.limit or None][a.part[0]::a.part[1]]
    proto = load_protocol('configs/r6_protocol.yaml')
    snap = Path(os.environ['HF_HUB_CACHE']) / 'models--GSAI-ML--LLaDA-8B-Instruct' / 'snapshots' / REV
    model, tok = load_model_and_tokenizer(str(snap), proto, True, precision='bf16', revision=REV)
    table = build_role_lookup_table(tok, model.config.vocab_size, list(STOPS), mask_token_id=MASK, device=model.device)
    seen = {}
    model.register_forward_pre_hook(lambda m, args, kw: seen.__setitem__('x', args[0] if args else kw['input_ids']), with_kwargs=True)
    a.out.mkdir(parents=True, exist_ok=True)
    print('READY', torch.cuda.get_device_name(), len(items), flush=True)
    host = llada.sample_candidates_and_rank_stats
    for item in items:
        dest = a.out / f"{a.seeds[0]}_{item['id']}_probe.json"
        if dest.exists():
            continue
        t0, S = time.time(), {}
        for c in range(TOP // 8):
            def forced(logits, **kw):
                out = host(logits, **kw)
                here = seen['x'][:, -logits.shape[1]:]
                if (here[:, 0] == MASK).all():
                    if not S:  # step 0: every row is the same all-mask canvas
                        p = logits[0, 0].float().softmax(-1)
                        p[MASK] = 0
                        S['p'], S['ids'] = p.topk(TOP)
                        S['q'] = out['sample_probs'][0, 0][S['ids']]
                        S['prompt'] = seen['x'][0, :-logits.shape[1]].clone()
                        S['n'] = logits.shape[1]
                    x0 = out['x0'].clone()
                    x0[:, 0] = S['ids'][8 * c:8 * c + 8]
                    out['x0'] = x0
                    for name in ('raw', 'sample', 'rank'):
                        out[f'chosen_{name}_probs'] = out[f'{name}_probs'].gather(-1, x0[..., None])[..., 0]
                return out
            with patch.object(llada, 'sample_candidates_and_rank_stats', forced):
                row = sample(model, tok, proto, table, item, a.seeds[0], 'LFstart2', {'start': 2})
            assert [x[0] for x in row['ids']] == S['ids'][8 * c:8 * c + 8].tolist(), 'first token was not forced'
            S.setdefault('rows', []).append(row)
        check_prompt(seen, tok, proto, item, a.prompt)
        ids = S['ids'].tolist()
        verdict = Verdict(model, tok, item['question'], seen)
        canvas = torch.full((TOP, S['n']), MASK, device=model.device)
        canvas[:, 0] = S['ids']
        x = torch.cat((S['prompt'].expand(TOP, -1), canvas), 1)
        fill = torch.cat([model(b).logits[:, -S['n']:].argmax(-1) for b in x.split(8)])
        fill[:, 0] = S['ids']
        one = [cut(f) for f in fill.tolist()]
        last = [cut(i) for r in S['rows'] for i in r['ids']]
        res = dict(id=item['id'], seed=a.seeds[0], prompt_mode=a.prompt, gold_count=S['rows'][0]['gold_count'], heads=ids, p=[round(v, 6) for v in S['p'].tolist()],
                   q=[round(v, 6) for v in S['q'].tolist()], open=[round(v, 4) for v in verdict(ids)], text1=[tok.decode(i) for i in one], full1=judge_all(verdict, one),
                   text=[t for r in S['rows'] for t in r['texts']], group=[g for r in S['rows'] for g in r['groups']], final=judge_all(verdict, last), seconds=time.time() - t0)
        dest.with_suffix('.tmp').write_text(json.dumps(res, ensure_ascii=False))
        dest.with_suffix('.tmp').replace(dest)
        print('PROBED', item['id'], round(res['seconds'], 1), flush=True)
        on_item()


if __name__ == '__main__':
    main()
