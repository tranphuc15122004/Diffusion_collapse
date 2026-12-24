"""Runner for fill-judge-spread (wide.py) against its hosts and the baselines, on the 50 dev/val questions or on the new questions (pool/newq)."""
import argparse, hashlib, json, os, time
from pathlib import Path
from unittest.mock import patch
import torch

WIDE = {'fjs': dict(), 'fjs_p': dict(mix=.25)}  # fixed in PREREG_FJS.md
ARMS = [*WIDE, 'lf0_vs', 'lfstart2', 'm3', 'det', 'tlc_off32', 'egi_paper', 'list8']


def list8(model, tok, item, seed, mask):
    """Control: one greedy pass asks for eight different answers at once (64 tokens, 64 steps, one row)."""
    import re
    from src.metrics.knowledge import match_coverageqa_group
    from experiments.reach_dev.pool.m3plus.verdict import TAIL
    t0 = time.monotonic()
    core = item['question'].replace(TAIL, '').strip().rstrip('.')
    ask = f'{core}. Give 8 different correct answers, one per line, without numbering or explanation.'
    x = torch.tensor(tok(tok.apply_chat_template([{'role': 'user', 'content': ask}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)['input_ids'], device=model.device)
    n = x.numel()
    x = torch.cat((x, torch.full((64,), mask, device=x.device)))[None]
    for _ in range(64):
        z = model(x).logits[0].float()
        z[:, mask] = -torch.inf
        c, best = z.softmax(-1).max(-1)
        i = c.masked_fill(x[0] != mask, -1).argmax()
        x[0, i] = best[i]
    lines = [re.sub(r'^[\s\d.)*-]+', '', s).strip() for s in re.split(r'\n|,|;', tok.decode(x[0, n:].tolist(), skip_special_tokens=True))]
    texts = ([s for s in lines if s] + [''] * 8)[:8]
    return dict(id=item['id'], seed=seed, gold_count=len(item['answers']), seconds=time.monotonic() - t0, texts=texts, ids=[[0]] * 8, order=None,
                groups=[match_coverageqa_group(s, item['answers'], item.get('category')) if s else None for s in texts])


@torch.inference_mode()
def main(argv=None, on_item=lambda: None):
    from src import llada_sampler as llada
    from src.data_utils import load_protocol, load_frozen_dataset
    from src.model_loader import load_model_and_tokenizer
    from src.rcd_sampler import build_role_lookup_table
    from experiments.reach_dev.rollout import rollout
    from experiments.reach_dev.headstrat.run_hnr import use_prompt, check_prompt, official
    from experiments.reach_dev.pool.m3plus.run_m3 import item_seed
    from experiments.reach_dev.pool.m3plus.verdict import Verdict
    from experiments.reach_dev.pool.lf2plus.head import make_head
    from experiments.reach_dev.pool.lf2plus.run_lf0 import plain as host, sample as host_first
    from experiments.reach_dev.pool.lf2plus.run_lf2 import REV, MASK
    from experiments.reach_dev.pool.lf2plus.wide import make_wide
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--data', choices=['covqa', 'newq'], required=True)
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--part', type=int, nargs=2, default=[0, 1])
    ap.add_argument('--prompt', choices=['unified_fewshot', 'chat_template'], required=True)
    a = ap.parse_args(argv)
    use_prompt(a.prompt)
    if a.data == 'newq':
        items = [json.loads(l) for l in open(Path(__file__).parents[1] / 'newq/newq.jsonl')]
        which = {r['id']: 'newq' for r in items}
    else:
        split = json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']
        which = {i: s for s in ('dev_touched', 'val_unseen') for i in split[s]}
        assert len(which) == 50 and not set(which) & set(split['test_unseen'])
        items = load_frozen_dataset('coverageqa', allowed_ids=set(which))
    items = sorted(items, key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())[:a.limit or None][a.part[0]::a.part[1]]
    proto = load_protocol('configs/r6_protocol.yaml')
    snap = Path(os.environ['HF_HUB_CACHE']) / 'models--GSAI-ML--LLaDA-8B-Instruct' / 'snapshots' / REV
    model, tok = load_model_and_tokenizer(str(snap), proto, True, precision='bf16', revision=REV)
    assert next(model.parameters()).dtype == torch.bfloat16
    table = build_role_lookup_table(tok, model.config.vocab_size, [126081, 126348], mask_token_id=MASK, device=model.device)
    seen = {}
    model.register_forward_pre_hook(lambda m, args, kw: seen.__setitem__('x', args[0] if args else kw['input_ids']), with_kwargs=True)
    a.out.mkdir(parents=True, exist_ok=True)
    device, stats = torch.cuda.get_device_name(), llada.sample_candidates_and_rank_stats
    print('READY', device, torch.__version__, len(items), flush=True)
    for seed in a.seeds:
        for item in items:
            for arm in a.arms:
                dest = a.out / f"{seed}_{item['id']}_{arm}.json"
                if dest.exists():
                    continue
                args = (model, tok, proto, table, item, seed)
                if arm in WIDE or arm == 'lf0_vs':
                    verdict = Verdict(model, tok, item['question'], seen)
                    g, log = torch.Generator(device=model.device).manual_seed(item_seed(seed, item)), {}
                    hook = make_wide(stats, seen, g, model, tok, verdict, log=log, **WIDE[arm]) if arm in WIDE else make_head(stats, seen, g, True, .5, verdict)
                    with patch.object(llada, 'sample_candidates_and_rank_stats', hook):
                        row = host_first(*args, 'LFstart2', {'start': 2})
                    if arm in WIDE:
                        assert sorted(x[0] for x in row['ids']) == sorted(log['heads'][i] for i in log['pick']), 'first tokens were not the chosen ones'
                    row.update(choice=log or None, verdict_rows=verdict.rows)
                elif arm == 'lfstart2':
                    row = host(*args, 'LFstart2', {'start': 2})
                elif arm in ('tlc_off32', 'egi_paper'):
                    row = official(model, tok, proto, item, seed, arm, mode=a.prompt)
                elif arm == 'list8':
                    row = list8(model, tok, item, seed, MASK)
                else:
                    row = rollout(*args, arm)
                if arm != 'list8':
                    check_prompt(seen, tok, proto, item, a.prompt)
                row.pop('lf_trace', None)
                row.update(arm=arm, prompt_mode=a.prompt, split=which[item['id']], backend=f'{device}_{torch.__version__}')
                dest.with_suffix('.tmp').write_text(json.dumps(row))
                dest.with_suffix('.tmp').replace(dest)
                print(seed, item['id'], arm, round(row['seconds'], 1), flush=True)  # progress only, no scores in the log
            on_item()


if __name__ == '__main__':
    main()
