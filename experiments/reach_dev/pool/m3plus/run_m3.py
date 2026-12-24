"""Runner for the M3 screen (PREREG_M3PLUS.md)."""
import argparse, hashlib, json, os
from pathlib import Path
from unittest.mock import patch
import torch

REV, MASK = '08b83a6feb34df1a6011b80c3c00c7563e963b07', 126336
M3 = {'m3': {}, 'm3_left': dict(left=18.), 'm3_floor': dict(floor=.05), 'm3_both': dict(left=18., floor=.05), 'm3_guard': dict(guard=3)}
HEAD = {'m3_v': ({}, True), 'm3b_v': (M3['m3_both'], True), 'm3b_s': (M3['m3_both'], False)}  # PREREG_VERDICT.md: order, verdict
ARMS = [*M3, *HEAD, 'lf_hnr', 'lfstart2', 'tlc10', 'det']


def item_seed(seed, item):
    return seed * 1000003 + int.from_bytes(hashlib.sha256(item['id'].encode()).digest()[:4], 'big') % 100000


@torch.inference_mode()
def main(argv=None, on_item=lambda: None):
    from src import llada_sampler as llada
    from src.data_utils import load_protocol, load_frozen_dataset
    from src.model_loader import load_model_and_tokenizer
    from src.rcd_sampler import build_role_lookup_table
    from experiments.reach_dev.rollout import rollout
    from experiments.reach_dev.leftloop.policy import sample
    from experiments.reach_dev.headstrat.run_hnr import use_prompt, check_prompt
    from experiments.reach_dev.pool.m3plus.policy import run_m3
    from experiments.reach_dev.pool.m3plus.verdict import Verdict, make_head
    from experiments.reach_dev.headstrat.hnr import make_hnr
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--part', type=int, nargs=2, default=[0, 1])
    ap.add_argument('--prompt', choices=['unified_fewshot', 'chat_template'], default='unified_fewshot')
    a = ap.parse_args(argv)
    use_prompt(a.prompt)
    split = json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']
    which = {i: s for s in ('dev_touched', 'val_unseen') for i in split[s]}
    assert len(which) == 50 and not set(which) & set(split['test_unseen'])
    items = sorted(load_frozen_dataset('coverageqa', allowed_ids=set(which)),
                   key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())[:a.limit or None][a.part[0]::a.part[1]]
    proto = load_protocol('configs/r6_protocol.yaml')
    snap = Path(os.environ['HF_HUB_CACHE']) / 'models--GSAI-ML--LLaDA-8B-Instruct' / 'snapshots' / REV
    model, tok = load_model_and_tokenizer(str(snap), proto, True, precision='bf16', revision=REV)
    assert next(model.parameters()).dtype == torch.bfloat16
    table = build_role_lookup_table(tok, model.config.vocab_size, [126081, 126348], mask_token_id=MASK, device=model.device)
    seen = {}
    model.register_forward_pre_hook(lambda m, args, kw: seen.__setitem__('x', args[0] if args else kw['input_ids']), with_kwargs=True)
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.cuda.get_device_name()
    print('READY', device, torch.__version__, len(items), flush=True)
    for seed in a.seeds:
        for item in items:
            line = []
            for arm in a.arms:
                dest = a.out / f"{seed}_{item['id']}_{arm}.json"
                if dest.exists():
                    continue
                args = (model, tok, proto, table, item, seed)
                if arm == 'm3':
                    row = rollout(*args, 'm3')  # partner's code, untouched
                elif arm in M3:
                    row = run_m3(rollout, llada, args, **M3[arm])
                elif arm in HEAD:
                    order, judge = HEAD[arm]
                    verdict = Verdict(model, tok, item['question'], seen) if judge else None
                    g = torch.Generator(device=model.device).manual_seed(item_seed(seed, item))
                    with patch.object(llada, 'sample_candidates_and_rank_stats',
                                      make_head(llada.sample_candidates_and_rank_stats, seen, g, .5, verdict)):
                        row = run_m3(rollout, llada, args, **order)
                    if judge:
                        row.update(verdict_rows=verdict.rows, verdicts={str(t): round(p, 4) for t, p in verdict.p.items()})
                elif arm == 'lf_hnr':
                    g = torch.Generator(device=model.device).manual_seed(item_seed(seed, item))
                    with patch.object(llada, 'sample_candidates_and_rank_stats',
                                      make_hnr(llada.sample_candidates_and_rank_stats, seen, g, predict=False)):
                        row = sample(*args, 'LFstart2', {'start': 2})
                elif arm == 'lfstart2':
                    row = sample(*args, 'LFstart2', {'start': 2})
                else:
                    row = rollout(*args, arm)
                check_prompt(seen, tok, proto, item, a.prompt)
                row.pop('lf_trace', None)
                row.update(arm=arm, prompt_mode=a.prompt, split=which[item['id']], backend=f'{device}_{torch.__version__}')
                dest.with_suffix('.tmp').write_text(json.dumps(row))
                dest.with_suffix('.tmp').replace(dest)
                line.append(f"{arm}:{sum(g is not None for g in row['groups'])}/{len({g for g in row['groups'] if g is not None})}/{row['seconds']:.1f}s")
            print(seed, item['id'], *line, flush=True)
            on_item()


if __name__ == '__main__':
    main()
