"""Runner for the LFstart2 extensions (PREREG_LF2.md)."""
import argparse, hashlib, json, os
from pathlib import Path
from unittest.mock import patch
import torch

REV, MASK = '08b83a6feb34df1a6011b80c3c00c7563e963b07', 126336
HEAD = {'lf_strat': (True, 1., False), 'lf_v': (False, .5, True), 'lf_vs': (True, .5, True), 'lf_ss': (True, .5, False)}  # strat, power, verdict
ARMS = ['lfstart2', *HEAD, 'm3', 'det', 'tlc_off32']


@torch.inference_mode()
def main(argv=None, on_item=lambda: None):
    from src import llada_sampler as llada
    from src.data_utils import load_protocol, load_frozen_dataset
    from src.model_loader import load_model_and_tokenizer
    from src.rcd_sampler import build_role_lookup_table
    from experiments.reach_dev.rollout import rollout
    from experiments.reach_dev.leftloop.policy import sample
    from experiments.reach_dev.headstrat.run_hnr import use_prompt, check_prompt, official
    from experiments.reach_dev.pool.m3plus.run_m3 import item_seed
    from experiments.reach_dev.pool.m3plus.verdict import Verdict
    from experiments.reach_dev.pool.lf2plus.head import make_head
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--part', type=int, nargs=2, default=[0, 1])
    ap.add_argument('--prompt', choices=['unified_fewshot', 'chat_template'], default='chat_template')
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
            for arm in a.arms:
                dest = a.out / f"{seed}_{item['id']}_{arm}.json"
                if dest.exists():
                    continue
                args = (model, tok, proto, table, item, seed)
                if arm in HEAD:
                    strat, power, judge = HEAD[arm]
                    verdict = Verdict(model, tok, item['question'], seen) if judge else None
                    g = torch.Generator(device=model.device).manual_seed(item_seed(seed, item))
                    with patch.object(llada, 'sample_candidates_and_rank_stats',
                                      make_head(llada.sample_candidates_and_rank_stats, seen, g, strat, power, verdict)):
                        row = sample(*args, 'LFstart2', {'start': 2})
                    if judge:
                        row.update(verdict_rows=verdict.rows, verdicts={str(t): round(p, 4) for t, p in verdict.p.items()})
                elif arm == 'lfstart2':
                    row = sample(*args, 'LFstart2', {'start': 2})
                elif arm == 'tlc_off32':
                    row = official(model, tok, proto, item, seed, arm, mode=a.prompt)
                else:
                    row = rollout(*args, arm)
                check_prompt(seen, tok, proto, item, a.prompt)
                row.pop('lf_trace', None)
                row.update(arm=arm, prompt_mode=a.prompt, split=which[item['id']], backend=f'{device}_{torch.__version__}')
                dest.with_suffix('.tmp').write_text(json.dumps(row))
                dest.with_suffix('.tmp').replace(dest)
                print(seed, item['id'], arm, round(row['seconds'], 1), flush=True)  # progress only, no scores in the log
            on_item()


if __name__ == '__main__':
    main()
