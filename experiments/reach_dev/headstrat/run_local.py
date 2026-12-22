"""Local-GPU runner for the head-stratification studies (PREREG_PLUGIN.md, PREREG_LF065.md)."""
import argparse, hashlib, json, time
from pathlib import Path
from unittest.mock import patch
import torch

REV = '08b83a6feb34df1a6011b80c3c00c7563e963b07'


def main():
    from src import llada_sampler as llada
    from src.data_utils import load_protocol, load_frozen_dataset
    from src.model_loader import load_model_and_tokenizer
    from src.rcd_sampler import build_role_lookup_table
    from experiments.reach_dev.rollout import rollout
    from experiments.reach_dev.strat.run import patched
    from experiments.reach_dev.leftloop.policy import sample
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--seeds', type=int, nargs='+', default=[808, 909, 1212, 1313])
    ap.add_argument('--arms', nargs='+', default=['lf065_strat', 'lf065_iid', 'det', 'tlc10', 'egi'])
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    split = json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']
    which = {i: s for s in ('dev_touched', 'val_unseen') for i in split[s]}
    items = sorted(load_frozen_dataset('coverageqa', allowed_ids=set(which)),
                   key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())[:a.limit or None]
    assert a.limit or len(items) == 50
    proto = load_protocol('configs/r6_protocol.yaml')
    import os
    snap = Path(os.environ['HF_HUB_CACHE']) / 'models--GSAI-ML--LLaDA-8B-Instruct' / 'snapshots' / REV
    assert len(list(snap.glob('*.safetensors'))) == 6, snap
    model, tok = load_model_and_tokenizer(str(snap), proto, True, precision='bf16', revision=REV)
    assert next(model.parameters()).dtype == torch.bfloat16
    table = build_role_lookup_table(tok, model.config.vocab_size, [126081, 126348], mask_token_id=126336, device=model.device)
    original = llada.sample_candidates_and_rank_stats

    def chunked(logits, **kw):
        # A30 shares GPU2 with another process: bound the vocab sort. Draws come from inverse_cdf, so results are unchanged.
        kw['rank_chunk_size'] = 1
        return original(logits, **kw)
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.cuda.get_device_name()
    print('READY', device, torch.__version__, flush=True)
    for seed in a.seeds:
        for item in items:
            for arm in a.arms:
                dest = a.out / f"{seed}_{item['id']}_{arm}.json"
                if dest.exists():
                    continue
                base, _, mode = arm.partition('_')
                calls = []
                offset = int.from_bytes(hashlib.sha256(item['id'].encode()).digest()[:4], 'big') % 100000
                with patch.object(llada, 'sample_candidates_and_rank_stats',
                                  patched(chunked, seed * 1000003 + offset,
                                          mode == 'strat', False, calls, {})):
                    if base == 'lf065':
                        row = sample(model, tok, proto, table, item, seed, 'LF065', {'start': 0, 'eta': 0.065})
                        row.pop('lf_trace', None)
                    else:
                        row = rollout(model, tok, proto, table, item, seed, base)
                assert len(calls) == 32 or not mode, (arm, len(calls))
                row.update(arm=arm, split=which[item['id']], backend=f'{device}_{torch.__version__}')
                dest.with_suffix('.tmp').write_text(json.dumps(row))
                dest.with_suffix('.tmp').replace(dest)
                print(seed, item['id'], arm, round(row['seconds'], 1), sum(g is not None for g in row['groups']),
                      [o[0] for o in row['order']], flush=True)
        print('SEED_DONE', seed, flush=True)
    (a.out / 'complete').write_text('ok')


if __name__ == '__main__':
    main()
