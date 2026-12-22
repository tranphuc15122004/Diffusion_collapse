"""Logging pass for offline head-law replay (PREREG_LOGGING.md).

For every draw and step, store the position-0 candidate law: top-K token ids by raw probability, their raw (T=1)
probabilities and their sampling probabilities (T=0.6, top-p 0.95), plus the drawn candidate and whether position 0
was still masked. The commit step and the law at it do not depend on the head uniform, so any change of head law or
coupling can be replayed exactly for the head token.

Arms (all iid, same noise across arms): lfstart2, prefix17, det, tlc10, egi.
prefix17 = Det (strict_tpp) where positions 1..16 get -1e4 on their selection score while position 0 is masked.
"""
import argparse, hashlib, json, os
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

REV = '08b83a6feb34df1a6011b80c3c00c7563e963b07'
MASK = 126336
K = 128
BUFFER = 17  # gen_len // 4 + 1, fixed a priori by the proposal


def protect(max_prob, gen):
    """While position 0 is masked, push positions 1..BUFFER-1 below every other masked position."""
    out = max_prob.clone()
    rows = gen[:, 0] == MASK
    out[rows, 1:BUFFER] -= 1e4
    return out


def make_logger(original, seen, log, prefix):
    def f(logits, **kw):
        kw['rank_chunk_size'] = 1  # A30 memory; draws come from inverse_cdf, so results are unchanged
        out = original(logits, **kw)
        gen = seen['x'][:, -64:]
        raw = out['raw_probs'][:, 0].float()
        top = raw.topk(K, dim=-1)
        log['ids'].append(top.indices.int().cpu())
        log['raw'].append(top.values.cpu())
        log['sample'].append(out['sample_probs'][:, 0].float().gather(-1, top.indices).cpu())
        log['masked'].append((gen[:, 0] == MASK).cpu())
        if prefix:
            out['max_prob'] = protect(out['max_prob'], gen)
        return out
    return f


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
    ap.add_argument('--seeds', type=int, nargs='+', default=[1414, 1515])
    ap.add_argument('--arms', nargs='+', default=['lfstart2', 'prefix17', 'det', 'tlc10', 'egi'])
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    split = json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']
    which = {i: s for s in ('dev_touched', 'val_unseen') for i in split[s]}
    items = sorted(load_frozen_dataset('coverageqa', allowed_ids=set(which)),
                   key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())[:a.limit or None]
    assert a.limit or len(items) == 50
    proto = load_protocol('configs/r6_protocol.yaml')
    snap = Path(os.environ['HF_HUB_CACHE']) / 'models--GSAI-ML--LLaDA-8B-Instruct' / 'snapshots' / REV
    assert len(list(snap.glob('*.safetensors'))) == 6, snap
    model, tok = load_model_and_tokenizer(str(snap), proto, True, precision='bf16', revision=REV)
    assert next(model.parameters()).dtype == torch.bfloat16
    table = build_role_lookup_table(tok, model.config.vocab_size, [126081, 126348], mask_token_id=MASK, device=model.device)
    seen = {}
    model.register_forward_pre_hook(lambda m, args, kwargs: seen.__setitem__(
        'x', args[0] if args else kwargs['input_ids']), with_kwargs=True)
    original = llada.sample_candidates_and_rank_stats
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.cuda.get_device_name()
    print('READY', device, torch.__version__, flush=True)
    for seed in a.seeds:
        for item in items:
            for arm in a.arms:
                dest = a.out / f"{seed}_{item['id']}_{arm}.json"
                if dest.exists():
                    continue
                calls, log = [], {k: [] for k in ('ids', 'raw', 'sample', 'masked')}
                offset = int.from_bytes(hashlib.sha256(item['id'].encode()).digest()[:4], 'big') % 100000
                f = make_logger(original, seen, log, arm == 'prefix17')
                with patch.object(llada, 'sample_candidates_and_rank_stats',
                                  patched(f, seed * 1000003 + offset, False, False, calls, {})):
                    if arm == 'lfstart2':
                        row = sample(model, tok, proto, table, item, seed, 'LFstart2', {'start': 2})
                        row.pop('lf_trace', None)
                    else:
                        row = rollout(model, tok, proto, table, item, seed, 'det' if arm == 'prefix17' else arm)
                assert len(calls) == 32, (arm, len(calls))
                np.savez_compressed(dest.with_suffix('.npz'), ids=torch.stack(log['ids']).numpy(),
                                    raw=torch.stack(log['raw']).half().numpy(),
                                    sample=torch.stack(log['sample']).half().numpy(),
                                    masked=torch.stack(log['masked']).numpy())
                row.update(arm=arm, split=which[item['id']], backend=f'{device}_{torch.__version__}')
                dest.with_suffix('.tmp').write_text(json.dumps(row))
                dest.with_suffix('.tmp').replace(dest)
                print(seed, item['id'], arm, round(row['seconds'], 1), sum(g is not None for g in row['groups']),
                      [o[0] for o in row['order']], flush=True)
    (a.out / 'complete').write_text('ok')


if __name__ == '__main__':
    main()
