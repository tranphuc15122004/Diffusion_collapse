"""Confirmation run for head-only nucleus repulsion (PREREG_HNR.md) on a local GPU (A30).

Arms in one job: det_hnr, lf_hnr, det, lfstart2, tlc10, egi, sr_det (Self-Repulsion, paper recipe, on Det).
"""
import argparse, hashlib, json, os
from pathlib import Path
from unittest.mock import patch
import torch

REV = '08b83a6feb34df1a6011b80c3c00c7563e963b07'
MASK = 126336
ARMS = ['det_hnr', 'lf_hnr', 'det', 'lfstart2', 'tlc10', 'egi', 'sr_det']


OFFICIAL = {'egi_paper': dict(alg='egi_paper', egi_init_temp=.9, egi_entropy_temp=1.),
            'tlc_off32': dict(alg='official_tlc', tlc_tpos=1., block_length=32),    # authors' default block
            'tlc_off64': dict(alg='official_tlc', tlc_tpos=1., block_length=1024)}  # clamped to 64: full canvas


@torch.inference_mode()
def official(model, tok, proto, item, seed, arm, mode='unified_fewshot', arch='llada', mask=MASK, stops=(126081, 126348), rev=REV):
    """Partner's adapters around the upstream code; same prompt, seed rule, length, steps and grader as rollout()."""
    import time
    from src.data_utils import format_prompt, strip_generation_text
    from src.metrics.knowledge import match_coverageqa_group
    from src.official_baselines.adapters import generate_official_baseline_batch
    prompt = format_prompt(item, proto, mode=mode, tokenizer=tok)
    offset = int.from_bytes(hashlib.sha256(item['id'].encode()).digest()[:4], 'big') % 100000
    item_seed = 42 + (seed - 42) * 10000000 + 100 * offset
    start = time.monotonic()
    out = generate_official_baseline_batch(model, tok, [prompt] * 8, arch=arch, max_new_tokens=64, steps=32,
        temperature=.6, top_p=.95, rank_temperature=.6, exclude_mask_logit=True, mask_token_id=mask,
        stop_token_ids=stops, seed=item_seed, **OFFICIAL[arm])
    ids = out['gen_ids'].tolist()
    left = sum(x.count(mask) for x in ids)  # upstream TLC does not ban the mask token: recorded, not hidden
    if len(ids) != 8 or any(len(x) != 64 for x in ids) or (arm == 'egi_paper' and left) or (out['nfe'] != 32 and not left):
        raise RuntimeError(f"Unexpected sampling schedule {arm} nfe={out['nfe']} mask_left={left}")
    texts = [strip_generation_text(x, 'coverageqa') for x in out['texts']]
    groups = [match_coverageqa_group(x, item['answers'], item.get('category')) for x in texts]
    order = out.get('unmask_steps')
    return dict(id=item['id'], seed=seed, item_seed=item_seed, arm=arm, gold_count=len(item['answers']), revision=rev,
                nfe=out['nfe'], mask_left=left, seconds=time.monotonic() - start, texts=texts, groups=groups, ids=ids,
                meta=out.get('official_baseline_meta'), order=order.tolist() if order is not None else None)


def use_prompt(mode):
    """Make rollout() and every host built on it use this prompt format."""
    from experiments.reach_dev import rollout as base
    from src.data_utils import format_prompt
    base.format_prompt = lambda item, proto, mode_=None, tokenizer=None, **kw: format_prompt(item, proto, mode=mode, tokenizer=tokenizer)


def check_prompt(seen, tok, proto, item, mode):
    """The last forward pass must have used exactly this prompt, whatever the arm."""
    from src.data_utils import format_prompt
    want = tok(format_prompt(item, proto, mode=mode, tokenizer=tok), add_special_tokens=False)['input_ids']
    if seen['x'][:, :-64].tolist() != [want] * 8:
        raise RuntimeError('prompt mismatch between arms')


def main(argv=None, on_item=lambda: None):
    from src import llada_sampler as llada
    from src.data_utils import load_protocol, load_frozen_dataset
    from src.model_loader import load_model_and_tokenizer
    from src.rcd_sampler import build_role_lookup_table
    from experiments.reach_dev.rollout import rollout
    from experiments.reach_dev.leftloop.policy import sample
    from experiments.reach_dev.headstrat.hnr import make_hnr
    from experiments.reach_dev.headstrat.srep import make_sr
    from experiments.reach_dev.headstrat import srep
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--arms', nargs='+', default=ARMS)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--prompt', choices=['unified_fewshot', 'chat_template'], default='unified_fewshot')
    ap.add_argument('--split', choices=['dev_val', 'test_unseen'], default='dev_val')  # test: PREREG_TEST.md, owner approved, once
    a = ap.parse_args(argv)
    test = a.split == 'test_unseen'
    use_prompt(a.prompt)
    split = json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']
    which = {i: s for s in (('test_unseen',) if test else ('dev_touched', 'val_unseen')) for i in split[s]}
    items = sorted(load_frozen_dataset('coverageqa', allowed_ids=set(which), allow_test_unseen=test),
                   key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())[:a.limit or None]
    assert a.limit or len(items) == (95 if test else 50)
    proto = load_protocol('configs/r6_protocol.yaml')
    snap = Path(os.environ['HF_HUB_CACHE']) / 'models--GSAI-ML--LLaDA-8B-Instruct' / 'snapshots' / REV
    model, tok = load_model_and_tokenizer(str(snap), proto, True, precision='bf16', revision=REV)
    assert next(model.parameters()).dtype == torch.bfloat16
    table = build_role_lookup_table(tok, model.config.vocab_size, [126081, 126348], mask_token_id=MASK, device=model.device)
    seen = {}
    model.register_forward_pre_hook(lambda m, args, kwargs: seen.__setitem__(
        'x', args[0] if args else kwargs['input_ids']), with_kwargs=True)
    original = llada.sample_candidates_and_rank_stats

    def chunked(logits, **kw):
        kw['rank_chunk_size'] = 1  # A30 memory; same distributions
        return original(logits, **kw)

    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.cuda.get_device_name()
    print('READY', device, torch.__version__, flush=True)
    for seed in a.seeds:
        for item in items:
            offset = int.from_bytes(hashlib.sha256(item['id'].encode()).digest()[:4], 'big') % 100000
            for arm in a.arms:
                dest = a.out / f"{seed}_{item['id']}_{arm}.json"
                if dest.exists():
                    continue
                g = torch.Generator(device=model.device).manual_seed(seed * 1000003 + offset)
                if arm in ('det', 'tlc10', 'egi'):
                    with patch.object(llada, 'sample_candidates_and_rank_stats', chunked):
                        row = rollout(model, tok, proto, table, item, seed, arm)
                elif arm in OFFICIAL:
                    row = official(model, tok, proto, item, seed, arm, mode=a.prompt)
                elif arm == 'lfstart2':
                    with patch.object(llada, 'sample_candidates_and_rank_stats', chunked):
                        row = sample(model, tok, proto, table, item, seed, 'LFstart2', {'start': 2})
                elif arm == 'det_hnr':
                    with patch.object(llada, 'sample_candidates_and_rank_stats', make_hnr(chunked, seen, g)):
                        row = rollout(model, tok, proto, table, item, seed, 'det')
                elif arm == 'lf_hnr':
                    with patch.object(llada, 'sample_candidates_and_rank_stats', make_hnr(chunked, seen, g, predict=False)):
                        row = sample(model, tok, proto, table, item, seed, 'LFstart2', {'start': 2})
                elif arm in ('tlc10_hnr', 'egi_hnr'):
                    with patch.object(llada, 'sample_candidates_and_rank_stats', make_hnr(chunked, seen, g, predict=False)):
                        row = rollout(model, tok, proto, table, item, seed, arm[:-4])
                elif arm.startswith('sr_lf'):  # sr_lf<lambda>[x]: Self-Repulsion on LFstart2; x = stop tokens exempt
                    lam, ex = float(arm[5:].rstrip('x')), (126081, 126348) if arm.endswith('x') else ()
                    with patch.object(srep, 'LAMBDA', lam), patch.object(
                            llada, 'sample_candidates_and_rank_stats',
                            make_sr(chunked, seen, {}, llada.compute_rank_distribution_probs, per_step=0, generator=g, exempt=ex)):
                        row = sample(model, tok, proto, table, item, seed, 'LFstart2', {'start': 2})
                elif arm in ('hnr10', 'hnr10c'):
                    with patch.object(llada, 'sample_candidates_and_rank_stats',
                                      make_hnr(chunked, seen, g, predict=False, rho=0.1, cold_tail=arm == 'hnr10c')):
                        row = sample(model, tok, proto, table, item, seed, 'LFstart2', {'start': 2})
                elif arm == 'det_c':  # control: Det with every position but the head greedy
                    def cold(logits, **kw):
                        out = chunked(logits, **kw)
                        out['x0'] = torch.cat([out['x0'][:, :1], out['sample_probs'][:, 1:].argmax(-1)], 1)
                        for name in ('raw', 'sample', 'rank'):
                            out[f'chosen_{name}_probs'] = out[f'{name}_probs'].gather(-1, out['x0'][..., None])[..., 0]
                        return out
                    with patch.object(llada, 'sample_candidates_and_rank_stats', cold):
                        row = rollout(model, tok, proto, table, item, seed, 'det')
                elif arm == 'lf_soft2':
                    with patch.object(llada, 'sample_candidates_and_rank_stats',
                                      make_hnr(chunked, seen, g, predict=False, soft=2.0)):
                        row = sample(model, tok, proto, table, item, seed, 'LFstart2', {'start': 2})
                elif arm in ('sr_det1', 'sr_det4', 'sr_det16'):
                    with patch.object(srep, 'LAMBDA', float(arm[6:])), patch.object(
                            llada, 'sample_candidates_and_rank_stats',
                            make_sr(chunked, seen, {}, llada.compute_rank_distribution_probs, generator=g)):
                        row = rollout(model, tok, proto, table, item, seed, 'det')
                elif arm == 'sr_det':
                    with patch.object(llada, 'sample_candidates_and_rank_stats',
                                      make_sr(chunked, seen, {}, llada.compute_rank_distribution_probs, generator=g)):
                        row = rollout(model, tok, proto, table, item, seed, 'det')
                check_prompt(seen, tok, proto, item, a.prompt)
                row.pop('lf_trace', None)
                row.update(arm=arm, prompt_mode=a.prompt, split=which[item['id']], backend=f'{device}_{torch.__version__}')
                dest.with_suffix('.tmp').write_text(json.dumps(row))
                dest.with_suffix('.tmp').replace(dest)
                # test run: the log shows progress only, never scores
                print(seed, item['id'], arm, round(row['seconds'], 1), *([] if test else [
                    sum(x is not None for x in row['groups']), len({x for x in row['groups'] if x is not None})]), flush=True)
            on_item()
    (a.out / f'complete_{"_".join(map(str, a.seeds))}').write_text('ok')


if __name__ == '__main__':
    main()
