"""run.main plus the paper versions of EGI and TLC with the partner's settings, for reference rows on open-ended prompts (no criterion uses them). usage: as run.py"""
import hashlib, sys, time
import torch
from src import llada_sampler as llada
from experiments.reach_dev.pool.m3lf import run

OFFICIAL = {'egi_paper': dict(alg='egi_paper', egi_init_temp=.9, egi_entropy_temp=1.), 'tlc_off32': dict(alg='official_tlc', tlc_tpos=1., block_length=32)}
plain = run.generate


@torch.inference_mode()
def generate(model, tok, proto, table, seen, item, seed, arm, data, mode):
    if arm not in OFFICIAL:
        return plain(model, tok, proto, table, seen, item, seed, arm, data, mode)
    from src.data_utils import format_prompt, strip_generation_text
    from src.official_baselines.adapters import generate_official_baseline_batch
    n, steps = run.SIZE[data]
    offset = int.from_bytes(hashlib.sha256(item['id'].encode()).digest()[:4], 'big') % 100000
    start = time.monotonic()
    out = generate_official_baseline_batch(model, tok, [format_prompt(item, proto, mode=mode, tokenizer=tok)] * 8, arch='llada', max_new_tokens=n, steps=steps, temperature=.6, top_p=.95,
                                           rank_temperature=.6, exclude_mask_logit=True, mask_token_id=run.MASK, stop_token_ids=run.STOPS, seed=42 + (seed - 42) * 10000000 + 100 * offset, **OFFICIAL[arm])
    ids, order = out['gen_ids'].tolist(), out.get('unmask_steps')
    assert out['nfe'] == steps and len(ids) == 8 and all(len(x) == n for x in ids)
    return dict(id=item['id'], seed=seed, arm=arm, data=data, prompt_mode=mode, split=item['split'], seconds=time.monotonic() - start,
                texts=[strip_generation_text(x, item['dataset']) for x in out['texts']], ids=ids, order=order.tolist() if order is not None else None, floor=None)


if __name__ == '__main__':
    run.generate, run.ARMS = generate, [*run.ARMS, *OFFICIAL]
    if torch.cuda.get_device_properties(0).total_memory < 30e9:
        full = llada.sample_candidates_and_rank_stats
        llada.sample_candidates_and_rank_stats = lambda logits, **kw: full(logits, **{**kw, 'rank_chunk_size': 1})
    run.main(sys.argv[1:])
