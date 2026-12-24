"""Runner for PREREG.md. One generation function for three data sets: 115 new multi-answer questions, open-ended prompts (dev/val), 24 short-answer prompts."""
import argparse, contextlib, hashlib, json, os, time
from pathlib import Path
import torch

REV, MASK, STOPS = '08b83a6feb34df1a6011b80c3c00c7563e963b07', 126336, (126081, 126348)
SIZE = {'newq': (64, 32), 'infchat': (128, 64), 'short': (64, 32)}  # tokens, steps: the partner's settings
ARMS = ['m3_lf', 'tlc_lf', 'm3', 'lfstart2', 'det', 'tlc10', 'risk', 'egi']


def load(data):
    from src.data_utils import load_frozen_dataset
    if data == 'newq':
        return [dict(json.loads(l), split='newq') for l in open(Path(__file__).parents[1] / 'newq/newq.jsonl')]
    if data == 'short':
        return [dict(json.loads(l), split='short24') for l in open('data/short_answer_suite.jsonl') if l.strip()]
    split = json.loads(Path('configs/split_manifest.json').read_text())['splits']['infinity_chat100']
    which = {i: s for s in ('dev_touched', 'val_unseen') for i in split[s]}
    assert len(which) == 50 and not set(which) & set(split['test_unseen'])
    return [dict(r, split=which[r['id']]) for r in load_frozen_dataset('infinity_chat100', allowed_ids=set(which))]


@torch.inference_mode()
def generate(model, tok, proto, table, seen, item, seed, arm, data, mode):
    from src import llada_sampler as llada
    from src.data_utils import format_prompt, strip_generation_text
    from src.metrics.knowledge import match_coverageqa_group
    from experiments.reach_dev.rollout import ARMS as HOST
    from experiments.reach_dev.pool.m3lf.policy import RULES, pair_rule, lfstart2
    n, steps = SIZE[data]
    prompt = format_prompt(item, proto, mode=mode, tokenizer=tok)
    offset = int.from_bytes(hashlib.sha256(item['id'].encode()).digest()[:4], 'big') % 100000
    opts = dict(alg='strict_tpp', temperature=.6, top_p=.95, rank_temperature=.6, rank_apply_top_p=False, exclude_mask_logit=True,
                seed=42 + (seed - 42) * 10000000 + 100 * offset, rcd_role_table=table, max_new_tokens=n, steps=steps)
    opts.update(HOST['m3' if arm in RULES else 'rcd05' if arm == 'lfstart2' else arm])
    log = []
    hook = pair_rule(log, **RULES[arm]) if arm in RULES else lfstart2() if arm == 'lfstart2' else contextlib.nullcontext()
    start = time.monotonic()
    with hook:
        out = llada.generate_llada_batch(model, tok, [prompt] * 8, **opts)
    ids = out['gen_ids'].tolist()
    if out['nfe'] != steps or len(ids) != 8 or any(len(x) != n or MASK in x for x in ids):
        raise RuntimeError('unexpected sampling schedule')
    if seen['x'][:, :-n].tolist() != [tok(prompt, add_special_tokens=False)['input_ids']] * 8:
        raise RuntimeError('prompt mismatch')
    texts = [strip_generation_text(x, item['dataset']) for x in out['texts']]
    row = dict(id=item['id'], seed=seed, arm=arm, data=data, prompt_mode=mode, split=item['split'], seconds=time.monotonic() - start, texts=texts,
               ids=ids, order=out['unmask_steps'].tolist(), floor=log or None)
    if data == 'newq':
        row.update(gold_count=len(item['answers']), groups=[match_coverageqa_group(x, item['answers'], item.get('category')) for x in texts])
    return row


def main(argv=None, on_item=lambda: None):
    from src.data_utils import load_protocol
    from src.model_loader import load_model_and_tokenizer
    from src.rcd_sampler import build_role_lookup_table
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--data', choices=SIZE, required=True)
    ap.add_argument('--prompt', choices=['unified_fewshot', 'chat_template'], required=True)
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--arms', nargs='+', choices=ARMS, required=True)
    ap.add_argument('--split', nargs='+', default=None)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--part', type=int, nargs=2, default=[0, 1])
    a = ap.parse_args(argv)
    items = sorted((r for r in load(a.data) if not a.split or r['split'] in a.split), key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())
    items = items[:a.limit or None][a.part[0]::a.part[1]]
    proto = load_protocol('configs/r6_protocol.yaml')
    snap = Path(os.environ['HF_HUB_CACHE']) / 'models--GSAI-ML--LLaDA-8B-Instruct' / 'snapshots' / REV
    model, tok = load_model_and_tokenizer(str(snap), proto, True, precision='bf16', revision=REV)
    assert next(model.parameters()).dtype == torch.bfloat16
    table = build_role_lookup_table(tok, model.config.vocab_size, list(STOPS), mask_token_id=MASK, device=model.device)
    seen = {}
    model.register_forward_pre_hook(lambda m, args, kw: seen.__setitem__('x', args[0] if args else kw['input_ids']), with_kwargs=True)
    a.out.mkdir(parents=True, exist_ok=True)
    device = f'{torch.cuda.get_device_name()}_{torch.__version__}'
    print('READY', device, len(items), flush=True)
    for seed in a.seeds:
        for item in items:
            for arm in a.arms:
                dest = a.out / f"{a.data}_{a.prompt}_{seed}_{item['id']}_{arm}.json"
                if dest.exists():
                    continue
                row = dict(generate(model, tok, proto, table, seen, item, seed, arm, a.data, a.prompt), backend=device)
                dest.with_suffix('.tmp').write_text(json.dumps(row))
                dest.with_suffix('.tmp').replace(dest)
                print(seed, item['id'], arm, round(row['seconds'], 1), flush=True)  # progress only, no scores in the log
            on_item()


if __name__ == '__main__':
    import sys
    from src import llada_sampler as llada
    if torch.cuda.get_device_properties(0).total_memory < 30e9:  # 24 GB card: ranks computed one row at a time, same distributions
        full = llada.sample_candidates_and_rank_stats
        llada.sample_candidates_and_rank_stats = lambda logits, **kw: full(logits, **{**kw, 'rank_chunk_size': 1})
    main(sys.argv[1:])
