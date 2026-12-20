"""Fork at the answer head: at step 7 open position 0 (if still possible), with a stratified head token.

Arms: det, strat (head token stratified only), fork7 (step only), fork7strat (both), TLC10, EGI.
For the same decoding law, stratifying the one head uniform gives P(some draw in A) >= 1-(1-p(A))**8
for any event A on the final output and keeps each draw's law.
"""
import argparse, json, hashlib, time
from pathlib import Path
from unittest.mock import patch
import torch

M = 8


def uniforms(seed, step, draws, length, strat, device):
    """iid noise everywhere, except one number per draw used for the answer head (column 0).

    That number does not depend on the step, so it is applied whenever position 0 is revealed.
    """
    def gen(key):
        h = hashlib.sha256(f'{seed}:{key}'.encode()).digest()
        return torch.Generator(device=device).manual_seed(int.from_bytes(h[:7], 'big'))

    u = torch.rand(draws, length, generator=gen(step), device=device, dtype=torch.float64)
    g = gen('head')
    head = torch.rand(draws, generator=g, device=device, dtype=torch.float64)
    if strat:
        perm = torch.rand(draws, generator=g, device=device).argsort(0)
        head = (perm.double() + head) / draws
    u[:, 0] = head
    return u


def inverse_cdf(probs, u):
    cdf = probs.double().cumsum(-1)
    x = torch.searchsorted(cdf, (u * cdf[..., -1])[..., None], right=True)[..., 0]
    return x.clamp_max(probs.shape[-1] - 1)


FORK_STEP = 7  # chosen on CoverageQA DEV (seed 404); confirmed here on held-out questions
MASK = 126336


def fork_at_head(max_prob, gen, stop_ids):
    """Rows where position 0 can still be opened: make it the second of the two commits."""
    masked = gen == MASK
    conf = max_prob.masked_fill(~masked, -torch.inf)
    stops = torch.isin(gen, torch.tensor(stop_ids, device=gen.device))
    ok = masked[:, 0] & (masked | stops).all(1) & ~(conf.topk(2).indices == 0).any(1)
    rest = conf.clone()
    rest[:, 0] = -torch.inf
    first = rest.argmax(1)
    out = max_prob.clone()
    rows = ok.nonzero()[:, 0]
    out[rows, first[rows]] = 4.0
    out[rows, 0] = 3.0
    return out, ok


def patched(original, seed, strat, fork, calls, seen):
    def f(logits, **kw):
        out = original(logits, **kw)
        step = len(calls)
        calls.append(step)
        p = out['sample_probs']
        x = inverse_cdf(p, uniforms(seed, step, p.shape[0], p.shape[1], strat, p.device))
        out['x0'] = x
        for name in ('raw', 'sample', 'rank'):
            out[f'chosen_{name}_probs'] = out[f'{name}_probs'].gather(-1, x[..., None])[..., 0]
        assert p.shape[1] == 64
        if fork and step == FORK_STEP:
            out['max_prob'], seen['eligible'] = fork_at_head(out['max_prob'], seen['x'][:, -64:], seen['stops'])
        return out
    return f


def main():
    from src import llada_sampler as llada
    from src.data_utils import load_protocol, load_frozen_dataset
    from src.model_loader import load_model_and_tokenizer
    from src.rcd_sampler import build_role_lookup_table
    from experiments.reach_dev.rollout import rollout, REV

    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--seeds', type=int, nargs='+', default=[404, 505, 606, 101, 202, 707])
    ap.add_argument('--with-test', action='store_true', help='unseal CoverageQA test_unseen (owner approval only)')
    ap.add_argument('--minutes', type=float, default=110)
    a = ap.parse_args()
    split = json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']
    held = set(split['val_unseen']) | (set(split['test_unseen']) if a.with_test else set())
    assert not held & set(split['dev_touched'])
    items = sorted(load_frozen_dataset('coverageqa', allowed_ids=held, allow_test_unseen=a.with_test),
                   key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())
    assert len(items) == (115 if a.with_test else 20)
    proto = load_protocol('configs/r6_protocol.yaml')
    spec = proto['models']['llada_instruct']
    a.out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    model, tok = load_model_and_tokenizer(spec['id'], proto, True, precision='bf16', revision=REV)
    table = build_role_lookup_table(tok, model.config.vocab_size, spec['stop_token_ids'],
                                    mask_token_id=spec['mask_token_id'], device=model.device)
    original = llada.sample_candidates_and_rank_stats
    seen = {'stops': list(spec['stop_token_ids'])}
    model.register_forward_pre_hook(lambda m, args, kwargs: seen.__setitem__(
        'x', args[0] if args else kwargs['input_ids']), with_kwargs=True)
    ours = ['det', 'strat', 'fork7', 'fork7strat']
    for seed in a.seeds:
        for item in items:
            for arm in ['det', 'fork7strat', 'tlc10', 'egi', 'fork7', 'strat']:
                dest = a.out / f"{seed}_{item['id']}_{arm}.json"
                if dest.exists():
                    continue
                if time.monotonic() - start > a.minutes * 60:
                    print('TIME_LIMIT', flush=True)
                    (a.out / 'complete').touch()
                    return
                seen.pop('eligible', None)
                if arm in ours:
                    calls = []
                    offset = int.from_bytes(hashlib.sha256(item['id'].encode()).digest()[:4], 'big') % 100000
                    with patch.object(llada, 'sample_candidates_and_rank_stats',
                                      patched(original, seed * 1000003 + offset, arm.endswith('strat'),
                                              arm.startswith('fork'), calls, seen)):
                        row = rollout(model, tok, proto, table, item, seed, 'det')
                    assert len(calls) == 32
                else:
                    row = rollout(model, tok, proto, table, item, seed, arm)
                if arm.startswith('fork'):
                    row['eligible'] = seen['eligible'].tolist()
                    assert all(o[0] == FORK_STEP + 1 for o, e in zip(row['order'], row['eligible']) if e)
                row.update(arm=arm, split='test' if item['id'] in split['test_unseen'] else 'val')
                dest.with_suffix('.tmp').write_text(json.dumps(row))
                dest.with_suffix('.tmp').replace(dest)
                print(dest.name, round(row['seconds'], 1), row['groups'], sum(row.get('eligible', [])), flush=True)
    (a.out / 'complete').touch()


if __name__ == '__main__':
    main()
