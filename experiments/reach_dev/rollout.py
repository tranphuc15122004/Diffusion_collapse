"""Full LLaDA generations. Run in a standalone, single-threaded process on DEV."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch
from src import llada_sampler as llada, rcd_v2_sampler as v2
from src.data_utils import load_protocol, load_frozen_dataset, format_prompt, strip_generation_text
from src.metrics.knowledge import match_coverageqa_group
from src.model_loader import load_model_and_tokenizer
from src.rcd_sampler import build_role_lookup_table
from .policy import remember, score, project

REV = '08b83a6feb34df1a6011b80c3c00c7563e963b07'
RAC = dict(rac_enable=True, rac_prior='pl15', rac_risk_mode='all',
           rac_u_mode='visible', rac_interaction_mode='joint')
ARMS = {
    'pac': dict(rcd_v2_enable=True),
    'v2': dict(rcd_v2_enable=True),
    'risk': dict(rcd_v2_enable=True, rcd_v2_config=v2.RCDv2Config(intervention_enable=False)),
    'det': {},
    'm3': dict(**RAC, rac_alpha=3., rac_gamma=18.),
    'rcd05': dict(rcd_enable=True, rcd_eta=.05, rcd_floor_mode='squared'),
    'pl15': dict(**RAC, rac_alpha=0., rac_gamma=0.),
    'egi': dict(alg='egi'),
    'tlc10': dict(alg='tlc', tlc_tpos=1.),
    'current': dict(rcd_v2_enable=True),
}
official_solver = v2.solve_rcd_v2_dual_batch
official_selector = v2.select_rcd_v2_positions_batch


def pac_solve(**kw):
    """Replace only the lead optimization. No v2 dual certificate is claimed for PAC."""
    eligible = kw['solve_mask']
    res = official_solver(**dict(kw, solve_mask=torch.zeros_like(eligible)))
    if not eligible.any():
        return res
    pi, b, a, c, rb, re = (kw[k] for k in ('pi','g','a','c','rbar','rexact'))
    proposal, gain = project(pi, b, a, c, rb, re)
    active = eligible & (gain > 0)
    q = torch.where(active[:, None], proposal, pi)
    kl = (q * (q.log() - kw['log_pi'])).sum(-1)
    violations = torch.stack([kl-.75, ((.95*pi-q)*a).sum(-1), ((pi-q)*c).sum(-1)-.15,
                              ((q-pi)*rb).sum(-1)-.01, ((q-pi)*re).sum(-1)-.01,
                              (q.sum(-1)-1).abs(), -q.amin(-1)])
    if not torch.isfinite(violations).all() or violations.max() > 1e-8:
        raise ArithmeticError('PAC violates feasibility')
    res.update(q=q, activated=active, kl_vs_p=kl, primal_viol=violations.amax(0),
               skip_reasons=['pac' if x else 'below_gain' for x in active.tolist()])
    return res


class Trace:
    def __init__(self, arm):
        self.arm, self.previous, self.events = arm, None, []
        self.screens = {}

    def select(self, **kw):
        t, p = kw['step_idx'], kw['sample_probs']
        with ExitStack() as ctx:
            if self.arm in ('pac', 'current'):
                b = torch.zeros_like(kw['max_prob'], dtype=torch.float64)
                if t < 8:
                    now = remember(p, kw['role_table'].lex_mask)
                    if t > 0:
                        b = score(p, self.previous if self.arm == 'pac' else now)
                    self.previous = now
                ctx.enter_context(patch.object(v2, 'compute_score_from_signals',
                    lambda sig, before, score_mode: b * before))
                ctx.enter_context(patch.object(v2, 'solve_rcd_v2_dual_batch', pac_solve))
            out = official_selector(**kw)
        met = out['metrics']
        if met['uncertified'].any():
            raise ArithmeticError('Uncertified v2 solution')
        if t < 8:
            for name in met['skip_reasons']:
                self.screens[name] = self.screens.get(name, 0) + 1
            for i in torch.where(met['activated'])[0].tolist():
                keys = ['tv_vs_p','kl_vs_p','delta_g','lead_slot','mu_c','q_c',
                        'mu_rexact','exp_rexact','mu_a','q_a','primal_viol']
                if self.arm == 'v2':
                    keys.extend(['V_free','dual_gap'])
                self.events.append(dict(t=t, draw=i, **{k:met[k][i].item() for k in keys}))
        return out


@torch.inference_mode()
def rollout(model, tok, proto, table, item, seed, arm):
    prompt = format_prompt(item, proto, mode='unified_fewshot', tokenizer=tok)
    offset = int.from_bytes(hashlib.sha256(item['id'].encode()).digest()[:4], 'big') % 100000
    item_seed = 42 + (seed-42)*10000000 + 100*offset
    trace = Trace(arm)
    opts = dict(alg='strict_tpp', temperature=.6, top_p=.95, rank_temperature=.6,
                rank_apply_top_p=False, exclude_mask_logit=True, seed=item_seed,
                rcd_role_table=table, max_new_tokens=64, steps=32)
    opts.update(ARMS[arm])
    start = time.monotonic()
    with patch.object(llada, 'select_rcd_v2_positions_batch', trace.select):
        out = llada.generate_llada_batch(model, tok, [prompt]*8, **opts)
    ids = out['gen_ids'].tolist()
    if out['nfe'] != 32 or len(ids) != 8 or any(len(x)!=64 or 126336 in x for x in ids):
        raise RuntimeError('Unexpected sampling schedule')
    if len({e['draw'] for e in trace.events}) != len(trace.events):
        raise RuntimeError('More than one intervention')
    texts = [strip_generation_text(x, 'coverageqa') for x in out['texts']]
    groups = [match_coverageqa_group(x, item['answers'], item.get('category')) for x in texts]
    return dict(id=item['id'], seed=seed, item_seed=item_seed, arm=arm, gold_count=len(item['answers']),
                revision=REV, nfe=out['nfe'], seconds=time.monotonic()-start, texts=texts,
                groups=groups, ids=ids, events=trace.events, screens=trace.screens,
                order=out['unmask_steps'].tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--arms', nargs='+', choices=list(ARMS), default=list(ARMS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[101,202])
    args = parser.parse_args()
    ids = set(json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']['dev_touched'])
    items = list(load_frozen_dataset('coverageqa', allowed_ids=ids))
    if len(items) != 30 or {i['id'] for i in items} != ids:
        raise ValueError('Incomplete DEV split')
    proto = load_protocol('configs/r6_protocol.yaml')
    spec = proto['models']['llada_instruct']
    args.out.mkdir(parents=True, exist_ok=True)
    print(torch.cuda.get_device_name(0), torch.__version__, spec['id'], REV, flush=True)
    model, tok = load_model_and_tokenizer(spec['id'], proto, True, precision='bf16', revision=REV)
    table = build_role_lookup_table(tok, model.config.vocab_size, spec['stop_token_ids'],
                                    mask_token_id=spec['mask_token_id'], device=model.device)
    for seed in args.seeds:
        for i, item in enumerate(items):
            for arm in args.arms:
                dest = args.out / f'{seed}_{i:02}_{arm}.json'
                if dest.exists():
                    old = json.loads(dest.read_text())
                    if (old['id'],old['arm'],old['seed'],old['revision']) != (item['id'],arm,seed,REV):
                        raise ValueError(dest)
                    continue
                row = rollout(model, tok, proto, table, item, seed, arm)
                tmp = dest.with_suffix('.tmp')
                tmp.write_text(json.dumps(row, allow_nan=False))
                tmp.replace(dest)
                print(dest, round(row['seconds'],2), row['groups'], len(row['events']), flush=True)


if __name__ == '__main__':
    main()
