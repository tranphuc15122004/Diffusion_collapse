"""Exploratory CoverageQA DEV fork. Pure Strict Det continuation, no Phase C."""
import argparse
import json
from pathlib import Path
import torch
from src.data_utils import (load_protocol, load_frozen_dataset, format_prompt,
                            strip_generation_text, decode_ids_clipped_at_stop)
from src.model_loader import load_model_and_tokenizer
from src.rcd_sampler import build_role_lookup_table
from src.llada_sampler import get_num_transfer_tokens, compute_rank_distribution_probs
from src.rcd_v2_sampler import select_rcd_v2_positions_batch
from src.rcd_v2_replay import compute_v2_step_budget
from src.phase2f_replay import _fork_slot_seed
from src.metrics.knowledge import match_coverageqa_group
from .policy import remember, score, project

REV = {'llada': '08b83a6feb34df1a6011b80c3c00c7563e963b07',
       'dream': '05334cb9faaf763692dcf9d8737c642be2b2a6ae'}


@torch.inference_mode()
def probe(item, model, tok, proto, arch, spec, table, mode):
    dev = model.device
    pid = item['id']
    mask_id = spec['mask_token_id']
    prompt = format_prompt(item, proto)
    prefix = tok([prompt], return_tensors='pt').input_ids.to(dev)
    x = torch.nn.functional.pad(prefix, (0, 64), value=mask_id)
    ts = torch.linspace(1., 1e-3, 33, device=dev)
    sched = get_num_transfer_tokens(x[:, -64:] == mask_id, 32)[0]

    def budget(z, t):
        return compute_v2_step_budget(arch, int((z[0, -64:] == mask_id).sum()),
                                      t, 32, dream_ts=ts, llada_sched=sched)

    def predict(z):
        dream = arch == 'dream'
        out = model(z, attention_mask='full' if dream else None, use_cache=False)
        lg = (out.logits[:, -65:-1] if dream else out.logits[:, -64:]).float()
        lg[..., mask_id] = -torch.inf
        p, rank = compute_rank_distribution_probs(lg, temperature=.6, top_p=.95,
                                                  rank_temperature=.6, rank_apply_top_p=False)
        m = rank.amax(-1).masked_fill(z[:, -64:] != mask_id, -torch.inf)
        return p, m

    def rng(draw, step, pos):
        return torch.Generator(device=dev).manual_seed(_fork_slot_seed(303, pid, draw, step, pos))

    def write(z, p, slots, step, prefix_step=False):
        for row, positions in enumerate(slots.tolist()):
            draw = -1 if prefix_step else row % 8
            for j in positions:
                z[row, j-64] = torch.multinomial(p[row, j], 1, generator=rng(draw, step, j))

    history, past, first_v2 = [], None, None
    result = dict(id=pid, arch=arch, revision=REV[arch], seed=303, mode=mode, trace=history,
                  gold_count=len(item['answers']))
    for t in range(8):
        p, m = predict(x)
        k = budget(x, t)
        z = x[:, -64:]
        out = select_rcd_v2_positions_batch(max_prob=m, sample_probs=p, gen_tokens=z,
                    gen_mask=z == mask_id, role_table=table, k_per_row=k, step_idx=t,
                    total_steps=32, generator=rng(-2,t,-1), return_distributions=True)
        det = out['row_details'][0]
        met = out['metrics']
        if met['uncertified'].item():
            raise ArithmeticError('uncertified v2')
        if first_v2 is None and met['activated'].item():
            first_v2 = t
        rec = dict(t=t, v2_tv=met['tv_vs_p'].item(), v2_free=met['V_free'].item(),
                   v2_active=met['activated'].item(), boundary=int(out['boundary_pos'][0]))
        history.append(rec)
        result['first_v2_seen'] = first_v2
        if past is not None or mode == 'immediate':
            leads = det['lead_mask_pos']
            if mode == 'first':
                # Fixed t=1 only. Reward placing the lead on the leftmost
                # remaining position ahead of the current committed boundary.
                if t != 1:
                    return result
                b = ((leads == leads[0]) & (leads < rec['boundary'])).double()[None]
            else:
                memory = past if mode == 'persistent' else remember(p, table.lex_mask)
                b = score(p, memory)[:, leads] * (leads < rec['boundary'])
            pi = det['pi'][None]
            q, gain = project(pi, b, *(det[name][None] for name in ('a','c','rbar','rexact')))
            rec.update(bmax=b.max().item(), gain=gain.item(), tv=(q-pi).abs().sum().item()/2)
            if gain.item() > 0:
                break
            if mode == 'first':
                return result
        past = remember(p, table.lex_mask)
        write(x, p, m.topk(k).indices, t, True)
    else:
        return result

    # From the same prefix, resample each lead and its CP suffix in each draw.
    # QA early schedule k<=2. P and proposed share all randomness at matched slots.
    if k not in (1,2):
        raise ValueError(k)
    j = int((q-pi).argmax())
    weight = float((q-pi)[0, j]/(1-pi[0, j]))
    result.update(step=t, target=int(leads[j]), weight=weight, prior=float(pi[0,j]),
                  proposed=float(q[0,j]), kl=float((q*(q.log()-pi.log())).sum()))
    masks = det['mask_pos']
    u = m[0,masks].double()/.15 - 18*out['r'][0,masks].double()
    arms = {'risk': pi[0], 'candidate': q[0],
            'force_diagnostic': torch.nn.functional.one_hot(torch.tensor(j,device=dev),
                                                           len(leads)).double()}
    slots = []
    for law in arms.values():
        for draw in range(8):
            gen = rng(draw,t,-1)
            lead = int(torch.multinomial(law, 1, generator=gen))
            row = [int(leads[lead])]
            if k == 2:
                suffix = u[lead+1:].softmax(0)
                i = int(torch.multinomial(suffix, 1, generator=gen))
                row.append(int(masks[lead+1+i]))
            slots.append(row)
    z = x.repeat(len(slots), 1)
    write(z, p.expand(len(slots),-1,-1), torch.tensor(slots), t)
    for s in range(t+1, 32):
        p, m = predict(z)
        write(z, p, m.topk(budget(z,s)).indices, s)
    ids = z[:, -64:].tolist()
    for h, name in enumerate(arms):
        texts = [strip_generation_text(decode_ids_clipped_at_stop(tok, row, table.stop_ids),
                                      'coverageqa') for row in ids[h*8:h*8+8]]
        result[name] = dict(slots=slots[h*8:h*8+8], texts=texts,
            groups=[match_coverageqa_group(y, item['answers'], item.get('category')) for y in texts])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('arch', choices=list(REV))
    parser.add_argument('--mode', choices=['persistent','current','immediate','first'], default='persistent')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    ids = set(json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']['dev_touched'])
    items = load_frozen_dataset('coverageqa', allowed_ids=ids)
    if len(items) != 30 or {i['id'] for i in items} != ids:
        raise ValueError('Incomplete DEV split')
    proto = load_protocol('configs/r6_protocol.yaml')
    spec = proto['models'][args.arch+'_instruct']
    model, tok = load_model_and_tokenizer(spec['id'], proto, True, precision='bf16', revision=REV[args.arch])
    table = build_role_lookup_table(tok, model.config.vocab_size, spec['stop_token_ids'],
                                    mask_token_id=spec['mask_token_id'], device=model.device)
    with args.out.open('x') as f:
        for item in items:
            r = probe(item, model, tok, proto, args.arch, spec, table, args.mode)
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
            print(r['id'], r.get('step'), r.get('weight'), flush=True)


if __name__ == '__main__':
    main()
