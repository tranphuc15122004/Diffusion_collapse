#!/usr/bin/env python3
"""Run Stage II Phase II-A1/A2 Matched-State Mechanism Replay (`val_unseen` only, 0 test leakage).

Evaluates 12 commitment policies side-by-side at identical states `z_t` along both
`strict_det` and `strict_pl20` reference trajectories (pre-top-p standardized ranking)
and logs per-prompt A2 narrow/wide proxy diagnostics.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_benchmark import compute_item_seed, select_items
from src.data_utils import format_prompt, load_protocol, resolve_model_spec
from src.llada_sampler import compute_rank_distribution_probs, get_num_transfer_tokens
from src.model_loader import load_model_and_tokenizer, unload_model
from src.phase2a_replay import Phase2AReplayAccumulator


def _advance_reference_row(
    x_row_gen: torch.Tensor,
    gen_mask_row: torch.Tensor,
    x0_row: torch.Tensor,
    stpp_scores_row: torch.Tensor,
    k_tok: int,
    ref_policy: str,
    generator: torch.Generator,
) -> None:
    if k_tok <= 0:
        return
    m_idx = torch.where(gen_mask_row)[0]
    n_m = int(m_idx.numel())
    if n_m <= 0:
        return
    if k_tok >= n_m:
        x_row_gen[m_idx] = x0_row[m_idx]
        return
    if ref_policy == "strict_det":
        sel = torch.topk(stpp_scores_row.masked_fill(~gen_mask_row, float("-inf")), k=k_tok).indices
    elif ref_policy == "strict_pl20":
        lw = stpp_scores_row[m_idx].double() / 0.20
        probs = F.softmax(lw - lw.max(), dim=-1).clamp_min(1e-12)
        probs = probs / probs.sum()
        pick = torch.multinomial(probs, num_samples=k_tok, replacement=False, generator=generator)
        sel = m_idx[pick]
    else:
        raise ValueError(f"Unsupported ref_policy='{ref_policy}'")
    x_row_gen[sel] = x0_row[sel]


@torch.no_grad()
def _replay_sequence(
    model: Any,
    tok: Any,
    prompts: list[str],
    *,
    arch: str,
    max_new_tokens: int,
    steps: int,
    temperature: float,
    top_p: float,
    ref_policy: str,
    stop_ids: tuple[int, ...],
    mask_tok_id: int,
    seed: int,
    n_resamples: int,
    beta: float,
    lam: float,
    acc: Phase2AReplayAccumulator,
) -> None:
    torch.manual_seed(seed)
    gen_rng = torch.Generator(device=model.device).manual_seed(seed ^ 0x517CC1B7)
    enc = tok(prompts, return_tensors="pt", padding=True)
    input_ids = enc["input_ids"].to(model.device)
    attn_mask = enc["attention_mask"].to(model.device)
    bsz, prompt_len = input_ids.shape

    if arch == "dream":
        x = F.pad(input_ids, (0, max_new_tokens), value=mask_tok_id)
        if torch.any(attn_mask == 0):
            full_mask = F.pad(attn_mask, (0, max_new_tokens), value=1)
            tok_idx = full_mask.long().cumsum(-1) - 1
            tok_idx.masked_fill_(full_mask == 0, 1)
            attn_arg: Any = torch.logical_and(full_mask.unsqueeze(1).unsqueeze(-2), full_mask.unsqueeze(1).unsqueeze(-1))
        else:
            tok_idx = None
            attn_arg = "full"
        timesteps = torch.linspace(1.0, 1e-3, steps + 1, device=x.device)
    elif arch == "llada":
        x = torch.full((bsz, prompt_len + max_new_tokens), mask_tok_id, dtype=torch.long, device=model.device)
        x[:, :prompt_len] = input_ids
        full_mask = torch.cat([attn_mask, torch.ones((bsz, max_new_tokens), dtype=attn_mask.dtype, device=model.device)], dim=1)
        use_attn = full_mask if bool(torch.any(attn_mask == 0)) else None
        num_transfer = get_num_transfer_tokens(x[:, prompt_len:] == mask_tok_id, steps)
    else:
        raise ValueError(f"Unsupported arch='{arch}'")

    prev_r: list[torch.Tensor | None] | None = None
    for i in range(steps):
        if arch == "dream":
            mask_idx = x == mask_tok_id
            out_m = model(x, attention_mask=attn_arg, tok_idx=tok_idx)
            logits = torch.cat([out_m.logits[:, :1], out_m.logits[:, :-1]], dim=1)
            gen_logits = logits[:, prompt_len:, :].float()
            gen_mask = mask_idx[:, prompt_len:]
            t, s = timesteps[i], timesteps[i + 1]
            num_mask = mask_idx.sum() / bsz
            k_base = int(num_mask * (1.0 - s / t)) if i < steps - 1 else int(num_mask)
            k_list = [min(k_base, int(gen_mask[r].sum().item())) for r in range(bsz)]
        else:
            outputs = model(x, attention_mask=use_attn, use_cache=False)
            gen_logits = outputs.logits[:, prompt_len:, :].float()
            gen_mask = (x == mask_tok_id)[:, prompt_len:]
            k_list = [min(int(num_transfer[r, i].item()), int(gen_mask[r].sum().item())) for r in range(bsz)]

        gen_tokens = x[:, prompt_len:]
        prev_r = acc.record_step(
            gen_logits,
            gen_tokens,
            gen_mask,
            k_list,
            step_idx=i,
            total_steps=steps,
            temperature=temperature,
            top_p=top_p,
            n_candidate_resamples=n_resamples,
            prev_content_probs=prev_r,
            generator=gen_rng,
            beta=beta,
            lam=lam,
        )

        # Advance reference trajectory under pre-top-p Strict TPP
        sample_p, rank_p_pre = compute_rank_distribution_probs(
            gen_logits,
            temperature=temperature,
            top_p=top_p,
            rank_temperature=temperature if temperature > 0.0 else None,
            rank_apply_top_p=False,
        )
        if temperature > 0.0:
            x0 = torch.multinomial(sample_p.reshape(-1, sample_p.shape[-1]), 1, generator=gen_rng).view(bsz, max_new_tokens)
        else:
            x0 = torch.argmax(sample_p, dim=-1)
        stpp_scores = rank_p_pre.max(dim=-1).values
        for r in range(bsz):
            _advance_reference_row(
                x[r, prompt_len:],
                gen_mask[r],
                x0[r],
                stpp_scores[r],
                k_list[r],
                ref_policy,
                gen_rng,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default="configs/r6_protocol.yaml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--arch", choices=("dream", "llada"), required=True)
    parser.add_argument("--datasets", default="coverageqa,infinity_chat100")
    parser.add_argument("--split", choices=("val_unseen", "pilot", "smoke10"), default="val_unseen")
    parser.add_argument("--ref-policy", choices=("strict_det", "strict_pl20"), default="strict_det")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--n-resamples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--beta", type=float, default=6.0)
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--max-items", type=int, default=0)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    proto = load_protocol(args.protocol)
    spec = resolve_model_spec(args.model, proto)
    stop_ids = tuple(int(s) for s in spec.get("stop_token_ids", (151643, 151645)))
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    items = select_items(datasets, args.split)
    top_p = float(proto["decoding"]["top_p"])

    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model, tok = load_model_and_tokenizer(args.model, proto, is_diffusion=True, precision="bf16", revision=args.revision)
    mask_tok_id = int(getattr(model.config, "mask_token_id", None) or spec.get("mask_token_id") or 126336)

    per_ds: dict[str, Any] = {}
    for ds_name in datasets:
        ds_items = [it for it in items if it["dataset"] == ds_name]
        if args.max_items > 0:
            ds_items = ds_items[: args.max_items]
        if not ds_items:
            continue
        max_new = int(proto["datasets"].get(ds_name, {}).get("max_new_tokens", 128))
        cur_steps = max(1, int(round(max_new * 0.5)))
        pmode = "chat_template" if ds_name == "infinity_chat100" else "unified_fewshot"
        acc = Phase2AReplayAccumulator(stop_ids)
        prompt_summaries: dict[str, Any] = {}
        a2_traces: dict[str, Any] = {}

        for it in ds_items:
            prompt = format_prompt(it, proto, mode=pmode, tokenizer=tok)
            seed = compute_item_seed(42, it["id"], 0)
            acc_item = Phase2AReplayAccumulator(stop_ids)
            _replay_sequence(
                model,
                tok,
                [prompt] * args.k,
                arch=args.arch,
                max_new_tokens=max_new,
                steps=cur_steps,
                temperature=args.temperature,
                top_p=top_p,
                ref_policy=args.ref_policy,
                stop_ids=stop_ids,
                mask_tok_id=mask_tok_id,
                seed=seed,
                n_resamples=args.n_resamples,
                beta=args.beta,
                lam=args.lam,
                acc=acc_item,
            )
            acc.merge_from(acc_item)
            it_sum = acc_item.summary()
            prompt_summaries[it["id"]] = {
                pol: {
                    "stop_budget_share": it_sum[pol]["stop_budget_share"],
                    "dt_vs_stpp_content": it_sum[pol]["dt_vs_stpp_content"],
                    "dt_vs_stpp_stop": it_sum[pol]["dt_vs_stpp_stop"],
                    "content_cond_dt_total": it_sum[pol]["content_cond_dt_total"],
                    "boundary_eos_event_rate": it_sum[pol]["boundary_eos_event_rate"],
                    "tail_content_a_hat": it_sum[pol]["tail_content_a_hat"],
                    "visible_tail_acceptance": it_sum[pol]["visible_tail_acceptance"],
                    "expected_boundary_risk": it_sum[pol]["expected_boundary_risk"],
                    "kl_commit_vs_sample_content_3bin": it_sum[pol]["kl_commit_vs_sample_content_3bin"],
                }
                for pol in it_sum
            }
            a2_traces[it["id"]] = acc_item.a2_summary(cur_steps, n_rows=args.k)

        per_ds[ds_name] = {
            "n_prompts": len(ds_items),
            "k": args.k,
            "n_resamples": args.n_resamples,
            "peak_vram_gb": round(acc.peak_vram_gb, 3),
            "aggregate": acc.summary(),
            "per_prompt": prompt_summaries,
            "a2_proxy_traces": a2_traces,
        }

    unload_model(model)
    payload = {
        "model": args.model,
        "revision": args.revision,
        "arch": args.arch,
        "split": args.split,
        "ref_policy": args.ref_policy,
        "rank_apply_top_p": False,
        "temperature": args.temperature,
        "beta": args.beta,
        "lam": args.lam,
        "k": args.k,
        "n_resamples": args.n_resamples,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "datasets": per_ds,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved Phase II-A replay ({args.ref_policy}) to {args.out_json}")


if __name__ == "__main__":
    main()
