#!/usr/bin/env python3
"""Run online Matched-State Mechanism Replay along reference trajectories (`val_unseen`, K=4, M=8 resamples).

Collects direct local causal comparisons (LCR vs Strict TPP vs PL vs EOSER) at exact identical
intermediate states z_t without paying separate forward passes for counterfactual policies.
Never touches `test_unseen`.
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
from src.llada_sampler import get_num_transfer_tokens
from src.matched_state_replay import MatchedStateReplayAccumulator
from src.model_loader import load_model_and_tokenizer, unload_model


@torch.no_grad()
def _replay_dream(
    model: Any,
    tok: Any,
    prompts: list[str],
    *,
    max_new_tokens: int,
    steps: int,
    temperature: float,
    top_p: float,
    alg_temp: float,
    stop_ids: tuple[int, ...],
    mask_tok_id: int,
    seed: int,
    n_resamples: int,
    acc: MatchedStateReplayAccumulator,
) -> None:
    torch.manual_seed(seed)
    gen_rng = torch.Generator(device=model.device).manual_seed(seed ^ 0x517CC1B7)
    enc = tok(prompts, return_tensors="pt", padding=True)
    input_ids = enc["input_ids"].to(model.device)
    attn_mask = enc["attention_mask"].to(model.device)
    bsz, prompt_len = input_ids.shape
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
    for i in range(steps):
        mask_idx = x == mask_tok_id
        out_m = model(x, attention_mask=attn_arg, tok_idx=tok_idx)
        logits = torch.cat([out_m.logits[:, :1], out_m.logits[:, :-1]], dim=1)
        gen_logits = logits[:, prompt_len:, :].float()
        gen_mask = mask_idx[:, prompt_len:]

        t, s = timesteps[i], timesteps[i + 1]
        num_mask = mask_idx.sum() / bsz
        k_base = int(num_mask * (1.0 - s / t)) if i < steps - 1 else int(num_mask)
        k_list = [min(k_base, int(gen_mask[r].sum().item())) for r in range(bsz)]

        acc.record_step(
            gen_logits,
            gen_mask,
            k_list,
            step_idx=i,
            total_steps=steps,
            temperature=temperature,
            top_p=top_p,
            alg_temp=alg_temp,
            n_candidate_resamples=n_resamples,
            generator=gen_rng,
        )

        # Advance along reference Strict TPP Det trajectory
        sample_p = F.softmax(gen_logits / max(1e-6, temperature), dim=-1) if temperature > 0.0 else F.softmax(gen_logits, dim=-1)
        x0 = torch.multinomial(sample_p.reshape(-1, sample_p.shape[-1]), 1, generator=gen_rng).view(bsz, max_new_tokens) if temperature > 0.0 else torch.argmax(gen_logits, dim=-1)
        raw_max = F.softmax(gen_logits / max(1e-6, temperature), dim=-1).max(dim=-1).values
        masked_scores = raw_max.masked_fill(~gen_mask, float("-inf"))
        for r in range(bsz):
            kr = k_list[r]
            if kr > 0:
                sel = torch.topk(masked_scores[r], k=kr).indices
                x[r, prompt_len:][sel] = x0[r, sel]


@torch.no_grad()
def _replay_llada(
    model: Any,
    tok: Any,
    prompts: list[str],
    *,
    max_new_tokens: int,
    steps: int,
    temperature: float,
    top_p: float,
    alg_temp: float,
    stop_ids: tuple[int, ...],
    mask_tok_id: int,
    seed: int,
    n_resamples: int,
    acc: MatchedStateReplayAccumulator,
) -> None:
    torch.manual_seed(seed)
    gen_rng = torch.Generator(device=model.device).manual_seed(seed ^ 0x517CC1B7)
    enc = tok(prompts, return_tensors="pt", padding=True)
    input_ids = enc["input_ids"].to(model.device)
    attn_mask = enc["attention_mask"].to(model.device)
    bsz, prompt_len = input_ids.shape
    x = torch.full((bsz, prompt_len + max_new_tokens), mask_tok_id, dtype=torch.long, device=model.device)
    x[:, :prompt_len] = input_ids
    full_mask = torch.cat([attn_mask, torch.ones((bsz, max_new_tokens), dtype=attn_mask.dtype, device=model.device)], dim=1)
    use_attn = full_mask if bool(torch.any(attn_mask == 0)) else None

    num_transfer = get_num_transfer_tokens(x[:, prompt_len:] == mask_tok_id, steps)
    for i in range(steps):
        outputs = model(x, attention_mask=use_attn, use_cache=False)
        gen_logits = outputs.logits[:, prompt_len:, :].float()
        gen_mask = (x == mask_tok_id)[:, prompt_len:]
        k_list = [min(int(num_transfer[r, i].item()), int(gen_mask[r].sum().item())) for r in range(bsz)]

        acc.record_step(
            gen_logits,
            gen_mask,
            k_list,
            step_idx=i,
            total_steps=steps,
            temperature=temperature,
            top_p=top_p,
            alg_temp=alg_temp,
            n_candidate_resamples=n_resamples,
            generator=gen_rng,
        )

        sample_p = F.softmax(gen_logits / max(1e-6, temperature), dim=-1) if temperature > 0.0 else F.softmax(gen_logits, dim=-1)
        x0 = torch.multinomial(sample_p.reshape(-1, sample_p.shape[-1]), 1, generator=gen_rng).view(bsz, max_new_tokens) if temperature > 0.0 else torch.argmax(gen_logits, dim=-1)
        raw_max = F.softmax(gen_logits / max(1e-6, temperature), dim=-1).max(dim=-1).values
        masked_scores = raw_max.masked_fill(~gen_mask, float("-inf"))
        for r in range(bsz):
            kr = k_list[r]
            if kr > 0:
                sel = torch.topk(masked_scores[r], k=kr).indices
                x[r, prompt_len:][sel] = x0[r, sel]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default="configs/r6_protocol.yaml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--arch", choices=("dream", "llada"), required=True)
    parser.add_argument("--datasets", default="coverageqa,infinity_chat100")
    parser.add_argument("--split", choices=("val_unseen", "pilot", "smoke10"), default="val_unseen")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--n-resamples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--alg-temp", type=float, default=0.20)
    parser.add_argument("--rank-mode", choices=("legacy", "pre", "post"), default="legacy",
                        help="Use pre or post for a common ranking convention across both policies.")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    proto = load_protocol(args.protocol)
    spec = resolve_model_spec(args.model, proto)
    stop_ids = tuple(int(s) for s in spec.get("stop_token_ids", (151643, 151645)))
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    items = select_items(datasets, args.split)
    top_p = float(proto["decoding"]["top_p"])

    t0 = time.perf_counter()
    model, tok = load_model_and_tokenizer(args.model, proto, is_diffusion=True, precision="bf16", revision=args.revision)
    mask_tok_id = int(getattr(model.config, "mask_token_id", None) or spec.get("mask_token_id") or 126336)

    per_ds: dict[str, Any] = {}
    for ds_name in datasets:
        ds_items = [it for it in items if it["dataset"] == ds_name]
        if not ds_items:
            continue
        max_new = int(proto["datasets"].get(ds_name, {}).get("max_new_tokens", 128))
        cur_steps = max(1, int(round(max_new * 0.5)))
        pmode = "chat_template" if ds_name == "infinity_chat100" else "unified_fewshot"
        acc = MatchedStateReplayAccumulator(stop_ids, rank_mode=args.rank_mode)
        prompt_summaries: dict[str, Any] = {}

        for it in ds_items:
            prompt = format_prompt(it, proto, mode=pmode, tokenizer=tok)
            seed = compute_item_seed(42, it["id"], 0)
            acc_item = MatchedStateReplayAccumulator(stop_ids, rank_mode=args.rank_mode)
            fn = _replay_dream if args.arch == "dream" else _replay_llada
            for a_obj in (acc,):
                fn(
                    model, tok, [prompt] * args.k,
                    max_new_tokens=max_new, steps=cur_steps,
                    temperature=args.temperature, top_p=top_p, alg_temp=args.alg_temp,
                    stop_ids=stop_ids, mask_tok_id=mask_tok_id,
                    seed=seed, n_resamples=args.n_resamples, acc=acc_item,
                )
            # Merge item stats into dataset accumulator cleanly
            for pol, p_src in acc_item.stats.items():
                p_dst = a_obj.stats[pol]
                for k_int in ("n_steps",):
                    p_dst[k_int] += p_src[k_int]
                for k_flt in (
                    "stop_budget_sum", "dt_vs_stpp_total_sum", "dt_vs_stpp_content_sum",
                    "dt_vs_stpp_stop_sum", "dt_vs_own_total_sum", "dt_vs_own_content_sum", "dt_vs_own_stop_sum",
                ):
                    p_dst[k_flt] += p_src[k_flt]
                for b_k, b_v in p_src["buckets"].items():
                    p_dst["buckets"][b_k][0] += b_v[0]
                    p_dst["buckets"][b_k][1] += b_v[1]
                for ph_k, ph_src in p_src["by_phase"].items():
                    ph_dst = p_dst["by_phase"][ph_k]
                    for fk, fv in ph_src.items():
                        ph_dst[fk] += fv

            it_sum = acc_item.summary()
            prompt_summaries[it["id"]] = {
                pol: {
                    "stop_budget_share": it_sum[pol]["stop_budget_share"],
                    "dt_vs_stpp_content": it_sum[pol]["dt_vs_stpp_content"],
                    "dt_vs_stpp_stop": it_sum[pol]["dt_vs_stpp_stop"],
                    "dt_vs_own_content": it_sum[pol]["dt_vs_own_content"],
                    "tail_content_a_hat": it_sum[pol]["buckets"]["content_tail_le03"]["a_hat"],
                    "kl_commit_vs_sample_content_3bin": it_sum[pol]["kl_commit_vs_sample_content_3bin"],
                }
                for pol in it_sum
            }

        per_ds[ds_name] = {
            "n_prompts": len(ds_items),
            "k": args.k,
            "n_resamples": args.n_resamples,
            "aggregate": acc.summary(),
            "per_prompt": prompt_summaries,
        }

    unload_model(model)
    payload = {
        "model": args.model,
        "revision": args.revision,
        "arch": args.arch,
        "split": args.split,
        "rank_mode": args.rank_mode,
        "top_p": top_p,
        "temperature": args.temperature,
        "alg_temp": args.alg_temp,
        "k": args.k,
        "n_resamples": args.n_resamples,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "datasets": per_ds,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved matched-state replay to {args.out_json}")


if __name__ == "__main__":
    main()
