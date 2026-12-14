#!/usr/bin/env python3
"""Run Stage II Phase II-A3 Matched-State Causal Continuation Forks (`val_unseen` only, 0 test leakage).

Captures high/moderate-risk and low-risk unstopped intermediate states `z_t` along
`Strict Det` trajectories, forks 5 paired counterfactual commitment policies (sharing exact
per-(seed, step) token draws `x0`), measures immediate `t+1` EOS spillover and final
boundary/validity outcomes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_benchmark import compute_item_seed, select_items
from src.data_utils import format_prompt, load_protocol, resolve_model_spec
from src.llada_sampler import compute_rank_distribution_probs, get_num_transfer_tokens
from src.metrics.h1_h2 import per_sample_fourgram_repeat
from src.metrics.knowledge import classify_open_outcome, compute_coverageqa_metrics
from src.metrics.trajectory import safe_decode_ids
from src.model_loader import load_model_and_tokenizer, unload_model
from src.rac_sampler import (
    compute_boundary_pos,
    compute_stop_content_signals,
    evaluate_rac_subset_policy,
)


FORK_BRANCHES = (
    "ref_det",
    "fork_pl20_1step",
    "fork_rac_r_only_1step",
    "fork_rac_full_1step",
    "fork_rac_full_3step",
)


def _compute_actual_subset_r(
    sel_idx: torch.Tensor,
    e_row: torch.Tensor,
    c_row: torch.Tensor,
    mask_row: torch.Tensor,
    boundary_pos: int,
) -> float:
    """Compute exact one-step R_t(S) for an arbitrary subset `sel_idx` on canvas."""
    if sel_idx.numel() == 0:
        return 0.0
    m_idx = torch.where(mask_row.bool())[0]
    in_A = (m_idx < int(boundary_pos)).double()
    c_A = c_row[m_idx].double() * in_A
    c_tot = c_A.sum()
    if float(c_tot.item()) <= 1e-8:
        return 0.0
    s_right_canvas = torch.zeros_like(c_row, dtype=torch.float64)
    s_right_m = torch.flip(torch.cumsum(torch.flip(c_A, dims=[0]), dim=0), dims=[0]) - c_A
    s_right_canvas[m_idx] = s_right_m

    sel_sorted = torch.sort(sel_idx.long()).values
    e_sub = e_row[sel_sorted].double().clamp(0.0, 1.0)
    surv = torch.ones((sel_sorted.numel(),), dtype=torch.float64, device=sel_idx.device)
    if sel_sorted.numel() > 1:
        surv[1:] = torch.cumprod((1.0 - e_sub[:-1]).clamp_min(0.0), dim=0)
    num = (surv * e_sub * s_right_canvas[sel_sorted]).sum()
    return float((num / (1e-6 + c_tot)).item())


def _dream_k_for_step(n_mask_rem: int, step_idx: int, total_steps: int, timesteps: torch.Tensor) -> int:
    if n_mask_rem <= 0:
        return 0
    if step_idx >= total_steps - 1:
        return n_mask_rem
    t, s = timesteps[step_idx], timesteps[step_idx + 1]
    return min(n_mask_rem, max(0, int(n_mask_rem * (1.0 - s / t))))


@torch.no_grad()
def _forward_logits_batch(
    model: Any,
    x_full: torch.Tensor,
    attn_mask: torch.Tensor,
    *,
    arch: str,
    prompt_len: int,
    max_new_tokens: int,
) -> torch.Tensor:
    bsz = x_full.shape[0]
    if arch == "dream":
        if torch.any(attn_mask == 0):
            full_mask = F.pad(attn_mask, (0, max_new_tokens), value=1)
            tok_idx = full_mask.long().cumsum(-1) - 1
            tok_idx.masked_fill_(full_mask == 0, 1)
            attn_arg: Any = torch.logical_and(full_mask.unsqueeze(1).unsqueeze(-2), full_mask.unsqueeze(1).unsqueeze(-1))
        else:
            tok_idx = None
            attn_arg = "full"
        out_m = model(x_full, attention_mask=attn_arg, tok_idx=tok_idx)
        logits = torch.cat([out_m.logits[:, :1], out_m.logits[:, :-1]], dim=1)
        return logits[:, prompt_len:, :].float()
    if arch == "llada":
        full_mask = torch.cat(
            [attn_mask, torch.ones((bsz, max_new_tokens), dtype=attn_mask.dtype, device=x_full.device)],
            dim=1,
        )
        use_attn = full_mask if bool(torch.any(attn_mask == 0)) else None
        out_m = model(x_full, attention_mask=use_attn, use_cache=False)
        return out_m.logits[:, prompt_len:, :].float()
    raise ValueError(f"Unsupported arch='{arch}'")


def _select_branch_positions(
    branch: str,
    step_s: int,
    fork_step: int,
    max_prob_row: torch.Tensor,
    sig: dict[str, torch.Tensor],
    mask_row: torch.Tensor,
    b_pos: int,
    k_tok: int,
    *,
    beta: float,
    lam: float,
    order_rng: torch.Generator,
) -> torch.Tensor:
    m_idx = torch.where(mask_row.bool())[0]
    n_m = int(m_idx.numel())
    if k_tok <= 0 or n_m == 0:
        return torch.empty((0,), dtype=torch.long, device=mask_row.device)
    if k_tok >= n_m:
        return m_idx

    is_fork_step = step_s == fork_step
    is_3step_window = fork_step <= step_s <= fork_step + 2

    if branch == "fork_pl20_1step" and is_fork_step:
        lw = max_prob_row[m_idx].double() / 0.20
        probs = F.softmax(lw - lw.max(), dim=-1).clamp_min(1e-12)
        probs = probs / probs.sum()
        pick = torch.multinomial(probs, num_samples=k_tok, replacement=False, generator=order_rng)
        return m_idx[pick]

    if branch == "fork_rac_r_only_1step" and is_fork_step:
        res = evaluate_rac_subset_policy(
            max_prob_row, sig["e"], sig["c"], sig["w"], mask_row, b_pos, k_tok,
            prior_mode="midrank15", beta=beta, lam=lam, use_u=False, use_r=True, generator=order_rng,
        )
        return res["selected_idx"]

    if (branch == "fork_rac_full_1step" and is_fork_step) or (branch == "fork_rac_full_3step" and is_3step_window):
        res = evaluate_rac_subset_policy(
            max_prob_row, sig["e"], sig["c"], sig["w"], mask_row, b_pos, k_tok,
            prior_mode="midrank15", beta=beta, lam=lam, use_u=True, use_r=True, generator=order_rng,
        )
        return res["selected_idx"]

    # Default continuation policy: Strict Det
    scores = max_prob_row.float().masked_fill(~mask_row.bool(), float("-inf"))
    return torch.topk(scores, k=k_tok).indices


@torch.no_grad()
def _capture_prompt_forks(
    model: Any,
    tok: Any,
    prompt: str,
    *,
    arch: str,
    prompt_idx: int,
    max_new_tokens: int,
    steps: int,
    temperature: float,
    top_p: float,
    stop_ids: tuple[int, ...],
    mask_tok_id: int,
    k_cap: int,
    seed: int,
) -> dict[str, Any]:
    """Run K=2 Strict Det trajectories up to steps//2 and capture up to 1 high/mod-risk + 1 low-risk fork state."""
    enc = tok([prompt] * k_cap, return_tensors="pt", padding=True)
    input_ids = enc["input_ids"].to(model.device)
    attn_mask = enc["attention_mask"].to(model.device)
    bsz, prompt_len = input_ids.shape
    x = torch.full((bsz, prompt_len + max_new_tokens), mask_tok_id, dtype=torch.long, device=model.device)
    x[:, :prompt_len] = input_ids

    timesteps = torch.linspace(1.0, 1e-3, steps + 1, device=x.device) if arch == "dream" else None
    num_transfer = get_num_transfer_tokens(x[:, prompt_len:] == mask_tok_id, steps) if arch == "llada" else None

    gen_rng = torch.Generator(device=model.device).manual_seed(seed ^ 0x517CC1B7)
    max_cap_step = max(1, steps // 2)
    n_candidates_found = 0
    best_hi: dict[str, Any] | None = None
    best_lo_strict: dict[str, Any] | None = None
    best_lo_fallback: dict[str, Any] | None = None

    for i in range(max_cap_step + 1):
        gen_logits = _forward_logits_batch(
            model, x, attn_mask, arch=arch, prompt_len=prompt_len, max_new_tokens=max_new_tokens,
        )
        gen_mask = (x == mask_tok_id)[:, prompt_len:]
        sample_p, rank_p_pre = compute_rank_distribution_probs(
            gen_logits,
            temperature=temperature,
            top_p=top_p,
            rank_temperature=temperature if temperature > 0.0 else None,
            rank_apply_top_p=False,
        )
        max_p = rank_p_pre.max(dim=-1).values

        k_list = []
        for r in range(bsz):
            n_m = int(gen_mask[r].sum().item())
            kr = _dream_k_for_step(n_m, i, steps, timesteps) if arch == "dream" else min(int(num_transfer[r, i].item()), n_m)
            k_list.append(kr)

            if i >= 1 and kr > 0 and n_m > kr:
                b_pos = compute_boundary_pos(x[r, prompt_len:], gen_mask[r], stop_ids)
                if b_pos == max_new_tokens:
                    n_candidates_found += 1
                    sig = compute_stop_content_signals(rank_p_pre[r], stop_ids)
                    scores = max_p[r].masked_fill(~gen_mask[r], float("-inf"))
                    sel_det = torch.topk(scores, k=kr).indices
                    r_det = float(_compute_actual_subset_r(sel_det, sig["e"], sig["c"], gen_mask[r], b_pos))

                    def _make_snap(stratum_lbl: str) -> dict[str, Any]:
                        return {
                            "row": r,
                            "step_idx": i,
                            "k_tok": kr,
                            "r_det": r_det,
                            "stratum": stratum_lbl,
                            "x_gen": x[r, prompt_len:].detach().cpu(),
                            "gen_logits": gen_logits[r].detach().to(device="cpu", dtype=torch.float16),
                        }

                    if r_det >= 0.005 and (best_hi is None or r_det > best_hi["r_det"]):
                        lbl = "high_risk" if r_det >= 0.05 else ("mod_risk" if r_det >= 0.02 else "low_mod_risk")
                        best_hi = _make_snap(lbl)
                    if prompt_idx < 10 and r_det < 0.02:
                        if r_det < 0.005 and (
                            best_lo_strict is None
                            or (r_det, i) < (best_lo_strict["r_det"], best_lo_strict["step_idx"])
                        ):
                            best_lo_strict = _make_snap("low_risk")
                        elif best_lo_fallback is None or (r_det, i) < (best_lo_fallback["r_det"], best_lo_fallback["step_idx"]):
                            best_lo_fallback = _make_snap("low_risk")

        # Advance reference Strict Det
        if temperature > 0.0:
            x0 = torch.multinomial(sample_p.reshape(-1, sample_p.shape[-1]), 1, generator=gen_rng).view(bsz, max_new_tokens)
        else:
            x0 = torch.argmax(sample_p, dim=-1)
        for r in range(bsz):
            kr = k_list[r]
            if kr > 0:
                scores = max_p[r].masked_fill(~gen_mask[r], float("-inf"))
                sel = torch.topk(scores, k=kr).indices
                x[r, prompt_len:][sel] = x0[r, sel]
        del gen_logits, sample_p, rank_p_pre, max_p

    selected_forks: list[dict[str, Any]] = []
    if best_hi is not None:
        selected_forks.append(best_hi)
    chosen_lo = best_lo_strict if best_lo_strict is not None else best_lo_fallback
    if chosen_lo is not None:
        if best_hi is None or (chosen_lo["row"], chosen_lo["step_idx"]) != (best_hi["row"], best_hi["step_idx"]):
            selected_forks.append(chosen_lo)

    return {
        "prompt_input_ids": input_ids[0],
        "prompt_attn_mask": attn_mask[0],
        "prompt_len": prompt_len,
        "forks": selected_forks,
        "n_candidates_found": n_candidates_found,
    }


@torch.no_grad()
def _run_fork_continuations(
    model: Any,
    tok: Any,
    *,
    arch: str,
    prompt_input_ids: torch.Tensor,
    prompt_attn_mask: torch.Tensor,
    prompt_len: int,
    fork: dict[str, Any],
    item: dict[str, Any],
    ds_name: str,
    max_new_tokens: int,
    steps: int,
    temperature: float,
    top_p: float,
    stop_ids: tuple[int, ...],
    mask_tok_id: int,
    m_seeds: int,
    beta: float,
    lam: float,
    fork_seed: int,
    chunk_size: int = 5,
) -> dict[str, Any]:
    """Run all 5 paired branches x M_seeds from a single captured state z_t."""
    t_fork = int(fork["step_idx"])
    device = model.device
    x_gen_0: torch.Tensor = fork["x_gen"].to(device)
    logits_0: torch.Tensor = fork["gen_logits"].to(device=device, dtype=torch.float32).unsqueeze(0)  # [1, L, V]
    stop_set = set(stop_ids)

    timesteps = torch.linspace(1.0, 1e-3, steps + 1, device=device) if arch == "dream" else None
    if arch == "llada":
        full_init_mask = torch.ones((1, max_new_tokens), dtype=torch.bool, device=device)
        llada_nt = get_num_transfer_tokens(full_init_mask, steps)[0]
    else:
        llada_nt = None

    sample_p0, rank_p0_pre = compute_rank_distribution_probs(
        logits_0,
        temperature=temperature,
        top_p=top_p,
        rank_temperature=temperature if temperature > 0.0 else None,
        rank_apply_top_p=False,
    )
    sig0 = compute_stop_content_signals(rank_p0_pre[0], stop_ids)
    max_p0 = rank_p0_pre[0].max(dim=-1).values
    mask0 = x_gen_0 == mask_tok_id
    b_pos0 = compute_boundary_pos(x_gen_0, mask0, stop_ids)
    k0 = int(fork["k_tok"])

    # Step t: build all (branch, m) pairs with SHARED per-(m, step_t) token realization x0_t
    combos: list[tuple[str, int]] = [(br, m) for m in range(m_seeds) for br in FORK_BRANCHES]
    n_tot = len(combos)
    x_gen_batch = x_gen_0.unsqueeze(0).repeat(n_tot, 1).clone()
    sel_step_t: list[torch.Tensor] = []
    r_selected_step_t: list[float] = []
    b_next_step_t: list[int] = []

    x0_by_m_t: dict[int, torch.Tensor] = {}
    for m in range(m_seeds):
        tok_rng = torch.Generator(device=device).manual_seed((fork_seed ^ (m * 1000003) ^ (t_fork * 97)) & 0x7FFFFFFF)
        if temperature > 0.0:
            x0_m = torch.multinomial(sample_p0[0], num_samples=1, generator=tok_rng).squeeze(-1)
        else:
            x0_m = torch.argmax(sample_p0[0], dim=-1)
        x0_by_m_t[m] = x0_m

    for row_idx, (br, m) in enumerate(combos):
        ord_rng = torch.Generator(device=device).manual_seed((fork_seed ^ 0xA5A5A5 ^ (m * 1000003) ^ (t_fork * 131)) & 0x7FFFFFFF)
        sel = _select_branch_positions(
            br, t_fork, t_fork, max_p0, sig0, mask0, b_pos0, k0, beta=beta, lam=lam, order_rng=ord_rng,
        )
        sel_step_t.append(sel)
        r_selected_step_t.append(_compute_actual_subset_r(sel, sig0["e"], sig0["c"], mask0, b_pos0))
        x_gen_batch[row_idx, sel] = x0_by_m_t[m][sel]
        new_stops = [int(p.item()) for p in sel if int(x0_by_m_t[m][p].item()) in stop_set]
        b_next_step_t.append(min([b_pos0] + new_stops) if new_stops else b_pos0)

    del logits_0, sample_p0, rank_p0_pre, sig0, max_p0, x0_by_m_t

    # Batched continuation from t_fork + 1 .. steps - 1 (streaming chunk-by-chunk to keep VRAM tiny)
    p_eos_nbr_t1 = [float("nan")] * n_tot
    p_eos_act_t1 = [float("nan")] * n_tot

    x_full_batch = torch.cat(
        [prompt_input_ids.unsqueeze(0).repeat(n_tot, 1), x_gen_batch],
        dim=1,
    )
    attn_batch = prompt_attn_mask.unsqueeze(0).repeat(n_tot, 1)
    del x_gen_batch

    for s_idx in range(t_fork + 1, steps):
        for start in range(0, n_tot, chunk_size):
            end = min(n_tot, start + chunk_size)
            lg = _forward_logits_batch(
                model, x_full_batch[start:end], attn_batch[start:end],
                arch=arch, prompt_len=prompt_len, max_new_tokens=max_new_tokens,
            )
            sample_ps, rank_ps_pre = compute_rank_distribution_probs(
                lg,
                temperature=temperature,
                top_p=top_p,
                rank_temperature=temperature if temperature > 0.0 else None,
                rank_apply_top_p=False,
            )
            max_ps = rank_ps_pre.max(dim=-1).values

            for row_idx in range(start, end):
                local_i = row_idx - start
                br, m = combos[row_idx]
                tok_rng = torch.Generator(device=device).manual_seed((fork_seed ^ (m * 1000003) ^ (s_idx * 97)) & 0x7FFFFFFF)
                if temperature > 0.0:
                    x0_row = torch.multinomial(sample_ps[local_i], num_samples=1, generator=tok_rng).squeeze(-1)
                else:
                    x0_row = torch.argmax(sample_ps[local_i], dim=-1)

                mask_r = (x_full_batch[row_idx, prompt_len:] == mask_tok_id)
                n_m = int(mask_r.sum().item())
                if n_m <= 0:
                    continue
                ks = _dream_k_for_step(n_m, s_idx, steps, timesteps) if arch == "dream" else min(int(llada_nt[s_idx].item()), n_m)

                need_sig = (s_idx == t_fork + 1) or (br == "fork_rac_full_3step" and s_idx <= t_fork + 2)
                sig_r = compute_stop_content_signals(rank_ps_pre[local_i], stop_ids) if need_sig else None

                if s_idx == t_fork + 1 and sig_r is not None:
                    b_t1 = compute_boundary_pos(x_full_batch[row_idx, prompt_len:], mask_r, stop_ids)
                    nbr_mask = torch.zeros_like(mask_r)
                    for p_val in sel_step_t[row_idx].tolist():
                        lo = max(0, p_val - 2)
                        hi = min(max_new_tokens, p_val + 3)
                        nbr_mask[lo:hi] = True
                    nbr_mask &= mask_r
                    if bool(torch.any(nbr_mask)):
                        p_eos_nbr_t1[row_idx] = float(sig_r["e"][nbr_mask].mean().item())
                    act_mask = mask_r.clone()
                    act_mask[b_t1:] = False
                    if bool(torch.any(act_mask)):
                        p_eos_act_t1[row_idx] = float(sig_r["e"][act_mask].mean().item())

                if ks > 0:
                    ord_rng = torch.Generator(device=device).manual_seed((fork_seed ^ 0xA5A5A5 ^ (m * 1000003) ^ (s_idx * 131)) & 0x7FFFFFFF)
                    b_cur = compute_boundary_pos(x_full_batch[row_idx, prompt_len:], mask_r, stop_ids)
                    sel_s = _select_branch_positions(
                        br, s_idx, t_fork, max_ps[local_i], sig_r if sig_r is not None else {}, mask_r, b_cur, ks,
                        beta=beta, lam=lam, order_rng=ord_rng,
                    )
                    x_full_batch[row_idx, prompt_len:][sel_s] = x0_row[sel_s]

            del lg, sample_ps, rank_ps_pre, max_ps

    # Evaluate final outcomes across branches
    by_branch: dict[str, dict[str, Any]] = {br: {"draws": []} for br in FORK_BRANCHES}
    for row_idx, (br, m) in enumerate(combos):
        final_gen = x_full_batch[row_idx, prompt_len:]
        final_mask = final_gen == mask_tok_id
        b_final = compute_boundary_pos(final_gen, final_mask, stop_ids)
        vis_ids = [int(tid) for tid in final_gen[:b_final].tolist() if int(tid) != mask_tok_id]
        text = safe_decode_ids(tok, vis_ids, skip_special_tokens=True).strip()
        wlen = len([w for w in text.replace("\u200b", "").split() if w])
        rep4 = per_sample_fourgram_repeat(text, n=4)

        draw_rec: dict[str, Any] = {
            "m": m,
            "r_t_selected": round(r_selected_step_t[row_idx], 5),
            "boundary_created_at_t": bool(b_next_step_t[row_idx] < b_pos0),
            "p_eos_neighbor_t1": None if np.isnan(p_eos_nbr_t1[row_idx]) else round(p_eos_nbr_t1[row_idx], 5),
            "p_eos_active_t1": None if np.isnan(p_eos_act_t1[row_idx]) else round(p_eos_act_t1[row_idx], 5),
            "b_final": int(b_final),
            "word_len": int(wlen),
            "rep4": round(float(rep4), 5),
            "short_lt12w": bool(wlen < 12),
            "text": text,
        }
        if ds_name == "infinity_chat100":
            out_cls = classify_open_outcome(text, act_len=b_final, trunc_thresh=16)
            draw_rec["outcome"] = out_cls
            draw_rec["clean_valid"] = bool(out_cls == "substantive" and rep4 < 0.05 and wlen >= 12)
        else:
            cov_m = compute_coverageqa_metrics([text], item["answer_groups"], category=item.get("category"))
            draw_rec["is_hit"] = bool(cov_m["unique_valid"] >= 1.0)
            draw_rec["clean_valid"] = bool(cov_m["unique_valid"] >= 1.0)
        by_branch[br]["draws"].append(draw_rec)

    if ds_name == "coverageqa":
        for br in FORK_BRANCHES:
            texts = [d["text"] for d in by_branch[br]["draws"]]
            cov_grp = compute_coverageqa_metrics(texts, item["answer_groups"], category=item.get("category"))
            by_branch[br]["unique_valid_groups"] = float(cov_grp["unique_valid"])
            by_branch[br]["recall_at_m"] = float(cov_grp["recall"])

    del x_full_batch, attn_batch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "prompt_id": item["id"],
        "dataset": ds_name,
        "stratum": fork["stratum"],
        "step_idx": t_fork,
        "k_tok": k0,
        "r_det": round(float(fork["r_det"]), 5),
        "branches": by_branch,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default="configs/r6_protocol.yaml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--arch", choices=("dream", "llada"), required=True)
    parser.add_argument("--datasets", default="infinity_chat100,coverageqa")
    parser.add_argument("--split", choices=("val_unseen", "pilot", "smoke10"), default="val_unseen")
    parser.add_argument("--k-capture", type=int, default=2)
    parser.add_argument("--m-seeds", type=int, default=4)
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

        fork_records: list[dict[str, Any]] = []
        n_candidates_tot = 0
        for p_idx, it in enumerate(ds_items):
            prompt = format_prompt(it, proto, mode=pmode, tokenizer=tok)
            cap_seed = compute_item_seed(42, it["id"], 0)
            cap = _capture_prompt_forks(
                model, tok, prompt, arch=args.arch, prompt_idx=p_idx,
                max_new_tokens=max_new, steps=cur_steps, temperature=args.temperature,
                top_p=top_p, stop_ids=stop_ids, mask_tok_id=mask_tok_id,
                k_cap=args.k_capture, seed=cap_seed,
            )
            n_candidates_tot += cap["n_candidates_found"]
            for f_idx, fk in enumerate(cap["forks"]):
                fk_seed = compute_item_seed(777, f"{it['id']}_{fk['stratum']}", f_idx)
                rec = _run_fork_continuations(
                    model, tok, arch=args.arch,
                    prompt_input_ids=cap["prompt_input_ids"],
                    prompt_attn_mask=cap["prompt_attn_mask"],
                    prompt_len=cap["prompt_len"],
                    fork=fk, item=it, ds_name=ds_name,
                    max_new_tokens=max_new, steps=cur_steps,
                    temperature=args.temperature, top_p=top_p,
                    stop_ids=stop_ids, mask_tok_id=mask_tok_id,
                    m_seeds=args.m_seeds, beta=args.beta, lam=args.lam,
                    fork_seed=fk_seed,
                )
                fork_records.append(rec)

        per_ds[ds_name] = {
            "n_prompts": len(ds_items),
            "n_forks": len(fork_records),
            "n_candidates_scanned": n_candidates_tot,
            "forks": fork_records,
        }

    peak_vram = (
        float(torch.cuda.max_memory_allocated(model.device) / 1e9)
        if torch.cuda.is_available() and getattr(model, "device", torch.device("cpu")).type == "cuda"
        else 0.0
    )
    unload_model(model)
    payload = {
        "model": args.model,
        "revision": args.revision,
        "arch": args.arch,
        "split": args.split,
        "rank_apply_top_p": False,
        "temperature": args.temperature,
        "beta": args.beta,
        "lam": args.lam,
        "k_capture": args.k_capture,
        "m_seeds": args.m_seeds,
        "peak_vram_gb": round(peak_vram, 3),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "datasets": per_ds,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved Phase II-A causal forks to {args.out_json}")


if __name__ == "__main__":
    main()
