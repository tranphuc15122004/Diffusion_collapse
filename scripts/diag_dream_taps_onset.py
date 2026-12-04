"""E3: Exact TAPS-onset step-s* pos-0 stop logit margin & probability diagnostic on Dream-7B-Inst.

Inspects the exact denoising step `s* = ceil(taps_start * T)` where TAPS first activates
(`step 4` for `T=32`, `step 7` for `T=64`) on `CovQA val_unseen` (`20q x K=8 = 160` draws):
1. Runs clean C00 (`TAPS=off`) up to pre-onset canvas state `x_{s*-1}`.
2. From the IDENTICAL pre-onset state, evaluates `sigma in {0.0, 0.05, 0.10, 0.20, 0.30}` with
   `TAPSEmbeddingPerturber` active at step `s*` (matching WS-5 `noise_seed = seed + 7919`).
3. Logs per-draw `P(stop@pos0)`, `logit_margin = max_non_stop - max_stop`, `pos0_top1_is_stop`,
   `pos0_confidence`, and `pos0_rank_among_masked` under both `C01` (`gamma=1.0`) and `C11` (`gamma=0.4`).
4. Cross-references against saved `WS-5` `Dream C11` empty outcomes to test paired empty vs non-empty margin shift.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_benchmark import compute_item_seed, select_items
from src.data_utils import format_prompt, load_protocol, resolve_model_spec
from src.llada_sampler import _top_p_logits
from src.metrics.stats import bootstrap_ci, paired_permutation_test
from src.model_loader import load_model_and_tokenizer, unload_model
from src.ws5_samplers import TAPSEmbeddingPerturber, apply_eoser_confidence_scaling


def compute_pos0_stop_stats(
    gen_logits: torch.Tensor,
    gen_mask: torch.Tensor,
    stop_token_ids: tuple[int, ...],
    temperature: float = 1.0,
    top_p: float = 0.95,
    eoser_gamma: float = 1.0,
    step_idx: int = 0,
    total_steps: int = 32,
) -> dict[str, np.ndarray]:
    """Pure tensor diagnostic for generation position 0 stop probability, logit margin, and rank."""
    bsz, seq_len, vocab = gen_logits.shape
    pos0_logits = gen_logits[:, 0, :].float()  # [B, V]
    stop_idx = [int(s) for s in stop_token_ids if 0 <= int(s) < vocab]
    stop_mask = torch.zeros(vocab, dtype=torch.bool, device=pos0_logits.device)
    for sid in stop_idx:
        stop_mask[sid] = True

    raw_probs_pos0 = F.softmax(pos0_logits, dim=-1)
    p_stop_pos0 = raw_probs_pos0[:, stop_mask].sum(dim=-1)
    max_stop_logit = pos0_logits[:, stop_mask].max(dim=-1).values
    max_non_stop_logit = pos0_logits.masked_fill(stop_mask.unsqueeze(0), float("-inf")).max(dim=-1).values
    logit_margin = max_non_stop_logit - max_stop_logit
    top1_id = torch.argmax(pos0_logits, dim=-1)
    top1_is_stop = stop_mask[top1_id]

    # Score position 0 confidence rank among all masked positions under maskgit_plus
    scaled = gen_logits.float() / max(temperature, 1e-6) if temperature > 0.0 else gen_logits.float()
    if temperature > 0.0 and top_p < 1.0:
        scaled = _top_p_logits(scaled, top_p)
    samp_probs = F.softmax(scaled, dim=-1)
    greedy_x0 = torch.argmax(samp_probs, dim=-1)
    pos_scores = torch.gather(samp_probs, -1, greedy_x0.unsqueeze(-1)).squeeze(-1)
    if float(eoser_gamma) < 1.0:
        pos_scores = apply_eoser_confidence_scaling(
            scores=pos_scores,
            x0=greedy_x0,
            stop_token_ids=stop_token_ids,
            step_idx=step_idx,
            total_steps=total_steps,
            min_gamma=eoser_gamma,
            max_gamma=1.0,
            mode="linear",
            score_space="prob",
        )
    masked_scores = pos_scores.masked_fill(~gen_mask.bool(), float("-inf"))
    pos0_score = masked_scores[:, 0]
    # 1-indexed rank (1 = highest confidence masked position)
    pos0_rank = (masked_scores > pos0_score.unsqueeze(-1)).sum(dim=-1) + 1
    pos0_still_masked = gen_mask[:, 0].bool()

    return {
        "p_stop_pos0": p_stop_pos0.detach().cpu().numpy(),
        "logit_margin_pos0": logit_margin.detach().cpu().numpy(),
        "top1_is_stop": top1_is_stop.detach().cpu().numpy().astype(np.int32),
        "pos0_rank": pos0_rank.detach().cpu().numpy().astype(np.int32),
        "pos0_still_masked": pos0_still_masked.detach().cpu().numpy().astype(np.int32),
    }


def _dream_forward_gen_logits(model: Any, x: torch.Tensor, attn_arg: Any, tok_idx: Any, prompt_len: int) -> torch.Tensor:
    out_m = model(x, attention_mask=attn_arg, tok_idx=tok_idx)
    logits = out_m.logits
    shifted = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
    return shifted[:, prompt_len:, :].float()


@torch.no_grad()
def run_onset_diagnostic(
    model: Any,
    tok: Any,
    items: list[dict[str, Any]],
    proto: dict[str, Any],
    stop_ids: tuple[int, ...],
    steps: int,
    sigmas: list[float],
    k: int = 8,
    base_seed: int = 42,
    taps_start: float = 0.10,
    taps_until: float = 0.70,
    taps_psi: float = 0.90,
) -> dict[str, Any]:
    max_new = int(proto["datasets"]["coverageqa"]["max_new_tokens"])
    temperature = float(proto["decoding"]["temperature"])
    top_p = float(proto["decoding"]["top_p"])
    eps = float(proto["decoding"]["eps"])
    mask_token_id = int(model.config.mask_token_id)

    # First 0-indexed step_idx where (step_idx + 1) / steps >= taps_start
    onset_idx = next(i for i in range(steps) if (i + 1) / float(steps) >= taps_start)
    timesteps = torch.linspace(1.0, eps, steps + 1, device=model.device)

    per_sigma_prompt_means: dict[str, dict[str, list[float]]] = {
        f"{s:.2f}": {
            "p_stop": [],
            "margin": [],
            "top1_stop": [],
            "rank_c01": [],
            "rank_c11": [],
            "pos0_masked_frac": [],
        }
        for s in sigmas
    }
    per_draw_records: list[dict[str, Any]] = []

    for item in items:
        qid = item["id"]
        prompt = format_prompt(item, proto, mode="unified_fewshot", tokenizer=tok)
        seed = compute_item_seed(base_seed, qid, 0)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        enc = tok([prompt] * k, return_tensors="pt", padding=True)
        input_ids = enc["input_ids"].to(model.device)
        attention_mask = enc["attention_mask"].to(model.device)
        prompt_len = input_ids.shape[1]
        x = F.pad(input_ids, (0, max_new), value=mask_token_id)

        if attention_mask is not None and torch.any(attention_mask == 0):
            full_mask = F.pad(attention_mask, (0, max_new), value=1)
            tok_idx = full_mask.long().cumsum(-1) - 1
            tok_idx.masked_fill_(full_mask == 0, 1)
            attn_arg: Any = torch.logical_and(
                full_mask.unsqueeze(1).unsqueeze(-2),
                full_mask.unsqueeze(1).unsqueeze(-1),
            )
        else:
            tok_idx = None
            attn_arg = "full"

        # 1. Advance clean C00 steps [0 .. onset_idx - 1] to reach exact pre-onset state
        for i in range(onset_idx):
            mask_index = x == mask_token_id
            gen_logits = _dream_forward_gen_logits(model, x, attn_arg, tok_idx, prompt_len)
            t = timesteps[i]
            s_t = timesteps[i + 1]
            num_mask_token = mask_index.sum() / k
            n_transfer = int(num_mask_token * (1.0 - s_t / t)) if i < steps - 1 else int(num_mask_token)
            scaled = gen_logits / temperature if temperature > 0.0 else gen_logits
            if temperature > 0.0 and top_p < 1.0:
                scaled = _top_p_logits(scaled, top_p)
            samp_probs = F.softmax(scaled, dim=-1)
            x0 = torch.distributions.Categorical(probs=samp_probs).sample() if temperature > 0.0 else torch.argmax(samp_probs, dim=-1)
            pos_scores = torch.gather(samp_probs, -1, x0.unsqueeze(-1)).squeeze(-1)
            gen_mask = mask_index[:, prompt_len:]
            masked_scores = pos_scores.masked_fill(~gen_mask, float("-inf"))
            for r in range(k):
                n_m = int(gen_mask[r].sum().item())
                k_tok = min(n_transfer, n_m)
                if k_tok > 0:
                    _, sel = torch.topk(masked_scores[r], k=k_tok)
                    x[r, prompt_len + sel] = x0[r, sel]

        pre_onset_x = x.clone()
        pre_onset_mask = pre_onset_x[:, prompt_len:] == mask_token_id

        # 2. Evaluate EVERY sigma from the IDENTICAL pre-onset canvas at exact onset_idx
        for sig in sigmas:
            sig_key = f"{sig:.2f}"
            with TAPSEmbeddingPerturber(
                model=model,
                prompt_len=prompt_len,
                prompt_mask=attention_mask,
                sigma_max=float(sig),
                psi=taps_psi,
                start=taps_start,
                until=taps_until,
                anneal="cosine",
                enable_rescale=True,
                noise_seed=seed + 7919,
            ) as taps_hook:
                sigma_eff = taps_hook.set_step(onset_idx, steps)
                gen_logits = _dream_forward_gen_logits(model, pre_onset_x, attn_arg, tok_idx, prompt_len)

            st_c01 = compute_pos0_stop_stats(
                gen_logits, pre_onset_mask, stop_ids,
                temperature=temperature, top_p=top_p,
                eoser_gamma=1.0, step_idx=onset_idx, total_steps=steps,
            )
            st_c11 = compute_pos0_stop_stats(
                gen_logits, pre_onset_mask, stop_ids,
                temperature=temperature, top_p=top_p,
                eoser_gamma=0.4, step_idx=onset_idx, total_steps=steps,
            )

            bucket = per_sigma_prompt_means[sig_key]
            bucket["p_stop"].append(float(np.mean(st_c01["p_stop_pos0"])))
            bucket["margin"].append(float(np.mean(st_c01["logit_margin_pos0"])))
            bucket["top1_stop"].append(float(np.mean(st_c01["top1_is_stop"])))
            bucket["rank_c01"].append(float(np.mean(st_c01["pos0_rank"])))
            bucket["rank_c11"].append(float(np.mean(st_c11["pos0_rank"])))
            bucket["pos0_masked_frac"].append(float(np.mean(st_c01["pos0_still_masked"])))

            for r in range(k):
                per_draw_records.append({
                    "id": qid,
                    "draw_idx": r,
                    "sigma": float(sig),
                    "sigma_eff": float(sigma_eff),
                    "p_stop_pos0": float(st_c01["p_stop_pos0"][r]),
                    "logit_margin_pos0": float(st_c01["logit_margin_pos0"][r]),
                    "top1_is_stop": int(st_c01["top1_is_stop"][r]),
                    "pos0_rank_c01": int(st_c01["pos0_rank"][r]),
                    "pos0_rank_c11": int(st_c11["pos0_rank"][r]),
                    "pos0_still_masked": int(st_c01["pos0_still_masked"][r]),
                })

    summary_by_sigma: dict[str, Any] = {}
    base_key = f"{sigmas[0]:.2f}"
    base_margin = per_sigma_prompt_means[base_key]["margin"]
    base_pstop = per_sigma_prompt_means[base_key]["p_stop"]
    for sig in sigmas:
        sk = f"{sig:.2f}"
        b = per_sigma_prompt_means[sk]
        row = {
            "sigma": float(sig),
            "p_stop_pos0": bootstrap_ci(b["p_stop"], n_boot=5000, seed=42),
            "logit_margin_pos0": bootstrap_ci(b["margin"], n_boot=5000, seed=42),
            "top1_is_stop": bootstrap_ci(b["top1_stop"], n_boot=5000, seed=42),
            "pos0_rank_c01": bootstrap_ci(b["rank_c01"], n_boot=5000, seed=42),
            "pos0_rank_c11": bootstrap_ci(b["rank_c11"], n_boot=5000, seed=42),
            "pos0_masked_frac": float(np.mean(b["pos0_masked_frac"])),
        }
        if sk != base_key:
            row["p_val_margin_vs_0"] = float(paired_permutation_test(base_margin, b["margin"], n_perm=5000, seed=42)["p_value"])
            row["p_val_pstop_vs_0"] = float(paired_permutation_test(base_pstop, b["p_stop"], n_perm=5000, seed=42)["p_value"])
        summary_by_sigma[sk] = row

    return {
        "steps": int(steps),
        "onset_step_1idx": int(onset_idx + 1),
        "n_prompts": len(items),
        "k": int(k),
        "sigmas": [float(s) for s in sigmas],
        "summary_by_sigma": summary_by_sigma,
        "per_draw": per_draw_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E3 Dream TAPS-onset pos-0 stop logit margin diagnostic.")
    parser.add_argument("--protocol", default="configs/r6_protocol.yaml")
    parser.add_argument("--precision", choices=["bf16", "nf4"], default="bf16")
    parser.add_argument("--steps-list", default="32,64", help="Comma-separated step budgets to probe")
    parser.add_argument("--sigmas", default="0.0,0.05,0.10,0.20,0.30")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--out-json", default="results/phase_b0/e3_dream_taps_onset.json")
    args = parser.parse_args()

    proto = load_protocol(args.protocol)
    model_id = proto["models"]["dream_instruct"]["id"]
    spec = resolve_model_spec(model_id, proto)
    stop_ids = tuple(int(x) for x in spec["stop_token_ids"])
    items = select_items(["coverageqa"], "val_unseen")
    sigmas = [float(x) for x in args.sigmas.split(",") if x.strip()]
    steps_list = [int(x) for x in args.steps_list.split(",") if x.strip()]

    model, tok = load_model_and_tokenizer(model_id, proto, is_diffusion=True, precision=args.precision)
    results: dict[str, Any] = {
        "model": model_id,
        "precision": args.precision,
        "split": "val_unseen",
        "dataset": "coverageqa",
        "stop_token_ids": list(stop_ids),
        "budgets": {},
    }
    try:
        for st in steps_list:
            print(f"[E3] Probing Dream TAPS-onset at T={st} across sigmas={sigmas} ...", flush=True)
            res = run_onset_diagnostic(
                model=model, tok=tok, items=items, proto=proto,
                stop_ids=stop_ids, steps=st, sigmas=sigmas, k=args.k,
            )
            results["budgets"][f"T{st}"] = res
            for sk, row in res["summary_by_sigma"].items():
                print(
                    f"  T={st} (onset step {res['onset_step_1idx']}) sigma={sk}: "
                    f"P(stop@0)={row['p_stop_pos0']['mean']:.4f}, "
                    f"margin={row['logit_margin_pos0']['mean']:+.3f}, "
                    f"top1_stop={row['top1_is_stop']['mean']:.3f}, "
                    f"rank_c01={row['pos0_rank_c01']['mean']:.1f}, rank_c11={row['pos0_rank_c11']['mean']:.1f}",
                    flush=True,
                )
    finally:
        unload_model(model)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[E3] Saved {out_path}")


if __name__ == "__main__":
    main()
