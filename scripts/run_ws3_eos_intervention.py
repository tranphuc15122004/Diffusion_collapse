"""WS-3: 3-Branch Same-Position Causal EOS Intervention (Commit EOS vs Keep MASK vs Commit Content)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_utils import format_prompt, load_frozen_dataset, load_protocol, resolve_model_spec, strip_generation_text
from src.llada_sampler import _top_p_logits
from src.metrics.h1_h2 import per_sample_fourgram_repeat
from src.model_loader import load_model_and_tokenizer, unload_model

DEFAULT_WS3_IDS = ("infchat_032", "infchat_035", "infchat_001", "infchat_017", "infchat_031")
DIST_BINS = (("1-4", 1, 4), ("5-16", 5, 16), ("17-64", 17, 64), (">64", 65, 10000))


def _dream_shifted_logits(model: Any, x: torch.Tensor) -> torch.Tensor:
    out_m = model(x, attention_mask="full", tok_idx=None)
    logits = out_m.logits
    return torch.cat([logits[:, :1], logits[:, :-1]], dim=1).float()


def _sample_one_dream_step(
    gen_logits_f: torch.Tensor,
    gen_mask: torch.Tensor,
    n_transfer: int,
    temperature: float,
    top_p: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    scaled = gen_logits_f / temperature
    if top_p < 1.0:
        scaled = _top_p_logits(scaled, top_p)
    sample_probs = F.softmax(scaled, dim=-1)
    x0 = torch.distributions.Categorical(probs=sample_probs).sample()
    raw_probs = F.softmax(gen_logits_f, dim=-1)
    neg_ent = torch.special.xlogy(sample_probs, sample_probs).sum(dim=-1)
    masked_scores = neg_ent.masked_fill(~gen_mask, float("-inf"))
    k_tok = min(n_transfer, int(gen_mask.sum().item()))
    sel = torch.topk(masked_scores, k=k_tok, dim=-1).indices if k_tok > 0 else torch.empty((1, 0), dtype=torch.long, device=gen_logits_f.device)
    return raw_probs, sample_probs, x0, sel


@torch.no_grad()
def _continue_entropy_policy(
    model: Any,
    x_init: torch.Tensor,
    prompt_len: int,
    start_step: int,
    total_steps: int,
    timesteps: torch.Tensor,
    mask_token_id: int,
    stop_ids: tuple[int, ...],
    tokenizer: Any,
    temperature: float,
    top_p: float,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    x = x_init.clone()
    for i in range(start_step, total_steps):
        mask_index = x == mask_token_id
        n_rem = int(mask_index.sum().item())
        if n_rem == 0:
            break
        logits = _dream_shifted_logits(model, x)
        t = timesteps[i]
        s = timesteps[i + 1]
        n_transfer = int(n_rem * (1.0 - float((s / t).item()))) if i < total_steps - 1 else n_rem
        if n_transfer <= 0:
            continue
        gen_mask = mask_index[:, prompt_len:]
        _, _, x0, sel = _sample_one_dream_step(logits[:, prompt_len:, :], gen_mask, n_transfer, temperature, top_p)
        if sel.shape[1] > 0:
            x[0, prompt_len + sel[0]] = x0[0, sel[0]]

    gen_ids = x[0, prompt_len:].detach().cpu().tolist()
    act_len = len(gen_ids)
    stop_set = set(stop_ids)
    for idx, tid in enumerate(gen_ids):
        if tid in stop_set:
            act_len = idx
            break
    raw_txt = tokenizer.decode(gen_ids, skip_special_tokens=False)
    clean_txt = strip_generation_text(raw_txt, "infinity_chat100")
    return {
        "act_len": int(act_len),
        "truncated": bool(act_len < 16),
        "rep4": float(per_sample_fourgram_repeat(clean_txt, n=4)),
        "preview": clean_txt[:140],
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="WS-3 3-branch same-position causal EOS intervention.")
    parser.add_argument("--precision", choices=["nf4", "bf16"], default="nf4")
    parser.add_argument("--max-fork-step", type=int, default=32)
    parser.add_argument("--k-cont", type=int, default=4)
    parser.add_argument("--out-dir", default="results/phase_a5_plus")
    args = parser.parse_args()

    proto = load_protocol("configs/r6_protocol.yaml")
    model_id = proto["models"]["dream_instruct"]["id"]
    spec = resolve_model_spec(model_id, proto)
    stop_ids = tuple(int(x) for x in spec["stop_token_ids"])
    stop_set = set(stop_ids)
    temperature = float(proto["decoding"]["temperature"])
    top_p = float(proto["decoding"]["top_p"])
    eps = float(proto["decoding"]["eps"])
    max_new = int(proto["datasets"]["infinity_chat100"]["max_new_tokens"])
    steps = max_new

    ds_map = {r["id"]: r for r in load_frozen_dataset("infinity_chat100")}
    items = [ds_map[qid] for qid in DEFAULT_WS3_IDS]

    model, tok = load_model_and_tokenizer(model_id, proto, is_diffusion=True, precision=args.precision)
    mask_id = int(getattr(model.config, "mask_token_id", spec["mask_token_id"]))
    timesteps = torch.linspace(1.0, eps, steps + 1, device=model.device)

    per_prompt_records: list[dict[str, Any]] = []
    agg_ab_by_bin: dict[str, list[float]] = {b[0]: [] for b in DIST_BINS}
    agg_ac_by_bin: dict[str, list[float]] = {b[0]: [] for b in DIST_BINS}
    agg_ab_all: list[float] = []
    agg_ac_all: list[float] = []
    cont_a_all: list[dict[str, Any]] = []
    cont_c_all: list[dict[str, Any]] = []

    try:
        for item in items:
            qid = item["id"]
            prompt = format_prompt(item, proto, mode="chat_template", tokenizer=tok)
            enc = tok([prompt], return_tensors="pt", padding=False)
            input_ids = enc["input_ids"].to(model.device)
            prompt_len = input_ids.shape[1]

            found: dict[str, Any] | None = None
            for seed in (42, 43, 44):
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                x = F.pad(input_ids, (0, max_new), value=mask_id)
                for i in range(args.max_fork_step):
                    mask_index = x == mask_id
                    n_rem = int(mask_index.sum().item())
                    if n_rem == 0:
                        break
                    logits = _dream_shifted_logits(model, x)
                    gen_logits = logits[:, prompt_len:, :]
                    t = timesteps[i]
                    s = timesteps[i + 1]
                    n_transfer = int(n_rem * (1.0 - float((s / t).item()))) if i < steps - 1 else n_rem
                    if n_transfer <= 0:
                        continue
                    gen_mask = mask_index[:, prompt_len:]
                    raw_probs, _, x0, sel = _sample_one_dream_step(gen_logits, gen_mask, n_transfer, temperature, top_p)
                    if sel.shape[1] == 0:
                        continue
                    i_star = int(sel[0, 0].item())
                    top1_tok = int(torch.argmax(gen_logits[0, i_star]).item())
                    samp_tok = int(x0[0, i_star].item())
                    if i_star > 0 and (top1_tok in stop_set or samp_tok in stop_set):
                        eos_scores = {sid: float(raw_probs[0, i_star, sid].item()) for sid in stop_ids}
                        top_eos_id = max(eos_scores, key=eos_scores.get)
                        non_eos_logits = gen_logits[0, i_star].clone()
                        for sid in stop_ids:
                            non_eos_logits[sid] = -1e9
                        non_eos_logits[mask_id] = -1e9
                        top_content_id = int(torch.argmax(non_eos_logits).item())
                        found = {
                            "seed": seed,
                            "step_idx": i,
                            "i_star": i_star,
                            "eos_id": top_eos_id,
                            "content_id": top_content_id,
                            "content_tok_str": tok.decode([top_content_id]),
                            "x_t": x.clone(),
                            "prefix_mask": gen_mask[0, :i_star].clone(),
                        }
                        break
                    x[0, prompt_len + sel[0]] = x0[0, sel[0]]
                if found is not None:
                    break

            if found is None:
                print(f"[ws3] No early EOS candidate found in steps <= {args.max_fork_step} for {qid}")
                per_prompt_records.append({"id": qid, "fork_found": False})
                continue

            i_star = found["i_star"]
            step_idx = found["step_idx"]
            x_b = found["x_t"].clone()  # Branch B: keep MASK at i*
            x_a = found["x_t"].clone()  # Branch A: commit EOS at i*
            x_a[0, prompt_len + i_star] = found["eos_id"]
            x_c = found["x_t"].clone()  # Branch C: commit top non-EOS content at SAME i*
            x_c[0, prompt_len + i_star] = found["content_id"]

            batch_x = torch.cat([x_a, x_b, x_c], dim=0)
            b_logits = _dream_shifted_logits(model, batch_x)[:, prompt_len:, :]
            b_probs = F.softmax(b_logits, dim=-1)
            p_eos_all = sum(b_probs[:, :, sid] for sid in stop_ids if sid < b_probs.shape[-1])  # [3, max_new]

            prefix_masked_pos = [j for j in range(i_star) if bool(found["prefix_mask"][j].item())]
            diffs_ab = []
            diffs_ac = []
            bins_ab: dict[str, list[float]] = {b[0]: [] for b in DIST_BINS}
            bins_ac: dict[str, list[float]] = {b[0]: [] for b in DIST_BINS}
            for j in prefix_masked_pos:
                pa = float(p_eos_all[0, j].item())
                pb = float(p_eos_all[1, j].item())
                pc = float(p_eos_all[2, j].item())
                dab = pa - pb
                dac = pa - pc
                diffs_ab.append(dab)
                diffs_ac.append(dac)
                agg_ab_all.append(dab)
                agg_ac_all.append(dac)
                dist = i_star - j
                for bname, lo, hi in DIST_BINS:
                    if lo <= dist <= hi:
                        bins_ab[bname].append(dab)
                        bins_ac[bname].append(dac)
                        agg_ab_by_bin[bname].append(dab)
                        agg_ac_by_bin[bname].append(dac)
                        break

            # Policy-level matched-NFE continuation from Branch A vs Branch C
            res_a_k = [
                _continue_entropy_policy(
                    model, x_a, prompt_len, step_idx + 1, steps, timesteps,
                    mask_id, stop_ids, tok, temperature, top_p, seed=1000 + ks,
                )
                for ks in range(args.k_cont)
            ]
            res_c_k = [
                _continue_entropy_policy(
                    model, x_c, prompt_len, step_idx + 1, steps, timesteps,
                    mask_id, stop_ids, tok, temperature, top_p, seed=1000 + ks,
                )
                for ks in range(args.k_cont)
            ]
            cont_a_all.extend(res_a_k)
            cont_c_all.extend(res_c_k)

            rec = {
                "id": qid,
                "fork_found": True,
                "discovery_seed": found["seed"],
                "fork_step_1idx": step_idx + 1,
                "i_star": i_star,
                "content_token": found["content_tok_str"],
                "n_prefix_masked": len(prefix_masked_pos),
                "mean_delta_p_eos_A_minus_B": float(np.mean(diffs_ab)) if diffs_ab else float("nan"),
                "mean_delta_p_eos_A_minus_C": float(np.mean(diffs_ac)) if diffs_ac else float("nan"),
                "bins_A_minus_B": {k: (float(np.mean(v)) if v else float("nan")) for k, v in bins_ab.items()},
                "bins_A_minus_C": {k: (float(np.mean(v)) if v else float("nan")) for k, v in bins_ac.items()},
                "cont_A_commit_eos": {
                    "mean_act_len": float(np.mean([r["act_len"] for r in res_a_k])),
                    "trunc_rate": float(np.mean([r["truncated"] for r in res_a_k])),
                    "mean_rep4": float(np.mean([r["rep4"] for r in res_a_k])),
                    "samples": res_a_k,
                },
                "cont_C_commit_content": {
                    "mean_act_len": float(np.mean([r["act_len"] for r in res_c_k])),
                    "trunc_rate": float(np.mean([r["truncated"] for r in res_c_k])),
                    "mean_rep4": float(np.mean([r["rep4"] for r in res_c_k])),
                    "samples": res_c_k,
                },
            }
            per_prompt_records.append(rec)
            print(
                f"[ws3] {qid}: step={step_idx+1} i*={i_star} | dEOS(A-B)={rec['mean_delta_p_eos_A_minus_B']:+.4f} "
                f"dEOS(A-C)={rec['mean_delta_p_eos_A_minus_C']:+.4f} | ActLen A={rec['cont_A_commit_eos']['mean_act_len']:.1f} "
                f"vs C={rec['cont_C_commit_content']['mean_act_len']:.1f}"
            )
    finally:
        unload_model(model)

    summary = {
        "model": model_id,
        "precision": args.precision,
        "per_prompt": per_prompt_records,
        "aggregate_step1": {
            "n_forked_prompts": sum(1 for r in per_prompt_records if r.get("fork_found")),
            "mean_delta_p_eos_A_minus_B": float(np.mean(agg_ab_all)) if agg_ab_all else float("nan"),
            "mean_delta_p_eos_A_minus_C": float(np.mean(agg_ac_all)) if agg_ac_all else float("nan"),
            "by_distance_bin": {
                bname: {
                    "n_positions": len(agg_ab_by_bin[bname]),
                    "mean_A_minus_B": float(np.mean(agg_ab_by_bin[bname])) if agg_ab_by_bin[bname] else float("nan"),
                    "mean_A_minus_C": float(np.mean(agg_ac_by_bin[bname])) if agg_ac_by_bin[bname] else float("nan"),
                }
                for bname, _, _ in DIST_BINS
            },
        },
        "aggregate_continuation": {
            "A_commit_eos": {
                "n": len(cont_a_all),
                "mean_act_len": float(np.mean([r["act_len"] for r in cont_a_all])) if cont_a_all else float("nan"),
                "trunc_rate": float(np.mean([r["truncated"] for r in cont_a_all])) if cont_a_all else float("nan"),
                "mean_rep4": float(np.mean([r["rep4"] for r in cont_a_all])) if cont_a_all else float("nan"),
            },
            "C_commit_content": {
                "n": len(cont_c_all),
                "mean_act_len": float(np.mean([r["act_len"] for r in cont_c_all])) if cont_c_all else float("nan"),
                "trunc_rate": float(np.mean([r["truncated"] for r in cont_c_all])) if cont_c_all else float("nan"),
                "mean_rep4": float(np.mean([r["rep4"] for r in cont_c_all])) if cont_c_all else float("nan"),
            },
        },
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "ws3_eos_intervention.json"
    md_path = out_dir / "WS3_EOS_INTERVENTION.md"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# WS-3: 3-Branch Same-Position Causal EOS Intervention (`Dream-7B-Instruct`, NF4+FP32, T4 `$0`)",
        "",
        "Tại cùng trạng thái $x_t$ và cùng vị trí ứng viên EOS $i^*$: **Branch A** (`commit EOS`), **Branch B** (`keep MASK`), **Branch C** (`commit top non-EOS content`).",
        "",
        "## 1. Per-Prompt Fork & Downstream Continuation (`K=4` matched NFE)",
        "",
        "| Prompt | Step | `i*` | Content `C` | `#Mask<i*` | `ΔP_EOS (A-B)` | `ΔP_EOS (A-C)` | `ActLen (A -> C)` | `Trunc (A -> C)` | `Rep4 (A -> C)` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in per_prompt_records:
        if not r.get("fork_found"):
            md_lines.append(f"| `{r['id']}` | — | — | — | — | — | — | — | — | — |")
            continue
        ca = r["cont_A_commit_eos"]
        cc = r["cont_C_commit_content"]
        md_lines.append(
            f"| `{r['id']}` | {r['fork_step_1idx']} | {r['i_star']} | `{r['content_token']}` | {r['n_prefix_masked']} | "
            f"{r['mean_delta_p_eos_A_minus_B']:+.4f} | {r['mean_delta_p_eos_A_minus_C']:+.4f} | "
            f"{ca['mean_act_len']:.1f} -> {cc['mean_act_len']:.1f} | {ca['trunc_rate']:.2f} -> {cc['trunc_rate']:.2f} | "
            f"{ca['mean_rep4']:.3f} -> {cc['mean_rep4']:.3f} |"
        )
    md_lines.extend([
        "",
        "## 2. Aggregate Prefix EOS Spillover by Distance `d = i* - j`",
        "",
        "| Distance `i* - j` | `n_positions` | `Mean ΔP_EOS (A - B)` | `Mean ΔP_EOS (A - C)` |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for bname, _, _ in DIST_BINS:
        bd = summary["aggregate_step1"]["by_distance_bin"][bname]
        md_lines.append(f"| `{bname}` | {bd['n_positions']} | {bd['mean_A_minus_B']:+.4f} | {bd['mean_A_minus_C']:+.4f} |")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[ws3] Saved {json_path} and {md_path}")


if __name__ == "__main__":
    main()
