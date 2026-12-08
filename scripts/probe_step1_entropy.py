#!/usr/bin/env python3
"""Gate M0: Unified Step-1 Shannon entropy probe (in bits, zero <eos> canvas-averaging confound).

Runs 1 forward pass per prompt across all 6 Stage 1 dLLMs on val_unseen CoverageQA (20 prompts)
and reports raw + post-(T, top_p) entropy in bits (log2) for:
  - pos0_bits: position 0 only
  - pos0_3_bits: mean over positions 0..3
  - non_eos_slots_bits: mean over slots where argmax(raw_probs) not in stop_token_ids
  - canvas_all_bits: full canvas mean (L=64 for Dream/LLaDA, b=32 Block-1 for LLaDA2/SDAR)
  - frac_eos_argmax: fraction of canvas slots whose step-1 argmax is already a stop token
  - pos0_eos_prob: P(stop) at position 0
"""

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

from src.data_utils import format_prompt, load_frozen_dataset, load_protocol
from src.model_loader import load_model_and_tokenizer, unload_model


def _apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)
    remove_mask = cum_probs > top_p
    remove_mask[..., 1:] = remove_mask[..., :-1].clone()
    remove_mask[..., 0] = False
    filtered = sorted_logits.masked_fill(remove_mask, -torch.inf)
    out = torch.full_like(logits, -torch.inf)
    out.scatter_(-1, sorted_idx, filtered)
    return out


def _entropy_bits_from_logits(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    probs = F.softmax(logits.float(), dim=-1)
    log2_probs = torch.log2(probs.clamp_min(1e-12))
    ent = -(probs * log2_probs).sum(dim=-1)
    return ent, probs


def summarize_step1_logits_entropy(
    logits_3d: torch.Tensor,
    *,
    mask_token_id: int,
    stop_token_ids: tuple[int, ...],
    temperatures: tuple[float, ...] = (0.6, 1.0),
    top_p: float = 0.95,
) -> dict[str, Any]:
    """Compute unified Shannon entropy in BITS (log2) for raw and post-(T, top_p) distributions."""
    work = logits_3d.float().clone()
    vocab_n = work.shape[-1]
    if 0 <= mask_token_id < vocab_n:
        work[..., mask_token_id] = -torch.inf

    raw_ent, raw_probs = _entropy_bits_from_logits(work)
    raw_argmax = torch.argmax(raw_probs, dim=-1)  # [B, L]
    valid_stops = [sid for sid in stop_token_ids if 0 <= sid < vocab_n]
    if valid_stops:
        stop_t = torch.tensor(valid_stops, device=work.device, dtype=raw_argmax.dtype)
        is_eos = torch.isin(raw_argmax, stop_t)
        pos0_eos_prob = raw_probs[:, 0, valid_stops].sum(dim=-1)
    else:
        is_eos = torch.zeros_like(raw_argmax, dtype=torch.bool)
        pos0_eos_prob = torch.zeros(work.shape[0], device=work.device, dtype=torch.float32)

    non_eos_mask = ~is_eos
    frac_eos = float(is_eos.float().mean().item())
    n_non_eos = float(non_eos_mask.float().sum(dim=-1).mean().item())

    def _agg(ent: torch.Tensor) -> dict[str, float]:
        pos0 = float(ent[:, 0].mean().item())
        pos0_3 = float(ent[:, : min(4, ent.shape[1])].mean().item())
        canvas_all = float(ent.mean().item())
        per_row_non_eos = []
        for i in range(ent.shape[0]):
            m = non_eos_mask[i]
            if torch.any(m):
                per_row_non_eos.append(float(ent[i, m].mean().item()))
        non_eos_val = float(np.mean(per_row_non_eos)) if per_row_non_eos else float("nan")
        return {
            "pos0_bits": pos0,
            "pos0_3_bits": pos0_3,
            "non_eos_slots_bits": non_eos_val,
            "canvas_all_bits": canvas_all,
            "frac_eos_argmax": frac_eos,
            "n_non_eos_slots": n_non_eos,
            "pos0_eos_prob": float(pos0_eos_prob.mean().item()),
        }

    out: dict[str, Any] = {"raw": _agg(raw_ent)}
    for temp in temperatures:
        scaled = work / max(float(temp), 1e-6)
        filtered = _apply_top_p(scaled, top_p)
        ent_t, _ = _entropy_bits_from_logits(filtered)
        out[f"post_T{temp:.1f}_topp{top_p:.2f}"] = _agg(ent_t)
    return out


DEFAULT_SPECS: dict[str, dict[str, Any]] = {
    "dream_base": {"model": "Dream-org/Dream-v0-Base-7B", "arch": "dream", "canvas_len": 64, "revision": None},
    "dream_inst": {"model": "Dream-org/Dream-v0-Instruct-7B", "arch": "dream", "canvas_len": 64, "revision": "05334cb9faaf763692dcf9d8737c642be2b2a6ae"},
    "llada_base": {"model": "GSAI-ML/LLaDA-8B-Base", "arch": "llada", "canvas_len": 64, "revision": None},
    "llada_inst": {"model": "GSAI-ML/LLaDA-8B-Instruct", "arch": "llada", "canvas_len": 64, "revision": "08b83a6feb34df1a6011b80c3c00c7563e963b07"},
    "llada2_mini": {"model": "inclusionAI/LLaDA2.0-mini", "arch": "llada2", "canvas_len": 32, "revision": "dad945cac317da394b390f82c7b40691d8a881ed"},
    "sdar_8b": {"model": "JetLM/SDAR-8B-Chat-b32", "arch": "sdar", "canvas_len": 32, "revision": "76fd4333a0c7e14a92e9873f05c295fd6954991a"},
}


@torch.no_grad()
def run_probe_for_model(
    key: str,
    spec: dict[str, Any],
    prompts: list[str],
    proto: dict[str, Any],
    *,
    batch_size: int = 8,
) -> dict[str, Any]:
    arch = spec["arch"]
    canvas_len = int(spec["canvas_len"])
    m_cfg = next(
        (v for v in proto["models"].values() if isinstance(v, dict) and v.get("id") == spec["model"]),
        {},
    )
    mask_token_id = int(m_cfg.get("mask_token_id", 126336))
    stop_ids = tuple(int(x) for x in m_cfg.get("stop_token_ids", []))
    revision = spec.get("revision") or m_cfg.get("revision")

    model, tokenizer = load_model_and_tokenizer(
        spec["model"],
        proto,
        is_diffusion=True,
        precision="bf16",
        revision=revision,
        block_diffusion=(arch in ("sdar", "llada2")),
    )
    if getattr(model.config, "mask_token_id", None) is not None:
        mask_token_id = int(model.config.mask_token_id)

    all_logits: list[torch.Tensor] = []
    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i : i + batch_size]
        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True)
        ids = enc["input_ids"].to(model.device)
        valid = enc["attention_mask"].to(model.device)

        if arch in ("sdar", "llada2"):
            pad = (-ids.shape[1]) % canvas_len
            prompt_len = ids.shape[1] + pad
            x = F.pad(F.pad(ids, (pad, 0), value=tokenizer.pad_token_id), (0, canvas_len), value=mask_token_id)
            v = F.pad(F.pad(valid, (pad, 0)), (0, canvas_len), value=1).bool()
            pos_ids = (v.long().cumsum(-1) - 1).clamp_min(0)
            block_ids = torch.arange(x.shape[-1], device=x.device) // canvas_len
            allowed = (block_ids[:, None] >= block_ids[None, :]) & v[:, None, :]
            allowed |= (~v[:, :, None]) & torch.eye(x.shape[-1], device=x.device, dtype=torch.bool)
            attn = allowed[:, None]
            if arch == "llada2":
                attn = attn.to(torch.bfloat16).log()
            out = model(x, attention_mask=attn, position_ids=pos_ids, use_cache=False)
            step1_logits = out.logits[:, prompt_len : prompt_len + canvas_len, :].cpu()
        else:
            prompt_len = ids.shape[1]
            x = F.pad(ids, (0, canvas_len), value=mask_token_id)
            if arch == "dream":
                if valid is not None and torch.any(valid == 0):
                    full_mask = F.pad(valid, (0, canvas_len), value=1)
                    tok_idx = full_mask.long().cumsum(-1) - 1
                    tok_idx.masked_fill_(full_mask == 0, 1)
                    attn_arg: Any = torch.logical_and(
                        full_mask.unsqueeze(1).unsqueeze(-2),
                        full_mask.unsqueeze(1).unsqueeze(-1),
                    )
                else:
                    tok_idx = None
                    attn_arg = "full"
                out = model(x, attn_arg, tok_idx)
                step1_logits = out.logits[:, prompt_len - 1 : prompt_len - 1 + canvas_len, :].cpu()
            else:
                attn = F.pad(valid, (0, canvas_len), value=1)
                out = model(x, attention_mask=attn, use_cache=False)
                step1_logits = out.logits[:, prompt_len : prompt_len + canvas_len, :].cpu()
        all_logits.append(step1_logits)

    unload_model(model)
    merged = torch.cat(all_logits, dim=0)
    summary = summarize_step1_logits_entropy(
        merged,
        mask_token_id=mask_token_id,
        stop_token_ids=stop_ids,
        temperatures=(0.6, 1.0),
        top_p=0.95,
    )
    summary["model_id"] = spec["model"]
    summary["arch"] = arch
    summary["canvas_len"] = canvas_len
    summary["n_prompts"] = len(prompts)
    return summary


def write_markdown_report(results: dict[str, Any], out_md: Path) -> None:
    lines = [
        "# Gate M0: Unified Step-1 Entropy Probe (`val_unseen CoverageQA`, Bits `log2`)",
        "",
        "| Model | `Canvas L` | `Raw Pos0` | `Raw NonEOS` | `Raw Canvas` | `Frac EOS Argmax` | `T=0.6 Pos0` | `T=0.6 NonEOS` | `T=0.6 Canvas` | `T=1.0 Pos0` | `T=1.0 NonEOS` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key in sorted(results):
        r = results[key]
        raw = r["raw"]
        t06 = r["post_T0.6_topp0.95"]
        t10 = r["post_T1.0_topp0.95"]
        lines.append(
            f"| `{key}` | {r['canvas_len']} | {raw['pos0_bits']:.2f} | {raw['non_eos_slots_bits']:.2f} | "
            f"{raw['canvas_all_bits']:.2f} | {raw['frac_eos_argmax']:.3f} | "
            f"{t06['pos0_bits']:.2f} | {t06['non_eos_slots_bits']:.2f} | {t06['canvas_all_bits']:.2f} | "
            f"{t10['pos0_bits']:.2f} | {t10['non_eos_slots_bits']:.2f} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_SPECS.keys()), choices=list(DEFAULT_SPECS.keys()))
    parser.add_argument("--split", default="val_unseen", choices=("val_unseen",))
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "phase_b_stage1_diagnostics")
    args = parser.parse_args()

    proto = load_protocol(ROOT / "configs" / "r6_protocol.yaml")
    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    cov_qids = set(manifest["splits"]["coverageqa"][args.split])
    items = [r for r in load_frozen_dataset("coverageqa") if r["id"] in cov_qids]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "step1_entropy_probe.json"
    existing: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}

    for key in args.models:
        spec = DEFAULT_SPECS[key]
        prompts = [format_prompt(r, proto, mode="unified_fewshot") for r in items]
        print(f"[PROBE M0] Running 1-step forward probe for {key} ({spec['model']}) on {len(prompts)} prompts...", flush=True)
        existing[key] = run_probe_for_model(key, spec, prompts, proto)
        out_json.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

    write_markdown_report(existing, args.out_dir / "STEP1_ENTROPY_PROBE.md")
    print(f"[DONE] Saved Gate M0 probe -> {args.out_dir / 'STEP1_ENTROPY_PROBE.md'}", flush=True)


if __name__ == "__main__":
    main()
