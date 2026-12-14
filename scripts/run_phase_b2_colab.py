#!/usr/bin/env python3
"""Colab A100 runner for Wave 2 (Phase B2: Decoupled Commitment, Factorial Ablation & Transfer).

Stages:
  - b2_a_factorial:  2x2 (SAS-Commit x SN-COE) + Leave-One-Out (LCR) + P0 baselines (EGI, Fixed PL 0.05)
                     on Dream-Inst & LLaDA-Inst (val_unseen + short_suite, chat_template, T=0.6)
  - b2_b_transfer:   Zero-tuning Block Diffusion transfer (SDAR-8B-Chat-b32 & LLaDA2.0-mini)
                     using the exact same Decoupled Commitment hyperparameters
  - all:             b2_a_factorial -> b2_b_transfer
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_phase_b_stage1_colab import (
    DEFAULT_ROOT,
    clear_hf_model_cache,
    pin_transformers,
    run_cmd,
)

MODELS = {
    "dream": ("Dream-org/Dream-v0-Instruct-7B", "05334cb9faaf763692dcf9d8737c642be2b2a6ae", "dream", None, "4.57.6"),
    "llada": ("GSAI-ML/LLaDA-8B-Instruct", "08b83a6feb34df1a6011b80c3c00c7563e963b07", "llada", None, "4.57.6"),
    "llada2": ("inclusionAI/LLaDA2.0-mini", "dad945cac317da394b390f82c7b40691d8a881ed", "llada2", 32, "4.57.6"),
    "sdar": ("JetLM/SDAR-8B-Chat-b32", "76fd4333a0c7e14a92e9873f05c295fd6954991a", "sdar", 32, "4.52.4"),
}


def b2_bench_cmd(
    root: Path,
    out_dir: Path,
    *,
    model: str,
    revision: str,
    arch: str,
    datasets: str,
    split: str = "val_unseen",
    alg: str = "strict_tpp",
    k: int = 8,
    temperature: float = 0.6,
    steps: int = 0,
    steps_ratio: float | None = 0.5,
    max_new_tokens: int | None = None,
    alg_temp: float = 0.0,
    sas_commit: bool = False,
    sas_early_frac: float = 0.85,
    sas_min_content: int = 1,
    sn_coe_mode: str = "none",
    sn_coe_target_disp: float = 0.35,
    block_length: int | None = None,
    log_acceptance: bool = True,
) -> list[str]:
    cmd = [
        sys.executable,
        "-u",
        str(root / "scripts/run_benchmark.py"),
        "--protocol",
        str(root / "configs/r6_protocol.yaml"),
        "--model",
        model,
        "--revision",
        revision,
        "--arch",
        arch,
        "--precision",
        "bf16",
        "--datasets",
        datasets,
        "--split",
        split,
        "--k",
        str(k),
        "--steps",
        str(steps),
        "--alg",
        alg,
        "--temperature",
        str(temperature),
        "--alg-temp",
        str(alg_temp),
        "--alg-temp-schedule",
        "constant",
        "--seed",
        "42",
        "--prompt-mode",
        "unified_fewshot",
        "--open-prompt-mode",
        "chat_template",
        "--batch-size-qa",
        "8",
        "--batch-size-open",
        "8",
        "--eoser-min-gamma",
        "1.0",
        "--taps-sigma",
        "0",
        "--eos-suppress-frac",
        "0",
        "--sn-coe-mode",
        sn_coe_mode,
        "--sn-coe-target-disp",
        str(sn_coe_target_disp),
        "--out-dir",
        str(out_dir),
    ]
    if steps == 0 and steps_ratio is not None:
        cmd.extend(["--steps-ratio", str(steps_ratio)])
    if max_new_tokens is not None:
        cmd.extend(["--max-new-tokens", str(max_new_tokens)])
    if block_length is not None:
        cmd.extend(["--block-length", str(block_length)])
    if sas_commit:
        cmd.extend([
            "--sas-commit",
            "--sas-early-frac",
            str(sas_early_frac),
            "--sas-min-content",
            str(sas_min_content),
        ])
    if log_acceptance:
        cmd.append("--log-candidate-acceptance")
    return cmd


def build_phase_b2_tasks(root: Path, stage: str) -> list[tuple[str, list[str], bool, str]]:
    b2_root = root / "results" / "phase_b2"
    tasks: list[tuple[str, list[str], bool, str]] = []

    if stage == "b2_a_factorial":
        for mkey in ("dream", "llada"):
            model_id, rev, arch, blk_len, tf_ver = MODELS[mkey]
            m_specs: list[tuple[str, str, str, dict[str, Any]]] = [
                # (tag, datasets, split, overrides)
                (
                    f"b2_{mkey}_s0_c1_sncoe_val",
                    "coverageqa,infinity_chat100",
                    "val_unseen",
                    {"alg": "strict_tpp", "sas_commit": False, "sn_coe_mode": "target_disp"},
                ),
                (
                    f"b2_{mkey}_s0_c1_sncoe_short",
                    "short_suite",
                    "short_suite",
                    {"alg": "strict_tpp", "sas_commit": False, "sn_coe_mode": "target_disp", "steps": 32, "max_new_tokens": 64},
                ),
                (
                    f"b2_{mkey}_s1_c0_sas_val",
                    "coverageqa,infinity_chat100",
                    "val_unseen",
                    {"alg": "strict_tpp", "sas_commit": True, "sn_coe_mode": "none"},
                ),
                (
                    f"b2_{mkey}_s1_c1_full_val",
                    "coverageqa,infinity_chat100",
                    "val_unseen",
                    {"alg": "strict_tpp", "sas_commit": True, "sn_coe_mode": "target_disp"},
                ),
                (
                    f"b2_{mkey}_s1_c1_full_short",
                    "short_suite",
                    "short_suite",
                    {"alg": "strict_tpp", "sas_commit": True, "sn_coe_mode": "target_disp", "steps": 32, "max_new_tokens": 64},
                ),
                (
                    f"b2_{mkey}_s0_c0_det_short",
                    "short_suite",
                    "short_suite",
                    {"alg": "strict_tpp", "sas_commit": False, "sn_coe_mode": "none", "steps": 32, "max_new_tokens": 64},
                ),
                (
                    f"b2_{mkey}_loo_lcr_full_val",
                    "coverageqa,infinity_chat100",
                    "val_unseen",
                    {"alg": "maskgit_plus", "sas_commit": True, "sn_coe_mode": "target_disp"},
                ),
                (
                    f"b2_{mkey}_base_egi_val",
                    "coverageqa,infinity_chat100",
                    "val_unseen",
                    {"alg": "egi", "sas_commit": False, "sn_coe_mode": "none", "alg_temp": 0.0},
                ),
                (
                    f"b2_{mkey}_base_pl05_cov",
                    "coverageqa",
                    "val_unseen",
                    {"alg": "strict_tpp", "sas_commit": False, "sn_coe_mode": "none", "alg_temp": 0.05, "steps": 32, "max_new_tokens": 64},
                ),
            ]
            for idx_s, (tag, ds, sp, ov) in enumerate(m_specs):
                sub = "short_suite" if sp == "short_suite" else "val_unseen"
                tasks.append((
                    tag,
                    b2_bench_cmd(
                        root,
                        b2_root / sub / tag,
                        model=model_id,
                        revision=rev,
                        arch=arch,
                        datasets=ds,
                        split=sp,
                        block_length=blk_len,
                        **ov,
                    ),
                    idx_s == len(m_specs) - 1,
                    tf_ver,
                ))
        return tasks

    if stage == "b2_b_transfer":
        # Complete short_suite guardrails for cleanest Wave 2 policies (Strict TPP + PL 0.20 & EGI)
        # + SDAR-8B-Chat-b32 transfer (Det vs Strict TPP + PL 0.20; LLaDA2 CovQA already in Gate B1)
        for mkey in ("dream", "llada"):
            model_id, rev, arch, blk_len, tf_ver = MODELS[mkey]
            tasks.append((
                f"b2_{mkey}_pl20_short",
                b2_bench_cmd(
                    root,
                    b2_root / "short_suite" / f"b2_{mkey}_pl20_short",
                    model=model_id,
                    revision=rev,
                    arch=arch,
                    datasets="short_suite",
                    split="short_suite",
                    alg="strict_tpp",
                    steps=32,
                    max_new_tokens=64,
                    alg_temp=0.20,
                    block_length=blk_len,
                ),
                False,
                tf_ver,
            ))
            tasks.append((
                f"b2_{mkey}_egi_short",
                b2_bench_cmd(
                    root,
                    b2_root / "short_suite" / f"b2_{mkey}_egi_short",
                    model=model_id,
                    revision=rev,
                    arch=arch,
                    datasets="short_suite",
                    split="short_suite",
                    alg="egi",
                    steps=32,
                    max_new_tokens=64,
                    alg_temp=0.0,
                    block_length=blk_len,
                ),
                True,
                tf_ver,
            ))

        sd_id, sd_rev, sd_arch, sd_blk, sd_tf = MODELS["sdar"]
        sd_specs = [
            (
                "b2_sdar_s0_c0_det_val",
                "coverageqa,infinity_chat100",
                "val_unseen",
                {"alg": "strict_tpp", "sas_commit": False, "sn_coe_mode": "none", "alg_temp": 0.0},
            ),
            (
                "b2_sdar_pl20_val",
                "coverageqa,infinity_chat100",
                "val_unseen",
                {"alg": "strict_tpp", "sas_commit": False, "sn_coe_mode": "none", "alg_temp": 0.20},
            ),
        ]
        for idx_s, (tag, ds, sp, ov) in enumerate(sd_specs):
            tasks.append((
                tag,
                b2_bench_cmd(
                    root,
                    b2_root / "val_unseen" / tag,
                    model=sd_id,
                    revision=sd_rev,
                    arch=sd_arch,
                    datasets=ds,
                    split=sp,
                    block_length=sd_blk,
                    **ov,
                ),
                idx_s == len(sd_specs) - 1,
                sd_tf,
            ))
        return tasks

    raise ValueError(f"Unknown Phase B2 stage: {stage}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("b2_a_factorial", "b2_b_transfer", "all"), required=True)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-cache-clean", action="store_true")
    args = parser.parse_args()

    stages = ("b2_a_factorial", "b2_b_transfer") if args.stage == "all" else (args.stage,)
    records: list[dict[str, Any]] = []
    for stg in stages:
        for label, cmd, clean_after, tf_ver in build_phase_b2_tasks(args.root, stg):
            if args.dry_run:
                print(f"[{stg}/{label}] (transformers=={tf_ver}) {' '.join(cmd)}")
                continue
            pin_transformers(tf_ver)
            run_cmd(label, cmd, args.root, records)
            if clean_after and not args.no_cache_clean:
                clear_hf_model_cache()

    if not args.dry_run:
        log_dir = args.root / "results" / "phase_b2"
        log_dir.mkdir(parents=True, exist_ok=True)
        out_log = log_dir / f"timing_{args.stage}.json"
        out_log.write_text(json.dumps({"stage": args.stage, "tasks": records}, indent=2) + "\n", encoding="utf-8")
        print(f"[DONE] Saved Phase B2 timing log to {out_log}", flush=True)


if __name__ == "__main__":
    main()
