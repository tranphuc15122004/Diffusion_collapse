#!/usr/bin/env python3
"""Colab A100 runner for Wave 1 (Gate B1: Clean Causal Disentanglement).

Stages:
  - b1_a_clean:          Panel B1-A: {LCR (maskgit_plus), strict_tpp} x {0.0, 0.20} WITHOUT x0-dependent EOSER/preserve-stop
  - b1_b_stopping:       Panel B1-B: x0-independent SAS-Pos0 (--forbid-stop-at-pos0) on Dream, LLaDA, LLaDA2
  - b1_temp_factorial:   8-cell uniform pre-top-p (T_rank x T_sample x Order) on LLaDA-Inst (K=8 + K=32 fixed-rank slice)
  - all:                 b1_a_clean -> b1_b_stopping -> b1_temp_factorial
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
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
}


def b1_bench_cmd(
    root: Path,
    out_dir: Path,
    *,
    model: str,
    revision: str,
    arch: str,
    datasets: str,
    alg: str,
    k: int = 8,
    temperature: float = 0.6,
    rank_temperature: float | None = None,
    rank_pre_top_p: bool = False,
    steps: int = 32,
    max_new_tokens: int = 64,
    alg_temp: float = 0.0,
    eoser_min_gamma: float = 1.0,
    forbid_stop_at_pos0: bool = False,
    preserve_stop_commitments: bool = False,
    block_length: int | None = None,
    open_prompt_mode: str = "chat_template",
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
        "val_unseen",
        "--k",
        str(k),
        "--steps",
        str(steps),
        "--max-new-tokens",
        str(max_new_tokens),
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
        open_prompt_mode,
        "--batch-size-qa",
        "8",
        "--batch-size-open",
        "8",
        "--eoser-min-gamma",
        str(eoser_min_gamma),
        "--taps-sigma",
        "0",
        "--eos-suppress-frac",
        "0",
        "--out-dir",
        str(out_dir),
    ]
    if rank_temperature is not None:
        cmd.extend(["--rank-temperature", str(rank_temperature)])
    if rank_pre_top_p:
        cmd.append("--rank-pre-top-p")
    if block_length is not None:
        cmd.extend(["--block-length", str(block_length)])
    if forbid_stop_at_pos0:
        cmd.append("--forbid-stop-at-pos0")
    if preserve_stop_commitments:
        cmd.append("--preserve-stop-commitments")
    if log_acceptance:
        cmd.append("--log-candidate-acceptance")
    return cmd


def build_gate_b1_tasks(root: Path, stage: str) -> list[tuple[str, list[str], bool, str]]:
    b1_root = root / "results" / "phase_b_gate_b1" / "val_unseen"
    tasks: list[tuple[str, list[str], bool, str]] = []

    if stage == "b1_a_clean":
        # Clean 2x2: {maskgit_plus (LCR), strict_tpp} x {0.0, 0.20}, NO x0-dependent EOSER or preserve-stop
        for mkey in ("dream", "llada"):
            model_id, rev, arch, blk_len, tf_ver = MODELS[mkey]
            for alg in ("maskgit_plus", "strict_tpp"):
                for idx_t, alg_temp in enumerate((0.0, 0.20)):
                    tag = f"b1a_{mkey}_{alg}_at{int(round(alg_temp * 100)):02d}"
                    clean_after = (alg == "strict_tpp" and idx_t == 1)
                    tasks.append((
                        tag,
                        b1_bench_cmd(
                            root,
                            b1_root / "panel_b1_a" / tag,
                            model=model_id,
                            revision=rev,
                            arch=arch,
                            datasets="coverageqa",
                            alg=alg,
                            k=8,
                            temperature=0.6,
                            steps=32,
                            max_new_tokens=64,
                            alg_temp=alg_temp,
                            eoser_min_gamma=1.0,
                            forbid_stop_at_pos0=False,
                            preserve_stop_commitments=False,
                            block_length=blk_len,
                        ),
                        clean_after,
                        tf_ver,
                    ))
        return tasks

    if stage == "b1_b_stopping":
        # x0-independent minimal stopping (SAS-Pos0) on Dream & LLaDA (CovQA + InfChat) + LLaDA2 (CovQA)
        for mkey in ("dream", "llada"):
            model_id, rev, arch, blk_len, tf_ver = MODELS[mkey]
            for alg in ("maskgit_plus", "strict_tpp"):
                for idx_t, alg_temp in enumerate((0.0, 0.20)):
                    clean_after = (alg == "strict_tpp" and idx_t == 1)
                    tag_cov = f"b1b_{mkey}_{alg}_pos0_cov_at{int(round(alg_temp * 100)):02d}"
                    tasks.append((
                        tag_cov,
                        b1_bench_cmd(
                            root,
                            b1_root / "panel_b1_b" / tag_cov,
                            model=model_id,
                            revision=rev,
                            arch=arch,
                            datasets="coverageqa",
                            alg=alg,
                            k=8,
                            temperature=0.6,
                            steps=32,
                            max_new_tokens=64,
                            alg_temp=alg_temp,
                            forbid_stop_at_pos0=True,
                            preserve_stop_commitments=False,
                        ),
                        False,
                        tf_ver,
                    ))
                    tag_inf = f"b1b_{mkey}_{alg}_pos0_inf_at{int(round(alg_temp * 100)):02d}"
                    tasks.append((
                        tag_inf,
                        b1_bench_cmd(
                            root,
                            b1_root / "panel_b1_b" / tag_inf,
                            model=model_id,
                            revision=rev,
                            arch=arch,
                            datasets="infinity_chat100",
                            alg=alg,
                            k=8,
                            temperature=0.6,
                            steps=64,
                            max_new_tokens=128,
                            alg_temp=alg_temp,
                            forbid_stop_at_pos0=True,
                            preserve_stop_commitments=False,
                            open_prompt_mode="chat_template",
                        ),
                        clean_after,
                        tf_ver,
                    ))

        # LLaDA2.0-mini block diffusion: strict_tpp (0.0 & 0.20) vs existing maskgit_plus Card 2
        model_id, rev, arch, blk_len, tf_ver = MODELS["llada2"]
        for idx_t, alg_temp in enumerate((0.0, 0.20)):
            tag = f"b1b_llada2_strict_tpp_at{int(round(alg_temp * 100)):02d}"
            tasks.append((
                tag,
                b1_bench_cmd(
                    root,
                    b1_root / "panel_b1_b" / tag,
                    model=model_id,
                    revision=rev,
                    arch=arch,
                    datasets="coverageqa",
                    alg="strict_tpp",
                    k=8,
                    temperature=0.6,
                    steps=32,
                    max_new_tokens=64,
                    alg_temp=alg_temp,
                    block_length=blk_len,
                    preserve_stop_commitments=False,
                ),
                idx_t == 1,
                tf_ver,
            ))
        return tasks

    if stage == "b1_temp_factorial":
        # Full 8-cell uniform pre-top-p factorial on LLaDA-Inst (T_rank x T_sample x Order) at K=8
        # Plus K=32 on fixed T_rank=0.6 Sample x Order slice (4 cells)
        model_id, rev, arch, _, tf_ver = MODELS["llada"]
        cells = [
            (0.6, 0.6, 0.0, 32),
            (0.6, 0.6, 0.20, 32),
            (0.6, 1.0, 0.0, 32),
            (0.6, 1.0, 0.20, 32),
            (1.0, 0.6, 0.0, 8),
            (1.0, 0.6, 0.20, 8),
            (1.0, 1.0, 0.0, 8),
            (1.0, 1.0, 0.20, 8),
        ]
        for idx_c, (t_rank, t_samp, alg_temp, k_draws) in enumerate(cells):
            tag = (
                f"b1t_llada_tr{int(round(t_rank * 10)):02d}_"
                f"ts{int(round(t_samp * 10)):02d}_"
                f"at{int(round(alg_temp * 100)):02d}_k{k_draws}"
            )
            tasks.append((
                tag,
                b1_bench_cmd(
                    root,
                    b1_root / "panel_b1_temp" / tag,
                    model=model_id,
                    revision=rev,
                    arch=arch,
                    datasets="coverageqa",
                    alg="maskgit_plus",
                    k=k_draws,
                    temperature=t_samp,
                    rank_temperature=t_rank,
                    rank_pre_top_p=True,
                    steps=32,
                    max_new_tokens=64,
                    alg_temp=alg_temp,
                    eoser_min_gamma=0.4,
                    preserve_stop_commitments=True,
                ),
                idx_c == len(cells) - 1,
                tf_ver,
            ))
        return tasks

    raise ValueError(f"Unknown Gate B1 stage: {stage}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("b1_a_clean", "b1_b_stopping", "b1_temp_factorial", "all"),
        required=True,
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-cache-clean", action="store_true")
    args = parser.parse_args()

    stages = ("b1_a_clean", "b1_b_stopping", "b1_temp_factorial") if args.stage == "all" else (args.stage,)
    records: list[dict[str, Any]] = []
    for stg in stages:
        for label, cmd, clean_after, tf_ver in build_gate_b1_tasks(args.root, stg):
            if args.dry_run:
                print(f"[{stg}/{label}] (transformers=={tf_ver}) {' '.join(cmd)}")
                continue
            pin_transformers(tf_ver)
            run_cmd(label, cmd, args.root, records)
            if clean_after and not args.no_cache_clean:
                clear_hf_model_cache()

    if not args.dry_run:
        log_dir = args.root / "results" / "phase_b_gate_b1"
        log_dir.mkdir(parents=True, exist_ok=True)
        out_log = log_dir / f"timing_{args.stage}.json"
        out_log.write_text(json.dumps({"stage": args.stage, "tasks": records}, indent=2) + "\n", encoding="utf-8")
        print(f"[DONE] Saved Gate B1 timing log to {out_log}", flush=True)


if __name__ == "__main__":
    main()
