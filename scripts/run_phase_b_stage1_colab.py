#!/usr/bin/env python3
"""Self-contained Colab A100 runner for Stage 1 supplementary experiments.

Covers:
  - smoke:             R4 sanity checks on Colab A100 (AR T=0.6, SDAR flash_attn/forward, LLaDA2.0-mini VRAM/forward)
  - card1_ar_t06:      Matched-Temperature Control — AR (Qwen/Llama Base & Inst) at T=0.6 on val_unseen + K=32 + short_suite
  - card1_dllm_t10:    Matched-Temperature Control — dLLMs (Dream/LLaDA Base C00 + Inst C00/C10) at T=1.0 on val_unseen + K=32 + short_suite
  - card1_dllm_base_t10: Incremental 2-run slice — Dream-Base & LLaDA-Base C00 at T=1.0 on val_unseen (completes symmetric 3-way Base anchor)
  - card2_full_canvas: Paired Order-Only Control (TAPS=0, preserve-stop) on Dream & LLaDA (CovQA K=32)
  - card2_block_diff:  Paired Order-Only Control (TAPS=0, preserve-stop) on SDAR-8B-Chat-b32 & LLaDA2.0-mini (CovQA K=32) + unified eval
  - card2_llada_fallback_t050: Optional G1 fallback probe — LLaDA Order-Only at alg_temp=0.50 (separate out-root)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any


DEFAULT_ROOT = Path("/content/diffusion_collapse")


def clear_hf_model_cache() -> None:
    """Remove downloaded Hugging Face model weight blobs between families to prevent Colab disk exhaustion."""
    hub_dirs = [
        Path(os.environ.get("HF_HUB_CACHE", "")),
        Path(os.environ.get("HF_HOME", "")) / "hub",
        Path.home() / ".cache" / "huggingface" / "hub",
    ]
    seen: set[Path] = set()
    for hub_dir in hub_dirs:
        if not str(hub_dir) or hub_dir in seen or not hub_dir.exists():
            continue
        seen.add(hub_dir)
        for item in hub_dir.glob("models--*"):
            if item.is_dir():
                print(f"[CACHE CLEAN] Removing {item}", flush=True)
                shutil.rmtree(item, ignore_errors=True)
    gc.collect()


def bench_cmd(
    root: Path,
    out_dir: Path,
    *,
    model: str,
    arch: str,
    datasets: str,
    split: str,
    alg: str,
    k: int = 8,
    temperature: float = 0.6,
    steps: int = 0,
    steps_ratio: float | None = None,
    eoser_min_gamma: float = 1.0,
    taps_sigma: float = 0.0,
    prompt_mode: str = "unified_fewshot",
    open_prompt_mode: str | None = None,
    log_sel_entropy: bool = False,
    start_chunk: int = 0,
    merge_prefix_dir: Path | None = None,
    max_items: int | None = None,
    max_new_tokens: int | None = None,
    revision: str | None = None,
    block_length: int | None = None,
    preserve_stop_commitments: bool = False,
    alg_temp: float | None = None,
    alg_temp_schedule: str | None = None,
) -> list[str]:
    cmd = [
        sys.executable,
        "-u",
        str(root / "scripts/run_benchmark.py"),
        "--protocol",
        str(root / "configs/r6_protocol.yaml"),
        "--model",
        model,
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
        "--seed",
        "42",
        "--prompt-mode",
        prompt_mode,
        "--batch-size-qa",
        "8",
        "--batch-size-open",
        "8",
        "--out-dir",
        str(out_dir),
    ]
    if revision:
        cmd.extend(["--revision", revision])
    if open_prompt_mode:
        cmd.extend(["--open-prompt-mode", open_prompt_mode])
    if steps_ratio is not None:
        cmd.extend(["--steps-ratio", str(steps_ratio)])
    if max_new_tokens is not None:
        cmd.extend(["--max-new-tokens", str(max_new_tokens)])
    if max_items is not None:
        cmd.extend(["--max-items", str(max_items)])
    if block_length is not None:
        cmd.extend(["--block-length", str(block_length)])
    if alg_temp is not None:
        cmd.extend(["--alg-temp", str(alg_temp)])
    if alg_temp_schedule:
        cmd.extend(["--alg-temp-schedule", alg_temp_schedule])
    if eoser_min_gamma < 1.0:
        cmd.extend(["--eoser-min-gamma", str(eoser_min_gamma), "--eoser-mode", "linear"])
    if taps_sigma > 0.0:
        cmd.extend(["--taps-sigma", str(taps_sigma)])
    if preserve_stop_commitments:
        cmd.append("--preserve-stop-commitments")
    if log_sel_entropy:
        cmd.append("--log-sel-entropy")
    if start_chunk > 0 and merge_prefix_dir is not None:
        cmd.extend(["--start-chunk", str(start_chunk), "--merge-prefix-dir", str(merge_prefix_dir)])
    return cmd


def pin_transformers(version: str) -> None:
    """Install exact transformers version required by the upcoming checkpoint (e.g., 4.52.4 for SDAR, 4.57.6 for others)."""
    check = subprocess.run(
        [sys.executable, "-c", f"import transformers; assert transformers.__version__ == {version!r}"],
        capture_output=True,
    )
    if check.returncode == 0:
        return
    print(f"[ENV PIN] Switching transformers -> {version}", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", f"transformers=={version}"])


def build_stage_tasks(root: Path, stage: str) -> list[tuple[str, list[str], bool, str]]:
    """Return ordered list of (label, cmd, clear_cache_after, transformers_version) for the requested stage."""
    mt_root = root / "results" / "phase_b_matched_temp" / "val_unseen"
    smoke_root = Path("/tmp/stage1_smoke")

    if stage == "smoke":
        return [
            (
                "smoke_ar_qwen_t06",
                bench_cmd(
                    root,
                    smoke_root / "qwen_t06",
                    model="Qwen/Qwen2.5-7B-Instruct",
                    arch="ar",
                    datasets="coverageqa",
                    split="val_unseen",
                    alg="ar",
                    k=4,
                    temperature=0.6,
                    open_prompt_mode="chat_template",
                    max_items=1,
                    max_new_tokens=16,
                ),
                True,
                "4.57.6",
            ),
            (
                "smoke_llada2_block",
                bench_cmd(
                    root,
                    smoke_root / "llada2_block",
                    model="inclusionAI/LLaDA2.0-mini",
                    revision="dad945cac317da394b390f82c7b40691d8a881ed",
                    arch="llada2",
                    datasets="coverageqa",
                    split="val_unseen",
                    alg="maskgit_plus",
                    k=8,
                    temperature=0.6,
                    steps=4,
                    max_new_tokens=64,
                    block_length=32,
                    alg_temp=0.2,
                    preserve_stop_commitments=True,
                    max_items=1,
                ),
                True,
                "4.57.6",
            ),
            (
                "smoke_sdar_block",
                bench_cmd(
                    root,
                    smoke_root / "sdar_block",
                    model="JetLM/SDAR-8B-Chat-b32",
                    revision="76fd4333a0c7e14a92e9873f05c295fd6954991a",
                    arch="sdar",
                    datasets="coverageqa",
                    split="val_unseen",
                    alg="maskgit_plus",
                    k=8,
                    temperature=0.6,
                    steps=4,
                    max_new_tokens=64,
                    block_length=32,
                    alg_temp=0.2,
                    preserve_stop_commitments=True,
                    max_items=1,
                ),
                True,
                "4.52.4",
            ),
        ]

    if stage == "card1_ar_t06":
        qwen_val = mt_root / "val_qwen_inst_ar_t06"
        llama_val = mt_root / "val_llama_inst_ar_t06"
        return [
            (
                "val_qwen_inst_ar_t06",
                bench_cmd(
                    root,
                    qwen_val,
                    model="Qwen/Qwen2.5-7B-Instruct",
                    arch="ar",
                    datasets="coverageqa,infinity_chat100",
                    split="val_unseen",
                    alg="ar",
                    k=8,
                    temperature=0.6,
                    open_prompt_mode="chat_template",
                ),
                False,
                "4.57.6",
            ),
            (
                "k32_qwen_inst_ar_t06",
                bench_cmd(
                    root,
                    mt_root / "k32_qwen_inst_ar_t06",
                    model="Qwen/Qwen2.5-7B-Instruct",
                    arch="ar",
                    datasets="coverageqa",
                    split="val_unseen",
                    alg="ar",
                    k=32,
                    temperature=0.6,
                    start_chunk=1,
                    merge_prefix_dir=qwen_val,
                ),
                False,
                "4.57.6",
            ),
            (
                "short_qwen_inst_ar_t06",
                bench_cmd(
                    root,
                    mt_root / "short_qwen_inst_ar_t06",
                    model="Qwen/Qwen2.5-7B-Instruct",
                    arch="ar",
                    datasets="short_suite",
                    split="short_suite",
                    alg="ar",
                    k=8,
                    temperature=0.6,
                    open_prompt_mode="chat_template",
                ),
                True,
                "4.57.6",
            ),
            (
                "val_qwen_base_ar_t06",
                bench_cmd(
                    root,
                    mt_root / "val_qwen_base_ar_t06",
                    model="Qwen/Qwen2.5-7B",
                    arch="ar",
                    datasets="coverageqa,infinity_chat100",
                    split="val_unseen",
                    alg="ar",
                    k=8,
                    temperature=0.6,
                    open_prompt_mode="unified_fewshot",
                ),
                True,
                "4.57.6",
            ),
            (
                "val_llama_inst_ar_t06",
                bench_cmd(
                    root,
                    llama_val,
                    model="meta-llama/Llama-3.1-8B-Instruct",
                    arch="ar",
                    datasets="coverageqa,infinity_chat100",
                    split="val_unseen",
                    alg="ar",
                    k=8,
                    temperature=0.6,
                    open_prompt_mode="chat_template",
                ),
                False,
                "4.57.6",
            ),
            (
                "k32_llama_inst_ar_t06",
                bench_cmd(
                    root,
                    mt_root / "k32_llama_inst_ar_t06",
                    model="meta-llama/Llama-3.1-8B-Instruct",
                    arch="ar",
                    datasets="coverageqa",
                    split="val_unseen",
                    alg="ar",
                    k=32,
                    temperature=0.6,
                    start_chunk=1,
                    merge_prefix_dir=llama_val,
                ),
                False,
                "4.57.6",
            ),
            (
                "short_llama_inst_ar_t06",
                bench_cmd(
                    root,
                    mt_root / "short_llama_inst_ar_t06",
                    model="meta-llama/Llama-3.1-8B-Instruct",
                    arch="ar",
                    datasets="short_suite",
                    split="short_suite",
                    alg="ar",
                    k=8,
                    temperature=0.6,
                    open_prompt_mode="chat_template",
                ),
                True,
                "4.57.6",
            ),
            (
                "val_llama_base_ar_t06",
                bench_cmd(
                    root,
                    mt_root / "val_llama_base_ar_t06",
                    model="meta-llama/Meta-Llama-3.1-8B",
                    arch="ar",
                    datasets="coverageqa,infinity_chat100",
                    split="val_unseen",
                    alg="ar",
                    k=8,
                    temperature=0.6,
                    open_prompt_mode="unified_fewshot",
                ),
                True,
                "4.57.6",
            ),
        ]

    if stage == "card1_dllm_t10":
        dream_c10 = mt_root / "val_dream_c10_thalf_t10"
        llada_c10 = mt_root / "val_llada_c10_thalf_t10"
        return [
            (
                "val_dream_c00_thalf_t10",
                bench_cmd(
                    root,
                    mt_root / "val_dream_c00_thalf_t10",
                    model="Dream-org/Dream-v0-Instruct-7B",
                    arch="dream",
                    datasets="coverageqa,infinity_chat100",
                    split="val_unseen",
                    alg="maskgit_plus",
                    k=8,
                    temperature=1.0,
                    steps_ratio=0.5,
                    eoser_min_gamma=1.0,
                    open_prompt_mode="chat_template",
                    log_sel_entropy=True,
                ),
                False,
                "4.57.6",
            ),
            (
                "val_dream_c10_thalf_t10",
                bench_cmd(
                    root,
                    dream_c10,
                    model="Dream-org/Dream-v0-Instruct-7B",
                    arch="dream",
                    datasets="coverageqa,infinity_chat100",
                    split="val_unseen",
                    alg="maskgit_plus",
                    k=8,
                    temperature=1.0,
                    steps_ratio=0.5,
                    eoser_min_gamma=0.4,
                    open_prompt_mode="chat_template",
                    log_sel_entropy=True,
                ),
                False,
                "4.57.6",
            ),
            (
                "k32_dream_c10_thalf_t10",
                bench_cmd(
                    root,
                    mt_root / "k32_dream_c10_thalf_t10",
                    model="Dream-org/Dream-v0-Instruct-7B",
                    arch="dream",
                    datasets="coverageqa",
                    split="val_unseen",
                    alg="maskgit_plus",
                    k=32,
                    temperature=1.0,
                    steps_ratio=0.5,
                    eoser_min_gamma=0.4,
                    log_sel_entropy=True,
                    start_chunk=1,
                    merge_prefix_dir=dream_c10,
                ),
                False,
                "4.57.6",
            ),
            (
                "short_dream_c10_thalf_t10",
                bench_cmd(
                    root,
                    mt_root / "short_dream_c10_thalf_t10",
                    model="Dream-org/Dream-v0-Instruct-7B",
                    arch="dream",
                    datasets="short_suite",
                    split="short_suite",
                    alg="maskgit_plus",
                    k=8,
                    temperature=1.0,
                    steps_ratio=0.5,
                    eoser_min_gamma=0.4,
                    open_prompt_mode="chat_template",
                    log_sel_entropy=True,
                ),
                True,
                "4.57.6",
            ),
            (
                "val_llada_c00_thalf_t10",
                bench_cmd(
                    root,
                    mt_root / "val_llada_c00_thalf_t10",
                    model="GSAI-ML/LLaDA-8B-Instruct",
                    arch="llada",
                    datasets="coverageqa,infinity_chat100",
                    split="val_unseen",
                    alg="maskgit_plus",
                    k=8,
                    temperature=1.0,
                    steps_ratio=0.5,
                    eoser_min_gamma=1.0,
                    open_prompt_mode="chat_template",
                    log_sel_entropy=True,
                ),
                False,
                "4.57.6",
            ),
            (
                "val_llada_c10_thalf_t10",
                bench_cmd(
                    root,
                    llada_c10,
                    model="GSAI-ML/LLaDA-8B-Instruct",
                    arch="llada",
                    datasets="coverageqa,infinity_chat100",
                    split="val_unseen",
                    alg="maskgit_plus",
                    k=8,
                    temperature=1.0,
                    steps_ratio=0.5,
                    eoser_min_gamma=0.4,
                    open_prompt_mode="chat_template",
                    log_sel_entropy=True,
                ),
                False,
                "4.57.6",
            ),
            (
                "k32_llada_c10_thalf_t10",
                bench_cmd(
                    root,
                    mt_root / "k32_llada_c10_thalf_t10",
                    model="GSAI-ML/LLaDA-8B-Instruct",
                    arch="llada",
                    datasets="coverageqa",
                    split="val_unseen",
                    alg="maskgit_plus",
                    k=32,
                    temperature=1.0,
                    steps_ratio=0.5,
                    eoser_min_gamma=0.4,
                    log_sel_entropy=True,
                    start_chunk=1,
                    merge_prefix_dir=llada_c10,
                ),
                False,
                "4.57.6",
            ),
            (
                "short_llada_c10_thalf_t10",
                bench_cmd(
                    root,
                    mt_root / "short_llada_c10_thalf_t10",
                    model="GSAI-ML/LLaDA-8B-Instruct",
                    arch="llada",
                    datasets="short_suite",
                    split="short_suite",
                    alg="maskgit_plus",
                    k=8,
                    temperature=1.0,
                    steps_ratio=0.5,
                    eoser_min_gamma=0.4,
                    open_prompt_mode="chat_template",
                    log_sel_entropy=True,
                ),
                True,
                "4.57.6",
            ),
            *build_stage_tasks(root, "card1_dllm_base_t10"),
        ]

    if stage == "card1_dllm_base_t10":
        return [
            (
                "val_dream_base_c00_thalf_t10",
                bench_cmd(
                    root,
                    mt_root / "val_dream_base_c00_thalf_t10",
                    model="Dream-org/Dream-v0-Base-7B",
                    arch="dream",
                    datasets="coverageqa,infinity_chat100",
                    split="val_unseen",
                    alg="maskgit_plus",
                    k=8,
                    temperature=1.0,
                    steps_ratio=0.5,
                    eoser_min_gamma=1.0,
                    open_prompt_mode="unified_fewshot",
                    log_sel_entropy=True,
                ),
                True,
                "4.57.6",
            ),
            (
                "val_llada_base_c00_thalf_t10",
                bench_cmd(
                    root,
                    mt_root / "val_llada_base_c00_thalf_t10",
                    model="GSAI-ML/LLaDA-8B-Base",
                    arch="llada",
                    datasets="coverageqa,infinity_chat100",
                    split="val_unseen",
                    alg="maskgit_plus",
                    k=8,
                    temperature=1.0,
                    steps_ratio=0.5,
                    eoser_min_gamma=1.0,
                    open_prompt_mode="unified_fewshot",
                    log_sel_entropy=True,
                ),
                True,
                "4.57.6",
            ),
        ]

    if stage == "card2_full_canvas":
        oc_script = str(root / "scripts/run_order_control.py")
        oc_root = str(root / "results/phase_b_order_control")
        return [
            (
                "order_control_dream",
                [sys.executable, "-u", oc_script, "--split", "val_unseen", "--out-root", oc_root, "--models", "dream"],
                True,
                "4.57.6",
            ),
            (
                "order_control_llada",
                [sys.executable, "-u", oc_script, "--split", "val_unseen", "--out-root", oc_root, "--models", "llada"],
                True,
                "4.57.6",
            ),
        ]

    if stage == "card2_block_diff":
        oc_script = str(root / "scripts/run_order_control.py")
        oc_root = str(root / "results/phase_b_order_control")
        return [
            (
                "order_control_llada2",
                [sys.executable, "-u", oc_script, "--split", "val_unseen", "--out-root", oc_root, "--models", "llada2"],
                True,
                "4.57.6",
            ),
            (
                "order_control_sdar",
                [sys.executable, "-u", oc_script, "--split", "val_unseen", "--out-root", oc_root, "--models", "sdar"],
                True,
                "4.52.4",
            ),
            (
                "order_control_eval_all4",
                [sys.executable, "-u", oc_script, "--split", "val_unseen", "--out-root", oc_root, "--evaluate-only"],
                False,
                "4.57.6",
            ),
        ]

    if stage == "card2_llada_fallback_t050":
        oc_script = str(root / "scripts/run_order_control.py")
        oc_root = str(root / "results/phase_b_order_control_t050")
        return [
            (
                "order_control_llada_t050",
                [
                    sys.executable,
                    "-u",
                    oc_script,
                    "--split",
                    "val_unseen",
                    "--out-root",
                    oc_root,
                    "--models",
                    "llada",
                    "--order-temp",
                    "0.50",
                ],
                True,
                "4.57.6",
            ),
        ]

    if stage == "probe_step1_entropy":
        probe_script = str(root / "scripts/probe_step1_entropy.py")
        return [
            (
                "probe_step1_entropy_457",
                [
                    sys.executable,
                    "-u",
                    probe_script,
                    "--models",
                    "dream_base",
                    "dream_inst",
                    "llada_base",
                    "llada_inst",
                    "llada2_mini",
                ],
                True,
                "4.57.6",
            ),
            (
                "probe_step1_entropy_sdar",
                [sys.executable, "-u", probe_script, "--models", "sdar_8b"],
                True,
                "4.52.4",
            ),
        ]

    if stage == "probe_llada_order_t10":
        oc_script = str(root / "scripts/run_order_control.py")
        oc_root = str(root / "results/phase_b_order_control_t10")
        return [
            (
                "order_control_llada_t10",
                [
                    sys.executable,
                    "-u",
                    oc_script,
                    "--split",
                    "val_unseen",
                    "--out-root",
                    oc_root,
                    "--models",
                    "llada",
                    "--token-temp",
                    "1.0",
                ],
                True,
                "4.57.6",
            ),
            (
                "order_control_llada_t10_eval",
                [
                    sys.executable,
                    "-u",
                    oc_script,
                    "--split",
                    "val_unseen",
                    "--out-root",
                    oc_root,
                    "--models",
                    "llada",
                    "--token-temp",
                    "1.0",
                    "--evaluate-only",
                ],
                False,
                "4.57.6",
            ),
        ]

    if stage == "probe_block_open_val":
        bo_root = root / "results/phase_b_block_open_val"
        tasks: list[tuple[str, list[str], bool, str]] = []
        specs = [
            ("dream", "Dream-org/Dream-v0-Instruct-7B", "05334cb9faaf763692dcf9d8737c642be2b2a6ae", "dream", None, 0.4, "4.57.6"),
            ("llada", "GSAI-ML/LLaDA-8B-Instruct", "08b83a6feb34df1a6011b80c3c00c7563e963b07", "llada", None, 0.4, "4.57.6"),
            ("llada2", "inclusionAI/LLaDA2.0-mini", "dad945cac317da394b390f82c7b40691d8a881ed", "llada2", 32, 1.0, "4.57.6"),
            ("sdar", "JetLM/SDAR-8B-Chat-b32", "76fd4333a0c7e14a92e9873f05c295fd6954991a", "sdar", 32, 1.0, "4.52.4"),
        ]
        for key, model_id, rev, arch, blk_len, gamma, tf_ver in specs:
            for arm_name, alg_temp in (("ctrl", 0.0), ("order", 0.20)):
                tasks.append(
                    (
                        f"bo_inf_{key}_{arm_name}",
                        bench_cmd(
                            root,
                            bo_root / f"inf_{key}_{arm_name}",
                            model=model_id,
                            revision=rev,
                            arch=arch,
                            datasets="infinity_chat100",
                            split="val_unseen",
                            alg="maskgit_plus",
                            k=8,
                            temperature=0.6,
                            steps=64,
                            max_new_tokens=128,
                            eoser_min_gamma=gamma,
                            block_length=blk_len,
                            alg_temp=alg_temp,
                            alg_temp_schedule="constant",
                            preserve_stop_commitments=True,
                        ),
                        False,
                        tf_ver,
                    )
                )
                tasks.append(
                    (
                        f"bo_short_{key}_{arm_name}",
                        bench_cmd(
                            root,
                            bo_root / f"short_{key}_{arm_name}",
                            model=model_id,
                            revision=rev,
                            arch=arch,
                            datasets="short_suite",
                            split="short_suite",
                            alg="maskgit_plus",
                            k=8,
                            temperature=0.6,
                            steps=32,
                            max_new_tokens=64,
                            eoser_min_gamma=gamma,
                            block_length=blk_len,
                            alg_temp=alg_temp,
                            alg_temp_schedule="constant",
                            preserve_stop_commitments=True,
                        ),
                        arm_name == "order",
                        tf_ver,
                    )
                )
        return tasks

    raise ValueError(f"Unknown stage: {stage}")


def run_cmd(label: str, cmd: list[str], root: Path, records: list[dict[str, Any]]) -> None:
    t0 = time.perf_counter()
    print(f"\n=== [{label}] START ===\n  cmd: {' '.join(cmd)}", flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    proc = subprocess.run(cmd, cwd=str(root), env=env)
    dt = time.perf_counter() - t0
    rec = {"label": label, "returncode": int(proc.returncode), "wall_sec": round(dt, 2)}
    records.append(rec)
    print(f"=== [{label}] DONE rc={proc.returncode} wall={dt:.1f}s ===", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Task '{label}' failed with returncode={proc.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=(
            "smoke",
            "card1_ar_t06",
            "card1_dllm_t10",
            "card1_dllm_base_t10",
            "card2_full_canvas",
            "card2_block_diff",
            "card2_llada_fallback_t050",
            "probe_step1_entropy",
            "probe_llada_order_t10",
            "probe_block_open_val",
            "all",
        ),
        required=True,
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-cache-clean", action="store_true")
    args = parser.parse_args()

    stages = (
        ("smoke", "card1_ar_t06", "card1_dllm_t10", "card2_full_canvas", "card2_block_diff")
        if args.stage == "all"
        else (args.stage,)
    )
    records: list[dict[str, Any]] = []
    for stg in stages:
        tasks = build_stage_tasks(args.root, stg)
        for label, cmd, clean_after, tf_ver in tasks:
            if args.dry_run:
                print(f"[{stg}/{label}] (transformers=={tf_ver}) {' '.join(cmd)}")
                continue
            pin_transformers(tf_ver)
            run_cmd(label, cmd, args.root, records)
            if clean_after and not args.no_cache_clean:
                clear_hf_model_cache()

    if not args.dry_run:
        log_dir = args.root / "results" / "phase_b_stage1_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        out_log = log_dir / f"timing_{args.stage}.json"
        out_log.write_text(json.dumps({"stage": args.stage, "tasks": records}, indent=2) + "\n", encoding="utf-8")
        print(f"[DONE] Saved timing log to {out_log}", flush=True)


if __name__ == "__main__":
    main()
