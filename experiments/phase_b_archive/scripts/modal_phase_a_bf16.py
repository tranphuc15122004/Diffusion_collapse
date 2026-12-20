#!/usr/bin/env python3
"""Modal GPU orchestrator for Phase A native BF16 verification across 3 Modal accounts."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import modal


ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = Path("/workspace/diffusion_collapse")
CACHE_MOUNT = Path("/mnt/dc-cache")
RESULTS_REMOTE_ROOT = CACHE_MOUNT / "results" / "phase_a_bf16"

MODAL_GPU = os.environ.get("MODAL_GPU", "A100-40GB")
MODAL_HF_SECRET_NAME = os.environ.get("MODAL_HF_SECRET_NAME", "").strip()
VOLUME_NAME = os.environ.get("MODAL_VOLUME_NAME", "diffusion-collapse-bf16")
VOLUME = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
SECRETS = [modal.Secret.from_name(MODAL_HF_SECRET_NAME)] if MODAL_HF_SECRET_NAME else []

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.6.0",
        "transformers==4.57.6",
        "accelerate==1.13.0",
        "bitsandbytes==0.49.2",
        "pyyaml==6.0.3",
        "scipy==1.16.3",
        "scikit-learn==1.8.0",
        "numpy==2.3.4",
        "huggingface_hub==0.36.2",
        "einops==0.8.2",
        "matplotlib==3.10.7",
        "sentencepiece>=0.2.0",
        "protobuf>=5.29.0",
        "safetensors>=0.4.5",
    )
    .env(
        {
            "HF_HOME": f"{CACHE_MOUNT}/hf",
            "HF_HUB_CACHE": f"{CACHE_MOUNT}/hf/hub",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONPATH": str(REMOTE_ROOT),
            "MODAL_GPU": MODAL_GPU,
            "MODAL_HF_SECRET_NAME": MODAL_HF_SECRET_NAME,
            "MODAL_VOLUME_NAME": VOLUME_NAME,
        }
    )
    .add_local_dir(ROOT / "configs", remote_path=str(REMOTE_ROOT / "configs"))
    .add_local_dir(ROOT / "data", remote_path=str(REMOTE_ROOT / "data"))
    .add_local_dir(ROOT / "src", remote_path=str(REMOTE_ROOT / "src"))
    .add_local_dir(ROOT / "scripts", remote_path=str(REMOTE_ROOT / "scripts"))
)

app = modal.App("diffusion-collapse-phase-a-bf16")


@dataclass(frozen=True)
class BenchTask:
    """Specification for a single run_benchmark.py invocation."""

    name: str
    model: str
    arch: str
    split: str = "pilot"
    datasets: str = "coverageqa,popqa_stratified,infinity_chat100"
    k: int = 8
    steps: int = 0
    alg: str = "entropy"
    temperature: float | None = None
    alg_temp: float | None = None
    alg_temp_schedule: str = "constant"
    steps_ratio: float | None = None
    eos_suppress_frac: float = 0.0
    log_sel_entropy: bool = False
    eoser_min_gamma: float = 1.0
    eoser_mode: str = "linear"
    taps_sigma: float = 0.0
    taps_psi: float = 0.90
    taps_start: float = 0.10
    taps_until: float = 0.70
    use_ass_schedule: bool = False
    forbid_stop_at_pos0: bool = False
    seed: int | None = None
    start_chunk: int = 0
    merge_prefix_relpath: str | None = None
    prompt_mode: str = "unified_fewshot"
    open_prompt_mode: str | None = None
    run_lem: bool = False
    max_new_tokens: int | None = None
    max_items: int | None = None
    pa_config: str | None = None
    top_p: float | None = None
    stop_exact: bool = False
    prior_contrast: float | None = None
    contrast_freq: str | None = None
    contrast_self: bool = False
    tail_admission: str | None = None
    tail_k: int = 20
    tail_stop_exempt: bool = True
    tail_head: bool = True
    batch_size_qa: int = 8
    batch_size_open: int = 8
    isolate_errors: bool = False

    def to_cmd(self, out_dir: Path) -> list[str]:
        """Build the python CLI command for scripts/run_benchmark.py."""
        cmd = [
            sys.executable,
            "-u",
            str(REMOTE_ROOT / "scripts/run_benchmark.py"),
            "--protocol",
            str(REMOTE_ROOT / "configs/r6_protocol.yaml"),
            "--model",
            self.model,
            "--arch",
            self.arch,
            "--precision",
            "bf16",
            "--datasets",
            self.datasets,
            "--split",
            self.split,
            "--k",
            str(self.k),
            "--steps",
            str(self.steps),
            "--alg",
            self.alg,
            "--prompt-mode",
            self.prompt_mode,
            "--batch-size-qa",
            str(self.batch_size_qa),
            "--batch-size-open",
            str(self.batch_size_open),
            "--out-dir",
            str(out_dir),
        ]
        if self.open_prompt_mode:
            cmd.extend(["--open-prompt-mode", self.open_prompt_mode])
        if self.temperature is not None:
            cmd.extend(["--temperature", str(self.temperature)])
        if self.alg_temp is not None:
            cmd.extend(["--alg-temp", str(self.alg_temp)])
        if self.alg_temp_schedule != "constant":
            cmd.extend(["--alg-temp-schedule", self.alg_temp_schedule])
        if self.steps_ratio is not None:
            cmd.extend(["--steps-ratio", str(self.steps_ratio)])
        if self.eos_suppress_frac > 0.0:
            cmd.extend(["--eos-suppress-frac", str(self.eos_suppress_frac)])
        if self.log_sel_entropy:
            cmd.append("--log-sel-entropy")
        if self.eoser_min_gamma < 1.0:
            cmd.extend(["--eoser-min-gamma", str(self.eoser_min_gamma), "--eoser-mode", self.eoser_mode])
        if self.taps_sigma > 0.0:
            cmd.extend([
                "--taps-sigma", str(self.taps_sigma),
                "--taps-psi", str(self.taps_psi),
                "--taps-start", str(self.taps_start),
                "--taps-until", str(self.taps_until),
            ])
        if self.use_ass_schedule:
            cmd.append("--use-ass-schedule")
        if self.forbid_stop_at_pos0:
            cmd.append("--forbid-stop-at-pos0")
        if self.seed is not None:
            cmd.extend(["--seed", str(self.seed)])
        if self.start_chunk > 0:
            cmd.extend(["--start-chunk", str(self.start_chunk)])
        if self.merge_prefix_relpath:
            cmd.extend(["--merge-prefix-dir", str(CACHE_MOUNT / self.merge_prefix_relpath)])
        if self.run_lem:
            cmd.append("--run-lem")
        if self.max_new_tokens is not None:
            cmd.extend(["--max-new-tokens", str(self.max_new_tokens)])
        if self.max_items is not None:
            cmd.extend(["--max-items", str(self.max_items)])
        if self.pa_config is not None:
            cmd.extend(["--pa-config", self.pa_config])
        if self.top_p is not None:
            cmd.extend(["--top-p", str(self.top_p)])
        if self.stop_exact:
            cmd.append("--stop-exact")
        if self.prior_contrast is not None:
            cmd.extend(["--prior-contrast", str(self.prior_contrast)])
        if self.contrast_freq:
            cmd.extend(["--contrast-freq", str(REMOTE_ROOT / self.contrast_freq)])
        if self.contrast_self:
            cmd.append("--contrast-self")
        if self.tail_admission:
            cmd.extend(["--tail-admission", self.tail_admission, "--tail-k", str(self.tail_k)])
            if not self.tail_stop_exempt:
                cmd.append("--tail-no-stop-exempt")
            if not self.tail_head:
                cmd.append("--tail-no-head")
        return cmd


SUITES: dict[str, list[BenchTask]] = {
    "smoke": [
        BenchTask(
            name="smoke_dream_inst",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="smoke10",
            open_prompt_mode="chat_template",
            max_items=2,
        ),
        BenchTask(
            name="smoke_llada_inst",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="smoke10",
            open_prompt_mode="chat_template",
            max_items=2,
        ),
    ],
    "acc1_dream_qwen": [
        BenchTask(
            name="dream_base_entropy",
            model="Dream-org/Dream-v0-Base-7B",
            arch="dream",
            split="pilot",
            alg="entropy",
        ),
        BenchTask(
            name="dream_inst_entropy",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            split="pilot",
            alg="entropy",
            open_prompt_mode="chat_template",
            run_lem=True,
        ),
        BenchTask(
            name="dream_inst_open_fewshot",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="infinity_chat100",
            split="pilot",
            alg="entropy",
            open_prompt_mode="unified_fewshot",
        ),
        BenchTask(
            name="fm4_dream_inst_origin",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            split="fm4_30",
            alg="origin",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="fm4_dream_inst_maskgit_plus",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            split="fm4_30",
            alg="maskgit_plus",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="fm4_dream_inst_topk_margin",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            split="fm4_30",
            alg="topk_margin",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="fm4_dream_inst_semi_ar_b32",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            split="fm4_30",
            alg="semi_ar_b32",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="probe1_dream_maskgit_eos35",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="maskgit_plus",
            eos_suppress_frac=0.35,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="qwen_base_ar",
            model="Qwen/Qwen2.5-7B",
            arch="ar",
            split="pilot",
        ),
        BenchTask(
            name="qwen_inst_ar",
            model="Qwen/Qwen2.5-7B-Instruct",
            arch="ar",
            split="pilot",
            temperature=0.6,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="qwen_inst_ar_t08",
            model="Qwen/Qwen2.5-7B-Instruct",
            arch="ar",
            split="pilot",
            temperature=0.8,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="qwen_inst_ar_t10",
            model="Qwen/Qwen2.5-7B-Instruct",
            arch="ar",
            split="pilot",
            temperature=1.0,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="qwen_inst_open_fewshot",
            model="Qwen/Qwen2.5-7B-Instruct",
            arch="ar",
            datasets="infinity_chat100",
            split="pilot",
            temperature=0.6,
            open_prompt_mode="unified_fewshot",
        ),
        # Run LAST so upstream Dream multinomial behavior under bf16 never blocks prior runs.
        BenchTask(
            name="probe3_dream_entropy_algtemp10",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="entropy",
            alg_temp=1.0,
            open_prompt_mode="chat_template",
            isolate_errors=True,
        ),
    ],
    "acc2_llada_llama": [
        BenchTask(
            name="llada_base_entropy",
            model="GSAI-ML/LLaDA-8B-Base",
            arch="llada",
            split="pilot",
            alg="entropy",
        ),
        BenchTask(
            name="llada_inst_entropy",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            split="pilot",
            alg="entropy",
            open_prompt_mode="chat_template",
            run_lem=True,
        ),
        BenchTask(
            name="llada_inst_semi_ar",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            split="pilot",
            alg="semi_ar_b32",
            open_prompt_mode="chat_template",
            run_lem=True,
        ),
        BenchTask(
            name="llada_inst_open_fewshot",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="infinity_chat100",
            split="pilot",
            alg="entropy",
            open_prompt_mode="unified_fewshot",
        ),
        BenchTask(
            name="fm4_llada_inst_origin",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            split="fm4_30",
            alg="origin",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="fm4_llada_inst_maskgit_plus",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            split="fm4_30",
            alg="maskgit_plus",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="fm4_llada_inst_topk_margin",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            split="fm4_30",
            alg="topk_margin",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="probe1_llada_entropy_eos35",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="entropy",
            eos_suppress_frac=0.35,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="probe3_llada_entropy_algtemp10",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="entropy",
            alg_temp=1.0,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="llama_base_ar",
            model="meta-llama/Meta-Llama-3.1-8B",
            arch="ar",
            split="pilot",
        ),
        BenchTask(
            name="llama_inst_ar",
            model="meta-llama/Meta-Llama-3.1-8B-Instruct",
            arch="ar",
            split="pilot",
            temperature=0.6,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="llama_inst_ar_t08",
            model="meta-llama/Meta-Llama-3.1-8B-Instruct",
            arch="ar",
            split="pilot",
            temperature=0.8,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="llama_inst_ar_t10",
            model="meta-llama/Meta-Llama-3.1-8B-Instruct",
            arch="ar",
            split="pilot",
            temperature=1.0,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="llama_inst_open_fewshot",
            model="meta-llama/Meta-Llama-3.1-8B-Instruct",
            arch="ar",
            datasets="infinity_chat100",
            split="pilot",
            temperature=0.6,
            open_prompt_mode="unified_fewshot",
        ),
    ],
    "acc3_fm3_popqa_full": [
        BenchTask(
            name="dream_inst_popqa_full_s64",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="popqa_stratified",
            split="full",
            steps=64,
            alg="entropy",
            run_lem=True,
        ),
        BenchTask(
            name="dream_inst_popqa_full_s32",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="popqa_stratified",
            split="full",
            steps=32,
            alg="entropy",
            run_lem=True,
        ),
        BenchTask(
            name="dream_inst_popqa_full_s16",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="popqa_stratified",
            split="full",
            steps=16,
            alg="entropy",
            run_lem=True,
        ),
        BenchTask(
            name="llada_inst_popqa_full_s64",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="popqa_stratified",
            split="full",
            steps=64,
            alg="entropy",
            run_lem=True,
        ),
        BenchTask(
            name="llada_inst_popqa_full_s32",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="popqa_stratified",
            split="full",
            steps=32,
            alg="entropy",
            run_lem=True,
        ),
        BenchTask(
            name="llada_inst_popqa_full_s16",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="popqa_stratified",
            split="full",
            steps=16,
            alg="entropy",
            run_lem=True,
        ),
        BenchTask(
            name="probe4_llada_semi_ar_popqa_s16",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="popqa_stratified",
            split="pilot",
            steps=16,
            alg="semi_ar_b32",
            run_lem=True,
        ),
    ],
    "a5_stage1b_disentangle": [
        BenchTask(
            name="a2_dream_inst_bf16_fp32_entropy",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            split="fm4_30",
            alg="entropy",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="a3_dream_inst_bf16_explicit_ltr_s64",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            split="fm4_30",
            alg="explicit_ltr",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="a3_dream_inst_bf16_explicit_ltr_popqa_s16",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="popqa_stratified",
            split="pilot",
            steps=16,
            alg="explicit_ltr",
            run_lem=True,
        ),
    ],
    "a5_stage2_factorial_dream": [
        BenchTask(
            name="fact_dream_entropy_eos35_algtemp00",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="entropy",
            eos_suppress_frac=0.35,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="fact_dream_entropy_eos35_algtemp10",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="entropy",
            alg_temp=1.0,
            eos_suppress_frac=0.35,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="fact_dream_maskgit_eos00_algtemp10",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="maskgit_plus",
            alg_temp=1.0,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="fact_dream_maskgit_eos35_algtemp10",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="maskgit_plus",
            alg_temp=1.0,
            eos_suppress_frac=0.35,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="canvas_dream_entropy_L32_T32",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="infinity_chat100",
            split="pilot",
            steps=32,
            max_new_tokens=32,
            max_items=15,
            alg="entropy",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="canvas_dream_entropy_L64_T64",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="infinity_chat100",
            split="pilot",
            steps=64,
            max_new_tokens=64,
            max_items=15,
            alg="entropy",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="canvas_dream_entropy_L128_T128",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="infinity_chat100",
            split="pilot",
            steps=128,
            max_new_tokens=128,
            max_items=15,
            alg="entropy",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="canvas_dream_entropy_L256_T256",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="infinity_chat100",
            split="pilot",
            steps=256,
            max_new_tokens=256,
            max_items=15,
            batch_size_open=4,
            alg="entropy",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="canvas_dream_entropy_L128_T64",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="infinity_chat100",
            split="pilot",
            steps=64,
            max_new_tokens=128,
            max_items=15,
            alg="entropy",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="canvas_dream_entropy_L256_T64",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="infinity_chat100",
            split="pilot",
            steps=64,
            max_new_tokens=256,
            max_items=15,
            batch_size_open=4,
            alg="entropy",
            open_prompt_mode="chat_template",
        ),
    ],
    "a5_stage2_factorial_llada": [
        BenchTask(
            name="fact_llada_entropy_eos35_algtemp10",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="entropy",
            alg_temp=1.0,
            eos_suppress_frac=0.35,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="fact_llada_maskgit_eos35_algtemp00",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="maskgit_plus",
            eos_suppress_frac=0.35,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="fact_llada_maskgit_eos00_algtemp10",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="maskgit_plus",
            alg_temp=1.0,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="fact_llada_maskgit_eos35_algtemp10",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="maskgit_plus",
            alg_temp=1.0,
            eos_suppress_frac=0.35,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="canvas_llada_entropy_L32_T32",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="infinity_chat100",
            split="pilot",
            steps=32,
            max_new_tokens=32,
            max_items=15,
            alg="entropy",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="canvas_llada_entropy_L64_T64",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="infinity_chat100",
            split="pilot",
            steps=64,
            max_new_tokens=64,
            max_items=15,
            alg="entropy",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="canvas_llada_entropy_L128_T128",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="infinity_chat100",
            split="pilot",
            steps=128,
            max_new_tokens=128,
            max_items=15,
            alg="entropy",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="canvas_llada_entropy_L256_T256",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="infinity_chat100",
            split="pilot",
            steps=256,
            max_new_tokens=256,
            max_items=15,
            batch_size_open=4,
            alg="entropy",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="canvas_llada_entropy_L128_T64",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="infinity_chat100",
            split="pilot",
            steps=64,
            max_new_tokens=128,
            max_items=15,
            alg="entropy",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="canvas_llada_entropy_L256_T64",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="infinity_chat100",
            split="pilot",
            steps=64,
            max_new_tokens=256,
            max_items=15,
            batch_size_open=4,
            alg="entropy",
            open_prompt_mode="chat_template",
        ),
    ],
    "ws2_dream": [
        BenchTask(
            name="ws2_dream_tpp_off",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="tpp",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2_dream_tpp_eos35",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="tpp",
            eos_suppress_frac=0.35,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2_dream_egi_off",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="egi",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2_dream_egi_eos35",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="egi",
            eos_suppress_frac=0.35,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2_dream_daedal",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="daedal",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2_dream_par05_explicit_ltr",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="explicit_ltr",
            steps_ratio=0.5,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2_dream_par05_entropy",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="entropy",
            steps_ratio=0.5,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2_dream_par05_tpp",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="tpp",
            steps_ratio=0.5,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2_dream_par05_egi",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="egi",
            steps_ratio=0.5,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2_dream_par05_entropy_on_on",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="entropy",
            eos_suppress_frac=0.35,
            alg_temp=1.0,
            steps_ratio=0.5,
            open_prompt_mode="chat_template",
        ),
    ],
    "ws2_llada": [
        BenchTask(
            name="ws2_llada_explicit_ltr",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="explicit_ltr",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2_llada_tpp_off",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="tpp",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2_llada_tpp_eos35",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="tpp",
            eos_suppress_frac=0.35,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2_llada_egi_off",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="egi",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2_llada_egi_eos35",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="egi",
            eos_suppress_frac=0.35,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2_llada_daedal",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="daedal",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2_llada_par05_explicit_ltr",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="explicit_ltr",
            steps_ratio=0.5,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2_llada_par05_entropy",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="entropy",
            steps_ratio=0.5,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2_llada_par05_tpp",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="tpp",
            steps_ratio=0.5,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2_llada_par05_egi",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="egi",
            steps_ratio=0.5,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2_llada_par05_entropy_on_on",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="entropy",
            eos_suppress_frac=0.35,
            alg_temp=1.0,
            steps_ratio=0.5,
            open_prompt_mode="chat_template",
        ),
    ],
    "ws2d_timing": [
        BenchTask(
            name="ws2d_dream_high_to_low",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="entropy",
            eos_suppress_frac=0.35,
            alg_temp=1.0,
            alg_temp_schedule="high_to_low",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2d_dream_low_to_high",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="entropy",
            eos_suppress_frac=0.35,
            alg_temp=1.0,
            alg_temp_schedule="low_to_high",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2d_dream_const05",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="entropy",
            eos_suppress_frac=0.35,
            alg_temp=0.5,
            alg_temp_schedule="constant",
            log_sel_entropy=True,
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2d_dream_first_step",
            model="Dream-org/Dream-v0-Instruct-7B",
            arch="dream",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="entropy",
            eos_suppress_frac=0.35,
            alg_temp=1.0,
            alg_temp_schedule="first_step",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2d_llada_high_to_low",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="entropy",
            eos_suppress_frac=0.35,
            alg_temp=1.0,
            alg_temp_schedule="high_to_low",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2d_llada_low_to_high",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="entropy",
            eos_suppress_frac=0.35,
            alg_temp=1.0,
            alg_temp_schedule="low_to_high",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2d_llada_const05",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="entropy",
            eos_suppress_frac=0.35,
            alg_temp=0.5,
            alg_temp_schedule="constant",
            open_prompt_mode="chat_template",
        ),
        BenchTask(
            name="ws2d_llada_first_step",
            model="GSAI-ML/LLaDA-8B-Instruct",
            arch="llada",
            datasets="coverageqa,infinity_chat100",
            split="fm4_30",
            alg="entropy",
            eos_suppress_frac=0.35,
            alg_temp=1.0,
            alg_temp_schedule="first_step",
            open_prompt_mode="chat_template",
        ),
    ],
    "ws5_s1_dream": [
        BenchTask(name="ws5_dream_c00_tfull", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="fm4_30", alg="maskgit_plus", log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_dream_c01_taps_tfull", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="fm4_30", alg="maskgit_plus", taps_sigma=0.20, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_dream_c10_eoser_tfull", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="fm4_30", alg="maskgit_plus", eoser_min_gamma=0.4, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_dream_c11_combo_tfull", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="fm4_30", alg="maskgit_plus", eoser_min_gamma=0.4, taps_sigma=0.20, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_dream_c00_thalf", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="fm4_30", alg="maskgit_plus", steps_ratio=0.5, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_dream_c01_taps_thalf", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="fm4_30", alg="maskgit_plus", steps_ratio=0.5, taps_sigma=0.20, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_dream_c10_eoser_thalf", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="fm4_30", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_dream_c11_combo_thalf", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="fm4_30", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, taps_sigma=0.20, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_dream_taps_origin_tfull", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="fm4_30", alg="origin", taps_sigma=0.20, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_dream_eoser_ass", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="fm4_30", alg="maskgit_plus", eoser_min_gamma=0.01, eoser_mode="ass", use_ass_schedule=True, log_sel_entropy=True, open_prompt_mode="chat_template"),
    ],
    "ws5_s1_llada": [
        BenchTask(name="ws5_llada_c00_tfull", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="fm4_30", alg="maskgit_plus", open_prompt_mode="chat_template"),
        BenchTask(name="ws5_llada_c01_taps_tfull", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="fm4_30", alg="maskgit_plus", taps_sigma=0.20, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_llada_c10_eoser_tfull", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="fm4_30", alg="maskgit_plus", eoser_min_gamma=0.4, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_llada_c11_combo_tfull", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="fm4_30", alg="maskgit_plus", eoser_min_gamma=0.4, taps_sigma=0.20, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_llada_c00_thalf", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="fm4_30", alg="maskgit_plus", steps_ratio=0.5, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_llada_c01_taps_thalf", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="fm4_30", alg="maskgit_plus", steps_ratio=0.5, taps_sigma=0.20, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_llada_c10_eoser_thalf", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="fm4_30", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_llada_c11_combo_thalf", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="fm4_30", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, taps_sigma=0.20, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_llada_eoser_ass", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="fm4_30", alg="maskgit_plus", eoser_min_gamma=0.01, eoser_mode="ass", use_ass_schedule=True, open_prompt_mode="chat_template"),
    ],
    "ws5_s2_dream": [
        BenchTask(name="ws5_val_dream_c00_thalf", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_val_dream_c11_thalf", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, taps_sigma=0.20, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_val_dream_c11_tfull", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="maskgit_plus", eoser_min_gamma=0.4, taps_sigma=0.20, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_val_dream_on_on_thalf", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="entropy", steps_ratio=0.5, eos_suppress_frac=0.35, alg_temp=1.0, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_val_dream_const05_tfull", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="entropy", eos_suppress_frac=0.35, alg_temp=0.5, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_val_dream_daedal", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="daedal", open_prompt_mode="chat_template"),
        BenchTask(name="ws5_val_dream_ltr_thalf", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="explicit_ltr", steps_ratio=0.5, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_val_qwen_ar_t10", model="Qwen/Qwen2.5-7B-Instruct", arch="ar", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="ar", temperature=1.0, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_short_dream_c00_thalf", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="short_suite", split="short_suite", alg="maskgit_plus", steps_ratio=0.5, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_short_dream_c11_thalf", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="short_suite", split="short_suite", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, taps_sigma=0.20, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_short_dream_on_on_thalf", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="short_suite", split="short_suite", alg="entropy", steps_ratio=0.5, eos_suppress_frac=0.35, alg_temp=1.0, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_short_dream_const05_tfull", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="short_suite", split="short_suite", alg="entropy", eos_suppress_frac=0.35, alg_temp=0.5, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_short_dream_daedal", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="short_suite", split="short_suite", alg="daedal", open_prompt_mode="chat_template"),
        BenchTask(name="ws5_short_qwen_ar_t10", model="Qwen/Qwen2.5-7B-Instruct", arch="ar", datasets="short_suite", split="short_suite", alg="ar", temperature=1.0, open_prompt_mode="chat_template"),
    ],
    "ws5_s2_llada": [
        BenchTask(name="ws5_val_llada_c00_thalf", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_val_llada_c11_thalf", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, taps_sigma=0.20, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_val_llada_c11_tfull", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="maskgit_plus", eoser_min_gamma=0.4, taps_sigma=0.20, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_val_llada_on_on_thalf", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="entropy", steps_ratio=0.5, eos_suppress_frac=0.35, alg_temp=1.0, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_val_llada_const05_tfull", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="entropy", eos_suppress_frac=0.35, alg_temp=0.5, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_val_llada_daedal", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="daedal", open_prompt_mode="chat_template"),
        BenchTask(name="ws5_val_llada_ltr_thalf", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="explicit_ltr", steps_ratio=0.5, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_val_llama_ar_t10", model="meta-llama/Llama-3.1-8B-Instruct", arch="ar", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="ar", temperature=1.0, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_short_llada_c00_thalf", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="short_suite", split="short_suite", alg="maskgit_plus", steps_ratio=0.5, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_short_llada_c11_thalf", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="short_suite", split="short_suite", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, taps_sigma=0.20, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_short_llada_on_on_thalf", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="short_suite", split="short_suite", alg="entropy", steps_ratio=0.5, eos_suppress_frac=0.35, alg_temp=1.0, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_short_llada_const05_tfull", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="short_suite", split="short_suite", alg="entropy", eos_suppress_frac=0.35, alg_temp=0.5, open_prompt_mode="chat_template"),
        BenchTask(name="ws5_short_llada_daedal", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="short_suite", split="short_suite", alg="daedal", open_prompt_mode="chat_template"),
        BenchTask(name="ws5_short_llama_ar_t10", model="meta-llama/Llama-3.1-8B-Instruct", arch="ar", datasets="short_suite", split="short_suite", alg="ar", temperature=1.0, open_prompt_mode="chat_template"),
    ],
    "b0_s2_llada": [
        BenchTask(name="b0_val_llada_c00_tfull", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="maskgit_plus", open_prompt_mode="chat_template"),
        BenchTask(name="b0_val_llada_c01_thalf", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, taps_sigma=0.20, open_prompt_mode="chat_template"),
        BenchTask(name="b0_val_llada_c01_tfull", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="maskgit_plus", taps_sigma=0.20, open_prompt_mode="chat_template"),
        BenchTask(name="b0_val_llada_c10_thalf", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, open_prompt_mode="chat_template"),
        BenchTask(name="b0_val_llada_c10_tfull", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="maskgit_plus", eoser_min_gamma=0.4, open_prompt_mode="chat_template"),
        BenchTask(name="b0_short_llada_c01_thalf", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="short_suite", split="short_suite", alg="maskgit_plus", steps_ratio=0.5, taps_sigma=0.20, open_prompt_mode="chat_template"),
        BenchTask(name="b0_short_llada_c10_thalf", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="short_suite", split="short_suite", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, open_prompt_mode="chat_template"),
        BenchTask(name="b0_val_llada_base_c00_thalf", model="GSAI-ML/LLaDA-8B-Base", arch="llada", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, prompt_mode="unified_fewshot"),
        BenchTask(name="b0_val_llama_base_ar_t10", model="meta-llama/Meta-Llama-3.1-8B", arch="ar", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="ar", temperature=1.0, prompt_mode="unified_fewshot"),
    ],
    "b0_s3_llada": [
        BenchTask(name="b0_e2_llada_c11_s005", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, taps_sigma=0.05),
        BenchTask(name="b0_e2_llada_c11_s010", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, taps_sigma=0.10),
        BenchTask(name="b0_e2_llada_c11_s030", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, taps_sigma=0.30),
        BenchTask(name="b0_e2_llada_c10_g02", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.2),
        BenchTask(name="b0_e2_llada_c10_g06", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.6),
        BenchTask(name="b0_e2_llada_c10_g08", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.8),
        BenchTask(name="b0_e58_llada_c00_k32", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa", split="val_unseen", k=32, alg="maskgit_plus", steps_ratio=0.5, start_chunk=1, merge_prefix_relpath="results/ws5_s2_llada/ws5_val_llada_c00_thalf"),
        BenchTask(name="b0_e58_llada_c11_k32", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa", split="val_unseen", k=32, alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, taps_sigma=0.20, start_chunk=1, merge_prefix_relpath="results/ws5_s2_llada/ws5_val_llada_c11_thalf"),
        BenchTask(name="b0_e58_llada_const05_k32", model="GSAI-ML/LLaDA-8B-Instruct", arch="llada", datasets="coverageqa", split="val_unseen", k=32, alg="entropy", eos_suppress_frac=0.35, alg_temp=0.5, start_chunk=1, merge_prefix_relpath="results/ws5_s2_llada/ws5_val_llada_const05_tfull"),
        BenchTask(name="b0_e58_llama_ar_k32", model="meta-llama/Llama-3.1-8B-Instruct", arch="ar", datasets="coverageqa", split="val_unseen", k=32, alg="ar", temperature=1.0, start_chunk=1, merge_prefix_relpath="results/ws5_s2_llada/ws5_val_llama_ar_t10"),
    ],
    "b0_s2_dream": [
        # E3 veto runs (CovQA val_unseen, T=L/2)
        BenchTask(name="b0_e3_dream_c01_veto", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, taps_sigma=0.20, log_sel_entropy=True, forbid_stop_at_pos0=True),
        BenchTask(name="b0_e3_dream_c11_veto", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, taps_sigma=0.20, log_sel_entropy=True, forbid_stop_at_pos0=True),
        # E1-Dream: Complete 2x2 on val_unseen + short_suite
        BenchTask(name="b0_val_dream_c00_tfull", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="maskgit_plus", log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="b0_val_dream_c01_thalf", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, taps_sigma=0.20, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="b0_val_dream_c01_tfull", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="maskgit_plus", taps_sigma=0.20, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="b0_val_dream_c10_thalf", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="b0_val_dream_c10_tfull", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="maskgit_plus", eoser_min_gamma=0.4, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="b0_short_dream_c01_thalf", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="short_suite", split="short_suite", alg="maskgit_plus", steps_ratio=0.5, taps_sigma=0.20, log_sel_entropy=True, open_prompt_mode="chat_template"),
        BenchTask(name="b0_short_dream_c10_thalf", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="short_suite", split="short_suite", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, log_sel_entropy=True, open_prompt_mode="chat_template"),
        # E4: Dream-7B-Base & Qwen2.5-7B-Base on val_unseen
        BenchTask(name="b0_val_dream_base_c00_thalf", model="Dream-org/Dream-v0-Base-7B", arch="dream", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, prompt_mode="unified_fewshot", log_sel_entropy=True),
        BenchTask(name="b0_val_qwen_base_ar_t10", model="Qwen/Qwen2.5-7B", arch="ar", datasets="coverageqa,infinity_chat100", split="val_unseen", alg="ar", temperature=1.0, prompt_mode="unified_fewshot"),
    ],
    "b0_s3_dream": [
        # E2-Dream: Hyperparameter sweep (CovQA val_unseen, T=L/2, K=8)
        BenchTask(name="b0_e2_dream_c01_s005", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, taps_sigma=0.05, log_sel_entropy=True),
        BenchTask(name="b0_e2_dream_c01_s010", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, taps_sigma=0.10, log_sel_entropy=True),
        BenchTask(name="b0_e2_dream_c01_s030", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, taps_sigma=0.30, log_sel_entropy=True),
        BenchTask(name="b0_e2_dream_c11_s005", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, taps_sigma=0.05, log_sel_entropy=True),
        BenchTask(name="b0_e2_dream_c11_s010", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, taps_sigma=0.10, log_sel_entropy=True),
        BenchTask(name="b0_e2_dream_c11_s030", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, taps_sigma=0.30, log_sel_entropy=True),
        BenchTask(name="b0_e2_dream_c10_g02", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.2, log_sel_entropy=True),
        BenchTask(name="b0_e2_dream_c10_g06", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.6, log_sel_entropy=True),
        BenchTask(name="b0_e2_dream_c10_g08", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa", split="val_unseen", alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.8, log_sel_entropy=True),
        # Unified E5 + E8: K=32 (--start-chunk 1, bsz=8) reusing WS-5 chunk 0
        BenchTask(name="b0_e58_dream_c00_k32", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa", split="val_unseen", k=32, alg="maskgit_plus", steps_ratio=0.5, log_sel_entropy=True, start_chunk=1, merge_prefix_relpath="results/ws5_s2_dream/ws5_val_dream_c00_thalf"),
        BenchTask(name="b0_e58_dream_c11_k32", model="Dream-org/Dream-v0-Instruct-7B", arch="dream", datasets="coverageqa", split="val_unseen", k=32, alg="maskgit_plus", steps_ratio=0.5, eoser_min_gamma=0.4, taps_sigma=0.20, log_sel_entropy=True, start_chunk=1, merge_prefix_relpath="results/ws5_s2_dream/ws5_val_dream_c11_thalf"),
        BenchTask(name="b0_e58_qwen_ar_k32", model="Qwen/Qwen2.5-7B-Instruct", arch="ar", datasets="coverageqa", split="val_unseen", k=32, alg="ar", temperature=1.0, start_chunk=1, merge_prefix_relpath="results/ws5_s2_dream/ws5_val_qwen_ar_t10"),
    ],
}


# Phase B R4: decoder ablations plus baselines, all on the same fm4_30 CovQA + InfChat questions
# (see docs/current/PHASE_B_METHOD.md). Do not compare these against runs on other question sets.
PHASE_B_VARIANTS: dict[str, dict[str, Any]] = {
    "full": {},
    "no_gate": {"eos_gate": "off"},
    "no_noise": {"tau_max": 0.0},
    "constant_noise": {"schedule": "constant"},
    "theta08": {"eos_defer_threshold": 0.8},
    "late_margin": {"late_alg": "topk_margin"},
}


def _phase_b_r4_tasks(family: str, dllm_model: str, ar_name: str, ar_model: str) -> list[BenchTask]:
    shared = {"datasets": "coverageqa,infinity_chat100", "split": "fm4_30", "open_prompt_mode": "chat_template"}
    tasks = [
        BenchTask(
            name=f"pa_{family}_{variant}",
            model=dllm_model,
            arch=family,
            alg="phase_aware",
            pa_config=json.dumps(overrides),
            **shared,
        )
        for variant, overrides in PHASE_B_VARIANTS.items()
    ]
    tasks.append(BenchTask(name=f"r4_{ar_name}_inst_t10", model=ar_model, arch="ar", temperature=1.0, **shared))
    if family == "llada":  # Dream's explicit-LTR run on these questions already exists (Phase A.5, A3)
        tasks.append(
            BenchTask(name="r4_llada_inst_explicit_ltr", model=dllm_model, arch=family, alg="explicit_ltr", **shared)
        )
    return tasks


SUITES["phase_b_r4_dream"] = _phase_b_r4_tasks(
    "dream", "Dream-org/Dream-v0-Instruct-7B", "qwen", "Qwen/Qwen2.5-7B-Instruct"
)
SUITES["phase_b_r4_llada"] = _phase_b_r4_tasks(
    "llada", "GSAI-ML/LLaDA-8B-Instruct", "llama", "meta-llama/Meta-Llama-3.1-8B-Instruct"
)


# phase_aware stage 1 (docs/current/PHASE_B_METHOD.md section 7): InfChat pilot only, because the frozen CovQA file is not
# available in this checkout. `identity` switches both mechanisms off and must reproduce plain `entropy`.
for _family, _model in (("dream", "Dream-org/Dream-v0-Instruct-7B"), ("llada", "GSAI-ML/LLaDA-8B-Instruct")):
    _stage1 = [
        BenchTask(name=f"pas1_{_family}_full", model=_model, arch=_family, alg="phase_aware", pa_config="{}"),
        BenchTask(
            name=f"pas1_{_family}_identity", model=_model, arch=_family, alg="phase_aware",
            pa_config=json.dumps({"eos_gate": "off", "tau_max": 0.0}),
        ),
        BenchTask(
            name=f"pas1_{_family}_on_on", model=_model, arch=_family, alg="entropy", eos_suppress_frac=0.35, alg_temp=1.0
        ),
        BenchTask(name=f"pas1_{_family}_semi_ar_b32", model=_model, arch=_family, alg="semi_ar_b32"),
    ]
    SUITES[f"pa_stage1_{_family}"] = [
        replace(t, datasets="infinity_chat100", split="pilot", open_prompt_mode="chat_template") for t in _stage1
    ]
    SUITES[f"pa_smoke_{_family}"] = [
        replace(t, name=f"{t.name}_smoke", max_items=1) for t in SUITES[f"pa_stage1_{_family}"][:2]
    ]


# Decisive stop-exact experiment (docs/current/PHASE_B_COUNCIL.md section 5): six arms on the same
# INFINITY-CHAT100 pilot questions with the same per-question seeds. Scored by analyze_stop_exact.py.
STOP_EXACT_ARMS: dict[str, dict[str, Any]] = {
    "entropy_default": {"alg": "entropy"},
    "entropy_t1": {"alg": "entropy", "temperature": 1.0, "top_p": 1.0},
    "entropy_stopexact": {"alg": "entropy", "stop_exact": True},
    "lcr_stopexact": {"alg": "maskgit_plus", "stop_exact": True},
    "ltr_default": {"alg": "explicit_ltr"},
    "ltr_stopexact": {"alg": "explicit_ltr", "stop_exact": True},
}

for _family, _model in (("dream", "Dream-org/Dream-v0-Instruct-7B"), ("llada", "GSAI-ML/LLaDA-8B-Instruct")):
    SUITES[f"stop_exact_{_family}"] = [
        BenchTask(
            name=f"se_{_family}_{arm}",
            model=_model,
            arch=_family,
            datasets="infinity_chat100",
            split="pilot",
            open_prompt_mode="chat_template",
            **settings,
        )
        for arm, settings in STOP_EXACT_ARMS.items()
    ]


# CPSC generation test (docs/current/PHASE_B_THEME_COUNCIL.md section 8). All arms sample at T=1 inside the
# content head with the raw stop probability; they differ in order, strength and which prior is subtracted.
_CPSC_BASE: dict[str, Any] = {"temperature": 1.0, "top_p": 1.0}
for _family, _model in (("dream", "Dream-org/Dream-v0-Instruct-7B"), ("llada", "GSAI-ML/LLaDA-8B-Instruct")):
    _arms: dict[str, dict[str, Any]] = {
        "entropy_l0": {"alg": "entropy", "prior_contrast": 0.0},
        "entropy_l03": {"alg": "entropy", "prior_contrast": 0.3},
        "entropy_l05": {"alg": "entropy", "prior_contrast": 0.5},
        "ltr_l0": {"alg": "explicit_ltr", "prior_contrast": 0.0},
        "entropy_freq05": {
            "alg": "entropy", "prior_contrast": 0.5, "contrast_freq": f"data/phase_b/token_freq_{_family}.npz",
        },
        "entropy_self05": {"alg": "entropy", "prior_contrast": 0.5, "contrast_self": True},
    }
    SUITES[f"cpsc_{_family}"] = [
        BenchTask(
            name=f"cpsc_{_family}_{arm}",
            model=_model,
            arch=_family,
            datasets="infinity_chat100",
            split="pilot",
            open_prompt_mode="chat_template",
            **_CPSC_BASE,
            **settings,
        )
        for arm, settings in _arms.items()
    ]
    # One question through the three code paths (blank canvas, static frequency, current prediction).
    SUITES[f"cpsc_smoke_{_family}"] = [
        replace(task, name=f"{task.name}_smoke", max_items=1)
        for task in SUITES[f"cpsc_{_family}"]
        if task.name.endswith(("entropy_l05", "entropy_freq05", "entropy_self05"))
    ]


# Tail-admission test (docs/current/PHASE_B_METHOD.md section 8). All arms: entropy order, T=1, head alpha=0.1,
# raw stop probability. Reused from earlier runs on the same prompts: entropy_l0 (head only), entropy_t1 (raw T=1).
for _family, _model in (("dream", "Dream-org/Dream-v0-Instruct-7B"), ("llada", "GSAI-ML/LLaDA-8B-Instruct")):
    SUITES[f"tail_{_family}"] = [
        BenchTask(
            name=f"tail_{_family}_{mode}", model=_model, arch=_family, alg="entropy", temperature=1.0, top_p=1.0,
            tail_admission=mode, datasets="infinity_chat100", split="pilot", open_prompt_mode="chat_template",
        )
        for mode in ("persist", "topk", "random")
    ]
    SUITES[f"tail_smoke_{_family}"] = [
        replace(task, name=f"{task.name}_smoke", max_items=1) for task in SUITES[f"tail_{_family}"]
    ]


# Parallel decoding test (docs/current/PHASE_B_THEME_COUNCIL.md section 12): the area-criterion winners and the
# partner's (ON, ON) reference at T=L/2 (64 steps, two tokens per step), on the same pilot questions.
_HALF_ARMS: dict[str, dict[str, Any]] = {
    "entropy_t1": {"alg": "entropy", "temperature": 1.0, "top_p": 1.0},
    "entropy_topk": {"alg": "entropy", "temperature": 1.0, "top_p": 1.0, "tail_admission": "topk"},
    "ltr_t1head": {"alg": "explicit_ltr", "temperature": 1.0, "top_p": 1.0, "prior_contrast": 0.0},
    "entropy_default": {"alg": "entropy"},
    "entropy_on_on": {"alg": "entropy", "alg_temp": 1.0, "eos_suppress_frac": 0.35},
}
for _family, _model in (("dream", "Dream-org/Dream-v0-Instruct-7B"), ("llada", "GSAI-ML/LLaDA-8B-Instruct")):
    SUITES[f"half_{_family}"] = [
        BenchTask(
            name=f"half_{_family}_{arm}", model=_model, arch=_family, steps=64, datasets="infinity_chat100",
            split="pilot", open_prompt_mode="chat_template", **settings,
        )
        for arm, settings in _HALF_ARMS.items()
    ]
    SUITES[f"half_smoke_{_family}"] = [
        replace(task, name=f"{task.name}_smoke", max_items=1)
        for task in SUITES[f"half_{_family}"] if task.name.endswith(("entropy_topk", "ltr_t1head", "entropy_on_on"))
    ]


# Confirmation experiment (docs/current/PHASE_B_CONFIRM.md): everything at T=L/2 (64 steps) on the 70 InfChat
# questions that are NOT in the pilot ("heldout"), plus the new arms on the 30 pilot questions. The partner's two
# mechanisms (stop gate = eos_gate "defer", early position noise = annealed tau) are layered on the top-k recipe.
_C: dict[str, Any] = {"temperature": 1.0, "top_p": 1.0}
_CONFIRM_ARMS: dict[str, dict[str, Any]] = {
    "default": {"alg": "entropy"},
    "raw_t1": {"alg": "entropy", **_C},
    "topk": {"alg": "entropy", **_C, "tail_admission": "topk"},
    "topk_gate": {"alg": "phase_aware", **_C, "tail_admission": "topk", "pa_config": '{"tau_max": 0.0}'},
    "topk_noise": {"alg": "phase_aware", **_C, "tail_admission": "topk", "pa_config": '{"eos_gate": "off"}'},
    "topk_gate_noise": {"alg": "phase_aware", **_C, "tail_admission": "topk"},
    "pa_default": {"alg": "phase_aware"},
    "on_on": {"alg": "entropy", "alg_temp": 1.0, "eos_suppress_frac": 0.35},
    "ltr_t1head": {"alg": "explicit_ltr", **_C, "prior_contrast": 0.0},
    "semi_ar": {"alg": "semi_ar_b32"},
}
_PILOT_NEW = ("topk_gate", "topk_noise", "topk_gate_noise", "pa_default", "semi_ar")
for _family, _model in (("dream", "Dream-org/Dream-v0-Instruct-7B"), ("llada", "GSAI-ML/LLaDA-8B-Instruct")):
    _common = dict(model=_model, arch=_family, datasets="infinity_chat100", open_prompt_mode="chat_template")
    SUITES[f"pbc_heldout_{_family}"] = [
        # reference for "naturally short" prompts: left to right, default sampler, full step budget (T=L)
        BenchTask(name=f"pbc_{_family}_ref_ltr_L", split="heldout", alg="explicit_ltr", **_common),
        *[BenchTask(name=f"pbc_{_family}_{arm}", split="heldout", steps=64, **_common, **cfg)
          for arm, cfg in _CONFIRM_ARMS.items()],
    ]
    SUITES[f"pbc_pilot_{_family}"] = [
        BenchTask(name=f"pbp_{_family}_{arm}", split="pilot", steps=64, **_common, **_CONFIRM_ARMS[arm])
        for arm in _PILOT_NEW
    ]
    # Ablation of the topk recipe (docs/current/PHASE_B_ABLATION.md): same held-out questions and budget.
    SUITES[f"abl_{_family}"] = [
        BenchTask(name=f"abl_{_family}_{arm}", split="heldout", steps=64, alg="entropy", **_C, tail_admission="topk",
                  **flags, **_common)
        for arm, flags in {
            "nostop": {"tail_stop_exempt": False},
            "nohead": {"tail_head": False},
            "plain": {"tail_stop_exempt": False, "tail_head": False},
        }.items()
    ]
    SUITES[f"pbc_smoke_{_family}"] = [
        replace(t, name=f"{t.name}_smoke", max_items=1, split="heldout")
        for t in SUITES[f"pbc_pilot_{_family}"] if t.name.endswith(("topk_gate_noise", "topk_noise", "semi_ar"))
    ]


def select_suite_tasks(suite: str, task_filter: str = "") -> list[BenchTask]:
    """Resolve tasks for a named suite with optional comma-separated name filter."""
    if suite not in SUITES:
        raise ValueError(f"Unknown suite '{suite}'. Valid suites: {sorted(SUITES)}")
    tasks = list(SUITES[suite])
    if task_filter.strip():
        wanted = {t.strip() for t in task_filter.split(",") if t.strip()}
        known = {t.name for t in tasks}
        unknown = wanted - known
        if unknown:
            raise ValueError(f"Unknown tasks for suite '{suite}': {sorted(unknown)}")
        tasks = [t for t in tasks if t.name in wanted]
    return tasks


@app.function(
    image=image,
    gpu=MODAL_GPU,
    cpu=4,
    memory=32768,
    timeout=8 * 60 * 60,
    retries=0,
    volumes={str(CACHE_MOUNT): VOLUME},
    secrets=SECRETS,
)
def run_suite_remote(
    suite: str,
    task_filter: str = "",
    out_subdir: str = "",
) -> dict[str, Any]:
    """Execute all tasks in a suite sequentially in subprocesses with per-run Volume commit."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable inside Modal container")

    suite_dir = (
        CACHE_MOUNT / "results" / out_subdir
        if out_subdir
        else RESULTS_REMOTE_ROOT / suite
    )
    suite_dir.mkdir(parents=True, exist_ok=True)
    tasks = select_suite_tasks(suite, task_filter=task_filter)

    gpu_name = torch.cuda.get_device_name(0)
    print(
        json.dumps(
            {
                "event": "suite_start",
                "suite": suite,
                "gpu": gpu_name,
                "n_tasks": len(tasks),
                "out_dir": str(suite_dir),
            }
        ),
        flush=True,
    )

    records: list[dict[str, Any]] = []
    os.chdir(REMOTE_ROOT)

    for idx, task in enumerate(tasks, 1):
        out_dir = suite_dir / task.name
        cmd = task.to_cmd(out_dir)
        t0 = time.perf_counter()
        print(
            json.dumps(
                {
                    "event": "task_start",
                    "index": f"{idx}/{len(tasks)}",
                    "task": task.name,
                    "model": task.model,
                    "split": task.split,
                    "alg": task.alg,
                }
            ),
            flush=True,
        )
        proc = subprocess.run(cmd, cwd=REMOTE_ROOT)
        wall_sec = round(time.perf_counter() - t0, 2)
        VOLUME.commit()

        meta_file = out_dir / "run_meta.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        rec = {
            "task": task.name,
            "returncode": proc.returncode,
            "wall_sec": wall_sec,
            "peak_vram_gb": meta.get("peak_vram_gb"),
            "processed_in_last_invocation": meta.get("processed_in_last_invocation"),
            "out_dir": str(out_dir),
        }
        records.append(rec)
        print(json.dumps({"event": "task_done", **rec}), flush=True)

        if proc.returncode != 0 and not task.isolate_errors:
            status_path = suite_dir / "modal_suite_status.json"
            status_path.write_text(json.dumps({"suite": suite, "gpu": gpu_name, "records": records}, indent=2))
            VOLUME.commit()
            raise RuntimeError(f"Task {task.name} failed with returncode={proc.returncode}")

    status_path = suite_dir / "modal_suite_status.json"
    summary = {"suite": suite, "gpu": gpu_name, "records": records}
    status_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    VOLUME.commit()
    return summary


@app.function(
    image=image,
    gpu=MODAL_GPU,
    cpu=4,
    memory=32768,
    timeout=4 * 60 * 60,
    retries=0,
    volumes={str(CACHE_MOUNT): VOLUME},
    secrets=SECRETS,
)
def run_eval_remote(
    results_relpath: str = "results/phase_a_bf16_all",
    out_json_name: str = "phase_a_bf16_eval.json",
    compute_ppl: bool = True,
) -> dict[str, Any]:
    """Run evaluate_run.py + analyze_phase_a.py over all synced BF16 runs on Volume."""
    os.chdir(REMOTE_ROOT)
    VOLUME.reload()
    base_dir = CACHE_MOUNT / results_relpath
    run_dirs = sorted(
        p
        for p in base_dir.iterdir()
        if p.is_dir() and (p / "predictions.jsonl").exists() and ("_short_" not in p.name)
    )
    if not run_dirs:
        raise RuntimeError(f"No completed run directories found under {base_dir}")

    out_json = base_dir / out_json_name
    plot_dir = base_dir / "plots"
    eval_cmd = [
        sys.executable,
        "-u",
        str(REMOTE_ROOT / "scripts/evaluate_run.py"),
        "--protocol",
        str(REMOTE_ROOT / "configs/r6_protocol.yaml"),
        "--run-dirs",
        *[str(p) for p in run_dirs],
        "--precision",
        "bf16",
        "--out-json",
        str(out_json),
        "--plot-dir",
        str(plot_dir),
    ]
    if compute_ppl:
        eval_cmd.extend(["--compute-ppl", "--ppl-model", "mistralai/Mistral-7B-v0.3"])

    print(json.dumps({"event": "eval_start", "n_runs": len(run_dirs), "base_dir": str(base_dir)}), flush=True)
    subprocess.run(eval_cmd, cwd=REMOTE_ROOT, check=True)

    if not results_relpath.startswith("results/ws5_"):
        analyze_cmd = [
            sys.executable,
            "-u",
            str(REMOTE_ROOT / "scripts/analyze_phase_a.py"),
            "--eval-json",
            str(out_json),
            "--out-dir",
            str(base_dir),
            "--run-dirs",
            *[str(p) for p in run_dirs],
        ]
        subprocess.run(analyze_cmd, cwd=REMOTE_ROOT, check=True)
    VOLUME.commit()
    return {"n_runs": len(run_dirs), "out_json": str(out_json), "base_dir": str(base_dir)}


@app.function(
    image=image,
    gpu=MODAL_GPU,
    cpu=4,
    memory=32768,
    timeout=4 * 60 * 60,
    retries=0,
    volumes={str(CACHE_MOUNT): VOLUME},
    secrets=SECRETS,
)
def run_ws3_bf16_remote(
    out_subdir: str = "ws5_ws3_bf16",
    dataset: str = "infinity_chat100",
    scan_incidence: bool = False,
) -> dict[str, Any]:
    """Replicate WS-3 3-branch EOS intervention in Native BF16 across both Dream and LLaDA."""
    os.chdir(REMOTE_ROOT)
    out_dir = CACHE_MOUNT / "results" / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    for arch in ("dream", "llada"):
        cmd = [
            sys.executable,
            "-u",
            str(REMOTE_ROOT / "scripts/run_ws3_eos_intervention.py"),
            "--arch",
            arch,
            "--dataset",
            dataset,
            "--precision",
            "bf16",
            "--split",
            "val_unseen",
            "--max-prompts",
            "15",
            "--out-dir",
            str(out_dir),
        ]
        if scan_incidence:
            cmd.append("--scan-incidence")
        subprocess.run(cmd, cwd=REMOTE_ROOT, check=True)
        VOLUME.commit()
    return {"out_dir": str(out_dir), "arches": ["dream", "llada"], "dataset": dataset, "scan_incidence": scan_incidence}


@app.function(
    image=image,
    gpu=MODAL_GPU,
    cpu=4,
    memory=32768,
    timeout=2 * 60 * 60,
    retries=0,
    volumes={str(CACHE_MOUNT): VOLUME},
    secrets=SECRETS,
)
def run_e3_onset_remote(out_subdir: str = "b0_e3_onset") -> dict[str, Any]:
    """Run E3 Dream exact TAPS-onset step-s* logit margin & pos-0 probability diagnostic."""
    os.chdir(REMOTE_ROOT)
    out_dir = CACHE_MOUNT / "results" / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "e3_dream_taps_onset.json"
    cmd = [
        sys.executable, "-u", str(REMOTE_ROOT / "scripts/diag_dream_taps_onset.py"),
        "--precision", "bf16",
        "--steps-list", "32,64",
        "--sigmas", "0.0,0.05,0.10,0.20,0.30",
        "--out-json", str(out_json),
    ]
    subprocess.run(cmd, cwd=REMOTE_ROOT, check=True)
    VOLUME.commit()
    return {"out_json": str(out_json)}


@app.function(
    image=image,
    gpu=MODAL_GPU,
    cpu=4,
    memory=32768,
    timeout=3 * 60 * 60,
    retries=0,
    volumes={str(CACHE_MOUNT): VOLUME},
    secrets=SECRETS,
)
def run_e6_t3_mistral_remote(
    roots_relpaths: str = "results/ws5_s2_dream,results/b0_s2_dream",
    out_subdir: str = "b0_e6_t3",
) -> dict[str, Any]:
    """Run E6 V2 Tier 3 third-family Mistral-7B-Instruct-v0.3 judge + >=90% adversarial gate."""
    os.chdir(REMOTE_ROOT)
    out_dir = CACHE_MOUNT / "results" / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "e6_v2_tier3_mistral.json"
    roots = ",".join(str(CACHE_MOUNT / p.strip()) for p in roots_relpaths.split(",") if p.strip())
    cmd = [
        sys.executable, "-u", str(REMOTE_ROOT / "scripts/audit_covqa_e6_v2.py"),
        "--roots", roots,
        "--tiers", "3",
        "--judge-precision", "bf16",
        "--out-json", str(out_json),
    ]
    subprocess.run(cmd, cwd=REMOTE_ROOT, check=True)
    VOLUME.commit()
    return {"out_json": str(out_json)}


@app.function(
    image=image,
    gpu=MODAL_GPU,
    cpu=4,
    memory=32768,
    timeout=4 * 60 * 60,
    retries=0,
    volumes={str(CACHE_MOUNT): VOLUME},
    secrets=SECRETS,
)
def run_ppl_remote(relpaths: str, out_json_name: str = "ppl_nll.json") -> dict[str, Any]:
    """Per-question mean NLL (Mistral-7B-v0.3) of every run's open-ended answers under comma-separated result dirs.

    Writes {run_name: {question_id: mean_nll}} next to the first directory; analysis happens locally so the arms
    can be compared on the same questions with paired statistics.
    """
    os.chdir(REMOTE_ROOT)
    sys.path.insert(0, str(REMOTE_ROOT))
    from src.data_utils import load_protocol
    from src.metrics.fluency import ExternalPPLScorer, summarize_ppl_from_nlls

    VOLUME.reload()
    proto = load_protocol(str(REMOTE_ROOT / "configs/r6_protocol.yaml"))
    scorer = ExternalPPLScorer("mistralai/Mistral-7B-v0.3", proto, precision="bf16")
    out_dir = CACHE_MOUNT / relpaths.split(",")[0].strip()
    result: dict[str, dict[str, float]] = {}
    for rel in [r.strip() for r in relpaths.split(",") if r.strip()]:
        for run in sorted((CACHE_MOUNT / rel).iterdir()):
            pred_path = run / "predictions.jsonl"
            if not (run.is_dir() and pred_path.exists()):
                continue
            per_q: dict[str, float] = {}
            with open(pred_path, encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    summary = summarize_ppl_from_nlls(scorer.score_nlls(row["predictions"]))
                    if summary["n_valid"] > 0:
                        per_q[row["id"]] = summary["mean_nll"]
            result[run.name] = per_q
            print(json.dumps({"event": "ppl_done", "run": run.name, "n_questions": len(per_q)}), flush=True)
    (out_dir / out_json_name).write_text(json.dumps(result))
    VOLUME.commit()
    return {"runs": len(result), "out": str(out_dir / out_json_name)}


@app.local_entrypoint()
def main(
    mode: str = "bench",
    suite: str = "smoke",
    tasks: str = "",
    out_subdir: str = "",
    eval_relpath: str = "results/phase_a_bf16_all",
    out_json_name: str = "phase_a_bf16_eval.json",
    compute_ppl: bool = True,
    dataset: str = "infinity_chat100",
    scan_incidence: bool = False,
    spawn: bool = False,
) -> None:
    if mode == "bench":
        if spawn:
            fc = run_suite_remote.spawn(suite=suite, task_filter=tasks, out_subdir=out_subdir)
            print(json.dumps({"spawned": True, "mode": mode, "suite": suite, "object_id": fc.object_id}, indent=2))
            return
        res = run_suite_remote.remote(suite=suite, task_filter=tasks, out_subdir=out_subdir)
    elif mode == "eval":
        if spawn:
            fc = run_eval_remote.spawn(
                results_relpath=eval_relpath,
                out_json_name=out_json_name,
                compute_ppl=compute_ppl,
            )
            print(json.dumps({"spawned": True, "mode": mode, "object_id": fc.object_id}, indent=2))
            return
        res = run_eval_remote.remote(
            results_relpath=eval_relpath,
            out_json_name=out_json_name,
            compute_ppl=compute_ppl,
        )
    elif mode == "ws3":
        if spawn:
            fc = run_ws3_bf16_remote.spawn(
                out_subdir=out_subdir or "ws5_ws3_bf16",
                dataset=dataset,
                scan_incidence=scan_incidence,
            )
            print(json.dumps({"spawned": True, "mode": mode, "out_subdir": out_subdir, "dataset": dataset, "object_id": fc.object_id}, indent=2))
            return
        res = run_ws3_bf16_remote.remote(
            out_subdir=out_subdir or "ws5_ws3_bf16",
            dataset=dataset,
            scan_incidence=scan_incidence,
        )
    elif mode == "e3":
        res = run_e3_onset_remote.remote(out_subdir=out_subdir or "b0_e3_onset")
    elif mode == "e6t3":
        res = run_e6_t3_mistral_remote.remote(
            roots_relpaths=eval_relpath or "results/ws5_s2_dream,results/b0_s2_dream",
            out_subdir=out_subdir or "b0_e6_t3",
        )
    elif mode == "ppl":
        if spawn:
            fc = run_ppl_remote.spawn(relpaths=eval_relpath, out_json_name=out_json_name)
            print(json.dumps({"spawned": True, "mode": mode, "object_id": fc.object_id}, indent=2))
            return
        res = run_ppl_remote.remote(relpaths=eval_relpath, out_json_name=out_json_name)
    else:
        raise ValueError(f"Unknown mode '{mode}'. Use 'bench', 'eval', 'ws3', 'e3', 'e6t3', or 'ppl'.")
    print(json.dumps(res, indent=2))
