#!/usr/bin/env python3
"""Colab A100 orchestrator for Stage I.2 Pre-Method Gap-Closure (`val_unseen + short_suite`, 0 test leakage).

Grouped by model family (`dream_block` -> `llada_block`) so each HF model downloads only ONCE:
  1. InfChat No-Pos0 Validation Bridge (Dream & LLaDA x Strict TPP {Det, PL20}, forbid_stop_at_pos0=False)
  2. Clean Strict TPP Temperature Factorial (LLaDA 8 cells uniform K=8, Dream 4-cell T_rank sanity check)
  3. Standardized Short-Answer (L=64, steps=32 for C00, C10, DAEDAL)
  4. Per-Task DAEDAL NFE & Stage 1/2 Decomposition (CovQA vs InfChat separate runs)
  5. Matched-State Mechanism Replay (Dream & LLaDA on val_unseen K=4, M=8 resamples)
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
    "dream": ("Dream-org/Dream-v0-Instruct-7B", "05334cb9faaf763692dcf9d8737c642be2b2a6ae", "dream", "4.57.6"),
    "llada": ("GSAI-ML/LLaDA-8B-Instruct", "08b83a6feb34df1a6011b80c3c00c7563e963b07", "llada", "4.57.6"),
}


def s1_bench_cmd(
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
    rank_temperature: float | None = None,
    rank_pre_top_p: bool = False,
    steps: int = 32,
    max_new_tokens: int = 64,
    alg_temp: float = 0.0,
    eoser_min_gamma: float = 1.0,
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
        "chat_template",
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
    if log_acceptance:
        cmd.append("--log-candidate-acceptance")
    return cmd


def build_family_tasks(root: Path, family: str) -> list[tuple[str, list[str], bool, str]]:
    if family not in MODELS:
        raise ValueError(f"Unknown family '{family}'")
    model_id, rev, arch, tf_ver = MODELS[family]
    s1_root = root / "results" / "stage1_premethod"
    tasks: list[tuple[str, list[str], bool, str]] = []

    # 1. InfChat No-Pos0 Validation Bridge (forbid_stop_at_pos0=False)
    for at_val in (0.0, 0.20):
        tag = f"s1_{family}_strict_tpp_inf_nopos0_at{int(round(at_val * 100)):02d}"
        tasks.append((
            tag,
            s1_bench_cmd(
                root,
                s1_root / "inf_bridge" / tag,
                model=model_id,
                revision=rev,
                arch=arch,
                datasets="infinity_chat100",
                split="val_unseen",
                alg="strict_tpp",
                k=8,
                temperature=0.6,
                steps=64,
                max_new_tokens=128,
                alg_temp=at_val,
                log_acceptance=True,
            ),
            False,
            tf_ver,
        ))

    # 2. Clean Strict TPP Temperature Factorial (gamma=1.0, preserve_stop=False, pre-top-p, K=8)
    if family == "llada":
        cells = [
            (tr, ts, at)
            for tr in (0.6, 1.0)
            for ts in (0.6, 1.0)
            for at in (0.0, 0.20)
        ]
    else:
        # Dream 4-cell sanity slice fixing T_sample=0.6 across T_rank x Order
        cells = [
            (tr, 0.6, at)
            for tr in (0.6, 1.0)
            for at in (0.0, 0.20)
        ]
    for tr, ts, at in cells:
        tag = (
            f"s1_{family}_stpp_tr{int(round(tr * 10)):02d}_"
            f"ts{int(round(ts * 10)):02d}_at{int(round(at * 100)):02d}_k8"
        )
        tasks.append((
            tag,
            s1_bench_cmd(
                root,
                s1_root / "clean_temp_factorial" / tag,
                model=model_id,
                revision=rev,
                arch=arch,
                datasets="coverageqa",
                split="val_unseen",
                alg="strict_tpp",
                k=8,
                temperature=ts,
                rank_temperature=tr,
                rank_pre_top_p=True,
                steps=32,
                max_new_tokens=64,
                alg_temp=at,
                eoser_min_gamma=1.0,
                log_acceptance=True,
            ),
            False,
            tf_ver,
        ))

    # 3. Standardized Short-Answer (L=64, steps=32 for C00, C10, DAEDAL)
    for s_tag, alg, gamma in (
        (f"s1_{family}_short32_c00", "maskgit_plus", 1.0),
        (f"s1_{family}_short32_c10", "maskgit_plus", 0.4),
        (f"s1_{family}_short32_daedal", "daedal", 1.0),
    ):
        tasks.append((
            s_tag,
            s1_bench_cmd(
                root,
                s1_root / "short32" / s_tag,
                model=model_id,
                revision=rev,
                arch=arch,
                datasets="short_suite",
                split="short_suite",
                alg=alg,
                k=8,
                temperature=0.6,
                steps=32,
                max_new_tokens=64,
                alg_temp=0.0,
                eoser_min_gamma=gamma,
                log_acceptance=False,
            ),
            False,
            tf_ver,
        ))

    # 4. Separate Per-Task DAEDAL Runs (CovQA L=64 vs InfChat L=128)
    for d_tag, ds, max_tok in (
        (f"s1_{family}_daedal_cov", "coverageqa", 64),
        (f"s1_{family}_daedal_inf", "infinity_chat100", 128),
    ):
        tasks.append((
            d_tag,
            s1_bench_cmd(
                root,
                s1_root / "daedal_per_task" / d_tag,
                model=model_id,
                revision=rev,
                arch=arch,
                datasets=ds,
                split="val_unseen",
                alg="daedal",
                k=8,
                temperature=0.6,
                steps=0,
                max_new_tokens=max_tok,
                alg_temp=0.0,
                log_acceptance=False,
            ),
            False,
            tf_ver,
        ))

    # 5. Matched-State Mechanism Replay (CovQA + InfChat val_unseen, K=4, M=8 resamples)
    replay_json = s1_root / "matched_state_replay" / f"matched_state_replay_{family}.json"
    tasks.append((
        f"s1_{family}_matched_state_replay",
        [
            sys.executable,
            "-u",
            str(root / "scripts/run_matched_state_replay.py"),
            "--protocol",
            str(root / "configs/r6_protocol.yaml"),
            "--model",
            model_id,
            "--revision",
            rev,
            "--arch",
            arch,
            "--datasets",
            "coverageqa,infinity_chat100",
            "--split",
            "val_unseen",
            "--k",
            "4",
            "--n-resamples",
            "8",
            "--temperature",
            "0.6",
            "--alg-temp",
            "0.20",
            "--out-json",
            str(replay_json),
        ],
        True,  # clear HF cache after finishing family block
        tf_ver,
    ))
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("dream_block", "llada_block", "all"), required=True)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-cache-clean", action="store_true")
    args = parser.parse_args()

    families = ("dream", "llada") if args.stage == "all" else (args.stage.replace("_block", ""),)
    records: list[dict[str, Any]] = []
    for fam in families:
        for label, cmd, clean_after, tf_ver in build_family_tasks(args.root, fam):
            if args.dry_run:
                print(f"[{fam}/{label}] (transformers=={tf_ver}) {' '.join(cmd)}")
                continue
            if label.endswith("_matched_state_replay"):
                out_j = Path(cmd[cmd.index("--out-json") + 1])
                if out_j.exists():
                    print(f"[SKIP] {label} already exists at {out_j}", flush=True)
                    records.append({"label": label, "skipped": True, "elapsed_sec": 0.0})
                    if clean_after and not args.no_cache_clean:
                        clear_hf_model_cache()
                    continue
            pin_transformers(tf_ver)
            run_cmd(label, cmd, args.root, records)
            if clean_after and not args.no_cache_clean:
                clear_hf_model_cache()

    if not args.dry_run:
        log_dir = args.root / "results" / "stage1_premethod"
        log_dir.mkdir(parents=True, exist_ok=True)
        out_log = log_dir / f"timing_{args.stage}.json"
        out_log.write_text(json.dumps({"stage": args.stage, "tasks": records}, indent=2) + "\n", encoding="utf-8")
        print(f"[DONE] Saved Stage I.2 timing log to {out_log}", flush=True)


if __name__ == "__main__":
    main()
