#!/usr/bin/env python3
"""Colab A100 orchestrator for Stage II-B1 (CovQA val_unseen + Short32 matrix, 0 test leakage).

Grouped by model family (`dream_block` -> `llada_block`) so each HF checkpoint downloads ONCE.
Each family starts with a 2-item smoke verification checking Stage II telemetry and timing
before running the 11 CovQA + 9 Short32 matrix arms.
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

# Pure-PL + TLC baselines (CovQA runs omit cached B0 Det and B1d PL20 from Stage I)
COVQA_ARMS: list[tuple[str, list[str]]] = [
    ("b1a_pl05", ["--alg", "strict_tpp", "--alg-temp", "0.05"]),
    ("b1b_pl10", ["--alg", "strict_tpp", "--alg-temp", "0.10"]),
    ("b1c_pl15", ["--alg", "strict_tpp", "--alg-temp", "0.15"]),
    ("b2_tlc10", ["--alg", "tlc", "--tlc-tpos", "1.0", "--alg-temp", "0.0"]),
    ("a1_rac_u60", ["--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl15", "--rac-alpha", "6.0", "--rac-gamma", "0.0"]),
    ("a2_rac_r06", ["--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl15", "--rac-alpha", "0.0", "--rac-gamma", "6.0"]),
    ("m1_rac66", ["--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl15", "--rac-alpha", "6.0", "--rac-gamma", "6.0"]),
    ("m2_rac36", ["--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl15", "--rac-alpha", "3.0", "--rac-gamma", "6.0"]),
    ("m2b_rac36_pl10", ["--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl10", "--rac-alpha", "3.0", "--rac-gamma", "6.0"]),
    ("m3_rac318", ["--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl15", "--rac-alpha", "3.0", "--rac-gamma", "18.0"]),
    ("m2mask_rac36", ["--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl15", "--rac-alpha", "3.0", "--rac-gamma", "6.0", "--rac-risk-mode", "mask"]),
]

# Short32 includes clean pre-top-p B0 Det and B1d PL20 references alongside the 7 core matrix arms
SHORT32_ARMS: list[tuple[str, list[str]]] = [
    ("b0_det", ["--alg", "strict_tpp", "--alg-temp", "0.0"]),
    ("b1d_pl20", ["--alg", "strict_tpp", "--alg-temp", "0.20"]),
    ("b1b_pl10", ["--alg", "strict_tpp", "--alg-temp", "0.10"]),
    ("b1c_pl15", ["--alg", "strict_tpp", "--alg-temp", "0.15"]),
    ("m1_rac66", ["--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl15", "--rac-alpha", "6.0", "--rac-gamma", "6.0"]),
    ("m2_rac36", ["--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl15", "--rac-alpha", "3.0", "--rac-gamma", "6.0"]),
    ("m2b_rac36_pl10", ["--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl10", "--rac-alpha", "3.0", "--rac-gamma", "6.0"]),
    ("m3_rac318", ["--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl15", "--rac-alpha", "3.0", "--rac-gamma", "18.0"]),
    ("m2mask_rac36", ["--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl15", "--rac-alpha", "3.0", "--rac-gamma", "6.0", "--rac-risk-mode", "mask"]),
]


def _base_bench_cmd(
    root: Path,
    model_id: str,
    rev: str,
    arch: str,
    dataset: str,
    split: str,
    k: int,
    out_dir: Path,
    extra_flags: list[str],
    max_items: int | None = None,
) -> list[str]:
    cmd = [
        sys.executable,
        "-u",
        str(root / "scripts/run_benchmark.py"),
        "--protocol",
        str(root / "configs/r6_protocol.yaml"),
        "--model",
        model_id,
        "--revision",
        rev,
        "--arch",
        arch,
        "--precision",
        "bf16",
        "--datasets",
        dataset,
        "--split",
        split,
        "--k",
        str(k),
        "--steps",
        "32",
        "--max-new-tokens",
        "64",
        "--temperature",
        "0.6",
        "--rank-temperature",
        "0.6",
        "--rank-pre-top-p",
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
        "--log-candidate-acceptance",
        "--out-dir",
        str(out_dir),
    ]
    if max_items is not None:
        cmd.extend(["--max-items", str(max_items)])
    cmd.extend(extra_flags)
    return cmd


def build_family_tasks(root: Path, family: str) -> list[dict[str, Any]]:
    if family not in MODELS:
        raise ValueError(f"Unknown family '{family}'")
    model_id, rev, arch, tf_ver = MODELS[family]
    out_root = root / "results" / "stage2_phase2b1"
    tasks: list[dict[str, Any]] = []

    # 1. Smoke/profiling check (2 CovQA items, K=4) to verify Stage II telemetry & latency
    smoke_dir = out_root / f"_smoke_{family}_m2"
    tasks.append({
        "label": f"{family}_smoke_m2",
        "out_dir": smoke_dir,
        "cmd": _base_bench_cmd(
            root, model_id, rev, arch, "coverageqa", "val_unseen", 4, smoke_dir,
            ["--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl15", "--rac-alpha", "3.0", "--rac-gamma", "6.0"],
            max_items=2,
        ),
        "is_smoke": True,
        "clean_after": False,
        "tf_ver": tf_ver,
    })

    # 2. CovQA val_unseen (20q, K=8)
    for arm_name, flags in COVQA_ARMS:
        out_dir = out_root / f"p2b1_{family}_covqa_{arm_name}"
        tasks.append({
            "label": f"{family}_covqa_{arm_name}",
            "out_dir": out_dir,
            "cmd": _base_bench_cmd(root, model_id, rev, arch, "coverageqa", "val_unseen", 8, out_dir, flags),
            "is_smoke": False,
            "clean_after": False,
            "tf_ver": tf_ver,
        })

    # 3. Short32 short_suite (24q, K=8)
    for idx, (arm_name, flags) in enumerate(SHORT32_ARMS):
        out_dir = out_root / f"p2b1_{family}_short32_{arm_name}"
        tasks.append({
            "label": f"{family}_short32_{arm_name}",
            "out_dir": out_dir,
            "cmd": _base_bench_cmd(root, model_id, rev, arch, "short_suite", "short_suite", 8, out_dir, flags),
            "is_smoke": False,
            "clean_after": idx == len(SHORT32_ARMS) - 1,
            "tf_ver": tf_ver,
        })

    return tasks


def _verify_smoke_outputs(out_dir: Path, label: str) -> None:
    meta_path = out_dir / "run_meta.json"
    telem_path = out_dir / "stage2_telemetry.json"
    pred_path = out_dir / "predictions.jsonl"
    for p in (meta_path, telem_path, pred_path):
        if not p.exists():
            raise RuntimeError(f"Smoke verification failed for {label}: missing {p}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    summary = meta.get("stage2_telemetry_summary")
    if not isinstance(summary, dict) or not summary:
        raise RuntimeError(f"Smoke verification failed for {label}: empty stage2_telemetry_summary")
    print(
        f"[SMOKE OK] {label}: mean_nfe={meta.get('mean_nfe')} | "
        f"u={summary.get('expected_u')} | r={summary.get('expected_r')} | "
        f"kl={summary.get('policy_kl_vs_q0')}",
        flush=True,
    )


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
        for task in build_family_tasks(args.root, fam):
            label = str(task["label"])
            out_dir = Path(task["out_dir"])
            cmd = list(task["cmd"])
            is_smoke = bool(task["is_smoke"])
            clean_after = bool(task["clean_after"])
            tf_ver = str(task["tf_ver"])

            if args.dry_run:
                print(f"[{fam}/{label}] (transformers=={tf_ver}) {' '.join(cmd)}")
                continue

            done_marker = (out_dir / "predictions.jsonl").exists() and (out_dir / "run_meta.json").exists()
            if done_marker:
                print(f"[SKIP] {label} already exists at {out_dir}", flush=True)
                records.append({"label": label, "skipped": True, "elapsed_sec": 0.0})
                if is_smoke:
                    _verify_smoke_outputs(out_dir, label)
                if clean_after and not args.no_cache_clean:
                    clear_hf_model_cache()
                continue

            pin_transformers(tf_ver)
            run_cmd(label, cmd, args.root, records)
            if is_smoke:
                _verify_smoke_outputs(out_dir, label)
            if clean_after and not args.no_cache_clean:
                clear_hf_model_cache()

    if not args.dry_run:
        log_dir = args.root / "results" / "stage2_phase2b1"
        log_dir.mkdir(parents=True, exist_ok=True)
        out_log = log_dir / f"timing_{args.stage}.json"
        out_log.write_text(json.dumps({"stage": args.stage, "tasks": records}, indent=2) + "\n", encoding="utf-8")
        print(f"[DONE] Saved Stage II-B1 timing log to {out_log}", flush=True)


if __name__ == "__main__":
    main()
