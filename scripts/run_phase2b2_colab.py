#!/usr/bin/env python3
"""Colab A100 orchestrator for Stage II-B2 (InfChat L=128/T=64 + CovQA matched pair/EW controls).

11 surgical runs grouped into `dream_block` (4 runs) -> `llada_block` (7 runs) so each HF checkpoint
downloads once. Strictly stays under the 8.0 CU II-B2 ceiling (~6.1-6.8 CU estimated).
Zero test leakage (`val_unseen` only).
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

DREAM_SPECS: list[tuple[str, str, int, int, list[str]]] = [
    (
        "covqa_pair_pl15",
        "coverageqa",
        64,
        32,
        ["--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl15", "--rac-alpha", "0.0", "--rac-gamma", "0.0"],
    ),
    (
        "infchat_b0_det",
        "infinity_chat100",
        128,
        64,
        ["--alg", "strict_tpp", "--alg-temp", "0.0"],
    ),
    (
        "infchat_pair_pl15",
        "infinity_chat100",
        128,
        64,
        ["--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl15", "--rac-alpha", "0.0", "--rac-gamma", "0.0"],
    ),
    (
        "infchat_m3_rac318",
        "infinity_chat100",
        128,
        64,
        ["--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl15", "--rac-alpha", "3.0", "--rac-gamma", "18.0"],
    ),
]

LLADA_SPECS: list[tuple[str, str, int, int, list[str]]] = [
    (
        "covqa_pair_pl15",
        "coverageqa",
        64,
        32,
        ["--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl15", "--rac-alpha", "0.0", "--rac-gamma", "0.0"],
    ),
    (
        "covqa_pair_pl10",
        "coverageqa",
        64,
        32,
        ["--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl10", "--rac-alpha", "0.0", "--rac-gamma", "0.0"],
    ),
    (
        "covqa_ew05_pair_pl10",
        "coverageqa",
        64,
        32,
        [
            "--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl10",
            "--rac-alpha", "0.0", "--rac-gamma", "0.0", "--rac-early-window-frac", "0.5",
        ],
    ),
    (
        "covqa_m2b_ew05",
        "coverageqa",
        64,
        32,
        [
            "--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl10",
            "--rac-alpha", "3.0", "--rac-gamma", "6.0", "--rac-early-window-frac", "0.5",
        ],
    ),
    (
        "infchat_b0_det",
        "infinity_chat100",
        128,
        64,
        ["--alg", "strict_tpp", "--alg-temp", "0.0"],
    ),
    (
        "infchat_pair_pl15",
        "infinity_chat100",
        128,
        64,
        ["--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl15", "--rac-alpha", "0.0", "--rac-gamma", "0.0"],
    ),
    (
        "infchat_m3_rac318",
        "infinity_chat100",
        128,
        64,
        ["--alg", "strict_tpp", "--rac-enable", "--rac-prior", "pl15", "--rac-alpha", "3.0", "--rac-gamma", "18.0"],
    ),
]


def build_family_tasks(root: Path, family: str) -> list[dict[str, Any]]:
    if family not in MODELS:
        raise ValueError(f"Unknown family '{family}'")
    model_id, rev, arch, tf_ver = MODELS[family]
    out_root = root / "results" / "stage2_phase2b2"
    specs = DREAM_SPECS if family == "dream" else LLADA_SPECS
    tasks: list[dict[str, Any]] = []
    for idx, (arm_name, dataset, max_new, steps, flags) in enumerate(specs):
        out_dir = out_root / f"p2b2_{family}_{arm_name}"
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
            "val_unseen",
            "--k",
            "8",
            "--steps",
            str(steps),
            "--max-new-tokens",
            str(max_new),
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
            *flags,
        ]
        tasks.append({
            "label": f"{family}_{arm_name}",
            "out_dir": out_dir,
            "cmd": cmd,
            "clean_after": idx == len(specs) - 1,
            "tf_ver": tf_ver,
        })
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
        for task in build_family_tasks(args.root, fam):
            label = str(task["label"])
            out_dir = Path(task["out_dir"])
            cmd = list(task["cmd"])
            clean_after = bool(task["clean_after"])
            tf_ver = str(task["tf_ver"])

            if args.dry_run:
                print(f"[{fam}/{label}] (transformers=={tf_ver}) {' '.join(cmd)}")
                continue

            if (out_dir / "predictions.jsonl").exists() and (out_dir / "run_meta.json").exists():
                print(f"[SKIP] {label} already exists at {out_dir}", flush=True)
                records.append({"label": label, "skipped": True, "elapsed_sec": 0.0})
                if clean_after and not args.no_cache_clean:
                    clear_hf_model_cache()
                continue

            pin_transformers(tf_ver)
            run_cmd(label, cmd, args.root, records)
            if clean_after and not args.no_cache_clean:
                clear_hf_model_cache()

    if not args.dry_run:
        log_dir = args.root / "results" / "stage2_phase2b2"
        log_dir.mkdir(parents=True, exist_ok=True)
        out_log = log_dir / f"timing_{args.stage}.json"
        out_log.write_text(json.dumps({"stage": args.stage, "tasks": records}, indent=2) + "\n", encoding="utf-8")
        print(f"[DONE] Saved Stage II-B2 timing log to {out_log}", flush=True)


if __name__ == "__main__":
    main()
