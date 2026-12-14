#!/usr/bin/env python3
"""Colab A100 orchestrator for Stage II Phase II-A (Replay A1/A2 + Causal Forks A3, 0 test leakage).

Grouped by model family (`dream_block` -> `llada_block`) so each HF model downloads ONCE.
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


def build_family_tasks(root: Path, family: str) -> list[tuple[str, list[str], bool, str]]:
    if family not in MODELS:
        raise ValueError(f"Unknown family '{family}'")
    model_id, rev, arch, tf_ver = MODELS[family]
    out_root = root / "results" / "stage2_phase2a"
    tasks: list[tuple[str, list[str], bool, str]] = []

    for ref_pol in ("strict_det", "strict_pl20"):
        out_j = out_root / f"replay_{family}_{ref_pol}.json"
        tasks.append((
            f"p2a_{family}_replay_{ref_pol}",
            [
                sys.executable,
                "-u",
                str(root / "scripts/run_phase2a_replay.py"),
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
                "--ref-policy",
                ref_pol,
                "--k",
                "4",
                "--n-resamples",
                "8",
                "--temperature",
                "0.6",
                "--beta",
                "6.0",
                "--lam",
                "1.0",
                "--out-json",
                str(out_j),
            ],
            False,
            tf_ver,
        ))

    forks_j = out_root / f"causal_forks_{family}.json"
    tasks.append((
        f"p2a_{family}_causal_forks",
        [
            sys.executable,
            "-u",
            str(root / "scripts/run_phase2a_causal_forks.py"),
            "--protocol",
            str(root / "configs/r6_protocol.yaml"),
            "--model",
            model_id,
            "--revision",
            rev,
            "--arch",
            arch,
            "--datasets",
            "infinity_chat100,coverageqa",
            "--split",
            "val_unseen",
            "--k-capture",
            "2",
            "--m-seeds",
            "4",
            "--temperature",
            "0.6",
            "--beta",
            "6.0",
            "--lam",
            "1.0",
            "--out-json",
            str(forks_j),
        ],
        True,  # clean HF cache before next model family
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
        log_dir = args.root / "results" / "stage2_phase2a"
        log_dir.mkdir(parents=True, exist_ok=True)
        out_log = log_dir / f"timing_{args.stage}.json"
        out_log.write_text(json.dumps({"stage": args.stage, "tasks": records}, indent=2) + "\n", encoding="utf-8")
        print(f"[DONE] Saved Phase II-A timing log to {out_log}", flush=True)


if __name__ == "__main__":
    main()
