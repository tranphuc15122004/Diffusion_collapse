#!/usr/bin/env python3
"""Full-coverage Phase C B200 (CUDA 13.0, 180GB) orchestrator.

Zero test leakage on local development: sealed `test_unseen` and `short_test` runs are written
strictly under `--out-root` (default `results/phase_c_test`) only when executed on the B200 server.
Uses the exact Stage II-E frozen `M3 RAC(3,18)` hyperparameters (0 per-model/per-task tuning).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODELS: dict[str, tuple[str, str, str, int | None, str]] = {
    "dream": ("Dream-org/Dream-v0-Instruct-7B", "05334cb9faaf763692dcf9d8737c642be2b2a6ae", "dream", None, "4.57.6"),
    "llada": ("GSAI-ML/LLaDA-8B-Instruct", "08b83a6feb34df1a6011b80c3c00c7563e963b07", "llada", None, "4.57.6"),
    "llada2": ("inclusionAI/LLaDA2.0-mini", "dad945cac317da394b390f82c7b40691d8a881ed", "llada2", 32, "4.57.6"),
    "sdar": ("JetLM/SDAR-8B-Chat-b32", "76fd4333a0c7e14a92e9873f05c295fd6954991a", "sdar", 32, "4.52.4"),
}

FROZEN_M3_FLAGS = [
    "--alg", "strict_tpp",
    "--rac-enable",
    "--rac-prior", "pl15",
    "--rac-alpha", "3.0",
    "--rac-gamma", "18.0",
    "--rac-eta-h", "0.0",
    "--rac-risk-mode", "all",
    "--rac-u-mode", "visible",
    "--rac-interaction-mode", "joint",
    "--rac-kl-cap", "0.0",
]

ARM_SPECS: dict[str, list[str]] = {
    "b0_det": ["--alg", "strict_tpp", "--alg-temp", "0.0"],
    "pair_pl15": [
        "--alg", "strict_tpp",
        "--rac-enable",
        "--rac-prior", "pl15",
        "--rac-alpha", "0.0",
        "--rac-gamma", "0.0",
        "--rac-eta-h", "0.0",
        "--rac-risk-mode", "all",
        "--rac-u-mode", "visible",
        "--rac-interaction-mode", "joint",
        "--rac-kl-cap", "0.0",
    ],
    "tlc10": ["--alg", "tlc", "--tlc-tpos", "1.0", "--alg-temp", "0.0"],
    "egi": ["--alg", "egi", "--alg-temp", "0.0"],
    "daedal": ["--alg", "daedal", "--alg-temp", "0.0"],
    "m3_rac318": list(FROZEN_M3_FLAGS),
    "m3_uadd": [
        "--alg", "strict_tpp",
        "--rac-enable",
        "--rac-prior", "pl15",
        "--rac-alpha", "3.0",
        "--rac-gamma", "18.0",
        "--rac-eta-h", "0.0",
        "--rac-risk-mode", "all",
        "--rac-u-mode", "visible",
        "--rac-interaction-mode", "u_additive",
        "--rac-kl-cap", "0.0",
    ],
}

DATASET_SPECS: dict[str, dict[str, tuple[str, int, int, int]]] = {
    # ds_key -> (split_name, max_new_tokens, steps, expected_items)
    "test": {
        "infinity_chat100": ("test_unseen", 128, 64, 50),
        "coverageqa": ("test_unseen", 64, 32, 95),
        "short_test": ("short_test", 64, 32, 30),
    },
    "val_gaps": {
        "infinity_chat100": ("val_unseen", 128, 64, 20),
        "coverageqa": ("val_unseen", 64, 32, 20),
        "short_suite": ("short_suite", 64, 32, 24),
    },
}

DEFAULT_ALL_MODELS = ("dream", "llada", "llada2", "sdar")
DEFAULT_FIXED_ARMS = ("b0_det", "pair_pl15", "tlc10", "egi", "m3_rac318")


def _resolve_python_exe(explicit: str | None, default_venv: Path) -> str:
    if explicit:
        return explicit
    if default_venv.exists():
        return str(default_venv)
    return sys.executable


def _dataset_tag(ds: str) -> str:
    if ds == "infinity_chat100":
        return "infchat"
    if ds == "coverageqa":
        return "covqa"
    if ds in ("short_test", "short_suite"):
        return "short32"
    return ds


def is_task_complete(out_dir: Path, expected_items: int) -> bool:
    meta_p = out_dir / "run_meta.json"
    pred_p = out_dir / "predictions.jsonl"
    if not (meta_p.exists() and pred_p.exists()):
        return False
    try:
        lines = [ln for ln in pred_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except OSError:
        return False
    return len(lines) >= expected_items


def count_completed_items(out_dir: Path) -> int:
    pred_p = out_dir / "predictions.jsonl"
    if not pred_p.exists():
        return 0
    try:
        return sum(1 for ln in pred_p.read_text(encoding="utf-8").splitlines() if ln.strip())
    except OSError:
        return 0


def build_phase_c_tasks(
    *,
    root: Path,
    out_root: Path,
    tier: str = "full",
    split_mode: str = "test",
    seeds: tuple[int, ...] | None = None,
    models: tuple[str, ...] = DEFAULT_ALL_MODELS,
    datasets: tuple[str, ...] | None = None,
    arms: tuple[str, ...] | None = None,
    include_daedal: bool = True,
    include_uadd: bool = True,
    main_python: str | None = None,
    sdar_python: str | None = None,
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    """Build exact Phase C (or val_gaps) task matrix with frozen RAC(3,18) parameters."""
    if seeds is None:
        eff_seeds = (42, 101, 202) if tier == "full" else (101, 202)
    else:
        eff_seeds = tuple(int(s) for s in seeds)

    ds_map = DATASET_SPECS[split_mode]
    eff_datasets = tuple(datasets) if datasets is not None else tuple(ds_map.keys())
    eff_models = tuple(models)
    for m in eff_models:
        if m not in MODELS:
            raise ValueError(f"Unknown model '{m}'. Valid: {tuple(MODELS.keys())}")
    for ds in eff_datasets:
        if ds not in ds_map:
            raise ValueError(f"Unknown dataset '{ds}' for split_mode='{split_mode}'. Valid: {tuple(ds_map.keys())}")

    py_main = _resolve_python_exe(main_python, root / ".venv_b200_main" / "bin" / "python")
    py_sdar = _resolve_python_exe(sdar_python, root / ".venv_b200_sdar" / "bin" / "python")

    prefix = "pc" if split_mode == "test" else "vg"
    tasks: list[dict[str, Any]] = []

    for seed in eff_seeds:
        for fam in eff_models:
            model_id, rev, arch, blk_len, tf_ver = MODELS[fam]
            py_exe = py_sdar if fam == "sdar" else py_main
            for ds in eff_datasets:
                split_name, max_new, base_steps, expected_items = ds_map[ds]

                # Determine arms for this (fam, ds)
                if arms is not None:
                    arm_list = list(arms)
                else:
                    arm_list = list(DEFAULT_FIXED_ARMS)
                    if include_daedal and fam in ("dream", "llada"):
                        arm_list.append("daedal")
                    if include_uadd and fam in ("dream", "llada") and ds == "infinity_chat100":
                        arm_list.append("m3_uadd")

                for arm in arm_list:
                    if arm not in ARM_SPECS:
                        raise ValueError(f"Unknown arm '{arm}'. Valid: {tuple(ARM_SPECS.keys())}")
                    if arm == "daedal" and fam not in ("dream", "llada"):
                        continue
                    steps_val = 0 if arm == "daedal" else base_steps
                    out_dir = out_root / f"{prefix}_{fam}_{_dataset_tag(ds)}_{arm}_s{seed}"
                    cmd = [
                        py_exe,
                        "-u",
                        str(root / "scripts" / "run_benchmark.py"),
                        "--protocol",
                        str(root / "configs" / "r6_protocol.yaml"),
                        "--model",
                        model_id,
                        "--revision",
                        rev,
                        "--arch",
                        arch,
                        "--precision",
                        "bf16",
                        "--datasets",
                        ds,
                        "--split",
                        split_name,
                        "--k",
                        "8",
                        "--steps",
                        str(steps_val),
                        "--max-new-tokens",
                        str(max_new),
                        "--temperature",
                        "0.6",
                        "--rank-temperature",
                        "0.6",
                        "--rank-pre-top-p",
                        "--seed",
                        str(seed),
                        "--prompt-mode",
                        "unified_fewshot",
                        "--open-prompt-mode",
                        "chat_template",
                        "--batch-size-qa",
                        str(batch_size),
                        "--batch-size-open",
                        str(batch_size),
                        "--out-dir",
                        str(out_dir),
                        *ARM_SPECS[arm],
                    ]
                    if arm != "daedal":
                        cmd.append("--log-candidate-acceptance")
                    if blk_len is not None:
                        cmd.extend(["--block-length", str(blk_len)])

                    tasks.append({
                        "label": f"{fam}/{_dataset_tag(ds)}/{arm}/s{seed}",
                        "family": fam,
                        "dataset": ds,
                        "split": split_name,
                        "arm": arm,
                        "seed": seed,
                        "tf_ver": tf_ver,
                        "expected_items": expected_items,
                        "out_dir": str(out_dir),
                        "cmd": cmd,
                    })

    return tasks


def clear_hf_cache() -> None:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    if hub_dir.exists():
        for p in hub_dir.glob("models--*"):
            shutil.rmtree(p, ignore_errors=True)


def run_preflight(root: Path, tasks: list[dict[str, Any]]) -> None:
    print(f"=== [PREFLIGHT] Checking configs, splits, and Python runtimes ({len(tasks)} tasks) ===", flush=True)
    manifest = json.loads((root / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    for ds in ("coverageqa", "infinity_chat100"):
        sp = manifest["splits"][ds]
        print(f"  split {ds}: val_unseen={len(sp['val_unseen'])}, test_unseen={len(sp['test_unseen'])}", flush=True)
    for fname in ("short_answer_suite.jsonl", "short_test_30.jsonl"):
        p = root / "data" / fname
        assert p.exists(), f"Missing {p}"
        n_lines = sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
        print(f"  file {fname}: {n_lines} prompts", flush=True)

    py_exes = sorted({t["cmd"][0] for t in tasks})
    for py in py_exes:
        code = (
            "import torch, transformers; "
            "print('py_ok', torch.__version__, 'cuda=', torch.cuda.is_available(), "
            "'tf=', transformers.__version__)"
        )
        out = subprocess.check_output([py, "-c", code], text=True).strip()
        print(f"  runtime {py}: {out}", flush=True)
    print("=== [PREFLIGHT OK] ===", flush=True)


def execute_tasks(
    tasks: list[dict[str, Any]],
    *,
    root: Path,
    out_root: Path,
    workers: int,
    stagger_sec: float,
    clean_hf_cache_flag: bool,
) -> list[dict[str, Any]]:
    out_root.mkdir(parents=True, exist_ok=True)
    timing_path = out_root / "timing_phase_c.json"
    lock = threading.Lock()
    records: list[dict[str, Any]] = []
    pending_tasks: list[dict[str, Any]] = []

    for t in tasks:
        out_dir = Path(t["out_dir"])
        if is_task_complete(out_dir, int(t["expected_items"])):
            print(f"[SKIP] {t['label']} already complete ({t['expected_items']} items)", flush=True)
            records.append({"label": t["label"], "status": "skipped", "elapsed_sec": 0.0, "out_dir": str(out_dir)})
        else:
            prev_n = count_completed_items(out_dir)
            if prev_n > 0:
                print(f"[RESUME] {t['label']} has {prev_n}/{t['expected_items']} items completed", flush=True)
            pending_tasks.append(t)

    print(f"[PLAN] Total={len(tasks)} | Skipped={len(records)} | Pending={len(pending_tasks)} | Workers={workers}", flush=True)
    if not pending_tasks:
        timing_path.write_text(json.dumps({"tasks": records}, indent=2) + "\n", encoding="utf-8")
        return records

    def _run_one(idx: int, task: dict[str, Any]) -> dict[str, Any]:
        if workers > 1 and idx > 0 and stagger_sec > 0.0:
            # Stagger initial worker bursts to avoid concurrent model load spikes
            if idx < workers:
                time.sleep(float(idx) * float(stagger_sec))

        label = task["label"]
        cmd = task["cmd"]
        t0 = time.perf_counter()
        print(f"[START {idx + 1}/{len(pending_tasks)}] {label}", flush=True)
        env = dict(os.environ)
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        proc = subprocess.run(cmd, cwd=str(root), env=env)
        dt = time.perf_counter() - t0
        ok = proc.returncode == 0
        rec = {
            "label": label,
            "status": "ok" if ok else f"failed_rc_{proc.returncode}",
            "returncode": int(proc.returncode),
            "elapsed_sec": round(dt, 2),
            "out_dir": task["out_dir"],
        }
        with lock:
            records.append(rec)
            timing_path.write_text(json.dumps({"tasks": records}, indent=2) + "\n", encoding="utf-8")
        print(f"[{'DONE' if ok else 'FAIL'} {label}] rc={proc.returncode} elapsed={dt:.1f}s", flush=True)
        if not ok:
            raise RuntimeError(f"Task {label} failed with returncode={proc.returncode}")
        return rec

    if clean_hf_cache_flag and workers == 1:
        # Group by family cleanly when cleaning cache sequentially
        last_fam = None
        for idx, task in enumerate(pending_tasks):
            if last_fam is not None and task["family"] != last_fam:
                clear_hf_cache()
            _run_one(idx, task)
            last_fam = task["family"]
        clear_hf_cache()
    else:
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            futs = [ex.submit(_run_one, idx, t) for idx, t in enumerate(pending_tasks)]
            for fut in as_completed(futs):
                fut.result()

    return records


def main() -> None:
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=("full", "core"), default="full", help="full=3 seeds (42,101,202); core=2 seeds (101,202)")
    parser.add_argument("--split-mode", choices=("test", "val_gaps"), default="test")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds overriding --tier (e.g. '42,101,202')")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated model filter (dream,llada,llada2,sdar)")
    parser.add_argument("--datasets", type=str, default=None, help="Comma-separated dataset filter")
    parser.add_argument("--arms", type=str, default=None, help="Comma-separated arm filter")
    parser.add_argument("--no-daedal", action="store_true", help="Exclude DAEDAL runs")
    parser.add_argument("--no-uadd", action="store_true", help="Exclude U_add ablation runs")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent B200 worker processes (1-3 recommended on 180GB)")
    parser.add_argument("--stagger-sec", type=float, default=15.0, help="Startup stagger between concurrent workers")
    parser.add_argument("--batch-size", type=int, default=8, help="Keep 8 for exact RNG chunk_idx=0 parity with Stage II")
    parser.add_argument("--main-python", type=str, default=None, help="Path to transformers==4.57.6 Python")
    parser.add_argument("--sdar-python", type=str, default=None, help="Path to transformers==4.52.4 Python")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--clean-hf-cache", action="store_true", help="Clear HF cache between sequential model families")
    parser.add_argument("--preflight", action="store_true", help="Verify runtimes, CUDA, and splits without generating")
    parser.add_argument("--dry-run", action="store_true", help="Print planned tasks and exit")
    args = parser.parse_args()

    out_root = args.out_root or (args.root / "results" / ("phase_c_test" if args.split_mode == "test" else "phase_c_val_gaps"))
    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip()) if args.seeds else None
    models = tuple(x.strip() for x in args.models.split(",") if x.strip()) if args.models else DEFAULT_ALL_MODELS
    datasets = tuple(x.strip() for x in args.datasets.split(",") if x.strip()) if args.datasets else None
    arms = tuple(x.strip() for x in args.arms.split(",") if x.strip()) if args.arms else None

    tasks = build_phase_c_tasks(
        root=args.root,
        out_root=out_root,
        tier=args.tier,
        split_mode=args.split_mode,
        seeds=seeds,
        models=models,
        datasets=datasets,
        arms=arms,
        include_daedal=not args.no_daedal,
        include_uadd=not args.no_uadd,
        main_python=args.main_python,
        sdar_python=args.sdar_python,
        batch_size=args.batch_size,
    )

    if args.dry_run:
        print(f"[DRY-RUN] Total planned tasks: {len(tasks)} -> out_root={out_root}")
        for i, t in enumerate(tasks, 1):
            done = is_task_complete(Path(t["out_dir"]), int(t["expected_items"]))
            print(f"  [{i:03d}/{len(tasks):03d}] {'DONE' if done else 'TODO'} | {t['label']} (tf=={t['tf_ver']}) -> {t['out_dir']}")
        return

    if args.preflight:
        run_preflight(args.root, tasks)
        return

    execute_tasks(
        tasks,
        root=args.root,
        out_root=out_root,
        workers=args.workers,
        stagger_sec=args.stagger_sec,
        clean_hf_cache_flag=args.clean_hf_cache,
    )


if __name__ == "__main__":
    main()
