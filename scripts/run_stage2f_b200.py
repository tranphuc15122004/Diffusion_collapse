#!/usr/bin/env python3
"""B200 orchestrator for Stage II-F Role-Constrained Decoding (F0 -> F1 -> F2 -> F3).

Hard Governance:
- Strictly forbids sealed `test_unseen`, `short_test`, and `full` splits (raises PermissionError).
- Stage II-E freeze (`M3 RAC(3,18)`) stays intact until Stage II-F justifies an amendment.
- Supports `--stage` in {f0, f1, f2, f3_primary, f3_low_nfe, f3_block}, `--dry-run`, `--preflight`,
  and multi-worker resume execution via `scripts/run_benchmark.py`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FORBIDDEN_SPLITS = frozenset({"test_unseen", "short_test", "full"})
ALLOWED_SPLITS = frozenset({"pilot", "val_unseen", "short_suite", "fm4_30", "smoke10"})

# Model registry: fam -> (hf_id, hf_rev, b200_local_subdir, arch, block_len, tf_ver)
MODELS: dict[str, tuple[str, str, str, str, int | None, str]] = {
    "dream": ("Dream-org/Dream-v0-Instruct-7B", "05334cb9faaf763692dcf9d8737c642be2b2a6ae", "Dream-v0-Instruct-7B", "dream", None, "4.57.6"),
    "llada": ("GSAI-ML/LLaDA-8B-Instruct", "08b83a6feb34df1a6011b80c3c00c7563e963b07", "LLaDA-8B-Instruct", "llada", None, "4.57.6"),
    "llada2": ("inclusionAI/LLaDA2.0-mini", "dad945cac317da394b390f82c7b40691d8a881ed", "LLaDA2.0-mini", "llada2", 32, "4.57.6"),
    "sdar": ("JetLM/SDAR-8B-Chat-b32", "76fd4333a0c7e14a92e9873f05c295fd6954991a", "SDAR-8B-Chat-b32", "sdar", 32, "4.52.4"),
}

B200_DEFAULT_MODELS_DIR = Path("/workspace/storage-shared/nlp/users/phuctd8/models")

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
    "--exclude-mask-logit",
]

# Static arms for Stage II-F1/F3 (plus dynamic q_ctrl and optional rcd_win / a3_nbr02)
ARM_SPECS: dict[str, list[str]] = {
    "b0_det": ["--alg", "strict_tpp", "--alg-temp", "0.0", "--exclude-mask-logit"],
    "b1_pl15": [
        "--alg", "strict_tpp",
        "--rac-enable", "--rac-prior", "pl15",
        "--rac-alpha", "0.0", "--rac-gamma", "0.0",
        "--rac-eta-h", "0.0", "--rac-risk-mode", "all",
        "--rac-u-mode", "visible", "--rac-interaction-mode", "joint",
        "--rac-kl-cap", "0.0", "--exclude-mask-logit",
    ],
    "b2_m3_rac318": list(FROZEN_M3_FLAGS),
    "a0_pl15_risk18": [
        "--alg", "strict_tpp",
        "--rac-enable", "--rac-prior", "pl15",
        "--rac-alpha", "0.0", "--rac-gamma", "18.0",
        "--rac-eta-h", "0.0", "--rac-risk-mode", "all",
        "--rac-u-mode", "visible", "--rac-interaction-mode", "joint",
        "--rac-kl-cap", "0.0", "--exclude-mask-logit",
    ],
    "a1_cp15": [
        "--alg", "strict_tpp",
        "--rcd-enable", "--rcd-tau", "0.15", "--rcd-lam", "0.0",
        "--rcd-eta", "0.0", "--rcd-floor-mode", "none", "--exclude-mask-logit",
    ],
    "a2_cp15_risk18": [
        "--alg", "strict_tpp",
        "--rcd-enable", "--rcd-tau", "0.15", "--rcd-lam", "18.0",
        "--rcd-eta", "0.0", "--rcd-floor-mode", "none", "--exclude-mask-logit",
    ],
    "rcd02": [
        "--alg", "strict_tpp",
        "--rcd-enable", "--rcd-tau", "0.15", "--rcd-lam", "18.0",
        "--rcd-eta", "0.02", "--rcd-floor-mode", "squared", "--exclude-mask-logit",
    ],
    "rcd05": [
        "--alg", "strict_tpp",
        "--rcd-enable", "--rcd-tau", "0.15", "--rcd-lam", "18.0",
        "--rcd-eta", "0.05", "--rcd-floor-mode", "squared", "--exclude-mask-logit",
    ],
    "a3_nbr02": [
        "--alg", "strict_tpp",
        "--rcd-enable", "--rcd-tau", "0.15", "--rcd-lam", "18.0",
        "--rcd-eta", "0.02", "--rcd-floor-mode", "squared",
        "--rcd-neighbor-bit", "--exclude-mask-logit",
    ],
    "tlc10": ["--alg", "tlc", "--tlc-tpos", "1.0", "--alg-temp", "0.0", "--exclude-mask-logit"],
    "egi": ["--alg", "egi", "--alg-temp", "0.0", "--exclude-mask-logit"],
}

F1_CORE_ARMS = (
    "b0_det",
    "b1_pl15",
    "b2_m3_rac318",
    "a0_pl15_risk18",
    "a1_cp15",
    "a2_cp15_risk18",
    "rcd02",
    "rcd05",
)

F3_PRIMARY_ARMS = ("b0_det", "b1_pl15", "b2_m3_rac318", "tlc10", "egi", "rcd_win")
F3_LOW_NFE_ARMS = ("b0_det", "b1_pl15", "b2_m3_rac318", "rcd_win")
F3_BLOCK_ARMS = ("b1_pl15", "b2_m3_rac318", "rcd_win")

DATASET_BASE_CONFIG: dict[str, tuple[int, int, dict[str, int]]] = {
    # ds -> (max_new_tokens, base_steps, expected_items_by_split)
    "coverageqa": (64, 32, {"pilot": 30, "val_unseen": 20}),
    "infinity_chat100": (128, 64, {"pilot": 30, "val_unseen": 20}),
    "short_suite": (64, 32, {"short_suite": 24}),
}


def validate_stage2f_split(split_name: str) -> None:
    if split_name in FORBIDDEN_SPLITS:
        raise PermissionError(f"Forbidden sealed split '{split_name}' blocked in Stage II-F.")
    if split_name not in ALLOWED_SPLITS:
        raise ValueError(f"Unsupported Stage II-F split '{split_name}'. Allowed: {sorted(ALLOWED_SPLITS)}")


def _dataset_tag(ds: str) -> str:
    if ds == "coverageqa":
        return "covqa"
    if ds == "infinity_chat100":
        return "infchat"
    if ds == "short_suite":
        return "short24"
    return ds


def _resolve_python_exe(explicit: str | None, default_venv: Path) -> str:
    if explicit:
        return explicit
    if default_venv.exists():
        return str(default_venv)
    return sys.executable


def _resolve_protocol_path(root: Path, explicit_proto: Path | None) -> Path:
    if explicit_proto is not None:
        return explicit_proto
    b200_proto = root / "configs" / "r6_protocol_b200.yaml"
    if b200_proto.exists():
        return b200_proto
    return root / "configs" / "r6_protocol.yaml"


def _resolve_model_arg(
    fam: str,
    proto_path: Path,
    models_dir: Path = B200_DEFAULT_MODELS_DIR,
) -> tuple[str, str | None]:
    hf_id, hf_rev, local_sub, _arch, _blk, _tf = MODELS[fam]
    local_dir = models_dir / local_sub
    if local_dir.exists():
        # For dream/llada, resolve_model_spec heuristic matches path safely; for llada2/sdar require protocol match or check yaml
        if fam in ("dream", "llada"):
            return str(local_dir), None
        if proto_path.exists():
            try:
                import yaml
                proto = yaml.safe_load(proto_path.read_text(encoding="utf-8")) or {}
                for entry in (proto.get("models") or {}).values():
                    if isinstance(entry, dict) and entry.get("id") == str(local_dir):
                        return str(local_dir), None
            except Exception:
                pass
    return hf_id, hf_rev


def is_task_complete(out_dir: Path, expected_items: int) -> bool:
    pred_p = out_dir / "predictions.jsonl"
    meta_p = out_dir / "run_meta.json"
    if not (pred_p.exists() and meta_p.exists()):
        return False
    seen = {
        json.loads(line).get("id")
        for line in pred_p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    return len(seen) >= expected_items


def count_completed_items(out_dir: Path) -> int:
    pred_p = out_dir / "predictions.jsonl"
    if not pred_p.exists():
        return 0
    return len({
        json.loads(line).get("id")
        for line in pred_p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    })


def _load_qctrl_params(
    out_root: Path,
    fam: str,
    ds: str,
    cand_key: str,
    explicit_tau: float | None,
    explicit_lam: float | None,
    require_calibrated: bool,
) -> tuple[float, float]:
    if explicit_tau is not None and explicit_lam is not None:
        return float(explicit_tau), float(explicit_lam)
    calib_p = out_root / "f0_replay" / "q_ctrl_calibration.json"
    if calib_p.exists():
        obj = json.loads(calib_p.read_text(encoding="utf-8"))
        by_fam_ds = (obj.get("by_family_dataset") or {}).get(f"{fam}/{ds}", {}).get(cand_key)
        if by_fam_ds is not None:
            return float(by_fam_ds["tau_prime"]), float(by_fam_ds["lam_prime"])
        by_fam = (obj.get("by_family") or {}).get(fam, {}).get(cand_key)
        if by_fam is not None:
            return float(by_fam["tau_prime"]), float(by_fam["lam_prime"])
    if require_calibrated:
        raise FileNotFoundError(
            f"Q_ctrl calibration not found in {calib_p} for {fam}/{ds}/{cand_key}. "
            "Run `--stage f0` first or pass `--qctrl-tau` and `--qctrl-lam`."
        )
    return 0.20, 15.0


def build_stage2f_tasks(
    *,
    root: Path,
    out_root: Path,
    stage: str,
    models: tuple[str, ...] | None = None,
    datasets: tuple[str, ...] | None = None,
    arms: tuple[str, ...] | None = None,
    seeds: tuple[int, ...] | None = None,
    rcd_win_eta: float = 0.02,
    rcd_win_lam: float = 18.0,
    rcd_win_tau: float = 0.15,
    rcd_win_floor_mode: str = "squared",
    rcd_win_neighbor_bit: bool = False,
    include_qctrl: bool = True,
    include_a3: bool = False,
    include_short: bool = True,
    qctrl_tau: float | None = None,
    qctrl_lam: float | None = None,
    require_qctrl_calib: bool = False,
    batch_size_qa: int = 16,
    batch_size_open: int = 8,
    main_python: str | None = None,
    sdar_python: str | None = None,
    protocol_path: Path | None = None,
    models_dir: Path = B200_DEFAULT_MODELS_DIR,
) -> list[dict[str, Any]]:
    if stage not in ("f1", "f3_primary", "f3_low_nfe", "f3_block"):
        raise ValueError(f"build_stage2f_tasks supports rollout stages only, got '{stage}'")

    proto_p = _resolve_protocol_path(root, protocol_path)
    py_main = _resolve_python_exe(main_python, Path("/workspace/storage-shared/nlp/users/phuctd8/temp/diffu_venv/bin/python"))
    py_sdar = _resolve_python_exe(sdar_python, Path("/workspace/storage-shared/nlp/users/phuctd8/temp/diffu_sdar_venv/bin/python"))

    if stage == "f1":
        eff_models = models or ("dream", "llada")
        eff_seeds = seeds or (101,)
        split_default = "pilot"
        eff_datasets = datasets or (("coverageqa", "infinity_chat100", "short_suite") if include_short else ("coverageqa", "infinity_chat100"))
        default_arms = list(F1_CORE_ARMS)
        if include_qctrl:
            default_arms.append("q_ctrl")
        if include_a3:
            default_arms.append("a3_nbr02")
    elif stage == "f3_primary":
        eff_models = models or ("dream", "llada")
        eff_seeds = seeds or (202, 303)
        split_default = "val_unseen"
        eff_datasets = datasets or (("coverageqa", "infinity_chat100", "short_suite") if include_short else ("coverageqa", "infinity_chat100"))
        default_arms = list(F3_PRIMARY_ARMS)
    elif stage == "f3_low_nfe":
        eff_models = models or ("dream", "llada")
        eff_seeds = seeds or (101,)
        split_default = "val_unseen"
        eff_datasets = datasets or ("coverageqa", "infinity_chat100")
        default_arms = list(F3_LOW_NFE_ARMS)
    else:  # f3_block
        eff_models = models or ("llada2", "sdar")
        eff_seeds = seeds or (101,)
        split_default = "val_unseen"
        eff_datasets = datasets or ("coverageqa", "infinity_chat100")
        default_arms = list(F3_BLOCK_ARMS)

    eff_arms = tuple(arms) if arms is not None else tuple(default_arms)

    # Low-NFE schedules: k ~= 4 and k ~= 8 across 64-tok (covqa) and 128-tok (infchat)
    low_nfe_step_map: dict[str, tuple[tuple[str, int], ...]] = {
        "coverageqa": (("k4", 16), ("k8", 8)),
        "infinity_chat100": (("k4", 32), ("k8", 16)),
    }

    cand_key = "rcd_sq_05" if abs(float(rcd_win_eta) - 0.05) < 1e-6 else "rcd_sq_02"
    rcd_win_flags = [
        "--alg", "strict_tpp",
        "--rcd-enable",
        "--rcd-tau", str(rcd_win_tau),
        "--rcd-lam", str(rcd_win_lam),
        "--rcd-eta", str(rcd_win_eta),
        "--rcd-floor-mode", str(rcd_win_floor_mode),
        "--exclude-mask-logit",
    ]
    if rcd_win_neighbor_bit:
        rcd_win_flags.append("--rcd-neighbor-bit")

    tasks: list[dict[str, Any]] = []
    for seed in eff_seeds:
        for fam in eff_models:
            if fam not in MODELS:
                raise ValueError(f"Unknown model family '{fam}'")
            _hf_id, _rev, _local, arch, blk_len, tf_ver = MODELS[fam]
            model_arg, rev_arg = _resolve_model_arg(fam, proto_p, models_dir=models_dir)
            py_exe = py_sdar if fam == "sdar" else py_main

            for ds in eff_datasets:
                if ds not in DATASET_BASE_CONFIG:
                    raise ValueError(f"Unsupported dataset '{ds}' in Stage II-F")
                max_new, base_steps, split_counts = DATASET_BASE_CONFIG[ds]
                split_name = "short_suite" if ds == "short_suite" else split_default
                validate_stage2f_split(split_name)
                expected_items = split_counts[split_name]

                step_variants: list[tuple[str, int]] = (
                    list(low_nfe_step_map[ds]) if stage == "f3_low_nfe" else [("std", base_steps)]
                )

                for step_tag, steps_val in step_variants:
                    for arm in eff_arms:
                        if ds == "short_suite" and arm in ("b1_pl15", "a0_pl15_risk18", "a1_cp15", "a2_cp15_risk18"):
                            # In F1, Short24 focuses on Det, M3, winning/candidate RCDs, Q_ctrl; F3 focuses on Det, M3, rcd_win, TLC, EGI
                            if stage == "f1":
                                continue
                        if arm == "rcd_win":
                            arm_flags = list(rcd_win_flags)
                        elif arm == "q_ctrl":
                            t_p, l_p = _load_qctrl_params(
                                out_root, fam, ds if ds != "short_suite" else "infinity_chat100",
                                cand_key, qctrl_tau, qctrl_lam, require_calibrated=require_qctrl_calib,
                            )
                            arm_flags = [
                                "--alg", "strict_tpp",
                                "--rcd-enable",
                                "--rcd-tau", f"{t_p:.6f}",
                                "--rcd-lam", f"{l_p:.6f}",
                                "--rcd-eta", "0.0",
                                "--rcd-floor-mode", "none",
                                "--exclude-mask-logit",
                            ]
                        elif arm in ARM_SPECS:
                            arm_flags = list(ARM_SPECS[arm])
                        else:
                            raise ValueError(f"Unknown Stage II-F arm '{arm}'")

                        sub_stage = stage
                        run_name = (
                            f"{fam}_{_dataset_tag(ds)}_{arm}_{step_tag}_s{seed}"
                            if stage == "f3_low_nfe"
                            else f"{fam}_{_dataset_tag(ds)}_{arm}_s{seed}"
                        )
                        out_dir = out_root / sub_stage / run_name
                        cmd = [
                            py_exe, "-u", str(root / "scripts" / "run_benchmark.py"),
                            "--protocol", str(proto_p),
                            "--model", model_arg,
                        ]
                        if rev_arg:
                            cmd.extend(["--revision", rev_arg])
                        cmd.extend([
                            "--arch", arch,
                            "--precision", "bf16",
                            "--datasets", "coverageqa" if ds == "short_suite" else ds,
                            "--split", split_name,
                            "--k", "8",
                            "--steps", str(steps_val),
                            "--max-new-tokens", str(max_new),
                            "--temperature", "0.6",
                            "--rank-temperature", "0.6",
                            "--rank-pre-top-p",
                            "--seed", str(seed),
                            "--prompt-mode", "unified_fewshot",
                            "--open-prompt-mode", "chat_template",
                            "--batch-size-qa", str(batch_size_qa),
                            "--batch-size-open", str(batch_size_open),
                            "--log-candidate-acceptance",
                            "--out-dir", str(out_dir),
                            *arm_flags,
                        ])
                        if blk_len is not None:
                            cmd.extend(["--block-length", str(blk_len)])

                        tasks.append({
                            "label": f"{sub_stage}/{fam}/{_dataset_tag(ds)}/{arm}/{step_tag}/s{seed}",
                            "stage": sub_stage,
                            "family": fam,
                            "dataset": ds,
                            "split": split_name,
                            "arm": arm,
                            "step_tag": step_tag,
                            "steps": steps_val,
                            "seed": seed,
                            "tf_ver": tf_ver,
                            "expected_items": expected_items,
                            "out_dir": str(out_dir),
                            "cmd": cmd,
                        })
    return tasks


def execute_tasks(
    tasks: list[dict[str, Any]],
    *,
    root: Path,
    out_root: Path,
    stage: str,
    workers: int,
    stagger_sec: float,
) -> list[dict[str, Any]]:
    stage_dir = out_root / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    timing_path = stage_dir / f"timing_{stage}.json"
    lock = threading.Lock()
    records: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []

    for t in tasks:
        od = Path(t["out_dir"])
        if is_task_complete(od, int(t["expected_items"])):
            print(f"[SKIP] {t['label']} already complete ({t['expected_items']} items)", flush=True)
            records.append({"label": t["label"], "status": "skipped", "elapsed_sec": 0.0, "out_dir": str(od)})
        else:
            prev = count_completed_items(od)
            if prev > 0:
                print(f"[RESUME] {t['label']} has {prev}/{t['expected_items']} items", flush=True)
            pending.append(t)

    print(f"[PLAN {stage}] Total={len(tasks)} | Skipped={len(records)} | Pending={len(pending)} | Workers={workers}", flush=True)
    if not pending:
        timing_path.write_text(json.dumps({"tasks": records}, indent=2) + "\n", encoding="utf-8")
        return records

    def _run_one(idx: int, task: dict[str, Any]) -> dict[str, Any]:
        if workers > 1 and 0 < idx < workers and stagger_sec > 0.0:
            time.sleep(float(idx) * float(stagger_sec))
        t0 = time.perf_counter()
        print(f"[START {idx + 1}/{len(pending)}] {task['label']}", flush=True)
        env = dict(os.environ)
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        proc = subprocess.run(task["cmd"], cwd=str(root), env=env)
        dt = time.perf_counter() - t0
        ok = proc.returncode == 0
        rec = {
            "label": task["label"],
            "status": "ok" if ok else f"failed_rc_{proc.returncode}",
            "returncode": int(proc.returncode),
            "elapsed_sec": round(dt, 2),
            "out_dir": task["out_dir"],
        }
        with lock:
            records.append(rec)
            timing_path.write_text(json.dumps({"tasks": records}, indent=2) + "\n", encoding="utf-8")
        print(f"[{'DONE' if ok else 'FAIL'} {task['label']}] rc={proc.returncode} elapsed={dt:.1f}s", flush=True)
        if not ok:
            raise RuntimeError(f"Task {task['label']} failed rc={proc.returncode}")
        return rec

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [ex.submit(_run_one, i, t) for i, t in enumerate(pending)]
        for fut in as_completed(futs):
            fut.result()
    return records


def _run_f0_replay(
    *,
    root: Path,
    out_root: Path,
    models: tuple[str, ...],
    datasets: tuple[str, ...],
    split_name: str,
    seed: int,
    k_draws: int,
    max_items: int | None,
    protocol_path: Path | None,
    models_dir: Path,
) -> None:
    validate_stage2f_split(split_name)
    from scripts.run_benchmark import compute_item_seed, select_items
    from src.data_utils import format_prompt, load_protocol, resolve_model_spec
    from src.llada_sampler import compute_rank_distribution_probs, get_num_transfer_tokens
    from src.model_loader import load_model_and_tokenizer, unload_model
    from src.phase2f_replay import Phase2FReplayAccumulator
    from src.rcd_sampler import build_role_lookup_table, calibrate_unconstrained_control, select_rcd_positions_batch
    from src.rac_sampler import compute_pl_pair_log_probs

    proto_p = _resolve_protocol_path(root, protocol_path)
    proto = load_protocol(str(proto_p))
    f0_dir = out_root / "f0_replay"
    f0_dir.mkdir(parents=True, exist_ok=True)

    # Microbenchmark batched GPU RCD vs vectorized O(M^2) pair construction
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bench_results: list[dict[str, Any]] = []
    for m_len, k_tok in ((64, 2), (128, 2), (128, 8)):
        bsz = 8
        g = torch.Generator(device="cpu").manual_seed(42)
        m_p = torch.rand((bsz, m_len), generator=g).clamp(0.05, 0.95).to(dev)
        v_len = 256
        sp = torch.softmax(torch.randn((bsz, m_len, v_len), generator=g), dim=-1).to(dev)
        gt = torch.full((bsz, m_len), 10, dtype=torch.long, device=dev)
        gm = torch.ones((bsz, m_len), dtype=torch.bool, device=dev)
        from src.rcd_sampler import build_binary_role_table
        rt = build_binary_role_table(v_len, stop_token_ids=(1, 2), mask_token_id=10, device=dev)
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            select_rcd_positions_batch(max_prob=m_p, sample_probs=sp, gen_tokens=gt, gen_mask=gm, role_table=rt, k_per_row=k_tok, eta=0.02, lam=18.0, tau=0.15)
        if dev == "cuda":
            torch.cuda.synchronize()
        rcd_ms = (time.perf_counter() - t0) * 100.0
        t1 = time.perf_counter()
        for _ in range(10):
            for r in range(bsz):
                compute_pl_pair_log_probs(m_p[r], gm[r], temp=0.15)
        if dev == "cuda":
            torch.cuda.synchronize()
        pair_ms = (time.perf_counter() - t1) * 100.0
        bench_results.append({"M": m_len, "k": k_tok, "bsz": bsz, "device": dev, "rcd_ms_per_step": round(rcd_ms, 3), "pair_o_m2_ms_per_step": round(pair_ms, 3)})
    (f0_dir / "wallclock_benchmark.json").write_text(json.dumps(bench_results, indent=2) + "\n", encoding="utf-8")

    calib_by_fam_ds: dict[str, Any] = {}
    calib_by_fam: dict[str, Any] = {}
    for fam in models:
        _hf_id, rev, _local, arch, _blk, _tf = MODELS[fam]
        model_arg, rev_arg = _resolve_model_arg(fam, proto_p, models_dir=models_dir)
        mspec = resolve_model_spec(model_arg, proto)
        mask_id = int(mspec["mask_token_id"])
        stop_ids = tuple(int(x) for x in mspec["stop_token_ids"])
        shift_logits = bool(mspec.get("shift_logits", arch == "dream"))

        model, tok = load_model_and_tokenizer(model_arg, precision="bf16", arch=arch, attn_impl="sdpa", revision=rev_arg)
        vocab_sz = int(getattr(model.config, "vocab_size", len(tok)))
        role_tbl = build_role_lookup_table(tok, vocab_sz, stop_ids, mask_token_id=mask_id, device=model.device)
        fam_calib_states: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        fam_targets: dict[str, dict[str, list[float]]] = {"rcd_sq_02": {"kl": [], "r": []}, "rcd_sq_05": {"kl": [], "r": []}}

        for ds in datasets:
            if ds == "short_suite":
                continue
            max_new, base_steps, _ = DATASET_BASE_CONFIG[ds]
            items = select_items([ds], split_name)
            if max_items is not None:
                items = items[: int(max_items)]

            acc = Phase2FReplayAccumulator(role_tbl, max_calib_states=2000)
            pmode = "chat_template" if ds == "infinity_chat100" else "unified_fewshot"

            for ref_pol in ("strict_det", "strict_pl15"):
                for item_idx, item in enumerate(items):
                    prompt = format_prompt(item["question"], dataset=ds, prompt_mode=pmode, tokenizer=tok, prompt_text=item.get("prompt"))
                    enc = tok([prompt], return_tensors="pt", padding=True)
                    in_ids = enc["input_ids"].to(model.device)
                    p_len = in_ids.shape[1]
                    for draw_idx in range(k_draws):
                        iseed = compute_item_seed(seed, str(item["id"]), draw_idx) ^ (0 if ref_pol == "strict_det" else 0x517CC1B7)
                        rng = torch.Generator(device=model.device).manual_seed(iseed & 0x7FFFFFFF)
                        x = F.pad(in_ids, (0, max_new), value=mask_id)
                        if arch == "dream":
                            ts = torch.linspace(1.0, 1e-3, base_steps + 1, device=model.device)
                        else:
                            num_xfer = get_num_transfer_tokens((x[:, p_len:] == mask_id), base_steps)

                        for step_i in range(base_steps):
                            mask_idx = (x == mask_id)
                            g_mask = mask_idx[:, p_len:]
                            n_m = int(g_mask.sum().item())
                            if n_m <= 0:
                                break
                            with torch.no_grad():
                                out = model(x, attention_mask="full" if arch == "dream" else None, tok_idx=None) if arch == "dream" else model(x, attention_mask=None, use_cache=False)
                            lg = out.logits
                            if shift_logits:
                                lg = torch.cat([lg[:, :1], lg[:, :-1]], dim=1)
                            lg_gen = lg[:, p_len:, :].float()
                            if 0 <= mask_id < lg_gen.shape[-1]:
                                lg_gen[:, :, mask_id] = -torch.inf

                            if arch == "dream":
                                if step_i < base_steps - 1:
                                    k_step = max(1, int(n_m * (1.0 - float(ts[step_i + 1] / ts[step_i]))))
                                else:
                                    k_step = n_m
                            else:
                                k_step = int(num_xfer[0, step_i].item())
                            k_step = min(k_step, n_m)

                            acc.record_step(
                                logits_gen=lg_gen,
                                gen_tokens=x[:, p_len:],
                                gen_mask=g_mask,
                                k_per_row=[k_step],
                                temperature=0.6,
                                top_p=0.95,
                                rank_temperature=0.6,
                                rank_apply_top_p=False,
                                generator=rng,
                            )

                            # Advance matched reference trajectory
                            st, r_probs = compute_rank_distribution_probs(
                                lg_gen, temperature=0.6, top_p=0.95, rank_temperature=0.6, rank_apply_top_p=False,
                            )
                            x0 = torch.multinomial(st[0], num_samples=1, generator=rng).squeeze(-1)
                            mp_ref = r_probs[0].max(dim=-1).values
                            if k_step >= n_m:
                                sel = torch.where(g_mask[0])[0]
                            elif ref_pol == "strict_det":
                                sel = torch.topk(mp_ref.masked_fill(~g_mask[0], -torch.inf), k=k_step).indices
                            else:
                                m_ix = torch.where(g_mask[0])[0]
                                lw = mp_ref[m_ix].double() / 0.15
                                pr = F.softmax(lw - lw.max(), dim=-1).clamp_min(1e-12)
                                pr = pr / pr.sum()
                                pick = torch.multinomial(pr, num_samples=k_step, replacement=False, generator=rng)
                                sel = m_ix[pick]
                            x[0, p_len + sel] = x0[sel]

            summ = acc.summary()
            summ["role_audit"] = role_tbl.summary()
            out_file = f0_dir / f"{fam}_{_dataset_tag(ds)}_s{seed}_replay.json"
            out_file.write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
            print(f"[F0 DONE] {fam}/{ds} -> {out_file} (n_row_steps={summ['n_row_steps']})", flush=True)

            calib_by_fam_ds[f"{fam}/{ds}"] = summ.get("q_ctrl_calibration", {})
            fam_calib_states.extend(acc._calib_states[:1000])
            for cname in ("rcd_sq_02", "rcd_sq_05"):
                if cname in summ.get("policies", {}):
                    fam_targets[cname]["kl"].append(float(summ["policies"][cname]["kl_vs_cp"]))
                    fam_targets[cname]["r"].append(float(summ["policies"][cname]["exp_rbar"]))

        calib_by_fam[fam] = {}
        if fam_calib_states:
            for cname in ("rcd_sq_02", "rcd_sq_05"):
                if fam_targets[cname]["kl"]:
                    calib_by_fam[fam][cname] = calibrate_unconstrained_control(
                        fam_calib_states,
                        target_kl=sum(fam_targets[cname]["kl"]) / len(fam_targets[cname]["kl"]),
                        target_rbar=sum(fam_targets[cname]["r"]) / len(fam_targets[cname]["r"]),
                        tau_ref=0.15,
                    )
        unload_model(model)

    calib_out = {"split": split_name, "seed": seed, "by_family_dataset": calib_by_fam_ds, "by_family": calib_by_fam}
    (f0_dir / "q_ctrl_calibration.json").write_text(json.dumps(calib_out, indent=2) + "\n", encoding="utf-8")
    print(f"[F0 CALIB SAVED] {f0_dir / 'q_ctrl_calibration.json'}", flush=True)


def _run_f2_forks(
    *,
    root: Path,
    out_root: Path,
    models: tuple[str, ...],
    datasets: tuple[str, ...],
    split_name: str,
    seed: int,
    k_draws: int,
    max_items: int | None,
    protocol_path: Path | None,
    models_dir: Path,
) -> None:
    validate_stage2f_split(split_name)
    from scripts.run_benchmark import select_items
    from src.data_utils import format_prompt, load_protocol, resolve_model_spec
    from src.metrics.h1_h2 import per_sample_fourgram_repeat
    from src.metrics.knowledge import classify_open_outcome_symmetric
    from src.model_loader import load_model_and_tokenizer, unload_model
    from src.phase2f_replay import run_stage2f_forks
    from src.rcd_sampler import build_role_lookup_table

    proto_p = _resolve_protocol_path(root, protocol_path)
    proto = load_protocol(str(proto_p))
    f2_dir = out_root / "f2_forks"
    f2_dir.mkdir(parents=True, exist_ok=True)

    for fam in models:
        _hf_id, rev, _local, arch, _blk, _tf = MODELS[fam]
        model_arg, rev_arg = _resolve_model_arg(fam, proto_p, models_dir=models_dir)
        mspec = resolve_model_spec(model_arg, proto)
        mask_id = int(mspec["mask_token_id"])
        stop_ids = tuple(int(x) for x in mspec["stop_token_ids"])

        model, tok = load_model_and_tokenizer(model_arg, precision="bf16", arch=arch, attn_impl="sdpa", revision=rev_arg)
        vocab_sz = int(getattr(model.config, "vocab_size", len(tok)))
        role_tbl = build_role_lookup_table(tok, vocab_sz, stop_ids, mask_token_id=mask_id, device=model.device)

        for ds in datasets:
            if ds == "short_suite":
                continue
            max_new, base_steps, _ = DATASET_BASE_CONFIG[ds]
            items = select_items([ds], split_name)
            if max_items is not None:
                items = items[: int(max_items)]
            pmode = "chat_template" if ds == "infinity_chat100" else "unified_fewshot"
            prompts = [
                format_prompt(it["question"], dataset=ds, prompt_mode=pmode, tokenizer=tok, prompt_text=it.get("prompt"))
                for it in items
            ]
            pids = [str(it["id"]) for it in items]
            res = run_stage2f_forks(
                model=model,
                tokenizer=tok,
                prompts=prompts,
                prompt_ids=pids,
                arch=arch,
                role_table=role_tbl,
                max_new_tokens=max_new,
                steps=base_steps,
                seed=seed,
                k_draws=k_draws,
                temperature=0.6,
                top_p=0.95,
                rank_temperature=0.6,
            )
            # Annotate per-fork quality outcomes
            by_type: dict[str, dict[str, float]] = {}
            for fk in res["forks"]:
                ft = fk["fork_type"]
                agg = by_type.setdefault(ft, {"n": 0.0, "a_valid": 0.0, "b_valid": 0.0, "a_words": 0.0, "b_words": 0.0, "a_rchg": 0.0, "b_rchg": 0.0})
                agg["n"] += 1.0
                for bk, pfx in (("arm_a", "a"), ("arm_b", "b")):
                    txt = (fk[bk]["text"] or "").strip()
                    clean = classify_open_outcome_symmetric(txt) == "substantive" and per_sample_fourgram_repeat(txt, n=4) < 0.05
                    fk[bk]["clean_substantive"] = bool(clean)
                    fk[bk]["words"] = len(txt.replace("\u200b", "").split())
                    agg[f"{pfx}_valid"] += 1.0 if clean else 0.0
                    agg[f"{pfx}_words"] += float(fk[bk]["words"])
                    agg[f"{pfx}_rchg"] += float(fk[bk]["r_change_step0"])
            res["summary_by_fork_type"] = {
                ft: {
                    "n": int(v["n"]),
                    "arm_a_valid_rate": round(v["a_valid"] / v["n"], 4),
                    "arm_b_valid_rate": round(v["b_valid"] / v["n"], 4),
                    "arm_a_words": round(v["a_words"] / v["n"], 2),
                    "arm_b_words": round(v["b_words"] / v["n"], 2),
                    "arm_a_r_change_step0": round(v["a_rchg"] / v["n"], 4),
                    "arm_b_r_change_step0": round(v["b_rchg"] / v["n"], 4),
                }
                for ft, v in by_type.items()
                if v["n"] > 0
            }
            out_file = f2_dir / f"{fam}_{_dataset_tag(ds)}_s{seed}_forks.json"
            out_file.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            print(f"[F2 DONE] {fam}/{ds} -> {out_file} (n_forks={res['n_forks']})", flush=True)
        unload_model(model)


def run_preflight(root: Path, proto_path: Path | None, models_dir: Path) -> None:
    resolved_proto = _resolve_protocol_path(root, proto_path)
    py_main = _resolve_python_exe(None, Path("/workspace/storage-shared/nlp/users/phuctd8/temp/diffu_venv/bin/python"))
    py_sdar = _resolve_python_exe(None, Path("/workspace/storage-shared/nlp/users/phuctd8/temp/diffu_sdar_venv/bin/python"))
    print(f"[PREFLIGHT] cuda={torch.cuda.is_available()} count={torch.cuda.device_count() if torch.cuda.is_available() else 0}")
    print(f"[PREFLIGHT] protocol={resolved_proto} exists={resolved_proto.exists()}")
    print(f"[PREFLIGHT] py_main={py_main} py_sdar={py_sdar}")
    for fam in MODELS:
        m_arg, r_arg = _resolve_model_arg(fam, resolved_proto, models_dir=models_dir)
        print(f"  - model[{fam}]: arg={m_arg} rev={r_arg} local_dir_exists={(models_dir / MODELS[fam][2]).exists()}")
    manifest = json.loads((root / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    print(f"  - split_manifest covqa dev_touched={manifest['counts']['coverageqa']['dev_touched']} val_unseen={manifest['counts']['coverageqa']['val_unseen']}")
    print(f"  - split_manifest infchat dev_touched={manifest['counts']['infinity_chat100']['dev_touched']} val_unseen={manifest['counts']['infinity_chat100']['val_unseen']}")


def main() -> None:
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("f0", "f1", "f2", "f3_primary", "f3_low_nfe", "f3_block"), required=True)
    parser.add_argument("--models", type=str, default=None, help="Comma-separated model filter (dream,llada,llada2,sdar)")
    parser.add_argument("--datasets", type=str, default=None, help="Comma-separated datasets filter")
    parser.add_argument("--arms", type=str, default=None, help="Comma-separated arms filter")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds")
    parser.add_argument("--rcd-eta", type=float, default=0.02, help="Frozen RCD eta for f3_* winning arm (0.02 or 0.05)")
    parser.add_argument("--rcd-lam", type=float, default=18.0)
    parser.add_argument("--rcd-tau", type=float, default=0.15)
    parser.add_argument("--rcd-floor-mode", choices=("squared", "proportional", "none"), default="squared")
    parser.add_argument("--rcd-neighbor-bit", action="store_true")
    parser.add_argument("--no-qctrl", action="store_true")
    parser.add_argument("--include-a3", action="store_true")
    parser.add_argument("--no-short", action="store_true")
    parser.add_argument("--qctrl-tau", type=float, default=None)
    parser.add_argument("--qctrl-lam", type=float, default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--stagger-sec", type=float, default=15.0)
    parser.add_argument("--batch-size-qa", type=int, default=16)
    parser.add_argument("--batch-size-open", type=int, default=8)
    parser.add_argument("--k-draws", type=int, default=2, help="Draws per item in f0/f2")
    parser.add_argument("--max-items", type=int, default=None, help="Optional item cap for f0/f2")
    parser.add_argument("--f0-split", default="pilot", help="Split for f0/f2 (pilot or val_unseen only)")
    parser.add_argument("--main-python", type=str, default=None)
    parser.add_argument("--sdar-python", type=str, default=None)
    parser.add_argument("--protocol", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=B200_DEFAULT_MODELS_DIR)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    validate_stage2f_split(args.f0_split)
    out_root = args.out_root or (args.root / "results" / "stage2_phase2f")
    models = tuple(x.strip() for x in args.models.split(",") if x.strip()) if args.models else None
    datasets = tuple(x.strip() for x in args.datasets.split(",") if x.strip()) if args.datasets else None
    arms = tuple(x.strip() for x in args.arms.split(",") if x.strip()) if args.arms else None
    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip()) if args.seeds else None

    if args.preflight:
        run_preflight(args.root, args.protocol, args.models_dir)
        return

    if args.stage == "f0":
        eff_models = models or ("dream", "llada")
        eff_datasets = datasets or ("coverageqa", "infinity_chat100")
        eff_seed = seeds[0] if seeds else 101
        if args.dry_run:
            print(f"[DRY-RUN f0] models={eff_models} datasets={eff_datasets} split={args.f0_split} seed={eff_seed} k_draws={args.k_draws}")
            return
        _run_f0_replay(
            root=args.root,
            out_root=out_root,
            models=eff_models,
            datasets=eff_datasets,
            split_name=args.f0_split,
            seed=eff_seed,
            k_draws=args.k_draws,
            max_items=args.max_items,
            protocol_path=args.protocol,
            models_dir=args.models_dir,
        )
        return

    if args.stage == "f2":
        eff_models = models or ("dream", "llada")
        eff_datasets = datasets or ("coverageqa", "infinity_chat100")
        eff_seed = seeds[0] if seeds else 303
        eff_k = args.k_draws if args.k_draws != 2 else 4
        if args.dry_run:
            print(f"[DRY-RUN f2] models={eff_models} datasets={eff_datasets} split={args.f0_split} seed={eff_seed} k_draws={eff_k}")
            return
        _run_f2_forks(
            root=args.root,
            out_root=out_root,
            models=eff_models,
            datasets=eff_datasets,
            split_name=args.f0_split,
            seed=eff_seed,
            k_draws=eff_k,
            max_items=args.max_items,
            protocol_path=args.protocol,
            models_dir=args.models_dir,
        )
        return

    tasks = build_stage2f_tasks(
        root=args.root,
        out_root=out_root,
        stage=args.stage,
        models=models,
        datasets=datasets,
        arms=arms,
        seeds=seeds,
        rcd_win_eta=args.rcd_eta,
        rcd_win_lam=args.rcd_lam,
        rcd_win_tau=args.rcd_tau,
        rcd_win_floor_mode=args.rcd_floor_mode,
        rcd_win_neighbor_bit=args.rcd_neighbor_bit,
        include_qctrl=not args.no_qctrl,
        include_a3=args.include_a3,
        include_short=not args.no_short,
        qctrl_tau=args.qctrl_tau,
        qctrl_lam=args.qctrl_lam,
        require_qctrl_calib=not args.dry_run,
        batch_size_qa=args.batch_size_qa,
        batch_size_open=args.batch_size_open,
        main_python=args.main_python,
        sdar_python=args.sdar_python,
        protocol_path=args.protocol,
        models_dir=args.models_dir,
    )

    if args.dry_run:
        print(f"[DRY-RUN {args.stage}] Total planned tasks: {len(tasks)} -> out_root={out_root}")
        for i, t in enumerate(tasks, 1):
            done = is_task_complete(Path(t["out_dir"]), int(t["expected_items"]))
            print(f"  [{i:03d}/{len(tasks):03d}] {'DONE' if done else 'TODO'} | {t['label']} (steps={t['steps']}, tf={t['tf_ver']}) -> {t['out_dir']}")
        return

    execute_tasks(
        tasks,
        root=args.root,
        out_root=out_root,
        stage=args.stage,
        workers=args.workers,
        stagger_sec=args.stagger_sec,
    )


if __name__ == "__main__":
    main()
