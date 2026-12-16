#!/usr/bin/env python3
"""B200 orchestrator for Stage II-F Role-Constrained Decoding (F0 -> F1a..F1d -> F2 -> F3).

Hard Governance:
- Strictly forbids sealed `test_unseen`, `short_test`, and `full` splits (raises PermissionError).
- Stage II-E freeze (`M3 RAC(3,18)`) stays locked until Stage II-F justifies an amendment.
- Supports staged CU-saving F1 waves (`f1a`, `f1b`, `f1c`, `f1d`, or combined `f1`),
  config-safe resume verification, independent replay RNG streams, stratified Q_ctrl calibration,
  explicit GPU pinning, and fresh confirmation seeds (404, 505).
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
F1A_SCREEN_ARMS = ("b0_det", "b2_m3_rac318", "a2_cp15_risk18", "rcd02", "rcd05")
F1B_ABLATION_ARMS = ("b1_pl15", "a0_pl15_risk18", "a1_cp15")
F1C_SHORT_ARMS = ("b0_det", "b2_m3_rac318", "rcd02", "rcd05")

F3_PRIMARY_ARMS = ("b0_det", "b1_pl15", "b2_m3_rac318", "tlc10", "egi", "rcd_win")
F3_LOW_NFE_ARMS = ("b0_det", "b1_pl15", "b2_m3_rac318", "rcd_win")
F3_BLOCK_ARMS = ("b1_pl15", "b2_m3_rac318", "rcd_win")

DATASET_BASE_CONFIG: dict[str, tuple[int, int, dict[str, int]]] = {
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


def _resolve_python_exe(explicit: str | None, *candidates: Path) -> str:
    if explicit:
        return explicit
    for cand in candidates:
        if cand.exists():
            return str(cand)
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


def _load_positive_split_items(root: Path, ds: str, split_name: str) -> list[dict[str, Any]]:
    """Load items via positive split_manifest allowlist (never relying solely on pilot_split flag)."""
    validate_stage2f_split(split_name)
    from src.data_utils import load_frozen_dataset
    manifest = json.loads((root / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    splits = manifest.get("splits", {})
    key = "dev_touched" if split_name == "pilot" else split_name
    if ds not in splits or key not in splits[ds]:
        raise KeyError(f"Split manifest missing '{ds}.{key}'")
    keep = set(splits[ds][key])
    return load_frozen_dataset(ds, pilot_only=False, allowed_ids=keep, allow_test_unseen=False)


def _extract_expected_arm_config(arm: str, arm_flags: list[str], seed: int, steps: int) -> dict[str, Any]:
    def _arg_val(flag: str, default: Any = None) -> Any:
        if flag in arm_flags:
            idx = arm_flags.index(flag)
            if idx + 1 < len(arm_flags):
                return arm_flags[idx + 1]
        return default

    rcd_en = "--rcd-enable" in arm_flags
    rac_en = "--rac-enable" in arm_flags
    return {
        "arm": arm,
        "seed": int(seed),
        "steps": int(steps),
        "rcd_enable": rcd_en,
        "rac_enable": rac_en,
        "rcd_config": (
            {
                "tau": float(_arg_val("--rcd-tau", 0.15)),
                "lam": float(_arg_val("--rcd-lam", 18.0)),
                "eta": float(_arg_val("--rcd-eta", 0.02)),
                "floor_mode": str(_arg_val("--rcd-floor-mode", "squared")),
                "neighbor_bit": ("--rcd-neighbor-bit" in arm_flags),
                "exclude_mask_logit": True,
            }
            if rcd_en
            else None
        ),
        "rac_alpha": float(_arg_val("--rac-alpha", 0.0)) if rac_en else None,
        "rac_gamma": float(_arg_val("--rac-gamma", 0.0)) if rac_en else None,
        "require_s2_sidecar": bool(rcd_en or rac_en or _arg_val("--alg") == "tlc"),
    }


def is_task_complete(
    out_dir: Path,
    expected_items: int,
    *,
    expected_cfg: dict[str, Any] | None = None,
) -> bool:
    pred_p = out_dir / "predictions.jsonl"
    meta_p = out_dir / "run_meta.json"
    acc_p = out_dir / "acceptance_summary.json"
    if not (pred_p.exists() and meta_p.exists() and acc_p.exists()):
        return False
    seen = {
        json.loads(line).get("id")
        for line in pred_p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    if len(seen) < expected_items:
        return False

    if expected_cfg is not None:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if int(meta.get("seed", -1)) != int(expected_cfg["seed"]):
            return False
        if int(meta.get("steps", -1)) != int(expected_cfg["steps"]):
            return False
        if bool(meta.get("rcd_enable")) != bool(expected_cfg["rcd_enable"]):
            return False
        if bool(meta.get("rac_enable")) != bool(expected_cfg["rac_enable"]):
            return False
        if expected_cfg["rcd_enable"] and meta.get("rcd_config") != expected_cfg["rcd_config"]:
            return False
        if expected_cfg["rac_enable"]:
            rc = meta.get("rac_config") or {}
            if abs(float(rc.get("alpha", -1.0)) - float(expected_cfg["rac_alpha"])) > 1e-6:
                return False
            if abs(float(rc.get("gamma", -1.0)) - float(expected_cfg["rac_gamma"])) > 1e-6:
                return False
        if expected_cfg.get("require_s2_sidecar") and not (out_dir / "stage2_telemetry.json").exists():
            return False
    return True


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
        if require_calibrated:
            if obj.get("split") != "pilot" or bool(obj.get("is_smoke", False)):
                raise ValueError(
                    f"Refusing non-production Q_ctrl calibration from {calib_p} "
                    f"(split={obj.get('split')}, is_smoke={obj.get('is_smoke')}). Run full pilot F0 first."
                )
        # Primary specification: single control per family (equal CovQA + InfChat weighting)
        by_fam = (obj.get("by_family") or {}).get(fam, {}).get(cand_key)
        if by_fam is not None:
            return float(by_fam["tau_prime"]), float(by_fam["lam_prime"])
        by_fam_ds = (obj.get("by_family_dataset") or {}).get(f"{fam}/{ds}", {}).get(cand_key)
        if by_fam_ds is not None:
            return float(by_fam_ds["tau_prime"]), float(by_fam_ds["lam_prime"])
    if require_calibrated:
        raise FileNotFoundError(
            f"Q_ctrl calibration not found in {calib_p} for {fam}/{ds}/{cand_key}. "
            "Run full pilot `--stage f0` first or pass `--qctrl-tau` and `--qctrl-lam`."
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
    batch_size_qa: int = 8,
    batch_size_open: int = 8,
    max_items: int | None = None,
    main_python: str | None = None,
    sdar_python: str | None = None,
    protocol_path: Path | None = None,
    models_dir: Path = B200_DEFAULT_MODELS_DIR,
) -> list[dict[str, Any]]:
    valid_stages = ("f1", "f1a", "f1b", "f1c", "f1d", "f3_primary", "f3_low_nfe", "f3_block")
    if stage not in valid_stages:
        raise ValueError(f"build_stage2f_tasks supports rollout stages {valid_stages}, got '{stage}'")

    proto_p = _resolve_protocol_path(root, protocol_path)
    py_main = _resolve_python_exe(
        main_python,
        Path("/workspace/storage-shared/nlp/users/phuctd8/temp/diffu_venv/bin/python"),
    )
    py_sdar = _resolve_python_exe(
        sdar_python,
        root / ".venv_b200_sdar" / "bin" / "python",
        Path("/workspace/storage-shared/nlp/users/phuctd8/temp/diffu_sdar_venv/bin/python"),
    )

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
        sub_stage_dir = "f1"
    elif stage == "f1a":
        eff_models = models or ("dream", "llada")
        eff_seeds = seeds or (101,)
        split_default = "pilot"
        eff_datasets = datasets or ("coverageqa", "infinity_chat100")
        default_arms = list(F1A_SCREEN_ARMS)
        sub_stage_dir = "f1"
    elif stage == "f1b":
        eff_models = models or ("dream", "llada")
        eff_seeds = seeds or (101,)
        split_default = "pilot"
        eff_datasets = datasets or ("coverageqa", "infinity_chat100")
        default_arms = list(F1B_ABLATION_ARMS)
        sub_stage_dir = "f1"
    elif stage == "f1c":
        eff_models = models or ("dream", "llada")
        eff_seeds = seeds or (101,)
        split_default = "pilot"
        eff_datasets = datasets or ("short_suite",)
        default_arms = list(F1C_SHORT_ARMS)
        sub_stage_dir = "f1"
    elif stage == "f1d":
        eff_models = models or ("dream", "llada")
        eff_seeds = seeds or (101,)
        split_default = "pilot"
        eff_datasets = datasets or (("coverageqa", "infinity_chat100", "short_suite") if include_short else ("coverageqa", "infinity_chat100"))
        default_arms = ["q_ctrl"]
        sub_stage_dir = "f1"
    elif stage == "f3_primary":
        eff_models = models or ("dream", "llada")
        eff_seeds = seeds or (404, 505)
        split_default = "val_unseen"
        eff_datasets = datasets or (("coverageqa", "infinity_chat100", "short_suite") if include_short else ("coverageqa", "infinity_chat100"))
        default_arms = list(F3_PRIMARY_ARMS)
        sub_stage_dir = "f3_primary"
    elif stage == "f3_low_nfe":
        eff_models = models or ("dream", "llada")
        eff_seeds = seeds or (404,)
        split_default = "val_unseen"
        eff_datasets = datasets or ("coverageqa", "infinity_chat100")
        default_arms = list(F3_LOW_NFE_ARMS)
        sub_stage_dir = "f3_low_nfe"
    else:  # f3_block
        eff_models = models or ("llada2", "sdar")
        eff_seeds = seeds or (404,)
        split_default = "val_unseen"
        eff_datasets = datasets or ("coverageqa", "infinity_chat100")
        default_arms = list(F3_BLOCK_ARMS)
        sub_stage_dir = "f3_block"

    eff_arms = tuple(arms) if arms is not None else tuple(default_arms)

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
                if max_items is not None:
                    expected_items = min(expected_items, int(max_items))

                step_variants: list[tuple[str, int]] = (
                    list(low_nfe_step_map[ds]) if stage == "f3_low_nfe" else [("std", base_steps)]
                )

                for step_tag, steps_val in step_variants:
                    for arm in eff_arms:
                        if ds == "short_suite" and arm in ("b1_pl15", "a0_pl15_risk18", "a1_cp15", "a2_cp15_risk18"):
                            if stage in ("f1", "f1a", "f1b", "f1c", "f1d"):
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

                        run_name = (
                            f"{fam}_{_dataset_tag(ds)}_{arm}_{step_tag}_s{seed}"
                            if stage == "f3_low_nfe"
                            else f"{fam}_{_dataset_tag(ds)}_{arm}_s{seed}"
                        )
                        out_dir = out_root / sub_stage_dir / run_name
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
                        if max_items is not None:
                            cmd.extend(["--max-items", str(int(max_items))])

                        tasks.append({
                            "label": f"{sub_stage_dir}/{fam}/{_dataset_tag(ds)}/{arm}/{step_tag}/s{seed}",
                            "stage": stage,
                            "out_sub_stage": sub_stage_dir,
                            "family": fam,
                            "dataset": ds,
                            "split": split_name,
                            "arm": arm,
                            "step_tag": step_tag,
                            "steps": steps_val,
                            "seed": seed,
                            "tf_ver": tf_ver,
                            "expected_items": expected_items,
                            "expected_cfg": _extract_expected_arm_config(arm, arm_flags, seed, steps_val),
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
    sub_stage = tasks[0]["out_sub_stage"] if tasks else stage
    stage_dir = out_root / sub_stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    timing_path = stage_dir / f"timing_{stage}.json"
    lock = threading.Lock()
    records: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []

    if workers > 1 and torch.cuda.is_available() and torch.cuda.device_count() < workers:
        raise RuntimeError(
            f"Requested workers={workers} but only {torch.cuda.device_count()} visible GPU(s). "
            "Use `--workers 1` on single-GPU B200 to prevent OOM."
        )

    for t in tasks:
        od = Path(t["out_dir"])
        if is_task_complete(od, int(t["expected_items"]), expected_cfg=t.get("expected_cfg")):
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

    visible_gpus = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]

    def _run_one(idx: int, task: dict[str, Any]) -> dict[str, Any]:
        if workers > 1 and 0 < idx < workers and stagger_sec > 0.0:
            time.sleep(float(idx) * float(stagger_sec))
        t0 = time.perf_counter()
        print(f"[START {idx + 1}/{len(pending)}] {task['label']}", flush=True)
        env = dict(os.environ)
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        if workers > 1 and visible_gpus:
            env["CUDA_VISIBLE_DEVICES"] = visible_gpus[idx % len(visible_gpus)]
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
        try:
            for fut in as_completed(futs):
                fut.result()
        except Exception:
            for f in futs:
                f.cancel()
            raise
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
    run_benchmark_microbench: bool = True,
) -> None:
    validate_stage2f_split(split_name)
    from scripts.run_benchmark import compute_item_seed
    from src.data_utils import format_prompt, load_protocol, resolve_model_spec
    from src.llada_sampler import compute_rank_distribution_probs, get_num_transfer_tokens
    from src.model_loader import load_model_and_tokenizer, unload_model
    from src.phase2f_replay import Phase2FReplayAccumulator
    from src.rac_sampler import compute_pl_pair_log_probs
    from src.rcd_sampler import build_binary_role_table, build_role_lookup_table, calibrate_unconstrained_control, select_rcd_positions_batch

    proto_p = _resolve_protocol_path(root, protocol_path)
    proto = load_protocol(str(proto_p))
    f0_dir = out_root / "f0_replay"
    f0_dir.mkdir(parents=True, exist_ok=True)

    # Warmed k=2 microbenchmark comparing equivalent k=2 RCD DP vs O(M^2) PL pair construction
    if run_benchmark_microbench:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        bench_results: list[dict[str, Any]] = []
        v_len = 256 if max_items is not None else 152064
        for m_len, k_tok in ((64, 2), (128, 2)):
            bsz = 8
            g = torch.Generator(device="cpu").manual_seed(42)
            m_p = torch.rand((bsz, m_len), generator=g).clamp(0.05, 0.95).to(dev)
            lg_syn = torch.randn((bsz, m_len, v_len), generator=g).to(dev)
            lg_syn[:, :, 10] = -torch.inf
            sp = torch.softmax(lg_syn, dim=-1)
            gt = torch.full((bsz, m_len), 10, dtype=torch.long, device=dev)
            gm = torch.ones((bsz, m_len), dtype=torch.bool, device=dev)
            rt = build_binary_role_table(v_len, stop_token_ids=(1, 2), mask_token_id=10, device=dev)
            for _ in range(3):
                select_rcd_positions_batch(max_prob=m_p, sample_probs=sp, gen_tokens=gt, gen_mask=gm, role_table=rt, k_per_row=k_tok, eta=0.02, lam=18.0, tau=0.15)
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
                    compute_pl_pair_log_probs(m_p[r, gm[r]].double() / 0.15)
            if dev == "cuda":
                torch.cuda.synchronize()
            pair_ms = (time.perf_counter() - t1) * 100.0
            bench_results.append({
                "M": m_len, "k": k_tok, "bsz": bsz, "vocab": v_len, "device": dev,
                "rcd_ms_per_step": round(rcd_ms, 3), "pl_pair_o_m2_ms_per_step": round(pair_ms, 3),
            })
        (f0_dir / "wallclock_benchmark.json").write_text(json.dumps(bench_results, indent=2) + "\n", encoding="utf-8")

    calib_by_fam_ds: dict[str, Any] = {}
    calib_by_fam: dict[str, Any] = {}
    role_hashes: dict[str, str] = {}

    for fam in models:
        _hf_id, _rev, _local, arch, _blk, _tf = MODELS[fam]
        model_arg, rev_arg = _resolve_model_arg(fam, proto_p, models_dir=models_dir)
        mspec = resolve_model_spec(model_arg, proto)
        mask_id = int(mspec["mask_token_id"])
        stop_ids = tuple(int(x) for x in mspec["stop_token_ids"])
        shift_logits = bool(mspec.get("shift_logits", arch == "dream"))
        is_blk = arch in ("llada2", "sdar")

        model, tok = load_model_and_tokenizer(
            model_arg, proto, is_diffusion=True, precision="bf16", revision=rev_arg, block_diffusion=is_blk,
        )
        vocab_sz = int(getattr(model.config, "vocab_size", len(tok)))
        role_tbl = build_role_lookup_table(tok, vocab_sz, stop_ids, mask_token_id=mask_id, device=model.device)
        role_hashes[fam] = str(role_tbl.audit_meta.get("role_table_hash", ""))

        # Store per-dataset retained stratified records to fit Q_ctrl AFTER unloading the GPU model
        ds_retained: dict[str, list[dict[str, Any]]] = {}
        ds_summaries: dict[str, dict[str, Any]] = {}

        for ds in datasets:
            if ds == "short_suite":
                continue
            max_new, base_steps, _ = DATASET_BASE_CONFIG[ds]
            items = _load_positive_split_items(root, ds, split_name)
            if max_items is not None:
                items = items[: int(max_items)]

            acc = Phase2FReplayAccumulator(role_tbl, max_calib_states=2000, include_neighbor_bit=False)
            pmode = "chat_template" if ds == "infinity_chat100" else "unified_fewshot"

            for ref_pol in ("strict_det", "strict_pl15"):
                for item in items:
                    prompt = format_prompt(item, proto, mode=pmode, tokenizer=tok)
                    enc = tok([prompt], return_tensors="pt", padding=True)
                    in_ids = enc["input_ids"].to(model.device)
                    p_len = in_ids.shape[1]
                    for draw_idx in range(k_draws):
                        base_i = compute_item_seed(seed, str(item["id"]), draw_idx)
                        pol_salt = 0 if ref_pol == "strict_det" else 0x517CC1B7
                        # Three independent RNG streams (ref tokens, ref positions, diagnostic sampling)
                        ref_tok_rng = torch.Generator(device=model.device).manual_seed((base_i ^ pol_salt) & 0x7FFFFFFF)
                        ref_pos_rng = torch.Generator(device=model.device).manual_seed((base_i ^ pol_salt ^ 0x9E3779B9) & 0x7FFFFFFF)
                        diag_rng = torch.Generator(device=model.device).manual_seed((base_i ^ pol_salt ^ 0x7F4A7C15) & 0x7FFFFFFF)

                        x = F.pad(in_ids, (0, max_new), value=mask_id)
                        if arch == "dream":
                            ts = torch.linspace(1.0, 1e-3, base_steps + 1, device=model.device)
                        else:
                            num_xfer = get_num_transfer_tokens((x[:, p_len:] == mask_id), base_steps)

                        for step_i in range(base_steps):
                            g_mask = (x[:, p_len:] == mask_id)
                            n_m = int(g_mask.sum().item())
                            if n_m <= 0:
                                break
                            with torch.no_grad():
                                out = (
                                    model(x, attention_mask="full", use_cache=False)
                                    if arch == "dream"
                                    else model(x, attention_mask=None, use_cache=False)
                                )
                            lg = out.logits
                            if shift_logits:
                                lg = torch.cat([lg[:, :1], lg[:, :-1]], dim=1)
                            lg_gen = lg[:, p_len:, :].float()
                            if 0 <= mask_id < lg_gen.shape[-1]:
                                lg_gen[:, :, mask_id] = -torch.inf

                            if arch == "dream":
                                k_step = max(1, int(n_m * (1.0 - float(ts[step_i + 1] / ts[step_i])))) if step_i < base_steps - 1 else n_m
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
                                ref_policy=ref_pol,
                                prompt_id=str(item["id"]),
                                step_idx=step_i,
                                total_steps=base_steps,
                                diag_generator=diag_rng,
                            )

                            st, r_probs = compute_rank_distribution_probs(
                                lg_gen, temperature=0.6, top_p=0.95, rank_temperature=0.6, rank_apply_top_p=False,
                            )
                            x0 = torch.multinomial(st[0], num_samples=1, generator=ref_tok_rng).squeeze(-1)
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
                                pick = torch.multinomial(pr, num_samples=k_step, replacement=False, generator=ref_pos_rng)
                                sel = m_ix[pick]
                            x[0, p_len + sel] = x0[sel]

            summ = acc.summary(run_calib=False)
            summ["role_audit"] = role_tbl.audit_meta
            ds_retained[ds] = acc.select_stratified_calibration_records()
            ds_summaries[ds] = summ

        # Release GPU model BEFORE batched CPU Q_ctrl calibration (P1-06)
        unload_model(model)
        del model, tok
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for ds, summ in ds_summaries.items():
            ret = ds_retained[ds]
            qc_ds: dict[str, Any] = {}
            if ret:
                states_ds = [(r["m_vec"], r["r_vec"], int(r["k_eff"])) for r in ret]
                n_ret = float(len(ret))
                ref_cnt: dict[str, int] = {}
                uniq_p = {r["prompt_id"] for r in ret if r["prompt_id"]}
                for r in ret:
                    ref_cnt[r["ref_policy"]] = ref_cnt.get(r["ref_policy"], 0) + 1
                for cname in ("rcd_sq_02", "rcd_sq_05"):
                    t_kl = sum(float(r[f"{cname}_kl"]) for r in ret) / n_ret
                    t_r = sum(float(r[f"{cname}_rbar"]) for r in ret) / n_ret
                    fit = calibrate_unconstrained_control(states_ds, target_kl=t_kl, target_rbar=t_r, tau_ref=0.15)
                    fit["n_calib_states"] = len(ret)
                    fit["n_unique_prompts"] = len(uniq_p)
                    fit["ref_policy_counts"] = ref_cnt
                    qc_ds[cname] = fit
            summ["q_ctrl_calibration"] = qc_ds
            calib_by_fam_ds[f"{fam}/{ds}"] = qc_ds
            out_file = f0_dir / f"{fam}_{_dataset_tag(ds)}_s{seed}_replay.json"
            out_file.write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
            print(f"[F0 DONE] {fam}/{ds} -> {out_file} (n_row_steps={summ['n_row_steps']})", flush=True)

        # Primary per-family control weighting CovQA and InfChat equally on retained strata
        calib_by_fam[fam] = {}
        non_empty_ds = [ds for ds, ret in ds_retained.items() if ret]
        if non_empty_ds:
            pooled_states: list[tuple[torch.Tensor, torch.Tensor, int]] = []
            pooled_weights: list[float] = []
            pooled_records: list[tuple[dict[str, Any], float]] = []
            uniq_p_all: set[str] = set()
            ref_cnt_all: dict[str, int] = {}
            for ds in non_empty_ds:
                ret = ds_retained[ds]
                w_per_state = 1.0 / float(len(ret))
                for r in ret:
                    pooled_states.append((r["m_vec"], r["r_vec"], int(r["k_eff"])))
                    pooled_weights.append(w_per_state)
                    pooled_records.append((r, w_per_state))
                    if r["prompt_id"]:
                        uniq_p_all.add(r["prompt_id"])
                    ref_cnt_all[r["ref_policy"]] = ref_cnt_all.get(r["ref_policy"], 0) + 1
            tot_w = sum(pooled_weights)
            for cname in ("rcd_sq_02", "rcd_sq_05"):
                t_kl = sum(w * float(r[f"{cname}_kl"]) for r, w in pooled_records) / tot_w
                t_r = sum(w * float(r[f"{cname}_rbar"]) for r, w in pooled_records) / tot_w
                fit = calibrate_unconstrained_control(
                    pooled_states, target_kl=t_kl, target_rbar=t_r, tau_ref=0.15, weights=pooled_weights,
                )
                fit["n_calib_states"] = len(pooled_states)
                fit["n_unique_prompts"] = len(uniq_p_all)
                fit["ref_policy_counts"] = ref_cnt_all
                fit["dataset_weighting"] = "equal_across_datasets"
                calib_by_fam[fam][cname] = fit

    calib_out = {
        "split": split_name,
        "seed": seed,
        "is_smoke": max_items is not None,
        "max_items": max_items,
        "role_table_hashes": role_hashes,
        "by_family": calib_by_fam,
        "by_family_dataset": calib_by_fam_ds,
    }
    (f0_dir / "q_ctrl_calibration.json").write_text(json.dumps(calib_out, indent=2) + "\n", encoding="utf-8")
    print(f"[F0 CALIB SAVED] {f0_dir / 'q_ctrl_calibration.json'} (is_smoke={max_items is not None})", flush=True)


def score_fork_groups(rows: list[dict[str, Any]], items: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Score groups and aggregate over prompts with the same eligibility on both arms."""
    from collections import Counter, defaultdict
    from src.metrics.knowledge import match_coverageqa_group, match_coverageqa_group_strict_symbols
    from src.metrics.stats import bootstrap_ci, exact_hypergeometric_expected_groups

    grouped = defaultdict(list)
    for row in rows:
        item = items[row["prompt_id"]]
        if not item.get("answers"):
            raise ValueError(f"Missing CoverageQA answers for {row['prompt_id']}")
        for key in ("arm_a", "arm_b", "reference"):
            if key not in row:
                continue
            branch = row[key]
            group = match_coverageqa_group(branch["text"].strip(), item["answers"], category=item.get("category"))
            strict = match_coverageqa_group_strict_symbols(
                branch["text"].strip(), item["answers"], category=item.get("category")
            )
            branch.update(matched_group=group, valid_outcome=group is not None,
                          strict_symbol_group=strict, symbol_sensitive=strict != group)
        grouped[row["fork_type"], row["prompt_id"]].append(row)

    results = defaultdict(dict)
    for (ft, pid), draws in grouped.items():
        def hits(key):
            return [r[key]["matched_group"] for r in draws if r[key]["valid_outcome"]]

        ref = set(hits("reference")) if "reference" in draws[0] else None
        pair = [hits(k) for k in ("arm_a", "arm_b")]
        m = min(map(len, pair))
        record = {"matched_hits": m, "reference_groups": sorted(ref) if ref is not None else None,
                  "symbol_disagreements": sum(r[k]["symbol_sensitive"] for r in draws
                                              for k in ("arm_a", "arm_b", "reference") if k in r)}
        for key, h in zip(("arm_a", "arm_b"), pair):
            n = len(h)
            score = {"valid": n / len(draws), "groups": len(set(h)),
                     "equal_hit": exact_hypergeometric_expected_groups(h, m),
                     "different_given_valid": None, "novel_valid": None, "novel_given_valid": None}
            if n >= 2:
                score["different_given_valid"] = 1 - sum(c*(c-1) for c in Counter(h).values()) / (n*(n-1))
            if ref is not None:
                new = sum(g not in ref for g in h)
                score["novel_valid"] = new / len(draws)
                score["novel_given_valid"] = new / n if n else None
            record[key] = score
        results[ft][pid] = record

    out = {}
    for ft, prompts in results.items():
        metrics = {}
        for key in next(iter(prompts.values()))["arm_a"]:
            pairs = [(r["arm_a"][key], r["arm_b"][key]) for r in prompts.values()]
            ds = [a - b for a, b in pairs if a is not None and b is not None]
            metrics[key] = {"n_paired": len(ds), "delta_a_minus_b": sum(ds)/len(ds) if ds else None}
            if len(ds) >= 2:
                ci = bootstrap_ci(ds, n_boot=5000, seed=42)
                metrics[key]["prompt_ci95"] = [ci["ci_low"], ci["ci_high"]]
        out[ft] = {"per_prompt": prompts, "metrics": metrics,
                   "symbol_disagreements": sum(r["symbol_disagreements"] for r in prompts.values()),
                   "empty_reference_prompts": sum(r["reference_groups"] == [] for r in prompts.values()),
                   "n_informative": sum(r["matched_hits"] >= 2 for r in prompts.values())}
    return out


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
    policy_eta: float | None = None,
) -> None:
    validate_stage2f_split(split_name)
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
        _hf_id, _rev, _local, arch, _blk, _tf = MODELS[fam]
        model_arg, rev_arg = _resolve_model_arg(fam, proto_p, models_dir=models_dir)
        mspec = resolve_model_spec(model_arg, proto)
        mask_id = int(mspec["mask_token_id"])
        stop_ids = tuple(int(x) for x in mspec["stop_token_ids"])
        is_blk = arch in ("llada2", "sdar")

        model, tok = load_model_and_tokenizer(
            model_arg, proto, is_diffusion=True, precision="bf16", revision=rev_arg, block_diffusion=is_blk,
        )
        vocab_sz = int(getattr(model.config, "vocab_size", len(tok)))
        role_tbl = build_role_lookup_table(tok, vocab_sz, stop_ids, mask_token_id=mask_id, device=model.device)

        for ds in datasets:
            if ds == "short_suite":
                continue
            max_new, base_steps, _ = DATASET_BASE_CONFIG[ds]
            items = _load_positive_split_items(root, ds, split_name)
            if max_items is not None:
                items = items[: int(max_items)]
            pmode = "chat_template" if ds == "infinity_chat100" else "unified_fewshot"
            prompts = [format_prompt(it, proto, mode=pmode, tokenizer=tok) for it in items]
            pids = [str(it["id"]) for it in items]
            items_by_id = {str(it["id"]): it for it in items}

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
                rank_temperature=0.6, policy_eta=policy_eta,
            )

            if ds == "coverageqa":
                res["group_outcomes"] = score_fork_groups(res["forks"], items_by_id)
            by_type: dict[str, dict[str, Any]] = {}
            for fk in res["forks"]:
                ft = fk["fork_type"]
                agg = by_type.setdefault(
                    ft,
                    {
                        "n": 0.0,
                        "prompt_ids": set(),
                        "a_valid": 0.0,
                        "b_valid": 0.0,
                        "a_words": 0.0,
                        "b_words": 0.0,
                        "a_rchg": 0.0,
                        "b_rchg": 0.0,
                        "a_ehaz": 0.0,
                        "b_ehaz": 0.0,
                    },
                )
                agg["n"] += 1.0
                agg["prompt_ids"].add(fk["prompt_id"])
                for bk, pfx in (("arm_a", "a"), ("arm_b", "b")):
                    txt = (fk[bk]["text"] or "").strip()
                    if ds == "coverageqa":
                        valid = fk[bk]["valid_outcome"]
                    else:
                        valid = classify_open_outcome_symmetric(txt) == "substantive" and per_sample_fourgram_repeat(txt, n=4) < 0.05
                    fk[bk]["valid_outcome"] = bool(valid)
                    fk[bk]["words"] = len(txt.replace("\u200b", "").split())
                    agg[f"{pfx}_valid"] += 1.0 if valid else 0.0
                    agg[f"{pfx}_words"] += float(fk[bk]["words"])
                    agg[f"{pfx}_rchg"] += float(fk[bk]["r_change_step0"])
                    agg[f"{pfx}_ehaz"] += float(fk[bk]["delta_mean_e_surv"])

            res["dataset"] = ds
            res["split"] = split_name
            res["summary_by_fork_type"] = {
                ft: {
                    "n_forks": int(v["n"]),
                    "unique_prompts": len(v["prompt_ids"]),
                    "arm_a_valid_rate": round(v["a_valid"] / v["n"], 4),
                    "arm_b_valid_rate": round(v["b_valid"] / v["n"], 4),
                    "arm_a_words": round(v["a_words"] / v["n"], 2),
                    "arm_b_words": round(v["b_words"] / v["n"], 2),
                    "arm_a_r_change_step0": round(v["a_rchg"] / v["n"], 4),
                    "arm_b_r_change_step0": round(v["b_rchg"] / v["n"], 4),
                    "arm_a_delta_mean_e_surv": round(v["a_ehaz"] / v["n"], 4),
                    "arm_b_delta_mean_e_surv": round(v["b_ehaz"] / v["n"], 4),
                }
                for ft, v in by_type.items()
                if v["n"] > 0
            }
            for ft, scores in res.get("group_outcomes", {}).items():
                res["summary_by_fork_type"][ft]["group_metrics"] = scores["metrics"]
                res["summary_by_fork_type"][ft]["n_informative"] = scores["n_informative"]
                res["summary_by_fork_type"][ft]["empty_reference_prompts"] = scores["empty_reference_prompts"]
                res["summary_by_fork_type"][ft]["symbol_disagreements"] = scores["symbol_disagreements"]
            tag = "" if policy_eta is None else f"_policy{round(100 * policy_eta):02d}"
            out_file = f2_dir / f"{fam}_{_dataset_tag(ds)}{tag}_s{seed}_forks.json"
            out_file.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            print(f"[F2 DONE] {fam}/{ds} -> {out_file} (n_forks={res['n_forks']})", flush=True)

        unload_model(model)
        del model, tok
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_preflight(
    root: Path,
    proto_path: Path | None,
    models_dir: Path,
    *,
    main_python: str | None = None,
    sdar_python: str | None = None,
) -> None:
    resolved_proto = _resolve_protocol_path(root, proto_path)
    py_main = _resolve_python_exe(
        main_python,
        Path("/workspace/storage-shared/nlp/users/phuctd8/temp/diffu_venv/bin/python"),
    )
    py_sdar = _resolve_python_exe(
        sdar_python,
        root / ".venv_b200_sdar" / "bin" / "python",
        Path("/workspace/storage-shared/nlp/users/phuctd8/temp/diffu_sdar_venv/bin/python"),
    )
    print(f"[PREFLIGHT] cuda={torch.cuda.is_available()} count={torch.cuda.device_count() if torch.cuda.is_available() else 0}")
    print(f"[PREFLIGHT] protocol={resolved_proto} exists={resolved_proto.exists()}")
    print(f"[PREFLIGHT] py_main={py_main} py_sdar={py_sdar}")
    for fam in MODELS:
        m_arg, r_arg = _resolve_model_arg(fam, resolved_proto, models_dir=models_dir)
        print(f"  - model[{fam}]: arg={m_arg} rev={r_arg} local_dir_exists={(models_dir / MODELS[fam][2]).exists()}")
    manifest = json.loads((root / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    summ = manifest["summary"]
    print(f"  - split_manifest covqa dev_touched={summ['coverageqa']['dev_touched']} val_unseen={summ['coverageqa']['val_unseen']}")
    print(f"  - split_manifest infchat dev_touched={summ['infinity_chat100']['dev_touched']} val_unseen={summ['infinity_chat100']['val_unseen']}")


def main() -> None:
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("f0", "f1a", "f1b", "f1c", "f1d", "f1", "f2", "f3_primary", "f3_low_nfe", "f3_block"),
        required=True,
    )
    parser.add_argument("--models", type=str, default=None, help="Comma-separated model filter (dream,llada,llada2,sdar)")
    parser.add_argument("--datasets", type=str, default=None, help="Comma-separated datasets filter")
    parser.add_argument("--arms", type=str, default=None, help="Comma-separated arms filter")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds")
    parser.add_argument("--policy-forks", action="store_true",
                        help="F2: sample RCD vs risk-only at binding and negative-control histories")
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
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stagger-sec", type=float, default=15.0)
    parser.add_argument("--batch-size-qa", type=int, default=8)
    parser.add_argument("--batch-size-open", type=int, default=8)
    parser.add_argument("--k-draws", type=int, default=None, help="Draws per item in f0 (default 2) or f2 (default 4)")
    parser.add_argument("--max-items", type=int, default=None, help="Optional item cap for smoke tests (marks calibration as smoke)")
    parser.add_argument("--f0-split", default="pilot", help="Split for f0/f2 (pilot required for production calibration)")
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
    if args.policy_forks and (args.stage != "f2" or args.rcd_lam != 18.0 or args.rcd_tau != 0.15
                              or args.rcd_floor_mode != "squared" or args.rcd_neighbor_bit):
        parser.error("--policy-forks uses the core F2 squared floor, tau=0.15, lam=18 and no neighbor bit")
    out_root = args.out_root or (args.root / "results" / "stage2_phase2f")
    models = tuple(x.strip() for x in args.models.split(",") if x.strip()) if args.models else None
    datasets = tuple(x.strip() for x in args.datasets.split(",") if x.strip()) if args.datasets else None
    arms = tuple(x.strip() for x in args.arms.split(",") if x.strip()) if args.arms else None
    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip()) if args.seeds else None

    if args.preflight:
        run_preflight(args.root, args.protocol, args.models_dir, main_python=args.main_python, sdar_python=args.sdar_python)
        return

    if args.stage == "f0":
        if args.f0_split != "pilot":
            raise PermissionError("Stage II-F0 calibration must run strictly on 'pilot' (dev_touched).")
        eff_models = models or ("dream", "llada")
        eff_datasets = datasets or ("coverageqa", "infinity_chat100")
        eff_seed = seeds[0] if seeds else 101
        eff_k = int(args.k_draws) if args.k_draws is not None else 2
        if args.dry_run:
            print(f"[DRY-RUN f0] models={eff_models} datasets={eff_datasets} split={args.f0_split} seed={eff_seed} k_draws={eff_k} max_items={args.max_items}")
            return
        _run_f0_replay(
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

    if args.stage == "f2":
        eff_models = models or ("dream", "llada")
        eff_datasets = datasets or ("coverageqa", "infinity_chat100")
        if args.policy_forks and args.rcd_eta not in (0.02, 0.05):
            parser.error("--policy-forks requires eta 0.02 or 0.05")
        eff_seed = seeds[0] if seeds else 303
        eff_k = int(args.k_draws) if args.k_draws is not None else 4
        if args.dry_run:
            print(f"[DRY-RUN f2] policy={args.policy_forks} eta={args.rcd_eta} models={eff_models} datasets={eff_datasets} split={args.f0_split} seed={eff_seed} k_draws={eff_k} max_items={args.max_items}")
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
            policy_eta=args.rcd_eta if args.policy_forks else None,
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
        max_items=args.max_items,
        main_python=args.main_python,
        sdar_python=args.sdar_python,
        protocol_path=args.protocol,
        models_dir=args.models_dir,
    )

    if args.dry_run:
        print(f"[DRY-RUN {args.stage}] Total planned tasks: {len(tasks)} -> out_root={out_root}")
        for i, t in enumerate(tasks, 1):
            done = is_task_complete(Path(t["out_dir"]), int(t["expected_items"]), expected_cfg=t.get("expected_cfg"))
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
