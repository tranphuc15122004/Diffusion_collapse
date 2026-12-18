#!/usr/bin/env python3
"""B200 DEV-only orchestrator for RCD v2 (DEV 0.1): Preflight, Smoke, F0, F2, Rollout Main (88) & Ablation (48).

Hard Governance:
- Strictly forbids `val_unseen`, `test_unseen`, `short_test`, and `full` splits (raises PermissionError).
- Keeps RCD v1 (`src/rcd_sampler.py`, `src/phase2f_replay.py`, `scripts/run_stage2f_b200.py`), M3 RAC(3,18),
  and RCD-05 completely untouched.
- Enforces strict resume validation checking config_hash, seed, steps, checkpoint, exact prompt IDs,
  exact K=8 draws per prompt, required sidecars, and rcd_v2_uncertified_steps == 0.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any, Sequence

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_utils import get_hardware_profile, load_protocol, resolve_model_spec
from src.rcd_v2_sampler import RCD_V2_VERSION, RCDv2Config, compute_rcd_v2_signals, select_rcd_v2_positions_batch, RCDv2TelemetryTracker
from src.rcd_sampler import build_binary_role_table, build_role_lookup_table

FORBIDDEN_SPLITS = frozenset({"val_unseen", "test_unseen", "short_test", "full"})
ALLOWED_DEV_SPLITS = frozenset({"pilot", "short_suite", "smoke10"})
ALLOWED_DEV_DATASETS = frozenset({"coverageqa", "infinity_chat100", "short_suite"})

MODELS: dict[str, tuple[str, str, str, str, int | None, str]] = {
    "dream": ("Dream-org/Dream-v0-Instruct-7B", "05334cb9faaf763692dcf9d8737c642be2b2a6ae", "Dream-v0-Instruct-7B", "dream", None, "4.57.6"),
    "llada": ("GSAI-ML/LLaDA-8B-Instruct", "08b83a6feb34df1a6011b80c3c00c7563e963b07", "LLaDA-8B-Instruct", "llada", None, "4.57.6"),
}

B200_DEFAULT_MODELS_DIR = Path("/workspace/storage-shared/nlp/users/phuctd8/models")

DEV_DATASET_CONFIG: dict[str, tuple[int, int, dict[str, int]]] = {
    "coverageqa": (64, 32, {"pilot": 30}),
    "infinity_chat100": (128, 64, {"pilot": 30}),
    "short_suite": (64, 32, {"short_suite": 24}),
}

FROZEN_M3_FLAGS: list[str] = [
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

V2_ARM_SPECS: dict[str, list[str]] = {
    # Primary v2 candidate (DEV 0.1 defaults)
    "rcd_v2": [
        "--alg", "strict_tpp",
        "--rcd-v2-enable",
        "--rcd-v2-tau", "0.15",
        "--rcd-v2-lam", "18.0",
        "--rcd-v2-beta", "8.0",
        "--rcd-v2-kappa", "0.75",
        "--rcd-v2-eps-a", "0.05",
        "--rcd-v2-eps-c", "0.15",
        "--rcd-v2-eps-r", "0.01",
        "--rcd-v2-gamma", "0.005",
        "--rcd-v2-score-mode", "g",
        "--rcd-v2-window-mode", "early_quarter",
        "--exclude-mask-logit",
    ],
    # Smoke coupled P control via disabled v2 switch
    "rcd_v2_disabled": [
        "--alg", "strict_tpp",
        "--rcd-v2-enable",
        "--rcd-v2-tau", "0.15",
        "--rcd-v2-lam", "18.0",
        "--rcd-v2-beta", "8.0",
        "--rcd-v2-kappa", "0.75",
        "--rcd-v2-eps-a", "0.05",
        "--rcd-v2-eps-c", "0.15",
        "--rcd-v2-eps-r", "0.01",
        "--rcd-v2-gamma", "0.005",
        "--rcd-v2-score-mode", "g",
        "--rcd-v2-window-mode", "early_quarter",
        "--rcd-v2-disable-intervention",
        "--exclude-mask-logit",
    ],
    # Reference P = CP15 + Risk18
    "a2_cp15_risk18": [
        "--alg", "strict_tpp",
        "--rcd-enable", "--rcd-tau", "0.15", "--rcd-lam", "18.0",
        "--rcd-eta", "0.0", "--rcd-floor-mode", "none",
        "--exclude-mask-logit",
    ],
    # Strict Det
    "b0_det": ["--alg", "strict_tpp", "--alg-temp", "0.0", "--exclude-mask-logit"],
    # Locked M3 incumbent
    "b2_m3_rac318": list(FROZEN_M3_FLAGS),
    # Historical v1 RCD-05 comparator
    "rcd05": [
        "--alg", "strict_tpp",
        "--rcd-enable", "--rcd-tau", "0.15", "--rcd-lam", "18.0",
        "--rcd-eta", "0.05", "--rcd-floor-mode", "squared",
        "--exclude-mask-logit",
    ],
    # Prior baseline PL15
    "b1_pl15": [
        "--alg", "strict_tpp",
        "--rac-enable", "--rac-prior", "pl15",
        "--rac-alpha", "0.0", "--rac-gamma", "0.0",
        "--rac-eta-h", "0.0", "--rac-risk-mode", "all",
        "--rac-u-mode", "visible", "--rac-interaction-mode", "joint",
        "--rac-kl-cap", "0.0", "--exclude-mask-logit",
    ],
    "egi": ["--alg", "egi", "--alg-temp", "0.0", "--exclude-mask-logit"],
    "tlc10": ["--alg", "tlc", "--tlc-tpos", "1.0", "--alg-temp", "0.0", "--exclude-mask-logit"],
    # 6 Priority Ablations (up to 48 cells)
    "rcd_v2_score_a": [
        "--alg", "strict_tpp",
        "--rcd-v2-enable",
        "--rcd-v2-score-mode", "a",
        "--rcd-v2-window-mode", "early_quarter",
        "--exclude-mask-logit",
    ],
    "rcd_v2_score_g2": [
        "--alg", "strict_tpp",
        "--rcd-v2-enable",
        "--rcd-v2-score-mode", "g2",
        "--rcd-v2-window-mode", "early_quarter",
        "--exclude-mask-logit",
    ],
    "rcd_v2_score_3draw": [
        "--alg", "strict_tpp",
        "--rcd-v2-enable",
        "--rcd-v2-score-mode", "three_draw",
        "--rcd-v2-window-mode", "early_quarter",
        "--exclude-mask-logit",
    ],
    "rcd_v2_step0": [
        "--alg", "strict_tpp",
        "--rcd-v2-enable",
        "--rcd-v2-score-mode", "g",
        "--rcd-v2-window-mode", "step0",
        "--exclude-mask-logit",
    ],
    "a1_cp15": [
        "--alg", "strict_tpp",
        "--rcd-enable", "--rcd-tau", "0.15", "--rcd-lam", "0.0",
        "--rcd-eta", "0.0", "--rcd-floor-mode", "none",
        "--exclude-mask-logit",
    ],
    "rcd_v2_no_exp": [
        "--alg", "strict_tpp",
        "--rcd-v2-enable",
        "--rcd-v2-lam", "0.0",
        "--rcd-v2-no-exposure-constraints",
        "--rcd-v2-score-mode", "g",
        "--rcd-v2-window-mode", "early_quarter",
        "--exclude-mask-logit",
    ],
}

DEV_CORE_ARMS: tuple[str, ...] = ("rcd_v2", "a2_cp15_risk18", "b0_det", "b2_m3_rac318", "rcd05")
DEV_SHORT_ARMS: tuple[str, ...] = ("rcd_v2", "a2_cp15_risk18", "b0_det", "b2_m3_rac318")
DEV_CONTROLS_BASE_ARMS: tuple[str, ...] = ("b1_pl15", "egi", "tlc10")
DEV_CONTROLS_QCTRL_ARMS: tuple[str, ...] = ("q_ctrl_v2",)
DEV_CONTROLS_ALL_ARMS: tuple[str, ...] = ("q_ctrl_v2", "b1_pl15", "egi", "tlc10")
DEV_MAIN_ALL_ARMS: tuple[str, ...] = DEV_CORE_ARMS + DEV_CONTROLS_ALL_ARMS

ABLATION_SIGNAL_ARMS: tuple[str, ...] = ("rcd_v2_score_a", "rcd_v2_score_g2", "rcd_v2_score_3draw")
ABLATION_TIMING_ARMS: tuple[str, ...] = ("rcd_v2_step0",)
ABLATION_2X2_ARMS: tuple[str, ...] = ("a1_cp15", "rcd_v2_no_exp")
DEV_ABLATION_ALL_ARMS: tuple[str, ...] = ABLATION_SIGNAL_ARMS + ABLATION_TIMING_ARMS + ABLATION_2X2_ARMS

DEFAULT_DEV_SEEDS: tuple[int, ...] = (101, 202)
ROLLOUT_STAGES: tuple[str, ...] = (
    "dev_core",
    "dev_short",
    "dev_controls_base",
    "dev_qctrl",
    "dev_controls",
    "dev_main",
    "ablation_signal",
    "ablation_timing",
    "ablation_2x2",
    "dev_ablation",
)


def validate_rcd_v2_dev_split(split_name: str) -> None:
    if split_name in FORBIDDEN_SPLITS:
        raise PermissionError(
            f"Forbidden split '{split_name}' blocked in RCD v2 DEV pipeline (DEV only; F3/test/Phase C closed)."
        )
    if split_name not in ALLOWED_DEV_SPLITS:
        raise ValueError(f"Unsupported DEV split '{split_name}'. Allowed: {sorted(ALLOWED_DEV_SPLITS)}")


def validate_rcd_v2_dev_datasets(datasets: tuple[str, ...]) -> None:
    for ds in datasets:
        if ds not in ALLOWED_DEV_DATASETS:
            raise PermissionError(f"Forbidden or unsupported dataset '{ds}' in RCD v2 DEV pipeline.")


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
        return str(local_dir), None
    return hf_id, hf_rev


def load_dev_split_items(root: Path, ds: str, split_name: str) -> list[dict[str, Any]]:
    """Load strictly DEV-allowlisted items (pilot=30/30, short_suite=24, smoke10)."""
    validate_rcd_v2_dev_split(split_name)
    from src.data_utils import load_frozen_dataset

    if split_name == "short_suite":
        short_path = root / "data" / "short_answer_suite.jsonl"
        return [json.loads(ln) for ln in short_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    manifest = json.loads((root / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    splits = manifest.get("splits", {})
    if split_name == "smoke10":
        keep_n = 4 if ds == "coverageqa" else 2
        keep = set(splits[ds]["dev_touched"])
        return load_frozen_dataset(ds, pilot_only=False, allowed_ids=keep, allow_test_unseen=False)[:keep_n]

    if ds not in splits or "dev_touched" not in splits[ds]:
        raise KeyError(f"Split manifest missing '{ds}.dev_touched'")
    keep = set(splits[ds]["dev_touched"])
    return load_frozen_dataset(ds, pilot_only=False, allowed_ids=keep, allow_test_unseen=False)


def _arg_val(arm_flags: list[str], flag: str, default: Any = None) -> Any:
    if flag in arm_flags:
        idx = arm_flags.index(flag)
        if idx + 1 < len(arm_flags):
            return arm_flags[idx + 1]
    return default


def build_expected_benchmark_config(
    *,
    arm: str,
    arm_flags: list[str],
    model_arg: str,
    revision_arg: str | None,
    arch: str,
    datasets_arg: list[str],
    split_name: str,
    k_draws: int,
    steps: int,
    max_new_tokens: int,
    seed: int,
    proto_path: Path,
    precision: str = "bf16",
    prompt_mode: str = "unified_fewshot",
    open_prompt_mode: str = "chat_template",
    batch_size_qa: int = 8,
    batch_size_open: int = 8,
) -> dict[str, Any]:
    """Compute the exact config_payload and config_hash produced by scripts/run_benchmark.py."""
    from scripts.run_benchmark import (
        compute_checkpoint_fingerprint,
        compute_file_sha256,
        compute_run_config_hash,
    )

    proto = load_protocol(proto_path)
    hw = get_hardware_profile(proto, precision=precision)
    precision_used = str(hw.get("precision", precision))
    top_p = float(proto["decoding"]["top_p"])
    alg_temp_val = _arg_val(arm_flags, "--alg-temp", None)
    alg_temp = float(alg_temp_val) if alg_temp_val is not None else float(proto["decoding"]["alg_temp"])
    alg = str(_arg_val(arm_flags, "--alg", "strict_tpp"))

    rcd_en = "--rcd-enable" in arm_flags
    rac_en = "--rac-enable" in arm_flags
    rcd_v2_en = "--rcd-v2-enable" in arm_flags
    exclude_mask = "--exclude-mask-logit" in arm_flags

    config_payload: dict[str, Any] = {
        "model": model_arg,
        "revision": revision_arg,
        "arch": arch,
        "precision": precision_used,
        "datasets": list(datasets_arg),
        "split": split_name,
        "k": int(k_draws),
        "alg": alg,
        "steps": int(steps),
        "steps_ratio": None,
        "max_new_tokens": int(max_new_tokens),
        "temperature": 0.6,
        "rank_temperature": 0.6,
        "rank_apply_top_p": False,
        "top_p": top_p,
        "alg_temp": alg_temp,
        "alg_temp_schedule": "constant",
        "preserve_stop_commitments": False,
        "sas_commit": False,
        "sas_early_frac": None,
        "sas_min_content": None,
        "sn_coe_mode": "none",
        "sn_coe_target_disp": None,
        "sn_coe_z_temp": None,
        "eos_suppress_frac": 0.0,
        "eoser_min_gamma": 1.0,
        "eoser_mode": "linear",
        "taps_sigma": 0.0,
        "use_ass_schedule": False,
        "forbid_stop_at_pos0": False,
        "block_length": None,
        "prompt_mode": prompt_mode,
        "open_prompt_mode": open_prompt_mode,
        "seed": int(seed),
    }

    if alg == "tlc":
        config_payload["tlc_tpos"] = float(_arg_val(arm_flags, "--tlc-tpos", 1.0))

    if rac_en:
        config_payload.update({
            "rac_enable": True,
            "rac_prior": str(_arg_val(arm_flags, "--rac-prior", "pl15")),
            "rac_alpha": float(_arg_val(arm_flags, "--rac-alpha", 0.0)),
            "rac_gamma": float(_arg_val(arm_flags, "--rac-gamma", 0.0)),
            "rac_eta_h": float(_arg_val(arm_flags, "--rac-eta-h", 0.0)),
            "rac_risk_mode": str(_arg_val(arm_flags, "--rac-risk-mode", "all")),
            "rac_u_mode": str(_arg_val(arm_flags, "--rac-u-mode", "visible")),
            "rac_interaction_mode": _arg_val(arm_flags, "--rac-interaction-mode", None),
            "rac_kl_cap": float(_arg_val(arm_flags, "--rac-kl-cap", 0.0)),
            "rac_early_window_frac": None,
        })

    if rcd_en:
        config_payload.update({
            "rcd_enable": True,
            "rcd_tau": float(_arg_val(arm_flags, "--rcd-tau", 0.15)),
            "rcd_lam": float(_arg_val(arm_flags, "--rcd-lam", 18.0)),
            "rcd_eta": float(_arg_val(arm_flags, "--rcd-eta", 0.02)),
            "rcd_floor_mode": str(_arg_val(arm_flags, "--rcd-floor-mode", "squared")),
            "rcd_neighbor_bit": ("--rcd-neighbor-bit" in arm_flags),
        })

    v2_cfg_obj: RCDv2Config | None = None
    if rcd_v2_en:
        v2_cfg_obj = RCDv2Config(
            tau=float(_arg_val(arm_flags, "--rcd-v2-tau", 0.15)),
            lam=float(_arg_val(arm_flags, "--rcd-v2-lam", 18.0)),
            beta=float(_arg_val(arm_flags, "--rcd-v2-beta", 8.0)),
            kappa=float(_arg_val(arm_flags, "--rcd-v2-kappa", 0.75)),
            eps_a=float(_arg_val(arm_flags, "--rcd-v2-eps-a", 0.05)),
            eps_c=float(_arg_val(arm_flags, "--rcd-v2-eps-c", 0.15)),
            eps_r=float(_arg_val(arm_flags, "--rcd-v2-eps-r", 0.01)),
            gamma=float(_arg_val(arm_flags, "--rcd-v2-gamma", 0.005)),
            score_mode=str(_arg_val(arm_flags, "--rcd-v2-score-mode", "g")),
            window_mode=str(_arg_val(arm_flags, "--rcd-v2-window-mode", "early_quarter")),
            enforce_exposure_constraints=("--rcd-v2-no-exposure-constraints" not in arm_flags),
            intervention_enable=("--rcd-v2-disable-intervention" not in arm_flags),
            dual_gap_tol=float(_arg_val(arm_flags, "--rcd-v2-dual-gap-tol", 1e-8)),
        )
        config_payload.update({
            "rcd_v2_enable": True,
            "rcd_v2_version": RCD_V2_VERSION,
            "rcd_v2_config_hash": v2_cfg_obj.config_hash(),
            "rcd_v2_config": v2_cfg_obj.to_dict(),
        })

    if exclude_mask:
        config_payload["exclude_mask_logit"] = True

    config_hash = compute_run_config_hash(config_payload)
    execution_manifest: dict[str, Any] = {
        "batch_size_qa": int(batch_size_qa),
        "batch_size_open": int(batch_size_open),
        "rng_scheme": "chunk_item_seed_v1",
        "stop_token_ids": list(int(x) for x in resolve_model_spec(model_arg, proto).get("stop_token_ids", (151643, 151645))),
        "protocol_sha256": compute_file_sha256(proto_path) if proto_path else None,
        "checkpoint_fingerprint": compute_checkpoint_fingerprint(model_arg, revision_arg),
    }
    execution_manifest["execution_hash"] = compute_run_config_hash(execution_manifest)
    return {
        "arm": arm,
        "config_payload": config_payload,
        "config_hash": config_hash,
        "execution_manifest": execution_manifest,
        "model": model_arg,
        "revision": revision_arg,
        "arch": arch,
        "precision": precision_used,
        "split": split_name,
        "k": int(k_draws),
        "seed": int(seed),
        "steps": int(steps),
        "max_new_tokens": int(max_new_tokens),
        "rcd_enable": bool(rcd_en),
        "rac_enable": bool(rac_en),
        "rcd_v2_enable": bool(rcd_v2_en),
        "rcd_v2_config_hash": v2_cfg_obj.config_hash() if v2_cfg_obj is not None else None,
        "rcd_v2_config": v2_cfg_obj.to_dict() if v2_cfg_obj is not None else None,
        "require_s2_sidecar": bool(rcd_en or rcd_v2_en or rac_en or alg == "tlc"),
    }


def _load_v2_qctrl_params(
    out_root: Path,
    fam: str,
    ds: str,
    expected_v2_hash: str,
    explicit_tau: float | None,
    explicit_lam: float | None,
    require_calibrated: bool,
) -> dict[str, Any]:
    """Load strictly per-model x task Q_ctrl calibration for RCD v2 (never reusing v1 or smoke)."""
    if explicit_tau is not None and explicit_lam is not None:
        return {"tau_prime": float(explicit_tau), "lam_prime": float(explicit_lam), "source": "explicit", "matching_pass": None}

    calib_p = out_root / "f0_replay" / "q_ctrl_v2_calibration.json"
    if calib_p.exists():
        obj = json.loads(calib_p.read_text(encoding="utf-8"))
        if require_calibrated:
            if obj.get("split") != "pilot" or bool(obj.get("is_smoke", False)):
                raise ValueError(
                    f"Refusing non-production Q_ctrl v2 calibration from {calib_p} "
                    f"(split={obj.get('split')}, is_smoke={obj.get('is_smoke')}). Run full pilot F0 first."
                )
            if obj.get("rcd_v2_config_hash") != expected_v2_hash:
                raise ValueError(
                    f"Q_ctrl v2 calibration hash mismatch in {calib_p}: "
                    f"{obj.get('rcd_v2_config_hash')} != expected {expected_v2_hash}"
                )
        entry = (obj.get("by_model_task") or {}).get(f"{fam}/{ds}")
        if entry is not None:
            return {
                "tau_prime": float(entry["tau_prime"]),
                "lam_prime": float(entry["lam_prime"]),
                "matching_pass": bool(entry.get("matching_pass", False)),
                "source": str(calib_p),
            }
    if require_calibrated:
        raise FileNotFoundError(
            f"Per-model x task Q_ctrl v2 calibration not found in {calib_p} for '{fam}/{ds}'. "
            "Run `--stage f0` on DEV pilot first."
        )
    return {"tau_prime": 0.15, "lam_prime": 18.0, "matching_pass": None, "source": "dry_run_placeholder"}


def inspect_v2_task_state(
    out_dir: Path,
    expected_ids: Sequence[str],
    *,
    expected_cfg: dict[str, Any] | None = None,
    k_draws: int = 8,
) -> dict[str, Any]:
    """Inspect a rollout cell strictly: check config_hash, IDs, K draws, sidecars, and uncertified==0."""
    pred_p = out_dir / "predictions.jsonl"
    meta_p = out_dir / "run_meta.json"
    cman_p = out_dir / "config_manifest.json"
    acc_p = out_dir / "acceptance_summary.json"
    s2_p = out_dir / "stage2_telemetry.json"

    has_any = any(p.exists() for p in (pred_p, meta_p, cman_p))
    if not has_any:
        return {"state": "fresh", "complete": False, "reason": "not_started", "n_preds": 0}

    exp_hash = expected_cfg.get("config_hash") if expected_cfg is not None else None
    exp_exec = (expected_cfg.get("execution_manifest") or {}) if expected_cfg is not None else {}
    cman: dict[str, Any] = {}
    if cman_p.exists() and exp_hash is not None:
        try:
            cman = json.loads(cman_p.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"state": "corrupt_mismatch", "complete": False, "reason": f"bad_config_manifest:{exc}", "n_preds": 0}
        if cman.get("config_hash") != exp_hash:
            return {
                "state": "corrupt_mismatch",
                "complete": False,
                "reason": f"config_manifest_hash_mismatch:{cman.get('config_hash')}!={exp_hash}",
                "n_preds": 0,
            }
        if exp_exec:
            cman_exec = cman.get("execution_manifest") or {}
            if cman_exec and cman_exec.get("execution_hash") != exp_exec.get("execution_hash"):
                return {
                    "state": "corrupt_mismatch",
                    "complete": False,
                    "reason": "config_manifest_execution_hash_mismatch",
                    "n_preds": 0,
                }

    if meta_p.exists() and expected_cfg is not None:
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"state": "corrupt_mismatch", "complete": False, "reason": f"bad_run_meta:{exc}", "n_preds": 0}
        if meta.get("config_hash") != exp_hash:
            return {
                "state": "corrupt_mismatch",
                "complete": False,
                "reason": f"run_meta_hash_mismatch:{meta.get('config_hash')}!={exp_hash}",
                "n_preds": 0,
            }
        exp_exec = expected_cfg.get("execution_manifest") or {}
        if exp_exec:
            cman_exec = (cman.get("execution_manifest") or {}) if cman_p.exists() else {}
            meta_exec = meta.get("execution_manifest") or {}
            if not cman_exec or not meta_exec:
                return {"state": "corrupt_mismatch", "complete": False, "reason": "missing_execution_manifest", "n_preds": 0}
            if cman_exec.get("execution_hash") != exp_exec.get("execution_hash") or meta_exec.get("execution_hash") != exp_exec.get("execution_hash"):
                return {"state": "corrupt_mismatch", "complete": False, "reason": "execution_manifest_hash_mismatch", "n_preds": 0}
        for key in ("seed", "steps", "max_new_tokens", "k", "split", "arch", "model", "precision"):
            if meta.get(key) != expected_cfg.get(key):
                return {"state": "corrupt_mismatch", "complete": False, "reason": f"meta_mismatch_{key}", "n_preds": 0}
        if bool(meta.get("rcd_v2_enable")) != bool(expected_cfg.get("rcd_v2_enable")):
            return {"state": "corrupt_mismatch", "complete": False, "reason": "meta_mismatch_rcd_v2_enable", "n_preds": 0}
        if expected_cfg.get("rcd_v2_enable") and meta.get("rcd_v2_config") != expected_cfg.get("rcd_v2_config"):
            return {"state": "corrupt_mismatch", "complete": False, "reason": "meta_mismatch_rcd_v2_config", "n_preds": 0}
    elif meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
    else:
        meta = {}

    seen_counts: dict[str, int] = {}
    draw_counts_ok = True
    bad_draw_reason = ""
    if pred_p.exists():
        try:
            for line in pred_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                rid = str(rec.get("id") or "")
                preds = rec.get("predictions")
                if not rid or not isinstance(preds, list) or len(preds) != int(k_draws):
                    draw_counts_ok = False
                    bad_draw_reason = f"bad_draws_{rid}_{len(preds) if isinstance(preds, list) else 'nonlist'}"
                    break
                seen_counts[rid] = seen_counts.get(rid, 0) + 1
                if seen_counts[rid] > 1:
                    draw_counts_ok = False
                    bad_draw_reason = f"duplicate_id_{rid}"
                    break
        except Exception as exc:
            return {"state": "corrupt_mismatch", "complete": False, "reason": f"bad_predictions_jsonl:{exc}", "n_preds": len(seen_counts)}

    if not draw_counts_ok:
        return {"state": "corrupt_mismatch", "complete": False, "reason": bad_draw_reason, "n_preds": len(seen_counts)}

    exp_set = set(str(x) for x in expected_ids)
    extra_ids = set(seen_counts) - exp_set
    if extra_ids:
        return {
            "state": "corrupt_mismatch",
            "complete": False,
            "reason": f"unexpected_prompt_ids:{sorted(extra_ids)[:3]}",
            "n_preds": len(seen_counts),
        }

    missing_ids = exp_set - set(seen_counts)
    if missing_ids or not meta_p.exists() or not cman_p.exists() or not acc_p.exists():
        miss_what = []
        if missing_ids:
            miss_what.append(f"missing_ids={len(missing_ids)}")
        if not meta_p.exists():
            miss_what.append("missing_run_meta")
        if not cman_p.exists():
            miss_what.append("missing_config_manifest")
        if not acc_p.exists():
            miss_what.append("missing_acceptance_summary")
        return {"state": "resumable", "complete": False, "reason": ",".join(miss_what), "n_preds": len(seen_counts)}

    try:
        acc_obj = json.loads(acc_p.read_text(encoding="utf-8"))
        if int(acc_obj.get("n_displacement_steps", acc_obj.get("n_steps", 0))) <= 0:
            return {"state": "corrupt_mismatch", "complete": False, "reason": "empty_acceptance_summary", "n_preds": len(seen_counts)}
    except Exception as exc:
        return {"state": "corrupt_mismatch", "complete": False, "reason": f"bad_acceptance_summary:{exc}", "n_preds": len(seen_counts)}

    if expected_cfg is not None:
        if meta.get("total_items") not in (None, len(expected_ids)) or len(seen_counts) != len(expected_ids):
            return {"state": "corrupt_mismatch", "complete": False, "reason": "total_items_mismatch", "n_preds": len(seen_counts)}
        mnfe = meta.get("mean_nfe")
        if mnfe is None or not math.isfinite(float(mnfe)) or float(mnfe) <= 0.0:
            return {"state": "corrupt_mismatch", "complete": False, "reason": "invalid_mean_nfe", "n_preds": len(seen_counts)}

    if expected_cfg is not None and expected_cfg.get("require_s2_sidecar"):
        if not s2_p.exists():
            return {"state": "resumable", "complete": False, "reason": "missing_stage2_telemetry", "n_preds": len(seen_counts)}
        try:
            s2 = json.loads(s2_p.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"state": "corrupt_mismatch", "complete": False, "reason": f"bad_stage2_telemetry:{exc}", "n_preds": len(seen_counts)}
        if int(s2.get("n_steps", 0)) <= 0:
            return {"state": "corrupt_mismatch", "complete": False, "reason": "empty_s2_steps", "n_preds": len(seen_counts)}
        if expected_cfg.get("rcd_v2_enable"):
            if s2.get("telemetry_type") != "rcd_v2":
                return {"state": "corrupt_mismatch", "complete": False, "reason": "bad_s2_telemetry_type", "n_preds": len(seen_counts)}
            if s2.get("rcd_v2_config_hash") != expected_cfg.get("rcd_v2_config_hash"):
                return {"state": "corrupt_mismatch", "complete": False, "reason": "s2_config_hash_mismatch", "n_preds": len(seen_counts)}
            if int(s2.get("rcd_v2_n_trajectories", -1)) != len(expected_ids) * int(k_draws):
                return {"state": "corrupt_mismatch", "complete": False, "reason": "s2_trajectory_count_mismatch", "n_preds": len(seen_counts)}
            if int(s2.get("rcd_v2_uncertified_steps", -1)) != 0:
                return {
                    "state": "corrupt_mismatch",
                    "complete": False,
                    "reason": f"uncertified_steps={s2.get('rcd_v2_uncertified_steps')}",
                    "n_preds": len(seen_counts),
                }

    return {"state": "complete", "complete": True, "reason": "ok", "n_preds": len(seen_counts)}


def validate_v2_task_complete(
    out_dir: Path,
    expected_ids: Sequence[str],
    *,
    expected_cfg: dict[str, Any] | None = None,
    k_draws: int = 8,
) -> tuple[bool, str]:
    info = inspect_v2_task_state(out_dir, expected_ids, expected_cfg=expected_cfg, k_draws=k_draws)
    return bool(info["complete"]), str(info["reason"])


def validate_f0_complete(
    out_root: Path,
    *,
    root: Path | None = None,
    models: tuple[str, ...] = ("dream", "llada"),
    datasets: tuple[str, ...] = ("coverageqa", "infinity_chat100"),
    seed: int = 101,
    k_draws: int | None = None,
    expected_config_hash: str | None = None,
    expected_checkpoint_fingerprints: dict[str, str] | None = None,
    expected_protocol_sha256: str | None = None,
    require_non_smoke: bool = True,
    archive_mode: bool = False,
) -> tuple[bool, str]:
    f0_dir = out_root / "f0_replay"
    calib_p = f0_dir / "q_ctrl_v2_calibration.json"
    if not calib_p.exists():
        return False, "missing_q_ctrl_v2_calibration"
    try:
        calib = json.loads(calib_p.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"bad_calib_json:{exc}"
    if require_non_smoke and (calib.get("split") != "pilot" or bool(calib.get("is_smoke", False))):
        return False, f"invalid_calib_split_or_smoke:split={calib.get('split')},is_smoke={calib.get('is_smoke')}"
    if int(calib.get("seed", -1)) != int(seed):
        return False, f"calib_seed_mismatch:{calib.get('seed')}!={seed}"
    if k_draws is not None and int(calib.get("k_draws", -1)) != int(k_draws):
        return False, f"calib_k_draws_mismatch:{calib.get('k_draws')}!={k_draws}"
    if int(calib.get("uncertified_steps", -1)) != 0:
        return False, f"calib_uncertified:{calib.get('uncertified_steps')}"
    if expected_config_hash and calib.get("rcd_v2_config_hash") != expected_config_hash:
        return False, "calib_config_hash_mismatch"
    if expected_protocol_sha256 and calib.get("protocol_sha256") != expected_protocol_sha256:
        return False, "calib_protocol_sha256_mismatch"

    manifest_entries: dict[str, Any] = {}
    man_p = f0_dir / "f0_cache_manifest.json"
    if man_p.exists():
        try:
            manifest_entries = dict(json.loads(man_p.read_text(encoding="utf-8")).get("entries") or {})
        except Exception as exc:
            return False, f"bad_f0_cache_manifest:{exc}"
    elif archive_mode:
        return False, "missing_f0_cache_manifest_in_archive_mode"

    from scripts.run_benchmark import compute_file_sha256

    for fam in models:
        for ds in datasets:
            if ds == "short_suite":
                continue
            rp = f0_dir / f"{fam}_{_dataset_tag(ds)}_s{seed}_v2_replay.json"
            cp = f0_dir / f"{fam}_{_dataset_tag(ds)}_s{seed}_v2_cache.pt"
            if not rp.exists():
                return False, f"missing_f0_replay_{fam}_{ds}"
            if (not archive_mode) and (not cp.exists()):
                return False, f"missing_f0_cache_{fam}_{ds}"
            try:
                obj = json.loads(rp.read_text(encoding="utf-8"))
            except Exception as exc:
                return False, f"bad_f0_json_{fam}_{ds}:{exc}"
            if expected_config_hash and obj.get("rcd_v2_config_hash") != expected_config_hash:
                return False, f"f0_hash_mismatch_{fam}_{ds}"
            if int(obj.get("seed", -1)) != int(seed):
                return False, f"f0_seed_mismatch_{fam}_{ds}"
            if k_draws is not None and int(obj.get("k_draws", -1)) != int(k_draws):
                return False, f"f0_k_draws_mismatch_{fam}_{ds}"
            if require_non_smoke and (obj.get("split") != "pilot" or bool(obj.get("is_smoke", False))):
                return False, f"f0_invalid_split_or_smoke_{fam}_{ds}"
            if int(obj.get("uncertified_steps", -1)) != 0:
                return False, f"f0_uncertified_{fam}_{ds}:{obj.get('uncertified_steps')}"

            det_diag = obj.get("det_pl15_diagnostics") or {}
            pp_diag = obj.get("p_prefix_theorem4") or {}
            if int(det_diag.get("n_row_steps", 0)) <= 0 or int(pp_diag.get("n_row_steps", 0)) <= 0:
                return False, f"f0_empty_steps_{fam}_{ds}"
            if int(pp_diag.get("n_trajectories", 0)) <= 0:
                return False, f"f0_empty_pp_trajs_{fam}_{ds}"
            det_phases = det_diag.get("by_phase") or {}
            if any(int((det_phases.get(ph) or {}).get("n_steps", 0)) <= 0 for ph in ("early", "mid", "late")):
                return False, f"f0_missing_phase_{fam}_{ds}"

            prov = obj.get("calib_provenance") or {}
            ref_counts = prov.get("ref_policy_counts") or {}
            if int(ref_counts.get("strict_det", 0)) <= 0 or int(ref_counts.get("strict_pl15", 0)) <= 0:
                return False, f"f0_missing_calib_ref_policy_{fam}_{ds}"

            src_pids = obj.get("source_prompt_ids")
            if not isinstance(src_pids, list) or not src_pids:
                return False, f"f0_missing_source_prompt_ids_{fam}_{ds}"
            if root is not None:
                exp_pids = {str(it["id"]) for it in load_dev_split_items(root, ds, "pilot")}
                if set(str(x) for x in src_pids) != exp_pids:
                    return False, f"f0_source_prompt_ids_mismatch_{fam}_{ds}"

            if expected_checkpoint_fingerprints and fam in expected_checkpoint_fingerprints:
                if obj.get("checkpoint_fingerprint") != expected_checkpoint_fingerprints[fam]:
                    return False, f"f0_checkpoint_mismatch_{fam}_{ds}"
            if expected_protocol_sha256 and obj.get("protocol_sha256") != expected_protocol_sha256:
                return False, f"f0_protocol_mismatch_{fam}_{ds}"
            calib_rhash = (calib.get("role_table_hashes") or {}).get(fam)
            if calib_rhash and obj.get("role_table_hash") != calib_rhash:
                return False, f"f0_role_hash_mismatch_{fam}_{ds}"

            mt = (calib.get("by_model_task") or {}).get(f"{fam}/{ds}")
            if not isinstance(mt, dict) or int(mt.get("n_states", 0)) <= 0:
                return False, f"missing_calib_{fam}/{ds}"
            req_num = ("tau_prime", "lam_prime", "target_kl", "achieved_kl", "target_rbar", "achieved_rbar")
            if any(mt.get(rk) is None or not math.isfinite(float(mt[rk])) for rk in req_num):
                return False, f"nonfinite_calib_{fam}/{ds}"
            kl_tol = max(0.10 * abs(float(mt["target_kl"])), 0.001)
            r_tol = max(0.10 * abs(float(mt["target_rbar"])), 1e-5)
            recomp_pass = (
                abs(float(mt["achieved_kl"]) - float(mt["target_kl"])) <= kl_tol
                and abs(float(mt["achieved_rbar"]) - float(mt["target_rbar"])) <= r_tol
            )
            if bool(mt.get("matching_pass")) != recomp_pass:
                return False, f"calib_matching_flag_inconsistent_{fam}/{ds}"

            exp_sha = obj.get("cache_sha256")
            exp_n_states = obj.get("cache_n_states")
            if not archive_mode:
                actual_sha = compute_file_sha256(cp)
                if exp_sha and actual_sha != exp_sha:
                    return False, f"f0_cache_sha256_mismatch_{fam}_{ds}"
                try:
                    cp_obj = torch.load(cp, map_location="cpu", weights_only=False)
                except Exception as exc:
                    return False, f"f0_bad_pt_cache_{fam}_{ds}:{exc}"
                if not isinstance(cp_obj, dict) or not isinstance(cp_obj.get("states"), list) or int(cp_obj.get("n_states", -1)) != len(cp_obj["states"]) or len(cp_obj["states"]) <= 0:
                    return False, f"f0_corrupt_pt_states_{fam}_{ds}"
                if expected_config_hash and cp_obj.get("config_hash") != expected_config_hash:
                    return False, f"f0_pt_config_hash_mismatch_{fam}_{ds}"
                if exp_n_states is not None and len(cp_obj["states"]) != int(exp_n_states):
                    return False, f"f0_pt_n_states_mismatch_{fam}_{ds}"
                if cp_obj.get("role_table_hash") != obj.get("role_table_hash"):
                    return False, f"f0_pt_role_hash_mismatch_{fam}_{ds}"
                if list(cp_obj.get("source_prompt_ids") or []) != list(src_pids):
                    return False, f"f0_pt_source_ids_mismatch_{fam}_{ds}"
            else:
                me = manifest_entries.get(f"{fam}/{ds}")
                if not isinstance(me, dict):
                    return False, f"f0_missing_manifest_entry_{fam}_{ds}"
                if exp_sha and me.get("cache_sha256") != exp_sha:
                    return False, f"f0_manifest_sha256_mismatch_{fam}_{ds}"
                if int(me.get("n_states", 0)) <= 0 or (exp_n_states is not None and int(me["n_states"]) != int(exp_n_states)):
                    return False, f"f0_manifest_n_states_mismatch_{fam}_{ds}"
                if expected_config_hash and me.get("config_hash") != expected_config_hash:
                    return False, f"f0_manifest_config_hash_mismatch_{fam}_{ds}"
                if list(me.get("source_prompt_ids") or []) != list(src_pids):
                    return False, f"f0_manifest_source_ids_mismatch_{fam}_{ds}"

    return True, "ok"


def validate_f2_complete(
    out_root: Path,
    *,
    root: Path | None = None,
    models: tuple[str, ...] = ("dream", "llada"),
    seed: int = 303,
    k_draws: int = 8,
    expected_config_hash: str | None = None,
    expected_checkpoint_fingerprints: dict[str, str] | None = None,
    expected_protocol_sha256: str | None = None,
    require_non_smoke: bool = True,
) -> tuple[bool, str]:
    f2_dir = out_root / "f2_forks"
    for fam in models:
        fp = f2_dir / f"{fam}_covqa_v2_s{seed}_forks.json"
        if not fp.exists():
            return False, f"missing_f2_{fam}"
        try:
            obj = json.loads(fp.read_text(encoding="utf-8"))
        except Exception as exc:
            return False, f"bad_f2_json_{fam}:{exc}"
        if obj.get("prefix_mode") != "strict_det":
            return False, f"f2_bad_prefix_mode_{fam}:{obj.get('prefix_mode')}"
        if int(obj.get("steps", 0)) != 32 or int(obj.get("max_new_tokens", 0)) != 64:
            return False, f"f2_bad_schedule_{fam}"
        if require_non_smoke and (
            obj.get("split") != "pilot"
            or bool(obj.get("is_smoke", False))
            or int(obj.get("n_prompts_total", 0)) != 30
        ):
            return False, f"invalid_f2_split_or_smoke_{fam}"
        if int(obj.get("k_draws", 0)) != int(k_draws) or int(obj.get("seed", -1)) != int(seed):
            return False, f"f2_meta_mismatch_{fam}"
        if expected_config_hash and obj.get("rcd_v2_config_hash") != expected_config_hash:
            return False, f"f2_hash_mismatch_{fam}"
        if expected_checkpoint_fingerprints and fam in expected_checkpoint_fingerprints:
            if obj.get("checkpoint_fingerprint") != expected_checkpoint_fingerprints[fam]:
                return False, f"f2_checkpoint_mismatch_{fam}"
        if expected_protocol_sha256 and obj.get("protocol_sha256") != expected_protocol_sha256:
            return False, f"f2_protocol_mismatch_{fam}"
        if int(obj.get("uncertified_probe_steps", 0)) != 0 or int(obj.get("uncertified_arm_a_steps", 0)) != 0:
            return False, f"f2_uncertified_{fam}"

        forks = obj.get("forks")
        inelig = obj.get("ineligible_prompts")
        if not isinstance(forks, list) or not isinstance(inelig, list):
            return False, f"f2_bad_lists_{fam}"
        elig_draws: dict[str, set[int]] = defaultdict(set)
        elig_counts: dict[str, int] = defaultdict(int)
        for row in forks:
            pid = str(row.get("prompt_id") or "")
            if not pid or row.get("prefix_mode") != "strict_det":
                return False, f"f2_bad_fork_row_{fam}"
            d_i = int(row.get("draw", -1))
            elig_draws[pid].add(d_i)
            elig_counts[pid] += 1
        inelig_ids = {str(x.get("prompt_id") or "") for x in inelig}
        if "" in inelig_ids or len(inelig_ids) != len(inelig):
            return False, f"f2_bad_ineligible_list_{fam}"
        if not set(elig_draws).isdisjoint(inelig_ids):
            return False, f"f2_overlapping_partition_{fam}"
        all_partition_ids = set(elig_draws) | inelig_ids
        if len(all_partition_ids) != int(obj.get("n_prompts_total", -1)):
            return False, f"f2_partition_count_mismatch_{fam}"
        if require_non_smoke and len(all_partition_ids) != 30:
            return False, f"f2_partition_not_30_{fam}"
        if root is not None and require_non_smoke:
            exp_cov_ids = {str(it["id"]) for it in load_dev_split_items(root, "coverageqa", "pilot")}
            if all_partition_ids != exp_cov_ids:
                return False, f"f2_covqa_ids_mismatch_{fam}"
            src_ids = {str(x) for x in (obj.get("source_prompt_ids") or [])}
            if src_ids and src_ids != exp_cov_ids:
                return False, f"f2_source_ids_mismatch_{fam}"
        for pid, dset in elig_draws.items():
            if elig_counts[pid] != int(k_draws) or dset != set(range(int(k_draws))):
                return False, f"f2_incomplete_draws_{fam}_{pid}"

        neg_ctrl = obj.get("negative_control") or {}
        if int(neg_ctrl.get("n_pairs", -1)) != len(forks) or not bool(neg_ctrl.get("all_exact_match", False)):
            return False, f"f2_neg_ctrl_failed_{fam}"
    return True, "ok"


def _resolve_arms_and_datasets_for_stage(
    stage: str,
    models: tuple[str, ...] | None,
    datasets: tuple[str, ...] | None,
    arms: tuple[str, ...] | None,
    seeds: tuple[int, ...] | None,
) -> list[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[int, ...]]]:
    """Return list of (group_tag, models, datasets, arms, seeds) cleanly partitioned with zero overlap."""
    eff_models = models or ("dream", "llada")
    eff_seeds = seeds or DEFAULT_DEV_SEEDS

    if stage == "dev_core":
        groups = [("dev_core", eff_models, datasets or ("coverageqa", "infinity_chat100"), arms or DEV_CORE_ARMS, eff_seeds)]
    elif stage == "dev_short":
        groups = [("dev_short", eff_models, datasets or ("short_suite",), arms or DEV_SHORT_ARMS, eff_seeds)]
    elif stage == "dev_controls_base":
        groups = [("dev_controls_base", eff_models, datasets or ("coverageqa", "infinity_chat100"), arms or DEV_CONTROLS_BASE_ARMS, eff_seeds)]
    elif stage == "dev_qctrl":
        groups = [("dev_qctrl", eff_models, datasets or ("coverageqa", "infinity_chat100"), arms or DEV_CONTROLS_QCTRL_ARMS, eff_seeds)]
    elif stage == "dev_controls":
        groups = [
            ("dev_controls_base", eff_models, datasets or ("coverageqa", "infinity_chat100"), arms or DEV_CONTROLS_BASE_ARMS, eff_seeds),
            ("dev_qctrl", eff_models, datasets or ("coverageqa", "infinity_chat100"), arms or DEV_CONTROLS_QCTRL_ARMS, eff_seeds),
        ]
    elif stage == "dev_main":
        if arms is not None or datasets is not None:
            ds_use = datasets or ("coverageqa", "infinity_chat100", "short_suite")
            groups = []
            main_ds = tuple(d for d in ds_use if d in ("coverageqa", "infinity_chat100"))
            if main_ds:
                m_arms = tuple(a for a in (arms or DEV_MAIN_ALL_ARMS) if a in DEV_MAIN_ALL_ARMS)
                if m_arms:
                    groups.append(("dev_main", eff_models, main_ds, m_arms, eff_seeds))
            if "short_suite" in ds_use:
                s_arms = tuple(a for a in (arms or DEV_SHORT_ARMS) if a in DEV_SHORT_ARMS)
                if s_arms:
                    groups.append(("dev_short", eff_models, ("short_suite",), s_arms, eff_seeds))
        else:
            groups = [
                ("dev_core", eff_models, ("coverageqa", "infinity_chat100"), DEV_CORE_ARMS, eff_seeds),
                ("dev_short", eff_models, ("short_suite",), DEV_SHORT_ARMS, eff_seeds),
                ("dev_controls_base", eff_models, ("coverageqa", "infinity_chat100"), DEV_CONTROLS_BASE_ARMS, eff_seeds),
                ("dev_qctrl", eff_models, ("coverageqa", "infinity_chat100"), DEV_CONTROLS_QCTRL_ARMS, eff_seeds),
            ]
    elif stage == "ablation_signal":
        groups = [("ablation_signal", eff_models, datasets or ("coverageqa", "infinity_chat100"), arms or ABLATION_SIGNAL_ARMS, eff_seeds)]
    elif stage == "ablation_timing":
        groups = [("ablation_timing", eff_models, datasets or ("coverageqa", "infinity_chat100"), arms or ABLATION_TIMING_ARMS, eff_seeds)]
    elif stage == "ablation_2x2":
        groups = [("ablation_2x2", eff_models, datasets or ("coverageqa", "infinity_chat100"), arms or ABLATION_2X2_ARMS, eff_seeds)]
    elif stage == "dev_ablation":
        groups = [
            ("ablation_signal", eff_models, datasets or ("coverageqa", "infinity_chat100"), arms or ABLATION_SIGNAL_ARMS, eff_seeds),
            ("ablation_timing", eff_models, datasets or ("coverageqa", "infinity_chat100"), arms or ABLATION_TIMING_ARMS, eff_seeds),
            ("ablation_2x2", eff_models, datasets or ("coverageqa", "infinity_chat100"), arms or ABLATION_2X2_ARMS, eff_seeds),
        ]
    else:
        raise ValueError(f"Unsupported rollout stage '{stage}'")

    for _gtag, _ms, ds_g, _as, _ss in groups:
        validate_rcd_v2_dev_datasets(ds_g)
    return groups


def build_rcd_v2_tasks(
    *,
    root: Path,
    out_root: Path,
    stage: str,
    models: tuple[str, ...] | None = None,
    datasets: tuple[str, ...] | None = None,
    arms: tuple[str, ...] | None = None,
    seeds: tuple[int, ...] | None = None,
    k_draws: int = 8,
    require_qctrl_calib: bool = True,
    qctrl_tau: float | None = None,
    qctrl_lam: float | None = None,
    batch_size_qa: int = 8,
    batch_size_open: int = 8,
    max_items: int | None = None,
    main_python: str | None = None,
    protocol_path: Path | None = None,
    models_dir: Path = B200_DEFAULT_MODELS_DIR,
) -> list[dict[str, Any]]:
    """Build deterministic, deduplicated DEV rollout task specifications."""
    proto_p = _resolve_protocol_path(root, protocol_path)
    py_main = _resolve_python_exe(
        main_python,
        Path("/workspace/storage-shared/nlp/users/phuctd8/temp/diffu_venv/bin/python"),
    )
    default_v2_hash = RCDv2Config().config_hash()
    groups = _resolve_arms_and_datasets_for_stage(stage, models, datasets, arms, seeds)

    items_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
    tasks: list[dict[str, Any]] = []
    seen_out_dirs: set[str] = set()

    for group_tag, grp_models, grp_datasets, grp_arms, grp_seeds in groups:
        for seed in grp_seeds:
            for fam in grp_models:
                if fam not in MODELS:
                    raise ValueError(f"Unknown model family '{fam}'")
                _hf_id, _rev, _local, arch, _blk, _tf = MODELS[fam]
                model_arg, rev_arg = _resolve_model_arg(fam, proto_p, models_dir=models_dir)

                for ds in grp_datasets:
                    max_new, base_steps, _ = DEV_DATASET_CONFIG[ds]
                    split_name = "short_suite" if ds == "short_suite" else "pilot"
                    validate_rcd_v2_dev_split(split_name)

                    if (ds, split_name) not in items_cache:
                        items_cache[(ds, split_name)] = load_dev_split_items(root, ds, split_name)
                    ds_items = items_cache[(ds, split_name)]
                    if max_items is not None:
                        ds_items = ds_items[: int(max_items)]
                    expected_ids = [str(it["id"]) for it in ds_items]
                    datasets_cli = "coverageqa" if ds == "short_suite" else ds

                    for arm in grp_arms:
                        qctrl_info: dict[str, Any] | None = None
                        if arm == "q_ctrl_v2":
                            qctrl_info = _load_v2_qctrl_params(
                                out_root=out_root,
                                fam=fam,
                                ds=ds,
                                expected_v2_hash=default_v2_hash,
                                explicit_tau=qctrl_tau,
                                explicit_lam=qctrl_lam,
                                require_calibrated=require_qctrl_calib,
                            )
                            arm_flags = [
                                "--alg", "strict_tpp",
                                "--rcd-enable",
                                "--rcd-tau", f"{qctrl_info['tau_prime']:.6f}",
                                "--rcd-lam", f"{qctrl_info['lam_prime']:.6f}",
                                "--rcd-eta", "0.0",
                                "--rcd-floor-mode", "none",
                                "--exclude-mask-logit",
                            ]
                        elif arm in V2_ARM_SPECS:
                            arm_flags = list(V2_ARM_SPECS[arm])
                        else:
                            raise ValueError(f"Unknown RCD v2 arm '{arm}'")

                        run_name = f"{fam}_{_dataset_tag(ds)}_{arm}_s{seed}"
                        out_dir = out_root / "rollout" / run_name
                        out_key = str(out_dir)
                        if out_key in seen_out_dirs:
                            continue
                        seen_out_dirs.add(out_key)

                        cmd = [
                            py_main, "-u", str(root / "scripts" / "run_benchmark.py"),
                            "--protocol", str(proto_p),
                            "--model", model_arg,
                        ]
                        if rev_arg:
                            cmd.extend(["--revision", rev_arg])
                        cmd.extend([
                            "--arch", arch,
                            "--precision", "bf16",
                            "--datasets", datasets_cli,
                            "--split", split_name,
                            "--k", str(int(k_draws)),
                            "--steps", str(base_steps),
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
                        if max_items is not None:
                            cmd.extend(["--max-items", str(int(max_items))])

                        exp_cfg = build_expected_benchmark_config(
                            arm=arm,
                            arm_flags=arm_flags,
                            model_arg=model_arg,
                            revision_arg=rev_arg,
                            arch=arch,
                            datasets_arg=[datasets_cli],
                            split_name=split_name,
                            k_draws=int(k_draws),
                            steps=base_steps,
                            max_new_tokens=max_new,
                            seed=seed,
                            proto_path=proto_p,
                            batch_size_qa=batch_size_qa,
                            batch_size_open=batch_size_open,
                        )

                        tasks.append({
                            "label": f"{group_tag}/{fam}/{_dataset_tag(ds)}/{arm}/s{seed}",
                            "group_tag": group_tag,
                            "family": fam,
                            "dataset": ds,
                            "split": split_name,
                            "arm": arm,
                            "steps": base_steps,
                            "max_new_tokens": max_new,
                            "seed": seed,
                            "k_draws": int(k_draws),
                            "expected_items": len(expected_ids),
                            "expected_ids": expected_ids,
                            "expected_cfg": exp_cfg,
                            "qctrl_info": qctrl_info,
                            "out_dir": str(out_dir),
                            "cmd": cmd,
                        })
    return tasks


def execute_v2_tasks(
    tasks: list[dict[str, Any]],
    *,
    root: Path,
    out_root: Path,
    stage: str,
    workers: int = 1,
    retries: int = 1,
    task_timeout_sec: float = 0.0,
    continue_on_error: bool = True,
) -> list[dict[str, Any]]:
    """Run pending rollout tasks with strict pre/post validation, 1 retry, and error isolation."""
    roll_dir = out_root / "rollout"
    roll_dir.mkdir(parents=True, exist_ok=True)
    timing_path = roll_dir / f"timing_{stage}.json"

    if workers > 1 and torch.cuda.is_available() and torch.cuda.device_count() < workers:
        raise RuntimeError(
            f"Requested workers={workers} on {torch.cuda.device_count()} GPU(s); keep --workers 1 on shared B200."
        )

    records: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    fatal_corrupt = 0

    for t in tasks:
        od = Path(t["out_dir"])
        st = inspect_v2_task_state(
            od,
            t["expected_ids"],
            expected_cfg=t["expected_cfg"],
            k_draws=int(t["k_draws"]),
        )
        if st["state"] == "complete":
            print(f"[SKIP] {t['label']} validated ({t['expected_items']} items, K={t['k_draws']})", flush=True)
            records.append({
                "label": t["label"],
                "status": "skipped",
                "reason": "validated_complete",
                "elapsed_sec": 0.0,
                "out_dir": str(od),
            })
        elif st["state"] == "corrupt_mismatch":
            print(f"[ERROR-MISMATCH] {t['label']} corrupted/mismatched existing dir ({st['reason']})", flush=True)
            fatal_corrupt += 1
            records.append({
                "label": t["label"],
                "status": "failed_mismatch",
                "reason": st["reason"],
                "elapsed_sec": 0.0,
                "out_dir": str(od),
            })
        else:
            if st["state"] == "resumable":
                print(f"[RESUME] {t['label']} ({st['n_preds']}/{t['expected_items']} items; {st['reason']})", flush=True)
            pending.append(t)

    print(
        f"[PLAN {stage}] Total={len(tasks)} | Skipped={sum(1 for r in records if r['status']=='skipped')} "
        f"| CorruptMismatch={fatal_corrupt} | Pending={len(pending)} | Workers={workers}",
        flush=True,
    )

    if not pending:
        timing_path.write_text(json.dumps({"stage": stage, "tasks": records}, indent=2) + "\n", encoding="utf-8")
        if fatal_corrupt > 0:
            raise RuntimeError(f"Stage '{stage}' stopped/failed due to {fatal_corrupt} corrupted or config-mismatched cell(s).")
        return records

    visible_gpus = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]

    def _run_single(idx: int, task: dict[str, Any]) -> dict[str, Any]:
        od = Path(task["out_dir"])
        env = dict(os.environ)
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        if workers > 1 and visible_gpus:
            env["CUDA_VISIBLE_DEVICES"] = visible_gpus[idx % len(visible_gpus)]

        last_rc = -1
        last_reason = ""
        t_start = time.perf_counter()
        timeout_arg = float(task_timeout_sec) if task_timeout_sec and task_timeout_sec > 0.0 else None

        for attempt in range(1, max(1, int(retries) + 1) + 1):
            print(f"[START {idx + 1}/{len(pending)} attempt={attempt}] {task['label']}", flush=True)
            try:
                proc = subprocess.run(task["cmd"], cwd=str(root), env=env, timeout=timeout_arg)
                last_rc = int(proc.returncode)
            except subprocess.TimeoutExpired:
                last_rc = 124
                last_reason = f"timeout_{timeout_arg}s"
            else:
                if last_rc == 0:
                    ok_val, val_reason = validate_v2_task_complete(
                        od,
                        task["expected_ids"],
                        expected_cfg=task["expected_cfg"],
                        k_draws=int(task["k_draws"]),
                    )
                    if ok_val:
                        dt = round(time.perf_counter() - t_start, 2)
                        print(f"[DONE {task['label']}] elapsed={dt:.1f}s", flush=True)
                        return {
                            "label": task["label"],
                            "status": "ok",
                            "reason": "ok",
                            "attempt": attempt,
                            "elapsed_sec": dt,
                            "out_dir": str(od),
                        }
                    last_rc = 1
                    last_reason = f"post_validation_failed:{val_reason}"
                    # Post-validation failure on uncertified/corrupt output should not silently retry corrupted mix
                    if "mismatch" in val_reason or "uncertified" in val_reason:
                        break
                else:
                    last_reason = f"rc_{last_rc}"

            if attempt <= int(retries):
                print(f"[RETRY {task['label']}] attempt={attempt} failed ({last_reason}), sleeping 10s", flush=True)
                time.sleep(10.0)

        dt = round(time.perf_counter() - t_start, 2)
        print(f"[FAIL {task['label']}] reason={last_reason} elapsed={dt:.1f}s", flush=True)
        return {
            "label": task["label"],
            "status": f"failed_{last_reason}",
            "reason": last_reason,
            "returncode": last_rc,
            "elapsed_sec": dt,
            "out_dir": str(od),
        }

    if workers <= 1:
        for i, t in enumerate(pending):
            rec = _run_single(i, t)
            records.append(rec)
            timing_path.write_text(json.dumps({"stage": stage, "tasks": records}, indent=2) + "\n", encoding="utf-8")
            if rec["status"] != "ok" and not continue_on_error:
                raise RuntimeError(f"Task {t['label']} failed ({rec['reason']})")
    else:
        with ThreadPoolExecutor(max_workers=int(workers)) as ex:
            futs = [ex.submit(_run_single, i, t) for i, t in enumerate(pending)]
            for fut in as_completed(futs):
                rec = fut.result()
                records.append(rec)
                timing_path.write_text(json.dumps({"stage": stage, "tasks": records}, indent=2) + "\n", encoding="utf-8")
                if rec["status"] != "ok" and not continue_on_error:
                    for f in futs:
                        f.cancel()
                    raise RuntimeError(f"Task {rec['label']} failed ({rec['reason']})")

    n_fail = sum(1 for r in records if r["status"] not in ("ok", "skipped"))
    if n_fail > 0 or fatal_corrupt > 0:
        raise RuntimeError(f"Stage '{stage}' finished with {n_fail + fatal_corrupt} failed task(s). See {timing_path}")
    return records


def _run_v2_f0_replay(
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
    is_smoke: bool = False,
) -> dict[str, Any]:
    """Run F0 chronological replay (Det/PL15 + separate CP15+Risk18) & per-model x task Q_ctrl fit."""
    validate_rcd_v2_dev_split(split_name)
    if not is_smoke and split_name != "pilot":
        raise PermissionError("Production F0 v2 replay/calibration must run strictly on 'pilot' (DEV).")
    validate_rcd_v2_dev_datasets(datasets)

    from scripts.run_benchmark import compute_checkpoint_fingerprint, compute_file_sha256, compute_item_seed
    from src.data_utils import format_prompt
    from src.llada_sampler import compute_rank_distribution_probs, get_num_transfer_tokens
    from src.model_loader import load_model_and_tokenizer, unload_model
    from src.rcd_v2_replay import (
        CALIB_REF_POLICIES,
        P_REF_POLICY,
        RCDv2ReplayAccumulator,
        calibrate_rcd_v2_qctrl,
        compute_v2_step_budget,
    )

    proto_p = _resolve_protocol_path(root, protocol_path)
    proto = load_protocol(str(proto_p))
    proto_sha = compute_file_sha256(proto_p)
    f0_dir = out_root / "f0_replay"
    f0_dir.mkdir(parents=True, exist_ok=True)
    v2_cfg = RCDv2Config()

    # Step 1: Microbenchmark RCD v2 batched solver vs P baseline
    dev_bench = "cuda" if torch.cuda.is_available() else "cpu"
    v_len = 256 if (max_items is not None or is_smoke) else 152064
    bench_results: list[dict[str, Any]] = []
    for m_len, k_tok in ((64, 2), (128, 2)):
        bsz = 8
        g = torch.Generator(device="cpu").manual_seed(42)
        m_p = torch.rand((bsz, m_len), generator=g).clamp(0.05, 0.95).to(dev_bench)
        lg_syn = torch.randn((bsz, m_len, v_len), generator=g).to(dev_bench)
        lg_syn[:, :, 10] = -torch.inf
        sp = torch.softmax(lg_syn, dim=-1)
        gt = torch.full((bsz, m_len), 10, dtype=torch.long, device=dev_bench)
        gm = torch.ones((bsz, m_len), dtype=torch.bool, device=dev_bench)
        rt = build_binary_role_table(v_len, stop_token_ids=(1, 2), mask_token_id=10, device=dev_bench)
        for _ in range(2):
            select_rcd_v2_positions_batch(
                max_prob=m_p, sample_probs=sp, gen_tokens=gt, gen_mask=gm, role_table=rt,
                k_per_row=k_tok, step_idx=0, total_steps=32, config=v2_cfg,
            )
        if dev_bench == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(8):
            select_rcd_v2_positions_batch(
                max_prob=m_p, sample_probs=sp, gen_tokens=gt, gen_mask=gm, role_table=rt,
                k_per_row=k_tok, step_idx=0, total_steps=32, config=v2_cfg,
            )
        if dev_bench == "cuda":
            torch.cuda.synchronize()
        v2_ms = (time.perf_counter() - t0) * 125.0

        p_only_cfg = RCDv2Config(intervention_enable=False)
        t1 = time.perf_counter()
        for _ in range(8):
            select_rcd_v2_positions_batch(
                max_prob=m_p, sample_probs=sp, gen_tokens=gt, gen_mask=gm, role_table=rt,
                k_per_row=k_tok, step_idx=0, total_steps=32, config=p_only_cfg,
            )
        if dev_bench == "cuda":
            torch.cuda.synchronize()
        p_ms = (time.perf_counter() - t1) * 125.0
        bench_results.append({
            "M": m_len, "k": k_tok, "bsz": bsz, "vocab": v_len, "device": dev_bench,
            "rcd_v2_ms_per_step": round(v2_ms, 3), "p_only_ms_per_step": round(p_ms, 3),
        })
    (f0_dir / "wallclock_benchmark_v2.json").write_text(json.dumps(bench_results, indent=2) + "\n", encoding="utf-8")

    by_model_task: dict[str, Any] = {}
    by_family_pooled: dict[str, Any] = {}
    role_hashes: dict[str, str] = {}
    ckpt_fingerprints: dict[str, str] = {}
    cache_manifest_entries: dict[str, Any] = {}
    tot_uncertified = 0
    ref_policies = (*CALIB_REF_POLICIES, P_REF_POLICY)
    p_only_cfg = RCDv2Config(intervention_enable=False)

    for fam in models:
        _hf_id, _rev, _local, arch, _blk, _tf = MODELS[fam]
        model_arg, rev_arg = _resolve_model_arg(fam, proto_p, models_dir=models_dir)
        ckpt_fp = compute_checkpoint_fingerprint(model_arg, rev_arg)
        mspec = resolve_model_spec(model_arg, proto)
        mask_id = int(mspec["mask_token_id"])
        stop_ids = tuple(int(x) for x in mspec["stop_token_ids"])
        shift_logits = bool(mspec.get("shift_logits", arch == "dream"))

        model, tok = load_model_and_tokenizer(
            model_arg, proto, is_diffusion=True, precision="bf16", revision=rev_arg, block_diffusion=False,
        )
        vocab_sz = int(getattr(model.config, "vocab_size", len(tok)))
        role_tbl = build_role_lookup_table(tok, vocab_sz, stop_ids, mask_token_id=mask_id, device=model.device)
        role_hashes[fam] = str(role_tbl.audit_meta.get("role_table_hash", ""))

        ds_retained: dict[str, list[dict[str, Any]]] = {}
        ds_summaries: dict[str, dict[str, Any]] = {}

        for ds in datasets:
            if ds == "short_suite":
                continue
            max_new, base_steps, _ = DEV_DATASET_CONFIG[ds]
            items = load_dev_split_items(root, ds, split_name)
            if max_items is not None:
                items = items[: int(max_items)]

            acc = RCDv2ReplayAccumulator(role_tbl, config=v2_cfg, max_calib_states=2000, store_state_cache=True, seed=seed)
            pmode = "chat_template" if ds == "infinity_chat100" else "unified_fewshot"

            for ref_pol in ref_policies:
                pol_salt = {"strict_det": 0, "strict_pl15": 0x517CC1B7, "cp15_risk18": 0x6A09E667}[ref_pol]
                for item in items:
                    prompt = format_prompt(item, proto, mode=pmode, tokenizer=tok)
                    enc = tok([prompt], return_tensors="pt", padding=True)
                    in_ids = enc["input_ids"].to(model.device)
                    p_len = int(in_ids.shape[1])

                    for draw_idx in range(k_draws):
                        base_i = compute_item_seed(seed, str(item["id"]), draw_idx)
                        ref_tok_rng = torch.Generator(device=model.device).manual_seed((base_i ^ pol_salt) & 0x7FFFFFFF)
                        ref_pos_rng = torch.Generator(device=model.device).manual_seed((base_i ^ pol_salt ^ 0x9E3779B9) & 0x7FFFFFFF)
                        diag_rng = torch.Generator(device=model.device).manual_seed((base_i ^ pol_salt ^ 0x7F4A7C15) & 0x7FFFFFFF)

                        x = F.pad(in_ids, (0, max_new), value=mask_id)
                        dream_ts = torch.linspace(1.0, 1e-3, base_steps + 1, device=model.device) if arch == "dream" else None
                        llada_sched = get_num_transfer_tokens((x[:, p_len:] == mask_id), base_steps)[0] if arch != "dream" else None

                        for step_i in range(base_steps):
                            g_mask = (x[:, p_len:] == mask_id)
                            n_m = int(g_mask.sum().item())
                            if n_m <= 0:
                                break
                            k_step = compute_v2_step_budget(
                                arch, n_m, step_i, base_steps, dream_ts=dream_ts, llada_sched=llada_sched,
                            )
                            if k_step <= 0:
                                continue

                            with torch.no_grad():
                                out = model(x, attention_mask="full" if arch == "dream" else None, use_cache=False)
                            lg = out.logits
                            if shift_logits:
                                lg = torch.cat([lg[:, :1], lg[:, :-1]], dim=1)
                            lg_gen = lg[:, p_len:, :].float()
                            if 0 <= mask_id < lg_gen.shape[-1]:
                                lg_gen[:, :, mask_id] = -torch.inf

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
                                draw_idx=draw_idx,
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
                            elif ref_pol == "strict_pl15":
                                m_ix = torch.where(g_mask[0])[0]
                                lw = mp_ref[m_ix].double() / 0.15
                                pr = F.softmax(lw - lw.max(), dim=-1).clamp_min(1e-12)
                                pr = pr / pr.sum()
                                pick = torch.multinomial(pr, num_samples=k_step, replacement=False, generator=ref_pos_rng)
                                sel = m_ix[pick]
                            else:  # cp15_risk18
                                sel_p = select_rcd_v2_positions_batch(
                                    max_prob=mp_ref.unsqueeze(0),
                                    sample_probs=st,
                                    gen_tokens=x[:, p_len:],
                                    gen_mask=g_mask,
                                    role_table=role_tbl,
                                    k_per_row=k_step,
                                    step_idx=step_i,
                                    total_steps=base_steps,
                                    config=p_only_cfg,
                                    generator=ref_pos_rng,
                                )
                                sel = sel_p["selected_idx"][0]
                            x[0, p_len + sel] = x0[sel]

            summ = acc.summary(run_calib=False)
            summ["model"] = fam
            summ["model_arg"] = model_arg
            summ["revision"] = rev_arg
            summ["checkpoint_fingerprint"] = ckpt_fp
            summ["protocol_sha256"] = proto_sha
            summ["dataset"] = ds
            summ["split"] = split_name
            summ["steps"] = int(base_steps)
            summ["max_new_tokens"] = int(max_new)
            summ["seed"] = int(seed)
            summ["k_draws"] = int(k_draws)
            summ["is_smoke"] = bool(is_smoke or max_items is not None)
            summ["role_audit"] = role_tbl.audit_meta
            tot_uncertified += int(summ["uncertified_steps"])

            ds_retained[ds] = acc.select_stratified_calibration_records()
            cache_p = f0_dir / f"{fam}_{_dataset_tag(ds)}_s{seed}_v2_cache.pt"
            acc.save_state_cache(
                cache_p,
                meta={
                    "model": fam,
                    "model_arg": model_arg,
                    "revision": rev_arg,
                    "checkpoint_fingerprint": ckpt_fp,
                    "protocol_sha256": proto_sha,
                    "dataset": ds,
                    "split": split_name,
                    "seed": seed,
                    "k_draws": k_draws,
                    "steps": int(base_steps),
                    "max_new_tokens": int(max_new),
                    "is_smoke": bool(is_smoke or max_items is not None),
                },
            )
            c_sha = compute_file_sha256(cache_p)
            summ["cache_file"] = cache_p.name
            summ["cache_sha256"] = c_sha
            summ["cache_n_states"] = len(acc.state_cache)
            cache_manifest_entries[f"{fam}/{ds}"] = {
                "cache_file": cache_p.name,
                "cache_sha256": c_sha,
                "n_states": len(acc.state_cache),
                "config_hash": v2_cfg.config_hash(),
                "role_table_hash": role_hashes[fam],
                "checkpoint_fingerprint": ckpt_fp,
                "protocol_sha256": proto_sha,
                "source_prompt_ids": list(summ["source_prompt_ids"]),
            }
            ds_summaries[ds] = summ

        unload_model(model)
        del model, tok
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Fit Q_ctrl per model x task AFTER GPU offload
        pooled_recs: list[dict[str, Any]] = []
        for ds, summ in ds_summaries.items():
            ret = ds_retained[ds]
            pooled_recs.extend(ret)
            fit = calibrate_rcd_v2_qctrl(ret, tau_ref=0.15, config=v2_cfg)
            summ["q_ctrl_calibration"] = fit
            by_model_task[f"{fam}/{ds}"] = fit
            out_file = f0_dir / f"{fam}_{_dataset_tag(ds)}_s{seed}_v2_replay.json"
            out_file.write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
            print(
                f"[F0 v2 DONE] {fam}/{ds} -> tau'={fit['tau_prime']}, lam'={fit['lam_prime']}, "
                f"matching_pass={fit['matching_pass']} (kl_err={fit['residual_kl']:.6f}, r_err={fit['residual_rbar']:.6f})",
                flush=True,
            )

        if pooled_recs:
            by_family_pooled[fam] = calibrate_rcd_v2_qctrl(pooled_recs, tau_ref=0.15, config=v2_cfg)

    calib_payload = {
        "rcd_v2_version": RCD_V2_VERSION,
        "rcd_v2_config": v2_cfg.to_dict(),
        "rcd_v2_config_hash": v2_cfg.config_hash(),
        "protocol_sha256": proto_sha,
        "checkpoint_fingerprints": ckpt_fingerprints,
        "primary_scope": "model_x_task",
        "split": split_name,
        "seed": int(seed),
        "k_draws": int(k_draws),
        "is_smoke": bool(is_smoke or max_items is not None),
        "max_items": max_items,
        "role_table_hashes": role_hashes,
        "all_model_task_matching_pass": bool(by_model_task) and all(v.get("matching_pass", False) for v in by_model_task.values()),
        "uncertified_steps": int(tot_uncertified),
        "by_model_task": by_model_task,
        "by_family_diagnostic": by_family_pooled,
    }
    (f0_dir / "q_ctrl_v2_calibration.json").write_text(json.dumps(calib_payload, indent=2) + "\n", encoding="utf-8")
    (f0_dir / "f0_cache_manifest.json").write_text(
        json.dumps(
            {
                "rcd_v2_version": RCD_V2_VERSION,
                "rcd_v2_config_hash": v2_cfg.config_hash(),
                "protocol_sha256": proto_sha,
                "split": split_name,
                "seed": int(seed),
                "k_draws": int(k_draws),
                "is_smoke": bool(is_smoke or max_items is not None),
                "entries": cache_manifest_entries,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"[F0 v2 CALIB SAVED] {f0_dir / 'q_ctrl_v2_calibration.json'} (all_pass={calib_payload['all_model_task_matching_pass']})", flush=True)
    if tot_uncertified > 0:
        raise RuntimeError(f"F0 v2 encountered {tot_uncertified} uncertified solver step(s)! Failing closed.")
    return calib_payload


def _run_v2_f2_forks(
    *,
    root: Path,
    out_root: Path,
    models: tuple[str, ...],
    split_name: str,
    seed: int,
    k_draws: int,
    max_items: int | None,
    protocol_path: Path | None,
    models_dir: Path,
    prefix_mode: str = "strict_det",
    is_smoke: bool = False,
) -> dict[str, Any]:
    """Run F2 coupled forks on CoverageQA DEV first eligible v2 history + negative control."""
    validate_rcd_v2_dev_split(split_name)
    if not is_smoke and split_name != "pilot":
        raise PermissionError("Production F2 v2 forks must run strictly on CoverageQA DEV ('pilot').")

    from scripts.run_benchmark import compute_checkpoint_fingerprint, compute_file_sha256
    from src.data_utils import format_prompt
    from src.model_loader import load_model_and_tokenizer, unload_model
    from src.rcd_v2_replay import run_rcd_v2_forks, score_rcd_v2_forks

    proto_p = _resolve_protocol_path(root, protocol_path)
    proto = load_protocol(str(proto_p))
    proto_sha = compute_file_sha256(proto_p)
    f2_dir = out_root / "f2_forks"
    f2_dir.mkdir(parents=True, exist_ok=True)
    v2_cfg = RCDv2Config()

    items = load_dev_split_items(root, "coverageqa", split_name)
    if max_items is not None:
        items = items[: int(max_items)]
    items_by_id = {str(it["id"]): it for it in items}
    pids = [str(it["id"]) for it in items]

    outputs: dict[str, Any] = {}
    for fam in models:
        _hf_id, _rev, _local, arch, _blk, _tf = MODELS[fam]
        model_arg, rev_arg = _resolve_model_arg(fam, proto_p, models_dir=models_dir)
        ckpt_fp = compute_checkpoint_fingerprint(model_arg, rev_arg)
        mspec = resolve_model_spec(model_arg, proto)
        mask_id = int(mspec["mask_token_id"])
        stop_ids = tuple(int(x) for x in mspec["stop_token_ids"])
        max_new, base_steps, _ = DEV_DATASET_CONFIG["coverageqa"]

        model, tok = load_model_and_tokenizer(
            model_arg, proto, is_diffusion=True, precision="bf16", revision=rev_arg, block_diffusion=False,
        )
        vocab_sz = int(getattr(model.config, "vocab_size", len(tok)))
        role_tbl = build_role_lookup_table(tok, vocab_sz, stop_ids, mask_token_id=mask_id, device=model.device)
        prompts = [format_prompt(it, proto, mode="unified_fewshot", tokenizer=tok) for it in items]

        res = run_rcd_v2_forks(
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
            config=v2_cfg,
            prefix_mode=prefix_mode,
        )
        scored = score_rcd_v2_forks(res, items_by_id)
        res["model"] = fam
        res["model_arg"] = model_arg
        res["revision"] = rev_arg
        res["checkpoint_fingerprint"] = ckpt_fp
        res["protocol_sha256"] = proto_sha
        res["dataset"] = "coverageqa"
        res["split"] = split_name
        res["is_smoke"] = bool(is_smoke or max_items is not None)
        res["scored_summary"] = {k: v for k, v in scored.items() if k != "per_prompt"}
        res["scored_per_prompt"] = scored["per_prompt"]

        tag = "" if prefix_mode == "strict_det" else f"_{prefix_mode}"
        out_p = f2_dir / f"{fam}_covqa_v2{tag}_s{seed}_forks.json"
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        outputs[fam] = res

        unload_model(model)
        del model, tok
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        d_eh = scored["equal_hit"]["delta_a_minus_b"]
        d_eh_str = f"{float(d_eh):.4f}" if d_eh is not None else "nan"
        print(
            f"[F2 v2 DONE] {fam} -> eligible={scored['n_eligible_prompts']}/{scored['n_prompts_total']}, "
            f"m>=2={scored['n_prompts_m_ge_2']}, dU(m)={d_eh_str}, "
            f"neg_ctrl_exact={scored['negative_control']['all_exact_match']}",
            flush=True,
        )
        if not scored["negative_control"]["all_exact_match"]:
            raise RuntimeError(f"F2 v2 negative control P-vs-P failed exact match for {fam}!")
        if int(res["uncertified_probe_steps"]) > 0 or int(res["uncertified_arm_a_steps"]) > 0:
            raise RuntimeError(f"F2 v2 encountered uncertified steps for {fam}!")
    return outputs


def run_preflight(
    root: Path,
    proto_path: Path | None,
    models_dir: Path,
    *,
    main_python: str | None = None,
    allow_cpu_preflight: bool = False,
    run_math_audit: bool = True,
) -> dict[str, Any]:
    """Verify B200 runtime, offline checkpoints, DEV split integrity, and v2 math audit."""
    import transformers

    resolved_proto = _resolve_protocol_path(root, proto_path)
    py_main = _resolve_python_exe(
        main_python,
        Path("/workspace/storage-shared/nlp/users/phuctd8/temp/diffu_venv/bin/python"),
    )
    cuda_ok = bool(torch.cuda.is_available())
    bf16_ok = bool(cuda_ok and torch.cuda.is_bf16_supported())
    tf_ver = str(transformers.__version__)

    if not allow_cpu_preflight:
        if not cuda_ok or not bf16_ok:
            raise RuntimeError(f"Preflight failed: CUDA={cuda_ok}, BF16={bf16_ok}")
        if tf_ver != "4.57.6":
            raise RuntimeError(f"Preflight failed: transformers=={tf_ver}, expected 4.57.6")

    manifest = json.loads((root / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    summ = manifest["summary"]
    if int(summ["coverageqa"]["dev_touched"]) != 30 or int(summ["infinity_chat100"]["dev_touched"]) != 30:
        raise RuntimeError(f"Unexpected DEV split counts in split_manifest.json: {summ}")

    short_p = root / "data" / "short_answer_suite.jsonl"
    short_n = sum(1 for ln in short_p.read_text(encoding="utf-8").splitlines() if ln.strip())
    if short_n != 24:
        raise RuntimeError(f"Expected 24 prompts in {short_p}, got {short_n}")

    model_info: dict[str, Any] = {}
    for fam in MODELS:
        m_arg, r_arg = _resolve_model_arg(fam, resolved_proto, models_dir=models_dir)
        local_exists = (models_dir / MODELS[fam][2]).exists()
        model_info[fam] = {"arg": m_arg, "rev": r_arg, "local_dir_exists": local_exists}
        if not allow_cpu_preflight and not local_exists:
            raise FileNotFoundError(f"Expected B200 local model dir missing: {models_dir / MODELS[fam][2]}")

    bge_local = models_dir / "bge-m3"
    if not allow_cpu_preflight and not bge_local.exists():
        raise FileNotFoundError(f"Expected local BGE-M3 dir missing: {bge_local}")

    audit_rc = 0
    if run_math_audit:
        audit_script = root / "docs" / "v3.4.3_sw_vcd_acl2027" / "check_rcd_v2_audit.py"
        proc = subprocess.run([py_main, str(audit_script)], cwd=str(root))
        audit_rc = int(proc.returncode)
        if audit_rc != 0:
            raise RuntimeError(f"RCD v2 mathematical audit failed with rc={audit_rc}")

    info = {
        "cuda": cuda_ok,
        "gpu_count": torch.cuda.device_count() if cuda_ok else 0,
        "bf16": bf16_ok,
        "transformers": tf_ver,
        "protocol": str(resolved_proto),
        "py_main": py_main,
        "models": model_info,
        "bge_m3_local_exists": bge_local.exists(),
        "dev_counts": {"coverageqa": 30, "infinity_chat100": 30, "short_suite": short_n},
        "math_audit_rc": audit_rc,
    }
    print(f"[PREFLIGHT v2 OK] {json.dumps(info)}", flush=True)
    return info


def _run_synthetic_activation_check(device: str) -> dict[str, Any]:
    """Guarantee an activation check + mixed-batch row independence even if tiny smoke prompts stay quiescent."""
    rt = build_binary_role_table(vocab_size=8, stop_token_ids=(7,), mask_token_id=6, device=device)
    cfg = RCDv2Config()
    # Row 0 triggers ("The" + 4 cities); Row 1 already used; Row 2 inactive (strict single-token at every LEX slot)
    probs = torch.zeros((3, 4, 8), dtype=torch.float64, device=device)
    probs[:, 0, 0] = 1.0
    probs[0, 1, 0:4] = 0.25
    probs[1, 1, 0:4] = 0.25
    probs[2, 1, 0] = 1.0
    probs[0:2, 2, 0] = 0.90
    probs[0:2, 2, 1] = 0.10
    probs[2, 2, 0] = 1.0
    probs[:, 3, 7] = 1.0
    max_prob = probs.max(dim=-1).values
    gen_tokens = torch.full((3, 4), 6, dtype=torch.long, device=device)
    gen_mask = torch.ones((3, 4), dtype=torch.bool, device=device)

    out = select_rcd_v2_positions_batch(
        max_prob=max_prob,
        sample_probs=probs,
        gen_tokens=gen_tokens,
        gen_mask=gen_mask,
        role_table=rt,
        k_per_row=[1, 1, 1],
        step_idx=0,
        total_steps=32,
        used_intervention=[False, True, False],
        config=cfg,
    )
    m = out["metrics"]
    assert bool(m["activated"][0].item()), "Synthetic smoke row 0 must activate"
    assert not bool(m["activated"][1].item()), "Already-intervened row 1 must stay inactive"
    assert not bool(m["activated"][2].item()), "Single-token row 2 must stay inactive"
    assert bool(out["used_intervention_next"][0].item()) and bool(out["used_intervention_next"][1].item())
    assert not bool(out["used_intervention_next"][2].item())
    assert int(m["uncertified"].sum().item()) == 0
    return {
        "device": device,
        "row0_activated": True,
        "row0_pos1_prob": float(m["pos1_prob"][0].item()),
        "row1_blocked_by_used": True,
        "row2_zero_score_inactive": True,
        "uncertified_steps": 0,
    }


def _run_smoke_check(
    *,
    root: Path,
    out_root: Path,
    models: tuple[str, ...],
    protocol_path: Path | None,
    models_dir: Path,
    main_python: str | None,
    batch_size_qa: int,
    batch_size_open: int,
    no_bge: bool = False,
) -> dict[str, Any]:
    """Isolated smoke suite in out_root checking F0, F2, rollout, disabled=P coupling, resume, and BGE-M3."""
    out_root.mkdir(parents=True, exist_ok=True)
    dev_syn = "cuda" if torch.cuda.is_available() else "cpu"
    syn_res = _run_synthetic_activation_check(dev_syn)

    # 1. F0 smoke
    f0_smoke = _run_v2_f0_replay(
        root=root,
        out_root=out_root,
        models=models,
        datasets=("coverageqa", "infinity_chat100"),
        split_name="pilot",
        seed=101,
        k_draws=1,
        max_items=2,
        protocol_path=protocol_path,
        models_dir=models_dir,
        is_smoke=True,
    )

    # 2. F2 smoke (K=2 on 2 prompts)
    f2_smoke = _run_v2_f2_forks(
        root=root,
        out_root=out_root,
        models=models,
        split_name="pilot",
        seed=303,
        k_draws=2,
        max_items=2,
        protocol_path=protocol_path,
        models_dir=models_dir,
        is_smoke=True,
    )

    # 3. Rollout smoke: 2 covqa + 2 infchat + 1 short_suite for a2_cp15_risk18, rcd_v2, rcd_v2_disabled
    smoke_tasks: list[dict[str, Any]] = []
    for ds, cap in (("coverageqa", 2), ("infinity_chat100", 2), ("short_suite", 1)):
        for arm in ("a2_cp15_risk18", "rcd_v2", "rcd_v2_disabled"):
            tsks = build_rcd_v2_tasks(
                root=root,
                out_root=out_root,
                stage="dev_core" if ds != "short_suite" else "dev_short",
                models=models,
                datasets=(ds,),
                arms=(arm,),
                seeds=(101,),
                k_draws=8,
                require_qctrl_calib=False,
                batch_size_qa=batch_size_qa,
                batch_size_open=batch_size_open,
                max_items=cap,
                main_python=main_python,
                protocol_path=protocol_path,
                models_dir=models_dir,
            )
            smoke_tasks.extend(tsks)

    execute_v2_tasks(
        smoke_tasks,
        root=root,
        out_root=out_root,
        stage="smoke_rollout",
        workers=1,
        retries=0,
        continue_on_error=False,
    )

    # 4. Verify disabled-v2 == a2_cp15_risk18 (coupled RNG) & equal NFE
    coupling_checks: dict[str, Any] = {}
    for fam in models:
        for ds in ("coverageqa", "infinity_chat100", "short_suite"):
            d_tag = _dataset_tag(ds)
            p_ref = out_root / "rollout" / f"{fam}_{d_tag}_a2_cp15_risk18_s101" / "predictions.jsonl"
            p_dis = out_root / "rollout" / f"{fam}_{d_tag}_rcd_v2_disabled_s101" / "predictions.jsonl"
            p_v2 = out_root / "rollout" / f"{fam}_{d_tag}_rcd_v2_s101" / "predictions.jsonl"
            r_ref = [json.loads(ln) for ln in p_ref.read_text(encoding="utf-8").splitlines() if ln.strip()]
            r_dis = [json.loads(ln) for ln in p_dis.read_text(encoding="utf-8").splitlines() if ln.strip()]
            r_v2 = [json.loads(ln) for ln in p_v2.read_text(encoding="utf-8").splitlines() if ln.strip()]
            preds_match = [a["predictions"] for a in r_ref] == [b["predictions"] for b in r_dis]
            nfe_match = [a.get("total_forward_passes_item") for a in r_ref] == [c.get("total_forward_passes_item") for c in r_v2]
            if not preds_match:
                raise RuntimeError(f"Smoke coupled check failed: rcd_v2_disabled != a2_cp15_risk18 for {fam}/{ds}")
            if not nfe_match:
                raise RuntimeError(f"Smoke NFE mismatch between rcd_v2 and a2_cp15_risk18 for {fam}/{ds}")
            coupling_checks[f"{fam}/{ds}"] = {"disabled_matches_P": preds_match, "equal_nfe": nfe_match}

    # 5. Verify resume skip + tampered metadata rejection in temporary copy
    first_task = smoke_tasks[0]
    ok_skip, reason_skip = validate_v2_task_complete(
        Path(first_task["out_dir"]),
        first_task["expected_ids"],
        expected_cfg=first_task["expected_cfg"],
        k_draws=8,
    )
    if not ok_skip:
        raise RuntimeError(f"Smoke validator failed on completed task: {reason_skip}")

    with tempfile.TemporaryDirectory() as tmp_d:
        tcopy = Path(tmp_d) / "cell"
        shutil.copytree(Path(first_task["out_dir"]), tcopy)
        m_p = tcopy / "run_meta.json"
        m_obj = json.loads(m_p.read_text(encoding="utf-8"))
        m_obj["seed"] = 999999
        m_p.write_text(json.dumps(m_obj), encoding="utf-8")
        st_bad = inspect_v2_task_state(
            tcopy, first_task["expected_ids"], expected_cfg=first_task["expected_cfg"], k_draws=8
        )
        if st_bad["state"] != "corrupt_mismatch":
            raise RuntimeError(f"Smoke tampered-metadata check failed to reject bad seed: {st_bad}")

    # 6. Verify BGE-M3 scoring path on smoke InfChat
    bge_smoke: dict[str, Any] = {"checked": False}
    if not no_bge:
        from scripts.analyze_stage2f import _load_bge_embedder_offline_first
        from scripts.analyze_stage1_premethod import _score_infchat_with_decomp

        enc_bge, bge_mdl = _load_bge_embedder_offline_first(root, "cuda" if torch.cuda.is_available() else "cpu")
        inf_ids = [it["id"] for it in load_dev_split_items(root, "infinity_chat100", "pilot")[:2]]
        sc_bge = _score_infchat_with_decomp(
            out_root / "rollout" / f"{models[0]}_infchat_rcd_v2_s101",
            inf_ids,
            enc_bge,
            k=8,
        )
        del bge_mdl
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        bge_smoke = {"checked": True, "svp_mean": float(sc_bge["sym_valid_pair"]["mean"])}

    summary = {
        "is_smoke": True,
        "models": list(models),
        "synthetic_activation_check": syn_res,
        "f0_smoke_calib_keys": sorted((f0_smoke.get("by_model_task") or {}).keys()),
        "f2_smoke_neg_exact": {m: bool(v["negative_control"]["all_exact_match"]) for m, v in f2_smoke.items()},
        "coupling_and_nfe_checks": coupling_checks,
        "tampered_metadata_rejected": True,
        "bge_m3_smoke": bge_smoke,
    }
    (out_root / "smoke_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[SMOKE v2 DONE] {json.dumps(summary)}", flush=True)
    return summary


def main() -> None:
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("preflight", "smoke_check", "f0", "f2", *ROLLOUT_STAGES),
        required=False,
    )
    parser.add_argument("--preflight", action="store_true", help="Alias for --stage preflight")
    parser.add_argument("--allow-cpu-preflight", action="store_true")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated filter (dream,llada)")
    parser.add_argument("--datasets", type=str, default=None, help="Comma-separated DEV dataset filter")
    parser.add_argument("--arms", type=str, default=None, help="Comma-separated arm filter")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds")
    parser.add_argument("--split", type=str, default="pilot", help="Strict DEV split only (pilot/short_suite/smoke10)")
    parser.add_argument("--k-draws", type=int, default=None, help="Draws per item (F0 default 2, F2/rollout default 8)")
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--qctrl-tau", type=float, default=None)
    parser.add_argument("--qctrl-lam", type=float, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--task-timeout-sec", type=float, default=3600.0)
    parser.add_argument("--skip-math-audit", action="store_true", help="Skip re-running check_rcd_v2_audit.py inside preflight")
    parser.add_argument("--fail-fast", action="store_true", help="Abort rollout immediately on first task failure")
    parser.add_argument("--batch-size-qa", type=int, default=8)
    parser.add_argument("--batch-size-open", type=int, default=8)
    parser.add_argument("--main-python", type=str, default=None)
    parser.add_argument("--protocol", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=B200_DEFAULT_MODELS_DIR)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-if-valid", action="store_true", help="For F0/F2: skip only if full content, hash, and checks pass")
    parser.add_argument("--no-bge", action="store_true")
    args = parser.parse_args()

    stage = "preflight" if args.preflight else args.stage
    if not stage:
        parser.error("Must specify --stage or --preflight")

    validate_rcd_v2_dev_split(args.split)
    out_root = args.out_root or (args.root / "results" / "rcd_v2_overnight" / "dev")
    models = tuple(x.strip() for x in args.models.split(",") if x.strip()) if args.models else None
    datasets = tuple(x.strip() for x in args.datasets.split(",") if x.strip()) if args.datasets else None
    arms = tuple(x.strip() for x in args.arms.split(",") if x.strip()) if args.arms else None
    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip()) if args.seeds else None

    if datasets is not None:
        validate_rcd_v2_dev_datasets(datasets)

    if stage == "preflight":
        run_preflight(
            args.root, args.protocol, args.models_dir,
            main_python=args.main_python,
            allow_cpu_preflight=args.allow_cpu_preflight,
            run_math_audit=not args.skip_math_audit,
        )
        return

    if stage == "smoke_check":
        eff_models = models or ("dream", "llada")
        if args.dry_run:
            print(f"[DRY-RUN smoke_check] models={eff_models} out_root={out_root}")
            return
        _run_smoke_check(
            root=args.root,
            out_root=out_root,
            models=eff_models,
            protocol_path=args.protocol,
            models_dir=args.models_dir,
            main_python=args.main_python,
            batch_size_qa=args.batch_size_qa,
            batch_size_open=args.batch_size_open,
            no_bge=args.no_bge,
        )
        return

    if stage == "f0":
        eff_models = models or ("dream", "llada")
        eff_datasets = datasets or ("coverageqa", "infinity_chat100")
        eff_seed = seeds[0] if seeds else 101
        eff_k = int(args.k_draws) if args.k_draws is not None else 2
        if args.dry_run:
            print(f"[DRY-RUN f0] models={eff_models} datasets={eff_datasets} split={args.split} seed={eff_seed} k_draws={eff_k}")
            return
        if args.skip_if_valid and args.max_items is None and args.split == "pilot":
            from scripts.run_benchmark import compute_checkpoint_fingerprint, compute_file_sha256

            proto_p = _resolve_protocol_path(args.root, args.protocol)
            ckpt_fps = {
                fam: compute_checkpoint_fingerprint(*_resolve_model_arg(fam, proto_p, models_dir=args.models_dir))
                for fam in eff_models
            }
            ok_f0, r_f0 = validate_f0_complete(
                out_root,
                root=args.root,
                models=eff_models,
                datasets=eff_datasets,
                seed=eff_seed,
                k_draws=eff_k,
                expected_config_hash=RCDv2Config().config_hash(),
                expected_checkpoint_fingerprints=ckpt_fps,
                expected_protocol_sha256=compute_file_sha256(proto_p),
                require_non_smoke=True,
            )
            if ok_f0:
                print(f"[SKIP F0 v2] validated complete in {out_root / 'f0_replay'}", flush=True)
                return
            print(f"[RUN F0 v2] validation not satisfied ({r_f0})", flush=True)
        _run_v2_f0_replay(
            root=args.root,
            out_root=out_root,
            models=eff_models,
            datasets=eff_datasets,
            split_name=args.split,
            seed=eff_seed,
            k_draws=eff_k,
            max_items=args.max_items,
            protocol_path=args.protocol,
            models_dir=args.models_dir,
            is_smoke=args.max_items is not None,
        )
        return

    if stage == "f2":
        eff_models = models or ("dream", "llada")
        eff_seed = seeds[0] if seeds else 303
        eff_k = int(args.k_draws) if args.k_draws is not None else 8
        if args.dry_run:
            print(f"[DRY-RUN f2] models={eff_models} dataset=coverageqa split={args.split} seed={eff_seed} k_draws={eff_k}")
            return
        if args.skip_if_valid and args.max_items is None and args.split == "pilot":
            from scripts.run_benchmark import compute_checkpoint_fingerprint, compute_file_sha256

            proto_p = _resolve_protocol_path(args.root, args.protocol)
            ckpt_fps = {
                fam: compute_checkpoint_fingerprint(*_resolve_model_arg(fam, proto_p, models_dir=args.models_dir))
                for fam in eff_models
            }
            ok_f2, r_f2 = validate_f2_complete(
                out_root,
                root=args.root,
                models=eff_models,
                seed=eff_seed,
                k_draws=eff_k,
                expected_config_hash=RCDv2Config().config_hash(),
                expected_checkpoint_fingerprints=ckpt_fps,
                expected_protocol_sha256=compute_file_sha256(proto_p),
                require_non_smoke=True,
            )
            if ok_f2:
                print(f"[SKIP F2 v2] validated complete for {eff_models} in {out_root / 'f2_forks'}", flush=True)
                return
            print(f"[RUN F2 v2] validation not satisfied ({r_f2})", flush=True)
        _run_v2_f2_forks(
            root=args.root,
            out_root=out_root,
            models=eff_models,
            split_name=args.split,
            seed=eff_seed,
            k_draws=eff_k,
            max_items=args.max_items,
            protocol_path=args.protocol,
            models_dir=args.models_dir,
            is_smoke=args.max_items is not None,
        )
        return

    tasks = build_rcd_v2_tasks(
        root=args.root,
        out_root=out_root,
        stage=stage,
        models=models,
        datasets=datasets,
        arms=arms,
        seeds=seeds,
        k_draws=int(args.k_draws) if args.k_draws is not None else 8,
        require_qctrl_calib=not args.dry_run,
        qctrl_tau=args.qctrl_tau,
        qctrl_lam=args.qctrl_lam,
        batch_size_qa=args.batch_size_qa,
        batch_size_open=args.batch_size_open,
        max_items=args.max_items,
        main_python=args.main_python,
        protocol_path=args.protocol,
        models_dir=args.models_dir,
    )

    if args.dry_run:
        print(f"[DRY-RUN {stage}] Total planned tasks: {len(tasks)} -> out_root={out_root}")
        for i, t in enumerate(tasks, 1):
            st = inspect_v2_task_state(
                Path(t["out_dir"]), t["expected_ids"], expected_cfg=t["expected_cfg"], k_draws=int(t["k_draws"])
            )
            q_note = ""
            if t.get("qctrl_info") is not None:
                q_note = f" | qctrl=({t['qctrl_info']['tau_prime']:.4f},{t['qctrl_info']['lam_prime']:.4f}) [{t['qctrl_info']['source']}]"
            print(f"  [{i:03d}/{len(tasks):03d}] {st['state'].upper()} | {t['label']} (steps={t['steps']}, L={t['max_new_tokens']}){q_note}")
        return

    execute_v2_tasks(
        tasks,
        root=args.root,
        out_root=out_root,
        stage=stage,
        workers=args.workers,
        retries=args.retries,
        task_timeout_sec=args.task_timeout_sec,
        continue_on_error=not args.fail_fast,
    )


if __name__ == "__main__":
    try:
        main()
    except PermissionError as exc:
        print(f"[RCD_V2_FATAL_PERMISSION] {exc}", file=sys.stderr, flush=True)
        sys.exit(2)
    except Exception as exc:
        msg = str(exc)
        low = msg.lower()
        traceback.print_exc(file=sys.stderr)
        print(f"[RCD_V2_ERROR] {msg}", file=sys.stderr, flush=True)
        if "uncertified" in low:
            sys.exit(3)
        if "corrupt" in low or "mismatch" in low or "config" in low:
            sys.exit(2)
        sys.exit(1)
