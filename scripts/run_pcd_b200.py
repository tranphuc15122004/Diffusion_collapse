#!/usr/bin/env python3
"""B200 / A100 / L4 DEV-only orchestrator for PCD v0.3:
Preflight, Smoke, F0 Replay + Q_ctrl_pcd, V_probe (multi-companion V_ab), F2 Forks,
Rollout Main (116 cells: 2x2 factorial + controls + Short24), and Ablations (48 + 8 cells).

Hard Governance:
- Strictly forbids `val_unseen`, `test_unseen`, `short_test`, and `full` splits (raises PermissionError).
- Keeps RCD v1, RCD v2, and M3 RAC(3,18) code and results completely untouched.
- Enforces strict resume validation checking config_hash, seed, steps, checkpoint, exact prompt IDs,
  exact K=8 draws per prompt, and pcd_nonfinite_steps == 0.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_rcd_v2_b200 import (
    B200_DEFAULT_MODELS_DIR,
    DEFAULT_DEV_SEEDS,
    DEV_DATASET_CONFIG,
    FROZEN_M3_FLAGS,
    MODELS,
    _dataset_tag,
    _resolve_model_arg,
    _resolve_protocol_path,
    _resolve_python_exe,
    build_expected_benchmark_config,
    load_dev_split_items,
    validate_rcd_v2_dev_datasets,
    validate_rcd_v2_dev_split,
)
from src.data_utils import format_prompt, load_protocol, resolve_model_spec
from src.pcd_sampler import PCD_VERSION, PCDConfig, PCDHistoryBuffer, PCDTelemetryTracker, select_pcd_positions_batch
from src.rcd_sampler import build_binary_role_table, build_role_lookup_table

PCD_ARM_SPECS: dict[str, list[str]] = {
    "pcd": [
        "--alg", "strict_tpp",
        "--pcd-enable",
        "--exclude-mask-logit",
    ],
    "pcd_floor": [
        "--alg", "strict_tpp",
        "--pcd-enable",
        "--pcd-beta", "0.0",
        "--exclude-mask-logit",
    ],
    "pcd_delay": [
        "--alg", "strict_tpp",
        "--pcd-enable",
        "--pcd-eta", "0.0",
        "--exclude-mask-logit",
    ],
    "pcd_disabled": [
        "--alg", "strict_tpp",
        "--pcd-enable",
        "--pcd-disable-intervention",
        "--exclude-mask-logit",
    ],
    "a2_cp15_risk18": [
        "--alg", "strict_tpp",
        "--rcd-enable", "--rcd-tau", "0.15", "--rcd-lam", "18.0",
        "--rcd-eta", "0.0", "--rcd-floor-mode", "none",
        "--exclude-mask-logit",
    ],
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
    "rcd05": [
        "--alg", "strict_tpp",
        "--rcd-enable", "--rcd-tau", "0.15", "--rcd-lam", "18.0",
        "--rcd-eta", "0.05", "--rcd-floor-mode", "squared",
        "--exclude-mask-logit",
    ],
    "egi": ["--alg", "egi", "--alg-temp", "0.0", "--exclude-mask-logit"],
    "tlc10": ["--alg", "tlc", "--tlc-tpos", "1.0", "--alg-temp", "0.0", "--exclude-mask-logit"],
    # Priority signal / timing / theory ablations
    "pcd_sig_ler": [
        "--alg", "strict_tpp", "--pcd-enable", "--pcd-signal-mode", "ler", "--exclude-mask-logit",
    ],
    "pcd_sig_cab": [
        "--alg", "strict_tpp", "--pcd-enable", "--pcd-signal-mode", "cab", "--exclude-mask-logit",
    ],
    "pcd_sig_const": [
        "--alg", "strict_tpp", "--pcd-enable", "--pcd-signal-mode", "const", "--exclude-mask-logit",
    ],
    "pcd_sig_shuffled": [
        "--alg", "strict_tpp", "--pcd-enable", "--pcd-signal-mode", "history_shuffled", "--exclude-mask-logit",
    ],
    "pcd_sig_no_tol": [
        "--alg", "strict_tpp", "--pcd-enable", "--pcd-delta", "0.0", "--pcd-no-residual-compat", "--exclude-mask-logit",
    ],
    "pcd_floor_t0": [
        "--alg", "strict_tpp", "--pcd-enable", "--pcd-floor-start-step", "0", "--exclude-mask-logit",
    ],
    "pcd_wide_simplex": [
        "--alg", "strict_tpp", "--pcd-enable", "--pcd-solver-mode", "wide_simplex", "--exclude-mask-logit",
    ],
}

PCD_2X2_ARMS: tuple[str, ...] = ("pcd", "pcd_floor", "pcd_delay", "a2_cp15_risk18")
PCD_CONTROLS_BASE_ARMS: tuple[str, ...] = ("b0_det", "b1_pl15", "b2_m3_rac318", "rcd05", "egi", "tlc10")
PCD_CONTROLS_QCTRL_ARMS: tuple[str, ...] = ("q_ctrl_pcd",)
PCD_SHORT_ARMS: tuple[str, ...] = ("pcd", "pcd_floor", "pcd_delay", "q_ctrl_pcd", "a2_cp15_risk18", "b0_det", "b2_m3_rac318")
PCD_MAIN_2TASK_ARMS: tuple[str, ...] = PCD_2X2_ARMS + PCD_CONTROLS_QCTRL_ARMS + PCD_CONTROLS_BASE_ARMS

PCD_ABLATION_SIGNAL_ARMS: tuple[str, ...] = (
    "pcd_sig_ler", "pcd_sig_cab", "pcd_sig_const", "pcd_sig_shuffled", "pcd_sig_no_tol",
)
PCD_ABLATION_TIMING_ARMS: tuple[str, ...] = ("pcd_floor_t0",)
PCD_ABLATION_THEORY_ARMS: tuple[str, ...] = ("pcd_wide_simplex",)
PCD_ABLATION_ALL_ARMS: tuple[str, ...] = PCD_ABLATION_SIGNAL_ARMS + PCD_ABLATION_TIMING_ARMS

REUSABLE_BASELINE_ARMS: frozenset[str] = frozenset({
    "a2_cp15_risk18", "b0_det", "b1_pl15", "b2_m3_rac318", "rcd05", "egi", "tlc10",
})


def _arg_val(arm_flags: list[str], flag: str, default: Any = None) -> Any:
    if flag in arm_flags:
        idx = arm_flags.index(flag)
        if idx + 1 < len(arm_flags):
            return arm_flags[idx + 1]
    return default


def build_pcd_config_from_flags(arm_flags: list[str]) -> PCDConfig:
    return PCDConfig(
        tau=float(_arg_val(arm_flags, "--pcd-tau", 0.15)),
        lam=float(_arg_val(arm_flags, "--pcd-lam", 18.0)),
        eta=float(_arg_val(arm_flags, "--pcd-eta", 0.05)),
        floor_start_step=int(_arg_val(arm_flags, "--pcd-floor-start-step", 2)),
        beta=float(_arg_val(arm_flags, "--pcd-beta", 4.0)),
        delta=float(_arg_val(arm_flags, "--pcd-delta", 0.02)),
        history_len=int(_arg_val(arm_flags, "--pcd-history-len", 8)),
        min_history=int(_arg_val(arm_flags, "--pcd-min-history", 5)),
        min_dof=int(_arg_val(arm_flags, "--pcd-min-dof", 2)),
        min_gamma_per_sqrt_n=float(_arg_val(arm_flags, "--pcd-min-gamma-per-sqrt-n", 0.01)),
        risk_sign_tol=float(_arg_val(arm_flags, "--pcd-risk-sign-tol", 1e-12)),
        enforce_risk_constraint="--pcd-no-risk-constraint" not in arm_flags,
        check_residual_compat="--pcd-no-residual-compat" not in arm_flags,
        signal_mode=str(_arg_val(arm_flags, "--pcd-signal-mode", "history_contrast")),
        solver_mode=str(_arg_val(arm_flags, "--pcd-solver-mode", "conditional_qz")),
        const_signal_value=float(_arg_val(arm_flags, "--pcd-const-signal-value", 0.25)),
        intervention_enable="--pcd-disable-intervention" not in arm_flags,
        history_dtype=str(_arg_val(arm_flags, "--pcd-history-dtype", "float64")),
    )


def build_expected_pcd_benchmark_config(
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
    batch_size_qa: int,
    batch_size_open: int,
) -> dict[str, Any]:
    """Compute exact config_hash and execution_hash matching scripts/run_benchmark.py."""
    from scripts.run_benchmark import compute_run_config_hash

    base_cfg = build_expected_benchmark_config(
        arm=arm,
        arm_flags=arm_flags,
        model_arg=model_arg,
        revision_arg=revision_arg,
        arch=arch,
        datasets_arg=datasets_arg,
        split_name=split_name,
        k_draws=k_draws,
        steps=steps,
        max_new_tokens=max_new_tokens,
        seed=seed,
        proto_path=proto_path,
        precision=precision,
        batch_size_qa=batch_size_qa,
        batch_size_open=batch_size_open,
    )
    if "--pcd-enable" in arm_flags:
        pcd_cfg = build_pcd_config_from_flags(arm_flags)
        payload = dict(base_cfg["config_payload"])
        payload.update({
            "pcd_enable": True,
            "pcd_version": PCD_VERSION,
            "pcd_config_hash": pcd_cfg.config_hash(),
            "pcd_config": pcd_cfg.to_dict(),
        })
        base_cfg["config_payload"] = payload
        base_cfg["config_hash"] = compute_run_config_hash(payload)
        base_cfg["pcd_enable"] = True
        base_cfg["pcd_config_hash"] = pcd_cfg.config_hash()
        base_cfg["pcd_config"] = pcd_cfg.to_dict()
        base_cfg["require_s2_sidecar"] = True
    else:
        base_cfg["pcd_enable"] = False
        base_cfg["pcd_config_hash"] = None
        base_cfg["pcd_config"] = None
    base_cfg["execution_hash"] = (base_cfg.get("execution_manifest") or {}).get("execution_hash")
    return base_cfg


def _load_pcd_qctrl_params(
    *,
    out_root: Path,
    fam: str,
    ds: str,
    expected_pcd_hash: str,
    expected_precision: str = "bf16",
    expected_ckpt_fp: str | None = None,
    explicit_tau: float | None,
    explicit_lam: float | None,
    require_calibrated: bool,
) -> dict[str, Any]:
    if explicit_tau is not None and explicit_lam is not None:
        return {"tau_prime": float(explicit_tau), "lam_prime": float(explicit_lam), "source": "cli_override"}

    cal_path = out_root / "f0_replay" / "q_ctrl_pcd_calibration.json"
    cal_ds = "infinity_chat100" if ds == "short_suite" else ds
    if not cal_path.exists():
        if not require_calibrated:
            return {"tau_prime": 0.15, "lam_prime": 18.0, "source": "dry_run_placeholder"}
        raise FileNotFoundError(
            f"Missing {cal_path}; run --stage f0 before --stage dev_qctrl / dev_main / dev_short."
        )
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    if require_calibrated:
        if cal.get("pcd_version") != PCD_VERSION:
            raise ValueError(f"Stale Q_ctrl_pcd calibration version {cal.get('pcd_version')} != {PCD_VERSION} in {cal_path}")
        if cal.get("pcd_config_hash") != expected_pcd_hash:
            raise ValueError(f"Stale top-level Q_ctrl_pcd calibration hash in {cal_path}")
        if bool(cal.get("is_smoke", False)):
            raise ValueError(f"Refusing smoke Q_ctrl_pcd calibration {cal_path} for production task")
    key = f"{fam}_{cal_ds}"
    entry = (cal.get("per_cell") or {}).get(key)
    if entry is None:
        if not require_calibrated:
            return {"tau_prime": 0.15, "lam_prime": 18.0, "source": "dry_run_placeholder"}
        raise KeyError(f"Missing calibration entry '{key}' in {cal_path}")
    if require_calibrated:
        # Strict mandatory F0 production schema check (R5-P1-06)
        for req_k in (
            "tau_prime", "lam_prime", "model", "dataset", "split", "seed",
            "precision", "checkpoint_fingerprint", "pcd_config_hash", "source_prompt_ids", "matching_pass",
        ):
            if req_k not in entry or entry.get(req_k) is None:
                raise ValueError(f"Incomplete F0 Q_ctrl_pcd calibration entry '{key}': missing '{req_k}'")
        if entry.get("model") != fam or entry.get("dataset") != cal_ds or entry.get("split") != "pilot":
            raise ValueError(f"Q_ctrl_pcd model/dataset/split mismatch for {key}: {entry.get('model')}/{entry.get('dataset')}/{entry.get('split')}")
        if int(entry.get("seed", -1)) != 101:
            raise ValueError(f"Q_ctrl_pcd seed mismatch for {key}: {entry.get('seed')} != 101")
        if entry.get("pcd_config_hash") != expected_pcd_hash:
            raise ValueError(f"Stale Q_ctrl_pcd calibration hash for {key}")
        if bool(entry.get("is_smoke", False)):
            raise ValueError(f"Refusing smoke Q_ctrl_pcd calibration entry '{key}' for non-smoke DEV run")
        if entry.get("precision") != expected_precision:
            raise ValueError(f"Q_ctrl_pcd precision mismatch for {key}: {entry.get('precision')} != {expected_precision}")
        if expected_ckpt_fp and entry.get("checkpoint_fingerprint") != expected_ckpt_fp:
            raise ValueError(f"Q_ctrl_pcd checkpoint mismatch for {key}: {entry.get('checkpoint_fingerprint')} != {expected_ckpt_fp}")
        if not isinstance(entry.get("source_prompt_ids"), list) or len(entry["source_prompt_ids"]) != 30:
            raise ValueError(f"Q_ctrl_pcd source_prompt_ids invalid for {key}: len={len(entry.get('source_prompt_ids') or [])} != 30")
        if not bool(entry.get("matching_pass", False)):
            raise ValueError(f"Q_ctrl_pcd matching_pass=False for {key}")
    return {
        "tau_prime": float(entry["tau_prime"]),
        "lam_prime": float(entry["lam_prime"]),
        "matching_pass": bool(entry.get("matching_pass", False)),
        "source": str(cal_path),
    }


def inspect_pcd_task_state(task: dict[str, Any]) -> dict[str, Any]:
    from scripts.run_benchmark import verify_manifest_integrity, verify_pcd_trace_npz

    out_dir = Path(task["out_dir"])
    meta_path = out_dir / "run_meta.json"
    pred_path = out_dir / "predictions.jsonl"
    man_path = out_dir / "config_manifest.json"
    if not meta_path.exists() or not pred_path.exists() or not man_path.exists():
        if pred_path.exists():
            try:
                _ = [json.loads(ln) for ln in pred_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            except Exception:
                return {"state": "corrupt_partial_crash", "complete": False, "reason": "corrupt_partial_predictions_jsonl"}
        return {"state": "missing", "complete": False, "reason": "missing_meta_manifest_or_preds"}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        man = json.loads(man_path.read_text(encoding="utf-8"))
    except Exception:
        return {"state": "corrupt_json", "complete": False, "reason": "corrupt_meta_or_manifest"}
    exp = task["expected_cfg"]
    ok_man, reason_man = verify_manifest_integrity(
        man,
        meta,
        expected_config_hash=exp["config_hash"],
        expected_config_payload=exp.get("config_payload"),
        expected_execution_manifest=exp.get("execution_manifest"),
        expected_ids=task["expected_ids"],
        strict_exact_ids=True,
    )
    if not ok_man:
        return {"state": "corrupt_mismatch", "complete": False, "reason": reason_man}
    exp_prec = (exp.get("config_payload") or {}).get("precision")
    if meta.get("precision") is not None and exp_prec is not None and meta.get("precision") != exp_prec:
        return {"state": "corrupt_mismatch", "complete": False, "reason": "precision_mismatch"}
    if meta.get("seed") is None or int(meta.get("seed")) != int(task["seed"]):
        return {"state": "corrupt_mismatch", "complete": False, "reason": "meta_seed_mismatch"}
    if meta.get("k") is not None and int(meta.get("k")) != int(task["k_draws"]):
        return {"state": "corrupt_k", "complete": False, "reason": "meta_k_mismatch"}
    try:
        recs = [json.loads(ln) for ln in pred_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except Exception:
        return {"state": "corrupt_jsonl", "complete": False, "reason": "corrupt_predictions_jsonl"}
    got_ids = [str(r["id"]) for r in recs]
    if got_ids != list(task["expected_ids"]):
        return {"state": "incomplete", "complete": False, "reason": f"id_count_{len(got_ids)}_vs_{len(task['expected_ids'])}"}
    if any(len(r.get("predictions", [])) != int(task["k_draws"]) for r in recs):
        return {"state": "corrupt_k", "complete": False, "reason": "k_draws_mismatch"}
    exp_steps = int(task["steps"])
    exp_bsz = int(
        (exp.get("execution_manifest") or {}).get(
            "batch_size_open" if task.get("dataset") in ("infinity_chat100", "short_suite") else "batch_size_qa"
        )
        or task["k_draws"]
    )
    exp_chunks = max(1, math.ceil(int(task["k_draws"]) / max(1, exp_bsz)))
    if any(
        (not isinstance(r.get("nfe_chunks"), list))
        or len(r["nfe_chunks"]) != exp_chunks
        or any(int(nc) != exp_steps for nc in r["nfe_chunks"])
        for r in recs
    ):
        return {"state": "corrupt_nfe", "complete": False, "reason": "nfe_chunks_mismatch"}
    need_sidecar = bool(
        exp.get("pcd_enable")
        or exp.get("require_s2_sidecar")
        or task.get("arm") in ("a2_cp15_risk18", "b1_pl15", "b2_m3_rac318", "rcd05", "tlc10")
    )
    if need_sidecar and not (out_dir / "stage2_telemetry.json").exists():
        return {"state": "incomplete", "complete": False, "reason": "missing_stage2_telemetry"}
    if need_sidecar and not exp.get("pcd_enable"):
        try:
            b_s2 = json.loads((out_dir / "stage2_telemetry.json").read_text(encoding="utf-8"))
        except Exception:
            return {"state": "corrupt_s2", "complete": False, "reason": "corrupt_baseline_stage2_telemetry"}
        if not isinstance(b_s2, dict) or not b_s2 or not ("n_steps" in b_s2 or "telemetry_type" in b_s2):
            return {"state": "corrupt_s2", "complete": False, "reason": "invalid_baseline_sidecar"}
    if exp.get("pcd_enable"):
        s2_path = out_dir / "stage2_telemetry.json"
        try:
            s2 = json.loads(s2_path.read_text(encoding="utf-8"))
        except Exception:
            return {"state": "corrupt_s2", "complete": False, "reason": "corrupt_stage2_telemetry"}
        if s2.get("telemetry_type") != "pcd":
            return {"state": "corrupt_s2", "complete": False, "reason": "wrong_telemetry_type"}
        if s2.get("pcd_version") != PCD_VERSION:
            return {"state": "corrupt_s2", "complete": False, "reason": "pcd_version_mismatch"}
        if s2.get("pcd_config_hash") != exp.get("pcd_config_hash"):
            return {"state": "corrupt_s2", "complete": False, "reason": "pcd_config_hash_mismatch"}
        expected_ntraj = len(recs) * int(task["k_draws"])
        min_row_steps = expected_ntraj * max(1, exp_steps)
        if int(s2.get("n_trajectories", 0)) != expected_ntraj or int(s2.get("row_step_count", 0)) < min_row_steps:
            return {"state": "corrupt_s2", "complete": False, "reason": "pcd_telemetry_count_mismatch"}
        if int(s2.get("pcd_nonfinite_steps", 0)) > 0:
            return {"state": "corrupt_nonfinite", "complete": False, "reason": "pcd_nonfinite_steps_gt_0"}
        for req_f in (
            "p_E_delay_trajectory", "p_E_floor_trajectory", "p_E_event_C_trajectory",
            "mean_d", "mean_w", "sum_d_per_trajectory",
            "sum_kl_delay_per_trajectory", "sum_kl_floor_per_trajectory",
        ):
            val = s2.get(req_f)
            if val is None or not math.isfinite(float(val)):
                return {"state": "corrupt_s2", "complete": False, "reason": f"nonfinite_or_missing_{req_f}"}
        pstats = s2.get("phase_stats")
        if not isinstance(pstats, dict):
            return {"state": "corrupt_s2", "complete": False, "reason": "missing_phase_stats"}
        for ph in ("early", "mid", "late"):
            ph_obj = pstats.get(ph)
            if not isinstance(ph_obj, dict):
                return {"state": "corrupt_s2", "complete": False, "reason": f"missing_phase_{ph}"}
            for ph_f in (
                "sum_w", "sum_d", "sum_kl_floor", "sum_kl_delay", "sum_kl_vs_p0",
                "sum_kl_vs_cp", "sum_exp_rbar_Q", "sum_exp_D_P0", "sum_exp_D_P", "sum_exp_D_Q",
            ):
                pv = ph_obj.get(ph_f)
                if pv is None or not math.isfinite(float(pv)):
                    return {"state": "corrupt_s2", "complete": False, "reason": f"nonfinite_phase_{ph}_{ph_f}"}
        im_dir = out_dir / "item_metrics"
        for rid in got_ids:
            tr_ok, tr_reason = verify_pcd_trace_npz(
                im_dir / f"{rid}_pcd_trace.npz",
                expected_draws=int(task["k_draws"]),
                expected_steps=exp_steps,
                require_full_steps=True,
            )
            if not tr_ok:
                return {"state": "incomplete", "complete": False, "reason": f"{tr_reason}_{rid}"}
    return {"state": "complete", "complete": True, "reason": "ok"}


def _resolve_groups_for_stage(
    stage: str,
    models: tuple[str, ...] | None,
    datasets: tuple[str, ...] | None,
    arms: tuple[str, ...] | None,
    seeds: tuple[int, ...] | None,
    include_theory: bool = False,
) -> list[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[int, ...]]]:
    ms = models if models else ("dream", "llada")
    ss = seeds if seeds else DEFAULT_DEV_SEEDS
    two_ds = datasets if datasets else ("coverageqa", "infinity_chat100")

    if stage == "dev_2x2":
        groups = [("dev_2x2", ms, two_ds, arms or PCD_2X2_ARMS, ss)]
    elif stage == "dev_controls_base":
        groups = [("dev_controls_base", ms, two_ds, arms or PCD_CONTROLS_BASE_ARMS, ss)]
    elif stage == "dev_qctrl":
        groups = [("dev_qctrl", ms, two_ds, arms or PCD_CONTROLS_QCTRL_ARMS, ss)]
    elif stage == "dev_short":
        groups = [("dev_short", ms, ("short_suite",), arms or PCD_SHORT_ARMS, ss)]
    elif stage == "dev_main":
        groups = [
            ("dev_2x2", ms, two_ds, arms or PCD_2X2_ARMS, ss),
            ("dev_qctrl", ms, two_ds, arms or PCD_CONTROLS_QCTRL_ARMS, ss),
            ("dev_controls_base", ms, two_ds, arms or PCD_CONTROLS_BASE_ARMS, ss),
            ("dev_short", ms, ("short_suite",), arms or PCD_SHORT_ARMS, ss),
        ]
    elif stage == "ablation_signal":
        groups = [("ablation_signal", ms, two_ds, arms or PCD_ABLATION_SIGNAL_ARMS, ss)]
    elif stage == "ablation_timing":
        groups = [("ablation_timing", ms, two_ds, arms or PCD_ABLATION_TIMING_ARMS, ss)]
    elif stage == "ablation_theory":
        groups = [("ablation_theory", ms, two_ds, arms or PCD_ABLATION_THEORY_ARMS, ss)]
    elif stage == "dev_ablation":
        abl_arms = PCD_ABLATION_ALL_ARMS + (PCD_ABLATION_THEORY_ARMS if include_theory else ())
        groups = [("dev_ablation", ms, two_ds, arms or abl_arms, ss)]
    else:
        raise ValueError(f"Unsupported rollout stage {stage!r}")

    for _, _, ds_g, _, _ in groups:
        validate_rcd_v2_dev_datasets(ds_g)
    return groups


def build_pcd_tasks(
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
    precision: str = "bf16",
    max_items: int | None = None,
    main_python: str | None = None,
    protocol_path: Path | None = None,
    models_dir: Path = B200_DEFAULT_MODELS_DIR,
    include_theory: bool = False,
) -> list[dict[str, Any]]:
    proto_p = _resolve_protocol_path(root, protocol_path)
    py_main = _resolve_python_exe(
        main_python,
        Path("/workspace/storage-shared/nlp/users/phuctd8/temp/diffu_venv/bin/python"),
    )
    default_pcd_hash = PCDConfig().config_hash()
    groups = _resolve_groups_for_stage(stage, models, datasets, arms, seeds, include_theory=include_theory)

    items_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
    tasks: list[dict[str, Any]] = []
    seen_out_dirs: set[str] = set()

    for group_tag, grp_models, grp_datasets, grp_arms, grp_seeds in groups:
        for seed in grp_seeds:
            for fam in grp_models:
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
                        if arm == "q_ctrl_pcd":
                            from scripts.run_benchmark import compute_checkpoint_fingerprint

                            qctrl_info = _load_pcd_qctrl_params(
                                out_root=out_root,
                                fam=fam,
                                ds=ds,
                                expected_pcd_hash=default_pcd_hash,
                                expected_precision=precision,
                                expected_ckpt_fp=compute_checkpoint_fingerprint(model_arg, rev_arg) if require_qctrl_calib else None,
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
                        elif arm in PCD_ARM_SPECS:
                            arm_flags = list(PCD_ARM_SPECS[arm])
                        else:
                            raise ValueError(f"Unknown PCD arm {arm!r}")

                        run_name = f"{fam}_{_dataset_tag(ds)}_{arm}_s{seed}"
                        out_dir = out_root / "rollout" / run_name
                        if str(out_dir) in seen_out_dirs:
                            continue
                        seen_out_dirs.add(str(out_dir))

                        cmd = [
                            py_main, "-u", str(root / "scripts" / "run_benchmark.py"),
                            "--protocol", str(proto_p),
                            "--model", model_arg,
                        ]
                        if rev_arg:
                            cmd.extend(["--revision", rev_arg])
                        cmd.extend([
                            "--arch", arch,
                            "--precision", precision,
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

                        exp_cfg = build_expected_pcd_benchmark_config(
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
                            precision=precision,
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


def _archive_cell_outside_results(cell_dir: Path, tag: str) -> Path:
    """Move a corrupt/replaced cell OUTSIDE results_root so audit rglobs never read broken JSONLs."""
    root_dir = cell_dir.parent.parent if cell_dir.parent.name == "rollout" else cell_dir.parent
    arch_base = root_dir.parent / f".{root_dir.name}_archived_corrupt"
    arch_base.mkdir(parents=True, exist_ok=True)
    bak = arch_base / f"{cell_dir.name}.{tag}_{int(time.time())}_{os.getpid()}"
    idx_u = 0
    while bak.exists():
        idx_u += 1
        bak = arch_base / f"{cell_dir.name}.{tag}_{int(time.time())}_{os.getpid()}_{idx_u}"
    cell_dir.rename(bak)
    return bak


def _try_reuse_baseline_cell(task: dict[str, Any], reuse_root: Path | None) -> bool:
    """Safely reuse an identical baseline cell ONLY after full task validation, non-overlap, and GPU match."""
    if reuse_root is None or task["arm"] not in REUSABLE_BASELINE_ARMS:
        return False
    dst = Path(task["out_dir"])
    src = reuse_root / "rollout" / dst.name
    src_res = src.resolve()
    dst_res = dst.resolve()
    if src_res == dst_res or dst_res in src_res.parents or src_res in dst_res.parents:
        return False
    if not src_res.exists():
        return False
    proxy_task = {**task, "out_dir": str(src_res)}
    src_st = inspect_pcd_task_state(proxy_task)
    if not src_st["complete"]:
        return False
    meta = json.loads((src_res / "run_meta.json").read_text(encoding="utf-8"))
    cur_gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    src_gpu = (meta.get("runtime") or {}).get("gpu")
    if cur_gpu and (not src_gpu or cur_gpu != src_gpu):
        return False

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.name}.reuse_tmp.{os.getpid()}")
    if tmp_dst.exists():
        shutil.rmtree(tmp_dst)
    try:
        shutil.copytree(src_res, tmp_dst)
        meta_dst = json.loads((tmp_dst / "run_meta.json").read_text(encoding="utf-8"))
        meta_dst["reused_from"] = str(src_res)
        (tmp_dst / "run_meta.json").write_text(json.dumps(meta_dst, indent=2), encoding="utf-8")
        if not inspect_pcd_task_state({**task, "out_dir": str(tmp_dst)})["complete"]:
            shutil.rmtree(tmp_dst)
            return False
        if dst.exists():
            _archive_cell_outside_results(dst, "pre_reuse_backup")
        tmp_dst.rename(dst)
        return True
    except Exception:
        if tmp_dst.exists():
            shutil.rmtree(tmp_dst, ignore_errors=True)
        return False


def execute_pcd_tasks(
    tasks: list[dict[str, Any]],
    *,
    root: Path,
    reuse_baseline_root: Path | None = None,
) -> dict[str, Any]:
    completed = 0
    reused = 0
    executed = 0
    for idx, task in enumerate(tasks, 1):
        st = inspect_pcd_task_state(task)
        if st["complete"]:
            completed += 1
            print(f"[SKIP COMPLETE {idx}/{len(tasks)}] {task['label']}", flush=True)
            continue
        if _try_reuse_baseline_cell(task, reuse_baseline_root):
            reused += 1
            print(f"[REUSED {idx}/{len(tasks)}] {task['label']}", flush=True)
            continue
        out_dir = Path(task["out_dir"])
        if out_dir.exists() and st["state"] != "missing":
            # Preserve prior corrupt/mismatched run safely outside results_root (04:102, P1-07)
            _archive_cell_outside_results(out_dir, f"archived_{st['state']}")
        print(f"[RUN {idx}/{len(tasks)}] {task['label']}", flush=True)
        t0 = time.perf_counter()
        subprocess.run(task["cmd"], cwd=str(root), check=True)
        post = inspect_pcd_task_state(task)
        if not post["complete"]:
            raise RuntimeError(f"Task {task['label']} failed post-run validation: {post}")
        executed += 1
        print(f"[DONE {idx}/{len(tasks)}] {task['label']} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return {"total": len(tasks), "skipped_complete": completed, "reused": reused, "executed": executed}


def _run_synthetic_pcd_check(device: str) -> dict[str, Any]:
    """Verify PCD activates cleanly and produces non-zero d on a synthetic correlated history."""
    cfg = PCDConfig()
    vocab = 32
    tbl = build_binary_role_table(vocab, stop_token_ids=[0, 1], mask_token_id=2, device=device)
    hist = PCDHistoryBuffer(1, max_len=cfg.history_len, dtype=cfg.history_dtype)
    seq_len = 8
    gen_tokens = torch.full((1, seq_len), 2, dtype=torch.long, device=device)
    gen_mask = torch.ones((1, seq_len), dtype=torch.bool, device=device)
    max_prob = torch.full((1, seq_len), 0.5, dtype=torch.float32, device=device)
    max_prob[0, 2:] = 0.2

    pa_seq = [0.6, 0.3, 0.6, 0.5, 0.5, 0.5]
    last_out: dict[str, Any] | None = None
    for s_i, pa in enumerate(pa_seq):
        sp = torch.zeros((1, seq_len, vocab), dtype=torch.float32, device=device)
        sp[0, 0, 10] = pa
        sp[0, 0, 11] = 1.0 - pa
        sp[0, 1, 12] = pa * 0.9 + (1.0 - pa) * 0.1
        sp[0, 1, 13] = 1.0 - sp[0, 1, 12]
        sp[0, 2:, 14] = 1.0
        last_out = select_pcd_positions_batch(
            max_prob=max_prob,
            sample_probs=sp,
            gen_tokens=gen_tokens,
            gen_mask=gen_mask,
            role_table=tbl,
            k_per_row=2,
            step_idx=s_i,
            total_steps=32,
            history_buffer=hist,
            config=cfg,
            generator=torch.Generator(device=device).manual_seed(42 + s_i),
        )
    assert last_out is not None
    w_val = float(last_out["metrics"]["w"][0].item())
    d_val = float(last_out["metrics"]["d"][0].item())
    if not (w_val > 0.1 and d_val > 0.0 and bool(last_out["metrics"]["delay_active"][0].item())):
        raise RuntimeError(f"Synthetic PCD activation check failed: w={w_val}, d={d_val}")
    return {"w": w_val, "d": d_val, "delay_active": True}


def run_preflight(
    *,
    root: Path,
    protocol_path: Path | None,
    models_dir: Path,
    allow_low_vram: bool = False,
) -> dict[str, Any]:
    proto_p = _resolve_protocol_path(root, protocol_path)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for PCD GPU preflight")
    dev_name = torch.cuda.get_device_name()
    vram_gb = float(torch.cuda.get_device_properties(0).total_memory / (1024**3))
    free_gb = vram_gb
    if hasattr(torch.cuda, "mem_get_info"):
        try:
            free_b, _ = torch.cuda.mem_get_info()
            free_gb = float(free_b / (1024**3))
        except Exception:
            free_gb = vram_gb
    bf16_supported = bool(torch.cuda.is_bf16_supported()) if hasattr(torch.cuda, "is_bf16_supported") else True
    disk_free_gb = float(shutil.disk_usage(root).free / (1024**3))
    synth = _run_synthetic_pcd_check("cuda")
    resolved = {}
    for fam in ("dream", "llada"):
        m_arg, r_arg = _resolve_model_arg(fam, proto_p, models_dir=models_dir)
        resolved[fam] = {"model_arg": m_arg, "revision": r_arg}
    info = {
        "gpu": dev_name,
        "vram_gb": round(vram_gb, 2),
        "free_vram_gb": round(free_gb, 2),
        "disk_free_gb": round(disk_free_gb, 2),
        "bf16_supported": bf16_supported,
        "bf16_ready": bool(vram_gb >= 20.0 and bf16_supported),
        "synthetic_pcd": synth,
        "models": resolved,
    }
    print(json.dumps(info, indent=2), flush=True)
    if not info["bf16_ready"] and not allow_low_vram:
        raise RuntimeError(
            f"GPU VRAM {info['vram_gb']} GiB < 20.0 GiB required for BF16 production DEV; pass --allow-low-vram for NF4 profiling."
        )
    return info


def _run_f0_stage(
    *,
    root: Path,
    out_root: Path,
    models: tuple[str, ...],
    datasets: tuple[str, ...],
    seed: int,
    max_items: int | None,
    protocol_path: Path | None,
    models_dir: Path,
    precision: str = "bf16",
) -> dict[str, Any]:
    from scripts.run_benchmark import compute_checkpoint_fingerprint
    from src.model_loader import load_model_and_tokenizer, unload_model
    from src.pcd_replay import calibrate_pcd_qctrl, offline_pcd_replay_cache

    proto_p = _resolve_protocol_path(root, protocol_path)
    proto = load_protocol(str(proto_p))
    f0_dir = out_root / "f0_replay"
    f0_dir.mkdir(parents=True, exist_ok=True)
    cfg = PCDConfig()

    cal_path = f0_dir / "q_ctrl_pcd_calibration.json"
    sum_path = f0_dir / "f0_replay_summary.json"
    per_cell: dict[str, Any] = {}
    summaries: dict[str, Any] = {}
    if cal_path.exists():
        old_cal = json.loads(cal_path.read_text(encoding="utf-8"))
        if old_cal.get("pcd_config_hash") == cfg.config_hash():
            per_cell.update(old_cal.get("per_cell") or {})
    if sum_path.exists():
        old_sum = json.loads(sum_path.read_text(encoding="utf-8"))
        if isinstance(old_sum, dict):
            if old_sum.get("pcd_config_hash") == cfg.config_hash() and isinstance(old_sum.get("cells"), dict):
                summaries.update(old_sum["cells"])
            elif "cells" not in old_sum:
                summaries.update(old_sum)

    for fam in models:
        _hf_id, _rev, _local, arch, _blk, _tf = MODELS[fam]
        model_arg, rev_arg = _resolve_model_arg(fam, proto_p, models_dir=models_dir)
        ckpt_fp = compute_checkpoint_fingerprint(model_arg, rev_arg)
        mspec = resolve_model_spec(model_arg, proto)
        mask_id = int(mspec["mask_token_id"])
        stop_ids = tuple(int(x) for x in mspec["stop_token_ids"])

        model, tok = load_model_and_tokenizer(
            model_arg, proto, is_diffusion=True, precision=precision, revision=rev_arg, block_diffusion=False
        )
        vocab_sz = int(getattr(model.config, "vocab_size", len(tok)))
        role_tbl = build_role_lookup_table(tok, vocab_sz, stop_ids, mask_token_id=mask_id, device=model.device)

        for ds in datasets:
            if ds == "short_suite":
                continue
            max_new, base_steps, _ = DEV_DATASET_CONFIG[ds]
            items = load_dev_split_items(root, ds, "pilot")
            if max_items is not None:
                items = items[: int(max_items)]
            pids = [str(it["id"]) for it in items]
            prompts = [format_prompt(it, proto, mode=("chat_template" if ds == "infinity_chat100" else "unified_fewshot"), tokenizer=tok) for it in items]

            t_cell0 = time.perf_counter()
            print(
                f"[F0 START] {fam}/{ds}: prompts={len(items)} steps={base_steps} precision={precision}",
                flush=True,
            )
            rep = offline_pcd_replay_cache(
                model=model,
                tokenizer=tok,
                prompts=prompts,
                prompt_ids=pids,
                arch=arch,
                role_table=role_tbl,
                max_new_tokens=max_new,
                steps=base_steps,
                seed=seed,
                config=cfg,
            )
            cal = calibrate_pcd_qctrl(rep["qctrl_records"], tau_ref=cfg.tau_ref, config=cfg)
            cal["model"] = fam
            cal["dataset"] = ds
            cal["split"] = "pilot"
            cal["precision"] = precision
            cal["checkpoint_fingerprint"] = ckpt_fp
            cal["seed"] = int(seed)
            cal["is_smoke"] = bool(max_items is not None)
            cal["source_prompt_ids"] = pids
            key = f"{fam}_{ds}"
            per_cell[key] = cal
            summaries[key] = rep["summary"]
            n_pool_states = sum(len(v) for v in rep["probe_pool"].values())
            (f0_dir / f"{key}_probe_pool.json").write_text(
                json.dumps(rep["probe_pool"]), encoding="utf-8"
            )
            peak_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0
            print(
                f"[F0 DONE] {key}: p_E_delay={rep['summary']['p_E_delay']:.3f}, p_E_P(C)={rep['summary']['p_E_event_C']:.3f}, "
                f"pool={n_pool_states}, tau'={cal['tau_prime']:.4f}, lam'={cal['lam_prime']:.4f}, "
                f"match={cal.get('matching_pass')}, elapsed={time.perf_counter() - t_cell0:.1f}s, vram={peak_gb:.2f}GB",
                flush=True,
            )
            if int(cal.get("n_states", 0)) <= 0 or n_pool_states <= 0:
                print(f"[F0 WARN] {key}: empty calibration states or probe pool.", flush=True)

        unload_model(model)
        del model, tok
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cal_payload = {
        "pcd_version": PCD_VERSION,
        "pcd_config_hash": cfg.config_hash(),
        "is_smoke": bool(max_items is not None),
        "per_cell": per_cell,
    }
    cal_path.write_text(json.dumps(cal_payload, indent=2) + "\n", encoding="utf-8")
    sum_payload = {"pcd_version": PCD_VERSION, "pcd_config_hash": cfg.config_hash(), "cells": summaries}
    sum_path.write_text(json.dumps(sum_payload, indent=2) + "\n", encoding="utf-8")
    return {"calibration": cal_payload, "summaries": summaries}


def _run_v_probe_stage(
    *,
    root: Path,
    out_root: Path,
    models: tuple[str, ...],
    datasets: tuple[str, ...],
    seed: int,
    max_states: int,
    j0_companions: int,
    protocol_path: Path | None,
    models_dir: Path,
    precision: str = "bf16",
) -> dict[str, Any]:
    from scripts.run_benchmark import compute_checkpoint_fingerprint
    from src.model_loader import load_model_and_tokenizer, unload_model
    from src.pcd_replay import run_pcd_v_probe, score_pcd_v_probe

    proto_p = _resolve_protocol_path(root, protocol_path)
    proto = load_protocol(str(proto_p))
    f0_dir = out_root / "f0_replay"
    vp_dir = out_root / "v_probe"
    vp_dir.mkdir(parents=True, exist_ok=True)
    cfg = PCDConfig()

    vp_sum_path = vp_dir / "v_probe_summary.json"
    all_scores: dict[str, Any] = {}
    if vp_sum_path.exists():
        old_vp = json.loads(vp_sum_path.read_text(encoding="utf-8"))
        if isinstance(old_vp, dict):
            all_scores.update(old_vp)
    for fam in models:
        _hf_id, _rev, _local, arch, _blk, _tf = MODELS[fam]
        model_arg, rev_arg = _resolve_model_arg(fam, proto_p, models_dir=models_dir)
        ckpt_fp = compute_checkpoint_fingerprint(model_arg, rev_arg)
        mspec = resolve_model_spec(model_arg, proto)
        mask_id = int(mspec["mask_token_id"])
        stop_ids = tuple(int(x) for x in mspec["stop_token_ids"])

        model, tok = load_model_and_tokenizer(
            model_arg, proto, is_diffusion=True, precision=precision, revision=rev_arg, block_diffusion=False
        )
        vocab_sz = int(getattr(model.config, "vocab_size", len(tok)))
        role_tbl = build_role_lookup_table(tok, vocab_sz, stop_ids, mask_token_id=mask_id, device=model.device)

        for ds in datasets:
            if ds == "short_suite":
                continue
            pool_p = f0_dir / f"{fam}_{ds}_probe_pool.json"
            if not pool_p.exists():
                raise FileNotFoundError(f"Missing {pool_p}; run --stage f0 before --stage v_probe.")
            probe_pool = json.loads(pool_p.read_text(encoding="utf-8"))
            items = load_dev_split_items(root, ds, "pilot")
            pmode = "chat_template" if ds == "infinity_chat100" else "unified_fewshot"
            prompts_by_id = {str(it["id"]): format_prompt(it, proto, mode=pmode, tokenizer=tok) for it in items}

            t_vp0 = time.perf_counter()
            print(
                f"[V_PROBE START] {fam}/{ds}: max_states={max_states} j0={j0_companions} precision={precision}",
                flush=True,
            )
            raw = run_pcd_v_probe(
                model=model,
                tokenizer=tok,
                prompts_by_id=prompts_by_id,
                probe_pool=probe_pool,
                arch=arch,
                role_table=role_tbl,
                max_states=max_states,
                j0_companions=j0_companions,
                seed=seed,
                config=cfg,
            )
            sc = score_pcd_v_probe(raw, seed=42)
            uniq_vp_pids = {str(r["prompt_id"]) for r in raw.get("records") or []}
            if raw["n_states"] > 0 and len(uniq_vp_pids) < 2:
                print(
                    f"[V_PROBE WARN] {fam}/{ds}: OOS invalid (unique_prompts={len(uniq_vp_pids)}, n_states={raw['n_states']})",
                    flush=True,
                )
            key = f"{fam}_{ds}"
            out_obj = {
                "model": fam,
                "dataset": ds,
                "split": "pilot",
                "precision": precision,
                "checkpoint_fingerprint": ckpt_fp,
                "seed": int(seed),
                "pcd_version": PCD_VERSION,
                "pcd_config_hash": cfg.config_hash(),
                "score": sc,
                "raw": raw,
            }
            (vp_dir / f"{key}_v_probe.json").write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
            all_scores[key] = sc
            sp_w = (sc.get("correlations_eval") or {}).get("w", {}).get("spearman")
            peak_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0
            print(
                f"[V_PROBE DONE] {key}: n_states={raw['n_states']}, n_prompts={len(uniq_vp_pids)}, "
                f"spearman(w, V_tilde)={sp_w}, elapsed={time.perf_counter() - t_vp0:.1f}s, vram={peak_gb:.2f}GB",
                flush=True,
            )

        unload_model(model)
        del model, tok
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    vp_sum_path.write_text(json.dumps(all_scores, indent=2) + "\n", encoding="utf-8")
    return all_scores


def _run_f2_stage(
    *,
    root: Path,
    out_root: Path,
    models: tuple[str, ...],
    seed: int,
    k_draws: int,
    max_items: int | None,
    protocol_path: Path | None,
    models_dir: Path,
    fork_modes: tuple[str, ...] = ("candidate_vs_risk_only", "policy", "forced_cf", "floor_only"),
    precision: str = "bf16",
) -> dict[str, Any]:
    from scripts.run_benchmark import compute_checkpoint_fingerprint
    from src.model_loader import load_model_and_tokenizer, unload_model
    from src.pcd_replay import run_pcd_forks, score_pcd_forks

    proto_p = _resolve_protocol_path(root, protocol_path)
    proto = load_protocol(str(proto_p))
    f2_dir = out_root / "f2_forks"
    f2_dir.mkdir(parents=True, exist_ok=True)
    cfg = PCDConfig()

    items = load_dev_split_items(root, "coverageqa", "pilot")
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
            model_arg, proto, is_diffusion=True, precision=precision, revision=rev_arg, block_diffusion=False
        )
        vocab_sz = int(getattr(model.config, "vocab_size", len(tok)))
        role_tbl = build_role_lookup_table(tok, vocab_sz, stop_ids, mask_token_id=mask_id, device=model.device)
        prompts = [format_prompt(it, proto, mode="unified_fewshot", tokenizer=tok) for it in items]

        for fmode in fork_modes:
            t_f20 = time.perf_counter()
            print(f"[F2 START] {fam}/{fmode}: prompts={len(pids)} k_draws={k_draws} seed={seed}", flush=True)
            res = run_pcd_forks(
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
                config=cfg,
                fork_mode=fmode,
            )
            scored = score_pcd_forks(res, items_by_id)
            res["model"] = fam
            res["dataset"] = "coverageqa"
            res["split"] = "pilot"
            res["precision"] = precision
            res["checkpoint_fingerprint"] = ckpt_fp
            res["is_smoke"] = bool(max_items is not None)
            res["source_prompt_ids"] = pids
            res["scored_summary"] = {k: v for k, v in scored.items() if k != "per_prompt"}
            res["scored_per_prompt"] = scored["per_prompt"]
            out_p = f2_dir / f"{fam}_covqa_pcd_{fmode}_s{seed}_forks.json"
            out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            outputs[f"{fam}_{fmode}"] = scored
            if scored["negative_control"]["has_pairs"] and not scored["negative_control"]["all_exact_match"]:
                raise RuntimeError(f"F2 negative control failed exact match for {fam} ({fmode})")
            if not scored["negative_control"]["has_pairs"]:
                print(
                    f"[F2 WARN] {fam}/{fmode}: 0 eligible pairs (n_prompts={len(pids)}); negative control unverified.",
                    flush=True,
                )
            peak_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0
            print(
                f"[F2 DONE] {fam}/{fmode}: eligible={scored['n_eligible_prompts']}/{scored['n_prompts_total']}, "
                f"m>=2={scored['n_prompts_m_ge_2']}, dU(m)={scored['equal_hit']['delta_a_minus_b']}, "
                f"elapsed={time.perf_counter() - t_f20:.1f}s, vram={peak_gb:.2f}GB",
                flush=True,
            )

        unload_model(model)
        del model, tok
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if max_items is None:
        if any(bool((sc.get("negative_control") or {}).get("has_pairs")) and not bool((sc.get("negative_control") or {}).get("all_exact_match")) for sc in outputs.values()):
            raise RuntimeError("F2 stage verification FAILED on negative control.")
        if any(int(sc.get("n_eligible_prompts", 0)) < 2 for sc in outputs.values()):
            print("[F2 WARN] Some F2 cells have < 2 eligible prompts; DEV analyzer will block strong_b_claim_pass.", flush=True)

    return outputs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=f"DEV-only PCD v{PCD_VERSION} B200/A100/L4 orchestrator")
    p.add_argument(
        "--stage",
        required=True,
        choices=[
            "preflight", "smoke", "f0", "v_probe", "f2",
            "dev_2x2", "dev_controls_base", "dev_qctrl", "dev_short", "dev_main",
            "ablation_signal", "ablation_timing", "ablation_theory", "dev_ablation",
        ],
    )
    p.add_argument("--out-root", required=True)
    p.add_argument("--models", default=None, help="Comma-separated: dream,llada")
    p.add_argument("--datasets", default=None, help="Comma-separated DEV datasets")
    p.add_argument("--arms", default=None, help="Comma-separated override arm list")
    p.add_argument("--seeds", default=None, help="Comma-separated seeds (default 101,202)")
    p.add_argument("--fork-seed", type=int, default=303)
    p.add_argument("--k-draws", type=int, default=8)
    p.add_argument("--max-items", type=int, default=None)
    p.add_argument("--vprobe-max-states", type=int, default=60)
    p.add_argument("--vprobe-j0", type=int, default=4)
    p.add_argument("--batch-size-qa", type=int, default=8)
    p.add_argument("--batch-size-open", type=int, default=8)
    p.add_argument("--precision", choices=["bf16", "nf4"], default="bf16")
    p.add_argument("--require-qctrl-calib", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--include-theory", action="store_true")
    p.add_argument("--reuse-baseline-root", default=None)
    p.add_argument("--main-python", default=None)
    p.add_argument("--protocol", default=None)
    p.add_argument("--models-dir", default=str(B200_DEFAULT_MODELS_DIR))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-low-vram", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    out_root = Path(args.out_root)
    models = tuple(m.strip() for m in args.models.split(",") if m.strip()) if args.models else None
    datasets = tuple(d.strip() for d in args.datasets.split(",") if d.strip()) if args.datasets else None
    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip()) if args.arms else None
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip()) if args.seeds else None
    proto_p = Path(args.protocol) if args.protocol else None
    models_dir = Path(args.models_dir)
    reuse_root = Path(args.reuse_baseline_root) if args.reuse_baseline_root else None

    if args.stage == "preflight":
        if args.dry_run:
            print(json.dumps({"stage": "preflight", "dry_run": True}))
            return
        run_preflight(root=ROOT, protocol_path=proto_p, models_dir=models_dir, allow_low_vram=bool(args.allow_low_vram))
        return

    if args.stage == "f0":
        if args.dry_run:
            print(json.dumps({"stage": "f0", "models": models or ("dream", "llada"), "datasets": datasets or ("coverageqa", "infinity_chat100"), "seed": 101}))
            return
        _run_f0_stage(
            root=ROOT, out_root=out_root, models=models or ("dream", "llada"),
            datasets=datasets or ("coverageqa", "infinity_chat100"), seed=101,
            max_items=args.max_items, protocol_path=proto_p, models_dir=models_dir, precision=args.precision,
        )
        return

    if args.stage == "v_probe":
        if args.dry_run:
            print(json.dumps({"stage": "v_probe", "models": models or ("dream", "llada"), "max_states": args.vprobe_max_states, "j0": args.vprobe_j0}))
            return
        _run_v_probe_stage(
            root=ROOT, out_root=out_root, models=models or ("dream", "llada"),
            datasets=datasets or ("coverageqa", "infinity_chat100"), seed=args.fork_seed,
            max_states=args.vprobe_max_states, j0_companions=args.vprobe_j0,
            protocol_path=proto_p, models_dir=models_dir, precision=args.precision,
        )
        return

    if args.stage == "f2":
        if args.dry_run:
            print(json.dumps({"stage": "f2", "models": models or ("dream", "llada"), "dataset": "coverageqa", "seed": args.fork_seed}))
            return
        _run_f2_stage(
            root=ROOT, out_root=out_root, models=models or ("dream", "llada"),
            seed=args.fork_seed, k_draws=args.k_draws, max_items=args.max_items,
            protocol_path=proto_p, models_dir=models_dir, precision=args.precision,
        )
        return

    if args.stage == "smoke":
        smoke_tasks = build_pcd_tasks(
            root=ROOT, out_root=out_root, stage="dev_2x2",
            models=models or ("dream", "llada"), datasets=("coverageqa",),
            arms=("pcd", "pcd_disabled", "a2_cp15_risk18"), seeds=(101,),
            k_draws=args.k_draws, require_qctrl_calib=False,
            batch_size_qa=min(4, args.batch_size_qa), batch_size_open=min(4, args.batch_size_open),
            precision=args.precision,
            max_items=args.max_items or 2, main_python=args.main_python,
            protocol_path=proto_p, models_dir=models_dir,
        )
        if args.dry_run:
            print(json.dumps({"stage": "smoke", "n_tasks": len(smoke_tasks), "labels": [t["label"] for t in smoke_tasks]}, indent=2))
            return
        execute_pcd_tasks(smoke_tasks, root=ROOT)
        _run_f0_stage(
            root=ROOT, out_root=out_root, models=models or ("dream", "llada"),
            datasets=("coverageqa",), seed=101, max_items=args.max_items or 2,
            protocol_path=proto_p, models_dir=models_dir, precision=args.precision,
        )
        _run_v_probe_stage(
            root=ROOT, out_root=out_root, models=models or ("dream", "llada"),
            datasets=("coverageqa",), seed=args.fork_seed, max_states=2, j0_companions=2,
            protocol_path=proto_p, models_dir=models_dir, precision=args.precision,
        )
        _run_f2_stage(
            root=ROOT, out_root=out_root, models=models or ("dream", "llada"),
            seed=args.fork_seed, k_draws=2, max_items=args.max_items or 2,
            protocol_path=proto_p, models_dir=models_dir, fork_modes=("policy",), precision=args.precision,
        )
        return

    tasks = build_pcd_tasks(
        root=ROOT, out_root=out_root, stage=args.stage,
        models=models, datasets=datasets, arms=arms, seeds=seeds,
        k_draws=args.k_draws, require_qctrl_calib=args.require_qctrl_calib,
        batch_size_qa=args.batch_size_qa, batch_size_open=args.batch_size_open,
        precision=args.precision,
        max_items=args.max_items, main_python=args.main_python,
        protocol_path=proto_p, models_dir=models_dir, include_theory=args.include_theory,
    )
    if args.dry_run:
        print(json.dumps({
            "stage": args.stage,
            "n_tasks": len(tasks),
            "labels": [t["label"] for t in tasks],
        }, indent=2))
        return
    execute_pcd_tasks(tasks, root=ROOT, reuse_baseline_root=reuse_root)


if __name__ == "__main__":
    main()
