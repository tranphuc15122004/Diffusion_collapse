#!/usr/bin/env python3
"""Fail-closed DEV Analyzer for PCD v0.3:
Zero-Leakage, Task/F0/V_probe/F2 Provenance, BGE-M3 / Mock Isolation,
Family A (2 Holm), Family B (10 Holm), Table C (18 Holm + Point + A3 NI),
2x2 (eta, beta), Strict Non-Regression Alerts, and 48/56 Ablations.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_rcd_v2 import (
    _contrast_covqa_pair,
    _contrast_infchat_pair,
    _fmt_num,
    _make_hash_mock_embedder,
    _safe_read_json,
    _sanitize_json_obj,
    _score_covqa_cell_unrounded,
    _score_infchat_cell_unrounded,
    _score_short_cell_unrounded,
    _summarize_single_arm_covqa,
    _summarize_single_arm_infchat,
    _summarize_single_arm_short,
    audit_rcd_v2_zero_leakage,
)
from scripts.analyze_stage2f import _load_bge_embedder_offline_first
from scripts.run_benchmark import verify_manifest_integrity
from scripts.run_pcd_b200 import (
    PCD_ABLATION_ALL_ARMS,
    PCD_MAIN_2TASK_ARMS,
    PCD_SHORT_ARMS,
    build_pcd_tasks,
    inspect_pcd_task_state,
)
from scripts.run_rcd_v2_b200 import B200_DEFAULT_MODELS_DIR, DEFAULT_DEV_SEEDS, load_dev_split_items
from src.metrics.stats import holm_bonferroni, paired_interaction_contrast
from src.pcd_replay import score_pcd_forks, score_pcd_v_probe
from src.pcd_sampler import PCD_VERSION, PCDConfig

F2_FORK_MODES: tuple[str, ...] = ("candidate_vs_risk_only", "policy", "forced_cf", "floor_only")


def _extract_pcd_run_diagnostics(run_dir: Path) -> dict[str, Any]:
    s2 = _safe_read_json(run_dir / "stage2_telemetry.json")
    meta = _safe_read_json(run_dir / "run_meta.json")
    return {
        "n_trajectories": int(s2.get("n_trajectories", 0)),
        "row_step_count": int(s2.get("row_step_count", 0)),
        "pcd_nonfinite_steps": int(s2.get("pcd_nonfinite_steps", 0)),
        "near_rank_threshold_steps": int(s2.get("near_rank_threshold_steps", 0)),
        "hist_mem_bytes_peak": int(s2.get("hist_mem_bytes_peak", 0)),
        "p_E_delay_trajectory": float(s2.get("p_E_delay_trajectory", 0.0)),
        "p_E_floor_trajectory": float(s2.get("p_E_floor_trajectory", 0.0)),
        "p_E_event_C_trajectory": float(s2.get("p_E_event_C_trajectory", 0.0)),
        "sum_d_per_trajectory": float(s2.get("sum_d_per_trajectory", 0.0)),
        "sum_kl_delay_per_trajectory": float(s2.get("sum_kl_delay_per_trajectory", 0.0)),
        "sum_kl_floor_per_trajectory": float(s2.get("sum_kl_floor_per_trajectory", 0.0)),
        "mean_d": float(s2.get("mean_d", 0.0)),
        "mean_w": float(s2.get("mean_w", 0.0)),
        "skip_reasons": dict(s2.get("skip_reasons", {})),
        "phase_stats": dict(s2.get("phase_stats", {})),
        "mean_nfe": meta.get("mean_nfe"),
        "peak_vram_gb": meta.get("peak_vram_gb"),
        "run_sec": meta.get("run_sec"),
    }


def _deep_approx_equal(a: Any, b: Any, *, rel_tol: float = 1e-9, abs_tol: float = 1e-12) -> bool:
    """Recursively compare nested JSON/numeric structures, treating NaN == NaN and enforcing tolerance."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        if math.isnan(fa) or math.isnan(fb):
            return False
        return math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=abs_tol)
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_deep_approx_equal(a[k], b[k], rel_tol=rel_tol, abs_tol=abs_tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(_deep_approx_equal(x, y, rel_tol=rel_tol, abs_tol=abs_tol) for x, y in zip(a, b))
    return a == b


def _audit_pcd_zero_leakage(root: Path, results_root: Path, *, allow_incomplete: bool = False) -> dict[str, Any]:
    """Combine audit_rcd_v2_zero_leakage with dataset-scoped PCD probe_pool, v_probe, and f2 ID scans."""
    truncated_jsonl_files: list[str] = []
    manifest = json.loads((root / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    splits = manifest["splits"]
    sealed_non_dev_ids = (
        set(splits["coverageqa"]["val_unseen"])
        | set(splits["coverageqa"]["test_unseen"])
        | set(splits["infinity_chat100"]["val_unseen"])
        | set(splits["infinity_chat100"]["test_unseen"])
    )
    cov_allowed = set(splits["coverageqa"]["dev_touched"])
    inf_allowed = set(splits["infinity_chat100"]["dev_touched"])
    short_suite_p = root / "data" / "short_answer_suite.jsonl"
    short_allowed = (
        {str(json.loads(ln)["id"]) for ln in short_suite_p.read_text(encoding="utf-8").splitlines() if ln.strip()}
        if short_suite_p.exists()
        else set()
    )
    allowed_ids = cov_allowed | inf_allowed | short_allowed
    allowed_splits = {"pilot", "short_suite", "smoke10"}

    try:
        base = dict(audit_rcd_v2_zero_leakage(root, results_root))
    except json.JSONDecodeError:
        if not allow_incomplete:
            raise
        leaked_ids: set[str] = set()
        unexpected_ids: set[str] = set()
        flagged_meta_splits: list[str] = []
        n_files = 0
        if results_root.exists():
            for mp in sorted(results_root.rglob("run_meta.json")):
                try:
                    mobj = json.loads(mp.read_text(encoding="utf-8"))
                    sp = str(mobj.get("split") or "")
                    if sp not in allowed_splits:
                        flagged_meta_splits.append(f"{mp}:{sp}")
                except json.JSONDecodeError:
                    truncated_jsonl_files.append(str(mp))
            for pf in sorted(results_root.rglob("predictions.jsonl")):
                n_files += 1
                for ln in pf.read_text(encoding="utf-8", errors="replace").splitlines():
                    ln_s = ln.strip()
                    if not ln_s:
                        continue
                    try:
                        obj = json.loads(ln_s)
                        rid = str(obj.get("id") or "")
                        if rid in sealed_non_dev_ids:
                            leaked_ids.add(rid)
                        if allowed_ids and rid and rid not in allowed_ids:
                            unexpected_ids.add(rid)
                    except json.JSONDecodeError:
                        truncated_jsonl_files.append(str(pf))
            for fp in sorted(results_root.rglob("*_forks.json")):
                try:
                    fobj_s = json.loads(fp.read_text(encoding="utf-8"))
                    sp_f = str(fobj_s.get("split") or "")
                    if sp_f and sp_f not in allowed_splits:
                        flagged_meta_splits.append(f"{fp}:{sp_f}")
                    for pv in (
                        [fk.get("prompt_id") for fk in (fobj_s.get("forks") or [])]
                        + [ip.get("prompt_id") for ip in (fobj_s.get("ineligible_prompts") or [])]
                        + list(fobj_s.get("source_prompt_ids") or [])
                    ):
                        rid = str(pv or "")
                        if rid in sealed_non_dev_ids:
                            leaked_ids.add(rid)
                        if allowed_ids and rid and rid not in allowed_ids:
                            unexpected_ids.add(rid)
                except json.JSONDecodeError:
                    truncated_jsonl_files.append(str(fp))
        base = {
            "prediction_files_scanned": n_files,
            "non_dev_ids_found": sorted(leaked_ids),
            "unexpected_ids_found": sorted(unexpected_ids),
            "flagged_meta_splits": flagged_meta_splits,
            "clean_zero_leakage": bool(not leaked_ids and not unexpected_ids and not flagged_meta_splits),
        }

    extra_non_dev: set[str] = set()
    extra_unexpected: set[str] = set()
    cross_dataset_mismatch: list[str] = []
    n_probe_pools = 0
    n_v_probes = 0

    def _check_pid(pid_val: Any, *, expected_ds: str | None = None, src_label: str = "") -> None:
        rid = str(pid_val or "")
        if not rid:
            return
        if rid in sealed_non_dev_ids:
            extra_non_dev.add(rid)
        if allowed_ids and rid not in allowed_ids:
            extra_unexpected.add(rid)
        if expected_ds == "coverageqa" and cov_allowed and rid not in cov_allowed:
            cross_dataset_mismatch.append(f"{src_label}:{rid}")
        elif expected_ds == "infinity_chat100" and inf_allowed and rid not in inf_allowed:
            cross_dataset_mismatch.append(f"{src_label}:{rid}")

    def _infer_ds_from_name(name: str) -> str | None:
        if "coverageqa" in name or "_covqa_" in name:
            return "coverageqa"
        if "infinity_chat100" in name or "_infchat_" in name:
            return "infinity_chat100"
        return None

    f0_dir = results_root / "f0_replay"
    if f0_dir.exists():
        for pp in sorted(f0_dir.glob("*_probe_pool.json")):
            n_probe_pools += 1
            ds_hint = _infer_ds_from_name(pp.name)
            obj = json.loads(pp.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                for arr in obj.values():
                    if isinstance(arr, list):
                        for rec in arr:
                            if isinstance(rec, dict):
                                _check_pid(rec.get("prompt_id"), expected_ds=ds_hint, src_label=pp.name)
            elif isinstance(obj, list):
                for rec in obj:
                    if isinstance(rec, dict):
                        _check_pid(rec.get("prompt_id"), expected_ds=ds_hint, src_label=pp.name)

    vp_dir = results_root / "v_probe"
    if vp_dir.exists():
        for vp in sorted(vp_dir.glob("*_v_probe.json")):
            n_v_probes += 1
            ds_hint = _infer_ds_from_name(vp.name)
            obj = json.loads(vp.read_text(encoding="utf-8"))
            raw = obj.get("raw") if isinstance(obj, dict) else None
            if isinstance(raw, dict):
                for rec in raw.get("records") or []:
                    if isinstance(rec, dict):
                        _check_pid(rec.get("prompt_id"), expected_ds=ds_hint, src_label=vp.name)

    base["pcd_probe_pool_files"] = n_probe_pools
    base["pcd_v_probe_files"] = n_v_probes
    base["pcd_truncated_jsonl_files"] = sorted(set(truncated_jsonl_files))
    base["pcd_extra_non_dev_ids"] = sorted(extra_non_dev)
    base["pcd_extra_unexpected_ids"] = sorted(extra_unexpected)
    base["pcd_cross_dataset_mismatch"] = sorted(set(cross_dataset_mismatch))
    base["clean_zero_leakage"] = bool(
        base.get("clean_zero_leakage", False)
        and not extra_non_dev
        and not extra_unexpected
        and not cross_dataset_mismatch
    )
    return base


def _is_finite_num(val: Any) -> bool:
    if val is None:
        return False
    try:
        return math.isfinite(float(val))
    except Exception:
        return False


def analyze_pcd_dev(
    *,
    root: Path,
    results_root: Path,
    models: tuple[str, ...] = ("dream", "llada"),
    seeds: tuple[int, ...] = DEFAULT_DEV_SEEDS,
    precision: str = "bf16",
    batch_size_qa: int = 8,
    batch_size_open: int = 8,
    protocol_path: Path | None = None,
    models_dir: Path = B200_DEFAULT_MODELS_DIR,
    use_mock_embedder: bool = False,
    allow_incomplete: bool = False,
    require_ablations: bool = False,
    require_theory_ablation: bool = False,
) -> dict[str, Any]:
    if require_theory_ablation:
        require_ablations = True
    zero_leak = _audit_pcd_zero_leakage(root, results_root, allow_incomplete=bool(allow_incomplete))
    if not zero_leak["clean_zero_leakage"]:
        raise RuntimeError(f"Zero-leakage audit FAILED: {zero_leak}")

    expected_pcd_hash = PCDConfig().config_hash()
    manifest_lock = json.loads((root / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    canon_cov_ids = [str(x) for x in manifest_lock["splits"]["coverageqa"]["dev_touched"]]
    canon_inf_ids = [str(x) for x in manifest_lock["splits"]["infinity_chat100"]["dev_touched"]]

    cov_list = load_dev_split_items(root, "coverageqa", "pilot")
    inf_list = load_dev_split_items(root, "infinity_chat100", "pilot")
    short_list = load_dev_split_items(root, "short_suite", "short_suite")
    cov_items = {str(it["id"]): it for it in cov_list}
    inf_items = {str(it["id"]): it for it in inf_list}
    short_items = {str(it["id"]): it for it in short_list}
    cov_qids = list(cov_items.keys())
    inf_qids = list(inf_items.keys())
    short_qids = list(short_items.keys())

    dev_split_errors: list[str] = []
    if len(cov_list) != 30 or len(cov_items) != 30 or set(cov_qids) != set(canon_cov_ids):
        dev_split_errors.append(f"coverageqa_dev_split_mismatch:n={len(cov_list)},uniq={len(cov_items)}")
    if len(inf_list) != 30 or len(inf_items) != 30 or set(inf_qids) != set(canon_inf_ids):
        dev_split_errors.append(f"infchat_dev_split_mismatch:n={len(inf_list)},uniq={len(inf_items)}")
    if len(short_list) != 24 or len(short_items) != 24:
        dev_split_errors.append(f"short_suite_dev_split_mismatch:n={len(short_list)},uniq={len(short_items)}")

    # 1. Check main rollout cells (default 116 cells: 2 models x 2 seeds)
    main_tasks = build_pcd_tasks(
        root=root,
        out_root=results_root,
        stage="dev_main",
        models=models,
        seeds=seeds,
        precision=precision,
        batch_size_qa=batch_size_qa,
        batch_size_open=batch_size_open,
        protocol_path=protocol_path,
        models_dir=models_dir,
        require_qctrl_calib=False,
    )
    missing_cells: list[str] = []
    nonfinite_cells: list[str] = []
    valid_main_keys: set[tuple[str, str, str, int]] = set()
    cell_map: dict[tuple[str, str, str, int], Path] = {}
    rollout_ckpt_fps: dict[str, set[str]] = {fam: set() for fam in models}
    for t in main_tasks:
        st = inspect_pcd_task_state(t)
        ck = (t["family"], t["dataset"], t["arm"], int(t["seed"]))
        cell_map[ck] = Path(t["out_dir"])
        if st["complete"]:
            man_data = _safe_read_json(Path(t["out_dir"]) / "config_manifest.json")
            meta_data = _safe_read_json(Path(t["out_dir"]) / "run_meta.json")
            exp_cfg_t = t["expected_cfg"]
            ok_rm, reason_rm = verify_manifest_integrity(
                man_data,
                meta_data,
                expected_config_hash=exp_cfg_t["config_hash"],
                expected_config_payload=exp_cfg_t.get("config_payload"),
                expected_execution_manifest=exp_cfg_t.get("execution_manifest"),
                expected_ids=t["expected_ids"],
                strict_exact_ids=True,
            )
            if not ok_rm:
                missing_cells.append(f"{t['label']}:{reason_rm}")
                continue
            valid_main_keys.add(ck)
            ckpt_fp = (man_data.get("execution_manifest") or {}).get("checkpoint_fingerprint")
            if not ckpt_fp:
                ckpt_fp = (exp_cfg_t.get("execution_manifest") or {}).get("checkpoint_fingerprint")
            if ckpt_fp:
                rollout_ckpt_fps.setdefault(t["family"], set()).add(str(ckpt_fp))
        else:
            missing_cells.append(f"{t['label']}:{st['reason']}")
        if st["reason"] == "pcd_nonfinite_steps_gt_0":
            nonfinite_cells.append(t["label"])

    expected_ckpt_fp: dict[str, str] = {}
    for fam in models:
        fps = rollout_ckpt_fps.get(fam) or set()
        if len(fps) == 1:
            expected_ckpt_fp[fam] = next(iter(fps))

    # 2. Check F0 & Q_ctrl_pcd calibration completeness & cross-stage provenance (P0-04)
    f0_dir = results_root / "f0_replay"
    cal_path = f0_dir / "q_ctrl_pcd_calibration.json"
    cal_data = _safe_read_json(cal_path)
    missing_mechanism: list[str] = list(dev_split_errors)
    for fam in models:
        fps = rollout_ckpt_fps.get(fam) or set()
        if len(fps) > 1:
            missing_mechanism.append(f"rollout_ckpt_inconsistent:{fam}:{sorted(fps)}")
        elif not fps and not missing_cells:
            missing_mechanism.append(f"rollout_ckpt_missing:{fam}")

    qctrl_matching_pass_all = bool(cal_path.exists())
    if cal_path.exists():
        if cal_data.get("pcd_version") != PCD_VERSION or cal_data.get("pcd_config_hash") != expected_pcd_hash:
            missing_mechanism.append("f0_cal:pcd_version_or_hash_mismatch")
            qctrl_matching_pass_all = False
        if bool(cal_data.get("is_smoke", False)):
            missing_mechanism.append("f0_cal:top_level_is_smoke")
            qctrl_matching_pass_all = False
    per_cell_cal = cal_data.get("per_cell") or {}
    for fam in models:
        for ds in ("coverageqa", "infinity_chat100"):
            key = f"{fam}_{ds}"
            ent = per_cell_cal.get(key)
            if not isinstance(ent, dict) or not _is_finite_num(ent.get("tau_prime")) or not _is_finite_num(ent.get("lam_prime")):
                missing_mechanism.append(f"f0_cal:{key}:missing")
                qctrl_matching_pass_all = False
            else:
                if ent.get("model") != fam:
                    missing_mechanism.append(f"f0_cal:{key}:model_mismatch")
                    qctrl_matching_pass_all = False
                if ent.get("dataset") != ds:
                    missing_mechanism.append(f"f0_cal:{key}:dataset_mismatch")
                    qctrl_matching_pass_all = False
                if ent.get("split") != "pilot":
                    missing_mechanism.append(f"f0_cal:{key}:split_mismatch")
                    qctrl_matching_pass_all = False
                exp_ds_qids = set(cov_qids if ds == "coverageqa" else inf_qids)
                src_pids = ent.get("source_prompt_ids")
                if not isinstance(src_pids, list) or set(str(x) for x in src_pids) != exp_ds_qids:
                    missing_mechanism.append(f"f0_cal:{key}:source_prompt_ids_mismatch")
                    qctrl_matching_pass_all = False
                if ent.get("pcd_config_hash") != expected_pcd_hash:
                    missing_mechanism.append(f"f0_cal:{key}:hash_mismatch")
                    qctrl_matching_pass_all = False
                if ent.get("precision") != precision:
                    missing_mechanism.append(f"f0_cal:{key}:precision_mismatch")
                    qctrl_matching_pass_all = False
                if int(ent.get("seed", -1)) != 101:
                    missing_mechanism.append(f"f0_cal:{key}:seed_mismatch")
                    qctrl_matching_pass_all = False
                ent_fp = ent.get("checkpoint_fingerprint")
                if not ent_fp or (fam in expected_ckpt_fp and ent_fp != expected_ckpt_fp[fam]):
                    missing_mechanism.append(f"f0_cal:{key}:checkpoint_mismatch")
                    qctrl_matching_pass_all = False
                if bool(ent.get("is_smoke", False)):
                    missing_mechanism.append(f"f0_cal:{key}:is_smoke")
                    qctrl_matching_pass_all = False
                n_st = int(ent.get("n_states", 0))
                t_kl, a_kl = ent.get("target_kl"), ent.get("achieved_kl")
                t_rb, a_rb = ent.get("target_rbar"), ent.get("achieved_rbar")
                if n_st <= 0 or not all(_is_finite_num(x) for x in (t_kl, a_kl, t_rb, a_rb)):
                    missing_mechanism.append(f"f0_cal:{key}:missing_residuals_or_n_states")
                    qctrl_matching_pass_all = False
                else:
                    kl_ok = abs(float(a_kl) - float(t_kl)) <= max(0.10 * abs(float(t_kl)), 0.001)
                    rb_ok = abs(float(a_rb) - float(t_rb)) <= max(0.10 * abs(float(t_rb)), 1e-5)
                    if not (kl_ok and rb_ok and bool(ent.get("matching_pass", False))):
                        qctrl_matching_pass_all = False
            pool_p = f0_dir / f"{key}_probe_pool.json"
            if not pool_p.exists():
                missing_mechanism.append(f"f0_pool:{key}:missing")
            else:
                try:
                    pool_obj = json.loads(pool_p.read_text(encoding="utf-8"))
                    n_pool = sum(len(v) for v in pool_obj.values() if isinstance(v, list)) if isinstance(pool_obj, dict) else 0
                    if n_pool <= 0:
                        missing_mechanism.append(f"f0_pool:{key}:empty")
                except Exception:
                    missing_mechanism.append(f"f0_pool:{key}:corrupt")

    # 3. Check V_probe completeness, cross-stage provenance, & score integrity (P0-04 + P1-05)
    vp_dir = results_root / "v_probe"
    vp_summary_path = vp_dir / "v_probe_summary.json"
    vp_summary = _safe_read_json(vp_summary_path)
    if not vp_summary_path.exists():
        missing_mechanism.append("v_probe_summary:missing")
    v_probe_oos_valid_all = bool(vp_summary_path.exists())
    for fam in models:
        for ds in ("coverageqa", "infinity_chat100"):
            key = f"{fam}_{ds}"
            sc = vp_summary.get(key)
            vp_file = vp_dir / f"{key}_v_probe.json"
            if not isinstance(sc, dict) or int(sc.get("n_states", 0)) <= 0:
                missing_mechanism.append(f"v_probe:{key}:missing_or_empty")
                v_probe_oos_valid_all = False
                continue
            if not vp_file.exists():
                missing_mechanism.append(f"v_probe:{key}:raw_file_missing")
                v_probe_oos_valid_all = False
                continue
            try:
                vp_obj = json.loads(vp_file.read_text(encoding="utf-8"))
                raw_vp = vp_obj.get("raw") or {}
                if vp_obj.get("model") != fam or vp_obj.get("dataset") != ds or vp_obj.get("split") != "pilot":
                    missing_mechanism.append(f"v_probe:{key}:model_ds_or_split_mismatch")
                    v_probe_oos_valid_all = False
                if vp_obj.get("precision") != precision:
                    missing_mechanism.append(f"v_probe:{key}:precision_mismatch")
                    v_probe_oos_valid_all = False
                if int(vp_obj.get("seed", -1)) != 303:
                    missing_mechanism.append(f"v_probe:{key}:seed_mismatch")
                    v_probe_oos_valid_all = False
                vp_fp = vp_obj.get("checkpoint_fingerprint")
                if not vp_fp or (fam in expected_ckpt_fp and vp_fp != expected_ckpt_fp[fam]):
                    missing_mechanism.append(f"v_probe:{key}:checkpoint_mismatch")
                    v_probe_oos_valid_all = False
                if (
                    vp_obj.get("pcd_config_hash") != expected_pcd_hash
                    or raw_vp.get("pcd_config_hash") != expected_pcd_hash
                    or raw_vp.get("pcd_version") != PCD_VERSION
                ):
                    missing_mechanism.append(f"v_probe:{key}:version_or_hash_mismatch")
                    v_probe_oos_valid_all = False
                raw_recs = raw_vp.get("records") or []
                uniq_raw_pids = {str(rec.get("prompt_id") or "") for rec in raw_recs if rec.get("prompt_id")}
                if len(raw_recs) != int(sc.get("n_states", 0)) or len(uniq_raw_pids) < 2 or len(uniq_raw_pids) != int(sc.get("n_prompts", 0)):
                    missing_mechanism.append(f"v_probe:{key}:raw_summary_count_or_prompts_mismatch")
                    v_probe_oos_valid_all = False
                if not _deep_approx_equal(vp_obj.get("score"), sc):
                    missing_mechanism.append(f"v_probe:{key}:score_summary_mismatch")
                    v_probe_oos_valid_all = False
                recomp_vp = score_pcd_v_probe(raw_vp, seed=42)
                if not _deep_approx_equal(recomp_vp, sc):
                    missing_mechanism.append(f"v_probe:{key}:recomputed_score_mismatch")
                    v_probe_oos_valid_all = False
                elif (
                    not bool(recomp_vp.get("out_of_sample_valid", False))
                    or int(recomp_vp.get("n_prompts", 0)) != int(sc.get("n_prompts", 0))
                    or int((recomp_vp.get("a3_calibration") or {}).get("n_a3_eval_states", 0)) <= 0
                ):
                    missing_mechanism.append(f"v_probe:{key}:recomputed_oos_mismatch")
                    v_probe_oos_valid_all = False
                else:
                    vp_summary[key] = recomp_vp
            except Exception:
                missing_mechanism.append(f"v_probe:{key}:corrupt")
                v_probe_oos_valid_all = False
            a3_blk = sc.get("a3_calibration") or {}
            n_a3_ev = int(a3_blk.get("n_a3_eval_states", 0))
            if (
                int(sc.get("n_prompts", 0)) < 2
                or not bool(sc.get("out_of_sample_valid", False))
                or n_a3_ev <= 0
                or not _is_finite_num(a3_blk.get("eval_violation_rate_at_delta"))
            ):
                missing_mechanism.append(f"v_probe:{key}:invalid_oos_or_zero_a3")
                v_probe_oos_valid_all = False

    # 4. Check F2 forks completeness & cross-stage provenance/neg_ctrl verification (P0-04)
    f2_dir = results_root / "f2_forks"
    f2_scores: dict[str, Any] = {}
    cov_qid_set = set(cov_qids)
    for fam in models:
        for fmode in F2_FORK_MODES:
            fp = f2_dir / f"{fam}_covqa_pcd_{fmode}_s303_forks.json"
            if not fp.exists():
                missing_mechanism.append(f"f2:{fam}_{fmode}:missing")
                continue
            fobj = json.loads(fp.read_text(encoding="utf-8"))
            if fobj.get("fork_mode") != fmode:
                missing_mechanism.append(f"f2:{fam}_{fmode}:fork_mode_mismatch")
            if fobj.get("model") != fam or fobj.get("dataset") != "coverageqa" or fobj.get("split") != "pilot":
                missing_mechanism.append(f"f2:{fam}_{fmode}:model_dataset_or_split_mismatch")
            if fobj.get("precision") != precision:
                missing_mechanism.append(f"f2:{fam}_{fmode}:precision_mismatch")
            f2_fp = fobj.get("checkpoint_fingerprint")
            if not f2_fp or (fam in expected_ckpt_fp and f2_fp != expected_ckpt_fp[fam]):
                missing_mechanism.append(f"f2:{fam}_{fmode}:checkpoint_mismatch")
            if int(fobj.get("seed", -1)) != 303 or int(fobj.get("k_draws", 0)) != 8 or bool(fobj.get("is_smoke", False)):
                missing_mechanism.append(f"f2:{fam}_{fmode}:seed_k_or_smoke_mismatch")
            if fobj.get("pcd_version") != PCD_VERSION or fobj.get("pcd_config_hash") != expected_pcd_hash:
                missing_mechanism.append(f"f2:{fam}_{fmode}:version_or_hash_mismatch")
            if "source_prompt_ids" in fobj and set(str(x) for x in (fobj.get("source_prompt_ids") or [])) != cov_qid_set:
                missing_mechanism.append(f"f2:{fam}_{fmode}:source_prompt_ids_mismatch")

            forks_list = list(fobj.get("forks") or [])
            inelig_list = list(fobj.get("ineligible_prompts") or [])
            elig_pids = {str(r.get("prompt_id") or "") for r in forks_list}
            inelig_pids = {str(r.get("prompt_id") or "") for r in inelig_list}
            if elig_pids & inelig_pids:
                missing_mechanism.append(f"f2:{fam}_{fmode}:prompt_overlap")
            if (elig_pids | inelig_pids) != cov_qid_set:
                missing_mechanism.append(f"f2:{fam}_{fmode}:prompt_coverage_mismatch")
            if int(fobj.get("n_prompts_total", -1)) != len(cov_qids):
                missing_mechanism.append(f"f2:{fam}_{fmode}:n_prompts_total_mismatch")
            if int(fobj.get("n_eligible_prompts", -1)) != len(elig_pids):
                missing_mechanism.append(f"f2:{fam}_{fmode}:n_eligible_prompts_mismatch")
            if len(elig_pids) < 2:
                missing_mechanism.append(f"f2:{fam}_{fmode}:insufficient_eligible_prompts")

            row_neg_bad = any(
                not bool(r.get("neg_ctrl_exact", False))
                or not isinstance((r.get("arm_b") or {}).get("gen_ids"), list)
                or not isinstance(r.get("neg_ctrl_slots"), list)
                or r.get("neg_ctrl_slots") != (r.get("arm_b") or {}).get("slots")
                or not isinstance(r.get("neg_ctrl_gen_ids"), list)
                or r.get("neg_ctrl_gen_ids") != (r.get("arm_b") or {}).get("gen_ids")
                for r in forks_list
            )
            missing_cov_ids = [str(r.get("prompt_id") or "") for r in forks_list if str(r.get("prompt_id") or "") not in cov_items]
            if missing_cov_ids:
                missing_mechanism.append(f"f2:{fam}_{fmode}:missing_cov_items:{len(set(missing_cov_ids))}")
                continue
            sc = score_pcd_forks(fobj, cov_items)
            if int(sc.get("n_eligible_prompts", -1)) != len(elig_pids):
                missing_mechanism.append(f"f2:{fam}_{fmode}:scored_eligible_mismatch")
            if row_neg_bad:
                sc["negative_control"]["all_exact_match"] = False
            f2_scores[f"{fam}_{fmode}"] = sc
            neg = sc.get("negative_control") or {}
            if not (neg.get("has_pairs") and neg.get("all_exact_match")):
                missing_mechanism.append(f"f2:{fam}_{fmode}:neg_ctrl_fail")
            if sc.get("incomplete_draw_prompts"):
                missing_mechanism.append(f"f2:{fam}_{fmode}:incomplete_draws")

    # 5. Load embedder cleanly (unpacking (encode, mdl) tuple from real loader: P0-01) and score ONLY valid cells (P1-07)
    if use_mock_embedder:
        embedder = _make_hash_mock_embedder(dim=128)
        embedder_mode = "mock_hash"
    else:
        bge_loaded = _load_bge_embedder_offline_first(root)
        embedder = bge_loaded[0] if isinstance(bge_loaded, tuple) else bge_loaded
        embedder_mode = "bge_m3"

    cov_cells: dict[tuple[str, str, int], dict[str, Any]] = {}
    inf_cells: dict[tuple[str, str, int], dict[str, Any]] = {}
    short_cells: dict[tuple[str, str, int], dict[str, Any]] = {}
    pcd_diags: dict[str, Any] = {}
    qctrl_diags: dict[str, Any] = {}

    for ck in sorted(valid_main_keys):
        fam, ds, arm, seed = ck
        run_dir = cell_map[ck]
        if ds == "coverageqa":
            if any(str(q) not in cov_items for q in cov_qids):
                missing_mechanism.append(f"covqa_items_incomplete:{fam}_{arm}_s{seed}")
                continue
            cov_cells[(fam, arm, seed)] = _score_covqa_cell_unrounded(run_dir, cov_qids, cov_items)
        elif ds == "infinity_chat100":
            inf_cells[(fam, arm, seed)] = _score_infchat_cell_unrounded(run_dir, inf_qids, embedder)
        elif ds == "short_suite":
            short_cells[(fam, arm, seed)] = _score_short_cell_unrounded(run_dir, short_qids, short_items)
        if arm.startswith("pcd"):
            pcd_diags[f"{fam}_{ds}_{arm}_s{seed}"] = _extract_pcd_run_diagnostics(run_dir)
        elif arm == "q_ctrl_pcd":
            qctrl_diags[f"{fam}_{ds}_s{seed}"] = _safe_read_json(run_dir / "stage2_telemetry.json")

    # 6. Arm summaries
    arm_summaries: dict[str, Any] = {"coverageqa": {}, "infinity_chat100": {}, "short_suite": {}}
    for fam in models:
        for arm in PCD_MAIN_2TASK_ARMS:
            c_by_s = {s: cov_cells[(fam, arm, s)] for s in seeds if (fam, arm, s) in cov_cells}
            if len(c_by_s) == len(seeds):
                arm_summaries["coverageqa"][f"{fam}_{arm}"] = _summarize_single_arm_covqa(c_by_s, cov_qids, seeds)
            i_by_s = {s: inf_cells[(fam, arm, s)] for s in seeds if (fam, arm, s) in inf_cells}
            if len(i_by_s) == len(seeds):
                arm_summaries["infinity_chat100"][f"{fam}_{arm}"] = _summarize_single_arm_infchat(i_by_s, inf_qids, seeds)
        for arm in PCD_SHORT_ARMS:
            s_by_s = {s: short_cells[(fam, arm, s)] for s in seeds if (fam, arm, s) in short_cells}
            if len(s_by_s) == len(seeds):
                arm_summaries["short_suite"][f"{fam}_{arm}"] = _summarize_single_arm_short(s_by_s, short_qids, seeds)

    def _cov_pair(fam: str, ref_arm: str) -> dict[str, Any]:
        cand = {s: cov_cells[(fam, "pcd", s)] for s in seeds if (fam, "pcd", s) in cov_cells}
        ref = {s: cov_cells[(fam, ref_arm, s)] for s in seeds if (fam, ref_arm, s) in cov_cells}
        if len(cand) == len(seeds) and len(ref) == len(seeds):
            return _contrast_covqa_pair(cand, ref, cov_qids, seeds)
        return {}

    def _inf_pair(fam: str, ref_arm: str) -> dict[str, Any]:
        cand = {s: inf_cells[(fam, "pcd", s)] for s in seeds if (fam, "pcd", s) in inf_cells}
        ref = {s: inf_cells[(fam, ref_arm, s)] for s in seeds if (fam, ref_arm, s) in inf_cells}
        if len(cand) == len(seeds) and len(ref) == len(seeds):
            return _contrast_infchat_pair(cand, ref, inf_qids, seeds)
        return {}

    # 7. Family A (2 Holm tests: pcd vs b2_m3_rac318 SVP) + A1/A2/A3/A4 checks
    fam_a_pvals: list[float] = []
    fam_a_details: dict[str, Any] = {}
    fam_a_complete = bool(models)
    for fam in models:
        c_m3 = _inf_pair(fam, "b2_m3_rac318")
        c_det_i = _inf_pair(fam, "b0_det")
        c_det_c = _cov_pair(fam, "b0_det")
        s_pcd_i = arm_summaries["infinity_chat100"].get(f"{fam}_pcd") or {}
        s_pcd_s = arm_summaries["short_suite"].get(f"{fam}_pcd") or {}
        ready_a = bool(c_m3 and c_det_i and c_det_c and s_pcd_i.get("complete") and s_pcd_s.get("complete"))
        p_svp = float(c_m3["delta_svp_p"]) if (c_m3 and _is_finite_num(c_m3.get("delta_svp_p"))) else float("nan")
        if not ready_a or not _is_finite_num(p_svp):
            fam_a_complete = False
        fam_a_pvals.append(p_svp)
        a1 = bool(c_det_i and float(c_det_i["delta_svp_mean"]) > 0.0 and float(c_det_i["delta_distinct_k_greedy_mean"]) > 0.0)
        a3 = bool(c_det_c and float(c_det_c["delta_recall_mean"]) > 0.0 and bool(c_det_c["ni_pass_ci"]))
        rep4_inf = float(s_pcd_i["rep4"]["mean"]) if s_pcd_i.get("complete") else float("nan")
        sh_comp = float(s_pcd_s["compliance"]["mean"]) if s_pcd_s.get("complete") else float("nan")
        sh_rep4 = float(s_pcd_s["rep4"]["mean"]) if s_pcd_s.get("complete") else float("nan")
        a4 = bool(_is_finite_num(sh_comp) and sh_comp >= 0.85 and _is_finite_num(rep4_inf) and rep4_inf < 0.02 and _is_finite_num(sh_rep4) and sh_rep4 < 0.02)
        fam_a_details[fam] = {
            "complete": ready_a,
            "a1_inf_vs_det_pass": a1,
            "a3_cov_vs_det_pass": a3,
            "a4_quality_pass": a4,
            "inf_delta_svp_vs_det": c_det_i.get("delta_svp_mean"),
            "inf_delta_svp_vs_m3": c_m3.get("delta_svp_mean"),
            "inf_p_svp_vs_m3_raw": p_svp if _is_finite_num(p_svp) else None,
            "cov_delta_recall_vs_det": c_det_c.get("delta_recall_mean"),
            "cov_delta_acc_ci95_vs_det": c_det_c.get("delta_acc_ci95"),
            "short24_compliance": sh_comp if _is_finite_num(sh_comp) else None,
            "infchat_rep4": rep4_inf if _is_finite_num(rep4_inf) else None,
            "short24_rep4": sh_rep4 if _is_finite_num(sh_rep4) else None,
            "infchat_vs_m3": c_m3,
            "infchat_vs_det": c_det_i,
            "covqa_vs_det": c_det_c,
        }

    if fam_a_complete and all(_is_finite_num(p) for p in fam_a_pvals):
        fam_a_holm = holm_bonferroni(fam_a_pvals)
        for idx_f, fam in enumerate(models):
            ph = float(fam_a_holm[idx_f])
            fam_a_details[fam]["svp_vs_m3_p_holm"] = ph
            a2 = bool(float(fam_a_details[fam]["inf_delta_svp_vs_m3"]) > 0.0 and ph < 0.05)
            fam_a_details[fam]["a2_inf_vs_m3_pass"] = a2
            fam_a_details[fam]["all_a_pass"] = bool(
                fam_a_details[fam]["a1_inf_vs_det_pass"]
                and a2
                and fam_a_details[fam]["a3_cov_vs_det_pass"]
                and fam_a_details[fam]["a4_quality_pass"]
            )
    else:
        for fam in models:
            fam_a_details[fam]["svp_vs_m3_p_holm"] = None
            fam_a_details[fam]["a2_inf_vs_m3_pass"] = False
            fam_a_details[fam]["all_a_pass"] = False

    # 8. Family B (10 Holm tests per 04 §2 & 14 §15.1)
    fam_b_items: list[dict[str, Any]] = []
    fam_b_contrasts: dict[str, Any] = {}
    for fam in models:
        for ctrl in ("a2_cp15_risk18", "q_ctrl_pcd"):
            cc = _cov_pair(fam, ctrl)
            fam_b_contrasts[f"{fam}_vs_{ctrl}_covqa"] = cc
            p_raw = cc.get("delta_equal_hit_p") if cc else None
            eff = cc.get("delta_equal_hit_mean") if cc else None
            fam_b_items.append({
                "test": f"B1_rollout_{fam}_eh_vs_{ctrl}",
                "kind": "B1_rollout_equal_hit",
                "model": fam,
                "control": ctrl,
                "present": bool(cc) and _is_finite_num(p_raw) and int(cc.get("n_prompt_seeds_m_ge_2", 0)) > 0,
                "effect": eff,
                "ci95": cc.get("delta_equal_hit_ci95"),
                "p_raw": p_raw,
                "ni_acc_pass": bool(cc.get("ni_pass_ci", False)) if cc else False,
                "delta_acc_ci95": cc.get("delta_acc_ci95"),
                "n_prompt_seeds_m_ge_2": cc.get("n_prompt_seeds_m_ge_2", 0),
            })
        for ctrl in ("b2_m3_rac318", "q_ctrl_pcd"):
            ci = _inf_pair(fam, ctrl)
            fam_b_contrasts[f"{fam}_vs_{ctrl}_infchat"] = ci
            p_raw = ci.get("delta_cond_dissim_common_p") if ci else None
            eff = ci.get("delta_cond_dissim_common_mean") if ci else None
            fam_b_items.append({
                "test": f"B2_rollout_{fam}_dc_vs_{ctrl}",
                "kind": "B2_rollout_cond_dissim_common",
                "model": fam,
                "control": ctrl,
                "present": bool(ci) and _is_finite_num(p_raw) and int(ci.get("n_prompt_seeds_common", ci.get("cond_dissim_common_n_prompt_seeds", 1))) > 0,
                "effect": eff,
                "ci95": ci.get("delta_cond_dissim_common_ci95"),
                "p_raw": p_raw,
                "delta_svp": ci.get("delta_svp_mean"),
            })
        f2_cand = f2_scores.get(f"{fam}_candidate_vs_risk_only") or {}
        eh_f2 = f2_cand.get("equal_hit") or {}
        p_f2 = eh_f2.get("p_value")
        eff_f2 = eh_f2.get("delta_a_minus_b")
        neg_f2 = f2_cand.get("negative_control") or {}
        fam_b_items.append({
            "test": f"B1_fork_{fam}_candidate_vs_risk_only",
            "kind": "B1_fork_equal_hit",
            "model": fam,
            "control": "candidate_vs_risk_only",
            "present": bool(f2_cand) and _is_finite_num(p_f2) and int(f2_cand.get("n_eligible_prompts", 0)) > 0 and bool(neg_f2.get("has_pairs")) and bool(neg_f2.get("all_exact_match")),
            "effect": eff_f2,
            "ci95": eh_f2.get("ci95"),
            "p_raw": p_f2,
            "ni_acc_pass": bool((f2_cand.get("accuracy") or {}).get("ni_pass_ci", False)) if f2_cand else False,
            "n_eligible_prompts": f2_cand.get("n_eligible_prompts", 0),
            "n_prompts_m_ge_2": f2_cand.get("n_prompts_m_ge_2", 0),
        })
        for aux_ctrl in ("pcd_floor", "pcd_delay"):
            fam_b_contrasts[f"{fam}_vs_{aux_ctrl}_covqa"] = _cov_pair(fam, aux_ctrl)
            fam_b_contrasts[f"{fam}_vs_{aux_ctrl}_infchat"] = _inf_pair(fam, aux_ctrl)

    fam_b_endpoints_complete = bool(fam_b_items) and all(t["present"] for t in fam_b_items)
    if fam_b_endpoints_complete and fam_b_items:
        p_holm_b = holm_bonferroni([float(t["p_raw"]) for t in fam_b_items])
        for t, ph in zip(fam_b_items, p_holm_b):
            t["p_holm"] = float(ph)
            t["holm_pos_pass"] = bool(_is_finite_num(t["effect"]) and float(t["effect"]) > 0.0 and float(ph) < 0.05)
    else:
        for t in fam_b_items:
            t["p_holm"] = None
            t["holm_pos_pass"] = False

    # 9. Table C (18 Holm tests + Point ranking + REQUIRED A3 Accuracy NI check: P0-05)
    c_inf_refs = ("egi", "tlc10", "b1_pl15", "rcd05")
    c_cov_refs = ("egi", "tlc10", "b1_pl15", "b2_m3_rac318", "rcd05")
    fam_c_items: list[dict[str, Any]] = []
    for fam in models:
        for r_arm in c_inf_refs:
            ci = _inf_pair(fam, r_arm)
            fam_c_items.append({
                "id": f"C1_{fam}_infchat_svp_vs_{r_arm}",
                "kind": "C1_infchat_svp",
                "model": fam,
                "baseline": r_arm,
                "present": bool(ci) and _is_finite_num(ci.get("delta_svp_p")),
                "delta": ci.get("delta_svp_mean"),
                "ci95": ci.get("delta_svp_ci95"),
                "p_raw": ci.get("delta_svp_p"),
            })
        for r_arm in c_cov_refs:
            cc = _cov_pair(fam, r_arm)
            fam_c_items.append({
                "id": f"C2_{fam}_covqa_recall_vs_{r_arm}",
                "kind": "C2_covqa_recall",
                "model": fam,
                "baseline": r_arm,
                "present": bool(cc) and _is_finite_num(cc.get("delta_recall_p")),
                "delta": cc.get("delta_recall_mean"),
                "ci95": cc.get("delta_recall_ci95"),
                "p_raw": cc.get("delta_recall_p"),
            })
    fam_c_complete = bool(fam_c_items) and all(t["present"] for t in fam_c_items)
    if fam_c_complete and fam_c_items:
        p_holm_c = holm_bonferroni([float(t["p_raw"]) for t in fam_c_items])
        for t, ph in zip(fam_c_items, p_holm_c):
            t["p_holm_18"] = float(ph)
            t["holm_pos_pass"] = bool(_is_finite_num(t["delta"]) and float(t["delta"]) > 0.0 and float(ph) < 0.05)
    else:
        for t in fam_c_items:
            t["p_holm_18"] = None
            t["holm_pos_pass"] = False

    a3_all_pass = bool(models) and all(fam_a_details[m].get("a3_cov_vs_det_pass", False) for m in models)
    c1_point_pass = bool(models) and all(t["present"] and float(t["delta"]) > 0.0 for t in fam_c_items if t["kind"] == "C1_infchat_svp")
    c2_recall_point_pass = bool(models) and all(t["present"] and float(t["delta"]) > 0.0 for t in fam_c_items if t["kind"] == "C2_covqa_recall")
    c2_point_beats_all_and_a3 = bool(c2_recall_point_pass and a3_all_pass)
    c_point_diag = bool(c1_point_pass and c2_point_beats_all_and_a3)
    c_18holm_diag = bool(fam_c_complete and all(t["holm_pos_pass"] for t in fam_c_items) and a3_all_pass)

    # 10. Non-regression audit across metrics and baselines (P2-01)
    strict_regressions: list[str] = []
    non_regression_alerts: list[str] = []
    for fam in models:
        c_pcd = arm_summaries["coverageqa"].get(f"{fam}_pcd") or {}
        i_pcd = arm_summaries["infinity_chat100"].get(f"{fam}_pcd") or {}
        s_pcd = arm_summaries["short_suite"].get(f"{fam}_pcd") or {}
        for ref_arm in ("b2_m3_rac318", "rcd05", "b0_det", "a2_cp15_risk18", "b1_pl15", "egi", "tlc10"):
            c_ref = arm_summaries["coverageqa"].get(f"{fam}_{ref_arm}") or {}
            i_ref = arm_summaries["infinity_chat100"].get(f"{fam}_{ref_arm}") or {}
            if c_pcd.get("complete") and c_ref.get("complete"):
                d_acc = float(c_pcd["acc"]["mean"]) - float(c_ref["acc"]["mean"])
                d_rec = float(c_pcd["recall"]["mean"]) - float(c_ref["recall"]["mean"])
                d_grp = float(c_pcd["mean_groups"]["mean"]) - float(c_ref["mean_groups"]["mean"])
                if d_acc < -1e-6:
                    strict_regressions.append(f"{fam}_covqa_acc_vs_{ref_arm}:{d_acc:+.6f}")
                if d_rec < -1e-6:
                    strict_regressions.append(f"{fam}_covqa_recall_vs_{ref_arm}:{d_rec:+.6f}")
                if d_grp < -1e-6:
                    strict_regressions.append(f"{fam}_covqa_groups_vs_{ref_arm}:{d_grp:+.6f}")
                if d_acc < -0.01:
                    non_regression_alerts.append(f"{fam}_covqa_acc_vs_{ref_arm}:{d_acc:+.4f}")
                if d_rec < -0.01:
                    non_regression_alerts.append(f"{fam}_covqa_recall_vs_{ref_arm}:{d_rec:+.4f}")
            if i_pcd.get("complete") and i_ref.get("complete"):
                d_svp = float(i_pcd["svp"]["mean"]) - float(i_ref["svp"]["mean"])
                d_cln = float(i_pcd["clean_rate"]["mean"]) - float(i_ref["clean_rate"]["mean"])
                d_rep4 = float(i_pcd["rep4"]["mean"]) - float(i_ref["rep4"]["mean"])
                d_cd = float(i_pcd["cond_dissim"]["mean"]) - float(i_ref["cond_dissim"]["mean"])
                d_dk = float(i_pcd["distinct_k_greedy"]["mean"]) - float(i_ref["distinct_k_greedy"]["mean"])
                d_short = float(i_pcd["short_lt12w"]["mean"]) - float(i_ref["short_lt12w"]["mean"])
                if d_svp < -1e-6:
                    strict_regressions.append(f"{fam}_infchat_svp_vs_{ref_arm}:{d_svp:+.6f}")
                if d_cln < -1e-6:
                    strict_regressions.append(f"{fam}_infchat_clean_vs_{ref_arm}:{d_cln:+.6f}")
                if d_rep4 > 1e-6:
                    strict_regressions.append(f"{fam}_infchat_rep4_vs_{ref_arm}:{d_rep4:+.6f}")
                if d_cd < -1e-6:
                    strict_regressions.append(f"{fam}_infchat_cond_dissim_vs_{ref_arm}:{d_cd:+.6f}")
                if d_dk < -1e-6:
                    strict_regressions.append(f"{fam}_infchat_distinct_k_vs_{ref_arm}:{d_dk:+.6f}")
                if d_short > 1e-6:
                    strict_regressions.append(f"{fam}_infchat_short_lt12w_vs_{ref_arm}:{d_short:+.6f}")
                if d_svp < -0.01:
                    non_regression_alerts.append(f"{fam}_infchat_svp_vs_{ref_arm}:{d_svp:+.4f}")
                if d_rep4 > 0.005:
                    non_regression_alerts.append(f"{fam}_infchat_rep4_vs_{ref_arm}:{d_rep4:+.4f}")
        for ref_arm in ("b2_m3_rac318", "b0_det"):
            s_ref = arm_summaries["short_suite"].get(f"{fam}_{ref_arm}") or {}
            if s_pcd.get("complete") and s_ref.get("complete"):
                d_comp = float(s_pcd["compliance"]["mean"]) - float(s_ref["compliance"]["mean"])
                d_srep = float(s_pcd["rep4"]["mean"]) - float(s_ref["rep4"]["mean"])
                d_ov = float(s_pcd["overshoot"]["mean"]) - float(s_ref["overshoot"]["mean"])
                if d_comp < -1e-6:
                    strict_regressions.append(f"{fam}_short_compliance_vs_{ref_arm}:{d_comp:+.6f}")
                if d_srep > 1e-6:
                    strict_regressions.append(f"{fam}_short_rep4_vs_{ref_arm}:{d_srep:+.6f}")
                if d_ov > 1e-6:
                    strict_regressions.append(f"{fam}_short_overshoot_vs_{ref_arm}:{d_ov:+.6f}")
                if d_comp < -0.01:
                    non_regression_alerts.append(f"{fam}_short_compliance_vs_{ref_arm}:{d_comp:+.4f}")

    # 11. 2x2 factorial (eta, beta) interaction
    interactions_2x2: dict[str, Any] = {}
    arms_2x2 = ("a2_cp15_risk18", "pcd_floor", "pcd_delay", "pcd")
    for fam in models:
        fam_int: dict[str, Any] = {}
        if all((fam, arm, s) in cov_cells for arm in arms_2x2 for s in seeds):
            def _cov_vec(arm_name: str, field: str) -> list[float]:
                return [float(np.mean([cov_cells[(fam, arm_name, s)]["per_prompt"][q][field] for s in seeds])) for q in cov_qids]
            fam_int["coverageqa"] = {
                "recall": paired_interaction_contrast(
                    _cov_vec("a2_cp15_risk18", "recall"), _cov_vec("pcd_delay", "recall"),
                    _cov_vec("pcd_floor", "recall"), _cov_vec("pcd", "recall"),
                    n_perm=10000, seed=42,
                ),
                "acc": paired_interaction_contrast(
                    _cov_vec("a2_cp15_risk18", "acc"), _cov_vec("pcd_delay", "acc"),
                    _cov_vec("pcd_floor", "acc"), _cov_vec("pcd", "acc"),
                    n_perm=10000, seed=42,
                ),
            }
        if all((fam, arm, s) in inf_cells for arm in arms_2x2 for s in seeds):
            def _inf_vec(arm_name: str, field: str) -> list[float]:
                return [float(np.mean([inf_cells[(fam, arm_name, s)]["per_prompt"][q][field] for s in seeds])) for q in inf_qids]
            fam_int["infinity_chat100"] = {
                "svp": paired_interaction_contrast(
                    _inf_vec("a2_cp15_risk18", "svp"), _inf_vec("pcd_delay", "svp"),
                    _inf_vec("pcd_floor", "svp"), _inf_vec("pcd", "svp"),
                    n_perm=10000, seed=42,
                ),
            }
        interactions_2x2[fam] = fam_int

    # 12. Ablations (48 standard, optional +8 theory)
    abl_tasks = build_pcd_tasks(
        root=root, out_root=results_root, stage="dev_ablation",
        models=models, seeds=seeds, precision=precision,
        batch_size_qa=batch_size_qa, batch_size_open=batch_size_open,
        protocol_path=protocol_path, models_dir=models_dir,
        require_qctrl_calib=False, include_theory=bool(require_theory_ablation),
    )
    missing_ablations: list[str] = []
    valid_abl_keys: set[tuple[str, str, str, int]] = set()
    abl_by_key: dict[tuple[str, str, str, int], Path] = {}
    for t in abl_tasks:
        key_ab = (t["family"], t["dataset"], t["arm"], int(t["seed"]))
        abl_by_key[key_ab] = Path(t["out_dir"])
        st_ab = inspect_pcd_task_state(t)
        if st_ab["complete"]:
            valid_abl_keys.add(key_ab)
        else:
            missing_ablations.append(f"{t['label']}:{st_ab['reason']}")

    ablation_summaries: dict[str, Any] = {"coverageqa": {}, "infinity_chat100": {}}
    abl_arms_check = PCD_ABLATION_ALL_ARMS + (("pcd_wide_simplex",) if require_theory_ablation else ())
    for fam in models:
        for arm in abl_arms_check:
            c_by_s = {
                s: _score_covqa_cell_unrounded(abl_by_key[(fam, "coverageqa", arm, s)], cov_qids, cov_items)
                for s in seeds
                if (fam, "coverageqa", arm, s) in valid_abl_keys
            }
            if len(c_by_s) == len(seeds):
                ablation_summaries["coverageqa"][f"{fam}_{arm}"] = _summarize_single_arm_covqa(c_by_s, cov_qids, seeds)
            i_by_s = {
                s: _score_infchat_cell_unrounded(abl_by_key[(fam, "infinity_chat100", arm, s)], inf_qids, embedder)
                for s in seeds
                if (fam, "infinity_chat100", arm, s) in valid_abl_keys
            }
            if len(i_by_s) == len(seeds):
                ablation_summaries["infinity_chat100"][f"{fam}_{arm}"] = _summarize_single_arm_infchat(i_by_s, inf_qids, seeds)

    # 13. Completeness & Locked Production Scope Gate (P0-04 + P0-05)
    rollout_files_complete = not missing_cells and not nonfinite_cells
    rollout_complete = bool(rollout_files_complete and fam_a_complete and fam_b_endpoints_complete)
    mechanism_complete = not missing_mechanism
    ablation_complete = not missing_ablations
    incomplete = (
        not rollout_complete
        or not mechanism_complete
        or (bool(require_ablations) and not ablation_complete)
    )
    status = "INCOMPLETE" if incomplete else "COMPLETE"

    diagnostic_reasons: list[str] = []
    if tuple(models) != ("dream", "llada"):
        diagnostic_reasons.append(f"non_prod_models:{list(models)}")
    if tuple(seeds) != (101, 202):
        diagnostic_reasons.append(f"non_prod_seeds:{list(seeds)}")
    if embedder_mode != "bge_m3":
        diagnostic_reasons.append(f"embedder_mode:{embedder_mode}")
    if precision != "bf16":
        diagnostic_reasons.append(f"precision:{precision}")
    if len(fam_b_items) != 10:
        diagnostic_reasons.append(f"family_b_n_tests={len(fam_b_items)}!=10")
    if len(fam_c_items) != 18:
        diagnostic_reasons.append(f"family_c_n_tests={len(fam_c_items)}!=18")

    is_production_scope = len(diagnostic_reasons) == 0
    production_verdict_allowed = bool(is_production_scope and status == "COMPLETE")

    b_ni_all_pass = bool(models) and all(
        bool(t.get("ni_acc_pass")) for t in fam_b_items if t["kind"] == "B1_rollout_equal_hit"
    )
    b_holm_all_pass = bool(fam_b_items) and all(bool(t.get("holm_pos_pass")) for t in fam_b_items)
    b_strong_diag = bool(status == "COMPLETE" and qctrl_matching_pass_all and b_ni_all_pass and b_holm_all_pass)
    all_a_diag = bool(models) and all(fam_a_details[m].get("all_a_pass", False) for m in models)

    all_a_final = bool(production_verdict_allowed and all_a_diag)
    b_strong_final = bool(production_verdict_allowed and b_strong_diag)
    c_point_final = bool(production_verdict_allowed and c_point_diag)
    c_18holm_final = bool(production_verdict_allowed and c_18holm_diag)

    qctrl_phase_matching: dict[str, Any] = {}
    for fam in models:
        for ds in ("coverageqa", "infinity_chat100"):
            ph_rows: dict[str, Any] = {}
            for ph in ("early", "mid", "late"):
                pcd_kls = [
                    float((pcd_diags[f"{fam}_{ds}_pcd_s{s}"].get("phase_stats") or {}).get(ph, {}).get("sum_kl_floor", 0.0))
                    / max(1, int(pcd_diags[f"{fam}_{ds}_pcd_s{s}"].get("n_trajectories", 1)))
                    for s in seeds
                    if f"{fam}_{ds}_pcd_s{s}" in pcd_diags
                ]
                qctrl_kls = [
                    float(((qctrl_diags[f"{fam}_{ds}_s{s}"].get("by_phase") or {}).get(ph, {}) or {}).get("rcd_mean_kl_vs_cp", 0.0))
                    for s in seeds
                    if f"{fam}_{ds}_s{s}" in qctrl_diags
                ]
                pcd_exp_d = [
                    float((pcd_diags[f"{fam}_{ds}_pcd_s{s}"].get("phase_stats") or {}).get(ph, {}).get("sum_exp_D_P", 0.0))
                    / max(1, int(pcd_diags[f"{fam}_{ds}_pcd_s{s}"].get("n_trajectories", 1)))
                    for s in seeds
                    if f"{fam}_{ds}_pcd_s{s}" in pcd_diags
                ]
                ph_rows[ph] = {
                    "pcd_kl_floor_per_traj": float(np.mean(pcd_kls)) if pcd_kls else None,
                    "qctrl_mean_kl_vs_cp": float(np.mean(qctrl_kls)) if qctrl_kls else None,
                    "pcd_exp_D_P_per_traj": float(np.mean(pcd_exp_d)) if pcd_exp_d else None,
                }
            qctrl_phase_matching[f"{fam}_{ds}"] = ph_rows

    payload = {
        "status": status,
        "pcd_version": PCD_VERSION,
        "pcd_config_hash": expected_pcd_hash,
        "embedder_mode": embedder_mode,
        "is_production_scope": is_production_scope,
        "production_verdict_allowed": production_verdict_allowed,
        "diagnostic_reasons": diagnostic_reasons,
        "rollout_files_complete": rollout_files_complete,
        "rollout_complete": rollout_complete,
        "mechanism_complete": mechanism_complete,
        "ablation_complete": ablation_complete,
        "qctrl_matching_pass_all": qctrl_matching_pass_all,
        "v_probe_oos_valid_all": v_probe_oos_valid_all,
        "zero_leakage": zero_leak,
        "missing_cells": missing_cells,
        "nonfinite_cells": nonfinite_cells,
        "missing_mechanism": missing_mechanism,
        "missing_ablations": missing_ablations,
        "f0_qctrl_calibration": cal_data,
        "v_probe_summary": vp_summary,
        "f2_scores": {k: {kk: vv for kk, vv in v.items() if kk != "per_prompt"} for k, v in f2_scores.items()},
        "arm_summaries": arm_summaries,
        "family_a": {
            "complete": fam_a_complete,
            "diagnostic_all_models_a_pass": all_a_diag,
            "all_models_a_pass": all_a_final,
            "by_model": fam_a_details,
        },
        "family_b": {
            "complete": fam_b_endpoints_complete,
            "qctrl_matching_pass_all": qctrl_matching_pass_all,
            "b1_ni_accuracy_all_pass": b_ni_all_pass,
            "diagnostic_strong_b_claim_pass": b_strong_diag,
            "strong_b_claim_pass": b_strong_final,
            "holm_table": fam_b_items,
            "contrasts": fam_b_contrasts,
        },
        "family_b_holm": fam_b_items,
        "family_b_contrasts": fam_b_contrasts,
        "table_c": {
            "c1_point_beats_all": bool(c1_point_pass),
            "c2_recall_point_beats_all": bool(c2_recall_point_pass),
            "c2_a3_accuracy_all_pass": a3_all_pass,
            "c2_point_beats_all": bool(c2_point_beats_all_and_a3),
            "diagnostic_c_point_all_pass": c_point_diag,
            "diagnostic_c_18test_holm_all_pass": c_18holm_diag,
            "c_point_all_pass": c_point_final,
            "c_18test_holm_all_pass": c_18holm_final,
            "family_c_18_tests": fam_c_items,
        },
        "strict_regressions": strict_regressions,
        "non_regression_alerts": non_regression_alerts,
        "interactions_2x2": interactions_2x2,
        "ablation_summaries": ablation_summaries,
        "qctrl_phase_matching": qctrl_phase_matching,
        "pcd_diagnostics": pcd_diags,
    }
    return _sanitize_json_obj(payload)


def render_pcd_markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        f"# PCD v{PCD_VERSION} — DEV Evaluation Report",
        "",
        f"- **Status:** `{payload.get('status')}` (production_verdict_allowed={payload.get('production_verdict_allowed')}, embedder={payload.get('embedder_mode')}, rollout={payload.get('rollout_complete')}, mechanism={payload.get('mechanism_complete')}, ablations={payload.get('ablation_complete')})",
        f"- **Zero-Leakage Audit:** `{'PASS' if (payload.get('zero_leakage') or {}).get('clean_zero_leakage') else 'FAIL'}`",
        f"- **Q_ctrl Matching All Pass:** `{payload.get('qctrl_matching_pass_all')}`",
        f"- **V_probe OOS Valid All:** `{payload.get('v_probe_oos_valid_all')}`",
        f"- **Missing cells:** `{len(payload.get('missing_cells') or [])}`",
        f"- **Nonfinite cells:** `{len(payload.get('nonfinite_cells') or [])}`",
        f"- **Missing / failed mechanism artifacts:** `{len(payload.get('missing_mechanism') or [])}`",
        "",
    ]
    if payload.get("diagnostic_reasons"):
        lines.append(f"- **DIAGNOSTIC_ONLY Scope Restrictions:** `{payload['diagnostic_reasons']}`")
        lines.append("")

    if payload.get("status") == "INCOMPLETE":
        lines.append("## Missing Artifacts / Incomplete Cells")
        for mc in (payload.get("missing_cells") or [])[:30]:
            lines.append(f"- `{mc}`")
        for mm in (payload.get("missing_mechanism") or [])[:30]:
            lines.append(f"- `{mm}`")
        lines.append("")

    if payload.get("strict_regressions") or payload.get("non_regression_alerts"):
        lines.append("## Non-Regression Audit")
        for al in payload.get("non_regression_alerts") or []:
            lines.append(f"- ALERT (>tol): `{al}`")
        for sr in payload.get("strict_regressions") or []:
            lines.append(f"- Strict negative delta: `{sr}`")
        lines.append("")

    lines.extend(["## 1. Main Arm Summary (Prompt-Level Means)", ""])
    lines.append("| Model | Arm | CovQA Acc | CovQA Recall@8 | Groups | InfChat SVP | CondDissim | Short24 Comp | InfChat rep4 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    arms = payload.get("arm_summaries") or {}
    models_seen = sorted({k.split("_", 1)[0] for k in (arms.get("coverageqa") or {})}) or ["dream", "llada"]
    for fam in models_seen:
        for arm in PCD_MAIN_2TASK_ARMS:
            c = (arms.get("coverageqa") or {}).get(f"{fam}_{arm}") or {}
            i = (arms.get("infinity_chat100") or {}).get(f"{fam}_{arm}") or {}
            s = (arms.get("short_suite") or {}).get(f"{fam}_{arm}") or {}
            lines.append(
                f"| {fam} | `{arm}` | {_fmt_num((c.get('acc') or {}).get('mean'), '.4f')} | "
                f"{_fmt_num((c.get('recall') or {}).get('mean'), '.4f')} | "
                f"{_fmt_num((c.get('mean_groups') or {}).get('mean'), '.3f')} | "
                f"{_fmt_num((i.get('svp') or {}).get('mean'), '.4f')} | "
                f"{_fmt_num((i.get('cond_dissim') or {}).get('mean'), '.4f')} | "
                f"{_fmt_num((s.get('compliance') or {}).get('mean'), '.4f')} | "
                f"{_fmt_num((i.get('rep4') or {}).get('mean'), '.4f')} |"
            )

    lines.extend(["", "## 2. Family A (Gate A: pcd vs b2_m3_rac318 SVP + A1/A3/A4)", ""])
    lines.append("| Model | dSVP vs M3 | p_raw | p_holm | A1 | A2 | A3 | A4 | All A |")
    lines.append("|---|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|")
    for fam, det in ((payload.get("family_a") or {}).get("by_model") or {}).items():
        lines.append(
            f"| {fam} | {_fmt_num(det.get('inf_delta_svp_vs_m3'), '.4f')} | "
            f"{_fmt_num(det.get('inf_p_svp_vs_m3_raw'), '.4g')} | "
            f"{_fmt_num(det.get('svp_vs_m3_p_holm'), '.4g')} | "
            f"{det.get('a1_inf_vs_det_pass')} | {det.get('a2_inf_vs_m3_pass')} | "
            f"{det.get('a3_cov_vs_det_pass')} | {det.get('a4_quality_pass')} | {det.get('all_a_pass')} |"
        )

    lines.extend(["", "## 3. Family B (10-Test Holm-Bonferroni)", ""])
    lines.append("| Test | Effect | p_raw | p_holm | Holm+ |")
    lines.append("|---|---:|---:|---:|:---:|")
    for row in payload.get("family_b_holm") or []:
        lines.append(
            f"| `{row['test']}` | {_fmt_num(row.get('effect'), '.4f')} | "
            f"{_fmt_num(row.get('p_raw'), '.4g')} | {_fmt_num(row.get('p_holm'), '.4g')} | {row.get('holm_pos_pass')} |"
        )
    fb_blk = payload.get("family_b") or {}
    lines.append(
        f"\n- `strong_b_claim_pass={fb_blk.get('strong_b_claim_pass')}` (qctrl_match={fb_blk.get('qctrl_matching_pass_all')}, ni_acc={fb_blk.get('b1_ni_accuracy_all_pass')}, prod_allowed={payload.get('production_verdict_allowed')})"
    )

    lines.extend(["", "## 4. Table C (Baseline Comparisons + A3 NI)", ""])
    lines.append("| Contrast | Delta | p_raw | p_holm_18 | Holm+ |")
    lines.append("|---|---:|---:|---:|:---:|")
    tc_blk = payload.get("table_c") or {}
    for row in tc_blk.get("family_c_18_tests") or []:
        lines.append(
            f"| `{row['id']}` | {_fmt_num(row.get('delta'), '.4f')} | "
            f"{_fmt_num(row.get('p_raw'), '.4g')} | {_fmt_num(row.get('p_holm_18'), '.4g')} | {row.get('holm_pos_pass')} |"
        )
    lines.append(
        f"\n- `c_point_all_pass={tc_blk.get('c_point_all_pass')}`, `c_18test_holm_all_pass={tc_blk.get('c_18test_holm_all_pass')}`, `c2_a3_accuracy_all_pass={tc_blk.get('c2_a3_accuracy_all_pass')}`"
    )

    lines.extend(["", "## 5. F0 Q_ctrl Matching & V_probe Audit", ""])
    for key, cal in sorted(((payload.get("f0_qctrl_calibration") or {}).get("per_cell") or {}).items()):
        lines.append(
            f"- F0 `{key}`: tau'={_fmt_num(cal.get('tau_prime'), '.4f')}, lam'={_fmt_num(cal.get('lam_prime'), '.4f')}, "
            f"matching_pass={cal.get('matching_pass')}"
        )
    for key, vp in sorted((payload.get("v_probe_summary") or {}).items()):
        sp_w = ((vp.get("correlations_eval") or {}).get("w") or {}).get("spearman")
        a3c = vp.get("a3_calibration") or {}
        lines.append(
            f"- V_probe `{key}`: n_states={vp.get('n_states')}, oos_valid={vp.get('out_of_sample_valid')}, "
            f"spearman(w, V_tilde)={_fmt_num(sp_w, '.4f')}, calib_q90={_fmt_num(a3c.get('calib_q90'), '.4f')}, "
            f"eval_viol_delta={_fmt_num(a3c.get('eval_violation_rate_at_delta'), '.4f')}"
        )

    lines.extend(["", "## 6. F2 Mechanism Forks (seed=303)"])
    for k, v in sorted((payload.get("f2_scores") or {}).items()):
        eh = (v.get("equal_hit") or {}).get("delta_a_minus_b")
        lines.append(
            f"- `{k}`: eligible={v.get('n_eligible_prompts')}/{v.get('n_prompts_total')}, "
            f"m>=2={v.get('n_prompts_m_ge_2')}, dU(m)={_fmt_num(eh, '.4f')}, "
            f"neg_ctrl_exact={(v.get('negative_control') or {}).get('all_exact_match')}"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=f"Fail-closed DEV analyzer for PCD v{PCD_VERSION}")
    p.add_argument("--results-root", required=True)
    p.add_argument("--out-json", default=None)
    p.add_argument("--out-md", default=None)
    p.add_argument("--models", default=None)
    p.add_argument("--seeds", default=None)
    p.add_argument("--precision", choices=["bf16", "nf4"], default="bf16")
    p.add_argument("--batch-size-qa", type=int, default=8)
    p.add_argument("--batch-size-open", type=int, default=8)
    p.add_argument("--protocol", default=None)
    p.add_argument("--models-dir", default=str(B200_DEFAULT_MODELS_DIR))
    p.add_argument("--mock-embedder", action="store_true")
    p.add_argument("--allow-incomplete", action="store_true")
    p.add_argument("--require-ablations", action="store_true")
    p.add_argument("--require-theory-ablation", action="store_true")
    args = p.parse_args()

    models = tuple(m.strip() for m in args.models.split(",") if m.strip()) if args.models else ("dream", "llada")
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip()) if args.seeds else DEFAULT_DEV_SEEDS
    res_root = Path(args.results_root)
    payload = analyze_pcd_dev(
        root=ROOT,
        results_root=res_root,
        models=models,
        seeds=seeds,
        precision=args.precision,
        batch_size_qa=int(args.batch_size_qa),
        batch_size_open=int(args.batch_size_open),
        protocol_path=Path(args.protocol) if args.protocol else None,
        models_dir=Path(args.models_dir),
        use_mock_embedder=bool(args.mock_embedder),
        allow_incomplete=bool(args.allow_incomplete),
        require_ablations=bool(args.require_ablations),
        require_theory_ablation=bool(args.require_theory_ablation),
    )
    default_json = "pcd_analysis_mock_summary.json" if args.mock_embedder else "pcd_analysis_summary.json"
    default_md = "PCD_DEV_MOCK_REPORT.md" if args.mock_embedder else "PCD_DEV_EVALUATION_REPORT.md"
    out_json = Path(args.out_json) if args.out_json else (res_root / default_json)
    out_md = Path(args.out_md) if args.out_md else (res_root / default_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(render_pcd_markdown_report(payload), encoding="utf-8")
    print(f"Wrote {out_json} and {out_md} (status={payload['status']})")
    if payload["status"] == "INCOMPLETE" and not args.allow_incomplete:
        sys.exit(1)


if __name__ == "__main__":
    main()
