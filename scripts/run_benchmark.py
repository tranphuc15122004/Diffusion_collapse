"""Resumable benchmark runner for full-canvas, block diffusion, and AR models on frozen datasets.

Saves:
  - <out_dir>/run_meta.json         (args, model, hardware precision, timing, peak VRAM)
  - <out_dir>/predictions.jsonl     (one JSON record per completed question, flushed atomically)
  - <out_dir>/trajectories/<id>.npz (compressed gen_ids, unmask_steps, unmask_probs, step_mask_entropy for dLLMs)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_utils import (
    format_prompt,
    get_hardware_profile,
    load_frozen_dataset,
    load_protocol,
    resolve_model_spec,
    strip_generation_text,
)
from src.daedal_sampler import generate_daedal_batch
from src.official_baselines import (
    OFFICIAL_BASELINE_ALGS,
    generate_official_baseline_batch,
    get_official_baseline_provenance,
)
from src.block_order_sampler import BLOCK_ARCHS, generate_block_order_batch
from src.llada_sampler import generate_llada_batch
from src.rcd_sampler import RoleLookupTable, build_role_lookup_table
from src.rcd_v2_sampler import RCD_V2_VERSION, RCDv2Config
from src.pcd_sampler import (
    FOUR_MODES,
    PCD_VERSION,
    PCDConfig,
    VALID_HISTORY_DTYPES,
    VALID_SIGNAL_MODES,
    VALID_SOLVER_MODES,
)
from src.metrics.knowledge import match_popqa
from src.metrics.trajectory import (
    compute_eblr,
    compute_leave_entity_masked_prob,
    extract_entity_token_span,
    mask_tau_active_pre_eos,
)
from src.model_loader import (
    generate_ar_batch,
    generate_dream_batch,
    generate_dream_semi_ar_batch,
    load_model_and_tokenizer,
    unload_model,
)


def select_items(datasets: list[str], split: str) -> list[dict]:
    items: list[dict] = []
    if split == "smoke10":
        cov = load_frozen_dataset("coverageqa", pilot_only=True, allow_test_unseen=False)[:4]
        pop = load_frozen_dataset("popqa_stratified", pilot_only=True, allow_test_unseen=False)
        pop_head = [r for r in pop if r["stratum"] == "head"][:2]
        pop_tail = [r for r in pop if r["stratum"] == "tail"][:2]
        inf = load_frozen_dataset("infinity_chat100", pilot_only=True, allow_test_unseen=False)[:2]
        pool = {"coverageqa": cov, "popqa_stratified": pop_head + pop_tail, "infinity_chat100": inf}
        for ds in datasets:
            items.extend(pool[ds])
        return items

    if split == "fm4_30":
        cov = load_frozen_dataset("coverageqa", pilot_only=True, allow_test_unseen=False)[:10]
        pop_tail = [r for r in load_frozen_dataset("popqa_stratified", pilot_only=True, allow_test_unseen=False) if r["stratum"] == "tail"][:10]
        inf = load_frozen_dataset("infinity_chat100", pilot_only=True, allow_test_unseen=False)[:10]
        pool = {"coverageqa": cov, "popqa_stratified": pop_tail, "infinity_chat100": inf}
        for ds in datasets:
            items.extend(pool[ds])
        return items

    if split in ("val_unseen", "test_unseen"):
        manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
        splits = manifest["splits"]
        allow_test = split == "test_unseen"
        for ds in datasets:
            if ds in splits:
                keep = set(splits[ds][split])
                items.extend(
                    load_frozen_dataset(
                        ds,
                        pilot_only=False,
                        allowed_ids=keep,
                        allow_test_unseen=allow_test,
                    )
                )
        return items

    if split in ("short_suite", "short_test"):
        fname = "short_answer_suite.jsonl" if split == "short_suite" else "short_test_30.jsonl"
        short_path = ROOT / "data" / fname
        for line in short_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                items.append(json.loads(line))
        return items

    if split == "pilot":
        manifest_path = ROOT / "configs" / "split_manifest.json"
        if manifest_path.exists():
            splits = json.loads(manifest_path.read_text(encoding="utf-8")).get("splits", {})
            for ds in datasets:
                if ds in splits and "dev_touched" in splits[ds]:
                    keep = set(splits[ds]["dev_touched"])
                    items.extend(
                        load_frozen_dataset(
                            ds,
                            pilot_only=False,
                            allowed_ids=keep,
                            allow_test_unseen=False,
                        )
                    )
                else:
                    items.extend(load_frozen_dataset(ds, pilot_only=True, allow_test_unseen=False))
            return items
    pilot_only = split == "pilot"
    allow_test = split == "full"
    for ds in datasets:
        items.extend(load_frozen_dataset(ds, pilot_only=pilot_only, allow_test_unseen=allow_test))
    return items


def compute_run_config_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def compute_file_sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


_CKPT_FILE_SHA256_CACHE: dict[tuple[str, int, int], str] = {}


def compute_checkpoint_fingerprint(model_arg: str, revision: str | None = None) -> str:
    p = Path(model_arg)
    if p.exists() and p.is_dir():
        cfg_hashes: dict[str, str | None] = {}
        for fname in ("config.json", "tokenizer_config.json", "tokenizer.json", "vocab.json", "generation_config.json"):
            fp = p / fname
            if fp.exists() and fp.is_file():
                cfg_hashes[fname] = compute_file_sha256(fp)
        files_meta: list[list[Any]] = []
        for child in sorted(p.iterdir(), key=lambda c: c.name):
            if not child.is_file():
                continue
            st_c = child.stat()
            cache_k = (
                str(child.resolve()),
                int(st_c.st_dev),
                int(st_c.st_ino),
                int(st_c.st_ctime_ns),
                int(st_c.st_mtime_ns),
                int(st_c.st_size),
            )
            digest = _CKPT_FILE_SHA256_CACHE.get(cache_k)
            if digest is None:
                h_full = hashlib.sha256()
                with child.open("rb") as f:
                    for chunk in iter(lambda: f.read(1048576), b""):
                        h_full.update(chunk)
                digest = h_full.hexdigest()
                _CKPT_FILE_SHA256_CACHE[cache_k] = digest
            files_meta.append([str(child.relative_to(p)), int(st_c.st_size), digest])
        payload = {"revision": revision, "cfg_hashes": cfg_hashes, "files": files_meta}
        return "local:" + compute_run_config_hash(payload)
    return f"hf:{model_arg}@{revision or 'default'}"


def verify_manifest_integrity(
    man_obj: dict[str, Any],
    meta_obj: dict[str, Any] | None,
    *,
    expected_config_hash: str,
    expected_config_payload: dict[str, Any] | None,
    expected_execution_manifest: dict[str, Any] | None,
    expected_ids: Sequence[str] | None = None,
    strict_exact_ids: bool = False,
) -> tuple[bool, str]:
    """Verify full config_payload and execution_manifest equality + self-consistent hashes."""
    cman_hash = man_obj.get("config_hash")
    if not cman_hash or cman_hash != expected_config_hash:
        return False, "config_hash_mismatch"
    man_payload = man_obj.get("config_payload")
    if not isinstance(man_payload, dict) or compute_run_config_hash(man_payload) != cman_hash:
        return False, "config_payload_tampered_or_missing"
    if expected_config_payload is not None and man_payload != expected_config_payload:
        return False, "config_payload_mismatch"
    if expected_ids is not None:
        exp_ids_list = [str(x) for x in expected_ids]
        prev_ids = man_obj.get("expected_ids")
        if not isinstance(prev_ids, list) or not prev_ids:
            return False, "manifest_expected_ids_missing"
        if prev_ids != exp_ids_list and (strict_exact_ids or exp_ids_list[: len(prev_ids)] != prev_ids):
            return False, "manifest_expected_ids_mismatch"
    man_exec = man_obj.get("execution_manifest")
    if not isinstance(man_exec, dict):
        return False, "manifest_execution_manifest_missing"
    man_exec_hash = man_exec.get("execution_hash")
    man_exec_body = {k: v for k, v in man_exec.items() if k != "execution_hash"}
    if not man_exec_hash or compute_run_config_hash(man_exec_body) != man_exec_hash:
        return False, "manifest_execution_hash_self_mismatch"
    if expected_execution_manifest is not None and man_exec != expected_execution_manifest:
        return False, "execution_manifest_mismatch"
    if meta_obj is not None:
        if meta_obj.get("config_hash") != expected_config_hash:
            return False, "meta_config_hash_mismatch"
        meta_exec = meta_obj.get("execution_manifest")
        if not isinstance(meta_exec, dict):
            return False, "meta_execution_manifest_missing"
        meta_exec_hash = meta_exec.get("execution_hash")
        meta_exec_body = {k: v for k, v in meta_exec.items() if k != "execution_hash"}
        if not meta_exec_hash or compute_run_config_hash(meta_exec_body) != meta_exec_hash:
            return False, "meta_execution_hash_self_mismatch"
        if expected_execution_manifest is not None and meta_exec != expected_execution_manifest:
            return False, "meta_execution_manifest_mismatch"
    return True, "ok"


def verify_pcd_trace_npz(
    trace_path: Path,
    *,
    expected_draws: int,
    expected_steps: int = 1,
    require_full_steps: bool = True,
) -> tuple[bool, str]:
    """Open *_pcd_trace.npz and verify valid npz schema, finite w/d, and exact (step, draw) coverage."""
    if not trace_path.exists():
        return False, "missing_trace"
    try:
        if trace_path.stat().st_size <= 0:
            return False, "empty_trace_file"
        with np.load(trace_path) as npz:
            for req_k in ("step_idx", "draw_idx", "w", "d"):
                if req_k not in npz.files:
                    return False, f"missing_trace_key_{req_k}"
            step_arr = npz["step_idx"]
            draw_arr = npz["draw_idx"]
            w_arr = npz["w"]
            d_arr = npz["d"]
            if (
                step_arr.ndim != 1
                or step_arr.size == 0
                or draw_arr.shape != step_arr.shape
                or w_arr.shape != step_arr.shape
                or d_arr.shape != step_arr.shape
            ):
                return False, "invalid_trace_shape"
            if not (np.all(np.isfinite(w_arr)) and np.all(np.isfinite(d_arr))):
                return False, "nonfinite_trace_wd"
            steps_list = [int(s) for s in step_arr.tolist()]
            draws_list = [int(d) for d in draw_arr.tolist()]
            if any(d < 0 or d >= int(expected_draws) for d in draws_list):
                return False, "out_of_range_trace_draw"
            if require_full_steps and any(s < 0 or s >= int(expected_steps) for s in steps_list):
                return False, "out_of_range_trace_step"
            pairs = set(zip(steps_list, draws_list))
            if not set(range(int(expected_draws))).issubset(set(draws_list)):
                return False, "incomplete_trace_draws"
            if require_full_steps:
                expected_pairs = {(s, d) for s in range(int(expected_steps)) for d in range(int(expected_draws))}
                if len(pairs) != int(step_arr.size) or pairs != expected_pairs:
                    return False, "incomplete_or_duplicate_trace_steps"
    except Exception:
        return False, "corrupt_trace_npz"
    return True, "ok"


def _merge_acceptance_summaries(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    acc_buckets: dict[tuple[int, int, bool, bool], list[int]] = {}
    disp_tot = 0.0
    disp_cont = 0.0
    disp_stop = 0.0
    disp_cnt = 0
    cond_sum = 0.0
    cond_cnt = 0
    sel_stop_sum = 0.0
    det_stop_sum = 0.0
    phase_acc: dict[str, dict[str, float]] = {
        ph: {
            "dt_total_sum": 0.0,
            "dt_content_sum": 0.0,
            "dt_stop_sum": 0.0,
            "sel_stop_share_sum": 0.0,
            "det_stop_share_sum": 0.0,
            "count": 0.0,
        }
        for ph in ("early", "mid", "late")
    }
    for acc_s in summaries:
        d_cnt = int(acc_s.get("n_displacement_steps", 0))
        if d_cnt > 0:
            disp_tot += float(acc_s.get("local_displacement_dt", 0.0)) * d_cnt
            disp_cont += float(acc_s.get("local_displacement_dt_content", 0.0)) * d_cnt
            disp_stop += float(acc_s.get("local_displacement_dt_stop", 0.0)) * d_cnt
            sel_stop_sum += float(acc_s.get("sel_stop_budget_share", 0.0)) * d_cnt
            det_stop_sum += float(acc_s.get("det_stop_budget_share", 0.0)) * d_cnt
            disp_cnt += d_cnt
        c_cnt = int(acc_s.get("n_content_cond_steps", 0))
        if c_cnt > 0:
            cond_sum += float(acc_s.get("content_cond_displacement_dt", 0.0)) * c_cnt
            cond_cnt += c_cnt
        for ph, ps in acc_s.get("by_phase", {}).items():
            if ph not in phase_acc:
                continue
            pc = int(ps.get("n_steps", 0))
            if pc > 0:
                phase_acc[ph]["dt_total_sum"] += float(ps.get("dt_total", 0.0)) * pc
                phase_acc[ph]["dt_content_sum"] += float(ps.get("dt_content", 0.0)) * pc
                phase_acc[ph]["dt_stop_sum"] += float(ps.get("dt_stop", 0.0)) * pc
                phase_acc[ph]["sel_stop_share_sum"] += float(ps.get("sel_stop_budget_share", 0.0)) * pc
                phase_acc[ph]["det_stop_share_sum"] += float(ps.get("det_stop_budget_share", 0.0)) * pc
                phase_acc[ph]["count"] += pc
        for b in acc_s.get("bins", []):
            bkey = (int(b["step"]), int(b["prob_bin"]), bool(b["is_stop"]), bool(b["is_eligible"]))
            cur = acc_buckets.setdefault(bkey, [0, 0, 0])
            cur[0] += int(b["n_sampled"])
            cur[1] += int(b["n_selected"])
            cur[2] += int(b["n_selected_by_det"])

    by_phase: dict[str, dict[str, Any]] = {}
    for ph, ps in phase_acc.items():
        cnt = int(ps["count"])
        by_phase[ph] = {
            "n_steps": cnt,
            "dt_total": float(ps["dt_total_sum"] / cnt) if cnt > 0 else 0.0,
            "dt_content": float(ps["dt_content_sum"] / cnt) if cnt > 0 else 0.0,
            "dt_stop": float(ps["dt_stop_sum"] / cnt) if cnt > 0 else 0.0,
            "sel_stop_budget_share": float(ps["sel_stop_share_sum"] / cnt) if cnt > 0 else 0.0,
            "det_stop_budget_share": float(ps["det_stop_share_sum"] / cnt) if cnt > 0 else 0.0,
        }
    return {
        "local_displacement_dt": float(disp_tot / disp_cnt) if disp_cnt > 0 else 0.0,
        "local_displacement_dt_content": float(disp_cont / disp_cnt) if disp_cnt > 0 else 0.0,
        "local_displacement_dt_stop": float(disp_stop / disp_cnt) if disp_cnt > 0 else 0.0,
        "content_cond_displacement_dt": float(cond_sum / cond_cnt) if cond_cnt > 0 else 0.0,
        "n_content_cond_steps": int(cond_cnt),
        "sel_stop_budget_share": float(sel_stop_sum / disp_cnt) if disp_cnt > 0 else 0.0,
        "det_stop_budget_share": float(det_stop_sum / disp_cnt) if disp_cnt > 0 else 0.0,
        "n_displacement_steps": int(disp_cnt),
        "by_phase": by_phase,
        "bins": [
            {
                "step": st,
                "prob_bin": pb,
                "is_stop": is_s,
                "is_eligible": is_e,
                "n_sampled": vals[0],
                "n_selected": vals[1],
                "n_selected_by_det": vals[2],
            }
            for (st, pb, is_s, is_e), vals in sorted(acc_buckets.items())
        ],
    }


def _merge_stage2_telemetry(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    tot_n = sum(int(s.get("n_steps", 0)) for s in summaries)
    d_tot = max(1.0, float(tot_n))
    float_keys = (
        "expected_u", "expected_r", "expected_h", "std_q0_u", "std_q0_r", "cov_q0_ur",
        "policy_kl_vs_q0", "ess", "exact_step_frac", "boundary_eos_event_rate", "wall_ms", "hazard_kl",
    )
    out: dict[str, Any] = {"n_steps": int(tot_n), "by_phase": {}}
    for k in float_keys:
        wsum = sum(float(s.get(k, 0.0)) * float(s.get("n_steps", 0)) for s in summaries)
        out[k] = round(wsum / d_tot, 5)
    for ik in ("eos_committed_before_boundary", "eos_committed_behind_boundary", "committed_content_occluded_tokens"):
        out[ik] = int(sum(int(s.get(ik, 0)) for s in summaries))
    out["masked_content_occluded_mass"] = round(sum(float(s.get("masked_content_occluded_mass", 0.0)) for s in summaries), 3)
    out["hazard_saturated_eos_frac"] = round(
        sum(float(s.get("hazard_saturated_eos_frac", 0.0)) * float(s.get("n_steps", 0)) for s in summaries) / d_tot, 4
    )
    for ph in ("early", "mid", "late"):
        ph_n = sum(int(s.get("by_phase", {}).get(ph, {}).get("n_steps", 0)) for s in summaries)
        dpn = max(1.0, float(ph_n))
        ph_out: dict[str, Any] = {"n_steps": int(ph_n)}
        for k in ("expected_u", "expected_r", "expected_h", "std_q0_u", "std_q0_r", "policy_kl_vs_q0", "ess", "boundary_eos_event_rate"):
            wsum = sum(
                float(s.get("by_phase", {}).get(ph, {}).get(k, 0.0))
                * float(s.get("by_phase", {}).get(ph, {}).get("n_steps", 0))
                for s in summaries
            )
            ph_out[k] = round(wsum / dpn, 5) if ph_n else 0.0
        for ik in ("eos_before_boundary", "eos_behind_boundary", "committed_content_occluded_tokens"):
            ph_out[ik] = int(sum(int(s.get("by_phase", {}).get(ph, {}).get(ik, 0)) for s in summaries))
        for rph in ("rcd_mean_opp_deficit", "rcd_binding_rate", "rcd_mean_kl_vs_cp", "rcd_v2_mean_delta_g", "rcd_v2_mean_kl_vs_cp"):
            if any(rph in s.get("by_phase", {}).get(ph, {}) for s in summaries):
                wsum = sum(
                    float(s.get("by_phase", {}).get(ph, {}).get(rph, 0.0))
                    * float(s.get("by_phase", {}).get(ph, {}).get("n_steps", 0))
                    for s in summaries
                )
                ph_out[rph] = round(wsum / dpn, 6 if rph.startswith("rcd_v2_") else 5) if ph_n else 0.0
        if any("n_active" in s.get("by_phase", {}).get(ph, {}) for s in summaries):
            ph_out["n_active"] = int(sum(int(s.get("by_phase", {}).get(ph, {}).get("n_active", 0)) for s in summaries))
        out["by_phase"][ph] = ph_out

    if any(s.get("telemetry_type") == "rcd_v2" for s in summaries):
        out["telemetry_type"] = "rcd_v2"
        first_v2 = next((s for s in summaries if s.get("telemetry_type") == "rcd_v2"), {})
        out["rcd_v2_version"] = first_v2.get("rcd_v2_version", RCD_V2_VERSION)
        out["rcd_v2_config_hash"] = first_v2.get("rcd_v2_config_hash")

        n_traj = sum(int(s.get("rcd_v2_n_trajectories", 0)) for s in summaries)
        n_traj_act = sum(int(s.get("rcd_v2_n_traj_activated", 0)) for s in summaries)
        n_act = sum(int(s.get("rcd_v2_n_active_steps", 0)) for s in summaries)
        n_elig = sum(int(s.get("rcd_v2_n_eligible_steps", 0)) for s in summaries)
        n_unc = sum(int(s.get("rcd_v2_uncertified_steps", 0)) for s in summaries)
        out["rcd_v2_n_trajectories"] = int(n_traj)
        out["rcd_v2_n_traj_activated"] = int(n_traj_act)
        out["rcd_v2_traj_activation_rate"] = round(float(n_traj_act) / float(max(1, n_traj)), 6) if n_traj > 0 else 0.0
        if n_traj_act > 0:
            fas_wsum = sum(
                float(s.get("rcd_v2_mean_first_act_step", 0.0)) * float(s.get("rcd_v2_n_traj_activated", 0))
                for s in summaries
            )
            out["rcd_v2_mean_first_act_step"] = round(fas_wsum / float(n_traj_act), 4)
        else:
            out["rcd_v2_mean_first_act_step"] = 0.0
        if n_traj > 0:
            fatv_wsum = sum(
                float(s.get("rcd_v2_mean_first_act_tv", 0.0)) * float(s.get("rcd_v2_n_trajectories", 0))
                for s in summaries
            )
            out["rcd_v2_mean_first_act_tv"] = round(fatv_wsum / float(n_traj), 6)
        else:
            out["rcd_v2_mean_first_act_tv"] = 0.0

        out["rcd_v2_n_active_steps"] = int(n_act)
        out["rcd_v2_step_activation_rate"] = round(float(n_act) / d_tot, 6)
        out["rcd_v2_n_eligible_steps"] = int(n_elig)
        out["rcd_v2_eligible_activation_rate"] = round(float(n_act) / float(max(1, n_elig)), 6) if n_elig > 0 else 0.0
        out["rcd_v2_uncertified_steps"] = int(n_unc)
        unc_recs: list[dict[str, Any]] = []
        for s in summaries:
            unc_recs.extend(list(s.get("rcd_v2_uncertified_records", [])))
            if len(unc_recs) >= 10000:
                break
        out["rcd_v2_uncertified_records"] = unc_recs[:10000]

        skip_counts: dict[str, int] = {}
        for s in summaries:
            for rk, rv in s.get("rcd_v2_skip_reasons", {}).items():
                skip_counts[rk] = int(skip_counts.get(rk, 0)) + int(rv)
        out["rcd_v2_skip_reasons"] = dict(sorted(skip_counts.items()))

        d_act = max(1.0, float(n_act))
        act_keys = (
            "rcd_v2_active_mean_delta_g", "rcd_v2_active_mean_V_lower", "rcd_v2_active_mean_V_free",
            "rcd_v2_active_mean_tv_vs_p", "rcd_v2_active_mean_kl_vs_p", "rcd_v2_active_mean_dual_gap",
            "rcd_v2_active_mean_dual_iters", "rcd_v2_active_mixing_rate",
        )
        for ak in act_keys:
            if n_act > 0:
                wsum = sum(float(s.get(ak, 0.0)) * float(s.get("rcd_v2_n_active_steps", 0)) for s in summaries)
                val = wsum / d_act
                out[ak] = val if ak == "rcd_v2_active_mean_dual_gap" else round(val, 6)
            else:
                out[ak] = 0.0
        out["rcd_v2_max_dual_gap_active"] = max((float(s.get("rcd_v2_max_dual_gap_active", 0.0)) for s in summaries), default=0.0)
        out["rcd_v2_max_primal_viol"] = max((float(s.get("rcd_v2_max_primal_viol", 0.0)) for s in summaries), default=0.0)

        v2_fkeys = (
            "rcd_v2_mean_kl_vs_cp", "rcd_v2_mean_kl_vs_p", "rcd_v2_mean_tv_vs_p",
            "rcd_v2_mean_exp_rbar", "rcd_v2_mean_exp_rexact", "rcd_v2_mean_mu_a",
            "rcd_v2_mean_q_a", "rcd_v2_mean_q_a_full", "rcd_v2_mean_mu_g", "rcd_v2_mean_q_g",
            "rcd_v2_mean_mu_c", "rcd_v2_mean_q_c", "rcd_v2_mean_pos0_prob", "rcd_v2_mean_pos1_prob",
            "rcd_v2_mean_unmapped_mass", "rcd_v2_mean_wall_ms",
        )
        for rk in v2_fkeys:
            wsum = sum(float(s.get(rk, 0.0)) * float(s.get("n_steps", 0)) for s in summaries)
            out[rk] = round(wsum / d_tot, 6)
        rc_tot = sum(int(s.get("rcd_v2_r_change_count", 0)) for s in summaries)
        out["rcd_v2_r_change_count"] = int(rc_tot)
        if rc_tot > 0:
            rc_wsum = sum(float(s.get("rcd_v2_mean_r_change", 0.0)) * float(s.get("rcd_v2_r_change_count", 0)) for s in summaries)
            out["rcd_v2_mean_r_change"] = round(rc_wsum / float(rc_tot), 6)
        else:
            out["rcd_v2_mean_r_change"] = 0.0
        out["rcd_v2_zero_dl_raw_steps"] = int(sum(int(s.get("rcd_v2_zero_dl_raw_steps", 0)) for s in summaries))
        for rik in ("occluded_lex_tokens_total", "occluded_fmt_tokens_total"):
            out[rik] = int(sum(int(s.get(rik, 0)) for s in summaries))
        all_blocks_v2: set[str] = set()
        for s in summaries:
            all_blocks_v2.update(s.get("by_block", {}).keys())
        if all_blocks_v2:
            by_block_v2: dict[str, Any] = {}
            for bk in sorted(all_blocks_v2, key=lambda z: int(z)):
                bn = sum(int(s.get("by_block", {}).get(bk, {}).get("n_steps", 0)) for s in summaries)
                bact = sum(int(s.get("by_block", {}).get(bk, {}).get("n_active", 0)) for s in summaries)
                dbn = max(1.0, float(bn))
                by_block_v2[bk] = {
                    "n_steps": int(bn),
                    "n_active": int(bact),
                    "activation_rate": round(float(bact) / dbn, 6) if bn else 0.0,
                    "boundary_eos_event_rate": round(sum(float(s.get("by_block", {}).get(bk, {}).get("boundary_eos_event_rate", 0.0)) * float(s.get("by_block", {}).get(bk, {}).get("n_steps", 0)) for s in summaries) / dbn, 4) if bn else 0.0,
                }
            out["by_block"] = by_block_v2
    elif any(s.get("telemetry_type") == "rcd" for s in summaries):
        out["telemetry_type"] = "rcd"
        rcd_fkeys = (
            "rcd_mean_A_star", "rcd_mean_base_opp", "rcd_mean_achieved_opp", "rcd_mean_opp_deficit",
            "rcd_binding_rate", "rcd_mean_nu", "rcd_mean_kl_vs_cp", "rcd_mean_kl_vs_plam",
            "rcd_mean_tv_vs_plam", "rcd_mean_exp_rbar", "rcd_mean_logit_tv_cert",
            "rcd_mean_pos0_prob", "rcd_mean_pos1_prob", "rcd_mean_unmapped_mass", "rcd_mean_wall_ms",
        )
        for rk in rcd_fkeys:
            wsum = sum(float(s.get(rk, 0.0)) * float(s.get("n_steps", 0)) for s in summaries)
            out[rk] = round(wsum / d_tot, 5)
        rc_tot = sum(int(s.get("rcd_r_change_count", 0)) for s in summaries)
        out["rcd_r_change_count"] = int(rc_tot)
        if rc_tot > 0:
            rc_wsum = sum(float(s.get("rcd_mean_r_change", 0.0)) * float(s.get("rcd_r_change_count", 0)) for s in summaries)
            out["rcd_mean_r_change"] = round(rc_wsum / float(rc_tot), 5)
        else:
            out["rcd_mean_r_change"] = 0.0
        for rik in ("occluded_lex_tokens_total", "occluded_fmt_tokens_total"):
            out[rik] = int(sum(int(s.get(rik, 0)) for s in summaries))
        all_blocks: set[str] = set()
        for s in summaries:
            all_blocks.update(s.get("by_block", {}).keys())
        if all_blocks:
            by_block_out: dict[str, Any] = {}
            for bk in sorted(all_blocks, key=lambda z: int(z)):
                bn = sum(int(s.get("by_block", {}).get(bk, {}).get("n_steps", 0)) for s in summaries)
                dbn = max(1.0, float(bn))
                by_block_out[bk] = {
                    "n_steps": int(bn),
                    "binding_rate": round(sum(float(s.get("by_block", {}).get(bk, {}).get("binding_rate", 0.0)) * float(s.get("by_block", {}).get(bk, {}).get("n_steps", 0)) for s in summaries) / dbn, 5) if bn else 0.0,
                    "boundary_eos_event_rate": round(sum(float(s.get("by_block", {}).get(bk, {}).get("boundary_eos_event_rate", 0.0)) * float(s.get("by_block", {}).get(bk, {}).get("n_steps", 0)) for s in summaries) / dbn, 4) if bn else 0.0,
                    "mean_opp_deficit": round(sum(float(s.get("by_block", {}).get(bk, {}).get("mean_opp_deficit", 0.0)) * float(s.get("by_block", {}).get(bk, {}).get("n_steps", 0)) for s in summaries) / dbn, 5) if bn else 0.0,
                }
            out["by_block"] = by_block_out

    if any(s.get("telemetry_type") == "pcd" for s in summaries):
        out["telemetry_type"] = "pcd"
        first_p = next((s for s in summaries if s.get("telemetry_type") == "pcd"), {})
        out["pcd_version"] = first_p.get("pcd_version", PCD_VERSION)
        out["pcd_config_hash"] = first_p.get("pcd_config_hash")
        out["exposure_scope"] = first_p.get("exposure_scope", "full_canvas")
        n_traj = sum(int(s.get("n_trajectories", 0)) for s in summaries)
        n_rsteps = sum(int(s.get("row_step_count", 0)) for s in summaries)
        out["n_trajectories"] = int(n_traj)
        out["row_step_count"] = int(n_rsteps)
        out["pcd_nonfinite_steps"] = int(sum(int(s.get("pcd_nonfinite_steps", 0)) for s in summaries))
        out["near_rank_threshold_steps"] = int(sum(int(s.get("near_rank_threshold_steps", 0)) for s in summaries))
        out["hist_mem_bytes_peak"] = max((int(s.get("hist_mem_bytes_peak", 0)) for s in summaries), default=0)
        denom_t = float(max(1, n_traj))
        denom_r = float(max(1, n_rsteps))
        out["p_E_delay_trajectory"] = round(
            sum(float(s.get("p_E_delay_trajectory", 0.0)) * int(s.get("n_trajectories", 0)) for s in summaries) / denom_t, 6
        )
        out["p_E_floor_trajectory"] = round(
            sum(float(s.get("p_E_floor_trajectory", 0.0)) * int(s.get("n_trajectories", 0)) for s in summaries) / denom_t, 6
        )
        out["p_E_event_C_trajectory"] = round(
            sum(float(s.get("p_E_event_C_trajectory", 0.0)) * int(s.get("n_trajectories", 0)) for s in summaries) / denom_t, 6
        )
        out["sum_d_per_trajectory"] = round(
            sum(float(s.get("sum_d_per_trajectory", 0.0)) * int(s.get("n_trajectories", 0)) for s in summaries) / denom_t, 6
        )
        out["sum_kl_delay_per_trajectory"] = round(
            sum(float(s.get("sum_kl_delay_per_trajectory", 0.0)) * int(s.get("n_trajectories", 0)) for s in summaries) / denom_t, 6
        )
        out["sum_kl_floor_per_trajectory"] = round(
            sum(float(s.get("sum_kl_floor_per_trajectory", 0.0)) * int(s.get("n_trajectories", 0)) for s in summaries) / denom_t, 6
        )
        out["mean_d"] = round(
            sum(float(s.get("mean_d", 0.0)) * int(s.get("row_step_count", 0)) for s in summaries) / denom_r, 6
        )
        out["mean_w"] = round(
            sum(float(s.get("mean_w", 0.0)) * int(s.get("row_step_count", 0)) for s in summaries) / denom_r, 6
        )
        out["delay_active_step_rate"] = round(
            sum(float(s.get("delay_active_step_rate", 0.0)) * int(s.get("row_step_count", 0)) for s in summaries) / denom_r, 6
        )
        out["floor_active_step_rate"] = round(
            sum(float(s.get("floor_active_step_rate", 0.0)) * int(s.get("row_step_count", 0)) for s in summaries) / denom_r, 6
        )
        skip_counts: dict[str, int] = {}
        for s in summaries:
            for rk, rv in s.get("skip_reasons", {}).items():
                skip_counts[rk] = int(skip_counts.get(rk, 0)) + int(rv)
        out["skip_reasons"] = dict(sorted(skip_counts.items()))
        ph_merged: dict[str, Any] = {}
        for ph in ("early", "mid", "late"):
            ph_rows = sum(int(s.get("phase_stats", {}).get(ph, {}).get("n_rows", 0)) for s in summaries)
            ph_out: dict[str, Any] = {"n_rows": int(ph_rows)}
            for ik in ("floor_active", "delay_eligible", "delay_active", "event_C_active"):
                ph_out[ik] = int(sum(int(s.get("phase_stats", {}).get(ph, {}).get(ik, 0)) for s in summaries))
            for sk in ("sum_w", "sum_d", "sum_kl_floor", "sum_kl_delay", "sum_kl_vs_p0", "sum_kl_vs_cp", "sum_exp_rbar_Q", "sum_exp_D_P0", "sum_exp_D_P", "sum_exp_D_Q"):
                ph_out[sk] = round(sum(float(s.get("phase_stats", {}).get(ph, {}).get(sk, 0.0)) for s in summaries), 6)
            ph_merged[ph] = ph_out
        out["phase_stats"] = ph_merged
    return out


def _aggregate_per_dataset_telemetry(pred_path: Path) -> tuple[list[int], dict[str, dict[str, Any]]]:
    if not pred_path.exists():
        return [], {}
    all_nfe: list[int] = []
    by_ds: dict[str, dict[str, Any]] = {}
    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ds = str(rec.get("dataset", "unknown"))
            ent = by_ds.setdefault(
                ds,
                {
                    "n_items": 0,
                    "nfe_chunks": [],
                    "total_forward_passes": 0,
                    "wall_sec": 0.0,
                    "daedal_stage1_chunks": [],
                    "daedal_stage2_chunks": [],
                    "final_gen_lengths": [],
                },
            )
            ent["n_items"] += 1
            chunks = [int(x) for x in rec.get("nfe_chunks", [])]
            if chunks:
                ent["nfe_chunks"].extend(chunks)
                all_nfe.extend(chunks)
                ent["total_forward_passes"] += int(sum(chunks))
            if "wall_sec_item" in rec and rec["wall_sec_item"] is not None:
                ent["wall_sec"] += float(rec["wall_sec_item"])
            for s1 in rec.get("daedal_stage1_nfe_chunks", []):
                ent["daedal_stage1_chunks"].append(int(s1))
            for s2 in rec.get("daedal_stage2_nfe_chunks", []):
                ent["daedal_stage2_chunks"].append(int(s2))
            for gl in rec.get("final_gen_lengths", []):
                ent["final_gen_lengths"].append(int(gl))

    summary: dict[str, dict[str, Any]] = {}
    for ds, ent in sorted(by_ds.items()):
        ds_out: dict[str, Any] = {
            "n_items": int(ent["n_items"]),
            "mean_nfe": round(float(np.mean(ent["nfe_chunks"])), 2) if ent["nfe_chunks"] else None,
            "total_forward_passes": int(ent["total_forward_passes"]) if ent["nfe_chunks"] else None,
            "wall_sec": round(float(ent["wall_sec"]), 2) if ent["wall_sec"] > 0 else None,
        }
        if ent["daedal_stage1_chunks"]:
            ds_out["daedal_stage1_nfe_mean"] = round(float(np.mean(ent["daedal_stage1_chunks"])), 2)
            ds_out["daedal_stage2_nfe_mean"] = round(float(np.mean(ent["daedal_stage2_chunks"])), 2)
        if ent["final_gen_lengths"]:
            ds_out["final_gen_length_mean"] = round(float(np.mean(ent["final_gen_lengths"])), 2)
        summary[ds] = ds_out
    return all_nfe, summary


def load_completed_ids(pred_path: Path) -> set[str]:
    done: set[str] = set()
    if not pred_path.exists():
        return done
    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            done.add(rec["id"])
    return done


def compute_item_seed(base_seed: int, item_id: str, chunk_idx: int) -> int:
    """Deterministic per-item, per-chunk seed invariant to resume order.

    Preserves exact legacy seeds for `base_seed == 42`, while separating alternative
    `base_seed` values by 10_000_000 so `--seed 43` never collides with `seed=42, chunk_idx=1`.
    """
    digest = hashlib.sha256(item_id.encode("utf-8")).digest()
    item_offset = int.from_bytes(digest[:4], "big") % 100_000
    seed_block = (int(base_seed) - 42) * 10_000_000 if int(base_seed) != 42 else 0
    return int(42 + seed_block + item_offset * 100 + chunk_idx)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", default="configs/r6_protocol.yaml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", help="Hugging Face revision shared by weights, model code, and tokenizer")
    parser.add_argument("--arch", choices=("dream", "llada", *BLOCK_ARCHS, "ar"), required=True)
    parser.add_argument("--datasets", default="coverageqa,popqa_stratified,infinity_chat100")
    parser.add_argument("--split", choices=["smoke10", "fm4_30", "val_unseen", "test_unseen", "short_suite", "short_test", "pilot", "full"], default="pilot")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--steps", type=int, default=0, help="Denoising steps; 0 = auto match dataset max_new_tokens")
    parser.add_argument("--steps-ratio", type=float, default=None, help="Optional fraction of max_new_tokens when --steps == 0")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Override dataset max_new_tokens (e.g. L sensitivity probe)")
    parser.add_argument("--alg", default="entropy")
    parser.add_argument("--block-length", type=int, default=None, help="Block length for Semi-AR decoding (default 32)")
    parser.add_argument("--temperature", type=float, default=None, help="Override decoding temperature")
    parser.add_argument("--top-p", type=float, default=None, help="Override nucleus sampling top_p")
    parser.add_argument("--rank-temperature", type=float, default=None, help="Optional decoupled position-ranking temperature")
    parser.add_argument("--rank-pre-top-p", action="store_true", help="Compute position-ranking probs before top-p truncation")
    parser.add_argument("--log-candidate-acceptance", action="store_true", help="Log candidate-level acceptance histogram and local d_t")
    parser.add_argument("--sas-commit", action="store_true", help="Enable contiguous-prefix Stop-Content Decoupling at commitment time")
    parser.add_argument("--sas-early-frac", type=float, default=0.85, help="Fraction of denoising steps where SAS-Commit guards floating stops")
    parser.add_argument("--sas-min-content", type=int, default=1, help="Minimum committed non-stop content tokens required before allowing stop")
    parser.add_argument(
        "--sn-coe-mode",
        choices=["none", "target_disp", "zscore"],
        default="none",
        help="Scale-Normalized Calibrated Order Exploration mode",
    )
    parser.add_argument("--sn-coe-target-disp", type=float, default=0.35, help="Target local displacement d_t for sn-coe-mode=target_disp")
    parser.add_argument("--sn-coe-z-temp", type=float, default=0.40, help="Normalized temperature for sn-coe-mode=zscore")
    parser.add_argument("--tlc-tpos", type=float, default=1.0, help="Position temperature T_pos for faithful --alg tlc")
    parser.add_argument("--rac-enable", action="store_true", help="Enable Stage II Reachability-Aware Commitment (RAC)")
    parser.add_argument("--rac-prior", choices=["pl05", "pl10", "pl15", "pl20", "midrank15"], default="pl15")
    parser.add_argument("--rac-alpha", type=float, default=3.0, help="RAC visible content utility weight alpha")
    parser.add_argument("--rac-gamma", type=float, default=6.0, help="RAC boundary truncation risk weight gamma")
    parser.add_argument("--rac-eta-h", type=float, default=0.0, help="RAC boundary-shift probability penalty eta_h")
    parser.add_argument("--rac-risk-mode", choices=["all", "mask"], default="all")
    parser.add_argument("--rac-u-mode", choices=["visible", "additive"], default="visible")
    parser.add_argument("--rac-interaction-mode", choices=["joint", "u_additive", "full_additive"], default=None)
    parser.add_argument("--rac-kl-cap", type=float, default=0.0, help="Optional KL trust-region cap per step (0 = off)")
    parser.add_argument("--rac-early-window-frac", type=float, default=None, help="Optional cutoff fraction rho; switch to Strict Det after rho*T")
    parser.add_argument("--hazard-eta-max", type=float, default=0.0, help="Optional Direction 3 factorized stop hazard max strength")
    parser.add_argument("--hazard-kl-budget", type=float, default=0.02, help="Per-step Bernoulli KL budget for Direction 3 hazard")
    parser.add_argument("--rcd-enable", action="store_true", help="Enable Stage II-F Role-Constrained Decoding (RCD)")
    parser.add_argument("--rcd-tau", type=float, default=0.15, help="RCD Conditional-Poisson base confidence temperature tau")
    parser.add_argument("--rcd-lam", type=float, default=18.0, help="RCD normalized lexical exposure aversion lambda")
    parser.add_argument("--rcd-eta", type=float, default=0.02, help="RCD visible lexical opportunity floor parameter eta")
    parser.add_argument("--rcd-floor-mode", choices=["squared", "proportional", "none"], default="squared")
    parser.add_argument("--rcd-neighbor-bit", action="store_true", help="Enable prespecified 1-bit left-neighbor exposure ablation (A3)")
    parser.add_argument("--rcd-v2-enable", action="store_true", help="Enable RCD v2 (DEV 0.1) single-step certified lexical-competition intervention")
    parser.add_argument("--rcd-v2-tau", type=float, default=0.15, help="RCD v2 Conditional-Poisson temperature tau")
    parser.add_argument("--rcd-v2-lam", type=float, default=18.0, help="RCD v2 additive exposure aversion lambda")
    parser.add_argument("--rcd-v2-beta", type=float, default=8.0, help="RCD v2 inverse KL temperature beta")
    parser.add_argument("--rcd-v2-kappa", type=float, default=0.75, help="RCD v2 per-intervention KL trust-region cap kappa")
    parser.add_argument("--rcd-v2-eps-a", type=float, default=0.05, help="RCD v2 relative lexical opportunity protection slack eps_A")
    parser.add_argument("--rcd-v2-eps-c", type=float, default=0.15, help="RCD v2 confidence-sum drop budget eps_C")
    parser.add_argument("--rcd-v2-eps-r", type=float, default=0.01, help="RCD v2 exposure increase budget eps_R")
    parser.add_argument("--rcd-v2-gamma", type=float, default=0.005, help="RCD v2 minimum certified net benefit threshold gamma")
    parser.add_argument("--rcd-v2-score-mode", choices=["g", "g2", "three_draw", "a"], default="g")
    parser.add_argument("--rcd-v2-window-mode", choices=["early_quarter", "step0", "all"], default="early_quarter")
    parser.add_argument("--rcd-v2-no-exposure-constraints", action="store_true", help="Omit r+/r0 constraints (for 2x2 no-exposure ablation)")
    parser.add_argument("--rcd-v2-disable-intervention", action="store_true", help="Disable intervention inside RCD v2 selector (coupled P control)")
    parser.add_argument("--rcd-v2-dual-gap-tol", type=float, default=1e-8, help="RCD v2 certified dual-gap tolerance")
    parser.add_argument("--pcd-enable", action="store_true", help="Enable Precedence-Constrained Decoding (PCD v0.1)")
    parser.add_argument("--pcd-tau", type=float, default=0.15, help="PCD Conditional-Poisson temperature tau")
    parser.add_argument("--pcd-lam", type=float, default=18.0, help="PCD additive exposure aversion lambda")
    parser.add_argument("--pcd-eta", type=float, default=0.05, help="PCD exploration floor eta")
    parser.add_argument("--pcd-floor-start-step", type=int, default=2, help="First denoising step where PCD floor is active")
    parser.add_argument("--pcd-beta", type=float, default=4.0, help="PCD inverse KL penalty beta on co-commitment C")
    parser.add_argument("--pcd-delta", type=float, default=0.02, help="PCD exogenous A3 error tolerance delta")
    parser.add_argument("--pcd-history-len", type=int, default=8, help="PCD history window length h")
    parser.add_argument("--pcd-min-history", type=int, default=5, help="PCD minimum contiguous history rows n")
    parser.add_argument("--pcd-min-dof", type=int, default=2, help="PCD minimum residual degrees of freedom n - rank(Z)")
    parser.add_argument("--pcd-min-gamma-per-sqrt-n", type=float, default=0.01, help="PCD minimum gamma/sqrt(n)")
    parser.add_argument("--pcd-risk-sign-tol", type=float, default=1e-12, help="PCD conservative risk sign guard tolerance")
    parser.add_argument("--pcd-no-risk-constraint", action="store_true", help="Disable D risk constraint in PCD delay step")
    parser.add_argument("--pcd-no-residual-compat", action="store_true", help="Disable §5.4 residual compatibility checks")
    parser.add_argument("--pcd-signal-mode", choices=list(VALID_SIGNAL_MODES), default="history_contrast")
    parser.add_argument("--pcd-solver-mode", choices=list(VALID_SOLVER_MODES), default="conditional_qz",
                        help="four_group adds 01 -> 00 on a fixed two-writes-per-step schedule")
    parser.add_argument("--pcd-const-signal-value", type=float, default=0.25)
    parser.add_argument("--pcd-disable-intervention", action="store_true", help="Disable PCD floor & delay (exact P_0)")
    parser.add_argument("--pcd-history-dtype", choices=list(VALID_HISTORY_DTYPES), default="float64")
    parser.add_argument("--rcd-leftmost-only", action="store_true", help="Restrict RCD lexical floor to the leftmost masked position (LFstart2)")
    parser.add_argument("--rcd-floor-start-step", type=int, default=0, help="First 0-indexed step where RCD floor is active (2 for LFstart2)")
    parser.add_argument("--hnr-enable", action="store_true", help="Enable Head-only Nucleus Repulsion (HNR) at generation position 0")
    parser.add_argument("--hnr-gamma", type=float, default=64.0 / 7.0, help="HNR repulsion coefficient gamma")
    parser.add_argument("--hnr-temp", type=float, default=0.6, help="HNR repulsion temperature divisor")
    parser.add_argument("--hnr-predict", action="store_true", help="Enable HNR same-step commit prediction cascade (for deterministic det_hnr)")
    parser.add_argument("--exclude-mask-logit", action="store_true", help="Explicitly mask MASK token logit to -inf at sampling support")
    parser.add_argument("--alg-temp", type=float, default=None, help="Override position-selection Gumbel temperature")
    parser.add_argument(
        "--preserve-stop-commitments", action="store_true",
        help="Keep deterministic top-k stop decisions and sample the remaining non-stop positions with a separate RNG",
    )
    parser.add_argument(
        "--alg-temp-schedule",
        choices=["constant", "high_to_low", "low_to_high", "first_step"],
        default="constant",
        help="Position-selection noise schedule across denoising steps",
    )
    parser.add_argument("--eos-suppress-frac", type=float, default=0.0, help="Fraction of early steps [0..1] suppressing EOS logits")
    parser.add_argument("--eoser-min-gamma", type=float, default=1.0, help="EOSER minimum confidence scaling gamma (<1 enables EOSER)")
    parser.add_argument("--eoser-mode", choices=["linear", "ass"], default="linear", help="EOSER restoration schedule")
    parser.add_argument("--taps-sigma", type=float, default=0.0, help="TAPS peak Gaussian perturbation sigma (>0 enables TAPS)")
    parser.add_argument("--taps-psi", type=float, default=0.90, help="TAPS clean-mix weight psi")
    parser.add_argument("--taps-start", type=float, default=0.10, help="TAPS window start fraction")
    parser.add_argument("--taps-until", type=float, default=0.70, help="TAPS window end fraction")
    parser.add_argument("--use-ass-schedule", action="store_true", help="Use Ascending Step-Size (ASS) power-of-2 schedule")
    parser.add_argument("--forbid-stop-at-pos0", action="store_true", help="Mask stop tokens at generation pos 0 while masked (E3 causal veto)")
    parser.add_argument("--official-thres", type=float, default=0.9, help="Confidence threshold for official_tct (2-temps-dLLM)")
    parser.add_argument("--egi-init-temp", type=float, default=0.9, help="Step-1 sampling temperature for paper-faithful egi_paper")
    parser.add_argument("--egi-entropy-temp", type=float, default=1.0, help="Step-1 entropy temperature for paper-faithful egi_paper")
    parser.add_argument("--taps-ban-special", action="store_true", help="Enable upstream TAPS ban_chat_special_tokens (off by default for QA/Short compliance)")
    parser.add_argument("--seed", type=int, default=None, help="Override base RNG seed from protocol yaml")
    parser.add_argument("--start-chunk", type=int, default=0, help="Skip generating chunks < start_chunk (reused from --merge-prefix-dir)")
    parser.add_argument("--merge-prefix-dir", default=None, help="Existing run directory supplying chunks [0..start_chunk-1] for K-scaling")
    parser.add_argument("--log-sel-entropy", action="store_true", help="Use unified custom Dream loop to log normalized selection entropy")
    parser.add_argument("--precision", choices=["nf4", "bf16"], default=None, help="Quantization/dtype profile")
    parser.add_argument("--prompt-mode", choices=["unified_fewshot", "chat_template"], default="unified_fewshot")
    parser.add_argument("--open-prompt-mode", choices=["unified_fewshot", "chat_template"], default=None)
    parser.add_argument("--batch-size-qa", type=int, default=None)
    parser.add_argument("--batch-size-open", type=int, default=None)
    parser.add_argument("--run-lem", action="store_true", help="Run leave-entity-masked pass on PopQA outputs (dLLM only)")
    parser.add_argument("--max-items", type=int, default=None, help="Optional cap on newly processed items (for smoke/resume tests)")
    parser.add_argument("--out-dir", required=True)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.alg in ("strict_tpp", "tlc") and (args.preserve_stop_commitments or float(args.eoser_min_gamma) < 1.0):
        parser.error("--alg strict_tpp/tlc forbids candidate-dependent --preserve-stop-commitments and --eoser-min-gamma < 1.0")
    if sum(bool(x) for x in (args.rcd_enable, args.rcd_v2_enable, args.rac_enable, args.pcd_enable)) > 1:
        raise ValueError("--rcd-enable, --rcd-v2-enable, --rac-enable, and --pcd-enable cannot be used together")
    if args.hnr_enable and args.arch == "ar":
        parser.error("--hnr-enable requires a diffusion architecture")
    if args.rcd_enable:
        if args.arch == "ar":
            parser.error("--rcd-enable requires a diffusion architecture")
        if args.alg != "strict_tpp":
            parser.error("--rcd-enable requires --alg strict_tpp (identity-blind selection)")
        if float(args.rcd_tau) <= 0.0 or float(args.rcd_lam) < 0.0 or not (0.0 <= float(args.rcd_eta) < 1.0):
            parser.error("--rcd-tau must be > 0, --rcd-lam >= 0, and 0 <= --rcd-eta < 1")
    rcd_v2_cfg: RCDv2Config | None = None
    if args.rcd_v2_enable:
        if args.arch == "ar":
            parser.error("--rcd-v2-enable requires a diffusion architecture")
        if args.alg != "strict_tpp":
            parser.error("--rcd-v2-enable requires --alg strict_tpp (identity-blind selection)")
        if args.preserve_stop_commitments or float(args.eoser_min_gamma) < 1.0 or args.sas_commit or args.sn_coe_mode != "none":
            parser.error("--rcd-v2-enable cannot be combined with EOSER, --preserve-stop-commitments, SAS, or SN-COE")
        try:
            rcd_v2_cfg = RCDv2Config(
                tau=float(args.rcd_v2_tau),
                lam=float(args.rcd_v2_lam),
                beta=float(args.rcd_v2_beta),
                kappa=float(args.rcd_v2_kappa),
                eps_a=float(args.rcd_v2_eps_a),
                eps_c=float(args.rcd_v2_eps_c),
                eps_r=float(args.rcd_v2_eps_r),
                gamma=float(args.rcd_v2_gamma),
                score_mode=str(args.rcd_v2_score_mode),
                window_mode=str(args.rcd_v2_window_mode),
                enforce_exposure_constraints=not bool(args.rcd_v2_no_exposure_constraints),
                intervention_enable=not bool(args.rcd_v2_disable_intervention),
                dual_gap_tol=float(args.rcd_v2_dual_gap_tol),
            )
        except ValueError as exc:
            parser.error(f"Invalid --rcd-v2-* configuration: {exc}")
    pcd_cfg: PCDConfig | None = None
    if args.pcd_enable:
        if args.arch == "ar":
            parser.error("--pcd-enable requires a diffusion architecture")
        if args.alg != "strict_tpp":
            parser.error("--pcd-enable requires --alg strict_tpp (identity-blind selection)")
        if args.pcd_solver_mode in FOUR_MODES and args.steps <= 0 and args.steps_ratio != 0.5:
            parser.error("four_group requires k=2. Use --steps-ratio 0.5 or explicit half-length --steps")
        if args.preserve_stop_commitments or float(args.eoser_min_gamma) < 1.0 or args.sas_commit or args.sn_coe_mode != "none":
            parser.error("--pcd-enable cannot be combined with EOSER, --preserve-stop-commitments, SAS, or SN-COE")
        try:
            pcd_cfg = PCDConfig(
                tau=float(args.pcd_tau),
                lam=float(args.pcd_lam),
                eta=float(args.pcd_eta),
                floor_start_step=int(args.pcd_floor_start_step),
                beta=float(args.pcd_beta),
                delta=float(args.pcd_delta),
                history_len=int(args.pcd_history_len),
                min_history=int(args.pcd_min_history),
                min_dof=int(args.pcd_min_dof),
                min_gamma_per_sqrt_n=float(args.pcd_min_gamma_per_sqrt_n),
                risk_sign_tol=float(args.pcd_risk_sign_tol),
                enforce_risk_constraint=not bool(args.pcd_no_risk_constraint),
                check_residual_compat=not bool(args.pcd_no_residual_compat),
                signal_mode=str(args.pcd_signal_mode),
                solver_mode=str(args.pcd_solver_mode),
                const_signal_value=float(args.pcd_const_signal_value),
                intervention_enable=not bool(args.pcd_disable_intervention),
                history_dtype=str(args.pcd_history_dtype),
            )
        except ValueError as exc:
            parser.error(f"Invalid --pcd-* configuration: {exc}")
    if args.rcd_enable and (args.preserve_stop_commitments or float(args.eoser_min_gamma) < 1.0 or args.sas_commit or args.sn_coe_mode != "none"):
        parser.error("--rcd-enable cannot be combined with EOSER, --preserve-stop-commitments, SAS, or SN-COE")
    if args.rac_enable and (args.preserve_stop_commitments or float(args.eoser_min_gamma) < 1.0 or args.sas_commit or args.sn_coe_mode != "none"):
        parser.error("--rac-enable cannot be combined with EOSER, --preserve-stop-commitments, SAS, or SN-COE")
    if args.sas_commit and args.preserve_stop_commitments:
        parser.error("--sas-commit cannot be combined with --preserve-stop-commitments")
    if args.sn_coe_mode != "none" and args.alg_temp is not None and float(args.alg_temp) > 0.0:
        parser.error("--sn-coe-mode cannot be combined with non-zero --alg-temp")
    if args.preserve_stop_commitments and (args.arch == "ar" or args.alg != "maskgit_plus"):
        parser.error("--preserve-stop-commitments requires a diffusion model and --alg maskgit_plus")
    is_block = args.arch in BLOCK_ARCHS
    if is_block and not (
        args.block_length
        and args.alg in ("maskgit_plus", "strict_tpp", "tpp", "tlc")
        and (
            args.preserve_stop_commitments
            or args.alg in ("strict_tpp", "tlc")
            or args.rac_enable
            or args.rcd_enable
            or args.rcd_v2_enable
            or args.pcd_enable
            or args.sas_commit
            or args.sn_coe_mode != "none"
        )
        and args.alg_temp_schedule == "constant"
        and args.eoser_min_gamma == 1.0 and args.taps_sigma == args.eos_suppress_frac == 0.0
        and not (args.run_lem or args.use_ass_schedule or args.forbid_stop_at_pos0)
    ):
        parser.error("Block order decoding requires fixed blocks with unchanged stop rules and TAPS off")

    proto = load_protocol(args.protocol)
    hw = get_hardware_profile(proto, precision=args.precision)
    model_spec = resolve_model_spec(args.model, proto)

    batch_size_qa = args.batch_size_qa if args.batch_size_qa is not None else int(hw.get("batch_size_qa", 8))
    batch_size_open = args.batch_size_open if args.batch_size_open is not None else int(hw.get("batch_size_open", 4))
    temp = float(args.temperature) if args.temperature is not None else float(proto["decoding"]["temperature"])
    precision_used = str(hw.get("precision", args.precision or "nf4"))

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    if args.rcd_v2_enable:
        if args.split not in ("pilot", "short_suite", "smoke10"):
            raise PermissionError(
                f"RCD v2 DEV 0.1 strictly forbids split={args.split!r}; only pilot/short_suite/smoke10 are allowed."
            )
        bad_ds = [d for d in datasets if d not in ("coverageqa", "infinity_chat100", "short_suite")]
        if bad_ds:
            raise PermissionError(
                f"RCD v2 DEV 0.1 forbids datasets={bad_ds}; only coverageqa/infinity_chat100/short_suite are allowed."
            )
    if args.pcd_enable:
        if args.split not in ("pilot", "short_suite", "smoke10"):
            raise PermissionError(
                f"PCD DEV strictly forbids split={args.split!r}; only pilot/short_suite/smoke10 are allowed."
            )
        bad_ds = [d for d in datasets if d not in ("coverageqa", "infinity_chat100", "short_suite")]
        if bad_ds:
            raise PermissionError(
                f"PCD DEV forbids datasets={bad_ds}; only coverageqa/infinity_chat100/short_suite are allowed."
            )
    all_items = select_items(datasets, args.split)
    target_items = all_items[: int(args.max_items)] if args.max_items is not None else all_items

    out_dir = Path(args.out_dir)
    traj_dir = out_dir / "trajectories"
    item_metrics_dir = out_dir / "item_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_dir.mkdir(parents=True, exist_ok=True)
    item_metrics_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    meta_path = out_dir / "run_meta.json"

    is_diff = args.arch != "ar"
    top_p = float(args.top_p) if args.top_p is not None else float(proto["decoding"]["top_p"])
    eps = float(proto["decoding"]["eps"])
    alg_temp = float(args.alg_temp) if args.alg_temp is not None else float(proto["decoding"]["alg_temp"])
    eos_suppress_frac = float(args.eos_suppress_frac)
    semi_ar_blk = args.block_length or int(proto["decoding"].get("semi_ar_block_length", 32))
    semi_ar_inner = str(proto["decoding"].get("semi_ar_inner_alg", "maskgit_plus"))
    bp_tokens = proto["metrics"]["eblr_boilerplate_tokens"]
    early_frac = float(proto["metrics"]["early_phase_frac"])
    base_seed = int(args.seed) if args.seed is not None else int(proto["seed"])
    stop_ids = tuple(int(x) for x in model_spec.get("stop_token_ids", (151643, 151645)))
    rank_apply_top_p = not bool(args.rank_pre_top_p)

    config_payload = {
        "model": args.model,
        "revision": args.revision,
        "arch": args.arch,
        "precision": precision_used,
        "datasets": datasets,
        "split": args.split,
        "k": int(args.k),
        "alg": args.alg if is_diff else "ar",
        "steps": int(args.steps) if is_diff else None,
        "steps_ratio": float(args.steps_ratio) if (is_diff and args.steps_ratio is not None) else None,
        "max_new_tokens": int(args.max_new_tokens) if args.max_new_tokens is not None else None,
        "temperature": temp,
        "rank_temperature": float(args.rank_temperature) if (is_diff and args.rank_temperature is not None) else None,
        "rank_apply_top_p": bool(rank_apply_top_p) if is_diff else None,
        "top_p": top_p,
        "alg_temp": alg_temp if is_diff else None,
        "alg_temp_schedule": args.alg_temp_schedule if is_diff else None,
        "preserve_stop_commitments": bool(args.preserve_stop_commitments) if is_diff else None,
        "sas_commit": bool(args.sas_commit) if is_diff else None,
        "sas_early_frac": float(args.sas_early_frac) if (is_diff and args.sas_commit) else None,
        "sas_min_content": int(args.sas_min_content) if (is_diff and args.sas_commit) else None,
        "sn_coe_mode": str(args.sn_coe_mode) if is_diff else None,
        "sn_coe_target_disp": float(args.sn_coe_target_disp) if (is_diff and args.sn_coe_mode == "target_disp") else None,
        "sn_coe_z_temp": float(args.sn_coe_z_temp) if (is_diff and args.sn_coe_mode == "zscore") else None,
        "eos_suppress_frac": eos_suppress_frac if is_diff else None,
        "eoser_min_gamma": float(args.eoser_min_gamma) if is_diff else None,
        "eoser_mode": args.eoser_mode if is_diff else None,
        "taps_sigma": float(args.taps_sigma) if is_diff else None,
        "use_ass_schedule": bool(args.use_ass_schedule) if is_diff else None,
        "forbid_stop_at_pos0": bool(args.forbid_stop_at_pos0) if is_diff else None,
        "block_length": semi_ar_blk if args.alg == "semi_ar_b32" else args.block_length,
        "prompt_mode": args.prompt_mode,
        "open_prompt_mode": args.open_prompt_mode or args.prompt_mode,
        "seed": base_seed,
    }
    if is_diff and args.alg == "tlc":
        config_payload["tlc_tpos"] = float(args.tlc_tpos)
    if is_diff and args.rac_enable:
        config_payload.update({
            "rac_enable": True,
            "rac_prior": str(args.rac_prior),
            "rac_alpha": float(args.rac_alpha),
            "rac_gamma": float(args.rac_gamma),
            "rac_eta_h": float(args.rac_eta_h),
            "rac_risk_mode": str(args.rac_risk_mode),
            "rac_u_mode": str(args.rac_u_mode),
            "rac_interaction_mode": args.rac_interaction_mode,
            "rac_kl_cap": float(args.rac_kl_cap),
            "rac_early_window_frac": float(args.rac_early_window_frac) if args.rac_early_window_frac is not None else None,
        })
    if is_diff and float(args.hazard_eta_max) > 0.0:
        config_payload.update({
            "hazard_eta_max": float(args.hazard_eta_max),
            "hazard_kl_budget": float(args.hazard_kl_budget),
        })
    if is_diff and args.rcd_enable:
        config_payload.update({
            "rcd_enable": True,
            "rcd_tau": float(args.rcd_tau),
            "rcd_lam": float(args.rcd_lam),
            "rcd_eta": float(args.rcd_eta),
            "rcd_floor_mode": str(args.rcd_floor_mode),
            "rcd_neighbor_bit": bool(args.rcd_neighbor_bit),
        })
        if args.rcd_leftmost_only or int(args.rcd_floor_start_step) > 0:
            config_payload.update({
                "rcd_leftmost_only": bool(args.rcd_leftmost_only),
                "rcd_floor_start_step": int(args.rcd_floor_start_step),
            })
    if is_diff and args.hnr_enable:
        config_payload.update({
            "hnr_enable": True,
            "hnr_gamma": float(args.hnr_gamma),
            "hnr_temp": float(args.hnr_temp),
            "hnr_predict": bool(args.hnr_predict),
        })
    if is_diff and args.rcd_v2_enable and rcd_v2_cfg is not None:
        config_payload.update({
            "rcd_v2_enable": True,
            "rcd_v2_version": RCD_V2_VERSION,
            "rcd_v2_config_hash": rcd_v2_cfg.config_hash(),
            "rcd_v2_config": rcd_v2_cfg.to_dict(),
        })
    if is_diff and args.pcd_enable and pcd_cfg is not None:
        config_payload.update({
            "pcd_enable": True,
            "pcd_version": PCD_VERSION,
            "pcd_config_hash": pcd_cfg.config_hash(),
            "pcd_config": pcd_cfg.to_dict(),
        })
    if is_diff and args.exclude_mask_logit:
        config_payload["exclude_mask_logit"] = True
    if is_diff and args.alg in OFFICIAL_BASELINE_ALGS:
        config_payload.update({
            "official_baseline_alg": str(args.alg),
            "official_thres": float(args.official_thres),
            "egi_init_temp": float(args.egi_init_temp),
            "egi_entropy_temp": float(args.egi_entropy_temp),
            "taps_ban_special": bool(args.taps_ban_special),
            "tlc_tpos": float(args.tlc_tpos),
            "official_baseline_provenance": get_official_baseline_provenance(args.alg),
        })
        if args.alg == "official_taps":
            config_payload.update({
                "taps_psi": float(args.taps_psi),
                "taps_start": float(args.taps_start),
                "taps_until": float(args.taps_until),
                "taps_emb_scale_norm": True,
            })
    config_hash = compute_run_config_hash(config_payload)
    proto_path_obj = Path(args.protocol) if args.protocol else (ROOT / "configs" / "protocol_v3.json")
    execution_manifest: dict[str, Any] = {
        "batch_size_qa": int(batch_size_qa),
        "batch_size_open": int(batch_size_open),
        "rng_scheme": "chunk_item_seed_v1",
        "stop_token_ids": list(stop_ids),
        "protocol_sha256": compute_file_sha256(proto_path_obj),
        "checkpoint_fingerprint": compute_checkpoint_fingerprint(args.model, args.revision),
    }
    execution_manifest["execution_hash"] = compute_run_config_hash(execution_manifest)

    existing_meta: dict[str, Any] = {}
    config_manifest_path = out_dir / "config_manifest.json"
    expected_ids_cur = [str(it["id"]) for it in target_items]
    if config_manifest_path.exists():
        cman = json.loads(config_manifest_path.read_text(encoding="utf-8"))
        existing_meta_chk = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        ok_man, reason_man = verify_manifest_integrity(
            cman,
            existing_meta_chk,
            expected_config_hash=config_hash,
            expected_config_payload=config_payload,
            expected_execution_manifest=execution_manifest,
            expected_ids=expected_ids_cur,
            strict_exact_ids=bool(args.pcd_enable),
        )
        if not ok_man:
            raise ValueError(
                f"Resume config_manifest/execution_manifest mismatch or empty manifest in {out_dir} ({reason_man}). "
                "Use a clean --out-dir instead of mixing configurations."
            )
    if meta_path.exists():
        existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        prev_hash = existing_meta.get("config_hash")
        if not prev_hash or prev_hash != config_hash:
            raise ValueError(
                f"Resume config mismatch in {out_dir}: existing config_hash={prev_hash} != current {config_hash}. "
                "Use a clean --out-dir instead of mixing configurations."
            )
        meta_exec = existing_meta.get("execution_manifest")
        if meta_exec != execution_manifest:
            raise ValueError(
                f"Resume execution mismatch in {out_dir}: run_meta execution_manifest != current."
            )

    if pred_path.exists() and load_completed_ids(pred_path) and not (config_manifest_path.exists() if args.pcd_enable else (config_manifest_path.exists() or meta_path.exists())):
        raise ValueError(
            f"Refusing to attach config_manifest.json / run_meta.json to orphan or unverified predictions.jsonl in {out_dir}."
        )

    manifest_tmp = config_manifest_path.with_suffix(".json.tmp")
    manifest_tmp.write_text(
        json.dumps(
            {
                "config_hash": config_hash,
                "config_payload": config_payload,
                "execution_manifest": execution_manifest,
                "expected_ids": [str(it["id"]) for it in target_items],
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    manifest_tmp.replace(config_manifest_path)

    completed_ids = load_completed_ids(pred_path)
    pending = [it for it in target_items if it["id"] not in completed_ids]

    print(
        f"[run_benchmark] model={args.model} arch={args.arch} prec={precision_used} alg={args.alg} "
        f"steps={args.steps} temp={temp} K={args.k} total={len(target_items)} "
        f"already_done={len(completed_ids)} pending={len(pending)}"
    )

    def _finalize_summaries(
        *,
        load_sec_val: float,
        total_wall_val: float,
        peak_vram_val: float,
        processed_count: int,
        role_audit_meta: dict[str, Any] | None,
    ) -> None:
        all_nfe_records, per_dataset_summary = _aggregate_per_dataset_telemetry(pred_path)
        all_item_acc: list[dict[str, Any]] = []
        all_item_s2: list[dict[str, Any]] = []
        sas_fb_steps = 0
        sas_tot_steps = 0
        sas_fb_slots = 0
        sas_tot_slots = 0
        for mp in sorted(item_metrics_dir.glob("*.json")):
            m_obj = json.loads(mp.read_text(encoding="utf-8"))
            sas_fb_steps += int(m_obj.get("sas_fallback_steps", 0))
            sas_tot_steps += int(m_obj.get("sas_total_steps", 0))
            sas_fb_slots += int(m_obj.get("sas_fallback_slots", 0))
            sas_tot_slots += int(m_obj.get("sas_total_slots", 0))
            if "acceptance" in m_obj:
                all_item_acc.append(m_obj["acceptance"])
            if "stage2_telemetry" in m_obj:
                all_item_s2.append(m_obj["stage2_telemetry"])

        merged_acc: dict[str, Any] | None = None
        if args.log_candidate_acceptance and is_diff and all_item_acc:
            merged_acc = _merge_acceptance_summaries(all_item_acc)
            acc_tmp = (out_dir / "acceptance_summary.json").with_suffix(".json.tmp")
            acc_tmp.write_text(json.dumps(merged_acc, indent=2) + "\n", encoding="utf-8")
            acc_tmp.replace(out_dir / "acceptance_summary.json")

        merged_s2: dict[str, Any] | None = None
        if is_diff and args.pcd_enable:
            exp_pcd_hash = pcd_cfg.config_hash() if pcd_cfg is not None else None
            done_ids_set = load_completed_ids(pred_path)
            if len(all_item_s2) != len(done_ids_set):
                raise ValueError(
                    f"PCD stage2 telemetry item count mismatch in {out_dir}: {len(all_item_s2)} != {len(done_ids_set)}"
                )
            for idx_s2, s2_ent in enumerate(all_item_s2):
                if (
                    s2_ent.get("telemetry_type") != "pcd"
                    or s2_ent.get("pcd_version") != PCD_VERSION
                    or s2_ent.get("pcd_config_hash") != exp_pcd_hash
                    or int(s2_ent.get("n_trajectories", 0)) != int(args.k)
                    or int(s2_ent.get("row_step_count", 0)) <= 0
                ):
                    raise ValueError(f"Invalid or stale PCD item stage2_telemetry at idx={idx_s2} in {out_dir}: {s2_ent}")
            for did in sorted(done_ids_set):
                tr_p = item_metrics_dir / f"{did}_pcd_trace.npz"
                tr_ok, tr_reason = verify_pcd_trace_npz(
                    tr_p,
                    expected_draws=int(args.k),
                    expected_steps=(int(args.steps) if int(args.steps) > 0 else 1),
                    require_full_steps=(int(args.steps) > 0),
                )
                if not tr_ok:
                    raise ValueError(f"Invalid or missing PCD per-item step trace {tr_p}: {tr_reason}")
        if is_diff and all_item_s2:
            merged_s2 = _merge_stage2_telemetry(all_item_s2)
            s2_tmp = (out_dir / "stage2_telemetry.json").with_suffix(".json.tmp")
            s2_tmp.write_text(json.dumps(merged_s2, indent=2) + "\n", encoding="utf-8")
            s2_tmp.replace(out_dir / "stage2_telemetry.json")

        shift_flag = bool(model_spec.get("shift_logits", args.arch == "dream"))
        meta_obj = {
            "config_hash": config_hash,
            "execution_manifest": execution_manifest,
            "total_items": len(load_completed_ids(pred_path)),
            "model": args.model,
            "revision": args.revision,
            "arch": args.arch,
            "precision": precision_used,
            "datasets": datasets,
            "alg": args.alg if is_diff else "ar",
            "steps": args.steps if is_diff else None,
            "steps_ratio": args.steps_ratio if is_diff else None,
            "max_new_tokens": args.max_new_tokens,
            "temperature": temp,
            "rank_temperature": float(args.rank_temperature) if (is_diff and args.rank_temperature is not None) else None,
            "rank_apply_top_p": bool(rank_apply_top_p) if is_diff else None,
            "top_p": top_p,
            "alg_temp": alg_temp if is_diff else None,
            "preserve_stop_commitments": bool(args.preserve_stop_commitments) if is_diff else None,
            "local_displacement_dt": merged_acc["local_displacement_dt"] if merged_acc else None,
            "local_displacement_dt_content": merged_acc["local_displacement_dt_content"] if merged_acc else None,
            "local_displacement_dt_stop": merged_acc["local_displacement_dt_stop"] if merged_acc else None,
            "sas_commit": bool(args.sas_commit) if is_diff else None,
            "sas_early_frac": float(args.sas_early_frac) if (is_diff and args.sas_commit) else None,
            "sas_min_content": int(args.sas_min_content) if (is_diff and args.sas_commit) else None,
            "sas_fallback_activation_rate": (float(sas_fb_steps / sas_tot_steps) if sas_tot_steps > 0 else 0.0) if (is_diff and args.sas_commit) else None,
            "sas_fallback_slot_rate": (float(sas_fb_slots / sas_tot_slots) if sas_tot_slots > 0 else 0.0) if (is_diff and args.sas_commit) else None,
            "sn_coe_mode": str(args.sn_coe_mode) if is_diff else None,
            "sn_coe_target_disp": float(args.sn_coe_target_disp) if (is_diff and args.sn_coe_mode == "target_disp") else None,
            "sn_coe_z_temp": float(args.sn_coe_z_temp) if (is_diff and args.sn_coe_mode == "zscore") else None,
            "tlc_tpos": float(args.tlc_tpos) if (is_diff and args.alg == "tlc") else None,
            "rac_enable": bool(args.rac_enable) if is_diff else None,
            "rcd_enable": bool(args.rcd_enable) if is_diff else None,
            "rcd_v2_enable": bool(args.rcd_v2_enable) if is_diff else None,
            "rcd_v2_config": rcd_v2_cfg.to_dict() if (is_diff and args.rcd_v2_enable and rcd_v2_cfg is not None) else None,
            "pcd_enable": bool(args.pcd_enable) if is_diff else None,
            "pcd_config": pcd_cfg.to_dict() if (is_diff and args.pcd_enable and pcd_cfg is not None) else None,
            "rcd_config": (
                {
                    "tau": float(args.rcd_tau),
                    "lam": float(args.rcd_lam),
                    "eta": float(args.rcd_eta),
                    "floor_mode": str(args.rcd_floor_mode),
                    "neighbor_bit": bool(args.rcd_neighbor_bit),
                    "exclude_mask_logit": bool(args.rcd_enable or args.exclude_mask_logit),
                }
                if (is_diff and args.rcd_enable)
                else None
            ),
            "rcd_role_audit": role_audit_meta,
            "role_table_hash": (role_audit_meta or {}).get("role_table_hash"),
            "rac_config": (
                {
                    "prior": args.rac_prior,
                    "alpha": float(args.rac_alpha),
                    "gamma": float(args.rac_gamma),
                    "eta_h": float(args.rac_eta_h),
                    "risk_mode": args.rac_risk_mode,
                    "u_mode": args.rac_u_mode,
                    "interaction_mode": args.rac_interaction_mode,
                    "kl_cap": float(args.rac_kl_cap),
                    "early_window_frac": float(args.rac_early_window_frac) if args.rac_early_window_frac is not None else None,
                    "hazard_eta_max": float(args.hazard_eta_max),
                    "hazard_kl_budget": float(args.hazard_kl_budget),
                }
                if (is_diff and (args.rac_enable or float(args.hazard_eta_max) > 0.0))
                else None
            ),
            "stage2_telemetry_summary": merged_s2,
            "alg_temp_schedule": args.alg_temp_schedule if is_diff else None,
            "eos_suppress_frac": eos_suppress_frac if is_diff else None,
            "eoser_min_gamma": float(args.eoser_min_gamma) if is_diff else None,
            "eoser_mode": args.eoser_mode if is_diff else None,
            "taps_sigma": float(args.taps_sigma) if is_diff else None,
            "taps_psi": float(args.taps_psi) if is_diff else None,
            "taps_window": [float(args.taps_start), float(args.taps_until)] if is_diff else None,
            "use_ass_schedule": bool(args.use_ass_schedule) if is_diff else None,
            "forbid_stop_at_pos0": bool(args.forbid_stop_at_pos0) if is_diff else None,
            "seed": base_seed,
            "start_chunk": int(args.start_chunk),
            "merge_prefix_dir": args.merge_prefix_dir,
            "mean_nfe": round(float(np.mean(all_nfe_records)), 2) if all_nfe_records else None,
            "per_dataset": per_dataset_summary,
            "block_length": semi_ar_blk if args.alg == "semi_ar_b32" else args.block_length,
            "prompt_mode": args.prompt_mode,
            "batch_size_qa": batch_size_qa,
            "open_prompt_mode": args.open_prompt_mode or args.prompt_mode,
            "stop_token_ids": list(stop_ids),
            "shift_logits": shift_flag if is_diff else False,
            "split": args.split,
            "k": args.k,
            "runtime": {
                "torch": str(torch.__version__),
                "transformers": version("transformers"),
                "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            },
            "processed_in_last_invocation": processed_count,
            "load_sec": round(load_sec_val, 2),
            "run_sec": round(total_wall_val + float(existing_meta.get("run_sec", 0.0)), 2),
            "peak_vram_gb": round(max(peak_vram_val, float(existing_meta.get("peak_vram_gb", 0.0))), 3),
        }
        if is_diff and args.alg in OFFICIAL_BASELINE_ALGS:
            meta_obj["official_baseline_provenance"] = get_official_baseline_provenance(args.alg)
        meta_tmp = meta_path.with_suffix(".json.tmp")
        meta_tmp.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")
        meta_tmp.replace(meta_path)

    if not pending:
        need_acc = bool(args.log_candidate_acceptance and is_diff and not (out_dir / "acceptance_summary.json").exists())
        need_s2 = bool(is_diff and (args.rcd_enable or args.rcd_v2_enable or args.pcd_enable or args.rac_enable or args.alg == "tlc") and not (out_dir / "stage2_telemetry.json").exists())
        if not meta_path.exists() or need_acc or need_s2:
            _finalize_summaries(
                load_sec_val=0.0,
                total_wall_val=0.0,
                peak_vram_val=0.0,
                processed_count=0,
                role_audit_meta=existing_meta.get("rcd_role_audit"),
            )
            print(f"Reconstructed missing summary metadata for {out_dir} without reloading model.")
        else:
            print("Nothing pending — already complete.")
        return

    prefix_preds_map: dict[str, dict[str, Any]] = {}
    prefix_dir = Path(args.merge_prefix_dir) if args.merge_prefix_dir else None
    if args.start_chunk > 0:
        if prefix_dir is None or not (prefix_dir / "predictions.jsonl").exists():
            raise FileNotFoundError(
                f"--start-chunk={args.start_chunk} requires valid --merge-prefix-dir with predictions.jsonl"
            )
        pref_man_path = prefix_dir / "config_manifest.json"
        if not pref_man_path.exists():
            raise FileNotFoundError(f"--merge-prefix-dir {prefix_dir} lacks config_manifest.json for provenance verification.")
        pref_man = json.loads(pref_man_path.read_text(encoding="utf-8"))
        pref_meta_path = prefix_dir / "run_meta.json"
        pref_meta = json.loads(pref_meta_path.read_text(encoding="utf-8")) if pref_meta_path.exists() else None
        pref_payload = dict(pref_man.get("config_payload") or {})
        cur_payload_nok = {k: v for k, v in config_payload.items() if k != "k"}
        pref_payload_nok = {k: v for k, v in pref_payload.items() if k != "k"}
        if pref_payload_nok != cur_payload_nok:
            raise ValueError(
                f"Prefix config_payload mismatch between {prefix_dir} and {out_dir}; refusing cross-arm merge."
            )
        exp_pref_payload = dict(config_payload, k=int(pref_payload.get("k", 0)))
        exp_pref_hash = compute_run_config_hash(exp_pref_payload)
        ok_pref, reason_pref = verify_manifest_integrity(
            pref_man,
            pref_meta,
            expected_config_hash=exp_pref_hash,
            expected_config_payload=exp_pref_payload,
            expected_execution_manifest=execution_manifest,
            expected_ids=expected_ids_cur,
            strict_exact_ids=bool(args.pcd_enable),
        )
        if not ok_pref:
            raise ValueError(f"Prefix manifest integrity check failed in {prefix_dir} ({reason_pref}).")
        with open(prefix_dir / "predictions.jsonl", "r", encoding="utf-8") as pf:
            for line in pf:
                line = line.strip()
                if not line:
                    continue
                rec_p = json.loads(line)
                prefix_preds_map[rec_p["id"]] = rec_p
    shift_logits = bool(model_spec.get("shift_logits", args.arch == "dream"))
    lem_attn = str(model_spec.get("lem_attention_mask", "full" if args.arch == "dream" else "none"))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    model, tok = load_model_and_tokenizer(
        args.model, proto, is_diffusion=is_diff, precision=args.precision, revision=args.revision,
        block_diffusion=is_block,
    )
    load_sec = time.perf_counter() - t_load0

    mask_tok_id = int(
        getattr(model.config, "mask_token_id", None)
        or model_spec.get("mask_token_id")
        or 126336
    )
    rcd_role_table: RoleLookupTable | None = None
    if is_diff and (args.rcd_enable or args.rcd_v2_enable or args.pcd_enable):
        vocab_n = int(getattr(getattr(model, "config", None), "vocab_size", 0) or len(tok))
        rcd_role_table = build_role_lookup_table(
            tok,
            vocab_n,
            stop_ids,
            mask_token_id=mask_tok_id,
            device=model.device,
        )

    t_run0 = time.perf_counter()
    processed_now = 0

    with open(pred_path, "a", encoding="utf-8") as fout:
        for idx, item in enumerate(pending):
            t_item0 = time.perf_counter()
            ds_name = item["dataset"]
            default_max_new = int(proto["datasets"].get(ds_name, {}).get("max_new_tokens", 128))
            max_new = int(args.max_new_tokens) if args.max_new_tokens is not None else default_max_new
            if args.steps > 0:
                cur_steps = args.steps
            elif args.steps_ratio is not None:
                cur_steps = max(1, int(round(max_new * float(args.steps_ratio))))
            else:
                cur_steps = max_new
            if pcd_cfg is not None and pcd_cfg.solver_mode in FOUR_MODES and max_new != 2 * cur_steps:
                parser.error(f"four_group requires two writes per step, got {max_new} tokens / {cur_steps} steps")
            bsz = batch_size_open if ds_name in ("infinity_chat100", "short_suite", "short_test") else batch_size_qa
            pmode = (args.open_prompt_mode or args.prompt_mode) if ds_name in ("infinity_chat100", "short_suite", "short_test") else args.prompt_mode
            prompt = format_prompt(item, proto, mode=pmode, tokenizer=tok)

            raw_texts: list[str] = []
            clean_texts: list[str] = []
            gen_ids_chunks: list[np.ndarray] = []
            ustep_chunks: list[np.ndarray] = []
            uprob_chunks: list[np.ndarray] = []
            ent_chunks: list[np.ndarray] = []
            sel_ent_chunks: list[np.ndarray] = []
            lem_records: list[dict[str, Any]] = []
            item_nfe_chunks: list[int] = []
            item_d1_chunks: list[int] = []
            item_d2_chunks: list[int] = []
            item_final_lens: list[int] = []
            item_official_metas: list[dict[str, Any]] = []
            item_acc_summaries: list[dict[str, Any]] = []
            item_s2_summaries: list[dict[str, Any]] = []
            item_v2_traces: list[dict[str, np.ndarray]] = []
            item_pcd_traces: list[dict[str, np.ndarray]] = []
            item_sas_fb_steps = 0
            item_sas_tot_steps = 0
            item_sas_fb_slots = 0
            item_sas_tot_slots = 0

            chunk_idx = int(args.start_chunk)
            if chunk_idx > 0:
                if item["id"] not in prefix_preds_map:
                    raise KeyError(f"Item {item['id']} missing from --merge-prefix-dir {prefix_dir}")
                p_rec = prefix_preds_map[item["id"]]
                expected_pref = chunk_idx * bsz
                pref_preds = list(p_rec["predictions"])
                if len(pref_preds) != expected_pref:
                    raise ValueError(
                        f"Prefix predictions for {item['id']} have len={len(pref_preds)}, expected {expected_pref} "
                        f"(start_chunk={chunk_idx}, bsz={bsz})"
                    )
                clean_texts.extend(pref_preds)
                raw_texts.extend(pref_preds)
                lem_records.extend(list(p_rec.get("lem_records", [])))
                item_nfe_chunks.extend(int(v) for v in (p_rec.get("nfe_chunks") or []))
                if is_diff and prefix_dir is not None:
                    p_metric_p = prefix_dir / "item_metrics" / f"{item['id']}.json"
                    if args.pcd_enable:
                        if not p_metric_p.exists():
                            raise FileNotFoundError(f"Missing PCD prefix item_metrics for {item['id']} in {prefix_dir}")
                        pm = json.loads(p_metric_p.read_text(encoding="utf-8"))
                        ps2 = pm.get("stage2_telemetry") or {}
                        exp_ph = pcd_cfg.config_hash() if pcd_cfg is not None else None
                        if ps2.get("telemetry_type") != "pcd" or ps2.get("pcd_config_hash") != exp_ph:
                            raise ValueError(f"Prefix item {item['id']} telemetry mismatch in {prefix_dir}: {ps2}")
                        item_s2_summaries.append(ps2)
                        if "acceptance" in pm:
                            item_acc_summaries.append(pm["acceptance"])
                        p_pcd_tr = prefix_dir / "item_metrics" / f"{item['id']}_pcd_trace.npz"
                        tr_ok, tr_reason = verify_pcd_trace_npz(
                            p_pcd_tr,
                            expected_draws=len(pref_preds),
                            expected_steps=int(cur_steps),
                            require_full_steps=True,
                        )
                        if not tr_ok:
                            raise ValueError(f"Missing or corrupt PCD prefix trace {p_pcd_tr}: {tr_reason}")
                        with np.load(p_pcd_tr) as p_tr:
                            item_pcd_traces.append({k_tr: p_tr[k_tr] for k_tr in p_tr.files})
                    elif p_metric_p.exists():
                        pm = json.loads(p_metric_p.read_text(encoding="utf-8"))
                        if "stage2_telemetry" in pm:
                            item_s2_summaries.append(pm["stage2_telemetry"])
                        if "acceptance" in pm:
                            item_acc_summaries.append(pm["acceptance"])
                    p_npz_path = prefix_dir / "trajectories" / f"{item['id']}.npz"
                    if p_npz_path.exists():
                        with np.load(p_npz_path) as p_npz:
                            gen_ids_chunks.append(p_npz["gen_ids"].astype(np.int64))
                            ustep_chunks.append(p_npz["unmask_steps"].astype(np.int32))
                            uprob_chunks.append(p_npz["unmask_probs"].astype(np.float32))
                            ent_chunks.append(p_npz["step_mask_entropy"].astype(np.float32))
                            if "step_sel_entropy" in p_npz:
                                sel_ent_chunks.append(p_npz["step_sel_entropy"].astype(np.float32))
            rem = args.k - len(clean_texts)
            if rem < 0:
                raise ValueError(f"Prefix already has {len(clean_texts)} draws > k={args.k}")
            while rem > 0:
                cur_n = min(bsz, rem)
                seed = compute_item_seed(base_seed, item["id"], chunk_idx)
                prompts_batch = [prompt] * cur_n
                if is_block:
                    out = generate_block_order_batch(
                        model, tok, prompts_batch, arch=args.arch, max_new_tokens=max_new, steps=cur_steps,
                        block_length=args.block_length, temperature=temp, top_p=top_p, alg_temp=alg_temp,
                        seed=seed, mask_token_id=mask_tok_id, stop_token_ids=stop_ids,
                        alg=args.alg,
                        rank_temperature=args.rank_temperature,
                        rank_apply_top_p=rank_apply_top_p,
                        preserve_stop_commitments=args.preserve_stop_commitments,
                        log_candidate_acceptance=args.log_candidate_acceptance,
                        sas_commit=args.sas_commit,
                        sas_early_frac=args.sas_early_frac,
                        sas_min_content_tokens=args.sas_min_content,
                        sn_coe_mode=args.sn_coe_mode,
                        sn_coe_target_disp=args.sn_coe_target_disp,
                        sn_coe_z_temp=args.sn_coe_z_temp,
                        tlc_tpos=args.tlc_tpos,
                        rac_enable=args.rac_enable,
                        rac_prior=args.rac_prior,
                        rac_alpha=args.rac_alpha,
                        rac_gamma=args.rac_gamma,
                        rac_eta_h=args.rac_eta_h,
                        rac_risk_mode=args.rac_risk_mode,
                        rac_u_mode=args.rac_u_mode,
                        rac_interaction_mode=args.rac_interaction_mode,
                        rac_kl_cap=args.rac_kl_cap,
                        rac_early_window_frac=args.rac_early_window_frac,
                        hazard_eta_max=args.hazard_eta_max,
                        hazard_kl_budget=args.hazard_kl_budget,
                        rcd_enable=args.rcd_enable,
                        rcd_tau=args.rcd_tau,
                        rcd_lam=args.rcd_lam,
                        rcd_eta=args.rcd_eta,
                        rcd_floor_mode=args.rcd_floor_mode,
                        rcd_neighbor_bit=args.rcd_neighbor_bit,
                        rcd_role_table=rcd_role_table,
                        rcd_v2_enable=args.rcd_v2_enable,
                        rcd_v2_config=rcd_v2_cfg,
                        pcd_enable=args.pcd_enable,
                        pcd_config=pcd_cfg,
                    )
                elif is_diff and args.alg in OFFICIAL_BASELINE_ALGS:
                    out = generate_official_baseline_batch(
                        model=model,
                        tokenizer=tok,
                        prompts=prompts_batch,
                        alg=args.alg,
                        arch=args.arch,
                        max_new_tokens=max_new,
                        steps=cur_steps,
                        temperature=temp,
                        top_p=top_p,
                        rank_temperature=args.rank_temperature,
                        block_length=args.block_length,
                        tlc_tpos=args.tlc_tpos,
                        official_thres=args.official_thres,
                        taps_sigma=args.taps_sigma,
                        taps_psi=args.taps_psi,
                        taps_start=args.taps_start,
                        taps_until=args.taps_until,
                        taps_ban_special=args.taps_ban_special,
                        eoser_min_gamma=args.eoser_min_gamma,
                        egi_init_temp=args.egi_init_temp,
                        egi_entropy_temp=args.egi_entropy_temp,
                        exclude_mask_logit=args.exclude_mask_logit,
                        mask_token_id=mask_tok_id,
                        stop_token_ids=stop_ids,
                        seed=seed,
                    )
                    if "official_baseline_meta" in out:
                        item_official_metas.append(dict(out["official_baseline_meta"]))
                elif is_diff and args.alg == "daedal":
                    out = generate_daedal_batch(
                        model=model,
                        tokenizer=tok,
                        prompts=prompts_batch,
                        arch=args.arch,
                        max_new_tokens=max_new,
                        temperature=temp,
                        block_length=args.block_length or 32,
                        mask_token_id=mask_tok_id,
                        stop_token_ids=stop_ids,
                        seed=seed,
                    )
                elif args.arch == "dream":
                    if args.alg == "semi_ar_b32":
                        out = generate_dream_semi_ar_batch(
                            model,
                            tok,
                            prompts_batch,
                            max_new_tokens=max_new,
                            steps=cur_steps,
                            block_length=semi_ar_blk,
                            inner_alg=semi_ar_inner,
                            temperature=temp,
                            top_p=top_p,
                            alg_temp=alg_temp,
                            eps=eps,
                            seed=seed,
                            stop_token_ids=stop_ids,
                            eos_suppress_frac=eos_suppress_frac,
                        )
                    else:
                        out = generate_dream_batch(
                            model,
                            tok,
                            prompts_batch,
                            max_new_tokens=max_new,
                            steps=cur_steps,
                            alg=args.alg,
                            temperature=temp,
                            top_p=top_p,
                            alg_temp=alg_temp,
                            alg_temp_schedule=args.alg_temp_schedule,
                            eps=eps,
                            seed=seed,
                            stop_token_ids=stop_ids,
                            eos_suppress_frac=eos_suppress_frac,
                            log_sel_entropy=args.log_sel_entropy,
                            eoser_min_gamma=args.eoser_min_gamma,
                            eoser_mode=args.eoser_mode,
                            taps_sigma=args.taps_sigma,
                            taps_psi=args.taps_psi,
                            taps_start=args.taps_start,
                            taps_until=args.taps_until,
                            use_ass_schedule=args.use_ass_schedule,
                            forbid_stop_at_pos0=args.forbid_stop_at_pos0,
                            preserve_stop_commitments=args.preserve_stop_commitments,
                            rank_temperature=args.rank_temperature,
                            rank_apply_top_p=rank_apply_top_p,
                            log_candidate_acceptance=args.log_candidate_acceptance,
                            sas_commit=args.sas_commit,
                            sas_early_frac=args.sas_early_frac,
                            sas_min_content_tokens=args.sas_min_content,
                            sn_coe_mode=args.sn_coe_mode,
                            sn_coe_target_disp=args.sn_coe_target_disp,
                            sn_coe_z_temp=args.sn_coe_z_temp,
                            tlc_tpos=args.tlc_tpos,
                            rac_enable=args.rac_enable,
                            rac_prior=args.rac_prior,
                            rac_alpha=args.rac_alpha,
                            rac_gamma=args.rac_gamma,
                            rac_eta_h=args.rac_eta_h,
                            rac_risk_mode=args.rac_risk_mode,
                            rac_u_mode=args.rac_u_mode,
                            rac_interaction_mode=args.rac_interaction_mode,
                            rac_kl_cap=args.rac_kl_cap,
                            rac_early_window_frac=args.rac_early_window_frac,
                            hazard_eta_max=args.hazard_eta_max,
                            hazard_kl_budget=args.hazard_kl_budget,
                            rcd_enable=args.rcd_enable,
                            rcd_tau=args.rcd_tau,
                            rcd_lam=args.rcd_lam,
                            rcd_eta=args.rcd_eta,
                            rcd_floor_mode=args.rcd_floor_mode,
                            rcd_neighbor_bit=args.rcd_neighbor_bit,
                            rcd_leftmost_only=args.rcd_leftmost_only,
                            rcd_floor_start_step=args.rcd_floor_start_step,
                            rcd_role_table=rcd_role_table,
                            hnr_enable=args.hnr_enable,
                            hnr_gamma=args.hnr_gamma,
                            hnr_temp=args.hnr_temp,
                            hnr_predict=args.hnr_predict,
                            rcd_v2_enable=args.rcd_v2_enable,
                            rcd_v2_config=rcd_v2_cfg,
                            pcd_enable=args.pcd_enable,
                            pcd_config=pcd_cfg,
                            exclude_mask_logit=args.exclude_mask_logit,
                        )
                elif args.arch == "llada":
                    out = generate_llada_batch(
                        model,
                        tok,
                        prompts_batch,
                        max_new_tokens=max_new,
                        steps=cur_steps,
                        alg=args.alg,
                        temperature=temp,
                        top_p=top_p,
                        block_length=args.block_length or (semi_ar_blk if args.alg == "semi_ar_b32" else None),
                        alg_temp=alg_temp,
                        alg_temp_schedule=args.alg_temp_schedule,
                        seed=seed,
                        mask_token_id=mask_tok_id,
                        stop_token_ids=stop_ids,
                        eos_suppress_frac=eos_suppress_frac,
                        eoser_min_gamma=args.eoser_min_gamma,
                        eoser_mode=args.eoser_mode,
                        taps_sigma=args.taps_sigma,
                        taps_psi=args.taps_psi,
                        taps_start=args.taps_start,
                        taps_until=args.taps_until,
                        use_ass_schedule=args.use_ass_schedule,
                        forbid_stop_at_pos0=args.forbid_stop_at_pos0,
                        preserve_stop_commitments=args.preserve_stop_commitments,
                        rank_temperature=args.rank_temperature,
                        rank_apply_top_p=rank_apply_top_p,
                        log_candidate_acceptance=args.log_candidate_acceptance,
                        sas_commit=args.sas_commit,
                        sas_early_frac=args.sas_early_frac,
                        sas_min_content_tokens=args.sas_min_content,
                        sn_coe_mode=args.sn_coe_mode,
                        sn_coe_target_disp=args.sn_coe_target_disp,
                        sn_coe_z_temp=args.sn_coe_z_temp,
                        tlc_tpos=args.tlc_tpos,
                        rac_enable=args.rac_enable,
                        rac_prior=args.rac_prior,
                        rac_alpha=args.rac_alpha,
                        rac_gamma=args.rac_gamma,
                        rac_eta_h=args.rac_eta_h,
                        rac_risk_mode=args.rac_risk_mode,
                        rac_u_mode=args.rac_u_mode,
                        rac_interaction_mode=args.rac_interaction_mode,
                        rac_kl_cap=args.rac_kl_cap,
                        rac_early_window_frac=args.rac_early_window_frac,
                        hazard_eta_max=args.hazard_eta_max,
                        hazard_kl_budget=args.hazard_kl_budget,
                        rcd_enable=args.rcd_enable,
                        rcd_tau=args.rcd_tau,
                        rcd_lam=args.rcd_lam,
                        rcd_eta=args.rcd_eta,
                        rcd_floor_mode=args.rcd_floor_mode,
                        rcd_neighbor_bit=args.rcd_neighbor_bit,
                        rcd_leftmost_only=args.rcd_leftmost_only,
                        rcd_floor_start_step=args.rcd_floor_start_step,
                        rcd_role_table=rcd_role_table,
                        hnr_enable=args.hnr_enable,
                        hnr_gamma=args.hnr_gamma,
                        hnr_temp=args.hnr_temp,
                        hnr_predict=args.hnr_predict,
                        rcd_v2_enable=args.rcd_v2_enable,
                        rcd_v2_config=rcd_v2_cfg,
                        pcd_enable=args.pcd_enable,
                        pcd_config=pcd_cfg,
                        exclude_mask_logit=args.exclude_mask_logit,
                    )
                else:
                    out = generate_ar_batch(
                        model,
                        tok,
                        prompts_batch,
                        max_new_tokens=max_new,
                        temperature=temp,
                        top_p=top_p,
                        seed=seed,
                    )

                if is_diff:
                    item_nfe_chunks.append(int(out.get("nfe", cur_steps)))
                    if "stage1_nfe" in out:
                        item_d1_chunks.append(int(out["stage1_nfe"]))
                        item_d2_chunks.append(int(out["stage2_nfe"]))
                    if "final_gen_lengths" in out:
                        item_final_lens.extend(int(v) for v in out["final_gen_lengths"])
                    gen_np = out["gen_ids"].numpy()
                    ustep_np = out["unmask_steps"].numpy()
                    uprob_np = out["unmask_probs"].numpy()
                    ent_np = out["step_mask_entropy"].numpy()
                    gen_ids_chunks.append(gen_np)
                    ustep_chunks.append(ustep_np)
                    uprob_chunks.append(uprob_np)
                    ent_chunks.append(ent_np)
                    if "step_sel_entropy" in out:
                        sel_ent_chunks.append(out["step_sel_entropy"].numpy())
                    if "candidate_acceptance_summary" in out:
                        item_acc_summaries.append(out["candidate_acceptance_summary"])
                    if "stage2_telemetry" in out:
                        s2_chunk = dict(out["stage2_telemetry"])
                        draw_offset = len(clean_texts)
                        if s2_chunk.get("telemetry_type") == "rcd_v2":
                            for rec_u in s2_chunk.get("rcd_v2_uncertified_records", []):
                                rec_u["prompt_id"] = str(item["id"])
                                rec_u["seed"] = int(seed)
                                rec_u["draw_idx"] = int(draw_offset + int(rec_u.get("row", 0)))
                        item_s2_summaries.append(s2_chunk)
                    if "rcd_v2_step_trace" in out:
                        tr_chunk = dict(out["rcd_v2_step_trace"])
                        if "draw_idx" in tr_chunk and tr_chunk["draw_idx"].size > 0:
                            tr_chunk["draw_idx"] = tr_chunk["draw_idx"] + np.int16(len(clean_texts))
                            item_v2_traces.append(tr_chunk)
                    if "pcd_step_trace" in out:
                        tr_chunk = dict(out["pcd_step_trace"])
                        if "draw_idx" in tr_chunk and tr_chunk["draw_idx"].size > 0:
                            tr_chunk["draw_idx"] = tr_chunk["draw_idx"] + np.int16(len(clean_texts))
                            item_pcd_traces.append(tr_chunk)
                    if "sas_stats" in out:
                        ss = out["sas_stats"]
                        item_sas_fb_steps += int(ss.get("sas_fallback_steps", 0))
                        item_sas_tot_steps += int(ss.get("sas_total_steps", 0))
                        item_sas_fb_slots += int(ss.get("sas_fallback_slots", 0))
                        item_sas_tot_slots += int(ss.get("sas_total_slots", 0))

                    if args.run_lem and ds_name == "popqa_stratified":
                        p_len = out["prompt_len"]
                        _, act_lens = mask_tau_active_pre_eos(gen_np, ustep_np, stop_token_ids=stop_ids)
                        for s_i in range(cur_n):
                            alen = int(act_lens[s_i])
                            c_txt = strip_generation_text(out["texts"][s_i], ds_name)
                            is_corr = match_popqa(c_txt, item["possible_answers"])
                            if alen > 0:
                                span_start, span_end = extract_entity_token_span(
                                    gen_np[s_i], alen, tok, dataset=ds_name
                                )
                                if span_end > span_start:
                                    p_unmask = float(uprob_np[s_i, span_start:span_end].mean())
                                    p_lem = compute_leave_entity_masked_prob(
                                        model,
                                        out["sequences"][s_i : s_i + 1].to(model.device),
                                        entity_span=(p_len + span_start, p_len + span_end),
                                        mask_token_id=mask_tok_id,
                                        shift_logits=shift_logits,
                                        attention_mask_mode=lem_attn,
                                    )
                                    min_tau = int(ustep_np[s_i, span_start:span_end].min())
                                    lem_records.append({
                                        "is_correct": is_corr,
                                        "early_unmask": min_tau <= max(1, int(0.25 * cur_steps)),
                                        "span_start": span_start,
                                        "span_end": span_end,
                                        "p_unmask": p_unmask,
                                        "p_lem_final": p_lem,
                                        "delta_c": p_lem - p_unmask,
                                    })

                for raw_t in out["texts"]:
                    raw_texts.append(raw_t)
                    clean_texts.append(strip_generation_text(raw_t, ds_name))

                rem -= cur_n
                chunk_idx += 1

            eblr_scores: list[float] = []
            if is_diff:
                gen_all = np.concatenate(gen_ids_chunks, axis=0)
                ustep_all = np.concatenate(ustep_chunks, axis=0)
                uprob_all = np.concatenate(uprob_chunks, axis=0)
                # Pad step_mask_entropy along step axis if chunks differ (e.g., DAEDAL dynamic NFE)
                max_t = max((c.shape[1] for c in ent_chunks), default=0)
                ent_padded = [
                    np.pad(c, ((0, 0), (0, max_t - c.shape[1])), mode="edge") if (c.shape[1] > 0 and c.shape[1] < max_t)
                    else (np.zeros((c.shape[0], max_t), dtype=c.dtype) if c.shape[1] < max_t else c)
                    for c in ent_chunks
                ]
                ent_all = np.concatenate(ent_padded, axis=0)
                eff_steps = int(ent_all.shape[1]) if ent_all.ndim == 2 and ent_all.shape[1] > 0 else cur_steps
                for r_i in range(args.k):
                    eblr_scores.append(
                        compute_eblr(
                            gen_all[r_i].tolist(),
                            ustep_all[r_i].tolist(),
                            tok,
                            bp_tokens,
                            total_steps=eff_steps,
                            early_frac=early_frac,
                            eos_ids=stop_ids,
                        )
                    )
                npz_kwargs: dict[str, Any] = {
                    "gen_ids": gen_all.astype(np.int32),
                    "unmask_steps": ustep_all.astype(np.int16),
                    "unmask_probs": uprob_all.astype(np.float16),
                    "step_mask_entropy": ent_all.astype(np.float16),
                }
                if sel_ent_chunks and all(c.shape[1] == sel_ent_chunks[0].shape[1] for c in sel_ent_chunks):
                    npz_kwargs["step_sel_entropy"] = np.concatenate(sel_ent_chunks, axis=0).astype(np.float16)
                np.savez_compressed(traj_dir / f"{item['id']}.npz", **npz_kwargs)

            item_wall = time.perf_counter() - t_item0
            if is_diff and (item_acc_summaries or item_s2_summaries or args.sas_commit):
                item_metric_payload: dict[str, Any] = {
                    "id": item["id"],
                    "dataset": ds_name,
                    "sas_fallback_steps": int(item_sas_fb_steps),
                    "sas_total_steps": int(item_sas_tot_steps),
                    "sas_fallback_slots": int(item_sas_fb_slots),
                    "sas_total_slots": int(item_sas_tot_slots),
                }
                if item_acc_summaries:
                    item_metric_payload["acceptance"] = _merge_acceptance_summaries(item_acc_summaries)
                if item_s2_summaries:
                    item_metric_payload["stage2_telemetry"] = _merge_stage2_telemetry(item_s2_summaries)
                (item_metrics_dir / f"{item['id']}.json").write_text(
                    json.dumps(item_metric_payload), encoding="utf-8"
                )
                if item_v2_traces:
                    merged_trace: dict[str, np.ndarray] = {}
                    array_keys = [k for k in item_v2_traces[0].keys() if k != "skip_reason_vocab"]
                    if "skip_reason_vocab" in item_v2_traces[0]:
                        merged_vocab = sorted({str(x) for tc in item_v2_traces for x in tc.get("skip_reason_vocab", [])})
                        vmap = {name: i for i, name in enumerate(merged_vocab)}
                        merged_trace["skip_reason_vocab"] = np.asarray(merged_vocab)
                        remapped = []
                        for tc in item_v2_traces:
                            lv = [str(x) for x in tc["skip_reason_vocab"]]
                            remapped.append(np.asarray([vmap[lv[int(idx_v)]] for idx_v in tc["skip_reason_id"]], dtype=np.int16))
                        merged_trace["skip_reason_id"] = np.concatenate(remapped, axis=0)
                    for ak in array_keys:
                        if ak == "skip_reason_id":
                            continue
                        merged_trace[ak] = np.concatenate([tc[ak] for tc in item_v2_traces], axis=0)
                    np.savez_compressed(item_metrics_dir / f"{item['id']}_v2_trace.npz", **merged_trace)
                if item_pcd_traces:
                    merged_trace = {}
                    array_keys = [k for k in item_pcd_traces[0].keys() if k != "skip_reason_vocab"]
                    if "skip_reason_vocab" in item_pcd_traces[0]:
                        merged_vocab = sorted({str(x) for tc in item_pcd_traces for x in tc.get("skip_reason_vocab", [])})
                        vmap = {name: i for i, name in enumerate(merged_vocab)}
                        merged_trace["skip_reason_vocab"] = np.asarray(merged_vocab)
                        remapped = []
                        for tc in item_pcd_traces:
                            lv = [str(x) for x in tc["skip_reason_vocab"]]
                            remapped.append(np.asarray([vmap[lv[int(idx_v)]] for idx_v in tc["skip_reason_id"]], dtype=np.int16))
                        merged_trace["skip_reason_id"] = np.concatenate(remapped, axis=0)
                    for ak in array_keys:
                        if ak == "skip_reason_id":
                            continue
                        merged_trace[ak] = np.concatenate([tc[ak] for tc in item_pcd_traces], axis=0)
                    np.savez_compressed(item_metrics_dir / f"{item['id']}_pcd_trace.npz", **merged_trace)

            rec_out: dict[str, Any] = {
                "id": item["id"],
                "dataset": ds_name,
                "predictions": clean_texts,
                "eblr_per_sample": eblr_scores,
                "lem_records": lem_records,
                "wall_sec_item": round(float(item_wall), 3),
            }
            if is_diff:
                rec_out["nfe_chunks"] = item_nfe_chunks
                rec_out["mean_nfe_item"] = round(float(np.mean(item_nfe_chunks)), 2) if item_nfe_chunks else None
                rec_out["total_forward_passes_item"] = int(sum(item_nfe_chunks))
                if item_d1_chunks:
                    rec_out["daedal_stage1_nfe_chunks"] = item_d1_chunks
                    rec_out["daedal_stage2_nfe_chunks"] = item_d2_chunks
                if item_final_lens:
                    rec_out["final_gen_lengths"] = item_final_lens
                if item_official_metas:
                    rec_out["official_baseline_meta"] = item_official_metas
            fout.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
            fout.flush()
            processed_now += 1
            if processed_now % 2 == 0 or processed_now == len(pending):
                elapsed = time.perf_counter() - t_run0
                print(f"  [{processed_now}/{len(pending)}] {item['id']} ({elapsed:.1f}s elapsed)")

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    total_wall = time.perf_counter() - t_run0
    unload_model(model)

    _finalize_summaries(
        load_sec_val=load_sec,
        total_wall_val=total_wall,
        peak_vram_val=peak_vram_gb,
        processed_count=processed_now,
        role_audit_meta=rcd_role_table.audit_meta if (rcd_role_table is not None) else None,
    )
    print(f"Finished {out_dir} | peak_vram={peak_vram_gb:.2f} GB | wall={total_wall:.1f}s")


if __name__ == "__main__":
    main()
