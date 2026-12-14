#!/usr/bin/env python3
"""0-CU mechanistic trajectory diagnostics for Stage 1 (Card 1 & Card 2).

Computes prompt-level mechanistic indicators directly from saved `.npz` trajectories:
  1. Early Order Lock-in: pairwise Jaccard overlap of earliest-committed positions across draws
     (both pre-EOS active tokens and full canvas), plus `h_order_bits` & `rho_ltr`.
  2. First-EOS Commit Timing: step and canvas position of the first committed stop token,
     plus pos-0 stop rate (detects whether order exploration indirectly shifts EOS timing).
  3. Answer-Group Branching Step: earliest denoising step at which pairs of valid CoverageQA
     draws hitting *different* vs *same* answer groups first diverge in revealed tokens.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_utils import load_frozen_dataset, load_protocol
from src.metrics.knowledge import compute_coverageqa_metrics, match_coverageqa_group
from src.metrics.stats import bootstrap_ci
from src.metrics.trajectory import compute_unmask_order_metrics, mask_tau_active_pre_eos


def _first_eos_positions(gen_ids: np.ndarray, stop_token_ids: Sequence[int]) -> np.ndarray:
    """Return index of first stop token per draw, or L (canvas length) if none present."""
    stop_arr = np.asarray(tuple(int(x) for x in stop_token_ids), dtype=gen_ids.dtype)
    is_stop = np.isin(gen_ids, stop_arr)
    has_stop = is_stop.any(axis=-1)
    return np.where(has_stop, is_stop.argmax(axis=-1), gen_ids.shape[-1])


def compute_order_lockin_jaccard(
    unmask_steps: np.ndarray,
    gen_ids: np.ndarray,
    stop_token_ids: Sequence[int],
    *,
    top_m: int = 4,
    active_only: bool = True,
) -> float:
    """Mean pairwise Jaccard overlap across K draws of the earliest `top_m` committed positions."""
    k_draws, canvas_len = unmask_steps.shape
    if k_draws < 2 or top_m <= 0:
        return float("nan")
    first_eos = _first_eos_positions(gen_ids, stop_token_ids)
    early_sets: list[set[int]] = []
    for d in range(k_draws):
        limit = int(first_eos[d]) if active_only else canvas_len
        if limit <= 0:
            continue
        steps_d = unmask_steps[d, :limit]
        valid_pos = [pos for pos in range(limit) if int(steps_d[pos]) > 0]
        if not valid_pos:
            continue
        valid_pos.sort(key=lambda p: (int(steps_d[p]), p))
        early_sets.append(set(valid_pos[:top_m]))
    if len(early_sets) < 2:
        return float("nan")
    overlaps = []
    for i in range(len(early_sets)):
        for j in range(i + 1, len(early_sets)):
            union = early_sets[i] | early_sets[j]
            if union:
                overlaps.append(len(early_sets[i] & early_sets[j]) / float(len(union)))
    return float(np.mean(overlaps)) if overlaps else float("nan")


def compute_eos_timing_metrics(
    unmask_steps: np.ndarray,
    gen_ids: np.ndarray,
    stop_token_ids: Sequence[int],
) -> dict[str, float]:
    """Separate earliest-in-time EOS commit from final-boundary EOS commit and per-draw precedence."""
    k_draws, canvas_len = unmask_steps.shape
    stop_arr = np.asarray(tuple(int(x) for x in stop_token_ids), dtype=gen_ids.dtype)
    is_stop = np.isin(gen_ids, stop_arr)
    first_eos_pos = _first_eos_positions(gen_ids, stop_token_ids)

    earliest_eos_steps: list[float] = []
    boundary_eos_steps: list[float] = []
    active_lens: list[float] = []
    pos0_cnt = 0
    before_pos0_cnt = 0
    boundary_before_pos0_cnt = 0
    before_content_cnt = 0

    for d in range(k_draws):
        b_pos = int(first_eos_pos[d])
        active_lens.append(float(b_pos))
        steps_d = unmask_steps[d]
        pos0_step = int(steps_d[0]) if canvas_len > 0 else 0

        if b_pos < canvas_len:
            b_step = int(steps_d[b_pos])
            if b_step > 0:
                boundary_eos_steps.append(float(b_step))
                if pos0_step > 0 and b_step < pos0_step:
                    boundary_before_pos0_cnt += 1
            if b_pos == 0:
                pos0_cnt += 1

        eos_mask_d = is_stop[d] & (steps_d > 0)
        if np.any(eos_mask_d):
            e_step = int(np.min(steps_d[eos_mask_d]))
            earliest_eos_steps.append(float(e_step))
            if pos0_step > 0 and e_step < pos0_step:
                before_pos0_cnt += 1
            content_mask_d = (~is_stop[d]) & (steps_d > 0)
            if np.any(content_mask_d):
                first_content_step = int(np.min(steps_d[content_mask_d]))
                if e_step < first_content_step:
                    before_content_cnt += 1
            else:
                before_content_cnt += 1

    denom = float(k_draws) if k_draws > 0 else 1.0
    return {
        "earliest_eos_commit_step": float(np.mean(earliest_eos_steps)) if earliest_eos_steps else float("nan"),
        "boundary_eos_commit_step": float(np.mean(boundary_eos_steps)) if boundary_eos_steps else float("nan"),
        "first_eos_step": float(np.mean(boundary_eos_steps)) if boundary_eos_steps else float("nan"),
        "active_len_tokens": float(np.mean(active_lens)) if active_lens else float("nan"),
        "pos0_eos_rate": float(pos0_cnt / denom) if k_draws else float("nan"),
        "eos_before_pos0_rate": float(before_pos0_cnt / denom) if k_draws else float("nan"),
        "boundary_eos_before_pos0_rate": float(boundary_before_pos0_cnt / denom) if k_draws else float("nan"),
        "eos_before_content_rate": float(before_content_cnt / denom) if k_draws else float("nan"),
        "eos_present_rate": float(len(boundary_eos_steps) / denom) if k_draws else float("nan"),
    }


def compute_first_eos_metrics(
    unmask_steps: np.ndarray,
    gen_ids: np.ndarray,
    stop_token_ids: Sequence[int],
) -> dict[str, float]:
    """Summarize commit step and position of the first stop token across K draws."""
    return compute_eos_timing_metrics(unmask_steps, gen_ids, stop_token_ids)


def compute_length_stratified_order_metrics(
    unmask_steps: np.ndarray,
    gen_ids: np.ndarray,
    stop_token_ids: Sequence[int],
    *,
    early_step_k: int = 4,
) -> dict[str, Any]:
    """Compute common-support size, length-stratified H_order, and early-window content diversity D_t."""
    k_draws, _ = unmask_steps.shape
    masked_tau, active_lens = mask_tau_active_pre_eos(gen_ids, unmask_steps, stop_token_ids=tuple(stop_token_ids))
    n_common_positions = int(np.sum(np.sum(masked_tau > 0, axis=0) >= 2))
    n_contributing_pairs = 0
    for i in range(k_draws):
        for j in range(i + 1, k_draws):
            if np.sum((masked_tau[i] > 0) & (masked_tau[j] > 0)) >= 2:
                n_contributing_pairs += 1

    strata_defs = {
        "short_2_7": (2, 7),
        "mid_8_23": (8, 23),
        "long_24_plus": (24, 10**9),
    }
    h_order_stratified: dict[str, dict[str, float | int]] = {}
    for name, (lo, hi) in strata_defs.items():
        idx = np.where((active_lens >= lo) & (active_lens <= hi))[0]
        if idx.size < 2:
            h_order_stratified[name] = {"n_draws": int(idx.size), "h_order_bits": float("nan"), "n_common_positions": 0}
        else:
            sub_tau = masked_tau[idx]
            sub_m = compute_unmask_order_metrics(sub_tau, min_active_tokens=min(3, lo))
            sub_common = int(np.sum(np.sum(sub_tau > 0, axis=0) >= 2))
            h_order_stratified[name] = {
                "n_draws": int(idx.size),
                "h_order_bits": float(sub_m["h_order_bits"]),
                "n_common_positions": sub_common,
            }

    # Early-window content commitment diversity D_t = 1 - mean pairwise Jaccard(E_t^(a), E_t^(b))
    early_sets: list[set[tuple[int, int]]] = []
    for d in range(k_draws):
        lim = int(active_lens[d])
        ev: set[tuple[int, int]] = set()
        for pos in range(lim):
            st = int(unmask_steps[d, pos])
            if 0 < st <= early_step_k:
                ev.add((pos, int(gen_ids[d, pos])))
        early_sets.append(ev)

    pair_div: list[float] = []
    for i in range(k_draws):
        for j in range(i + 1, k_draws):
            u = early_sets[i] | early_sets[j]
            if not u:
                pair_div.append(0.0)
            else:
                pair_div.append(1.0 - len(early_sets[i] & early_sets[j]) / float(len(u)))

    mean_act = float(np.mean(active_lens)) if active_lens.size else 0.0
    return {
        "n_common_positions": n_common_positions,
        "n_contributing_pairs": n_contributing_pairs,
        "lockin_act4_length_confounded": bool(mean_act < 8.0),
        "h_order_stratified": h_order_stratified,
        "early_window_content_diversity": float(np.mean(pair_div)) if pair_div else float("nan"),
    }


def compute_pos0_commit_step(unmask_steps: np.ndarray) -> float:
    """Return mean denoising step at which position 0 is unmasked across K draws."""
    if unmask_steps.size == 0 or unmask_steps.shape[1] == 0:
        return float("nan")
    pos0 = unmask_steps[:, 0].astype(np.float64)
    valid = pos0[pos0 > 0]
    return float(np.mean(valid)) if valid.size > 0 else float("nan")


def _load_covqa_preds_by_id(run_dir: Path, k_limit: int) -> dict[str, list[str]]:
    pred_path = run_dir / "predictions.jsonl"
    preds_by_id: dict[str, list[str]] = {}
    if not pred_path.exists():
        return preds_by_id
    for line in pred_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("dataset") == "coverageqa":
            preds_by_id[row["id"]] = list(row["predictions"])[:k_limit]
    return preds_by_id


def stratify_order_control_by_eos_shift(
    control_dir: Path,
    cand_dir: Path,
    cov_qids: Sequence[str],
    covqa_meta: dict[str, dict[str, Any]],
    stop_token_ids: Sequence[int],
    *,
    eos_shift_threshold: float = 2.0,
    k_limit: int = 8,
) -> dict[str, Any]:
    """Stratify control-vs-candidate CoverageQA deltas by prompt-level |ΔFirst EOS Step|."""
    ctrl_preds = _load_covqa_preds_by_id(control_dir, k_limit)
    cand_preds = _load_covqa_preds_by_id(cand_dir, k_limit)
    buckets: dict[str, list[dict[str, float]]] = {"low_shift": [], "high_shift": []}

    for qid in cov_qids:
        if qid not in covqa_meta or qid not in ctrl_preds or qid not in cand_preds:
            continue
        c_npz = control_dir / "trajectories" / f"{qid}.npz"
        n_npz = cand_dir / "trajectories" / f"{qid}.npz"
        if not (c_npz.exists() and n_npz.exists()):
            continue
        with np.load(c_npz) as zc:
            c_eos = compute_first_eos_metrics(np.asarray(zc["unmask_steps"])[:k_limit], np.asarray(zc["gen_ids"])[:k_limit], stop_token_ids)["first_eos_step"]
        with np.load(n_npz) as zn:
            n_eos = compute_first_eos_metrics(np.asarray(zn["unmask_steps"])[:k_limit], np.asarray(zn["gen_ids"])[:k_limit], stop_token_ids)["first_eos_step"]
        if not (np.isfinite(c_eos) and np.isfinite(n_eos)):
            continue
        shift = float(n_eos - c_eos)
        answers = covqa_meta[qid]["answers"]
        cat = covqa_meta[qid].get("category", "")
        cm = compute_coverageqa_metrics(ctrl_preds[qid], answers, category=cat)
        nm = compute_coverageqa_metrics(cand_preds[qid], answers, category=cat)
        c_acc = float(np.mean([match_coverageqa_group(p or "", answers, category=cat) is not None for p in ctrl_preds[qid]]))
        n_acc = float(np.mean([match_coverageqa_group(p or "", answers, category=cat) is not None for p in cand_preds[qid]]))
        entry = {
            "eos_shift": shift,
            "delta_groups": float(nm["unique_valid"] - cm["unique_valid"]),
            "delta_recall": float(nm["recall"] - cm["recall"]),
            "delta_acc": float(n_acc - c_acc),
        }
        key = "low_shift" if abs(shift) <= eos_shift_threshold else "high_shift"
        buckets[key].append(entry)

    summary: dict[str, Any] = {"threshold": float(eos_shift_threshold)}
    for key, rows in buckets.items():
        summary[key] = {
            "n_prompts": len(rows),
            "mean_eos_shift": float(np.mean([r["eos_shift"] for r in rows])) if rows else float("nan"),
            "delta_groups_sum": float(np.sum([r["delta_groups"] for r in rows])) if rows else 0.0,
            "delta_recall": float(np.mean([r["delta_recall"] for r in rows])) if rows else float("nan"),
            "delta_acc": float(np.mean([r["delta_acc"] for r in rows])) if rows else float("nan"),
        }
    return summary


def compute_branching_step_metrics(
    unmask_steps: np.ndarray,
    gen_ids: np.ndarray,
    group_ids: Sequence[int | None],
    stop_token_ids: Sequence[int],
) -> dict[str, float | int]:
    """Find earliest denoising step where valid CoverageQA draws diverge in revealed active tokens."""
    k_draws = min(unmask_steps.shape[0], len(group_ids))
    first_eos = _first_eos_positions(gen_ids[:k_draws], stop_token_ids)
    max_step = int(np.max(unmask_steps[:k_draws])) if k_draws else 0
    if k_draws < 2 or max_step <= 0:
        return {
            "branch_step_diff_group": float("nan"),
            "branch_step_same_group": float("nan"),
            "n_diff_group_pairs": 0,
            "n_same_group_pairs": 0,
        }

    # Precompute active (pos, token) revealed at each step t for valid draws
    valid_indices = [d for d in range(k_draws) if group_ids[d] is not None]
    per_draw_events: dict[int, dict[int, set[tuple[int, int]]]] = {}
    for d in valid_indices:
        limit = int(first_eos[d])
        by_step: dict[int, set[tuple[int, int]]] = {}
        for pos in range(limit):
            st = int(unmask_steps[d, pos])
            if st > 0:
                by_step.setdefault(st, set()).add((pos, int(gen_ids[d, pos])))
        per_draw_events[d] = by_step

    diff_steps: list[float] = []
    same_steps: list[float] = []
    for idx_a in range(len(valid_indices)):
        da = valid_indices[idx_a]
        for idx_b in range(idx_a + 1, len(valid_indices)):
            db = valid_indices[idx_b]
            ev_a, ev_b = per_draw_events[da], per_draw_events[db]
            all_steps = sorted(set(ev_a) | set(ev_b))
            div_step: float | None = None
            for st in all_steps:
                if ev_a.get(st, set()) != ev_b.get(st, set()):
                    div_step = float(st)
                    break
            if div_step is None:
                div_step = float(max_step + 1)
            if group_ids[da] == group_ids[db]:
                same_steps.append(div_step)
            else:
                diff_steps.append(div_step)

    return {
        "branch_step_diff_group": float(np.mean(diff_steps)) if diff_steps else float("nan"),
        "branch_step_same_group": float(np.mean(same_steps)) if same_steps else float("nan"),
        "n_diff_group_pairs": len(diff_steps),
        "n_same_group_pairs": len(same_steps),
    }


def _resolve_stop_ids(run_dir: Path, proto: dict[str, Any]) -> tuple[int, ...]:
    meta_path = run_dir / "run_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        model_id = meta.get("model", "")
        for spec in proto.get("models", {}).values():
            if isinstance(spec, dict) and spec.get("id") == model_id and "stop_token_ids" in spec:
                return tuple(int(x) for x in spec["stop_token_ids"])
    return (151643, 151645)


def analyze_run_trajectories(
    run_dir: Path,
    cov_qids: Sequence[str],
    covqa_meta: dict[str, dict[str, Any]],
    stop_token_ids: Sequence[int],
    *,
    k_limit: int = 8,
) -> dict[str, Any]:
    """Compute mechanistic trajectory diagnostics over CoverageQA prompts in `run_dir`."""
    pred_path = run_dir / "predictions.jsonl"
    traj_dir = run_dir / "trajectories"
    preds_by_id: dict[str, list[str]] = {}
    if pred_path.exists():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("dataset") == "coverageqa":
                preds_by_id[row["id"]] = list(row["predictions"])[:k_limit]

    lock_act4, lock_all4, h_bits, rho_ltr = [], [], [], []
    eos_step, earliest_eos_step, act_len, pos0_eos, pos0_step = [], [], [], [], []
    eos_before_pos0, eos_before_content, early_div_dt = [], [], []
    common_pos_counts, common_pair_counts = [], []
    strat_h: dict[str, list[float]] = {"short_2_7": [], "mid_8_23": [], "long_24_plus": []}
    branch_diff, branch_same, step1_ent = [], [], []
    n_trajs = 0

    for qid in cov_qids:
        npz_path = traj_dir / f"{qid}.npz"
        if not npz_path.exists():
            continue
        with np.load(npz_path) as z:
            if "unmask_steps" not in z or "gen_ids" not in z:
                continue
            unmask = np.asarray(z["unmask_steps"])[:k_limit]
            gids = np.asarray(z["gen_ids"])[:k_limit]
            if "step_mask_entropy" in z and z["step_mask_entropy"].shape[1] > 0:
                step1_ent.append(float(np.mean(z["step_mask_entropy"][:k_limit, 0])))
        n_trajs += 1
        lock_act4.append(compute_order_lockin_jaccard(unmask, gids, stop_token_ids, top_m=4, active_only=True))
        lock_all4.append(compute_order_lockin_jaccard(unmask, gids, stop_token_ids, top_m=4, active_only=False))

        masked_tau, _ = mask_tau_active_pre_eos(gids, unmask, stop_token_ids=tuple(stop_token_ids))
        ord_m = compute_unmask_order_metrics(masked_tau, min_active_tokens=3)
        h_bits.append(float(ord_m["h_order_bits"]))
        rho_ltr.append(float(ord_m["rho_ltr"]))

        ls_m = compute_length_stratified_order_metrics(unmask, gids, stop_token_ids, early_step_k=4)
        common_pos_counts.append(float(ls_m["n_common_positions"]))
        common_pair_counts.append(float(ls_m["n_contributing_pairs"]))
        early_div_dt.append(float(ls_m["early_window_content_diversity"]))
        for sk in strat_h:
            val_s = ls_m["h_order_stratified"][sk]["h_order_bits"]
            if np.isfinite(val_s):
                strat_h[sk].append(float(val_s))

        em = compute_eos_timing_metrics(unmask, gids, stop_token_ids)
        eos_step.append(em["boundary_eos_commit_step"])
        earliest_eos_step.append(em["earliest_eos_commit_step"])
        act_len.append(em["active_len_tokens"])
        pos0_eos.append(em["pos0_eos_rate"])
        eos_before_pos0.append(em["eos_before_pos0_rate"])
        eos_before_content.append(em["eos_before_content_rate"])
        pos0_step.append(compute_pos0_commit_step(unmask))

        if qid in preds_by_id and qid in covqa_meta:
            gt_answers = covqa_meta[qid]["answers"]
            cat = covqa_meta[qid].get("category", "")
            g_ids = [match_coverageqa_group(p or "", gt_answers, category=cat) for p in preds_by_id[qid]]
            bm = compute_branching_step_metrics(unmask, gids, g_ids, stop_token_ids)
            branch_diff.append(float(bm["branch_step_diff_group"]))
            branch_same.append(float(bm["branch_step_same_group"]))

    act_len_ci = bootstrap_ci(act_len, n_boot=5000, seed=42)
    act_len_mean = float(act_len_ci["mean"]) if act_len_ci.get("n", 0) > 0 else float("nan")
    return {
        "run_dir": str(run_dir),
        "n_trajectories": n_trajs,
        "k_limit": k_limit,
        "stop_token_ids": list(stop_token_ids),
        "lockin_act4_length_confounded": bool(np.isfinite(act_len_mean) and act_len_mean < 8.0),
        "order_lockin_active_top4": bootstrap_ci(lock_act4, n_boot=5000, seed=42),
        "order_lockin_canvas_top4": bootstrap_ci(lock_all4, n_boot=5000, seed=42),
        "h_order_bits": bootstrap_ci(h_bits, n_boot=5000, seed=42),
        "h_order_stratified": {sk: bootstrap_ci(vals, n_boot=2000, seed=42) for sk, vals in strat_h.items()},
        "n_common_positions": bootstrap_ci(common_pos_counts, n_boot=2000, seed=42),
        "n_contributing_pairs": bootstrap_ci(common_pair_counts, n_boot=2000, seed=42),
        "early_window_content_diversity_dt": bootstrap_ci(early_div_dt, n_boot=5000, seed=42),
        "rho_ltr": bootstrap_ci(rho_ltr, n_boot=5000, seed=42),
        "first_eos_step": bootstrap_ci(eos_step, n_boot=5000, seed=42),
        "boundary_eos_commit_step": bootstrap_ci(eos_step, n_boot=5000, seed=42),
        "earliest_eos_commit_step": bootstrap_ci(earliest_eos_step, n_boot=5000, seed=42),
        "eos_before_pos0_rate": bootstrap_ci(eos_before_pos0, n_boot=5000, seed=42),
        "eos_before_content_rate": bootstrap_ci(eos_before_content, n_boot=5000, seed=42),
        "active_len_tokens": act_len_ci,
        "pos0_eos_rate": bootstrap_ci(pos0_eos, n_boot=5000, seed=42),
        "pos0_commit_step": bootstrap_ci(pos0_step, n_boot=5000, seed=42),
        "branch_step_diff_group": bootstrap_ci(branch_diff, n_boot=5000, seed=42),
        "branch_step_same_group": bootstrap_ci(branch_same, n_boot=5000, seed=42),
        "step1_mask_entropy": bootstrap_ci(step1_ent, n_boot=5000, seed=42),
    }


def discover_stage1_runs() -> dict[str, Path]:
    """Auto-discover existing Phase A/B0 + Card 1 + Card 2 dLLM runs on val_unseen."""
    b0 = ROOT / "results" / "phase_b0"
    ws5 = ROOT / "results" / "phase_a5_ws5"
    mt = ROOT / "results" / "phase_b_matched_temp" / "val_unseen"
    oc = ROOT / "results" / "phase_b_order_control" / "val_unseen"
    candidates = {
        # Phase A/B0 anchors (T=0.6)
        "dream_c00_t06": ws5 / "ws5_s2_dream" / "ws5_val_dream_c00_thalf",
        "dream_c10_t06": b0 / "b0_s2_dream" / "b0_val_dream_c10_thalf",
        "dream_base_c00_t06": b0 / "b0_s2_dream" / "b0_val_dream_base_c00_thalf",
        "llada_c00_t06": ws5 / "ws5_s2_llada" / "ws5_val_llada_c00_thalf",
        "llada_c10_t06": b0 / "b0_s2_llada" / "b0_val_llada_c10_thalf",
        "llada_base_c00_t06": b0 / "b0_s2_llada" / "b0_val_llada_base_c00_thalf",
        # Card 1 T=1.0 dLLMs
        "dream_c00_t10": mt / "val_dream_c00_thalf_t10",
        "dream_c10_t10": mt / "val_dream_c10_thalf_t10",
        "dream_base_c00_t10": mt / "val_dream_base_c00_thalf_t10",
        "llada_c00_t10": mt / "val_llada_c00_thalf_t10",
        "llada_c10_t10": mt / "val_llada_c10_thalf_t10",
        "llada_base_c00_t10": mt / "val_llada_base_c00_thalf_t10",
        # Card 2 Order Control (full-canvas & block diffusion)
        "oc_dream_c10": oc / "dream" / "c10",
        "oc_dream_nonstop_order": oc / "dream" / "c10_nonstop_order",
        "oc_llada_c10": oc / "llada" / "c10",
        "oc_llada_nonstop_order": oc / "llada" / "c10_nonstop_order",
        "oc_sdar_block_conf": oc / "sdar" / "block_confidence",
        "oc_sdar_nonstop_order": oc / "sdar" / "block_confidence_nonstop_order",
        "oc_llada2_block_conf": oc / "llada2" / "block_confidence",
        "oc_llada2_nonstop_order": oc / "llada2" / "block_confidence_nonstop_order",
    }
    return {k: p for k, p in candidates.items() if (p / "trajectories").is_dir()}


def _fmt_mean(d: dict[str, Any], digits: int = 3) -> str:
    val = d.get("mean")
    if val is None or not np.isfinite(val):
        return "—"
    return f"{val:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="val_unseen", choices=("val_unseen", "test_unseen"))
    parser.add_argument("--k-limit", type=int, default=8)
    parser.add_argument("--run", action="append", default=[], help="Optional extra label=/path/to/run_dir entries")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "phase_b_stage1_diagnostics")
    args = parser.parse_args()

    proto = load_protocol(ROOT / "configs" / "r6_protocol.yaml")
    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    cov_qids = list(manifest["splits"]["coverageqa"][args.split])
    covqa_meta = {r["id"]: r for r in load_frozen_dataset("coverageqa") if r["id"] in set(cov_qids)}

    runs = discover_stage1_runs() if args.split == "val_unseen" else {}
    for spec in args.run:
        label, path_str = spec.split("=", 1)
        runs[label.strip()] = Path(path_str.strip())

    results: dict[str, Any] = {}
    for label, rdir in sorted(runs.items()):
        stop_ids = _resolve_stop_ids(rdir, proto)
        res = analyze_run_trajectories(rdir, cov_qids, covqa_meta, stop_ids, k_limit=args.k_limit)
        if res["n_trajectories"] > 0:
            results[label] = res

    dream_eos_strat: dict[str, Any] | None = None
    if "oc_dream_c10" in runs and "oc_dream_nonstop_order" in runs:
        dream_eos_strat = stratify_order_control_by_eos_shift(
            runs["oc_dream_c10"],
            runs["oc_dream_nonstop_order"],
            cov_qids,
            covqa_meta,
            _resolve_stop_ids(runs["oc_dream_c10"], proto),
            eos_shift_threshold=2.0,
            k_limit=args.k_limit,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "trajectory_mechanisms.json"
    out_json.write_text(
        json.dumps(
            {"split": args.split, "k_limit": args.k_limit, "runs": results, "dream_eos_shift_stratification": dream_eos_strat},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    lines = [
        f"# Stage 1 Mechanistic Trajectory Diagnostics (`{args.split}`, `K={args.k_limit}`)",
        "",
        "| Run | `N_traj` | `LockIn Act@4 ↑` | `H_order (bits)` | `CommonPos` | `D_t (Early Div)` | `Pos0 Step` | `Boundary EOS` | `Earliest EOS` | `EOS<Pos0 Rate` | `ActLen (tok)` | `Branch DiffGrp` | `Branch SameGrp` | `Step1 H_mask (bits*)` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, r in results.items():
        lock_str = _fmt_mean(r["order_lockin_active_top4"])
        if r.get("lockin_act4_length_confounded"):
            lock_str = f"{lock_str}*"
        lines.append(
            f"| `{label}` | {r['n_trajectories']} | {lock_str} | "
            f"{_fmt_mean(r['h_order_bits'])} | {_fmt_mean(r['n_common_positions'], 1)} | "
            f"{_fmt_mean(r['early_window_content_diversity_dt'])} | "
            f"{_fmt_mean(r['pos0_commit_step'], 2)} | {_fmt_mean(r['boundary_eos_commit_step'], 2)} | "
            f"{_fmt_mean(r['earliest_eos_commit_step'], 2)} | {_fmt_mean(r['eos_before_pos0_rate'])} | "
            f"{_fmt_mean(r['active_len_tokens'], 2)} | "
            f"{_fmt_mean(r['branch_step_diff_group'], 2)} | {_fmt_mean(r['branch_step_same_group'], 2)} | "
            f"{_fmt_mean(r['step1_mask_entropy'], 2)} |"
        )
    lines.extend([
        "",
        "*Note on `LockIn Act@4*`: Asterisk marks runs with `ActLen < 8` where top-4 active-position overlap is length-confounded; rely on `H_order`, `CommonPos`, and `D_t`.",
        "*Note on `Step1 H_mask (bits*)`: All trajectories use `log2` (bits), NOT nats. However, `Dream` logs pre-temperature (`T=1.0`) logits over 64 canvas slots, `LLaDA` logs post-`(T, top_p)` logits over 64 slots, and `BlockDiff` (`LLaDA2`/`SDAR`) logs post-`(T, top_p)` logits over 32 Block-1 slots. See `STEP1_ENTROPY_PROBE.md` for unified `pos0` / `non_eos` bits.",
    ])
    if dream_eos_strat is not None:
        ls = dream_eos_strat["low_shift"]
        hs = dream_eos_strat["high_shift"]
        lines.extend([
            "",
            f"## Dream Order-Only EOS-Shift Stratification (`|ΔFirst EOS Step| <= {dream_eos_strat['threshold']:.1f}` vs `> {dream_eos_strat['threshold']:.1f}`)",
            "",
            "| Stratum | `N_prompts` | `Mean ΔFirst EOS Step` | `ΔCov Groups (Sum)` | `ΔCov Recall@8` | `ΔAcc` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            f"| Low EOS shift (`<= {dream_eos_strat['threshold']:.1f}`) | {ls['n_prompts']} | {ls['mean_eos_shift']:+.2f} | {ls['delta_groups_sum']:+.0f} | {ls['delta_recall']:+.4f} | {ls['delta_acc']:+.4f} |",
            f"| High EOS shift (`> {dream_eos_strat['threshold']:.1f}`) | {hs['n_prompts']} | {hs['mean_eos_shift']:+.2f} | {hs['delta_groups_sum']:+.0f} | {hs['delta_recall']:+.4f} | {hs['delta_acc']:+.4f} |",
        ])
    out_md = args.out_dir / "TRAJECTORY_MECHANISMS.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[DONE] Analyzed {len(results)} runs -> {out_md}")


if __name__ == "__main__":
    main()
