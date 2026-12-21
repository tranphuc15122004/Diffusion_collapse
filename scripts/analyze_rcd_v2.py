#!/usr/bin/env python3
"""Fail-closed DEV Analyzer for RCD v2 (DEV 0.1): Zero-Leakage, F0/Q_ctrl, F2 Forks, and A/B/C Gates.

Hard Governance:
- Strictly DEV-only positive allowlist (`dev_touched` + `short_answer_suite.jsonl`).
  Never opens `data/short_test_30.jsonl`.
- Unrounded within-prompt seed aggregation across seeds 101 and 202.
- Deterministic stats matching 04_PHASE_II_RESEARCH_LOCK.md: bootstrap 5000, two-sided
  sign-flip permutation 10000, seed 42, Family A (2 Holm tests), Family B (10 Holm tests),
  Table C point ranking + separate 18 Holm tests, symmetric SVP decomposition + out-of-support
  remainder, and 2x2 exposure interaction on common 4-arm support.
- Returns INCOMPLETE and exits non-zero if any required DEV main cell, F0/F2 artifact,
  or metric is missing/invalid OR if any step has rcd_v2_uncertified_steps > 0.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_b0_closure import extract_covqa_matched_groups_per_question
from scripts.analyze_stage2f import (
    _cc_cluster_count,
    _greedy_cluster_count,
    _load_bge_embedder_offline_first,
)
from scripts.run_benchmark import compute_run_config_hash
from scripts.run_rcd_v2_b200 import (
    ABLATION_2X2_ARMS,
    ABLATION_SIGNAL_ARMS,
    ABLATION_TIMING_ARMS,
    B200_DEFAULT_MODELS_DIR,
    DEFAULT_DEV_SEEDS,
    DEV_ABLATION_ALL_ARMS,
    DEV_MAIN_ALL_ARMS,
    DEV_SHORT_ARMS,
    build_rcd_v2_tasks,
    load_dev_split_items,
    validate_f0_complete,
    validate_f2_complete,
    validate_v2_task_complete,
)
from src.metrics.h1_h2 import per_sample_fourgram_repeat
from src.metrics.knowledge import classify_open_outcome_symmetric, is_short_output
from src.metrics.short_answer import evaluate_short_answer_compliance
from src.metrics.stats import (
    bootstrap_ci,
    exact_hypergeometric_expected_groups,
    holm_bonferroni,
    paired_interaction_contrast,
    paired_non_inferiority_ci,
    paired_permutation_test,
)
from src.rcd_v2_replay import score_rcd_v2_forks
from src.rcd_v2_sampler import RCDv2Config


def audit_rcd_v2_zero_leakage(root: Path, results_root: Path) -> dict[str, Any]:
    """Verify strictly DEV-only access inside results_root without opening sealed short_test_30.jsonl."""
    manifest = json.loads((root / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    splits = manifest["splits"]
    sealed_non_dev_ids = (
        set(splits["coverageqa"]["val_unseen"])
        | set(splits["coverageqa"]["test_unseen"])
        | set(splits["infinity_chat100"]["val_unseen"])
        | set(splits["infinity_chat100"]["test_unseen"])
    )
    allowed_main_ids = set(splits["coverageqa"]["dev_touched"]) | set(splits["infinity_chat100"]["dev_touched"])
    short_suite_p = root / "data" / "short_answer_suite.jsonl"
    allowed_short_ids = (
        {str(json.loads(ln)["id"]) for ln in short_suite_p.read_text(encoding="utf-8").splitlines() if ln.strip()}
        if short_suite_p.exists()
        else set()
    )
    positive_allowlist = allowed_main_ids | allowed_short_ids
    allowed_splits = {"pilot", "short_suite", "smoke10"}

    non_dev_touched: set[str] = set()
    unexpected_ids: set[str] = set()
    flagged_meta_splits: list[str] = []
    n_meta = 0
    n_pred = 0
    n_f0 = 0
    n_f2 = 0

    if results_root.exists():
        for mp in sorted(results_root.rglob("run_meta.json")):
            n_meta += 1
            obj = json.loads(mp.read_text(encoding="utf-8"))
            sp = str(obj.get("split") or "")
            if sp not in allowed_splits:
                flagged_meta_splits.append(f"{mp}:{sp}")

        for pp in sorted(results_root.rglob("predictions.jsonl")):
            n_pred += 1
            for ln in pp.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rid = str(json.loads(ln).get("id") or "")
                if rid in sealed_non_dev_ids:
                    non_dev_touched.add(rid)
                if rid and positive_allowlist and rid not in positive_allowlist:
                    unexpected_ids.add(rid)

        for fp in sorted(results_root.rglob("*_forks.json")):
            n_f2 += 1
            obj = json.loads(fp.read_text(encoding="utf-8"))
            sp = str(obj.get("split") or "")
            if sp and sp not in allowed_splits:
                flagged_meta_splits.append(f"{fp}:{sp}")
            for pid_val in (
                [fk.get("prompt_id") for fk in (obj.get("forks") or [])]
                + [ip.get("prompt_id") for ip in (obj.get("ineligible_prompts") or [])]
                + list(obj.get("source_prompt_ids") or [])
            ):
                rid = str(pid_val or "")
                if rid in sealed_non_dev_ids:
                    non_dev_touched.add(rid)
                if rid and positive_allowlist and rid not in positive_allowlist:
                    unexpected_ids.add(rid)

        for rp in sorted(results_root.rglob("*_v2_replay.json")):
            n_f0 += 1
            obj = json.loads(rp.read_text(encoding="utf-8"))
            sp = str(obj.get("split") or "")
            if sp and sp not in allowed_splits:
                flagged_meta_splits.append(f"{rp}:{sp}")
            for pid_val in (obj.get("source_prompt_ids") or []):
                rid = str(pid_val or "")
                if rid in sealed_non_dev_ids:
                    non_dev_touched.add(rid)
                if rid and positive_allowlist and rid not in positive_allowlist:
                    unexpected_ids.add(rid)

        for mp_f0 in sorted(results_root.rglob("f0_cache_manifest.json")):
            obj = json.loads(mp_f0.read_text(encoding="utf-8"))
            for ent in (obj.get("entries") or {}).values():
                for pid_val in (ent.get("source_prompt_ids") or []):
                    rid = str(pid_val or "")
                    if rid in sealed_non_dev_ids:
                        non_dev_touched.add(rid)
                    if rid and positive_allowlist and rid not in positive_allowlist:
                        unexpected_ids.add(rid)

    clean = (
        len(non_dev_touched) == 0
        and len(unexpected_ids) == 0
        and len(flagged_meta_splits) == 0
    )
    return {
        "dev_only": True,
        "sealed_short_file_opened": False,
        "run_meta_scanned": n_meta,
        "predictions_files_scanned": n_pred,
        "f0_files_scanned": n_f0,
        "f2_files_scanned": n_f2,
        "non_dev_ids_touched": len(non_dev_touched),
        "non_dev_ids_sample": sorted(non_dev_touched)[:10],
        "unexpected_outside_allowlist": sorted(unexpected_ids)[:10],
        "unexpected_count": len(unexpected_ids),
        "flagged_meta_splits": flagged_meta_splits,
        "clean_zero_leakage": clean,
    }


def _make_hash_mock_embedder(dim: int = 128):
    """Deterministic unit-norm embedder strictly for CPU unit tests (never for real eval)."""
    def _encode(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, dim), dtype=np.float32)
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, txt in enumerate(texts):
            toks = txt.lower().split() or [""]
            vec = np.zeros((dim,), dtype=np.float64)
            for j, tok in enumerate(toks):
                h = hashlib.sha256(f"{j % 7}|{tok}".encode("utf-8")).digest()
                for d in range(min(dim, 32)):
                    b = h[d % len(h)]
                    vec[(d * 5 + j) % dim] += 1.0 if (b & 1) else -1.0
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec /= norm
            else:
                vec[0] = 1.0
            out[i] = vec.astype(np.float32)
        return out
    return _encode


def _safe_read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _extract_run_diagnostics(run_dir: Path) -> dict[str, Any]:
    rm = _safe_read_json(run_dir / "run_meta.json")
    s2 = _safe_read_json(run_dir / "stage2_telemetry.json")
    if not s2:
        s2 = rm.get("stage2_telemetry_summary") or {}
    return {
        "mean_nfe": rm.get("mean_nfe"),
        "wall_sec": rm.get("run_sec"),
        "peak_vram_gb": rm.get("peak_vram_gb"),
        "telemetry_type": s2.get("telemetry_type"),
        "rcd_v2_uncertified_steps": int(s2.get("rcd_v2_uncertified_steps", 0)) if s2.get("telemetry_type") == "rcd_v2" else 0,
        "rcd_v2_traj_activation_rate": s2.get("rcd_v2_traj_activation_rate"),
        "rcd_v2_mean_first_act_step": s2.get("rcd_v2_mean_first_act_step"),
        "rcd_v2_active_mean_kl_vs_p": s2.get("rcd_v2_active_mean_kl_vs_p"),
        "rcd_v2_active_mean_tv_vs_p": s2.get("rcd_v2_active_mean_tv_vs_p"),
        "rcd_v2_max_dual_gap_active": s2.get("rcd_v2_max_dual_gap_active"),
        "rcd_v2_max_primal_viol": s2.get("rcd_v2_max_primal_viol"),
        "rcd_v2_mean_kl_vs_cp": s2.get("rcd_v2_mean_kl_vs_cp"),
        "rcd_v2_mean_exp_rbar": s2.get("rcd_v2_mean_exp_rbar"),
        "expected_u": s2.get("expected_u"),
        "expected_r": s2.get("expected_r"),
        "policy_kl_vs_q0": s2.get("policy_kl_vs_q0"),
        "rcd_mean_kl_vs_cp": s2.get("rcd_mean_kl_vs_cp"),
        "by_phase": s2.get("by_phase") or {},
        "s2_raw": s2,
    }


def _score_infchat_cell_unrounded(
    run_dir: Path,
    inf_qids: list[str],
    encode_bge: Any,
    k: int = 8,
    sim_threshold: float = 0.85,
) -> dict[str, Any]:
    """Compute exact unrounded prompt-level InfChat metrics with single-pass BGE encoding."""
    pred_p = run_dir / "predictions.jsonl"
    rows = [json.loads(ln) for ln in pred_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    recs = {str(r["id"]): r for r in rows if r.get("dataset") == "infinity_chat100"}

    per_prompt: dict[str, dict[str, Any]] = {}
    for qid in inf_qids:
        preds = list(recs[qid]["predictions"])[:k]
        k_n = len(preds)
        tot_pairs = k_n * (k_n - 1) // 2
        valid_texts: list[str] = []
        n_short = 0
        n_empty = 0
        rep_vals: list[float] = []
        for p in preds:
            s = (p or "").strip()
            if not s:
                n_empty += 1
            rep = float(per_sample_fourgram_repeat(s, n=4))
            rep_vals.append(rep)
            if classify_open_outcome_symmetric(s) == "substantive" and rep < 0.05:
                valid_texts.append(s)
            if is_short_output(s, 12):
                n_short += 1

        nv = len(valid_texts)
        f_val = (nv * (nv - 1) // 2) / float(tot_pairs) if tot_pairs > 0 else 0.0
        if nv >= 2:
            vecs = encode_bge(valid_texts)
            sim = vecs @ vecs.T
            iu = np.triu_indices(nv, k=1)
            d_val: float | None = float(np.mean(1.0 - sim[iu]))
            svp_val = f_val * d_val
            adj = sim >= sim_threshold
            dk_g = float(_greedy_cluster_count(adj))
            dk_c = float(_cc_cluster_count(adj))
        else:
            d_val = None
            svp_val = 0.0
            dk_g = float(nv)
            dk_c = float(nv)

        per_prompt[qid] = {
            "n_valid": nv,
            "f_both_valid": f_val,
            "cond_dissim": d_val,
            "svp": svp_val,
            "clean_rate": float(nv / k_n) if k_n > 0 else 0.0,
            "rep4": float(np.mean(rep_vals)) if rep_vals else 0.0,
            "short_lt12w": float(n_short / k_n) if k_n > 0 else 0.0,
            "empty_rate": float(n_empty / k_n) if k_n > 0 else 0.0,
            "distinct_k_greedy": dk_g,
            "distinct_k_cc": dk_c,
        }

    return {"per_prompt": per_prompt, "diag": _extract_run_diagnostics(run_dir)}


def _score_covqa_cell_unrounded(
    run_dir: Path,
    cov_qids: list[str],
    covqa_meta: dict[str, dict[str, Any]],
    k: int = 8,
) -> dict[str, Any]:
    pred_p = run_dir / "predictions.jsonl"
    qd = extract_covqa_matched_groups_per_question(pred_p, covqa_meta, k_limit=k)
    per_prompt: dict[str, dict[str, Any]] = {}
    for qid in cov_qids:
        entry = qd[qid]
        hits = list(entry["valid_hits"])
        gt_n = int(entry["n_groups_gt"])
        n_draws = int(entry["n_draws"])
        per_prompt[qid] = {
            "valid_hits": hits,
            "n_hits": len(hits),
            "n_groups": len(set(hits)),
            "n_groups_gt": gt_n,
            "n_draws": n_draws,
            "recall": float(len(set(hits)) / gt_n) if gt_n > 0 else 0.0,
            "acc": float(len(hits) / n_draws) if n_draws > 0 else 0.0,
        }
    return {"per_prompt": per_prompt, "diag": _extract_run_diagnostics(run_dir)}


def _score_short_cell_unrounded(
    run_dir: Path,
    short_qids: list[str],
    short_meta: dict[str, dict[str, Any]],
    k: int = 8,
) -> dict[str, Any]:
    pred_p = run_dir / "predictions.jsonl"
    rows = [json.loads(ln) for ln in pred_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    recs = {str(r["id"]): r for r in rows}
    per_prompt: dict[str, dict[str, Any]] = {}
    for qid in short_qids:
        preds = list(recs[qid]["predictions"])[:k]
        evals = [evaluate_short_answer_compliance(p or "", short_meta[qid]) for p in preds]
        per_prompt[qid] = {
            "compliance": float(np.mean([e["compliant"] for e in evals])),
            "overshoot": float(np.mean([e["overshoot"] for e in evals])),
            "rep4": float(np.mean([per_sample_fourgram_repeat(p or "", n=4) for p in preds])),
            "empty_rate": float(np.mean([not (p or "").strip() for p in preds])),
            "mean_words": float(np.mean([len(((p or "").replace("\u200b", "").strip()).split()) for p in preds])),
        }
    return {"per_prompt": per_prompt, "diag": _extract_run_diagnostics(run_dir)}


def _mean_across_seeds_prompt_level(
    seed_dicts: dict[int, dict[str, Any]],
    qids: list[str],
    field: str,
    *,
    drop_none: bool = False,
) -> tuple[list[float], list[int]]:
    """Average unrounded prompt-seed metric across seeds within each prompt."""
    seeds_sorted = sorted(seed_dicts)
    vals_out: list[float] = []
    kept_idx: list[int] = []
    for qi, qid in enumerate(qids):
        s_vals = []
        for sd in seeds_sorted:
            v = seed_dicts[sd]["per_prompt"][qid][field]
            if v is not None:
                s_vals.append(float(v))
        if not s_vals or (not drop_none and len(s_vals) < len(seeds_sorted)):
            continue
        vals_out.append(float(np.mean(s_vals)))
        kept_idx.append(qi)
    return vals_out, kept_idx


def _summarize_single_arm_covqa(
    cells_by_seed: dict[int, dict[str, Any]],
    cov_qids: list[str],
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    if not all(sd in cells_by_seed for sd in seeds):
        return {"complete": False}
    rec_q, _ = _mean_across_seeds_prompt_level(cells_by_seed, cov_qids, "recall")
    acc_q, _ = _mean_across_seeds_prompt_level(cells_by_seed, cov_qids, "acc")
    grp_q, _ = _mean_across_seeds_prompt_level(cells_by_seed, cov_qids, "n_groups")
    hit_q, _ = _mean_across_seeds_prompt_level(cells_by_seed, cov_qids, "n_hits")
    return {
        "complete": True,
        "recall": bootstrap_ci(rec_q, n_boot=5000, seed=42),
        "acc": bootstrap_ci(acc_q, n_boot=5000, seed=42),
        "mean_groups": bootstrap_ci(grp_q, n_boot=5000, seed=42),
        "mean_hits": bootstrap_ci(hit_q, n_boot=5000, seed=42),
        "total_hits_sum": int(sum(sum(cells_by_seed[sd]["per_prompt"][q]["n_hits"] for q in cov_qids) for sd in seeds)),
        "per_prompt_recall": rec_q,
        "per_prompt_acc": acc_q,
        "diags": {str(sd): cells_by_seed[sd]["diag"] for sd in seeds},
    }


def _summarize_single_arm_infchat(
    cells_by_seed: dict[int, dict[str, Any]],
    inf_qids: list[str],
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    if not all(sd in cells_by_seed for sd in seeds):
        return {"complete": False}
    svp_q, _ = _mean_across_seeds_prompt_level(cells_by_seed, inf_qids, "svp")
    f_q, _ = _mean_across_seeds_prompt_level(cells_by_seed, inf_qids, "f_both_valid")
    d_q, _ = _mean_across_seeds_prompt_level(cells_by_seed, inf_qids, "cond_dissim", drop_none=True)
    dk_g_q, _ = _mean_across_seeds_prompt_level(cells_by_seed, inf_qids, "distinct_k_greedy")
    dk_c_q, _ = _mean_across_seeds_prompt_level(cells_by_seed, inf_qids, "distinct_k_cc")
    clean_q, _ = _mean_across_seeds_prompt_level(cells_by_seed, inf_qids, "clean_rate")
    rep4_q, _ = _mean_across_seeds_prompt_level(cells_by_seed, inf_qids, "rep4")
    short_q, _ = _mean_across_seeds_prompt_level(cells_by_seed, inf_qids, "short_lt12w")
    empty_q, _ = _mean_across_seeds_prompt_level(cells_by_seed, inf_qids, "empty_rate")
    return {
        "complete": True,
        "svp": bootstrap_ci(svp_q, n_boot=5000, seed=42),
        "p_both_valid": bootstrap_ci(f_q, n_boot=5000, seed=42),
        "cond_dissim": bootstrap_ci(d_q, n_boot=5000, seed=42),
        "distinct_k_greedy": bootstrap_ci(dk_g_q, n_boot=5000, seed=42),
        "distinct_k_cc": bootstrap_ci(dk_c_q, n_boot=5000, seed=42),
        "clean_rate": bootstrap_ci(clean_q, n_boot=5000, seed=42),
        "rep4": bootstrap_ci(rep4_q, n_boot=5000, seed=42),
        "short_lt12w": bootstrap_ci(short_q, n_boot=5000, seed=42),
        "empty_rate": bootstrap_ci(empty_q, n_boot=5000, seed=42),
        "per_prompt_svp": svp_q,
        "per_prompt_dk_greedy": dk_g_q,
        "per_prompt_dk_cc": dk_c_q,
        "diags": {str(sd): cells_by_seed[sd]["diag"] for sd in seeds},
    }


def _summarize_single_arm_short(
    cells_by_seed: dict[int, dict[str, Any]],
    short_qids: list[str],
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    if not all(sd in cells_by_seed for sd in seeds):
        return {"complete": False}
    comp_q, _ = _mean_across_seeds_prompt_level(cells_by_seed, short_qids, "compliance")
    rep4_q, _ = _mean_across_seeds_prompt_level(cells_by_seed, short_qids, "rep4")
    ov_q, _ = _mean_across_seeds_prompt_level(cells_by_seed, short_qids, "overshoot")
    words_q, _ = _mean_across_seeds_prompt_level(cells_by_seed, short_qids, "mean_words")
    return {
        "complete": True,
        "compliance": bootstrap_ci(comp_q, n_boot=5000, seed=42),
        "rep4": bootstrap_ci(rep4_q, n_boot=5000, seed=42),
        "overshoot": bootstrap_ci(ov_q, n_boot=5000, seed=42),
        "mean_words": bootstrap_ci(words_q, n_boot=5000, seed=42),
        "diags": {str(sd): cells_by_seed[sd]["diag"] for sd in seeds},
    }


def _contrast_covqa_pair(
    cand_by_seed: dict[int, dict[str, Any]],
    ref_by_seed: dict[int, dict[str, Any]],
    cov_qids: list[str],
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    """Unrounded within-prompt paired CoverageQA contrast: Recall, Acc NI, U(m), diff_given_valid, strata."""
    rec_c_q: list[float] = []
    rec_r_q: list[float] = []
    acc_c_q: list[float] = []
    acc_r_q: list[float] = []
    uc_q: list[float] = []
    ur_q: list[float] = []
    diff_gv_c_q: list[float] = []
    diff_gv_r_q: list[float] = []
    strata_bins: dict[str, list[dict[str, float]]] = {"narrow_le5": [], "medium_6_15": [], "wide_gt15": []}
    n_ps_m_ge_2 = 0
    n_p_any_m_ge_2 = 0

    for qid in cov_qids:
        rc_s, rr_s, ac_s, ar_s, uc_s, ur_s, dgvc_s, dgvr_s = [], [], [], [], [], [], [], []
        any_m2 = False
        gt_n = int(ref_by_seed[seeds[0]]["per_prompt"][qid]["n_groups_gt"])
        for sd in seeds:
            cp = cand_by_seed[sd]["per_prompt"][qid]
            rp = ref_by_seed[sd]["per_prompt"][qid]
            hc = cp["valid_hits"]
            hr = rp["valid_hits"]
            m = min(len(hc), len(hr))
            if m >= 2:
                n_ps_m_ge_2 += 1
                any_m2 = True
            rc_s.append(cp["recall"])
            rr_s.append(rp["recall"])
            ac_s.append(cp["acc"])
            ar_s.append(rp["acc"])
            uc_s.append(float(exact_hypergeometric_expected_groups(hc, m)))
            ur_s.append(float(exact_hypergeometric_expected_groups(hr, m)))
            if len(hc) >= 2 and len(hr) >= 2:
                nc, nr = len(hc), len(hr)
                dc = 1.0 - sum(c * (c - 1) for c in Counter(hc).values()) / float(nc * (nc - 1))
                dr = 1.0 - sum(c * (c - 1) for c in Counter(hr).values()) / float(nr * (nr - 1))
                dgvc_s.append(dc)
                dgvr_s.append(dr)

        if any_m2:
            n_p_any_m_ge_2 += 1
        rc_m, rr_m = float(np.mean(rc_s)), float(np.mean(rr_s))
        ac_m, ar_m = float(np.mean(ac_s)), float(np.mean(ar_s))
        uc_m, ur_m = float(np.mean(uc_s)), float(np.mean(ur_s))
        rec_c_q.append(rc_m)
        rec_r_q.append(rr_m)
        acc_c_q.append(ac_m)
        acc_r_q.append(ar_m)
        uc_q.append(uc_m)
        ur_q.append(ur_m)
        if dgvc_s:
            diff_gv_c_q.append(float(np.mean(dgvc_s)))
            diff_gv_r_q.append(float(np.mean(dgvr_s)))

        s_entry = {"dr": rc_m - rr_m, "da": ac_m - ar_m, "du": uc_m - ur_m}
        if gt_n <= 5:
            strata_bins["narrow_le5"].append(s_entry)
        elif gt_n <= 15:
            strata_bins["medium_6_15"].append(s_entry)
        else:
            strata_bins["wide_gt15"].append(s_entry)

    d_rec = [c - r for c, r in zip(rec_c_q, rec_r_q)]
    d_u = [c - r for c, r in zip(uc_q, ur_q)]
    rec_ci = bootstrap_ci(d_rec, n_boot=5000, seed=42)
    rec_p = float(paired_permutation_test(rec_r_q, rec_c_q, n_perm=10000, seed=42)["p_value"])
    ni_acc = paired_non_inferiority_ci(acc_r_q, acc_c_q, margin=-0.03, n_boot=5000, seed=42)
    u_ci = bootstrap_ci(d_u, n_boot=5000, seed=42)
    u_p = float(paired_permutation_test(ur_q, uc_q, n_perm=10000, seed=42)["p_value"])
    dgv_ci = bootstrap_ci([c - r for c, r in zip(diff_gv_c_q, diff_gv_r_q)], n_boot=5000, seed=42) if diff_gv_c_q else {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}

    return {
        "n_prompts": len(cov_qids),
        "n_prompt_seeds_total": len(cov_qids) * len(seeds),
        "n_prompt_seeds_m_ge_2": n_ps_m_ge_2,
        "n_prompts_any_m_ge_2": n_p_any_m_ge_2,
        "delta_recall_mean": float(rec_ci["mean"]),
        "delta_recall_ci95": [float(rec_ci["ci_low"]), float(rec_ci["ci_high"])],
        "delta_recall_p": rec_p,
        "delta_acc_mean": float(ni_acc["diff_mean"]),
        "delta_acc_ci95": [float(ni_acc["ci_low"]), float(ni_acc["ci_high"])],
        "ni_pass_ci": bool(ni_acc["non_inferior_ci"]),
        "equal_hit_cand_mean": float(np.mean(uc_q)),
        "equal_hit_ref_mean": float(np.mean(ur_q)),
        "delta_equal_hit_mean": float(u_ci["mean"]),
        "delta_equal_hit_ci95": [float(u_ci["ci_low"]), float(u_ci["ci_high"])],
        "delta_equal_hit_p": u_p,
        "diff_given_valid_common_n": len(diff_gv_c_q),
        "delta_diff_given_valid": float(dgv_ci["mean"]),
        "delta_diff_given_valid_ci95": [float(dgv_ci["ci_low"]), float(dgv_ci["ci_high"])],
        "by_gold_support": {
            bname: {
                "n_prompts": len(lst),
                "delta_recall_mean": float(np.mean([x["dr"] for x in lst])) if lst else 0.0,
                "delta_acc_mean": float(np.mean([x["da"] for x in lst])) if lst else 0.0,
                "delta_equal_hit_mean": float(np.mean([x["du"] for x in lst])) if lst else 0.0,
            }
            for bname, lst in strata_bins.items()
        },
    }


def _contrast_infchat_pair(
    cand_by_seed: dict[int, dict[str, Any]],
    ref_by_seed: dict[int, dict[str, Any]],
    inf_qids: list[str],
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    """Unrounded within-prompt paired InfChat contrast with exact symmetric SVP decomposition."""
    svp_c_q, svp_r_q = [], []
    yield_q, dissim_q, out_q = [], [], []
    d_comm_c_q, d_comm_r_q = [], []
    dk_g_diff_q, dk_c_diff_q, clean_diff_q = [], [], []
    n_ps_common = 0
    n_ps_excluded = 0
    n_prompts_excluded = 0

    for qid in inf_qids:
        sc_s, sr_s, y_s, d_s, o_s = [], [], [], [], []
        dc_comm_s, dr_comm_s = [], []
        dkg_s, dkc_s, cl_s = [], [], []
        for sd in seeds:
            cp = cand_by_seed[sd]["per_prompt"][qid]
            rp = ref_by_seed[sd]["per_prompt"][qid]
            f1, d1, svp1 = float(cp["f_both_valid"]), cp["cond_dissim"], float(cp["svp"])
            f0, d0, svp0 = float(rp["f_both_valid"]), rp["cond_dissim"], float(rp["svp"])

            sc_s.append(svp1)
            sr_s.append(svp0)
            dkg_s.append(float(cp["distinct_k_greedy"]) - float(rp["distinct_k_greedy"]))
            dkc_s.append(float(cp["distinct_k_cc"]) - float(rp["distinct_k_cc"]))
            cl_s.append(float(cp["clean_rate"]) - float(rp["clean_rate"]))

            if d1 is not None and d0 is not None:
                n_ps_common += 1
                y_val = (f1 - f0) * 0.5 * (d1 + d0)
                dis_val = (d1 - d0) * 0.5 * (f1 + f0)
                out_val = 0.0
                dc_comm_s.append(float(d1))
                dr_comm_s.append(float(d0))
            else:
                n_ps_excluded += 1
                y_val = 0.0
                dis_val = 0.0
                out_val = svp1 - svp0
            y_s.append(y_val)
            d_s.append(dis_val)
            o_s.append(out_val)

        svp_c_q.append(float(np.mean(sc_s)))
        svp_r_q.append(float(np.mean(sr_s)))
        yield_q.append(float(np.mean(y_s)))
        dissim_q.append(float(np.mean(d_s)))
        out_q.append(float(np.mean(o_s)))
        dk_g_diff_q.append(float(np.mean(dkg_s)))
        dk_c_diff_q.append(float(np.mean(dkc_s)))
        clean_diff_q.append(float(np.mean(cl_s)))
        if dc_comm_s:
            d_comm_c_q.append(float(np.mean(dc_comm_s)))
            d_comm_r_q.append(float(np.mean(dr_comm_s)))
        else:
            n_prompts_excluded += 1

    d_svp_vals = [c - r for c, r in zip(svp_c_q, svp_r_q)]
    mean_dsvp = float(np.mean(d_svp_vals))
    mean_yield = float(np.mean(yield_q))
    mean_dissim = float(np.mean(dissim_q))
    mean_out = float(np.mean(out_q))
    decomp_err = abs(mean_dsvp - (mean_yield + mean_dissim + mean_out))
    if decomp_err > 1e-10:
        raise AssertionError(f"Symmetric SVP decomposition identity failed: err={decomp_err}")

    svp_ci = bootstrap_ci(d_svp_vals, n_boot=5000, seed=42)
    svp_p = float(paired_permutation_test(svp_r_q, svp_c_q, n_perm=10000, seed=42)["p_value"])
    dkg_ci = bootstrap_ci(dk_g_diff_q, n_boot=5000, seed=42)
    dkc_ci = bootstrap_ci(dk_c_diff_q, n_boot=5000, seed=42)
    cl_ci = bootstrap_ci(clean_diff_q, n_boot=5000, seed=42)

    if d_comm_c_q:
        d_comm_diff = [c - r for c, r in zip(d_comm_c_q, d_comm_r_q)]
        cd_ci = bootstrap_ci(d_comm_diff, n_boot=5000, seed=42)
        cd_p = float(paired_permutation_test(d_comm_r_q, d_comm_c_q, n_perm=10000, seed=42)["p_value"])
    else:
        cd_ci = {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
        cd_p = float("nan")

    return {
        "n_prompts": len(inf_qids),
        "n_prompt_seeds_common": n_ps_common,
        "n_prompt_seeds_excluded": n_ps_excluded,
        "n_prompts_common": len(d_comm_c_q),
        "n_prompts_excluded": n_prompts_excluded,
        "delta_svp_mean": mean_dsvp,
        "delta_svp_ci95": [float(svp_ci["ci_low"]), float(svp_ci["ci_high"])],
        "delta_svp_p": svp_p,
        "svp_decomp_yield": mean_yield,
        "svp_decomp_dissim": mean_dissim,
        "svp_decomp_outside_support": mean_out,
        "svp_decomp_identity_err": float(decomp_err),
        "cond_dissim_common_cand_mean": float(np.mean(d_comm_c_q)) if d_comm_c_q else float("nan"),
        "cond_dissim_common_ref_mean": float(np.mean(d_comm_r_q)) if d_comm_r_q else float("nan"),
        "delta_cond_dissim_common_mean": float(cd_ci["mean"]),
        "delta_cond_dissim_common_ci95": [float(cd_ci["ci_low"]), float(cd_ci["ci_high"])],
        "delta_cond_dissim_common_p": cd_p,
        "delta_distinct_k_greedy_mean": float(dkg_ci["mean"]),
        "delta_distinct_k_greedy_ci95": [float(dkg_ci["ci_low"]), float(dkg_ci["ci_high"])],
        "delta_distinct_k_cc_mean": float(dkc_ci["mean"]),
        "delta_distinct_k_cc_ci95": [float(dkc_ci["ci_low"]), float(dkc_ci["ci_high"])],
        "delta_clean_rate_mean": float(cl_ci["mean"]),
        "delta_clean_rate_ci95": [float(cl_ci["ci_low"]), float(cl_ci["ci_high"])],
    }


def _compute_2x2_interactions(
    *,
    models: tuple[str, ...],
    seeds: tuple[int, ...],
    cov_scores: dict[tuple[str, str, int], dict[str, Any]],
    inf_scores: dict[tuple[str, str, int], dict[str, Any]],
    cov_qids: list[str],
    inf_qids: list[str],
) -> dict[str, Any]:
    """Compute (rcd_v2 - a2_cp15_risk18) - (rcd_v2_no_exp - a1_cp15) 2x2 exposure interactions."""
    arms_req = ("a1_cp15", "a2_cp15_risk18", "rcd_v2_no_exp", "rcd_v2")
    out: dict[str, Any] = {}
    for fam in models:
        have_cov = all((fam, arm, sd) in cov_scores for arm in arms_req for sd in seeds)
        have_inf = all((fam, arm, sd) in inf_scores for arm in arms_req for sd in seeds)
        fam_res: dict[str, Any] = {"present": bool(have_cov or have_inf)}

        if have_cov:
            u00_q, u01_q, u10_q, u11_q = [], [], [], []
            r00_q, r01_q, r10_q, r11_q = [], [], [], []
            n_m4_ge2 = 0
            for qid in cov_qids:
                vals_u = [[], [], [], []]
                vals_r = [[], [], [], []]
                for sd in seeds:
                    h_list = [cov_scores[(fam, arm, sd)]["per_prompt"][qid]["valid_hits"] for arm in arms_req]
                    m4 = min(len(h) for h in h_list)
                    if m4 >= 2:
                        n_m4_ge2 += 1
                    for ai, arm in enumerate(arms_req):
                        vals_u[ai].append(float(exact_hypergeometric_expected_groups(h_list[ai], m4)))
                        vals_r[ai].append(float(cov_scores[(fam, arm, sd)]["per_prompt"][qid]["recall"]))
                u00_q.append(float(np.mean(vals_u[0])))
                u01_q.append(float(np.mean(vals_u[1])))
                u10_q.append(float(np.mean(vals_u[2])))
                u11_q.append(float(np.mean(vals_u[3])))
                r00_q.append(float(np.mean(vals_r[0])))
                r01_q.append(float(np.mean(vals_r[1])))
                r10_q.append(float(np.mean(vals_r[2])))
                r11_q.append(float(np.mean(vals_r[3])))

            fam_res["covqa_equal_hit_m4"] = {
                "n_prompt_seeds_m4_ge_2": n_m4_ge2,
                **paired_interaction_contrast(u00_q, u01_q, u10_q, u11_q, n_boot=5000, n_perm=10000, seed=42),
            }
            fam_res["covqa_recall"] = paired_interaction_contrast(
                r00_q, r01_q, r10_q, r11_q, n_boot=5000, n_perm=10000, seed=42
            )

        if have_inf:
            d00_q, d01_q, d10_q, d11_q = [], [], [], []
            s00_q, s01_q, s10_q, s11_q = [], [], [], []
            n_4way_ps = 0
            for qid in inf_qids:
                ds_arm = [[], [], [], []]
                svps_arm = [[], [], [], []]
                for sd in seeds:
                    ents = [inf_scores[(fam, arm, sd)]["per_prompt"][qid] for arm in arms_req]
                    for ai, e in enumerate(ents):
                        svps_arm[ai].append(float(e["svp"]))
                    if all(e["cond_dissim"] is not None for e in ents):
                        n_4way_ps += 1
                        for ai, e in enumerate(ents):
                            ds_arm[ai].append(float(e["cond_dissim"]))
                s00_q.append(float(np.mean(svps_arm[0])))
                s01_q.append(float(np.mean(svps_arm[1])))
                s10_q.append(float(np.mean(svps_arm[2])))
                s11_q.append(float(np.mean(svps_arm[3])))
                if ds_arm[0]:
                    d00_q.append(float(np.mean(ds_arm[0])))
                    d01_q.append(float(np.mean(ds_arm[1])))
                    d10_q.append(float(np.mean(ds_arm[2])))
                    d11_q.append(float(np.mean(ds_arm[3])))

            fam_res["infchat_cond_dissim_4way"] = {
                "n_prompt_seeds_common": n_4way_ps,
                "n_prompt_seeds_excluded": len(inf_qids) * len(seeds) - n_4way_ps,
                **paired_interaction_contrast(d00_q, d01_q, d10_q, d11_q, n_boot=5000, n_perm=10000, seed=42),
            }
            fam_res["infchat_svp"] = paired_interaction_contrast(
                s00_q, s01_q, s10_q, s11_q, n_boot=5000, n_perm=10000, seed=42
            )

        out[fam] = fam_res
    return out


def _sanitize_json_obj(obj: Any) -> Any:
    """Convert non-finite floats recursively into JSON-compliant None."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    return obj


def _fmt_num(val: Any, spec: str) -> str:
    if val is None:
        return "—"
    try:
        f = float(val)
    except Exception:
        return "—"
    if not math.isfinite(f):
        return "—"
    return format(f, spec)


def analyze_rcd_v2_dev(
    *,
    root: Path,
    results_root: Path,
    models: tuple[str, ...] = ("dream", "llada"),
    seeds: tuple[int, ...] = DEFAULT_DEV_SEEDS,
    models_dir: Path = B200_DEFAULT_MODELS_DIR,
    protocol_path: Path | None = None,
    embedder_mode: str = "bge",
    skip_model_path_match: bool = False,
    archive_mode: bool = False,
    l4_qctrl_s202: bool = False,
) -> dict[str, Any]:
    """Run complete fail-closed DEV analysis and return full structured JSON payload."""
    leakage = audit_rcd_v2_zero_leakage(root, results_root)
    expected_v2_hash = RCDv2Config().config_hash()

    cov_items = load_dev_split_items(root, "coverageqa", "pilot")
    inf_items = load_dev_split_items(root, "infinity_chat100", "pilot")
    short_items = load_dev_split_items(root, "short_suite", "short_suite")
    cov_qids = [str(it["id"]) for it in cov_items]
    inf_qids = [str(it["id"]) for it in inf_items]
    short_qids = [str(it["id"]) for it in short_items]
    covqa_meta = {str(it["id"]): it for it in cov_items}
    short_meta = {str(it["id"]): it for it in short_items}

    # 1. Audit F0 and Q_ctrl matching (re-verify tolerances independently across model x task entries)
    f0_ok, f0_reason = validate_f0_complete(
        results_root,
        root=root,
        models=models,
        datasets=("coverageqa", "infinity_chat100"),
        seed=101,
        k_draws=2,
        expected_config_hash=expected_v2_hash,
        require_non_smoke=True,
        archive_mode=archive_mode,
    )
    f0_reports: dict[str, Any] = {}
    f0_dir = results_root / "f0_replay"
    any_uncertified = False
    uncertified_sources: list[str] = []

    if f0_dir.exists():
        for rp in sorted(f0_dir.glob("*_v2_replay.json")):
            obj = json.loads(rp.read_text(encoding="utf-8"))
            if int(obj.get("uncertified_steps", 0)) > 0:
                any_uncertified = True
                uncertified_sources.append(f"f0:{rp.name}:{obj.get('uncertified_steps')}")
            f0_reports[rp.stem] = obj

    qctrl_calib = _safe_read_json(f0_dir / "q_ctrl_v2_calibration.json")
    bymt_cal = (qctrl_calib.get("by_model_task") or {}) if qctrl_calib else {}
    qctrl_pairs_ok = bool(models)
    for fam in models:
        for ds in ("coverageqa", "infinity_chat100"):
            ent = bymt_cal.get(f"{fam}/{ds}")
            if not isinstance(ent, dict) or int(ent.get("n_states", 0)) <= 0:
                qctrl_pairs_ok = False
                continue
            t_kl = float(ent.get("target_kl", float("nan")))
            a_kl = float(ent.get("achieved_kl", float("nan")))
            t_rb = float(ent.get("target_rbar", float("nan")))
            a_rb = float(ent.get("achieved_rbar", float("nan")))
            if not all(math.isfinite(x) for x in (t_kl, a_kl, t_rb, a_rb)):
                qctrl_pairs_ok = False
                continue
            kl_ok = abs(a_kl - t_kl) <= max(0.10 * abs(t_kl), 0.001)
            rb_ok = abs(a_rb - t_rb) <= max(0.10 * abs(t_rb), 1e-5)
            if not (kl_ok and rb_ok and bool(ent.get("matching_pass", False))):
                qctrl_pairs_ok = False
    all_qctrl_matching_pass = bool(
        f0_ok
        and qctrl_calib
        and bool(qctrl_calib.get("all_model_task_matching_pass", False))
        and qctrl_pairs_ok
    )

    # 2. Audit and score F2 forks
    f2_ok, f2_reason = validate_f2_complete(
        results_root,
        root=root,
        models=models,
        seed=303,
        k_draws=8,
        expected_config_hash=expected_v2_hash,
        require_non_smoke=True,
    )
    f2_scored_by_model: dict[str, Any] = {}
    f2_dir = results_root / "f2_forks"
    for fam in models:
        fp = f2_dir / f"{fam}_covqa_v2_s303_forks.json"
        if fp.exists():
            f_obj = json.loads(fp.read_text(encoding="utf-8"))
            if int(f_obj.get("uncertified_probe_steps", 0)) > 0 or int(f_obj.get("uncertified_arm_a_steps", 0)) > 0:
                any_uncertified = True
                uncertified_sources.append(f"f2:{fam}")
            sc = score_rcd_v2_forks(f_obj, covqa_meta)
            f2_scored_by_model[fam] = sc

    # 3. Validate rollout cells (88 main + 48 ablation)
    main_tasks = build_rcd_v2_tasks(
        root=root,
        out_root=results_root,
        stage="dev_main",
        models=models,
        seeds=seeds,
        require_qctrl_calib=False,
        protocol_path=protocol_path,
        models_dir=models_dir,
    )
    if l4_qctrl_s202 and 202 in seeds:
        l4_tasks = build_rcd_v2_tasks(
            root=root, out_root=results_root, stage="dev_qctrl",
            models=models, seeds=(202,), require_qctrl_calib=False,
            protocol_path=protocol_path, models_dir=models_dir,
            batch_size_qa=2, batch_size_open=2,
        )
        replacements = {t["label"]: t for t in l4_tasks}
        main_tasks = [replacements.get(t["label"], t) for t in main_tasks]
    ablation_tasks = build_rcd_v2_tasks(
        root=root,
        out_root=results_root,
        stage="dev_ablation",
        models=models,
        seeds=seeds,
        require_qctrl_calib=False,
        protocol_path=protocol_path,
        models_dir=models_dir,
    )

    def _validate_task_list(tlist: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], list[str]]:
        valid_tasks: list[dict[str, Any]] = []
        missing_labels: list[str] = []
        invalid_labels: list[str] = []
        for t in tlist:
            od = Path(t["out_dir"])
            if not (od / "predictions.jsonl").exists():
                missing_labels.append(t["label"])
                continue
            exp_cfg = dict(t["expected_cfg"])
            if skip_model_path_match and (od / "run_meta.json").exists():
                rm_actual = _safe_read_json(od / "run_meta.json")
                exp_cfg_cmp = dict(exp_cfg)
                if "model" in rm_actual:
                    recomp_payload = dict(exp_cfg["config_payload"])
                    recomp_payload["model"] = rm_actual["model"]
                    exp_cfg_cmp["model"] = rm_actual["model"]
                    exp_cfg_cmp["config_payload"] = recomp_payload
                    exp_cfg_cmp["config_hash"] = compute_run_config_hash(recomp_payload)
                exp_cfg_cmp.pop("execution_manifest", None)
            else:
                exp_cfg_cmp = exp_cfg
            # Check stage2 telemetry for uncertified steps regardless
            s2_p = od / "stage2_telemetry.json"
            if s2_p.exists():
                s2 = _safe_read_json(s2_p)
                if s2.get("telemetry_type") == "rcd_v2" and int(s2.get("rcd_v2_uncertified_steps", 0)) > 0:
                    nonlocal any_uncertified
                    any_uncertified = True
                    uncertified_sources.append(f"rollout:{t['label']}:{s2.get('rcd_v2_uncertified_steps')}")
            ok, reason = validate_v2_task_complete(
                od, t["expected_ids"], expected_cfg=exp_cfg_cmp, k_draws=8
            )
            if ok:
                valid_tasks.append(t)
            else:
                invalid_labels.append(f"{t['label']}({reason})")
        return valid_tasks, missing_labels, invalid_labels

    valid_main, missing_main, invalid_main = _validate_task_list(main_tasks)
    valid_ablation, missing_ablation, invalid_ablation = _validate_task_list(ablation_tasks)

    # 4. Score all valid/present rollout cells
    cov_scores: dict[tuple[str, str, int], dict[str, Any]] = {}
    inf_scores: dict[tuple[str, str, int], dict[str, Any]] = {}
    short_scores: dict[tuple[str, str, int], dict[str, Any]] = {}

    need_bge = any(t["dataset"] == "infinity_chat100" for t in valid_main + valid_ablation)
    encode_bge = None
    bge_mdl = None
    if need_bge:
        if embedder_mode == "hash_mock":
            encode_bge = _make_hash_mock_embedder()
        else:
            encode_bge, bge_mdl = _load_bge_embedder_offline_first(
                root, "cuda" if torch.cuda.is_available() else "cpu"
            )

    for t in valid_main + valid_ablation:
        key = (t["family"], t["arm"], int(t["seed"]))
        od = Path(t["out_dir"])
        if t["dataset"] == "coverageqa":
            cov_scores[key] = _score_covqa_cell_unrounded(od, cov_qids, covqa_meta, k=8)
        elif t["dataset"] == "infinity_chat100":
            inf_scores[key] = _score_infchat_cell_unrounded(od, inf_qids, encode_bge, k=8)
        elif t["dataset"] == "short_suite":
            short_scores[key] = _score_short_cell_unrounded(od, short_qids, short_meta, k=8)

    if bge_mdl is not None:
        del bge_mdl
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 5. Per-model arm summaries & pairwise contrasts
    all_arms = DEV_MAIN_ALL_ARMS + DEV_ABLATION_ALL_ARMS
    arm_summaries: dict[str, dict[str, Any]] = {}
    for fam in models:
        arm_summaries[fam] = {}
        for arm in all_arms:
            cov_by_sd = {sd: cov_scores[(fam, arm, sd)] for sd in seeds if (fam, arm, sd) in cov_scores}
            inf_by_sd = {sd: inf_scores[(fam, arm, sd)] for sd in seeds if (fam, arm, sd) in inf_scores}
            sh_by_sd = {sd: short_scores[(fam, arm, sd)] for sd in seeds if (fam, arm, sd) in short_scores}
            if cov_by_sd or inf_by_sd or sh_by_sd:
                arm_summaries[fam][arm] = {
                    "covqa": _summarize_single_arm_covqa(cov_by_sd, cov_qids, seeds) if cov_by_sd else {"complete": False},
                    "infchat": _summarize_single_arm_infchat(inf_by_sd, inf_qids, seeds) if inf_by_sd else {"complete": False},
                    "short24": _summarize_single_arm_short(sh_by_sd, short_qids, seeds) if sh_by_sd else {"complete": False},
                }

    # Contrasts of rcd_v2 against all references
    cov_contrasts: dict[str, dict[str, Any]] = {fam: {} for fam in models}
    inf_contrasts: dict[str, dict[str, Any]] = {fam: {} for fam in models}
    for fam in models:
        cov_v2 = {sd: cov_scores[(fam, "rcd_v2", sd)] for sd in seeds if (fam, "rcd_v2", sd) in cov_scores}
        inf_v2 = {sd: inf_scores[(fam, "rcd_v2", sd)] for sd in seeds if (fam, "rcd_v2", sd) in inf_scores}
        for ref_arm in all_arms:
            if ref_arm == "rcd_v2":
                continue
            cov_r = {sd: cov_scores[(fam, ref_arm, sd)] for sd in seeds if (fam, ref_arm, sd) in cov_scores}
            if len(cov_v2) == len(seeds) and len(cov_r) == len(seeds):
                cov_contrasts[fam][ref_arm] = _contrast_covqa_pair(cov_v2, cov_r, cov_qids, seeds)
            inf_r = {sd: inf_scores[(fam, ref_arm, sd)] for sd in seeds if (fam, ref_arm, sd) in inf_scores}
            if len(inf_v2) == len(seeds) and len(inf_r) == len(seeds):
                inf_contrasts[fam][ref_arm] = _contrast_infchat_pair(inf_v2, inf_r, inf_qids, seeds)

    # 6. Rollout self-generated matching check (Q_ctrl_v2 vs rcd_v2 overall + by phase)
    rollout_qctrl_matching: dict[str, Any] = {}
    for fam in models:
        for ds_tag_name, s_map in (("coverageqa", cov_scores), ("infinity_chat100", inf_scores)):
            if all((fam, "rcd_v2", sd) in s_map and (fam, "q_ctrl_v2", sd) in s_map for sd in seeds):
                v2_kl = float(np.mean([s_map[(fam, "rcd_v2", sd)]["diag"].get("rcd_v2_mean_kl_vs_cp", 0.0) for sd in seeds]))
                qc_kl = float(np.mean([
                    (
                        s_map[(fam, "q_ctrl_v2", sd)]["diag"].get("rcd_mean_kl_vs_cp")
                        if s_map[(fam, "q_ctrl_v2", sd)]["diag"].get("rcd_mean_kl_vs_cp") is not None
                        else 0.0
                    )
                    for sd in seeds
                ]))
                v2_r = float(np.mean([s_map[(fam, "rcd_v2", sd)]["diag"].get("rcd_v2_mean_exp_rbar", 0.0) for sd in seeds]))
                qc_r = float(np.mean([s_map[(fam, "q_ctrl_v2", sd)]["diag"].get("expected_r", 0.0) for sd in seeds]))
                by_ph: dict[str, Any] = {}
                for ph in ("early", "mid", "late"):
                    v2_ph_kl = float(np.mean([
                        ((s_map[(fam, "rcd_v2", sd)]["diag"]["by_phase"].get(ph) or {}).get("rcd_v2_mean_kl_vs_cp", 0.0))
                        for sd in seeds
                    ]))
                    qc_ph_kl = float(np.mean([
                        ((s_map[(fam, "q_ctrl_v2", sd)]["diag"]["by_phase"].get(ph) or {}).get("rcd_mean_kl_vs_cp", 0.0))
                        for sd in seeds
                    ]))
                    v2_ph_r = float(np.mean([
                        ((s_map[(fam, "rcd_v2", sd)]["diag"]["by_phase"].get(ph) or {}).get("expected_r", 0.0))
                        for sd in seeds
                    ]))
                    qc_ph_r = float(np.mean([
                        ((s_map[(fam, "q_ctrl_v2", sd)]["diag"]["by_phase"].get(ph) or {}).get("expected_r", 0.0))
                        for sd in seeds
                    ]))
                    by_ph[ph] = {
                        "v2_kl_vs_cp": v2_ph_kl,
                        "qctrl_kl_vs_cp": qc_ph_kl,
                        "diff_kl": qc_ph_kl - v2_ph_kl,
                        "v2_exp_r": v2_ph_r,
                        "qctrl_exp_r": qc_ph_r,
                        "diff_exp_r": qc_ph_r - v2_ph_r,
                    }
                rollout_qctrl_matching[f"{fam}/{ds_tag_name}"] = {
                    "v2_mean_kl_vs_cp": v2_kl,
                    "qctrl_mean_kl_vs_cp": qc_kl,
                    "diff_kl": qc_kl - v2_kl,
                    "v2_mean_exp_r": v2_r,
                    "qctrl_mean_exp_r": qc_r,
                    "diff_exp_r": qc_r - v2_r,
                    "by_phase": by_ph,
                }

    # 7. Preliminary completeness (augmented below once A & B endpoints are verified finite/defined)
    base_complete = (
        leakage["clean_zero_leakage"]
        and not any_uncertified
        and f0_ok
        and f2_ok
        and len(missing_main) == 0
        and len(invalid_main) == 0
    )

    # 8. Decision A (2-test Family A Holm on Dream & LLaDA InfChat SVP vs M3)
    dec_a_by_model: dict[str, Any] = {}
    fam_a_p_raw: list[float] = []
    fam_a_models: list[str] = []
    for fam in models:
        c_det_inf = inf_contrasts[fam].get("b0_det")
        c_m3_inf = inf_contrasts[fam].get("b2_m3_rac318")
        c_det_cov = cov_contrasts[fam].get("b0_det")
        s_v2_inf = arm_summaries.get(fam, {}).get("rcd_v2", {}).get("infchat", {})
        s_v2_sh = arm_summaries.get(fam, {}).get("rcd_v2", {}).get("short24", {})
        ready_a = bool(
            c_det_inf and c_m3_inf and c_det_cov
            and s_v2_inf.get("complete") and s_v2_sh.get("complete")
        )
        if not ready_a:
            dec_a_by_model[fam] = {"complete": False}
            continue
        fam_a_p_raw.append(float(c_m3_inf["delta_svp_p"]))
        fam_a_models.append(fam)
        rep4_inf = float(s_v2_inf["rep4"]["mean"])
        sh_comp = float(s_v2_sh["compliance"]["mean"])
        sh_rep4 = float(s_v2_sh["rep4"]["mean"])
        a1 = (c_det_inf["delta_svp_mean"] > 0.0) and (c_det_inf["delta_distinct_k_greedy_mean"] > 0.0)
        a3 = (c_det_cov["delta_recall_mean"] > 0.0) and bool(c_det_cov["ni_pass_ci"])
        a4 = (sh_comp >= 0.85) and (rep4_inf < 0.02) and (sh_rep4 < 0.02)
        dec_a_by_model[fam] = {
            "complete": True,
            "a1_inf_vs_det_pass": bool(a1),
            "inf_delta_svp_vs_det": c_det_inf["delta_svp_mean"],
            "inf_delta_distinct_k_greedy_vs_det": c_det_inf["delta_distinct_k_greedy_mean"],
            "inf_delta_distinct_k_cc_vs_det": c_det_inf["delta_distinct_k_cc_mean"],
            "inf_delta_svp_vs_m3": c_m3_inf["delta_svp_mean"],
            "inf_p_svp_vs_m3_raw": c_m3_inf["delta_svp_p"],
            "a3_cov_vs_det_pass": bool(a3),
            "cov_delta_recall_vs_det": c_det_cov["delta_recall_mean"],
            "cov_delta_acc_ci95_vs_det": c_det_cov["delta_acc_ci95"],
            "a4_quality_pass": bool(a4),
            "short24_compliance": sh_comp,
            "infchat_rep4": rep4_inf,
            "short24_rep4": sh_rep4,
        }

    if len(fam_a_p_raw) == len(models) and fam_a_p_raw:
        p_holm_a = holm_bonferroni(fam_a_p_raw)
        for fam, ph in zip(fam_a_models, p_holm_a):
            da = dec_a_by_model[fam]
            da["inf_p_svp_vs_m3_holm"] = float(ph)
            a2 = (da["inf_delta_svp_vs_m3"] > 0.0) and (float(ph) < 0.05)
            da["a2_inf_vs_m3_pass"] = bool(a2)
            da["all_a_pass"] = bool(da["a1_inf_vs_det_pass"] and a2 and da["a3_cov_vs_det_pass"] and da["a4_quality_pass"])

    decision_a = {
        "family_a_n_tests": len(models),
        "by_model": dec_a_by_model,
        "all_models_a_pass": bool(models) and all(dec_a_by_model.get(m, {}).get("all_a_pass", False) for m in models),
    }

    # 9. Decision B (10-test Family B Holm + NI accuracy + Q_ctrl matching gate)
    family_b_tests: list[dict[str, Any]] = []
    for fam in models:
        for ref_arm in ("a2_cp15_risk18", "q_ctrl_v2"):
            c = cov_contrasts[fam].get(ref_arm)
            family_b_tests.append({
                "id": f"B1_rollout_{fam}_covqa_vs_{ref_arm}",
                "kind": "B1_rollout_equal_hit",
                "model": fam,
                "control": ref_arm,
                "present": c is not None,
                "effect": c["delta_equal_hit_mean"] if c else float("nan"),
                "ci95": c["delta_equal_hit_ci95"] if c else [float("nan"), float("nan")],
                "p_raw": c["delta_equal_hit_p"] if c else float("nan"),
                "ni_acc_pass": bool(c["ni_pass_ci"]) if c else False,
                "delta_acc_ci95": c["delta_acc_ci95"] if c else [float("nan"), float("nan")],
                "n_prompt_seeds_m_ge_2": c["n_prompt_seeds_m_ge_2"] if c else 0,
                "by_gold_support": c["by_gold_support"] if c else {},
            })
        for ref_arm in ("b2_m3_rac318", "q_ctrl_v2"):
            c = inf_contrasts[fam].get(ref_arm)
            family_b_tests.append({
                "id": f"B2_rollout_{fam}_infchat_vs_{ref_arm}",
                "kind": "B2_rollout_cond_dissim_common",
                "model": fam,
                "control": ref_arm,
                "present": c is not None,
                "effect": c["delta_cond_dissim_common_mean"] if c else float("nan"),
                "ci95": c["delta_cond_dissim_common_ci95"] if c else [float("nan"), float("nan")],
                "p_raw": c["delta_cond_dissim_common_p"] if c else float("nan"),
                "delta_svp": c["delta_svp_mean"] if c else float("nan"),
                "svp_decomp_yield": c["svp_decomp_yield"] if c else float("nan"),
                "svp_decomp_dissim": c["svp_decomp_dissim"] if c else float("nan"),
                "svp_decomp_outside": c["svp_decomp_outside_support"] if c else float("nan"),
                "n_prompt_seeds_common": c["n_prompt_seeds_common"] if c else 0,
                "n_prompt_seeds_excluded": c["n_prompt_seeds_excluded"] if c else 0,
            })
        f2sc = f2_scored_by_model.get(fam)
        family_b_tests.append({
            "id": f"B1_fork_{fam}_covqa_first_eligible",
            "kind": "B1_fork_equal_hit",
            "model": fam,
            "control": "p_one_step_coupled",
            "present": f2sc is not None,
            "effect": float(f2sc["equal_hit"]["delta_a_minus_b"]) if f2sc else float("nan"),
            "ci95": list(f2sc["equal_hit"]["ci95"]) if f2sc else [float("nan"), float("nan")],
            "p_raw": float(f2sc["equal_hit"]["p_value"]) if f2sc else float("nan"),
            "ni_acc_pass": bool(f2sc["accuracy"]["ni_pass_ci"]) if f2sc else False,
            "n_eligible_prompts": int(f2sc["n_eligible_prompts"]) if f2sc else 0,
            "n_prompts_m_ge_2": int(f2sc["n_prompts_m_ge_2"]) if f2sc else 0,
        })

    if all(t["present"] and math.isfinite(float(t["p_raw"])) for t in family_b_tests):
        p_holm_b = holm_bonferroni([float(t["p_raw"]) for t in family_b_tests])
        for t, ph in zip(family_b_tests, p_holm_b):
            t["p_holm"] = float(ph)
            t["holm_pos_pass"] = bool(float(t["effect"]) > 0.0 and float(ph) < 0.05)
    else:
        for t in family_b_tests:
            t["p_holm"] = float("nan")
            t["holm_pos_pass"] = False

    b1_ni_all_pass = all(
        bool(t.get("ni_acc_pass", False))
        for t in family_b_tests
        if t["kind"] == "B1_rollout_equal_hit"
    )
    b1_fork_ni_diag = all(
        bool(t.get("ni_acc_pass", False))
        for t in family_b_tests
        if t["kind"] == "B1_fork_equal_hit"
    )

    # P0.4: Verify all required Decision A and Family B endpoints are finite and supported
    missing_or_undefined_endpoints: list[str] = []
    for fam in models:
        da_m = dec_a_by_model.get(fam) or {}
        if not da_m.get("complete"):
            missing_or_undefined_endpoints.append(f"A:{fam}:incomplete")
        else:
            a_vals = [
                da_m.get("inf_delta_svp_vs_det"),
                da_m.get("inf_delta_svp_vs_m3"),
                da_m.get("inf_p_svp_vs_m3_raw"),
                da_m.get("inf_p_svp_vs_m3_holm"),
                da_m.get("cov_delta_recall_vs_det"),
                (da_m.get("cov_delta_acc_ci95_vs_det") or [float("nan")])[0],
            ]
            if not all(v is not None and math.isfinite(float(v)) for v in a_vals):
                missing_or_undefined_endpoints.append(f"A:{fam}:nonfinite")
        f2sc = f2_scored_by_model.get(fam)
        if f2sc and f2sc.get("incomplete_draw_prompts"):
            missing_or_undefined_endpoints.append(f"F2:{fam}:incomplete_draws")

    for t in family_b_tests:
        if not t.get("present"):
            missing_or_undefined_endpoints.append(f"{t['id']}:missing")
            continue
        ci = t.get("ci95") or [float("nan"), float("nan")]
        if not all(
            v is not None and math.isfinite(float(v))
            for v in (t.get("effect"), ci[0], ci[1], t.get("p_raw"), t.get("p_holm"))
        ):
            missing_or_undefined_endpoints.append(f"{t['id']}:nonfinite")
        elif t["kind"] == "B1_rollout_equal_hit":
            daci = t.get("delta_acc_ci95") or [float("nan"), float("nan")]
            if not all(v is not None and math.isfinite(float(v)) for v in daci) or int(t.get("n_prompt_seeds_m_ge_2", 0)) <= 0:
                missing_or_undefined_endpoints.append(f"{t['id']}:empty_support")
        elif t["kind"] == "B2_rollout_cond_dissim_common":
            if int(t.get("n_prompt_seeds_common", 0)) <= 0:
                missing_or_undefined_endpoints.append(f"{t['id']}:zero_common_support")
        elif t["kind"] == "B1_fork_equal_hit":
            if int(t.get("n_eligible_prompts", 0)) <= 0:
                missing_or_undefined_endpoints.append(f"{t['id']}:zero_eligible_prompts")

    required_endpoints_complete = len(missing_or_undefined_endpoints) == 0
    complete_main = bool(base_complete and required_endpoints_complete)

    b_strong_all_pass = (
        complete_main
        and all_qctrl_matching_pass
        and b1_ni_all_pass
        and all(t["holm_pos_pass"] for t in family_b_tests)
    )
    decision_b = {
        "family_b_n_tests": len(family_b_tests),
        "q_ctrl_f0_all_model_task_matching_pass": all_qctrl_matching_pass,
        "role_specificity_matching_eligible": bool(all_qctrl_matching_pass and complete_main),
        "identification_limitation_note": (
            None
            if all_qctrl_matching_pass
            else "One or more model x task Q_ctrl matching tolerances failed or missing; do NOT attribute B effects purely to role specificity."
        ),
        "b1_ni_accuracy_all_pass": b1_ni_all_pass,
        "b1_fork_ni_diagnostic_all_pass": b1_fork_ni_diag,
        "all_10_family_b_holm_pass": all(t["holm_pos_pass"] for t in family_b_tests),
        "strong_b_claim_pass": b_strong_all_pass,
        "tests": family_b_tests,
    }

    # 10. Decision C (Point ranking + separate 18-test Holm table)
    c_inf_refs = ("egi", "tlc10", "b1_pl15", "rcd05")
    c_cov_refs = ("egi", "tlc10", "b1_pl15", "b2_m3_rac318", "rcd05")
    family_c_tests: list[dict[str, Any]] = []
    for fam in models:
        for r_arm in c_inf_refs:
            ci = inf_contrasts[fam].get(r_arm)
            family_c_tests.append({
                "id": f"C1_{fam}_infchat_svp_vs_{r_arm}",
                "kind": "C1_infchat_svp",
                "model": fam,
                "baseline": r_arm,
                "present": ci is not None,
                "delta": ci["delta_svp_mean"] if ci else float("nan"),
                "ci95": ci["delta_svp_ci95"] if ci else [float("nan"), float("nan")],
                "p_raw": ci["delta_svp_p"] if ci else float("nan"),
            })
        for r_arm in c_cov_refs:
            cc = cov_contrasts[fam].get(r_arm)
            family_c_tests.append({
                "id": f"C2_{fam}_covqa_recall_vs_{r_arm}",
                "kind": "C2_covqa_recall",
                "model": fam,
                "baseline": r_arm,
                "present": cc is not None,
                "delta": cc["delta_recall_mean"] if cc else float("nan"),
                "ci95": cc["delta_recall_ci95"] if cc else [float("nan"), float("nan")],
                "p_raw": cc["delta_recall_p"] if cc else float("nan"),
            })
    if all(t["present"] and math.isfinite(float(t["p_raw"])) for t in family_c_tests):
        p_holm_c = holm_bonferroni([float(t["p_raw"]) for t in family_c_tests])
        for t, ph in zip(family_c_tests, p_holm_c):
            t["p_holm_18"] = float(ph)
            t["holm_pos_pass"] = bool(float(t["delta"]) > 0.0 and float(ph) < 0.05)
    else:
        for t in family_c_tests:
            t["p_holm_18"] = float("nan")
            t["holm_pos_pass"] = False

    c1_point_pass = all(t["present"] and float(t["delta"]) > 0.0 for t in family_c_tests if t["kind"] == "C1_infchat_svp")
    c2_point_pass = (
        all(t["present"] and float(t["delta"]) > 0.0 for t in family_c_tests if t["kind"] == "C2_covqa_recall")
        and all(dec_a_by_model.get(m, {}).get("a3_cov_vs_det_pass", False) for m in models)
    )
    decision_c = {
        "c1_point_beats_all": bool(c1_point_pass),
        "c2_point_beats_all_and_a3": bool(c2_point_pass),
        "c_point_all_pass": bool(c1_point_pass and c2_point_pass),
        "c_18test_holm_all_pass": all(t["holm_pos_pass"] for t in family_c_tests),
        "family_c_18_tests": family_c_tests,
    }

    # 11. Ablations & 2x2 Exposure Interaction
    interactions_2x2 = _compute_2x2_interactions(
        models=models, seeds=seeds, cov_scores=cov_scores, inf_scores=inf_scores,
        cov_qids=cov_qids, inf_qids=inf_qids,
    )
    ablation_summary: dict[str, Any] = {}
    for fam in models:
        ab_rows: dict[str, Any] = {}
        for arm in ("rcd_v2", *DEV_ABLATION_ALL_ARMS):
            if arm not in arm_summaries[fam]:
                continue
            row: dict[str, Any] = {}
            c_inf = arm_summaries[fam][arm]["infchat"]
            c_cov = arm_summaries[fam][arm]["covqa"]
            if c_inf.get("complete"):
                row["inf_svp"] = float(c_inf["svp"]["mean"])
                row["inf_p_both"] = float(c_inf["p_both_valid"]["mean"])
                row["inf_cond_dissim"] = float(c_inf["cond_dissim"]["mean"])
                row["inf_dk_greedy"] = float(c_inf["distinct_k_greedy"]["mean"])
                row["inf_traj_act_rate"] = float(np.mean([d.get("rcd_v2_traj_activation_rate") or 0.0 for d in c_inf["diags"].values()]))
                row["inf_kl_vs_cp"] = float(np.mean([d.get("rcd_v2_mean_kl_vs_cp") or d.get("policy_kl_vs_q0") or 0.0 for d in c_inf["diags"].values()]))
                if fam in inf_contrasts and arm in inf_contrasts[fam]:
                    # Recall inf_contrasts stored rcd_v2 - arm
                    row["inf_delta_svp_v2_minus_arm"] = inf_contrasts[fam][arm]["delta_svp_mean"]
            if c_cov.get("complete"):
                row["cov_recall"] = float(c_cov["recall"]["mean"])
                row["cov_acc"] = float(c_cov["acc"]["mean"])
                row["cov_traj_act_rate"] = float(np.mean([d.get("rcd_v2_traj_activation_rate") or 0.0 for d in c_cov["diags"].values()]))
                row["cov_kl_vs_cp"] = float(np.mean([d.get("rcd_v2_mean_kl_vs_cp") or d.get("policy_kl_vs_q0") or 0.0 for d in c_cov["diags"].values()]))
            ab_rows[arm] = row
        ablation_summary[fam] = ab_rows

    diagnostic_reasons: list[str] = []
    if l4_qctrl_s202:
        diagnostic_reasons.append("mixed_hardware_qctrl_s202_l4_batch2")
    if tuple(models) != ("dream", "llada"):
        diagnostic_reasons.append(f"non_prod_models:{list(models)}")
    if tuple(seeds) != (101, 202):
        diagnostic_reasons.append(f"non_prod_seeds:{list(seeds)}")
    if embedder_mode != "bge":
        diagnostic_reasons.append(f"embedder_mode:{embedder_mode}")
    if skip_model_path_match:
        diagnostic_reasons.append("skip_model_path_match")
    if len(main_tasks) != 88:
        diagnostic_reasons.append(f"main_expected={len(main_tasks)}!=88")
    if len(family_b_tests) != 10:
        diagnostic_reasons.append(f"family_b_n_tests={len(family_b_tests)}!=10")
    if len(family_c_tests) != 18:
        diagnostic_reasons.append(f"family_c_n_tests={len(family_c_tests)}!=18")
    is_production_scope = len(diagnostic_reasons) == 0

    if not is_production_scope:
        decision_a["all_models_a_pass"] = False
        decision_b["role_specificity_matching_eligible"] = False
        decision_b["strong_b_claim_pass"] = False
        decision_c["c_point_all_pass"] = False
        decision_c["c_18test_holm_all_pass"] = False
        process_status = "DIAGNOSTIC_ONLY"
    elif complete_main:
        process_status = "COMPLETED"
    else:
        process_status = "INCOMPLETE"

    if not leakage["clean_zero_leakage"]:
        exit_code = 2
    elif any_uncertified or not complete_main:
        exit_code = 3
    elif not is_production_scope:
        exit_code = 4
    else:
        exit_code = 0

    return {
        "rcd_v2_version": "0.1",
        "rcd_v2_config_hash": expected_v2_hash,
        "process_status": process_status,
        "production_verdict_allowed": bool(is_production_scope and complete_main),
        "is_production_scope": bool(is_production_scope),
        "diagnostic_reasons": diagnostic_reasons,
        "archive_mode": bool(archive_mode),
        "exit_code_strict": exit_code,
        "zero_test_leakage": leakage,
        "completeness": {
            "main_expected": len(main_tasks),
            "main_valid": len(valid_main),
            "main_missing": missing_main,
            "main_invalid": invalid_main,
            "ablation_expected": len(ablation_tasks),
            "ablation_valid": len(valid_ablation),
            "ablation_missing": missing_ablation,
            "ablation_invalid": invalid_ablation,
            "f0_complete": f0_ok,
            "f0_reason": f0_reason,
            "f2_complete": f2_ok,
            "f2_reason": f2_reason,
            "required_endpoints_complete": required_endpoints_complete,
            "missing_or_undefined_endpoints": missing_or_undefined_endpoints,
            "any_uncertified_steps": any_uncertified,
            "uncertified_sources": uncertified_sources,
        },
        "f0_summary": {
            "files": sorted(f0_reports.keys()),
            "q_ctrl_calibration": qctrl_calib,
            "rollout_qctrl_matching": rollout_qctrl_matching,
            "reports": {
                k: {
                    "n_row_steps_det_pl15": v.get("n_row_steps_det_pl15"),
                    "n_row_steps_p_prefix": v.get("n_row_steps_p_prefix"),
                    "uncertified_steps": v.get("uncertified_steps"),
                    "det_pl15_traj_act_rate": (v.get("det_pl15_diagnostics") or {}).get("traj_activation_rate"),
                    "det_pl15_mean_first_act_step": (v.get("det_pl15_diagnostics") or {}).get("mean_first_act_step"),
                    "det_pl15_active_means": (v.get("det_pl15_diagnostics") or {}).get("active_means"),
                    "det_pl15_active_binding_rates": (v.get("det_pl15_diagnostics") or {}).get("active_binding_rates"),
                    "p_prefix_traj_act_rate": (v.get("p_prefix_theorem4") or {}).get("traj_activation_rate"),
                    "p_prefix_mean_first_act_tv_all_traj": (v.get("p_prefix_theorem4") or {}).get("mean_first_act_tv_all_traj"),
                }
                for k, v in f0_reports.items()
            },
        },
        "f2_summary": {
            fam: {k: v for k, v in sc.items() if k != "per_prompt"}
            for fam, sc in f2_scored_by_model.items()
        },
        "arm_summaries": arm_summaries,
        "contrasts_v2_minus_ref": {"covqa": cov_contrasts, "infchat": inf_contrasts},
        "decisions": {
            "A": decision_a,
            "B": decision_b,
            "C": decision_c,
        },
        "ablations": {
            "summary": ablation_summary,
            "interactions_2x2": interactions_2x2,
        },
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    leak = payload["zero_test_leakage"]
    comp = payload["completeness"]
    lines = [
        "# RCD v2 (DEV 0.1) Fail-Closed Evaluation Report",
        "",
        f"- **Process Status:** `{payload['process_status']}` (`production_verdict_allowed={payload.get('production_verdict_allowed', False)}`, `main={comp['main_valid']}/{comp['main_expected']}`, `ablation={comp['ablation_valid']}/{comp['ablation_expected']}`, `f0={comp['f0_complete']}`, `f2={comp['f2_complete']}`, `endpoints={comp.get('required_endpoints_complete', False)}`, `any_uncertified={comp['any_uncertified_steps']}`)",
        f"- **Zero-Leakage DEV Audit:** `clean_zero_leakage={leak['clean_zero_leakage']}` (`non_dev_touched={leak['non_dev_ids_touched']}`, `sealed_short_file_opened={leak['sealed_short_file_opened']}`, `unexpected={leak['unexpected_count']}`, `flagged_splits={len(leak['flagged_meta_splits'])}`)",
        f"- **RCD v2 Config Hash:** `{payload['rcd_v2_config_hash']}`",
        "",
    ]
    if payload.get("diagnostic_reasons"):
        lines.append(f"- **DIAGNOSTIC_ONLY Scope Restrictions:** `{payload['diagnostic_reasons']}`")
        lines.append("")

    if comp["main_missing"] or comp["main_invalid"] or comp["uncertified_sources"] or comp.get("missing_or_undefined_endpoints"):
        lines.extend(["## 0. Incomplete / Invalid / Uncertified Audit", ""])
        if comp["main_missing"]:
            lines.append(f"- **Missing Main Cells ({len(comp['main_missing'])}):** `{comp['main_missing'][:15]}`")
        if comp["main_invalid"]:
            lines.append(f"- **Invalid Main Cells ({len(comp['main_invalid'])}):** `{comp['main_invalid'][:15]}`")
        if comp.get("missing_or_undefined_endpoints"):
            lines.append(f"- **Missing / Undefined Endpoints:** `{comp['missing_or_undefined_endpoints'][:20]}`")
        if comp["uncertified_sources"]:
            lines.append(f"- **Uncertified Step Sources:** `{comp['uncertified_sources']}`")
        lines.append("")

    # F0 & Q_ctrl
    f0 = payload["f0_summary"]
    lines.extend(["## 1. F0 Replay & Per-Model × Task Q_ctrl Matching Audit", ""])
    qc = f0.get("q_ctrl_calibration") or {}
    bymt = qc.get("by_model_task") or {}
    if bymt:
        lines.append("| Model / Task | `tau'` | `lam'` | `target_kl` | `ach_kl` | `err_kl` (`pass`) | `target_rbar` | `ach_rbar` | `err_rbar` (`pass`) | `residual_rexact` | `matching_pass` |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- | ---: | :---: |")
        for k, v in sorted(bymt.items()):
            lines.append(
                f"| `{k}` | {v['tau_prime']:.4f} | {v['lam_prime']:.4f} | {v['target_kl']:.5f} | {v['achieved_kl']:.5f} | "
                f"{v['residual_kl']:+.5f} ({v['kl_pass']}) | {v['target_rbar']:.6f} | {v['achieved_rbar']:.6f} | "
                f"{v['residual_rbar']:+.6f} ({v['rbar_pass']}) | {v['residual_rexact']:+.6f} | `{v['matching_pass']}` |"
            )
        lines.append("")

    # F2
    f2s = payload.get("f2_summary") or {}
    if f2s:
        lines.extend(["## 2. F2 Coupled Continuation Forks (`CoverageQA DEV, seed=303`)", ""])
        lines.append("| Model | Eligible | `m >= 2` | `ΔU(m)` `[95% CI]` (`p`) | `ΔAcc` `[95% CI]` (`NI`) | Subset Chg | Text Chg | Group Chg (both valid) | Neg Ctrl Exact |")
        lines.append("| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :---: |")
        for fam, sc in f2s.items():
            eh = sc["equal_hit"]
            ac = sc["accuracy"]
            cr = sc["change_rates"]
            lines.append(
                f"| `{fam}` | {sc['n_eligible_prompts']}/{sc['n_prompts_total']} | {sc['n_prompts_m_ge_2']} | "
                f"{_fmt_num(eh['delta_a_minus_b'], '+.4f')} `[{_fmt_num(eh['ci95'][0], '+.4f')}, {_fmt_num(eh['ci95'][1], '+.4f')}]` (`{_fmt_num(eh['p_value'], '.4f')}`) | "
                f"{_fmt_num(ac['delta_a_minus_b'], '+.4f')} `[{_fmt_num(ac['ci95'][0], '+.4f')}, {_fmt_num(ac['ci95'][1], '+.4f')}]` (`{ac['ni_pass_ci']}`) | "
                f"{_fmt_num(cr['subset_change_rate'], '.3f')} | {_fmt_num(cr['text_change_rate'], '.3f')} | {_fmt_num(cr['group_change_rate_given_both_valid'], '.3f')} | "
                f"`{sc['negative_control']['all_exact_match']}` |"
            )
        lines.append("")

    # Per-model main arm table (metrics, NFE, VRAM, wall_sec, activation rate)
    lines.extend(["## 2b. Per-Model Main Arm Summary (InfChat / CoverageQA / Short24 / Resources)", ""])
    lines.append("| Model / Arm | Inf SVP | `P(both)` | `Cond Dissim` | `Distinct-K` (G/CC) | Cov Recall@8 | Cov Acc | Short24 | NFE (Inf) | VRAM GB | Wall s (Inf) | v2 Act Rate |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for fam, arms_map in (payload.get("arm_summaries") or {}).items():
        for arm in DEV_MAIN_ALL_ARMS:
            ent = arms_map.get(arm)
            if not ent:
                continue
            ci = ent.get("infchat") or {}
            cc = ent.get("covqa") or {}
            cs = ent.get("short24") or {}
            svp_s = f"{ci['svp']['mean']:.4f}" if ci.get("complete") else "—"
            pb_s = f"{ci['p_both_valid']['mean']:.4f}" if ci.get("complete") else "—"
            cd_s = f"{ci['cond_dissim']['mean']:.4f}" if ci.get("complete") else "—"
            dk_s = f"{ci['distinct_k_greedy']['mean']:.2f}/{ci['distinct_k_cc']['mean']:.2f}" if ci.get("complete") else "—"
            rec_s = f"{cc['recall']['mean']*100:.2f}%" if cc.get("complete") else "—"
            acc_s = f"{cc['acc']['mean']*100:.2f}%" if cc.get("complete") else "—"
            sh_s = f"{cs['compliance']['mean']:.4f}" if cs.get("complete") else "—"
            diags = list((ci.get("diags") or {}).values()) or list((cc.get("diags") or {}).values())
            nfe_vals = [float(d["mean_nfe"]) for d in diags if d.get("mean_nfe") is not None]
            vram_vals = [float(d["peak_vram_gb"]) for d in diags if d.get("peak_vram_gb") is not None]
            wall_vals = [float(d["wall_sec"]) for d in diags if d.get("wall_sec") is not None]
            act_vals = [float(d["rcd_v2_traj_activation_rate"]) for d in diags if d.get("rcd_v2_traj_activation_rate") is not None]
            nfe_s = f"{np.mean(nfe_vals):.1f}" if nfe_vals else "—"
            vram_s = f"{np.max(vram_vals):.2f}" if vram_vals else "—"
            wall_s = f"{np.mean(wall_vals):.1f}" if wall_vals else "—"
            act_s = f"{np.mean(act_vals):.3f}" if act_vals else "—"
            lines.append(
                f"| `{fam}/{arm}` | {svp_s} | {pb_s} | {cd_s} | {dk_s} | {rec_s} | {acc_s} | {sh_s} | {nfe_s} | {vram_s} | {wall_s} | {act_s} |"
            )
    lines.append("")

    # Decision A
    da = payload["decisions"]["A"]
    lines.extend([f"## 3. Decision A · Incumbent Replacement (`all_models_a_pass={da['all_models_a_pass']}`)", ""])
    lines.append("| Model | Inf `ΔSVP` vs Det | `ΔDistinct-K` (Greedy / CC) | Inf `ΔSVP` vs M3 (`p_holm`) | Cov `ΔRecall@8` vs Det | Cov `ΔAcc CI_low` | Short24 Comp | Inf / Short `Rep4` | A Pass |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for fam, row in da["by_model"].items():
        if not row.get("complete"):
            lines.append(f"| `{fam}` | INCOMPLETE | — | — | — | — | — | — | `False` |")
            continue
        lines.append(
            f"| `{fam}` | {row['inf_delta_svp_vs_det']:+.4f} | {row['inf_delta_distinct_k_greedy_vs_det']:+.3f} / {row['inf_delta_distinct_k_cc_vs_det']:+.3f} | "
            f"{row['inf_delta_svp_vs_m3']:+.4f} (`{row.get('inf_p_svp_vs_m3_holm', float('nan')):.4f}`) | "
            f"{row['cov_delta_recall_vs_det']:+.5f} | {row['cov_delta_acc_ci95_vs_det'][0]:+.4f} | "
            f"{row['short24_compliance']:.4f} | {row['infchat_rep4']:.4f} / {row['short24_rep4']:.4f} | `{row.get('all_a_pass', False)}` |"
        )
    lines.append("")

    # Decision B
    db = payload["decisions"]["B"]
    lines.extend([
        f"## 4. Decision B · Mechanism Proof (Family B {db['family_b_n_tests']} Holm Tests, `strong_b_claim_pass={db['strong_b_claim_pass']}`)",
        "",
        f"- `q_ctrl_f0_all_model_task_matching_pass={db['q_ctrl_f0_all_model_task_matching_pass']}` (`role_specificity_matching_eligible={db.get('role_specificity_matching_eligible', False)}`)",
        f"- `b1_ni_accuracy_all_pass={db['b1_ni_accuracy_all_pass']}`, `b1_fork_ni_diagnostic_all_pass={db.get('b1_fork_ni_diagnostic_all_pass', False)}`, `all_10_family_b_holm_pass={db['all_10_family_b_holm_pass']}`",
    ])
    if db.get("identification_limitation_note"):
        lines.append(f"- **LIMITATION:** {db['identification_limitation_note']}")
    lines.append("")
    lines.append("| Test ID | Effect | `95% CI` | `p_raw` | `p_holm` | `Holm Pass` | Notes |")
    lines.append("| :--- | ---: | :--- | ---: | ---: | :---: | :--- |")
    for t in db["tests"]:
        note = (
            f"m>=2={t['n_prompt_seeds_m_ge_2']}, NI_acc={t['ni_acc_pass']}"
            if t["kind"].startswith("B1_rollout")
            else (
                f"common={t['n_prompt_seeds_common']}, excl={t['n_prompt_seeds_excluded']}, dSVP={_fmt_num(t['delta_svp'], '+.4f')} (y={_fmt_num(t['svp_decomp_yield'], '+.4f')}, d={_fmt_num(t['svp_decomp_dissim'], '+.4f')}, out={_fmt_num(t['svp_decomp_outside'], '+.4f')})"
                if t["kind"] == "B2_rollout_cond_dissim_common"
                else f"elig={t['n_eligible_prompts']}, m>=2={t['n_prompts_m_ge_2']}, NI_acc_diag={t['ni_acc_pass']}"
            )
        )
        lines.append(
            f"| `{t['id']}` | {_fmt_num(t['effect'], '+.4f')} | `[{_fmt_num(t['ci95'][0], '+.4f')}, {_fmt_num(t['ci95'][1], '+.4f')}]` | {_fmt_num(t['p_raw'], '.4f')} | {_fmt_num(t['p_holm'], '.4f')} | `{t['holm_pos_pass']}` | {note} |"
        )
    lines.append("")
    # Gold-support strata breakdown for B1 rollout controls
    strata_rows = [t for t in db["tests"] if t["kind"] == "B1_rollout_equal_hit" and t.get("by_gold_support")]
    if strata_rows:
        lines.append("### B1 Gold-Support Strata (`<=5 / 6-15 / >15`)")
        lines.append("")
        lines.append("| Contrast | `<=5` (`ΔRec`, `ΔAcc`, `ΔU`) | `6-15` (`ΔRec`, `ΔAcc`, `ΔU`) | `>15` (`ΔRec`, `ΔAcc`, `ΔU`) |")
        lines.append("| :--- | :--- | :--- | :--- |")
        for t in strata_rows:
            gs = t["by_gold_support"]
            s1 = gs.get("narrow_le5") or {}
            s2 = gs.get("medium_6_15") or {}
            s3 = gs.get("wide_gt15") or {}
            lines.append(
                f"| `{t['id']}` | "
                f"`n={s1.get('n_prompts', 0)}: {s1.get('delta_recall_mean', 0.0):+.4f}, {s1.get('delta_acc_mean', 0.0):+.4f}, {s1.get('delta_equal_hit_mean', 0.0):+.3f}` | "
                f"`n={s2.get('n_prompts', 0)}: {s2.get('delta_recall_mean', 0.0):+.4f}, {s2.get('delta_acc_mean', 0.0):+.4f}, {s2.get('delta_equal_hit_mean', 0.0):+.3f}` | "
                f"`n={s3.get('n_prompts', 0)}: {s3.get('delta_recall_mean', 0.0):+.4f}, {s3.get('delta_acc_mean', 0.0):+.4f}, {s3.get('delta_equal_hit_mean', 0.0):+.3f}` |"
            )
        lines.append("")

    # Decision C
    dc = payload["decisions"]["C"]
    lines.extend([
        f"## 5. Decision C · Competitive Ranking (`n={len(dc['family_c_18_tests'])}`, `c_point_all_pass={dc['c_point_all_pass']}`, `holm={dc['c_18test_holm_all_pass']}`)",
        "",
        f"| Contrast | Delta | `95% CI` | `p_raw` | `p_holm_{len(dc['family_c_18_tests'])}` |",
        "| :--- | ---: | :--- | ---: | ---: |",
    ])
    for t in dc["family_c_18_tests"]:
        lines.append(
            f"| `{t['id']}` | {_fmt_num(t['delta'], '+.5f')} | `[{_fmt_num(t['ci95'][0], '+.5f')}, {_fmt_num(t['ci95'][1], '+.5f')}]` | {_fmt_num(t['p_raw'], '.4f')} | {_fmt_num(t['p_holm_18'], '.4f')} |"
        )
    lines.append("")

    # Ablations & 2x2
    lines.extend(["## 6. Ablations & 2×2 Exposure Interaction", ""])
    ab_sum = (payload.get("ablations") or {}).get("summary") or {}
    if ab_sum:
        lines.append("| Model / Arm | Inf SVP | `P(both)` | `Cond Dissim` | Cov Recall@8 | Cov Acc | Inf Act Rate | Inf KL vs CP | Cov Act Rate |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for fam, ab_rows in ab_sum.items():
            for arm, r in ab_rows.items():
                isvp = f"{r['inf_svp']:.4f}" if "inf_svp" in r else "—"
                ipb = f"{r['inf_p_both']:.4f}" if "inf_p_both" in r else "—"
                icd = f"{r['inf_cond_dissim']:.4f}" if "inf_cond_dissim" in r else "—"
                crec = f"{r['cov_recall']*100:.2f}%" if "cov_recall" in r else "—"
                cacc = f"{r['cov_acc']*100:.2f}%" if "cov_acc" in r else "—"
                iact = f"{r['inf_traj_act_rate']:.3f}" if "inf_traj_act_rate" in r else "—"
                ikl = f"{r['inf_kl_vs_cp']:.4f}" if "inf_kl_vs_cp" in r else "—"
                cact = f"{r['cov_traj_act_rate']:.3f}" if "cov_traj_act_rate" in r else "—"
                lines.append(f"| `{fam}/{arm}` | {isvp} | {ipb} | {icd} | {crec} | {cacc} | {iact} | {ikl} | {cact} |")
        lines.append("")
    for fam, i2 in (payload["ablations"].get("interactions_2x2") or {}).items():
        if not i2.get("present"):
            continue
        ce = i2.get("covqa_equal_hit_m4") or {}
        ic = i2.get("infchat_cond_dissim_4way") or {}
        lines.append(
            f"- `{fam}` 2×2 interaction: CovQA `I_U(m4)={ce.get('interaction_mean', float('nan')):+.4f}` (`p={ce.get('p_value', float('nan')):.4f}`, `m4>=2={ce.get('n_prompt_seeds_m4_ge_2', 0)}`); "
            f"InfChat `I_cond_dissim={ic.get('interaction_mean', float('nan')):+.4f}` (`p={ic.get('p_value', float('nan')):.4f}`, `common={ic.get('n_prompt_seeds_common', 0)}`)"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results" / "rcd_v2_overnight" / "dev")
    parser.add_argument("--models", type=str, default="dream,llada")
    parser.add_argument("--seeds", type=str, default="101,202")
    parser.add_argument("--models-dir", type=Path, default=B200_DEFAULT_MODELS_DIR)
    parser.add_argument("--protocol", type=Path, default=None)
    parser.add_argument("--embedder-mode", choices=("bge", "hash_mock"), default="bge")
    parser.add_argument("--skip-model-path-match", action="store_true")
    parser.add_argument("--l4-qctrl-s202", action="store_true")
    parser.add_argument("--archive-mode", action="store_true", help="Verify F0 via f0_cache_manifest.json when .pt caches are excluded from compact bundle")
    parser.add_argument("--allow-incomplete", action="store_true", help="Exit 0 on intermediate snapshot if clean_zero_leakage and 0 uncertified steps")
    args = parser.parse_args()

    models = tuple(x.strip() for x in args.models.split(",") if x.strip())
    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())

    payload = analyze_rcd_v2_dev(
        root=ROOT,
        results_root=args.results_root,
        models=models,
        seeds=seeds,
        models_dir=args.models_dir,
        protocol_path=args.protocol,
        embedder_mode=args.embedder_mode,
        skip_model_path_match=args.skip_model_path_match,
        archive_mode=args.archive_mode,
        l4_qctrl_s202=args.l4_qctrl_s202,
    )

    args.results_root.mkdir(parents=True, exist_ok=True)
    out_json = args.results_root / "rcd_v2_dev_summary.json"
    out_md = args.results_root / "RCD_V2_DEV_REPORT.md"
    clean_payload = _sanitize_json_obj(payload)
    out_json.write_text(json.dumps(clean_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown_report(payload), encoding="utf-8")

    print(
        f"[ANALYZE RCD v2] status={payload['process_status']} clean_leakage={payload['zero_test_leakage']['clean_zero_leakage']} "
        f"main={payload['completeness']['main_valid']}/{payload['completeness']['main_expected']} "
        f"ablation={payload['completeness']['ablation_valid']}/{payload['completeness']['ablation_expected']} "
        f"uncertified={payload['completeness']['any_uncertified_steps']} -> {out_md}",
        flush=True,
    )

    if not payload["zero_test_leakage"]["clean_zero_leakage"]:
        raise SystemExit(2)
    if payload["completeness"]["any_uncertified_steps"]:
        raise SystemExit(3)
    if payload["process_status"] != "COMPLETED" and not args.allow_incomplete:
        raise SystemExit(payload["exit_code_strict"])


if __name__ == "__main__":
    main()
