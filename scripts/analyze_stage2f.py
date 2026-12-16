#!/usr/bin/env python3
"""Fail-closed Analyzer for Stage II-F (F0 Replay, F1 Screening + Q_ctrl, F2 Forks, F3 Guardrails).

Hard Governance:
- Never opens or reads sealed `data/short_test_30.jsonl`.
- Validates positive allowlists (`dev_touched`, `val_unseen`, `short_answer_suite.jsonl`) across the target
  `results_root` (`_audit_stage2f_zero_leakage`).
- F1 outputs screening metrics only; prospective Stage II-E amendment decisions apply strictly to frozen
  F3 primary confirmation and return `INCOMPLETE` unless every family, seed, comparator, and finite
  endpoint is present and Holm-corrected `p < 0.05`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_matched_temp_control import score_short_run
from scripts.analyze_phase2b1 import _short32_words
from scripts.analyze_phase2b2 import _inf_contrast
from scripts.analyze_stage1_premethod import (
    _analyze_gq_heterogeneity,
    _count_pos0_stop,
    _score_covqa_simple,
    _score_infchat_with_decomp,
    compute_prompt_matched_rarefaction_pair,
)
from src.data_utils import load_frozen_dataset
from src.metrics.h1_h2 import per_sample_fourgram_repeat
from src.metrics.knowledge import classify_open_outcome_symmetric
from src.metrics.stats import (
    bootstrap_ci,
    holm_bonferroni,
    paired_non_inferiority_ci,
    paired_permutation_test,
)


def _load_split_qids(root: Path, split_name: str) -> tuple[list[str], list[str]]:
    manifest = json.loads((root / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    splits = manifest["splits"]
    if split_name == "val_unseen":
        return list(splits["coverageqa"]["val_unseen"]), list(splits["infinity_chat100"]["val_unseen"])
    if split_name == "pilot":
        cov_keep = set(splits["coverageqa"]["dev_touched"])
        inf_keep = set(splits["infinity_chat100"]["dev_touched"])
        cov = [r["id"] for r in load_frozen_dataset("coverageqa", pilot_only=False, allowed_ids=cov_keep, allow_test_unseen=False)]
        inf = [r["id"] for r in load_frozen_dataset("infinity_chat100", pilot_only=False, allowed_ids=inf_keep, allow_test_unseen=False)]
        return cov, inf
    raise ValueError(f"Unsupported Stage II-F eval split '{split_name}' (sealed test_unseen blocked)")


def _audit_stage2f_zero_leakage(root: Path, stage_root: Path) -> dict[str, Any]:
    """Verify zero sealed test_unseen / short_test access without ever opening sealed short files."""
    manifest = json.loads((root / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    splits = manifest["splits"]
    sealed_test_ids = set(splits["coverageqa"]["test_unseen"]) | set(splits["infinity_chat100"]["test_unseen"])
    allowed_main_ids = (
        set(splits["coverageqa"]["dev_touched"])
        | set(splits["coverageqa"]["val_unseen"])
        | set(splits["infinity_chat100"]["dev_touched"])
        | set(splits["infinity_chat100"]["val_unseen"])
    )
    short_suite_p = root / "data" / "short_answer_suite.jsonl"
    allowed_short_ids = (
        {json.loads(l)["id"] for l in short_suite_p.read_text(encoding="utf-8").splitlines() if l.strip()}
        if short_suite_p.exists()
        else set()
    )
    positive_allowlist = allowed_main_ids | allowed_short_ids

    touched_test_ids: set[str] = set()
    unexpected_ids: set[str] = set()
    flagged_meta_splits: list[str] = []
    n_meta_scanned = 0
    n_pred_scanned = 0
    n_replay_scanned = 0

    scan_dirs: list[Path] = []
    if stage_root.exists():
        scan_dirs.append(stage_root)
    repo_results = root / "results"
    if repo_results.exists() and repo_results.resolve() != stage_root.resolve():
        scan_dirs.append(repo_results)

    seen_meta: set[Path] = set()
    for base in scan_dirs:
        for mp in sorted(base.rglob("run_meta.json")):
            rmp = mp.resolve()
            if rmp in seen_meta:
                continue
            seen_meta.add(rmp)
            n_meta_scanned += 1
            obj = json.loads(mp.read_text(encoding="utf-8"))
            sp = str(obj.get("split") or "")
            ds_list = obj.get("datasets") or []
            is_popqa_only = bool(ds_list) and set(ds_list) <= {"popqa", "popqa_stratified"}
            if sp in ("test_unseen", "short_test") or (sp == "full" and not is_popqa_only and "popqa" not in mp.as_posix()):
                flagged_meta_splits.append(f"{mp}:{sp}")

    if stage_root.exists():
        for pp in sorted(stage_root.rglob("predictions.jsonl")):
            n_pred_scanned += 1
            for line in pp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                rid = str(rec.get("id") or "")
                if rid in sealed_test_ids:
                    touched_test_ids.add(rid)
                if rid and positive_allowlist and rid not in positive_allowlist:
                    unexpected_ids.add(rid)

        for rp in sorted((stage_root / "f2_forks").glob("*_forks.json")) if (stage_root / "f2_forks").exists() else []:
            n_replay_scanned += 1
            obj = json.loads(rp.read_text(encoding="utf-8"))
            for fk in obj.get("forks") or []:
                rid = str(fk.get("prompt_id") or "")
                if rid in sealed_test_ids:
                    touched_test_ids.add(rid)
                if rid and positive_allowlist and rid not in positive_allowlist:
                    unexpected_ids.add(rid)

    return {
        "run_meta_scanned": n_meta_scanned,
        "predictions_files_scanned": n_pred_scanned,
        "f2_files_scanned": n_replay_scanned,
        "sealed_test_unseen_total": len(sealed_test_ids),
        "test_unseen_touched": len(touched_test_ids),
        "unexpected_outside_allowlist": sorted(unexpected_ids)[:10],
        "unexpected_count": len(unexpected_ids),
        "flagged_meta_splits": flagged_meta_splits,
        "sealed_short_file_opened": False,
        "clean_zero_leakage": (
            len(touched_test_ids) == 0
            and len(unexpected_ids) == 0
            and len(flagged_meta_splits) == 0
        ),
    }


def _load_bge_embedder_offline_first(root: Path, device: str = "cuda"):
    """Load BGE-M3 from B200 local checkpoint if present, falling back to BAAI/bge-m3."""
    from transformers import AutoModel, AutoTokenizer
    import yaml

    bge_path = "BAAI/bge-m3"
    b200_proto = root / "configs" / "r6_protocol_b200.yaml"
    if b200_proto.exists():
        proto = yaml.safe_load(b200_proto.read_text(encoding="utf-8")) or {}
        cand = ((proto.get("models") or {}).get("evaluator") or {}).get("embedder")
        if cand and Path(str(cand)).exists():
            bge_path = str(cand)
    local_bge = Path("/workspace/storage-shared/nlp/users/phuctd8/models/bge-m3")
    if bge_path == "BAAI/bge-m3" and local_bge.exists():
        bge_path = str(local_bge)

    use_dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    tok = AutoTokenizer.from_pretrained(bge_path)
    mdl = AutoModel.from_pretrained(bge_path).to(use_dev).eval()

    @torch.no_grad()
    def encode(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1024), dtype=np.float32)
        vecs = []
        for i in range(0, len(texts), 32):
            enc = tok(texts[i : i + 32], padding=True, truncation=True, max_length=512, return_tensors="pt").to(use_dev)
            out = mdl(**enc).last_hidden_state[:, 0, :].float()
            out = torch.nn.functional.normalize(out, p=2, dim=-1)
            vecs.append(out.detach().cpu().numpy())
        return np.concatenate(vecs, axis=0)

    return encode, mdl


def _greedy_cluster_count(adj: np.ndarray) -> int:
    n = int(adj.shape[0])
    if n <= 1:
        return n
    heads: list[int] = []
    for idx in range(n):
        matched = False
        for h_idx in heads:
            if bool(adj[h_idx, idx]):
                matched = True
                break
        if not matched:
            heads.append(idx)
    return len(heads)


def _cc_cluster_count(adj: np.ndarray) -> int:
    n = int(adj.shape[0])
    if n <= 1:
        return n
    visited = [False] * n
    clusters = 0
    for i in range(n):
        if visited[i]:
            continue
        clusters += 1
        stack = [i]
        visited[i] = True
        while stack:
            cur = stack.pop()
            for j in range(n):
                if not visited[j] and bool(adj[cur, j]):
                    visited[j] = True
                    stack.append(j)
    return clusters


def _compute_distinct_valid_clusters(
    run_dir: Path,
    inf_qids: list[str],
    encode_bge: Any,
    k: int = 8,
    sim_threshold: float = 0.85,
) -> dict[str, Any]:
    pred_p = run_dir / "predictions.jsonl"
    if not pred_p.exists():
        return {"mean": float("nan"), "cc_mean": float("nan"), "per_prompt": [], "cc_per_prompt": []}
    recs = {
        r["id"]: r
        for r in (json.loads(line) for line in pred_p.read_text(encoding="utf-8").splitlines() if line.strip())
        if r.get("dataset") == "infinity_chat100"
    }
    greedy_vals: list[float] = []
    cc_vals: list[float] = []
    for qid in inf_qids:
        preds = list(recs[qid]["predictions"])[:k]
        valid = [
            (p or "").strip()
            for p in preds
            if classify_open_outcome_symmetric((p or "").strip()) == "substantive"
            and per_sample_fourgram_repeat((p or "").strip(), n=4) < 0.05
        ]
        if len(valid) <= 1:
            greedy_vals.append(float(len(valid)))
            cc_vals.append(float(len(valid)))
            continue
        vecs = encode_bge(valid)
        adj = (vecs @ vecs.T) >= sim_threshold
        greedy_vals.append(float(_greedy_cluster_count(adj)))
        cc_vals.append(float(_cc_cluster_count(adj)))
    ci_g = bootstrap_ci(greedy_vals, n_boot=2000, seed=42)
    ci_c = bootstrap_ci(cc_vals, n_boot=2000, seed=42)
    return {
        "mean": round(float(ci_g["mean"]), 4),
        "raw_mean": float(ci_g["mean"]),
        "ci_low": round(float(ci_g["ci_low"]), 4),
        "ci_high": round(float(ci_g["ci_high"]), 4),
        "cc_mean": round(float(ci_c["mean"]), 4),
        "per_prompt": greedy_vals,
        "cc_per_prompt": cc_vals,
    }


def _compute_covqa_pair_safe(cand: dict[str, Any], ref: dict[str, Any], cov_qids: list[str]) -> dict[str, Any]:
    """Compare candidate vs reference on CoverageQA without crashing when covqa_112 is absent (pilot) and keeping ref-first het sign."""
    d_rec = [c - r for c, r in zip(cand["per_prompt_recall"], ref["per_prompt_recall"])]
    rec_ci = bootstrap_ci(d_rec, n_boot=5000, seed=42)
    p_rec = float(paired_permutation_test(ref["per_prompt_recall"], cand["per_prompt_recall"], n_perm=10000, seed=42)["p_value"])
    ni_acc = paired_non_inferiority_ci(ref["per_prompt_acc"], cand["per_prompt_acc"], margin=-0.03, n_boot=5000, seed=42)
    rf = compute_prompt_matched_rarefaction_pair(cand["q_data"], ref["q_data"])
    # IMPORTANT: _analyze_gq_heterogeneity takes (baseline_qd, cand_qd, cov_qids) and computes cand - base!
    het = _analyze_gq_heterogeneity(ref["q_data"], cand["q_data"], cov_qids)
    bins = het["by_gold_support_bin"]
    out: dict[str, Any] = {
        "delta_hits": int(cand["valid_hits"] - ref["valid_hits"]),
        "delta_groups": int(cand["distinct_groups"] - ref["distinct_groups"]),
        "delta_recall_mean": round(float(rec_ci["mean"]), 5),
        "delta_recall_p": round(p_rec, 4),
        "delta_acc_mean": round(float(ni_acc["diff_mean"]), 4),
        "delta_acc_ci_low": round(float(ni_acc["ci_low"]), 4),
        "delta_acc_ci_high": round(float(ni_acc["ci_high"]), 4),
        "ni_pass_ci": bool(ni_acc["non_inferior_ci"]),
        "ni_pass_point": bool(ni_acc["non_inferior_point"]),
        "raref_cand": float(rf["sum_expected_groups_a"]),
        "raref_ref": float(rf["sum_expected_groups_b"]),
        "raref_diff": round(float(rf["mean_prompt_diff_a_minus_b"]["mean"]), 4),
        "raref_p": round(float(rf["p_val_sign_flip"]), 4),
        "narrow_le5_n": int(bins["narrow_le5"]["n_prompts"]),
        "narrow_le5_delta_recall": float(bins["narrow_le5"]["mean_delta_recall"]),
        "narrow_le5_delta_acc": float(bins["narrow_le5"]["mean_delta_acc"]),
        "medium_6_15_n": int(bins["medium_6_15"]["n_prompts"]),
        "medium_6_15_delta_recall": float(bins["medium_6_15"]["mean_delta_recall"]),
        "medium_6_15_delta_acc": float(bins["medium_6_15"]["mean_delta_acc"]),
        "wide_gt15_n": int(bins["wide_gt15"]["n_prompts"]),
        "wide_gt15_delta_recall": float(bins["wide_gt15"]["mean_delta_recall"]),
        "wide_gt15_delta_acc": float(bins["wide_gt15"]["mean_delta_acc"]),
    }
    if "covqa_112" in cov_qids:
        keep_idx = [i for i, q in enumerate(cov_qids) if q != "covqa_112"]
        c_ex_r = float(np.mean([cand["per_prompt_recall"][i] for i in keep_idx]))
        r_ex_r = float(np.mean([ref["per_prompt_recall"][i] for i in keep_idx]))
        c_ex_a = float(np.mean([cand["per_prompt_acc"][i] for i in keep_idx]))
        r_ex_a = float(np.mean([ref["per_prompt_acc"][i] for i in keep_idx]))
        out["delta_recall_excl_112"] = round(c_ex_r - r_ex_r, 5)
        out["delta_acc_excl_112"] = round(c_ex_a - r_ex_a, 4)
    return out


def _compute_block_stop_length_stats(rdir: Path, qids: list[str], stop_ids: tuple[int, ...]) -> dict[str, Any]:
    """Extract first-STOP length statistics and proximity to multiples of 32 from saved gen_ids."""
    traj_dir = rdir / "trajectories"
    if not traj_dir.exists() or not stop_ids:
        return {"present": False}
    stop_set = set(int(s) for s in stop_ids)
    n_draws = 0
    n_censored = 0
    n_exact_mult32 = 0
    n_near_mult32_pm1 = 0
    lengths: list[int] = []
    for qid in qids:
        npz_p = traj_dir / f"{qid}.npz"
        if not npz_p.exists():
            continue
        with np.load(npz_p) as z:
            gids = z["gen_ids"][:8]
            for row in gids:
                n_draws += 1
                max_len = len(row)
                stop_pos = None
                for pos_i, tid in enumerate(row.tolist()):
                    if int(tid) in stop_set:
                        stop_pos = pos_i
                        break
                if stop_pos is None:
                    n_censored += 1
                    lengths.append(max_len)
                else:
                    lengths.append(stop_pos)
                    if stop_pos > 0 and stop_pos % 32 == 0:
                        n_exact_mult32 += 1
                    if stop_pos > 0 and any(abs(stop_pos - m) <= 1 for m in range(32, max_len + 2, 32)):
                        n_near_mult32_pm1 += 1
    if n_draws == 0:
        return {"present": False}
    return {
        "present": True,
        "n_draws": n_draws,
        "mean_first_stop_or_len": round(float(np.mean(lengths)), 2),
        "no_stop_censored_rate": round(n_censored / float(n_draws), 4),
        "exact_mult32_rate": round(n_exact_mult32 / float(n_draws), 4),
        "near_mult32_pm1_rate": round(n_near_mult32_pm1 / float(n_draws), 4),
    }


def _format_inf_row(
    sc: dict[str, Any],
    rdir: Path,
    inf_qids: list[str],
    dist_info: dict[str, Any],
    *,
    include_block_lengths: bool = False,
) -> dict[str, Any]:
    rm = sc["run_meta"]
    ts = rm.get("stage2_telemetry_summary") or {}
    sids = tuple(int(x) for x in (rm.get("stop_token_ids") or ()))
    p0 = _count_pos0_stop(rdir, sids, "infinity_chat100", set(inf_qids)) if sids else {"pos0_eos_draws": 0, "n_draws": 0}
    nfe = (sc.get("nfe_summary") or {}).get("mean_nfe", rm.get("mean_nfe"))
    row: dict[str, Any] = {
        "clean_rate": round(float(sc["clean_rate"]["mean"]), 4),
        "p_both_valid": round(float(sc["p_both_valid"]["mean"]), 4),
        "cond_dissim": round(float(sc["cond_dissim_given_valid"]["mean"]), 4),
        "svp": round(float(sc["sym_valid_pair"]["mean"]), 4),
        "svp_ci_low": round(float(sc["sym_valid_pair"]["ci_low"]), 4),
        "svp_ci_high": round(float(sc["sym_valid_pair"]["ci_high"]), 4),
        "distinct_k_valid": dist_info.get("mean"),
        "cc_distinct_k_valid": dist_info.get("cc_mean"),
        "short_lt12w": round(float(sc["short_lt12w"]["mean"]), 4),
        "empty_rate": round(float(sc["empty_rate"]["mean"]), 4),
        "rep4": round(float(sc["mean_rep4"]["mean"]), 4),
        "pos0_eos": f"{p0['pos0_eos_draws']}/{p0['n_draws']}",
        "mean_nfe": nfe,
        "wall_sec": round(float((sc.get("nfe_summary") or {}).get("wall_sec") or rm.get("run_sec") or 0.0), 2),
    }
    if include_block_lengths:
        row["stop_lengths"] = _compute_block_stop_length_stats(rdir, inf_qids, sids)
    if ts:
        row["telemetry_type"] = ts.get("telemetry_type", "rac")
        if ts.get("telemetry_type") == "rcd":
            row["telemetry"] = {
                "binding_rate": ts.get("rcd_binding_rate"),
                "base_opp": ts.get("rcd_mean_base_opp"),
                "achieved_opp": ts.get("rcd_mean_achieved_opp"),
                "opp_deficit": ts.get("rcd_mean_opp_deficit"),
                "kl_vs_cp": ts.get("rcd_mean_kl_vs_cp"),
                "kl_vs_plam": ts.get("rcd_mean_kl_vs_plam"),
                "exp_rbar": ts.get("rcd_mean_exp_rbar"),
                "r_change": ts.get("rcd_mean_r_change"),
                "r_change_count": ts.get("rcd_r_change_count"),
                "wall_ms": ts.get("rcd_mean_wall_ms", ts.get("wall_ms")),
                "max_floor_viol": ts.get("rcd_max_floor_viol"),
                "non_converged_steps": ts.get("rcd_non_converged_steps"),
                "by_block": ts.get("by_block"),
            }
        else:
            row["telemetry"] = {
                "expected_u": ts.get("expected_u"),
                "expected_r": ts.get("expected_r"),
                "policy_kl_vs_q0": ts.get("policy_kl_vs_q0"),
                "occluded_tok": ts.get("committed_content_occluded_tokens"),
            }
    return row


def _format_cov_row(sc: dict[str, Any]) -> dict[str, Any]:
    rm = sc["run_meta"]
    ts = rm.get("stage2_telemetry_summary") or {}
    return {
        "valid_hits": int(sc["valid_hits"]),
        "distinct_groups": int(sc["distinct_groups"]),
        "recall": round(float(sc["coverage_recall_ci"]["mean"]), 5),
        "acc": round(float(sc["per_draw_accuracy_ci"]["mean"]), 4),
        "mean_nfe": (sc.get("nfe_summary") or {}).get("mean_nfe", rm.get("mean_nfe")),
        "wall_sec": round(float((sc.get("nfe_summary") or {}).get("wall_sec") or rm.get("run_sec") or 0.0), 2),
        "telemetry": ts or None,
    }


def _analyze_f0_f2(stage_root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"f0_replay": {}, "q_ctrl_calibration": None, "wallclock_benchmark": None, "f2_forks": {}}
    f0_dir = stage_root / "f0_replay"
    if f0_dir.exists():
        for p in sorted(f0_dir.glob("*_replay.json")):
            obj = json.loads(p.read_text(encoding="utf-8"))
            out["f0_replay"][p.stem] = {
                "n_row_steps": obj.get("n_row_steps"),
                "n_calib_states": obj.get("n_calib_states"),
                "calib_provenance": obj.get("calib_provenance"),
                "policies": obj.get("policies"),
                "k2_pair_diagnostics": obj.get("k2_pair_diagnostics"),
                "deficit_joint_distribution": obj.get("deficit_joint_distribution"),
            }
        qc = f0_dir / "q_ctrl_calibration.json"
        if qc.exists():
            out["q_ctrl_calibration"] = json.loads(qc.read_text(encoding="utf-8"))
        wb = f0_dir / "wallclock_benchmark.json"
        if wb.exists():
            out["wallclock_benchmark"] = json.loads(wb.read_text(encoding="utf-8"))

    f2_dir = stage_root / "f2_forks"
    if f2_dir.exists():
        for p in sorted(f2_dir.glob("*_forks.json")):
            obj = json.loads(p.read_text(encoding="utf-8"))
            out["f2_forks"][p.stem] = {
                "arch": obj.get("arch"),
                "dataset": obj.get("dataset"),
                "split": obj.get("split"),
                "seed": obj.get("seed"),
                "n_forks": obj.get("n_forks"),
                "eligibility_counts": obj.get("eligibility_counts"),
                "summary_by_fork_type": obj.get("summary_by_fork_type"),
                "protocol": obj.get("protocol", "legacy_unverified"),
                "n_prompts": obj.get("n_prompts"),
                "rejected_pairs": obj.get("rejected_pairs"),
            }
    return out


def _evaluate_f3_amendment_guardrails(
    *,
    models: tuple[str, ...],
    f3_seeds: tuple[int, ...],
    cand: str,
    cov_raw: dict[tuple[str, int, str, str], dict[str, Any]],
    inf_raw: dict[tuple[str, int, str, str], dict[str, Any]],
    dist_raw: dict[tuple[str, int, str, str], dict[str, Any]],
    short_raw: dict[tuple[str, int, str, str], dict[str, Any]],
    cov_qids: list[str],
    inf_qids: list[str],
    alpha_holm: float = 0.05,
) -> dict[str, Any]:
    """Fail-closed §5.3.4 amendment gate on frozen F3 candidate (`AMENDMENT_GO` / `KEEP_M3_LOCKED` / `INCOMPLETE`)."""
    required_models = ("dream", "llada")
    required_refs = ("b0_det", "b2_m3_rac318")
    missing: list[str] = []

    for m in required_models:
        if m not in models:
            missing.append(f"model:{m}")
    for fam in required_models:
        for sd in f3_seeds:
            for arm in (cand, *required_refs):
                if (fam, sd, "std", arm) not in inf_raw:
                    missing.append(f"infchat:{fam}:{arm}:s{sd}")
                else:
                    rm = inf_raw[(fam, sd, "std", arm)].get("run_meta") or {}
                    if int(rm.get("k", 0)) != 8:
                        missing.append(f"k!=8:infchat:{fam}:{arm}:s{sd}")
                if (fam, sd, "std", arm) not in cov_raw:
                    missing.append(f"covqa:{fam}:{arm}:s{sd}")
                else:
                    rm_c = cov_raw[(fam, sd, "std", arm)].get("run_meta") or {}
                    if int(rm_c.get("k", 0)) != 8:
                        missing.append(f"k!=8:covqa:{fam}:{arm}:s{sd}")
                if (fam, sd, "std", arm) not in dist_raw:
                    missing.append(f"distinct_k_valid:{fam}:{arm}:s{sd}")
            if (fam, sd, "std", cand) not in short_raw:
                missing.append(f"short24:{fam}:{cand}:s{sd}")

    if missing:
        return {
            "candidate": cand,
            "status": "INCOMPLETE",
            "all_guardrails_pass": False,
            "missing_requirements": missing,
            "by_family": {},
        }

    sc_fam: dict[str, Any] = {}
    p_svp_m3_raw: list[float] = []
    checks_passed: list[bool] = []

    for fam in required_models:
        svp_cand = np.mean([[inf_raw[(fam, s, "std", cand)]["per_prompt"][q]["sym_valid_pair"] for q in inf_qids] for s in f3_seeds], axis=0).tolist()
        svp_det = np.mean([[inf_raw[(fam, s, "std", "b0_det")]["per_prompt"][q]["sym_valid_pair"] for q in inf_qids] for s in f3_seeds], axis=0).tolist()
        svp_m3 = np.mean([[inf_raw[(fam, s, "std", "b2_m3_rac318")]["per_prompt"][q]["sym_valid_pair"] for q in inf_qids] for s in f3_seeds], axis=0).tolist()

        dv_cand = np.mean([dist_raw[(fam, s, "std", cand)]["per_prompt"] for s in f3_seeds], axis=0).tolist()
        dv_det = np.mean([dist_raw[(fam, s, "std", "b0_det")]["per_prompt"] for s in f3_seeds], axis=0).tolist()

        rep4_inf = float(np.mean([inf_raw[(fam, s, "std", cand)]["mean_rep4"]["mean"] for s in f3_seeds]))
        sh_comp = float(np.mean([short_raw[(fam, s, "std", cand)]["compliance"] for s in f3_seeds]))
        sh_rep4 = float(np.mean([short_raw[(fam, s, "std", cand)].get("rep4", 0.0) for s in f3_seeds]))

        d_svp_det = float(np.mean(svp_cand) - np.mean(svp_det))
        d_dv_det = float(np.mean(dv_cand) - np.mean(dv_det))
        d_svp_m3 = float(np.mean(svp_cand) - np.mean(svp_m3))
        p_m3 = float(paired_permutation_test(svp_m3, svp_cand, n_perm=10000, seed=42)["p_value"])
        p_svp_m3_raw.append(p_m3)

        rec_c = np.mean([cov_raw[(fam, s, "std", cand)]["per_prompt_recall"] for s in f3_seeds], axis=0).tolist()
        rec_d = np.mean([cov_raw[(fam, s, "std", "b0_det")]["per_prompt_recall"] for s in f3_seeds], axis=0).tolist()
        acc_c = np.mean([cov_raw[(fam, s, "std", cand)]["per_prompt_acc"] for s in f3_seeds], axis=0).tolist()
        acc_d = np.mean([cov_raw[(fam, s, "std", "b0_det")]["per_prompt_acc"] for s in f3_seeds], axis=0).tolist()
        d_rec_det = float(np.mean(rec_c) - np.mean(rec_d))
        ni = paired_non_inferiority_ci(acc_d, acc_c, margin=-0.03, n_boot=5000, seed=42)

        # Prompt-level averaged Narrow/Mid/Wide breakdown vs b0_det
        n_q = len(cov_qids)
        het_bins: dict[str, dict[str, float]] = {"narrow_le5": [], "medium_6_15": [], "wide_gt15": []}
        for i, qid in enumerate(cov_qids):
            gt = int(cov_raw[(fam, f3_seeds[0], "std", "b0_det")]["q_data"][qid]["n_groups_gt"])
            row_h = {"dr": rec_c[i] - rec_d[i], "da": acc_c[i] - acc_d[i]}
            if gt <= 5:
                het_bins["narrow_le5"].append(row_h)
            elif gt <= 15:
                het_bins["medium_6_15"].append(row_h)
            else:
                het_bins["wide_gt15"].append(row_h)
        het_summary = {
            bn: {
                "n_prompts": len(lst),
                "mean_delta_recall": round(float(np.mean([x["dr"] for x in lst])), 5) if lst else 0.0,
                "mean_delta_acc": round(float(np.mean([x["da"] for x in lst])), 4) if lst else 0.0,
            }
            for bn, lst in het_bins.items()
        }

        vals_to_check = [d_svp_det, d_dv_det, d_svp_m3, p_m3, d_rec_det, float(ni["ci_low"]), sh_comp, rep4_inf, sh_rep4]
        if not all(math.isfinite(v) for v in vals_to_check):
            return {
                "candidate": cand,
                "status": "INCOMPLETE",
                "all_guardrails_pass": False,
                "missing_requirements": [f"non_finite_metric:{fam}"],
                "by_family": {},
            }

        checks_passed.extend([
            d_svp_det > 0.0,
            d_dv_det > 0.0,
            d_svp_m3 > 0.0,
            d_rec_det > 0.0,
            bool(ni["non_inferior_ci"]),
            sh_comp >= 0.85,
            rep4_inf < 0.02,
            sh_rep4 < 0.02,
        ])

        sc_fam[fam] = {
            "seeds": list(f3_seeds),
            "inf_delta_svp_vs_det": round(d_svp_det, 4),
            "inf_delta_distinct_valid_vs_det": round(d_dv_det, 4),
            "inf_delta_svp_vs_m3": round(d_svp_m3, 4),
            "inf_p_svp_vs_m3_raw": round(p_m3, 4),
            "inf_rep4": round(rep4_inf, 5),
            "cov_delta_recall_vs_det": round(d_rec_det, 5),
            "cov_delta_acc_vs_det": round(float(ni["diff_mean"]), 4),
            "cov_acc_ci_low_vs_det": round(float(ni["ci_low"]), 4),
            "cov_ni_pass_ci": bool(ni["non_inferior_ci"]),
            "cov_by_gold_support": het_summary,
            "short24_compliance": round(sh_comp, 4),
            "short24_rep4": round(sh_rep4, 5),
        }

    p_holm = holm_bonferroni(p_svp_m3_raw)
    for fam, ph in zip(required_models, p_holm):
        sc_fam[fam]["inf_p_svp_vs_m3_holm"] = round(float(ph), 4)
        checks_passed.append(float(ph) < float(alpha_holm))

    passed = all(checks_passed)
    return {
        "candidate": cand,
        "status": "AMENDMENT_GO" if passed else "KEEP_M3_LOCKED",
        "all_guardrails_pass": bool(passed),
        "alpha_holm": float(alpha_holm),
        "missing_requirements": [],
        "by_family": sc_fam,
    }


def _score_rollout_stage(
    *,
    root: Path,
    stage_dir: Path,
    split_name: str,
    models: tuple[str, ...],
    arms: tuple[str, ...],
    seeds: tuple[int, ...],
    encode_bge: Any,
    step_tags: tuple[str, ...] = ("std",),
    evaluate_guardrails: bool = False,
    rcd_cand: str = "rcd_win",
    include_block_lengths: bool = False,
) -> dict[str, Any]:
    if not stage_dir.exists():
        return {"present": False}
    cov_qids, inf_qids = _load_split_qids(root, split_name)
    covqa_meta = {r["id"]: r for r in load_frozen_dataset("coverageqa", allowed_ids=set(cov_qids), allow_test_unseen=False)}
    short_p = root / "data" / "short_answer_suite.jsonl"
    short_rows = [json.loads(l) for l in short_p.read_text(encoding="utf-8").splitlines() if l.strip()] if short_p.exists() else []
    short_meta = {str(r["id"]): r for r in short_rows}
    short_qids = [str(r["id"]) for r in short_rows]

    by_run: dict[str, Any] = {}
    cov_raw: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    inf_raw: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    dist_raw: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    short_raw: dict[tuple[str, int, str, str], dict[str, Any]] = {}

    for fam in models:
        for seed in seeds:
            for stag in step_tags:
                for arm in arms:
                    cov_name = f"{fam}_covqa_{arm}_{stag}_s{seed}" if stag != "std" else f"{fam}_covqa_{arm}_s{seed}"
                    inf_name = f"{fam}_infchat_{arm}_{stag}_s{seed}" if stag != "std" else f"{fam}_infchat_{arm}_s{seed}"
                    sh_name = f"{fam}_short24_{arm}_s{seed}"

                    d_cov = stage_dir / cov_name
                    if (d_cov / "predictions.jsonl").exists():
                        sc_c = _score_covqa_simple(d_cov, cov_qids, covqa_meta, k=8)
                        cov_raw[(fam, seed, stag, arm)] = sc_c
                        by_run[cov_name] = _format_cov_row(sc_c)

                    d_inf = stage_dir / inf_name
                    if (d_inf / "predictions.jsonl").exists():
                        sc_i = _score_infchat_with_decomp(d_inf, inf_qids, encode_bge, k=8)
                        di = _compute_distinct_valid_clusters(d_inf, inf_qids, encode_bge, k=8)
                        inf_raw[(fam, seed, stag, arm)] = sc_i
                        dist_raw[(fam, seed, stag, arm)] = di
                        by_run[inf_name] = _format_inf_row(sc_i, d_inf, inf_qids, di, include_block_lengths=include_block_lengths)

                    d_sh = stage_dir / sh_name
                    if (d_sh / "predictions.jsonl").exists() and short_meta:
                        sc_s = score_short_run(d_sh / "predictions.jsonl", short_meta)
                        mw = _short32_words(d_sh / "predictions.jsonl", short_qids)
                        short_raw[(fam, seed, stag, arm)] = {
                            "compliance": round(float(sc_s["compliance"]["mean"]), 4),
                            "rep4": round(float(sc_s["mean_rep4"]["mean"]), 5),
                            "mean_words": mw,
                        }
                        by_run[sh_name] = short_raw[(fam, seed, stag, arm)]

    contrasts: dict[str, Any] = {}
    for (fam, seed, stag, arm), sc_i in inf_raw.items():
        if arm in ("b0_det", "b2_m3_rac318"):
            continue
        for ref_arm in ("b0_det", "b1_pl15", "b2_m3_rac318", "a2_cp15_risk18", "q_ctrl"):
            if arm == ref_arm:
                continue
            if (fam, seed, stag, ref_arm) in inf_raw:
                key = f"{fam}/{stag}/s{seed}/{arm}_vs_{ref_arm}/infchat"
                contrasts[key] = _inf_contrast(sc_i, inf_raw[(fam, seed, stag, ref_arm)], inf_qids)
                if (fam, seed, stag, arm) in dist_raw and (fam, seed, stag, ref_arm) in dist_raw:
                    d_c = dist_raw[(fam, seed, stag, arm)]["per_prompt"]
                    d_r = dist_raw[(fam, seed, stag, ref_arm)]["per_prompt"]
                    if len(d_c) == len(d_r) and d_c:
                        contrasts[key]["delta_distinct_k_valid"] = round(float(np.mean([a - b for a, b in zip(d_c, d_r)])), 4)

    for (fam, seed, stag, arm), sc_c in cov_raw.items():
        if arm in ("b0_det", "b2_m3_rac318"):
            continue
        for ref_arm in ("b0_det", "b1_pl15", "b2_m3_rac318", "a2_cp15_risk18", "q_ctrl"):
            if arm == ref_arm:
                continue
            if (fam, seed, stag, ref_arm) in cov_raw:
                key = f"{fam}/{stag}/s{seed}/{arm}_vs_{ref_arm}/covqa"
                contrasts[key] = _compute_covqa_pair_safe(sc_c, cov_raw[(fam, seed, stag, ref_arm)], cov_qids)

    amendment_gate = (
        _evaluate_f3_amendment_guardrails(
            models=models,
            f3_seeds=seeds,
            cand=rcd_cand,
            cov_raw=cov_raw,
            inf_raw=inf_raw,
            dist_raw=dist_raw,
            short_raw=short_raw,
            cov_qids=cov_qids,
            inf_qids=inf_qids,
        )
        if evaluate_guardrails
        else None
    )

    return {
        "present": True,
        "split": split_name,
        "n_runs_scored": len(by_run),
        "runs": by_run,
        "contrasts": contrasts,
        "amendment_gate": amendment_gate,
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    leak = payload["zero_test_leakage"]
    lines = [
        "# Stage II-F Evaluation & Fail-Closed Amendment Scorecard (`RCD`)",
        "",
        f"- **Zero Test Leakage Audit:** `clean_zero_leakage={leak['clean_zero_leakage']}` "
        f"(`test_unseen_touched={leak['test_unseen_touched']}/{leak['sealed_test_unseen_total']}`, "
        f"`sealed_short_file_opened={leak['sealed_short_file_opened']}`, "
        f"`unexpected_outside_allowlist={leak['unexpected_count']}`)",
        "",
    ]

    f0 = payload.get("f0_and_f2", {}).get("f0_replay") or {}
    if f0:
        lines.extend(["## 1. Stage II-F0 Matched-State Replay", ""])
        for name, obj in f0.items():
            lines.append(f"- `{name}`: `n_row_steps={obj.get('n_row_steps')}`, `n_calib_states={obj.get('n_calib_states')}`, `provenance={obj.get('calib_provenance')}`")
        lines.append("")

    for st_name, title in (
        ("f1", "## 2. Stage II-F1 Dev-Touched Screening & Q_ctrl (No Amendment Decision)"),
        ("f3_primary", "## 4. Stage II-F3 Fresh-Seed Confirmation (`val_unseen`)"),
        ("f3_low_nfe", "## 5. Stage II-F3 Low-NFE Scalability (`k=4, 8`)"),
        ("f3_block", "## 6. Stage II-F3 Zero-Tuning Block Transfer (`LLaDA2.0-mini`, `SDAR-8B-Chat-b32`)"),
    ):
        st = payload.get(st_name) or {}
        if not st.get("present"):
            continue
        lines.extend([title, "", f"- Runs scored: `{st['n_runs_scored']}` (`split={st['split']}`)", ""])
        ag = st.get("amendment_gate")
        if ag:
            lines.append(f"- **Amendment Gate Status:** `{ag['status']}` (`all_guardrails_pass={ag['all_guardrails_pass']}`)")
            if ag.get("missing_requirements"):
                lines.append(f"- **Missing Requirements:** `{ag['missing_requirements']}`")
            if ag.get("by_family"):
                lines.append("")
                lines.append("| Family | Inf `dSVP` vs Det | `dSVP` vs M3 (`p_holm`) | `dDistinct_k` | Cov `dRec` vs Det | Cov `acc_ci_low` | Short24 | Rep4 |")
                lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
                for fam, fe in ag["by_family"].items():
                    lines.append(
                        f"| `{fam}` | {fe.get('inf_delta_svp_vs_det')} | "
                        f"{fe.get('inf_delta_svp_vs_m3')} ({fe.get('inf_p_svp_vs_m3_holm')}) | "
                        f"{fe.get('inf_delta_distinct_valid_vs_det')} | {fe.get('cov_delta_recall_vs_det')} | "
                        f"{fe.get('cov_acc_ci_low_vs_det')} | {fe.get('short24_compliance')} | {fe.get('inf_rep4')} |"
                    )
            lines.append("")

    f2 = payload.get("f0_and_f2", {}).get("f2_forks") or {}
    if f2:
        lines.extend(["## 3. Stage II-F2 Coupled Continuation Forks", ""])
        for name, obj in f2.items():
            lines.append(f"- {obj['protocol']} | prompts={obj['n_prompts']} | rejected={obj['rejected_pairs']}")
            lines.append(f"- `{name}` (`n_forks={obj.get('n_forks')}`): `{json.dumps(obj.get('summary_by_fork_type'))}`")
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results" / "stage2_phase2f")
    parser.add_argument("--f1-seeds", type=str, default="101")
    parser.add_argument("--f3-seeds", type=str, default="404,505")
    parser.add_argument("--low-nfe-seeds", type=str, default="404")
    parser.add_argument("--block-seeds", type=str, default="404")
    parser.add_argument("--rcd-cand", type=str, default="rcd_win")
    parser.add_argument("--no-bge", action="store_true", help="Skip loading BGE embedder (only audits F0/F2 + leakage)")
    args = parser.parse_args()

    stage_root = args.results_root
    leakage = _audit_stage2f_zero_leakage(ROOT, stage_root)
    if not leakage["clean_zero_leakage"]:
        raise RuntimeError(f"Zero-test-leakage check FAILED: {leakage}")

    f0_f2 = _analyze_f0_f2(stage_root)
    payload: dict[str, Any] = {
        "zero_test_leakage": leakage,
        "f0_and_f2": f0_f2,
        "f1": {"present": False},
        "f3_primary": {"present": False},
        "f3_low_nfe": {"present": False},
        "f3_block": {"present": False},
    }

    if not args.no_bge and any((stage_root / s).exists() for s in ("f1", "f3_primary", "f3_low_nfe", "f3_block")):
        encode_bge, bge_mdl = _load_bge_embedder_offline_first(ROOT, "cuda" if torch.cuda.is_available() else "cpu")
        f1_seeds = tuple(int(x.strip()) for x in args.f1_seeds.split(",") if x.strip())
        f3_seeds = tuple(int(x.strip()) for x in args.f3_seeds.split(",") if x.strip())
        low_seeds = tuple(int(x.strip()) for x in args.low_nfe_seeds.split(",") if x.strip())
        blk_seeds = tuple(int(x.strip()) for x in args.block_seeds.split(",") if x.strip())

        payload["f1"] = _score_rollout_stage(
            root=ROOT,
            stage_dir=stage_root / "f1",
            split_name="pilot",
            models=("dream", "llada"),
            arms=("b0_det", "b1_pl15", "b2_m3_rac318", "a0_pl15_risk18", "a1_cp15", "a2_cp15_risk18", "rcd02", "rcd05", "q_ctrl", "a3_nbr02"),
            seeds=f1_seeds,
            encode_bge=encode_bge,
            evaluate_guardrails=False,
        )
        payload["f3_primary"] = _score_rollout_stage(
            root=ROOT,
            stage_dir=stage_root / "f3_primary",
            split_name="val_unseen",
            models=("dream", "llada"),
            arms=("b0_det", "b1_pl15", "b2_m3_rac318", "tlc10", "egi", "a2_cp15_risk18", "q_ctrl", args.rcd_cand),
            seeds=f3_seeds,
            encode_bge=encode_bge,
            evaluate_guardrails=True,
            rcd_cand=args.rcd_cand,
        )
        payload["f3_low_nfe"] = _score_rollout_stage(
            root=ROOT,
            stage_dir=stage_root / "f3_low_nfe",
            split_name="val_unseen",
            models=("dream", "llada"),
            arms=("b0_det", "b1_pl15", "b2_m3_rac318", args.rcd_cand),
            seeds=low_seeds,
            encode_bge=encode_bge,
            step_tags=("k4", "k8"),
            evaluate_guardrails=False,
        )
        payload["f3_block"] = _score_rollout_stage(
            root=ROOT,
            stage_dir=stage_root / "f3_block",
            split_name="val_unseen",
            models=("llada2", "sdar"),
            arms=("b1_pl15", "b2_m3_rac318", args.rcd_cand),
            seeds=blk_seeds,
            encode_bge=encode_bge,
            evaluate_guardrails=False,
            include_block_lengths=True,
        )
        del bge_mdl
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    stage_root.mkdir(parents=True, exist_ok=True)
    out_json = stage_root / "stage2f_summary.json"
    out_md = stage_root / "STAGE2F_REPORT.md"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(_render_markdown(payload), encoding="utf-8")
    print(f"[ANALYZE STAGE II-F DONE] wrote {out_json} and {out_md} (clean_zero_leakage={leakage['clean_zero_leakage']})")


if __name__ == "__main__":
    main()
