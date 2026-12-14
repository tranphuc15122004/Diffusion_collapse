#!/usr/bin/env python3
"""Unified Stage I Pre-Method Analytics Engine (0 CU Local).

Consolidates all Stage I.2 gap-closure experiments + legacy Stage 1 / Gate B1 / Phase B2 baselines:
  1. InfChat No-Pos0 Validation Bridge vs Pos0-Veto + SVP Decomposition + exact Pos0 EOS audit
  2. Clean Strict TPP Temperature Factorial (LLaDA 8-cell uniform K=8, Dream 4-cell) vs Legacy LCR+EOSER
  3. Matched-State Mechanism Replay Summary (Dream & LLaDA, CovQA & InfChat)
  4. Standardized Short-Answer (L=64, T=32) & Per-Task DAEDAL NFE / Stage 1-2 Decomposition
  5. Gold-Support Heterogeneity (G_q) + Exact Hypergeometric Rarefaction + Full 4-Contrast C6 Stress Test
  6. Global Test-Leakage Governance Audit across ALL results/**/run_meta.json & predictions.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_b0_closure import (
    compute_prompt_matched_rarefaction_pair,
    extract_covqa_matched_groups_per_question,
    summarize_covqa_run,
)
from scripts.analyze_gate_b1 import summarize_acceptance_file
from scripts.analyze_matched_temp_control import score_infchat_run, score_short_run
from scripts.analyze_phase_a_complete_s4 import load_bge_embedder
from scripts.analyze_phase_b2 import _infer_task_nfe_summary
from scripts.run_benchmark import select_items
from src.data_utils import load_frozen_dataset, load_protocol, resolve_model_spec
from src.metrics.h1_h2 import per_sample_fourgram_repeat
from src.metrics.knowledge import classify_open_outcome_symmetric
from src.metrics.stats import (
    bootstrap_ci,
    holm_bonferroni,
    paired_interaction_contrast,
    paired_non_inferiority_ci,
    paired_permutation_test,
)


def _count_pos0_stop(run_dir: Path, stop_ids: tuple[int, ...], dataset: str, allowed_qids: set[str]) -> dict[str, Any]:
    pred_p = run_dir / "predictions.jsonl"
    traj_dir = run_dir / "trajectories"
    if not pred_p.exists():
        return {"present": False}
    stop_set = set(stop_ids)
    n_draws = 0
    n_pos0 = 0
    n_empty = 0
    for line in pred_p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("dataset") != dataset or rec.get("id") not in allowed_qids:
            continue
        npz_p = traj_dir / f"{rec['id']}.npz"
        for p in list(rec.get("predictions", []))[:8]:
            if not (p or "").strip():
                n_empty += 1
        if npz_p.exists():
            with np.load(npz_p) as z:
                gids = z["gen_ids"][:8]
                for row in gids:
                    n_draws += 1
                    if int(row[0]) in stop_set:
                        n_pos0 += 1
    return {
        "present": True,
        "n_draws": n_draws,
        "pos0_eos_draws": n_pos0,
        "pos0_eos_rate": round(n_pos0 / float(n_draws), 4) if n_draws > 0 else float("nan"),
        "empty_draws": n_empty,
    }


def _score_infchat_with_decomp(
    run_dir: Path,
    inf_qids: list[str],
    encode_bge: Any,
    k: int = 8,
) -> dict[str, Any]:
    pred_path = run_dir / "predictions.jsonl"
    if not pred_path.exists():
        return {"present": False}
    meta_path = run_dir / "run_meta.json"
    run_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    rows = [json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    base = score_infchat_run(pred_path, inf_qids, encode_bge)
    recs = {r["id"]: r for r in rows if r.get("dataset") == "infinity_chat100"}

    # Exact SVP decomposition: P(both valid) vs E[dissim | both valid]
    p_both_list: list[float] = []
    cond_dissim_list: list[float] = []
    for qid in inf_qids:
        preds = list(recs[qid]["predictions"])[:k]
        valid_texts = []
        for p in preds:
            s = (p or "").strip()
            if classify_open_outcome_symmetric(s) == "substantive" and per_sample_fourgram_repeat(s, n=4) < 0.05:
                valid_texts.append(s)
        nv = len(valid_texts)
        tot_pairs = len(preds) * (len(preds) - 1) // 2
        f_q = (nv * (nv - 1) // 2) / float(tot_pairs) if tot_pairs else 0.0
        p_both_list.append(f_q)
        if nv >= 2:
            vecs = encode_bge(valid_texts)
            sim = vecs @ vecs.T
            iu = np.triu_indices(nv, k=1)
            cond_dissim_list.append(float(np.mean(1.0 - sim[iu])))

    base["present"] = True
    base["run_meta"] = run_meta
    base["nfe_summary"] = _infer_task_nfe_summary(run_dir, rows, "infinity_chat100", run_meta)
    base["p_both_valid"] = bootstrap_ci(p_both_list, n_boot=5000, seed=42)
    base["cond_dissim_given_valid"] = bootstrap_ci(cond_dissim_list, n_boot=5000, seed=42)
    acc_s = summarize_acceptance_file(run_dir / "acceptance_summary.json")
    if acc_s is not None:
        base["acceptance"] = acc_s
    return base


def _score_covqa_simple(
    run_dir: Path,
    cov_qids: list[str],
    covqa_meta: dict[str, dict[str, Any]],
    k: int = 8,
) -> dict[str, Any]:
    pred_path = run_dir / "predictions.jsonl"
    if not pred_path.exists():
        return {"present": False}
    meta_path = run_dir / "run_meta.json"
    run_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    rows = [json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    qd = extract_covqa_matched_groups_per_question(pred_path, covqa_meta, k_limit=k)
    summary = summarize_covqa_run(qd, k_eval=k)
    recalls = [len(set(qd[q]["valid_hits"])) / qd[q]["n_groups_gt"] for q in cov_qids]
    accs = [len(qd[q]["valid_hits"]) / float(k) for q in cov_qids]
    summary["present"] = True
    summary["coverage_recall_ci"] = bootstrap_ci(recalls, n_boot=5000, seed=42)
    summary["per_draw_accuracy_ci"] = bootstrap_ci(accs, n_boot=5000, seed=42)
    summary["per_prompt_recall"] = recalls
    summary["per_prompt_acc"] = accs
    summary["q_data"] = qd
    summary["run_meta"] = run_meta
    summary["nfe_summary"] = _infer_task_nfe_summary(run_dir, rows, "coverageqa", run_meta)
    acc_s = summarize_acceptance_file(run_dir / "acceptance_summary.json")
    if acc_s is not None:
        summary["acceptance"] = acc_s
    return summary


def _analyze_gq_heterogeneity(
    baseline_qd: dict[str, dict[str, Any]],
    cand_qd: dict[str, dict[str, Any]],
    cov_qids: list[str],
) -> dict[str, Any]:
    """Dissect G_q (gold-support size) heterogeneity explaining Groups vs Recall@8 divergence."""
    bins = {"narrow_le5": [], "medium_6_15": [], "wide_gt15": []}
    per_prompt: list[dict[str, Any]] = []
    rescued = 0
    lost_all = 0
    for q in cov_qids:
        gt = int(baseline_qd[q]["n_groups_gt"])
        ga = len(set(baseline_qd[q]["valid_hits"]))
        gb = len(set(cand_qd[q]["valid_hits"]))
        ha = len(baseline_qd[q]["valid_hits"])
        hb = len(cand_qd[q]["valid_hits"])
        ra = ga / float(gt)
        rb = gb / float(gt)
        dr = rb - ra
        dg = gb - ga
        da = (hb - ha) / float(baseline_qd[q]["n_draws"])
        if ga == 0 and gb > 0:
            rescued += 1
        if ga > 0 and gb == 0:
            lost_all += 1
        rec = {
            "id": q,
            "gold_groups": gt,
            "groups_base": ga,
            "groups_cand": gb,
            "delta_groups": dg,
            "delta_recall": round(dr, 5),
            "delta_acc": round(da, 4),
            "hits_base": ha,
            "hits_cand": hb,
        }
        per_prompt.append(rec)
        if gt <= 5:
            bins["narrow_le5"].append(rec)
        elif gt <= 15:
            bins["medium_6_15"].append(rec)
        else:
            bins["wide_gt15"].append(rec)

    bin_summary: dict[str, Any] = {}
    for bname, lst in bins.items():
        bin_summary[bname] = {
            "n_prompts": len(lst),
            "sum_delta_groups": int(sum(x["delta_groups"] for x in lst)),
            "mean_delta_recall": round(float(np.mean([x["delta_recall"] for x in lst])), 5) if lst else 0.0,
            "mean_delta_acc": round(float(np.mean([x["delta_acc"] for x in lst])), 4) if lst else 0.0,
        }
    return {
        "n_rescued_from_zero": rescued,
        "n_lost_to_zero": lost_all,
        "by_gold_support_bin": bin_summary,
        "top_negative_recall_contributors": sorted(per_prompt, key=lambda x: x["delta_recall"])[:3],
        "top_positive_recall_contributors": sorted(per_prompt, key=lambda x: -x["delta_recall"])[:3],
        "per_prompt": per_prompt,
    }


def _audit_zero_test_leakage() -> dict[str, Any]:
    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    sealed_test_ids = set(manifest["splits"]["coverageqa"]["test_unseen"]) | set(manifest["splits"]["infinity_chat100"]["test_unseen"])
    short_test_path = ROOT / "data" / "short_test_30.jsonl"
    sealed_short_ids = {json.loads(l)["id"] for l in short_test_path.read_text(encoding="utf-8").splitlines() if l.strip()} if short_test_path.exists() else set()

    touched_test_ids: set[str] = set()
    touched_short_test_ids: set[str] = set()
    meta_splits_flagged: list[str] = []
    n_meta_scanned = 0
    n_pred_scanned = 0
    for mp in sorted((ROOT / "results").rglob("run_meta.json")):
        n_meta_scanned += 1
        obj = json.loads(mp.read_text(encoding="utf-8"))
        sp = str(obj.get("split") or "")
        ds_list = obj.get("datasets") or []
        is_popqa_only = bool(ds_list) and set(ds_list) <= {"popqa", "popqa_stratified"}
        if sp in ("test_unseen", "short_test") or (sp == "full" and not is_popqa_only and "popqa" not in mp.as_posix()):
            meta_splits_flagged.append(f"{mp}:{sp}")
    for pp in sorted((ROOT / "results").rglob("predictions.jsonl")):
        n_pred_scanned += 1
        for line in pp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rid = json.loads(line).get("id")
            if rid in sealed_test_ids:
                touched_test_ids.add(str(rid))
            if rid in sealed_short_ids:
                touched_short_test_ids.add(str(rid))
    return {
        "run_meta_scanned": n_meta_scanned,
        "predictions_files_scanned": n_pred_scanned,
        "sealed_test_unseen_total": len(sealed_test_ids),
        "test_unseen_touched": len(touched_test_ids),
        "sealed_short_test_total": len(sealed_short_ids),
        "short_test_touched": len(touched_short_test_ids),
        "flagged_meta_splits": meta_splits_flagged,
        "clean_zero_leakage": (len(touched_test_ids) == 0 and len(touched_short_test_ids) == 0 and len(meta_splits_flagged) == 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s1-root", type=Path, default=ROOT / "results" / "stage1_premethod")
    args = parser.parse_args()

    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    cov_qids = list(manifest["splits"]["coverageqa"]["val_unseen"])
    inf_qids = list(manifest["splits"]["infinity_chat100"]["val_unseen"])
    covqa_meta = {r["id"]: r for r in load_frozen_dataset("coverageqa", allowed_ids=set(cov_qids), allow_test_unseen=False)}
    short_meta = {r["id"]: r for r in select_items(["short_suite"], "short_suite")}
    proto = load_protocol(ROOT / "configs" / "r6_protocol.yaml")

    encode_bge, bge_mdl = load_bge_embedder("cuda" if torch.cuda.is_available() else "cpu")

    # 1. InfChat No-Pos0 Bridge vs Pos0-Veto + SVP Decomposition + Exact Pos0 EOS Audit
    inf_bridge: dict[str, Any] = {}
    pos0_audit: dict[str, Any] = {}
    inf_runs = {
        "dream_c00_t06": ROOT / "results/phase_a5_ws5/ws5_s2_dream/ws5_val_dream_c00_thalf",
        "dream_c10_t06": ROOT / "results/phase_b0/b0_s2_dream/b0_val_dream_c10_thalf",
        "dream_stpp_det_nopos0": args.s1_root / "inf_bridge/s1_dream_strict_tpp_inf_nopos0_at00",
        "dream_stpp_pl20_nopos0": args.s1_root / "inf_bridge/s1_dream_strict_tpp_inf_nopos0_at20",
        "dream_stpp_det_pos0": ROOT / "results/phase_b_gate_b1/val_unseen/panel_b1_b/b1b_dream_strict_tpp_pos0_inf_at00",
        "dream_stpp_pl20_pos0": ROOT / "results/phase_b_gate_b1/val_unseen/panel_b1_b/b1b_dream_strict_tpp_pos0_inf_at20",
        "llada_c00_t06": ROOT / "results/phase_a5_ws5/ws5_s2_llada/ws5_val_llada_c00_thalf",
        "llada_c10_t06": ROOT / "results/phase_b0/b0_s2_llada/b0_val_llada_c10_thalf",
        "llada_stpp_det_nopos0": args.s1_root / "inf_bridge/s1_llada_strict_tpp_inf_nopos0_at00",
        "llada_stpp_pl20_nopos0": args.s1_root / "inf_bridge/s1_llada_strict_tpp_inf_nopos0_at20",
        "llada_stpp_det_pos0": ROOT / "results/phase_b_gate_b1/val_unseen/panel_b1_b/b1b_llada_strict_tpp_pos0_inf_at00",
        "llada_stpp_pl20_pos0": ROOT / "results/phase_b_gate_b1/val_unseen/panel_b1_b/b1b_llada_strict_tpp_pos0_inf_at20",
    }
    for k_name, rdir in inf_runs.items():
        inf_bridge[k_name] = _score_infchat_with_decomp(rdir, inf_qids, encode_bge)
        arch = "dream" if k_name.startswith("dream") else "llada"
        sids = tuple(int(x) for x in resolve_model_spec("Dream" if arch == "dream" else "LLaDA", proto)["stop_token_ids"])
        pos0_audit[f"{k_name}_inf"] = _count_pos0_stop(rdir, sids, "infinity_chat100", set(inf_qids))
        pos0_audit[f"{k_name}_cov"] = _count_pos0_stop(rdir, sids, "coverageqa", set(cov_qids))

    del bge_mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Clean Strict TPP Temperature Factorial
    clean_fact: dict[str, Any] = {}
    fact_dir = args.s1_root / "clean_temp_factorial"
    if fact_dir.exists():
        for d in sorted(fact_dir.iterdir()):
            if (d / "predictions.jsonl").exists():
                clean_fact[d.name] = _score_covqa_simple(d, cov_qids, covqa_meta, k=8)

    fact_interactions: dict[str, Any] = {}
    # LLaDA 8-cell full interactions
    for tr_tag in ("06", "10"):
        ks = [
            f"s1_llada_stpp_tr{tr_tag}_ts06_at00_k8",
            f"s1_llada_stpp_tr{tr_tag}_ts06_at20_k8",
            f"s1_llada_stpp_tr{tr_tag}_ts10_at00_k8",
            f"s1_llada_stpp_tr{tr_tag}_ts10_at20_k8",
        ]
        if all(k in clean_fact for k in ks):
            fact_interactions[f"llada_sample_x_order_tr{tr_tag}"] = paired_interaction_contrast(
                *[clean_fact[k]["per_prompt_recall"] for k in ks], n_boot=5000, n_perm=10000, seed=42
            )
    for ts_tag in ("06", "10"):
        ks = [
            f"s1_llada_stpp_tr06_ts{ts_tag}_at00_k8",
            f"s1_llada_stpp_tr06_ts{ts_tag}_at20_k8",
            f"s1_llada_stpp_tr10_ts{ts_tag}_at00_k8",
            f"s1_llada_stpp_tr10_ts{ts_tag}_at20_k8",
        ]
        if all(k in clean_fact for k in ks):
            fact_interactions[f"llada_rank_x_order_ts{ts_tag}"] = paired_interaction_contrast(
                *[clean_fact[k]["per_prompt_recall"] for k in ks], n_boot=5000, n_perm=10000, seed=42
            )
    for at_tag in ("00", "20"):
        ks = [
            f"s1_llada_stpp_tr06_ts06_at{at_tag}_k8",
            f"s1_llada_stpp_tr06_ts10_at{at_tag}_k8",
            f"s1_llada_stpp_tr10_ts06_at{at_tag}_k8",
            f"s1_llada_stpp_tr10_ts10_at{at_tag}_k8",
        ]
        if all(k in clean_fact for k in ks):
            fact_interactions[f"llada_rank_x_sample_at{at_tag}"] = paired_interaction_contrast(
                *[clean_fact[k]["per_prompt_recall"] for k in ks], n_boot=5000, n_perm=10000, seed=42
            )
    # Dream Rank x Order at Ts=0.6
    dks = [
        "s1_dream_stpp_tr06_ts06_at00_k8",
        "s1_dream_stpp_tr06_ts06_at20_k8",
        "s1_dream_stpp_tr10_ts06_at00_k8",
        "s1_dream_stpp_tr10_ts06_at20_k8",
    ]
    if all(k in clean_fact for k in dks):
        fact_interactions["dream_rank_x_order_ts06"] = paired_interaction_contrast(
            *[clean_fact[k]["per_prompt_recall"] for k in dks], n_boot=5000, n_perm=10000, seed=42
        )

    # Apply Holm across the 2 primary Sample x Order and 2 Rank x Order tests on LLaDA
    for fam_name, fam_keys in (
        ("llada_sample_x_order", ["llada_sample_x_order_tr06", "llada_sample_x_order_tr10"]),
        ("llada_rank_x_order", ["llada_rank_x_order_ts06", "llada_rank_x_order_ts10"]),
    ):
        if all(k in fact_interactions for k in fam_keys):
            p_raws = [fact_interactions[k]["p_value"] for k in fam_keys]
            p_holms = holm_bonferroni(p_raws)
            for k, ph in zip(fam_keys, p_holms):
                fact_interactions[k]["p_holm"] = float(ph)

    # 3. Matched-State Mechanism Replay Summary
    replay_dir = args.s1_root / "matched_state_replay"
    replay_summaries: dict[str, Any] = {}
    for m in ("dream", "llada"):
        rp = replay_dir / f"matched_state_replay_{m}.json"
        if rp.exists():
            replay_summaries[m] = json.loads(rp.read_text(encoding="utf-8"))

    # 4. Standardized Short-Answer (L=64, T=32) + Separate Per-Task DAEDAL NFE
    short32: dict[str, Any] = {}
    short_dirs = {
        "dream_short32_c00": args.s1_root / "short32/s1_dream_short32_c00",
        "dream_short32_c10": args.s1_root / "short32/s1_dream_short32_c10",
        "dream_short32_daedal": args.s1_root / "short32/s1_dream_short32_daedal",
        "dream_short32_stpp_det": ROOT / "results/phase_b2/short_suite/b2_dream_s0_c0_det_short",
        "dream_short32_stpp_pl20": ROOT / "results/phase_b2/short_suite/b2_dream_pl20_short",
        "llada_short32_c00": args.s1_root / "short32/s1_llada_short32_c00",
        "llada_short32_c10": args.s1_root / "short32/s1_llada_short32_c10",
        "llada_short32_daedal": args.s1_root / "short32/s1_llada_short32_daedal",
        "llada_short32_stpp_det": ROOT / "results/phase_b2/short_suite/b2_llada_s0_c0_det_short",
        "llada_short32_stpp_pl20": ROOT / "results/phase_b2/short_suite/b2_llada_pl20_short",
    }
    for sk, sd in short_dirs.items():
        pf = sd / "predictions.jsonl"
        if pf.exists():
            res_s = score_short_run(pf, short_meta)
            rm = json.loads((sd / "run_meta.json").read_text(encoding="utf-8")) if (sd / "run_meta.json").exists() else {}
            rows_s = [json.loads(l) for l in pf.read_text(encoding="utf-8").splitlines() if l.strip()]
            res_s["nfe_summary"] = _infer_task_nfe_summary(sd, rows_s, "short_suite", rm)
            res_s["steps_cfg"] = rm.get("steps")
            short32[sk] = res_s

    daedal_per_task: dict[str, Any] = {}
    for m in ("dream", "llada"):
        dcov = args.s1_root / f"daedal_per_task/s1_{m}_daedal_cov"
        dinf = args.s1_root / f"daedal_per_task/s1_{m}_daedal_inf"
        if (dcov / "predictions.jsonl").exists():
            daedal_per_task[f"{m}_covqa"] = _score_covqa_simple(dcov, cov_qids, covqa_meta, k=8)
        if (dinf / "predictions.jsonl").exists():
            # NFE & runtime without loading BGE again unless needed
            rows_i = [json.loads(l) for l in (dinf / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            rm_i = json.loads((dinf / "run_meta.json").read_text(encoding="utf-8")) if (dinf / "run_meta.json").exists() else {}
            daedal_per_task[f"{m}_infchat"] = {"nfe_summary": _infer_task_nfe_summary(dinf, rows_i, "infinity_chat100", rm_i), "run_meta": rm_i}

    # 5. Recompute All C6 Validation Contrasts + LLaDA PL(0.05) + G_q Heterogeneity + Exact Hypergeometric Rarefaction
    c6_cov_dirs = {
        "dream_c00": ROOT / "results/phase_a5_ws5/ws5_s2_dream/ws5_val_dream_c00_thalf",
        "dream_daedal": daedal_per_task.get("dream_covqa", {}).get("nfe_summary") and (args.s1_root / "daedal_per_task/s1_dream_daedal_cov") or (ROOT / "results/phase_a5_ws5/ws5_s2_dream/ws5_val_dream_daedal"),
        "dream_stpp_det": ROOT / "results/phase_b_gate_b1/val_unseen/panel_b1_a/b1a_dream_strict_tpp_at00",
        "dream_stpp_pl20": ROOT / "results/phase_b_gate_b1/val_unseen/panel_b1_a/b1a_dream_strict_tpp_at20",
        "llada_c00": ROOT / "results/phase_a5_ws5/ws5_s2_llada/ws5_val_llada_c00_thalf",
        "llada_stpp_det": ROOT / "results/phase_b_gate_b1/val_unseen/panel_b1_a/b1a_llada_strict_tpp_at00",
        "llada_stpp_pl20": ROOT / "results/phase_b_gate_b1/val_unseen/panel_b1_a/b1a_llada_strict_tpp_at20",
        "llada_stpp_pl05": ROOT / "results/phase_b2/val_unseen/b2_llada_base_pl05_cov",
    }
    c6_runs = {k: _score_covqa_simple(v, cov_qids, covqa_meta, k=8) for k, v in c6_cov_dirs.items() if (v / "predictions.jsonl").exists()}

    c6_contrasts: list[dict[str, Any]] = []
    contrast_pairs = [
        ("dream_pl20_vs_c00", "dream_c00", "dream_stpp_pl20"),
        ("dream_pl20_vs_daedal", "dream_daedal", "dream_stpp_pl20"),
        ("llada_pl20_vs_c00", "llada_c00", "llada_stpp_pl20"),
        ("llada_pl20_vs_stpp_det", "llada_stpp_det", "llada_stpp_pl20"),
        ("llada_pl05_vs_c00", "llada_c00", "llada_stpp_pl05"),
        ("llada_pl05_vs_stpp_det", "llada_stpp_det", "llada_stpp_pl05"),
    ]
    for cname, ka, kb in contrast_pairs:
        if ka not in c6_runs or kb not in c6_runs:
            continue
        ra, rb = c6_runs[ka]["per_prompt_recall"], c6_runs[kb]["per_prompt_recall"]
        aa, ab = c6_runs[ka]["per_prompt_acc"], c6_runs[kb]["per_prompt_acc"]
        dr = bootstrap_ci(np.array(rb) - np.array(ra), n_boot=5000, seed=42)
        p_rec = float(paired_permutation_test(ra, rb, n_perm=10000, seed=42)["p_value"])
        ni = paired_non_inferiority_ci(aa, ab, margin=-0.03, n_boot=5000, seed=42)
        raref = compute_prompt_matched_rarefaction_pair(c6_runs[ka]["q_data"], c6_runs[kb]["q_data"])
        het = _analyze_gq_heterogeneity(c6_runs[ka]["q_data"], c6_runs[kb]["q_data"], cov_qids)
        c6_contrasts.append({
            "contrast": cname,
            "groups_a": c6_runs[ka]["distinct_groups"],
            "groups_b": c6_runs[kb]["distinct_groups"],
            "recall_a": round(c6_runs[ka]["coverage_recall_ci"]["mean"], 5),
            "recall_b": round(c6_runs[kb]["coverage_recall_ci"]["mean"], 5),
            "delta_recall": dr,
            "p_recall": p_rec,
            "acc_a": round(c6_runs[ka]["per_draw_accuracy_ci"]["mean"], 4),
            "acc_b": round(c6_runs[kb]["per_draw_accuracy_ci"]["mean"], 4),
            "ni_acc": ni,
            "rarefaction": raref,
            "heterogeneity": het,
        })
    # Holm over primary 4 C6 contrasts
    prim_idx = [i for i, c in enumerate(c6_contrasts) if "pl05" not in c["contrast"]]
    if prim_idx:
        p_h = holm_bonferroni([c6_contrasts[i]["p_recall"] for i in prim_idx])
        for idx_i, ph_v in zip(prim_idx, p_h):
            c6_contrasts[idx_i]["p_holm_4way"] = float(ph_v)

    leakage = _audit_zero_test_leakage()

    def _strip_heavy(d: dict[str, Any]) -> dict[str, Any]:
        return {k: {kk: vv for kk, vv in v.items() if kk != "q_data"} for k, v in d.items()}

    report = {
        "leakage_audit": leakage,
        "infchat_bridge": inf_bridge,
        "pos0_eos_audit": pos0_audit,
        "clean_strict_tpp_factorial": _strip_heavy(clean_fact),
        "clean_strict_tpp_interactions": fact_interactions,
        "matched_state_replay": replay_summaries,
        "standardized_short32": short32,
        "daedal_per_task": _strip_heavy(daedal_per_task),
        "c6_validation_runs": _strip_heavy(c6_runs),
        "c6_contrasts_and_heterogeneity": c6_contrasts,
    }
    args.s1_root.mkdir(parents=True, exist_ok=True)
    (args.s1_root / "stage1_premethod_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Write clean human-readable report
    md = [
        "# Stage I Pre-Method Gap-Closure Report (`val_unseen + short_suite`, BF16)",
        "",
        f"## 0. Leakage Audit: `test_unseen = {leakage['test_unseen_touched']}/{leakage['sealed_test_unseen_total']}`, `short_test_30 = {leakage['short_test_touched']}/{leakage['sealed_short_test_total']}`, `clean = {leakage['clean_zero_leakage']}`",
        "",
        "## 1. InfChat No-Pos0 Validation Bridge & Pos0 EOS Audit",
        "",
        "| Run | `Clean%` | `P(both valid)` | `E[dissim | valid]` | `SVP ↑` | `Rep4%` | `Empty%` | `Pos0 EOS (Inf / Cov)` | `Inf NFE` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rk, ent in inf_bridge.items():
        if not ent.get("present"):
            continue
        p_inf = pos0_audit.get(f"{rk}_inf", {})
        p_cov = pos0_audit.get(f"{rk}_cov", {})
        p_str = f"{p_inf.get('pos0_eos_draws', '—')}/{p_inf.get('n_draws', '—')} vs {p_cov.get('pos0_eos_draws', '—')}/{p_cov.get('n_draws', '—')}"
        nfe_v = (ent.get("nfe_summary") or {}).get("mean_nfe")
        md.append(
            f"| `{rk}` | {ent['clean_rate']['mean']:.3f} | {ent['p_both_valid']['mean']:.3f} | "
            f"{ent['cond_dissim_given_valid']['mean']:.3f} | **{ent['sym_valid_pair']['mean']:.3f}** | "
            f"{ent['mean_rep4']['mean']:.4f} | {ent['empty_rate']['mean']:.3f} | {p_str} | {nfe_v or '—'} |"
        )

    md.extend([
        "",
        "## 2. Clean `Strict TPP` Temperature Factorial (`CovQA val_unseen`, `gamma=1.0`, `preserve_stop=False`, `K=8`)",
        "",
        "| Cell | `Hits` | `Groups` | `Recall` | `Acc` | `d_t` | `d_t^cont` | `d_t^stop` | `a_hat(tail<=0.3)` | `StopShare` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for ck, cv in sorted(clean_fact.items()):
        acc_s = cv.get("acceptance") or {}
        tail = acc_s.get("tail_content_acceptance_le03", float("nan"))
        md.append(
            f"| `{ck}` | {cv['valid_hits']} | **{cv['distinct_groups']}** | {cv['coverage_recall_ci']['mean']:.3f} | "
            f"{cv['per_draw_accuracy_ci']['mean']:.3f} | {acc_s.get('local_displacement_dt', 0.0):.3f} | "
            f"{acc_s.get('local_displacement_dt_content', 0.0):.3f} | {acc_s.get('local_displacement_dt_stop', 0.0):.3f} | "
            f"{tail:.3f} | {acc_s.get('sel_stop_budget_share', 0.0):.3f} |"
        )
    if fact_interactions:
        md.extend(["", "### Factorial Prompt-Level Interactions", ""])
        for ik, iv in fact_interactions.items():
            ph_s = f", `p_holm = {iv['p_holm']:.4f}`" if "p_holm" in iv else ""
            md.append(
                f"- `{ik}`: `I = {iv['interaction_mean']:+.4f} [{iv['ci_low']:+.4f}, {iv['ci_high']:+.4f}]`, `p_perm = {iv['p_value']:.4f}`{ph_s}"
            )

    md.extend([
        "",
        "## 3. Standardized Short-Answer (`L=64, T=32`) & Per-Task DAEDAL NFE",
        "",
        "| Run | `ShortComp` | `StepsCfg` | `Mean NFE` |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for sk, sv in sorted(short32.items()):
        md.append(
            f"| `{sk}` | {sv['compliance']['mean']:.3f} | {sv.get('steps_cfg', '—')} | "
            f"{(sv.get('nfe_summary') or {}).get('mean_nfe', '—')} |"
        )
    if daedal_per_task:
        md.extend(["", "### Separate Per-Task DAEDAL Breakdown", ""])
        for dk, dv in sorted(daedal_per_task.items()):
            nf = dv.get("nfe_summary") or {}
            md.append(
                f"- `{dk}`: `Mean NFE = {nf.get('mean_nfe')}` (`Stage1 = {nf.get('daedal_stage1_nfe_mean')}`, `Stage2 = {nf.get('daedal_stage2_nfe_mean')}`, `wall_sec = {nf.get('wall_sec')}`)"
            )

    md.extend([
        "",
        "## 4. Recomputed Validation C6 Contrasts + Heterogeneity (`Exact Hypergeometric Rarefaction`)",
        "",
    ])
    for c in c6_contrasts:
        ph_s = f", `p_holm={c['p_holm_4way']:.4f}`" if "p_holm_4way" in c else ""
        ni = c["ni_acc"]
        rf = c["rarefaction"]
        md.append(
            f"- **{c['contrast']}**: Groups `{c['groups_a']} -> {c['groups_b']}`, Recall `{c['recall_a']:.4f} -> {c['recall_b']:.4f}` "
            f"(`Δ={c['delta_recall']['mean']:+.5f}`, `p={c['p_recall']:.4f}`{ph_s}), Acc `{c['acc_a']:.3f} -> {c['acc_b']:.3f}` "
            f"(`NI={ni['diff_mean']:+.3f} [{ni['ci_low']:+.3f}, {ni['ci_high']:+.3f}]`, pass=`{ni['non_inferior_ci']}`), "
            f"Exact Raref `{rf['sum_expected_groups_a']:.2f} vs {rf['sum_expected_groups_b']:.2f}` (`p={rf['p_val_sign_flip']:.4f}`)"
        )

    out_md = args.s1_root / "STAGE1_PREMETHOD_REPORT.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[DONE] Saved unified Stage I Pre-Method analytics to {out_md}")


if __name__ == "__main__":
    main()
