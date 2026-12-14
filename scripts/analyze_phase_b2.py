#!/usr/bin/env python3
"""Analyze Wave 2 (Phase B2): 2x2 Factorial, Leave-One-Out, P0/P1 Baselines, Block Transfer & Gate B Verdict."""

from __future__ import annotations

import argparse
import json
import math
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
from scripts.run_benchmark import select_items
from src.data_utils import load_frozen_dataset
from src.metrics.stats import (
    bootstrap_ci,
    paired_interaction_contrast,
    paired_non_inferiority_ci,
    paired_permutation_test,
)


def _infer_task_nfe_summary(run_dir: Path, rows: list[dict[str, Any]], dataset: str, run_meta: dict[str, Any]) -> dict[str, Any]:
    """Extract strictly task-specific NFE / forward-pass / wall-clock metrics (never mixed across tasks)."""
    per_ds = run_meta.get("per_dataset") or {}
    if dataset in per_ds and per_ds[dataset].get("mean_nfe") is not None:
        return dict(per_ds[dataset])

    ds_rows = [r for r in rows if r.get("dataset") == dataset]
    nfe_chunks: list[int] = []
    wall_sum = 0.0
    has_wall = False
    d1_chunks: list[int] = []
    d2_chunks: list[int] = []
    for r in ds_rows:
        if r.get("nfe_chunks"):
            nfe_chunks.extend(int(x) for x in r["nfe_chunks"])
        if r.get("wall_sec_item") is not None:
            wall_sum += float(r["wall_sec_item"])
            has_wall = True
        if r.get("daedal_stage1_nfe_chunks"):
            d1_chunks.extend(int(x) for x in r["daedal_stage1_nfe_chunks"])
        if r.get("daedal_stage2_nfe_chunks"):
            d2_chunks.extend(int(x) for x in r["daedal_stage2_nfe_chunks"])

    if not nfe_chunks and ds_rows:
        # Legacy runs without nfe_chunks: read fixed step schedule OR trajectory step_mask_entropy width
        alg = str(run_meta.get("alg") or "")
        if alg == "ar":
            return {"n_items": len(ds_rows), "mean_nfe": None, "total_forward_passes": None, "source": "ar_autoregressive"}
        traj_dir = run_dir / "trajectories"
        s2_widths: list[int] = []
        for r in ds_rows:
            npz_p = traj_dir / f"{r['id']}.npz"
            if npz_p.exists():
                with np.load(npz_p) as z:
                    if "step_mask_entropy" in z:
                        s2_widths.append(int(z["step_mask_entropy"].shape[1]))
        if s2_widths:
            if alg == "daedal":
                # Legacy DAEDAL trajectories logged Stage-2 denoising steps in step_mask_entropy (Stage-1 unlogged)
                return {
                    "n_items": len(ds_rows),
                    "mean_nfe": None,
                    "daedal_stage2_nfe_mean_from_npz": round(float(np.mean(s2_widths)), 2),
                    "source": "legacy_npz_stage2_only",
                }
            return {
                "n_items": len(ds_rows),
                "mean_nfe": round(float(np.mean(s2_widths)), 2),
                "total_forward_passes": int(sum(s2_widths)),
                "source": "legacy_npz_steps",
            }
        return {"n_items": len(ds_rows), "mean_nfe": run_meta.get("mean_nfe") if len({r.get("dataset") for r in rows}) == 1 else None}

    out: dict[str, Any] = {
        "n_items": len(ds_rows),
        "mean_nfe": round(float(np.mean(nfe_chunks)), 2) if nfe_chunks else None,
        "total_forward_passes": int(sum(nfe_chunks)) if nfe_chunks else None,
        "wall_sec": round(float(wall_sum), 2) if has_wall else None,
    }
    if d1_chunks:
        out["daedal_stage1_nfe_mean"] = round(float(np.mean(d1_chunks)), 2)
        out["daedal_stage2_nfe_mean"] = round(float(np.mean(d2_chunks)), 2)
    return out


def _score_cov_inf(
    run_dir: Path,
    cov_qids: list[str],
    inf_qids: list[str],
    covqa_meta: dict[str, dict],
    encode_bge: Any,
    k: int = 8,
) -> dict[str, Any]:
    pred_path = run_dir / "predictions.jsonl"
    if not pred_path.exists():
        return {}
    rows = [json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ds_set = {r["dataset"] for r in rows}
    meta_path = run_dir / "run_meta.json"
    run_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    out: dict[str, Any] = {
        "run_meta": run_meta,
        "per_dataset_nfe": {},
    }

    if "coverageqa" in ds_set:
        qd = extract_covqa_matched_groups_per_question(pred_path, covqa_meta, k_limit=k)
        cov = summarize_covqa_run(qd, k_eval=k)
        recalls = [len(set(qd[q]["valid_hits"])) / qd[q]["n_groups_gt"] for q in cov_qids]
        accs = [len(qd[q]["valid_hits"]) / float(k) for q in cov_qids]
        cov["coverage_recall_ci"] = bootstrap_ci(recalls, n_boot=5000, seed=42)
        cov["per_draw_accuracy_ci"] = bootstrap_ci(accs, n_boot=5000, seed=42)
        cov["per_prompt_recall"] = recalls
        cov["per_prompt_acc"] = accs
        cov["q_data"] = qd
        cov["run_meta"] = run_meta
        cov["nfe_summary"] = _infer_task_nfe_summary(run_dir, rows, "coverageqa", run_meta)
        out["covqa"] = cov
        out["per_dataset_nfe"]["coverageqa"] = cov["nfe_summary"]

    if "infinity_chat100" in ds_set:
        inf_res = score_infchat_run(pred_path, inf_qids, encode_bge)
        inf_res["run_meta"] = run_meta
        inf_res["nfe_summary"] = _infer_task_nfe_summary(run_dir, rows, "infinity_chat100", run_meta)
        out["infchat"] = inf_res
        out["per_dataset_nfe"]["infinity_chat100"] = inf_res["nfe_summary"]

    acc_sum = summarize_acceptance_file(run_dir / "acceptance_summary.json")
    if acc_sum is not None:
        out["acceptance"] = acc_sum
    return out


def _attach_short(entry: dict[str, Any], short_dir: Path, short_meta: dict[str, dict]) -> None:
    pf = short_dir / "predictions.jsonl"
    if pf.exists():
        sh = score_short_run(pf, short_meta)
        rm_path = short_dir / "run_meta.json"
        sh_rm = json.loads(rm_path.read_text(encoding="utf-8")) if rm_path.exists() else {}
        sh["run_meta"] = sh_rm
        rows = [json.loads(l) for l in pf.read_text(encoding="utf-8").splitlines() if l.strip()]
        ds_sh = rows[0]["dataset"] if rows else "short_suite"
        sh["nfe_summary"] = _infer_task_nfe_summary(short_dir, rows, ds_sh, sh_rm)
        entry["short_suite"] = sh
        entry.setdefault("per_dataset_nfe", {})["short_suite"] = sh["nfe_summary"]


def _merge_val_pair(cov_dir: Path, inf_dir: Path, cov_qids: list[str], inf_qids: list[str], covqa_meta: dict[str, dict], encode_bge: Any) -> dict[str, Any]:
    e_cov = _score_cov_inf(cov_dir, cov_qids, inf_qids, covqa_meta, encode_bge)
    e_inf = _score_cov_inf(inf_dir, cov_qids, inf_qids, covqa_meta, encode_bge)
    merged: dict[str, Any] = {"per_dataset_nfe": {}, "run_meta_by_task": {}}
    if "covqa" in e_cov:
        merged["covqa"] = e_cov["covqa"]
        merged["per_dataset_nfe"]["coverageqa"] = e_cov["per_dataset_nfe"].get("coverageqa", {})
        merged["run_meta_by_task"]["coverageqa"] = e_cov.get("run_meta", {})
    if "acceptance" in e_cov:
        merged["acceptance"] = e_cov["acceptance"]
    if "infchat" in e_inf:
        merged["infchat"] = e_inf["infchat"]
        merged["per_dataset_nfe"]["infinity_chat100"] = e_inf["per_dataset_nfe"].get("infinity_chat100", {})
        merged["run_meta_by_task"]["infinity_chat100"] = e_inf.get("run_meta", {})
    if "run_meta" in e_cov:
        merged["run_meta"] = e_cov["run_meta"]
    pos0_cov = (e_cov.get("run_meta") or {}).get("forbid_stop_at_pos0")
    pos0_inf = (e_inf.get("run_meta") or {}).get("forbid_stop_at_pos0")
    if pos0_cov is not None and pos0_inf is not None and pos0_cov != pos0_inf:
        merged["metadata_mismatch_warning"] = (
            f"covqa forbid_stop_at_pos0={pos0_cov} != infchat forbid_stop_at_pos0={pos0_inf}"
        )
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b2-root", type=Path, default=ROOT / "results" / "phase_b2")
    parser.add_argument("--b1-root", type=Path, default=ROOT / "results" / "phase_b_gate_b1" / "val_unseen")
    args = parser.parse_args()

    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    cov_qids = list(manifest["splits"]["coverageqa"]["val_unseen"])
    inf_qids = list(manifest["splits"]["infinity_chat100"]["val_unseen"])
    covqa_meta = {r["id"]: r for r in load_frozen_dataset("coverageqa") if r["id"] in set(cov_qids)}
    short_meta = {r["id"]: r for r in select_items(["short_suite"], "short_suite")}

    encode_bge, bge_mdl = load_bge_embedder("cuda" if torch.cuda.is_available() else "cpu")
    val_dir = args.b2_root / "val_unseen"
    short_dir = args.b2_root / "short_suite"
    results: dict[str, dict[str, Any]] = {}

    for m in ("dream", "llada"):
        # Reused Gate B1 Strict TPP Det & Strict TPP + PL(0.20)
        b1_det = _merge_val_pair(
            args.b1_root / "panel_b1_a" / f"b1a_{m}_strict_tpp_at00",
            args.b1_root / "panel_b1_b" / f"b1b_{m}_strict_tpp_pos0_inf_at00",
            cov_qids, inf_qids, covqa_meta, encode_bge,
        )
        _attach_short(b1_det, short_dir / f"b2_{m}_s0_c0_det_short", short_meta)
        results[f"{m}_s0_c0_det"] = b1_det

        b1_pl20 = _merge_val_pair(
            args.b1_root / "panel_b1_a" / f"b1a_{m}_strict_tpp_at20",
            args.b1_root / "panel_b1_b" / f"b1b_{m}_strict_tpp_pos0_inf_at20",
            cov_qids, inf_qids, covqa_meta, encode_bge,
        )
        _attach_short(b1_pl20, short_dir / f"b2_{m}_pl20_short", short_meta)
        results[f"{m}_base_pl20"] = b1_pl20

        # New Phase B2 runs
        for tag, sh_tag in (
            (f"b2_{m}_s0_c1_sncoe_val", f"b2_{m}_s0_c1_sncoe_short"),
            (f"b2_{m}_s1_c0_sas_val", None),
            (f"b2_{m}_s1_c1_full_val", f"b2_{m}_s1_c1_full_short"),
            (f"b2_{m}_loo_lcr_full_val", None),
            (f"b2_{m}_base_egi_val", f"b2_{m}_egi_short"),
            (f"b2_{m}_base_pl05_cov", None),
        ):
            rdir = val_dir / tag
            if (rdir / "predictions.jsonl").exists():
                ent = _score_cov_inf(rdir, cov_qids, inf_qids, covqa_meta, encode_bge)
                if sh_tag:
                    _attach_short(ent, short_dir / sh_tag, short_meta)
                short_name = tag.replace(f"b2_{m}_", f"{m}_").replace("_val", "").replace("_cov", "")
                results[short_name] = ent

        # Existing T=0.6 chat_template baselines (C00, C10, DAEDAL, AR Twin)
        ws5_sub = f"ws5_s2_{m}"
        b0_sub = f"b0_s2_{m}"
        for bname, p_val, p_short in (
            (f"{m}_base_c00", ROOT / "results/phase_a5_ws5" / ws5_sub / f"ws5_val_{m}_c00_thalf",
             ROOT / "results/phase_a5_ws5" / ws5_sub / f"ws5_short_{m}_c00_thalf"),
            (f"{m}_base_c10", ROOT / "results/phase_b0" / b0_sub / f"b0_val_{m}_c10_thalf",
             ROOT / "results/phase_b0" / b0_sub / f"b0_short_{m}_c10_thalf"),
            (f"{m}_base_daedal", ROOT / "results/phase_a5_ws5" / ws5_sub / f"ws5_val_{m}_daedal",
             ROOT / "results/phase_a5_ws5" / ws5_sub / f"ws5_short_{m}_daedal"),
        ):
            if (p_val / "predictions.jsonl").exists():
                ent = _score_cov_inf(p_val, cov_qids, inf_qids, covqa_meta, encode_bge)
                _attach_short(ent, p_short, short_meta)
                results[bname] = ent

    # AR Twins (T=0.6)
    mt_root = ROOT / "results/phase_b_matched_temp/val_unseen"
    for ar_k, vname, sname in (
        ("ar_qwen_t06", "val_qwen_inst_ar_t06", "short_qwen_inst_ar_t06"),
        ("ar_llama_t06", "val_llama_inst_ar_t06", "short_llama_inst_ar_t06"),
    ):
        if (mt_root / vname / "predictions.jsonl").exists():
            ent = _score_cov_inf(mt_root / vname, cov_qids, inf_qids, covqa_meta, encode_bge)
            _attach_short(ent, mt_root / sname, short_meta)
            results[ar_k] = ent

    # Optional b2_b_transfer (LLaDA2 & SDAR)
    l2_b1_det = args.b1_root / "panel_b1_b" / "b1b_llada2_strict_tpp_at00"
    l2_b1_pl20 = args.b1_root / "panel_b1_b" / "b1b_llada2_strict_tpp_at20"
    if (l2_b1_det / "predictions.jsonl").exists():
        results["llada2_s0_c0_det"] = _score_cov_inf(l2_b1_det, cov_qids, inf_qids, covqa_meta, encode_bge)
    if (l2_b1_pl20 / "predictions.jsonl").exists():
        results["llada2_base_pl20"] = _score_cov_inf(l2_b1_pl20, cov_qids, inf_qids, covqa_meta, encode_bge)
    for tag, sh_tag in (
        ("b2_llada2_s1_c1_full_cov", None),
        ("b2_sdar_s0_c0_det_val", None),
        ("b2_sdar_pl20_val", None),
        ("b2_sdar_s1_c1_full_val", "b2_sdar_s1_c1_full_short"),
    ):
        rdir = val_dir / tag
        if (rdir / "predictions.jsonl").exists():
            ent = _score_cov_inf(rdir, cov_qids, inf_qids, covqa_meta, encode_bge)
            if sh_tag:
                _attach_short(ent, short_dir / sh_tag, short_meta)
            results[tag.replace("b2_", "").replace("_val", "").replace("_cov", "")] = ent

    del bge_mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Factorial contrasts, LOO, NI & Power projections
    contrasts: dict[str, Any] = {}
    for m in ("dream", "llada"):
        c00 = results.get(f"{m}_s0_c0_det", {})
        c01 = results.get(f"{m}_s0_c1_sncoe", {})
        c10 = results.get(f"{m}_s1_c0_sas", {})
        c11 = results.get(f"{m}_s1_c1_full", {})
        loo = results.get(f"{m}_loo_lcr_full", {})
        b_c00 = results.get(f"{m}_base_c00", {})
        b_c10 = results.get(f"{m}_base_c10", {})

        if all("covqa" in x for x in (c00, c01, c10, c11)):
            contrasts[f"{m}_cov_factorial_sas_x_sncoe"] = paired_interaction_contrast(
                c00["covqa"]["per_prompt_recall"],
                c01["covqa"]["per_prompt_recall"],
                c10["covqa"]["per_prompt_recall"],
                c11["covqa"]["per_prompt_recall"],
                n_boot=5000, n_perm=10000, seed=42,
            )
            contrasts[f"{m}_cov_ni_full_vs_det"] = paired_non_inferiority_ci(
                c00["covqa"]["per_prompt_acc"], c11["covqa"]["per_prompt_acc"], margin=-0.03
            )
            contrasts[f"{m}_cov_raref_full_vs_det"] = compute_prompt_matched_rarefaction_pair(
                c00["covqa"]["q_data"], c11["covqa"]["q_data"], n_mc=2000, seed=42
            )
        if all("infchat" in x for x in (c00, c01, c10, c11)):
            contrasts[f"{m}_inf_factorial_sas_x_sncoe"] = paired_interaction_contrast(
                [c00["infchat"]["per_prompt"][q]["sym_valid_pair"] for q in inf_qids],
                [c01["infchat"]["per_prompt"][q]["sym_valid_pair"] for q in inf_qids],
                [c10["infchat"]["per_prompt"][q]["sym_valid_pair"] for q in inf_qids],
                [c11["infchat"]["per_prompt"][q]["sym_valid_pair"] for q in inf_qids],
                n_boot=5000, n_perm=10000, seed=42,
            )
        if "covqa" in c11 and "covqa" in b_c00:
            r_a = b_c00["covqa"]["per_prompt_recall"]
            r_b = c11["covqa"]["per_prompt_recall"]
            contrasts[f"{m}_full_vs_c00_cov"] = {
                "delta_recall": bootstrap_ci(np.array(r_b) - np.array(r_a), n_boot=5000, seed=42),
                "p_recall": float(paired_permutation_test(r_a, r_b, n_perm=10000, seed=42)["p_value"]),
                "ni_acc": paired_non_inferiority_ci(b_c00["covqa"]["per_prompt_acc"], c11["covqa"]["per_prompt_acc"], margin=-0.03),
            }
        if "covqa" in c11 and "covqa" in b_c10:
            r_a = b_c10["covqa"]["per_prompt_recall"]
            r_b = c11["covqa"]["per_prompt_recall"]
            contrasts[f"{m}_full_vs_c10_cov"] = {
                "delta_recall": bootstrap_ci(np.array(r_b) - np.array(r_a), n_boot=5000, seed=42),
                "p_recall": float(paired_permutation_test(r_a, r_b, n_perm=10000, seed=42)["p_value"]),
                "ni_acc": paired_non_inferiority_ci(b_c10["covqa"]["per_prompt_acc"], c11["covqa"]["per_prompt_acc"], margin=-0.03),
            }
        if "covqa" in c11 and "covqa" in loo:
            contrasts[f"{m}_loo_tpp_vs_lcr_cov"] = {
                "delta_recall": bootstrap_ci(
                    np.array(c11["covqa"]["per_prompt_recall"]) - np.array(loo["covqa"]["per_prompt_recall"]),
                    n_boot=5000, seed=42,
                ),
                "p_recall": float(paired_permutation_test(loo["covqa"]["per_prompt_recall"], c11["covqa"]["per_prompt_recall"], n_perm=10000, seed=42)["p_value"]),
            }
        pl20 = results.get(f"{m}_base_pl20", {})
        if "covqa" in pl20 and "covqa" in b_c00:
            r_a = b_c00["covqa"]["per_prompt_recall"]
            r_b = pl20["covqa"]["per_prompt_recall"]
            contrasts[f"{m}_pl20_vs_c00_cov"] = {
                "delta_recall": bootstrap_ci(np.array(r_b) - np.array(r_a), n_boot=5000, seed=42),
                "p_recall": float(paired_permutation_test(r_a, r_b, n_perm=10000, seed=42)["p_value"]),
                "ni_acc": paired_non_inferiority_ci(b_c00["covqa"]["per_prompt_acc"], pl20["covqa"]["per_prompt_acc"], margin=-0.03),
            }
        if "covqa" in pl20 and "covqa" in b_c10:
            r_a = b_c10["covqa"]["per_prompt_recall"]
            r_b = pl20["covqa"]["per_prompt_recall"]
            contrasts[f"{m}_pl20_vs_c10_cov"] = {
                "delta_recall": bootstrap_ci(np.array(r_b) - np.array(r_a), n_boot=5000, seed=42),
                "p_recall": float(paired_permutation_test(r_a, r_b, n_perm=10000, seed=42)["p_value"]),
                "ni_acc": paired_non_inferiority_ci(b_c10["covqa"]["per_prompt_acc"], pl20["covqa"]["per_prompt_acc"], margin=-0.03),
            }
        if "covqa" in pl20 and "covqa" in c00:
            contrasts[f"{m}_cov_raref_pl20_vs_det"] = compute_prompt_matched_rarefaction_pair(
                c00["covqa"]["q_data"], pl20["covqa"]["q_data"], n_mc=2000, seed=42
            )

    sd_det = results.get("sdar_s0_c0_det", {})
    sd_pl20 = results.get("sdar_pl20", {})
    if "covqa" in sd_det and "covqa" in sd_pl20:
        r_a = sd_det["covqa"]["per_prompt_recall"]
        r_b = sd_pl20["covqa"]["per_prompt_recall"]
        contrasts["sdar_pl20_vs_det_cov"] = {
            "delta_recall": bootstrap_ci(np.array(r_b) - np.array(r_a), n_boot=5000, seed=42),
            "p_recall": float(paired_permutation_test(r_a, r_b, n_perm=10000, seed=42)["p_value"]),
            "ni_acc": paired_non_inferiority_ci(sd_det["covqa"]["per_prompt_acc"], sd_pl20["covqa"]["per_prompt_acc"], margin=-0.03),
        }

    # Generate concise report & JSON
    lines = [
        "# Phase B2 Report: Decoupled Commitment, Factorial Ablation & Gate B (`val_unseen`, `T=0.6`, `K=8`)",
        "",
        "## 1. Core Comparison & `2x2` Factorial (`Dream-Inst` & `LLaDA-Inst`)",
        "",
        "| Run | `Cov Grps` | `Cov Recall` | `Cov Acc` | `Local d_t` | `SAS FB%` | `Inf Clean%` | `Inf SVP ↑` | `Rep4%` | `ShortComp` | `Cov NFE` | `Inf NFE` | `Short NFE` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key in sorted(results):
        ent = results[key]
        cov = ent.get("covqa", {})
        inf = ent.get("infchat", {})
        sh = ent.get("short_suite", {})
        acc = ent.get("acceptance", {})
        rm = ent.get("run_meta", {})
        fb = rm.get("sas_fallback_activation_rate")
        pnfe = ent.get("per_dataset_nfe") or {}
        c_nfe = (pnfe.get("coverageqa") or {}).get("mean_nfe") or (pnfe.get("coverageqa") or {}).get("daedal_stage2_nfe_mean_from_npz")
        i_nfe = (pnfe.get("infinity_chat100") or {}).get("mean_nfe") or (pnfe.get("infinity_chat100") or {}).get("daedal_stage2_nfe_mean_from_npz")
        s_nfe = (pnfe.get("short_suite") or {}).get("mean_nfe") or (pnfe.get("short_suite") or {}).get("daedal_stage2_nfe_mean_from_npz")
        c_tag = "*" if (pnfe.get("coverageqa") or {}).get("daedal_stage2_nfe_mean_from_npz") is not None else ""
        i_tag = "*" if (pnfe.get("infinity_chat100") or {}).get("daedal_stage2_nfe_mean_from_npz") is not None else ""
        s_tag = "*" if (pnfe.get("short_suite") or {}).get("daedal_stage2_nfe_mean_from_npz") is not None else ""
        lines.append(
            f"| `{key}` | {cov.get('distinct_groups', '—')} | "
            f"{cov.get('coverage_recall_ci', {}).get('mean', float('nan')):.3f} | "
            f"{cov.get('per_draw_accuracy_ci', {}).get('mean', float('nan')):.3f} | "
            f"{acc.get('local_displacement_dt', float('nan')):.3f} | "
            f"{f'{fb:.3f}' if fb is not None else '—'} | "
            f"{inf.get('clean_rate', {}).get('mean', float('nan')):.3f} | "
            f"**{inf.get('sym_valid_pair', {}).get('mean', float('nan')):.3f}** | "
            f"{inf.get('mean_rep4', {}).get('mean', float('nan')):.4f} | "
            f"{sh.get('compliance', {}).get('mean', float('nan')):.3f} | "
            f"{f'{c_nfe:.1f}{c_tag}' if c_nfe is not None else '—'} | "
            f"{f'{i_nfe:.1f}{i_tag}' if i_nfe is not None else '—'} | "
            f"{f'{s_nfe:.1f}{s_tag}' if s_nfe is not None else '—'} |"
        )

    lines.extend(["", "## 2. Factorial Interactions, NI & Rarefaction Contrasts", ""])
    for ck, cv in contrasts.items():
        if "interaction_mean" in cv:
            lines.append(
                f"- `{ck}`: `I = {cv['interaction_mean']:+.4f} [{cv['ci_low']:+.4f}, {cv['ci_high']:+.4f}]`, `p_perm = {cv['p_value']:.4f}`"
            )
        elif "delta_recall" in cv:
            dr = cv["delta_recall"]
            extra = f" | `NI ΔAcc = {cv['ni_acc']['diff_mean']:+.3f} (sd={cv['ni_acc']['paired_sd']:.3f})`" if "ni_acc" in cv else ""
            lines.append(
                f"- `{ck}`: `ΔRecall = {dr['mean']:+.4f} [{dr['ci_low']:+.4f}, {dr['ci_high']:+.4f}]`, `p = {cv['p_recall']:.4f}`{extra}"
            )
        elif "n_common" in cv:
            dm = cv["mean_prompt_diff_a_minus_b"]["mean"]
            lines.append(
                f"- `{ck}`: `A={cv['sum_expected_groups_a']:.2f} vs B={cv['sum_expected_groups_b']:.2f}` (`Δ_prompt={-dm:+.3f}`), `N_common={cv['n_common']}`, `N_informative={cv['n_informative']}`, `p={cv['p_val_sign_flip']:.4f}`"
            )

    args.b2_root.mkdir(parents=True, exist_ok=True)
    # Remove non-JSONable q_data before writing JSON
    serializable = {}
    for k, v in results.items():
        vc = dict(v)
        if "covqa" in vc:
            vc["covqa"] = {kk: vv for kk, vv in vc["covqa"].items() if kk != "q_data"}
        serializable[k] = vc
    (args.b2_root / "phase_b2_report.json").write_text(
        json.dumps({"runs": serializable, "contrasts": contrasts}, indent=2) + "\n",
        encoding="utf-8",
    )
    out_md = args.b2_root / "PHASE_B2_REPORT.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {out_md}")


if __name__ == "__main__":
    main()
