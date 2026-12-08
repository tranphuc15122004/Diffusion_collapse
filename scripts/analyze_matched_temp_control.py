#!/usr/bin/env python3
"""Evaluate Card 1 (Matched-Temperature Control) against existing Phase A/B0 val_unseen runs.

Produces:
  - results/phase_b_matched_temp/matched_temp_report.json
  - results/phase_b_matched_temp/MATCHED_TEMP_REPORT.md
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
    compute_k_scaling_and_4chunk_stability,
    compute_prompt_matched_rarefaction_pair,
    extract_covqa_matched_groups_per_question,
    summarize_covqa_run,
)
from scripts.analyze_phase_a_complete_s4 import load_bge_embedder
from scripts.run_benchmark import select_items
from src.data_utils import load_frozen_dataset, load_protocol
from src.metrics.fluency import ExternalPPLScorer, summarize_corpus_ppl_from_nlls, summarize_ppl_from_nlls
from src.metrics.h1_h2 import per_sample_fourgram_repeat
from src.metrics.knowledge import classify_open_outcome_symmetric, is_short_output
from src.metrics.short_answer import evaluate_short_answer_compliance
from src.metrics.stats import bootstrap_ci, holm_bonferroni


def exact_mc_paired_perm_p(a: np.ndarray, b: np.ndarray, n_perm: int = 10000, seed: int = 42) -> float:
    """Two-sided paired sign-flip permutation p-value with (b + 1) / (B + 1) adjustment (never 0.0)."""
    diff = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    obs = abs(float(np.mean(diff)))
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_perm, len(diff)))
    perm_means = np.abs((signs * diff[None, :]).mean(axis=1))
    exceed = int(np.sum(perm_means >= obs - 1e-12))
    return float((exceed + 1) / (n_perm + 1))


def resolve_run_registry(mt_root: Path) -> dict[str, Path]:
    """Map logical run keys to existing Phase A/B0 runs and newly generated Card 1 runs."""
    b0 = ROOT / "results" / "phase_b0"
    ws5 = ROOT / "results" / "phase_a5_ws5"
    candidates = {
        # Existing T=0.6 dLLMs (Phase B0)
        "dream_c00_t06": ws5 / "ws5_s2_dream" / "ws5_val_dream_c00_thalf" / "predictions.jsonl",
        "dream_c10_t06": b0 / "b0_s2_dream" / "b0_val_dream_c10_thalf" / "predictions.jsonl",
        "dream_base_c00_t06": b0 / "b0_s2_dream" / "b0_val_dream_base_c00_thalf" / "predictions.jsonl",
        "llada_c00_t06": ws5 / "ws5_s2_llada" / "ws5_val_llada_c00_thalf" / "predictions.jsonl",
        "llada_c10_t06": b0 / "b0_s2_llada" / "b0_val_llada_c10_thalf" / "predictions.jsonl",
        "llada_base_c00_t06": b0 / "b0_s2_llada" / "b0_val_llada_base_c00_thalf" / "predictions.jsonl",
        # Existing T=1.0 ARs (Phase A/B0)
        "qwen_inst_ar_t10": ws5 / "ws5_s2_dream" / "ws5_val_qwen_ar_t10" / "predictions.jsonl",
        "qwen_base_ar_t10": b0 / "b0_s2_dream" / "b0_val_qwen_base_ar_t10" / "predictions.jsonl",
        "llama_inst_ar_t10": ws5 / "ws5_s2_llada" / "ws5_val_llama_ar_t10" / "predictions.jsonl",
        "llama_base_ar_t10": b0 / "b0_s2_llada" / "b0_val_llama_base_ar_t10" / "predictions.jsonl",
        # New Card 1 T=0.6 ARs
        "qwen_inst_ar_t06": mt_root / "val_qwen_inst_ar_t06" / "predictions.jsonl",
        "qwen_base_ar_t06": mt_root / "val_qwen_base_ar_t06" / "predictions.jsonl",
        "llama_inst_ar_t06": mt_root / "val_llama_inst_ar_t06" / "predictions.jsonl",
        "llama_base_ar_t06": mt_root / "val_llama_base_ar_t06" / "predictions.jsonl",
        # New Card 1 T=1.0 dLLMs
        "dream_c00_t10": mt_root / "val_dream_c00_thalf_t10" / "predictions.jsonl",
        "dream_c10_t10": mt_root / "val_dream_c10_thalf_t10" / "predictions.jsonl",
        "dream_base_c00_t10": mt_root / "val_dream_base_c00_thalf_t10" / "predictions.jsonl",
        "llada_c00_t10": mt_root / "val_llada_c00_thalf_t10" / "predictions.jsonl",
        "llada_c10_t10": mt_root / "val_llada_c10_thalf_t10" / "predictions.jsonl",
        "llada_base_c00_t10": mt_root / "val_llada_base_c00_thalf_t10" / "predictions.jsonl",
    }
    return {k: v for k, v in candidates.items() if v.exists()}


def resolve_k32_registry(mt_root: Path) -> dict[str, Path]:
    b0 = ROOT / "results" / "phase_b0"
    oc = ROOT / "results" / "phase_b_order_control" / "val_unseen"
    candidates = {
        "qwen_inst_ar_t10_k32": b0 / "b0_s3_dream" / "b0_e58_qwen_ar_k32" / "predictions.jsonl",
        "llama_inst_ar_t10_k32": b0 / "b0_s3_llama_k32" / "b0_e58_llama_ar_k32" / "predictions.jsonl",
        "qwen_inst_ar_t06_k32": mt_root / "k32_qwen_inst_ar_t06" / "predictions.jsonl",
        "llama_inst_ar_t06_k32": mt_root / "k32_llama_inst_ar_t06" / "predictions.jsonl",
        "dream_c10_t06_k32": oc / "dream" / "c10" / "predictions.jsonl",
        "llada_c10_t06_k32": oc / "llada" / "c10" / "predictions.jsonl",
        "dream_c10_t10_k32": mt_root / "k32_dream_c10_thalf_t10" / "predictions.jsonl",
        "llada_c10_t10_k32": mt_root / "k32_llada_c10_thalf_t10" / "predictions.jsonl",
    }
    return {k: v for k, v in candidates.items() if v.exists()}


def resolve_short_registry(mt_root: Path) -> dict[str, Path]:
    b0 = ROOT / "results" / "phase_b0"
    ws5 = ROOT / "results" / "phase_a5_ws5"
    candidates = {
        "dream_c10_t06": b0 / "b0_s2_dream" / "b0_short_dream_c10_thalf" / "predictions.jsonl",
        "llada_c10_t06": b0 / "b0_s2_llada" / "b0_short_llada_c10_thalf" / "predictions.jsonl",
        "qwen_inst_ar_t10": ws5 / "ws5_s2_dream" / "ws5_short_qwen_ar_t10" / "predictions.jsonl",
        "llama_inst_ar_t10": ws5 / "ws5_s2_llada" / "ws5_short_llama_ar_t10" / "predictions.jsonl",
        "qwen_inst_ar_t06": mt_root / "short_qwen_inst_ar_t06" / "predictions.jsonl",
        "llama_inst_ar_t06": mt_root / "short_llama_inst_ar_t06" / "predictions.jsonl",
        "dream_c10_t10": mt_root / "short_dream_c10_thalf_t10" / "predictions.jsonl",
        "llada_c10_t10": mt_root / "short_llada_c10_thalf_t10" / "predictions.jsonl",
    }
    return {k: v for k, v in candidates.items() if v.exists()}


def score_infchat_run(pf: Path, inf_qids: list[str], encode_bge) -> dict[str, Any]:
    recs = {r["id"]: r for r in (json.loads(l) for l in pf.read_text(encoding="utf-8").splitlines() if l.strip()) if r["dataset"] == "infinity_chat100"}
    clean_q, cos_q, svp_q, rep4_q, short_q, empty_q = [], [], [], [], [], []
    per_prompt: dict[str, dict[str, float]] = {}
    for qid in inf_qids:
        preds = list(recs[qid]["predictions"])[:8]
        k_n = len(preds)
        tot_pairs = k_n * (k_n - 1) // 2
        valid_texts = []
        r_clean = r_short = r_empty = 0
        r_reps = []
        for p in preds:
            s = (p or "").strip()
            if not s:
                r_empty += 1
            rep = per_sample_fourgram_repeat(s, n=4)
            r_reps.append(rep)
            if classify_open_outcome_symmetric(s) == "substantive" and rep < 0.05:
                r_clean += 1
                valid_texts.append(s)
            if is_short_output(s, 12):
                r_short += 1
        nv = len(valid_texts)
        f_q = (nv * (nv - 1) // 2) / float(tot_pairs) if tot_pairs else 0.0
        if nv >= 2:
            vecs = encode_bge(valid_texts)
            sim = vecs @ vecs.T
            iu = np.triu_indices(nv, k=1)
            mean_cos = float(np.mean(sim[iu]))
            dissim = float(np.mean(1.0 - sim[iu]))
            svp = f_q * dissim
            cos_q.append(mean_cos)
        else:
            mean_cos = float("nan")
            svp = 0.0
        c_rate = r_clean / k_n
        rp_mean = float(np.mean(r_reps))
        clean_q.append(c_rate)
        svp_q.append(svp)
        rep4_q.append(rp_mean)
        short_q.append(r_short / k_n)
        empty_q.append(r_empty / k_n)
        per_prompt[qid] = {
            "clean_rate": c_rate,
            "mean_pairwise_cos": mean_cos,
            "sym_valid_pair": svp,
            "rep4": rp_mean,
            "empty_rate": r_empty / k_n,
        }
    return {
        "clean_rate": bootstrap_ci(clean_q, n_boot=5000, seed=42),
        "mean_pairwise_cos": bootstrap_ci(cos_q, n_boot=5000, seed=42) if cos_q else {"mean": float("nan")},
        "n_valid_cos_prompts": len(cos_q),
        "sym_valid_pair": bootstrap_ci(svp_q, n_boot=5000, seed=42),
        "mean_rep4": bootstrap_ci(rep4_q, n_boot=5000, seed=42),
        "short_lt12w": bootstrap_ci(short_q, n_boot=5000, seed=42),
        "empty_rate": bootstrap_ci(empty_q, n_boot=5000, seed=42),
        "per_prompt": per_prompt,
    }


def score_short_run(pf: Path, short_meta: dict[str, dict[str, Any]]) -> dict[str, Any]:
    recs = {r["id"]: r for r in (json.loads(l) for l in pf.read_text(encoding="utf-8").splitlines() if l.strip())}
    comp_q, over_q, empty_q, rep4_q = [], [], [], []
    for qid in sorted(short_meta):
        preds = list(recs[qid]["predictions"])[:8]
        evals = [evaluate_short_answer_compliance(p or "", short_meta[qid]) for p in preds]
        comp_q.append(float(np.mean([e["compliant"] for e in evals])))
        over_q.append(float(np.mean([e["overshoot"] for e in evals])))
        empty_q.append(float(np.mean([not (p or "").strip() for p in preds])))
        rep4_q.append(float(np.mean([per_sample_fourgram_repeat(p or "", n=4) for p in preds])))
    return {
        "compliance": bootstrap_ci(comp_q, n_boot=5000, seed=42),
        "overshoot": bootstrap_ci(over_q, n_boot=5000, seed=42),
        "empty_rate": bootstrap_ci(empty_q, n_boot=5000, seed=42),
        "mean_rep4": bootstrap_ci(rep4_q, n_boot=5000, seed=42),
    }


def build_contrast_specs() -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Return (primary_matched_and_temp_contrasts, diagnostic_eoser_contrasts)."""
    primary = [
        ("matched_t06_llada_c10_vs_llama_ar", "llama_inst_ar_t06", "llada_c10_t06"),
        ("matched_t06_dream_c10_vs_qwen_ar", "qwen_inst_ar_t06", "dream_c10_t06"),
        ("matched_t06_llada_base_vs_llama_base", "llama_base_ar_t06", "llada_base_c00_t06"),
        ("matched_t06_dream_base_vs_qwen_base", "qwen_base_ar_t06", "dream_base_c00_t06"),
        ("matched_t10_llada_c10_vs_llama_ar", "llama_inst_ar_t10", "llada_c10_t10"),
        ("matched_t10_dream_c10_vs_qwen_ar", "qwen_inst_ar_t10", "dream_c10_t10"),
        ("matched_t10_llada_base_vs_llama_base", "llama_base_ar_t10", "llada_base_c00_t10"),
        ("matched_t10_dream_base_vs_qwen_base", "qwen_base_ar_t10", "dream_base_c00_t10"),
        ("temp_effect_llada_c10_t10_vs_t06", "llada_c10_t06", "llada_c10_t10"),
        ("temp_effect_dream_c10_t10_vs_t06", "dream_c10_t06", "dream_c10_t10"),
        ("temp_effect_llada_base_t10_vs_t06", "llada_base_c00_t06", "llada_base_c00_t10"),
        ("temp_effect_dream_base_t10_vs_t06", "dream_base_c00_t06", "dream_base_c00_t10"),
        ("temp_effect_llama_ar_t10_vs_t06", "llama_inst_ar_t06", "llama_inst_ar_t10"),
        ("temp_effect_qwen_ar_t10_vs_t06", "qwen_inst_ar_t06", "qwen_inst_ar_t10"),
    ]
    diagnostic_eoser = [
        ("eoser_cost_dream_t06", "dream_c00_t06", "dream_c10_t06"),
        ("eoser_cost_dream_t10", "dream_c00_t10", "dream_c10_t10"),
        ("eoser_cost_llada_t06", "llada_c00_t06", "llada_c10_t06"),
        ("eoser_cost_llada_t10", "llada_c00_t10", "llada_c10_t10"),
    ]
    return primary, diagnostic_eoser


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mt-root", type=Path, default=ROOT / "results" / "phase_b_matched_temp" / "val_unseen")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "phase_b_matched_temp")
    parser.add_argument("--ppl-json", type=Path, default=ROOT / "results" / "phase_b_matched_temp" / "card1_geoppl_summary.json")
    parser.add_argument("--compute-ppl", action="store_true", help="Compute Mistral-7B-v0.3 GeoPPL on all runs and save --ppl-json")
    parser.add_argument("--ppl-precision", default="nf4", choices=("nf4", "bf16"))
    args = parser.parse_args()

    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    cov_qids = list(manifest["splits"]["coverageqa"]["val_unseen"])
    inf_qids = list(manifest["splits"]["infinity_chat100"]["val_unseen"])
    covqa_meta = {r["id"]: r for r in load_frozen_dataset("coverageqa") if r["id"] in set(cov_qids)}
    short_meta = {r["id"]: r for r in select_items(["short_suite"], "short_suite")}

    val_runs = resolve_run_registry(args.mt_root)
    k32_runs = resolve_k32_registry(args.mt_root)
    short_runs = resolve_short_registry(args.mt_root)

    encode_bge, bge_mdl = load_bge_embedder("cuda" if torch.cuda.is_available() else "cpu")

    val_results: dict[str, Any] = {}
    cov_cache: dict[str, dict[str, Any]] = {}
    for key, pf in sorted(val_runs.items()):
        cov_qd = extract_covqa_matched_groups_per_question(pf, covqa_meta, k_limit=8)
        cov_cache[key] = cov_qd
        cov_s = summarize_covqa_run(cov_qd, k_eval=8)
        recalls = [len(set(cov_qd[q]["valid_hits"])) / cov_qd[q]["n_groups_gt"] for q in cov_qids]
        accs = [len(cov_qd[q]["valid_hits"]) / 8.0 for q in cov_qids]
        cov_s["coverage_recall_ci"] = bootstrap_ci(recalls, n_boot=5000, seed=42)
        cov_s["per_draw_accuracy_ci"] = bootstrap_ci(accs, n_boot=5000, seed=42)
        cov_s["per_prompt_recall"] = {q: r for q, r in zip(cov_qids, recalls)}
        inf_s = score_infchat_run(pf, inf_qids, encode_bge)
        val_results[key] = {"covqa": cov_s, "infchat": inf_s}

    del bge_mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    k32_results = {}
    for key, pf in sorted(k32_runs.items()):
        cov_qd32 = extract_covqa_matched_groups_per_question(pf, covqa_meta, k_limit=32)
        k32_results[key] = compute_k_scaling_and_4chunk_stability(cov_qd32, n_perm_avg=500, seed=42)

    short_results = {key: score_short_run(pf, short_meta) for key, pf in sorted(short_runs.items())}

    # Key paired contrasts (B - A), Holm-adjusted separately per family
    primary_specs, diag_specs = build_contrast_specs()
    contrasts: dict[str, Any] = {}
    diag_contrasts: dict[str, Any] = {}

    def _run_family(specs: list[tuple[str, str, str]], target: dict[str, Any]) -> None:
        raw_p_list: list[tuple[str, float]] = []
        for cname, key_a, key_b in specs:
            if key_a not in val_results or key_b not in val_results:
                continue
            rec_a = np.array([val_results[key_a]["covqa"]["per_prompt_recall"][q] for q in cov_qids])
            rec_b = np.array([val_results[key_b]["covqa"]["per_prompt_recall"][q] for q in cov_qids])
            svp_a = np.array([val_results[key_a]["infchat"]["per_prompt"][q]["sym_valid_pair"] for q in inf_qids])
            svp_b = np.array([val_results[key_b]["infchat"]["per_prompt"][q]["sym_valid_pair"] for q in inf_qids])
            rep_a = np.array([val_results[key_a]["infchat"]["per_prompt"][q]["rep4"] for q in inf_qids])
            rep_b = np.array([val_results[key_b]["infchat"]["per_prompt"][q]["rep4"] for q in inf_qids])
            p_rec = exact_mc_paired_perm_p(rec_a, rec_b)
            p_svp = exact_mc_paired_perm_p(svp_a, svp_b)
            p_rep = exact_mc_paired_perm_p(rep_a, rep_b)
            rare = compute_prompt_matched_rarefaction_pair(cov_cache[key_b], cov_cache[key_a], n_mc=500, seed=42)
            target[cname] = {
                "a": key_a,
                "b": key_b,
                "delta_cov_recall": bootstrap_ci(rec_b - rec_a, n_boot=5000, seed=42),
                "p_cov_recall": p_rec,
                "delta_svp": bootstrap_ci(svp_b - svp_a, n_boot=5000, seed=42),
                "p_svp": p_svp,
                "delta_rep4": bootstrap_ci(rep_b - rep_a, n_boot=5000, seed=42),
                "p_rep4": p_rep,
                "equal_hit_rarefaction_b_minus_a": rare,
            }
            raw_p_list.append((cname, p_rec))
        if raw_p_list:
            adj = holm_bonferroni([p for _, p in raw_p_list])
            for (cname, _), p_h in zip(raw_p_list, adj):
                target[cname]["p_holm_cov_recall"] = p_h

    _run_family(primary_specs, contrasts)
    _run_family(diag_specs, diag_contrasts)

    ppl_map: dict[str, float] = {}
    if args.compute_ppl:
        proto = load_protocol(ROOT / "configs" / "r6_protocol.yaml")
        ppl_model_id = proto["models"]["evaluator"]["external_ppl"]
        scorer = ExternalPPLScorer(ppl_model_id, proto, precision=args.ppl_precision)
        inf_set = set(inf_qids)
        for key, pf in sorted(val_runs.items()):
            nll_vals = []
            for ln in pf.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                if row.get("dataset") == "infinity_chat100" and row.get("id") in inf_set:
                    nlls = scorer.score_nlls(list(row["predictions"])[:8])
                    ps = summarize_ppl_from_nlls(nlls)
                    if ps["n_valid"] > 0:
                        nll_vals.append(ps["mean_nll"])
            cppl = summarize_corpus_ppl_from_nlls(nll_vals, n_boot=2000)
            ppl_map[key] = float(cppl["mean"])
            print(f"[PPL] {key}: GeoPPL={ppl_map[key]:.2f}")
        scorer.unload()
        args.ppl_json.parent.mkdir(parents=True, exist_ok=True)
        args.ppl_json.write_text(
            json.dumps({"ppl_model": ppl_model_id, "precision": args.ppl_precision, "geoppl_by_run": ppl_map}, indent=2) + "\n",
            encoding="utf-8",
        )
    elif args.ppl_json.exists():
        ppl_raw = json.loads(args.ppl_json.read_text(encoding="utf-8"))
        ppl_map = {k: float(v) for k, v in ppl_raw.get("geoppl_by_run", ppl_raw).items() if isinstance(v, (int, float))}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "val_unseen": val_results,
        "k32": k32_results,
        "short_suite": short_results,
        "contrasts": contrasts,
        "eoser_contrasts": diag_contrasts,
        "geoppl_by_run": ppl_map,
    }
    (args.out_dir / "matched_temp_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# Card 1: Matched-Temperature Control Report (`val_unseen`, Native BF16)",
        "",
        "## 1. Main `val_unseen` Summary (`K=8`)",
        "",
        "| Run | `Cov Empty` | `Cov Hits` | `Cov Groups (Sum/20q)` | `Cov Recall@8` | `Inf Clean%` | `Pairwise Cos ↓` | `SymValidPair ↑` | `Rep4%` | `GeoPPL` | `ShortComp` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key in sorted(val_results):
        c = val_results[key]["covqa"]
        inf = val_results[key]["infchat"]
        sc = short_results.get(key, {}).get("compliance", {}).get("mean")
        sc_str = f"{sc:.3f}" if sc is not None else "—"
        ppl_val = ppl_map.get(key)
        ppl_str = f"{ppl_val:.2f}" if ppl_val is not None else "—"
        lines.append(
            f"| `{key}` | {c['empty_draws']} | {c['valid_hits']} | **{c['distinct_groups']}** | "
            f"{c['coverage_recall_ci']['mean']:.3f} | {inf['clean_rate']['mean']:.3f} | "
            f"{inf['mean_pairwise_cos']['mean']:.3f} | **{inf['sym_valid_pair']['mean']:.3f}** | "
            f"{inf['mean_rep4']['mean']:.4f} | {ppl_str} | {sc_str} |"
        )
    lines.extend([
        "",
        "## 2. Paired Matched-Temperature & Sensitivity Contrasts (`b - a`)",
        "",
        "| Contrast (`b - a`) | `ΔCovRecall@8 [95% CI]` | `p_raw` | `p_holm` | `Rarefaction ΔGrps (B-A)` | `ΔSymValidPair [95% CI]` | `ΔRep4 [95% CI]` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cname, d in contrasts.items():
        dr = d["delta_cov_recall"]
        ds = d["delta_svp"]
        dp = d["delta_rep4"]
        rf = d["equal_hit_rarefaction_b_minus_a"]["mean_prompt_diff_a_minus_b"]
        lines.append(
            f"| `{cname}` | {dr['mean']:+.3f} [{dr['ci_low']:+.3f}, {dr['ci_high']:+.3f}] | "
            f"{d['p_cov_recall']:.4f} | {d['p_holm_cov_recall']:.4f} | "
            f"{rf['mean']:+.2f} [{rf['ci_low']:+.2f}, {rf['ci_high']:+.2f}] | "
            f"{ds['mean']:+.3f} [{ds['ci_low']:+.3f}, {ds['ci_high']:+.3f}] | "
            f"{dp['mean']:+.4f} [{dp['ci_low']:+.4f}, {dp['ci_high']:+.4f}] |"
        )
    if diag_contrasts:
        lines.extend([
            "",
            "## 2b. Diagnostic `EOSER (C10) − C00` Contrasts (`b - a`, Separate Holm Family)",
            "",
            "| Contrast (`b - a`) | `ΔCovRecall@8 [95% CI]` | `p_raw` | `p_holm` | `Rarefaction ΔGrps (B-A)` | `ΔSymValidPair [95% CI]` (`p_raw`) | `ΔRep4 [95% CI]` (`p_raw`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for cname, d in diag_contrasts.items():
            dr = d["delta_cov_recall"]
            ds = d["delta_svp"]
            dp = d["delta_rep4"]
            rf = d["equal_hit_rarefaction_b_minus_a"]["mean_prompt_diff_a_minus_b"]
            lines.append(
                f"| `{cname}` | {dr['mean']:+.3f} [{dr['ci_low']:+.3f}, {dr['ci_high']:+.3f}] | "
                f"{d['p_cov_recall']:.4f} | {d['p_holm_cov_recall']:.4f} | "
                f"{rf['mean']:+.2f} [{rf['ci_low']:+.2f}, {rf['ci_high']:+.2f}] | "
                f"{ds['mean']:+.3f} [{ds['ci_low']:+.3f}, {ds['ci_high']:+.3f}] ({d['p_svp']:.4f}) | "
                f"{dp['mean']:+.4f} [{dp['ci_low']:+.4f}, {dp['ci_high']:+.4f}] ({d['p_rep4']:.4f}) |"
            )
    if k32_results:
        lines.extend([
            "",
            "## 3. `K = 8 -> 32` Scaling (`CovQA val_unseen`)",
            "",
            "| Run | `4-Chunk K=8` | `K=8` | `K=16` | `K=24` | `K=32` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for key, kr in sorted(k32_results.items()):
            chunks = [c["distinct_groups"] for c in kr["chunk_blocks_k8"]]
            ks_map = kr["k_scaling"]
            lines.append(
                f"| `{key}` | `{chunks}` | "
                f"{ks_map['K8']['perm_avg_distinct_groups']:.2f} | "
                f"{ks_map['K16']['perm_avg_distinct_groups']:.2f} | "
                f"{ks_map['K24']['perm_avg_distinct_groups']:.2f} | "
                f"**{ks_map['K32']['perm_avg_distinct_groups']:.2f}** |"
            )

    (args.out_dir / "MATCHED_TEMP_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {args.out_dir / 'MATCHED_TEMP_REPORT.md'}")


if __name__ == "__main__":
    main()
