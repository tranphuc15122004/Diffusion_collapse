"""Phase A Group 2 Zero-GPU Supplemental Analytics Engine.

Computes verified CoverageQA and INFINITY-CHAT diagnostics on `val_unseen` (20q each)
with strict zero-leakage checking against `docs/SPLIT_MANIFEST.json`:
  1. Same-weight & matched-temperature (T=0.6) exact hypergeometric equal-hit rarefaction
     (with Holm-Bonferroni correction within Family A and Family B).
  2. Per-question concentration diagnostics (Top-1 Mode Share, single-mode collapse rate,
     >=75% mode share rate, Effective Modes exp(H), normalized entropy, unique/hit)
     and G_q stratification (narrow <=5, mid 6-15, wide >15) at K=8 and K=32.
  3. Matched-temperature K=8 -> 32 scaling, marginal discovery rates, empty/valid counts,
     exact run_meta temperature & steps_ratio provenance, and 4-chunk K=8 stability.
  4. INFINITY-CHAT dual-mode summary (Yield Loss vs Semantic Concentration) + short_suite.

Output: results/phase_b0/nhom_02_supplemental_stats.json
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_b0_closure import (
    compute_k_scaling_and_4chunk_stability,
    compute_prompt_matched_rarefaction_pair,
    extract_covqa_matched_groups_per_question,
    summarize_covqa_run,
)
from src.data_utils import load_frozen_dataset
from src.metrics.stats import bootstrap_ci, holm_bonferroni

RUN_SPECS: dict[str, str] = {
    # K=8, T=0.6, T=L/2 (steps_ratio=0.5)
    "ws5_val_dream_c00_thalf": "results/phase_a5_ws5/ws5_s2_dream/ws5_val_dream_c00_thalf/predictions.jsonl",
    "ws5_val_dream_c11_thalf": "results/phase_a5_ws5/ws5_s2_dream/ws5_val_dream_c11_thalf/predictions.jsonl",
    "ws5_val_dream_on_on_thalf": "results/phase_a5_ws5/ws5_s2_dream/ws5_val_dream_on_on_thalf/predictions.jsonl",
    "ws5_val_dream_daedal": "results/phase_a5_ws5/ws5_s2_dream/ws5_val_dream_daedal/predictions.jsonl",
    "b0_val_dream_c10_thalf": "results/phase_b0/b0_s2_dream/b0_val_dream_c10_thalf/predictions.jsonl",
    "ws5_val_llada_c00_thalf": "results/phase_a5_ws5/ws5_s2_llada/ws5_val_llada_c00_thalf/predictions.jsonl",
    "ws5_val_llada_c11_thalf": "results/phase_a5_ws5/ws5_s2_llada/ws5_val_llada_c11_thalf/predictions.jsonl",
    "ws5_val_llada_on_on_thalf": "results/phase_a5_ws5/ws5_s2_llada/ws5_val_llada_on_on_thalf/predictions.jsonl",
    "ws5_val_llada_daedal": "results/phase_a5_ws5/ws5_s2_llada/ws5_val_llada_daedal/predictions.jsonl",
    "b0_val_llada_c10_thalf": "results/phase_b0/b0_s2_llada/b0_val_llada_c10_thalf/predictions.jsonl",
    # K=8, T=0.6, T=L (steps_ratio=None)
    "b0_val_dream_c00_tfull": "results/phase_b0/b0_s2_dream/b0_val_dream_c00_tfull/predictions.jsonl",
    "b0_val_dream_c10_tfull": "results/phase_b0/b0_s2_dream/b0_val_dream_c10_tfull/predictions.jsonl",
    "ws5_val_dream_c11_tfull": "results/phase_a5_ws5/ws5_s2_dream/ws5_val_dream_c11_tfull/predictions.jsonl",
    "ws5_val_dream_const05_tfull": "results/phase_a5_ws5/ws5_s2_dream/ws5_val_dream_const05_tfull/predictions.jsonl",
    "b0_val_llada_c00_tfull": "results/phase_b0/b0_s2_llada/b0_val_llada_c00_tfull/predictions.jsonl",
    "b0_val_llada_c10_tfull": "results/phase_b0/b0_s2_llada/b0_val_llada_c10_tfull/predictions.jsonl",
    "ws5_val_llada_c11_tfull": "results/phase_a5_ws5/ws5_s2_llada/ws5_val_llada_c11_tfull/predictions.jsonl",
    "ws5_val_llada_const05_tfull": "results/phase_a5_ws5/ws5_s2_llada/ws5_val_llada_const05_tfull/predictions.jsonl",
    # K=8 AR references (T=0.6 and T=1.0)
    "val_qwen_inst_ar_t06": "results/phase_b_matched_temp/val_unseen/val_qwen_inst_ar_t06/predictions.jsonl",
    "val_llama_inst_ar_t06": "results/phase_b_matched_temp/val_unseen/val_llama_inst_ar_t06/predictions.jsonl",
    "ws5_val_qwen_ar_t10": "results/phase_a5_ws5/ws5_s2_dream/ws5_val_qwen_ar_t10/predictions.jsonl",
    "ws5_val_llama_ar_t10": "results/phase_a5_ws5/ws5_s2_llada/ws5_val_llama_ar_t10/predictions.jsonl",
    # K=32 runs
    "b0_e58_dream_c00_k32": "results/phase_b0/b0_s3_dream/b0_e58_dream_c00_k32/predictions.jsonl",
    "b0_e58_dream_c11_k32": "results/phase_b0/b0_s3_dream/b0_e58_dream_c11_k32/predictions.jsonl",
    "b0_e58_llada_c00_k32": "results/phase_b0/b0_s3_llada_phuclk30/b0_e58_llada_c00_k32/predictions.jsonl",
    "b0_e58_llada_c11_k32": "results/phase_b0/b0_s3_llada_phuclk30/b0_e58_llada_c11_k32/predictions.jsonl",
    "b0_e58_llada_const05_k32": "results/phase_b0/b0_s3_llada_phuclk30/b0_e58_llada_const05_k32/predictions.jsonl",
    "k32_qwen_inst_ar_t06": "results/phase_b_matched_temp/val_unseen/k32_qwen_inst_ar_t06/predictions.jsonl",
    "k32_llama_inst_ar_t06": "results/phase_b_matched_temp/val_unseen/k32_llama_inst_ar_t06/predictions.jsonl",
    "k32_dream_c10_thalf_t10": "results/phase_b_matched_temp/val_unseen/k32_dream_c10_thalf_t10/predictions.jsonl",
    "k32_llada_c10_thalf_t10": "results/phase_b_matched_temp/val_unseen/k32_llada_c10_thalf_t10/predictions.jsonl",
    "b0_e58_qwen_ar_k32": "results/phase_b0/b0_s3_dream/b0_e58_qwen_ar_k32/predictions.jsonl",
    "b0_e58_llama_ar_k32": "results/phase_b0/b0_s3_llama_k32/b0_e58_llama_ar_k32/predictions.jsonl",
}

FAMILY_A_PAIRS = [
    ("llada_c00_tfull_vs_llada_const05_tfull", "b0_val_llada_c00_tfull", "ws5_val_llada_const05_tfull", "T=0.6, T=L"),
    ("llada_c10_tfull_vs_llada_const05_tfull", "b0_val_llada_c10_tfull", "ws5_val_llada_const05_tfull", "T=0.6, T=L"),
    ("llada_c11_tfull_vs_llada_const05_tfull", "ws5_val_llada_c11_tfull", "ws5_val_llada_const05_tfull", "T=0.6, T=L"),
    ("llada_c00_thalf_vs_llada_on_on_thalf", "ws5_val_llada_c00_thalf", "ws5_val_llada_on_on_thalf", "T=0.6, T=L/2"),
    ("llada_c11_thalf_vs_llada_c00_thalf", "ws5_val_llada_c11_thalf", "ws5_val_llada_c00_thalf", "T=0.6, T=L/2"),
    ("dream_c00_tfull_vs_dream_const05_tfull", "b0_val_dream_c00_tfull", "ws5_val_dream_const05_tfull", "T=0.6, T=L"),
    ("dream_c10_tfull_vs_dream_const05_tfull", "b0_val_dream_c10_tfull", "ws5_val_dream_const05_tfull", "T=0.6, T=L"),
    ("dream_c00_thalf_vs_dream_on_on_thalf", "ws5_val_dream_c00_thalf", "ws5_val_dream_on_on_thalf", "T=0.6, T=L/2"),
    ("dream_c00_thalf_vs_dream_daedal", "ws5_val_dream_c00_thalf", "ws5_val_dream_daedal", "T=0.6 (DAEDAL adaptive)"),
    ("dream_c11_thalf_vs_dream_c00_thalf", "ws5_val_dream_c11_thalf", "ws5_val_dream_c00_thalf", "T=0.6, T=L/2"),
]

FAMILY_B_PAIRS = [
    ("llada_c00_thalf_vs_llama_ar_t06", "ws5_val_llada_c00_thalf", "val_llama_inst_ar_t06", "T=0.6"),
    ("llada_c11_thalf_vs_llama_ar_t06", "ws5_val_llada_c11_thalf", "val_llama_inst_ar_t06", "T=0.6"),
    ("llada_const05_tfull_vs_llama_ar_t06", "ws5_val_llada_const05_tfull", "val_llama_inst_ar_t06", "T=0.6 (LLaDA T=L)"),
    ("dream_c00_thalf_vs_qwen_ar_t06", "ws5_val_dream_c00_thalf", "val_qwen_inst_ar_t06", "T=0.6"),
    ("dream_const05_tfull_vs_qwen_ar_t06", "ws5_val_dream_const05_tfull", "val_qwen_inst_ar_t06", "T=0.6 (Dream T=L)"),
]

HISTORICAL_T10_REF_PAIRS = [
    ("llada_c11_tfull_vs_llama_ar_t10", "ws5_val_llada_c11_tfull", "ws5_val_llama_ar_t10", "cross-temp: T=0.6 vs T=1.0"),
    ("dream_c11_thalf_vs_qwen_ar_t10", "ws5_val_dream_c11_thalf", "ws5_val_qwen_ar_t10", "cross-temp: T=0.6 vs T=1.0"),
]

K32_RUN_KEYS = [
    "b0_e58_dream_c00_k32",
    "b0_e58_dream_c11_k32",
    "b0_e58_llada_c00_k32",
    "b0_e58_llada_c11_k32",
    "b0_e58_llada_const05_k32",
    "k32_qwen_inst_ar_t06",
    "k32_llama_inst_ar_t06",
    "k32_dream_c10_thalf_t10",
    "k32_llada_c10_thalf_t10",
    "b0_e58_qwen_ar_k32",
    "b0_e58_llama_ar_k32",
]


def read_run_meta(pred_path: Path) -> dict[str, Any]:
    meta_path = pred_path.parent / "run_meta.json"
    if not meta_path.exists():
        return {}
    m = json.loads(meta_path.read_text(encoding="utf-8"))
    return {
        "model": m.get("model"),
        "temperature": m.get("temperature"),
        "steps": m.get("steps"),
        "steps_ratio": m.get("steps_ratio"),
        "k": m.get("k"),
        "seed": m.get("seed"),
        "gen_length": m.get("gen_length"),
        "eos_mode": m.get("eos_mode"),
        "top_p": m.get("top_p"),
    }


def compute_concentration_diagnostics(
    q_data: dict[str, dict[str, Any]],
    k_limit: int,
) -> dict[str, Any]:
    """Compute per-question concentration metrics and G_q stratification."""
    top1_shares: list[float] = []
    single_mode_flags: list[float] = []
    ge75_flags: list[float] = []
    eff_modes: list[float] = []
    norm_ents: list[float] = []
    uniq_per_hit: list[float] = []

    strata_defs = [
        ("narrow_le5", lambda g: g <= 5),
        ("mid_6_15", lambda g: 6 <= g <= 15),
        ("wide_gt15", lambda g: g > 15),
    ]
    strata_buckets: dict[str, dict[str, Any]] = {
        name: {
            "n_questions": 0,
            "n_hits_ge2": 0,
            "total_draws": 0,
            "total_empty": 0,
            "total_valid_hits": 0,
            "total_distinct_groups": 0,
            "_top1": [],
            "_eff": [],
        }
        for name, _ in strata_defs
    }

    for qid in sorted(q_data):
        info = q_data[qid]
        g_gt = int(info["n_groups_gt"])
        sl = info["matched"][:k_limit]
        hits = [g for g in sl if g is not None]
        n_h = len(hits)
        n_e = int(info["n_empty"]) if k_limit == info["n_draws"] else sum(1 for g in sl if g is None)
        # Note: matched entries are None for both empty and unmatched; compute exact empty only when k_limit==full
        counts = Counter(hits)
        n_u = len(counts)

        # Match stratum
        st_name = next(name for name, fn in strata_defs if fn(g_gt))
        sb = strata_buckets[st_name]
        sb["n_questions"] += 1
        sb["total_draws"] += len(sl)
        sb["total_empty"] += n_e if k_limit == info["n_draws"] else 0
        sb["total_valid_hits"] += n_h
        sb["total_distinct_groups"] += n_u

        if n_h >= 2:
            top1 = max(counts.values()) / n_h
            ent = -sum((c / n_h) * math.log(c / n_h) for c in counts.values())
            eff = math.exp(ent)
            top1_shares.append(top1)
            single_mode_flags.append(1.0 if n_u == 1 else 0.0)
            ge75_flags.append(1.0 if top1 >= 0.75 else 0.0)
            eff_modes.append(eff)
            uniq_per_hit.append(n_u / n_h)
            sb["n_hits_ge2"] += 1
            sb["_top1"].append(top1)
            sb["_eff"].append(eff)
            max_u = min(n_h, g_gt)
            if max_u >= 2:
                norm_ents.append(ent / math.log(max_u))

    strat_out: dict[str, Any] = {}
    for name, _ in strata_defs:
        sb = strata_buckets[name]
        strat_out[name] = {
            "n_questions": sb["n_questions"],
            "n_hits_ge2": sb["n_hits_ge2"],
            "total_draws": sb["total_draws"],
            "total_valid_hits": sb["total_valid_hits"],
            "total_distinct_groups": sb["total_distinct_groups"],
            "mean_top1_mode_share": round(float(np.mean(sb["_top1"])), 4) if sb["_top1"] else None,
            "mean_effective_modes": round(float(np.mean(sb["_eff"])), 4) if sb["_eff"] else None,
        }

    return {
        "k_limit": k_limit,
        "n_hits_ge2": len(top1_shares),
        "n_norm_ent_eligible": len(norm_ents),
        "mean_top1_mode_share": bootstrap_ci(top1_shares, n_boot=5000, seed=42) if top1_shares else None,
        "frac_single_mode_collapse": round(float(np.mean(single_mode_flags)), 4) if single_mode_flags else None,
        "count_single_mode_collapse": int(sum(single_mode_flags)),
        "frac_ge75_mode_share": round(float(np.mean(ge75_flags)), 4) if ge75_flags else None,
        "count_ge75_mode_share": int(sum(ge75_flags)),
        "mean_effective_modes": round(float(np.mean(eff_modes)), 4) if eff_modes else None,
        "mean_norm_entropy": round(float(np.mean(norm_ents)), 4) if norm_ents else None,
        "mean_unique_per_hit": round(float(np.mean(uniq_per_hit)), 4) if uniq_per_hit else None,
        "g_q_stratification": strat_out,
    }


def run_rarefaction_family(
    specs: list[tuple[str, str, str, str]],
    q_cache: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    p_raws: list[float] = []
    keys: list[str] = []
    for label, key_a, key_b, note in specs:
        res = compute_prompt_matched_rarefaction_pair(q_cache[key_a], q_cache[key_b])
        res["run_a"] = key_a
        res["run_b"] = key_b
        res["setting_note"] = note
        results[label] = res
        p_raws.append(res["p_val_sign_flip"])
        keys.append(label)
    p_holms = holm_bonferroni(p_raws)
    for k, ph in zip(keys, p_holms):
        results[k]["p_holm_sign_flip"] = round(float(ph), 6)
    return results


def build_infchat_dual_mode(
    s4_data: dict[str, Any],
    mt_data: dict[str, Any],
) -> dict[str, Any]:
    """Assemble verified INFINITY-CHAT val_unseen dual-mode table + short_suite compliance."""
    s4_val = s4_data["val_unseen"]
    s4_short = s4_data["short_suite"]
    mt_val = mt_data["val_unseen"]
    mt_short = mt_data["short_suite"]
    mt_ppl = mt_data["geoppl_by_run"]

    def _from_s4(label: str, s4_key: str, short_key: str | None, temp: float, steps_lbl: str) -> dict[str, Any]:
        inf = s4_val[s4_key]["infchat"]
        sc = s4_short[short_key]["compliance"]["mean"] if short_key and short_key in s4_short else None
        return {
            "label": label,
            "source": f"phase_a_s4_complete.json:{s4_key}",
            "temperature": temp,
            "steps": steps_lbl,
            "empty_rate": round(float(inf["empty_rate"]["mean"]), 4),
            "short_lt12w": round(float(inf["short_lt12w"]["mean"]), 4),
            "sym_clean": round(float(inf["sym_clean"]["mean"]), 4),
            "cond_dissim": round(float(inf["cond_dissim"]["mean"]), 4),
            "n_common_cond_dissim": int(inf["n_common_cond_dissim"]),
            "sym_valid_pair": round(float(inf["sym_valid_pair"]["mean"]), 4),
            "mean_rep4": round(float(inf["mean_rep4"]["mean"]), 4),
            "macro_geo_ppl": round(float(inf["macro_geo_ppl"]), 2),
            "short_suite_compliance": round(float(sc), 4) if sc is not None else None,
        }

    def _from_mt(label: str, mt_key: str, temp: float, steps_lbl: str) -> dict[str, Any]:
        inf = mt_val[mt_key]["infchat"]
        sc = mt_short[mt_key]["compliance"]["mean"] if mt_key in mt_short else None
        return {
            "label": label,
            "source": f"matched_temp_report.json:{mt_key}",
            "temperature": temp,
            "steps": steps_lbl,
            "empty_rate": round(float(inf["empty_rate"]["mean"]), 4) if "empty_rate" in inf else None,
            "short_lt12w": None,
            "sym_clean": round(float(inf["clean_rate"]["mean"]), 4),
            "cond_dissim": None,
            "pairwise_cos": round(float(inf["mean_pairwise_cos"]["mean"]), 4),
            "sym_valid_pair": round(float(inf["sym_valid_pair"]["mean"]), 4),
            "mean_rep4": round(float(inf["mean_rep4"]["mean"]), 4) if "mean_rep4" in inf else None,
            "macro_geo_ppl": round(float(mt_ppl[mt_key]), 2),
            "short_suite_compliance": round(float(sc), 4) if sc is not None else None,
        }

    def _extract_mt_empty_rep4(entry: dict[str, Any], mt_key: str) -> dict[str, Any]:
        per_p = mt_val[mt_key]["infchat"].get("per_prompt", {})
        if per_p:
            empties = [v["empty_rate"] for v in per_p.values() if "empty_rate" in v]
            rep4s = [v["rep4"] for v in per_p.values() if "rep4" in v]
            if empties:
                entry["empty_rate"] = round(float(np.mean(empties)), 4)
            if rep4s:
                entry["mean_rep4"] = round(float(np.mean(rep4s)), 4)
        return entry

    rows = [
        _from_s4("Dream C00 (T=L/2, T=0.6)", "ws5_val_dream_c00_thalf", "ws5_short_dream_c00_thalf", 0.6, "T=L/2"),
        _from_s4("Dream C10 EOSER (T=L/2, T=0.6)", "b0_val_dream_c10_thalf", "b0_short_dream_c10_thalf", 0.6, "T=L/2"),
        _from_s4("Dream C11 E+T (T=L/2, T=0.6)", "ws5_val_dream_c11_thalf", "ws5_short_dream_c11_thalf", 0.6, "T=L/2"),
        _from_s4("Dream DAEDAL (T=0.6)", "ws5_val_dream_daedal", "ws5_short_dream_daedal", 0.6, "adaptive"),
        _from_s4("Dream const05 (T=L, T=0.6)", "ws5_val_dream_const05_tfull", "ws5_short_dream_const05_tfull", 0.6, "T=L"),
        _extract_mt_empty_rep4(_from_mt("Qwen2.5-7B-Inst AR (T=0.6)", "qwen_inst_ar_t06", 0.6, "AR"), "qwen_inst_ar_t06"),
        _from_s4("Qwen2.5-7B-Inst AR (T=1.0)", "ws5_val_qwen_ar_t10", "ws5_short_qwen_ar_t10", 1.0, "AR"),
        _from_s4("LLaDA C00 (T=L/2, T=0.6)", "ws5_val_llada_c00_thalf", "ws5_short_llada_c00_thalf", 0.6, "T=L/2"),
        _from_s4("LLaDA C10 EOSER (T=L/2, T=0.6)", "b0_val_llada_c10_thalf", "b0_short_llada_c10_thalf", 0.6, "T=L/2"),
        _from_s4("LLaDA C11 E+T (T=L/2, T=0.6)", "ws5_val_llada_c11_thalf", "ws5_short_llada_c11_thalf", 0.6, "T=L/2"),
        _from_s4("LLaDA DAEDAL (T=0.6)", "ws5_val_llada_daedal", "ws5_short_llada_daedal", 0.6, "adaptive"),
        _from_s4("LLaDA const05 (T=L, T=0.6)", "ws5_val_llada_const05_tfull", "ws5_short_llada_const05_tfull", 0.6, "T=L"),
        _extract_mt_empty_rep4(_from_mt("Llama-3.1-8B-Inst AR (T=0.6)", "llama_inst_ar_t06", 0.6, "AR"), "llama_inst_ar_t06"),
        _from_s4("Llama-3.1-8B-Inst AR (T=1.0)", "ws5_val_llama_ar_t10", "ws5_short_llama_ar_t10", 1.0, "AR"),
    ]
    return {"rows": rows}


def main() -> None:
    manifest = json.loads((ROOT / "docs/SPLIT_MANIFEST.json").read_text(encoding="utf-8"))
    val_ids = set(manifest["splits"]["coverageqa"]["val_unseen"])
    test_ids = set(manifest["splits"]["coverageqa"]["test_unseen"])
    assert len(val_ids) == 20, f"Expected 20 val_unseen CoverageQA IDs, got {len(val_ids)}"
    assert len(val_ids & test_ids) == 0, "SPLIT_MANIFEST val/test overlap!"

    covqa_meta = {r["id"]: r for r in load_frozen_dataset("coverageqa")}
    # Pre-check metadata has all val_ids
    missing_meta = val_ids - set(covqa_meta)
    assert not missing_meta, f"Missing CoverageQA metadata for {missing_meta}"

    # Verify strict zero-leakage and load all runs
    q_cache: dict[str, dict[str, dict[str, Any]]] = {}
    run_meta_cache: dict[str, dict[str, Any]] = {}
    covqa_k8_table: dict[str, Any] = {}
    concentration_k8: dict[str, Any] = {}

    for key, rel_path in RUN_SPECS.items():
        p = ROOT / rel_path
        if not p.exists():
            raise FileNotFoundError(f"Missing required predictions file: {p}")
        qd = extract_covqa_matched_groups_per_question(p, covqa_meta)
        qids = set(qd.keys())
        leaked = qids & test_ids
        assert not leaked, f"TEST LEAKAGE in {key}: {sorted(leaked)}"
        assert qids == val_ids, f"Run {key} IDs mismatch val_unseen: missing={sorted(val_ids - qids)}, extra={sorted(qids - val_ids)}"
        q_cache[key] = qd
        run_meta_cache[key] = read_run_meta(p)
        if key not in K32_RUN_KEYS:
            s = summarize_covqa_run(qd, k_eval=8)
            s["empty_draws_k8"] = sum(sum(1 for pred_i in range(8) if qd[q]["matched"][pred_i] is None) for q in qd)
            # Recompute exact empty draws at K=8 from raw predictions
            raw_empty = 0
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec["dataset"] == "coverageqa":
                    raw_empty += sum(1 for pr in rec["predictions"][:8] if not (pr or "").strip())
            s["empty_draws"] = int(raw_empty)
            del s["empty_draws_k8"]
            s["run_meta"] = run_meta_cache[key]
            covqa_k8_table[key] = s
            concentration_k8[key] = compute_concentration_diagnostics(qd, k_limit=8)

    # Exact rarefaction families
    rarefaction_family_a = run_rarefaction_family(FAMILY_A_PAIRS, q_cache)
    rarefaction_family_b = run_rarefaction_family(FAMILY_B_PAIRS, q_cache)
    rarefaction_hist_t10 = run_rarefaction_family(HISTORICAL_T10_REF_PAIRS, q_cache)

    # Load matched_temp_report.json & phase_a_s4_complete.json
    mt_data = json.loads((ROOT / "results/phase_b_matched_temp/matched_temp_report.json").read_text(encoding="utf-8"))
    s4_data = json.loads((ROOT / "results/phase_b0/phase_a_s4_complete.json").read_text(encoding="utf-8"))

    # K=32 scaling + exact empty counts + concentration at K=32
    k32_summary: dict[str, Any] = {}
    concentration_k32: dict[str, Any] = {}
    for key in K32_RUN_KEYS:
        qd = q_cache[key]
        p = ROOT / RUN_SPECS[key]
        k_res = compute_k_scaling_and_4chunk_stability(qd)
        empty_k32 = 0
        empty_c0 = 0
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["dataset"] == "coverageqa":
                preds = list(rec["predictions"])
                empty_k32 += sum(1 for pr in preds[:32] if not (pr or "").strip())
                empty_c0 += sum(1 for pr in preds[:8] if not (pr or "").strip())
        valid_k32 = int(k_res["k_scaling"]["K32"]["prefix_valid_hits"])
        k8_perm = float(k_res["k_scaling"]["K8"]["perm_avg_distinct_groups"])
        k32_tot = float(k_res["k_scaling"]["K32"]["prefix_distinct_groups"])
        k32_summary[key] = {
            "source": RUN_SPECS[key],
            "run_meta": run_meta_cache[key],
            "empty_draws_k32": int(empty_k32),
            "empty_draws_chunk0": int(empty_c0),
            "valid_hits_k32": valid_k32,
            "delta_k8_to_k32": round(k32_tot - k8_perm, 2),
            "marginal_per_8draws": round((k32_tot - k8_perm) / 3.0, 2),
            **k_res,
        }
        concentration_k32[key] = compute_concentration_diagnostics(qd, k_limit=32)

    # Pull dream_c10_t06_k32 and llada_c10_t06_k32 from matched_temp_report.json
    for mt_key, temp_val, steps_val in [
        ("dream_c10_t06_k32", 0.6, 0.5),
        ("llada_c10_t06_k32", 0.6, 0.5),
    ]:
        k_res = mt_data["k32"][mt_key]
        k8_perm = float(k_res["k_scaling"]["K8"]["perm_avg_distinct_groups"])
        k32_tot = float(k_res["k_scaling"]["K32"]["prefix_distinct_groups"])
        k32_summary[mt_key] = {
            "source": f"results/phase_b_matched_temp/matched_temp_report.json:k32.{mt_key}",
            "run_meta": {"temperature": temp_val, "steps_ratio": steps_val, "k": 32},
            "empty_draws_k32": None,
            "empty_draws_chunk0": None,
            "valid_hits_k32": int(k_res["k_scaling"]["K32"]["prefix_valid_hits"]),
            "delta_k8_to_k32": round(k32_tot - k8_perm, 2),
            "marginal_per_8draws": round((k32_tot - k8_perm) / 3.0, 2),
            **k_res,
        }

    # G_q stratum counts across val_unseen (20q)
    g_q_counts = Counter()
    for qid in sorted(val_ids):
        ng = len(covqa_meta[qid]["answers"])
        if ng <= 5:
            g_q_counts["narrow_le5"] += 1
        elif ng <= 15:
            g_q_counts["mid_6_15"] += 1
        else:
            g_q_counts["wide_gt15"] += 1

    output = {
        "zero_test_unseen_leakage": True,
        "n_val_unseen": len(val_ids),
        "n_runs_analyzed_from_jsonl": len(RUN_SPECS),
        "g_q_val_unseen_counts": dict(g_q_counts),
        "covqa_k8_summary": covqa_k8_table,
        "rarefaction_family_a_same_weight_matched_temp": rarefaction_family_a,
        "rarefaction_family_b_matched_temp_vs_ar": rarefaction_family_b,
        "rarefaction_historical_cross_temp_t10_ref": rarefaction_hist_t10,
        "concentration_k8": concentration_k8,
        "concentration_k32": concentration_k32,
        "k32_scaling_matched_temp": k32_summary,
        "infchat_dual_mode_val_unseen": build_infchat_dual_mode(s4_data, mt_data),
    }

    out_path = ROOT / "results/phase_b0/nhom_02_supplemental_stats.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[NHOM_02] Wrote {out_path} | zero_test_unseen_leakage=True | runs={len(RUN_SPECS)}")


if __name__ == "__main__":
    main()
