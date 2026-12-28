"""Phase A Group 3 Zero-GPU Forensic Audit Engine.

Extracts and stratifies all verified Group 3 (`Direct Causal EOS Interventions`) evidence
on `val_unseen` with strict zero-leakage checking against `docs/SPLIT_MANIFEST.json`:
  1. `WS-3 / E7` Interior vs Right-Edge stratification across all 4 BF16 JSON files
     (InfChat L=128 edge iff i* >= 126; CovQA L=64 edge iff i* >= 62), recomputing
     step-1 prompt-level spillover means/CIs and continuation rollouts (A vs C).
  2. Verbatim `E3` onset logit-flip stats (`T32` step 4, `T64` step 7) and causal Pos-0
     veto outcomes (`C01` vs `C01+veto`, `C11` vs `C11+veto`) with Holm-corrected p-values.
  3. Verbatim `InfChat No-Pos0 Bridge`, `pos0_eos_audit`, and Option A `distinct_k_valid`
     invariance on Dream (`nopos0` vs `pos0`).
  4. Clean qualitative examples illustrating true interior EOS contagion vs right-edge
     artifacts and `infchat_002` Pos-0 veto junk-token substitution.

Output: results/phase_b0/nhom_03_supplemental_stats.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics.stats import bootstrap_ci

WS3_SPECS = [
    ("infchat_dream", "infinity_chat100", 126, "results/phase_a5_ws5/ws5_ws3_bf16/ws3_dream_bf16.json"),
    ("infchat_llada", "infinity_chat100", 126, "results/phase_a5_ws5/ws5_ws3_bf16/ws3_llada_bf16.json"),
    ("covqa_dream", "coverageqa", 62, "results/phase_b0/b0_ws3_covqa/ws3_dream_bf16_coverageqa.json"),
    ("covqa_llada", "coverageqa", 62, "results/phase_b0/b0_ws3_covqa/ws3_llada_bf16_coverageqa.json"),
]


def _finite_vals(vals: list[Any]) -> list[float]:
    out: list[float] = []
    for v in vals:
        if v is None:
            continue
        fv = float(v)
        if not math.isnan(fv):
            out.append(fv)
    return out


def _summarize_step1_field(prompts: list[dict[str, Any]], field: str) -> dict[str, Any] | None:
    vals = _finite_vals([p.get(field) for p in prompts])
    if not vals:
        return None
    if len(vals) == 1:
        return {"mean": round(vals[0], 4), "ci_low": None, "ci_high": None, "n": 1}
    ci = bootstrap_ci(vals, n_boot=5000, seed=42)
    return {
        "mean": round(float(ci["mean"]), 4),
        "ci_low": round(float(ci["ci_low"]), 4),
        "ci_high": round(float(ci["ci_high"]), 4),
        "n": int(ci["n"]),
    }


def _summarize_continuation(
    prompts: list[dict[str, Any]],
    branch_key: str,
    is_covqa: bool,
) -> dict[str, Any]:
    if not prompts:
        return {"n_prompts": 0, "n_rollouts": 0}
    samples: list[dict[str, Any]] = []
    total_distinct_groups = 0
    for p in prompts:
        ss = p[branch_key]["samples"]
        samples.extend(ss)
        if is_covqa:
            total_distinct_groups += len({s["covqa_group"] for s in ss if s.get("covqa_group") is not None})
    out: dict[str, Any] = {
        "n_prompts": len(prompts),
        "n_rollouts": len(samples),
        "mean_act_len": round(float(np.mean([s["act_len"] for s in samples])), 4),
        "short_lt12w": round(float(np.mean([float(s["short_lt12w"]) for s in samples])), 4),
        "sym_substantive": round(float(np.mean([float(s["sym_substantive"]) for s in samples])), 4),
        "punct_cutoff_prose": round(float(np.mean([float(s["punct_cutoff_prose"]) for s in samples])), 4),
        "mean_rep4": round(float(np.mean([float(s["rep4"]) for s in samples])), 6),
    }
    if is_covqa:
        out["covqa_hit_rate"] = round(float(np.mean([float(s["covqa_hit"]) for s in samples])), 4)
        out["covqa_empty_rate"] = round(float(np.mean([float(s["covqa_empty"]) for s in samples])), 4)
        out["covqa_total_distinct_groups"] = int(total_distinct_groups)
    return out


def _stratify_ws3(prompts: list[dict[str, Any]], edge_thresh: int, is_covqa: bool) -> dict[str, Any]:
    subsets = {
        "all": prompts,
        "interior": [p for p in prompts if int(p["i_star"]) < edge_thresh],
        "right_edge": [p for p in prompts if int(p["i_star"]) >= edge_thresh],
    }
    out: dict[str, Any] = {}
    for name, sub in subsets.items():
        out[name] = {
            "n_prompts": len(sub),
            "prompt_ids": [p["id"] for p in sub],
            "i_star_values": [int(p["i_star"]) for p in sub],
            "fork_steps": [int(p["fork_step_1idx"]) for p in sub],
            "step1_prompt_level": {
                "prefix_A_minus_B": _summarize_step1_field(sub, "prefix_A_minus_B"),
                "prefix_A_minus_C": _summarize_step1_field(sub, "prefix_A_minus_C"),
                "suffix_A_minus_B": _summarize_step1_field(sub, "suffix_A_minus_B"),
                "suffix_A_minus_C": _summarize_step1_field(sub, "suffix_A_minus_C"),
            },
            "cont_A_commit_eos": _summarize_continuation(sub, "cont_A_commit_eos", is_covqa),
            "cont_C_commit_content": _summarize_continuation(sub, "cont_C_commit_content", is_covqa),
        }
    return out


def _extract_examples(prompts: list[dict[str, Any]], target_ids: list[str], is_covqa: bool) -> dict[str, Any]:
    by_id = {p["id"]: p for p in prompts}
    out: dict[str, Any] = {}
    for qid in target_ids:
        if qid not in by_id:
            continue
        p = by_id[qid]
        sA = p["cont_A_commit_eos"]["samples"][0]
        sC = p["cont_C_commit_content"]["samples"][0]
        out[qid] = {
            "fork_step_1idx": int(p["fork_step_1idx"]),
            "i_star": int(p["i_star"]),
            "content_token": p["content_token"],
            "prefix_A_minus_B": None if p["prefix_A_minus_B"] is None or math.isnan(float(p["prefix_A_minus_B"])) else round(float(p["prefix_A_minus_B"]), 4),
            "prefix_A_minus_C": None if p["prefix_A_minus_C"] is None or math.isnan(float(p["prefix_A_minus_C"])) else round(float(p["prefix_A_minus_C"]), 4),
            "suffix_A_minus_B": None if p["suffix_A_minus_B"] is None or math.isnan(float(p["suffix_A_minus_B"])) else round(float(p["suffix_A_minus_B"]), 4),
            "suffix_A_minus_C": None if p["suffix_A_minus_C"] is None or math.isnan(float(p["suffix_A_minus_C"])) else round(float(p["suffix_A_minus_C"]), 4),
            "sample0_A": {
                "act_len": sA["act_len"],
                "punct_cutoff_prose": sA["punct_cutoff_prose"],
                "preview": sA.get("preview", "")[:160],
                **({"covqa_group": sA.get("covqa_group"), "covqa_hit": sA.get("covqa_hit")} if is_covqa else {}),
            },
            "sample0_C": {
                "act_len": sC["act_len"],
                "punct_cutoff_prose": sC["punct_cutoff_prose"],
                "preview": sC.get("preview", "")[:160],
                **({"covqa_group": sC.get("covqa_group"), "covqa_hit": sC.get("covqa_hit")} if is_covqa else {}),
            },
        }
    return out


def main() -> None:
    manifest = json.loads((ROOT / "docs/SPLIT_MANIFEST.json").read_text(encoding="utf-8"))
    allowed_by_ds = {
        "infinity_chat100": set(manifest["splits"]["infinity_chat100"]["val_unseen"]),
        "coverageqa": set(manifest["splits"]["coverageqa"]["val_unseen"]),
    }
    test_by_ds = {
        "infinity_chat100": set(manifest["splits"]["infinity_chat100"]["test_unseen"]),
        "coverageqa": set(manifest["splits"]["coverageqa"]["test_unseen"]),
    }

    ws3_out: dict[str, Any] = {}
    qualitative_examples: dict[str, Any] = {}

    for key, ds, edge_thresh, rel_path in WS3_SPECS:
        data = json.loads((ROOT / rel_path).read_text(encoding="utf-8"))
        pp = data["per_prompt"]
        ids = {p["id"] for p in pp}
        leaked = ids & test_by_ds[ds]
        assert not leaked, f"TEST LEAKAGE in {key}: {sorted(leaked)}"
        assert ids.issubset(allowed_by_ds[ds]), f"Unexpected non-val_unseen IDs in {key}: {sorted(ids - allowed_by_ds[ds])}"
        is_covqa = ds == "coverageqa"
        ws3_out[key] = {
            "source": rel_path,
            "model": data["model"],
            "precision": data["precision"],
            "split": data["split"],
            "n_attempted": data["n_attempted"],
            "n_forked_prompts": data["n_forked_prompts"],
            "right_edge_threshold_i_star": edge_thresh,
            "incidence_val_unseen": data.get("incidence_val_unseen"),
            "prompt_level_step1_verbatim": data["prompt_level_step1"],
            "aggregate_continuation_verbatim": data["aggregate_continuation"],
            "stratification": _stratify_ws3(pp, edge_thresh, is_covqa),
        }
        if key == "infchat_dream":
            qualitative_examples[key] = _extract_examples(pp, ["infchat_002", "infchat_004"], is_covqa)
        elif key == "infchat_llada":
            qualitative_examples[key] = _extract_examples(pp, ["infchat_002", "infchat_004", "infchat_011"], is_covqa)
        else:
            qualitative_examples[key] = _extract_examples(pp, ["covqa_012", "covqa_022"], is_covqa)

    # E3 onset & causal Pos-0 veto
    e3_raw = json.loads((ROOT / "results/phase_b0/b0_e3_onset/e3_dream_taps_onset.json").read_text(encoding="utf-8"))
    e3_budgets: dict[str, Any] = {}
    for bk in ("T32", "T64"):
        b = e3_raw["budgets"][bk]
        e3_budgets[bk] = {
            "steps": b["steps"],
            "onset_step_1idx": b["onset_step_1idx"],
            "n_prompts": b["n_prompts"],
            "k": b["k"],
            "summary_by_sigma": {
                sk: {
                    "sigma": sv["sigma"],
                    "p_stop_pos0": round(float(sv["p_stop_pos0"]["mean"]), 4),
                    "p_stop_pos0_ci": [round(float(sv["p_stop_pos0"]["ci_low"]), 4), round(float(sv["p_stop_pos0"]["ci_high"]), 4)],
                    "logit_margin_pos0": round(float(sv["logit_margin_pos0"]["mean"]), 3),
                    "top1_is_stop": round(float(sv["top1_is_stop"]["mean"]), 4),
                    "pos0_masked_frac": round(float(sv["pos0_masked_frac"]), 4),
                }
                for sk, sv in b["summary_by_sigma"].items()
            },
        }

    b0_sum = json.loads((ROOT / "results/phase_b0/b0_closure_summary.json").read_text(encoding="utf-8"))
    s4 = json.loads((ROOT / "results/phase_b0/phase_a_s4_complete.json").read_text(encoding="utf-8"))
    e3_veto_runs = {
        rk: b0_sum["covqa_k8_summary"][rk]
        for rk in ("b0_val_dream_c01_thalf", "b0_e3_dream_c01_veto", "ws5_val_dream_c11_thalf", "b0_e3_dream_c11_veto")
    }
    e3_veto_tests = {
        tk: s4["paired_tests"][tk]
        for tk in ("dream_e3_veto_c01_empty", "dream_e3_veto_c01_nr8", "dream_e3_veto_c11_empty")
    }

    # Stage I InfChat No-Pos0 Bridge & Option A invariance
    s1 = json.loads((ROOT / "results/stage1_premethod/stage1_premethod_report.json").read_text(encoding="utf-8"))
    bridge_keys = [
        "dream_c00_t06", "dream_c10_t06",
        "dream_stpp_det_nopos0", "dream_stpp_det_pos0",
        "dream_stpp_pl20_nopos0", "dream_stpp_pl20_pos0",
        "llada_c00_t06", "llada_c10_t06",
        "llada_stpp_det_nopos0", "llada_stpp_det_pos0",
        "llada_stpp_pl20_nopos0", "llada_stpp_pl20_pos0",
    ]
    bridge_out: dict[str, Any] = {}
    for bk in bridge_keys:
        inf = s1["infchat_bridge"][bk]
        bridge_out[bk] = {
            "clean_rate": round(float(inf["clean_rate"]["mean"]), 4),
            "pair_frac": round(float(inf["pair_frac"]["mean"]), 4) if "pair_frac" in inf else None,
            "cond_dissim": round(float(inf["cond_dissim"]["mean"]), 4) if "cond_dissim" in inf else None,
            "sym_valid_pair": round(float(inf["sym_valid_pair"]["mean"]), 4),
            "mean_rep4": round(float(inf["mean_rep4"]["mean"]), 6),
            "empty_rate": round(float(inf["empty_rate"]["mean"]), 4),
            "pos0_inf": s1["pos0_eos_audit"].get(f"{bk}_inf"),
            "pos0_cov": s1["pos0_eos_audit"].get(f"{bk}_cov"),
        }

    # Option A invariance on Dream PL20 (nopos0 vs pos0)
    oa_path = ROOT / "results/stage1_premethod/option_a_infchat_audit.json"
    option_a_pos0_check: dict[str, Any] = {}
    if oa_path.exists():
        oa = json.loads(oa_path.read_text(encoding="utf-8"))
        for rk in ("s1_dream_strict_tpp_inf_nopos0_at20", "b1b_dream_strict_tpp_pos0_inf_at20"):
            if rk in oa.get("runs", {}):
                rr = oa["runs"][rk]
                option_a_pos0_check[rk] = {
                    "mean_valid_draws": rr["mean_valid_draws"]["mean"],
                    "nb_0102_valid": rr["nb_0102"]["distinct_k_valid"]["mean"],
                    "nb_0500_valid": rr["nb_0500"]["distinct_k_valid"]["mean"],
                    "nli_060_valid": rr["nli_060"]["distinct_k_valid"]["mean"],
                    "nli_070_valid": rr["nli_070"]["distinct_k_valid"]["mean"],
                    "mistral_valid": rr["mistral_pairwise"]["distinct_k_valid"]["mean"],
                    "mistral_cc_valid": rr["mistral_pairwise"]["cc_distinct_k_valid"]["mean"],
                }

    # infchat_002 literal outputs (nopos0 vs pos0 on Dream Strict TPP PL20)
    inf002_literal: dict[str, list[str]] = {}
    for label, p_rel in [
        ("dream_stpp_pl20_nopos0", "results/stage1_premethod/inf_bridge/s1_dream_strict_tpp_inf_nopos0_at20/predictions.jsonl"),
        ("dream_stpp_pl20_pos0", "results/phase_b_gate_b1/val_unseen/panel_b1_b/b1b_dream_strict_tpp_pos0_inf_at20/predictions.jsonl"),
    ]:
        fp = ROOT / p_rel
        if fp.exists():
            for line in fp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec["id"] == "infchat_002":
                    inf002_literal[label] = rec["predictions"]
                    break

    output = {
        "zero_test_unseen_leakage": True,
        "ws3_forensic_stratification": ws3_out,
        "qualitative_examples": qualitative_examples,
        "e3_taps_onset": {
            "model": e3_raw["model"],
            "precision": e3_raw["precision"],
            "split": e3_raw["split"],
            "budgets": e3_budgets,
            "veto_runs": e3_veto_runs,
            "veto_paired_tests": e3_veto_tests,
        },
        "infchat_no_pos0_bridge": bridge_out,
        "option_a_dream_pl20_pos0_invariance": option_a_pos0_check,
        "infchat_002_dream_pl20_literal": inf002_literal,
    }

    out_path = ROOT / "results/phase_b0/nhom_03_supplemental_stats.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[NHOM_03] Wrote {out_path} | zero_test_unseen_leakage=True")


if __name__ == "__main__":
    main()
