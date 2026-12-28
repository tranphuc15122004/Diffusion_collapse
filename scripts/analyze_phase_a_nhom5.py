"""Phase A Group 5 Zero-GPU Supplemental Audit Engine.

Consolidates and audits all verified Group 5 (`Commitment Order, Step-1 Probes &
Block-Diffusion Transfer`) evidence on `val_unseen` with strict zero-leakage checking
against `docs/SPLIT_MANIFEST.json`:
  1. Verbatim `Gate M0` Step-1 Entropy Probe (`6` models, bits = log2) and
     `TRAJECTORY_MECHANISMS` (`20` runs + Dream EOS-shift stratification).
  2. Exact hypergeometric equal-hit rarefaction (K=8 AND K=32, Holm-corrected across
     the 5-pair family), 4-chunk K=8 stability, per-question concentration diagnostics
     (Top-1 Mode Share, 1-mode collapse, Effective Modes, NormEntropy), and G_q
     stratification (narrow_le5, mid_6_15, wide_gt15) on all 5 `Control vs Order-Only`
     pairs (`Dream@0.6`, `LLaDA@0.6`, `LLaDA@1.0`, `LLaDA2.0-mini@0.6`, `SDAR-8B@0.6`).
  3. Verbatim `Task 5B` open-ended & short-suite validation (`block_open_val_report.json`).

Output: results/phase_b0/nhom_05_supplemental_stats.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_b0_closure import (
    compute_k_scaling_and_4chunk_stability,
    compute_prompt_matched_rarefaction_pair,
    extract_covqa_matched_groups_per_question,
)
from scripts.analyze_phase_a_nhom2 import compute_concentration_diagnostics
from src.data_utils import load_frozen_dataset
from src.metrics.stats import holm_bonferroni

PAIR_SPECS = [
    (
        "dream_t06",
        "results/phase_b_order_control/val_unseen/dream/c10/predictions.jsonl",
        "results/phase_b_order_control/val_unseen/dream/c10_nonstop_order/predictions.jsonl",
    ),
    (
        "llada_t06",
        "results/phase_b_order_control/val_unseen/llada/c10/predictions.jsonl",
        "results/phase_b_order_control/val_unseen/llada/c10_nonstop_order/predictions.jsonl",
    ),
    (
        "llada_t10",
        "results/phase_b_order_control_t10/val_unseen/llada/c10/predictions.jsonl",
        "results/phase_b_order_control_t10/val_unseen/llada/c10_nonstop_order/predictions.jsonl",
    ),
    (
        "llada2_t06",
        "results/phase_b_order_control/val_unseen/llada2/block_confidence/predictions.jsonl",
        "results/phase_b_order_control/val_unseen/llada2/block_confidence_nonstop_order/predictions.jsonl",
    ),
    (
        "sdar_t06",
        "results/phase_b_order_control/val_unseen/sdar/block_confidence/predictions.jsonl",
        "results/phase_b_order_control/val_unseen/sdar/block_confidence_nonstop_order/predictions.jsonl",
    ),
]


def _slice_qdata(q_data: dict[str, dict[str, Any]], k_limit: int) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for qid, info in q_data.items():
        sl = info["matched"][:k_limit]
        out[qid] = {
            "matched": sl,
            "valid_hits": [g for g in sl if g is not None],
            "n_draws": len(sl),
            "n_empty": info["n_empty"] if k_limit == info["n_draws"] else 0,
            "n_groups_gt": info["n_groups_gt"],
        }
    return out


def _pick_oc_summary(entry: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "baseline": entry.get("baseline"),
        "order_temp": entry.get("order_temp"),
        "frac_pos_changed": round(float(entry["fraction_positions_with_changed_commit_step"]), 4),
        "first_eos_step_control": round(float(entry["first_eos_step_shift"]["control"]["first_eos_step_mean"]), 3),
        "first_eos_step_order": round(float(entry["first_eos_step_shift"]["order_only"]["first_eos_step_mean"]), 3),
        "delta_first_eos_step": round(float(entry["first_eos_step_shift"]["delta_first_eos_step"]), 3),
        "by_k": {},
    }
    for ks in ("8", "16", "24", "32"):
        if ks not in entry["by_k"]:
            continue
        bk = entry["by_k"][ks]
        ctrl = bk["control"]
        ord_ = bk["order_only"]
        diff = bk.get("diff_order_minus_control", {})
        c_grp = round(float(ctrl["distinct_groups_per_prompt"]["mean"]) * 20.0, 2)
        o_grp = round(float(ord_["distinct_groups_per_prompt"]["mean"]) * 20.0, 2)
        out["by_k"][ks] = {
            "ctrl_groups": c_grp,
            "ord_groups": o_grp,
            "ctrl_recall": round(float(ctrl["coverage_recall"]["mean"]), 4),
            "ord_recall": round(float(ord_["coverage_recall"]["mean"]), 4),
            "ctrl_acc": round(float(ctrl["per_draw_accuracy"]["mean"]), 4),
            "ord_acc": round(float(ord_["per_draw_accuracy"]["mean"]), 4),
            "diff_recall": diff.get("coverage_recall"),
            "p_perm_recall": diff.get("p_perm_recall") or diff.get("p_value_recall"),
        }
    return out


def main() -> None:
    manifest = json.loads((ROOT / "docs/SPLIT_MANIFEST.json").read_text(encoding="utf-8"))
    val_ids = set(manifest["splits"]["coverageqa"]["val_unseen"])
    test_ids = set(manifest["splits"]["coverageqa"]["test_unseen"])
    assert len(val_ids) == 20, f"Expected 20 val_unseen CoverageQA IDs, got {len(val_ids)}"

    covqa_meta = {r["id"]: r for r in load_frozen_dataset("coverageqa")}

    # Load all 10 predictions.jsonl with strict zero-leakage verification
    pair_results: dict[str, Any] = {}
    p_raw_k8: list[float] = []
    p_raw_k32: list[float] = []
    pair_names: list[str] = []

    for pname, ctrl_rel, ord_rel in PAIR_SPECS:
        p_ctrl = ROOT / ctrl_rel
        p_ord = ROOT / ord_rel
        qd_ctrl_full = extract_covqa_matched_groups_per_question(p_ctrl, covqa_meta)
        qd_ord_full = extract_covqa_matched_groups_per_question(p_ord, covqa_meta)
        for label, qd in (("ctrl", qd_ctrl_full), ("ord", qd_ord_full)):
            qids = set(qd.keys())
            leaked = qids & test_ids
            assert not leaked, f"TEST LEAKAGE in {pname}/{label}: {sorted(leaked)}"
            assert qids == val_ids, f"ID mismatch in {pname}/{label}: missing={sorted(val_ids - qids)}"

        qd_ctrl_k8 = _slice_qdata(qd_ctrl_full, 8)
        qd_ord_k8 = _slice_qdata(qd_ord_full, 8)

        # Exact hypergeometric rarefaction (Order - Control)
        rar_k8 = compute_prompt_matched_rarefaction_pair(qd_ord_k8, qd_ctrl_k8)
        rar_k32 = compute_prompt_matched_rarefaction_pair(qd_ord_full, qd_ctrl_full)
        p_raw_k8.append(float(rar_k8["p_val_sign_flip"]))
        p_raw_k32.append(float(rar_k32["p_val_sign_flip"]))
        pair_names.append(pname)

        # 4-chunk K=8 stability & K-scaling
        k_ctrl = compute_k_scaling_and_4chunk_stability(qd_ctrl_full)
        k_ord = compute_k_scaling_and_4chunk_stability(qd_ord_full)

        # Concentration & G_q stratification
        conc_ctrl_k8 = compute_concentration_diagnostics(qd_ctrl_full, 8)
        conc_ord_k8 = compute_concentration_diagnostics(qd_ord_full, 8)
        conc_ctrl_k32 = compute_concentration_diagnostics(qd_ctrl_full, 32)
        conc_ord_k32 = compute_concentration_diagnostics(qd_ord_full, 32)

        g_q_delta_k8 = {}
        g_q_delta_k32 = {}
        for st in ("narrow_le5", "mid_6_15", "wide_gt15"):
            g_q_delta_k8[st] = {
                "n_questions": conc_ctrl_k8["g_q_stratification"][st]["n_questions"],
                "ctrl_hits": conc_ctrl_k8["g_q_stratification"][st]["total_valid_hits"],
                "ord_hits": conc_ord_k8["g_q_stratification"][st]["total_valid_hits"],
                "ctrl_groups": conc_ctrl_k8["g_q_stratification"][st]["total_distinct_groups"],
                "ord_groups": conc_ord_k8["g_q_stratification"][st]["total_distinct_groups"],
                "delta_groups": conc_ord_k8["g_q_stratification"][st]["total_distinct_groups"] - conc_ctrl_k8["g_q_stratification"][st]["total_distinct_groups"],
            }
            g_q_delta_k32[st] = {
                "n_questions": conc_ctrl_k32["g_q_stratification"][st]["n_questions"],
                "ctrl_hits": conc_ctrl_k32["g_q_stratification"][st]["total_valid_hits"],
                "ord_hits": conc_ord_k32["g_q_stratification"][st]["total_valid_hits"],
                "ctrl_groups": conc_ctrl_k32["g_q_stratification"][st]["total_distinct_groups"],
                "ord_groups": conc_ord_k32["g_q_stratification"][st]["total_distinct_groups"],
                "delta_groups": conc_ord_k32["g_q_stratification"][st]["total_distinct_groups"] - conc_ctrl_k32["g_q_stratification"][st]["total_distinct_groups"],
            }

        pair_results[pname] = {
            "ctrl_path": ctrl_rel,
            "ord_path": ord_rel,
            "rarefaction_k8_ord_minus_ctrl": rar_k8,
            "rarefaction_k32_ord_minus_ctrl": rar_k32,
            "k_scaling_ctrl": k_ctrl,
            "k_scaling_ord": k_ord,
            "concentration_ctrl_k8": conc_ctrl_k8,
            "concentration_ord_k8": conc_ord_k8,
            "concentration_ctrl_k32": conc_ctrl_k32,
            "concentration_ord_k32": conc_ord_k32,
            "g_q_delta_k8": g_q_delta_k8,
            "g_q_delta_k32": g_q_delta_k32,
        }

    # Holm-Bonferroni across 5 pairs
    ph8 = holm_bonferroni(p_raw_k8)
    ph32 = holm_bonferroni(p_raw_k32)
    for pn, p8, p32 in zip(pair_names, ph8, ph32):
        pair_results[pn]["rarefaction_k8_ord_minus_ctrl"]["p_holm_sign_flip"] = round(float(p8), 6)
        pair_results[pn]["rarefaction_k32_ord_minus_ctrl"]["p_holm_sign_flip"] = round(float(p32), 6)

    # Verbatim extractions
    step1 = json.loads((ROOT / "results/phase_b_stage1_diagnostics/step1_entropy_probe.json").read_text(encoding="utf-8"))
    traj = json.loads((ROOT / "results/phase_b_stage1_diagnostics/trajectory_mechanisms.json").read_text(encoding="utf-8"))
    oc = json.loads((ROOT / "results/phase_b_order_control/val_unseen/order_control_report.json").read_text(encoding="utf-8"))
    oc10 = json.loads((ROOT / "results/phase_b_order_control_t10/val_unseen/order_control.llada_report.json").read_text(encoding="utf-8"))
    block_open = json.loads((ROOT / "results/phase_b_block_open_val/block_open_val_report.json").read_text(encoding="utf-8"))

    oc_summaries = {
        m: _pick_oc_summary(oc["models"][m])
        for m in ("dream", "llada", "llada2", "sdar")
    }
    oc_summaries["llada_t10"] = _pick_oc_summary(oc10["models"]["llada"])

    output = {
        "zero_test_unseen_leakage": True,
        "n_val_unseen": len(val_ids),
        "n_pairs_audited": len(PAIR_SPECS),
        "gate_m0_step1_entropy_probe": step1,
        "trajectory_mechanisms_summary": {
            "runs": traj["runs"],
            "dream_eos_shift_stratification": traj["dream_eos_shift_stratification"],
        },
        "order_control_reports_summary": oc_summaries,
        "order_only_pairs_audit": pair_results,
        "task_5b_block_open_val": block_open,
    }

    out_path = ROOT / "results/phase_b0/nhom_05_supplemental_stats.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[NHOM_05] Wrote {out_path} | zero_test_unseen_leakage=True | pairs={len(PAIR_SPECS)}")


if __name__ == "__main__":
    main()
