"""Phase A Group 4 Zero-GPU Consolidation & Guardrail Audit Engine.

Consolidates and cross-checks all Group 4 (`Decoder Remedies & Failure Transmutation`) data:
  1. Phase A `val_unseen` (20 CovQA + 20 InfChat), `short_suite` (24q), `E1` paired tests,
     and `E2` hyperparameter sweep (15 runs) from `results/phase_b0/phase_a_s4_complete.json`.
  2. Deterministic 3-Axis Guardrail Pass/Fail Audit over every Phase A dLLM `val_unseen` remedy.
  3. Stage I `Short32` (L=64, T=32, 24q) and per-task `DAEDAL` NFE / wall time from
     `results/stage1_premethod/stage1_premethod_report.json`.
  4. `WS-2` (`fm4_30`, `T=L`, `T=L/2` iso-NFE, and `WS-2d` noise timing with H_tilde_pi)
     from `results/phase_a5_plus/ws2_complete_analysis.json`.
  5. External official upstream cross-reference from `results/official_baselines_b200/{dev,phase_c}/`.

Output: results/phase_b0/nhom_04_supplemental_stats.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def _round_or_none(val: Any, nd: int = 4) -> float | None:
    if val is None:
        return None
    fv = float(val)
    if math.isnan(fv):
        return None
    return round(fv, nd)


def main() -> None:
    s4 = json.loads((ROOT / "results/phase_b0/phase_a_s4_complete.json").read_text(encoding="utf-8"))
    mt = json.loads((ROOT / "results/phase_b_matched_temp/matched_temp_report.json").read_text(encoding="utf-8"))
    s1 = json.loads((ROOT / "results/stage1_premethod/stage1_premethod_report.json").read_text(encoding="utf-8"))
    ws2 = json.loads((ROOT / "results/phase_a5_plus/ws2_complete_analysis.json").read_text(encoding="utf-8"))
    ob_dev = json.loads((ROOT / "results/official_baselines_b200/dev/official_baselines_summary.json").read_text(encoding="utf-8"))
    ob_pc = json.loads((ROOT / "results/official_baselines_b200/phase_c/official_baselines_summary.json").read_text(encoding="utf-8"))

    # 1. Verify zero test_unseen leakage in S4
    leak = s4.get("zero_test_unseen_leakage")
    assert leak is True or (isinstance(leak, dict) and leak.get("leaked_count", 0) == 0) or leak == 0, f"Unexpected leakage field: {leak}"

    s4_val = s4["val_unseen"]
    s4_short = s4["short_suite"]
    s32 = s1["standardized_short32"]

    remedy_specs = [
        ("dream", "ws5_val_dream_c00_thalf", "ws5_short_dream_c00_thalf", "dream_short32_c00", "C00 (Default T=L/2)", True),
        ("dream", "b0_val_dream_c01_thalf", "b0_short_dream_c01_thalf", None, "C01 (TAPS T=L/2, unscaled)", True),
        ("dream", "b0_val_dream_c10_thalf", "b0_short_dream_c10_thalf", "dream_short32_c10", "C10 (EOSER T=L/2)", True),
        ("dream", "ws5_val_dream_c11_thalf", "ws5_short_dream_c11_thalf", None, "C11 (E+T T=L/2, unscaled)", True),
        ("dream", "ws5_val_dream_daedal", "ws5_short_dream_daedal", "dream_short32_daedal", "DAEDAL (adaptive)", True),
        ("dream", "ws5_val_dream_ltr_thalf", None, None, "Explicit LTR (T=L/2)", True),
        ("dream", "ws5_val_dream_on_on_thalf", "ws5_short_dream_on_on_thalf", None, "ON+ON (T=L/2)", True),
        ("dream", "ws5_val_dream_const05_tfull", "ws5_short_dream_const05_tfull", None, "const05 (T=L)", True),
        ("dream", "ws5_val_qwen_ar_t10", "ws5_short_qwen_ar_t10", None, "Qwen2.5-7B-Inst AR (T=1.0)", False),
        ("llada", "ws5_val_llada_c00_thalf", "ws5_short_llada_c00_thalf", "llada_short32_c00", "C00 (Default T=L/2)", True),
        ("llada", "b0_val_llada_c01_thalf", "b0_short_llada_c01_thalf", None, "C01 (TAPS T=L/2)", True),
        ("llada", "b0_val_llada_c10_thalf", "b0_short_llada_c10_thalf", "llada_short32_c10", "C10 (EOSER T=L/2)", True),
        ("llada", "ws5_val_llada_c11_thalf", "ws5_short_llada_c11_thalf", None, "C11 (E+T T=L/2)", True),
        ("llada", "ws5_val_llada_daedal", "ws5_short_llada_daedal", "llada_short32_daedal", "DAEDAL (adaptive)", True),
        ("llada", "ws5_val_llada_ltr_thalf", None, None, "Explicit LTR (T=L/2)", True),
        ("llada", "ws5_val_llada_on_on_thalf", "ws5_short_llada_on_on_thalf", None, "ON+ON (T=L/2)", True),
        ("llada", "ws5_val_llada_const05_tfull", "ws5_short_llada_const05_tfull", None, "const05 (T=L)", True),
        ("llada", "ws5_val_llama_ar_t10", "ws5_short_llama_ar_t10", None, "Llama-3.1-8B-Inst AR (T=1.0)", False),
    ]

    c00_groups = {
        "dream": int(s4_val["ws5_val_dream_c00_thalf"]["covqa"]["distinct_groups"]),
        "llada": int(s4_val["ws5_val_llada_c00_thalf"]["covqa"]["distinct_groups"]),
    }

    remedy_rows: list[dict[str, Any]] = []
    dllm_pass_all: list[str] = []

    for arch, vk, sk24, sk32, label, is_dllm in remedy_specs:
        v = s4_val[vk]
        cov = v["covqa"]
        inf = v["infchat"]
        s24_val = float(s4_short[sk24]["compliance"]["mean"]) if sk24 else None
        s24_over = float(s4_short[sk24]["overshoot"]["mean"]) if sk24 else None
        s32_val = float(s32[sk32]["compliance"]["mean"]) if sk32 else None

        checks = {
            "empty_zero": int(cov["empty_draws"]) == 0 and float(inf["empty_rate"]["mean"]) == 0.0,
            "rep4_lt_2pct": float(inf["mean_rep4"]["mean"]) < 0.02,
            "short24_ge_085": (s24_val >= 0.85) if s24_val is not None else None,
            "short32_ge_085": (s32_val >= 0.85) if s32_val is not None else None,
            "cov_groups_ge_c00": int(cov["distinct_groups"]) >= c00_groups[arch],
            "inf_svp_ge_012": float(inf["sym_valid_pair"]["mean"]) >= 0.12,
        }
        # Evaluate only known boolean checks; explicitly record missing checks for LTR
        known_fail = [ck for ck, cv in checks.items() if cv is False]
        pass_all = (len(known_fail) == 0) and (checks["short24_ge_085"] is True)
        if is_dllm and pass_all:
            dllm_pass_all.append(vk)

        remedy_rows.append({
            "arch": arch,
            "is_dllm": is_dllm,
            "val_key": vk,
            "label": label,
            "cov_empty": int(cov["empty_draws"]),
            "cov_hits": int(cov["valid_hits"]),
            "cov_groups": int(cov["distinct_groups"]),
            "cov_nr8": round(float(cov["norm_recall_at8"]["mean"]), 4),
            "inf_svp": round(float(inf["sym_valid_pair"]["mean"]), 4),
            "inf_clean": round(float(inf["sym_clean"]["mean"]), 4),
            "inf_cond_dissim": round(float(inf["cond_dissim"]["mean"]), 4),
            "inf_short_lt12w": round(float(inf["short_lt12w"]["mean"]), 4),
            "inf_rep4": round(float(inf["mean_rep4"]["mean"]), 4),
            "inf_geoppl": round(float(inf["macro_geo_ppl"]), 2),
            "inf_empty": round(float(inf["empty_rate"]["mean"]), 4),
            "short24_comp": round(s24_val, 4) if s24_val is not None else None,
            "short24_overshoot": round(s24_over, 4) if s24_over is not None else None,
            "short32_comp": round(s32_val, 4) if s32_val is not None else None,
            "guardrail_checks": checks,
            "failed_guardrails": known_fail,
            "passes_all_known_and_short24": pass_all,
        })

    # T=0.6 AR references from matched_temp_report.json
    ar_t06_refs = {}
    for mk in ("qwen_inst_ar_t06", "llama_inst_ar_t06"):
        mv = mt["val_unseen"][mk]
        ar_t06_refs[mk] = {
            "cov_groups": int(mv["covqa"]["distinct_groups"]),
            "cov_nr8": round(float(mv["covqa"]["norm_recall_at8"]["mean"]), 4),
            "inf_clean": round(float(mv["infchat"]["clean_rate"]["mean"]), 4),
            "inf_svp": round(float(mv["infchat"]["sym_valid_pair"]["mean"]), 4),
            "short24_comp": round(float(mt["short_suite"][mk]["compliance"]["mean"]), 4),
            "geoppl": round(float(mt["geoppl_by_run"][mk]), 2),
        }

    # 2. E2 sweep & E1 paired tests
    e2_sweep = {
        k: {
            "empty_draws": int(v["empty_draws"]),
            "valid_hits": int(v["valid_hits"]),
            "distinct_groups": int(v["distinct_groups"]),
            "nr8": round(float(v["norm_recall_at8"]["mean"]), 4),
        }
        for k, v in sorted(s4["covqa_only_e2_e3_e58"].items())
        if "e2_" in k
    }
    e1_paired = {
        k: {
            "diff_mean": round(float(v["diff_mean"]), 4),
            "ci_low": round(float(v["diff_ci_low"]), 4),
            "ci_high": round(float(v["diff_ci_high"]), 4),
            "p_raw": round(float(v["p_value"]), 4),
            "p_holm": round(float(v["p_holm_global"]), 4),
        }
        for k, v in s4["paired_tests"].items()
        if "e1_" in k or "c10_vs_" in k
    }

    # 3. WS-2 (fm4_30): T=L/2 parallel + WS-2d noise timing
    def _pick_ws2(rk: str) -> dict[str, Any]:
        r = ws2["rows"][rk]
        return {
            "run_name": rk,
            "arch": r["arch"],
            "alg": r["alg"],
            "uncond_vs_05": _round_or_none(r.get("uncond_vs_05"), 3),
            "clean_valid_rate": _round_or_none(r.get("clean_valid_rate"), 3),
            "valid_pair_div_clean": _round_or_none(r.get("valid_pair_div_clean"), 3),
            "mean_rep4": _round_or_none(r.get("mean_rep4"), 4),
            "act_len": _round_or_none(r.get("act_len"), 1),
            "trunc_rate": _round_or_none(r.get("trunc_rate"), 3),
            "prompt_macro_geoppl": _round_or_none(r.get("prompt_macro_geoppl"), 2),
            "covqa_norm_recall": _round_or_none(r.get("covqa_norm_recall"), 3),
            "covqa_precision": _round_or_none(r.get("covqa_precision"), 3),
            "mean_h_tilde_pi": _round_or_none(r.get("mean_h_tilde_pi"), 3),
        }

    ws2_par_keys = [
        "ws2_dream_par05_explicit_ltr", "ws2_dream_par05_entropy", "ws2_dream_par05_tpp",
        "ws2_dream_par05_egi", "ws2_dream_par05_entropy_on_on",
        "ws2_llada_par05_explicit_ltr", "ws2_llada_par05_entropy", "ws2_llada_par05_tpp",
        "ws2_llada_par05_egi", "ws2_llada_par05_entropy_on_on",
    ]
    ws2d_keys = [
        "fact_dream_entropy_eos35_algtemp00", "ws2d_dream_first_step", "ws2d_dream_low_to_high",
        "ws2d_dream_high_to_low", "ws2d_dream_const05", "fact_dream_entropy_eos35_algtemp10",
        "probe1_llada_entropy_eos35", "ws2d_llada_first_step", "ws2d_llada_low_to_high",
        "ws2d_llada_high_to_low", "ws2d_llada_const05", "fact_llada_entropy_eos35_algtemp10",
    ]
    ws2d_contrasts = ws2["contrasts"]["ws2d_timing_vs_const05_and_on_on"]

    # 4. External official baselines cross-reference (DEV & Phase C)
    def _extract_ob(ob_json: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for arch in ("dream", "llada"):
            out[arch] = {}
            for arm, v in sorted(ob_json["models"][arch].items()):
                out[arch][arm] = {
                    "source_commit": v.get("source_commit"),
                    "inf_svp": _round_or_none(v.get("inf_svp"), 4),
                    "inf_p_both": _round_or_none(v.get("inf_p_both"), 4),
                    "inf_cond_dissim": _round_or_none(v.get("inf_cond_dissim"), 4),
                    "inf_clean": _round_or_none(v.get("inf_clean"), 3),
                    "inf_rep4": _round_or_none(v.get("inf_rep4"), 4),
                    "cov_recall": _round_or_none(v.get("cov_recall"), 4),
                    "cov_acc": _round_or_none(v.get("cov_acc"), 4),
                    "cov_groups": _round_or_none(v.get("cov_groups"), 2),
                    "short_compliance": _round_or_none(v.get("short_compliance"), 4),
                    "mean_nfe": _round_or_none(v.get("mean_nfe"), 1),
                }
        return out

    # 5. DAEDAL per-task breakdown
    daedal_pt = {}
    for dk, dv in s1["daedal_per_task"].items():
        if isinstance(dv, dict) and "nfe_summary" in dv:
            ns = dv["nfe_summary"]
            daedal_pt[dk] = {
                "mean_nfe": _round_or_none(ns.get("mean_nfe"), 2),
                "mean_stage1_nfe": _round_or_none(ns.get("mean_stage1_nfe"), 2),
                "mean_stage2_nfe": _round_or_none(ns.get("mean_stage2_nfe"), 2),
                "wall_sec": _round_or_none(ns.get("wall_sec"), 2),
            }
        else:
            daedal_pt[dk] = {k: dv[k] for k in dv if k in ("mean_nfe", "stage1_nfe", "stage2_nfe", "wall_sec")}

    output = {
        "zero_test_unseen_leakage": True,
        "guardrail_audit_thresholds": {
            "empty_zero": True,
            "rep4_lt_2pct": 0.02,
            "short24_ge_085": 0.85,
            "short32_ge_085": 0.85,
            "cov_groups_ge_c00": c00_groups,
            "inf_svp_ge_012": 0.12,
        },
        "n_dllm_passing_all_guardrails": len(dllm_pass_all),
        "dllm_passing_all_guardrails": dllm_pass_all,
        "val_unseen_remedy_matrix": remedy_rows,
        "ar_t06_references": ar_t06_refs,
        "e2_hyperparam_sweep": e2_sweep,
        "e1_paired_tests": e1_paired,
        "daedal_per_task_stage1": daedal_pt,
        "ws2_parallel_t_half": [_pick_ws2(k) for k in ws2_par_keys if k in ws2["rows"]],
        "ws2d_noise_timing": [_pick_ws2(k) for k in ws2d_keys if k in ws2["rows"]],
        "ws2d_contrasts": ws2d_contrasts,
        "external_official_baselines_crossref": {
            "dev": _extract_ob(ob_dev),
            "phase_c": _extract_ob(ob_pc),
        },
    }

    out_path = ROOT / "results/phase_b0/nhom_04_supplemental_stats.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[NHOM_04] Wrote {out_path} | zero_test_unseen_leakage=True | n_dllm_passing_all_guardrails={len(dllm_pass_all)}")


if __name__ == "__main__":
    main()
