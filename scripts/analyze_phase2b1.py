#!/usr/bin/env python3
"""Gate 1 local analysis for Stage II-B1 (CovQA val_unseen + Short32 matrix, 0 CU)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_matched_temp_control import score_short_run
from scripts.analyze_stage1_premethod import (
    _analyze_gq_heterogeneity,
    _audit_zero_test_leakage,
    _infer_task_nfe_summary,
    _score_covqa_simple,
    compute_prompt_matched_rarefaction_pair,
)
from scripts.run_benchmark import select_items
from src.data_utils import load_frozen_dataset
from src.metrics.stats import bootstrap_ci, paired_non_inferiority_ci, paired_permutation_test

ARM_ORDER = [
    "b0_det",
    "b1a_pl05",
    "b1b_pl10",
    "b1c_pl15",
    "b1d_pl20",
    "b2_tlc10",
    "a1_rac_u60",
    "a2_rac_r06",
    "m1_rac66",
    "m2_rac36",
    "m2b_rac36_pl10",
    "m3_rac318",
    "m2mask_rac36",
]

MATCHED_PRIOR_REF: dict[str, str] = {
    "b0_det": "b0_det",
    "b1a_pl05": "b0_det",
    "b1b_pl10": "b0_det",
    "b1c_pl15": "b0_det",
    "b1d_pl20": "b0_det",
    "b2_tlc10": "b0_det",
    "a1_rac_u60": "b1c_pl15",
    "a2_rac_r06": "b1c_pl15",
    "m1_rac66": "b1c_pl15",
    "m2_rac36": "b1c_pl15",
    "m2b_rac36_pl10": "b1b_pl10",
    "m3_rac318": "b1c_pl15",
    "m2mask_rac36": "b1c_pl15",
}


def _short32_words(pf: Path, short_qids: list[str]) -> float:
    recs = {r["id"]: r for r in (json.loads(l) for l in pf.read_text(encoding="utf-8").splitlines() if l.strip())}
    lens: list[int] = []
    for qid in short_qids:
        for p in list(recs[qid]["predictions"])[:8]:
            lens.append(len(((p or "").replace("\u200b", "").strip()).split()))
    return round(float(np.mean(lens)), 2) if lens else 0.0


def _covqa_excl_112(res: dict[str, Any], cov_qids: list[str]) -> dict[str, float]:
    keep_idx = [i for i, q in enumerate(cov_qids) if q != "covqa_112"]
    rec_ex = [res["per_prompt_recall"][i] for i in keep_idx]
    acc_ex = [res["per_prompt_acc"][i] for i in keep_idx]
    rec_112 = next(res["per_prompt_recall"][i] for i, q in enumerate(cov_qids) if q == "covqa_112")
    acc_112 = next(res["per_prompt_acc"][i] for i, q in enumerate(cov_qids) if q == "covqa_112")
    return {
        "recall_excl_112": round(float(np.mean(rec_ex)), 5),
        "acc_excl_112": round(float(np.mean(acc_ex)), 4),
        "recall_112": round(float(rec_112), 5),
        "acc_112": round(float(acc_112), 4),
    }


def _compare_pair(cand: dict[str, Any], ref: dict[str, Any], cov_qids: list[str]) -> dict[str, Any]:
    d_rec = [c - r for c, r in zip(cand["per_prompt_recall"], ref["per_prompt_recall"])]
    rec_ci = bootstrap_ci(d_rec, n_boot=5000, seed=42)
    p_rec = float(paired_permutation_test(ref["per_prompt_recall"], cand["per_prompt_recall"], n_perm=10000, seed=42)["p_value"])
    ni_acc = paired_non_inferiority_ci(ref["per_prompt_acc"], cand["per_prompt_acc"], margin=-0.03, n_boot=5000, seed=42)
    rf = compute_prompt_matched_rarefaction_pair(cand["q_data"], ref["q_data"])
    het = _analyze_gq_heterogeneity(cand["q_data"], ref["q_data"], cov_qids)
    ex112_c = _covqa_excl_112(cand, cov_qids)
    ex112_r = _covqa_excl_112(ref, cov_qids)
    return {
        "delta_hits": int(cand["valid_hits"] - ref["valid_hits"]),
        "delta_groups": int(cand["distinct_groups"] - ref["distinct_groups"]),
        "delta_recall_mean": round(float(rec_ci["mean"]), 5),
        "delta_recall_p": round(p_rec, 4),
        "delta_acc_mean": round(float(ni_acc["diff_mean"]), 4),
        "delta_acc_ci_low": round(float(ni_acc["ci_low"]), 4),
        "delta_acc_ci_high": round(float(ni_acc["ci_high"]), 4),
        "ni_pass_ci": bool(ni_acc["non_inferior_ci"]),
        "ni_pass_point": bool(ni_acc["non_inferior_point"]),
        "delta_recall_excl_112": round(float(ex112_c["recall_excl_112"] - ex112_r["recall_excl_112"]), 5),
        "delta_acc_excl_112": round(float(ex112_c["acc_excl_112"] - ex112_r["acc_excl_112"]), 4),
        "raref_cand": float(rf["sum_expected_groups_a"]),
        "raref_ref": float(rf["sum_expected_groups_b"]),
        "raref_diff": round(float(rf["mean_prompt_diff_a_minus_b"]["mean"]), 4),
        "raref_p": round(float(rf["p_val_sign_flip"]), 4),
        "narrow_le5_delta_recall": float(het["by_gold_support_bin"]["narrow_le5"]["mean_delta_recall"]),
        "narrow_le5_delta_acc": float(het["by_gold_support_bin"]["narrow_le5"]["mean_delta_acc"]),
        "wide_gt15_delta_recall": float(het["by_gold_support_bin"]["wide_gt15"]["mean_delta_recall"]),
        "wide_gt15_delta_acc": float(het["by_gold_support_bin"]["wide_gt15"]["mean_delta_acc"]),
    }


def _gate1_classify_arm(
    arm: str,
    dream_row: dict[str, Any] | None,
    llada_row: dict[str, Any] | None,
) -> dict[str, Any]:
    if arm == "b0_det":
        return {"status": "REFERENCE", "reason": "Stage I Strict Det anchor"}
    if not (dream_row and llada_row):
        return {"status": "MISSING", "reason": "Incomplete Dream/LLaDA run"}

    reasons: list[str] = []
    short_ok_all = True
    short_vals: list[float] = []
    for fam_name, row in (("dream", dream_row), ("llada", llada_row)):
        s32 = row.get("short32")
        if s32 is not None:
            comp = float(s32["compliance_mean"])
            short_vals.append(comp)
            if comp < 0.85:
                short_ok_all = False
                reasons.append(f"{fam_name}_short32={comp:.3f}<0.85")

    vs_d = dream_row["vs_det"]
    vs_l = llada_row["vs_det"]
    acc_ok_d = vs_d["delta_acc_mean"] >= -0.03
    acc_ok_l = vs_l["delta_acc_mean"] >= -0.03
    rec_gain_d = vs_d["delta_recall_mean"] > 0.0
    rec_gain_l = vs_l["delta_recall_mean"] > 0.0
    mean_rec_gain = 0.5 * (vs_d["delta_recall_mean"] + vs_l["delta_recall_mean"])
    mean_dacc = 0.5 * (vs_d["delta_acc_mean"] + vs_l["delta_acc_mean"])

    prior_d = dream_row.get("vs_prior")
    prior_l = llada_row.get("vs_prior")
    beats_prior_rec = (
        (prior_d is not None and prior_d["delta_recall_mean"] > 0.0)
        or (prior_l is not None and prior_l["delta_recall_mean"] > 0.0)
    )

    if not short_ok_all:
        return {"status": "RED", "reason": "; ".join(reasons)}
    if (not acc_ok_d and not rec_gain_d) or (not acc_ok_l and not rec_gain_l):
        return {
            "status": "RED",
            "reason": f"Acc+Recall drop (D: dAcc={vs_d['delta_acc_mean']:+.3f}, dRec={vs_d['delta_recall_mean']:+.4f}; "
            f"L: dAcc={vs_l['delta_acc_mean']:+.3f}, dRec={vs_l['delta_recall_mean']:+.4f})",
        }
    if arm == "m3_rac318" and short_ok_all and vs_d["delta_acc_mean"] >= -0.08 and vs_l["delta_acc_mean"] >= -0.08:
        if acc_ok_d and acc_ok_l and rec_gain_d and rec_gain_l:
            return {"status": "GREEN+PROTECTED", "reason": "Passes Green criteria and M3 protected slot"}
        return {"status": "PROTECTED_M3", "reason": "Reserved InfChat M3 slot (Short32>=0.85 & no severe Acc collapse)"}

    if acc_ok_d and acc_ok_l and (rec_gain_d or rec_gain_l) and mean_rec_gain > 0.0:
        if arm.startswith(("m", "a")) and not beats_prior_rec and not (
            (prior_d and prior_d["raref_diff"] > 0.0) or (prior_l and prior_l["raref_diff"] > 0.0)
        ):
            return {"status": "AMBER", "reason": "Passes Det NI/Recall, does not exceed matched PL prior Recall/Raref"}
        return {
            "status": "GREEN",
            "reason": f"Short32 OK; dAcc(D={vs_d['delta_acc_mean']:+.3f}, L={vs_l['delta_acc_mean']:+.3f}); "
            f"mean_dRec={mean_rec_gain:+.4f}",
        }

    return {
        "status": "AMBER",
        "reason": f"Mixed/partial pass (D dAcc={vs_d['delta_acc_mean']:+.3f}, dRec={vs_d['delta_recall_mean']:+.4f}; "
        f"L dAcc={vs_l['delta_acc_mean']:+.3f}, dRec={vs_l['delta_recall_mean']:+.4f}; mean_dAcc={mean_dacc:+.3f})",
    }


def _recommend_next_branch(
    arms_summary: dict[str, dict[str, Any]],
    gate1_verdicts: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    pl_pass = any(gate1_verdicts.get(a, {}).get("status") == "GREEN" for a in ("b1b_pl10", "b1c_pl15", "b1d_pl20"))
    rac_green = [a for a in ("m1_rac66", "m2_rac36", "m2b_rac36_pl10", "m2mask_rac36", "m3_rac318") if "GREEN" in str(gate1_verdicts.get(a, {}).get("status", ""))]
    if rac_green:
        return {
            "branch": "PROCEED_II_B2_INFCHAT",
            "reason": f"RAC achieved Gate 1 Green on both Dream & LLaDA: {rac_green}",
            "rac_green_arms": rac_green,
        }
    if pl_pass:
        return {
            "branch": "PIVOT_1_KL_CONSTRAINED_RAC",
            "reason": "Pure PL prior achieved Gate 1 Green on both models while unconstrained RAC missed Acc margin on >=1 model -> activate --rac-kl-cap 0.10",
            "rac_green_arms": [],
        }
    return {
        "branch": "PIVOT_2_EARLY_WINDOW_RAC",
        "reason": "Both PL10 and PL15 failed Acc gate on >=1 model (LLaDA CovQA non-inferiority trap) -> run Early-Window RAC (rho=0.5) + EW-PL10 control",
        "rac_green_arms": [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s1-root", type=Path, default=ROOT / "results" / "stage1_premethod")
    parser.add_argument("--p2b1-root", type=Path, default=ROOT / "results" / "stage2_phase2b1")
    args = parser.parse_args()

    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    cov_qids = list(manifest["splits"]["coverageqa"]["val_unseen"])
    covqa_meta = {r["id"]: r for r in load_frozen_dataset("coverageqa", allowed_ids=set(cov_qids), allow_test_unseen=False)}
    short_meta = {r["id"]: r for r in select_items(["short_suite"], "short_suite")}
    short_qids = sorted(short_meta)

    families_data: dict[str, dict[str, Any]] = {}
    for fam in ("dream", "llada"):
        cov_dirs: dict[str, Path] = {
            "b0_det": args.s1_root / f"clean_temp_factorial/s1_{fam}_stpp_tr06_ts06_at00_k8",
            "b1d_pl20": args.s1_root / f"clean_temp_factorial/s1_{fam}_stpp_tr06_ts06_at20_k8",
        }
        short_dirs: dict[str, Path] = {}
        for arm in ARM_ORDER:
            p_cov = args.p2b1_root / f"p2b1_{fam}_covqa_{arm}"
            if arm not in cov_dirs and (p_cov / "predictions.jsonl").exists():
                cov_dirs[arm] = p_cov
            p_short = args.p2b1_root / f"p2b1_{fam}_short32_{arm}"
            if (p_short / "predictions.jsonl").exists():
                short_dirs[arm] = p_short

        # Stage I Short32 references (c00, c10, daedal) for completeness
        s1_short_refs: dict[str, Any] = {}
        for ref_tag in ("c00", "c10", "daedal"):
            rd = args.s1_root / f"short32/s1_{fam}_short32_{ref_tag}"
            if (rd / "predictions.jsonl").exists():
                sc = score_short_run(rd / "predictions.jsonl", short_meta)
                rm = json.loads((rd / "run_meta.json").read_text(encoding="utf-8"))
                rows_s = [json.loads(l) for l in (rd / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
                s1_short_refs[ref_tag] = {
                    "compliance_mean": round(float(sc["compliance"]["mean"]), 4),
                    "overshoot_mean": round(float(sc["overshoot"]["mean"]), 4),
                    "mean_words": _short32_words(rd / "predictions.jsonl", short_qids),
                    "mean_nfe": _infer_task_nfe_summary(rd, rows_s, "short_suite", rm).get("mean_nfe"),
                }

        scored_cov: dict[str, dict[str, Any]] = {}
        for arm, rdir in cov_dirs.items():
            scored_cov[arm] = _score_covqa_simple(rdir, cov_qids, covqa_meta, k=8)

        det_cov = scored_cov.get("b0_det")
        arm_rows: dict[str, Any] = {}
        for arm in ARM_ORDER:
            if arm not in scored_cov:
                continue
            sc = scored_cov[arm]
            rm = sc["run_meta"]
            acc_s = sc.get("acceptance") or {}
            t_s = rm.get("stage2_telemetry_summary") or {}
            ex112 = _covqa_excl_112(sc, cov_qids)
            row: dict[str, Any] = {
                "valid_hits": int(sc["valid_hits"]),
                "distinct_groups": int(sc["distinct_groups"]),
                "recall": round(float(sc["coverage_recall_ci"]["mean"]), 5),
                "acc": round(float(sc["per_draw_accuracy_ci"]["mean"]), 4),
                "recall_excl_112": ex112["recall_excl_112"],
                "acc_excl_112": ex112["acc_excl_112"],
                "recall_112": ex112["recall_112"],
                "acc_112": ex112["acc_112"],
                "wall_sec": round(float((sc.get("nfe_summary") or {}).get("wall_sec") or rm.get("run_sec") or 0.0), 2),
                "dt": round(float(acc_s.get("local_displacement_dt", rm.get("local_displacement_dt") or 0.0)), 4),
                "dt_cont": round(float(acc_s.get("local_displacement_dt_content", rm.get("local_displacement_dt_content") or 0.0)), 4),
                "dt_stop": round(float(acc_s.get("local_displacement_dt_stop", rm.get("local_displacement_dt_stop") or 0.0)), 4),
                "tail_acc_le03": round(float(acc_s.get("tail_content_acceptance_le03", float("nan"))), 4) if acc_s else None,
                "telemetry": t_s if t_s else None,
                "vs_det": _compare_pair(sc, det_cov, cov_qids) if det_cov else None,
            }
            p_key = MATCHED_PRIOR_REF.get(arm)
            if p_key and p_key != "b0_det" and p_key in scored_cov:
                row["matched_prior_key"] = p_key
                row["vs_prior"] = _compare_pair(sc, scored_cov[p_key], cov_qids)
            else:
                row["matched_prior_key"] = "b0_det"
                row["vs_prior"] = row["vs_det"]

            if arm in short_dirs:
                sd = short_dirs[arm]
                s_sc = score_short_run(sd / "predictions.jsonl", short_meta)
                s_rm = json.loads((sd / "run_meta.json").read_text(encoding="utf-8"))
                s_rows = [json.loads(l) for l in (sd / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
                row["short32"] = {
                    "compliance_mean": round(float(s_sc["compliance"]["mean"]), 4),
                    "compliance_ci_low": round(float(s_sc["compliance"]["ci_low"]), 4),
                    "compliance_ci_high": round(float(s_sc["compliance"]["ci_high"]), 4),
                    "overshoot_mean": round(float(s_sc["overshoot"]["mean"]), 4),
                    "empty_mean": round(float(s_sc["empty_rate"]["mean"]), 4),
                    "mean_words": _short32_words(sd / "predictions.jsonl", short_qids),
                    "mean_nfe": _infer_task_nfe_summary(sd, s_rows, "short_suite", s_rm).get("mean_nfe"),
                    "wall_sec": round(float(s_rm.get("run_sec") or 0.0), 2),
                    "telemetry": s_rm.get("stage2_telemetry_summary") or None,
                }
            arm_rows[arm] = row

        families_data[fam] = {
            "arms": arm_rows,
            "stage1_short32_refs": s1_short_refs,
        }

    gate1_verdicts: dict[str, dict[str, Any]] = {}
    for arm in ARM_ORDER:
        gate1_verdicts[arm] = _gate1_classify_arm(
            arm,
            families_data["dream"]["arms"].get(arm),
            families_data["llada"]["arms"].get(arm),
        )

    branch_decision = _recommend_next_branch(families_data, gate1_verdicts)
    leakage = _audit_zero_test_leakage()
    if not leakage["clean_zero_leakage"]:
        raise RuntimeError(f"Zero-test-leakage check FAILED: {leakage}")

    payload = {
        "families": families_data,
        "gate1_verdicts": gate1_verdicts,
        "branch_decision": branch_decision,
        "zero_test_leakage": leakage,
    }
    args.p2b1_root.mkdir(parents=True, exist_ok=True)
    out_json = args.p2b1_root / "phase2b1_gate1_summary.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Build concise markdown Gate 1 report
    md: list[str] = [
        "# Stage II-B1 Gate 1 Report (`CovQA val_unseen` + `Short32 short_suite`, K=8, T=32, L=64)",
        "",
        f"- **Zero Test Leakage Audit:** `clean_zero_leakage={leakage['clean_zero_leakage']}` (`test_unseen_touched={leakage['test_unseen_touched']}/{leakage['sealed_test_unseen_total']}`, `short_test_touched={leakage['short_test_touched']}/{leakage['sealed_short_test_total']}`, `run_meta_scanned={leakage['run_meta_scanned']}`)",
        f"- **Automated Gate 1 Branch Decision:** **`{branch_decision['branch']}`** — {branch_decision['reason']}",
        "",
    ]
    for fam in ("dream", "llada"):
        md.extend([
            f"## {fam.upper()} (`CovQA val_unseen 20q` + `Short32 24q`)",
            "",
            "| Arm | Hits | Groups | Recall@8 | Acc | `ΔRec vs Det` | `ΔAcc vs Det [95% CI]` | `ΔRec vs Prior` | `ΔAcc vs Prior` | `Raref vs Prior (p)` | `Excl.112 ΔAcc` | `Short32 Comp` | `E[U]` | `E[R]` | `KL(q||q0)` | `OcclTok` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for arm in ARM_ORDER:
            row = families_data[fam]["arms"].get(arm)
            if not row:
                continue
            vd = row["vs_det"] or {}
            vp = row["vs_prior"] or {}
            tel = row.get("telemetry") or {}
            s32 = row.get("short32")
            s32_s = f"{s32['compliance_mean']:.3f}" if s32 else "—"
            raref_s = f"{vp.get('raref_cand', 0):.2f} vs {vp.get('raref_ref', 0):.2f} ({vp.get('raref_p', 1):.3f})" if arm != "b0_det" else "—"
            eu_s = f"{tel['expected_u']:.4f}" if tel else "—"
            er_s = f"{tel['expected_r']:.4f}" if tel else "—"
            kl_s = f"{tel['policy_kl_vs_q0']:.4f}" if tel else "—"
            oc_s = f"{tel['committed_content_occluded_tokens']}" if tel else "—"
            d_acc_ci = f"{vd.get('delta_acc_mean', 0):+.3f} [{vd.get('delta_acc_ci_low', 0):+.3f},{vd.get('delta_acc_ci_high', 0):+.3f}]" if arm != "b0_det" else "—"
            md.append(
                f"| `{arm}` | {row['valid_hits']} | **{row['distinct_groups']}** | {row['recall']:.4f} | {row['acc']:.3f} | "
                f"{vd.get('delta_recall_mean', 0):+.4f} | {d_acc_ci} | {vp.get('delta_recall_mean', 0):+.4f} | {vp.get('delta_acc_mean', 0):+.3f} | "
                f"{raref_s} | {vd.get('delta_acc_excl_112', 0):+.3f} | {s32_s} | {eu_s} | {er_s} | {kl_s} | {oc_s} |"
            )
        refs = families_data[fam]["stage1_short32_refs"]
        if refs:
            ref_str = ", ".join(f"`{k}`={v['compliance_mean']:.3f} (NFE={v['mean_nfe']})" for k, v in sorted(refs.items()))
            md.append(f"\n- Stage I `Short32` references ({fam}): {ref_str}")
        md.append("")

    md.extend([
        "## Joint Gate 1 Verdicts",
        "",
        "| Arm | Verdict | Reason |",
        "| :--- | :---: | :--- |",
    ])
    for arm in ARM_ORDER:
        gv = gate1_verdicts[arm]
        md.append(f"| `{arm}` | **{gv['status']}** | {gv['reason']} |")

    out_md = args.p2b1_root / "PHASE2B1_GATE1_REPORT.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[DONE] Saved Gate 1 summary JSON to {out_json} and report to {out_md}")


if __name__ == "__main__":
    main()
