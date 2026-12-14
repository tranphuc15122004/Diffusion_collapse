#!/usr/bin/env python3
"""Local Gate 2 analysis for Stage II-B2 (InfChat val_unseen + CovQA matched pair & EW controls)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_matched_temp_control import load_bge_embedder
from scripts.analyze_phase2b1 import _compare_pair, _covqa_excl_112
from scripts.analyze_stage1_premethod import (
    _audit_zero_test_leakage,
    _count_pos0_stop,
    _score_covqa_simple,
    _score_infchat_with_decomp,
)
from src.data_utils import load_frozen_dataset, load_protocol, resolve_model_spec
from src.metrics.stats import paired_non_inferiority_ci, paired_permutation_test


def _covqa_row(res: dict[str, Any], det_res: dict[str, Any], cov_qids: list[str], prior_res: dict[str, Any] | None = None) -> dict[str, Any]:
    rm = res["run_meta"]
    ts = rm.get("stage2_telemetry_summary") or {}
    ex112 = _covqa_excl_112(res, cov_qids)
    out: dict[str, Any] = {
        "valid_hits": int(res["valid_hits"]),
        "distinct_groups": int(res["distinct_groups"]),
        "recall": round(float(res["coverage_recall_ci"]["mean"]), 5),
        "acc": round(float(res["per_draw_accuracy_ci"]["mean"]), 4),
        "acc_excl_112": ex112["acc_excl_112"],
        "telemetry": {
            "expected_u": ts.get("expected_u"),
            "expected_r": ts.get("expected_r"),
            "policy_kl_vs_q0": ts.get("policy_kl_vs_q0"),
            "occluded_tok": ts.get("committed_content_occluded_tokens"),
        } if ts else None,
        "vs_det": _compare_pair(res, det_res, cov_qids),
    }
    if prior_res is not None:
        out["vs_matched"] = _compare_pair(res, prior_res, cov_qids)
    return out


def _inf_contrast(cand: dict[str, Any], ref: dict[str, Any], inf_qids: list[str]) -> dict[str, Any]:
    svp_c = [cand["per_prompt"][q]["sym_valid_pair"] for q in inf_qids]
    svp_r = [ref["per_prompt"][q]["sym_valid_pair"] for q in inf_qids]
    cl_c = [cand["per_prompt"][q]["clean_rate"] for q in inf_qids]
    cl_r = [ref["per_prompt"][q]["clean_rate"] for q in inf_qids]
    p_svp = float(paired_permutation_test(svp_r, svp_c, n_perm=10000, seed=42)["p_value"])
    ni_clean = paired_non_inferiority_ci(cl_r, cl_c, margin=-0.05, n_boot=5000, seed=42)
    return {
        "delta_svp": round(float(cand["sym_valid_pair"]["mean"] - ref["sym_valid_pair"]["mean"]), 4),
        "p_svp": round(p_svp, 4),
        "delta_clean": round(float(ni_clean["diff_mean"]), 4),
        "clean_ci_low": round(float(ni_clean["ci_low"]), 4),
        "clean_ci_high": round(float(ni_clean["ci_high"]), 4),
        "delta_p_both_valid": round(float(cand["p_both_valid"]["mean"] - ref["p_both_valid"]["mean"]), 4),
        "delta_cond_dissim": round(float(cand["cond_dissim_given_valid"]["mean"] - ref["cond_dissim_given_valid"]["mean"]), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s1-root", type=Path, default=ROOT / "results" / "stage1_premethod")
    parser.add_argument("--p2b1-root", type=Path, default=ROOT / "results" / "stage2_phase2b1")
    parser.add_argument("--p2b2-root", type=Path, default=ROOT / "results" / "stage2_phase2b2")
    args = parser.parse_args()

    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    cov_qids = list(manifest["splits"]["coverageqa"]["val_unseen"])
    inf_qids = list(manifest["splits"]["infinity_chat100"]["val_unseen"])
    covqa_meta = {r["id"]: r for r in load_frozen_dataset("coverageqa", allowed_ids=set(cov_qids), allow_test_unseen=False)}
    proto = load_protocol(ROOT / "configs" / "r6_protocol.yaml")

    # 1. CovQA Matched Pair Controls + Early-Window Factorial
    covqa_dirs: dict[str, dict[str, Path]] = {
        "dream": {
            "det": args.s1_root / "clean_temp_factorial/s1_dream_stpp_tr06_ts06_at00_k8",
            "native_pl15": args.p2b1_root / "p2b1_dream_covqa_b1c_pl15",
            "pair_pl15": args.p2b2_root / "p2b2_dream_covqa_pair_pl15",
            "m2_rac36": args.p2b1_root / "p2b1_dream_covqa_m2_rac36",
            "m3_rac318": args.p2b1_root / "p2b1_dream_covqa_m3_rac318",
        },
        "llada": {
            "det": args.s1_root / "clean_temp_factorial/s1_llada_stpp_tr06_ts06_at00_k8",
            "native_pl10": args.p2b1_root / "p2b1_llada_covqa_b1b_pl10",
            "native_pl15": args.p2b1_root / "p2b1_llada_covqa_b1c_pl15",
            "pair_pl15": args.p2b2_root / "p2b2_llada_covqa_pair_pl15",
            "a2_rac_r06": args.p2b1_root / "p2b1_llada_covqa_a2_rac_r06",
            "m2_rac36": args.p2b1_root / "p2b1_llada_covqa_m2_rac36",
            "m3_rac318": args.p2b1_root / "p2b1_llada_covqa_m3_rac318",
            "pair_pl10": args.p2b2_root / "p2b2_llada_covqa_pair_pl10",
            "m2b_rac36_pl10": args.p2b1_root / "p2b1_llada_covqa_m2b_rac36_pl10",
            "ew05_pair_pl10": args.p2b2_root / "p2b2_llada_covqa_ew05_pair_pl10",
            "m2b_ew05": args.p2b2_root / "p2b2_llada_covqa_m2b_ew05",
        },
    }
    covqa_scored: dict[str, dict[str, Any]] = {}
    covqa_summary: dict[str, dict[str, Any]] = {}
    for fam, dmap in covqa_dirs.items():
        covqa_scored[fam] = {k: _score_covqa_simple(p, cov_qids, covqa_meta, k=8) for k, p in dmap.items()}
        det_res = covqa_scored[fam]["det"]
        covqa_summary[fam] = {}
        for k, sc in covqa_scored[fam].items():
            ref_key = "pair_pl15"
            if k in ("pair_pl10", "m2b_rac36_pl10", "ew05_pair_pl10"):
                ref_key = "pair_pl10"
            elif k == "m2b_ew05":
                ref_key = "ew05_pair_pl10"
            elif k in ("det", "native_pl10", "native_pl15"):
                ref_key = "det"
            covqa_summary[fam][k] = _covqa_row(sc, det_res, cov_qids, covqa_scored[fam].get(ref_key))

    ll_c = covqa_scored["llada"]
    llada_factorial = {
        "rng_coupling_pair_pl15_minus_native_pl15": _compare_pair(ll_c["pair_pl15"], ll_c["native_pl15"], cov_qids),
        "rng_coupling_pair_pl10_minus_native_pl10": _compare_pair(ll_c["pair_pl10"], ll_c["native_pl10"], cov_qids),
        "true_rac_m3_minus_pair_pl15": _compare_pair(ll_c["m3_rac318"], ll_c["pair_pl15"], cov_qids),
        "true_rac_m2b_minus_pair_pl10": _compare_pair(ll_c["m2b_rac36_pl10"], ll_c["pair_pl10"], cov_qids),
        "ew_effect_ew05_pl10_minus_pair_pl10": _compare_pair(ll_c["ew05_pair_pl10"], ll_c["pair_pl10"], cov_qids),
        "ew_rac_increment_m2b_ew05_minus_ew05_pl10": _compare_pair(ll_c["m2b_ew05"], ll_c["ew05_pair_pl10"], cov_qids),
        "ew_rescue_m2b_ew05_minus_m2b": _compare_pair(ll_c["m2b_ew05"], ll_c["m2b_rac36_pl10"], cov_qids),
    }
    dr_c = covqa_scored["dream"]
    dream_matched = {
        "rng_coupling_pair_pl15_minus_native_pl15": _compare_pair(dr_c["pair_pl15"], dr_c["native_pl15"], cov_qids),
        "true_rac_m2_minus_pair_pl15": _compare_pair(dr_c["m2_rac36"], dr_c["pair_pl15"], cov_qids),
        "true_rac_m3_minus_pair_pl15": _compare_pair(dr_c["m3_rac318"], dr_c["pair_pl15"], cov_qids),
    }

    # 2. InfChat Evaluation (BGE SVP + Decomposition + Pos0 EOS + Telemetry)
    encode_bge, bge_mdl = load_bge_embedder("cuda" if torch.cuda.is_available() else "cpu")
    infchat_scored: dict[str, dict[str, Any]] = {}
    infchat_summary: dict[str, dict[str, Any]] = {}
    infchat_contrasts: dict[str, dict[str, Any]] = {}
    for fam in ("dream", "llada"):
        sids = tuple(int(x) for x in resolve_model_spec("Dream" if fam == "dream" else "LLaDA", proto)["stop_token_ids"])
        infchat_scored[fam] = {}
        infchat_summary[fam] = {}
        for arm in ("b0_det", "pair_pl15", "m3_rac318"):
            rdir = args.p2b2_root / f"p2b2_{fam}_infchat_{arm}"
            sc = _score_infchat_with_decomp(rdir, inf_qids, encode_bge, k=8)
            infchat_scored[fam][arm] = sc
            rm = sc["run_meta"]
            ts = rm.get("stage2_telemetry_summary") or {}
            acc_s = sc.get("acceptance") or {}
            p0 = _count_pos0_stop(rdir, sids, "infinity_chat100", set(inf_qids))
            infchat_summary[fam][arm] = {
                "clean_rate": round(float(sc["clean_rate"]["mean"]), 4),
                "p_both_valid": round(float(sc["p_both_valid"]["mean"]), 4),
                "cond_dissim_given_valid": round(float(sc["cond_dissim_given_valid"]["mean"]), 4),
                "sym_valid_pair": round(float(sc["sym_valid_pair"]["mean"]), 4),
                "svp_ci_low": round(float(sc["sym_valid_pair"]["ci_low"]), 4),
                "svp_ci_high": round(float(sc["sym_valid_pair"]["ci_high"]), 4),
                "short_lt12w": round(float(sc["short_lt12w"]["mean"]), 4),
                "empty_rate": round(float(sc["empty_rate"]["mean"]), 4),
                "mean_rep4": round(float(sc["mean_rep4"]["mean"]), 4),
                "pos0_eos": f"{p0['pos0_eos_draws']}/{p0['n_draws']}",
                "dt": round(float(acc_s.get("local_displacement_dt", rm.get("local_displacement_dt") or 0.0)), 4),
                "dt_cont": round(float(acc_s.get("local_displacement_dt_content", rm.get("local_displacement_dt_content") or 0.0)), 4),
                "tail_acc_le03": round(float(acc_s.get("tail_content_acceptance_le03", float("nan"))), 4) if acc_s else None,
                "expected_u": ts.get("expected_u"),
                "expected_r": ts.get("expected_r"),
                "policy_kl_vs_q0": ts.get("policy_kl_vs_q0"),
                "ess": ts.get("ess"),
                "occluded_tok": ts.get("committed_content_occluded_tokens"),
                "boundary_eos_rate": ts.get("boundary_eos_event_rate"),
                "wall_sec": round(float((sc.get("nfe_summary") or {}).get("wall_sec") or rm.get("run_sec") or 0.0), 2),
            }
        infchat_contrasts[fam] = {
            "pair_pl15_vs_det": _inf_contrast(infchat_scored[fam]["pair_pl15"], infchat_scored[fam]["b0_det"], inf_qids),
            "m3_vs_det": _inf_contrast(infchat_scored[fam]["m3_rac318"], infchat_scored[fam]["b0_det"], inf_qids),
            "m3_vs_pair_pl15": _inf_contrast(infchat_scored[fam]["m3_rac318"], infchat_scored[fam]["pair_pl15"], inf_qids),
        }

    del bge_mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    leakage = _audit_zero_test_leakage()
    if not leakage["clean_zero_leakage"]:
        raise RuntimeError(f"Zero-test-leakage check FAILED: {leakage}")

    payload = {
        "covqa_summary": covqa_summary,
        "dream_matched": dream_matched,
        "llada_factorial": llada_factorial,
        "infchat_summary": infchat_summary,
        "infchat_contrasts": infchat_contrasts,
        "zero_test_leakage": leakage,
    }
    out_json = args.p2b2_root / "phase2b2_summary.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md: list[str] = [
        "# Stage II-B2 Report (`InfChat val_unseen L=128/T=64` + `CovQA Matched Pair & Early-Window Controls`, K=8)",
        "",
        f"- **Zero Test Leakage Audit:** `clean_zero_leakage={leakage['clean_zero_leakage']}` (`test_unseen_touched={leakage['test_unseen_touched']}/{leakage['sealed_test_unseen_total']}`, `short_test_touched={leakage['short_test_touched']}/{leakage['sealed_short_test_total']}`)",
        "",
        "## 1. InfChat `val_unseen` (`20q, K=8, L=128, T=64`)",
        "",
        "| Model / Arm | `Clean` | `P(both)` | `E[dissim|v]` | **`SVP`** `[95% CI]` | `Short<12w` | `Empty` | `Rep4` | `Pos0 EOS` | `E[U]` | `E[R]` | `KL(q||q0)` | `OcclTok` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for fam in ("dream", "llada"):
        for arm in ("b0_det", "pair_pl15", "m3_rac318"):
            r = infchat_summary[fam][arm]
            eu = f"{r['expected_u']:.4f}" if r["expected_u"] is not None else "—"
            er = f"{r['expected_r']:.4f}" if r["expected_r"] is not None else "—"
            kl = f"{r['policy_kl_vs_q0']:.4f}" if r["policy_kl_vs_q0"] is not None else "—"
            oc = f"{r['occluded_tok']}" if r["occluded_tok"] is not None else "—"
            md.append(
                f"| `{fam}/{arm}` | {r['clean_rate']:.3f} | {r['p_both_valid']:.3f} | {r['cond_dissim_given_valid']:.3f} | "
                f"**{r['sym_valid_pair']:.4f}** [{r['svp_ci_low']:.3f},{r['svp_ci_high']:.3f}] | "
                f"{r['short_lt12w']:.3f} | {r['empty_rate']:.3f} | {r['mean_rep4']:.4f} | {r['pos0_eos']} | {eu} | {er} | {kl} | {oc} |"
            )
    md.append("")
    for fam in ("dream", "llada"):
        md.append(f"### InfChat Paired Contrasts (`{fam}`)")
        for cname, cv in infchat_contrasts[fam].items():
            md.append(
                f"- `{cname}`: `ΔSVP = {cv['delta_svp']:+.4f}` (`p = {cv['p_svp']:.4f}`), "
                f"`ΔClean = {cv['delta_clean']:+.4f} [{cv['clean_ci_low']:+.4f}, {cv['clean_ci_high']:+.4f}]`, "
                f"`ΔP(both) = {cv['delta_p_both_valid']:+.4f}`, `Δdissim = {cv['delta_cond_dissim']:+.4f}`"
            )
        md.append("")

    md.extend([
        "## 2. CovQA Matched-Pair RNG Coupling & Early-Window Factorial (`val_unseen 20q, K=8`)",
        "",
        "| Model / Arm | Hits | Groups | Recall@8 | Acc | `ΔRec vs Det` | `ΔAcc vs Det [95% CI]` | `KL(q||q0)` | `OcclTok` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for fam in ("dream", "llada"):
        for k, row in covqa_summary[fam].items():
            vd = row["vs_det"]
            tel = row.get("telemetry") or {}
            kl_s = f"{tel['policy_kl_vs_q0']:.5f}" if tel and tel.get("policy_kl_vs_q0") is not None else "—"
            oc_s = f"{tel['occluded_tok']}" if tel and tel.get("occluded_tok") is not None else "—"
            dacc_s = f"{vd['delta_acc_mean']:+.3f} [{vd['delta_acc_ci_low']:+.3f},{vd['delta_acc_ci_high']:+.3f}]" if k != "det" else "—"
            md.append(
                f"| `{fam}/{k}` | {row['valid_hits']} | **{row['distinct_groups']}** | {row['recall']:.4f} | {row['acc']:.3f} | "
                f"{vd['delta_recall_mean']:+.4f} | {dacc_s} | {kl_s} | {oc_s} |"
            )
    md.extend(["", "### CovQA Key Factorial & Coupling Contrasts (`LLaDA` & `Dream`)", ""])
    for name, c in {**{f"dream/{k}": v for k, v in dream_matched.items()}, **{f"llada/{k}": v for k, v in llada_factorial.items()}}.items():
        md.append(
            f"- `{name}`: `ΔHits = {c['delta_hits']:+d}`, `ΔGroups = {c['delta_groups']:+d}`, "
            f"`ΔRecall = {c['delta_recall_mean']:+.4f}` (`p={c['delta_recall_p']:.4f}`), "
            f"`ΔAcc = {c['delta_acc_mean']:+.4f} [{c['delta_acc_ci_low']:+.4f}, {c['delta_acc_ci_high']:+.4f}]`, "
            f"`Raref = {c['raref_cand']:.2f} vs {c['raref_ref']:.2f}` (`p={c['raref_p']:.4f}`)"
        )

    out_md = args.p2b2_root / "PHASE2B2_REPORT.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[DONE] Saved Stage II-B2 JSON to {out_json} and report to {out_md}")


if __name__ == "__main__":
    main()
