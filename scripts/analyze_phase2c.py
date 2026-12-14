#!/usr/bin/env python3
"""Confirmatory multi-seed & mechanism analysis for Stage II-C (Zero test leakage)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_matched_temp_control import load_bge_embedder, score_short_run
from scripts.analyze_phase2b1 import _short32_words
from scripts.analyze_stage1_premethod import (
    _audit_zero_test_leakage,
    _count_pos0_stop,
    _score_covqa_simple,
    _score_infchat_with_decomp,
    compute_prompt_matched_rarefaction_pair,
)
from scripts.run_benchmark import select_items
from src.data_utils import load_frozen_dataset, load_protocol, resolve_model_spec
from src.metrics.h1_h2 import per_sample_fourgram_repeat
from src.metrics.knowledge import classify_open_outcome_symmetric, compute_coverageqa_metrics
from src.metrics.stats import (
    bootstrap_ci,
    holm_bonferroni,
    paired_non_inferiority_ci,
    paired_permutation_test,
)


def _inf_run_dir(root: Path, fam: str, arm: str, seed: int) -> Path:
    if seed == 42:
        return root / "stage2_phase2b2" / f"p2b2_{fam}_infchat_{arm}"
    return root / "stage2_phase2c" / f"p2c_{fam}_infchat_{arm}_s{seed}"


def _cov_run_dir(root: Path, fam: str, arm: str, seed: int) -> Path:
    if seed == 42:
        if arm == "b0_det":
            return root / "stage1_premethod" / "clean_temp_factorial" / f"s1_{fam}_stpp_tr06_ts06_at00_k8"
        if arm == "pair_pl15":
            return root / "stage2_phase2b2" / f"p2b2_{fam}_covqa_pair_pl15"
        return root / "stage2_phase2b1" / f"p2b1_{fam}_covqa_{arm}"
    return root / "stage2_phase2c" / f"p2c_{fam}_covqa_{arm}_s{seed}"


def _short_m3_dir(root: Path, fam: str, seed: int) -> Path:
    if seed == 42:
        return root / "stage2_phase2b1" / f"p2b1_{fam}_short32_m3_rac318"
    return root / "stage2_phase2c" / f"p2c_{fam}_short32_m3_rac318_s{seed}"


def _paired_prompt_diff_stats(
    cand_vecs: list[list[float]],
    ref_vecs: list[list[float]],
    margin: float = -0.05,
) -> dict[str, Any]:
    # Average per prompt across the included seeds first, keeping prompt as the statistical unit
    c_arr = np.mean(np.asarray(cand_vecs, dtype=np.float64), axis=0)
    r_arr = np.mean(np.asarray(ref_vecs, dtype=np.float64), axis=0)
    diff = (c_arr - r_arr).tolist()
    ci = bootstrap_ci(diff, n_boot=5000, seed=42)
    p = float(paired_permutation_test(r_arr.tolist(), c_arr.tolist(), n_perm=10000, seed=42)["p_value"])
    ni = paired_non_inferiority_ci(r_arr.tolist(), c_arr.tolist(), margin=margin, n_boot=5000, seed=42)
    return {
        "cand_mean": round(float(c_arr.mean()), 4),
        "ref_mean": round(float(r_arr.mean()), 4),
        "diff_mean": round(float(ci["mean"]), 4),
        "ci_low": round(float(ci["ci_low"]), 4),
        "ci_high": round(float(ci["ci_high"]), 4),
        "p_value": round(p, 4),
        "ni_pass_ci": bool(ni["non_inferior_ci"]),
        "ni_pass_point": bool(ni["non_inferior_point"]),
    }


def _extract_inf_prompt_vecs(sc: dict[str, Any], inf_qids: list[str], preds_by_q: dict[str, list[str]]) -> dict[str, list[float]]:
    svp_v, cl_v, pb_v, sh_v = [], [], [], []
    for q in inf_qids:
        pp = sc["per_prompt"][q]
        svp_v.append(float(pp["sym_valid_pair"]))
        cl_v.append(float(pp["clean_rate"]))
        ps = preds_by_q[q][:8]
        nv = sum(
            1 for p in ps
            if classify_open_outcome_symmetric((p or "").strip()) == "substantive"
            and per_sample_fourgram_repeat((p or "").strip(), n=4) < 0.05
        )
        pb_v.append((nv * (nv - 1) // 2) / 28.0)
        sh_v.append(sum(1 for p in ps if len(((p or "").strip()).split()) < 12) / 8.0)
    return {"svp": svp_v, "clean": cl_v, "p_both": pb_v, "short": sh_v}


def _nested_k_curves(
    pred_dirs_fresh: list[Path],
    dataset: str,
    qids: list[str],
    meta: dict[str, Any],
    encode_bge: Any | None = None,
) -> dict[str, Any]:
    # Concatenate K=8 from seed 101 and K=8 from seed 202 -> 16 i.i.d. draws per prompt
    joined: dict[str, list[str]] = {q: [] for q in qids}
    for d in pred_dirs_fresh:
        recs = {r["id"]: r for r in (json.loads(l) for l in (d / "predictions.jsonl").read_text().splitlines() if l.strip())}
        for q in qids:
            joined[q].extend(list(recs[q]["predictions"])[:8])

    out: dict[str, Any] = {}
    for k_sub in (2, 4, 8, 16):
        if dataset == "coverageqa":
            recs_k, accs_k, grp_sum = [], [], 0
            for q in qids:
                sub = joined[q][:k_sub]
                m = compute_coverageqa_metrics(sub, meta[q]["answers"], category=meta[q].get("category"))
                recs_k.append(float(m["recall"]))
                grp_sum += int(m["unique_valid"])
                from src.metrics.knowledge import clean_qa_prediction, match_coverageqa_group
                hits = sum(
                    1 for p in sub
                    if match_coverageqa_group(clean_qa_prediction(p), meta[q]["answers"], category=meta[q].get("category")) is not None
                )
                accs_k.append(hits / float(k_sub))
            out[f"k{k_sub}"] = {
                "groups_sum": int(grp_sum),
                "recall": round(float(np.mean(recs_k)), 5),
                "acc": round(float(np.mean(accs_k)), 4),
            }
        else:
            svps, cleans = [], []
            for q in qids:
                sub = joined[q][:k_sub]
                valid = [
                    (p or "").strip() for p in sub
                    if classify_open_outcome_symmetric((p or "").strip()) == "substantive"
                    and per_sample_fourgram_repeat((p or "").strip(), n=4) < 0.05
                ]
                nv = len(valid)
                tot = k_sub * (k_sub - 1) // 2
                f_q = (nv * (nv - 1) // 2) / float(tot) if tot else 0.0
                if nv >= 2:
                    vecs = encode_bge(valid)
                    sim = vecs @ vecs.T
                    iu = np.triu_indices(nv, k=1)
                    svp = f_q * float(np.mean(1.0 - sim[iu]))
                else:
                    svp = 0.0
                svps.append(svp)
                cleans.append(nv / float(k_sub))
            out[f"k{k_sub}"] = {
                "svp": round(float(np.mean(svps)), 4),
                "clean": round(float(np.mean(cleans)), 4),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    res_root = args.results_root

    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    cov_qids = list(manifest["splits"]["coverageqa"]["val_unseen"])
    inf_qids = list(manifest["splits"]["infinity_chat100"]["val_unseen"])
    covqa_meta = {r["id"]: r for r in load_frozen_dataset("coverageqa", allowed_ids=set(cov_qids), allow_test_unseen=False)}
    short_meta = {r["id"]: r for r in select_items(["short_suite"], "short_suite")}
    short_qids = sorted(short_meta)
    proto = load_protocol(ROOT / "configs" / "r6_protocol.yaml")

    encode_bge, bge_mdl = load_bge_embedder("cuda" if torch.cuda.is_available() else "cpu")

    # 1. InfChat Confirmatory Analysis (Seeds 42, 101, 202 + Live U_add)
    inf_runs: dict[str, dict[str, dict[int, Any]]] = {"dream": {}, "llada": {}}
    inf_vecs: dict[str, dict[str, dict[int, dict[str, list[float]]]]] = {"dream": {}, "llada": {}}
    uadd_ablation: dict[str, Any] = {}

    for fam in ("dream", "llada"):
        sids = tuple(int(x) for x in resolve_model_spec("Dream" if fam == "dream" else "LLaDA", proto)["stop_token_ids"])
        for arm in ("b0_det", "pair_pl15", "m3_rac318"):
            inf_runs[fam][arm] = {}
            inf_vecs[fam][arm] = {}
            for sd in (42, 101, 202):
                rdir = _inf_run_dir(res_root, fam, arm, sd)
                sc = _score_infchat_with_decomp(rdir, inf_qids, encode_bge, k=8)
                preds_by_q = {
                    r["id"]: list(r["predictions"])
                    for r in (json.loads(l) for l in (rdir / "predictions.jsonl").read_text().splitlines() if l.strip())
                    if r.get("dataset") == "infinity_chat100"
                }
                p0 = _count_pos0_stop(rdir, sids, "infinity_chat100", set(inf_qids))
                rm = sc["run_meta"]
                ts = rm.get("stage2_telemetry_summary") or {}
                inf_runs[fam][arm][sd] = {
                    "clean_rate": round(float(sc["clean_rate"]["mean"]), 4),
                    "p_both_valid": round(float(sc["p_both_valid"]["mean"]), 4),
                    "cond_dissim": round(float(sc["cond_dissim_given_valid"]["mean"]), 4),
                    "svp": round(float(sc["sym_valid_pair"]["mean"]), 4),
                    "short_lt12w": round(float(sc["short_lt12w"]["mean"]), 4),
                    "empty_rate": round(float(sc["empty_rate"]["mean"]), 4),
                    "rep4": round(float(sc["mean_rep4"]["mean"]), 4),
                    "pos0_eos": f"{p0['pos0_eos_draws']}/{p0['n_draws']}",
                    "expected_u": ts.get("expected_u"),
                    "expected_r": ts.get("expected_r"),
                    "kl": ts.get("policy_kl_vs_q0"),
                    "occluded_tok": ts.get("committed_content_occluded_tokens"),
                }
                inf_vecs[fam][arm][sd] = _extract_inf_prompt_vecs(sc, inf_qids, preds_by_q)

        # Live U_add (seed 101) vs M3 Joint (seed 101) vs pair_PL15 (seed 101)
        udir = res_root / "stage2_phase2c" / f"p2c_{fam}_infchat_m3_uadd_s101"
        usc = _score_infchat_with_decomp(udir, inf_qids, encode_bge, k=8)
        upreds = {
            r["id"]: list(r["predictions"])
            for r in (json.loads(l) for l in (udir / "predictions.jsonl").read_text().splitlines() if l.strip())
            if r.get("dataset") == "infinity_chat100"
        }
        up0 = _count_pos0_stop(udir, sids, "infinity_chat100", set(inf_qids))
        urm = usc["run_meta"]
        uts = urm.get("stage2_telemetry_summary") or {}
        uvec = _extract_inf_prompt_vecs(usc, inf_qids, upreds)
        uadd_ablation[fam] = {
            "uadd_metrics": {
                "clean_rate": round(float(usc["clean_rate"]["mean"]), 4),
                "p_both_valid": round(float(usc["p_both_valid"]["mean"]), 4),
                "cond_dissim": round(float(usc["cond_dissim_given_valid"]["mean"]), 4),
                "svp": round(float(usc["sym_valid_pair"]["mean"]), 4),
                "short_lt12w": round(float(usc["short_lt12w"]["mean"]), 4),
                "empty_rate": round(float(usc["empty_rate"]["mean"]), 4),
                "pos0_eos": f"{up0['pos0_eos_draws']}/{up0['n_draws']}",
                "expected_u": uts.get("expected_u"),
                "expected_r": uts.get("expected_r"),
                "kl": uts.get("policy_kl_vs_q0"),
                "occluded_tok": uts.get("committed_content_occluded_tokens"),
            },
            "joint_m3_s101": inf_runs[fam]["m3_rac318"][101],
            "pair_pl15_s101": inf_runs[fam]["pair_pl15"][101],
            "joint_minus_uadd_svp": _paired_prompt_diff_stats([inf_vecs[fam]["m3_rac318"][101]["svp"]], [uvec["svp"]], margin=-0.05),
            "joint_minus_uadd_clean": _paired_prompt_diff_stats([inf_vecs[fam]["m3_rac318"][101]["clean"]], [uvec["clean"]], margin=-0.05),
            "uadd_minus_pair_pl15_svp": _paired_prompt_diff_stats([uvec["svp"]], [inf_vecs[fam]["pair_pl15"][101]["svp"]], margin=-0.05),
        }

    # Confirmatory Fresh-Seed (101, 202) and All-3-Seed (42, 101, 202) Contrasts + Holm across 2 models
    inf_replication: dict[str, Any] = {}
    for split_tag, seed_set in (("fresh_101_202", (101, 202)), ("all_42_101_202", (42, 101, 202))):
        block: dict[str, Any] = {}
        for cname, a_cand, a_ref in (
            ("m3_vs_pair_pl15", "m3_rac318", "pair_pl15"),
            ("m3_vs_det", "m3_rac318", "b0_det"),
            ("pair_pl15_vs_det", "pair_pl15", "b0_det"),
        ):
            per_fam: dict[str, Any] = {}
            p_raws = []
            for fam in ("dream", "llada"):
                svp_st = _paired_prompt_diff_stats(
                    [inf_vecs[fam][a_cand][s]["svp"] for s in seed_set],
                    [inf_vecs[fam][a_ref][s]["svp"] for s in seed_set],
                )
                cl_st = _paired_prompt_diff_stats(
                    [inf_vecs[fam][a_cand][s]["clean"] for s in seed_set],
                    [inf_vecs[fam][a_ref][s]["clean"] for s in seed_set],
                    margin=-0.05,
                )
                pb_st = _paired_prompt_diff_stats(
                    [inf_vecs[fam][a_cand][s]["p_both"] for s in seed_set],
                    [inf_vecs[fam][a_ref][s]["p_both"] for s in seed_set],
                )
                per_fam[fam] = {"svp": svp_st, "clean": cl_st, "p_both": pb_st}
                p_raws.append(svp_st["p_value"])
            ph = holm_bonferroni(p_raws)
            per_fam["dream"]["svp"]["p_holm_2model"] = round(float(ph[0]), 4)
            per_fam["llada"]["svp"]["p_holm_2model"] = round(float(ph[1]), 4)
            block[cname] = per_fam
        inf_replication[split_tag] = block

    # Nested K={2,4,8,16} on InfChat (Fresh seeds 101 + 202)
    inf_k16: dict[str, Any] = {}
    for fam in ("dream", "llada"):
        inf_k16[fam] = {
            arm: _nested_k_curves(
                [_inf_run_dir(res_root, fam, arm, 101), _inf_run_dir(res_root, fam, arm, 202)],
                "infinity_chat100",
                inf_qids,
                {},
                encode_bge=encode_bge,
            )
            for arm in ("b0_det", "pair_pl15", "m3_rac318")
        }

    del bge_mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. CovQA Multi-Seed Analysis (42, 101, 202)
    cov_runs: dict[str, dict[str, dict[int, Any]]] = {"dream": {}, "llada": {}}
    cov_scored: dict[str, dict[str, dict[int, Any]]] = {"dream": {}, "llada": {}}
    cov_k16: dict[str, Any] = {}
    for fam in ("dream", "llada"):
        for arm in ("b0_det", "pair_pl15", "m3_rac318"):
            cov_runs[fam][arm] = {}
            cov_scored[fam][arm] = {}
            for sd in (42, 101, 202):
                sc = _score_covqa_simple(_cov_run_dir(res_root, fam, arm, sd), cov_qids, covqa_meta, k=8)
                cov_scored[fam][arm][sd] = sc
                ts = sc["run_meta"].get("stage2_telemetry_summary") or {}
                cov_runs[fam][arm][sd] = {
                    "hits": int(sc["valid_hits"]),
                    "groups": int(sc["distinct_groups"]),
                    "recall": round(float(sc["coverage_recall_ci"]["mean"]), 5),
                    "acc": round(float(sc["per_draw_accuracy_ci"]["mean"]), 4),
                    "kl": ts.get("policy_kl_vs_q0"),
                    "occluded_tok": ts.get("committed_content_occluded_tokens"),
                }
        cov_k16[fam] = {
            arm: _nested_k_curves(
                [_cov_run_dir(res_root, fam, arm, 101), _cov_run_dir(res_root, fam, arm, 202)],
                "coverageqa",
                cov_qids,
                covqa_meta,
            )
            for arm in ("b0_det", "pair_pl15", "m3_rac318")
        }

    cov_replication: dict[str, Any] = {}
    for split_tag, seed_set in (("fresh_101_202", (101, 202)), ("all_42_101_202", (42, 101, 202))):
        block = {}
        for cname, a_cand, a_ref in (
            ("m3_vs_det", "m3_rac318", "b0_det"),
            ("m3_vs_pair_pl15", "m3_rac318", "pair_pl15"),
            ("pair_pl15_vs_det", "pair_pl15", "b0_det"),
        ):
            per_fam = {}
            for fam in ("dream", "llada"):
                rec_st = _paired_prompt_diff_stats(
                    [cov_scored[fam][a_cand][s]["per_prompt_recall"] for s in seed_set],
                    [cov_scored[fam][a_ref][s]["per_prompt_recall"] for s in seed_set],
                )
                acc_st = _paired_prompt_diff_stats(
                    [cov_scored[fam][a_cand][s]["per_prompt_acc"] for s in seed_set],
                    [cov_scored[fam][a_ref][s]["per_prompt_acc"] for s in seed_set],
                    margin=-0.03,
                )
                rarefs = [
                    compute_prompt_matched_rarefaction_pair(
                        cov_scored[fam][a_cand][s]["q_data"],
                        cov_scored[fam][a_ref][s]["q_data"],
                    )
                    for s in seed_set
                ]
                per_fam[fam] = {
                    "recall": rec_st,
                    "acc": acc_st,
                    "mean_hits_cand": round(float(np.mean([cov_runs[fam][a_cand][s]["hits"] for s in seed_set])), 2),
                    "mean_hits_ref": round(float(np.mean([cov_runs[fam][a_ref][s]["hits"] for s in seed_set])), 2),
                    "mean_groups_cand": round(float(np.mean([cov_runs[fam][a_cand][s]["groups"] for s in seed_set])), 2),
                    "mean_groups_ref": round(float(np.mean([cov_runs[fam][a_ref][s]["groups"] for s in seed_set])), 2),
                    "mean_raref_cand": round(float(np.mean([rf["sum_expected_groups_a"] for rf in rarefs])), 2),
                    "mean_raref_ref": round(float(np.mean([rf["sum_expected_groups_b"] for rf in rarefs])), 2),
                }
            block[cname] = per_fam
        cov_replication[split_tag] = block

    # 3. Short32 M3 Replication (Seeds 42, 101, 202)
    short_m3: dict[str, Any] = {"dream": {}, "llada": {}}
    for fam in ("dream", "llada"):
        comps = []
        for sd in (42, 101, 202):
            sd_dir = _short_m3_dir(res_root, fam, sd)
            sc = score_short_run(sd_dir / "predictions.jsonl", short_meta)
            mw = _short32_words(sd_dir / "predictions.jsonl", short_qids)
            comp = round(float(sc["compliance"]["mean"]), 4)
            comps.append(comp)
            short_m3[fam][f"s{sd}"] = {
                "compliance": comp,
                "overshoot": round(float(sc["overshoot"]["mean"]), 4),
                "mean_words": mw,
                "pass_085": comp >= 0.85,
            }
        short_m3[fam]["fresh_mean_compliance"] = round(float(np.mean(comps[1:])), 4)
        short_m3[fam]["all3_mean_compliance"] = round(float(np.mean(comps)), 4)

    leakage = _audit_zero_test_leakage()
    if not leakage["clean_zero_leakage"]:
        raise RuntimeError(f"Zero-test-leakage check FAILED: {leakage}")

    payload = {
        "infchat_per_seed": inf_runs,
        "infchat_replication": inf_replication,
        "infchat_uadd_ablation": uadd_ablation,
        "infchat_nested_k16": inf_k16,
        "covqa_per_seed": cov_runs,
        "covqa_replication": cov_replication,
        "covqa_nested_k16": cov_k16,
        "short32_m3": short_m3,
        "zero_test_leakage": leakage,
    }
    out_dir = res_root / "stage2_phase2c"
    out_json = out_dir / "phase2c_summary.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md: list[str] = [
        "# Stage II-C Confirmatory Multi-Seed & Mechanism Report (`Seeds 101, 202` fresh + `Seed 42` selection)",
        "",
        f"- **Zero Test Leakage Audit:** `clean_zero_leakage={leakage['clean_zero_leakage']}` (`test_unseen_touched={leakage['test_unseen_touched']}/{leakage['sealed_test_unseen_total']}`, `short_test_touched={leakage['short_test_touched']}/{leakage['sealed_short_test_total']}`)",
        "",
        "## 1. InfChat Confirmatory Replication (`20q, K=8, L=128, T=64`)",
        "",
        "### Fresh-Seed Mean (`Seeds 101 & 202`) Paired Prompt Contrasts",
        "",
        "| Contrast | Model | `Ref SVP -> Cand SVP` | `ΔSVP [95% CI]` | `p_raw` | `p_holm` | `ΔClean [95% CI]` | `ΔP(both)` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cname in ("m3_vs_pair_pl15", "m3_vs_det", "pair_pl15_vs_det"):
        for fam in ("dream", "llada"):
            c = inf_replication["fresh_101_202"][cname][fam]
            s, cl, pb = c["svp"], c["clean"], c["p_both"]
            md.append(
                f"| `{cname}` | `{fam}` | {s['ref_mean']:.4f} -> **{s['cand_mean']:.4f}** | "
                f"**{s['diff_mean']:+.4f}** [{s['ci_low']:+.4f},{s['ci_high']:+.4f}] | {s['p_value']:.4f} | **{s['p_holm_2model']:.4f}** | "
                f"{cl['diff_mean']:+.4f} [{cl['ci_low']:+.4f},{cl['ci_high']:+.4f}] | {pb['diff_mean']:+.4f} |"
            )

    md.extend(["", "### Combined 3-Seed Mean (`Seeds 42, 101, 202`) Paired Prompt Contrasts", "",
               "| Contrast | Model | `Ref SVP -> Cand SVP` | `ΔSVP [95% CI]` | `p_raw` | `p_holm` | `ΔClean [95% CI]` | `ΔP(both)` |",
               "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |"])
    for cname in ("m3_vs_pair_pl15", "m3_vs_det", "pair_pl15_vs_det"):
        for fam in ("dream", "llada"):
            c = inf_replication["all_42_101_202"][cname][fam]
            s, cl, pb = c["svp"], c["clean"], c["p_both"]
            md.append(
                f"| `{cname}` | `{fam}` | {s['ref_mean']:.4f} -> **{s['cand_mean']:.4f}** | "
                f"**{s['diff_mean']:+.4f}** [{s['ci_low']:+.4f},{s['ci_high']:+.4f}] | {s['p_value']:.4f} | **{s['p_holm_2model']:.4f}** | "
                f"{cl['diff_mean']:+.4f} [{cl['ci_low']:+.4f},{cl['ci_high']:+.4f}] | {pb['diff_mean']:+.4f} |"
            )

    md.extend(["", "### InfChat Per-Seed Breakdown", "",
               "| Model / Arm | Seed | `Clean` | `P(both)` | `dissim` | **`SVP`** | `Short<12w` | `Empty` | `Pos0 EOS` | `E[U]` | `KL` | `OcclTok` |",
               "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"])
    for fam in ("dream", "llada"):
        for arm in ("b0_det", "pair_pl15", "m3_rac318"):
            for sd in (42, 101, 202):
                r = inf_runs[fam][arm][sd]
                eu = f"{r['expected_u']:.4f}" if r["expected_u"] is not None else "—"
                kl = f"{r['kl']:.4f}" if r["kl"] is not None else "—"
                oc = f"{r['occluded_tok']}" if r["occluded_tok"] is not None else "—"
                md.append(
                    f"| `{fam}/{arm}` | {sd} | {r['clean_rate']:.3f} | {r['p_both_valid']:.3f} | {r['cond_dissim']:.3f} | "
                    f"**{r['svp']:.4f}** | {r['short_lt12w']:.3f} | {r['empty_rate']:.3f} | {r['pos0_eos']} | {eu} | {kl} | {oc} |"
                )

    md.extend(["", "## 2. Live `U_add` Interaction Ablation (`InfChat Seed 101`)", ""])
    for fam in ("dream", "llada"):
        ua = uadd_ablation[fam]
        um, jm, pm = ua["uadd_metrics"], ua["joint_m3_s101"], ua["pair_pl15_s101"]
        ds = ua["joint_minus_uadd_svp"]
        dc = ua["joint_minus_uadd_clean"]
        md.append(
            f"- **{fam.upper()}:** `pair_PL15` (`SVP={pm['svp']:.4f}, Clean={pm['clean_rate']:.3f}, Pos0={pm['pos0_eos']}`) | "
            f"`U_add` (`SVP={um['svp']:.4f}, Clean={um['clean_rate']:.3f}, Pos0={um['pos0_eos']}, KL={um['kl']:.4f}, Occl={um['occluded_tok']}`) | "
            f"**`M3 Joint`** (`SVP={jm['svp']:.4f}, Clean={jm['clean_rate']:.3f}, Pos0={jm['pos0_eos']}, KL={jm['kl']:.4f}, Occl={jm['occluded_tok']}`) -> "
            f"`Joint - U_add`: `ΔSVP = {ds['diff_mean']:+.4f} (p={ds['p_value']:.4f})`, `ΔClean = {dc['diff_mean']:+.4f}`"
        )

    md.extend(["", "## 3. CovQA Multi-Seed (`Seeds 42, 101, 202`)", "",
               "### Fresh-Seed (`101, 202`) & 3-Seed (`42, 101, 202`) Means", "",
               "| Split | Model | Contrast | `Hits (Ref->Cand)` | `Groups (Ref->Cand)` | `ΔRecall [95% CI]` (`p`) | `ΔAcc [95% CI]` (`p`) | `Raref (Cand vs Ref)` |",
               "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |"])
    for st in ("fresh_101_202", "all_42_101_202"):
        for fam in ("dream", "llada"):
            for cn in ("m3_vs_det", "m3_vs_pair_pl15"):
                c = cov_replication[st][cn][fam]
                r_s, a_s = c["recall"], c["acc"]
                md.append(
                    f"| `{st}` | `{fam}` | `{cn}` | {c['mean_hits_ref']:.1f} -> {c['mean_hits_cand']:.1f} | "
                    f"{c['mean_groups_ref']:.1f} -> **{c['mean_groups_cand']:.1f}** | "
                    f"{r_s['diff_mean']:+.4f} [{r_s['ci_low']:+.4f},{r_s['ci_high']:+.4f}] ({r_s['p_value']:.3f}) | "
                    f"{a_s['diff_mean']:+.4f} [{a_s['ci_low']:+.4f},{a_s['ci_high']:+.4f}] ({a_s['p_value']:.3f}) | "
                    f"{c['mean_raref_cand']:.2f} vs {c['mean_raref_ref']:.2f} |"
                )

    md.extend(["", "## 4. Nested `K={2,4,8,16}` Pooled Fresh-Seed Curves (`101 + 202`)", ""])
    for fam in ("dream", "llada"):
        md.append(f"- **{fam.upper()} InfChat SVP (`K=2/4/8/16`):** " + " | ".join(
            f"`{arm}`: " + "/".join(f"{inf_k16[fam][arm][f'k{k}']['svp']:.4f}" for k in (2, 4, 8, 16))
            for arm in ("b0_det", "pair_pl15", "m3_rac318")
        ))
        md.append(f"- **{fam.upper()} CovQA Groups (`K=2/4/8/16`):** " + " | ".join(
            f"`{arm}`: " + "/".join(f"{cov_k16[fam][arm][f'k{k}']['groups_sum']}" for k in (2, 4, 8, 16))
            for arm in ("b0_det", "pair_pl15", "m3_rac318")
        ))

    md.extend(["", "## 5. Short32 `M3` Replication (`Seeds 42, 101, 202`, Gate `>= 0.85`)", ""])
    for fam in ("dream", "llada"):
        s_str = ", ".join(f"`s{sd}`={short_m3[fam][f's{sd}']['compliance']:.3f} (pass={short_m3[fam][f's{sd}']['pass_085']})" for sd in (42, 101, 202))
        md.append(f"- **{fam.upper()}:** {s_str} | Fresh mean=`{short_m3[fam]['fresh_mean_compliance']:.3f}`, All-3=`{short_m3[fam]['all3_mean_compliance']:.3f}`")

    out_md = out_dir / "PHASE2C_REPORT.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[DONE] Saved Stage II-C summary to {out_json} and report to {out_md}")


if __name__ == "__main__":
    main()
