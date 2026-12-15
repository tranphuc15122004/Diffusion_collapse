#!/usr/bin/env python3
"""Confirmatory multi-model, multi-seed Phase C analysis & ranked ACL report generator.

Automatically discovers all completed runs under `--results-dir` (e.g. `results/phase_c_test`)
across 4 models (Dream, LLaDA, LLaDA2.0-mini, SDAR), 3 datasets (InfChat, CovQA, Short32),
all arms (b0_det, pair_pl15, tlc10, egi, daedal, m3_rac318, m3_uadd), and all seeds.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_matched_temp_control import load_bge_embedder, score_short_run
from scripts.analyze_phase2b1 import _compare_pair, _short32_words
from scripts.analyze_phase2c import _extract_inf_prompt_vecs, _paired_prompt_diff_stats
from scripts.analyze_stage1_premethod import (
    _count_pos0_stop,
    _score_covqa_simple,
    _score_infchat_with_decomp,
    compute_prompt_matched_rarefaction_pair,
)
from scripts.run_benchmark import select_items
from src.data_utils import load_frozen_dataset, load_protocol, resolve_model_spec
from src.metrics.h1_h2 import per_sample_fourgram_repeat
from src.metrics.knowledge import (
    clean_qa_prediction,
    classify_open_outcome_symmetric,
    compute_coverageqa_metrics,
    match_coverageqa_group,
)
from src.metrics.stats import holm_bonferroni

MODEL_ORDER = ("dream", "llada", "llada2", "sdar")
MODEL_LABELS = {
    "dream": "Dream-7B",
    "llada": "LLaDA-8B",
    "llada2": "LLaDA2.0-mini",
    "sdar": "SDAR-8B-Chat-b32",
}
ARM_ORDER = ("b0_det", "pair_pl15", "tlc10", "egi", "daedal", "m3_rac318", "m3_uadd")
FIXED_NFE_ARMS = ("b0_det", "pair_pl15", "tlc10", "egi", "m3_rac318")


def _r_half_up(val: float, decimals: int = 1) -> str:
    q = Decimal("1") if decimals == 0 else Decimal(f"1e-{decimals}")
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def _nested_k_curves_multi_seed(
    pred_dirs: list[Path],
    dataset: str,
    qids: list[str],
    meta: dict[str, Any],
    encode_bge: Any | None = None,
) -> dict[str, Any]:
    joined: dict[str, list[str]] = {q: [] for q in qids}
    for d in pred_dirs:
        recs = {
            r["id"]: r
            for r in (json.loads(ln) for ln in (d / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
        }
        for q in qids:
            if q in recs:
                joined[q].extend(list(recs[q]["predictions"])[:8])

    max_avail = min((len(joined[q]) for q in qids), default=0)
    k_grid = [k for k in (2, 4, 8, 16, 24) if k <= max_avail]
    out: dict[str, Any] = {}
    for k_sub in k_grid:
        if dataset == "coverageqa":
            recs_k, accs_k, grp_sum = [], [], 0
            for q in qids:
                sub = joined[q][:k_sub]
                m = compute_coverageqa_metrics(sub, meta[q]["answers"], category=meta[q].get("category"))
                recs_k.append(float(m["recall"]))
                grp_sum += int(m["unique_valid"])
                hits = sum(
                    1
                    for p in sub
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
                    (p or "").strip()
                    for p in sub
                    if classify_open_outcome_symmetric((p or "").strip()) == "substantive"
                    and per_sample_fourgram_repeat((p or "").strip(), n=4) < 0.05
                ]
                nv = len(valid)
                tot = k_sub * (k_sub - 1) // 2
                f_q = (nv * (nv - 1) // 2) / float(tot) if tot else 0.0
                if nv >= 2 and encode_bge is not None:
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


def _discover_runs(results_dir: Path) -> dict[tuple[str, str, str, int], Path]:
    """Map `(fam, ds_tag, arm, seed) -> run_dir` for all complete runs under `results_dir`."""
    found: dict[tuple[str, str, str, int], Path] = {}
    if not results_dir.exists():
        return found
    for d in sorted(results_dir.iterdir()):
        if not d.is_dir():
            continue
        pred_p = d / "predictions.jsonl"
        meta_p = d / "run_meta.json"
        if not (pred_p.exists() and meta_p.exists()):
            continue
        parts = d.name.split("_")
        # Pattern: <prefix>_<fam>_<ds_tag>_<arm...>_s<seed>
        if len(parts) < 5 or not parts[-1].startswith("s"):
            continue
        try:
            seed = int(parts[-1][1:])
        except ValueError:
            continue
        fam = parts[1]
        ds_tag = parts[2]
        arm = "_".join(parts[3:-1])
        if fam in MODEL_ORDER and arm in ARM_ORDER:
            found[(fam, ds_tag, arm, seed)] = d
    return found


def _mean_inf_metrics(seed_rows: list[dict[str, Any]]) -> dict[str, Any]:
    nfes = [float(r["mean_nfe"]) for r in seed_rows if r.get("mean_nfe") is not None]
    occls = [int(r["occluded_tok"]) for r in seed_rows if r.get("occluded_tok") is not None]
    pos0_num = sum(int(str(r["pos0_eos"]).split("/")[0]) for r in seed_rows if "/" in str(r.get("pos0_eos", "")))
    pos0_den = sum(int(str(r["pos0_eos"]).split("/")[1]) for r in seed_rows if "/" in str(r.get("pos0_eos", "")))
    return {
        "n_seeds": len(seed_rows),
        "mean_nfe": round(float(np.mean(nfes)), 2) if nfes else None,
        "clean_rate": round(float(np.mean([r["clean_rate"] for r in seed_rows])), 4),
        "p_both_valid": round(float(np.mean([r["p_both_valid"] for r in seed_rows])), 4),
        "cond_dissim": round(float(np.mean([r["cond_dissim"] for r in seed_rows])), 4),
        "svp": round(float(np.mean([r["svp"] for r in seed_rows])), 4),
        "short_lt12w": round(float(np.mean([r["short_lt12w"] for r in seed_rows])), 4),
        "empty_rate": round(float(np.mean([r["empty_rate"] for r in seed_rows])), 4),
        "rep4": round(float(np.mean([r["rep4"] for r in seed_rows])), 4),
        "pos0_eos": f"{pos0_num}/{pos0_den}" if pos0_den > 0 else "0/0",
        "occluded_tok": int(sum(occls)) if occls else None,
    }


def _mean_cov_metrics(seed_rows: list[dict[str, Any]]) -> dict[str, Any]:
    nfes = [float(r["mean_nfe"]) for r in seed_rows if r.get("mean_nfe") is not None]
    return {
        "n_seeds": len(seed_rows),
        "mean_nfe": round(float(np.mean(nfes)), 2) if nfes else None,
        "hits": round(float(np.mean([r["hits"] for r in seed_rows])), 2),
        "groups": round(float(np.mean([r["groups"] for r in seed_rows])), 2),
        "recall": round(float(np.mean([r["recall"] for r in seed_rows])), 5),
        "acc": round(float(np.mean([r["acc"] for r in seed_rows])), 4),
    }


def _rank_markers(values_by_arm: dict[str, float], *, higher_is_better: bool = True) -> dict[str, int]:
    fixed = [(a, float(values_by_arm[a])) for a in FIXED_NFE_ARMS if a in values_by_arm]
    if not fixed:
        return {}
    unique_vals = sorted({round(v, 6) for _, v in fixed}, reverse=higher_is_better)
    rank_map: dict[str, int] = {}
    for arm, v in fixed:
        rv = round(v, 6)
        rank_map[arm] = unique_vals.index(rv) + 1
    return rank_map


def _fmt_ranked(val_str: str, rank: int | None) -> str:
    if rank == 1:
        return f"**{val_str}**"
    if rank == 2:
        return f"<u>{val_str}</u>"
    return val_str


def _pareto_check(inf_means: dict[str, dict[str, Any]], cov_means: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Check 2D Pareto non-dominance of fixed-NFE arms on `(InfChat SVP, CovQA Acc)`."""
    pts: dict[str, tuple[float, float]] = {}
    for arm in FIXED_NFE_ARMS:
        if arm in inf_means and arm in cov_means:
            pts[arm] = (float(inf_means[arm]["svp"]), float(cov_means[arm]["acc"]))
    dominated_by: dict[str, list[str]] = {a: [] for a in pts}
    for a, (xa, ya) in pts.items():
        for b, (xb, yb) in pts.items():
            if a == b:
                continue
            if xb >= xa - 1e-12 and yb >= ya - 1e-12 and (xb > xa + 1e-12 or yb > ya + 1e-12):
                dominated_by[a].append(b)
    frontier = [a for a, doms in dominated_by.items() if not doms]
    return {
        "points": {a: {"svp": round(xy[0], 4), "acc": round(xy[1], 4)} for a, xy in pts.items()},
        "pareto_frontier": frontier,
        "m3_on_frontier": "m3_rac318" in frontier if "m3_rac318" in pts else None,
        "m3_dominated_by": dominated_by.get("m3_rac318", []),
    }


def run_analysis(
    *,
    results_dir: Path,
    split_mode: str = "test",
    encode_bge: Any | None = None,
    inf_qids: list[str] | None = None,
    cov_qids: list[str] | None = None,
    short_qids: list[str] | None = None,
    covqa_meta: dict[str, Any] | None = None,
    short_meta: dict[str, Any] | None = None,
    stop_ids_by_model: dict[str, tuple[int, ...]] | None = None,
) -> tuple[dict[str, Any], str]:
    found = _discover_runs(results_dir)
    if not found:
        raise RuntimeError(f"No completed Phase C runs discovered in {results_dir}")

    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    ds_split = "test_unseen" if split_mode == "test" else "val_unseen"
    short_split = "short_test" if split_mode == "test" else "short_suite"

    if inf_qids is None:
        inf_qids = list(manifest["splits"]["infinity_chat100"][ds_split])
    if cov_qids is None:
        cov_qids = list(manifest["splits"]["coverageqa"][ds_split])
    if covqa_meta is None:
        covqa_meta = {
            r["id"]: r
            for r in load_frozen_dataset(
                "coverageqa",
                allowed_ids=set(cov_qids),
                allow_test_unseen=(ds_split == "test_unseen"),
            )
        }
    if short_meta is None:
        short_items = select_items([short_split], short_split)
        short_meta = {r["id"]: r for r in short_items}
    if short_qids is None:
        short_qids = sorted(short_meta)

    if stop_ids_by_model is None:
        proto = load_protocol(ROOT / "configs" / "r6_protocol.yaml")
        model_key_map = {"dream": "Dream", "llada": "LLaDA", "llada2": "llada2_mini", "sdar": "sdar_instruct"}
        stop_ids_by_model = {}
        for fam, mk in model_key_map.items():
            try:
                stop_ids_by_model[fam] = tuple(int(x) for x in resolve_model_spec(mk, proto)["stop_token_ids"])
            except Exception:
                stop_ids_by_model[fam] = ()

    own_bge = None
    if encode_bge is None:
        encode_bge, own_bge = load_bge_embedder("cuda" if torch.cuda.is_available() else "cpu")

    try:
        # 1. InfChat Scoring & Contrasts
        inf_per_seed: dict[str, dict[str, dict[int, Any]]] = {}
        inf_means: dict[str, dict[str, Any]] = {}
        inf_vecs: dict[str, dict[str, dict[int, dict[str, list[float]]]]] = {}
        inf_contrasts: dict[str, dict[str, Any]] = {}
        inf_k_scaling: dict[str, dict[str, Any]] = {}

        for fam in MODEL_ORDER:
            fam_arms = sorted({arm for (f, ds, arm, _) in found if f == fam and ds == "infchat"}, key=lambda a: ARM_ORDER.index(a))
            if not fam_arms:
                continue
            inf_per_seed[fam] = {}
            inf_means[fam] = {}
            inf_vecs[fam] = {}
            sids = stop_ids_by_model.get(fam, ())
            for arm in fam_arms:
                seeds = sorted({sd for (f, ds, a, sd) in found if f == fam and ds == "infchat" and a == arm})
                inf_per_seed[fam][arm] = {}
                inf_vecs[fam][arm] = {}
                for sd in seeds:
                    rdir = found[(fam, "infchat", arm, sd)]
                    sc = _score_infchat_with_decomp(rdir, inf_qids, encode_bge, k=8)
                    preds_by_q = {
                        r["id"]: list(r["predictions"])
                        for r in (json.loads(l) for l in (rdir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
                        if r.get("dataset") == "infinity_chat100"
                    }
                    p0 = _count_pos0_stop(rdir, sids, "infinity_chat100", set(inf_qids)) if sids else {"pos0_eos_draws": 0, "n_draws": 0}
                    rm = sc["run_meta"]
                    ts = rm.get("stage2_telemetry_summary") or {}
                    nfe = (sc.get("nfe_summary") or {}).get("mean_nfe", rm.get("mean_nfe"))
                    inf_per_seed[fam][arm][sd] = {
                        "mean_nfe": nfe,
                        "clean_rate": round(float(sc["clean_rate"]["mean"]), 4),
                        "p_both_valid": round(float(sc["p_both_valid"]["mean"]), 4),
                        "cond_dissim": round(float(sc["cond_dissim_given_valid"]["mean"]), 4),
                        "svp": round(float(sc["sym_valid_pair"]["mean"]), 4),
                        "short_lt12w": round(float(sc["short_lt12w"]["mean"]), 4),
                        "empty_rate": round(float(sc["empty_rate"]["mean"]), 4),
                        "rep4": round(float(sc["mean_rep4"]["mean"]), 4),
                        "pos0_eos": f"{p0.get('pos0_eos_draws', 0)}/{p0.get('n_draws', 0)}",
                        "expected_u": ts.get("expected_u"),
                        "expected_r": ts.get("expected_r"),
                        "kl": ts.get("policy_kl_vs_q0"),
                        "occluded_tok": ts.get("committed_content_occluded_tokens"),
                    }
                    inf_vecs[fam][arm][sd] = _extract_inf_prompt_vecs(sc, inf_qids, preds_by_q)

                inf_means[fam][arm] = _mean_inf_metrics([inf_per_seed[fam][arm][sd] for sd in seeds])

            # Contrasts vs M3 (paired prompt-level across shared seeds)
            if "m3_rac318" in inf_vecs[fam]:
                inf_contrasts[fam] = {}
                m3_seeds = set(inf_vecs[fam]["m3_rac318"].keys())
                for ref_arm in ("b0_det", "pair_pl15", "tlc10", "egi", "daedal", "m3_uadd"):
                    if ref_arm not in inf_vecs[fam]:
                        continue
                    shared = sorted(m3_seeds & set(inf_vecs[fam][ref_arm].keys()))
                    if not shared:
                        continue
                    inf_contrasts[fam][f"m3_vs_{ref_arm}"] = {
                        "shared_seeds": shared,
                        "svp": _paired_prompt_diff_stats(
                            [inf_vecs[fam]["m3_rac318"][s]["svp"] for s in shared],
                            [inf_vecs[fam][ref_arm][s]["svp"] for s in shared],
                        ),
                        "clean": _paired_prompt_diff_stats(
                            [inf_vecs[fam]["m3_rac318"][s]["clean"] for s in shared],
                            [inf_vecs[fam][ref_arm][s]["clean"] for s in shared],
                            margin=-0.05,
                        ),
                        "p_both": _paired_prompt_diff_stats(
                            [inf_vecs[fam]["m3_rac318"][s]["p_both"] for s in shared],
                            [inf_vecs[fam][ref_arm][s]["p_both"] for s in shared],
                        ),
                    }

            inf_k_scaling[fam] = {
                arm: _nested_k_curves_multi_seed(
                    [found[(fam, "infchat", arm, s)] for s in sorted(inf_per_seed[fam][arm].keys())],
                    "infinity_chat100",
                    inf_qids,
                    {},
                    encode_bge=encode_bge,
                )
                for arm in fam_arms
            }

        # Holm-Bonferroni correction across models for primary InfChat contrasts
        for ref_arm in ("b0_det", "pair_pl15", "tlc10", "egi", "daedal"):
            cname = f"m3_vs_{ref_arm}"
            fams_with = [f for f in MODEL_ORDER if f in inf_contrasts and cname in inf_contrasts[f]]
            if len(fams_with) >= 2:
                p_svp = [inf_contrasts[f][cname]["svp"]["p_value"] for f in fams_with]
                p_cl = [inf_contrasts[f][cname]["clean"]["p_value"] for f in fams_with]
                ph_svp = holm_bonferroni(p_svp)
                ph_cl = holm_bonferroni(p_cl)
                for f, ps, pc in zip(fams_with, ph_svp, ph_cl):
                    inf_contrasts[f][cname]["svp"]["p_holm"] = round(float(ps), 4)
                    inf_contrasts[f][cname]["clean"]["p_holm"] = round(float(pc), 4)

        # 2. CoverageQA Scoring & Contrasts
        cov_per_seed: dict[str, dict[str, dict[int, Any]]] = {}
        cov_scored: dict[str, dict[str, dict[int, Any]]] = {}
        cov_means: dict[str, dict[str, Any]] = {}
        cov_contrasts: dict[str, dict[str, Any]] = {}
        cov_k_scaling: dict[str, dict[str, Any]] = {}

        for fam in MODEL_ORDER:
            fam_arms = sorted({arm for (f, ds, arm, _) in found if f == fam and ds == "covqa"}, key=lambda a: ARM_ORDER.index(a))
            if not fam_arms:
                continue
            cov_per_seed[fam] = {}
            cov_scored[fam] = {}
            cov_means[fam] = {}
            for arm in fam_arms:
                seeds = sorted({sd for (f, ds, a, sd) in found if f == fam and ds == "covqa" and a == arm})
                cov_per_seed[fam][arm] = {}
                cov_scored[fam][arm] = {}
                for sd in seeds:
                    rdir = found[(fam, "covqa", arm, sd)]
                    sc = _score_covqa_simple(rdir, cov_qids, covqa_meta, k=8)
                    cov_scored[fam][arm][sd] = sc
                    rm = sc["run_meta"]
                    ts = rm.get("stage2_telemetry_summary") or {}
                    nfe = (sc.get("nfe_summary") or {}).get("mean_nfe", rm.get("mean_nfe"))
                    cov_per_seed[fam][arm][sd] = {
                        "mean_nfe": nfe,
                        "hits": int(sc["valid_hits"]),
                        "groups": int(sc["distinct_groups"]),
                        "recall": round(float(sc["coverage_recall_ci"]["mean"]), 5),
                        "acc": round(float(sc["per_draw_accuracy_ci"]["mean"]), 4),
                        "kl": ts.get("policy_kl_vs_q0"),
                        "occluded_tok": ts.get("committed_content_occluded_tokens"),
                    }
                cov_means[fam][arm] = _mean_cov_metrics([cov_per_seed[fam][arm][sd] for sd in seeds])

            if "m3_rac318" in cov_scored[fam]:
                cov_contrasts[fam] = {}
                m3_seeds = set(cov_scored[fam]["m3_rac318"].keys())
                for ref_arm in ("b0_det", "pair_pl15", "tlc10", "egi", "daedal"):
                    if ref_arm not in cov_scored[fam]:
                        continue
                    shared = sorted(m3_seeds & set(cov_scored[fam][ref_arm].keys()))
                    if not shared:
                        continue
                    rec_st = _paired_prompt_diff_stats(
                        [cov_scored[fam]["m3_rac318"][s]["per_prompt_recall"] for s in shared],
                        [cov_scored[fam][ref_arm][s]["per_prompt_recall"] for s in shared],
                    )
                    acc_st = _paired_prompt_diff_stats(
                        [cov_scored[fam]["m3_rac318"][s]["per_prompt_acc"] for s in shared],
                        [cov_scored[fam][ref_arm][s]["per_prompt_acc"] for s in shared],
                        margin=-0.03,
                    )
                    rarefs = [
                        compute_prompt_matched_rarefaction_pair(
                            cov_scored[fam]["m3_rac318"][s]["q_data"],
                            cov_scored[fam][ref_arm][s]["q_data"],
                        )
                        for s in shared
                    ]
                    cov_contrasts[fam][f"m3_vs_{ref_arm}"] = {
                        "shared_seeds": shared,
                        "recall": rec_st,
                        "acc": acc_st,
                        "mean_raref_cand": round(float(np.mean([rf["sum_expected_groups_a"] for rf in rarefs])), 2),
                        "mean_raref_ref": round(float(np.mean([rf["sum_expected_groups_b"] for rf in rarefs])), 2),
                    }

            cov_k_scaling[fam] = {
                arm: _nested_k_curves_multi_seed(
                    [found[(fam, "covqa", arm, s)] for s in sorted(cov_per_seed[fam][arm].keys())],
                    "coverageqa",
                    cov_qids,
                    covqa_meta,
                )
                for arm in fam_arms
            }

        # 3. Short32 Compliance Guardrail across all models & arms
        short_per_seed: dict[str, dict[str, dict[int, Any]]] = {}
        short_means: dict[str, dict[str, Any]] = {}
        for fam in MODEL_ORDER:
            fam_arms = sorted({arm for (f, ds, arm, _) in found if f == fam and ds == "short32"}, key=lambda a: ARM_ORDER.index(a))
            if not fam_arms:
                continue
            short_per_seed[fam] = {}
            short_means[fam] = {}
            for arm in fam_arms:
                seeds = sorted({sd for (f, ds, a, sd) in found if f == fam and ds == "short32" and a == arm})
                short_per_seed[fam][arm] = {}
                for sd in seeds:
                    rdir = found[(fam, "short32", arm, sd)]
                    sc = score_short_run(rdir / "predictions.jsonl", short_meta)
                    mw = _short32_words(rdir / "predictions.jsonl", short_qids)
                    comp = round(float(sc["compliance"]["mean"]), 4)
                    short_per_seed[fam][arm][sd] = {
                        "compliance": comp,
                        "overshoot": round(float(sc["overshoot"]["mean"]), 4),
                        "mean_words": mw,
                        "pass_085": comp >= 0.85,
                    }
                comps = [short_per_seed[fam][arm][sd]["compliance"] for sd in seeds]
                short_means[fam][arm] = {
                    "n_seeds": len(seeds),
                    "compliance": round(float(np.mean(comps)), 4),
                    "overshoot": round(float(np.mean([short_per_seed[fam][arm][sd]["overshoot"] for sd in seeds])), 4),
                    "pass_all_085": all(c >= 0.85 for c in comps),
                    "pass_mean_085": float(np.mean(comps)) >= 0.85,
                }

        # 4. 2D Pareto Check per model
        pareto: dict[str, Any] = {}
        for fam in MODEL_ORDER:
            if fam in inf_means and fam in cov_means:
                pareto[fam] = _pareto_check(inf_means[fam], cov_means[fam])

        payload: dict[str, Any] = {
            "split_mode": split_mode,
            "n_runs_discovered": len(found),
            "infchat_per_seed": inf_per_seed,
            "infchat_means": inf_means,
            "infchat_contrasts": inf_contrasts,
            "infchat_k_scaling": inf_k_scaling,
            "covqa_per_seed": cov_per_seed,
            "covqa_means": cov_means,
            "covqa_contrasts": cov_contrasts,
            "covqa_k_scaling": cov_k_scaling,
            "short32_per_seed": short_per_seed,
            "short32_means": short_means,
            "pareto_check": pareto,
        }

        md = _render_markdown_report(payload)
        return payload, md
    finally:
        if own_bge is not None:
            del own_bge
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def _render_markdown_report(payload: dict[str, Any]) -> str:
    inf_means = payload["infchat_means"]
    inf_contrasts = payload["infchat_contrasts"]
    cov_means = payload["covqa_means"]
    cov_contrasts = payload["covqa_contrasts"]
    short_means = payload["short32_means"]
    pareto = payload["pareto_check"]

    md: list[str] = [
        f"# Phase C Confirmatory Report (`split_mode={payload['split_mode']}`, runs={payload['n_runs_discovered']})",
        "",
        "> **Legend:** **Bold** = Best (Rank 1) among fixed-NFE arms; <u>Underline</u> = 2nd Best (Rank 2). `Δ (RAC − Ref)` shown in last column.",
        "",
        "## 1. Infinity-Chat Multi-Seed Summary (All Discovered Models & Baselines)",
        "",
        "| Model | Arm | Seeds | `NFE` | `Clean %` `(↑)` | `P(both) %` `(↑)` | `SVP` `(↑)` | `Pos0 EOS` `(↓)` | `OcclTok` `(↓)` | **`RAC − Ref` (`ΔClean` / `ΔSVP`)** |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for fam in MODEL_ORDER:
        if fam not in inf_means:
            continue
        arms = inf_means[fam]
        rk_cl = _rank_markers({a: arms[a]["clean_rate"] for a in arms}, higher_is_better=True)
        rk_pb = _rank_markers({a: arms[a]["p_both_valid"] for a in arms}, higher_is_better=True)
        rk_sv = _rank_markers({a: arms[a]["svp"] for a in arms}, higher_is_better=True)
        for arm in ARM_ORDER:
            if arm not in arms:
                continue
            r = arms[arm]
            nfe_s = f"{r['mean_nfe']:.1f}" if r["mean_nfe"] is not None else "—"
            oc_s = f"{r['occluded_tok']}" if r["occluded_tok"] is not None else "—"
            cl_s = _fmt_ranked(f"{_r_half_up(r['clean_rate']*100, 1)}%", rk_cl.get(arm))
            pb_s = _fmt_ranked(f"{_r_half_up(r['p_both_valid']*100, 1)}%", rk_pb.get(arm))
            sv_s = _fmt_ranked(f"{r['svp']:.4f}", rk_sv.get(arm))
            if arm == "m3_rac318":
                delta_col = "*(Proposed M3 RAC)*"
            else:
                cv = (inf_contrasts.get(fam) or {}).get(f"m3_vs_{arm}")
                if cv:
                    ph = cv["svp"].get("p_holm", cv["svp"]["p_value"])
                    delta_col = f"`{cv['clean']['diff_mean']*100:+.1f} pp` / `{cv['svp']['diff_mean']:+.4f}` (`p_holm={ph:.4f}`)"
                else:
                    delta_col = "—"
            md.append(
                f"| `{MODEL_LABELS[fam]}` | `{arm}` | {r['n_seeds']} | {nfe_s} | {cl_s} | {pb_s} | {sv_s} | {r['pos0_eos']} | {oc_s} | {delta_col} |"
            )

    md.extend([
        "",
        "## 2. CoverageQA Multi-Seed Summary (All Discovered Models & Baselines)",
        "",
        "| Model | Arm | Seeds | `NFE` | `Hits` `(↑)` | `Groups` `(↑)` | `Recall@8` `(↑)` | `Accuracy %` `(↑)` | **`RAC − Ref` (`ΔAcc` / `ΔGroups`)** |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for fam in MODEL_ORDER:
        if fam not in cov_means:
            continue
        arms = cov_means[fam]
        rk_gr = _rank_markers({a: arms[a]["groups"] for a in arms}, higher_is_better=True)
        rk_rc = _rank_markers({a: arms[a]["recall"] for a in arms}, higher_is_better=True)
        rk_ac = _rank_markers({a: arms[a]["acc"] for a in arms}, higher_is_better=True)
        m3_groups = arms.get("m3_rac318", {}).get("groups")
        for arm in ARM_ORDER:
            if arm not in arms:
                continue
            r = arms[arm]
            nfe_s = f"{r['mean_nfe']:.1f}" if r["mean_nfe"] is not None else "—"
            gr_s = _fmt_ranked(f"{r['groups']:.1f}", rk_gr.get(arm))
            rc_s = _fmt_ranked(f"{r['recall']:.4f}", rk_rc.get(arm))
            ac_s = _fmt_ranked(f"{_r_half_up(r['acc']*100, 1)}%", rk_ac.get(arm))
            if arm == "m3_rac318":
                delta_col = "*(Proposed M3 RAC)*"
            else:
                cv = (cov_contrasts.get(fam) or {}).get(f"m3_vs_{arm}")
                dg = (m3_groups - r["groups"]) if m3_groups is not None else None
                if cv and dg is not None:
                    delta_col = f"`{cv['acc']['diff_mean']*100:+.1f} pp` (`p={cv['acc']['p_value']:.4f}`) / `{dg:+.1f}g`"
                else:
                    delta_col = "—"
            md.append(
                f"| `{MODEL_LABELS[fam]}` | `{arm}` | {r['n_seeds']} | {nfe_s} | {r['hits']:.1f} | {gr_s} | {rc_s} | {ac_s} | {delta_col} |"
            )

    md.extend([
        "",
        "## 3. Short32 Conciseness Guardrail (`>= 85.0%` Gate)",
        "",
        "| Model | Arm | Seeds | `Mean Compliance %` `(↑)` | `Mean Overshoot %` `(↓)` | `Pass All Seeds` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ])
    for fam in MODEL_ORDER:
        if fam not in short_means:
            continue
        arms = short_means[fam]
        rk_sc = _rank_markers({a: arms[a]["compliance"] for a in arms}, higher_is_better=True)
        for arm in ARM_ORDER:
            if arm not in arms:
                continue
            r = arms[arm]
            sc_s = _fmt_ranked(f"{_r_half_up(r['compliance']*100, 1)}%", rk_sc.get(arm))
            md.append(
                f"| `{MODEL_LABELS[fam]}` | `{arm}` | {r['n_seeds']} | {sc_s} | {_r_half_up(r['overshoot']*100, 1)}% | {r['pass_all_085']} |"
            )

    md.extend(["", "## 4. 2D Pareto Frontier Audit (`InfChat SVP` vs `CoverageQA Accuracy`, Fixed-NFE)", ""])
    for fam, pinfo in pareto.items():
        md.append(
            f"- **`{MODEL_LABELS[fam]}`:** frontier=`{pinfo['pareto_frontier']}`, "
            f"`m3_on_frontier={pinfo['m3_on_frontier']}`, `m3_dominated_by={pinfo['m3_dominated_by']}`"
        )

    return "\n".join(md) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "phase_c_test")
    parser.add_argument("--split-mode", choices=("test", "val_gaps"), default="test")
    args = parser.parse_args()

    payload, md = run_analysis(results_dir=args.results_dir, split_mode=args.split_mode)
    out_json = args.results_dir / "phase_c_summary.json"
    out_md = args.results_dir / "PHASE_C_CONFIRMATORY_REPORT.md"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(md, encoding="utf-8")
    print(f"[DONE] Saved Phase C summary to {out_json} and report to {out_md}")


if __name__ == "__main__":
    main()
