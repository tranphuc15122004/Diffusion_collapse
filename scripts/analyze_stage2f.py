#!/usr/bin/env python3
"""Analyzer for Stage II-F (F0 Replay, F1 Screening + Q_ctrl, F2 Forks, F3 Replication/Low-NFE/Block Transfer).

Strictly checks zero test_unseen / short_test leakage and evaluates prospective Stage II-E amendment criteria.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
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
from scripts.analyze_phase2b2 import _inf_contrast
from scripts.analyze_stage1_premethod import (
    _audit_zero_test_leakage,
    _count_pos0_stop,
    _score_covqa_simple,
    _score_infchat_with_decomp,
)
from src.data_utils import load_frozen_dataset
from src.metrics.h1_h2 import per_sample_fourgram_repeat
from src.metrics.knowledge import classify_open_outcome_symmetric
from src.metrics.stats import bootstrap_ci, holm_bonferroni, paired_non_inferiority_ci, paired_permutation_test


def _load_split_qids(root: Path, split_name: str) -> tuple[list[str], list[str]]:
    if split_name == "val_unseen":
        manifest = json.loads((root / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
        return list(manifest["splits"]["coverageqa"]["val_unseen"]), list(manifest["splits"]["infinity_chat100"]["val_unseen"])
    if split_name == "pilot":
        cov = [r["id"] for r in load_frozen_dataset("coverageqa", pilot_only=True, allow_test_unseen=False)]
        inf = [r["id"] for r in load_frozen_dataset("infinity_chat100", pilot_only=True, allow_test_unseen=False)]
        return cov, inf
    raise ValueError(f"Unsupported Stage II-F eval split '{split_name}' (sealed test_unseen blocked)")


def _compute_distinct_valid_clusters(
    run_dir: Path,
    inf_qids: list[str],
    encode_bge: Any,
    k: int = 8,
    sim_threshold: float = 0.85,
) -> dict[str, Any]:
    pred_p = run_dir / "predictions.jsonl"
    if not pred_p.exists():
        return {"mean": float("nan"), "per_prompt": []}
    recs = {
        r["id"]: r
        for r in (json.loads(line) for line in pred_p.read_text(encoding="utf-8").splitlines() if line.strip())
        if r.get("dataset") == "infinity_chat100"
    }
    vals: list[float] = []
    for qid in inf_qids:
        preds = list(recs[qid]["predictions"])[:k]
        valid = [
            (p or "").strip()
            for p in preds
            if classify_open_outcome_symmetric((p or "").strip()) == "substantive"
            and per_sample_fourgram_repeat((p or "").strip(), n=4) < 0.05
        ]
        if len(valid) <= 1:
            vals.append(float(len(valid)))
            continue
        vecs = encode_bge(valid)
        sim = vecs @ vecs.T
        # Connected components under cosine similarity >= sim_threshold
        n = len(valid)
        visited = [False] * n
        clusters = 0
        for i in range(n):
            if visited[i]:
                continue
            clusters += 1
            stack = [i]
            visited[i] = True
            while stack:
                cur = stack.pop()
                for j in range(n):
                    if not visited[j] and float(sim[cur, j]) >= sim_threshold:
                        visited[j] = True
                        stack.append(j)
        vals.append(float(clusters))
    ci = bootstrap_ci(vals, n_boot=2000, seed=42)
    return {"mean": round(float(ci["mean"]), 4), "ci_low": round(float(ci["ci_low"]), 4), "ci_high": round(float(ci["ci_high"]), 4), "per_prompt": vals}


def _format_inf_row(
    sc: dict[str, Any],
    rdir: Path,
    inf_qids: list[str],
    dist_info: dict[str, Any],
) -> dict[str, Any]:
    rm = sc["run_meta"]
    ts = rm.get("stage2_telemetry_summary") or {}
    sids = tuple(int(x) for x in (rm.get("stop_token_ids") or ()))
    p0 = _count_pos0_stop(rdir, sids, "infinity_chat100", set(inf_qids)) if sids else {"pos0_eos_draws": 0, "n_draws": 0}
    nfe = (sc.get("nfe_summary") or {}).get("mean_nfe", rm.get("mean_nfe"))
    row: dict[str, Any] = {
        "clean_rate": round(float(sc["clean_rate"]["mean"]), 4),
        "p_both_valid": round(float(sc["p_both_valid"]["mean"]), 4),
        "cond_dissim": round(float(sc["cond_dissim_given_valid"]["mean"]), 4),
        "svp": round(float(sc["sym_valid_pair"]["mean"]), 4),
        "svp_ci_low": round(float(sc["sym_valid_pair"]["ci_low"]), 4),
        "svp_ci_high": round(float(sc["sym_valid_pair"]["ci_high"]), 4),
        "distinct_valid": dist_info.get("mean"),
        "short_lt12w": round(float(sc["short_lt12w"]["mean"]), 4),
        "empty_rate": round(float(sc["empty_rate"]["mean"]), 4),
        "rep4": round(float(sc["mean_rep4"]["mean"]), 4),
        "pos0_eos": f"{p0['pos0_eos_draws']}/{p0['n_draws']}",
        "mean_nfe": nfe,
        "wall_sec": round(float((sc.get("nfe_summary") or {}).get("wall_sec") or rm.get("run_sec") or 0.0), 2),
    }
    if ts:
        row["telemetry_type"] = ts.get("telemetry_type", "rac")
        if ts.get("telemetry_type") == "rcd":
            row["telemetry"] = {
                "binding_rate": ts.get("rcd_binding_rate"),
                "base_opp": ts.get("rcd_mean_base_opp"),
                "achieved_opp": ts.get("rcd_mean_achieved_opp"),
                "opp_deficit": ts.get("rcd_mean_opp_deficit"),
                "kl_vs_cp": ts.get("rcd_mean_kl_vs_cp"),
                "kl_vs_plam": ts.get("rcd_mean_kl_vs_plam"),
                "exp_rbar": ts.get("rcd_mean_exp_rbar"),
                "r_change": ts.get("rcd_mean_r_change"),
                "wall_ms": ts.get("rcd_mean_wall_ms", ts.get("wall_ms")),
                "by_block": ts.get("by_block"),
            }
        else:
            row["telemetry"] = {
                "expected_u": ts.get("expected_u"),
                "expected_r": ts.get("expected_r"),
                "policy_kl_vs_q0": ts.get("policy_kl_vs_q0"),
                "occluded_tok": ts.get("committed_content_occluded_tokens"),
            }
    return row


def _format_cov_row(sc: dict[str, Any]) -> dict[str, Any]:
    rm = sc["run_meta"]
    ts = rm.get("stage2_telemetry_summary") or {}
    return {
        "valid_hits": int(sc["valid_hits"]),
        "distinct_groups": int(sc["distinct_groups"]),
        "recall": round(float(sc["coverage_recall_ci"]["mean"]), 5),
        "acc": round(float(sc["per_draw_accuracy_ci"]["mean"]), 4),
        "mean_nfe": (sc.get("nfe_summary") or {}).get("mean_nfe", rm.get("mean_nfe")),
        "wall_sec": round(float((sc.get("nfe_summary") or {}).get("wall_sec") or rm.get("run_sec") or 0.0), 2),
        "telemetry": ts or None,
    }


def _analyze_f0_f2(stage_root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"f0_replay": {}, "q_ctrl_calibration": None, "wallclock_benchmark": None, "f2_forks": {}}
    f0_dir = stage_root / "f0_replay"
    if f0_dir.exists():
        for p in sorted(f0_dir.glob("*_replay.json")):
            obj = json.loads(p.read_text(encoding="utf-8"))
            out["f0_replay"][p.stem] = {
                "n_row_steps": obj.get("n_row_steps"),
                "n_calib_states": obj.get("n_calib_states"),
                "policies": obj.get("policies"),
                "k2_pair_diagnostics": obj.get("k2_pair_diagnostics"),
                "deficit_joint_distribution": obj.get("deficit_joint_distribution"),
            }
        qc = f0_dir / "q_ctrl_calibration.json"
        if qc.exists():
            out["q_ctrl_calibration"] = json.loads(qc.read_text(encoding="utf-8"))
        wb = f0_dir / "wallclock_benchmark.json"
        if wb.exists():
            out["wallclock_benchmark"] = json.loads(wb.read_text(encoding="utf-8"))

    f2_dir = stage_root / "f2_forks"
    if f2_dir.exists():
        for p in sorted(f2_dir.glob("*_forks.json")):
            obj = json.loads(p.read_text(encoding="utf-8"))
            out["f2_forks"][p.stem] = {
                "arch": obj.get("arch"),
                "seed": obj.get("seed"),
                "n_forks": obj.get("n_forks"),
                "summary_by_fork_type": obj.get("summary_by_fork_type"),
            }
    return out


def _score_rollout_stage(
    *,
    root: Path,
    stage_dir: Path,
    split_name: str,
    models: tuple[str, ...],
    arms: tuple[str, ...],
    seeds: tuple[int, ...],
    encode_bge: Any,
    step_tags: tuple[str, ...] = ("std",),
) -> dict[str, Any]:
    if not stage_dir.exists():
        return {"present": False}
    cov_qids, inf_qids = _load_split_qids(root, split_name)
    covqa_meta = {r["id"]: r for r in load_frozen_dataset("coverageqa", allowed_ids=set(cov_qids), allow_test_unseen=False)}
    short_p = root / "data" / "short_answer_suite.jsonl"
    short_meta = [json.loads(l) for l in short_p.read_text(encoding="utf-8").splitlines() if l.strip()] if short_p.exists() else []
    short_qids = [str(r["id"]) for r in short_meta]

    by_run: dict[str, Any] = {}
    cov_raw: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    inf_raw: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    dist_raw: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    short_raw: dict[tuple[str, int, str, str], dict[str, Any]] = {}

    for fam in models:
        for seed in seeds:
            for stag in step_tags:
                for arm in arms:
                    cov_name = f"{fam}_covqa_{arm}_{stag}_s{seed}" if stag != "std" else f"{fam}_covqa_{arm}_s{seed}"
                    inf_name = f"{fam}_infchat_{arm}_{stag}_s{seed}" if stag != "std" else f"{fam}_infchat_{arm}_s{seed}"
                    sh_name = f"{fam}_short24_{arm}_s{seed}"

                    d_cov = stage_dir / cov_name
                    if (d_cov / "predictions.jsonl").exists():
                        sc_c = _score_covqa_simple(d_cov, cov_qids, covqa_meta, k=8)
                        cov_raw[(fam, seed, stag, arm)] = sc_c
                        by_run[cov_name] = _format_cov_row(sc_c)

                    d_inf = stage_dir / inf_name
                    if (d_inf / "predictions.jsonl").exists():
                        sc_i = _score_infchat_with_decomp(d_inf, inf_qids, encode_bge, k=8)
                        di = _compute_distinct_valid_clusters(d_inf, inf_qids, encode_bge, k=8)
                        inf_raw[(fam, seed, stag, arm)] = sc_i
                        dist_raw[(fam, seed, stag, arm)] = di
                        by_run[inf_name] = _format_inf_row(sc_i, d_inf, inf_qids, di)

                    d_sh = stage_dir / sh_name
                    if (d_sh / "predictions.jsonl").exists() and short_meta:
                        sc_s = score_short_run(d_sh / "predictions.jsonl", short_meta)
                        mw = _short32_words(d_sh / "predictions.jsonl", short_qids)
                        short_raw[(fam, seed, stag, arm)] = {"compliance": round(float(sc_s["compliance"]["mean"]), 4), "mean_words": mw}
                        by_run[sh_name] = short_raw[(fam, seed, stag, arm)]

    # Paired contrasts inside each (fam, seed, stag)
    contrasts: dict[str, Any] = {}
    for (fam, seed, stag, arm), sc_i in inf_raw.items():
        if arm in ("b0_det", "b2_m3_rac318"):
            continue
        for ref_arm in ("b0_det", "b1_pl15", "b2_m3_rac318", "q_ctrl"):
            if arm == ref_arm:
                continue
            if (fam, seed, stag, ref_arm) in inf_raw:
                key = f"{fam}/{stag}/s{seed}/{arm}_vs_{ref_arm}/infchat"
                contrasts[key] = _inf_contrast(sc_i, inf_raw[(fam, seed, stag, ref_arm)], inf_qids)
                if (fam, seed, stag, arm) in dist_raw and (fam, seed, stag, ref_arm) in dist_raw:
                    d_c = dist_raw[(fam, seed, stag, arm)]["per_prompt"]
                    d_r = dist_raw[(fam, seed, stag, ref_arm)]["per_prompt"]
                    if len(d_c) == len(d_r) and d_c:
                        contrasts[key]["delta_distinct_valid"] = round(float(np.mean([a - b for a, b in zip(d_c, d_r)])), 4)

    for (fam, seed, stag, arm), sc_c in cov_raw.items():
        if arm in ("b0_det", "b2_m3_rac318"):
            continue
        for ref_arm in ("b0_det", "b1_pl15", "b2_m3_rac318", "q_ctrl"):
            if arm == ref_arm:
                continue
            if (fam, seed, stag, ref_arm) in cov_raw:
                key = f"{fam}/{stag}/s{seed}/{arm}_vs_{ref_arm}/covqa"
                contrasts[key] = _compare_pair(sc_c, cov_raw[(fam, seed, stag, ref_arm)], cov_qids)

    # Multi-seed prompt-level paired scorecard (for Amendment criteria when >= 1 seed has rcd_win / rcd02 / rcd05)
    scorecard: dict[str, Any] = {}
    cand_arms = [a for a in ("rcd_win", "rcd02", "rcd05") if any((f, s, "std", a) in inf_raw for f in models for s in seeds)]
    for cand in cand_arms:
        sc_fam: dict[str, Any] = {}
        p_svp_m3_raw: list[float] = []
        p_svp_m3_fams: list[str] = []
        all_checks: list[bool] = []
        for fam in models:
            av_seeds = [s for s in seeds if (fam, s, "std", cand) in inf_raw and (fam, s, "std", "b0_det") in inf_raw]
            if not av_seeds:
                continue
            svp_cand = np.mean([[inf_raw[(fam, s, "std", cand)]["per_prompt"][q]["sym_valid_pair"] for q in inf_qids] for s in av_seeds], axis=0).tolist()
            svp_det = np.mean([[inf_raw[(fam, s, "std", "b0_det")]["per_prompt"][q]["sym_valid_pair"] for q in inf_qids] for s in av_seeds], axis=0).tolist()
            dv_cand = np.mean([dist_raw[(fam, s, "std", cand)]["per_prompt"] for s in av_seeds], axis=0).tolist()
            dv_det = np.mean([dist_raw[(fam, s, "std", "b0_det")]["per_prompt"] for s in av_seeds], axis=0).tolist()
            rep4_mean = float(np.mean([inf_raw[(fam, s, "std", cand)]["mean_rep4"]["mean"] for s in av_seeds]))

            fam_entry: dict[str, Any] = {
                "seeds": av_seeds,
                "inf_delta_svp_vs_det": round(float(np.mean(svp_cand) - np.mean(svp_det)), 4),
                "inf_delta_distinct_valid_vs_det": round(float(np.mean(dv_cand) - np.mean(dv_det)), 4),
                "inf_rep4": round(rep4_mean, 5),
            }
            all_checks.append(fam_entry["inf_delta_svp_vs_det"] > 0.0)
            all_checks.append(fam_entry["inf_delta_distinct_valid_vs_det"] > 0.0)
            all_checks.append(rep4_mean < 0.02)

            if all((fam, s, "std", "b2_m3_rac318") in inf_raw for s in av_seeds):
                svp_m3 = np.mean([[inf_raw[(fam, s, "std", "b2_m3_rac318")]["per_prompt"][q]["sym_valid_pair"] for q in inf_qids] for s in av_seeds], axis=0).tolist()
                p_m3 = float(paired_permutation_test(svp_m3, svp_cand, n_perm=10000, seed=42)["p_value"])
                fam_entry["inf_delta_svp_vs_m3"] = round(float(np.mean(svp_cand) - np.mean(svp_m3)), 4)
                fam_entry["inf_p_svp_vs_m3_raw"] = round(p_m3, 4)
                p_svp_m3_raw.append(p_m3)
                p_svp_m3_fams.append(fam)
                all_checks.append(fam_entry["inf_delta_svp_vs_m3"] > 0.0)

            cov_seeds = [s for s in seeds if (fam, s, "std", cand) in cov_raw and (fam, s, "std", "b0_det") in cov_raw]
            if cov_seeds:
                rec_c = np.mean([cov_raw[(fam, s, "std", cand)]["per_prompt_recall"] for s in cov_seeds], axis=0).tolist()
                rec_d = np.mean([cov_raw[(fam, s, "std", "b0_det")]["per_prompt_recall"] for s in cov_seeds], axis=0).tolist()
                acc_c = np.mean([cov_raw[(fam, s, "std", cand)]["per_prompt_acc"] for s in cov_seeds], axis=0).tolist()
                acc_d = np.mean([cov_raw[(fam, s, "std", "b0_det")]["per_prompt_acc"] for s in cov_seeds], axis=0).tolist()
                ni = paired_non_inferiority_ci(acc_d, acc_c, margin=-0.03, n_boot=5000, seed=42)
                fam_entry["cov_delta_recall_vs_det"] = round(float(np.mean(rec_c) - np.mean(rec_d)), 5)
                fam_entry["cov_delta_acc_vs_det"] = round(float(ni["diff_mean"]), 4)
                fam_entry["cov_acc_ci_low_vs_det"] = round(float(ni["ci_low"]), 4)
                fam_entry["cov_ni_pass_ci"] = bool(ni["non_inferior_ci"])
                all_checks.append(fam_entry["cov_delta_recall_vs_det"] > 0.0)
                all_checks.append(bool(ni["non_inferior_ci"]))

            sh_seeds = [s for s in seeds if (fam, s, "std", cand) in short_raw]
            if sh_seeds:
                sh_comp = float(np.mean([short_raw[(fam, s, "std", cand)]["compliance"] for s in sh_seeds]))
                fam_entry["short24_compliance"] = round(sh_comp, 4)
                all_checks.append(sh_comp >= 0.85)

            sc_fam[fam] = fam_entry

        if p_svp_m3_raw:
            ph = holm_bonferroni(p_svp_m3_raw)
            for fam, pv in zip(p_svp_m3_fams, ph):
                sc_fam[fam]["inf_p_svp_vs_m3_holm"] = round(float(pv), 4)
        scorecard[cand] = {
            "by_family": sc_fam,
            "all_guardrails_pass": bool(all_checks) and all(all_checks),
        }

    return {
        "present": True,
        "split": split_name,
        "n_runs_scored": len(by_run),
        "runs": by_run,
        "contrasts": contrasts,
        "scorecard": scorecard,
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    leak = payload["zero_test_leakage"]
    lines = [
        "# Stage II-F Evaluation & Amendment Scorecard (`RCD`)",
        "",
        f"- **Zero Test Leakage Audit:** `clean_zero_leakage={leak['clean_zero_leakage']}` "
        f"(`test_unseen_touched={leak['test_unseen_touched']}/{leak['sealed_test_unseen_total']}`, "
        f"`short_test_touched={leak['short_test_touched']}/{leak['sealed_short_test_total']}`)",
        "",
    ]

    f0 = payload.get("f0_and_f2", {}).get("f0_replay") or {}
    if f0:
        lines.extend(["## 1. Stage II-F0 Matched-State Replay", ""])
        for name, obj in f0.items():
            lines.append(f"- `{name}`: `n_row_steps={obj.get('n_row_steps')}`, `n_calib_states={obj.get('n_calib_states')}`")
        lines.append("")

    for st_name, title in (
        ("f1", "## 2. Stage II-F1 Dev-Touched Screening & Q_ctrl"),
        ("f3_primary", "## 4. Stage II-F3 Fresh-Seed Confirmation (`val_unseen`)"),
        ("f3_low_nfe", "## 5. Stage II-F3 Low-NFE Scalability (`k=4, 8`)"),
        ("f3_block", "## 6. Stage II-F3 Zero-Tuning Block Transfer (`LLaDA2.0-mini`, `SDAR-8B-Chat-b32`)"),
    ):
        st = payload.get(st_name) or {}
        if not st.get("present"):
            continue
        lines.extend([title, "", f"- Runs scored: `{st['n_runs_scored']}` (`split={st['split']}`)", ""])
        sc = st.get("scorecard") or {}
        if sc:
            lines.append("| Candidate | Family | InfChat `dSVP` vs Det | `dSVP` vs M3 (`p_holm`) | `dDistinctValid` | CovQA `dRec` vs Det | CovQA `acc_ci_low` | Short24 | Rep4 | Pass |")
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
            for cand, cobj in sc.items():
                for fam, fe in cobj.get("by_family", {}).items():
                    lines.append(
                        f"| `{cand}` | `{fam}` | {fe.get('inf_delta_svp_vs_det')} | "
                        f"{fe.get('inf_delta_svp_vs_m3', '-')} ({fe.get('inf_p_svp_vs_m3_holm', '-')}) | "
                        f"{fe.get('inf_delta_distinct_valid_vs_det')} | {fe.get('cov_delta_recall_vs_det', '-')} | "
                        f"{fe.get('cov_acc_ci_low_vs_det', '-')} | {fe.get('short24_compliance', '-')} | "
                        f"{fe.get('inf_rep4')} | {cobj.get('all_guardrails_pass')} |"
                    )
            lines.append("")

    f2 = payload.get("f0_and_f2", {}).get("f2_forks") or {}
    if f2:
        lines.extend(["## 3. Stage II-F2 Coupled Continuation Forks", ""])
        for name, obj in f2.items():
            lines.append(f"- `{name}` (`n_forks={obj.get('n_forks')}`): `{json.dumps(obj.get('summary_by_fork_type'))}`")
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results" / "stage2_phase2f")
    parser.add_argument("--f1-seeds", type=str, default="101")
    parser.add_argument("--f3-seeds", type=str, default="202,303")
    parser.add_argument("--no-bge", action="store_true", help="Skip loading BGE embedder (only audits F0/F2 + leakage)")
    args = parser.parse_args()

    stage_root = args.results_root
    leakage = _audit_zero_test_leakage()
    if not leakage["clean_zero_leakage"]:
        raise RuntimeError(f"Zero-test-leakage check FAILED: {leakage}")

    f0_f2 = _analyze_f0_f2(stage_root)
    payload: dict[str, Any] = {
        "zero_test_leakage": leakage,
        "f0_and_f2": f0_f2,
        "f1": {"present": False},
        "f3_primary": {"present": False},
        "f3_low_nfe": {"present": False},
        "f3_block": {"present": False},
    }

    if not args.no_bge and any((stage_root / s).exists() for s in ("f1", "f3_primary", "f3_low_nfe", "f3_block")):
        encode_bge, bge_mdl = load_bge_embedder("cuda" if torch.cuda.is_available() else "cpu")
        f1_seeds = tuple(int(x.strip()) for x in args.f1_seeds.split(",") if x.strip())
        f3_seeds = tuple(int(x.strip()) for x in args.f3_seeds.split(",") if x.strip())
        payload["f1"] = _score_rollout_stage(
            root=ROOT,
            stage_dir=stage_root / "f1",
            split_name="pilot",
            models=("dream", "llada"),
            arms=("b0_det", "b1_pl15", "b2_m3_rac318", "a0_pl15_risk18", "a1_cp15", "a2_cp15_risk18", "rcd02", "rcd05", "q_ctrl", "a3_nbr02"),
            seeds=f1_seeds,
            encode_bge=encode_bge,
        )
        payload["f3_primary"] = _score_rollout_stage(
            root=ROOT,
            stage_dir=stage_root / "f3_primary",
            split_name="val_unseen",
            models=("dream", "llada"),
            arms=("b0_det", "b1_pl15", "b2_m3_rac318", "tlc10", "egi", "rcd_win"),
            seeds=f3_seeds,
            encode_bge=encode_bge,
        )
        payload["f3_low_nfe"] = _score_rollout_stage(
            root=ROOT,
            stage_dir=stage_root / "f3_low_nfe",
            split_name="val_unseen",
            models=("dream", "llada"),
            arms=("b0_det", "b1_pl15", "b2_m3_rac318", "rcd_win"),
            seeds=(101,),
            encode_bge=encode_bge,
            step_tags=("k4", "k8"),
        )
        payload["f3_block"] = _score_rollout_stage(
            root=ROOT,
            stage_dir=stage_root / "f3_block",
            split_name="val_unseen",
            models=("llada2", "sdar"),
            arms=("b1_pl15", "b2_m3_rac318", "rcd_win"),
            seeds=(101,),
            encode_bge=encode_bge,
        )
        del bge_mdl
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    stage_root.mkdir(parents=True, exist_ok=True)
    out_json = stage_root / "stage2f_summary.json"
    out_md = stage_root / "STAGE2F_REPORT.md"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(_render_markdown(payload), encoding="utf-8")
    print(f"[ANALYZE STAGE II-F DONE] wrote {out_json} and {out_md} (clean_zero_leakage={leakage['clean_zero_leakage']})")


if __name__ == "__main__":
    main()
