#!/usr/bin/env python3
"""Local CPU Analysis for Stage II Phase II-A (A1 Kernel Replay, A2 Proxy Correlations, A3 Causal Forks)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_stage1_premethod import _audit_zero_test_leakage, _score_covqa_simple
from src.data_utils import load_frozen_dataset
from src.metrics.stats import paired_permutation_test


OUT_DIR = ROOT / "results" / "stage2_phase2a"


def _spearman_pair(x: list[float], y: list[float]) -> dict[str, float]:
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(ax) & np.isfinite(ay)
    if int(mask.sum()) < 3 or np.std(ax[mask]) <= 1e-12 or np.std(ay[mask]) <= 1e-12:
        return {"rho": float("nan"), "p_value": float("nan"), "n": int(mask.sum())}
    res = spearmanr(ax[mask], ay[mask])
    return {"rho": round(float(res.statistic), 4), "p_value": round(float(res.pvalue), 4), "n": int(mask.sum())}


def analyze_a1() -> dict[str, Any]:
    panels: dict[str, Any] = {}
    for model in ("dream", "llada"):
        for ref in ("strict_det", "strict_pl20"):
            fp = OUT_DIR / f"replay_{model}_{ref}.json"
            if not fp.exists():
                continue
            data = json.loads(fp.read_text(encoding="utf-8"))
            for ds_name, ds_blk in data["datasets"].items():
                key = f"{model}__{ref}__{ds_name}"
                agg = ds_blk["aggregate"]
                pl20 = agg["strict_tpp_pl20"]
                tlc = agg["tlc_tpos20"]
                rac15 = agg["rac_full_pl15"]
                rac_mr = agg["rac_full_midrank"]
                panels[key] = {
                    "model": model,
                    "ref": ref,
                    "dataset": ds_name,
                    "peak_vram_gb": ds_blk.get("peak_vram_gb"),
                    "elapsed_sec": data.get("elapsed_sec"),
                    "policies": agg,
                    "comparisons": {
                        "rac15_vs_pl20_vis_tail_ratio": round(rac15["visible_tail_acceptance"] / max(1e-12, pl20["visible_tail_acceptance"]), 3),
                        "rac15_vs_pl20_exp_R_ratio": round(rac15["expected_boundary_risk"] / max(1e-12, pl20["expected_boundary_risk"]), 3),
                        "rac15_vs_pl20_exp_visC_ratio": round(rac15["expected_visible_content_commits"] / max(1e-12, pl20["expected_visible_content_commits"]), 3),
                        "rac_mr_vs_pl20_vis_tail_ratio": round(rac_mr["visible_tail_acceptance"] / max(1e-12, pl20["visible_tail_acceptance"]), 3),
                        "rac_mr_vs_pl20_exp_R_ratio": round(rac_mr["expected_boundary_risk"] / max(1e-12, pl20["expected_boundary_risk"]), 3),
                        "rac15_beats_tlc_vis_tail": bool(rac15["visible_tail_acceptance"] > tlc["visible_tail_acceptance"]),
                        "rac15_beats_pl20_lower_R": bool(rac15["expected_boundary_risk"] <= pl20["expected_boundary_risk"]),
                    },
                    "first_boundary_step_mean": round(
                        float(np.mean([v["first_boundary_step_mean"] for v in ds_blk["a2_proxy_traces"].values()])),
                        3,
                    ),
                }
    return panels


def analyze_a2() -> dict[str, Any]:
    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    cov_qids = list(manifest["splits"]["coverageqa"]["val_unseen"])
    covqa_meta = {
        r["id"]: r
        for r in load_frozen_dataset("coverageqa", allowed_ids=set(cov_qids), allow_test_unseen=False)
    }

    run_paths = {
        "dream_pl05": ROOT / "results/phase_b2/val_unseen/b2_dream_base_pl05_cov",
        "dream_pl20": ROOT / "results/phase_b_gate_b1/val_unseen/panel_b1_a/b1a_dream_strict_tpp_at20",
        "dream_det_pre": ROOT / "results/stage1_premethod/clean_temp_factorial/s1_dream_stpp_tr06_ts06_at00_k8",
        "dream_pl20_pre": ROOT / "results/stage1_premethod/clean_temp_factorial/s1_dream_stpp_tr06_ts06_at20_k8",
        "llada_pl05": ROOT / "results/phase_b2/val_unseen/b2_llada_base_pl05_cov",
        "llada_pl20": ROOT / "results/phase_b_gate_b1/val_unseen/panel_b1_a/b1a_llada_strict_tpp_at20",
        "llada_det_pre": ROOT / "results/stage1_premethod/clean_temp_factorial/s1_llada_stpp_tr06_ts06_at00_k8",
        "llada_pl20_pre": ROOT / "results/stage1_premethod/clean_temp_factorial/s1_llada_stpp_tr06_ts06_at20_k8",
    }
    scored = {k: _score_covqa_simple(v, cov_qids, covqa_meta, k=8) for k, v in run_paths.items()}

    proxies = ("content_entropy_bits", "top2_margin", "mean_w", "max_w", "mean_b_stab", "mean_eos_mass", "mean_stab")
    qd_ref = scored["dream_pl20"]["q_data"]
    out: dict[str, Any] = {"g_q": {q: int(qd_ref[q]["n_groups_gt"]) for q in cov_qids}, "models": {}}

    idx_no112 = [i for i, q in enumerate(cov_qids) if q != "covqa_112"]
    g_q_list = [float(out["g_q"][q]) for q in cov_qids]

    for model in ("dream", "llada"):
        rep = json.loads((OUT_DIR / f"replay_{model}_strict_det.json").read_text(encoding="utf-8"))
        traces = rep["datasets"]["coverageqa"]["a2_proxy_traces"]

        drec_pl20_05 = [b - a for a, b in zip(scored[f"{model}_pl05"]["per_prompt_recall"], scored[f"{model}_pl20"]["per_prompt_recall"])]
        dacc_pl20_05 = [b - a for a, b in zip(scored[f"{model}_pl05"]["per_prompt_acc"], scored[f"{model}_pl20"]["per_prompt_acc"])]
        drec_pl20_det = [b - a for a, b in zip(scored[f"{model}_det_pre"]["per_prompt_recall"], scored[f"{model}_pl20_pre"]["per_prompt_recall"])]
        dacc_pl20_det = [b - a for a, b in zip(scored[f"{model}_det_pre"]["per_prompt_acc"], scored[f"{model}_pl20_pre"]["per_prompt_acc"])]

        targets = {
            "G_q": g_q_list,
            "dRecall_PL20_PL05": drec_pl20_05,
            "dAcc_PL20_PL05": dacc_pl20_05,
            "dRecall_PL20_Det": drec_pl20_det,
            "dAcc_PL20_Det": dacc_pl20_det,
        }

        corr_rows: dict[str, Any] = {}
        for phase in ("early", "mid"):
            for px in proxies:
                vals = [float(traces[q][phase][px]) for q in cov_qids]
                k_px = f"{phase}.{px}"
                corr_rows[k_px] = {}
                for tname, tvals in targets.items():
                    corr_rows[k_px][f"{tname}__all20"] = _spearman_pair(vals, tvals)
                    corr_rows[k_px][f"{tname}__no112"] = _spearman_pair(
                        [vals[i] for i in idx_no112],
                        [tvals[i] for i in idx_no112],
                    )

        # Notable outlier check: covqa_112 + bin means (G_q<=5 vs G_q>15)
        bin_means: dict[str, dict[str, float]] = {}
        for bname, pred_fn in (("narrow_le5", lambda g: g <= 5), ("wide_gt15", lambda g: g > 15)):
            q_sub = [q for q in cov_qids if pred_fn(out["g_q"][q])]
            bin_means[bname] = {
                "n": len(q_sub),
                "early_H_C": round(float(np.mean([traces[q]["early"]["content_entropy_bits"] for q in q_sub])), 4),
                "early_w": round(float(np.mean([traces[q]["early"]["mean_w"] for q in q_sub])), 4),
                "early_eos": round(float(np.mean([traces[q]["early"]["mean_eos_mass"] for q in q_sub])), 4),
                "mid_stab": round(float(np.mean([traces[q]["mid"]["mean_stab"] for q in q_sub])), 4),
            }

        c112_idx = cov_qids.index("covqa_112")
        out["models"][model] = {
            "correlations": corr_rows,
            "bin_means": bin_means,
            "covqa_112": {
                "G_q": out["g_q"]["covqa_112"],
                "early": traces["covqa_112"]["early"],
                "mid": traces["covqa_112"]["mid"],
                "dRecall_PL20_PL05": round(drec_pl20_05[c112_idx], 4),
                "dAcc_PL20_PL05": round(dacc_pl20_05[c112_idx], 4),
                "dAcc_PL20_Det": round(dacc_pl20_det[c112_idx], 4),
            },
        }
    return out


def analyze_a3() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for model in ("dream", "llada"):
        fp = OUT_DIR / f"causal_forks_{model}.json"
        if not fp.exists():
            continue
        d = json.loads(fp.read_text(encoding="utf-8"))
        m_out: dict[str, Any] = {"elapsed_sec": d.get("elapsed_sec"), "peak_vram_gb": d.get("peak_vram_gb"), "datasets": {}}
        for ds_name, ds in d["datasets"].items():
            forks = ds.get("forks", [])
            strata_counts: dict[str, int] = {}
            for fk in forks:
                strata_counts[fk["stratum"]] = strata_counts.get(fk["stratum"], 0) + 1
            branch_stats: dict[str, Any] = {}
            if forks:
                ref_draws = [dr for fk in forks for dr in fk["branches"]["ref_det"]["draws"]]
                for br in forks[0]["branches"]:
                    br_draws = [dr for fk in forks for dr in fk["branches"][br]["draws"]]
                    deltas = {}
                    for mkey in ("p_eos_neighbor_t1", "p_eos_active_t1", "b_final", "word_len", "rep4", "clean_valid", "short_lt12w", "r_t_selected"):
                        pairs = [(a[mkey], b[mkey]) for a, b in zip(ref_draws, br_draws) if a.get(mkey) is not None and b.get(mkey) is not None]
                        if pairs:
                            va = [float(p[0]) for p in pairs]
                            vb = [float(p[1]) for p in pairs]
                            deltas[mkey] = {
                                "ref_mean": round(float(np.mean(va)), 4),
                                "branch_mean": round(float(np.mean(vb)), 4),
                                "diff_mean": round(float(np.mean(np.array(vb) - np.array(va))), 4),
                                "n_draws": len(pairs),
                            }
                    branch_stats[br] = deltas
            m_out["datasets"][ds_name] = {
                "n_prompts": ds.get("n_prompts"),
                "n_candidates_scanned": ds.get("n_candidates_scanned"),
                "n_forks": ds.get("n_forks"),
                "strata_counts": strata_counts,
                "branch_stats": branch_stats,
            }
        out[model] = m_out
    return out


def _render_md(a1: dict[str, Any], a2: dict[str, Any], a3: dict[str, Any], leak: dict[str, Any]) -> str:
    lines = [
        "# Stage II Phase II-A Diagnostic Report (`val_unseen`, BF16)",
        "",
        f"## 0. Governance & Leakage Audit",
        f"- `test_unseen`: `{leak['test_unseen_touched']}/{leak['sealed_test_unseen_total']}`, `short_test_30`: `{leak['short_test_touched']}/{leak['sealed_short_test_total']}`, `clean_zero_leakage = {leak['clean_zero_leakage']}`.",
        "- All replay & fork policies used standardized `pre-top-p` ranking (`rank_apply_top_p=False`) with `top_p=0.95` sampling (`T=0.6`).",
        "",
        "## 1. Phase II-A1 — Matched-State Mechanism Replay (12 Policies × 8 Panels)",
        "",
        "### Key Findings",
        "1. **Prior Support Trap Verified on `PL(0.05)`**: `rac_full_pl05` barely moves from `strict_tpp_pl05` (`KL_q0 = 0.001–0.059`), confirming that a sharp raw `PL(0.05)` prior suppresses low-confidence content slots too strongly for `exp(beta * obj)` to rescue.",
        "2. **Midrank Trap Exposed on LLaDA CovQA**: While `rac_full_midrank` wins on `InfChat` (`exp_visC` highest, lowest `KL3` and `bnd_eos`), on **LLaDA CovQA** (`strict_det` ref, where ~98% of masked slots are high-confidence `<eos>`), `midrank15` pushes the 1–2 uncertain content slots to rank `0` (`s_i=0`), dropping `ESS=61.6` and `vis_tail=0.00741` (4× worse than `rac_full_pl15 = 0.02863`!).",
        "3. **`rac_full_pl15` Uniformly Dominates Across ALL 8 Panels**: Smooth raw score prior `PL(0.15)` + RAC `(U - R)` beats both `strict_tpp_pl20` (+32% to +84%) and faithful `tlc_tpos20` in visible tail acceptance & `exp_visC` across **8/8 panels**, while lowering or matching expected boundary risk `exp_R` on **7/8 panels** (`0.43×–1.00×`, and virtually tied `0.0048 vs 0.0046` on `dream__strict_pl20__coverageqa`) with only `~1.8 ms/step` overhead.",
        "4. **Stability Weight `s_stab` Slightly Hurts Kernel Replay**: `rac_full_midrank_stab` slightly reduces `vis_tail` and `exp_visC` vs `rac_full_midrank` across panels.",
        "5. **`inclusion_calib` Works but Heavy & High-KL**: Achieves strong `vis_tail` (especially on `strict_pl20` ref) with high `KL_q0 (0.80–6.85)` and ~4× slower step runtime (`~7.5 ms/step`), serving as a strong adaptive baseline.",
        "",
    ]

    for key, blk in a1.items():
        lines.append(f"### Panel: `{key}` (first_boundary_step_mean = `{blk['first_boundary_step_mean']}`, peak_vram = `{blk['peak_vram_gb']} GB`)")
        lines.append("")
        lines.append("| Policy | `vis_tail` | `tail_a` | `KL3` | `exp_R` | `bnd_eos` | `exp_visC` | `dt_cont` | `cc_dt` | `ESS` | `KL_q0` | `ms/step` |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for pol, s in blk["policies"].items():
            lines.append(
                f"| `{pol}` | {s['visible_tail_acceptance']:.5f} | {s['tail_content_a_hat']:.5f} | "
                f"{s['kl_commit_vs_sample_content_3bin']:.4f} | {s['expected_boundary_risk']:.4f} | "
                f"{s['boundary_eos_event_rate']:.4f} | {s['expected_visible_content_commits']:.4f} | "
                f"{s['dt_vs_stpp_content']:.4f} | {s['content_cond_dt_total']:.4f} | "
                f"{s['mean_ess']:.1f} | {s['policy_kl_vs_q0']:.4f} | {s['policy_wall_ms']:.2f} |"
            )
        lines.append("")

    lines.extend([
        "## 2. Phase II-A2 — Narrow/Wide Proxy Diagnostics (`CoverageQA val_unseen`, n=20)",
        "",
        "| Model | Proxy | `ρ(G_q)` all20 | `ρ(ΔRec PL20-PL05)` all20 | `ρ(ΔRec PL20-PL05)` no112 | `ρ(ΔAcc PL20-PL05)` all20 | `ρ(ΔAcc PL20-Det)` all20 | `ρ(ΔAcc PL20-Det)` no112 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    key_proxies = ("early.content_entropy_bits", "early.top2_margin", "early.mean_w", "early.mean_b_stab", "early.mean_eos_mass", "mid.mean_stab", "mid.mean_w")
    for model in ("dream", "llada"):
        cr = a2["models"][model]["correlations"]
        for px in key_proxies:
            r = cr[px]
            lines.append(
                f"| {model} | `{px}` | {r['G_q__all20']['rho']:+.3f} (p={r['G_q__all20']['p_value']:.3f}) | "
                f"{r['dRecall_PL20_PL05__all20']['rho']:+.3f} | {r['dRecall_PL20_PL05__no112']['rho']:+.3f} | "
                f"{r['dAcc_PL20_PL05__all20']['rho']:+.3f} | {r['dAcc_PL20_Det__all20']['rho']:+.3f} | "
                f"{r['dAcc_PL20_Det__no112']['rho']:+.3f} |"
            )
    lines.append("")
    for model in ("dream", "llada"):
        bm = a2["models"][model]["bin_means"]
        c112 = a2["models"][model]["covqa_112"]
        lines.append(
            f"- **{model.upper()}**: narrow(<=5, n={bm['narrow_le5']['n']}) `H_C={bm['narrow_le5']['early_H_C']:.3f}`, `w={bm['narrow_le5']['early_w']:.4f}`, `eos={bm['narrow_le5']['early_eos']:.3f}`, `stab={bm['narrow_le5']['mid_stab']:.3f}` | "
            f"wide(>15, n={bm['wide_gt15']['n']}) `H_C={bm['wide_gt15']['early_H_C']:.3f}`, `w={bm['wide_gt15']['early_w']:.4f}`, `eos={bm['wide_gt15']['early_eos']:.3f}`, `stab={bm['wide_gt15']['mid_stab']:.3f}` | "
            f"`covqa_112` (G_q={c112['G_q']}): early `H_C={c112['early']['content_entropy_bits']:.3f}`, `w={c112['early']['mean_w']:.4f}`, `ΔAcc(PL20-Det)={c112['dAcc_PL20_Det']:+.3f}`"
        )
    lines.append("")

    lines.extend([
        "## 3. Phase II-A3 — Causal Continuation Forks (Capture Diagnostic)",
        "",
        "| Model | Dataset | `n_candidates_scanned` | `n_forks` | Strata | Note |",
        "| :--- | :--- | :---: | :---: | :--- | :--- |",
    ])
    for model, blk in a3.items():
        for ds_name, ds in blk["datasets"].items():
            lines.append(
                f"| {model} | {ds_name} | {ds['n_candidates_scanned']} | {ds['n_forks']} | `{ds['strata_counts']}` | Step-0 boundary (`first_boundary_step_mean = 1.0–1.1`) excluded `step>=1 & B_t==L` |"
            )
    if a3.get("dream", {}).get("datasets", {}).get("infinity_chat100", {}).get("branch_stats"):
        lines.append("")
        lines.append("### Single Captured Low-Risk Fork (`Dream InfChat`, n=1 prompt × 4 seeds)")
        for br, st in a3["dream"]["datasets"]["infinity_chat100"]["branch_stats"].items():
            lines.append(
                f"- `{br}`: ΔR_sel={st.get('r_t_selected',{}).get('diff_mean',0):+.4f}, "
                f"ΔP_EOS_nbr={st.get('p_eos_neighbor_t1',{}).get('diff_mean',0):+.4f}, "
                f"ΔB_final={st.get('b_final',{}).get('diff_mean',0):+.2f}, "
                f"ΔCleanValid={st.get('clean_valid',{}).get('diff_mean',0):+.3f}"
            )
    lines.extend([
        "",
        "## 4. Go/No-Go Decision Matrix for Phase II-B",
        "",
        "| Question | Evidence from Phase II-A | Decision for Phase II-B |",
        "| :--- | :--- | :--- |",
        "| **Primary Proposed Method?** | `rac_full_pl15` outperforms `strict_tpp_pl20` (+32% to +84% `vis_tail`) & `tlc_tpos20` across **8/8 panels**, lowers/matches `exp_R` on **7/8 panels** (`0.43×–1.00×`, `0.0048 vs 0.0046` on `dream_pl20_covqa`), ~1.8 ms/step. | **Adopt `RAC` with smooth `PL(0.15)` prior** (`rac_full_pl15`, NOT `pl05` and NOT `midrank15`). |",
        "| **Drop `midrank15` prior?** | On LLaDA `CovQA` (`strict_det` ref, ~98% `<eos>` slots), `midrank15` buries 1–2 content slots at rank 0 (`ESS=61.6`, `vis_tail=0.00741` vs `0.02863`). | **Yes — drop `midrank15` as default**, or test only on InfChat ablation; `PL(0.15)` is cross-task stable. |",
        "| **Keep `s_stab` stability term?** | `rac_full_midrank_stab` slightly hurts `vis_tail` & `exp_visC`; `mid.mean_stab` flips sign (`ρ(G_q)=-0.331` Dream vs `+0.432` LLaDA). | **No — drop `s_stab`.** |",
        "| **Entropy/margin narrow-wide routing?** | Every local uncertainty proxy **flips sign between Dream & LLaDA** (`ρ(ΔAcc)` `H_C` `+0.685` vs `-0.470`, `top2_margin` `-0.753` vs `+0.340`). | **Reject routing hypothesis cleanly** (aligns with pre-committed rejection rule). |",
        "| **Inclusion Calibration (`Dir. 2`)?** | Strong `vis_tail` on `strict_pl20` ref, but high `KL_q0 (0.80–6.85)` and ~4× slower (`7.5 ms/step`). | **Keep as `B6` strong adaptive baseline** in Phase II-B. |",
        "| **A3 Step-0 Boundary & Order-Only Sufficiency?** | `first_boundary_step_mean = 1.00–1.10`: **Step 0 already places an `<eos>` on `[0..L)`** under `Strict Det` (`b_pos < L` for `step>=1`), which left A3 with `1` Dream fork / `0` LLaDA forks. | **(Option A)** Run Phase II-B Pilot (`~10–12 CU`) with `rac_full_pl15` (`beta`, `lam` ablation) & `rac_r_only_pl15` / `rac_u_only_pl15`, OR **(Option B)** spend ~2 CU fixing A3 to include Step 0 & `B_t >= 16` before Phase II-B. Monitor InfChat `Short<12w` & `SVP` in Phase II-B to judge if Direction 3 (`Factorized Hazard`) is needed. |",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    a1 = analyze_a1()
    a2 = analyze_a2()
    a3 = analyze_a3()
    leak = _audit_zero_test_leakage()

    summary = {"leakage_audit": leak, "a1": a1, "a2": a2, "a3": a3}
    (OUT_DIR / "phase2a_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md = _render_md(a1, a2, a3, leak)
    (OUT_DIR / "PHASE2A_REPORT.md").write_text(md + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
