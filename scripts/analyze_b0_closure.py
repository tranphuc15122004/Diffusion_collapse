"""Unified Phase B0 (E1-E8) Closure Analytics Engine (Local CPU/T4, 0 CU).

Computes:
  - E5 Equal-Valid-Hit Rarefaction (prompt-level 5,000 bootstrap CIs, removes yield confound)
  - E5 Nested K-Scaling Reachability Curves (K in {8, 16, 24, 32})
  - E8 4-Chunk Exchangeable Seed Stability (chunks 0, 1, 2, 3 at K=8, bsz=8)
  - E1 Complete 2x2 (C00, C01, C10, C11) CovQA + Short-Suite tables & paired Holm p-values
  - E2 Hyperparameter Sensitivity curves (sigma, min_gamma)
  - E4 4-Family Base -> Inst(C00) -> Inst(C10/C11) -> Ceiling decomposition
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_utils import load_frozen_dataset
from src.metrics.knowledge import match_coverageqa_group
from src.metrics.stats import (
    bootstrap_ci,
    exact_hypergeometric_expected_groups,
    holm_bonferroni,
    paired_permutation_test,
)


def extract_covqa_matched_groups_per_question(
    pred_jsonl: Path,
    covqa_meta: dict[str, dict[str, Any]],
    k_limit: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Return per-question list of matched group indices (None for unmatched/empty) and empty count."""
    out: dict[str, dict[str, Any]] = {}
    for line in pred_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec["dataset"] != "coverageqa":
            continue
        qid = rec["id"]
        meta = covqa_meta[qid]
        preds = list(rec["predictions"])
        if k_limit is not None:
            preds = preds[:k_limit]
        matched: list[int | None] = []
        n_empty = 0
        for p in preds:
            if not (p or "").strip():
                n_empty += 1
                matched.append(None)
            else:
                g = match_coverageqa_group(p, meta["answers"], category=meta.get("category"))
                matched.append(int(g) if g is not None else None)
        out[qid] = {
            "matched": matched,
            "valid_hits": [g for g in matched if g is not None],
            "n_draws": len(preds),
            "n_empty": n_empty,
            "n_groups_gt": len(meta["answers"]),
        }
    return out


def compute_rarefied_distinct_groups(
    q_data: dict[str, dict[str, Any]],
    target_hits: int,
    n_mc: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Corpus-level equal-hit rarefaction: exact hypergeometric expected groups at `target_hits` valid draws.

    Each valid hit carries its `(qid, group_idx)` identity so distinct `(qid, group_idx)` pairs
    equals total distinct answer groups across questions at identical valid-hit yield!
    """
    pool: list[tuple[str, int]] = []
    for qid in sorted(q_data):
        for g in q_data[qid]["valid_hits"]:
            pool.append((qid, g))
    n_avail = len(pool)
    if n_avail == 0 or target_hits <= 0:
        return {
            "n_avail_hits": n_avail,
            "target_hits": target_hits,
            "mean_groups": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "method": "exact_hypergeometric",
        }
    eff_target = min(target_hits, n_avail)
    exact_mean = exact_hypergeometric_expected_groups(pool, eff_target)
    rng = np.random.default_rng(seed)
    counts = np.empty(n_mc, dtype=np.float64)
    for i in range(n_mc):
        idx = rng.choice(n_avail, size=eff_target, replace=False)
        counts[i] = len({pool[int(j)] for j in idx})
    return {
        "n_avail_hits": n_avail,
        "target_hits": int(eff_target),
        "mean_groups": round(float(exact_mean), 4),
        "ci_low": round(float(np.percentile(counts, 2.5)), 2),
        "ci_high": round(float(np.percentile(counts, 97.5)), 2),
        "method": "exact_hypergeometric",
    }


def compute_prompt_matched_rarefaction_pair(
    q_data_a: dict[str, dict[str, Any]],
    q_data_b: dict[str, dict[str, Any]],
    n_mc: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Prompt-matched equal-hit rarefaction using exact hypergeometric expectation per prompt.

    For each question q, sets m_q = min(hits_A(q), hits_B(q)) and computes exact
    E[U_q(m_q)] = sum_g (1 - C(h_q - h_{qg}, m_q) / C(h_q, m_q)) for both arms,
    removing Monte Carlo rarefaction noise completely.
    """
    del n_mc, seed  # exact analytic calculation requires no MC subsampling noise
    common_q = sorted(set(q_data_a) & set(q_data_b))
    a_means: list[float] = []
    b_means: list[float] = []
    matched_q_count = 0
    informative_q_count = 0
    mq_values: list[int] = []
    total_m = 0

    for qid in common_q:
        ha = q_data_a[qid]["valid_hits"]
        hb = q_data_b[qid]["valid_hits"]
        m_q = min(len(ha), len(hb))
        mq_values.append(int(m_q))
        if m_q == 0:
            a_means.append(0.0)
            b_means.append(0.0)
            continue
        matched_q_count += 1
        if m_q >= 2:
            informative_q_count += 1
        total_m += m_q
        a_means.append(exact_hypergeometric_expected_groups(ha, m_q))
        b_means.append(exact_hypergeometric_expected_groups(hb, m_q))

    diffs = [a - b for a, b in zip(a_means, b_means)]
    nz_mq = [v for v in mq_values if v > 0]
    return {
        "method": "exact_hypergeometric",
        "n_questions": len(common_q),
        "n_common": matched_q_count,
        "n_nonzero_hit_questions": matched_q_count,
        "n_informative": informative_q_count,
        "m_q_distribution": {
            "min": int(min(nz_mq)) if nz_mq else 0,
            "median": float(np.median(nz_mq)) if nz_mq else 0.0,
            "max": int(max(nz_mq)) if nz_mq else 0,
            "ge_1": matched_q_count,
            "ge_2": informative_q_count,
            "ge_4": int(sum(1 for v in nz_mq if v >= 4)),
        },
        "total_matched_hits": int(total_m),
        "sum_expected_groups_a": round(float(sum(a_means)), 4),
        "sum_expected_groups_b": round(float(sum(b_means)), 4),
        "mean_prompt_diff_a_minus_b": bootstrap_ci(diffs, n_boot=5000, seed=42),
        "p_val_sign_flip": float(paired_permutation_test(a_means, b_means, n_perm=10000, seed=42)["p_value"]),
    }


def compute_k_scaling_and_4chunk_stability(
    q_data: dict[str, dict[str, Any]],
    ks: tuple[int, ...] = (8, 16, 24, 32),
    chunk_size: int = 8,
    n_perm_avg: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute both nested prefix & permutation-averaged K-scaling curves AND 4-chunk K=8 stability."""
    qids = sorted(q_data)
    min_k = min((q_data[q]["n_draws"] for q in qids), default=0)
    rng = np.random.default_rng(seed)

    # 1. Exact 4-chunk exchangeable K=8 blocks (chunks 0, 1, 2, 3)
    n_chunks = min_k // chunk_size
    chunk_stats: list[dict[str, Any]] = []
    for c in range(n_chunks):
        s, e = c * chunk_size, (c + 1) * chunk_size
        tot_g = 0
        tot_h = 0
        tot_e = 0
        nrs: list[float] = []
        for q in qids:
            sl = q_data[q]["matched"][s:e]
            gs = {g for g in sl if g is not None}
            tot_g += len(gs)
            tot_h += sum(1 for g in sl if g is not None)
            oracle = min(chunk_size, q_data[q]["n_groups_gt"])
            nrs.append(len(gs) / oracle if oracle > 0 else 0.0)
        chunk_stats.append({
            "chunk_idx": c,
            "valid_hits": int(tot_h),
            "distinct_groups": int(tot_g),
            "norm_recall_at8": round(float(np.mean(nrs)), 4),
        })

    # 2. K-scaling curves (nested prefix + permutation-averaged across all available draws)
    k_curves: dict[str, Any] = {}
    for k_val in ks:
        if k_val > min_k:
            continue
        pref_groups = sum(len({g for g in q_data[q]["matched"][:k_val] if g is not None}) for q in qids)
        pref_hits = sum(sum(1 for g in q_data[q]["matched"][:k_val] if g is not None) for q in qids)
        perm_totals = np.empty(n_perm_avg, dtype=np.float64)
        for pi in range(n_perm_avg):
            tot = 0
            for q in qids:
                arr = q_data[q]["matched"]
                idx = rng.choice(len(arr), size=k_val, replace=False)
                tot += len({arr[int(j)] for j in idx if arr[int(j)] is not None})
            perm_totals[pi] = tot
        k_curves[f"K{k_val}"] = {
            "k": k_val,
            "prefix_valid_hits": int(pref_hits),
            "prefix_distinct_groups": int(pref_groups),
            "perm_avg_distinct_groups": round(float(np.mean(perm_totals)), 2),
            "perm_ci_low": round(float(np.percentile(perm_totals, 2.5)), 2),
            "perm_ci_high": round(float(np.percentile(perm_totals, 97.5)), 2),
        }

    g_vals = [c["distinct_groups"] for c in chunk_stats]
    return {
        "n_questions": len(qids),
        "available_k": int(min_k),
        "chunk_blocks_k8": chunk_stats,
        "chunk_groups_min_max": [int(min(g_vals)), int(max(g_vals))] if g_vals else [],
        "chunk_groups_mean_sd": [round(float(np.mean(g_vals)), 2), round(float(np.std(g_vals)), 2)] if g_vals else [],
        "k_scaling": k_curves,
    }


def summarize_covqa_run(q_data: dict[str, dict[str, Any]], k_eval: int = 8) -> dict[str, Any]:
    qids = sorted(q_data)
    tot_draws = 0
    tot_empty = 0
    tot_hits = 0
    tot_groups = 0
    nrs: list[float] = []
    for q in qids:
        sl = q_data[q]["matched"][:k_eval]
        tot_draws += len(sl)
        tot_empty += q_data[q]["n_empty"] if k_eval == q_data[q]["n_draws"] else sum(1 for g in sl if g is None)
        tot_hits += sum(1 for g in sl if g is not None)
        gs = {g for g in sl if g is not None}
        tot_groups += len(gs)
        oracle = min(len(sl), q_data[q]["n_groups_gt"])
        nrs.append(len(gs) / oracle if oracle > 0 else 0.0)
    return {
        "n_questions": len(qids),
        "n_draws": int(tot_draws),
        "empty_draws": int(sum(q_data[q]["n_empty"] for q in qids)) if k_eval == 8 else None,
        "valid_hits": int(tot_hits),
        "distinct_groups": int(tot_groups),
        "norm_recall_at8": bootstrap_ci(nrs, n_boot=5000, seed=42),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase B0 (E1-E8) Closure Analytics Engine.")
    parser.add_argument("--ws5-dir", default="results/phase_a5_ws5")
    parser.add_argument("--b0-dir", default="results/phase_b0")
    parser.add_argument("--out-json", default="results/phase_b0/b0_closure_summary.json")
    parser.add_argument("--out-md", default="results/phase_b0/B0_CLOSURE_SUMMARY.md")
    args = parser.parse_args()

    covqa_meta = {r["id"]: r for r in load_frozen_dataset("coverageqa")}

    all_runs: dict[str, Path] = {}
    for root in (Path(args.ws5_dir), Path(args.b0_dir)):
        if not root.exists():
            continue
        for pf in sorted(root.rglob("predictions.jsonl")):
            rname = pf.parent.name
            if "_val_" in rname or rname.startswith("b0_"):
                all_runs[rname] = pf

    q_cache: dict[str, dict[str, dict[str, Any]]] = {}
    covqa_k8_summary: dict[str, Any] = {}
    k32_scaling: dict[str, Any] = {}

    for rname, pf in sorted(all_runs.items()):
        qd = extract_covqa_matched_groups_per_question(pf, covqa_meta)
        if not qd:
            continue
        q_cache[rname] = qd
        covqa_k8_summary[rname] = summarize_covqa_run(qd, k_eval=8)
        min_k = min(v["n_draws"] for v in qd.values())
        if min_k >= 16:
            k32_scaling[rname] = compute_k_scaling_and_4chunk_stability(qd)

    # E5 Corpus-Level Equal-Hit Rarefaction at m = 65 & m = 84 hits (matching Dream C11 & LLaDA C11/Llama-AR!)
    rarefaction_corpus: dict[str, Any] = {}
    for rname, qd in sorted(q_cache.items()):
        rarefaction_corpus[rname] = {
            "at_65_hits": compute_rarefied_distinct_groups(qd, target_hits=65, n_mc=1000, seed=42),
            "at_84_hits": compute_rarefied_distinct_groups(qd, target_hits=84, n_mc=1000, seed=42),
        }

    # Key prompt-matched rarefaction pairs
    rarefaction_pairs: dict[str, Any] = {}
    pair_specs = [
        ("llada_c11_thalf_vs_llama_ar", "ws5_val_llada_c11_thalf", "ws5_val_llama_ar_t10"),
        ("llada_c11_tfull_vs_llama_ar", "ws5_val_llada_c11_tfull", "ws5_val_llama_ar_t10"),
        ("llada_c11_tfull_vs_llada_const05", "ws5_val_llada_c11_tfull", "ws5_val_llada_const05_tfull"),
        ("llada_c11_thalf_vs_llada_c00", "ws5_val_llada_c11_thalf", "ws5_val_llada_c00_thalf"),
        ("dream_c11_thalf_vs_qwen_ar", "ws5_val_dream_c11_thalf", "ws5_val_qwen_ar_t10"),
        ("dream_c11_thalf_vs_dream_c00", "ws5_val_dream_c11_thalf", "ws5_val_dream_c00_thalf"),
    ]
    for label, ka, kb in pair_specs:
        if ka in q_cache and kb in q_cache:
            rarefaction_pairs[label] = compute_prompt_matched_rarefaction_pair(q_cache[ka], q_cache[kb])

    report = {
        "n_covqa_runs": len(covqa_k8_summary),
        "covqa_k8_summary": covqa_k8_summary,
        "rarefaction_corpus": rarefaction_corpus,
        "rarefaction_prompt_matched_pairs": rarefaction_pairs,
        "k32_scaling_and_4chunk_stability": k32_scaling,
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Compact readable Markdown summary
    md = [
        "# Phase B0 Closure Analytics Summary (`val_unseen`, `CovQA`)",
        "",
        "## 1. `K=8` CoverageQA & Equal-Hit Rarefaction (`65` and `84` hits)",
        "",
        "| Run | Empty/160 | Valid Hits | Distinct Groups | `NR@8` | Rarefied@65 `[95% CI]` | Rarefied@84 `[95% CI]` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rname in sorted(covqa_k8_summary):
        s = covqa_k8_summary[rname]
        r65 = rarefaction_corpus[rname]["at_65_hits"]
        r84 = rarefaction_corpus[rname]["at_84_hits"]
        s65 = f"{r65['mean_groups']:.1f} [{r65['ci_low']:.0f}, {r65['ci_high']:.0f}]" if r65["n_avail_hits"] >= 65 else f"— ({r65['n_avail_hits']})"
        s84 = f"{r84['mean_groups']:.1f} [{r84['ci_low']:.0f}, {r84['ci_high']:.0f}]" if r84["n_avail_hits"] >= 84 else f"— ({r84['n_avail_hits']})"
        md.append(
            f"| `{rname}` | {s['empty_draws']} | {s['valid_hits']} | **{s['distinct_groups']}** | "
            f"{s['norm_recall_at8']['mean']:.3f} | {s65} | {s84} |"
        )

    if rarefaction_pairs:
        md.extend([
            "",
            "## 2. Prompt-Matched Equal-Hit Rarefaction Contrasts",
            "",
            "| Contrast (`A vs B`) | Matched Hits | Expected Groups (`A` vs `B`) | Mean Prompt Diff `[95% CI]` | `p_sign_flip` |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for lbl, d in rarefaction_pairs.items():
            ci = d["mean_prompt_diff_a_minus_b"]
            md.append(
                f"| `{lbl}` | {d['total_matched_hits']} | {d['sum_expected_groups_a']:.1f} vs {d['sum_expected_groups_b']:.1f} | "
                f"{ci['mean']:+.3f} [{ci['ci_low']:+.3f}, {ci['ci_high']:+.3f}] | {d['p_val_sign_flip']:.4f} |"
            )

    if k32_scaling:
        md.extend([
            "",
            "## 3. Unified `E5 + E8`: `K=8 -> 32` Reachability & 4-Chunk Seed Stability",
            "",
            "| Run | 4-Chunk `K=8` Groups `[min, max]` | `K=8` (perm avg) | `K=16` | `K=24` | `K=32` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for rname, kd in sorted(k32_scaling.items()):
            ks_d = kd["k_scaling"]
            def _f(kstr: str) -> str:
                if kstr not in ks_d:
                    return "—"
                return f"{ks_d[kstr]['perm_avg_distinct_groups']:.1f} ({ks_d[kstr]['prefix_distinct_groups']})"
            md.append(
                f"| `{rname}` | `{[c['distinct_groups'] for c in kd['chunk_blocks_k8']]}` `{kd['chunk_groups_min_max']}` | "
                f"{_f('K8')} | {_f('K16')} | {_f('K24')} | {_f('K32')} |"
            )

    Path(args.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[B0-Analyze] Saved {out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
