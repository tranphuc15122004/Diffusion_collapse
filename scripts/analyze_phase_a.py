"""Phase A Statistical Decision & Paper-Ready Comparison Analyzer with Holm-Bonferroni correction."""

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
from src.metrics.knowledge import compute_coverageqa_metrics, compute_popqa_metrics
from src.metrics.stats import bootstrap_ratio_ci, holm_bonferroni, paired_permutation_test


def load_preds(run_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    p = run_dir / "predictions.jsonl"
    if not p.exists():
        return out
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            out[rec["id"]] = rec
    return out


def paired_coverageqa_contrast(
    preds_a: dict[str, dict[str, Any]],
    preds_b: dict[str, dict[str, Any]],
    ds_index: dict[str, dict[str, Any]],
    n_perm: int = 10000,
) -> dict[str, Any]:
    shared = sorted(q for q in (set(preds_a) & set(preds_b)) if ds_index[q]["dataset"] == "coverageqa")
    rec_a, rec_b, norm_a, norm_b, prec_a, prec_b = [], [], [], [], [], []
    for q in shared:
        gt = ds_index[q]
        ma = compute_coverageqa_metrics(preds_a[q]["predictions"], gt["answers"], gt.get("category"))
        mb = compute_coverageqa_metrics(preds_b[q]["predictions"], gt["answers"], gt.get("category"))
        rec_a.append(ma["recall"])
        rec_b.append(mb["recall"])
        norm_a.append(ma["normalized_recall"])
        norm_b.append(mb["normalized_recall"])
        prec_a.append(ma["precision"])
        prec_b.append(mb["precision"])
    return {
        "n": len(shared),
        "recall": paired_permutation_test(rec_a, rec_b, n_perm=n_perm),
        "normalized_recall": paired_permutation_test(norm_a, norm_b, n_perm=n_perm),
        "precision": paired_permutation_test(prec_a, prec_b, n_perm=n_perm),
    }


def paired_popqa_contrast(
    preds_base: dict[str, dict[str, Any]],
    preds_var: dict[str, dict[str, Any]],
    ds_index: dict[str, dict[str, Any]],
    n_perm: int = 10000,
    n_boot: int = 10000,
) -> dict[str, Any]:
    shared = sorted(q for q in (set(preds_base) & set(preds_var)) if ds_index[q]["dataset"] == "popqa_stratified")
    head_ids = [q for q in shared if ds_index[q]["stratum"] == "head"]
    tail_ids = [q for q in shared if ds_index[q]["stratum"] == "tail"]

    hb = [compute_popqa_metrics(preds_base[q]["predictions"], ds_index[q]["possible_answers"])["acc"] for q in head_ids]
    hv = [compute_popqa_metrics(preds_var[q]["predictions"], ds_index[q]["possible_answers"])["acc"] for q in head_ids]
    tb = [compute_popqa_metrics(preds_base[q]["predictions"], ds_index[q]["possible_answers"])["acc"] for q in tail_ids]
    tv = [compute_popqa_metrics(preds_var[q]["predictions"], ds_index[q]["possible_answers"])["acc"] for q in tail_ids]

    return {
        "head": paired_permutation_test(hb, hv, n_perm=n_perm),
        "tail": paired_permutation_test(tb, tv, n_perm=n_perm),
        "r_thr": bootstrap_ratio_ci(tv, tb, hv, hb, n_boot=n_boot),
    }


def _fmt_metric(sec: dict[str, Any], key: str, fmt: str = ".3f") -> str:
    val = sec.get(key, {})
    m = val.get("mean", float("nan"))
    lo = val.get("ci_low", float("nan"))
    hi = val.get("ci_high", float("nan"))
    if not np.isfinite(m):
        return "N/A"
    return f"{format(m, fmt)} [{format(lo, fmt)}, {format(hi, fmt)}]"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--run-dirs", nargs="*", default=[])
    parser.add_argument("--n-perm", type=int, default=10000)
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()

    eval_data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
    runs_by_name = {r["run_name"]: r for r in eval_data["runs"]}

    dir_map: dict[str, Path] = {}
    for rd in args.run_dirs:
        p = Path(rd)
        if p.exists():
            dir_map[p.name] = p

    ds_index: dict[str, dict[str, Any]] = {}
    for name in ("coverageqa", "popqa_stratified", "infinity_chat100"):
        for rec in load_frozen_dataset(name):
            ds_index[rec["id"]] = rec

    # Compute paired statistical contrasts when matching runs exist in dir_map
    contrasts: list[dict[str, Any]] = []
    pair_specs = [
        ("Dream Base -> Inst (CovQA)", "dream_base_entropy", "dream_inst_entropy", "cov"),
        ("Qwen Base -> Inst (CovQA)", "qwen_base_ar", "qwen_inst_ar", "cov"),
        ("LLaDA Base -> Inst (CovQA)", "llada_base_entropy", "llada_inst_semi_ar", "cov"),
        ("LLaDA Base -> Inst global (CovQA)", "llada_base_entropy", "llada_inst_entropy", "cov"),
        ("Llama-3.1 Base -> Inst (CovQA)", "llama_base_ar", "llama_inst_ar", "cov"),
        ("Dream FM-3 T64 -> T16 (PopQA Full)", "dream_inst_popqa_full_s64", "dream_inst_popqa_full_s16", "pop"),
        ("LLaDA FM-3 T64 -> T16 (PopQA Full)", "llada_inst_popqa_full_s64", "llada_inst_popqa_full_s16", "pop"),
        ("Dream FM-3 T64 -> T16 (PopQA Pilot)", "dream_inst_entropy", "dream_inst_popqa_s16", "pop"),
        ("LLaDA FM-3 T64 -> T16 (PopQA Pilot)", "llada_inst_semi_ar", "llada_inst_popqa_s16", "pop"),
    ]
    raw_pvals: list[float] = []
    for label, name_a, name_b, kind in pair_specs:
        if name_a not in dir_map or name_b not in dir_map:
            continue
        pa = load_preds(dir_map[name_a])
        pb = load_preds(dir_map[name_b])
        if kind == "cov":
            res = paired_coverageqa_contrast(pa, pb, ds_index, n_perm=args.n_perm)
            p_raw = res["normalized_recall"]["p_value"]
        else:
            res = paired_popqa_contrast(pa, pb, ds_index, n_perm=args.n_perm, n_boot=args.n_boot)
            p_raw = res["tail"]["p_value"]
        raw_pvals.append(p_raw)
        contrasts.append({"label": label, "a": name_a, "b": name_b, "kind": kind, "stats": res, "p_raw": p_raw})

    if contrasts:
        adj = holm_bonferroni(raw_pvals)
        for c, padj in zip(contrasts, adj):
            c["p_holm"] = padj

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_path = out_dir / "phase_a_stats.json"
    stats_path.write_text(
        json.dumps({"ppl_evaluator": eval_data.get("ppl_evaluator"), "contrasts": contrasts, "runs": runs_by_name}, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Phase A Diagnostic Analysis — Consolidated Report & Decision Memo\n",
        f"**PPL Evaluator:** `{eval_data.get('ppl_evaluator')}`\n",
        "## 1. Run Summary Table (Tier-1 Output & Tier-2 Diagnostics)\n",
        "| Run | N | CovQA NormRec@8 | CovQA Prec@8 | PopQA Head | PopQA Tail | VS_0.5 | Clusters | GeoMean PPL | ActLen | TruncRate | EarlyEOS% | rho_LTR |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rname, r in runs_by_name.items():
        cq = r["coverageqa"]
        pq = r["popqa"]
        ic = r["infinity_chat"]
        lines.append(
            f"| `{rname}` | {r['n_questions']} | "
            f"{cq['normalized_recall']['mean']:.3f} | {cq['precision']['mean']:.3f} | "
            f"{pq['head_acc']['mean']:.3f} | {pq['tail_acc']['mean']:.3f} | "
            f"{ic['vs_0.5']['mean']:.3f} | {ic['distinct_idea_clusters']['mean']:.2f} | "
            f"{ic['geomean_ppl']['mean']:.2f} | {ic['mean_active_tokens']['mean']:.1f} | "
            f"{ic['trunc_rate']['mean']:.3f} | {ic['early_eos_token_frac']['mean']:.3f} | "
            f"{ic['rho_ltr']['mean']:.3f} |"
        )

    if contrasts:
        lines.append("\n## 2. Paired Hypothesis Tests (Holm-Bonferroni Adjusted)\n")
        for c in contrasts:
            if c["kind"] == "cov":
                st = c["stats"]["normalized_recall"]
                lines.append(
                    f"- **{c['label']}** (n={c['stats']['n']}): "
                    f"Delta NormRecall={st['diff_mean']:+.4f} [{st['diff_ci_low']:+.4f}, {st['diff_ci_high']:+.4f}], "
                    f"p_raw={c['p_raw']:.4f}, p_holm={c['p_holm']:.4f}"
                )
            else:
                h = c["stats"]["head"]
                t = c["stats"]["tail"]
                rthr = c["stats"]["r_thr"]
                lines.append(
                    f"- **{c['label']}**: "
                    f"Delta Head={h['diff_mean']:+.4f} (p={h['p_value']:.4f}), "
                    f"Delta Tail={t['diff_mean']:+.4f} (p_raw={c['p_raw']:.4f}, p_holm={c['p_holm']:.4f}), "
                    f"R-THR={rthr['mean']:.3f} [{rthr['ci_low']:.3f}, {rthr['ci_high']:.3f}]"
                )

    memo_path = out_dir / "PHASE_A_R5_DECISION_MEMO.md"
    memo_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {stats_path} and {memo_path}")


if __name__ == "__main__":
    main()
