"""Evaluate benchmark run directories across Tier-1 & Tier-2 metrics + unbiased Mistral PPL."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_utils import classify_open_query, load_frozen_dataset, load_protocol, resolve_model_spec
from src.metrics.diversity import (
    BGEEmbedder,
    compute_distinct_n,
    compute_fourgram_repeat_frac,
    compute_mtld,
    cross_model_similarity,
    distinct_idea_clusters,
    mean_pairwise_similarity,
    split_into_claims,
    vendi_spectrum,
)
from src.metrics.fluency import ExternalPPLScorer, summarize_corpus_ppl_from_nlls, summarize_ppl_from_nlls
from src.metrics.knowledge import classify_open_outcome, compute_coverageqa_metrics, compute_popqa_metrics
from src.metrics.stats import bootstrap_ci
from src.metrics.trajectory import (
    compute_early_eos_flood_metrics,
    compute_unmask_order_metrics,
    mask_tau_active_pre_eos,
)


def load_dataset_index() -> dict[str, dict]:
    index: dict[str, dict] = {}
    for name in ("coverageqa", "popqa_stratified", "infinity_chat100"):
        for rec in load_frozen_dataset(name):
            index[rec["id"]] = rec
    return index


def _resolve_stop_ids_for_run(meta: dict[str, Any], proto: dict[str, Any]) -> tuple[int, ...]:
    if meta.get("stop_token_ids"):
        return tuple(int(x) for x in meta["stop_token_ids"])
    spec = resolve_model_spec(str(meta.get("model", "")), proto)
    return tuple(int(x) for x in spec.get("stop_token_ids", (151643, 151645)))


def evaluate_directory(
    run_dir: Path,
    ds_index: dict[str, dict],
    embedder: BGEEmbedder | None,
    proto: dict[str, Any],
    ppl_scorer: ExternalPPLScorer | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    pred_path = run_dir / "predictions.jsonl"
    traj_dir = run_dir / "trajectories"
    meta = json.loads((run_dir / "run_meta.json").read_text()) if (run_dir / "run_meta.json").exists() else {}
    stop_ids = _resolve_stop_ids_for_run(meta, proto)
    early_eos_frac = float(proto["metrics"].get("early_eos_step_frac", 0.20))
    trunc_thresh = int(proto["metrics"].get("truncate_actlen_threshold", 16))
    sim_thresh = float(proto["metrics"].get("claim_cluster_cosine_threshold", 0.78))
    min_rho_toks = int(proto["metrics"].get("min_active_tokens_for_rho", 4))

    rows = [json.loads(ln) for ln in pred_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    cov_recalls, cov_norm_recalls, cov_precs, cov_refs, cov_eblr = [], [], [], [], []
    cov105_recalls, cov105_norm_recalls, cov105_precs = [], [], []
    pop_head_acc, pop_tail_acc, pop_halluc = [], [], []
    lem_wrong, lem_right = [], []

    inf_vs_05, inf_vs_1, inf_vs_inf, inf_pairwise, inf_mtld, inf_d2, inf_rep4 = [], [], [], [], [], [], []
    inf_geo_ppl, inf_med_ppl, inf_mean_nll, inf_mean_ppl_legacy = [], [], [], []
    inf_n_claims, inf_n_clusters, inf_novelty = [], [], []
    inf_h_ord, inf_rho, inf_act_len = [], [], []
    inf_early_eos_tok, inf_early_eos_prefix, inf_trunc_rate = [], [], []
    inf_tiny_rate, inf_refusal_rate, inf_stub_rate, inf_sub_rate = [], [], [], []
    by_task: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    inf_embeddings_by_id: dict[str, np.ndarray] = {}
    entropy_curves: list[np.ndarray] = []
    entropy_curves_by_ds: dict[str, list[np.ndarray]] = defaultdict(list)

    for row in rows:
        qid = row["id"]
        gt = ds_index[qid]
        ds = row["dataset"]
        preds = row["predictions"]
        eblr_list = row.get("eblr_per_sample", [])
        npz_path = traj_dir / f"{qid}.npz"

        if npz_path.exists():
            npz = np.load(npz_path)
            ent = npz["step_mask_entropy"].astype(np.float64)
            c = ent.mean(axis=0)
            entropy_curves_by_ds[ds].append(c)
            grid_x = np.linspace(0.0, 1.0, 32)
            src_x = np.linspace(0.0, 1.0, len(c))
            entropy_curves.append(np.interp(grid_x, src_x, c))
            masked_tau, sample_act_lens = mask_tau_active_pre_eos(npz["gen_ids"], npz["unmask_steps"], stop_token_ids=stop_ids)
            ord_m = compute_unmask_order_metrics(masked_tau, min_active_tokens=min_rho_toks)
            eos_m = compute_early_eos_flood_metrics(
                npz["gen_ids"],
                npz["unmask_steps"],
                total_steps=int(ent.shape[1]) if ent.ndim == 2 and ent.shape[1] > 0 else int(proto["datasets"][ds]["max_new_tokens"]),
                stop_token_ids=stop_ids,
                early_frac=early_eos_frac,
                trunc_threshold=trunc_thresh,
            )
        else:
            sample_act_lens = None
            ord_m = None
            eos_m = None

        if ds == "coverageqa":
            m = compute_coverageqa_metrics(preds, gt["answers"], category=gt.get("category"))
            cov_recalls.append(m["recall"])
            cov_norm_recalls.append(m["normalized_recall"])
            cov_precs.append(m["precision"])
            cov_refs.append(m["refusal_rate"])
            if gt.get("in_105_core", True):
                cov105_recalls.append(m["recall"])
                cov105_norm_recalls.append(m["normalized_recall"])
                cov105_precs.append(m["precision"])
            if eblr_list:
                cov_eblr.append(float(np.mean(eblr_list)))

        elif ds == "popqa_stratified":
            m = compute_popqa_metrics(preds, gt["possible_answers"])
            if gt["stratum"] == "head":
                pop_head_acc.append(m["acc"])
            else:
                pop_tail_acc.append(m["acc"])
            pop_halluc.append(m["hallucination_rate"])
            for lem in row.get("lem_records", []):
                if lem["is_correct"]:
                    lem_right.append(lem["delta_c"])
                else:
                    lem_wrong.append(lem["delta_c"])

        elif ds == "infinity_chat100":
            mtld_val = float(np.mean([compute_mtld(p) for p in preds]))
            d2_val = compute_distinct_n(preds, n=2)
            rep4_val = compute_fourgram_repeat_frac(preds, n=4)
            inf_mtld.append(mtld_val)
            inf_d2.append(d2_val)
            inf_rep4.append(rep4_val)

            if embedder is not None:
                embs = embedder.encode(preds, batch_size=8, max_length=256)
                inf_embeddings_by_id[qid] = embs
                spec = vendi_spectrum(embs, orders=(0.5, 1.0, np.inf))
                pw_sim = mean_pairwise_similarity(embs)

                all_claims: list[str] = []
                for p in preds:
                    all_claims.extend(split_into_claims(p))
                if all_claims:
                    c_embs = embedder.encode(all_claims, batch_size=16, max_length=128)
                    clust = distinct_idea_clusters(c_embs, sim_threshold=sim_thresh)
                else:
                    clust = {"n_claims": 0.0, "n_clusters": 0.0, "idea_novelty_ratio": 0.0}

                inf_vs_05.append(spec["vs_0.5"])
                inf_vs_1.append(spec["vs_1"])
                inf_vs_inf.append(spec["vs_inf"])
                inf_pairwise.append(pw_sim)
                inf_n_claims.append(clust["n_claims"])
                inf_n_clusters.append(clust["n_clusters"])
                inf_novelty.append(clust["idea_novelty_ratio"])

                t_cat = classify_open_query(gt["query"])
                by_task[t_cat]["vs_0.5"].append(spec["vs_0.5"])
                by_task[t_cat]["n_clusters"].append(clust["n_clusters"])
                by_task[t_cat]["pairwise_sim"].append(pw_sim)

            if ppl_scorer is not None:
                nlls = ppl_scorer.score_nlls(preds)
                ps = summarize_ppl_from_nlls(nlls)
                if ps["n_valid"] > 0:
                    inf_geo_ppl.append(ps["geomean_ppl"])
                    inf_med_ppl.append(ps["median_ppl"])
                    inf_mean_nll.append(ps["mean_nll"])
                    inf_mean_ppl_legacy.append(ps["mean_ppl"])

            if ord_m is not None:
                inf_h_ord.append(ord_m["h_order_bits"])
                if np.isfinite(ord_m["rho_ltr"]):
                    inf_rho.append(ord_m["rho_ltr"])
                inf_act_len.append(ord_m["mean_active_tokens"])
            if eos_m is not None:
                inf_early_eos_tok.append(eos_m["early_eos_token_frac"])
                inf_early_eos_prefix.append(eos_m["early_prefix_eos_rate"])
                inf_trunc_rate.append(eos_m["trunc_rate"])

            act_seq = sample_act_lens.tolist() if sample_act_lens is not None else [None] * len(preds)
            outcomes = [classify_open_outcome(p, alen, trunc_thresh=trunc_thresh) for p, alen in zip(preds, act_seq)]
            inf_tiny_rate.append(sum(1 for o in outcomes if o == "tiny_junk") / len(outcomes))
            inf_refusal_rate.append(sum(1 for o in outcomes if o == "spurious_refusal") / len(outcomes))
            inf_stub_rate.append(sum(1 for o in outcomes if o == "truncated_stub") / len(outcomes))
            inf_sub_rate.append(sum(1 for o in outcomes if o == "substantive") / len(outcomes))

    n_boot = int(proto["metrics"]["bootstrap_resamples"])
    mean_ent_curve = (
        np.mean(np.stack(entropy_curves, axis=0), axis=0).tolist()
        if entropy_curves
        else []
    )
    mean_ent_by_ds: dict[str, list[float]] = {}
    for ds_k, cs in sorted(entropy_curves_by_ds.items()):
        non_empty = [c for c in cs if len(c) > 0]
        if not non_empty:
            continue
        if len({len(c) for c in non_empty}) == 1:
            stacked = np.stack(non_empty, axis=0)
        else:
            gx = np.linspace(0.0, 1.0, 32)
            stacked = np.stack([np.interp(gx, np.linspace(0.0, 1.0, len(c)), c) for c in non_empty], axis=0)
        mean_ent_by_ds[ds_k] = np.mean(stacked, axis=0).tolist()
    task_summary = {
        cat: {k: bootstrap_ci(vals, n_boot=n_boot) for k, vals in metrics_map.items()}
        for cat, metrics_map in sorted(by_task.items())
    }

    report = {
        "run_name": run_dir.name,
        "meta": meta,
        "n_questions": len(rows),
        "coverageqa": {
            "recall": bootstrap_ci(cov_recalls, n_boot=n_boot),
            "normalized_recall": bootstrap_ci(cov_norm_recalls, n_boot=n_boot),
            "precision": bootstrap_ci(cov_precs, n_boot=n_boot),
            "refusal_rate": bootstrap_ci(cov_refs, n_boot=n_boot),
            "eblr": bootstrap_ci(cov_eblr, n_boot=n_boot),
            "core_105_recall": bootstrap_ci(cov105_recalls, n_boot=n_boot),
            "core_105_normalized_recall": bootstrap_ci(cov105_norm_recalls, n_boot=n_boot),
            "core_105_precision": bootstrap_ci(cov105_precs, n_boot=n_boot),
        },
        "popqa": {
            "head_acc": bootstrap_ci(pop_head_acc, n_boot=n_boot),
            "tail_acc": bootstrap_ci(pop_tail_acc, n_boot=n_boot),
            "hallucination_rate": bootstrap_ci(pop_halluc, n_boot=n_boot),
            "delta_c_wrong": bootstrap_ci(lem_wrong, n_boot=n_boot),
            "delta_c_right": bootstrap_ci(lem_right, n_boot=n_boot),
        },
        "infinity_chat": {
            "vs_0.5": bootstrap_ci(inf_vs_05, n_boot=n_boot),
            "vs_1": bootstrap_ci(inf_vs_1, n_boot=n_boot),
            "vs_inf": bootstrap_ci(inf_vs_inf, n_boot=n_boot),
            "pairwise_sim": bootstrap_ci(inf_pairwise, n_boot=n_boot),
            "distinct_idea_clusters": bootstrap_ci(inf_n_clusters, n_boot=n_boot),
            "total_claims": bootstrap_ci(inf_n_claims, n_boot=n_boot),
            "idea_novelty_ratio": bootstrap_ci(inf_novelty, n_boot=n_boot),
            "mtld": bootstrap_ci(inf_mtld, n_boot=n_boot),
            "distinct_2": bootstrap_ci(inf_d2, n_boot=n_boot),
            "fourgram_repeat_frac": bootstrap_ci(inf_rep4, n_boot=n_boot),
            "corpus_geomean_ppl": summarize_corpus_ppl_from_nlls(inf_mean_nll, n_boot=n_boot),
            "geomean_ppl": summarize_corpus_ppl_from_nlls(inf_mean_nll, n_boot=n_boot),
            "question_geomean_ppl_legacy": bootstrap_ci(inf_geo_ppl, n_boot=n_boot),
            "median_ppl": bootstrap_ci(inf_med_ppl, n_boot=n_boot),
            "mean_nll": bootstrap_ci(inf_mean_nll, n_boot=n_boot),
            "external_ppl": summarize_corpus_ppl_from_nlls(inf_mean_nll, n_boot=n_boot),
            "mean_ppl_legacy": bootstrap_ci(inf_mean_ppl_legacy, n_boot=n_boot),
            "h_order_bits": bootstrap_ci(inf_h_ord, n_boot=n_boot),
            "rho_ltr": bootstrap_ci(inf_rho, n_boot=n_boot),
            "mean_active_tokens": bootstrap_ci(inf_act_len, n_boot=n_boot),
            "early_eos_token_frac": bootstrap_ci(inf_early_eos_tok, n_boot=n_boot),
            "early_prefix_eos_rate": bootstrap_ci(inf_early_eos_prefix, n_boot=n_boot),
            "trunc_rate": bootstrap_ci(inf_trunc_rate, n_boot=n_boot),
            "tiny_junk_rate": bootstrap_ci(inf_tiny_rate, n_boot=n_boot),
            "spurious_refusal_rate": bootstrap_ci(inf_refusal_rate, n_boot=n_boot),
            "truncated_stub_rate": bootstrap_ci(inf_stub_rate, n_boot=n_boot),
            "substantive_rate": bootstrap_ci(inf_sub_rate, n_boot=n_boot),
            "by_task_type": task_summary,
        },
        "mean_step_mask_entropy_curve": mean_ent_curve,
        "mean_step_mask_entropy_by_dataset": mean_ent_by_ds,
    }
    return report, inf_embeddings_by_id


def compute_cross_model_matrix(
    run_names: list[str],
    emb_maps: list[dict[str, np.ndarray]],
    n_boot: int,
) -> dict[str, dict[str, Any]]:
    matrix: dict[str, dict[str, Any]] = {}
    for i, name_a in enumerate(run_names):
        if not emb_maps[i]:
            continue
        matrix[name_a] = {}
        for j, name_b in enumerate(run_names):
            if not emb_maps[j]:
                continue
            shared_ids = sorted(set(emb_maps[i]) & set(emb_maps[j]))
            if not shared_ids:
                continue
            if i == j:
                sims = [mean_pairwise_similarity(emb_maps[i][qid]) for qid in shared_ids]
            else:
                sims = [cross_model_similarity(emb_maps[i][qid], emb_maps[j][qid]) for qid in shared_ids]
            matrix[name_a][name_b] = bootstrap_ci(sims, n_boot=n_boot)
    return matrix


def make_plots(results: list[dict[str, Any]], plot_dir: Path) -> list[str]:
    plot_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    ent_runs = [r for r in results if r["mean_step_mask_entropy_curve"]]
    if ent_runs:
        plt.figure(figsize=(8, 4.5))
        for r in ent_runs:
            curve = r["mean_step_mask_entropy_curve"]
            x = np.linspace(0.0, 1.0, len(curve))
            plt.plot(x, curve, label=r["run_name"], linewidth=1.8)
        plt.xlabel("Normalized Denoising Step (t / T)")
        plt.ylabel("Mean Mask Entropy H_t (bits)")
        plt.title("Stepwise Mask Entropy Curves")
        plt.legend(fontsize=7)
        plt.grid(True, alpha=0.3)
        p1 = plot_dir / "stepwise_mask_entropy.png"
        plt.tight_layout()
        plt.savefig(p1, dpi=150)
        plt.close()
        saved.append(str(p1))

    names = [r["run_name"] for r in results]
    norm_recalls = [r["coverageqa"]["normalized_recall"]["mean"] for r in results]
    precs = [r["coverageqa"]["precision"]["mean"] for r in results]
    vs05 = [r["infinity_chat"]["vs_0.5"]["mean"] for r in results]
    clusters = [r["infinity_chat"]["distinct_idea_clusters"]["mean"] for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    x = np.arange(len(names))
    axes[0].bar(x - 0.18, norm_recalls, width=0.36, label="Norm Recall@K")
    axes[0].bar(x + 0.18, precs, width=0.36, label="Precision@K")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=25, ha="right", fontsize=7)
    axes[0].set_title("CoverageQA: Norm Recall vs Precision")
    axes[0].legend()
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x, vs05, width=0.5, color="tab:green")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=25, ha="right", fontsize=7)
    axes[1].set_title("INFINITY-CHAT: Vendi Score (q=0.5)")
    axes[1].grid(True, axis="y", alpha=0.3)

    axes[2].bar(x, clusters, width=0.5, color="tab:purple")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=25, ha="right", fontsize=7)
    axes[2].set_title("INFINITY-CHAT: Distinct Idea Clusters")
    axes[2].grid(True, axis="y", alpha=0.3)

    p2 = plot_dir / "summary_metrics.png"
    plt.tight_layout()
    plt.savefig(p2, dpi=150)
    plt.close()
    saved.append(str(p2))
    return saved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", default="configs/r6_protocol.yaml")
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--plot-dir", required=True)
    parser.add_argument("--compute-ppl", action="store_true", help="Score INFINITY-CHAT fluency via ExternalPPLScorer")
    parser.add_argument("--ppl-model", default=None, help="Override neutral PPL evaluator model ID")
    parser.add_argument("--precision", choices=["nf4", "bf16"], default=None)
    args = parser.parse_args()

    proto = load_protocol(args.protocol)
    ds_index = load_dataset_index()
    eval_cfg = proto["models"]["evaluator"]
    embedder = BGEEmbedder(eval_cfg["embedder"])

    results = []
    emb_maps = []
    run_names = []
    for rd in args.run_dirs:
        p = Path(rd)
        if not (p / "predictions.jsonl").exists():
            print(f"[evaluate_run] Skipping missing directory: {p}")
            continue
        rep, emap = evaluate_directory(p, ds_index, embedder, proto, ppl_scorer=None)
        results.append(rep)
        emb_maps.append(emap)
        run_names.append(rep["run_name"])

    embedder.unload()

    ppl_model_id = args.ppl_model or eval_cfg["external_ppl"]
    if args.compute_ppl and results:
        scorer = ExternalPPLScorer(ppl_model_id, proto, precision=args.precision)
        n_boot = int(proto["metrics"]["bootstrap_resamples"])
        for rep in results:
            pred_path = None
            for rd in args.run_dirs:
                if Path(rd).name == rep["run_name"]:
                    pred_path = Path(rd) / "predictions.jsonl"
                    break
            if pred_path is None:
                continue
            geo_vals, med_vals, nll_vals, legacy_vals = [], [], [], []
            for ln in pred_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                if row["dataset"] == "infinity_chat100":
                    nlls = scorer.score_nlls(row["predictions"])
                    ps = summarize_ppl_from_nlls(nlls)
                    if ps["n_valid"] > 0:
                        geo_vals.append(ps["geomean_ppl"])
                        med_vals.append(ps["median_ppl"])
                        nll_vals.append(ps["mean_nll"])
                        legacy_vals.append(ps["mean_ppl"])
            corpus_ppl = summarize_corpus_ppl_from_nlls(nll_vals, n_boot=n_boot)
            rep["infinity_chat"]["corpus_geomean_ppl"] = corpus_ppl
            rep["infinity_chat"]["geomean_ppl"] = corpus_ppl
            rep["infinity_chat"]["question_geomean_ppl_legacy"] = bootstrap_ci(geo_vals, n_boot=n_boot)
            rep["infinity_chat"]["median_ppl"] = bootstrap_ci(med_vals, n_boot=n_boot)
            rep["infinity_chat"]["mean_nll"] = bootstrap_ci(nll_vals, n_boot=n_boot)
            rep["infinity_chat"]["external_ppl"] = corpus_ppl
            rep["infinity_chat"]["mean_ppl_legacy"] = bootstrap_ci(legacy_vals, n_boot=n_boot)
            rep["meta"]["ppl_evaluator"] = ppl_model_id
        scorer.unload()

    cross_matrix = compute_cross_model_matrix(
        run_names, emb_maps, n_boot=int(proto["metrics"]["bootstrap_resamples"])
    )
    plots = make_plots(results, Path(args.plot_dir))

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ppl_evaluator": ppl_model_id if args.compute_ppl else None,
        "runs": results,
        "cross_model_similarity": cross_matrix,
        "plots": plots,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Evaluation saved to {out_path}; plots: {plots}")


if __name__ == "__main__":
    main()
