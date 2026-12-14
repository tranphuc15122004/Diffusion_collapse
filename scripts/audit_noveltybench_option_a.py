#!/usr/bin/env python3
"""Option A Calibrated Multi-Evaluator Open-Ended Audit (InfChat val_unseen / test_unseen, 0 CU T4).

Runs our pre-calibrated external evaluator stack (all strictly outside Qwen/Dream & Llama/LLaDA):
  1. NoveltyBench v1.0 Classifier (`yimingzhang/deberta-v3-large-generation-similarity`, thr=0.102 & 0.500)
  2. Bidirectional NLI (`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, thr=0.60 & 0.70)
  3. Mistral-7B-Instruct-v0.3 Pairwise Judge (`partition_pairwise`, NF4, T=0.0)

Crucial fix: explicitly separates `distinct_k_all` (legacy un-filtered draws) from
`distinct_k_valid` (filtering out empty, refusal, and Rep4 >= 0.05 draws BEFORE clustering),
reports order-invariant connected-component counts (`cc_distinct_k_valid`), `shuffled_order_ari`,
cross-judge ARI, and serializes raw per-prompt partitions.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.calibrate_noveltybench_option_a import (
    SHUFFLE_SEEDS,
    DeBERTaNLIEvaluator,
    MistralJudgeEvaluator,
    NBClassifierEvaluator,
    canonical_partition,
    partition_connected_components,
    partition_greedy_from_adj,
)
from src.data_utils import load_frozen_dataset
from src.metrics.h1_h2 import per_sample_fourgram_repeat
from src.metrics.knowledge import classify_open_outcome_symmetric
from src.metrics.stats import bootstrap_ci


def filter_valid_open_responses_with_indices(responses: list[str]) -> tuple[list[str], list[int]]:
    """Filter out empty, refusal, boilerplate/junk, and high-repetition draws before semantic clustering."""
    valid: list[str] = []
    indices: list[int] = []
    for idx, r in enumerate(responses):
        s = (r or "").strip()
        if not s:
            continue
        if classify_open_outcome_symmetric(s) == "substantive" and per_sample_fourgram_repeat(s, n=4) < 0.05:
            valid.append(s)
            indices.append(idx)
    return valid, indices


def filter_valid_open_responses(responses: list[str]) -> list[str]:
    return filter_valid_open_responses_with_indices(responses)[0]


def cluster_stats_from_matrix(adj: np.ndarray) -> dict[str, Any]:
    n = int(adj.shape[0])
    if n == 0:
        return {"distinct_k": 0, "cc_distinct_k": 0, "partition": [], "shuffled_order_ari": 1.0}
    if n == 1:
        return {"distinct_k": 1, "cc_distinct_k": 1, "partition": [0], "shuffled_order_ari": 1.0}
    part = partition_greedy_from_adj(adj)
    cc_part = partition_connected_components(adj)
    shuf_aris = []
    for sd in SHUFFLE_SEEDS:
        perm = list(range(n))
        random.Random(sd).shuffle(perm)
        shuf_aris.append(float(adjusted_rand_score(part, partition_greedy_from_adj(adj, order=perm))))
    return {
        "distinct_k": len(set(part)),
        "cc_distinct_k": len(set(cc_part)),
        "partition": part,
        "shuffled_order_ari": float(np.mean(shuf_aris)),
    }


def _aggregate_run_stats(per_prompt_rows: list[dict[str, Any]], key_prefix: str) -> dict[str, Any]:
    dk_valid = [float(r[f"{key_prefix}_valid"]["distinct_k"]) for r in per_prompt_rows]
    cc_valid = [float(r[f"{key_prefix}_valid"]["cc_distinct_k"]) for r in per_prompt_rows]
    dk_all = [float(r[f"{key_prefix}_all"]["distinct_k"]) for r in per_prompt_rows]
    shuf_v = [float(r[f"{key_prefix}_valid"]["shuffled_order_ari"]) for r in per_prompt_rows]
    return {
        "distinct_k_valid": bootstrap_ci(dk_valid, n_boot=5000, seed=42),
        "cc_distinct_k_valid": bootstrap_ci(cc_valid, n_boot=5000, seed=42),
        "distinct_k_all": bootstrap_ci(dk_all, n_boot=5000, seed=42),
        "shuffled_order_ari_valid": float(np.mean(shuf_v)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--split", choices=("val_unseen", "test_unseen"), default="val_unseen")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--skip-mistral", action="store_true")
    parser.add_argument("--skip-nli", action="store_true")
    args = parser.parse_args()

    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    inf_qids = list(manifest["splits"]["infinity_chat100"][args.split])
    allow_test = args.split == "test_unseen"
    inf_meta = {
        r["id"]: r
        for r in load_frozen_dataset("infinity_chat100", allowed_ids=set(inf_qids), allow_test_unseen=allow_test)
    }
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Preload predictions & valid-draw filters
    run_preds: dict[str, dict[str, dict[str, Any]]] = {}
    run_outputs: dict[str, dict[str, Any]] = {}
    per_prompt_cache: dict[str, dict[str, dict[str, Any]]] = {}

    for rdir_str in args.run_dirs:
        rdir = Path(rdir_str)
        rname = rdir.name
        pf = rdir / "predictions.jsonl"
        recs = {
            r["id"]: r
            for r in (json.loads(l) for l in pf.read_text(encoding="utf-8").splitlines() if l.strip())
            if r.get("dataset") == "infinity_chat100"
        }
        run_preds[rname] = {}
        per_prompt_cache[rname] = {}
        n_valids = []
        for qid in inf_qids:
            all_p = list(recs[qid]["predictions"])[:8]
            val_p, val_idx = filter_valid_open_responses_with_indices(all_p)
            run_preds[rname][qid] = {"all": all_p, "valid": val_p, "valid_idx": val_idx}
            per_prompt_cache[rname][qid] = {"n_all": len(all_p), "n_valid": len(val_p)}
            n_valids.append(float(len(val_p)))
        run_outputs[rname] = {
            "run_dir": str(rdir),
            "mean_valid_draws": bootstrap_ci(n_valids, n_boot=5000, seed=42),
            "per_prompt": [],
        }

    # 1. DeBERTa-NB Classifier (thr=0.102 & 0.500)
    print("[Audit 1/3] DeBERTa-NB generation-similarity...", flush=True)
    nb_clf = NBClassifierEvaluator(device=device, threshold=0.102)
    for rname in run_preds:
        for qid in inf_qids:
            all_p = run_preds[rname][qid]["all"]
            val_idx = run_preds[rname][qid]["valid_idx"]
            mat_all = nb_clf.similarity_matrix(all_p)
            mat_val = mat_all[np.ix_(val_idx, val_idx)] if val_idx else np.empty((0, 0), dtype=np.float32)
            for tag, thr in (("nb0102", 0.102), ("nb0500", 0.500)):
                per_prompt_cache[rname][qid][f"{tag}_all"] = cluster_stats_from_matrix(mat_all > thr)
                per_prompt_cache[rname][qid][f"{tag}_valid"] = cluster_stats_from_matrix(mat_val > thr)
    del nb_clf.mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. DeBERTa-v3-large NLI (thr=0.60 & 0.70)
    if not args.skip_nli:
        print("[Audit 2/3] DeBERTa-v3-large Bidirectional NLI...", flush=True)
        nli = DeBERTaNLIEvaluator(device=device)
        for rname in run_preds:
            for qid in inf_qids:
                all_p = run_preds[rname][qid]["all"]
                val_idx = run_preds[rname][qid]["valid_idx"]
                mat_all = nli.similarity_matrix(all_p)
                mat_val = mat_all[np.ix_(val_idx, val_idx)] if val_idx else np.empty((0, 0), dtype=np.float32)
                for tag, thr in (("nli060", 0.60), ("nli070", 0.70)):
                    per_prompt_cache[rname][qid][f"{tag}_all"] = cluster_stats_from_matrix(mat_all > thr)
                    per_prompt_cache[rname][qid][f"{tag}_valid"] = cluster_stats_from_matrix(mat_val > thr)
        del nli.mdl
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3. Mistral-7B-Instruct-v0.3 Pairwise Judge (valid draws + all draws)
    if not args.skip_mistral:
        print("[Audit 3/3] Mistral-7B-Instruct-v0.3 Pairwise Judge...", flush=True)
        m_judge = MistralJudgeEvaluator("mistralai/Mistral-7B-Instruct-v0.3")
        for rname in run_preds:
            for qid in inf_qids:
                prompt = inf_meta[qid]["query"]
                all_p = run_preds[rname][qid]["all"]
                val_idx = run_preds[rname][qid]["valid_idx"]
                mat_all = m_judge.pairwise_matrix(prompt, all_p, batch_size=16)
                mat_val = mat_all[np.ix_(val_idx, val_idx)] if val_idx else np.empty((0, 0), dtype=np.float32)
                per_prompt_cache[rname][qid]["mistral_all"] = cluster_stats_from_matrix(mat_all > 0.5)
                per_prompt_cache[rname][qid]["mistral_valid"] = cluster_stats_from_matrix(mat_val > 0.5)
        del m_judge.mdl
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Finalize aggregates & cross-judge ARI
    for rname in run_outputs:
        rows_list = [dict({"id": q}, **per_prompt_cache[rname][q]) for q in inf_qids]
        run_outputs[rname]["per_prompt"] = rows_list
        run_outputs[rname]["nb_0102"] = _aggregate_run_stats(rows_list, "nb0102")
        run_outputs[rname]["nb_0500"] = _aggregate_run_stats(rows_list, "nb0500")
        if not args.skip_nli:
            run_outputs[rname]["nli_060"] = _aggregate_run_stats(rows_list, "nli060")
            run_outputs[rname]["nli_070"] = _aggregate_run_stats(rows_list, "nli070")
        if not args.skip_mistral:
            run_outputs[rname]["mistral_pairwise"] = _aggregate_run_stats(rows_list, "mistral")
            aris_nb_m = [
                float(adjusted_rand_score(r["nb0102_valid"]["partition"], r["mistral_valid"]["partition"]))
                for r in rows_list
                if r["n_valid"] >= 2
            ]
            aris_nli_m = (
                [
                    float(adjusted_rand_score(r["nli070_valid"]["partition"], r["mistral_valid"]["partition"]))
                    for r in rows_list
                    if r["n_valid"] >= 2
                ]
                if not args.skip_nli
                else []
            )
            run_outputs[rname]["cross_judge_ari_valid"] = {
                "nb0102_vs_mistral": float(np.mean(aris_nb_m)) if aris_nb_m else float("nan"),
                "nli070_vs_mistral": float(np.mean(aris_nli_m)) if aris_nli_m else float("nan"),
                "n_valid_ge_2_prompts": len(aris_nb_m),
            }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"split": args.split, "runs": run_outputs}, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved Option A multi-evaluator audit to {args.out_json}")


if __name__ == "__main__":
    main()
