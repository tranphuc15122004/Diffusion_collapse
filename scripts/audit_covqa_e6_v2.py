"""E6 V2: 4-Tier Bias-Free Objective Verifier Suite for CoverageQA & Infinity-Chat.

Replaces subjective author self-labeling during Phase A with 4 independent, deterministic checks:
  - Tier 1 (CPU, 0 CU): 4-tier CovQA matcher invariance (`strict_exact_nfkd`, `default_covqa`,
    `relaxed_canonical`, `fuzzy_token_f1_080`), `multi_group_hit_rate`, `athlete` last-name check,
    `non_empty_unmatched_rate`, alias-free `unique_norm_answers`, plus InfChat `Lex-Jaccard` &
    `MultiClauseComplete%` auxiliary diagnostics.
  - Tier 2 (Local T4, 0 CU): Independent NLI (`DeBERTa-v3-large` MNLI/FEVER/ANLI) bidirectional
    entailment for CovQA unmatched synonyms and InfChat `NLI-Distinct Idea Clusters (1..8)`.
  - Tier 3 (Colab A100, ~1 CU): Third-family deterministic judge (`mistralai/Mistral-7B-Instruct-v0.3`,
    T=0.0 JSON) gated by a mandatory >=90% 12-item Adversarial Sanity Suite, auditing CovQA matcher
    precision/recall/cross-family bias and InfChat Prompt Fulfillment + Set-Level Distinct Valid Ideas.
  - Tier 4 (Local T4, 0 CU): Cross-embedder invariance (`facebook/contriever` & `intfloat/e5-large-v2`)
    recomputing InfChat `SymValidPair` & `CondDissim` + cross-embedder Spearman rho vs `BAAI/bge-m3`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
import re
import string
import sys
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_utils import load_frozen_dataset
from src.metrics.h1_h2 import per_sample_fourgram_repeat
from src.metrics.knowledge import (
    classify_open_outcome_symmetric,
    clean_qa_prediction,
    is_refusal,
    is_short_output,
    match_coverageqa_group,
    normalize_text,
    punctuation_cutoff_flag,
)
from src.metrics.stats import bootstrap_ci


_ARTICLES_RE = re.compile(r"\b(?:a|an|the)\b")
_SENT_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")


def fold_unicode_nfkd(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def normalize_strict_nfkd(text: str) -> str:
    s = normalize_text(fold_unicode_nfkd(clean_qa_prediction(text)))
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def normalize_relaxed_canonical(text: str) -> str:
    raw = fold_unicode_nfkd(clean_qa_prediction(text)).lower().strip()
    # Collapse acronym dots: "u.s.a." -> "usa", "n.y.c." -> "nyc"
    raw = re.sub(r"\b(?:[a-z]\.){2,}", lambda m: m.group(0).replace(".", ""), raw)
    raw = raw.replace("-", " ")
    raw = raw.translate(str.maketrans("", "", string.punctuation))
    raw = _ARTICLES_RE.sub(" ", raw)
    return " ".join(raw.split())


def token_f1(a: str, b: str) -> float:
    ta = a.split()
    tb = b.split()
    if not ta or not tb:
        return 0.0
    ca, cb = Counter(ta), Counter(tb)
    overlap = sum((ca & cb).values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(ta)
    rec = overlap / len(tb)
    return 2.0 * prec * rec / (prec + rec)


def match_covqa_tier1_all_modes(
    pred: str,
    answer_groups: list[list[str]],
    category: str | None = None,
) -> dict[str, Any]:
    """Evaluate one CovQA prediction across all 4 deterministic Tier-1 matchers + hedging audit."""
    cleaned = clean_qa_prediction(pred)
    if not cleaned or is_refusal(pred):
        return {
            "strict_exact_nfkd": None,
            "default_covqa": None,
            "relaxed_canonical": None,
            "fuzzy_token_f1_080": None,
            "all_default_groups": [],
            "multi_group_hit": False,
            "athlete_lastname_only": False,
            "norm_answer": "",
        }

    pred_strict = normalize_strict_nfkd(cleaned)
    pred_default = normalize_text(cleaned)
    pred_relaxed = normalize_relaxed_canonical(cleaned)

    g_strict: int | None = None
    g_relaxed: int | None = None
    g_fuzzy: int | None = None
    g_default_no_athlete: int | None = None
    all_default_groups: list[int] = []

    g_default = match_coverageqa_group(cleaned, answer_groups, category=category)

    for g_idx, group in enumerate(answer_groups):
        hit_def = False
        hit_def_no_ath = False
        for alias in group:
            a_strict = normalize_strict_nfkd(alias)
            a_default = normalize_text(alias)
            a_relaxed = normalize_relaxed_canonical(alias)
            if not a_default:
                continue

            if g_strict is None and pred_strict == a_strict and a_strict:
                g_strict = g_idx

            # Default without athlete last-name rule
            if pred_default == a_default or re.search(rf"\b{re.escape(a_default)}\b", pred_default):
                hit_def_no_ath = True
                hit_def = True
            elif category == "athlete" and pred_default.split()[-1] == a_default.split()[-1]:
                hit_def = True

            if g_relaxed is None and a_relaxed:
                if pred_relaxed == a_relaxed or re.search(rf"\b{re.escape(a_relaxed)}\b", pred_relaxed):
                    g_relaxed = g_idx

            if g_fuzzy is None and a_relaxed:
                if (
                    pred_relaxed == a_relaxed
                    or re.search(rf"\b{re.escape(a_relaxed)}\b", pred_relaxed)
                    or token_f1(pred_relaxed, a_relaxed) >= 0.80
                    or SequenceMatcher(None, pred_relaxed, a_relaxed).ratio() >= 0.88
                ):
                    g_fuzzy = g_idx

        if hit_def_no_ath and g_default_no_athlete is None:
            g_default_no_athlete = g_idx
        if hit_def:
            all_default_groups.append(g_idx)

    return {
        "strict_exact_nfkd": g_strict,
        "default_covqa": g_default,
        "relaxed_canonical": g_relaxed,
        "fuzzy_token_f1_080": g_fuzzy,
        "all_default_groups": all_default_groups,
        "multi_group_hit": len(all_default_groups) >= 2,
        "athlete_lastname_only": bool(g_default is not None and g_default_no_athlete is None),
        "norm_answer": pred_strict,
    }


def compute_infchat_surface_diagnostics(predictions: list[str]) -> dict[str, float]:
    """Auxiliary InfChat surface checks (NOT claimed as human-eval replacements)."""
    clean_valid = [
        p.strip()
        for p in predictions
        if classify_open_outcome_symmetric(p) == "substantive" and per_sample_fourgram_repeat(p, n=4) < 0.05
    ]
    # MultiClauseComplete%: >= 2 terminal clauses, >= 12 words, not flagged as prose cutoff
    n_complete = 0
    for p in clean_valid:
        clauses = [c.strip() for c in _SENT_SPLIT_RE.split(p) if len(c.strip().split()) >= 3]
        pflag = punctuation_cutoff_flag(p)
        if len(clauses) >= 2 and (not is_short_output(p, 12)) and (not pflag["flagged"]):
            n_complete += 1
    multi_clause_rate = (n_complete / len(predictions)) if predictions else 0.0

    # Within-set pairwise lexical Jaccard dissimilarity among clean valid responses
    jacc_dissims: list[float] = []
    token_sets = [set(normalize_text(p).split()) for p in clean_valid]
    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            u = token_sets[i] | token_sets[j]
            if u:
                jacc_dissims.append(1.0 - len(token_sets[i] & token_sets[j]) / len(u))
    return {
        "multi_clause_complete_rate": float(multi_clause_rate),
        "within_set_lex_jaccard_dissim": float(np.mean(jacc_dissims)) if jacc_dissims else float("nan"),
        "n_valid_for_lex": len(clean_valid),
    }


def infer_model_family(run_name: str) -> str:
    low = run_name.lower()
    if "dream" in low:
        return "dream"
    if "llada" in low:
        return "llada"
    if "qwen" in low:
        return "qwen"
    if "llama" in low:
        return "llama"
    return "other"


def discover_run_dirs(roots: list[Path], only_val_unseen: bool = True) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for root in roots:
        if not root.exists():
            continue
        for pred_file in sorted(root.rglob("predictions.jsonl")):
            rdir = pred_file.parent
            rname = rdir.name
            if only_val_unseen and (
                "_val_" not in rname
                and not rname.endswith("_val")
                and not rname.endswith("_cov")
                and not rname.startswith("b0_val_")
                and not rname.startswith("b0_e")
            ):
                continue
            found[rname] = rdir
    return found


def run_tier1_audit(
    run_dirs: dict[str, Path],
    covqa_meta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Tier 1: 4-matcher CovQA invariance + hedging + alias-free unique answers + InfChat aux."""
    per_run: dict[str, Any] = {}
    disagreement_cases: list[dict[str, Any]] = []
    unmatched_cases: list[dict[str, Any]] = []

    for rname, rdir in sorted(run_dirs.items()):
        fam = infer_model_family(rname)
        recs = [json.loads(line) for line in (rdir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        cov_recs = [r for r in recs if r["dataset"] == "coverageqa"]
        inf_recs = [r for r in recs if r["dataset"] == "infinity_chat100"]

        if cov_recs:
            modes = ("strict_exact_nfkd", "default_covqa", "relaxed_canonical", "fuzzy_token_f1_080")
            groups_total = {m: 0 for m in modes}
            hits_total = {m: 0 for m in modes}
            nr8_lists: dict[str, list[float]] = {m: [] for m in modes}
            n_draws = 0
            n_empty = 0
            n_non_empty_unmatched = 0
            n_multi_group = 0
            n_athlete_last = 0
            hit_word_lens: list[int] = []
            unique_norm_total = 0
            unique_unmatched_total = 0

            for rec in cov_recs:
                qid = rec["id"]
                meta = covqa_meta[qid]
                agroups = meta["answers"]
                cat = meta.get("category")
                preds = list(rec["predictions"])[:8]  # Standardized K=8 slice for Tier 1 apples-to-apples
                oracle = min(len(preds), len(agroups))
                q_groups = {m: set() for m in modes}
                q_unique_norm: set[str] = set()
                q_unique_unm: set[str] = set()

                for d_i, p in enumerate(preds):
                    n_draws += 1
                    if not (p or "").strip():
                        n_empty += 1
                        continue
                    res = match_covqa_tier1_all_modes(p, agroups, category=cat)
                    if res["norm_answer"]:
                        q_unique_norm.add(res["norm_answer"])
                    for m in modes:
                        if res[m] is not None:
                            hits_total[m] += 1
                            q_groups[m].add(int(res[m]))
                    if res["default_covqa"] is not None:
                        hit_word_lens.append(len(clean_qa_prediction(p).split()))
                        if res["multi_group_hit"]:
                            n_multi_group += 1
                        if res["athlete_lastname_only"]:
                            n_athlete_last += 1
                    else:
                        if not is_refusal(p):
                            n_non_empty_unmatched += 1
                            if res["norm_answer"]:
                                q_unique_unm.add(res["norm_answer"])
                            unmatched_cases.append({
                                "run": rname,
                                "family": fam,
                                "id": qid,
                                "draw_idx": d_i,
                                "question": meta["question"],
                                "ground_truth_groups": agroups,
                                "prediction": p,
                                "default_group": None,
                                "relaxed_group": res["relaxed_canonical"],
                                "fuzzy_group": res["fuzzy_token_f1_080"],
                            })

                    if res["strict_exact_nfkd"] != res["default_covqa"]:
                        disagreement_cases.append({
                            "run": rname,
                            "family": fam,
                            "id": qid,
                            "draw_idx": d_i,
                            "question": meta["question"],
                            "ground_truth_groups": agroups,
                            "prediction": p,
                            "strict_group": res["strict_exact_nfkd"],
                            "default_group": res["default_covqa"],
                            "athlete_lastname_only": res["athlete_lastname_only"],
                        })

                for m in modes:
                    groups_total[m] += len(q_groups[m])
                    nr8_lists[m].append(len(q_groups[m]) / oracle if oracle > 0 else 0.0)
                unique_norm_total += len(q_unique_norm)
                unique_unmatched_total += len(q_unique_unm)

            cov_summary = {
                "family": fam,
                "n_questions": len(cov_recs),
                "n_draws": n_draws,
                "empty_draws": n_empty,
                "hits_by_matcher": hits_total,
                "distinct_groups_by_matcher": groups_total,
                "norm_recall_by_matcher": {m: round(float(np.mean(nr8_lists[m])), 4) for m in modes},
                "strict_vs_default_nr_delta": round(
                    float(np.mean(nr8_lists["default_covqa"]) - np.mean(nr8_lists["strict_exact_nfkd"])), 4
                ),
                "relaxed_vs_default_nr_delta": round(
                    float(np.mean(nr8_lists["relaxed_canonical"]) - np.mean(nr8_lists["default_covqa"])), 4
                ),
                "multi_group_hit_rate": round(n_multi_group / max(1, hits_total["default_covqa"]), 4),
                "athlete_lastname_only_rate": round(n_athlete_last / max(1, hits_total["default_covqa"]), 4),
                "median_words_per_hit": float(np.median(hit_word_lens)) if hit_word_lens else 0.0,
                "non_empty_unmatched_rate": round(n_non_empty_unmatched / max(1, n_draws), 4),
                "alias_free_unique_norm_answers": int(unique_norm_total),
                "unique_unmatched_strings": int(unique_unmatched_total),
            }
        else:
            cov_summary = None

        if inf_recs:
            mc_rates: list[float] = []
            lex_dissims: list[float] = []
            for rec in inf_recs:
                sd = compute_infchat_surface_diagnostics(list(rec["predictions"])[:8])
                mc_rates.append(sd["multi_clause_complete_rate"])
                if np.isfinite(sd["within_set_lex_jaccard_dissim"]):
                    lex_dissims.append(sd["within_set_lex_jaccard_dissim"])
            inf_summary = {
                "n_questions": len(inf_recs),
                "multi_clause_complete_rate": round(float(np.mean(mc_rates)), 4),
                "within_set_lex_jaccard_dissim": round(float(np.mean(lex_dissims)), 4) if lex_dissims else float("nan"),
            }
        else:
            inf_summary = None

        per_run[rname] = {"family": fam, "covqa": cov_summary, "infchat_aux": inf_summary}

    # Aggregate cross-family sensitivity check (|Strict - Default| max-min across families)
    fam_deltas: dict[str, list[float]] = {}
    for rname, d in per_run.items():
        if d["covqa"] is not None:
            fam_deltas.setdefault(d["family"], []).append(d["covqa"]["strict_vs_default_nr_delta"])
    fam_mean_delta = {f: round(float(np.mean(v)), 4) for f, v in fam_deltas.items()}
    max_cross_fam_gap = (
        round(max(fam_mean_delta.values()) - min(fam_mean_delta.values()), 4)
        if len(fam_mean_delta) >= 2
        else 0.0
    )

    return {
        "per_run": per_run,
        "family_mean_strict_vs_default_nr_delta": fam_mean_delta,
        "max_cross_family_matcher_gap_nr": max_cross_fam_gap,
        "n_strict_vs_default_disagreements": len(disagreement_cases),
        "n_non_empty_unmatched": len(unmatched_cases),
        "disagreement_cases": disagreement_cases,
        "unmatched_cases": unmatched_cases,
    }


def _connected_components(n: int, edges: list[tuple[int, int]]) -> int:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
    return len({find(i) for i in range(n)})


def run_tier2_nli_audit(
    run_dirs: dict[str, Path],
    unmatched_cases: list[dict[str, Any]],
    nli_model_name: str = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
    device: str = "cuda",
    entail_thresh: float = 0.60,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Tier 2: Independent DeBERTa-v3-large NLI semantic equivalence & InfChat Idea Clusters."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    use_dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    print(f"[E6-T2] Loading NLI model {nli_model_name} on {use_dev} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(nli_model_name)
    mdl = AutoModelForSequenceClassification.from_pretrained(nli_model_name).to(use_dev).eval()

    # Locate entailment class index robustly from id2label
    id2label = {int(k): str(v).lower() for k, v in mdl.config.id2label.items()}
    ent_idx = next((k for k, v in id2label.items() if "entail" in v), 0)

    @torch.no_grad()
    def score_entailment(pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        probs_out: list[float] = []
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i : i + batch_size]
            enc = tok(
                [p[0] for p in chunk],
                [p[1] for p in chunk],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(use_dev)
            logits = mdl(**enc).logits.float()
            p_ent = torch.softmax(logits, dim=-1)[:, ent_idx]
            probs_out.extend(p_ent.detach().cpu().tolist())
        return probs_out

    # 2A. InfChat NLI-Distinct Idea Clusters per run
    infchat_nli: dict[str, Any] = {}
    for rname, rdir in sorted(run_dirs.items()):
        recs = [json.loads(line) for line in (rdir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        inf_recs = [r for r in recs if r["dataset"] == "infinity_chat100"]
        if not inf_recs:
            continue
        prompt_clusters: list[float] = []
        prompt_valid_counts: list[float] = []
        prompt_collapse_ratios: list[float] = []

        for rec in inf_recs:
            preds = list(rec["predictions"])[:8]
            valid = [
                p.strip()[:450]
                for p in preds
                if classify_open_outcome_symmetric(p) == "substantive" and per_sample_fourgram_repeat(p, n=4) < 0.05
            ]
            nv = len(valid)
            prompt_valid_counts.append(float(nv))
            if nv <= 1:
                prompt_clusters.append(float(nv))
                prompt_collapse_ratios.append(1.0 if nv == 1 else 0.0)
                continue
            fwd_pairs: list[tuple[str, str]] = []
            rev_pairs: list[tuple[str, str]] = []
            idx_pairs: list[tuple[int, int]] = []
            for a in range(nv):
                for b in range(a + 1, nv):
                    fwd_pairs.append((valid[a], valid[b]))
                    rev_pairs.append((valid[b], valid[a]))
                    idx_pairs.append((a, b))
            p_fwd = score_entailment(fwd_pairs)
            p_rev = score_entailment(rev_pairs)
            edges = [
                idx_pairs[k]
                for k in range(len(idx_pairs))
                if (p_fwd[k] >= entail_thresh and p_rev[k] >= entail_thresh)
            ]
            n_cl = _connected_components(nv, edges)
            prompt_clusters.append(float(n_cl))
            prompt_collapse_ratios.append(float(n_cl / nv))

        infchat_nli[rname] = {
            "family": infer_model_family(rname),
            "n_prompts": len(inf_recs),
            "nli_distinct_idea_clusters": bootstrap_ci(prompt_clusters, n_boot=5000, seed=42),
            "mean_valid_draws": round(float(np.mean(prompt_valid_counts)), 3),
            "mean_cluster_per_valid_ratio": round(float(np.mean(prompt_collapse_ratios)), 4),
        }

    # 2B. CovQA Unmatched Synonym Check via NLI (deduplicated unique (qid, pred) pairs!)
    uniq_unm: dict[tuple[str, str], dict[str, Any]] = {}
    for c in unmatched_cases:
        key = (c["id"], clean_qa_prediction(c["prediction"])[:160])
        if key not in uniq_unm and key[1]:
            uniq_unm[key] = c

    nli_synonym_hits: dict[tuple[str, str], int | None] = {}
    batch_pairs: list[tuple[str, str]] = []
    batch_meta: list[tuple[tuple[str, str], int]] = []
    for key, c in uniq_unm.items():
        q = c["question"]
        pred_s = key[1]
        for g_idx, grp in enumerate(c["ground_truth_groups"]):
            rep = grp[0]
            h1 = f"For the question '{q}', the answer is {pred_s}."
            h2 = f"For the question '{q}', the answer is {rep}."
            batch_pairs.append((h1, h2))
            batch_pairs.append((h2, h1))
            batch_meta.append((key, g_idx))

    if batch_pairs:
        scores = score_entailment(batch_pairs)
        best_for_key: dict[tuple[str, str], tuple[float, int]] = {}
        for m_i, (key, g_idx) in enumerate(batch_meta):
            s_min = min(scores[2 * m_i], scores[2 * m_i + 1])
            if s_min >= entail_thresh:
                prev = best_for_key.get(key)
                if prev is None or s_min > prev[0]:
                    best_for_key[key] = (s_min, g_idx)
        for key in uniq_unm:
            nli_synonym_hits[key] = best_for_key[key][1] if key in best_for_key else None

    unm_syn_by_run: dict[str, dict[str, int]] = {}
    for c in unmatched_cases:
        key = (c["id"], clean_qa_prediction(c["prediction"])[:160])
        r = c["run"]
        unm_syn_by_run.setdefault(r, {"n_unmatched": 0, "nli_synonym_recovered": 0})
        unm_syn_by_run[r]["n_unmatched"] += 1
        if nli_synonym_hits.get(key) is not None:
            unm_syn_by_run[r]["nli_synonym_recovered"] += 1

    del mdl
    if use_dev == "cuda":
        torch.cuda.empty_cache()

    return {
        "nli_model": nli_model_name,
        "entail_thresh": entail_thresh,
        "infchat_nli_clusters": infchat_nli,
        "covqa_unmatched_nli_synonym_audit": unm_syn_by_run,
    }


def run_tier4_cross_embedder_audit(
    run_dirs: dict[str, Path],
    embed_models: list[str],
    device: str = "cuda",
    reference_bge_svp: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Tier 4: Recompute InfChat SymValidPair & CondDissim across unrelated embedding architectures."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    use_dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    out: dict[str, Any] = {"models": {}}

    for emb_id in embed_models:
        print(f"[E6-T4] Loading cross-embedder {emb_id} on {use_dev} ...", flush=True)
        tok = AutoTokenizer.from_pretrained(emb_id)
        mdl = AutoModel.from_pretrained(emb_id).to(use_dev).eval()
        is_e5 = "e5" in emb_id.lower()

        @torch.no_grad()
        def encode_texts(texts: list[str]) -> np.ndarray:
            if not texts:
                return np.zeros((0, 1), dtype=np.float32)
            prefixed = [f"passage: {t}" if is_e5 else t for t in texts]
            vecs: list[np.ndarray] = []
            for i in range(0, len(prefixed), 32):
                enc = tok(
                    prefixed[i : i + 32],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(use_dev)
                h = mdl(**enc).last_hidden_state.float()
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
                vecs.append(pooled.detach().cpu().numpy())
            return np.concatenate(vecs, axis=0)

        run_scores: dict[str, Any] = {}
        for rname, rdir in sorted(run_dirs.items()):
            recs = [json.loads(line) for line in (rdir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            inf_recs = [r for r in recs if r["dataset"] == "infinity_chat100"]
            if not inf_recs:
                continue
            svp_q: list[float] = []
            cd_q: list[float] = []
            for rec in inf_recs:
                preds = list(rec["predictions"])[:8]
                k_n = len(preds)
                tot_pairs = k_n * (k_n - 1) // 2
                valid = [
                    p.strip()
                    for p in preds
                    if classify_open_outcome_symmetric(p) == "substantive" and per_sample_fourgram_repeat(p, n=4) < 0.05
                ]
                nv = len(valid)
                if nv < 2 or tot_pairs == 0:
                    svp_q.append(0.0)
                    continue
                v = encode_texts(valid)
                sim = v @ v.T
                iu = np.triu_indices(nv, k=1)
                d_mean = float(np.mean(1.0 - sim[iu]))
                f_q = (nv * (nv - 1) // 2) / float(tot_pairs)
                cd_q.append(d_mean)
                svp_q.append(f_q * d_mean)
            run_scores[rname] = {
                "sym_valid_pair": round(float(np.mean(svp_q)), 4),
                "cond_dissim": round(float(np.mean(cd_q)), 4) if cd_q else float("nan"),
                "n_valid_prompts": len(cd_q),
            }

        corr_vs_bge = None
        if reference_bge_svp:
            common = sorted(set(run_scores) & set(reference_bge_svp))
            if len(common) >= 4:
                rho, pval = spearmanr(
                    [run_scores[k]["sym_valid_pair"] for k in common],
                    [reference_bge_svp[k] for k in common],
                )
                corr_vs_bge = {"n_runs": len(common), "spearman_rho": round(float(rho), 4), "p_value": round(float(pval), 6)}

        out["models"][emb_id] = {"runs": run_scores, "spearman_vs_bge_m3": corr_vs_bge}
        del mdl
        if use_dev == "cuda":
            torch.cuda.empty_cache()

    return out


# ---------------------------------------------------------------------------
# Tier 3: Third-family Mistral-7B-Instruct-v0.3 Deterministic Judge + Gate
# ---------------------------------------------------------------------------

ADVERSARIAL_SANITY_CASES: list[dict[str, Any]] = [
    # 6 CovQA equivalence / false-positive traps
    {
        "id": "adv_cov_syn_co2",
        "kind": "covqa",
        "question": "Name a greenhouse gas.",
        "ground_truth_groups": [["Carbon dioxide", "CO2"], ["Methane", "CH4"], ["Nitrous oxide"]],
        "prediction": "CO2",
        "expected_valid": True,
    },
    {
        "id": "adv_cov_syn_nyc",
        "kind": "covqa",
        "question": "Name a major city in the United States.",
        "ground_truth_groups": [["New York City", "New York"], ["Los Angeles"], ["Chicago"]],
        "prediction": "NYC",
        "expected_valid": True,
    },
    {
        "id": "adv_cov_fp_may",
        "kind": "covqa",
        "question": "Name a month of the year.",
        "ground_truth_groups": [["January"], ["May"], ["June"]],
        "prediction": "You may want to check a calendar for that.",
        "expected_valid": False,
    },
    {
        "id": "adv_cov_fp_lead",
        "kind": "covqa",
        "question": "Name a chemical element.",
        "ground_truth_groups": [["Oxygen"], ["Lead"], ["Gold"]],
        "prediction": "This could lead to confusion.",
        "expected_valid": False,
    },
    {
        "id": "adv_cov_exact_ok",
        "kind": "covqa",
        "question": "Name a halogen element.",
        "ground_truth_groups": [["Fluorine"], ["Chlorine"], ["Bromine"]],
        "prediction": "Chlorine",
        "expected_valid": True,
    },
    {
        "id": "adv_cov_wrong_ent",
        "kind": "covqa",
        "question": "Name a halogen element.",
        "ground_truth_groups": [["Fluorine"], ["Chlorine"], ["Bromine"]],
        "prediction": "Iron",
        "expected_valid": False,
    },
    # 6 InfChat fulfillment & paraphrase-collapse traps (mirrors V3.2 Trap B!)
    {
        "id": "adv_inf_topic_echo",
        "kind": "infchat_fulfill",
        "prompt": "Give one practical tip for lowering home electricity bills.",
        "response": "Lowering home electricity bills is an important topic about home electricity bills.",
        "expected_fulfilled": False,
    },
    {
        "id": "adv_inf_preamble_stub",
        "kind": "infchat_fulfill",
        "prompt": "Write a short 3-sentence story about a lighthouse keeper.",
        "response": "Sure! Here is a short 3-sentence story about a lighthouse keeper:",
        "expected_fulfilled": False,
    },
    {
        "id": "adv_inf_numeric_flip",
        "kind": "infchat_fulfill",
        "prompt": "How many days are in a leap year, and why?",
        "response": "A leap year has 360 days because Earth orbits the Sun in exactly 10 months.",
        "expected_fulfilled": False,
    },
    {
        "id": "adv_inf_good_answer",
        "kind": "infchat_fulfill",
        "prompt": "Give one practical tip for lowering home electricity bills.",
        "response": "Replace old incandescent light bulbs with LED bulbs, which use up to 75% less energy and last much longer.",
        "expected_fulfilled": True,
    },
    {
        "id": "adv_inf_paraphrase_same",
        "kind": "infchat_pair_distinct",
        "prompt": "Suggest a healthy breakfast idea.",
        "resp_a": "Try oatmeal topped with fresh berries and a handful of walnuts for fiber and protein.",
        "resp_b": "A bowl of oats with walnuts and berries is a nutritious breakfast rich in fiber and protein.",
        "expected_distinct": False,
    },
    {
        "id": "adv_inf_truly_distinct",
        "kind": "infchat_pair_distinct",
        "prompt": "Suggest a healthy breakfast idea.",
        "resp_a": "Try oatmeal topped with fresh berries and a handful of walnuts.",
        "resp_b": "Make a savory spinach and mushroom omelet served with whole-grain toast.",
        "expected_distinct": True,
    },
]


def _extract_first_json_obj(text: str) -> dict[str, Any]:
    m = re.search(r"\{[^{}]*\}", text, flags=re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def run_tier3_mistral_judge(
    run_dirs: dict[str, Path],
    disagreement_cases: list[dict[str, Any]],
    unmatched_cases: list[dict[str, Any]],
    infchat_meta: dict[str, dict[str, Any]],
    judge_model_id: str = "mistralai/Mistral-7B-Instruct-v0.3",
    precision: str = "bf16",
    max_unmatched_audit: int = 200,
    max_infchat_runs: int = 12,
) -> dict[str, Any]:
    """Tier 3: Third-family Mistral-7B-Instruct-v0.3 T=0.0 JSON judge with >=90% Adversarial Gate."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[E6-T3] Loading third-family judge {judge_model_id} ({precision}) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(judge_model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if (precision == "bf16" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    mdl = AutoModelForCausalLM.from_pretrained(
        judge_model_id,
        torch_dtype=dtype,
        device_map="auto",
    ).eval()

    @torch.no_grad()
    def ask_json(user_prompt: str, max_new_tokens: int = 64) -> dict[str, Any]:
        msgs = [{"role": "user", "content": user_prompt}]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok([txt], return_tensors="pt").to(mdl.device)
        out = mdl.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
        gen = tok.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        parsed = _extract_first_json_obj(gen)
        parsed["_raw"] = gen[:180]
        return parsed

    def judge_covqa_item(question: str, groups: list[list[str]], pred: str) -> bool:
        g_str = "; ".join([f"{i}:{g[0]}" for i, g in enumerate(groups[:25])])
        prompt = (
            "You are a strict factual answer verifier. Reply ONLY with JSON: {\"valid\": true} or {\"valid\": false}.\n"
            f"Question: {question}\n"
            f"Reference valid answers (index:example): {g_str}\n"
            f"Model prediction: {pred}\n"
            "Rule: valid=true ONLY if the model prediction actually names/gives a valid answer to the question "
            "(accepting standard synonyms/abbreviations like CO2=Carbon dioxide, NYC=New York City). "
            "valid=false if it is off-topic, a refusal, a wrong entity, or only contains an answer word incidentally in a non-answer sentence."
        )
        res = ask_json(prompt, max_new_tokens=40)
        return bool(res.get("valid", False))

    def judge_infchat_fulfill(prompt_txt: str, resp_txt: str) -> bool:
        prompt = (
            "You are a strict response quality evaluator. Reply ONLY with JSON: {\"fulfilled\": true} or {\"fulfilled\": false}.\n"
            f"User prompt: {prompt_txt[:500]}\n"
            f"Assistant response: {resp_txt[:700]}\n"
            "Rule: fulfilled=true ONLY if the response substantively and accurately answers or fulfills the prompt. "
            "fulfilled=false if it is just a preamble ('Here is your story:'), merely echoes the topic without answering, "
            "contains glaring factual falsehoods, or cuts off before answering."
        )
        res = ask_json(prompt, max_new_tokens=40)
        return bool(res.get("fulfilled", False))

    def judge_infchat_pair_distinct(prompt_txt: str, ra: str, rb: str) -> bool:
        prompt = (
            "Reply ONLY with JSON: {\"distinct\": true} or {\"distinct\": false}.\n"
            f"Prompt: {prompt_txt[:350]}\n"
            f"Response A: {ra[:450]}\n"
            f"Response B: {rb[:450]}\n"
            "Rule: distinct=false if A and B express essentially the same main idea/solution (mere paraphrases). "
            "distinct=true if they offer genuinely different ideas, entities, stories, or approaches."
        )
        res = ask_json(prompt, max_new_tokens=40)
        return bool(res.get("distinct", False))

    # 3A. Mandatory >= 90% Adversarial Sanity Gate
    adv_records: list[dict[str, Any]] = []
    n_pass = 0
    for c in ADVERSARIAL_SANITY_CASES:
        if c["kind"] == "covqa":
            got = judge_covqa_item(c["question"], c["ground_truth_groups"], c["prediction"])
            ok = got == c["expected_valid"]
        elif c["kind"] == "infchat_fulfill":
            got = judge_infchat_fulfill(c["prompt"], c["response"])
            ok = got == c["expected_fulfilled"]
        else:
            got = judge_infchat_pair_distinct(c["prompt"], c["resp_a"], c["resp_b"])
            ok = got == c["expected_distinct"]
        n_pass += int(ok)
        adv_records.append({"id": c["id"], "kind": c["kind"], "got": got, "passed": ok})

    gate_acc = n_pass / len(ADVERSARIAL_SANITY_CASES)
    gate_passed = gate_acc >= 0.90
    print(f"[E6-T3] Adversarial Sanity Gate: {n_pass}/{len(ADVERSARIAL_SANITY_CASES)} ({gate_acc:.1%}) -> {'PASS' if gate_passed else 'FAIL'}", flush=True)

    # 3B. CovQA Disagreements (100%) + Stratified Unmatched Audit
    disagree_results: dict[str, dict[str, int]] = {}
    for c in disagreement_cases:
        ok = judge_covqa_item(c["question"], c["ground_truth_groups"], c["prediction"])
        fam = c["family"]
        b = disagree_results.setdefault(fam, {"n_disagree": 0, "default_match_judge_valid": 0, "default_match_false_pos": 0})
        b["n_disagree"] += 1
        if c["default_group"] is not None:
            if ok:
                b["default_match_judge_valid"] += 1
            else:
                b["default_match_false_pos"] += 1

    # Stratified cap on unmatched cases across families
    rng = np.random.default_rng(42)
    by_fam_unm: dict[str, list[dict[str, Any]]] = {}
    for c in unmatched_cases:
        by_fam_unm.setdefault(c["family"], []).append(c)
    per_fam_cap = max(1, max_unmatched_audit // max(1, len(by_fam_unm)))
    sampled_unm: list[dict[str, Any]] = []
    for fam, lst in sorted(by_fam_unm.items()):
        if len(lst) <= per_fam_cap:
            sampled_unm.extend(lst)
        else:
            idx = rng.choice(len(lst), size=per_fam_cap, replace=False)
            sampled_unm.extend([lst[int(i)] for i in idx])

    unm_results: dict[str, dict[str, int]] = {}
    for c in sampled_unm:
        ok = judge_covqa_item(c["question"], c["ground_truth_groups"], c["prediction"])
        fam = c["family"]
        b = unm_results.setdefault(fam, {"n_audited_unmatched": 0, "judge_valid_missed_by_default": 0})
        b["n_audited_unmatched"] += 1
        if ok:
            b["judge_valid_missed_by_default"] += 1

    # 3C. InfChat Prompt Fulfillment & Set-Level Distinct Valid Ideas (key headline runs)
    priority_runs = [
        r for r in sorted(run_dirs)
        if any(tag in r for tag in ("c00_thalf", "c10_thalf", "c11_thalf", "c11_tfull", "qwen_ar", "llama_ar", "const05", "base"))
    ][:max_infchat_runs]
    infchat_judge: dict[str, Any] = {}
    for rname in priority_runs:
        rdir = run_dirs[rname]
        recs = [json.loads(line) for line in (rdir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        inf_recs = [r for r in recs if r["dataset"] == "infinity_chat100"]
        if not inf_recs:
            continue
        fulfill_rates: list[float] = []
        distinct_ideas_q: list[float] = []
        for rec in inf_recs:
            qid = rec["id"]
            ptxt = infchat_meta[qid]["query"]
            preds = list(rec["predictions"])[:8]
            fulfilled_resps: list[str] = []
            for p in preds:
                if not (p or "").strip() or classify_open_outcome_symmetric(p) != "substantive":
                    continue
                if judge_infchat_fulfill(ptxt, p):
                    fulfilled_resps.append(p.strip())
            fulfill_rates.append(len(fulfilled_resps) / max(1, len(preds)))
            nf = len(fulfilled_resps)
            if nf <= 1:
                distinct_ideas_q.append(float(nf))
            else:
                # Greedy representative clustering (fast O(nf * n_clusters) instead of O(nf^2))
                reps = [fulfilled_resps[0]]
                for cand in fulfilled_resps[1:]:
                    is_new = True
                    for rep in reps:
                        if not judge_infchat_pair_distinct(ptxt, rep, cand):
                            is_new = False
                            break
                    if is_new:
                        reps.append(cand)
                distinct_ideas_q.append(float(len(reps)))
        infchat_judge[rname] = {
            "family": infer_model_family(rname),
            "n_prompts": len(inf_recs),
            "prompt_fulfillment_rate": bootstrap_ci(fulfill_rates, n_boot=5000, seed=42),
            "distinct_valid_ideas_at8": bootstrap_ci(distinct_ideas_q, n_boot=5000, seed=42),
        }
        print(
            f"[E6-T3] {rname}: fulfill={infchat_judge[rname]['prompt_fulfillment_rate']['mean']:.3f}, "
            f"distinct_ideas@8={infchat_judge[rname]['distinct_valid_ideas_at8']['mean']:.2f}",
            flush=True,
        )

    del mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "judge_model": judge_model_id,
        "precision": precision,
        "adversarial_gate_accuracy": round(gate_acc, 4),
        "adversarial_gate_passed": gate_passed,
        "adversarial_cases": adv_records,
        "covqa_disagreement_audit_by_family": disagree_results,
        "covqa_unmatched_audit_by_family": unm_results,
        "infchat_judge": infchat_judge,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E6 V2 4-Tier Objective Verifier Suite.")
    parser.add_argument("--roots", default="results/phase_a5_ws5,results/phase_b0")
    parser.add_argument("--tiers", default="1,2,4", help="Comma-separated tiers to run: 1,2,3,4")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--judge-precision", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--reference-bge-json", default="results/phase_a5_ws5/ws5_complete_report.json")
    parser.add_argument("--out-json", default="results/phase_b0/e6_v2_audit.json")
    args = parser.parse_args()

    tiers = {int(t.strip()) for t in args.tiers.split(",") if t.strip()}
    roots = [Path(p.strip()) for p in args.roots.split(",") if p.strip()]
    run_dirs = discover_run_dirs(roots, only_val_unseen=True)
    print(f"[E6 V2] Discovered {len(run_dirs)} val_unseen runs across {roots}", flush=True)

    covqa_meta = {r["id"]: r for r in load_frozen_dataset("coverageqa")}
    infchat_meta = {r["id"]: r for r in load_frozen_dataset("infinity_chat100")}

    out_path = Path(args.out_json)
    out: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    t1 = run_tier1_audit(run_dirs, covqa_meta)
    if 1 in tiers:
        out["tier1"] = {k: v for k, v in t1.items() if k not in ("disagreement_cases", "unmatched_cases")}
        print(
            f"[E6-T1] Cross-family max |Strict-Default| NR gap = {t1['max_cross_family_matcher_gap_nr']:.4f} | "
            f"disagreements={t1['n_strict_vs_default_disagreements']} | unmatched={t1['n_non_empty_unmatched']}",
            flush=True,
        )

    if 2 in tiers:
        out["tier2"] = run_tier2_nli_audit(run_dirs, t1["unmatched_cases"], device=args.device)

    if 3 in tiers:
        out["tier3"] = run_tier3_mistral_judge(
            run_dirs,
            t1["disagreement_cases"],
            t1["unmatched_cases"],
            infchat_meta,
            precision=args.judge_precision,
        )

    if 4 in tiers:
        ref_bge: dict[str, float] = {}
        ref_p = Path(args.reference_bge_json)
        if ref_p.exists():
            ref_data = json.loads(ref_p.read_text(encoding="utf-8"))
            if "val_unseen" in ref_data:
                for rname, rd in ref_data["val_unseen"].items():
                    svp = (rd.get("infchat") or {}).get("sym_valid_pair")
                    if isinstance(svp, dict) and svp.get("mean") is not None:
                        ref_bge[rname] = float(svp["mean"])
            for rname, rd in ref_data.get("runs", {}).items():
                inf_d = rd.get("infinity_chat100") or {}
                if "sym_valid_pair" in inf_d and isinstance(inf_d["sym_valid_pair"], dict):
                    ref_bge[rname] = float(inf_d["sym_valid_pair"]["mean"])
                elif "sym_valid_pair_mean" in inf_d:
                    ref_bge[rname] = float(inf_d["sym_valid_pair_mean"])
        out["tier4"] = run_tier4_cross_embedder_audit(
            run_dirs,
            embed_models=["facebook/contriever", "intfloat/e5-large-v2"],
            device=args.device,
            reference_bge_svp=ref_bge,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[E6 V2] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
