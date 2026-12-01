"""Generate comprehensive Phase A final statistics, Wave A3 qualitative taxonomy, and 6 publication figures (CPU-only)."""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_utils import load_frozen_dataset
from src.metrics.diversity import BGEEmbedder, compute_distinct_n, vendi_score
from src.metrics.knowledge import (
    classify_open_outcome,
    compute_coverageqa_metrics,
    compute_popqa_metrics,
    is_refusal,
    normalize_text,
)
from src.metrics.stats import bootstrap_ci, bootstrap_ratio_ci, holm_bonferroni, paired_permutation_test
from src.metrics.trajectory import mask_tau_active_pre_eos

R5_DIR = ROOT / "results" / "r5_pilot"
PA_R5_DIR = ROOT / "results" / "phase_a_r5"
FM3_DIR = ROOT / "results" / "phase_a_fm3_nf4"
PROBE_DIR = ROOT / "results" / "deep_probes_t4"
DIAG_DIR = ROOT / "results" / "deep_diagnostics"
FIG_DIR = DIAG_DIR / "figures"
DOCS_FIG_DIR = ROOT / "docs" / "figures_phase_a"

RUN_DIR_MAP: dict[str, Path] = {
    "dream_base_entropy": R5_DIR / "dream_base_entropy",
    "dream_inst_entropy": R5_DIR / "dream_inst_entropy",
    "qwen_base_ar": R5_DIR / "qwen_base_ar",
    "qwen_inst_ar": R5_DIR / "qwen_inst_ar",
    "dream_inst_popqa_s32": R5_DIR / "dream_inst_popqa_s32",
    "dream_inst_popqa_s16": R5_DIR / "dream_inst_popqa_s16",
    "fm4_dream_inst_entropy": R5_DIR / "fm4_dream_inst_entropy",
    "fm4_dream_inst_origin": R5_DIR / "fm4_dream_inst_origin",
    "fm4_dream_inst_maskgit_plus": R5_DIR / "fm4_dream_inst_maskgit_plus",
    "fm4_dream_inst_topk_margin": R5_DIR / "fm4_dream_inst_topk_margin",
    "fm4_dream_inst_semi_ar_b32": PA_R5_DIR / "fm4_dream_inst_semi_ar_b32",
    "dream_inst_open_fewshot": PA_R5_DIR / "dream_inst_open_fewshot",
    "qwen_inst_open_fewshot": PA_R5_DIR / "qwen_inst_open_fewshot",
    "qwen_inst_ar_t08": PA_R5_DIR / "qwen_inst_ar_t08",
    "qwen_inst_ar_t10": PA_R5_DIR / "qwen_inst_ar_t10",
    "llada_base_entropy": PA_R5_DIR / "llada_base_entropy",
    "llada_inst_entropy": PA_R5_DIR / "llada_inst_entropy",
    "llada_inst_semi_ar": PA_R5_DIR / "llada_inst_semi_ar",
    "llada_inst_open_fewshot": PA_R5_DIR / "llada_inst_open_fewshot",
    "llama_base_ar": PA_R5_DIR / "llama_base_ar",
    "llama_inst_ar": PA_R5_DIR / "llama_inst_ar",
    "llama_inst_open_fewshot": PA_R5_DIR / "llama_inst_open_fewshot",
    "llama_inst_ar_t08": PA_R5_DIR / "llama_inst_ar_t08",
    "llama_inst_ar_t10": PA_R5_DIR / "llama_inst_ar_t10",
    "llada_inst_popqa_s32": PA_R5_DIR / "llada_inst_popqa_s32",
    "llada_inst_popqa_s16": PA_R5_DIR / "llada_inst_popqa_s16",
    "fm4_llada_inst_entropy": PA_R5_DIR / "fm4_llada_inst_entropy",
    "fm4_llada_inst_origin": PA_R5_DIR / "fm4_llada_inst_origin",
    "fm4_llada_inst_maskgit_plus": PA_R5_DIR / "fm4_llada_inst_maskgit_plus",
    "fm4_llada_inst_topk_margin": PA_R5_DIR / "fm4_llada_inst_topk_margin",
    "fm4_llada_inst_semi_ar_b32": PA_R5_DIR / "fm4_llada_inst_semi_ar_b32",
    "dream_inst_popqa_full_s64": FM3_DIR / "dream_inst_popqa_full_s64",
    "dream_inst_popqa_full_s32": FM3_DIR / "dream_inst_popqa_full_s32",
    "dream_inst_popqa_full_s16": FM3_DIR / "dream_inst_popqa_full_s16",
    "llada_inst_popqa_full_s64": FM3_DIR / "llada_inst_popqa_full_s64",
    "llada_inst_popqa_full_s32": FM3_DIR / "llada_inst_popqa_full_s32",
    "llada_inst_popqa_full_s16": FM3_DIR / "llada_inst_popqa_full_s16",
}


def load_preds(run_dir: Path) -> dict[str, dict[str, Any]]:
    p = run_dir / "predictions.jsonl"
    if not p.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            out[rec["id"]] = rec
    return out


def compute_repetition_diagnostics(run_dir: Path) -> dict[str, float]:
    """Measure secondary repetition/looping when EOS is suppressed on InfChat."""
    rows = [r for r in load_preds(run_dir).values() if r.get("dataset") == "infinity_chat100"]
    if not rows:
        return {}
    d2_vals: list[float] = []
    fourgram_rep_rates: list[float] = []
    uniq_k_ratios: list[float] = []
    word_lens: list[float] = []
    for r in rows:
        preds = r["predictions"]
        d2_vals.append(compute_distinct_n(preds, n=2))
        uniq_k_ratios.append(len(set(preds)) / max(1, len(preds)))
        for p in preds:
            words = p.lower().split()
            word_lens.append(float(len(words)))
            if len(words) >= 8:
                grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
                fourgram_rep_rates.append(1.0 - (len(set(grams)) / len(grams)))
    return {
        "n_questions": len(rows),
        "mean_distinct_2": float(np.mean(d2_vals)),
        "mean_4gram_repeat_frac": float(np.mean(fourgram_rep_rates)) if fourgram_rep_rates else 0.0,
        "mean_unique_over_k": float(np.mean(uniq_k_ratios)),
        "mean_words": float(np.mean(word_lens)) if word_lens else 0.0,
    }


def classify_popqa_failure(pred: str, golds: list[str]) -> str:
    """Classify an incorrect PopQA prediction into causal failure subtypes."""
    cleaned = pred.replace("\u200b", "").strip()
    if not cleaned or len(cleaned.split()) == 0:
        return "empty_or_junk"
    if is_refusal(cleaned):
        return "refusal"
    p_norm = normalize_text(cleaned)
    if not p_norm:
        return "empty_or_junk"
    for g in golds:
        g_norm = normalize_text(g)
        if not g_norm:
            continue
        # Subword prefix/fragmentation: prediction is a short prefix or shares >=3 leading chars of a longer gold entity
        if len(p_norm) >= 2 and len(g_norm) > len(p_norm) and g_norm.startswith(p_norm):
            return "subword_prefix_truncation"
        if len(g_norm) >= 5 and len(p_norm) >= 4 and p_norm[:3] == g_norm[:3] and len(p_norm) <= len(g_norm) + 2:
            return "subword_morph_fracture"
    return "plausible_entity_swap"


def compute_wave_a3_taxonomy(ds_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Programmatic qualitative taxonomy on PopQA Full (200q) and InfChat dossier."""
    out: dict[str, Any] = {"popqa_full_error_taxonomy": {}, "infchat_probe1_vs_baseline": {}, "dossier_examples": {}}

    for mkey, s64_name, s16_name in [
        ("dream", "dream_inst_popqa_full_s64", "dream_inst_popqa_full_s16"),
        ("llada", "llada_inst_popqa_full_s64", "llada_inst_popqa_full_s16"),
    ]:
        p64 = load_preds(RUN_DIR_MAP[s64_name])
        p16 = load_preds(RUN_DIR_MAP[s16_name])
        res_m: dict[str, Any] = {}
        for tag, pmap in [("T64", p64), ("T16", p16)]:
            c_all: Counter[str] = Counter()
            c_tail: Counter[str] = Counter()
            n_wrong_all = 0
            n_wrong_tail = 0
            for qid, rec in sorted(pmap.items()):
                gt = ds_index[qid]
                for pred in rec["predictions"]:
                    if compute_popqa_metrics([pred], gt["possible_answers"])["acc"] == 0.0:
                        cat = classify_popqa_failure(pred, gt["possible_answers"])
                        c_all[cat] += 1
                        n_wrong_all += 1
                        if gt["stratum"] == "tail":
                            c_tail[cat] += 1
                            n_wrong_tail += 1
            res_m[tag] = {
                "n_wrong_all": n_wrong_all,
                "all_counts": dict(c_all),
                "all_rates": {k: v / max(1, n_wrong_all) for k, v in c_all.items()},
                "n_wrong_tail": n_wrong_tail,
                "tail_counts": dict(c_tail),
                "tail_rates": {k: v / max(1, n_wrong_tail) for k, v in c_tail.items()},
            }
        out["popqa_full_error_taxonomy"][mkey] = res_m

    rep_targets = [
        ("fm4_dream_maskgit+", R5_DIR / "fm4_dream_inst_maskgit_plus"),
        ("probe1_dream_maskgit_eos35", PROBE_DIR / "probe1_dream_maskgit_eos35"),
        ("probe1_dream_maskgit_eos70", PROBE_DIR / "probe1_dream_maskgit_eos70"),
        ("fm4_dream_entropy", R5_DIR / "fm4_dream_inst_entropy"),
        ("fm4_llada_entropy", PA_R5_DIR / "fm4_llada_inst_entropy"),
        ("probe1_llada_entropy_eos35", PROBE_DIR / "probe1_llada_entropy_eos35"),
        ("fm4_llada_maskgit+", PA_R5_DIR / "fm4_llada_inst_maskgit_plus"),
        ("probe1_llada_maskgit_eos35", PROBE_DIR / "probe1_llada_maskgit_eos35"),
    ]
    if (PROBE_DIR / "probe3_llada_entropy_algtemp10" / "run_meta.json").exists():
        rep_targets.append(("probe3_llada_entropy_algtemp10", PROBE_DIR / "probe3_llada_entropy_algtemp10"))

    for lbl, rdir in rep_targets:
        if (rdir / "run_meta.json").exists() or (lbl.startswith("fm4_") and (rdir / "predictions.jsonl").exists()):
            out["infchat_probe1_vs_baseline"][lbl] = compute_repetition_diagnostics(rdir)

    dossier_p = DIAG_DIR / "wave_a3_qualitative_dossier.json"
    if dossier_p.exists():
        dos = json.loads(dossier_p.read_text(encoding="utf-8"))
        out["dossier_examples"] = {
            "n_infchat": sum(1 for x in dos if x.get("dataset") == "infinity_chat100"),
            "n_popqa_regressions": sum(1 for x in dos if "dream_t64_acc" in x),
            "popqa_top_regressions": [x for x in dos if "dream_t64_acc" in x][:8],
            "infchat_samples": [x for x in dos if x.get("dataset") == "infinity_chat100"][:5],
        }
    return out


def compute_paired_vs05_and_probe_contrasts(ds_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute paired permutation + Holm-Bonferroni contrasts on CPU using BGE-M3."""
    embedder = BGEEmbedder("BAAI/bge-m3", device="cpu")
    vs_cache: dict[str, dict[str, float]] = {}

    def get_inf_vs05(run_key: str, run_dir: Path) -> dict[str, float]:
        if run_key in vs_cache:
            return vs_cache[run_key]
        preds = load_preds(run_dir)
        out: dict[str, float] = {}
        for qid, rec in sorted(preds.items()):
            if rec.get("dataset") == "infinity_chat100":
                embs = embedder.encode(rec["predictions"], batch_size=8, max_length=256)
                out[qid] = vendi_score(embs, q=0.5)
        vs_cache[run_key] = out
        return out

    # Family 1: Twin Base->Inst & Prompt-Control VS_0.5 contrasts
    vs_pairs = [
        ("Dream Base -> Inst (chat)", "dream_base_entropy", RUN_DIR_MAP["dream_base_entropy"], "dream_inst_entropy", RUN_DIR_MAP["dream_inst_entropy"]),
        ("Dream Base -> Inst (fewshot)", "dream_base_entropy", RUN_DIR_MAP["dream_base_entropy"], "dream_inst_open_fewshot", RUN_DIR_MAP["dream_inst_open_fewshot"]),
        ("Qwen Base -> Inst (chat)", "qwen_base_ar", RUN_DIR_MAP["qwen_base_ar"], "qwen_inst_ar", RUN_DIR_MAP["qwen_inst_ar"]),
        ("Qwen Base -> Inst (fewshot)", "qwen_base_ar", RUN_DIR_MAP["qwen_base_ar"], "qwen_inst_open_fewshot", RUN_DIR_MAP["qwen_inst_open_fewshot"]),
        ("Dream-Inst vs Qwen-Inst (chat)", "qwen_inst_ar", RUN_DIR_MAP["qwen_inst_ar"], "dream_inst_entropy", RUN_DIR_MAP["dream_inst_entropy"]),
        ("Dream-Inst vs Qwen-Inst (fewshot)", "qwen_inst_open_fewshot", RUN_DIR_MAP["qwen_inst_open_fewshot"], "dream_inst_open_fewshot", RUN_DIR_MAP["dream_inst_open_fewshot"]),
        ("Dream-Inst vs Qwen-Inst T=1.0", "qwen_inst_ar_t10", RUN_DIR_MAP["qwen_inst_ar_t10"], "dream_inst_entropy", RUN_DIR_MAP["dream_inst_entropy"]),
        ("LLaDA Base -> Inst (global entropy)", "llada_base_entropy", RUN_DIR_MAP["llada_base_entropy"], "llada_inst_entropy", RUN_DIR_MAP["llada_inst_entropy"]),
        ("LLaDA Base -> Inst (semi_ar_b32)", "llada_base_entropy", RUN_DIR_MAP["llada_base_entropy"], "llada_inst_semi_ar", RUN_DIR_MAP["llada_inst_semi_ar"]),
        ("LLaDA Base -> Inst (fewshot)", "llada_base_entropy", RUN_DIR_MAP["llada_base_entropy"], "llada_inst_open_fewshot", RUN_DIR_MAP["llada_inst_open_fewshot"]),
        ("Llama Base -> Inst (chat)", "llama_base_ar", RUN_DIR_MAP["llama_base_ar"], "llama_inst_ar", RUN_DIR_MAP["llama_inst_ar"]),
        ("Llama Base -> Inst (fewshot)", "llama_base_ar", RUN_DIR_MAP["llama_base_ar"], "llama_inst_open_fewshot", RUN_DIR_MAP["llama_inst_open_fewshot"]),
        ("LLaDA-Inst semi_ar vs Llama-Inst (chat)", "llama_inst_ar", RUN_DIR_MAP["llama_inst_ar"], "llada_inst_semi_ar", RUN_DIR_MAP["llada_inst_semi_ar"]),
    ]

    twin_vs_results: list[dict[str, Any]] = []
    for label, ka, da, kb, db in vs_pairs:
        ma = get_inf_vs05(ka, da)
        mb = get_inf_vs05(kb, db)
        shared = sorted(set(ma) & set(mb))
        pt = paired_permutation_test([ma[q] for q in shared], [mb[q] for q in shared], n_perm=10000)
        twin_vs_results.append({"label": label, "a": ka, "b": kb, **pt})

    adj_twin = holm_bonferroni([r["p_value"] for r in twin_vs_results])
    for r, ph in zip(twin_vs_results, adj_twin):
        r["p_holm"] = ph

    # Family 2: FM-4 & Probe 1 / Probe 3 paired VS_0.5 contrasts on fm4_30
    fm4_pairs = [
        ("Dream FM-4: maskgit+ vs entropy", "fm4_dream_inst_entropy", RUN_DIR_MAP["fm4_dream_inst_entropy"], "fm4_dream_inst_maskgit_plus", RUN_DIR_MAP["fm4_dream_inst_maskgit_plus"]),
        ("Dream FM-4: semi_ar_b32 vs entropy", "fm4_dream_inst_entropy", RUN_DIR_MAP["fm4_dream_inst_entropy"], "fm4_dream_inst_semi_ar_b32", RUN_DIR_MAP["fm4_dream_inst_semi_ar_b32"]),
        ("Dream Probe1 eos35 vs maskgit+", "fm4_dream_inst_maskgit_plus", RUN_DIR_MAP["fm4_dream_inst_maskgit_plus"], "probe1_dream_maskgit_eos35", PROBE_DIR / "probe1_dream_maskgit_eos35"),
        ("Dream Probe1 eos35 vs entropy", "fm4_dream_inst_entropy", RUN_DIR_MAP["fm4_dream_inst_entropy"], "probe1_dream_maskgit_eos35", PROBE_DIR / "probe1_dream_maskgit_eos35"),
        ("LLaDA FM-4: origin vs entropy", "fm4_llada_inst_entropy", RUN_DIR_MAP["fm4_llada_inst_entropy"], "fm4_llada_inst_origin", RUN_DIR_MAP["fm4_llada_inst_origin"]),
        ("LLaDA FM-4: maskgit+ vs entropy", "fm4_llada_inst_entropy", RUN_DIR_MAP["fm4_llada_inst_entropy"], "fm4_llada_inst_maskgit_plus", RUN_DIR_MAP["fm4_llada_inst_maskgit_plus"]),
        ("LLaDA Probe1 eos35 vs entropy", "fm4_llada_inst_entropy", RUN_DIR_MAP["fm4_llada_inst_entropy"], "probe1_llada_entropy_eos35", PROBE_DIR / "probe1_llada_entropy_eos35"),
        ("LLaDA Probe1 maskgit eos35 vs maskgit+", "fm4_llada_inst_maskgit_plus", RUN_DIR_MAP["fm4_llada_inst_maskgit_plus"], "probe1_llada_maskgit_eos35", PROBE_DIR / "probe1_llada_maskgit_eos35"),
    ]
    if (PROBE_DIR / "probe3_llada_entropy_algtemp10" / "run_meta.json").exists():
        fm4_pairs.append(
            ("LLaDA Probe3 alg_temp=1.0 vs entropy", "fm4_llada_inst_entropy", RUN_DIR_MAP["fm4_llada_inst_entropy"], "probe3_llada_entropy_algtemp10", PROBE_DIR / "probe3_llada_entropy_algtemp10")
        )
        fm4_pairs.append(
            ("LLaDA Probe3 alg_temp=1.0 vs origin", "fm4_llada_inst_origin", RUN_DIR_MAP["fm4_llada_inst_origin"], "probe3_llada_entropy_algtemp10", PROBE_DIR / "probe3_llada_entropy_algtemp10")
        )

    fm4_vs_results: list[dict[str, Any]] = []
    for label, ka, da, kb, db in fm4_pairs:
        ma = get_inf_vs05(ka, da)
        mb = get_inf_vs05(kb, db)
        shared = sorted(set(ma) & set(mb))
        pt = paired_permutation_test([ma[q] for q in shared], [mb[q] for q in shared], n_perm=10000)
        fm4_vs_results.append({"label": label, "a": ka, "b": kb, **pt})
    adj_fm4 = holm_bonferroni([r["p_value"] for r in fm4_vs_results])
    for r, ph in zip(fm4_vs_results, adj_fm4):
        r["p_holm"] = ph

    embedder.unload()

    # Probe 4 (LLaDA Semi-AR PopQA pilot T64 vs T16) if available
    probe4_stats: dict[str, Any] | None = None
    p4_dir = PROBE_DIR / "probe4_llada_semi_ar_popqa_s16"
    if (p4_dir / "predictions.jsonl").exists() and (p4_dir / "run_meta.json").exists():
        p64 = load_preds(RUN_DIR_MAP["llada_inst_semi_ar"])
        p16 = load_preds(p4_dir)
        shared = sorted(q for q in (set(p64) & set(p16)) if ds_index[q]["dataset"] == "popqa_stratified")
        h_ids = [q for q in shared if ds_index[q]["stratum"] == "head"]
        t_ids = [q for q in shared if ds_index[q]["stratum"] == "tail"]
        hb = [compute_popqa_metrics(p64[q]["predictions"], ds_index[q]["possible_answers"])["acc"] for q in h_ids]
        hv = [compute_popqa_metrics(p16[q]["predictions"], ds_index[q]["possible_answers"])["acc"] for q in h_ids]
        tb = [compute_popqa_metrics(p64[q]["predictions"], ds_index[q]["possible_answers"])["acc"] for q in t_ids]
        tv = [compute_popqa_metrics(p16[q]["predictions"], ds_index[q]["possible_answers"])["acc"] for q in t_ids]
        lem64_w = [lr["delta_c"] for q in shared for lr in p64[q].get("lem_records", []) if not lr["is_correct"]]
        lem16_w = [lr["delta_c"] for q in shared for lr in p16[q].get("lem_records", []) if not lr["is_correct"]]
        lem64_r = [lr["delta_c"] for q in shared for lr in p64[q].get("lem_records", []) if lr["is_correct"]]
        lem16_r = [lr["delta_c"] for q in shared for lr in p16[q].get("lem_records", []) if lr["is_correct"]]
        probe4_stats = {
            "n_head": len(h_ids),
            "n_tail": len(t_ids),
            "head_64": float(np.mean(hb)),
            "head_16": float(np.mean(hv)),
            "tail_64": float(np.mean(tb)),
            "tail_16": float(np.mean(tv)),
            "head_test": paired_permutation_test(hb, hv, n_perm=10000),
            "tail_test": paired_permutation_test(tb, tv, n_perm=10000),
            "r_thr": bootstrap_ratio_ci(tv, tb, hv, hb, n_boot=10000),
            "lem_t64_wrong": bootstrap_ci(lem64_w, n_boot=5000),
            "lem_t16_wrong": bootstrap_ci(lem16_w, n_boot=5000),
            "lem_t64_right": bootstrap_ci(lem64_r, n_boot=5000),
            "lem_t16_right": bootstrap_ci(lem16_r, n_boot=5000),
        }

    return {
        "twin_infchat_vs05_contrasts": twin_vs_results,
        "fm4_and_probes_vs05_contrasts": fm4_vs_results,
        "probe4_llada_semi_ar_popqa_s16": probe4_stats,
    }


def make_figures(
    r5_runs: dict[str, dict[str, Any]],
    fm3_runs: dict[str, dict[str, Any]],
    probe_runs: dict[str, dict[str, Any]],
    deep_cpu: dict[str, Any],
    final_stats: dict[str, Any],
) -> list[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    saved: list[str] = []

    # ------------------------------------------------------------------
    # Fig 1: Twin-Architecture Base->Instruct + AR Temp Sweep + Prompt Control
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel (a): CoverageQA NormRecall@8 (Base -> Inst -> AR Temp Sweep)
    pair1_lbls = ["Dream\nBase", "Dream\nInst", "Qwen\nBase", "Qwen\nInst(0.6)", "Qwen\nT=0.8", "Qwen\nT=1.0"]
    pair1_keys = ["dream_base_entropy", "dream_inst_entropy", "qwen_base_ar", "qwen_inst_ar", "qwen_inst_ar_t08", "qwen_inst_ar_t10"]
    pair2_lbls = ["LLaDA\nBase", "LLaDA\nSemi-AR", "LLaDA\nGlobal", "Llama\nBase", "Llama\nInst(0.6)", "Llama\nT=0.8", "Llama\nT=1.0"]
    pair2_keys = ["llada_base_entropy", "llada_inst_semi_ar", "llada_inst_entropy", "llama_base_ar", "llama_inst_ar", "llama_inst_ar_t08", "llama_inst_ar_t10"]

    all_lbls = pair1_lbls + pair2_lbls
    all_keys = pair1_keys + pair2_keys
    cols = (
        ["#4C78A8", "#1F4E78", "#F58518", "#B84A00", "#E45756", "#9D2B2B"]
        + ["#54A24B", "#2F6B29", "#72B7B2", "#B279A2", "#7A4971", "#9C755F", "#6B4E3D"]
    )
    x = np.arange(len(all_keys))
    vals = [r5_runs[k]["coverageqa"]["normalized_recall"]["mean"] for k in all_keys]
    errs = [
        [r5_runs[k]["coverageqa"]["normalized_recall"]["mean"] - r5_runs[k]["coverageqa"]["normalized_recall"]["ci_low"] for k in all_keys],
        [r5_runs[k]["coverageqa"]["normalized_recall"]["ci_high"] - r5_runs[k]["coverageqa"]["normalized_recall"]["mean"] for k in all_keys],
    ]
    axes[0].bar(x, vals, yerr=errs, capsize=2.5, color=cols, alpha=0.9)
    axes[0].axvline(5.5, color="#888888", linestyle="--", linewidth=1)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(all_lbls, fontsize=7.2)
    axes[0].set_ylabel("CoverageQA NormRecall@8")
    axes[0].set_title("(a) Knowledge Coverage Retention & AR Temp Sweep")
    axes[0].grid(True, axis="y", alpha=0.25)

    # Panel (b): InfChat VS_0.5 across chat_template vs unified_fewshot
    groups = [
        ("Dream", "dream_base_entropy", "dream_inst_entropy", "dream_inst_open_fewshot", "#1F4E78"),
        ("Qwen", "qwen_base_ar", "qwen_inst_ar", "qwen_inst_open_fewshot", "#B84A00"),
        ("LLaDA\n(global)", "llada_base_entropy", "llada_inst_entropy", "llada_inst_open_fewshot", "#2F6B29"),
        ("Llama-3.1", "llama_base_ar", "llama_inst_ar", "llama_inst_open_fewshot", "#7A4971"),
    ]
    xg = np.arange(len(groups))
    w = 0.25
    b_vals = [r5_runs[g[1]]["infinity_chat"]["vs_0.5"]["mean"] for g in groups]
    c_vals = [r5_runs[g[2]]["infinity_chat"]["vs_0.5"]["mean"] for g in groups]
    f_vals = [r5_runs[g[3]]["infinity_chat"]["vs_0.5"]["mean"] for g in groups]
    axes[1].bar(xg - w, b_vals, width=w, color="#6BAED6", label="Base (unified_fewshot)")
    axes[1].bar(xg, c_vals, width=w, color="#2171B5", label="Instruct (chat_template)")
    axes[1].bar(xg + w, f_vals, width=w, color="#FD8D3C", label="Instruct (unified_fewshot)")
    for i, (bv, cv, fv) in enumerate(zip(b_vals, c_vals, f_vals)):
        axes[1].text(i - w, bv + 0.08, f"{bv:.2f}", ha="center", fontsize=7.2)
        axes[1].text(i, cv + 0.08, f"{cv:.2f}", ha="center", fontsize=7.2)
        axes[1].text(i + w, fv + 0.08, f"{fv:.2f}", ha="center", fontsize=7.2)
    axes[1].set_xticks(xg)
    axes[1].set_xticklabels([g[0] for g in groups], fontsize=8.5)
    axes[1].set_ylim(0, 5.2)
    axes[1].set_ylabel("Vendi Score VS_0.5 (InfChat)")
    axes[1].set_title("(b) Prompt-Controlled Diversity (Chat vs Fewshot)")
    axes[1].legend(fontsize=7.5, loc="upper right")
    axes[1].grid(True, axis="y", alpha=0.25)

    # Panel (c): Diversity-Fluency Tradeoff (Dream/LLaDA vs AR Temp Sweep)
    ar_qwen = [("Qwen T=0.6", "qwen_inst_ar"), ("Qwen T=0.8", "qwen_inst_ar_t08"), ("Qwen T=1.0", "qwen_inst_ar_t10")]
    ar_llama = [("Llama T=0.6", "llama_inst_ar"), ("Llama T=0.8", "llama_inst_ar_t08"), ("Llama T=1.0", "llama_inst_ar_t10")]
    for pts, col, mk, lbl in [
        (ar_qwen, "#D95F02", "o", "Qwen-Inst Temp Sweep"),
        (ar_llama, "#7570B3", "s", "Llama-Inst Temp Sweep"),
    ]:
        xs = [r5_runs[k]["infinity_chat"]["geomean_ppl"]["mean"] for _, k in pts]
        ys = [r5_runs[k]["infinity_chat"]["vs_0.5"]["mean"] for _, k in pts]
        axes[2].plot(xs, ys, marker=mk, linewidth=2, color=col, label=lbl)
        for (txt, _), px, py in zip(pts, xs, ys):
            axes[2].annotate(txt.split()[-1], (px, py), xytext=(4, 4), textcoords="offset points", fontsize=7.5, color=col)
    for k, lbl, col, mk in [
        ("dream_inst_entropy", "Dream-Inst (entropy)", "#1F4E78", "*"),
        ("llada_inst_semi_ar", "LLaDA-Inst (Semi-AR B=32)", "#2CA02C", "D"),
        ("llada_inst_entropy", "LLaDA-Inst (global entropy)", "#D62728", "X"),
    ]:
        px = r5_runs[k]["infinity_chat"]["geomean_ppl"]["mean"]
        py = r5_runs[k]["infinity_chat"]["vs_0.5"]["mean"]
        axes[2].scatter([px], [py], s=110 if mk == "*" else 75, color=col, marker=mk, edgecolors="black", zorder=5, label=lbl)
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Mistral-7B-v0.3 GeoMean PPL (log, lower=better)")
    axes[2].set_ylabel("Vendi Score VS_0.5 (higher=more diverse)")
    axes[2].set_title("(c) dLLM vs AR Temp Sweep Pareto Plane")
    axes[2].legend(fontsize=7.3, loc="lower left")
    axes[2].grid(True, which="both", alpha=0.25)

    plt.tight_layout()
    p1 = FIG_DIR / "fig1_twin_architecture_control.png"
    plt.savefig(p1, dpi=300)
    plt.close()
    saved.append(str(p1))

    # ------------------------------------------------------------------
    # Fig 2: FM-4 5-Regime Pareto Frontier & 4-Way Outcome Decomposition
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
    algs = ["origin", "entropy", "maskgit_plus", "topk_margin", "semi_ar_b32"]
    alg_lbls = ["origin", "entropy", "maskgit+", "topk_margin", "semi_ar_b32"]
    alg_cols = ["#2CA02C", "#1F77B4", "#D62728", "#FF7F0E", "#9467BD"]

    for fam, prefix, mk, ls in [
        ("Dream-7B-Inst", "fm4_dream_inst_", "o", "-"),
        ("LLaDA-8B-Inst", "fm4_llada_inst_", "^", "--"),
    ]:
        for alg, albl, col in zip(algs, alg_lbls, alg_cols):
            ic = r5_runs[prefix + alg]["infinity_chat"]
            ppl = ic["geomean_ppl"]["mean"]
            vs = ic["vs_0.5"]["mean"]
            cl = ic["distinct_idea_clusters"]["mean"]
            axes[0].scatter(
                ppl, vs, s=cl * 14 + 55, color=col, marker=mk, alpha=0.85, edgecolors="black", linewidth=1.0,
                label=f"{fam.split('-')[0]} {albl} (Cl={cl:.1f})"
            )
            dy = 5 if fam.startswith("Dream") else -11
            axes[0].annotate(f"{fam[0]}:{albl}", (ppl, vs), xytext=(5, dy), textcoords="offset points", fontsize=7.0, color=col)

    axes[0].set_xscale("log")
    axes[0].set_xlim(7, 700)
    axes[0].set_ylim(1.5, 4.9)
    axes[0].set_xlabel("Mistral-7B-v0.3 GeoMean PPL (log, lower=better)")
    axes[0].set_ylabel("Vendi Score VS_0.5 (higher=better)")
    axes[0].set_title("(a) FM-4 Static Remasking & Semi-AR Pareto Plane (fm4_30)")
    axes[0].grid(True, which="both", alpha=0.25)
    axes[0].legend(fontsize=6.5, ncol=2, loc="lower left")

    # Panel (b): 4-Way Outcome Decomposition
    oc = deep_cpu["infinity_chat_outcomes_and_quartiles"]
    bar_specs = [
        ("Dream\norigin", "fm4_dream_origin"),
        ("Dream\nentropy", "fm4_dream_entropy"),
        ("Dream\nmaskgit+", "fm4_dream_maskgit+"),
        ("Dream\ntopk_m", "fm4_dream_topk_m"),
        ("Dream\nsemi_ar", "fm4_dream_semi_ar_b32"),
        ("LLaDA\norigin", "fm4_llada_origin"),
        ("LLaDA\nentropy", "fm4_llada_entropy"),
        ("LLaDA\nmaskgit+", "fm4_llada_maskgit+"),
        ("LLaDA\ntopk_m", "fm4_llada_topk_m"),
        ("LLaDA\nsemi_ar", "fm4_llada_semi_ar_b32"),
    ]
    xb = np.arange(len(bar_specs))
    tiny = np.array([oc[k]["tiny_junk_rate"] for _, k in bar_specs])
    ref = np.array([oc[k]["spurious_refusal_rate"] for _, k in bar_specs])
    stub = np.array([oc[k]["truncated_stub_rate"] for _, k in bar_specs])
    sub = np.array([oc[k]["substantive_rate"] for _, k in bar_specs])

    axes[1].bar(xb, sub, color="#2CA02C", alpha=0.88, label="Substantive (>=16 tok, non-refusal)")
    axes[1].bar(xb, stub, bottom=sub, color="#FF7F0E", alpha=0.88, label="Truncated Stub (<16 tok)")
    axes[1].bar(xb, ref, bottom=sub + stub, color="#D62728", alpha=0.88, label="Spurious Refusal")
    axes[1].bar(xb, tiny, bottom=sub + stub + ref, color="#4D4D4D", alpha=0.92, label="Tiny Junk (<3 words / \\u200b)")
    axes[1].axvline(4.5, color="black", linestyle="--", linewidth=1)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([b[0] for b in bar_specs], fontsize=7.5)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Proportion of Responses (K=8)")
    axes[1].set_title("(b) 4-Way Outcome Decomposition (InfChat fm4_30)")
    axes[1].legend(fontsize=7.3, loc="upper right")
    axes[1].grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    p2 = FIG_DIR / "fig2_fm4_pareto_and_outcomes.png"
    plt.savefig(p2, dpi=300)
    plt.close()
    saved.append(str(p2))

    # ------------------------------------------------------------------
    # Fig 3: Early EOS Backward Flood Spatial-Temporal Anatomy
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    q_labels = ["Q1\n(pos 0-31)", "Q2\n(pos 32-63)", "Q3\n(pos 64-95)", "Q4\n(pos 96-127)"]
    xq = np.arange(4)
    q_series = [
        ("Dream entropy", "fm4_dream_entropy", "#1F77B4", "-o"),
        ("Dream maskgit+", "fm4_dream_maskgit+", "#D62728", "-s"),
        ("Dream semi_ar_b32", "fm4_dream_semi_ar_b32", "#9467BD", "-^"),
        ("LLaDA entropy (n=30)", "llada_inst_entropy", "#2CA02C", "--o"),
        ("LLaDA maskgit+", "fm4_llada_maskgit+", "#FF7F0E", "--s"),
        ("LLaDA semi_ar_b32 (n=30)", "llada_inst_semi_ar", "#8C564B", "--^"),
    ]
    for lbl, key, col, fmt in q_series:
        axes[0].plot(xq, oc[key]["quartile_early_eos_density"], fmt, linewidth=2.0, color=col, label=lbl)
    axes[0].set_xticks(xq)
    axes[0].set_xticklabels(q_labels, fontsize=8.5)
    axes[0].set_ylabel("Early-Step EOS Token Density (t <= 0.2T)")
    axes[0].set_title("(a) Spatial Early-EOS Flood Gradient Across Position Quartiles")
    axes[0].legend(fontsize=7.5, loc="upper right")
    axes[0].grid(True, alpha=0.25)

    # Panel (b): Actual step-by-step trajectory scatter on infchat_032 (Dream maskgit+) & infchat_031 (LLaDA entropy)
    traces = [
        ("Dream maskgit+ (infchat_032, k=0)", R5_DIR / "fm4_dream_inst_maskgit_plus" / "trajectories" / "infchat_032.npz", 0, "#D62728", "x"),
        ("LLaDA entropy (infchat_031, k=1)", PA_R5_DIR / "fm4_llada_inst_entropy" / "trajectories" / "infchat_031.npz", 1, "#FF7F0E", "o"),
        ("LLaDA semi_ar_b32 (infchat_031, k=0)", PA_R5_DIR / "fm4_llada_inst_semi_ar_b32" / "trajectories" / "infchat_031.npz", 0, "#9467BD", "^"),
        ("Dream entropy (infchat_032, k=0)", R5_DIR / "fm4_dream_inst_entropy" / "trajectories" / "infchat_032.npz", 0, "#1F77B4", "."),
    ]
    for lbl, npz_p, k_i, col, mk in traces:
        if npz_p.exists():
            z = np.load(npz_p)
            tau = z["unmask_steps"][k_i]
            axes[1].scatter(np.arange(len(tau)), tau, s=16, color=col, marker=mk, alpha=0.78, label=lbl)
    axes[1].set_xlabel("Sequence Position j (0 .. 127)")
    axes[1].set_ylabel("Unmask Step τ (1 .. 128)")
    axes[1].set_title("(b) Real Unmasking Trajectories: Backward EOS Wave vs LTR Lock")
    axes[1].legend(fontsize=7.3, loc="lower right")
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    p3 = FIG_DIR / "fig3_eos_backward_flood_anatomy.png"
    plt.savefig(p3, dpi=300)
    plt.close()
    saved.append(str(p3))

    # ------------------------------------------------------------------
    # Fig 4: Causal Probes (Probe 1 EOS Suppression + Probe 2 Canvas Length + Probe 3)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel (a): Probe 1 Substantive% vs Distinct-2 vs VS_0.5
    p1_items = [
        ("Dream\nmaskgit+", r5_runs["fm4_dream_inst_maskgit_plus"], oc["fm4_dream_maskgit+"]["substantive_rate"]),
        ("Dream\neos35", probe_runs["probe1_dream_maskgit_eos35"], probe_runs["probe1_dream_maskgit_eos35"]["infinity_chat"]["substantive_rate"]["mean"]),
        ("Dream\neos70", probe_runs["probe1_dream_maskgit_eos70"], probe_runs["probe1_dream_maskgit_eos70"]["infinity_chat"]["substantive_rate"]["mean"]),
        ("LLaDA\nentropy", r5_runs["fm4_llada_inst_entropy"], oc["fm4_llada_entropy"]["substantive_rate"]),
        ("LLaDA\nent+eos35", probe_runs["probe1_llada_entropy_eos35"], probe_runs["probe1_llada_entropy_eos35"]["infinity_chat"]["substantive_rate"]["mean"]),
        ("LLaDA\nmg+eos35", probe_runs["probe1_llada_maskgit_eos35"], probe_runs["probe1_llada_maskgit_eos35"]["infinity_chat"]["substantive_rate"]["mean"]),
    ]
    if "probe3_llada_entropy_algtemp10" in probe_runs:
        p3r = probe_runs["probe3_llada_entropy_algtemp10"]
        p1_items.append(("LLaDA\nalgT=1.0", p3r, p3r["infinity_chat"]["substantive_rate"]["mean"]))

    xp = np.arange(len(p1_items))
    sub_v = [x[2] for x in p1_items]
    d2_v = [x[1]["infinity_chat"]["distinct_2"]["mean"] for x in p1_items]
    vs_v = [x[1]["infinity_chat"]["vs_0.5"]["mean"] for x in p1_items]

    axes[0].bar(xp - 0.18, sub_v, width=0.34, color="#2CA02C", alpha=0.88, label="Substantive Rate")
    axes[0].bar(xp + 0.18, d2_v, width=0.34, color="#1F77B4", alpha=0.88, label="Distinct-2 (repetition)")
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels([x[0] for x in p1_items], fontsize=7.3)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Rate / Distinct-2")
    axes[0].set_title("(a) Probe 1 & 3: Length Recovery vs Repetition")
    axes[0].legend(fontsize=7.2, loc="upper left")
    axes[0].grid(True, axis="y", alpha=0.25)

    # Panel (b): Probe 1 VS_0.5 & GeoMean PPL (showing secondary homogenization vs Dream entropy)
    axes[1].bar(xp, vs_v, color=["#D62728", "#FF9896", "#C49C94", "#FF7F0E", "#98DF8A", "#C5B0D5"] + (["#17BECF"] if len(xp) == 7 else []), alpha=0.9)
    axes[1].axhline(r5_runs["fm4_dream_inst_entropy"]["infinity_chat"]["vs_0.5"]["mean"], color="#1F4E78", linestyle="--", linewidth=1.6, label="Dream entropy ref (4.24)")
    axes[1].axhline(r5_runs["fm4_llada_inst_origin"]["infinity_chat"]["vs_0.5"]["mean"], color="#2CA02C", linestyle=":", linewidth=1.6, label="LLaDA origin ref (3.80)")
    for i, (vv, item) in enumerate(zip(vs_v, p1_items)):
        ppl_val = item[1]["infinity_chat"]["geomean_ppl"]["mean"]
        axes[1].text(i, vv + 0.08, f"{vv:.2f}\n(PPL {ppl_val:.1f})", ha="center", fontsize=6.7)
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels([x[0] for x in p1_items], fontsize=7.3)
    axes[1].set_ylim(0, 4.9)
    axes[1].set_ylabel("Vendi Score VS_0.5")
    axes[1].set_title("(b) Secondary Homogenization After EOS Suppression")
    axes[1].legend(fontsize=7.2, loc="upper right")
    axes[1].grid(True, axis="y", alpha=0.25)

    # Panel (c): Probe 2 Canvas Length L in {32, 64, 128, 256}
    Ls = [32, 64, 128, 256]
    xl = np.arange(len(Ls))
    dream_l = [
        probe_runs["probe2_dream_maskgit_L32"]["infinity_chat"],
        probe_runs["probe2_dream_maskgit_L64"]["infinity_chat"],
        r5_runs["fm4_dream_inst_maskgit_plus"]["infinity_chat"],
        probe_runs["probe2_dream_maskgit_L256"]["infinity_chat"],
    ]
    llada_l = [
        probe_runs["probe2_llada_entropy_L32"]["infinity_chat"],
        probe_runs["probe2_llada_entropy_L64"]["infinity_chat"],
        r5_runs["fm4_llada_inst_entropy"]["infinity_chat"],
        probe_runs["probe2_llada_entropy_L256"]["infinity_chat"],
    ]
    axes[2].plot(xl, [d["early_eos_token_frac"]["mean"] for d in dream_l], "-o", color="#D62728", linewidth=2.1, label="Dream maskgit+ EarlyEOS%")
    axes[2].plot(xl, [d["early_eos_token_frac"]["mean"] for d in llada_l], "--s", color="#FF7F0E", linewidth=2.1, label="LLaDA entropy EarlyEOS%")
    axes[2].plot(xl, [d["vs_0.5"]["mean"] / 5.0 for d in dream_l], ":o", color="#1F77B4", linewidth=1.8, label="Dream VS_0.5 / 5")
    axes[2].plot(xl, [d["vs_0.5"]["mean"] / 5.0 for d in llada_l], ":s", color="#2CA02C", linewidth=1.8, label="LLaDA VS_0.5 / 5")
    axes[2].set_xticks(xl)
    axes[2].set_xticklabels([f"L={L}" for L in Ls])
    axes[2].set_ylim(0, 1.02)
    axes[2].set_ylabel("Early-EOS Rate / Normalized VS_0.5")
    axes[2].set_title("(c) Probe 2: Canvas Length Trap (L=32..256)")
    axes[2].legend(fontsize=7.2, loc="upper left")
    axes[2].grid(True, alpha=0.25)

    plt.tight_layout()
    p4 = FIG_DIR / "fig4_causal_probes_eos_and_canvas.png"
    plt.savefig(p4, dpi=300)
    plt.close()
    saved.append(str(p4))

    # ------------------------------------------------------------------
    # Fig 5: FM-3 PopQA Full (200q) + Subword Fracture + LEM Drift + Probe 4
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    xs3 = np.arange(3)
    steps_t = ["T=64", "T=32", "T=16"]
    d_keys = ["dream_inst_popqa_full_s64", "dream_inst_popqa_full_s32", "dream_inst_popqa_full_s16"]
    l_keys = ["llada_inst_popqa_full_s64", "llada_inst_popqa_full_s32", "llada_inst_popqa_full_s16"]

    axes[0].plot(xs3, [fm3_runs[k]["popqa"]["head_acc"]["mean"] for k in d_keys], "-o", color="#1F4E78", linewidth=2.1, label="Dream Head (n=100)")
    axes[0].plot(xs3, [fm3_runs[k]["popqa"]["tail_acc"]["mean"] for k in d_keys], "-s", color="#D62728", linewidth=2.3, label="Dream Tail (n=100, R-THR=0.62*)")
    axes[0].plot(xs3, [fm3_runs[k]["popqa"]["head_acc"]["mean"] for k in l_keys], "--o", color="#2CA02C", linewidth=1.8, label="LLaDA Head (n=100)")
    axes[0].plot(xs3, [fm3_runs[k]["popqa"]["tail_acc"]["mean"] for k in l_keys], "--s", color="#FF7F0E", linewidth=1.8, label="LLaDA Tail (n=100, R-THR=0.86)")
    p4_st = final_stats.get("probe4_llada_semi_ar_popqa_s16")
    if p4_st is not None:
        axes[0].plot([0, 2], [p4_st["tail_64"], p4_st["tail_16"]], ":^", color="#9467BD", linewidth=2.0, label="LLaDA Semi-AR Tail (pilot 20)")
    axes[0].set_xticks(xs3)
    axes[0].set_xticklabels(steps_t)
    axes[0].set_ylim(0, 0.55)
    axes[0].set_ylabel("PopQA Accuracy (K=8)")
    axes[0].set_title("(a) PopQA Full (200q): Head vs Tail Compression")
    axes[0].legend(fontsize=7.2, loc="upper right")
    axes[0].grid(True, alpha=0.25)

    # Panel (b): Subword Length Collapse T64 -> T16
    sub_d = deep_cpu["popqa_full_subword_and_lem"]["dream"]["contrasts"]
    sub_l = deep_cpu["popqa_full_subword_and_lem"]["llada"]["contrasts"]
    bnames = ["1_tok", "2_tok", "3plus_tok"]
    blbls = ["1-token\nentity", "2-token\nentity", ">=3-token\nentity"]
    xb3 = np.arange(3)
    d_rel = [sub_d[b]["rel_drop"] * 100.0 for b in bnames]
    l_rel = [sub_l[b]["rel_drop"] * 100.0 for b in bnames]
    axes[1].axhline(0.0, color="black", linestyle=":", linewidth=1.1)
    axes[1].bar(xb3 - 0.18, d_rel, width=0.34, color="#D62728", alpha=0.88, label="Dream-Inst (T64->T16)")
    axes[1].bar(xb3 + 0.18, l_rel, width=0.34, color="#FF7F0E", alpha=0.88, label="LLaDA-Inst (T64->T16)")
    for i, (dr, lr, b) in enumerate(zip(d_rel, l_rel, bnames)):
        ph_d = sub_d[b]["p_holm"]
        axes[1].text(i - 0.18, dr - 4.5 if dr < 0 else dr + 2.0, f"{dr:+.1f}%\n(p={ph_d:.3f})", ha="center", fontsize=7.0, color="#900C3F")
        axes[1].text(i + 0.18, lr - 4.5 if lr < 0 else lr + 2.0, f"{lr:+.1f}%", ha="center", fontsize=7.0, color="#A04000")
    axes[1].set_xticks(xb3)
    axes[1].set_xticklabels(blbls)
    axes[1].set_ylim(-76, 24)
    axes[1].set_ylabel("Relative Accuracy Change (%)")
    axes[1].set_title("(b) Subword-Length Collapse Mechanism")
    axes[1].legend(fontsize=7.5, loc="lower left")
    axes[1].grid(True, axis="y", alpha=0.25)

    # Panel (c): LEM Delta C_wrong across T=64, 32, 16
    dcw_d = [fm3_runs[k]["popqa"]["delta_c_wrong"]["mean"] for k in d_keys]
    dcw_l = [fm3_runs[k]["popqa"]["delta_c_wrong"]["mean"] for k in l_keys]
    axes[2].axhline(0.0, color="black", linestyle=":", linewidth=1.2)
    axes[2].plot(xs3, dcw_d, "-o", color="#D62728", linewidth=2.2, label="Dream-Inst ΔC_wrong")
    axes[2].plot(xs3, dcw_l, "--s", color="#1F77B4", linewidth=2.2, label="LLaDA-Inst ΔC_wrong")
    for i, (vd, vl) in enumerate(zip(dcw_d, dcw_l)):
        axes[2].text(i, vd + 0.015, f"{vd:+.4f}", ha="center", fontsize=7.5, color="#D62728", fontweight="bold")
        axes[2].text(i, vl - 0.028, f"{vl:+.4f}", ha="center", fontsize=7.5, color="#1F77B4")
    axes[2].set_xticks(xs3)
    axes[2].set_xticklabels(steps_t)
    axes[2].set_ylim(-0.37, 0.07)
    axes[2].set_ylabel("LEM Confidence Drift ΔC_wrong")
    axes[2].set_title("(c) Bidirectional Hallucination Drift (PopQA 200q)")
    axes[2].legend(fontsize=7.5, loc="lower left")
    axes[2].grid(True, alpha=0.25)

    plt.tight_layout()
    p5 = FIG_DIR / "fig5_fm3_popqa_full_subword_lem.png"
    plt.savefig(p5, dpi=300)
    plt.close()
    saved.append(str(p5))

    # ------------------------------------------------------------------
    # Fig 6: PopQA Error Taxonomy & Phase A -> Phase B Summary Gap
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4))
    tax = final_stats["wave_a3_taxonomy"]["popqa_full_error_taxonomy"]
    cats = ["subword_prefix_truncation", "subword_morph_fracture", "plausible_entity_swap", "refusal", "empty_or_junk"]
    cat_lbls = ["Prefix Trunc.", "Morph Fracture", "Entity Swap", "Refusal", "Empty/Junk"]
    cat_cols = ["#D62728", "#FF7F0E", "#4C78A8", "#9467BD", "#7F7F7F"]
    bars = [
        ("Dream Tail\nT=64", tax["dream"]["T64"]["tail_rates"]),
        ("Dream Tail\nT=16", tax["dream"]["T16"]["tail_rates"]),
        ("LLaDA Tail\nT=64", tax["llada"]["T64"]["tail_rates"]),
        ("LLaDA Tail\nT=16", tax["llada"]["T16"]["tail_rates"]),
    ]
    xt = np.arange(len(bars))
    bottom = np.zeros(len(bars))
    for c, clbl, col in zip(cats, cat_lbls, cat_cols):
        h = np.array([b[1].get(c, 0.0) for b in bars])
        axes[0].bar(xt, h, bottom=bottom, color=col, alpha=0.9, label=clbl)
        bottom += h
    axes[0].set_xticks(xt)
    axes[0].set_xticklabels([b[0] for b in bars], fontsize=8.5)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Share of Tail Errors")
    axes[0].set_title("(a) Wave A3 PopQA Tail Error Taxonomy (n=100 Tail Qs)")
    axes[0].legend(fontsize=7.3, loc="upper right")
    axes[0].grid(True, axis="y", alpha=0.25)

    # Panel (b): Summary Regime Bottleneck Map (Normalized Score Profile 0..1 across 4 Axes)
    # Axes: Non-Linearity (1 - rho_LTR), Substantive Rate, Diversity (VS_0.5 / 4.5), Distinct-2
    profiles = [
        ("Dream entropy (AR-locked)", [1.0 - 1.000, oc["fm4_dream_entropy"]["substantive_rate"], 4.238 / 4.5, 0.655], "#1F4E78"),
        ("Dream maskgit+ (EOS flood)", [1.0 - 0.715, oc["fm4_dream_maskgit+"]["substantive_rate"], 2.200 / 4.5, 0.334], "#D62728"),
        ("Dream maskgit+ eos35 (Repetition)", [1.0 - 0.348, 0.875, 3.194 / 4.5, 0.320], "#FF7F0E"),
        ("LLaDA semi_ar_b32 (Block-locked)", [1.0 - 0.783, oc["fm4_llada_semi_ar_b32"]["substantive_rate"], 2.482 / 4.5, 0.407], "#9467BD"),
        ("Phase B PA-AMR Target", [0.70, 0.90, 0.85, 0.65], "#2CA02C"),
    ]
    axis_names = ["Non-Linearity\n(1 - ρ_LTR)", "Substantive\nCompletion%", "Semantic Div.\n(VS_0.5 / 4.5)", "Lexical Nov.\n(Distinct-2)"]
    xa = np.arange(4)
    w_p = 0.15
    for idx_p, (plbl, pvals, col) in enumerate(profiles):
        offset = (idx_p - 2) * w_p
        hatch = "//" if "Target" in plbl else None
        axes[1].bar(xa + offset, pvals, width=w_p, color=col, alpha=0.88, hatch=hatch, edgecolor="black" if hatch else None, label=plbl)
    axes[1].set_xticks(xa)
    axes[1].set_xticklabels(axis_names, fontsize=8.0)
    axes[1].set_ylim(0, 1.12)
    axes[1].set_ylabel("Normalized Capability (0..1)")
    axes[1].set_title("(b) Why Existing Regimes Fail & Phase B PA-AMR Target")
    axes[1].legend(fontsize=7.0, loc="upper right")
    axes[1].grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    p6 = FIG_DIR / "fig6_problem_taxonomy_and_phase_b_targets.png"
    plt.savefig(p6, dpi=300)
    plt.close()
    saved.append(str(p6))

    for p in saved:
        src_p = Path(p)
        shutil.copy2(src_p, DOCS_FIG_DIR / src_p.name)
    return [str(DOCS_FIG_DIR / Path(p).name) for p in saved]


def main() -> None:
    ds_index: dict[str, dict[str, Any]] = {}
    for name in ("coverageqa", "popqa_stratified", "infinity_chat100"):
        for rec in load_frozen_dataset(name):
            ds_index[rec["id"]] = rec

    r5_eval = json.loads((PA_R5_DIR / "phase_a_r5_eval.json").read_text(encoding="utf-8"))
    fm3_eval = json.loads((FM3_DIR / "fm3_full_eval.json").read_text(encoding="utf-8"))
    all12_p = PROBE_DIR / "deep_probes_all12_eval.json"
    dp_eval = json.loads((all12_p if all12_p.exists() else (PROBE_DIR / "deep_probes_1_2_eval.json")).read_text(encoding="utf-8"))

    r5_runs = {r["run_name"]: r for r in r5_eval["runs"]}
    fm3_runs = {r["run_name"]: r for r in fm3_eval["runs"]}
    probe_runs = {r["run_name"]: r for r in dp_eval["runs"]}

    deep_cpu = json.loads((DIAG_DIR / "deep_cpu_diagnostics.json").read_text(encoding="utf-8"))
    r5_stats = json.loads((PA_R5_DIR / "phase_a_stats.json").read_text(encoding="utf-8"))
    fm3_stats = json.loads((FM3_DIR / "phase_a_stats.json").read_text(encoding="utf-8"))

    print("Computing Wave A3 qualitative taxonomy & Probe 1 repetition stats...")
    taxonomy = compute_wave_a3_taxonomy(ds_index)

    print("Computing BGE-M3 paired permutation + Holm-Bonferroni contrasts on CPU...")
    paired_vs = compute_paired_vs05_and_probe_contrasts(ds_index)

    final_stats = {
        "has_probe3_4": bool("probe3_llada_entropy_algtemp10" in probe_runs and "probe4_llada_semi_ar_popqa_s16" in probe_runs),
        "probe_eval_source": str(all12_p if all12_p.exists() else (PROBE_DIR / "deep_probes_1_2_eval.json")),
        "r5_contrasts": r5_stats.get("contrasts", []),
        "fm3_contrasts": fm3_stats.get("contrasts", []),
        "paired_vs05_contrasts": paired_vs["twin_infchat_vs05_contrasts"],
        "fm4_and_probes_vs05_contrasts": paired_vs["fm4_and_probes_vs05_contrasts"],
        "probe4_llada_semi_ar_popqa_s16": paired_vs["probe4_llada_semi_ar_popqa_s16"],
        "wave_a3_taxonomy": taxonomy,
        "popqa_full_subword_contrasts": deep_cpu["popqa_full_subword_and_lem"],
        "probe_runs_summary": {k: {
            "n_questions": v["n_questions"],
            "coverageqa": v["coverageqa"],
            "popqa": v["popqa"],
            "infinity_chat": v["infinity_chat"],
            "meta": v["meta"],
        } for k, v in probe_runs.items()},
    }

    out_json = DIAG_DIR / "phase_a_final_stats.json"
    out_json.write_text(json.dumps(final_stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_json}")

    figs = make_figures(r5_runs, fm3_runs, probe_runs, deep_cpu, final_stats)
    print("Generated figures:", figs)


if __name__ == "__main__":
    main()
