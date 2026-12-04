"""Workstream 1: H1 vs H2 controlled diversity & complete 2x2 factorial analysis ($0 Modal)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_utils import load_frozen_dataset, load_protocol, resolve_model_spec
from src.metrics.diversity import BGEEmbedder, vendi_score
from src.metrics.h1_h2 import (
    classify_sample_validity,
    classify_sample_validity_symmetric,
    compute_2x2_interaction,
    compute_coverageqa_valid_metrics,
    compute_valid_pair_diversity,
    paired_common_support_contrast,
    size_matched_vendi_score,
    truncate_to_words,
)
from src.metrics.stats import bootstrap_ci, holm_bonferroni
from src.metrics.trajectory import mask_tau_active_pre_eos

SUITE_A_DREAM = [
    "fm4_dream_inst_entropy",
    "fact_dream_entropy_eos35_algtemp00",
    "probe3_dream_entropy_algtemp10",
    "fact_dream_entropy_eos35_algtemp10",
    "fm4_dream_inst_maskgit_plus",
    "probe1_dream_maskgit_eos35",
    "fact_dream_maskgit_eos00_algtemp10",
    "fact_dream_maskgit_eos35_algtemp10",
    "fm4_dream_inst_topk_margin",
    "fm4_dream_inst_semi_ar_b32",
    "fm4_dream_inst_origin",
    "a2_dream_inst_bf16_fp32_entropy",
    "a3_dream_inst_bf16_explicit_ltr_s64",
    "dream_base_entropy",
    "qwen_inst_ar",
    "qwen_inst_ar_t10",
]

SUITE_A_LLADA = [
    "fm4_llada_inst_entropy",
    "probe1_llada_entropy_eos35",
    "probe3_llada_entropy_algtemp10",
    "fact_llada_entropy_eos35_algtemp10",
    "fm4_llada_inst_maskgit_plus",
    "fact_llada_maskgit_eos35_algtemp00",
    "fact_llada_maskgit_eos00_algtemp10",
    "fact_llada_maskgit_eos35_algtemp10",
    "fm4_llada_inst_topk_margin",
    "fm4_llada_inst_semi_ar_b32",
    "fm4_llada_inst_origin",
    "llada_base_entropy",
    "llama_inst_ar",
    "llama_inst_ar_t10",
]

SUITE_B_PILOT = [
    "dream_base_entropy",
    "dream_inst_entropy",
    "qwen_base_ar",
    "qwen_inst_ar",
    "qwen_inst_ar_t08",
    "qwen_inst_ar_t10",
    "llada_base_entropy",
    "llada_inst_entropy",
    "llada_inst_semi_ar",
    "llama_base_ar",
    "llama_inst_ar",
    "llama_inst_ar_t08",
    "llama_inst_ar_t10",
]

FACTORIAL_CELLS = {
    "Dream_entropy": (
        "fm4_dream_inst_entropy",
        "fact_dream_entropy_eos35_algtemp00",
        "probe3_dream_entropy_algtemp10",
        "fact_dream_entropy_eos35_algtemp10",
    ),
    "Dream_maskgit_plus": (
        "fm4_dream_inst_maskgit_plus",
        "probe1_dream_maskgit_eos35",
        "fact_dream_maskgit_eos00_algtemp10",
        "fact_dream_maskgit_eos35_algtemp10",
    ),
    "LLaDA_entropy": (
        "fm4_llada_inst_entropy",
        "probe1_llada_entropy_eos35",
        "probe3_llada_entropy_algtemp10",
        "fact_llada_entropy_eos35_algtemp10",
    ),
    "LLaDA_maskgit_plus": (
        "fm4_llada_inst_maskgit_plus",
        "fact_llada_maskgit_eos35_algtemp00",
        "fact_llada_maskgit_eos00_algtemp10",
        "fact_llada_maskgit_eos35_algtemp10",
    ),
}

INF_METRICS = [
    "uncond_vs_05",
    "sub_rate",
    "clean_valid_rate",
    "valid_pair_div_sub",
    "valid_pair_div_clean",
    "cond_dissim_clean",
    "sym_valid_rate",
    "sym_clean_rate",
    "valid_pair_frac_sym",
    "cond_dissim_sym",
    "valid_pair_div_sym",
    "valid_vs05_sym_m2",
    "valid_vs05_sym_m4",
    "short_output_rate",
    "short_actlen_rate",
    "punct_cutoff_rate",
    "punct_cutoff_prose_rate",
    "refusal_rate",
    "tiny_junk_rate",
    "valid_vs05_sub_m2",
    "valid_vs05_sub_m4",
    "valid_vs05_sub_m6",
    "valid_vs05_clean_m2",
    "valid_vs05_clean_m4",
    "valid_vs05_clean_m6",
    "prefix_vs05_w32_all",
    "prefix_vs05_w32_clean_m4",
    "prefix_vs05_w64_all",
    "prefix_vs05_w64_clean_m4",
    "mean_words",
    "mean_rep4",
]

COV_METRICS = [
    "covqa_norm_recall",
    "covqa_precision",
    "covqa_non_refusal_rate",
    "covqa_unique_valid_per_non_refusal",
    "covqa_unique_valid_per_sample",
]

CONTRAST_METRICS = [
    "uncond_vs_05",
    "valid_pair_div_sym",
    "valid_pair_frac_sym",
    "cond_dissim_sym",
    "valid_vs05_sym_m4",
    "valid_vs05_sym_m2",
    "sym_clean_rate",
    "short_output_rate",
    "punct_cutoff_prose_rate",
    "valid_pair_div_clean",
    "valid_pair_div_sub",
    "valid_vs05_clean_m4",
    "valid_vs05_clean_m2",
    "prefix_vs05_w32_all",
    "prefix_vs05_w64_all",
    "mean_rep4",
    "clean_valid_rate",
    "covqa_norm_recall",
]

FACTORIAL_METRICS = [
    "uncond_vs_05",
    "valid_pair_div_sym",
    "valid_pair_frac_sym",
    "cond_dissim_sym",
    "sym_clean_rate",
    "short_output_rate",
    "punct_cutoff_prose_rate",
    "valid_pair_div_clean",
    "valid_pair_div_sub",
    "prefix_vs05_w32_all",
    "prefix_vs05_w64_all",
    "mean_rep4",
    "clean_valid_rate",
    "covqa_norm_recall",
]


def _find_run_dir(run_name: str, roots: list[Path]) -> Path:
    for root in roots:
        cand = root / run_name
        if (cand / "predictions.jsonl").exists():
            return cand
    raise FileNotFoundError(f"Missing predictions.jsonl for run {run_name} in {[str(r) for r in roots]}")


def _load_ds_index() -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for name in ("coverageqa", "popqa_stratified", "infinity_chat100"):
        for rec in load_frozen_dataset(name):
            index[rec["id"]] = rec
    return index


def _resolve_stop_ids(meta: dict[str, Any], proto: dict[str, Any]) -> tuple[int, ...]:
    if meta.get("stop_token_ids"):
        return tuple(int(x) for x in meta["stop_token_ids"])
    spec = resolve_model_spec(str(meta.get("model", "")), proto)
    return tuple(int(x) for x in spec.get("stop_token_ids", (151643, 151645)))


def _compute_run_per_prompt(
    run_dir: Path,
    embedder: BGEEmbedder,
    ds_index: dict[str, dict[str, Any]],
    proto: dict[str, Any],
    batch_size: int = 32,
) -> dict[str, Any]:
    meta_path = run_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    stop_ids = _resolve_stop_ids(meta, proto)
    trunc_thresh = int(proto["metrics"].get("truncate_actlen_threshold", 16))
    rows = [json.loads(ln) for ln in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    traj_dir = run_dir / "trajectories"

    inf_items: list[tuple[str, list[str], list[int] | None]] = []
    cov_per_qid: dict[str, dict[str, float]] = {}

    for row in rows:
        qid = row["id"]
        ds = row["dataset"]
        preds = row["predictions"]
        if ds == "coverageqa":
            gt = ds_index[qid]
            cov_per_qid[qid] = compute_coverageqa_valid_metrics(preds, gt["answers"], category=gt.get("category"))
        elif ds == "infinity_chat100":
            npz_path = traj_dir / f"{qid}.npz"
            act_lens: list[int] | None = None
            if npz_path.exists():
                npz = np.load(npz_path)
                _, lens = mask_tau_active_pre_eos(npz["gen_ids"], npz["unmask_steps"], stop_token_ids=stop_ids)
                act_lens = [int(x) for x in lens.tolist()]
            inf_items.append((qid, preds, act_lens))

    all_full_texts: list[str] = []
    all_w32_texts: list[str] = []
    all_w64_texts: list[str] = []
    slices: list[tuple[int, int]] = []
    cursor = 0
    for _, preds, _ in inf_items:
        n_p = len(preds)
        all_full_texts.extend(preds)
        all_w32_texts.extend(truncate_to_words(p, 32) for p in preds)
        all_w64_texts.extend(truncate_to_words(p, 64) for p in preds)
        slices.append((cursor, cursor + n_p))
        cursor += n_p

    emb_full = embedder.encode(all_full_texts, batch_size=batch_size, max_length=256) if all_full_texts else np.empty((0, 1024))
    emb_w32 = embedder.encode(all_w32_texts, batch_size=batch_size, max_length=128) if all_w32_texts else np.empty((0, 1024))
    emb_w64 = embedder.encode(all_w64_texts, batch_size=batch_size, max_length=160) if all_w64_texts else np.empty((0, 1024))

    inf_per_qid: dict[str, dict[str, float]] = {}
    for (qid, preds, act_lens), (s, e) in zip(inf_items, slices):
        val = classify_sample_validity(preds, act_lens=act_lens, trunc_thresh=trunc_thresh, max_rep4=0.05)
        sym = classify_sample_validity_symmetric(preds, max_rep4=0.05, short_word_thresh=12)
        sub_mask = val["substantive_mask"]
        clean_mask = val["clean_valid_mask"]
        sym_valid_mask = sym["sym_valid_mask"]
        sym_clean_mask = sym["sym_clean_mask"]

        ef = emb_full[s:e]
        ew32 = emb_w32[s:e]
        ew64 = emb_w64[s:e]

        vp_sub = compute_valid_pair_diversity(ef, sub_mask)
        vp_clean = compute_valid_pair_diversity(ef, clean_mask)
        vp_sym_valid = compute_valid_pair_diversity(ef, sym_valid_mask)
        vp_sym_clean = compute_valid_pair_diversity(ef, sym_clean_mask)

        n_preds = max(len(preds), 1)
        short_actlen = (
            float(np.mean([1.0 if int(al) < trunc_thresh else 0.0 for al in act_lens]))
            if act_lens is not None and len(act_lens) > 0
            else float("nan")
        )

        inf_per_qid[qid] = {
            "uncond_vs_05": float(vendi_score(ef, q=0.5)),
            "sub_rate": float(vp_sub["validity_rate"]),
            "clean_valid_rate": float(vp_clean["validity_rate"]),
            "valid_pair_div_sub": float(vp_sub["valid_pair_diversity"]),
            "valid_pair_div_clean": float(vp_clean["valid_pair_diversity"]),
            "cond_dissim_clean": float(vp_clean["conditional_dissimilarity"]),
            "sym_valid_rate": float(vp_sym_valid["validity_rate"]),
            "sym_clean_rate": float(vp_sym_clean["validity_rate"]),
            "valid_pair_frac_sym": float(vp_sym_clean["valid_pair_frac"]),
            "cond_dissim_sym": float(vp_sym_clean["conditional_dissimilarity"]),
            "valid_pair_div_sym": float(vp_sym_clean["valid_pair_diversity"]),
            "valid_vs05_sym_m2": float(size_matched_vendi_score(ef, sym_clean_mask, m=2, q=0.5)),
            "valid_vs05_sym_m4": float(size_matched_vendi_score(ef, sym_clean_mask, m=4, q=0.5)),
            "short_output_rate": float(np.mean(sym["short_output_mask"])),
            "short_actlen_rate": short_actlen,
            "punct_cutoff_rate": float(np.mean(sym["punct_cutoff_mask"])),
            "punct_cutoff_prose_rate": float(np.mean(sym["punct_cutoff_prose_mask"])),
            "refusal_rate": float(sum(1 for o in sym["outcomes"] if o == "spurious_refusal") / n_preds),
            "tiny_junk_rate": float(sum(1 for o in sym["outcomes"] if o == "tiny_junk") / n_preds),
            "valid_vs05_sub_m2": float(size_matched_vendi_score(ef, sub_mask, m=2, q=0.5)),
            "valid_vs05_sub_m4": float(size_matched_vendi_score(ef, sub_mask, m=4, q=0.5)),
            "valid_vs05_sub_m6": float(size_matched_vendi_score(ef, sub_mask, m=6, q=0.5)),
            "valid_vs05_clean_m2": float(size_matched_vendi_score(ef, clean_mask, m=2, q=0.5)),
            "valid_vs05_clean_m4": float(size_matched_vendi_score(ef, clean_mask, m=4, q=0.5)),
            "valid_vs05_clean_m6": float(size_matched_vendi_score(ef, clean_mask, m=6, q=0.5)),
            "prefix_vs05_w32_all": float(vendi_score(ew32, q=0.5)),
            "prefix_vs05_w32_clean_m4": float(size_matched_vendi_score(ew32, clean_mask, m=4, q=0.5)),
            "prefix_vs05_w64_all": float(vendi_score(ew64, q=0.5)),
            "prefix_vs05_w64_clean_m4": float(size_matched_vendi_score(ew64, clean_mask, m=4, q=0.5)),
            "mean_words": float(np.mean(val["word_lens"])) if val["word_lens"] else 0.0,
            "mean_rep4": float(np.mean(val["rep4_per_sample"])) if val["rep4_per_sample"] else 0.0,
        }

    return {"meta": meta, "infinity_chat": inf_per_qid, "coverageqa": cov_per_qid}


def _metric_map(
    run_data: dict[str, Any],
    metric: str,
    inf_qids: list[str],
    cov_qids: list[str],
) -> dict[str, float]:
    if metric.startswith("covqa_"):
        key = {
            "covqa_norm_recall": "normalized_recall",
            "covqa_precision": "precision",
            "covqa_non_refusal_rate": "non_refusal_rate",
            "covqa_unique_valid_per_non_refusal": "unique_valid_per_non_refusal",
            "covqa_unique_valid_per_sample": "unique_valid_per_sample",
        }[metric]
        src = run_data["coverageqa"]
        return {q: float(src[q][key]) for q in cov_qids if q in src}
    src = run_data["infinity_chat"]
    return {q: float(src[q][metric]) for q in inf_qids if q in src}


def _summarize_suite(
    run_names: list[str],
    cache: dict[str, dict[str, Any]],
    inf_qids: list[str],
    cov_qids: list[str],
    n_boot: int,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for rn in run_names:
        rd = cache[rn]
        entry: dict[str, Any] = {}
        for m in INF_METRICS + COV_METRICS:
            mp = _metric_map(rd, m, inf_qids, cov_qids)
            entry[m] = bootstrap_ci([mp[q] for q in sorted(mp)], n_boot=n_boot, seed=42)
        out[rn] = entry
    return out


def _run_contrast_family(
    pairs: list[tuple[str, str, str]],
    cache: dict[str, dict[str, Any]],
    inf_qids: list[str],
    cov_qids: list[str],
    n_perm: int,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {label: {} for label, _, _ in pairs}
    for metric in CONTRAST_METRICS:
        raw_p: list[float] = []
        raw_res: list[dict[str, Any]] = []
        for label, a_name, b_name in pairs:
            map_a = _metric_map(cache[a_name], metric, inf_qids, cov_qids)
            map_b = _metric_map(cache[b_name], metric, inf_qids, cov_qids)
            c = paired_common_support_contrast(map_a, map_b, n_perm=n_perm, seed=42)
            raw_res.append(c)
            raw_p.append(float(c["p_value"]))
        adj = holm_bonferroni(raw_p)
        for (label, _, _), c, p_h in zip(pairs, raw_res, adj):
            c["p_holm"] = float(p_h)
            results[label][metric] = c
    return results


def _length_residual_analysis(
    run_names: list[str],
    cache: dict[str, dict[str, Any]],
    inf_qids: list[str],
) -> dict[str, dict[str, float]]:
    xs: list[float] = []
    ys: list[float] = []
    tags: list[tuple[str, str]] = []
    for rn in run_names:
        for q in inf_qids:
            rec = cache[rn]["infinity_chat"].get(q)
            if not rec:
                continue
            y = rec["uncond_vs_05"]
            w = rec["mean_words"]
            if np.isfinite(y) and np.isfinite(w):
                xs.append(float(np.log1p(max(w, 0.0))))
                ys.append(float(y))
                tags.append((rn, q))
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    design = np.column_stack([np.ones_like(x_arr), x_arr])
    beta, _, _, _ = np.linalg.lstsq(design, y_arr, rcond=None)
    preds = design @ beta
    resids = y_arr - preds
    by_run: dict[str, list[float]] = {rn: [] for rn in run_names}
    for (rn, _), r in zip(tags, resids.tolist()):
        by_run[rn].append(r)

    r2 = 1.0 - float(np.sum(resids**2) / max(np.sum((y_arr - y_arr.mean()) ** 2), 1e-12))
    out: dict[str, Any] = {
        "_fit": {"intercept": float(beta[0]), "slope_log1p_words": float(beta[1]), "r2": float(r2), "n_obs": int(len(ys))},
        "runs": {},
    }
    for rn in run_names:
        ci = bootstrap_ci(by_run[rn], n_boot=2000, seed=42)
        out["runs"][rn] = ci
    return out


def _fmt(ci: dict[str, Any], dec: int = 3) -> str:
    val = ci.get("mean", float("nan"))
    if not np.isfinite(val):
        return "—"
    return f"{val:.{dec}f}"


def _build_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# WS-1 Report: Phân tách H1 vs H2 có Kiểm soát Selection Bias & Thống kê Factorial `2×2`",
        "",
        "> **Nguồn:** Tái phân tích toàn bộ `predictions.jsonl` (`Native BF16` & `Phase A.5 BF16+FP32`) bằng `BAAI/bge-m3` ở chi phí `$0` Modal.",
        "> **Lưu ý diễn giải:** Các phép đo `Valid-Only VS_0.5(m)` và `Prefix-Truncated VS_0.5@W` là phân tích điều kiện trên độ dài/validity quan sát sau sinh (*diversity differences persist after matching observed length & validity*), không khẳng định nhân quả đơn lẻ vượt quá dữ liệu. Kiểm soát termination trực tiếp sạch nhất là tương phản `(ON, OFF)` vs `(ON, ON)` có `ActLen ≈ 126` và `Trunc ≈ 0%`.",
        "",
    ]

    for suite_key, title in [
        ("suite_a_dream", "1A. Suite A (`fm4_30`, n=10 InfChat + 10 CovQA, K=8) — Dream-7B & Qwen2.5-7B"),
        ("suite_a_llada", "1B. Suite A (`fm4_30`, n=10 InfChat + 10 CovQA, K=8) — LLaDA-8B & Llama-3.1-8B"),
        ("suite_b_pilot", "2. Suite B (`pilot 30q`, n=30 InfChat + 30 CovQA, K=8) — Twin Controls"),
    ]:
        lines.extend([
            f"## {title}",
            "",
            "| Run | `Uncond VS` | `SymClean%` | `PairFrac` | `CondDissim` | `SymValidPair` | `SymVS m=4 (n)` | `LegacyClean%` | `LegacyValidPair` | `Short<12w` | `ShortAct<16` | `PunctCut` | `Words` | `Rep4%` | `Cov NormRec` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for rn, row in report[suite_key].items():
            sm4 = f"{_fmt(row['valid_vs05_sym_m4'])} ({int(row['valid_vs05_sym_m4']['n'])})"
            lines.append(
                f"| `{rn}` | {_fmt(row['uncond_vs_05'])} | {_fmt(row['sym_clean_rate'])} | "
                f"{_fmt(row['valid_pair_frac_sym'])} | {_fmt(row['cond_dissim_sym'])} | **{ _fmt(row['valid_pair_div_sym']) }** | "
                f"{sm4} | {_fmt(row['clean_valid_rate'])} | {_fmt(row['valid_pair_div_clean'])} | "
                f"{_fmt(row['short_output_rate'])} | {_fmt(row['short_actlen_rate'])} | {_fmt(row['punct_cutoff_prose_rate'])} | "
                f"{_fmt(row['mean_words'], 1)} | {_fmt(row['mean_rep4'], 3)} | {_fmt(row['covqa_norm_recall'])} |"
            )
        lines.append("")

    lines.extend(["## 3. Common-Support Paired Contrasts (có `n_common`, 95% CI, `p_holm`)", ""])
    for fam_name, fam in report["contrasts"].items():
        lines.extend([
            f"### Family: `{fam_name}`",
            "",
            "| Contrast (`B - A`) | Metric | `n_common` | `Mean A -> B` | `Diff [95% CI]` | `p_raw` | `p_holm` |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for c_label, c_map in fam.items():
            for metric in ["uncond_vs_05", "valid_pair_div_sym", "valid_pair_frac_sym", "cond_dissim_sym", "valid_vs05_sym_m4", "valid_pair_div_clean", "valid_vs05_clean_m4", "prefix_vs05_w32_all", "mean_rep4", "covqa_norm_recall"]:
                c = c_map[metric]
                ci_str = f"{c['diff_mean']:+.3f} [{c['diff_ci_low']:+.3f}, {c['diff_ci_high']:+.3f}]" if np.isfinite(c["diff_mean"]) else "—"
                ab_str = f"{c['mean_a']:.3f} -> {c['mean_b']:.3f}" if np.isfinite(c["mean_a"]) else "—"
                pr = f"{c['p_value']:.4f}" if np.isfinite(c["p_value"]) else "—"
                ph = f"{c['p_holm']:.4f}" if np.isfinite(c["p_holm"]) else "—"
                lines.append(f"| `{c_label}` | `{metric}` | {c['n_common']} | {ab_str} | {ci_str} | {pr} | {ph} |")
        lines.append("")

    lines.extend(["## 4. Complete `2×2` Factorial Interaction (`I_AB = Y11 - Y10 - Y01 + Y00`) & All 6 Contrasts", ""])
    for pair_key, f_map in report["factorial_2x2"].items():
        lines.extend([
            f"### `{pair_key}`",
            "",
            "| Metric | `I_AB [95% CI]` | `p(I_AB)` | `10 vs 11 (ON,OFF -> ON,ON)` (`p_holm`) | `00 vs 11` (`p_holm`) | `01 vs 11` (`p_holm`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for metric in FACTORIAL_METRICS:
            inter = f_map[metric]["interaction"]
            cs = f_map[metric]["contrasts"]
            i_str = f"{inter['interaction_mean']:+.3f} [{inter['ci_low']:+.3f}, {inter['ci_high']:+.3f}]"
            c10_11 = f"{cs['10_vs_11']['diff_mean']:+.3f} (`{cs['10_vs_11']['p_holm']:.4f}`)"
            c00_11 = f"{cs['00_vs_11']['diff_mean']:+.3f} (`{cs['00_vs_11']['p_holm']:.4f}`)"
            c01_11 = f"{cs['01_vs_11']['diff_mean']:+.3f} (`{cs['01_vs_11']['p_holm']:.4f}`)"
            lines.append(f"| `{metric}` | {i_str} | {inter['p_value']:.4f} | {c10_11} | {c00_11} | {c01_11} |")
        lines.append("")

    lines.extend(["## 5. Length-Residualized OLS (`uncond_vs_05 ~ log1p(mean_words)`)", ""])
    for fam_key in ("dream_suite_a", "llada_suite_a"):
        fit = report["length_residuals"][fam_key]["_fit"]
        lines.append(f"- **`{fam_key}`:** `R^2 = {fit['r2']:.3f}`, `slope = {fit['slope_log1p_words']:+.3f}`, `n_obs = {fit['n_obs']}`")
        lines.append("")
        lines.extend(["| Run | Mean Residual `[95% CI]` |", "| :--- | :---: |"])
        for rn, ci in report["length_residuals"][fam_key]["runs"].items():
            lines.append(f"| `{rn}` | {ci['mean']:+.3f} [{ci['ci_low']:+.3f}, {ci['ci_high']:+.3f}] |")
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="WS-1 H1 vs H2 controlled diversity analysis.")
    parser.add_argument("--device", default=None, help="Embedding device (default: auto cuda/cpu)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--n-perm", type=int, default=5000)
    parser.add_argument("--out-dir", default="results/phase_a5_plus")
    args = parser.parse_args()

    proto = load_protocol()
    ds_index = _load_ds_index()
    roots = [Path("results/phase_a5/all_runs"), Path("results/phase_a_bf16/all_runs")]

    # Canonical prompt sets
    ref_fm4 = [json.loads(ln) for ln in (_find_run_dir("fact_dream_entropy_eos35_algtemp10", roots) / "predictions.jsonl").read_text().splitlines() if ln.strip()]
    fm4_inf_qids = sorted(r["id"] for r in ref_fm4 if r["dataset"] == "infinity_chat100")
    fm4_cov_qids = sorted(r["id"] for r in ref_fm4 if r["dataset"] == "coverageqa")

    ref_pil = [json.loads(ln) for ln in (_find_run_dir("dream_inst_entropy", roots) / "predictions.jsonl").read_text().splitlines() if ln.strip()]
    pil_inf_qids = sorted(r["id"] for r in ref_pil if r["dataset"] == "infinity_chat100")
    pil_cov_qids = sorted(r["id"] for r in ref_pil if r["dataset"] == "coverageqa")

    all_unique_runs = sorted(set(SUITE_A_DREAM + SUITE_A_LLADA + SUITE_B_PILOT))
    print(f"[ws1] Encoding {len(all_unique_runs)} unique runs via BGEEmbedder (device={args.device or 'auto'})...")
    embedder_id = proto.get("models", {}).get("evaluator", {}).get("embedder", "BAAI/bge-m3")
    embedder = BGEEmbedder(embedder_id, device=args.device)
    cache: dict[str, dict[str, Any]] = {}
    try:
        for idx, rn in enumerate(all_unique_runs, 1):
            rdir = _find_run_dir(rn, roots)
            cache[rn] = _compute_run_per_prompt(rdir, embedder, ds_index, proto, batch_size=args.batch_size)
            print(f"[ws1] ({idx}/{len(all_unique_runs)}) encoded {rn}")
    finally:
        embedder.unload()

    suite_a_dream_sum = _summarize_suite(SUITE_A_DREAM, cache, fm4_inf_qids, fm4_cov_qids, args.n_boot)
    suite_a_llada_sum = _summarize_suite(SUITE_A_LLADA, cache, fm4_inf_qids, fm4_cov_qids, args.n_boot)
    suite_b_pilot_sum = _summarize_suite(SUITE_B_PILOT, cache, pil_inf_qids, pil_cov_qids, args.n_boot)

    contrasts = {
        "termination_controlled_on_off_vs_on_on": _run_contrast_family(
            [
                ("dream_ent_10_vs_11", "fact_dream_entropy_eos35_algtemp00", "fact_dream_entropy_eos35_algtemp10"),
                ("dream_mg_10_vs_11", "probe1_dream_maskgit_eos35", "fact_dream_maskgit_eos35_algtemp10"),
                ("llada_ent_10_vs_11", "probe1_llada_entropy_eos35", "fact_llada_entropy_eos35_algtemp10"),
                ("llada_mg_10_vs_11", "fact_llada_maskgit_eos35_algtemp00", "fact_llada_maskgit_eos35_algtemp10"),
            ],
            cache,
            fm4_inf_qids,
            fm4_cov_qids,
            args.n_perm,
        ),
        "dream_fm4_entropy_vs_interventions": _run_contrast_family(
            [
                ("dream_ent_vs_on_on", "fm4_dream_inst_entropy", "fact_dream_entropy_eos35_algtemp10"),
                ("dream_ent_vs_origin", "fm4_dream_inst_entropy", "fm4_dream_inst_origin"),
                ("dream_ent_vs_explicit_ltr", "fm4_dream_inst_entropy", "a3_dream_inst_bf16_explicit_ltr_s64"),
                ("dream_ent_vs_semi_ar", "fm4_dream_inst_entropy", "fm4_dream_inst_semi_ar_b32"),
                ("dream_ent_vs_qwen_t10", "fm4_dream_inst_entropy", "qwen_inst_ar_t10"),
                ("dream_semiar_vs_on_on", "fm4_dream_inst_semi_ar_b32", "fact_dream_entropy_eos35_algtemp10"),
                ("dream_ltr_vs_on_on", "a3_dream_inst_bf16_explicit_ltr_s64", "fact_dream_entropy_eos35_algtemp10"),
                ("dream_ltr_vs_qwen_t10", "a3_dream_inst_bf16_explicit_ltr_s64", "qwen_inst_ar_t10"),
            ],
            cache,
            fm4_inf_qids,
            fm4_cov_qids,
            args.n_perm,
        ),
        "llada_fm4_entropy_vs_interventions": _run_contrast_family(
            [
                ("llada_ent_vs_on_on", "fm4_llada_inst_entropy", "fact_llada_entropy_eos35_algtemp10"),
                ("llada_ent_vs_origin", "fm4_llada_inst_entropy", "fm4_llada_inst_origin"),
                ("llada_ent_vs_semi_ar", "fm4_llada_inst_entropy", "fm4_llada_inst_semi_ar_b32"),
                ("llada_ent_vs_llama_t10", "fm4_llada_inst_entropy", "llama_inst_ar_t10"),
                ("llada_semiar_vs_on_on", "fm4_llada_inst_semi_ar_b32", "fact_llada_entropy_eos35_algtemp10"),
                ("llada_semiar_vs_llama_t10", "fm4_llada_inst_semi_ar_b32", "llama_inst_ar_t10"),
            ],
            cache,
            fm4_inf_qids,
            fm4_cov_qids,
            args.n_perm,
        ),
        "pilot_30q_twin_controls": _run_contrast_family(
            [
                ("dream_base_vs_inst", "dream_base_entropy", "dream_inst_entropy"),
                ("qwen_base_vs_inst_t06", "qwen_base_ar", "qwen_inst_ar"),
                ("dream_inst_vs_qwen_t06", "dream_inst_entropy", "qwen_inst_ar"),
                ("dream_inst_vs_qwen_t10", "dream_inst_entropy", "qwen_inst_ar_t10"),
                ("llada_base_vs_inst", "llada_base_entropy", "llada_inst_entropy"),
                ("llama_base_vs_inst_t06", "llama_base_ar", "llama_inst_ar"),
                ("llada_inst_vs_llama_t06", "llada_inst_entropy", "llama_inst_ar"),
                ("llada_semiar_vs_llama_t06", "llada_inst_semi_ar", "llama_inst_ar"),
                ("llada_semiar_vs_llama_t10", "llada_inst_semi_ar", "llama_inst_ar_t10"),
            ],
            cache,
            pil_inf_qids,
            pil_cov_qids,
            args.n_perm,
        ),
    }

    factorial_2x2: dict[str, dict[str, Any]] = {}
    for pair_key, (r00, r10, r01, r11) in FACTORIAL_CELLS.items():
        factorial_2x2[pair_key] = {}
        for metric in FACTORIAL_METRICS:
            factorial_2x2[pair_key][metric] = compute_2x2_interaction(
                _metric_map(cache[r00], metric, fm4_inf_qids, fm4_cov_qids),
                _metric_map(cache[r10], metric, fm4_inf_qids, fm4_cov_qids),
                _metric_map(cache[r01], metric, fm4_inf_qids, fm4_cov_qids),
                _metric_map(cache[r11], metric, fm4_inf_qids, fm4_cov_qids),
                n_perm=args.n_perm,
                seed=42,
            )

    length_residuals = {
        "dream_suite_a": _length_residual_analysis(SUITE_A_DREAM, cache, fm4_inf_qids),
        "llada_suite_a": _length_residual_analysis(SUITE_A_LLADA, cache, fm4_inf_qids),
    }

    report = {
        "prompt_sets": {
            "fm4_inf_qids": fm4_inf_qids,
            "fm4_cov_qids": fm4_cov_qids,
            "pilot_inf_qids": pil_inf_qids,
            "pilot_cov_qids": pil_cov_qids,
        },
        "suite_a_dream": suite_a_dream_sum,
        "suite_a_llada": suite_a_llada_sum,
        "suite_b_pilot": suite_b_pilot_sum,
        "contrasts": contrasts,
        "factorial_2x2": factorial_2x2,
        "length_residuals": length_residuals,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "ws1_h1_h2_report.json"
    md_path = out_dir / "WS1_H1_H2_ANALYSIS.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(report), encoding="utf-8")
    print(f"[ws1] Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
