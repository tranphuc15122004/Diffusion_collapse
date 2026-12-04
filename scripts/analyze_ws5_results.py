"""Analyze WS-5 Stage 1 (2x2 EOSER x TAPS on fm4_30), Stage 2 (val_unseen + short_suite), and WS-3 BF16."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_h1_h2_homogenization import (
    _compute_run_per_prompt,
    _metric_map,
    _run_contrast_family,
)
from scripts.analyze_ws2_results import _load_eval_index
from src.data_utils import load_frozen_dataset, load_protocol
from src.metrics.diversity import BGEEmbedder, _l2_normalize
from src.metrics.h1_h2 import classify_sample_validity_symmetric, compute_2x2_interaction
from src.metrics.short_answer import evaluate_short_answer_compliance
from src.metrics.stats import bootstrap_ci


def _build_full_ds_index() -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    for name in ("coverageqa", "popqa_stratified", "infinity_chat100"):
        for r in load_frozen_dataset(name):
            idx[r["id"]] = r
    short_p = ROOT / "data" / "short_answer_suite.jsonl"
    if short_p.exists():
        for ln in short_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                idx[r["id"]] = r
    return idx


def _compute_inf_prompt_alignment_and_early_cut(
    run_dir: Path,
    embedder: BGEEmbedder,
    ds_index: dict[str, dict[str, Any]],
    qids: list[str],
    early_word_cap: int = 60,
) -> dict[str, dict[str, float]]:
    rows_by_id = {
        json.loads(ln)["id"]: json.loads(ln)
        for ln in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    prompts_txt: list[str] = []
    preds_txt: list[str] = []
    slices: list[tuple[str, int, int, list[str]]] = []
    cur = 0
    for q in qids:
        rec = rows_by_id.get(q)
        if not rec or q not in ds_index:
            continue
        ps = rec["predictions"]
        prompts_txt.append(ds_index[q]["query"])
        preds_txt.extend(ps)
        slices.append((q, cur, cur + len(ps), ps))
        cur += len(ps)

    if not slices:
        return {}
    p_emb = _l2_normalize(embedder.encode(prompts_txt, batch_size=32, max_length=128))
    r_emb = _l2_normalize(embedder.encode(preds_txt, batch_size=32, max_length=256))

    out: dict[str, dict[str, float]] = {}
    for p_idx, (q, s, e, ps) in enumerate(slices):
        cos_vals = np.clip((r_emb[s:e] @ p_emb[p_idx : p_idx + 1].T).reshape(-1), -1.0, 1.0)
        sym = classify_sample_validity_symmetric(ps, max_rep4=0.05, short_word_thresh=12)
        early_cuts = [
            1.0 if (pf and wl < early_word_cap) else 0.0
            for pf, wl in zip(sym["punct_cutoff_prose_mask"], sym["word_lens"])
        ]
        out[q] = {
            "prompt_align": float(np.mean(cos_vals)),
            "early_punct_cut": float(np.mean(early_cuts)),
        }
    return out


def _calibrate_bge_drift(embedder: BGEEmbedder) -> dict[str, float]:
    """Synthetic drift calibration showing what BGE-M3 cosine does and does NOT catch."""
    prompt = "Explain why sleep consolidates memory in simple language."
    pairs = {
        "paraphrase_good": "Sleep helps strengthen neural connections formed while learning during the day, stabilizing memories.",
        "topic_echo_false": "Why sleep consolidates memory in simple language: bananas grow in outer space on Tuesday.",
        "numeric_entity_flip": "Sleep never happens in humans; memory consolidation only occurs in Mars rocks at 999 Celsius.",
        "off_topic": "Here is a chocolate chip cookie recipe preheating the oven to 350 degrees.",
    }
    embs = _l2_normalize(embedder.encode([prompt] + list(pairs.values()), batch_size=8, max_length=128))
    p_e = embs[0]
    return {k: round(float(np.dot(p_e, embs[i + 1])), 4) for i, k in enumerate(pairs)}


def _analyze_short_suite(run_dir: Path, ds_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    pred_p = run_dir / "predictions.jsonl"
    if not pred_p.exists():
        return {}
    meta_p = run_dir / "run_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    rows = [json.loads(ln) for ln in pred_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    per_prompt_comp: list[float] = []
    per_prompt_over: list[float] = []
    per_prompt_words: list[float] = []
    per_prompt_rep4: list[float] = []
    by_cat: dict[str, list[float]] = {}
    for row in rows:
        item = ds_index[row["id"]]
        cat = str(item.get("category", "other"))
        preds = row["predictions"]
        evals = [evaluate_short_answer_compliance(p, item) for p in preds]
        sym = classify_sample_validity_symmetric(preds, max_rep4=0.05, short_word_thresh=12)
        c_rate = float(np.mean([1.0 if e["compliant"] else 0.0 for e in evals]))
        o_rate = float(np.mean([1.0 if e["overshoot"] else 0.0 for e in evals]))
        w_mean = float(np.mean([e["word_len"] for e in evals]))
        r_mean = float(np.mean(sym["rep4_per_sample"]))
        per_prompt_comp.append(c_rate)
        per_prompt_over.append(o_rate)
        per_prompt_words.append(w_mean)
        per_prompt_rep4.append(r_mean)
        by_cat.setdefault(cat, []).append(c_rate)
    return {
        "n_prompts": len(rows),
        "compliance": bootstrap_ci(per_prompt_comp, n_boot=2000, seed=42),
        "overshoot": bootstrap_ci(per_prompt_over, n_boot=2000, seed=42),
        "mean_words": bootstrap_ci(per_prompt_words, n_boot=2000, seed=42),
        "mean_rep4": bootstrap_ci(per_prompt_rep4, n_boot=2000, seed=42),
        "mean_nfe": meta.get("mean_nfe"),
        "by_category_compliance": {k: float(np.mean(v)) for k, v in sorted(by_cat.items())},
    }


def _summarize_main_run(
    rn: str,
    run_dir: Path,
    per_prompt: dict[str, Any],
    align_map: dict[str, dict[str, float]],
    eval_rec: dict[str, Any] | None,
    inf_qids: list[str],
    cov_qids: list[str],
    n_boot: int,
) -> dict[str, Any]:
    meta = per_prompt["meta"]
    ic_eval = (eval_rec or {}).get("infinity_chat", {})

    def _ci(m: str) -> dict[str, Any]:
        mp = _metric_map(per_prompt, m, inf_qids, cov_qids)
        return bootstrap_ci([mp[q] for q in sorted(mp)], n_boot=n_boot, seed=42)

    align_vals = [align_map[q]["prompt_align"] for q in inf_qids if q in align_map]
    ecut_vals = [align_map[q]["early_punct_cut"] for q in inf_qids if q in align_map]
    mean_nfe = meta.get("mean_nfe")
    return {
        "run_name": rn,
        "arch": meta.get("arch"),
        "alg": meta.get("alg"),
        "uncond_vs_05": _ci("uncond_vs_05"),
        "sym_clean_rate": _ci("sym_clean_rate"),
        "valid_pair_frac_sym": _ci("valid_pair_frac_sym"),
        "cond_dissim_sym": _ci("cond_dissim_sym"),
        "sym_valid_pair": _ci("valid_pair_div_sym"),
        "sym_vs_m4": _ci("valid_vs05_sym_m4"),
        "short_lt12w": _ci("short_output_rate"),
        "short_act_lt16": _ci("short_actlen_rate"),
        "early_punct_cut": bootstrap_ci(ecut_vals, n_boot=n_boot, seed=42) if ecut_vals else {"mean": float("nan")},
        "prompt_align": bootstrap_ci(align_vals, n_boot=n_boot, seed=42) if align_vals else {"mean": float("nan")},
        "mean_words": _ci("mean_words"),
        "mean_rep4": _ci("mean_rep4"),
        "refusal_rate": _ci("refusal_rate"),
        "covqa_norm_recall": _ci("covqa_norm_recall"),
        "covqa_precision": _ci("covqa_precision"),
        "prompt_macro_geoppl": float(ic_eval.get("corpus_geomean_ppl", {}).get("mean", float("nan"))),
        "distinct_2": float(ic_eval.get("distinct_2", {}).get("mean", float("nan"))),
        "mean_nfe_infchat": float(mean_nfe) if mean_nfe is not None else float("nan"),
        "run_sec": meta.get("run_sec"),
    }


def _fmt(v: Any, dec: int = 3) -> str:
    if isinstance(v, dict):
        v = v.get("mean", float("nan"))
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{float(v):.{dec}f}"


def _render_main_table(rows: list[dict[str, Any]]) -> list[str]:
    hdr = "| Run | `SymClean%` | `PairFrac` | `CondDissim` | **`SymValidPair`** | `SymVS m=4 (n)` | `Short<12w` | `EarlyCut` | `Rep4%` | `Align` | `MacroGeoPPL` | `InfNFE` | `Cov NormRec / Prec` |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    out = [hdr, sep]
    for r in rows:
        m4 = f"{_fmt(r['sym_vs_m4'])} ({int(r['sym_vs_m4'].get('n', 0))})"
        cov = f"{_fmt(r['covqa_norm_recall'])} / {_fmt(r['covqa_precision'])}"
        out.append(
            f"| `{r['run_name']}` | {_fmt(r['sym_clean_rate'])} | {_fmt(r['valid_pair_frac_sym'])} | "
            f"{_fmt(r['cond_dissim_sym'])} | **{_fmt(r['sym_valid_pair'])}** | {m4} | "
            f"{_fmt(r['short_lt12w'])} | {_fmt(r['early_punct_cut'])} | {_fmt(r['mean_rep4'])} | "
            f"{_fmt(r['prompt_align'])} | {_fmt(r['prompt_macro_geoppl'], 2)} | "
            f"{_fmt(r['mean_nfe_infchat'], 1)} | {cov} |"
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze WS-5 Stage 1, Stage 2, Short Suite, and WS-3 BF16.")
    parser.add_argument("--ws5-dir", default="results/phase_a5_ws5")
    parser.add_argument("--eval-json", default="results/phase_a5_ws5/ws5_eval.json")
    parser.add_argument("--device", default=None)
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--n-perm", type=int, default=5000)
    args = parser.parse_args()

    proto = load_protocol("configs/r6_protocol.yaml")
    ds_index = _build_full_ds_index()
    ws5_dir = Path(args.ws5_dir)
    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))

    # Discover all run directories inside ws5_dir (s1_dream, s1_llada, s2_dream, s2_llada)
    run_dirs: dict[str, Path] = {}
    for pred in sorted(ws5_dir.rglob("predictions.jsonl")):
        run_dirs[pred.parent.name] = pred.parent

    # Also locate existing fm4_30 references if present
    for ref_root in (Path("results/phase_a5_plus/ws2_runs"), Path("results/phase_a5/all_runs"), Path("results/phase_a_bf16/all_runs")):
        if ref_root.exists():
            for d in ref_root.iterdir():
                if d.is_dir() and (d / "predictions.jsonl").exists() and d.name not in run_dirs:
                    run_dirs[d.name] = d

    eval_idx = _load_eval_index([Path(args.eval_json), Path("results/phase_a5_plus/ws2_eval.json")])
    embedder_id = proto.get("models", {}).get("evaluator", {}).get("embedder", "BAAI/bge-m3")
    embedder = BGEEmbedder(embedder_id, device=args.device)

    s1_names = [n for n in sorted(run_dirs) if n.startswith("ws5_dream_") or n.startswith("ws5_llada_")]
    s2_val_names = [n for n in sorted(run_dirs) if n.startswith("ws5_val_")]
    s2_short_names = [n for n in sorted(run_dirs) if n.startswith("ws5_short_")]

    fm4_inf_qids = sorted(manifest["splits"]["infinity_chat100"]["fm4_subset"])
    fm4_cov_qids = sorted(manifest["splits"]["coverageqa"]["fm4_subset"])
    val_inf_qids = sorted(manifest["splits"]["infinity_chat100"]["val_unseen"])
    val_cov_qids = sorted(manifest["splits"]["coverageqa"]["val_unseen"])

    cache: dict[str, dict[str, Any]] = {}
    align_cache: dict[str, dict[str, dict[str, float]]] = {}
    short_summaries: dict[str, Any] = {}
    try:
        drift_cal = _calibrate_bge_drift(embedder)
        for idx, rn in enumerate(s1_names + s2_val_names, 1):
            rdir = run_dirs[rn]
            cache[rn] = _compute_run_per_prompt(rdir, embedder, ds_index, proto, batch_size=32)
            qlist = val_inf_qids if rn.startswith("ws5_val_") else fm4_inf_qids
            align_cache[rn] = _compute_inf_prompt_alignment_and_early_cut(rdir, embedder, ds_index, qlist)
            print(f"[ws5-analyze] ({idx}/{len(s1_names) + len(s2_val_names)}) {rn}")
    finally:
        embedder.unload()

    for rn in s2_short_names:
        short_summaries[rn] = _analyze_short_suite(run_dirs[rn], ds_index)

    s1_rows = {
        rn: _summarize_main_run(rn, run_dirs[rn], cache[rn], align_cache[rn], eval_idx.get(rn), fm4_inf_qids, fm4_cov_qids, args.n_boot)
        for rn in s1_names
    }
    s2_val_rows = {
        rn: _summarize_main_run(rn, run_dirs[rn], cache[rn], align_cache[rn], eval_idx.get(rn), val_inf_qids, val_cov_qids, args.n_boot)
        for rn in s2_val_names
    }

    # 2x2 factorial EOSER x TAPS interactions on Stage 1 (fm4_30)
    s1_cells = {
        "Dream_Tfull": ("ws5_dream_c00_tfull", "ws5_dream_c10_eoser_tfull", "ws5_dream_c01_taps_tfull", "ws5_dream_c11_combo_tfull"),
        "Dream_Thalf": ("ws5_dream_c00_thalf", "ws5_dream_c10_eoser_thalf", "ws5_dream_c01_taps_thalf", "ws5_dream_c11_combo_thalf"),
        "LLaDA_Tfull": ("ws5_llada_c00_tfull", "ws5_llada_c10_eoser_tfull", "ws5_llada_c01_taps_tfull", "ws5_llada_c11_combo_tfull"),
        "LLaDA_Thalf": ("ws5_llada_c00_thalf", "ws5_llada_c10_eoser_thalf", "ws5_llada_c01_taps_thalf", "ws5_llada_c11_combo_thalf"),
    }
    s1_factorial: dict[str, Any] = {}
    for key, (r00, r10, r01, r11) in s1_cells.items():
        if all(r in cache for r in (r00, r10, r01, r11)):
            s1_factorial[key] = {}
            for m in ("valid_pair_div_sym", "valid_pair_frac_sym", "cond_dissim_sym", "sym_clean_rate", "short_output_rate", "mean_rep4", "covqa_norm_recall"):
                s1_factorial[key][m] = compute_2x2_interaction(
                    _metric_map(cache[r00], m, fm4_inf_qids, fm4_cov_qids),
                    _metric_map(cache[r10], m, fm4_inf_qids, fm4_cov_qids),
                    _metric_map(cache[r01], m, fm4_inf_qids, fm4_cov_qids),
                    _metric_map(cache[r11], m, fm4_inf_qids, fm4_cov_qids),
                    n_perm=args.n_perm,
                    seed=42,
                )

    # Pairwise val_unseen contrasts (C11 vs C00, ON+ON, const05, DAEDAL, LTR, AR)
    val_contrast_pairs = []
    for arch, ar_name in (("dream", "ws5_val_qwen_ar_t10"), ("llada", "ws5_val_llama_ar_t10")):
        pairs = [
            (f"{arch}_c00_vs_c11_thalf", f"ws5_val_{arch}_c00_thalf", f"ws5_val_{arch}_c11_thalf"),
            (f"{arch}_on_on_vs_c11_thalf", f"ws5_val_{arch}_on_on_thalf", f"ws5_val_{arch}_c11_thalf"),
            (f"{arch}_const05_vs_c11_thalf", f"ws5_val_{arch}_const05_tfull", f"ws5_val_{arch}_c11_thalf"),
            (f"{arch}_daedal_vs_c11_thalf", f"ws5_val_{arch}_daedal", f"ws5_val_{arch}_c11_thalf"),
            (f"{arch}_ltr_vs_c11_thalf", f"ws5_val_{arch}_ltr_thalf", f"ws5_val_{arch}_c11_thalf"),
            (f"{arch}_c11_thalf_vs_ar", f"ws5_val_{arch}_c11_thalf", ar_name),
            (f"{arch}_c11_tfull_vs_ar", f"ws5_val_{arch}_c11_tfull", ar_name),
        ]
        val_contrast_pairs.extend([p for p in pairs if p[1] in cache and p[2] in cache])
    val_contrasts = _run_contrast_family(val_contrast_pairs, cache, val_inf_qids, val_cov_qids, args.n_perm) if val_contrast_pairs else {}

    # Load WS-3 BF16 summaries if present
    ws3_summaries: dict[str, Any] = {}
    for arch in ("dream", "llada"):
        p = ws5_dir / "ws5_ws3_bf16" / f"ws3_{arch}_bf16.json"
        if p.exists():
            ws3_summaries[arch] = json.loads(p.read_text(encoding="utf-8"))

    report = {
        "bge_drift_calibration": drift_cal,
        "stage1_fm4_30": s1_rows,
        "stage1_factorial_2x2": s1_factorial,
        "stage2_val_unseen": s2_val_rows,
        "stage2_val_contrasts": val_contrasts,
        "stage2_short_suite": short_summaries,
        "ws3_bf16": ws3_summaries,
    }
    (ws5_dir / "ws5_complete_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# WS-5 Complete Empirical Report (`2×2` Factorial `EOSER × TAPS`, `val_unseen`, `Short Suite`, & `WS-3 BF16`)",
        "",
        "## 0. BGE-M3 Synthetic Drift Calibration (`Prompt–Response Cosine` Sanity)",
        "",
        "```json",
        json.dumps(drift_cal, indent=2),
        "```",
        "",
        "## 1. Stage 1 — `2×2` Factorial `EOSER × TAPS` on `fm4_30` (`maskgit_plus` shared base + Native Sanity)",
        "",
        *_render_main_table([s1_rows[k] for k in sorted(s1_rows)]),
        "",
        "## 2. Stage 2 — Truly Unseen Validation (`val_unseen`: `20 CovQA + 20 InfChat`, `K=8`)",
        "",
        *_render_main_table([s2_val_rows[k] for k in sorted(s2_val_rows)]),
        "",
        "## 3. Expanded Short-Answer Constraint Suite (`24q`, `K=8`)",
        "",
        "| Run | `Compliance` `[95% CI]` | `Overshoot` | `MeanWords` | `Rep4%` | `MeanNFE` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rn in sorted(short_summaries):
        ss = short_summaries[rn]
        c = ss["compliance"]
        o = ss["overshoot"]
        w = ss["mean_words"]
        r4 = ss["mean_rep4"]
        md.append(
            f"| `{rn}` | **{c['mean']:.3f}** [{c['ci_low']:.3f}, {c['ci_high']:.3f}] | "
            f"{o['mean']:.3f} | {w['mean']:.1f} | {r4['mean']:.3f} | {_fmt(ss.get('mean_nfe'), 1)} |"
        )
    if val_contrasts:
        md.extend([
            "",
            "## 4. `val_unseen` Paired Contrasts (`p_holm`, Prompt-Level)",
            "",
            "| Contrast (`B - A`) | Metric | `n_common` | `A -> B` | `Diff [95% CI]` | `p_holm` |",
            "| :--- | :--- | :---: | :---: | :---: | :---: |",
        ])
        for clbl, cmap in val_contrasts.items():
            for m in ("valid_pair_div_sym", "sym_clean_rate", "mean_rep4", "short_output_rate", "covqa_norm_recall"):
                c = cmap[m]
                if not np.isfinite(c["diff_mean"]):
                    continue
                md.append(
                    f"| `{clbl}` | `{m}` | {c['n_common']} | {c['mean_a']:.3f} -> {c['mean_b']:.3f} | "
                    f"{c['diff_mean']:+.3f} [{c['diff_ci_low']:+.3f}, {c['diff_ci_high']:+.3f}] | {c['p_holm']:.4f} |"
                )

    (ws5_dir / "WS5_COMPLETE_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[ws5-analyze] Wrote {ws5_dir / 'ws5_complete_report.json'} and {ws5_dir / 'WS5_COMPLETE_REPORT.md'}")


if __name__ == "__main__":
    main()
