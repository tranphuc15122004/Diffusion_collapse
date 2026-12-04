"""Synthesize WS-2a/b/c/d Modal runs with WS-1 H1/H2 metrics, Mistral GeoPPL, NFE, and H_tilde_pi."""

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
    _load_ds_index,
    _metric_map,
    _run_contrast_family,
)
from src.data_utils import load_protocol
from src.metrics.diversity import BGEEmbedder
from src.metrics.stats import bootstrap_ci


def _load_eval_index(paths: list[Path]) -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    for p in paths:
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for r in data.get("runs", []):
            idx[r["run_name"]] = r
    return idx


def _mean_sel_entropy(run_dir: Path, inf_qids: list[str]) -> float:
    vals: list[float] = []
    traj_dir = run_dir / "trajectories"
    for q in inf_qids:
        npzp = traj_dir / f"{q}.npz"
        if not npzp.exists():
            continue
        npz = np.load(npzp)
        if "step_sel_entropy" in npz:
            arr = npz["step_sel_entropy"].astype(np.float64)
            if arr.size > 0:
                vals.append(float(np.mean(arr)))
    return float(np.mean(vals)) if vals else float("nan")


def _extract_run_row(
    rn: str,
    run_dir: Path,
    per_prompt: dict[str, Any],
    eval_rec: dict[str, Any] | None,
    inf_qids: list[str],
    cov_qids: list[str],
    n_boot: int,
) -> dict[str, Any]:
    meta = per_prompt["meta"]
    ic_eval = (eval_rec or {}).get("infinity_chat", {})
    cq_eval = (eval_rec or {}).get("coverageqa", {})

    def _ci(m: str) -> dict[str, Any]:
        mp = _metric_map(per_prompt, m, inf_qids, cov_qids)
        return bootstrap_ci([mp[q] for q in sorted(mp)], n_boot=n_boot, seed=42)

    m4 = _ci("valid_vs05_clean_m4")
    # Derive InfChat Mean NFE from meta
    if meta.get("mean_nfe") is not None:
        mean_nfe = float(meta["mean_nfe"])
    elif meta.get("steps") and int(meta["steps"]) > 0:
        mean_nfe = float(meta["steps"])
    elif meta.get("steps_ratio"):
        mean_nfe = float(round(128 * float(meta["steps_ratio"]), 1))
    else:
        mean_nfe = 128.0 if meta.get("arch") != "ar" else float("nan")

    return {
        "run_name": rn,
        "arch": meta.get("arch"),
        "alg": meta.get("alg"),
        "uncond_vs_05": _ci("uncond_vs_05")["mean"],
        "sub_rate": _ci("sub_rate")["mean"],
        "clean_valid_rate": _ci("clean_valid_rate")["mean"],
        "valid_pair_div_clean": _ci("valid_pair_div_clean")["mean"],
        "valid_vs05_clean_m4": m4["mean"],
        "valid_vs05_clean_m4_n": int(m4["n"]),
        "sym_clean_rate": _ci("sym_clean_rate")["mean"],
        "valid_pair_frac_sym": _ci("valid_pair_frac_sym")["mean"],
        "cond_dissim_sym": _ci("cond_dissim_sym")["mean"],
        "valid_pair_div_sym": _ci("valid_pair_div_sym")["mean"],
        "valid_vs05_sym_m4": _ci("valid_vs05_sym_m4")["mean"],
        "valid_vs05_sym_m4_n": int(_ci("valid_vs05_sym_m4")["n"]),
        "short_output_rate": _ci("short_output_rate")["mean"],
        "short_actlen_rate": _ci("short_actlen_rate")["mean"],
        "punct_cutoff_prose_rate": _ci("punct_cutoff_prose_rate")["mean"],
        "prefix_vs05_w32_all": _ci("prefix_vs05_w32_all")["mean"],
        "mean_words": _ci("mean_words")["mean"],
        "mean_rep4": _ci("mean_rep4")["mean"],
        "covqa_norm_recall": _ci("covqa_norm_recall")["mean"],
        "covqa_precision": _ci("covqa_precision")["mean"],
        "act_len": float(ic_eval.get("mean_active_tokens", {}).get("mean", float("nan"))),
        "trunc_rate": float(ic_eval.get("trunc_rate", {}).get("mean", float("nan"))),
        "prompt_macro_geoppl": float(ic_eval.get("corpus_geomean_ppl", {}).get("mean", float("nan"))),
        "distinct_2": float(ic_eval.get("distinct_2", {}).get("mean", float("nan"))),
        "mean_nfe_infchat": mean_nfe,
        "mean_h_tilde_pi": _mean_sel_entropy(run_dir, inf_qids),
        "covqa_eval_norm_recall": float(cq_eval.get("normalized_recall", {}).get("mean", float("nan"))),
    }


def _fmt(val: float, dec: int = 3) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return f"{val:.{dec}f}"


def _render_table(rows: list[dict[str, Any]], include_h_pi: bool = False) -> list[str]:
    hdr = "| Run | `Uncond VS` | `SymClean%` | `PairFrac` | `CondDissim` | `SymValidPair` | `SymVS m=4 (n)` | `LegacyValidPair` | `Short<12w` | `ShortAct<16` | `PunctCut` | `Rep4%` | `ActLen` | `MacroGeoPPL` | `InfNFE` |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    if include_h_pi:
        hdr += " `H_tilde_pi` |"
        sep += " :---: |"
    hdr += " `Cov NormRec` | `Cov Prec` |"
    sep += " :---: | :---: |"
    lines = [hdr, sep]
    for r in rows:
        sm4_str = f"{_fmt(r['valid_vs05_sym_m4'])} ({r['valid_vs05_sym_m4_n']})"
        row = (
            f"| `{r['run_name']}` | {_fmt(r['uncond_vs_05'])} | {_fmt(r['sym_clean_rate'])} | "
            f"{_fmt(r['valid_pair_frac_sym'])} | {_fmt(r['cond_dissim_sym'])} | **{_fmt(r['valid_pair_div_sym'])}** | "
            f"{sm4_str} | {_fmt(r['valid_pair_div_clean'])} | {_fmt(r['short_output_rate'])} | "
            f"{_fmt(r['short_actlen_rate'])} | {_fmt(r['punct_cutoff_prose_rate'])} | "
            f"{_fmt(r['mean_rep4'])} | {_fmt(r['act_len'], 1)} | "
            f"{_fmt(r['prompt_macro_geoppl'], 2)} | {_fmt(r['mean_nfe_infchat'], 1)} |"
        )
        if include_h_pi:
            row += f" {_fmt(r['mean_h_tilde_pi'])} |"
        row += f" {_fmt(r['covqa_norm_recall'])} | {_fmt(r['covqa_precision'])} |"
        lines.append(row)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze WS-2 runs + WS-1 baselines.")
    parser.add_argument("--ws2-runs-dir", default="results/phase_a5_plus/ws2_runs")
    parser.add_argument("--ws2-eval-json", default="results/phase_a5_plus/ws2_eval.json")
    parser.add_argument("--out-dir", default="results/phase_a5_plus")
    parser.add_argument("--device", default=None)
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--n-perm", type=int, default=5000)
    args = parser.parse_args()

    proto = load_protocol("configs/r6_protocol.yaml")
    ds_index = _load_ds_index()
    ws2_dir = Path(args.ws2_runs_dir)
    roots = [
        ws2_dir,
        Path("results/phase_a5/all_runs"),
        Path("results/phase_a_bf16/all_runs"),
    ]
    eval_idx = _load_eval_index([
        Path(args.ws2_eval_json),
        Path("results/phase_a5/phase_a5_eval.json"),
        Path("results/phase_a_bf16/all_runs/phase_a_bf16_eval.json"),
    ])

    def _find(rn: str) -> Path:
        for rt in roots:
            c = rt / rn
            if (c / "predictions.jsonl").exists():
                return c
        raise FileNotFoundError(f"Missing run {rn}")

    # Canonical fm4_30 InfChat & CovQA IDs
    ref_rows = [json.loads(ln) for ln in (_find("fact_dream_entropy_eos35_algtemp10") / "predictions.jsonl").read_text().splitlines() if ln.strip()]
    inf_qids = sorted(r["id"] for r in ref_rows if r["dataset"] == "infinity_chat100")
    cov_qids = sorted(r["id"] for r in ref_rows if r["dataset"] == "coverageqa")

    ws2_names = sorted(d.name for d in ws2_dir.iterdir() if d.is_dir() and (d / "predictions.jsonl").exists())
    baseline_names = [
        "fm4_dream_inst_entropy",
        "fm4_dream_inst_maskgit_plus",
        "fm4_dream_inst_semi_ar_b32",
        "fm4_dream_inst_origin",
        "fact_dream_entropy_eos35_algtemp00",
        "fact_dream_entropy_eos35_algtemp10",
        "fact_dream_maskgit_eos35_algtemp10",
        "a3_dream_inst_bf16_explicit_ltr_s64",
        "qwen_inst_ar_t10",
        "fm4_llada_inst_entropy",
        "fm4_llada_inst_maskgit_plus",
        "fm4_llada_inst_semi_ar_b32",
        "fm4_llada_inst_origin",
        "probe1_llada_entropy_eos35",
        "fact_llada_entropy_eos35_algtemp10",
        "fact_llada_maskgit_eos35_algtemp10",
        "llama_inst_ar_t10",
    ]
    all_runs = ws2_names + baseline_names
    embedder_id = proto.get("models", {}).get("evaluator", {}).get("embedder", "BAAI/bge-m3")
    embedder = BGEEmbedder(embedder_id, device=args.device)
    cache: dict[str, dict[str, Any]] = {}
    dir_map: dict[str, Path] = {}
    try:
        for idx, rn in enumerate(all_runs, 1):
            rdir = _find(rn)
            dir_map[rn] = rdir
            cache[rn] = _compute_run_per_prompt(rdir, embedder, ds_index, proto, batch_size=32)
            print(f"[ws2-analyze] ({idx}/{len(all_runs)}) encoded {rn}")
    finally:
        embedder.unload()

    table_rows = {
        rn: _extract_run_row(rn, dir_map[rn], cache[rn], eval_idx.get(rn), inf_qids, cov_qids, args.n_boot)
        for rn in all_runs
    }

    t1_dream = [
        "fm4_dream_inst_entropy", "fm4_dream_inst_maskgit_plus", "fm4_dream_inst_semi_ar_b32",
        "ws2_dream_tpp_off", "ws2_dream_tpp_eos35", "ws2_dream_egi_off", "ws2_dream_egi_eos35",
        "ws2_dream_daedal", "a3_dream_inst_bf16_explicit_ltr_s64",
        "fact_dream_entropy_eos35_algtemp10", "fact_dream_maskgit_eos35_algtemp10", "qwen_inst_ar_t10",
    ]
    t1_llada = [
        "fm4_llada_inst_entropy", "fm4_llada_inst_maskgit_plus", "fm4_llada_inst_semi_ar_b32",
        "ws2_llada_tpp_off", "ws2_llada_tpp_eos35", "ws2_llada_egi_off", "ws2_llada_egi_eos35",
        "ws2_llada_daedal", "ws2_llada_explicit_ltr",
        "fact_llada_entropy_eos35_algtemp10", "fact_llada_maskgit_eos35_algtemp10", "llama_inst_ar_t10",
    ]
    t2_par_dream = [
        "ws2_dream_par05_explicit_ltr", "ws2_dream_par05_entropy",
        "ws2_dream_par05_tpp", "ws2_dream_par05_egi", "ws2_dream_par05_entropy_on_on",
    ]
    t2_par_llada = [
        "ws2_llada_par05_explicit_ltr", "ws2_llada_par05_entropy",
        "ws2_llada_par05_tpp", "ws2_llada_par05_egi", "ws2_llada_par05_entropy_on_on",
    ]
    t3_timing_dream = [
        "fact_dream_entropy_eos35_algtemp00", "ws2d_dream_high_to_low", "ws2d_dream_low_to_high",
        "ws2d_dream_const05", "ws2d_dream_first_step", "fact_dream_entropy_eos35_algtemp10",
    ]
    t3_timing_llada = [
        "probe1_llada_entropy_eos35", "ws2d_llada_high_to_low", "ws2d_llada_low_to_high",
        "ws2d_llada_const05", "ws2d_llada_first_step", "fact_llada_entropy_eos35_algtemp10",
    ]

    contrasts = {
        "ws2_parallel_T_half": _run_contrast_family(
            [
                ("dream_par05_ltr_vs_on_on", "ws2_dream_par05_explicit_ltr", "ws2_dream_par05_entropy_on_on"),
                ("dream_par05_ltr_vs_tpp", "ws2_dream_par05_explicit_ltr", "ws2_dream_par05_tpp"),
                ("dream_par05_ltr_vs_egi", "ws2_dream_par05_explicit_ltr", "ws2_dream_par05_egi"),
                ("llada_par05_ltr_vs_on_on", "ws2_llada_par05_explicit_ltr", "ws2_llada_par05_entropy_on_on"),
                ("llada_par05_ltr_vs_tpp", "ws2_llada_par05_explicit_ltr", "ws2_llada_par05_tpp"),
                ("llada_par05_ltr_vs_egi", "ws2_llada_par05_explicit_ltr", "ws2_llada_par05_egi"),
            ],
            cache,
            inf_qids,
            cov_qids,
            args.n_perm,
        ),
        "ws2_t_full_baselines_vs_on_on": _run_contrast_family(
            [
                ("dream_daedal_vs_on_on", "ws2_dream_daedal", "fact_dream_entropy_eos35_algtemp10"),
                ("dream_egi_off_vs_on_on", "ws2_dream_egi_off", "fact_dream_entropy_eos35_algtemp10"),
                ("dream_tpp_off_vs_on_on", "ws2_dream_tpp_off", "fact_dream_entropy_eos35_algtemp10"),
                ("llada_daedal_vs_on_on", "ws2_llada_daedal", "fact_llada_entropy_eos35_algtemp10"),
                ("llada_ltr_vs_on_on", "ws2_llada_explicit_ltr", "fact_llada_entropy_eos35_algtemp10"),
                ("llada_egi_off_vs_on_on", "ws2_llada_egi_off", "fact_llada_entropy_eos35_algtemp10"),
            ],
            cache,
            inf_qids,
            cov_qids,
            args.n_perm,
        ),
        "ws2d_timing_vs_const05_and_on_on": _run_contrast_family(
            [
                ("dream_const05_vs_h2l", "ws2d_dream_const05", "ws2d_dream_high_to_low"),
                ("dream_const05_vs_l2h", "ws2d_dream_const05", "ws2d_dream_low_to_high"),
                ("dream_const05_vs_first", "ws2d_dream_const05", "ws2d_dream_first_step"),
                ("llada_const05_vs_h2l", "ws2d_llada_const05", "ws2d_llada_high_to_low"),
                ("llada_const05_vs_l2h", "ws2d_llada_const05", "ws2d_llada_low_to_high"),
                ("llada_const05_vs_first", "ws2d_llada_const05", "ws2d_llada_first_step"),
            ],
            cache,
            inf_qids,
            cov_qids,
            args.n_perm,
        ),
    }

    md_lines = [
        "# WS-2 Complete Analysis (`T=L`, `DAEDAL`, Parallel `T=L/2` Iso-NFE, & Noise Timing)",
        "",
        "> **Split:** `fm4_30` (10 CovQA + 10 InfChat, `K=8`, `BF16+FP32`). Note: `InfNFE` reflects InfChat forward passes (`T=128` full, `64` parallel, dynamic for `DAEDAL`).",
        "",
        "## Table 1A — WS-2a/b (`T=L` Baselines vs `TPP`, `EGI`, `DAEDAL`, `Explicit LTR`): Dream-7B-Instruct",
        "",
        *_render_table([table_rows[r] for r in t1_dream if r in table_rows]),
        "",
        "## Table 1B — WS-2a/b (`T=L` Baselines vs `TPP`, `EGI`, `DAEDAL`, `Explicit LTR`): LLaDA-8B-Instruct",
        "",
        *_render_table([table_rows[r] for r in t1_llada if r in table_rows]),
        "",
        "## Table 2 — WS-2c Parallel `T = L/2` Iso-NFE Matrix (`64` steps InfChat / `32` steps CovQA)",
        "",
        "### Dream-7B-Instruct (`T = L/2`)",
        "",
        *_render_table([table_rows[r] for r in t2_par_dream if r in table_rows]),
        "",
        "### LLaDA-8B-Instruct (`T = L/2`)",
        "",
        *_render_table([table_rows[r] for r in t2_par_llada if r in table_rows]),
        "",
        "## Table 3 — WS-2d Noise Timing Controls (`entropy + eos35`, mean temperature `0.5` & normalized selection entropy `H_tilde_pi`)",
        "",
        "### Dream-7B-Instruct",
        "",
        *_render_table([table_rows[r] for r in t3_timing_dream if r in table_rows], include_h_pi=True),
        "",
        "### LLaDA-8B-Instruct",
        "",
        *_render_table([table_rows[r] for r in t3_timing_llada if r in table_rows], include_h_pi=True),
        "",
        "## 4. Paired Common-Support Contrasts (`p_holm`)",
        "",
    ]
    for fam_name, fam in contrasts.items():
        md_lines.extend([
            f"### `{fam_name}`",
            "",
            "| Contrast (`B - A`) | Metric | `n_common` | `A -> B` | `Diff [95% CI]` | `p_raw` | `p_holm` |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for c_label, c_map in fam.items():
            for metric in ["uncond_vs_05", "valid_pair_div_sym", "valid_pair_frac_sym", "cond_dissim_sym", "valid_vs05_sym_m4", "sym_clean_rate", "valid_pair_div_clean", "valid_vs05_clean_m4", "mean_rep4", "clean_valid_rate", "covqa_norm_recall"]:
                c = c_map[metric]
                ci_str = f"{c['diff_mean']:+.3f} [{c['diff_ci_low']:+.3f}, {c['diff_ci_high']:+.3f}]" if np.isfinite(c["diff_mean"]) else "—"
                ab_str = f"{c['mean_a']:.3f} -> {c['mean_b']:.3f}" if np.isfinite(c["mean_a"]) else "—"
                pr = f"{c['p_value']:.4f}" if np.isfinite(c["p_value"]) else "—"
                ph = f"{c['p_holm']:.4f}" if np.isfinite(c["p_holm"]) else "—"
                md_lines.append(f"| `{c_label}` | `{metric}` | {c['n_common']} | {ab_str} | {ci_str} | {pr} | {ph} |")
        md_lines.append("")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_out = out_dir / "ws2_complete_analysis.json"
    md_out = out_dir / "WS2_COMPLETE_ANALYSIS.md"
    json_out.write_text(json.dumps({"rows": table_rows, "contrasts": contrasts}, indent=2), encoding="utf-8")
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[ws2-analyze] Wrote {json_out} and {md_out}")


if __name__ == "__main__":
    main()
