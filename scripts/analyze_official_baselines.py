#!/usr/bin/env python3
"""Analyzer comparing unmodified official upstream baselines against M3 RAC(3,18) & Det."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_b0_closure import extract_covqa_matched_groups_per_question
from scripts.analyze_stage2f import (
    _cc_cluster_count,
    _greedy_cluster_count,
    _load_bge_embedder_offline_first,
)
from src.metrics.h1_h2 import per_sample_fourgram_repeat
from src.metrics.knowledge import classify_open_outcome_symmetric, is_short_output
from src.metrics.short_answer import evaluate_short_answer_compliance
from src.metrics.stats import bootstrap_ci, paired_permutation_test

RUN_DIR_RE = re.compile(r"^(dream_base|llada_base|dream|llada|qwen_inst|qwen_base|llama_inst|llama_base)_(covqa|infchat|short24|short30)_(.+)_s(\d+)$")


def _discover_runs(roots: list[Path]) -> dict[tuple[str, str, str], dict[int, Path]]:
    """Map (model, ds_short, arm) -> {seed: run_dir}."""
    found: dict[tuple[str, str, str], dict[int, Path]] = defaultdict(dict)
    for root_dir in roots:
        if not root_dir.exists():
            continue
        rollout_dir = root_dir / "rollout" if (root_dir / "rollout").is_dir() else root_dir
        for child in sorted(rollout_dir.iterdir()):
            if not child.is_dir():
                continue
            m = RUN_DIR_RE.match(child.name)
            if not m:
                continue
            if not (child / "predictions.jsonl").exists():
                continue
            model, ds_short, arm, seed_s = m.groups()
            key = (model, ds_short, arm)
            seed = int(seed_s)
            # First root wins (primary results_dir overrides ref_dir)
            if seed not in found[key]:
                found[key][seed] = child
    return found


def _load_covqa_meta(root: Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    p = root / "data" / "frozen" / "coverageqa.jsonl"
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                meta[str(rec["id"])] = rec
    return meta


def _load_short_meta(root: Path, split_mode: str) -> dict[str, dict[str, Any]]:
    fname = "short_test_30.jsonl" if split_mode == "phase_c" else "short_answer_suite.jsonl"
    p = root / "data" / fname
    meta: dict[str, dict[str, Any]] = {}
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                meta[str(rec["id"])] = rec
    return meta


def _read_meta(run_dir: Path) -> dict[str, Any]:
    mp = run_dir / "run_meta.json"
    if mp.exists():
        return json.loads(mp.read_text(encoding="utf-8"))
    return {}


def _score_infchat(run_dir: Path, encode_bge: Any | None, k: int = 8) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    per_prompt: dict[str, dict[str, Any]] = {}
    for r in rows:
        qid = str(r["id"])
        preds = list(r.get("predictions", []))[:k]
        n = len(preds)
        tot_pairs = n * (n - 1) // 2
        valid_texts: list[str] = []
        rep_vals: list[float] = []
        n_short = 0
        n_empty = 0
        for p in preds:
            s = (p or "").strip()
            if not s:
                n_empty += 1
            rep = float(per_sample_fourgram_repeat(s, n=4))
            rep_vals.append(rep)
            if classify_open_outcome_symmetric(s) == "substantive" and rep < 0.05:
                valid_texts.append(s)
            if is_short_output(s, 12):
                n_short += 1
        nv = len(valid_texts)
        f_val = (nv * (nv - 1) // 2) / float(tot_pairs) if tot_pairs > 0 else 0.0
        cond_d = float("nan")
        svp = float("nan")
        dk_g = float("nan")
        dk_cc = float("nan")
        if encode_bge is not None:
            if nv >= 2:
                vecs = encode_bge(valid_texts)
                sim = vecs @ vecs.T
                np.fill_diagonal(sim, 1.0)
                iu = np.triu_indices(nv, k=1)
                cond_d = float(np.mean(1.0 - sim[iu]))
                svp = float(f_val * cond_d)
                adj = sim >= 0.85
                dk_g = float(_greedy_cluster_count(adj))
                dk_cc = float(_cc_cluster_count(adj))
            else:
                svp = 0.0
                dk_g = float(nv)
                dk_cc = float(nv)
        per_prompt[qid] = {
            "clean_rate": float(nv / max(1, n)),
            "p_both": float(f_val),
            "cond_dissim": cond_d,
            "svp": svp,
            "dk_greedy": dk_g,
            "dk_cc": dk_cc,
            "rep4": float(np.mean(rep_vals)) if rep_vals else 0.0,
            "short_lt12w": float(n_short / max(1, n)),
            "empty_rate": float(n_empty / max(1, n)),
        }
    return per_prompt


def _score_covqa(run_dir: Path, covqa_meta: dict[str, dict[str, Any]], k: int = 8) -> dict[str, Any]:
    pred_p = run_dir / "predictions.jsonl"
    qd = extract_covqa_matched_groups_per_question(pred_p, covqa_meta, k_limit=k)
    per_prompt: dict[str, dict[str, Any]] = {}
    for qid, entry in qd.items():
        hits = list(entry["valid_hits"])
        gt_n = int(entry["n_groups_gt"])
        n_draws = max(1, int(entry["n_draws"]))
        n_groups = len(set(hits))
        per_prompt[qid] = {
            "recall": float(n_groups / max(1, gt_n)),
            "acc": float(len(hits) / float(n_draws)),
            "groups": float(n_groups),
            "hits": float(len(hits)),
        }
    return per_prompt


def _score_short(run_dir: Path, short_meta: dict[str, dict[str, Any]], k: int = 8) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    per_prompt: dict[str, dict[str, Any]] = {}
    for r in rows:
        qid = str(r["id"])
        if qid not in short_meta:
            continue
        preds = list(r.get("predictions", []))[:k]
        evals = [evaluate_short_answer_compliance(p or "", short_meta[qid]) for p in preds]
        per_prompt[qid] = {
            "compliance": float(np.mean([e["compliant"] for e in evals])),
            "rep4": float(np.mean([per_sample_fourgram_repeat(p or "", n=4) for p in preds])),
        }
    return per_prompt


def _avg_prompt_metric(seed_maps: dict[int, dict[str, dict[str, Any]]], metric: str) -> tuple[list[str], list[float]]:
    if not seed_maps:
        return [], []
    common_qids = sorted(set.intersection(*(set(m.keys()) for m in seed_maps.values())))
    vals: list[float] = []
    for qid in common_qids:
        xs = [seed_maps[s][qid][metric] for s in sorted(seed_maps.keys())]
        finite = [x for x in xs if isinstance(x, (int, float)) and np.isfinite(x)]
        vals.append(float(np.mean(finite)) if finite else float("nan"))
    return common_qids, vals


def _paired_contrast(
    a_seeds: dict[int, dict[str, dict[str, Any]]],
    b_seeds: dict[int, dict[str, dict[str, Any]]],
    metric: str,
) -> dict[str, Any] | None:
    common_seeds = sorted(set(a_seeds.keys()) & set(b_seeds.keys()))
    if not common_seeds:
        return None
    common_qids = sorted(set.intersection(*(set(a_seeds[s].keys()) & set(b_seeds[s].keys()) for s in common_seeds)))
    if len(common_qids) < 2:
        return None
    va: list[float] = []
    vb: list[float] = []
    for qid in common_qids:
        xa = [a_seeds[s][qid][metric] for s in common_seeds if np.isfinite(a_seeds[s][qid][metric])]
        xb = [b_seeds[s][qid][metric] for s in common_seeds if np.isfinite(b_seeds[s][qid][metric])]
        if len(xa) == len(common_seeds) and len(xb) == len(common_seeds):
            va.append(float(np.mean(xa)))
            vb.append(float(np.mean(xb)))
    if len(va) < 2:
        return None
    diffs = [x - y for x, y in zip(va, vb)]
    ci = bootstrap_ci(diffs, n_boot=5000, alpha=0.05, seed=42)
    pt = paired_permutation_test(vb, va, n_perm=10000, seed=42)
    return {
        "n_prompts": len(va),
        "seeds": common_seeds,
        "delta": float(np.mean(diffs)),
        "ci_low": float(ci["ci_low"]),
        "ci_high": float(ci["ci_high"]),
        "p_value": float(pt["p_value"]),
    }


def _fmt(v: float | None, fmt: str = ".4f") -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return format(v, fmt)


def _fmt_pct(v: float | None, fmt: str = ".2f") -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return f"{format(v * 100.0, fmt)}%"


def analyze(
    results_dir: Path,
    *,
    ref_dir: Path | None = None,
    split_mode: str = "dev",
    k: int = 8,
    no_bge: bool = False,
    device: str = "cuda",
) -> dict[str, Any]:
    roots = [results_dir]
    if ref_dir is not None:
        roots.append(ref_dir)
    found = _discover_runs(roots)
    if not found:
        raise FileNotFoundError(f"No completed runs found under {roots}")

    encode_bge = None
    if not no_bge:
        import torch

        eff_dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        encode_bge, _mod_bge = _load_bge_embedder_offline_first(ROOT, device=eff_dev)

    covqa_meta = _load_covqa_meta(ROOT)
    short_meta = _load_short_meta(ROOT, split_mode)
    short_key = "short30" if split_mode == "phase_c" else "short24"

    scored_inf: dict[tuple[str, str], dict[int, dict[str, dict[str, Any]]]] = defaultdict(dict)
    scored_cov: dict[tuple[str, str], dict[int, dict[str, dict[str, Any]]]] = defaultdict(dict)
    scored_sh: dict[tuple[str, str], dict[int, dict[str, dict[str, Any]]]] = defaultdict(dict)
    arm_meta: dict[tuple[str, str], dict[str, Any]] = {}

    for (model, ds_short, arm), seed_dirs in sorted(found.items()):
        for seed, rdir in sorted(seed_dirs.items()):
            meta = _read_meta(rdir)
            entry = arm_meta.setdefault(
                (model, arm),
                {"nfes": [], "vrams": [], "walls": [], "provenance": meta.get("official_baseline_provenance")},
            )
            if meta.get("mean_nfe") is not None:
                entry["nfes"].append(float(meta["mean_nfe"]))
            if meta.get("peak_vram_gb") is not None:
                entry["vrams"].append(float(meta["peak_vram_gb"]))
            if meta.get("run_sec") is not None:
                entry["walls"].append(float(meta["run_sec"]))
            if ds_short == "infchat":
                scored_inf[(model, arm)][seed] = _score_infchat(rdir, encode_bge, k=k)
            elif ds_short == "covqa":
                scored_cov[(model, arm)][seed] = _score_covqa(rdir, covqa_meta, k=k)
            elif ds_short in ("short24", "short30"):
                scored_sh[(model, arm)][seed] = _score_short(rdir, short_meta, k=k)

    models = sorted({m for (m, _) in arm_meta.keys()})
    summary: dict[str, Any] = {
        "split_mode": split_mode,
        "bge_enabled": not no_bge,
        "results_dir": str(results_dir),
        "ref_dir": str(ref_dir) if ref_dir else None,
        "models": {},
        "contrasts_m3_minus_arm": {},
        "contrasts_lf_hnr_minus_arm": {},
    }

    for model in models:
        arms = sorted(a for (m, a) in arm_meta.keys() if m == model)
        model_rows: dict[str, Any] = {}
        for arm in arms:
            inf_m = scored_inf.get((model, arm), {})
            cov_m = scored_cov.get((model, arm), {})
            sh_m = scored_sh.get((model, arm), {})
            am = arm_meta[(model, arm)]
            prov = am.get("provenance") or {}
            commit = prov.get("commit_sha")
            _, svp_v = _avg_prompt_metric(inf_m, "svp")
            _, pb_v = _avg_prompt_metric(inf_m, "p_both")
            _, cd_v = _avg_prompt_metric(inf_m, "cond_dissim")
            _, dk_v = _avg_prompt_metric(inf_m, "dk_greedy")
            _, cl_v = _avg_prompt_metric(inf_m, "clean_rate")
            _, rep_v = _avg_prompt_metric(inf_m, "rep4")
            _, rec_v = _avg_prompt_metric(cov_m, "recall")
            _, acc_v = _avg_prompt_metric(cov_m, "acc")
            _, grp_v = _avg_prompt_metric(cov_m, "groups")
            _, sh_v = _avg_prompt_metric(sh_m, "compliance")
            model_rows[arm] = {
                "source_commit": commit[:12] if isinstance(commit, str) else ("paper" if prov.get("source_type") == "paper_faithful_no_official_repo" else "internal"),
                "provenance": prov,
                "inf_svp": float(np.nanmean(svp_v)) if svp_v and np.isfinite(svp_v).any() else None,
                "inf_p_both": float(np.nanmean(pb_v)) if pb_v else None,
                "inf_cond_dissim": float(np.nanmean(cd_v)) if cd_v and np.isfinite(cd_v).any() else None,
                "inf_dk_greedy": float(np.nanmean(dk_v)) if dk_v and np.isfinite(dk_v).any() else None,
                "inf_clean": float(np.nanmean(cl_v)) if cl_v else None,
                "inf_rep4": float(np.nanmean(rep_v)) if rep_v else None,
                "cov_recall": float(np.nanmean(rec_v)) if rec_v else None,
                "cov_acc": float(np.nanmean(acc_v)) if acc_v else None,
                "cov_groups": float(np.nanmean(grp_v)) if grp_v else None,
                "short_compliance": float(np.nanmean(sh_v)) if sh_v else None,
                "mean_nfe": float(np.mean(am["nfes"])) if am["nfes"] else None,
                "peak_vram_gb": float(np.max(am["vrams"])) if am["vrams"] else None,
                "mean_wall_sec": float(np.mean(am["walls"])) if am["walls"] else None,
            }
        summary["models"][model] = model_rows

        m3_key = "m3_rac318" if "m3_rac318" in model_rows else ("b2_m3_rac318" if "b2_m3_rac318" in model_rows else None)
        if m3_key is not None:
            ct: dict[str, Any] = {}
            for arm in arms:
                if arm == m3_key:
                    continue
                ct[arm] = {
                    "inf_svp": _paired_contrast(scored_inf.get((model, m3_key), {}), scored_inf.get((model, arm), {}), "svp") if not no_bge else None,
                    "cov_recall": _paired_contrast(scored_cov.get((model, m3_key), {}), scored_cov.get((model, arm), {}), "recall"),
                    "cov_acc": _paired_contrast(scored_cov.get((model, m3_key), {}), scored_cov.get((model, arm), {}), "acc"),
                }
            summary["contrasts_m3_minus_arm"][model] = ct

        if "lf_hnr" in model_rows:
            ct_hnr: dict[str, Any] = {}
            for arm in arms:
                if arm == "lf_hnr":
                    continue
                ct_hnr[arm] = {
                    "inf_svp": _paired_contrast(scored_inf.get((model, "lf_hnr"), {}), scored_inf.get((model, arm), {}), "svp") if not no_bge else None,
                    "cov_recall": _paired_contrast(scored_cov.get((model, "lf_hnr"), {}), scored_cov.get((model, arm), {}), "recall"),
                    "cov_acc": _paired_contrast(scored_cov.get((model, "lf_hnr"), {}), scored_cov.get((model, arm), {}), "acc"),
                }
            summary["contrasts_lf_hnr_minus_arm"][model] = ct_hnr

    # Build Markdown report
    lines = [
        f"# Official Upstream Baselines Report (`{split_mode}`)",
        "",
        f"- **Results Dir:** `{results_dir}`",
        f"- **Ref Dir:** `{ref_dir}`" if ref_dir else "- **Ref Dir:** *(none)*",
        f"- **BGE-M3 Enabled:** `{not no_bge}`",
        "",
    ]
    for model, rows in summary["models"].items():
        lines.extend([
            f"## {model}",
            "",
            f"| Arm | Source | Inf SVP | P(both) | Cond Dissim | Distinct-K | Clean | Rep4 | Cov Recall@8 | Cov Acc | Groups | {short_key} | NFE | VRAM GB | Wall s |",
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for arm, r in rows.items():
            lines.append(
                f"| `{arm}` | `{r['source_commit']}` | {_fmt(r['inf_svp'])} | {_fmt(r['inf_p_both'])} | {_fmt(r['inf_cond_dissim'])} | "
                f"{_fmt(r['inf_dk_greedy'], '.2f')} | {_fmt(r['inf_clean'], '.3f')} | {_fmt_pct(r['inf_rep4'])} | "
                f"{_fmt_pct(r['cov_recall'])} | "
                f"{_fmt_pct(r['cov_acc'])} | {_fmt(r['cov_groups'], '.2f')} | "
                f"{_fmt_pct(r['short_compliance'])} | "
                f"{_fmt(r['mean_nfe'], '.1f')} | {_fmt(r['peak_vram_gb'], '.2f')} | {_fmt(r['mean_wall_sec'], '.1f')} |"
            )
        lines.append("")
        ct = summary["contrasts_m3_minus_arm"].get(model, {})
        if ct:
            lines.extend([
                f"### Paired Contrasts (`M3 − Baseline`, {model})",
                "",
                "| Baseline | `ΔInf SVP [95% CI] (p)` | `ΔCov Recall@8 pp [95% CI] (p)` | `ΔCov Acc pp [95% CI] (p)` |",
                "| :--- | :--- | :--- | :--- |",
            ])
            for arm, c in ct.items():
                def _fc(d: dict[str, Any] | None, scale: float = 1.0, fmt: str = ".4f") -> str:
                    if d is None:
                        return "—"
                    return f"{d['delta']*scale:+{fmt}} [{d['ci_low']*scale:+{fmt}}, {d['ci_high']*scale:+{fmt}}] (p={d['p_value']:.4f})"
                lines.append(
                    f"| `{arm}` | {_fc(c['inf_svp'], 1.0, '.4f')} | {_fc(c['cov_recall'], 100.0, '.2f')} | {_fc(c['cov_acc'], 100.0, '.2f')} |"
                )
            lines.append("")
        ct_hnr = summary["contrasts_lf_hnr_minus_arm"].get(model, {})
        if ct_hnr:
            lines.extend([
                f"### Paired Contrasts (`LF-HNR − Baseline`, {model})",
                "",
                "| Baseline | `ΔInf SVP [95% CI] (p)` | `ΔCov Recall@8 pp [95% CI] (p)` | `ΔCov Acc pp [95% CI] (p)` |",
                "| :--- | :--- | :--- | :--- |",
            ])
            for arm, c in ct_hnr.items():
                def _fc_h(d: dict[str, Any] | None, scale: float = 1.0, fmt: str = ".4f") -> str:
                    if d is None:
                        return "—"
                    return f"{d['delta']*scale:+{fmt}} [{d['ci_low']*scale:+{fmt}}, {d['ci_high']*scale:+{fmt}}] (p={d['p_value']:.4f})"
                lines.append(
                    f"| `{arm}` | {_fc_h(c['inf_svp'], 1.0, '.4f')} | {_fc_h(c['cov_recall'], 100.0, '.2f')} | {_fc_h(c['cov_acc'], 100.0, '.2f')} |"
                )
            lines.append("")

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "official_baselines_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (results_dir / "OFFICIAL_BASELINES_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ANALYZE OFFICIAL] Wrote {results_dir / 'OFFICIAL_BASELINES_REPORT.md'}")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyze official upstream baseline runs.")
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--ref-dir", default=None, help="Optional reference rollout dir (e.g. results/rcd_v2_colab/finish/dev/rollout).")
    ap.add_argument("--split-mode", choices=["dev", "val", "phase_c"], default="dev")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--no-bge", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    analyze(
        Path(args.results_dir),
        ref_dir=Path(args.ref_dir) if args.ref_dir else None,
        split_mode=args.split_mode,
        k=int(args.k),
        no_bge=bool(args.no_bge),
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
