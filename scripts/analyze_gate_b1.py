#!/usr/bin/env python3
"""Evaluate Wave 1 (Gate B1) results: Panel B1-A, B1-B, Empirical Acceptance a_hat(B), and 8-cell Temperature Factorial."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_b0_closure import (
    compute_prompt_matched_rarefaction_pair,
    extract_covqa_matched_groups_per_question,
    summarize_covqa_run,
)
from scripts.analyze_matched_temp_control import score_infchat_run
from scripts.analyze_phase_a_complete_s4 import load_bge_embedder
from src.data_utils import load_frozen_dataset
from src.metrics.stats import bootstrap_ci, paired_interaction_contrast, paired_permutation_test


def summarize_acceptance_file(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    bins = raw.get("bins", [])
    by_type_bin: dict[tuple[bool, int], list[int]] = {}
    for b in bins:
        key = (bool(b["is_stop"]), int(b["prob_bin"]))
        cur = by_type_bin.setdefault(key, [0, 0, 0])
        cur[0] += int(b["n_sampled"])
        cur[1] += int(b["n_selected"])
        cur[2] += int(b["n_selected_by_det"])

    rows = []
    for (is_stop, pb), (ns, nsel, ndet) in sorted(by_type_bin.items()):
        rows.append({
            "is_stop": is_stop,
            "prob_bin": pb,
            "n_sampled": ns,
            "n_selected": nsel,
            "a_hat": (nsel / float(ns)) if ns > 0 else float("nan"),
            "a_hat_det": (ndet / float(ns)) if ns > 0 else float("nan"),
        })
    stop_tot_s = sum(r["n_sampled"] for r in rows if r["is_stop"])
    stop_tot_c = sum(r["n_selected"] for r in rows if r["is_stop"])
    cont_tot_s = sum(r["n_sampled"] for r in rows if not r["is_stop"])
    cont_tot_c = sum(r["n_selected"] for r in rows if not r["is_stop"])
    tail_s = sum(r["n_sampled"] for r in rows if (not r["is_stop"] and r["prob_bin"] <= 2))
    tail_c = sum(r["n_selected"] for r in rows if (not r["is_stop"] and r["prob_bin"] <= 2))
    out: dict[str, Any] = {
        "local_displacement_dt": float(raw.get("local_displacement_dt", 0.0)),
        "stop_acceptance": (stop_tot_c / float(stop_tot_s)) if stop_tot_s else float("nan"),
        "content_acceptance": (cont_tot_c / float(cont_tot_s)) if cont_tot_s else float("nan"),
        "tail_content_acceptance_le03": (tail_c / float(tail_s)) if tail_s else float("nan"),
        "by_type_bin": rows,
    }
    for extra_k in (
        "local_displacement_dt_content",
        "local_displacement_dt_stop",
        "content_cond_displacement_dt",
        "sel_stop_budget_share",
        "det_stop_budget_share",
        "by_phase",
    ):
        if extra_k in raw:
            out[extra_k] = raw[extra_k]
    return out


def score_covqa_dir(run_dir: Path, cov_qids: list[str], covqa_meta: dict[str, dict], k: int = 8) -> dict[str, Any]:
    pred_path = run_dir / "predictions.jsonl"
    qd = extract_covqa_matched_groups_per_question(pred_path, covqa_meta, k_limit=k)
    summary = summarize_covqa_run(qd, k_eval=k)
    recalls = [len(set(qd[q]["valid_hits"])) / qd[q]["n_groups_gt"] for q in cov_qids]
    accs = [len(qd[q]["valid_hits"]) / float(k) for q in cov_qids]
    summary["coverage_recall_ci"] = bootstrap_ci(recalls, n_boot=5000, seed=42)
    summary["per_draw_accuracy_ci"] = bootstrap_ci(accs, n_boot=5000, seed=42)
    summary["per_prompt_recall"] = recalls
    summary["per_prompt_acc"] = accs
    summary["q_data"] = qd
    summary["acceptance"] = summarize_acceptance_file(run_dir / "acceptance_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b1-root", type=Path, default=ROOT / "results" / "phase_b_gate_b1" / "val_unseen")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "phase_b_gate_b1")
    args = parser.parse_args()

    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    cov_qids = list(manifest["splits"]["coverageqa"]["val_unseen"])
    inf_qids = list(manifest["splits"]["infinity_chat100"]["val_unseen"])
    covqa_meta = {r["id"]: r for r in load_frozen_dataset("coverageqa") if r["id"] in set(cov_qids)}

    panel_a_dir = args.b1_root / "panel_b1_a"
    panel_b_dir = args.b1_root / "panel_b1_b"
    panel_t_dir = args.b1_root / "panel_b1_temp"

    panel_a: dict[str, Any] = {}
    if panel_a_dir.exists():
        for d in sorted(panel_a_dir.iterdir()):
            if (d / "predictions.jsonl").exists():
                panel_a[d.name] = score_covqa_dir(d, cov_qids, covqa_meta, k=8)

    panel_b_cov: dict[str, Any] = {}
    panel_b_inf: dict[str, Any] = {}
    if panel_b_dir.exists():
        inf_dirs = [d for d in sorted(panel_b_dir.iterdir()) if "_inf_" in d.name and (d / "predictions.jsonl").exists()]
        encode_bge, bge_mdl = (load_bge_embedder("cuda" if torch.cuda.is_available() else "cpu") if inf_dirs else (None, None))
        for d in sorted(panel_b_dir.iterdir()):
            if not (d / "predictions.jsonl").exists():
                continue
            if "_inf_" in d.name and encode_bge is not None:
                panel_b_inf[d.name] = score_infchat_run(d / "predictions.jsonl", inf_qids, encode_bge)
            else:
                panel_b_cov[d.name] = score_covqa_dir(d, cov_qids, covqa_meta, k=8)
        if bge_mdl is not None:
            del bge_mdl

    panel_t: dict[str, Any] = {}
    if panel_t_dir.exists():
        for d in sorted(panel_t_dir.iterdir()):
            if (d / "predictions.jsonl").exists():
                k_val = 32 if d.name.endswith("_k32") else 8
                panel_t[d.name] = score_covqa_dir(d, cov_qids, covqa_meta, k=8)
                if k_val == 32:
                    panel_t[f"{d.name}_eval32"] = score_covqa_dir(d, cov_qids, covqa_meta, k=32)

    # Compute factorial prompt-level interaction contrasts I_r(q) at T_rank=0.6 and T_rank=1.0
    interactions: dict[str, Any] = {}
    for tr_tag, k_suffix in (("06", "_k32"), ("10", "_k8")):
        keys = [
            f"b1t_llada_tr{tr_tag}_ts06_at00{k_suffix}",
            f"b1t_llada_tr{tr_tag}_ts06_at20{k_suffix}",
            f"b1t_llada_tr{tr_tag}_ts10_at00{k_suffix}",
            f"b1t_llada_tr{tr_tag}_ts10_at20{k_suffix}",
        ]
        if all(k in panel_t for k in keys):
            r00, r01, r10, r11 = (panel_t[k]["per_prompt_recall"] for k in keys)
            interactions[f"sample_x_order_tr{tr_tag}_k8"] = paired_interaction_contrast(r00, r01, r10, r11)
        if tr_tag == "06" and all(f"{k}_eval32" in panel_t for k in keys):
            r00, r01, r10, r11 = (panel_t[f"{k}_eval32"]["per_prompt_recall"] for k in keys)
            interactions["sample_x_order_tr06_k32"] = paired_interaction_contrast(r00, r01, r10, r11)

    # Strip heavy q_data before JSON serialization
    def _clean(obj: dict[str, Any]) -> dict[str, Any]:
        return {k: {kk: vv for kk, vv in v.items() if kk != "q_data"} for k, v in obj.items()}

    report = {
        "panel_a": _clean(panel_a),
        "panel_b_cov": _clean(panel_b_cov),
        "panel_b_inf": panel_b_inf,
        "panel_t": _clean(panel_t),
        "interactions": interactions,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "gate_b1_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = ["# Gate B1 Report: Clean Causal Disentanglement (`val_unseen`, Native BF16)", ""]

    def _add_cov_table(title: str, data: dict[str, Any]) -> None:
        if not data:
            return
        lines.extend([
            f"## {title}",
            "",
            "| Run | `Empty` | `Hits` | `Groups` | `Recall [95% CI]` | `Acc` | `Local d_t` | `a_hat(tail<=0.3)` | `a_hat(stop)` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for name, r in sorted(data.items()):
            rc = r["coverage_recall_ci"]
            ac = r["per_draw_accuracy_ci"]
            acc_s = r.get("acceptance") or {}
            dt_s = f"{acc_s['local_displacement_dt']:.3f}" if "local_displacement_dt" in acc_s else "—"
            tail_s = f"{acc_s['tail_content_acceptance_le03']:.3f}" if acc_s.get("tail_content_acceptance_le03") == acc_s.get("tail_content_acceptance_le03") else "—"
            stp_s = f"{acc_s['stop_acceptance']:.3f}" if acc_s.get("stop_acceptance") == acc_s.get("stop_acceptance") else "—"
            lines.append(
                f"| `{name}` | {r['empty_draws']} | {r['valid_hits']} | **{r['distinct_groups']}** | "
                f"{rc['mean']:.3f} [{rc['ci_low']:.3f}, {rc['ci_high']:.3f}] | {ac['mean']:.3f} | "
                f"{dt_s} | {tail_s} | {stp_s} |"
            )
        lines.append("")

    _add_cov_table("Panel B1-A: Clean LCR vs Strict TPP (No x0-EOSER)", panel_a)
    _add_cov_table("Panel B1-B: x0-Independent Stopping (SAS-Pos0 / Block)", panel_b_cov)
    if panel_b_inf:
        lines.extend([
            "## Panel B1-B: Open-Ended (`INFINITY-CHAT100`, `chat_template`, `K=8`)",
            "",
            "| Run | `Clean%` | `Pairwise Cos ↓` | `SymValidPair ↑` | `Rep4%` | `Empty` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for name, r in sorted(panel_b_inf.items()):
            lines.append(
                f"| `{name}` | {r['clean_rate']['mean']:.3f} | {r['mean_pairwise_cos']['mean']:.3f} | "
                f"**{r['sym_valid_pair']['mean']:.3f}** | {r['mean_rep4']['mean']:.4f} | {r['empty_rate']['mean']:.3f} |"
            )
        lines.append("")
    _add_cov_table("8-Cell Uniform Pre-Top-P Temperature Factorial (`LLaDA-Inst`)", panel_t)
    if interactions:
        lines.extend([
            "## Prompt-Level Interaction Contrasts $I_r(q)$ (`Sample x Order`)",
            "",
            "| Contrast | `I_r Mean [95% CI]` | `Delta(T_s=1.0)` | `Delta(T_s=0.6)` | `p_perm` |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for cname, ic in interactions.items():
            lines.append(
                f"| `{cname}` | {ic['interaction_mean']:+.4f} [{ic['ci_low']:+.4f}, {ic['ci_high']:+.4f}] | "
                f"{ic['delta_high_mean']:+.4f} | {ic['delta_low_mean']:+.4f} | {ic['p_value']:.4f} |"
            )
        lines.append("")

    out_md = args.out_dir / "GATE_B1_REPORT.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[DONE] Wrote {out_md}")


if __name__ == "__main__":
    main()
