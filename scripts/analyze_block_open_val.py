#!/usr/bin/env python3
"""Score Task 5B (Block Diffusion & Full-Canvas Order-Only on val_unseen INFINITY-CHAT100 + short_suite)."""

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

from scripts.analyze_matched_temp_control import exact_mc_paired_perm_p, score_infchat_run, score_short_run
from scripts.analyze_phase_a_complete_s4 import load_bge_embedder
from scripts.run_benchmark import select_items
from src.metrics.stats import bootstrap_ci


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bo-root", type=Path, default=ROOT / "results" / "phase_b_block_open_val")
    args = parser.parse_args()

    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    inf_qids = list(manifest["splits"]["infinity_chat100"]["val_unseen"])
    short_meta = {r["id"]: r for r in select_items(["short_suite"], "short_suite")}

    encode_bge, bge_mdl = load_bge_embedder("cuda" if torch.cuda.is_available() else "cpu")
    models = ("dream", "llada", "llada2", "sdar")
    summary: dict[str, Any] = {}

    for m in models:
        for arm in ("ctrl", "order"):
            inf_pf = args.bo_root / f"inf_{m}_{arm}" / "predictions.jsonl"
            sh_pf = args.bo_root / f"short_{m}_{arm}" / "predictions.jsonl"
            key = f"{m}_{arm}"
            entry: dict[str, Any] = {}
            if inf_pf.exists():
                entry["infchat"] = score_infchat_run(inf_pf, inf_qids, encode_bge)
            if sh_pf.exists():
                entry["short_suite"] = score_short_run(sh_pf, short_meta)
            if entry:
                summary[key] = entry

    del bge_mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    contrasts: dict[str, Any] = {}
    for m in models:
        ck, ok = f"{m}_ctrl", f"{m}_order"
        if ck in summary and ok in summary and "infchat" in summary[ck] and "infchat" in summary[ok]:
            svp_a = np.array([summary[ck]["infchat"]["per_prompt"][q]["sym_valid_pair"] for q in inf_qids])
            svp_b = np.array([summary[ok]["infchat"]["per_prompt"][q]["sym_valid_pair"] for q in inf_qids])
            rep_a = np.array([summary[ck]["infchat"]["per_prompt"][q]["rep4"] for q in inf_qids])
            rep_b = np.array([summary[ok]["infchat"]["per_prompt"][q]["rep4"] for q in inf_qids])
            contrasts[m] = {
                "delta_svp": bootstrap_ci(svp_b - svp_a, n_boot=5000, seed=42),
                "p_svp": exact_mc_paired_perm_p(svp_a, svp_b),
                "delta_rep4": bootstrap_ci(rep_b - rep_a, n_boot=5000, seed=42),
                "p_rep4": exact_mc_paired_perm_p(rep_a, rep_b),
            }

    (args.bo_root / "block_open_val_report.json").write_text(
        json.dumps({"runs": summary, "contrasts": contrasts}, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# Task 5B: Open-Ended & Short-Suite Validation (`val_unseen`, `T=0.6`, `K=8`)",
        "",
        "| Run | `Inf Clean%` | `Pairwise Cos ↓` | `SymValidPair ↑` | `Rep4%` | `ShortComp` | `ShortOvershoot` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key in sorted(summary):
        inf = summary[key].get("infchat", {})
        sh = summary[key].get("short_suite", {})
        lines.append(
            f"| `{key}` | {inf.get('clean_rate', {}).get('mean', float('nan')):.3f} | "
            f"{inf.get('mean_pairwise_cos', {}).get('mean', float('nan')):.3f} | "
            f"**{inf.get('sym_valid_pair', {}).get('mean', float('nan')):.3f}** | "
            f"{inf.get('mean_rep4', {}).get('mean', float('nan')):.4f} | "
            f"{sh.get('compliance', {}).get('mean', float('nan')):.3f} | "
            f"{sh.get('overshoot', {}).get('mean', float('nan')):.3f} |"
        )
    if contrasts:
        lines.extend([
            "",
            "## Paired `Order-Only (0.20) − Control (0.0)` Contrasts (`INFINITY-CHAT100 val_unseen`)",
            "",
            "| Model | `ΔSymValidPair [95% CI]` | `p_raw (SVP)` | `ΔRep4 [95% CI]` | `p_raw (Rep4)` |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for m, c in contrasts.items():
            ds, dr = c["delta_svp"], c["delta_rep4"]
            lines.append(
                f"| `{m}` | {ds['mean']:+.3f} [{ds['ci_low']:+.3f}, {ds['ci_high']:+.3f}] | {c['p_svp']:.4f} | "
                f"{dr['mean']:+.4f} [{dr['ci_low']:+.4f}, {dr['ci_high']:+.4f}] | {c['p_rep4']:.4f} |"
            )

    out_md = args.bo_root / "BLOCK_OPEN_VAL_REPORT.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {out_md}")


if __name__ == "__main__":
    main()
