# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
#   "pyyaml>=6.0",
# ]
# ///
"""Generate publication-ready ACL 2027 V3.2 figures directly from verified repository outputs."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _load_match_coverageqa_group():
    spec = importlib.util.spec_from_file_location("knowledge", ROOT / "src" / "metrics" / "knowledge.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.match_coverageqa_group


match_coverageqa_group = _load_match_coverageqa_group()

OUT_DIRS = [ROOT / "docs" / "current" / "figures", ROOT / "docs" / "figures"]
WS5_DIR = ROOT / "results" / "phase_a5_ws5"


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "#fcfcfd",
    })


def _save_fig(fig: plt.Figure, filename: str) -> None:
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def compute_covqa_yield_vs_groups() -> list[dict[str, object]]:
    """Verify and return exact CovQA val_unseen empty, matched draw, and distinct group counts."""
    cov_idx = {
        r["id"]: r
        for r in (
            json.loads(l)
            for l in (ROOT / "data" / "frozen" / "coverageqa.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    }
    specs = [
        ("Dream-7B\nDefault (T=L/2)", WS5_DIR / "ws5_s2_dream" / "ws5_val_dream_c00_thalf", "Dream"),
        ("Dream-7B\nEOSER+TAPS (T=L/2)", WS5_DIR / "ws5_s2_dream" / "ws5_val_dream_c11_thalf", "Dream"),
        ("Dream-7B\nEOSER+TAPS (T=L)", WS5_DIR / "ws5_s2_dream" / "ws5_val_dream_c11_tfull", "Dream"),
        ("Qwen-2.5-7B\nAR Ref (T=1.0)", WS5_DIR / "ws5_s2_dream" / "ws5_val_qwen_ar_t10", "Dream"),
        ("LLaDA-8B\nDefault (T=L/2)", WS5_DIR / "ws5_s2_llada" / "ws5_val_llada_c00_thalf", "LLaDA"),
        ("LLaDA-8B\nEOSER+TAPS (T=L/2)", WS5_DIR / "ws5_s2_llada" / "ws5_val_llada_c11_thalf", "LLaDA"),
        ("LLaDA-8B\nEOSER+TAPS (T=L)", WS5_DIR / "ws5_s2_llada" / "ws5_val_llada_c11_tfull", "LLaDA"),
        ("Llama-3.1-8B\nAR Ref (T=1.0)", WS5_DIR / "ws5_s2_llada" / "ws5_val_llama_ar_t10", "LLaDA"),
    ]
    out: list[dict[str, object]] = []
    for label, run_dir, family in specs:
        rows = [json.loads(l) for l in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        cov_rows = [r for r in rows if r["dataset"] == "coverageqa"]
        empties = 0
        matches = 0
        distinct_groups = 0
        for r in cov_rows:
            gt = cov_idx[r["id"]]
            matched_set: set[int] = set()
            for p in r["predictions"]:
                if not p.strip():
                    empties += 1
                g = match_coverageqa_group(p, gt["answers"], category=gt.get("category"))
                if g is not None:
                    matches += 1
                    matched_set.add(g)
            distinct_groups += len(matched_set)
        out.append({
            "label": label,
            "family": family,
            "total": len(cov_rows) * 8,
            "empties": empties,
            "matches": matches,
            "distinct_groups": distinct_groups,
        })
    return out


def compute_same_weight_maxima(cov_idx: dict[str, dict]) -> dict[str, int]:
    """Compute exact distinct group maxima across same-weight Instruct samplers on val_unseen."""
    targets = {
        "dream_daedal": WS5_DIR / "ws5_s2_dream" / "ws5_val_dream_daedal",
        "dream_on_on": WS5_DIR / "ws5_s2_dream" / "ws5_val_dream_on_on_thalf",
        "dream_const05": WS5_DIR / "ws5_s2_dream" / "ws5_val_dream_const05_tfull",
        "llada_const05": WS5_DIR / "ws5_s2_llada" / "ws5_val_llada_const05_tfull",
        "llada_on_on": WS5_DIR / "ws5_s2_llada" / "ws5_val_llada_on_on_thalf",
    }
    counts: dict[str, int] = {}
    for name, run_dir in targets.items():
        rows = [json.loads(l) for l in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        dg = 0
        for r in rows:
            if r["dataset"] != "coverageqa":
                continue
            gt = cov_idx[r["id"]]
            ms = {match_coverageqa_group(p, gt["answers"], category=gt.get("category")) for p in r["predictions"]}
            ms.discard(None)
            dg += len(ms)
        counts[name] = dg
    if (counts["dream_daedal"], counts["dream_on_on"], counts["dream_const05"]) != (34, 34, 33):
        raise AssertionError(f"Unexpected Dream maxima: {counts}")
    if (counts["llada_const05"], counts["llada_on_on"]) != (28, 27):
        raise AssertionError(f"Unexpected LLaDA maxima: {counts}")
    return {
        "dream": max(counts["dream_daedal"], counts["dream_on_on"], counts["dream_const05"]),
        "llada": max(counts["llada_const05"], counts["llada_on_on"]),
    }


def make_fig1(cov_rows: list[dict[str, object]], same_max: dict[str, int]) -> None:
    expected = [(94, 0, 25), (69, 41, 18), (67, 50, 15), (105, 0, 32), (99, 0, 22), (84, 0, 17), (97, 0, 17), (85, 0, 43)]
    observed = [(r["matches"], r["empties"], r["distinct_groups"]) for r in cov_rows]
    if observed != expected:
        raise AssertionError(f"Unexpected CovQA stats: {observed} != {expected}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), sharey=True)
    y = np.array([7.6, 6.6, 5.6, 4.6, 3.0, 2.0, 1.0, 0.0])
    labels = [str(r["label"]) for r in cov_rows]
    matches = np.array([int(r["matches"]) for r in cov_rows])
    empties = np.array([int(r["empties"]) for r in cov_rows])
    groups = np.array([int(r["distinct_groups"]) for r in cov_rows])

    bar_colors = [
        "#6baed6", "#e66101", "#b35806", "#1b9e77",
        "#6baed6", "#e66101", "#b35806", "#1b9e77",
    ]

    # Panel A: Valid answer hits vs Empty pos-0 stops
    h = 0.36
    ax1.barh(y + h / 2, matches, height=h, color=bar_colors, edgecolor="#222222", linewidth=0.5, label="Valid Answer Hits (/160)")
    ax1.barh(y - h / 2, empties, height=h, color="#d73027", alpha=0.85, hatch="///", edgecolor="#222222", linewidth=0.5, label="Empty Pos-0 Stop Outputs (/160)")
    for yi, m, e in zip(y, matches, empties):
        ax1.text(m + 2.0, yi + h / 2, f"{m}", va="center", ha="left", fontsize=8.3, fontweight="bold", color="#222222")
        if e > 0:
            ax1.text(e + 2.0, yi - h / 2, f"{e} empty", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#b2182b")
        else:
            ax1.text(2.0, yi - h / 2, "0 empty", va="center", ha="left", fontsize=7.6, color="#666666")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(0, 132)
    ax1.set_xlabel("Count across 20 Questions × K=8 Draws (Total = 160)")
    ax1.set_title("A. Usable-Answer Yield vs. Empty Early Stops", pad=22)
    ax1.axhline(3.8, color="#888888", linestyle=":", linewidth=1.1)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=True, framealpha=0.95)

    # Panel B: Distinct ground-truth answer groups reached
    ax2.barh(y, groups, height=0.58, color=bar_colors, edgecolor="#222222", linewidth=0.6)
    for yi, g in zip(y, groups):
        ax2.text(g + 0.9, yi, f"{g}", va="center", ha="left", fontsize=8.8, fontweight="bold", color="#111111")

    # Same-weight Instruct sampler ceiling lines (computed directly from predictions.jsonl)
    d_max = same_max["dream"]
    l_max = same_max["llada"]
    ax2.plot([d_max, d_max], [4.15, 8.05], color="#54278f", linestyle="--", linewidth=1.4, zorder=3)
    ax2.text(
        d_max + 1.0,
        7.45,
        f"Same-weight Dream max: {d_max}\n(DAEDAL / Hard ON+ON)",
        fontsize=7.6,
        color="#54278f",
        fontweight="bold",
        va="center",
    )
    ax2.plot([l_max, l_max], [-0.45, 3.45], color="#54278f", linestyle="--", linewidth=1.4, zorder=3)
    ax2.text(
        l_max + 1.0,
        2.95,
        f"Same-weight LLaDA max: {l_max}\n(Hard const05: {l_max}; ON+ON: 27)",
        fontsize=7.6,
        color="#54278f",
        fontweight="bold",
        va="center",
    )

    ax2.annotate(
        "LLaDA EOSER+TAPS matches/exceeds Llama-AR hits\n(84–97 vs. 85), yet reaches 17 vs. 28 same-weight\n(+65% gap) and 43 Llama-AR (2.5× narrow)",
        xy=(20.8, 1.0),
        xytext=(24.8, 1.15),
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#fff7ec", edgecolor="#e66101", linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color="#e66101", lw=1.2),
    )
    ax2.set_xlim(0, 62)
    ax2.set_xlabel("Distinct Ground-Truth Answer Groups Reached (Sum over 20 Questions)")
    ax2.set_title("B. True Answer Breadth Across Repeated Draws", pad=22)
    ax2.axhline(3.8, color="#888888", linestyle=":", linewidth=1.1)

    fig.suptitle(
        "Figure 1: Usable Yield Is Not Answer Reachability (Unseen CoverageQA, Native BF16, K=8)",
        fontsize=11.5,
        fontweight="bold",
        y=1.06,
    )
    fig.tight_layout()
    _save_fig(fig, "fig1_yield_vs_reachability.png")


def make_fig2(rep: dict[str, object]) -> None:
    ws3_dream = json.loads((WS5_DIR / "ws5_ws3_bf16" / "ws3_dream_bf16.json").read_text(encoding="utf-8"))
    ws3_llada = json.loads((WS5_DIR / "ws5_ws3_bf16" / "ws3_llada_bf16.json").read_text(encoding="utf-8"))

    bins = ["1-4", "5-16", "17-64", ">64"]
    x = np.arange(len(bins))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))

    series = [
        ("Dream Left Prefix (j < i*)", ws3_dream["prompt_level_step1"]["prefix_bins_A_minus_B"], "#d95f02", "-o"),
        ("Dream Right Suffix (j > i*)", ws3_dream["prompt_level_step1"]["suffix_bins_A_minus_B"], "#e66101", "--s"),
        ("LLaDA Left Prefix (j < i*)", ws3_llada["prompt_level_step1"]["prefix_bins_A_minus_B"], "#2b83ba", "-^"),
        ("LLaDA Right Suffix (j > i*)", ws3_llada["prompt_level_step1"]["suffix_bins_A_minus_B"], "#0571b0", "--D"),
    ]
    for label, bdict, color, fmt in series:
        means = np.array([bdict[b]["mean"] for b in bins])
        lows = np.array([bdict[b]["ci_low"] for b in bins])
        highs = np.array([bdict[b]["ci_high"] for b in bins])
        ax1.plot(x, means, fmt, color=color, linewidth=2.0, markersize=5.5, label=label)
        ax1.fill_between(x, lows, highs, color=color, alpha=0.12)

    ax1.axhline(0.0, color="#444444", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["1–4 tok", "5–16 tok", "17–64 tok", ">64 tok"])
    ax1.set_ylabel("Next-Step P(EOS) Shift: Commit <eos> minus Keep Masked")
    ax1.set_xlabel("Token Distance from Intervened Position i*")
    ax1.set_title("A. Step-1 Bidirectional Causal <eos> Spillover (15/15 Prompts)")
    ax1.set_ylim(-0.04, 0.72)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel B: Continuation Rollouts (n=60)
    ac_d = ws3_dream["aggregate_continuation"]
    ac_l = ws3_llada["aggregate_continuation"]
    dream_a = [ac_d["A_commit_eos"]["short_lt12w"], ac_d["A_commit_eos"]["punct_cutoff_prose"], ac_d["A_commit_eos"]["mean_rep4"] * 10]
    dream_c = [ac_d["C_commit_content"]["short_lt12w"], ac_d["C_commit_content"]["punct_cutoff_prose"], ac_d["C_commit_content"]["mean_rep4"] * 10]
    llada_a = [ac_l["A_commit_eos"]["short_lt12w"], ac_l["A_commit_eos"]["punct_cutoff_prose"], ac_l["A_commit_eos"]["mean_rep4"] * 10]
    llada_c = [ac_l["C_commit_content"]["short_lt12w"], ac_l["C_commit_content"]["punct_cutoff_prose"], ac_l["C_commit_content"]["mean_rep4"] * 10]

    cats = ["Short Outputs\n(<12 words)", "Prose Cutoff\nRate", "Mean 4-Gram Rep.\n(scaled ×10; 0.2 = 2% gate)"]
    bx = np.arange(len(cats))
    w = 0.19
    b1 = ax2.bar(bx - 1.5 * w, dream_a, width=w, color="#fdae6b", edgecolor="#222222", linewidth=0.5, label="Dream: Commit <eos>")
    b2 = ax2.bar(bx - 0.5 * w, dream_c, width=w, color="#d95f02", edgecolor="#222222", linewidth=0.5, label="Dream: Force Lexical Token")
    b3 = ax2.bar(bx + 0.5 * w, llada_a, width=w, color="#abd9e9", edgecolor="#222222", linewidth=0.5, label="LLaDA: Commit <eos>")
    b4 = ax2.bar(bx + 1.5 * w, llada_c, width=w, color="#2b83ba", edgecolor="#222222", linewidth=0.5, label="LLaDA: Force Lexical Token")

    for idx_b, bars in enumerate([b1, b2, b3, b4]):
        for j, rect in enumerate(bars):
            val = rect.get_height()
            if j == 2:
                txt = f"{val / 10:.1%}"
            else:
                txt = f"{val:.0%}"
            ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.015, txt, ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    ax2.set_xticks(bx)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0, 0.80)
    ax2.set_ylabel("Proportion (Rep4 shown at 10× for shared scale)")
    ax2.set_title("B. Rollouts (n=60/branch): Blocking <eos> Alone Triggers New Failures")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.8)

    fig.suptitle(
        "Figure 2: Causal Proof of <eos> Spillover — And Why Simply Blocking <eos> Fails (Native BF16)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    _save_fig(fig, "fig2_causal_eos_spillover.png")


def make_fig3(rep: dict[str, object]) -> None:
    s2v = rep["stage2_val_unseen"]
    s2s = rep["stage2_short_suite"]

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.2))
    families = [
        ("Dream-7B-Inst vs. Qwen2.5-7B-Inst AR Reference", "dream", "ws5_val_qwen_ar_t10", "ws5_short_qwen_ar_t10", 0),
        ("LLaDA-8B-Inst vs. Llama-3.1-8B-Inst AR Reference", "llada", "ws5_val_llama_ar_t10", "ws5_short_llama_ar_t10", 1),
    ]

    for title_prefix, arch, ar_val_key, ar_short_key, row in families:
        ax_l = axes[row, 0]
        ax_r = axes[row, 1]

        # Left column: InfChat SymValidPair vs mean_rep4
        ax_l.axvspan(0, 0.02, color="#1b9e77", alpha=0.10, label="Rep4 < 2% Pass Zone")
        ax_l.axvline(0.02, color="#1b9e77", linestyle="--", linewidth=1.1)

        if arch == "dream":
            val_points = [
                ("AR Reference", ar_val_key, "#1b9e77", "*", 150, (7, 4)),
                ("Default (T=L/2)", f"ws5_val_{arch}_c00_thalf", "#4d4d4d", "o", 70, (6, 8)),
                ("DAEDAL", f"ws5_val_{arch}_daedal", "#7570b3", "D", 65, (8, -10)),
                ("Explicit LTR (T=L/2)", f"ws5_val_{arch}_ltr_thalf", "#2b83ba", "P", 80, (-14, 13)),
                ("EOSER+TAPS (T=L/2)", f"ws5_val_{arch}_c11_thalf", "#e66101", "s", 75, (8, 3)),
                ("EOSER+TAPS (T=L)", f"ws5_val_{arch}_c11_tfull", "#b35806", "s", 65, (8, 5)),
                ("Hard Block (ON+ON)", f"ws5_val_{arch}_on_on_thalf", "#d73027", "^", 75, (-95, 5)),
                ("Hard Block (const05)", f"ws5_val_{arch}_const05_tfull", "#a50026", "v", 75, (-12, -16)),
            ]
        else:
            val_points = [
                ("AR Reference", ar_val_key, "#1b9e77", "*", 150, (7, 4)),
                ("Default (T=L/2)", f"ws5_val_{arch}_c00_thalf", "#4d4d4d", "o", 70, (6, 4)),
                ("DAEDAL", f"ws5_val_{arch}_daedal", "#7570b3", "D", 65, (7, 4)),
                ("EOSER+TAPS (T=L/2)", f"ws5_val_{arch}_c11_thalf", "#e66101", "s", 75, (7, 6)),
                ("EOSER+TAPS (T=L)", f"ws5_val_{arch}_c11_tfull", "#b35806", "s", 65, (-20, -16)),
                ("Hard Block (ON+ON)", f"ws5_val_{arch}_on_on_thalf", "#d73027", "^", 75, (8, 5)),
                ("Hard Block (const05)", f"ws5_val_{arch}_const05_tfull", "#a50026", "v", 75, (8, -4)),
                ("Explicit LTR (T=L/2)", f"ws5_val_{arch}_ltr_thalf", "#2b83ba", "P", 80, (-86, 8)),
            ]
        for lbl, key, col, mk, sz, (dx, dy) in val_points:
            xv = s2v[key]["mean_rep4"]["mean"]
            yv = s2v[key]["sym_valid_pair"]["mean"]
            ax_l.scatter(xv, yv, color=col, marker=mk, s=sz, edgecolor="#111111", linewidth=0.6, zorder=4)
            ax_l.annotate(
                lbl,
                (xv, yv),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.6,
                fontweight="bold" if "AR" in lbl or "EOSER+TAPS" in lbl else "normal",
                color="#222222",
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=0, shrinkB=4) if abs(dx) > 25 or abs(dy) > 10 else None,
            )

        ax_l.set_xlim(-0.005, 0.125)
        ax_l.set_ylim(0.04, 0.20)
        ax_l.set_xlabel("Open-Ended Mean 4-Gram Repeat Fraction (lower is cleaner)")
        ax_l.set_ylabel("Open-Ended Valid Pairwise Diversity (SymValidPair)")
        ax_l.set_title(f"{title_prefix}\nOpen-Ended Diversity vs. Repetition (val_unseen, 20q)")

        # Right column: Short Compliance (24q) vs SymValidPair (20q)
        ax_r.axvspan(0.85, 1.05, color="#1b9e77", alpha=0.10, label="Short Compliance >= 85% Pass Zone")
        ax_r.axvline(0.85, color="#1b9e77", linestyle="--", linewidth=1.1)

        if arch == "dream":
            short_points = [
                ("AR Ref", ar_short_key, ar_val_key, "#1b9e77", "*", 150, (-74, -4)),
                ("Default", f"ws5_short_{arch}_c00_thalf", f"ws5_val_{arch}_c00_thalf", "#4d4d4d", "o", 70, (-72, 10)),
                ("DAEDAL", f"ws5_short_{arch}_daedal", f"ws5_val_{arch}_daedal", "#7570b3", "D", 65, (-72, -16)),
                ("EOSER+TAPS", f"ws5_short_{arch}_c11_thalf", f"ws5_val_{arch}_c11_thalf", "#e66101", "s", 80, (-34, 11)),
                ("Hard ON+ON", f"ws5_short_{arch}_on_on_thalf", f"ws5_val_{arch}_on_on_thalf", "#d73027", "^", 75, (10, 6)),
                ("Hard const05", f"ws5_short_{arch}_const05_tfull", f"ws5_val_{arch}_const05_tfull", "#a50026", "v", 75, (10, -12)),
            ]
        else:
            short_points = [
                ("AR Ref", ar_short_key, ar_val_key, "#1b9e77", "*", 150, (-76, -4)),
                ("Default", f"ws5_short_{arch}_c00_thalf", f"ws5_val_{arch}_c00_thalf", "#4d4d4d", "o", 70, (-74, -6)),
                ("DAEDAL", f"ws5_short_{arch}_daedal", f"ws5_val_{arch}_daedal", "#7570b3", "D", 65, (-46, 16)),
                ("EOSER+TAPS", f"ws5_short_{arch}_c11_thalf", f"ws5_val_{arch}_c11_thalf", "#e66101", "s", 80, (-88, -14)),
                ("Hard ON+ON", f"ws5_short_{arch}_on_on_thalf", f"ws5_val_{arch}_on_on_thalf", "#d73027", "^", 75, (10, 6)),
                ("Hard const05", f"ws5_short_{arch}_const05_tfull", f"ws5_val_{arch}_const05_tfull", "#a50026", "v", 75, (10, -10)),
            ]
        for lbl, skey, vkey, col, mk, sz, (dx, dy) in short_points:
            xs = s2s[skey]["compliance"]["mean"]
            ys = s2v[vkey]["sym_valid_pair"]["mean"]
            cov = s2v[vkey]["covqa_norm_recall"]["mean"]
            ax_r.scatter(xs, ys, color=col, marker=mk, s=sz, edgecolor="#111111", linewidth=0.6, zorder=4)
            ax_r.annotate(
                f"{lbl}\n(CovQA {cov:.2f})",
                (xs, ys),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.5,
                color="#222222",
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=0, shrinkB=4) if abs(dx) > 40 or abs(dy) > 12 else None,
            )

        ax_r.set_xlim(-0.06, 1.08)
        ax_r.set_ylim(0.04, 0.20)
        ax_r.set_xlabel("Short-Answer Constraint Compliance (24q Suite; >= 0.85 Target)")
        ax_r.set_ylabel("Open-Ended Valid Pairwise Diversity (SymValidPair)")
        ax_r.set_title(f"{title_prefix}\nOpen-Ended Diversity vs. Right-to-Stop Compliance")

    fig.suptitle(
        "Figure 3: Existing 2025–2026 Inference Samplers Leave an Unresolved Quality–Diversity–Stopping Gap (val_unseen + Short Suite)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    _save_fig(fig, "fig3_baseline_landscape.png")


def main() -> None:
    _setup_style()
    cov_idx = {
        r["id"]: r
        for r in (
            json.loads(l)
            for l in (ROOT / "data" / "frozen" / "coverageqa.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    }
    rep = json.loads((WS5_DIR / "ws5_complete_report.json").read_text(encoding="utf-8"))
    cov_rows = compute_covqa_yield_vs_groups()
    same_max = compute_same_weight_maxima(cov_idx)
    make_fig1(cov_rows, same_max)
    make_fig2(rep)
    make_fig3(rep)
    print("Generated all 3 V3.2 figures in:", [str(d) for d in OUT_DIRS])


if __name__ == "__main__":
    main()
