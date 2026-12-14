#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
# ]
# ///
"""Generate 300 DPI PNG + vector PDF figures for Stage II RAC results directly from verified JSON summaries."""

from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "phase2_rac_results" / "figures"

# Okabe-Ito colorblind-safe palette (consistent across all figures)
NAVY = "#1B365D"
BLUE = "#0072B2"
SKY = "#56B4E9"
TEAL = "#009E73"      # RAC (Ours)
ORANGE = "#E69F00"    # TLC
VERMILION = "#D55E00" # EGI
PURPLE = "#CC79A7"    # DAEDAL
SLATE = "#5C6773"     # Det baseline
LIGHT_BG = "#F7F9FC"
RED_FAIL = "#C0392B"
GREEN_PASS = "#1E8449"


def r1(pct: float) -> str:
    return str(Decimal(str(pct)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Lato", "Arial"],
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "axes.labelweight": "bold",
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.24,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def save_both(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def load_jsons() -> tuple[dict, dict, dict]:
    p2b1 = json.loads((ROOT / "results/stage2_phase2b1/phase2b1_gate1_summary.json").read_text())
    p2c = json.loads((ROOT / "results/stage2_phase2c/phase2c_summary.json").read_text())
    p2d = json.loads((ROOT / "results/stage2_phase2d/phase2d_summary.json").read_text())
    return p2b1, p2c, p2d


def parse_pos0_count(val: str) -> int:
    return int(str(val).split("/")[0])


def draw_sig_bracket(
    ax: plt.Axes,
    x1: float,
    x2: float,
    y: float,
    h: float,
    text: str,
    color: str = NAVY,
    fontsize: float = 7.4,
) -> None:
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.2, color=color, clip_on=False)
    yrange = max(1.0, abs(ax.get_ylim()[1] - ax.get_ylim()[0]))
    ax.text(
        0.5 * (x1 + x2),
        y + h + 0.008 * yrange,
        text,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        fontweight="bold",
        color=color,
    )


# ---------------------------------------------------------------------------
# Figure 1: Pareto Front vs External Baselines (Seed 101 + DAEDAL s42 ref)
# ---------------------------------------------------------------------------
def build_fig1_pareto(p2d: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.3), layout="constrained", sharey=True)

    arms_cfg = [
        ("b0_det_s101", "Det (Baseline)", SLATE, "s", 1.0),
        ("pair_pl15_s101", "PL15 (Matched Prior)", BLUE, "o", 1.0),
        ("tlc10_s101", "TLC (T_pos=1.0)", ORANGE, "^", 1.0),
        ("egi_s101", "EGI", VERMILION, "X", 1.0),
        ("daedal_s42_ref", "DAEDAL (dyn NFE, s42)", PURPLE, "D", 0.92),
        ("m3_rac318_s101", "RAC (Ours)", TEAL, "*", 1.75),
    ]

    # Carefully tuned direct label offsets (dx_pts, dy_pts, ha) — zero collisions
    offsets = {
        "dream": {
            "b0_det_s101": (8, 12, "left"),
            "pair_pl15_s101": (-8, 12, "right"),
            "tlc10_s101": (-8, -14, "right"),
            "egi_s101": (-10, 12, "right"),
            "daedal_s42_ref": (9, 2, "left"),
            "m3_rac318_s101": (12, 8, "left"),
        },
        "llada": {
            "b0_det_s101": (-10, 14, "right"),
            "pair_pl15_s101": (-2, 20, "center"),
            "tlc10_s101": (10, -10, "left"),
            "egi_s101": (-8, -16, "right"),
            "daedal_s42_ref": (-2, 18, "center"),
            "m3_rac318_s101": (12, 6, "left"),
        },
    }

    titles = {
        "dream": "(a) Dream-7B (Seed 101 + DAEDAL s42 Ref)",
        "llada": "(b) LLaDA-8B (Seed 101 + DAEDAL s42 Ref)",
    }

    for ax, fam in zip(axes, ["dream", "llada"]):
        inf_m = p2d["infchat_baselines"][fam]
        cov_m = p2d["covqa_baselines"][fam]
        det_acc = cov_m["b0_det_s101"]["acc"] * 100.0
        ni_floor = det_acc - 3.0

        ax.axhspan(ni_floor, 73.5, color="#EAF7F0", alpha=0.55, zorder=0)
        ax.axhspan(40.0, ni_floor, color="#FDEDEC", alpha=0.45, zorder=0)
        ax.axhline(ni_floor, color=RED_FAIL, linestyle="--", linewidth=1.3, zorder=1)

        # Place Guardrail label in clear whitespace on each panel
        if fam == "dream":
            ax.text(
                0.065,
                ni_floor - 1.35,
                f"Factual NI Guardrail (Det - 3 pp = {ni_floor:.1f}%)",
                fontsize=7.6,
                color=RED_FAIL,
                fontweight="bold",
                ha="left",
            )
        else:
            ax.text(
                0.065,
                ni_floor - 1.35,
                f"Factual NI Guardrail (Det - 3 pp = {ni_floor:.1f}%)",
                fontsize=7.6,
                color=RED_FAIL,
                fontweight="bold",
                ha="left",
            )

        for key, label, color, marker, mult in arms_cfg:
            svp = inf_m[key]["svp"]
            clean = inf_m[key]["clean_rate"] * 100.0
            acc = cov_m[key]["acc"] * 100.0
            groups = cov_m[key]["groups"]
            size = (110 + 3.2 * (clean - 70.0) * 1.4) * mult
            edge = NAVY if key == "m3_rac318_s101" else "white"
            lw = 1.5 if key == "m3_rac318_s101" else 0.9
            z = 6 if key == "m3_rac318_s101" else 4

            ax.scatter(
                svp,
                acc,
                s=size,
                c=color,
                marker=marker,
                edgecolors=edge,
                linewidths=lw,
                alpha=0.90,
                zorder=z,
            )

            dx, dy, ha = offsets[fam][key]
            short_name = label.split(" (")[0]
            if key == "daedal_s42_ref":
                short_name = "DAEDAL*"
            lbl = f"{short_name}\nClean {r1(clean)}% | {groups}g"
            if key == "m3_rac318_s101":
                lbl = f"RAC (Ours)\nClean {r1(clean)}% | {groups}g"
            ax.annotate(
                lbl,
                xy=(svp, acc),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=7.5 if key != "m3_rac318_s101" else 8.1,
                fontweight="bold" if key == "m3_rac318_s101" else "normal",
                color=NAVY if key == "m3_rac318_s101" else "#222222",
                bbox=dict(
                    boxstyle="round,pad=0.22",
                    facecolor="#E8F8F2" if key == "m3_rac318_s101" else "white",
                    edgecolor=TEAL if key == "m3_rac318_s101" else "#D5DBDB",
                    alpha=0.94,
                    lw=1.1 if key == "m3_rac318_s101" else 0.7,
                ),
                zorder=7 if key == "m3_rac318_s101" else 5,
            )

        if fam == "llada":
            egi_x, egi_y = inf_m["egi_s101"]["svp"], cov_m["egi_s101"]["acc"] * 100.0
            ax.annotate(
                "EGI factual collapse:\n-16.9 pp* vs RAC",
                xy=(egi_x - 0.002, egi_y),
                xytext=(0.114, 48.0),
                ha="center",
                fontsize=7.7,
                fontweight="bold",
                color=RED_FAIL,
                arrowprops=dict(arrowstyle="->", color=RED_FAIL, lw=1.3),
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FDEDEC", edgecolor=RED_FAIL, lw=0.8),
                zorder=8,
            )
            tlc_x, tlc_y = inf_m["tlc10_s101"]["svp"], cov_m["tlc10_s101"]["acc"] * 100.0
            ax.annotate(
                "TLC -5.0 pp* Acc\n& -3.8 pp* Clean vs RAC",
                xy=(tlc_x - 0.002, tlc_y),
                xytext=(0.114, 56.5),
                ha="center",
                fontsize=7.5,
                fontweight="bold",
                color=ORANGE,
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2),
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF9E7", edgecolor=ORANGE, lw=0.8),
                zorder=8,
            )

        ax.set_title(titles[fam], pad=8)
        ax.set_xlabel("Open-Ended Useful Diversity: InfChat SVP (↑)")
        ax.set_xlim(0.060, 0.203)
        ax.set_ylim(42.0, 72.0)

    axes[0].set_ylabel("Factual Preservation: CoverageQA Accuracy % (↑)")

    legend_handles = [
        Line2D([0], [0], marker=m, color="w", label=lbl, markerfacecolor=c,
               markeredgecolor=NAVY if "RAC" in lbl else "white",
               markersize=11 if "RAC" in lbl else 8)
        for _, lbl, c, m, _ in arms_cfg
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=6,
        frameon=True,
        facecolor=LIGHT_BG,
        edgecolor="#D0D7DE",
    )
    fig.suptitle(
        "Pareto Frontier: Open-Ended Diversity (InfChat SVP) vs. Factual Accuracy (CoverageQA) | Marker size ~ Clean Rate",
        fontsize=11.0,
        fontweight="bold",
        y=1.13,
        color=NAVY,
    )
    save_both(fig, "fig1_pareto_external_baselines")


# ---------------------------------------------------------------------------
# Figure 2: Multi-Seed InfChat Replication & Mechanistic Proof
# ---------------------------------------------------------------------------
def build_fig2_multiseed_infchat(p2c: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.8), layout="constrained")
    seeds = ["42", "101", "202"]
    arms = [
        ("b0_det", "Det (Baseline)", SLATE, ""),
        ("pair_pl15", "PL15 (Prior)", BLUE, "//"),
        ("m3_rac318", "RAC (Ours)", TEAL, ""),
    ]
    models = [("dream", "Dream-7B"), ("llada", "LLaDA-8B")]
    x_base = np.arange(len(models))
    width = 0.25

    # Panel (a): InfChat SVP 3-seed mean + seed dots
    ax = axes[0]
    for j, (arm_key, arm_lbl, color, hatch) in enumerate(arms):
        means, max_dots = [], []
        for i, (m_key, _) in enumerate(models):
            vals = [p2c["infchat_per_seed"][m_key][arm_key][s]["svp"] for s in seeds]
            mean_v = float(np.mean(vals))
            means.append(mean_v)
            max_dots.append(max(mean_v, max(vals)))
            xpos = x_base[i] + (j - 1) * width
            for k_s, v in enumerate(vals):
                ax.scatter(xpos + (k_s - 1) * 0.032, v, s=26, color="white", edgecolor=NAVY, lw=0.9, zorder=5)
        bars = ax.bar(
            x_base + (j - 1) * width,
            means,
            width * 0.92,
            color=color,
            hatch=hatch,
            edgecolor=NAVY if arm_key == "m3_rac318" else "white",
            linewidth=1.3 if arm_key == "m3_rac318" else 0.7,
            label=arm_lbl,
            zorder=3,
        )
        for b, mval, md in zip(bars, means, max_dots):
            ax.text(
                b.get_x() + b.get_width() / 2,
                md + 0.005,
                f"{mval:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if arm_key == "m3_rac318" else "normal",
                color=NAVY if arm_key == "m3_rac318" else "#222222",
            )

    ax.set_ylim(0, 0.228)
    draw_sig_bracket(ax, x_base[0] - width, x_base[0] + width, 0.175, 0.005, "+0.0489* (p_holm=0.014)")
    draw_sig_bracket(ax, x_base[1] - width, x_base[1] + width, 0.200, 0.005, "+0.0441* (p_holm=0.027)")
    draw_sig_bracket(ax, x_base[1], x_base[1] + width, 0.181, 0.004, "+0.0219* (p=0.027)", fontsize=7.0)

    ax.set_xticks(x_base)
    ax.set_xticklabels([m[1] for m in models], fontweight="bold")
    ax.set_ylabel("InfChat SVP (↑)")
    ax.set_title("(a) Open-Ended Diversity (SVP, 3 Seeds)")

    # Panel (b): InfChat Clean Rate (%) + P(both valid) diamond annotation
    ax = axes[1]
    for j, (arm_key, arm_lbl, color, hatch) in enumerate(arms):
        means, pboth_means, max_dots = [], [], []
        for i, (m_key, _) in enumerate(models):
            vals = [p2c["infchat_per_seed"][m_key][arm_key][s]["clean_rate"] * 100.0 for s in seeds]
            pb_vals = [p2c["infchat_per_seed"][m_key][arm_key][s]["p_both_valid"] * 100.0 for s in seeds]
            mv = float(np.mean(vals))
            means.append(mv)
            max_dots.append(max(mv, max(vals)))
            pboth_means.append(float(np.mean(pb_vals)))
            xpos = x_base[i] + (j - 1) * width
            for k_s, v in enumerate(vals):
                ax.scatter(xpos + (k_s - 1) * 0.032, v, s=24, color="white", edgecolor=NAVY, lw=0.8, zorder=5)
        bars = ax.bar(
            x_base + (j - 1) * width,
            means,
            width * 0.92,
            color=color,
            hatch=hatch,
            edgecolor=NAVY if arm_key == "m3_rac318" else "white",
            linewidth=1.3 if arm_key == "m3_rac318" else 0.7,
            zorder=3,
        )
        ax.scatter(
            x_base + (j - 1) * width,
            pboth_means,
            s=42,
            marker="D",
            color="#F4D03F",
            edgecolor=NAVY,
            linewidth=1.0,
            zorder=6,
        )
        for b, mval, md in zip(bars, means, max_dots):
            ax.text(
                b.get_x() + b.get_width() / 2,
                md + 2.0,
                f"{r1(mval)}%",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if arm_key == "m3_rac318" else "normal",
                color=NAVY if arm_key == "m3_rac318" else "#222222",
            )

    ax.set_ylim(0, 122)
    draw_sig_bracket(ax, x_base[0], x_base[0] + width, 98.5, 2.5, "+5.4 pp* Clean\n+7.4 pp* P(both)", fontsize=7.0)
    draw_sig_bracket(ax, x_base[1], x_base[1] + width, 102.5, 2.5, "+5.0 pp* Clean\n+8.5 pp* P(both)", fontsize=7.0)

    ax.set_xticks(x_base)
    ax.set_xticklabels([m[1] for m in models], fontweight="bold")
    ax.set_ylabel("Clean Rate (%) & P(both valid) (%) (↑)")
    ax.set_title("(b) Generation Validity (3/3 Seeds Won)")

    # Panel (c): Mechanistic Proof across 3 seeds = 480 draws
    ax = axes[2]
    fail_groups = ["Dream:\nPos0 <eos> Count", "LLaDA:\nOccluded Tokens"]
    xg = np.arange(len(fail_groups))
    for j, (arm_key, arm_lbl, color, hatch) in enumerate(arms):
        dream_pos0 = sum(parse_pos0_count(p2c["infchat_per_seed"]["dream"][arm_key][s]["pos0_eos"]) for s in seeds)
        llada_occl = sum(int(p2c["infchat_per_seed"]["llada"][arm_key][s]["occluded_tok"]) for s in seeds)
        vals = [dream_pos0, llada_occl]
        bars = ax.bar(
            xg + (j - 1) * width,
            vals,
            width * 0.92,
            color=color,
            hatch=hatch,
            edgecolor=NAVY if arm_key == "m3_rac318" else "white",
            linewidth=1.3 if arm_key == "m3_rac318" else 0.7,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 2.2,
                f"{v}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=NAVY if arm_key == "m3_rac318" else "#222222",
            )

    ax.annotate(
        "-56% vs Det\n(-46% vs PL15)",
        xy=(xg[0] + width, 24),
        xytext=(xg[0] + 0.14, 64),
        ha="center",
        fontsize=7.6,
        fontweight="bold",
        color=TEAL,
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.3),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#E8F8F2", edgecolor=TEAL, lw=0.9),
    )
    ax.annotate(
        "116 -> 2\n(-98.3% occlusion)",
        xy=(xg[1] + width, 7),
        xytext=(xg[1] + 0.08, 64),
        ha="center",
        fontsize=7.6,
        fontweight="bold",
        color=TEAL,
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.3),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#E8F8F2", edgecolor=TEAL, lw=0.9),
    )

    ax.set_xticks(xg)
    ax.set_xticklabels(fail_groups, fontweight="bold")
    ax.set_ylim(0, 134)
    ax.set_ylabel("Total Failure Count / 480 Draws (↓)")
    ax.set_title("(c) Mechanistic Failure Reduction (3 Seeds)")

    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=NAVY, markersize=6, label="Individual seed (42, 101, 202)"))
    handles.append(Line2D([0], [0], marker="D", color="w", markerfacecolor="#F4D03F", markeredgecolor=NAVY, markersize=7, label="P(both valid) % (in Panel b)"))
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=5,
        frameon=True,
        facecolor=LIGHT_BG,
        edgecolor="#D0D7DE",
    )
    fig.suptitle(
        "Multi-Seed Replication on Infinity-Chat (20q, K=8, L=128, T=64, Seeds 42/101/202): Cleanliness, Diversity, and Mechanism",
        fontsize=10.8,
        fontweight="bold",
        y=1.13,
        color=NAVY,
    )
    save_both(fig, "fig2_multiseed_infchat_and_mechanism")


# ---------------------------------------------------------------------------
# Figure 3: CoverageQA Multi-Seed, Baselines Accuracy, and K={2,4,8,16} Scaling
# ---------------------------------------------------------------------------
def build_fig3_covqa_scaling(p2c: dict, p2d: dict) -> None:
    fig = plt.figure(figsize=(13.4, 8.8), layout="constrained")
    subfigs = fig.subfigures(2, 2, wspace=0.06, hspace=0.10)

    arms = [
        ("b0_det", "Det (Baseline)", SLATE, ""),
        ("pair_pl15", "PL15 (Prior)", BLUE, "//"),
        ("m3_rac318", "RAC (Ours)", TEAL, ""),
    ]

    # (a) Top-left: CovQA Multi-Seed Groups
    ax_a = subfigs[0, 0].subplots()
    groups_lbl = ["Dream\nFresh (101,202)", "Dream\nAll 3 Seeds", "LLaDA\nFresh (101,202)", "LLaDA\nAll 3 Seeds"]
    xg = np.arange(len(groups_lbl))
    width = 0.25

    def _covqa_group_mean(fam: str, arm: str, seed_list: list[str]) -> tuple[float, float]:
        gs = [p2c["covqa_per_seed"][fam][arm][s]["groups"] for s in seed_list]
        accs = [p2c["covqa_per_seed"][fam][arm][s]["acc"] * 100.0 for s in seed_list]
        return float(np.mean(gs)), float(np.mean(accs))

    specs = [
        ("dream", ["101", "202"]),
        ("dream", ["42", "101", "202"]),
        ("llada", ["101", "202"]),
        ("llada", ["42", "101", "202"]),
    ]

    for j, (arm_key, arm_lbl, color, hatch) in enumerate(arms):
        vals, accs = [], []
        for fam, slist in specs:
            g_m, a_m = _covqa_group_mean(fam, arm_key, slist)
            vals.append(g_m)
            accs.append(a_m)
        bars = ax_a.bar(
            xg + (j - 1) * width,
            vals,
            width * 0.92,
            color=color,
            hatch=hatch,
            edgecolor=NAVY if arm_key == "m3_rac318" else "white",
            linewidth=1.3 if arm_key == "m3_rac318" else 0.7,
            label=arm_lbl,
            zorder=3,
        )
        for b, gv, av in zip(bars, vals, accs):
            ax_a.text(
                b.get_x() + b.get_width() / 2,
                gv + 0.6,
                f"{gv:.1f}\n({av:.0f}%)",
                ha="center",
                va="bottom",
                fontsize=6.6,
                fontweight="bold" if arm_key == "m3_rac318" else "normal",
                color=NAVY if arm_key == "m3_rac318" else "#222222",
            )

    ax_a.set_xticks(xg)
    ax_a.set_xticklabels(groups_lbl, fontsize=7.9, fontweight="bold")
    ax_a.set_ylim(0, 44)
    ax_a.set_ylabel("Distinct Answer Groups (↑) [Acc %]")
    ax_a.set_title("(a) CoverageQA Multi-Seed Distinct Groups & Accuracy")
    ax_a.legend(loc="upper center", frameon=True, facecolor=LIGHT_BG, ncol=3, fontsize=7.3)

    # (b) Top-right: CovQA External Baselines Accuracy (Seed 101)
    ax_b = subfigs[0, 1].subplots()
    ext_arms = [
        ("b0_det_s101", "Det", SLATE, ""),
        ("pair_pl15_s101", "PL15", BLUE, "//"),
        ("tlc10_s101", "TLC", ORANGE, ".."),
        ("egi_s101", "EGI", VERMILION, "xx"),
        ("m3_rac318_s101", "RAC (Ours)", TEAL, ""),
    ]
    xm = np.arange(2)
    ew = 0.16
    for j, (ek, elbl, col, ht) in enumerate(ext_arms):
        accs = [p2d["covqa_baselines"][fam][ek]["acc"] * 100.0 for fam in ["dream", "llada"]]
        grps = [p2d["covqa_baselines"][fam][ek]["groups"] for fam in ["dream", "llada"]]
        bars = ax_b.bar(
            xm + (j - 2) * ew,
            accs,
            ew * 0.90,
            color=col,
            hatch=ht,
            edgecolor=NAVY if ek == "m3_rac318_s101" else "white",
            linewidth=1.3 if ek == "m3_rac318_s101" else 0.7,
            label=elbl,
            zorder=3,
        )
        for b, av, gv in zip(bars, accs, grps):
            ax_b.text(
                b.get_x() + b.get_width() / 2,
                av + 1.2,
                f"{r1(av)}%\n({gv}g)",
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold" if ek == "m3_rac318_s101" else "normal",
            )

    for idx_m, fam in enumerate(["dream", "llada"]):
        ni_acc = p2d["covqa_baselines"][fam]["b0_det_s101"]["acc"] * 100.0 - 3.0
        ax_b.plot([idx_m - 0.42, idx_m + 0.42], [ni_acc, ni_acc], color=RED_FAIL, linestyle="--", lw=1.3, zorder=5)

    ax_b.annotate(
        "EGI collapses\n-16.9 pp* vs RAC",
        xy=(1 + ew, 45.6),
        xytext=(1 + 0.16, 25.0),
        ha="center",
        fontsize=7.3,
        fontweight="bold",
        color=RED_FAIL,
        arrowprops=dict(arrowstyle="->", color=RED_FAIL, lw=1.3),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FDEDEC", edgecolor=RED_FAIL, lw=0.8),
        zorder=6,
    )
    ax_b.set_xticks(xm)
    ax_b.set_xticklabels(["Dream-7B (Seed 101)", "LLaDA-8B (Seed 101)"], fontweight="bold")
    ax_b.set_ylim(0, 86)
    ax_b.set_ylabel("Per-Draw Factual Accuracy % (↑)")
    ax_b.set_title("(b) CoverageQA Accuracy vs. External Baselines (Seed 101)")
    ax_b.legend(loc="upper center", frameon=True, facecolor=LIGHT_BG, ncol=5, fontsize=7.0)

    # (c) Bottom-left: InfChat SVP Scaling K={2,4,8,16}
    axs_c = subfigs[1, 0].subplots(1, 2, sharey=True)
    ks = [2, 4, 8, 16]
    k_keys = ["k2", "k4", "k8", "k16"]
    line_styles = {
        "b0_det": ("Det", SLATE, "s", "--", 1.8),
        "pair_pl15": ("PL15", BLUE, "o", "-.", 1.9),
        "m3_rac318": ("RAC (Ours)", TEAL, "*", "-", 2.6),
    }
    for ax_sub, (fam, flbl) in zip(axs_c, [("dream", "Dream-7B"), ("llada", "LLaDA-8B")]):
        for ak, (albl, col, mk, ls, lw) in line_styles.items():
            ys = [p2c["infchat_nested_k16"][fam][ak][kk]["svp"] for kk in k_keys]
            ax_sub.plot(ks, ys, marker=mk, linestyle=ls, linewidth=lw, color=col,
                        markersize=9 if ak == "m3_rac318" else 5.5,
                        markeredgecolor=NAVY if ak == "m3_rac318" else "white",
                        label=albl, zorder=5 if ak == "m3_rac318" else 3)
            ax_sub.text(16.4, ys[-1], f"{ys[-1]:.3f}", va="center", ha="left",
                        fontsize=7.3, fontweight="bold" if ak == "m3_rac318" else "normal",
                        color=NAVY if ak == "m3_rac318" else col)
        ax_sub.set_xticks(ks)
        ax_sub.set_xlim(1.2, 20.0)
        ax_sub.set_ylim(0.088, 0.205)
        ax_sub.set_xlabel("Sample budget K")
        ax_sub.set_title(flbl, fontsize=9.2)
    axs_c[0].set_ylabel("InfChat SVP (↑)")
    axs_c[0].legend(loc="upper left", frameon=True, facecolor=LIGHT_BG, fontsize=7.0, ncol=3)
    subfigs[1, 0].suptitle("(c) InfChat SVP Scaling across K = 2..16 (Pooled Fresh 101+202)", fontsize=10.0, fontweight="bold", color="#111111")

    # (d) Bottom-right: CovQA Groups Scaling K={2,4,8,16}
    axs_d = subfigs[1, 1].subplots(1, 2, sharey=True)
    for ax_sub, (fam, flbl) in zip(axs_d, [("dream", "Dream-7B"), ("llada", "LLaDA-8B")]):
        for ak, (albl, col, mk, ls, lw) in line_styles.items():
            ys = [p2c["covqa_nested_k16"][fam][ak][kk]["groups_sum"] for kk in k_keys]
            ax_sub.plot(ks, ys, marker=mk, linestyle=ls, linewidth=lw, color=col,
                        markersize=9 if ak == "m3_rac318" else 5.5,
                        markeredgecolor=NAVY if ak == "m3_rac318" else "white",
                        label=albl, zorder=5 if ak == "m3_rac318" else 3)
            ax_sub.text(16.4, ys[-1], f"{ys[-1]}", va="center", ha="left",
                        fontsize=7.5, fontweight="bold" if ak == "m3_rac318" else "normal",
                        color=NAVY if ak == "m3_rac318" else col)
        ax_sub.set_xticks(ks)
        ax_sub.set_xlim(1.2, 19.2)
        ax_sub.set_ylim(10, 47)
        ax_sub.set_xlabel("Sample budget K")
        ax_sub.set_title(flbl, fontsize=9.2)
    axs_d[0].set_ylabel("Distinct Correct Groups (↑)")
    axs_d[0].legend(loc="upper left", frameon=True, facecolor=LIGHT_BG, fontsize=7.0)
    subfigs[1, 1].suptitle("(d) CoverageQA Distinct Groups Scaling K = 2..16 (Pooled Fresh)", fontsize=10.0, fontweight="bold", color="#111111")

    fig.suptitle(
        "Factual Diversity (CoverageQA) & Sample-Budget Scaling K ∈ {2, 4, 8, 16}",
        fontsize=11.4,
        fontweight="bold",
        color=NAVY,
    )
    save_both(fig, "fig3_covqa_multiseed_and_scaling")


# ---------------------------------------------------------------------------
# Figure 4: Zero-Tuning Block Transfer & Short32 Guardrail
# ---------------------------------------------------------------------------
def build_fig4_block_short32(p2b1: dict, p2c: dict, p2d: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.8), layout="constrained")

    # Panel (a): Block Diffusion Clean & P(both)
    ax = axes[0]
    b_models = [("sdar", "SDAR-8B\n(block=32)"), ("llada2", "LLaDA2.0-mini\n(block=32)")]
    xb = np.arange(len(b_models))
    bw = 0.19
    series_a = [
        ("pair_pl15_s101", "clean_rate", "PL15 Clean%", BLUE, "//"),
        ("m3_rac318_s101", "clean_rate", "RAC Clean%", TEAL, ""),
        ("pair_pl15_s101", "p_both_valid", "PL15 P(both)%", SKY, "//"),
        ("m3_rac318_s101", "p_both_valid", "RAC P(both)%", GREEN_PASS, ""),
    ]
    offsets_x = [-1.5 * bw, -0.5 * bw, 0.5 * bw, 1.5 * bw]
    for off, (ak, mk, lbl, col, ht) in zip(offsets_x, series_a):
        vals = [p2d["block_transfer"][bm][ak][mk] * 100.0 for bm, _ in b_models]
        bars = ax.bar(
            xb + off,
            vals,
            bw * 0.90,
            color=col,
            hatch=ht,
            edgecolor=NAVY if "RAC" in lbl else "white",
            linewidth=1.1 if "RAC" in lbl else 0.7,
            label=lbl,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 1.5,
                r1(v),
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold" if "RAC" in lbl else "normal",
            )
    ax.set_ylim(0, 129)
    draw_sig_bracket(ax, xb[0] - 1.5 * bw, xb[0] - 0.5 * bw, 104.0, 2.2, "+5.6 pp*", fontsize=7.6)
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in b_models], fontweight="bold")
    ax.set_ylabel("Percentage (%) (↑)")
    ax.set_title("(a) Zero-Tuning Block Transfer: Clean & P(both)")
    ax.legend(loc="upper center", frameon=True, facecolor=LIGHT_BG, ncol=2, fontsize=6.9)

    # Panel (b): Block Diffusion SVP + 95% CI + Rep4
    ax = axes[1]
    bw2 = 0.30
    for j, (ak, lbl, col, ht) in enumerate([
        ("pair_pl15_s101", "PL15 (Matched Prior)", BLUE, "//"),
        ("m3_rac318_s101", "RAC (Ours, Zero-Tuning)", TEAL, ""),
    ]):
        svps, yerr_lo, yerr_hi, rep4s = [], [], [], []
        for bm, _ in b_models:
            rec = p2d["block_transfer"][bm][ak]
            v = rec["svp"]
            svps.append(v)
            yerr_lo.append(v - rec["svp_ci_low"])
            yerr_hi.append(rec["svp_ci_high"] - v)
            rep4s.append(rec["rep4"])
        xpos = xb + (j - 0.5) * bw2
        bars = ax.bar(
            xpos,
            svps,
            bw2 * 0.90,
            yerr=[yerr_lo, yerr_hi],
            capsize=4,
            error_kw=dict(ecolor=NAVY, lw=1.2),
            color=col,
            hatch=ht,
            edgecolor=NAVY if "RAC" in lbl else "white",
            linewidth=1.2 if "RAC" in lbl else 0.7,
            label=lbl,
            zorder=3,
        )
        for b, v, hi, r4 in zip(bars, svps, yerr_hi, rep4s):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + hi + 0.006,
                f"{v:.4f}\n(Rep4 {r4:.4f})",
                ha="center",
                va="bottom",
                fontsize=6.8,
                fontweight="bold" if "RAC" in lbl else "normal",
            )
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in b_models], fontweight="bold")
    ax.set_ylim(0, 0.262)
    ax.set_ylabel("InfChat SVP with 95% CI (↑)")
    ax.set_title("(b) Block Diffusion SVP & 4-Gram Repetition")
    ax.legend(loc="upper center", frameon=True, facecolor=LIGHT_BG, fontsize=7.0)

    # Panel (c): Short32 Guardrail
    ax = axes[2]
    xm = np.arange(2)
    sw = 0.19
    short_arms = [
        ("Det (s42)", SLATE, "", [
            p2b1["families"]["dream"]["arms"]["b0_det"]["short32"]["compliance_mean"] * 100.0,
            p2b1["families"]["llada"]["arms"]["b0_det"]["short32"]["compliance_mean"] * 100.0,
        ]),
        ("DAEDAL (s42)", PURPLE, "..", [
            p2b1["families"]["dream"]["stage1_short32_refs"]["daedal"]["compliance_mean"] * 100.0,
            p2b1["families"]["llada"]["stage1_short32_refs"]["daedal"]["compliance_mean"] * 100.0,
        ]),
        ("PL15 (s42)", BLUE, "//", [
            p2b1["families"]["dream"]["arms"]["b1c_pl15"]["short32"]["compliance_mean"] * 100.0,
            p2b1["families"]["llada"]["arms"]["b1c_pl15"]["short32"]["compliance_mean"] * 100.0,
        ]),
        ("RAC (Ours, 3-seed)", TEAL, "", [
            p2c["short32_m3"]["dream"]["all3_mean_compliance"] * 100.0,
            p2c["short32_m3"]["llada"]["all3_mean_compliance"] * 100.0,
        ]),
    ]
    rac_max_dots = [
        max(p2c["short32_m3"][fam][sk]["compliance"] * 100.0 for sk in ["s42", "s101", "s202"])
        for fam in ["dream", "llada"]
    ]
    for j, (lbl, col, ht, vals) in enumerate(short_arms):
        bars = ax.bar(
            xm + (j - 1.5) * sw,
            vals,
            sw * 0.90,
            color=col,
            hatch=ht,
            edgecolor=NAVY if "RAC" in lbl else "white",
            linewidth=1.3 if "RAC" in lbl else 0.7,
            label=lbl,
            zorder=3,
        )
        for idx_b, (b, v) in enumerate(zip(bars, vals)):
            y_txt = max(v, rac_max_dots[idx_b]) + 2.2 if "RAC" in lbl else v + 2.2
            ax.text(
                b.get_x() + b.get_width() / 2,
                y_txt,
                f"{r1(v)}%",
                ha="center",
                va="bottom",
                fontsize=6.8,
                fontweight="bold" if "RAC" in lbl else "normal",
            )
    for i, fam in enumerate(["dream", "llada"]):
        for k_s, sk in enumerate(["s42", "s101", "s202"]):
            v = p2c["short32_m3"][fam][sk]["compliance"] * 100.0
            ax.scatter(xm[i] + 1.5 * sw + (k_s - 1) * 0.028, v, s=24, color="white", edgecolor=NAVY, lw=0.8, zorder=5)

    ax.axhline(85.0, color=RED_FAIL, linestyle="--", linewidth=1.4, zorder=4)
    ax.annotate(
        "Gate >= 85.0%\n(RAC 6/6 PASS)",
        xy=(0.50, 85.0),
        xytext=(0.50, 62.0),
        ha="center",
        fontsize=7.2,
        fontweight="bold",
        color=RED_FAIL,
        arrowprops=dict(arrowstyle="->", color=RED_FAIL, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=RED_FAIL, lw=0.9),
        zorder=6,
    )
    ax.set_xticks(xm)
    ax.set_xticklabels(["Dream-7B", "LLaDA-8B"], fontweight="bold")
    ax.set_ylim(0, 128)
    ax.set_ylabel("Short32 Compliance % (↑)")
    ax.set_title("(c) Short32 Conciseness Guardrail (24q, K=8)")
    ax.legend(loc="upper center", frameon=True, facecolor=LIGHT_BG, ncol=2, fontsize=6.8)

    fig.suptitle(
        "Zero-Tuning Block-Diffusion Transfer (block_length=32, Seed 101) & Short32 Conciseness Guardrail",
        fontsize=10.8,
        fontweight="bold",
        y=1.04,
        color=NAVY,
    )
    save_both(fig, "fig4_block_transfer_and_short32")


# ---------------------------------------------------------------------------
# Figure 5: Mechanism Overview Diagram + Honest U_add vs Joint Ablation
# ---------------------------------------------------------------------------
def build_fig5_overview_and_ablation(p2c: dict) -> None:
    fig = plt.figure(figsize=(14.2, 5.4), layout="constrained")
    subfigs = fig.subfigures(1, 2, width_ratios=[1.35, 1.0], wspace=0.04)

    # Panel (a): Visual Schematic of RAC vs Det
    ax_s = subfigs[0].subplots()
    ax_s.axis("off")
    ax_s.set_xlim(0, 100)
    ax_s.set_ylim(0, 76)
    ax_s.set_title("(a) Mechanism: Why Standard Det Collapses & How RAC Fixes Unmasking Order", pad=8)

    card_top = FancyBboxPatch((1.5, 40.5), 97, 32.5, boxstyle="round,pad=0.6,rounding_size=2.0",
                              facecolor="#FDEDEC", edgecolor=RED_FAIL, linewidth=1.2)
    ax_s.add_patch(card_top)
    ax_s.text(3.5, 69.5, "Standard Deterministic Confidence (Det): Premature Stop & Boundary Occlusion",
              fontsize=8.6, fontweight="bold", color=RED_FAIL)

    slots_top = [
        ("[M]\ne=0.58", "#FADBD8", RED_FAIL, True),
        ('"The"', "#D6EAF8", NAVY, False),
        ('"Paris"', "#D6EAF8", NAVY, False),
        ("[M]\nu=0.41", "#EBDEF0", PURPLE, False),
        ('"."', "#D6EAF8", NAVY, False),
        ("<eos>\nB_t=5", "#E5E7E9", SLATE, False),
    ]
    for idx, (txt, fc, ec, picked) in enumerate(slots_top):
        x0 = 4.0 + idx * 11.2
        box = FancyBboxPatch((x0, 52.0), 9.6, 12.2, boxstyle="round,pad=0.3,rounding_size=1.2",
                             facecolor=fc, edgecolor=ec, linewidth=2.0 if picked else 1.0)
        ax_s.add_patch(box)
        ax_s.text(x0 + 4.8, 58.1, txt, ha="center", va="center", fontsize=7.2,
                  fontweight="bold" if picked else "normal", color="#111111")
    ax_s.text(84.5, 58.1, "PICKED:\nPos 0 (<eos>)\n\nTokens 1..4\nOCCLUDED!",
              ha="center", va="center", fontsize=7.2, fontweight="bold", color=RED_FAIL,
              bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=RED_FAIL, lw=1.0))
    ax_s.text(3.5, 43.2,
              "-> Det picks highest-confidence slot Pos 0 (<eos> p=0.58) OR inserts <eos> left of committed tokens:\n"
              "   Dream: 43/480 empty Pos0 <eos>  |  LLaDA: 116 occluded content tokens cut off behind <eos>",
              fontsize=7.3, color="#78281F")

    card_bot = FancyBboxPatch((1.5, 2.5), 97, 34.0, boxstyle="round,pad=0.6,rounding_size=2.0",
                              facecolor="#E8F8F2", edgecolor=TEAL, linewidth=1.3)
    ax_s.add_patch(card_bot)
    ax_s.text(3.5, 33.2, "Ours — Reachability-Aware Commitment RAC (alpha=3, gamma=18): Exact Subset Re-ranking",
              fontsize=8.6, fontweight="bold", color=TEAL)

    slots_bot = [
        ("[M]\nhigh R_t!", "#F5B7B1", RED_FAIL, False),
        ('"The"', "#D6EAF8", NAVY, False),
        ('"Paris"', "#D6EAF8", NAVY, False),
        ("[M]\nhigh U_t*", "#ABEBC6", TEAL, True),
        ('"."', "#D6EAF8", NAVY, False),
        ("<eos>\nB_t=5", "#E5E7E9", SLATE, False),
    ]
    for idx, (txt, fc, ec, picked) in enumerate(slots_bot):
        x0 = 4.0 + idx * 11.2
        box = FancyBboxPatch((x0, 15.8), 9.6, 12.2, boxstyle="round,pad=0.3,rounding_size=1.2",
                             facecolor=fc, edgecolor=ec, linewidth=2.2 if picked else 1.0)
        ax_s.add_patch(box)
        ax_s.text(x0 + 4.8, 21.9, txt, ha="center", va="center", fontsize=7.2,
                  fontweight="bold" if picked else "normal", color="#111111")

    formula_box = FancyBboxPatch((72.2, 14.5), 24.5, 15.0, boxstyle="round,pad=0.4,rounding_size=1.2",
                                 facecolor="white", edgecolor=NAVY, linewidth=1.0)
    ax_s.add_patch(formula_box)
    ax_s.text(84.45, 22.0,
              "Q_RAC(S) ~ Q_0(PL15)\n* exp(alpha U_t - gamma R_t^all)\n\nStrict-TPP: 0 extra NFE\nBlock: B_t clipped to block",
              ha="center", va="center", fontsize=7.0, fontweight="bold", color=NAVY)
    ax_s.text(3.5, 5.5,
              "-> Penalizes boundary-occluding slots (R_t^all), promotes reachable diverse content (U_t) before B_t:\n"
              "   Dream: -56% Pos0 <eos> (43->19) | LLaDA: -98% OcclTok (116->2) | SDAR: +5.6 pp* Clean",
              fontsize=7.3, color="#0B5345")

    # Panel (b): Honest Interaction Ablation (InfChat Seed 101) — legend cleanly above bars
    axs_ab = subfigs[1].subplots(1, 2)
    ab_arms = [
        ("pair_pl15_s101", "PL15 (No RAC)", BLUE, "//"),
        ("uadd_metrics", "RAC U_add", SKY, ".."),
        ("joint_m3_s101", "RAC Joint (Frozen)", TEAL, ""),
    ]
    xm = np.arange(2)
    bw = 0.25

    ax_c = axs_ab[0]
    for j, (ak, albl, col, ht) in enumerate(ab_arms):
        vals = [p2c["infchat_uadd_ablation"][fam][ak]["clean_rate"] * 100.0 for fam in ["dream", "llada"]]
        bars = ax_c.bar(
            xm + (j - 1) * bw,
            vals,
            bw * 0.90,
            color=col,
            hatch=ht,
            edgecolor=NAVY if ak == "joint_m3_s101" else "white",
            linewidth=1.2 if ak == "joint_m3_s101" else 0.7,
            label=albl,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            ax_c.text(b.get_x() + b.get_width() / 2, v + 1.8, r1(v),
                      ha="center", va="bottom", fontsize=6.9,
                      fontweight="bold" if "RAC" in albl else "normal")
    ax_c.set_xticks(xm)
    ax_c.set_xticklabels(["Dream", "LLaDA"], fontweight="bold")
    ax_c.set_ylim(0, 114)
    ax_c.set_ylabel("Clean Rate % (↑)")
    ax_c.set_title("Clean Rate (s101)", fontsize=9.2, pad=20)

    ax_s2 = axs_ab[1]
    for j, (ak, albl, col, ht) in enumerate(ab_arms):
        vals = [p2c["infchat_uadd_ablation"][fam][ak]["svp"] for fam in ["dream", "llada"]]
        bars = ax_s2.bar(
            xm + (j - 1) * bw,
            vals,
            bw * 0.90,
            color=col,
            hatch=ht,
            edgecolor=NAVY if ak == "joint_m3_s101" else "white",
            linewidth=1.2 if ak == "joint_m3_s101" else 0.7,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            ax_s2.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}",
                       ha="center", va="bottom", fontsize=6.6,
                       fontweight="bold" if "RAC" in albl else "normal")
    ax_s2.text(
        0.5,
        0.205,
        "|ΔSVP| ≤ 0.0006 (p=1.00)\nGain comes from PL15 + U + R_all",
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=LIGHT_BG, edgecolor=NAVY, lw=0.8),
    )
    ax_s2.set_xticks(xm)
    ax_s2.set_xticklabels(["Dream", "LLaDA"], fontweight="bold")
    ax_s2.set_ylim(0, 0.232)
    ax_s2.set_ylabel("InfChat SVP (↑)")
    ax_s2.set_title("SVP (s101)", fontsize=9.2, pad=20)

    handles, labels = ax_c.get_legend_handles_labels()
    subfigs[1].legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.915),
        ncol=3,
        frameon=True,
        facecolor=LIGHT_BG,
        fontsize=7.2,
    )
    subfigs[1].suptitle("(b) Interaction Ablation: U_add vs. Joint RAC (InfChat s101)", fontsize=10.0, fontweight="bold")

    fig.suptitle(
        "Reachability-Aware Commitment (RAC): Mechanism Overview & Exact Interaction Ablation",
        fontsize=11.0,
        fontweight="bold",
        color=NAVY,
    )
    save_both(fig, "fig5_rac_method_overview_and_ablation")


def main() -> None:
    configure_style()
    p2b1, p2c, p2d = load_jsons()
    build_fig1_pareto(p2d)
    build_fig2_multiseed_infchat(p2c)
    build_fig3_covqa_scaling(p2c, p2d)
    build_fig4_block_short32(p2b1, p2c, p2d)
    build_fig5_overview_and_ablation(p2c)
    print(f"Generated 5 publication figures (PNG + PDF) in {OUT_DIR}")


if __name__ == "__main__":
    main()
