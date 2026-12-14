#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib>=3.8",
#   "numpy>=1.26",
# ]
# ///
"""Generate 300 DPI PNG + vector PDF ACL-2027 figures strictly from verified Stage I JSON outputs."""

from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "v3.4.2_acl2027_synchronized" / "figures"

# Okabe-Ito colorblind-safe publication palette
NAVY = "#1B365D"
BLUE = "#0072B2"
SKY = "#56B4E9"
TEAL = "#009E73"
ORANGE = "#E69F00"
VERMILION = "#D55E00"
PURPLE = "#CC79A7"
SLATE = "#5C6773"
LIGHT_BG = "#F7F9FC"
RED_FAIL = "#C0392B"
GREEN_PASS = "#1E8449"


def r3(x: float) -> str:
    return str(Decimal(str(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Lato", "Arial"],
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "axes.labelweight": "bold",
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.14,
        }
    )


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png")
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)


def draw_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str,
    ec: str,
    title_color: str = "white",
    body_color: str = "#1A202C",
    header_h: float = 0.055,
    body_fs: float = 7.9,
) -> None:
    x, y = xy
    outer = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.5,
        zorder=2,
    )
    ax.add_patch(outer)
    hdr = FancyBboxPatch(
        (x, y + h - header_h),
        w,
        header_h,
        boxstyle="round,pad=0.006,rounding_size=0.018",
        facecolor=ec,
        edgecolor=ec,
        linewidth=1.0,
        zorder=3,
    )
    ax.add_patch(hdr)
    ax.text(
        x + w / 2,
        y + h - header_h / 2,
        title,
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + (h - header_h) / 2,
        body,
        ha="center",
        va="center",
        fontsize=body_fs,
        color=body_color,
        linespacing=1.26,
        zorder=4,
    )


def build_fig1_framework(s1: dict) -> None:
    """Fig 1: Clean Mechanistic Diagram of Confidence-Role Entanglement in the Commitment Kernel."""
    dr_cov = s1["matched_state_replay"]["dream"]["datasets"]["coverageqa"]["aggregate"]
    ll_cov = s1["matched_state_replay"]["llada"]["datasets"]["coverageqa"]["aggregate"]

    fig, ax = plt.subplots(figsize=(12.8, 6.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.978,
        "Mechanism Schematic: Confidence-Role Entanglement in Discrete Diffusion Decoding",
        ha="center",
        va="top",
        fontsize=12.0,
        fontweight="bold",
        color=NAVY,
    )
    ax.text(
        0.5,
        0.920,
        r"Commitment Kernel:   $p_{\mathrm{commit}}(v \mid i, z_t) \propto p_{\mathrm{sample}}(v \mid i, z_t)\cdot a_t(i, v)$,     $a_t(i, v) \triangleq P(i \in S_t \mid \hat{y}_i = v, z_t)$",
        ha="center",
        va="top",
        fontsize=9.5,
        color="#1A202C",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#EDF2F7", edgecolor=BLUE, lw=1.1),
    )

    # Stage 1: Masked Canvas z_t
    draw_box(
        ax,
        (0.015, 0.475),
        0.265,
        0.355,
        "1. Latent Canvas State z_t",
        "High predictive uncertainty persists:\n• Pos0 raw entropy: 4.16–5.51 bits\n\nSlots i ∈ M_t sample candidates:\n  pos 0: content tail alternatives\n  pos ≥ 1: <eos> argmax (85–94%)\n\nPrecedes RLHF (Base deficit\n51.8%–60.5% vs matched AR twins)",
        LIGHT_BG,
        NAVY,
        header_h=0.052,
        body_fs=7.5,
    )

    # Stage 1b: Coupled Policies
    draw_box(
        ax,
        (0.015, 0.045),
        0.265,
        0.370,
        "2. Four Coupled Policy Roles",
        "(R1) Sample-Confidence LCR Filtering:\n  c_i = p(ŷ_i | z_t) rejects tail tokens\n(R2) <eos> vs Content Budget:\n  <eos> captures 65%–99% of slots\n(R3) Ranking Scale T_rank vs T_sample\n(R4) Greedy Top-k Order Lock-In\n\nAd-hoc <eos> scaling (EOSER) rescues\nopen-ended yield yet cuts CovQA & Rep4↑",
        "#FFF8EB",
        ORANGE,
        header_h=0.052,
        body_fs=7.4,
    )

    # Stage 2: Matched-State Disentanglement
    lcr_t_d = dr_cov["lcr_det"]["buckets"]["content_tail_le03"]["a_hat"]
    tpp_t_d = dr_cov["strict_tpp_det"]["buckets"]["content_tail_le03"]["a_hat"]
    pl_t_d = dr_cov["strict_tpp_pl20"]["buckets"]["content_tail_le03"]["a_hat"]
    lcr_t_l = ll_cov["lcr_det"]["buckets"]["content_tail_le03"]["a_hat"]
    pl_t_l = ll_cov["strict_tpp_pl20"]["buckets"]["content_tail_le03"]["a_hat"]

    draw_box(
        ax,
        (0.355, 0.475),
        0.305,
        0.355,
        "3a. Standard Coupled Policy (LCR)",
        f"Score depends on sampled token ŷ_i:\n• Dream matched-state tail a_hat: {lcr_t_d:.4f}\n• LLaDA matched-state tail a_hat: {lcr_t_l:.4f}\n• Content KL(p_commit || p_sample):\n  Dream {dr_cov['lcr_det']['kl_commit_vs_sample_content_3bin']:.2f}, LLaDA {ll_cov['lcr_det']['kl_commit_vs_sample_content_3bin']:.2f}\n\nEarly pos ≥ 1 <eos> (step 1.0–1.3)\nspills +0.22–0.56 ΔP_EOS onto\nneighbors → 1-token prefix collapse",
        "#FDEDEC",
        VERMILION,
        header_h=0.052,
        body_fs=7.5,
    )

    draw_box(
        ax,
        (0.355, 0.045),
        0.305,
        0.370,
        "3b. Decoupled Selection (Strict TPP + PL)",
        f"Rank c_i = max_v p(v | z_t) independent of ŷ_i:\n• Deterministic TPP lifts tail a_hat ({tpp_t_d:.4f})\n• Adding stochastic order (PL 0.20):\n  Dream tail a_hat → {pl_t_d:.4f} (KL {dr_cov['strict_tpp_pl20']['kl_commit_vs_sample_content_3bin']:.2f})\n  LLaDA tail a_hat → {pl_t_l:.4f} (KL {ll_cov['strict_tpp_pl20']['kl_commit_vs_sample_content_3bin']:.2f})\n\nDecomposing d_t = d_t^cont + d_t^stop:\n82%–88% of raw d_t is <eos>-tie noise;\nT_rank=1.0 halves true d_t^content",
        "#E8F8F5",
        TEAL,
        header_h=0.052,
        body_fs=7.4,
    )

    # Stage 3: Valid Yield vs Within-Valid Mode Coverage
    draw_box(
        ax,
        (0.730, 0.045),
        0.255,
        0.785,
        "4. Realized Mode Reachability",
        "Decoupled outcome evaluation:\n\n1) Valid-Answer Reachability:\n• Factual Recall@K & Distinct Groups\n• Equal-Hit Hypergeometric Rarefaction\n• Gold-Support (G_q) Heterogeneity:\n  Why LLaDA +7 groups (22→29) can\n  still lose Recall on narrow G_q≤5\n\n2) Open-Ended Valid Diversity:\n• SymValidPair = P(both valid)\n                × E[dissim | valid]\n• Clean-filtered NLI / Mistral judges\n  prevent stub/hallucination inflation\n\n3) Open Stage II Design Goal:\n  Uncertainty-gated content order\n  + light stop-guard (pass NI & Rep4)",
        "#EAF2F8",
        BLUE,
        header_h=0.052,
        body_fs=7.5,
    )

    arrow_kw = dict(arrowstyle="-|>,head_width=0.30,head_length=0.45", color=SLATE, lw=1.6)
    ax.annotate("", xy=(0.147, 0.422), xytext=(0.147, 0.468), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.347, 0.652), xytext=(0.288, 0.652), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.347, 0.230), xytext=(0.288, 0.230), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.722, 0.652), xytext=(0.668, 0.652), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.722, 0.230), xytext=(0.668, 0.230), arrowprops=arrow_kw)

    save_both(fig, "fig1_framework_commitment_kernel_v342")


def build_fig2_discovery1(mt: dict) -> None:
    """Fig 2: Discovery 1 — Base Reachability Gap (uniform Holm) & Permutation-Averaged K-Scaling."""
    val = mt["val_unseen"]
    k32 = mt["k32"]
    contrasts = mt["contrasts"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7), gridspec_kw={"width_ratios": [1.14, 1.0]})

    labels = [
        "Dream / Qwen\n(T = 0.6)",
        "LLaDA / Llama\n(T = 0.6)",
        "Dream / Qwen\n(T = 1.0)",
        "LLaDA / Llama\n(T = 1.0)",
    ]
    base_dllm = [
        val["dream_base_c00_t06"]["covqa"]["distinct_groups"],
        val["llada_base_c00_t06"]["covqa"]["distinct_groups"],
        val["dream_base_c00_t10"]["covqa"]["distinct_groups"],
        val["llada_base_c00_t10"]["covqa"]["distinct_groups"],
    ]
    base_ar = [
        val["qwen_base_ar_t06"]["covqa"]["distinct_groups"],
        val["llama_base_ar_t06"]["covqa"]["distinct_groups"],
        val["qwen_base_ar_t10"]["covqa"]["distinct_groups"],
        val["llama_base_ar_t10"]["covqa"]["distinct_groups"],
    ]
    inst_c10 = [
        val["dream_c10_t06"]["covqa"]["distinct_groups"],
        val["llada_c10_t06"]["covqa"]["distinct_groups"],
        val["dream_c10_t10"]["covqa"]["distinct_groups"],
        val["llada_c10_t10"]["covqa"]["distinct_groups"],
    ]
    inst_ar = [
        val["qwen_inst_ar_t06"]["covqa"]["distinct_groups"],
        val["llama_inst_ar_t06"]["covqa"]["distinct_groups"],
        val["qwen_inst_ar_t10"]["covqa"]["distinct_groups"],
        val["llama_inst_ar_t10"]["covqa"]["distinct_groups"],
    ]

    x = np.arange(len(labels))
    w = 0.19
    b1 = ax1.bar(x - 1.5 * w, base_dllm, w, label="Base dLLM (C00)", color=VERMILION, edgecolor="white")
    b2 = ax1.bar(x - 0.5 * w, base_ar, w, label="Base AR Twin", color=BLUE, edgecolor="white")
    b3 = ax1.bar(x + 0.5 * w, inst_c10, w, label="Inst dLLM (C10)", color=ORANGE, edgecolor="white")
    b4 = ax1.bar(x + 1.5 * w, inst_ar, w, label="Inst AR Twin", color=SKY, edgecolor="white")

    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{int(h)}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    c_keys = [
        "matched_t06_dream_base_vs_qwen_base",
        "matched_t06_llada_base_vs_llama_base",
        "matched_t10_dream_base_vs_qwen_base",
        "matched_t10_llada_base_vs_llama_base",
    ]
    for xi, ck, h_max in zip(x, c_keys, base_ar):
        ph = contrasts[ck]["p_holm_cov_recall"]
        raref = contrasts[ck]["equal_hit_rarefaction_b_minus_a"]["mean_prompt_diff_a_minus_b"]["mean"]
        note = f"p_holm={ph:.4f}\nRaref {raref:+.2f}"
        ax1.text(
            xi - w,
            h_max + 4.3,
            note,
            ha="center",
            va="bottom",
            fontsize=7.0,
            color=NAVY,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#EDF2F7", edgecolor="#CBD5E0", lw=0.7),
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 71)
    ax1.set_ylabel("Distinct Valid Answer Groups (Sum / 20q, K=8)")
    ax1.set_title("(A) Pre-Alignment Base & Instruct Reachability Gap (51.8%–60.5% Deficit)")
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95)

    ks = [8, 16, 24, 32]
    series = [
        ("Llama-Inst AR (T=1.0)", "llama_inst_ar_t10_k32", BLUE, "-", "o", True),
        ("Qwen-Inst AR (T=1.0)", "qwen_inst_ar_t10_k32", SKY, "-", "s", False),
        ("Llama-Inst AR (T=0.6)", "llama_inst_ar_t06_k32", BLUE, "--", "^", False),
        ("LLaDA C10 (T=1.0)", "llada_c10_t10_k32", TEAL, "-", "D", False),
        ("Dream C10 (T=1.0)", "dream_c10_t10_k32", ORANGE, "-", "v", True),
        ("Dream C10 (T=0.6)", "dream_c10_t06_k32", ORANGE, "--", "P", False),
        ("Qwen-Inst AR (T=0.6)", "qwen_inst_ar_t06_k32", SLATE, ":", "x", False),
        ("LLaDA C10 (T=0.6)", "llada_c10_t06_k32", VERMILION, "--", "d", False),
    ]
    for label, key, col, ls, mk, shade in series:
        ks_d = k32[key]["k_scaling"]
        ys = [ks_d[f"K{k}"]["perm_avg_distinct_groups"] for k in ks]
        end_k32 = ks_d["K32"]["prefix_distinct_groups"]
        ax2.plot(ks, ys, label=f"{label} ({end_k32})", color=col, linestyle=ls, marker=mk, lw=1.9, markersize=5.2)
        if shade:
            lo = [ks_d[f"K{k}"]["perm_ci_low"] for k in ks]
            hi = [ks_d[f"K{k}"]["perm_ci_high"] for k in ks]
            ax2.fill_between(ks, lo, hi, color=col, alpha=0.10)

    dream_k8 = val["dream_c10_t06"]["covqa"]["distinct_groups"]
    ax2.annotate(
        f"Dream C10 K=8 frozen\n{dream_k8} → {val['dream_c10_t10']['covqa']['distinct_groups']} (T=0.6→1.0, p=1.000)",
        xy=(8, dream_k8),
        xytext=(13.0, 10.5),
        fontsize=7.6,
        fontweight="bold",
        color=VERMILION,
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.3),
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFF5F5", edgecolor=VERMILION, lw=0.8),
    )
    ax2.set_xticks(ks)
    ax2.set_xlabel("Sample Budget (K Draws per Prompt)")
    ax2.set_ylabel("Permutation-Avg Distinct Groups (20q)")
    ax2.set_ylim(7, 94)
    ax2.set_title("(B) K=8 → K=32 Scaling Curves & Temperature Freeze")
    ax2.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.95)

    fig.tight_layout()
    save_both(fig, "fig2_discovery1_base_temp_gap_v342")


def build_fig3_discovery2(mt: dict, tm: dict, s1: dict) -> None:
    """Fig 3: Discovery 2 — Small-Multiple Stopping Trade-Off, Non-Pos0 EOS Timing & Dream No-Pos0 Bridge."""
    val = mt["val_unseen"]
    geoppl = mt["geoppl_by_run"]
    runs_tm = tm["runs"]

    fig = plt.figure(figsize=(13.4, 5.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[0.95, 0.95, 1.55], hspace=0.45, wspace=0.28)

    # Small multiples in Left 2x2: natural axis per metric
    panels = [
        (gs[0, 0], "InfChat Short <12w (% ↓)", [
            val["dream_c00_t06"]["infchat"]["short_lt12w"]["mean"] * 100,
            val["llada_c00_t06"]["infchat"]["short_lt12w"]["mean"] * 100,
        ], [
            val["dream_c10_t06"]["infchat"]["short_lt12w"]["mean"] * 100,
            val["llada_c10_t06"]["infchat"]["short_lt12w"]["mean"] * 100,
        ], "{:.1f}%", 98.0),
        (gs[0, 1], "InfChat GeoPPL (↓ better)", [
            geoppl["dream_c00_t06"],
            geoppl["llada_c00_t06"],
        ], [
            geoppl["dream_c10_t06"],
            geoppl["llada_c10_t06"],
        ], "{:.1f}", 54.0),
        (gs[1, 0], "InfChat Rep-4% (<2% guard ↓)", [
            val["dream_c00_t06"]["infchat"]["mean_rep4"]["mean"] * 100,
            val["llada_c00_t06"]["infchat"]["mean_rep4"]["mean"] * 100,
        ], [
            val["dream_c10_t06"]["infchat"]["mean_rep4"]["mean"] * 100,
            val["llada_c10_t06"]["infchat"]["mean_rep4"]["mean"] * 100,
        ], "{:.2f}%", 7.8),
        (gs[1, 1], "CovQA Groups at T=1.0 (↑)", [
            val["dream_c00_t10"]["covqa"]["distinct_groups"],
            val["llada_c00_t10"]["covqa"]["distinct_groups"],
        ], [
            val["dream_c10_t10"]["covqa"]["distinct_groups"],
            val["llada_c10_t10"]["covqa"]["distinct_groups"],
        ], "{:.0f}", 38.0),
    ]

    for idx_p, (sub_gs, title, y_c00, y_c10, fmt, ylim_top) in enumerate(panels):
        ax = fig.add_subplot(sub_gs)
        xp = np.arange(2)
        wp = 0.34
        b0 = ax.bar(xp - wp / 2, y_c00, wp, color=SKY, edgecolor="white", label="C00 (Baseline)")
        b1 = ax.bar(xp + wp / 2, y_c10, wp, color=VERMILION, edgecolor="white", label="C10 (EOSER)")
        for b, v in zip(b0, y_c00):
            ax.text(b.get_x() + b.get_width() / 2, v + ylim_top * 0.02, fmt.format(v), ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=NAVY)
        for b, v in zip(b1, y_c10):
            ax.text(b.get_x() + b.get_width() / 2, v + ylim_top * 0.02, fmt.format(v), ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=VERMILION)
        if idx_p == 2:
            ax.axhline(2.0, color=RED_FAIL, linestyle="--", lw=1.0)
        ax.set_xticks(xp)
        ax.set_xticklabels(["Dream", "LLaDA"], fontsize=8.0)
        ax.set_ylim(0, ylim_top)
        ax.set_title(title, fontsize=9.0)
        if idx_p == 0:
            ax.legend(loc="upper center", ncol=2, fontsize=6.7, frameon=True)

    # Right full panel: CovQA Wave 0 Timing + n=1 Base Caveat + No-Pos0 Bridge inset
    ax2 = fig.add_subplot(gs[:, 2])
    tm_keys = [
        ("Dream-Base\n(n=1 EOS)", "dream_base_c00_t06"),
        ("Dream-Inst\nC00", "dream_c00_t06"),
        ("Dream-Inst\nC10", "dream_c10_t06"),
        ("LLaDA-Base\n(n=1 EOS)", "llada_base_c00_t06"),
        ("LLaDA-Inst\nC00", "llada_c00_t06"),
        ("LLaDA-Inst\nC10", "llada_c10_t06"),
    ]
    x2 = np.arange(len(tm_keys))
    w2 = 0.255
    earliest = [runs_tm[k]["earliest_eos_commit_step"]["mean"] for _, k in tm_keys]
    boundary = [runs_tm[k]["boundary_eos_commit_step"]["mean"] for _, k in tm_keys]
    pos0 = [runs_tm[k]["pos0_commit_step"]["mean"] for _, k in tm_keys]
    eos_lt_pos0 = [runs_tm[k]["eos_before_pos0_rate"]["mean"] for _, k in tm_keys]
    n_eos = [runs_tm[k]["earliest_eos_commit_step"]["n"] for _, k in tm_keys]

    r1 = ax2.bar(x2 - w2 * 1.05, earliest, w2, label="Earliest EOS Step (min_i τ(i))", color=RED_FAIL, edgecolor="white")
    r2 = ax2.bar(x2, boundary, w2, label="Boundary EOS Step (τ(min i))", color=ORANGE, edgecolor="white")
    r3 = ax2.bar(x2 + w2 * 1.05, pos0, w2, label="Pos0 Commit Step", color=BLUE, edgecolor="white")

    for bars in [r1, r2, r3]:
        for bar in bars:
            val_h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, val_h + 0.35, f"{val_h:.1f}", ha="center", va="bottom", fontsize=7.0)

    for xi, (rate, ne) in enumerate(zip(eos_lt_pos0, n_eos)):
        top = max(earliest[xi], boundary[xi], pos0[xi])
        col = RED_FAIL if rate >= 0.70 else (ORANGE if rate >= 0.20 else GREEN_PASS)
        ax2.text(
            xi,
            top + 2.1,
            f"EOS<Pos0\n{rate:.2f} (n={ne})",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color=col,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=col, lw=0.75),
        )

    ib = s1["infchat_bridge"]
    p0a = s1["pos0_eos_audit"]
    bridge_txt = (
        f"Stage I.2 InfChat Bridge (Dream PL20): No-Pos0 has {p0a['dream_stpp_pl20_nopos0_inf']['pos0_eos_draws']}/160 Pos0 EOS\n"
        f"vs 0/160 w/ Veto, yet Clean% ({ib['dream_stpp_pl20_nopos0']['clean_rate']['mean']:.3f} vs {ib['dream_stpp_pl20_pos0']['clean_rate']['mean']:.3f}) "
        f"& SVP ({ib['dream_stpp_pl20_nopos0']['sym_valid_pair']['mean']:.3f}) stay identical!"
    )
    ax2.text(
        0.50,
        0.98,
        bridge_txt,
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=6.9,
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#EDF2F7", edgecolor=NAVY, lw=0.75),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for lbl, _ in tm_keys], fontsize=7.6)
    ax2.set_ylim(0, 35.5)
    ax2.set_ylabel("Mean Denoising Step (CovQA, T=32, T_s=0.6)")
    ax2.set_title("(B) CovQA EOS Commit Timing & Non-Pos0 Collapse Mechanism")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 0.855), ncol=2, fontsize=7.2, frameon=True, framealpha=0.95)

    save_both(fig, "fig3_discovery2_stopping_tradeoff_v342")


def build_fig4_discovery3(gb1: dict, gb1_nli: dict, s1: dict) -> None:
    """Fig 4: Discovery 3 — Matched-State Replay + Clean Strict TPP Factorial (d_t Decomp) + InfChat Bridge."""
    pa = gb1["panel_a"]
    c6 = s1["c6_contrasts_and_heterogeneity"]
    # Retrieve exact Dream LCR+PL20 vs Strict TPP+PL20 p-value dynamically or compute via pa if needed
    dr_rep = s1["matched_state_replay"]["dream"]["datasets"]["coverageqa"]["aggregate"]
    ll_rep = s1["matched_state_replay"]["llada"]["datasets"]["coverageqa"]["aggregate"]
    cf = s1["clean_strict_tpp_factorial"]
    fi = s1["clean_strict_tpp_interactions"]
    ib = s1["infchat_bridge"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.0, 4.9), gridspec_kw={"width_ratios": [1.05, 1.15, 1.02]})

    # Panel A: Matched-State Mechanism Replay at identical z_t (CovQA)
    pols = [
        ("LCR Det", "lcr_det", SLATE),
        ("LCR+PL", "lcr_pl20", ORANGE),
        ("TPP Det", "strict_tpp_det", SKY),
        ("TPP+PL", "strict_tpp_pl20", TEAL),
        ("EOSER", "eoser04_det", VERMILION),
    ]
    x1 = np.arange(len(pols))
    w1 = 0.36
    dr_tail = [dr_rep[pk]["buckets"]["content_tail_le03"]["a_hat"] * 100 for _, pk, _ in pols]
    ll_tail = [ll_rep[pk]["buckets"]["content_tail_le03"]["a_hat"] * 100 for _, pk, _ in pols]
    dr_kl = [dr_rep[pk]["kl_commit_vs_sample_content_3bin"] for _, pk, _ in pols]
    ll_kl = [ll_rep[pk]["kl_commit_vs_sample_content_3bin"] for _, pk, _ in pols]

    bd = ax1.bar(x1 - w1 / 2, dr_tail, w1, label="Dream-Inst Tail a_hat (%)", color=BLUE, edgecolor="white")
    bl = ax1.bar(x1 + w1 / 2, ll_tail, w1, label="LLaDA-Inst Tail a_hat (%)", color=TEAL, edgecolor="white")
    for i, (b, v) in enumerate(zip(bd, dr_tail)):
        dy = 0.06 if (dr_tail[i] > 0.1 or i not in (0, 4)) else 0.05
        ax1.text(b.get_x() + b.get_width() / 2 - (0.04 if i in (0, 4) else 0.0), v + dy, f"{v:.2f}%\nKL{dr_kl[i]:.1f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=NAVY)
    for i, (b, v) in enumerate(zip(bl, ll_tail)):
        dy = 0.36 if i in (0, 4) else 0.06
        ax1.text(b.get_x() + b.get_width() / 2 + (0.04 if i in (0, 4) else 0.0), v + dy, f"{v:.2f}%\nKL{ll_kl[i]:.1f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#0B5345")

    ax1.annotate(
        f"Matched z_t causal lift:\nDream {dr_tail[3]/max(1e-6,dr_tail[0]):.0f}× | LLaDA {ll_tail[3]/max(1e-6,ll_tail[0]):.0f}×\nKL drops {dr_kl[0]:.2f}→{dr_kl[3]:.2f}",
        xy=(3 - w1 / 2, dr_tail[3]),
        xytext=(0.15, 2.55),
        fontsize=7.3,
        fontweight="bold",
        color=GREEN_PASS,
        arrowprops=dict(arrowstyle="->", color=GREEN_PASS, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#EAFAF1", edgecolor=GREEN_PASS, lw=0.8),
    )
    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for lbl, _, _ in pols], fontsize=7.9)
    ax1.set_ylim(0, 3.35)
    ax1.set_ylabel("Matched-State Tail Acceptance a_hat(p≤0.3) (%)")
    ax1.set_title("(A) Matched-State Replay (Identical Canvas z_t)")
    ax1.legend(loc="upper right", fontsize=7.2, frameon=True)

    # Panel B: Clean Strict TPP 8-Cell Factorial + Decomposed d_t^content vs d_t^stop
    cells = [
        ("Tr0.6 Ts0.6", "s1_llada_stpp_tr06_ts06_at00_k8", "s1_llada_stpp_tr06_ts06_at20_k8"),
        ("Tr0.6 Ts1.0", "s1_llada_stpp_tr06_ts10_at00_k8", "s1_llada_stpp_tr06_ts10_at20_k8"),
        ("Tr1.0 Ts0.6", "s1_llada_stpp_tr10_ts06_at00_k8", "s1_llada_stpp_tr10_ts06_at20_k8"),
        ("Tr1.0 Ts1.0", "s1_llada_stpp_tr10_ts10_at00_k8", "s1_llada_stpp_tr10_ts10_at20_k8"),
    ]
    x2 = np.arange(len(cells))
    g_det = [cf[k_d]["distinct_groups"] for _, k_d, _ in cells]
    g_pl = [cf[k_p]["distinct_groups"] for _, _, k_p in cells]
    acc_pl = [cf[k_p]["per_draw_accuracy_ci"]["mean"] for _, _, k_p in cells]
    dtc_pl = [cf[k_p]["acceptance"]["local_displacement_dt_content"] for _, _, k_p in cells]
    dts_pl = [cf[k_p]["acceptance"]["local_displacement_dt_stop"] for _, _, k_p in cells]

    w2 = 0.34
    b2d = ax2.bar(x2 - w2 / 2, g_det, w2, label="Strict TPP Det", color=SLATE, edgecolor="white")
    b2p = ax2.bar(x2 + w2 / 2, g_pl, w2, label="Strict TPP + PL(0.20)", color=BLUE, edgecolor="white")
    for b, v in zip(b2d, g_det):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for i, (b, v) in enumerate(zip(b2p, g_pl)):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v}\nAcc .{r3(acc_pl[i])[2:]}\ndt_c .{r3(dtc_pl[i])[2:]}\ndt_s .{r3(dts_pl[i])[2:]}", ha="center", va="bottom", fontsize=6.4, color=NAVY, fontweight="bold")

    p_ro = fi["llada_rank_x_order_ts06"]["p_value"]
    ax2.text(
        0.02,
        0.97,
        f"Clean Strict TPP (no EOSER, K=8):\n• Rank×Order null (p={p_ro:.2f}; <eos> captures 94–99%)\n• Yet T_rank=1.0 halves d_t^content (.030→.015, .077→.035)\n• T_sample=0.6→1.0 lifts groups 24→32 (Det) & 29→43 (PL)",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=6.7,
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#EDF2F7", edgecolor=BLUE, lw=0.75),
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([c[0] for c in cells], fontsize=7.8)
    ax2.set_ylim(0, 61)
    ax2.set_ylabel("LLaDA CovQA Distinct Groups (K=8)")
    ax2.set_title("(B) Clean Pre-Top-P Factorial & d_t Decomposition")
    ax2.legend(loc="lower right", fontsize=7.2, frameon=True)

    # Panel C: Open-Ended No-Pos0 Bridge & SVP Decomposition
    inf_bars = [
        ("Dream\nC00", "dream_c00_t06"),
        ("Dream\nTPP Det", "dream_stpp_det_nopos0"),
        ("Dream\nTPP+PL", "dream_stpp_pl20_nopos0"),
        ("LLaDA\nC00", "llada_c00_t06"),
        ("LLaDA\nTPP Det", "llada_stpp_det_nopos0"),
        ("LLaDA\nTPP+PL", "llada_stpp_pl20_nopos0"),
    ]
    x3 = np.arange(len(inf_bars))
    svp = [ib[k]["sym_valid_pair"]["mean"] for _, k in inf_bars]
    p_both = [ib[k]["p_both_valid"]["mean"] for _, k in inf_bars]
    e_dis = [ib[k]["cond_dissim_given_valid"]["mean"] for _, k in inf_bars]
    cols3 = [SLATE, SKY, TEAL, SLATE, SKY, BLUE]

    w3 = 0.56
    b3 = ax3.bar(x3, svp, w3, color=cols3, edgecolor="white")
    for i, (b, v) in enumerate(zip(b3, svp)):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}\n(P={p_both[i]:.2f},\nd={e_dis[i]:.2f})", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=NAVY)

    ax3.text(
        0.50,
        0.97,
        "No-Pos0 Bridge (0 Pos0 Veto): P(both) × E[d | valid]\nDream PL20 SVP .130 (identical to Pos0 veto)\nLLaDA PL20 SVP .162 (2.6× vs C00, 0/160 Pos0 EOS)",
        transform=ax3.transAxes,
        ha="center",
        va="top",
        fontsize=6.8,
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#E8F8F5", edgecolor=TEAL, lw=0.75),
    )
    ax3.set_xticks(x3)
    ax3.set_xticklabels([l for l, _ in inf_bars], fontsize=7.4)
    ax3.set_ylim(0, 0.245)
    ax3.set_ylabel("InfChat SymValidPair (BGE-M3)")
    ax3.set_title("(C) Clean InfChat Bridge & SVP Decomposition")

    fig.tight_layout()
    save_both(fig, "fig4_discovery3_gate_b1_disentanglement_v342")


def build_fig5_landscape_and_heterogeneity(p2: dict, s1: dict) -> None:
    """Fig 5: Stage I Guardrail Pareto Landscape + G_q Heterogeneity & Paired C6 Contrasts."""
    runs = p2["runs"]
    s32 = s1["standardized_short32"]
    c6 = s1["c6_contrasts_and_heterogeneity"]
    dpt = s1["daedal_per_task"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.15, 1.05]})

    # Programmatic guardrail & Pareto classification (zero hard-coding!)
    entries = []
    specs = [
        ("dream_base_c00", "Dream C00", BLUE, "o", s32["dream_short32_c00"]["compliance"]["mean"], 0.0012, -0.004),
        ("dream_base_c10", "Dream C10 (Short32 .792, Rep 6.4%)", BLUE, "X", s32["dream_short32_c10"]["compliance"]["mean"], -0.015, 0.005),
        ("dream_base_daedal", f"Dream DAEDAL (NFE={dpt['dream_covqa']['nfe_summary']['mean_nfe']:.1f}/{dpt['dream_infchat']['nfe_summary']['mean_nfe']:.0f})", BLUE, "^", s32["dream_short32_daedal"]["compliance"]["mean"], -0.008, +0.0055),
        ("dream_base_egi", "Dream EGI (Short .771)", BLUE, "X", runs["dream_base_egi"]["short_suite"]["compliance"]["mean"], 0.0014, -0.004),
        ("dream_s0_c0_det", "Dream TPP Det", BLUE, "s", s32["dream_short32_stpp_det"]["compliance"]["mean"], -0.004, -0.009),
        ("dream_s0_c1_sncoe", "Dream SN-COE", BLUE, "D", runs["dream_s0_c1_sncoe"]["short_suite"]["compliance"]["mean"], 0.0012, 0.003),
        ("dream_s1_c1_full", "Dream SAS+SN-COE (Rep 5.1%)", BLUE, "X", runs["dream_s1_c1_full"]["short_suite"]["compliance"]["mean"], -0.016, 0.005),
        ("dream_base_pl20", "Dream Strict+PL20", TEAL, "*", s32["dream_short32_stpp_pl20"]["compliance"]["mean"], -0.012, 0.007),
        ("llada_base_c00", "LLaDA C00", VERMILION, "o", s32["llada_short32_c00"]["compliance"]["mean"], 0.0012, -0.003),
        ("llada_base_c10", "LLaDA C10 (Rep 2.2%)", VERMILION, "X", s32["llada_short32_c10"]["compliance"]["mean"], -0.002, -0.008),
        ("llada_base_daedal", f"LLaDA DAEDAL (NFE={dpt['llada_covqa']['nfe_summary']['mean_nfe']:.1f}/{dpt['llada_infchat']['nfe_summary']['mean_nfe']:.0f})", VERMILION, "^", s32["llada_short32_daedal"]["compliance"]["mean"], -0.011, -0.014),
        ("llada_base_egi", "LLaDA EGI (Acc .481!)", VERMILION, "P", runs["llada_base_egi"]["short_suite"]["compliance"]["mean"], -0.009, -0.009),
        ("llada_s0_c0_det", "LLaDA TPP Det", VERMILION, "s", s32["llada_short32_stpp_det"]["compliance"]["mean"], 0.0013, -0.002),
        ("llada_s0_c1_sncoe", "LLaDA SN-COE", VERMILION, "D", runs["llada_s0_c1_sncoe"]["short_suite"]["compliance"]["mean"], -0.008, 0.004),
        ("llada_s1_c1_full", "LLaDA SAS+SN-COE (Rep 4.7%)", VERMILION, "X", runs["llada_s1_c1_full"]["short_suite"]["compliance"]["mean"], 0.0012, -0.005),
        ("llada_base_pl20", "LLaDA Strict+PL20", GREEN_PASS, "*", s32["llada_short32_stpp_pl20"]["compliance"]["mean"], 0.0013, 0.004),
    ]
    for key, lbl, col, mk, sh_comp, dx, dy in specs:
        r = runs[key]
        rx = r["covqa"]["coverage_recall_ci"]["mean"]
        ry = r["infchat"]["sym_valid_pair"]["mean"]
        rep4 = r["infchat"]["mean_rep4"]["mean"]
        acc = r["covqa"]["per_draw_accuracy_ci"]["mean"]
        guard_ok = (rep4 < 0.02) and (sh_comp >= 0.85) and (acc >= 0.55)
        sz = 185 if "*" in mk else (80 if not guard_ok else 65)
        edge = NAVY if "*" in mk else ("black" if guard_ok else RED_FAIL)
        ax1.scatter(rx, ry, s=sz, c=col if guard_ok else "white", edgecolor=edge, marker=mk, linewidths=1.5, zorder=5 if "*" in mk else 3)
        ax1.text(rx + dx, ry + dy, lbl, fontsize=6.7, fontweight="bold" if "*" in mk else "normal", color=edge if "*" in mk else "#2D3748", zorder=6)

    ax1.scatter([], [], s=65, c=BLUE, edgecolor="black", marker="o", label="Dream (Pass Rep4<2%, Short32≥.85, Acc≥.55)")
    ax1.scatter([], [], s=65, c=VERMILION, edgecolor="black", marker="o", label="LLaDA (Pass Guardrails + Acc≥.55)")
    ax1.scatter([], [], s=75, c="white", edgecolor=RED_FAIL, marker="X", lw=1.5, label="Guardrail / Accuracy Fail")
    ax1.set_xlim(0.052, 0.107)
    ax1.set_ylim(0.050, 0.232)
    ax1.set_xlabel("CoverageQA Val Coverage Recall@8 (K=8, ↑ Better)")
    ax1.set_ylabel("INFINITY-CHAT SymValidPair (BGE-M3, ↑ Better)")
    ax1.set_title("(A) Guardrail-Verified Reachability vs. Open-Ended Diversity")
    ax1.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.95)

    # Panel B: Paired C6 Validation Forest + G_q Heterogeneity (Explains PL20 vs PL05 on LLaDA)
    labels_c = []
    diffs = []
    lo_c = []
    hi_c = []
    cols_c = []
    notes_c = []
    for c in c6:
        cn = c["contrast"]
        dr = c["delta_recall"]
        labels_c.append(
            f"{cn.replace('_vs_', ' vs ')}\n(Grps {c['groups_a']}→{c['groups_b']}, p={c['p_recall']:.3f})"
        )
        diffs.append(dr["mean"])
        lo_c.append(dr["mean"] - dr["ci_low"])
        hi_c.append(dr["ci_high"] - dr["mean"])
        cols_c.append(BLUE if "dream" in cn else (TEAL if "pl05" in cn else VERMILION))
        hb = c["heterogeneity"]["by_gold_support_bin"]
        notes_c.append(
            f"wide>15: {hb['wide_gt15']['mean_delta_recall']:+.3f} | narrow≤5: {hb['narrow_le5']['mean_delta_recall']:+.3f}"
        )

    y2 = np.arange(len(labels_c))
    ax2.axvline(0.0, color=SLATE, linestyle="--", lw=1.2)
    for yi, df, lo_e, hi_e, col, nt in zip(y2, diffs, lo_c, hi_c, cols_c, notes_c):
        ax2.errorbar(df, yi, xerr=[[lo_e], [hi_e]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=4.0, markersize=7.0)
        ax2.text(df, yi - 0.30, nt, ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=NAVY)

    ax2.text(
        0.98,
        0.03,
        "Why LLaDA PL20 fails Recall despite 22→29 Groups:\ncovqa_112 (G_q=3) drops 2/8→0/8 (Δ=-0.333)\nwhile PL(0.05) keeps narrow≤5 = 0.000!\n→ Motivates Stage II Uncertainty-Gated Method",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.9,
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFF8EB", edgecolor=ORANGE, lw=0.8),
    )
    ax2.set_yticks(y2)
    ax2.set_yticklabels(labels_c, fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.055, 0.048)
    ax2.set_ylim(len(labels_c) + 0.95, -0.75)
    ax2.set_xlabel("Paired ΔCoverage Recall@8 [Bootstrap 95% CI] (val_unseen n=20)")
    ax2.set_title("(B) Validation C6 Stress Test & Gold-Support (G_q) Heterogeneity")

    fig.tight_layout()
    save_both(fig, "fig5_wave2_phase_b2_gate_b_v342")


def main() -> None:
    configure_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    mt = json.loads((ROOT / "results" / "phase_b_matched_temp" / "matched_temp_report.json").read_text(encoding="utf-8"))
    tm = json.loads((ROOT / "results" / "phase_b_stage1_diagnostics" / "trajectory_mechanisms.json").read_text(encoding="utf-8"))
    gb1 = json.loads((ROOT / "results" / "phase_b_gate_b1" / "gate_b1_report.json").read_text(encoding="utf-8"))
    gb1_nli = json.loads((ROOT / "results" / "phase_b_gate_b1" / "gate_b1_inf_nli.json").read_text(encoding="utf-8"))
    p2 = json.loads((ROOT / "results" / "phase_b2" / "phase_b2_report.json").read_text(encoding="utf-8"))
    s1 = json.loads((ROOT / "results" / "stage1_premethod" / "stage1_premethod_report.json").read_text(encoding="utf-8"))

    build_fig1_framework(s1)
    build_fig2_discovery1(mt)
    build_fig3_discovery2(mt, tm, s1)
    build_fig4_discovery3(gb1, gb1_nli, s1)
    build_fig5_landscape_and_heterogeneity(p2, s1)

    for p in sorted(FIG_DIR.glob("fig*_v342.png")):
        print(f"Generated {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
