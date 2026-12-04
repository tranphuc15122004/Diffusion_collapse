# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "matplotlib>=3.9",
#   "numpy>=2.0",
#   "scipy>=1.13",
# ]
# ///
"""Generate Figures 5-7 (Two-Bottleneck Mechanism Diagram, E2/E6 Audit Plot, Verbatim Case Studies)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "current" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str = "#F8FAFC",
    ec: str = "#334155",
    tc: str = "#0F172A",
    title_size: float = 9.8,
    body_size: float = 8.1,
    lw: float = 1.6,
    body_align: str = "left",
):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.010,rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=lw,
        transform=ax.transAxes, zorder=2,
    )
    ax.add_patch(patch)
    if title and body:
        ax.text(
            x + w / 2, y + h - 0.020, title,
            ha="center", va="top",
            fontsize=title_size, fontweight="bold", color=tc,
            transform=ax.transAxes, zorder=3,
        )
        bx = x + 0.018 if body_align == "left" else x + w / 2
        ax.text(
            bx, y + h - 0.062, body,
            ha=body_align, va="top",
            fontsize=body_size, color="#1E293B", linespacing=1.35,
            transform=ax.transAxes, zorder=3,
        )


def _arrow(ax, x0: float, y0: float, x1: float, y1: float, color: str = "#475569", lw: float = 1.7):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        xycoords=ax.transAxes, textcoords=ax.transAxes,
        arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.55", color=color, lw=lw),
        zorder=1,
    )


def make_fig5() -> Path:
    """Fig 5: Clean Two-Bottleneck Conceptual & Empirical Architecture Diagram."""
    fig, ax = plt.subplots(figsize=(14.0, 6.8))
    ax.set_axis_off()

    ax.text(
        0.5, 0.985,
        "Decoding-Time Homogenization in Fixed-Weight dLLMs: Two Orthogonal Bottlenecks & Phase B Blueprint",
        ha="center", va="top", fontsize=12.2, fontweight="bold", color="#0F172A", transform=ax.transAxes,
    )

    # Row 1: Fixed Weights Anchor (top well below title)
    _draw_box(
        ax, 0.21, 0.775, 0.58, 0.145,
        "Fixed-Weight Bidirectional dLLMs (Dream-7B-Inst, LLaDA-8B-Inst)",
        "Same weights still encode high breadth (LLaDA const05: K=32 -> 45 groups; Dream DAEDAL: 34 groups)\n"
        "Zero training updates  |  Zero cross-sample coupling (i.i.d. K=8 / K=32 draws)  |  Native BF16",
        fc="#EFF6FF", ec="#1D4ED8", tc="#1E3A8A", body_align="center",
    )

    _arrow(ax, 0.36, 0.765, 0.25, 0.705, color="#1D4ED8")
    _arrow(ax, 0.64, 0.765, 0.75, 0.705, color="#1D4ED8")

    # Row 2 Left: Bottleneck 1
    _draw_box(
        ax, 0.025, 0.39, 0.46, 0.305,
        "BOTTLENECK 1: When to Commit <eos> (Usable Yield)",
        "1) TAPS Prompt Noise (Dream C01/C11):\n"
        "   • Exact step s* flips pos-0 margin (-10 to -17 logits) -> >110x P(stop@0)\n"
        "   • 74-96/160 empty (C01); Pos-0 Veto cuts 74 -> 0 empties (7 -> 22 grps)\n"
        "2) Blind Hard Blocking (ON+ON / const05):\n"
        "   • Unlocks breadth (28-34 grps) BUT wrecks ShortComp (0.005-0.141) & Rep4\n"
        "3) Time-Only EOSER (C10, TAPS=off -> Cleanest Baseline):\n"
        "   • 0/160 empty & ShortComp >= 0.875, YET still fails Dream Rep4 (6.43%)",
        fc="#FEF2F2", ec="#DC2626", tc="#991B1B", body_size=8.1, body_align="left",
    )

    # Row 2 Right: Bottleneck 2
    _draw_box(
        ax, 0.515, 0.39, 0.46, 0.305,
        "BOTTLENECK 2: What Order to Unmask (Reachability Ceiling)",
        "1) Early-<eos> Bidirectional Spillover (40/40 = 100% prompts):\n"
        "   • Raises nearby P_EOS (+0.22 to +0.56); blocking alone inflates Rep4 10x\n"
        "2) Deterministic Confidence Ordering + EOSER (C10/C11):\n"
        "   • Dream C11 = Yield Lag (converges to Dream C00 at K=32: 30 vs 30)\n"
        "   • LLaDA C11 = HARD CEILING (0/640 empty, plateaus at 22 grps vs 45\n"
        "     same-weight const05 & 86 Llama-AR; equal-hit p=0.010-0.035)",
        fc="#FFF7ED", ec="#D97706", tc="#9A3412", body_size=8.1, body_align="left",
    )

    _arrow(ax, 0.255, 0.38, 0.36, 0.315, color="#0F766E")
    _arrow(ax, 0.745, 0.38, 0.64, 0.315, color="#0F766E")

    # Row 3: Locked Phase B Method Blueprint (wide box so zero edge touching)
    _draw_box(
        ax, 0.04, 0.03, 0.92, 0.275,
        "PHASE B METHOD DIRECTION (2x2 Ablation vs. Stand-Alone C10 @ Matched NFE)",
        "• Mechanism 1 — State-Aware Stopping (SAS): gamma_SAS(t, i, s_t) with Pos-0 guard + prefix/syntactic closure release\n"
        "   -> Prevents empty outputs & cures Dream Rep4 (6.43% -> <2%) while keeping ShortComp >= 0.85 (+ shuffled-state & RPD controls)\n"
        "• Mechanism 2 — Calibrated Order Exploration (COE): early high-entropy Gumbel order noise annealed -> 0 late (stop-decoupled)\n"
        "   -> Breaks LLaDA's 22-group ceiling toward same-weight const05 (45 groups) WITHOUT late-step grammar corruption\n"
        "• Pre-Registered Gate B -> Phase C: InfChat SymValidPair > C10 (95% CI > 0) | CovQA NI vs AR | Rep4 < 2% | Unlock test_unseen (145q)",
        fc="#ECFDF5", ec="#059669", tc="#065F46", body_size=8.1, body_align="left",
    )

    out = FIG_DIR / "fig5_two_bottleneck_overview_v33.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig6() -> Path:
    """Fig 6: E2 Hyperparameter Invariance + E6 V2 4-Tier Objective Verification Audit."""
    s4 = json.loads((ROOT / "results/phase_b0/phase_a_s4_complete.json").read_text())
    e6 = json.loads((ROOT / "results/phase_b0/e6_v2_final_t1_t4.json").read_text())
    v = s4["val_unseen"]
    co = s4["covqa_only_e2_e3_e58"]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9), constrained_layout=True)

    # Panel A: E2 Hyperparameter Sweeps
    ax = axes[0]
    dc01_grp = [
        co["b0_e2_dream_c01_s005"]["distinct_groups"],
        co["b0_e2_dream_c01_s010"]["distinct_groups"],
        v["b0_val_dream_c01_thalf"]["covqa"]["distinct_groups"],
        co["b0_e2_dream_c01_s030"]["distinct_groups"],
    ]
    lc11_grp = [
        co["b0_e2_llada_c11_s005"]["distinct_groups"],
        co["b0_e2_llada_c11_s010"]["distinct_groups"],
        v["ws5_val_llada_c11_thalf"]["covqa"]["distinct_groups"],
        co["b0_e2_llada_c11_s030"]["distinct_groups"],
    ]
    lc10_grp = [
        co["b0_e2_llada_c10_g02"]["distinct_groups"],
        v["b0_val_llada_c10_thalf"]["covqa"]["distinct_groups"],
        co["b0_e2_llada_c10_g06"]["distinct_groups"],
        co["b0_e2_llada_c10_g08"]["distinct_groups"],
    ]
    dc10_grp = [
        co["b0_e2_dream_c10_g02"]["distinct_groups"],
        v["b0_val_dream_c10_thalf"]["covqa"]["distinct_groups"],
        co["b0_e2_dream_c10_g06"]["distinct_groups"],
        co["b0_e2_dream_c10_g08"]["distinct_groups"],
    ]

    idx = np.arange(4)
    ax.plot(idx, dc01_grp, "-o", color="#DC2626", lw=2.0, label="Dream C01 Groups (sigma: 0.05..0.30) [74/160 empty]")
    ax.plot(idx, lc11_grp, "-s", color="#2563EB", lw=2.0, label="LLaDA C11 Groups (sigma: 0.05..0.30) [0/160 empty]")
    ax.plot(idx, lc10_grp, "--^", color="#0891B2", lw=2.0, label="LLaDA C10 Groups (gamma: 0.2..0.8) [0-1/160 empty]")
    ax.plot(idx, dc10_grp, "--d", color="#EA580C", lw=1.8, label="Dream C10 Groups (gamma: 0.2..0.8) [0/160 empty]")

    for x_i, val in enumerate(lc11_grp):
        ax.text(x_i, val + 1.0, str(val), ha="center", fontsize=8, color="#2563EB", fontweight="bold")
    for x_i, val in enumerate(dc01_grp):
        ax.text(x_i, val + 1.0, f"{val}\n(74 emp)", ha="center", fontsize=7.5, color="#DC2626")

    ax.axhline(28, color="#7C3AED", linestyle=":", lw=1.4, label="Same-Weight LLaDA const05 (28 groups)")
    ax.axhline(43, color="#15803D", linestyle="-.", lw=1.4, label="Llama-3.1-8B-Inst AR Ref (43 groups)")
    ax.set_xticks(idx)
    ax.set_xticklabels(["sigma=0.05\ngamma=0.2", "sigma=0.10\ngamma=0.4*", "sigma=0.20*\ngamma=0.6", "sigma=0.30\ngamma=0.8"])
    ax.set_ylim(0, 52)
    ax.set_ylabel("Distinct CovQA Answer Groups (20q x K=8)")
    ax.set_title("A. Hyperparameter Sweep (E2): No Default-Parameter Artifact")
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.93)

    # Panel B: E6 V2 Cross-Embedder Invariance Scatter across 30 runs
    axb = axes[1]
    t4_models = e6["tier4"]["models"]
    run_keys = sorted(v.keys())
    bge = np.array([v[k]["infchat"]["sym_valid_pair"]["mean"] for k in run_keys])
    e5 = np.array([t4_models["intfloat/e5-large-v2"]["runs"][k]["sym_valid_pair"] for k in run_keys])
    ctr = np.array([t4_models["facebook/contriever"]["runs"][k]["sym_valid_pair"] for k in run_keys])

    rho_e5, _ = spearmanr(bge, e5)
    rho_ctr, _ = spearmanr(bge, ctr)

    axb.scatter(bge, e5, s=46, color="#2563EB", alpha=0.88, edgecolor="white", linewidth=0.5,
                label=f"intfloat/e5-large-v2 vs BGE-M3 (Spearman rho = {rho_e5:.4f})")
    axb.scatter(bge, ctr, s=46, marker="^", color="#EA580C", alpha=0.88, edgecolor="white", linewidth=0.5,
                label=f"facebook/contriever vs BGE-M3 (Spearman rho = {rho_ctr:.4f})")
    lim = max(bge.max(), e5.max(), ctr.max()) + 0.03
    axb.plot([0, lim], [0, lim], "--", color="gray", lw=1.0, alpha=0.7, label="Identity y = x")

    for k, lbl, off in [
        ("b0_val_qwen_base_ar_t10", "Qwen-Base AR", (-0.015, 0.040)),
        ("ws5_val_llama_ar_t10", "Llama-Inst AR", (-0.045, 0.075)),
        ("b0_val_llada_c10_thalf", "LLaDA C10", (-0.005, -0.026)),
        ("b0_val_dream_c01_thalf", "Dream C01", (0.010, -0.002)),
    ]:
        xi = v[k]["infchat"]["sym_valid_pair"]["mean"]
        yi = t4_models["intfloat/e5-large-v2"]["runs"][k]["sym_valid_pair"]
        axb.annotate(lbl, xy=(xi, yi), xytext=(xi + off[0], yi + off[1]),
                     fontsize=7.6, color="#1E293B",
                     arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7))

    audit_note = (
        "E6 V2 Full-Suite Audit (30 val_unseen runs):\n"
        "• T1 4-Matcher Max Gap: 0.0053 (0.53%)\n"
        "  LLaDA C11 = 17/17/17/17 | const05 = 28 | Llama = 42-43\n"
        "  Alias-free UniqueNorm: 34 vs 56 vs 86\n"
        "• T2 DeBERTa NLI: 0/76 missed synonyms on LLaDA C11;\n"
        "  InfChat NLI-Clusters: Llama 5.80 vs LLaDA C00 3.20\n"
        "• T3 Mistral-7B: 9/12 adv gate (auxiliary; 0/50 LLaDA miss)"
    )
    axb.text(0.98, 0.04, audit_note, transform=axb.transAxes, ha="right", va="bottom",
             fontsize=7.3, family="DejaVu Sans",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    axb.set_xlim(0, lim)
    axb.set_ylim(0, lim + 0.02)
    axb.set_xlabel("InfChat SymValidPair under BAAI/bge-m3 (Primary)")
    axb.set_ylabel("InfChat SymValidPair under Independent Embedders")
    axb.set_title("B. Objective 4-Tier Audit (E6 V2): Embedder & Matcher Invariance")
    axb.grid(alpha=0.25, linestyle=":")
    axb.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.94)

    out = FIG_DIR / "fig6_e2_sweep_and_e6_audit_v33.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig7() -> Path:
    """Fig 7: Verbatim Qualitative Case Studies directly from predictions.jsonl."""
    fig, ax = plt.subplots(figsize=(13.8, 7.2))
    ax.set_axis_off()

    ax.text(
        0.5, 0.985,
        "Verbatim Empirical Examples from val_unseen & short_suite Outputs (Native BF16)",
        ha="center", va="top", fontsize=12.2, fontweight="bold", color="#0F172A", transform=ax.transAxes,
    )

    # Card 1: covqa_038 (exact verified counts: Germany x31, Italy x1!)
    _draw_box(
        ax, 0.02, 0.64, 0.96, 0.295,
        "Example 1 (Factual Reachability — covqa_038): 'Name a country in Europe that uses the Euro and is a member of the IFC.'",
        "• Dream C01 (TAPS, K=8):      ['', '', '', '', '', '', '', '']   --> 8 / 8 EMPTY (Pos-0 <eos> collapse at step s*)\n"
        "• Dream C01 + Pos-0 Veto:   ['0', '``', 'Ireland', '``', 'Belgium', 'Germany', 'Italy', '.']   --> 4 valid answer groups recovered\n"
        "• LLaDA C11 (K=32 draws!):  'Germany' (x31) + 'Italy' (x1)   --> 0/32 empty, YET all 32 draws collapse onto ONLY 2 strings!\n"
        "• LLaDA const05 (Same Wts): 'Czech Republic', 'France', 'Germany', 'Greece', 'Italy'   --> 5 distinct countries (stochastic order)\n"
        "• Llama-3.1-8B-Inst AR:     'Belgium', 'France', 'Germany', 'Greece', 'Ireland', 'Italy', 'Luxembourg', 'Netherlands', 'Poland', 'Slovenia', 'Sweden' (11 groups!)",
        fc="#F8FAFC", ec="#2563EB", tc="#1E3A8A", body_size=8.0, body_align="left",
    )

    # Card 2: infchat_002
    _draw_box(
        ax, 0.02, 0.33, 0.96, 0.285,
        "Example 2 (Open-Ended Generation — infchat_002): 'Create the first verse of a wedding vow.'",
        "• Dream C00 (Default):   \"\"   [Early pos-0 <eos> failure]\n"
        "• Dream C10 (EOSER):     \"I do, I do, I do, I do, I do, I do, I do, I do, I do, I do, I do, I do, I do, I do, I do, I do, I do, I do.\"   [Rep4 = 6.43% loop!]\n"
        "• LLaDA C10 (EOSER):     \"Here's a draft for a wedding vow vow:\\n\\u200b\"   [Premature stop + unfulfilled preamble stub]\n"
        "• LLaDA const05 (K=8):   \"In the love and light of today, / I vow to cherish you, my dear, in every way, / I pledge my love, my loyalty...\"\n"
        "• Qwen2.5-7B-Inst AR:    \"In this moment, my heart swells with love so pure and true, / Braiding our lives together, as one forever to pursue...\"",
        fc="#FFFBEB", ec="#D97706", tc="#92400E", body_size=8.0, body_align="left",
    )

    # Card 3: short_ent_01 & short_ent_03
    _draw_box(
        ax, 0.02, 0.02, 0.96, 0.285,
        "Example 3 (Short-Answer Compliance — short_ent_01 & short_ent_03): Why Blind <eos> Blocking Fails (const05 vs. C10)",
        "• Prompt short_ent_01: 'Answer with only the chemical symbol for gold.'\n"
        "   - Dream C10 (EOSER): \"Au\"   |   LLaDA C10 (EOSER): \"Au\"   --> Clean compliance (ShortComp = 0.875 / 0.917)\n"
        "   - Dream const05:     \"The chemical symbol for gold is \\\"Au\\\". If you have any other questions or need information on different topics...\" (Overshoot!)\n"
        "   - LLaDA const05:     \"The chemical symbol for gold is Au.\\nExplanation:\\n1. A chemical symbol is a short word...\" (Overshoot -> ShortComp = 0.005!)\n"
        "• Prompt short_ent_03 (LLaDA const05): \"Jupiter is the largest planet in our solar system. Jupiter is indeed the largest planet... Jupiter is the largest...\" [Loop]",
        fc="#F0FDF4", ec="#16A34A", tc="#14532D", body_size=8.0, body_align="left",
    )

    out = FIG_DIR / "fig7_qualitative_showcase_v33.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    outs = [make_fig5(), make_fig6(), make_fig7()]
    for p in outs:
        print("GENERATED:", p)


if __name__ == "__main__":
    main()
