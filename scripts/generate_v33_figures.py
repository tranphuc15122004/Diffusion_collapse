# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "matplotlib>=3.9",
#   "numpy>=2.0",
# ]
# ///
"""Generate 4 publication-grade 300 DPI figures for PROBLEM_SCOPE_V3.3_FINAL & PHASE_A_FINAL_REPORT."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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


def load_inputs():
    s4 = json.loads((ROOT / "results/phase_b0/phase_a_s4_complete.json").read_text())
    b0 = json.loads((ROOT / "results/phase_b0/b0_closure_summary.json").read_text())
    e3 = json.loads((ROOT / "results/phase_b0/b0_e3_onset/e3_dream_taps_onset.json").read_text())
    ws3_d_inf = json.loads((ROOT / "results/phase_a5_ws5/ws5_ws3_bf16/ws3_dream_bf16.json").read_text())
    ws3_l_inf = json.loads((ROOT / "results/phase_a5_ws5/ws5_ws3_bf16/ws3_llada_bf16.json").read_text())
    ws3_l_cov = json.loads((ROOT / "results/phase_b0/b0_ws3_covqa/ws3_llada_bf16_coverageqa.json").read_text())
    return s4, b0, e3, ws3_d_inf, ws3_l_inf, ws3_l_cov


def make_fig1(s4: dict) -> Path:
    """Fig 1: Complete Base -> Inst(C00) -> C01 -> C10 -> C11 -> Same-Weight Ceiling -> AR (Yield vs Reachability)."""
    v = s4["val_unseen"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), constrained_layout=True)

    dream_order = [
        ("b0_val_dream_base_c00_thalf", "Dream Base\n(C00)"),
        ("ws5_val_dream_c00_thalf", "Dream Inst\nC00 (Def)"),
        ("b0_val_dream_c01_thalf", "Dream\nC01 (TAPS)"),
        ("b0_val_dream_c10_thalf", "Dream\nC10 (EOSER)"),
        ("ws5_val_dream_c11_thalf", "Dream\nC11 (E+T)"),
        ("ws5_val_dream_on_on_thalf", "Dream\nON+ON*"),
        ("ws5_val_qwen_ar_t10", "Qwen-Inst\nAR Ref"),
        ("b0_val_qwen_base_ar_t10", "Qwen-Base\nAR Ref"),
    ]
    llada_order = [
        ("b0_val_llada_base_c00_thalf", "LLaDA Base\n(C00)"),
        ("ws5_val_llada_c00_thalf", "LLaDA Inst\nC00 (Def)"),
        ("b0_val_llada_c01_thalf", "LLaDA\nC01 (TAPS)"),
        ("b0_val_llada_c10_thalf", "LLaDA\nC10 (EOSER)"),
        ("ws5_val_llada_c11_tfull", "LLaDA\nC11 (E+T)"),
        ("ws5_val_llada_const05_tfull", "LLaDA\nconst05*"),
        ("ws5_val_llama_ar_t10", "Llama-Inst\nAR Ref"),
        ("b0_val_llama_base_ar_t10", "Llama-Base\nAR Ref"),
    ]

    for ax, order, title, ceil_val in [
        (axes[0], dream_order, "A. Dream-7B / Qwen2.5-7B Family (20 Unseen CovQA x K=8)", 34),
        (axes[1], llada_order, "B. LLaDA-8B / Llama-3.1-8B Family (20 Unseen CovQA x K=8)", 28),
    ]:
        xs = np.arange(len(order))
        w = 0.27
        hits = [v[k]["covqa"]["valid_hits"] for k, _ in order]
        empt = [v[k]["covqa"]["empty_draws"] for k, _ in order]
        grps = [v[k]["covqa"]["distinct_groups"] for k, _ in order]

        b1 = ax.bar(xs - w, hits, w, color="#4C78A8", alpha=0.90, label="Valid Matched Hits (/160)")
        b2 = ax.bar(xs, empt, w, color="#E45756", alpha=0.90, label="Empty pos-0 <eos> (/160)")
        b3 = ax.bar(xs + w, grps, w, color="#54A24B", alpha=0.92, label="Distinct Answer Groups")

        ax.axhline(ceil_val, color="#7A3E9D", linestyle="--", linewidth=1.2, alpha=0.85,
                   label=f"Same-Weight Inst Ceiling ({ceil_val} groups)")

        for bars, fmt_zero in [(b1, True), (b2, False), (b3, True)]:
            for bar in bars:
                h = int(round(bar.get_height()))
                if h == 0 and not fmt_zero:
                    continue
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, str(h),
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold" if bars is b3 else "normal")

        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in order], fontsize=7.8)
        ax.set_ylim(0, 125)
        ax.set_ylabel("Count across 160 Draws (20 Questions x 8)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25, linestyle=":")
        ax.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=2)

    out = FIG_DIR / "fig1_yield_vs_reachability_v33.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig2(s4: dict, e3: dict) -> Path:
    """Fig 2: E3 TAPS-Onset Step-s* Causal Logit Flip + E2 Sensitivity & Pos-0 Veto Recovery."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)

    # Panel A: E3 Exact TAPS-Onset Logit Margin & P(stop@pos0) across sigma
    ax = axes[0]
    b32 = e3["budgets"]["T32"]["summary_by_sigma"]
    b64 = e3["budgets"]["T64"]["summary_by_sigma"]
    sig_keys = ["0.00", "0.05", "0.10", "0.20", "0.30"]
    sig_x = [float(k) for k in sig_keys]

    m32 = [b32[k]["logit_margin_pos0"]["mean"] for k in sig_keys]
    m64 = [b64[k]["logit_margin_pos0"]["mean"] for k in sig_keys]
    p32 = [b32[k]["p_stop_pos0"]["mean"] for k in sig_keys]
    p64 = [b64[k]["p_stop_pos0"]["mean"] for k in sig_keys]

    l1, = ax.plot(sig_x, m32, "-o", color="#1F77B4", linewidth=2.0, markersize=6, label="Margin (T=32, onset step 4)")
    l2, = ax.plot(sig_x, m64, "-s", color="#0B3C5D", linewidth=2.0, markersize=6, label="Margin (T=64, onset step 7)")
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
    ax.set_xlabel("TAPS Perturbation Strength (sigma)")
    ax.set_ylabel("Pos-0 Logit Margin: max(non-stop) - max(stop)", color="#1F77B4")
    ax.set_ylim(-15.5, 9.5)
    ax.set_xticks(sig_x)
    ax.grid(alpha=0.25, linestyle=":")
    ax.set_title("A. Dream Pos-0 Collapse at Exact TAPS Onset Step (E3)")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3, = ax2.plot(sig_x, p32, "--^", color="#D62728", linewidth=1.8, markersize=6, label="P(stop@pos0) (T=32)")
    l4, = ax2.plot(sig_x, p64, "--d", color="#FF7F0E", linewidth=1.8, markersize=6, label="P(stop@pos0) (T=64)")
    ax2.set_ylabel("P(stop token at pos 0)", color="#D62728")
    ax2.set_ylim(-0.08, 0.88)

    lines = [l1, l2, l3, l4]
    ax.legend(lines, [l.get_label() for l in lines], loc="lower right", frameon=True, framealpha=0.95, fontsize=7.6, ncol=2)

    # Panel B: E3 Causal Veto (--forbid-stop-at-pos0) + E2 Sigma Invariance
    axb = axes[1]
    v = s4["val_unseen"]
    co = s4["covqa_only_e2_e3_e58"]
    bars_spec = [
        ("Dream C01\nsigma=0.05", co["b0_e2_dream_c01_s005"]["empty_draws"], co["b0_e2_dream_c01_s005"]["distinct_groups"]),
        ("Dream C01\nsigma=0.20", v["b0_val_dream_c01_thalf"]["covqa"]["empty_draws"], v["b0_val_dream_c01_thalf"]["covqa"]["distinct_groups"]),
        ("Dream C01\n+Pos0 Veto", co["b0_e3_dream_c01_veto"]["empty_draws"], co["b0_e3_dream_c01_veto"]["distinct_groups"]),
        ("Dream C11\nsigma=0.05", co["b0_e2_dream_c11_s005"]["empty_draws"], co["b0_e2_dream_c11_s005"]["distinct_groups"]),
        ("Dream C11\nsigma=0.20", v["ws5_val_dream_c11_thalf"]["covqa"]["empty_draws"], v["ws5_val_dream_c11_thalf"]["covqa"]["distinct_groups"]),
        ("Dream C11\n+Pos0 Veto", co["b0_e3_dream_c11_veto"]["empty_draws"], co["b0_e3_dream_c11_veto"]["distinct_groups"]),
        ("Dream C10\n(EOSER only)", v["b0_val_dream_c10_thalf"]["covqa"]["empty_draws"], v["b0_val_dream_c10_thalf"]["covqa"]["distinct_groups"]),
    ]
    xs = np.arange(len(bars_spec))
    w = 0.36
    b_e = axb.bar(xs - w / 2, [r[1] for r in bars_spec], w, color="#E45756", alpha=0.90, label="Empty Draws (/160)")
    b_g = axb.bar(xs + w / 2, [r[2] for r in bars_spec], w, color="#54A24B", alpha=0.92, label="Distinct Answer Groups")
    for bars in (b_e, b_g):
        for bar in bars:
            h = int(round(bar.get_height()))
            axb.text(bar.get_x() + bar.get_width() / 2, h + 1.5, str(h), ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axb.set_xticks(xs)
    axb.set_xticklabels([r[0] for r in bars_spec], fontsize=7.8)
    axb.set_ylim(0, 92)
    axb.set_ylabel("Count (20 CovQA x K=8)")
    axb.set_title("B. Sigma Invariance (E2) & Pos-0 Veto Causal Recovery (E3)")
    axb.grid(axis="y", alpha=0.25, linestyle=":")
    axb.legend(loc="upper right", frameon=True, framealpha=0.92)

    out = FIG_DIR / "fig2_taps_onset_and_veto_v33.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig3(b0: dict) -> Path:
    """Fig 3: Unified E5+E8 K=8->32 Reachability Curves + Prompt-Matched Equal-Hit Rarefaction & 4-Chunk Seeds."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), constrained_layout=True)

    # Panel A: K=8 -> 16 -> 24 -> 32 Reachability Curves
    ax = axes[0]
    k_map = b0["k32_scaling_and_4chunk_stability"]
    ks = [8, 16, 24, 32]
    styles = [
        ("b0_e58_llama_ar_k32", "Llama-3.1-8B-Inst (AR)", "#2CA02C", "-o"),
        ("b0_e58_qwen_ar_k32", "Qwen2.5-7B-Inst (AR)", "#17BECF", "--^"),
        ("b0_e58_llada_const05_k32", "LLaDA const05 (same wts)", "#9467BD", "-s"),
        ("b0_e58_dream_c00_k32", "Dream C00 (Default)", "#1F77B4", "-d"),
        ("b0_e58_dream_c11_k32", "Dream C11 (EOSER+TAPS)", "#FF7F0E", "--d"),
        ("b0_e58_llada_c00_k32", "LLaDA C00 (Default)", "#8C564B", "-v"),
        ("b0_e58_llada_c11_k32", "LLaDA C11 (EOSER+TAPS)", "#D62728", "-X"),
    ]
    for key, label, col, fmt in styles:
        if key not in k_map:
            continue
        kd = k_map[key]["k_scaling"]
        ys = [kd[f"K{k}"]["perm_avg_distinct_groups"] for k in ks]
        lo = [kd[f"K{k}"]["perm_ci_low"] for k in ks]
        hi = [kd[f"K{k}"]["perm_ci_high"] for k in ks]
        ax.plot(ks, ys, fmt, color=col, linewidth=2.1, markersize=6, label=f"{label} (K32={ys[-1]:.0f})")
        ax.fill_between(ks, lo, hi, color=col, alpha=0.10)

    ax.set_xticks(ks)
    ax.set_xlabel("Independent Draws per Question (K)")
    ax.set_ylabel("Distinct Ground-Truth Answer Groups (20 CovQA)")
    ax.set_ylim(10, 95)
    ax.set_title("A. Reachability Scaling K=8 -> 32 (E5): Yield Lag vs. Hard Ceiling")
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel B: 4-Chunk Exchangeable Seed Ranges (E8) + Equal-Hit Rarefaction@65
    axb = axes[1]
    rare = b0["rarefaction_corpus"]
    order_b = [
        ("b0_e58_llama_ar_k32", "ws5_val_llama_ar_t10", "Llama-AR"),
        ("b0_e58_qwen_ar_k32", "ws5_val_qwen_ar_t10", "Qwen-AR"),
        ("b0_e58_llada_const05_k32", "ws5_val_llada_const05_tfull", "LLaDA\nconst05*"),
        ("b0_e58_dream_c00_k32", "ws5_val_dream_c00_thalf", "Dream\nC00"),
        ("b0_e58_llada_c00_k32", "ws5_val_llada_c00_thalf", "LLaDA\nC00"),
        ("b0_e58_llada_c11_k32", "ws5_val_llada_c11_thalf", "LLaDA\nC11"),
        ("b0_e58_dream_c11_k32", "ws5_val_dream_c11_thalf", "Dream\nC11"),
    ]
    ys_pos = np.arange(len(order_b))
    for i, (k32_key, k8_key, lbl) in enumerate(order_b):
        ch = [c["distinct_groups"] for c in k_map[k32_key]["chunk_blocks_k8"]]
        axb.plot([min(ch), max(ch)], [i - 0.14, i - 0.14], color="#1F77B4", linewidth=3.2, alpha=0.85,
                 label="4-Seed K=8 Min-Max Range (E8)" if i == 0 else None)
        axb.scatter(ch, [i - 0.14] * len(ch), color="#0B3C5D", s=26, zorder=4)
        r65 = rare[k8_key]["at_65_hits"]
        axb.errorbar(
            r65["mean_groups"], i + 0.16,
            xerr=[[r65["mean_groups"] - r65["ci_low"]], [r65["ci_high"] - r65["mean_groups"]]],
            fmt="D", color="#D62728", markersize=5.5, capsize=3.5, linewidth=1.6,
            label="Equal-Hit Rarefied@65 [95% CI] (E5)" if i == 0 else None,
        )
    axb.set_yticks(ys_pos)
    axb.set_yticklabels([r[2] for r in order_b], fontsize=8.3)
    axb.invert_yaxis()
    axb.set_xlabel("Distinct Answer Groups")
    axb.set_xlim(10, 56)
    axb.set_title("B. 4-Seed Stability (E8) & Equal-Hit Rarefaction (E5)")
    axb.grid(axis="x", alpha=0.25, linestyle=":")
    axb.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    out = FIG_DIR / "fig3_k_scaling_rarefaction_v33.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig4(s4: dict, ws3_d_inf: dict, ws3_l_inf: dict, ws3_l_cov: dict) -> Path:
    """Fig 4: WS-3 30-Prompt Bidirectional Spillover (E7) + Complete InfChat/Short Baseline Landscape (incl. C10)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7), constrained_layout=True)

    # Panel A: Step-1 Bidirectional EOS Spillover (InfChat Dream/LLaDA + CovQA LLaDA)
    ax = axes[0]
    bins = ["1-4", "5-16", "17-64", ">64"]
    xs = np.arange(len(bins))
    for label, src, bkey, col, fmt in [
        ("Dream InfChat Prefix (A-B)", ws3_d_inf, "prefix_bins_A_minus_B", "#1F77B4", "-o"),
        ("Dream InfChat Suffix (A-B)", ws3_d_inf, "suffix_bins_A_minus_B", "#6BAED6", "--o"),
        ("LLaDA InfChat Prefix (A-B)", ws3_l_inf, "prefix_bins_A_minus_B", "#D62728", "-s"),
        ("LLaDA CovQA Prefix (A-B)", ws3_l_cov, "prefix_bins_A_minus_B", "#FF7F0E", "-^"),
        ("LLaDA CovQA Suffix (A-B)", ws3_l_cov, "suffix_bins_A_minus_B", "#2CA02C", "--^"),
    ]:
        bd = src["prompt_level_step1"][bkey]
        ys = [bd[b]["mean"] if bd[b]["n_prompts"] > 0 else np.nan for b in bins]
        lo = [bd[b]["ci_low"] if bd[b]["n_prompts"] > 0 else np.nan for b in bins]
        hi = [bd[b]["ci_high"] if bd[b]["n_prompts"] > 0 else np.nan for b in bins]
        yerr = [np.array(ys) - np.array(lo), np.array(hi) - np.array(ys)]
        ax.errorbar(xs, ys, yerr=yerr, fmt=fmt, color=col, linewidth=1.8, markersize=5.5, capsize=3, label=label)

    ax.axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{b} tok" for b in bins])
    ax.set_xlabel("Token Distance from Intervened Position i*")
    ax.set_ylabel("Step-1 Shift in P_EOS (Commit EOS - Keep Masked)")
    ax.set_ylim(-0.05, 0.72)
    ax.set_title("A. Matched-State Bidirectional EOS Spillover (WS-3 + E7)\n[Early-EOS Incidence = 40/40 (100%) on val_unseen]")
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.5)

    # Panel B: Complete Baseline Tradeoff (SymValidPair vs Short Compliance, colored by Rep4 pass/fail)
    axb = axes[1]
    v = s4["val_unseen"]
    sh = s4["short_suite"]
    pts = [
        ("ws5_val_qwen_ar_t10", "ws5_short_qwen_ar_t10", "Qwen-AR", (8, -4), False),
        ("ws5_val_llama_ar_t10", "ws5_short_llama_ar_t10", "Llama-AR", (-44, -18), False),
        ("ws5_val_dream_c00_thalf", "ws5_short_dream_c00_thalf", "Dream C00", (-26, -30), True),
        ("b0_val_dream_c10_thalf", "b0_short_dream_c10_thalf", "Dream C10*", (28, -22), True),
        ("ws5_val_dream_c11_thalf", "ws5_short_dream_c11_thalf", "Dream C11", (8, -4), False),
        ("ws5_val_dream_daedal", "ws5_short_dream_daedal", "Dream DAEDAL", (-52, -26), True),
        ("ws5_val_dream_on_on_thalf", "ws5_short_dream_on_on_thalf", "Dream ON+ON", (8, -3), False),
        ("ws5_val_llada_c00_thalf", "ws5_short_llada_c00_thalf", "LLaDA C00", (-46, 3), False),
        ("b0_val_llada_c10_thalf", "b0_short_llada_c10_thalf", "LLaDA C10*", (26, 6), True),
        ("ws5_val_llada_c11_thalf", "ws5_short_llada_c11_thalf", "LLaDA C11", (-10, -34), True),
        ("ws5_val_llada_daedal", "ws5_short_llada_daedal", "LLaDA DAEDAL", (-48, 12), True),
        ("ws5_val_llada_on_on_thalf", "ws5_short_llada_on_on_thalf", "LLaDA ON+ON", (8, -4), False),
    ]
    # Target zone shading
    axb.axhspan(0.85, 1.08, color="#E8F5E9", alpha=0.55, zorder=0)
    axb.axhline(0.85, color="#2E7D32", linestyle="--", linewidth=1.1, label="Short Compliance Gate (>=0.85)")

    for vk, sk, lbl, ofs, use_arrow in pts:
        svp = v[vk]["infchat"]["sym_valid_pair"]["mean"]
        rep4 = v[vk]["infchat"]["mean_rep4"]["mean"]
        comp = sh[sk]["compliance"]["mean"]
        is_ar = "_ar_" in vk
        pass_rep = rep4 < 0.02
        col = "#2CA02C" if is_ar else ("#1F77B4" if pass_rep else "#D62728")
        mk = "*" if is_ar else ("o" if "dream" in vk else "s")
        sz = 120 if is_ar else 62
        axb.scatter(svp, comp, color=col, marker=mk, s=sz, edgecolor="black", linewidth=0.6, zorder=4)
        ap = dict(arrowstyle="-", color="#666666", lw=0.75, shrinkA=0, shrinkB=4) if use_arrow else None
        axb.annotate(lbl, (svp, comp), xytext=ofs, textcoords="offset points", fontsize=7.5,
                     arrowprops=ap, fontweight="bold" if ("C10" in lbl or is_ar) else "normal")

    # Legend proxies
    axb.scatter([], [], color="#2CA02C", marker="*", s=95, edgecolor="black", label="AR Reference (Rep4 < 0.02)")
    axb.scatter([], [], color="#1F77B4", marker="o", s=55, edgecolor="black", label="dLLM Clean Rep4 (< 0.02)")
    axb.scatter([], [], color="#D62728", marker="s", s=55, edgecolor="black", label="dLLM Violates Rep4 (>= 0.02)")

    axb.set_xlim(0.035, 0.205)
    axb.set_ylim(-0.05, 1.08)
    axb.set_xlabel("InfChat Valid Diversity (SymValidPair)")
    axb.set_ylabel("Short-Answer Compliance (24q Suite)")
    axb.set_title("B. Complete Baseline Tradeoff (No Tested dLLM Clears All Gates)")
    axb.grid(alpha=0.25, linestyle=":")
    axb.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.4)

    out = FIG_DIR / "fig4_causal_eos_and_landscape_v33.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    s4, b0, e3, ws3_d_inf, ws3_l_inf, ws3_l_cov = load_inputs()
    outs = [
        make_fig1(s4),
        make_fig2(s4, e3),
        make_fig3(b0),
        make_fig4(s4, ws3_d_inf, ws3_l_inf, ws3_l_cov),
    ]
    for p in outs:
        print("Generated:", p)


if __name__ == "__main__":
    main()
