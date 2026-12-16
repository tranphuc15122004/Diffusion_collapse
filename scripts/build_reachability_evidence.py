"""Recompute validation-only B1-A contrasts, exact sign flips and manuscript figures."""
import csv
from itertools import product
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_b0_closure import extract_covqa_matched_groups_per_question
from src.data_utils import load_frozen_dataset
from src.metrics.knowledge import match_coverageqa_group_strict_symbols
from src.metrics.stats import exact_hypergeometric_expected_groups as rarefy

DOC = ROOT / "docs" / "v3.4.3_sw_vcd_acl2027"
RES = ROOT / "results"
MODELS = ("dream", "llada")
PAIRS = (("LCR_Det", "TPP_Det"), ("LCR_PL20", "TPP_PL20"), ("TPP_Det", "TPP_PL20"))
INK, BLUE, GOLD = "#162f47", "#00756a", "#b04a1c"


def exact_p(d):
    # Removing exact zeros cancels the same multiplicity in numerator and denominator.
    sums = np.zeros(1)
    for x in d[d != 0]:
        sums = np.concatenate((sums + x, sums - x))
    return float(np.mean(abs(sums) >= abs(sum(d)) - 1e-12))


def contrasts():
    ids = sorted(json.loads((ROOT / "configs/split_manifest.json").read_text())["splits"]["coverageqa"]["val_unseen"])
    meta = {r["id"]: r for r in load_frozen_dataset("coverageqa", allowed_ids=set(ids))}
    assert len(ids) == len(meta) == 20
    rows, summary, sensitivity = [], [], []
    for model in MODELS:
        arms = {}
        for alg, temp in product(("maskgit_plus", "strict_tpp"), ("00", "20")):
            base = RES / "phase_b_gate_b1/val_unseen/panel_b1_a" / f"b1a_{model}_{alg}_at{temp}"
            cfg = json.loads((base / "run_meta.json").read_text())
            assert cfg["seed"] == 42 and cfg["k"] == 8 and cfg["rank_apply_top_p"]
            assert cfg["temperature"] == .6 and cfg["top_p"] == .95 and cfg["steps"] == 32
            data = extract_covqa_matched_groups_per_question(base / "predictions.jsonl", meta, k_limit=8)
            assert sorted(data) == ids and all(v["n_draws"] == 8 for v in data.values())
            changed = []
            for line in (base / "predictions.jsonl").read_text().splitlines():
                rec = json.loads(line)
                if rec["dataset"] != "coverageqa":
                    continue
                q = rec["id"]
                for idx, pred in enumerate(rec["predictions"][:8]):
                    strict = match_coverageqa_group_strict_symbols(
                        pred or "", meta[q]["answers"], category=meta[q].get("category")
                    )
                    orig = data[q]["matched"][idx]
                    if strict != orig:
                        changed.append(dict(prompt=q, index=idx, original=orig, strict=strict))
            sensitivity.append(dict(run=base.name, draws=sum(v["n_draws"] for v in data.values()),
                                    changed=changed))
            arms[("LCR" if alg == "maskgit_plus" else "TPP") + ("_Det" if temp == "00" else "_PL20")] = data
        for ref, cand in PAIRS:
            for q in ids:
                x, y = [arms[k][q]["valid_hits"] for k in (ref, cand)]
                m, g = min(len(x), len(y)), len(meta[q]["answers"])
                a, b = len(set(x)), len(set(y))
                rows.append([model, q, g, ref, cand, len(x), len(y), a, b, a/g, b/g, m, rarefy(x, m), rarefy(y, m)])
            block = np.array([r[5:] for r in rows[-len(ids):]])
            metrics = {"model": model, "ref": ref, "cand": cand, "informative": int(sum(block[:, 6] >= 2))}
            for label, idx in (("hits", 0), ("groups", 2), ("recall", 4), ("raref", 7)):
                arr = block[:, idx:idx+2]
                f = np.mean if label == "recall" else np.sum
                metrics[label] = f(arr, axis=0).tolist()
                metrics[label + "_p_raw"] = exact_p(arr[:, 1] - arr[:, 0])
            summary.append(metrics)
    with (DOC.parent / "PHASE_I_B1A_CONTRASTS.csv").open("w") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow("model prompt gold_groups ref cand hits_ref hits_cand groups_ref groups_cand recall_ref recall_cand matched_hits raref_ref raref_cand".split())
        w.writerows(rows)
    (DOC / "b1a_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (DOC / "b1a_symbol_audit.json").write_text(json.dumps(sensitivity, indent=2) + "\n")
    return summary


def panel(name, panels, labels, colors=(INK, BLUE)):
    fig, axes = plt.subplots(1, len(panels), figsize=(7.1, 2.18), layout="constrained")
    for ax, (title, names, pairs, digits) in zip(axes, panels):
        y = np.arange(len(names))[::-1]
        for side in (0, 1):
            values = np.array(pairs)[:, side]
            bars = ax.barh(y + (.17 if side == 0 else -.17), values, height=.29,
                           color=colors[side], label=labels[side])
            ax.bar_label(bars, fmt=f"%.{digits}f", padding=3, fontsize=8)
        ax.set_yticks(y, names, fontsize=8)
        ax.set_title(title, loc="left", fontsize=10, weight="bold", color=INK)
        ax.set_xlim(0, np.max(pairs)*1.38)
        ax.set_xticks([])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].legend(ncol=2, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, .02))
    fig.savefig(DOC / "figures" / (name + ".png"), dpi=320)
    plt.close(fig)


def mechanism_figure():
    """Show local decisions separately from the untested answer-level hypothesis."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(7.1, 2.20))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 710), ylim=(0, 220))
    ax.axis("off")

    def box(x, y, w, h, title, body, fg, bg):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8",
                                   facecolor=bg, edgecolor="none"))
        ax.text(x + w/2, y + h/2 + 18, title, fontsize=9.4, color=fg,
                ha="center", va="center", fontweight="bold")
        ax.text(x + w/2, y + h/2 - 10, body, fontsize=8.5, color=INK,
                ha="center", va="center", linespacing=1.3)

    def arrow(x, y, u, v, color=INK, dashed=False):
        ax.annotate("", (u, v), (x, y), arrowprops={
            "arrowstyle": "-|>", "color": color, "lw": 1.2,
            "linestyle": (0, (3, 2)) if dashed else "solid", "mutation_scale": 11})

    box(3, 68, 148, 93, "Predictions", "Token probabilities\nat each mask", INK, "#eaf0f6")
    box(197, 127, 262, 88, "1   Token acceptance",
        "Can the sampled token itself\nchange its chance of being written?", BLUE, "#e2f4ef")
    box(197, 16, 262, 88, "2   Competition for writes",
        "Can a stop displace content\nor hide it from the reader?", GOLD, "#fcefdf")
    box(530, 53, 177, 122, "Completed answers",
        "How often correct?\nWhich correct groups\nappear in K draws?", INK, "#eaf0f6")
    arrow(151, 137, 197, 171)
    arrow(151, 92, 197, 60)
    arrow(459, 171, 530, 145, BLUE)
    arrow(459, 60, 530, 85, GOLD, dashed=True)
    ax.text(490, 48, "Test", color=GOLD, fontsize=8.5, ha="center", fontweight="bold")
    fig.savefig(DOC / "figures" / "fig1_mechanisms.png", dpi=320)
    plt.close(fig)


def main():
    data = contrasts()
    mechanism_figure()
    names = ["Dream", "LLaDA"]
    for name, i, labels in (("fig2_yield", 1, ("LCR + PL20", "TPP + PL20")),
                            ("fig4a_order", 2, ("TPP Det", "TPP + PL20"))):
        rows = data[i::3]
        panel(name, [(title, names, [r[k] for r in rows], d) for title, k, d in
                     (("Correct draws / 160", "hits", 0), ("Distinct groups", "groups", 0),
                      ("Equal-hit groups", "raref", 2))], labels)
    panels = []
    for task, title in (("coverageqa", "CoverageQA"), ("infinity_chat100", "INFINITY-CHAT")):
        pairs = []
        for model in MODELS:
            file = RES / f"stage1_premethod/matched_state_replay/matched_state_replay_{model}.json"
            stats = json.loads(file.read_text())["datasets"][task]["aggregate"]
            pairs.append([100 * stats[k]["buckets"]["content_tail_le03"]["a_hat"]
                          for k in ("lcr_pl20", "strict_tpp_pl20")])
        panels.append((title + "  /  acceptance (%)", names, pairs, 3))
    panel("fig3_replay", panels, ("LCR + PL20", "TPP + PL20"))
    info = json.loads((RES / "stage1_premethod/stage1_premethod_report.json").read_text())["infchat_bridge"]
    panels = []
    for key, label in (("empty_rate", "Empty (%)"), ("clean_rate", "Clean (%)"), ("sym_valid_pair", "SVP")):
        pairs = [[info[f"dream_stpp_{order}_{veto}"][key]["mean"] * (1 if key == "sym_valid_pair" else 100)
                  for veto in ("nopos0", "pos0")] for order in ("det", "pl20")]
        panels.append((label, ["Det", "PL20"], pairs, 3 if key == "sym_valid_pair" else 1))
    panel("fig4b_veto", panels, ("Unrestricted", "Position-0 veto"), (INK, GOLD))


if __name__ == "__main__":
    main()
