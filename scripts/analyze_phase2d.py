#!/usr/bin/env python3
"""Local analysis for Stage II-D (External baselines TLC 1.0 / EGI + Zero-tuning Block Transfer)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_matched_temp_control import load_bge_embedder
from scripts.analyze_phase2b1 import _compare_pair
from scripts.analyze_phase2b2 import _inf_contrast
from scripts.analyze_phase2c import _cov_run_dir, _inf_run_dir
from scripts.analyze_stage1_premethod import (
    _audit_zero_test_leakage,
    _count_pos0_stop,
    _score_covqa_simple,
    _score_infchat_with_decomp,
)
from src.data_utils import load_frozen_dataset


def _format_inf_row(sc: dict[str, Any], rdir: Path, inf_qids: list[str]) -> dict[str, Any]:
    rm = sc["run_meta"]
    ts = rm.get("stage2_telemetry_summary") or {}
    acc_s = sc.get("acceptance") or {}
    sids = tuple(int(x) for x in (rm.get("stop_token_ids") or ()))
    p0 = _count_pos0_stop(rdir, sids, "infinity_chat100", set(inf_qids)) if sids else {"pos0_eos_draws": 0, "n_draws": 0}
    nfe = (sc.get("nfe_summary") or {}).get("mean_nfe", rm.get("mean_nfe"))
    return {
        "clean_rate": round(float(sc["clean_rate"]["mean"]), 4),
        "p_both_valid": round(float(sc["p_both_valid"]["mean"]), 4),
        "cond_dissim": round(float(sc["cond_dissim_given_valid"]["mean"]), 4),
        "svp": round(float(sc["sym_valid_pair"]["mean"]), 4),
        "svp_ci_low": round(float(sc["sym_valid_pair"]["ci_low"]), 4),
        "svp_ci_high": round(float(sc["sym_valid_pair"]["ci_high"]), 4),
        "short_lt12w": round(float(sc["short_lt12w"]["mean"]), 4),
        "empty_rate": round(float(sc["empty_rate"]["mean"]), 4),
        "rep4": round(float(sc["mean_rep4"]["mean"]), 4),
        "pos0_eos": f"{p0['pos0_eos_draws']}/{p0['n_draws']}",
        "mean_nfe": nfe,
        "dt": round(float(acc_s.get("local_displacement_dt", rm.get("local_displacement_dt") or 0.0)), 4),
        "expected_u": ts.get("expected_u"),
        "expected_r": ts.get("expected_r"),
        "kl": ts.get("policy_kl_vs_q0"),
        "occluded_tok": ts.get("committed_content_occluded_tokens"),
        "wall_sec": round(float((sc.get("nfe_summary") or {}).get("wall_sec") or rm.get("run_sec") or 0.0), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    res_root = args.results_root
    p2d_root = res_root / "stage2_phase2d"

    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    cov_qids = list(manifest["splits"]["coverageqa"]["val_unseen"])
    inf_qids = list(manifest["splits"]["infinity_chat100"]["val_unseen"])
    covqa_meta = {r["id"]: r for r in load_frozen_dataset("coverageqa", allowed_ids=set(cov_qids), allow_test_unseen=False)}

    encode_bge, bge_mdl = load_bge_embedder("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Seed-101 External Baselines vs M3 on Dream & LLaDA
    cov_baselines: dict[str, Any] = {}
    cov_contrasts: dict[str, Any] = {}
    inf_baselines: dict[str, Any] = {}
    inf_contrasts: dict[str, Any] = {}

    for fam in ("dream", "llada"):
        cov_dirs = {
            "b0_det_s101": _cov_run_dir(res_root, fam, "b0_det", 101),
            "pair_pl15_s101": _cov_run_dir(res_root, fam, "pair_pl15", 101),
            "tlc10_s101": p2d_root / f"p2d_{fam}_covqa_tlc10_s101",
            "egi_s101": p2d_root / f"p2d_{fam}_covqa_egi_s101",
            "m3_rac318_s101": _cov_run_dir(res_root, fam, "m3_rac318", 101),
            "daedal_s42_ref": res_root / "stage1_premethod" / "daedal_per_task" / f"s1_{fam}_daedal_cov",
        }
        cov_sc = {k: _score_covqa_simple(d, cov_qids, covqa_meta, k=8) for k, d in cov_dirs.items() if (d / "predictions.jsonl").exists()}
        cov_baselines[fam] = {
            k: {
                "hits": int(sc["valid_hits"]),
                "groups": int(sc["distinct_groups"]),
                "recall": round(float(sc["coverage_recall_ci"]["mean"]), 5),
                "acc": round(float(sc["per_draw_accuracy_ci"]["mean"]), 4),
                "mean_nfe": (sc.get("nfe_summary") or {}).get("mean_nfe", sc["run_meta"].get("mean_nfe")),
            }
            for k, sc in cov_sc.items()
        }
        cov_contrasts[fam] = {
            f"m3_vs_{rk}": _compare_pair(cov_sc["m3_rac318_s101"], cov_sc[rk], cov_qids)
            for rk in ("b0_det_s101", "pair_pl15_s101", "tlc10_s101", "egi_s101")
            if rk in cov_sc
        }

        inf_dirs = {
            "b0_det_s101": _inf_run_dir(res_root, fam, "b0_det", 101),
            "pair_pl15_s101": _inf_run_dir(res_root, fam, "pair_pl15", 101),
            "tlc10_s101": p2d_root / f"p2d_{fam}_infchat_tlc10_s101",
            "egi_s101": p2d_root / f"p2d_{fam}_infchat_egi_s101",
            "m3_rac318_s101": _inf_run_dir(res_root, fam, "m3_rac318", 101),
            "daedal_s42_ref": res_root / "stage1_premethod" / "daedal_per_task" / f"s1_{fam}_daedal_inf",
        }
        inf_sc = {k: _score_infchat_with_decomp(d, inf_qids, encode_bge, k=8) for k, d in inf_dirs.items() if (d / "predictions.jsonl").exists()}
        inf_baselines[fam] = {k: _format_inf_row(sc, inf_dirs[k], inf_qids) for k, sc in inf_sc.items()}
        inf_contrasts[fam] = {
            f"m3_vs_{rk}": _inf_contrast(inf_sc["m3_rac318_s101"], inf_sc[rk], inf_qids)
            for rk in ("b0_det_s101", "pair_pl15_s101", "tlc10_s101", "egi_s101")
            if rk in inf_sc
        }

    # 2. Zero-Tuning Block-Diffusion Transfer (LLaDA2.0-mini & SDAR-8B-Chat-b32)
    block_transfer: dict[str, Any] = {}
    for fam in ("llada2", "sdar"):
        d_pair = p2d_root / f"p2d_{fam}_infchat_pair_pl15_s101"
        d_m3 = p2d_root / f"p2d_{fam}_infchat_m3_rac318_s101"
        sc_pair = _score_infchat_with_decomp(d_pair, inf_qids, encode_bge, k=8)
        sc_m3 = _score_infchat_with_decomp(d_m3, inf_qids, encode_bge, k=8)
        if not (sc_pair.get("present") and sc_m3.get("present")):
            raise RuntimeError(f"Missing block transfer outputs for {fam}")
        block_transfer[fam] = {
            "pair_pl15_s101": _format_inf_row(sc_pair, d_pair, inf_qids),
            "m3_rac318_s101": _format_inf_row(sc_m3, d_m3, inf_qids),
            "m3_vs_pair_pl15": _inf_contrast(sc_m3, sc_pair, inf_qids),
        }

    del bge_mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    leakage = _audit_zero_test_leakage()
    if not leakage["clean_zero_leakage"]:
        raise RuntimeError(f"Zero-test-leakage check FAILED: {leakage}")

    payload = {
        "covqa_baselines": cov_baselines,
        "covqa_contrasts": cov_contrasts,
        "infchat_baselines": inf_baselines,
        "infchat_contrasts": inf_contrasts,
        "block_transfer": block_transfer,
        "zero_test_leakage": leakage,
    }
    out_json = p2d_root / "phase2d_summary.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md: list[str] = [
        "# Stage II-D Report (External Baselines `TLC 1.0`, `EGI` & Zero-Tuning Block Transfer `LLaDA2.0-mini`, `SDAR-8B-Chat-b32`)",
        "",
        f"- **Zero Test Leakage Audit:** `clean_zero_leakage={leakage['clean_zero_leakage']}` (`test_unseen_touched={leakage['test_unseen_touched']}/{leakage['sealed_test_unseen_total']}`, `short_test_touched={leakage['short_test_touched']}/{leakage['sealed_short_test_total']}`)",
        "",
        "## 1. InfChat External Baseline Comparison (`val_unseen 20q, K=8, L=128, T=64, Seed 101` + Stage I `DAEDAL s42` ref)",
        "",
        "| Model / Arm | `NFE` | `Clean` | `P(both)` | `dissim` | **`SVP`** `[95% CI]` | `Short<12w` | `Empty` | `Pos0 EOS` | `E[U]` | `KL` | `OcclTok` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for fam in ("dream", "llada"):
        for arm in ("b0_det_s101", "pair_pl15_s101", "tlc10_s101", "egi_s101", "m3_rac318_s101", "daedal_s42_ref"):
            if arm not in inf_baselines[fam]:
                continue
            r = inf_baselines[fam][arm]
            eu = f"{r['expected_u']:.4f}" if r["expected_u"] is not None else "—"
            kl = f"{r['kl']:.4f}" if r["kl"] is not None else "—"
            oc = f"{r['occluded_tok']}" if r["occluded_tok"] is not None else "—"
            md.append(
                f"| `{fam}/{arm}` | {r['mean_nfe']:.1f} | {r['clean_rate']:.3f} | {r['p_both_valid']:.3f} | {r['cond_dissim']:.3f} | "
                f"**{r['svp']:.4f}** [{r['svp_ci_low']:.3f},{r['svp_ci_high']:.3f}] | "
                f"{r['short_lt12w']:.3f} | {r['empty_rate']:.3f} | {r['pos0_eos']} | {eu} | {kl} | {oc} |"
            )
    md.append("")
    for fam in ("dream", "llada"):
        md.append(f"### InfChat Paired Contrasts (`{fam}`, Seed 101)")
        for cname, cv in inf_contrasts[fam].items():
            md.append(
                f"- `{cname}`: `ΔSVP = {cv['delta_svp']:+.4f}` (`p={cv['p_svp']:.4f}`), "
                f"`ΔClean = {cv['delta_clean']:+.4f} [{cv['clean_ci_low']:+.4f}, {cv['clean_ci_high']:+.4f}]`, "
                f"`ΔP(both) = {cv['delta_p_both_valid']:+.4f}`, `Δdissim = {cv['delta_cond_dissim']:+.4f}`"
            )
        md.append("")

    md.extend([
        "## 2. CovQA External Baseline Comparison (`val_unseen 20q, K=8, L=64, T=32, Seed 101` + Stage I `DAEDAL s42` ref)",
        "",
        "| Model / Arm | `NFE` | Hits | Groups | Recall@8 | Acc | `M3 ΔRec` | `M3 ΔAcc [95% CI]` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for fam in ("dream", "llada"):
        for arm in ("b0_det_s101", "pair_pl15_s101", "tlc10_s101", "egi_s101", "m3_rac318_s101", "daedal_s42_ref"):
            if arm not in cov_baselines[fam]:
                continue
            r = cov_baselines[fam][arm]
            cname = f"m3_vs_{arm}"
            if cname in cov_contrasts[fam]:
                c = cov_contrasts[fam][cname]
                dr = f"{c['delta_recall_mean']:+.4f}"
                da = f"{c['delta_acc_mean']:+.3f} [{c['delta_acc_ci_low']:+.3f},{c['delta_acc_ci_high']:+.3f}]"
            else:
                dr, da = "—", "—"
            md.append(
                f"| `{fam}/{arm}` | {r['mean_nfe']:.1f} | {r['hits']} | **{r['groups']}** | {r['recall']:.4f} | {r['acc']:.3f} | {dr} | {da} |"
            )

    md.extend([
        "",
        "## 3. Zero-Tuning Block-Diffusion Transfer (`InfChat val_unseen 20q, K=8, L=128, T=64, block_length=32, Seed 101`)",
        "",
        "| Model / Arm | `Clean` | `P(both)` | `dissim` | **`SVP`** `[95% CI]` | `Short<12w` | `Empty` | `Pos0 EOS` | `E[U]` | `E[R]` | `KL` | `OcclTok` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for fam in ("llada2", "sdar"):
        for arm in ("pair_pl15_s101", "m3_rac318_s101"):
            r = block_transfer[fam][arm]
            eu = f"{r['expected_u']:.4f}" if r["expected_u"] is not None else "—"
            er = f"{r['expected_r']:.4f}" if r["expected_r"] is not None else "—"
            kl = f"{r['kl']:.4f}" if r["kl"] is not None else "—"
            oc = f"{r['occluded_tok']}" if r["occluded_tok"] is not None else "—"
            md.append(
                f"| `{fam}/{arm}` | {r['clean_rate']:.3f} | {r['p_both_valid']:.3f} | {r['cond_dissim']:.3f} | "
                f"**{r['svp']:.4f}** [{r['svp_ci_low']:.3f},{r['svp_ci_high']:.3f}] | "
                f"{r['short_lt12w']:.3f} | {r['empty_rate']:.3f} | {r['pos0_eos']} | {eu} | {er} | {kl} | {oc} |"
            )
    md.append("")
    for fam in ("llada2", "sdar"):
        cv = block_transfer[fam]["m3_vs_pair_pl15"]
        md.append(
            f"- **`{fam}` (`m3 - pair_PL15`):** `ΔSVP = {cv['delta_svp']:+.4f}` (`p={cv['p_svp']:.4f}`), "
            f"`ΔClean = {cv['delta_clean']:+.4f} [{cv['clean_ci_low']:+.4f}, {cv['clean_ci_high']:+.4f}]`, "
            f"`ΔP(both) = {cv['delta_p_both_valid']:+.4f}`, `Δdissim = {cv['delta_cond_dissim']:+.4f}`"
        )

    out_md = p2d_root / "PHASE2D_REPORT.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[DONE] Saved Stage II-D summary to {out_json} and report to {out_md}")


if __name__ == "__main__":
    main()
