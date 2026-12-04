"""S4 Complete Phase A Closure Aggregator (WS-5 + B0 E1-E8, Local T4, 0 CU).

Produces:
  - results/phase_b0/phase_a_s4_complete.json (all val_unseen InfChat + CovQA + short_suite + E2/E3/E4/E5/E7/E8 + leakage check)
  - results/phase_b0/PHASE_A_S4_TABLES.md (machine-verified tables for PHASE_A_FINAL_REPORT & PROBLEM_SCOPE_V3.3_FINAL)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_b0_closure import (
    compute_k_scaling_and_4chunk_stability,
    compute_prompt_matched_rarefaction_pair,
    compute_rarefied_distinct_groups,
    extract_covqa_matched_groups_per_question,
    summarize_covqa_run,
)
from scripts.run_benchmark import select_items
from src.data_utils import load_frozen_dataset
from src.metrics.h1_h2 import per_sample_fourgram_repeat
from src.metrics.knowledge import (
    classify_open_outcome_symmetric,
    is_short_output,
    punctuation_cutoff_flag,
)
from src.metrics.short_answer import evaluate_short_answer_compliance
from src.metrics.stats import bootstrap_ci, holm_bonferroni, paired_permutation_test


def load_bge_embedder(device: str = "cuda"):
    from transformers import AutoModel, AutoTokenizer

    use_dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    mdl = AutoModel.from_pretrained("BAAI/bge-m3").to(use_dev).eval()

    @torch.no_grad()
    def encode(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1024), dtype=np.float32)
        vecs = []
        for i in range(0, len(texts), 32):
            enc = tok(texts[i : i + 32], padding=True, truncation=True, max_length=512, return_tensors="pt").to(use_dev)
            out = mdl(**enc).last_hidden_state[:, 0, :].float()
            out = torch.nn.functional.normalize(out, p=2, dim=-1)
            vecs.append(out.detach().cpu().numpy())
        return np.concatenate(vecs, axis=0)

    return encode, mdl


def load_ppl_map(eval_jsons: list[Path]) -> dict[str, dict[str, Any]]:
    """Map run_name -> prompt-macro geometric PPL and per-prompt PPL list from evaluate_run JSONs."""
    out: dict[str, dict[str, Any]] = {}
    for ej in eval_jsons:
        if not ej.exists():
            continue
        data = json.loads(ej.read_text(encoding="utf-8"))
        runs = data.get("runs", data) if isinstance(data, dict) else {}
        if isinstance(runs, list):
            for r in runs:
                name = r.get("run_name") or Path(r.get("run_dir", "")).name
                if name:
                    out[name] = r
        elif isinstance(runs, dict):
            for k, v in runs.items():
                if isinstance(v, dict):
                    out[k] = v
    return out


def extract_macro_geo_ppl(eval_rec: dict[str, Any] | None) -> float:
    if not eval_rec:
        return float("nan")
    inf = (
        eval_rec.get("infinity_chat")
        or eval_rec.get("infinity_chat100")
        or eval_rec.get("datasets", {}).get("infinity_chat100")
        or {}
    )
    gp = inf.get("geomean_ppl")
    if isinstance(gp, dict) and gp.get("mean") is not None and np.isfinite(gp["mean"]):
        return float(gp["mean"])
    cgp = inf.get("corpus_geomean_ppl")
    if isinstance(cgp, dict) and cgp.get("mean") is not None and np.isfinite(cgp["mean"]):
        return float(cgp["mean"])
    return float("nan")


def main() -> None:
    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    test_unseen_ids: set[str] = set()
    for ds_k, sp_d in manifest["splits"].items():
        test_unseen_ids.update(sp_d.get("test_unseen", []))

    covqa_meta = {r["id"]: r for r in load_frozen_dataset("coverageqa")}
    infchat_meta = {r["id"]: r for r in load_frozen_dataset("infinity_chat100")}
    short_meta = {r["id"]: r for r in select_items(["short_suite"], "short_suite")}

    # Collect all val_unseen, e2, e3, e58, and short runs
    val_run_paths: dict[str, Path] = {}
    short_run_paths: dict[str, Path] = {}
    covqa_only_paths: dict[str, Path] = {}
    leaked_ids_found: list[str] = []

    for root in (ROOT / "results" / "phase_a5_ws5", ROOT / "results" / "phase_b0"):
        if not root.exists():
            continue
        for pf in sorted(root.rglob("predictions.jsonl")):
            rname = pf.parent.name
            # Skip Stage 1 fm4_30 screening runs
            if rname.startswith("ws5_dream_") or rname.startswith("ws5_llada_"):
                continue
            recs = [json.loads(l) for l in pf.read_text(encoding="utf-8").splitlines() if l.strip()]
            for r in recs:
                if r["id"] in test_unseen_ids:
                    leaked_ids_found.append(f"{rname}:{r['id']}")
            dsets = {r["dataset"] for r in recs}
            if "short_suite" in dsets:
                short_run_paths[rname] = pf
            elif "infinity_chat100" in dsets and "coverageqa" in dsets:
                val_run_paths[rname] = pf
            elif "coverageqa" in dsets:
                covqa_only_paths[rname] = pf

    assert len(leaked_ids_found) == 0, f"LEAKAGE DETECTED into test_unseen: {leaked_ids_found[:5]}"
    print(
        f"[S4] Verified ZERO test_unseen leakage! Found {len(val_run_paths)} full val_unseen, "
        f"{len(covqa_only_paths)} covqa-only (E2/E3/E5+E8), {len(short_run_paths)} short_suite runs.",
        flush=True,
    )

    ppl_map = load_ppl_map([
        ROOT / "results/phase_a5_ws5/ws5_eval.json",
        ROOT / "results/phase_b0/b0_s2_dream/b0_s2_dream_eval.json",
        ROOT / "results/phase_b0/b0_s2_llada/b0_s2_llada_eval.json",
    ])

    # Load BGE-M3 on local T4 for exact symmetric InfChat metrics across ALL val_unseen runs
    encode_bge, bge_mdl = load_bge_embedder("cuda")
    # Pre-encode InfChat prompts
    inf_qids = sorted(manifest["splits"]["infinity_chat100"]["val_unseen"])
    prompt_vecs = {qid: encode_bge([infchat_meta[qid]["query"]])[0] for qid in inf_qids}

    val_summary: dict[str, Any] = {}
    inf_per_prompt_vectors: dict[str, dict[str, dict[str, float]]] = {}
    cov_q_cache: dict[str, dict[str, dict[str, Any]]] = {}

    for rname, pf in sorted(val_run_paths.items()):
        recs = [json.loads(l) for l in pf.read_text(encoding="utf-8").splitlines() if l.strip()]
        cov_qd = extract_covqa_matched_groups_per_question(pf, covqa_meta, k_limit=8)
        cov_q_cache[rname] = cov_qd
        cov_s = summarize_covqa_run(cov_qd, k_eval=8)

        # InfChat symmetric evaluation
        inf_recs = {r["id"]: r for r in recs if r["dataset"] == "infinity_chat100"}
        clean_q, pf_q, cd_q, svp_q, short_q, cut_q, rep4_q, align_q, empty_inf_q = [], [], [], [], [], [], [], [], []
        per_p: dict[str, dict[str, float]] = {}

        for qid in inf_qids:
            preds = list(inf_recs[qid]["predictions"])[:8]
            k_n = len(preds)
            tot_pairs = k_n * (k_n - 1) // 2
            valid_texts: list[str] = []
            r_clean = r_short = r_cut = r_empty = 0
            r_rep4s: list[float] = []
            for p in preds:
                s = (p or "").strip()
                if not s:
                    r_empty += 1
                rep = per_sample_fourgram_repeat(s, n=4)
                r_rep4s.append(rep)
                is_cl = classify_open_outcome_symmetric(s) == "substantive" and rep < 0.05
                if is_cl:
                    r_clean += 1
                    valid_texts.append(s)
                if is_short_output(s, 12):
                    r_short += 1
                pflag = punctuation_cutoff_flag(s)
                if pflag["flagged"] and pflag["format"] == "prose":
                    r_cut += 1

            nv = len(valid_texts)
            f_q = (nv * (nv - 1) // 2) / float(tot_pairs) if tot_pairs > 0 else 0.0
            if nv >= 2:
                vecs = encode_bge(valid_texts)
                sim = vecs @ vecs.T
                iu = np.triu_indices(nv, k=1)
                d_q = float(np.mean(1.0 - sim[iu]))
                svp = f_q * d_q
                al = float(np.mean(vecs @ prompt_vecs[qid]))
                cd_q.append(d_q)
                align_q.append(al)
            elif nv == 1:
                vecs = encode_bge(valid_texts)
                d_q = float("nan")
                svp = 0.0
                al = float(np.mean(vecs @ prompt_vecs[qid]))
                align_q.append(al)
            else:
                d_q = float("nan")
                svp = 0.0
                al = float("nan")

            c_rate = r_clean / k_n
            sh_rate = r_short / k_n
            cu_rate = r_cut / k_n
            rp_mean = float(np.mean(r_rep4s))
            em_rate = r_empty / k_n
            clean_q.append(c_rate)
            pf_q.append(f_q)
            svp_q.append(svp)
            short_q.append(sh_rate)
            cut_q.append(cu_rate)
            rep4_q.append(rp_mean)
            empty_inf_q.append(em_rate)
            per_p[qid] = {
                "sym_clean": c_rate,
                "pair_frac": f_q,
                "cond_dissim": d_q,
                "sym_valid_pair": svp,
                "short_lt12w": sh_rate,
                "early_cut": cu_rate,
                "rep4": rp_mean,
                "align": al,
                "empty_rate": em_rate,
            }

        inf_per_prompt_vectors[rname] = per_p
        val_summary[rname] = {
            "covqa": cov_s,
            "infchat": {
                "sym_clean": bootstrap_ci(clean_q, n_boot=5000, seed=42),
                "pair_frac": bootstrap_ci(pf_q, n_boot=5000, seed=42),
                "cond_dissim": bootstrap_ci(cd_q, n_boot=5000, seed=42) if cd_q else {"mean": float("nan")},
                "n_common_cond_dissim": len(cd_q),
                "sym_valid_pair": bootstrap_ci(svp_q, n_boot=5000, seed=42),
                "short_lt12w": bootstrap_ci(short_q, n_boot=5000, seed=42),
                "early_cut": bootstrap_ci(cut_q, n_boot=5000, seed=42),
                "mean_rep4": bootstrap_ci(rep4_q, n_boot=5000, seed=42),
                "empty_rate": bootstrap_ci(empty_inf_q, n_boot=5000, seed=42),
                "align": bootstrap_ci(align_q, n_boot=5000, seed=42) if align_q else {"mean": float("nan")},
                "macro_geo_ppl": extract_macro_geo_ppl(ppl_map.get(rname)),
            },
        }
        print(
            f"  [val] {rname:30s} | CovGrp={cov_s['distinct_groups']:2d} (emp={cov_s['empty_draws']:2d}) | "
            f"SVP={val_summary[rname]['infchat']['sym_valid_pair']['mean']:.3f} "
            f"Rep4={val_summary[rname]['infchat']['mean_rep4']['mean']:.4f} "
            f"Short<12={val_summary[rname]['infchat']['short_lt12w']['mean']:.3f} "
            f"PPL={val_summary[rname]['infchat']['macro_geo_ppl']:.2f}",
            flush=True,
        )

    del bge_mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # CovQA-only runs (E2, E3 veto, E5+E8 K=32)
    covqa_only_summary: dict[str, Any] = {}
    k32_summary: dict[str, Any] = {}
    for rname, pf in sorted(covqa_only_paths.items()):
        qd = extract_covqa_matched_groups_per_question(pf, covqa_meta)
        cov_q_cache[rname] = qd
        covqa_only_summary[rname] = summarize_covqa_run(qd, k_eval=8)
        min_k = min(v["n_draws"] for v in qd.values())
        if min_k >= 16:
            k32_summary[rname] = compute_k_scaling_and_4chunk_stability(qd)

    # Short suite complete table (prompt-level bootstrap CIs)
    short_summary: dict[str, Any] = {}
    short_qids = sorted(short_meta)
    for rname, pf in sorted(short_run_paths.items()):
        recs = {r["id"]: r["predictions"] for r in (json.loads(l) for l in pf.read_text(encoding="utf-8").splitlines() if l.strip())}
        c_p, o_p, e_p, w_p, r_p = [], [], [], [], []
        for qid in short_qids:
            it = short_meta[qid]
            preds = recs[qid]
            evs = [evaluate_short_answer_compliance(t, it) for t in preds]
            c_p.append(float(np.mean([e["compliant"] for e in evs])))
            o_p.append(float(np.mean([e["overshoot"] for e in evs])))
            e_p.append(float(np.mean([len((t or "").strip()) == 0 for t in preds])))
            w_p.append(float(np.mean([len((t or "").split()) for t in preds])))
            r_p.append(float(np.mean([per_sample_fourgram_repeat(t, n=4) for t in preds])))
        short_summary[rname] = {
            "compliance": bootstrap_ci(c_p, n_boot=5000, seed=42),
            "overshoot": bootstrap_ci(o_p, n_boot=5000, seed=42),
            "empty_rate": bootstrap_ci(e_p, n_boot=5000, seed=42),
            "mean_words": bootstrap_ci(w_p, n_boot=5000, seed=42),
            "mean_rep4": bootstrap_ci(r_p, n_boot=5000, seed=42),
        }

    # Key E1 + E4 + E5 paired permutation tests (prompt-level, 5,000 perms, Holm-Bonferroni per family)
    def covqa_nr8_vec(rname: str) -> list[float]:
        qd = cov_q_cache[rname]
        out = []
        for q in sorted(qd):
            sl = qd[q]["matched"][:8]
            oracle = min(len(sl), qd[q]["n_groups_gt"])
            out.append(len({g for g in sl if g is not None}) / oracle if oracle > 0 else 0.0)
        return out

    def covqa_empty_vec(rname: str) -> list[float]:
        qd = cov_q_cache[rname]
        return [qd[q]["n_empty"] / float(qd[q]["n_draws"]) for q in sorted(qd)]

    def inf_vec(rname: str, key: str) -> list[float]:
        return [inf_per_prompt_vectors[rname][q][key] for q in inf_qids]

    paired_contrasts_spec = [
        # E1 Dream C11 - C10 & C01 - C00 empty collapse (C1)
        ("dream_e1_empty_c11_vs_c10_thalf", "cov_empty", "b0_val_dream_c10_thalf", "ws5_val_dream_c11_thalf"),
        ("dream_e1_empty_c11_vs_c10_tfull", "cov_empty", "b0_val_dream_c10_tfull", "ws5_val_dream_c11_tfull"),
        ("dream_e1_empty_c01_vs_c00_thalf", "cov_empty", "ws5_val_dream_c00_thalf", "b0_val_dream_c01_thalf"),
        ("dream_e3_veto_c01_empty", "cov_empty", "b0_val_dream_c01_thalf", "b0_e3_dream_c01_veto"),
        ("dream_e3_veto_c01_nr8", "cov_nr8", "b0_val_dream_c01_thalf", "b0_e3_dream_c01_veto"),
        ("dream_e3_veto_c11_empty", "cov_empty", "ws5_val_dream_c11_thalf", "b0_e3_dream_c11_veto"),
        # E1 LLaDA C10 vs C00 & C10 vs const05 & C10 vs Llama-AR (C4)
        ("llada_e1_nr8_c10_vs_c00_thalf", "cov_nr8", "ws5_val_llada_c00_thalf", "b0_val_llada_c10_thalf"),
        ("llada_e1_nr8_c10_vs_c00_tfull", "cov_nr8", "b0_val_llada_c00_tfull", "b0_val_llada_c10_tfull"),
        ("llada_e1_nr8_c10_vs_const05_tfull", "cov_nr8", "ws5_val_llada_const05_tfull", "b0_val_llada_c10_tfull"),
        ("llada_e1_nr8_c10_vs_llama_ar_thalf", "cov_nr8", "ws5_val_llama_ar_t10", "b0_val_llada_c10_thalf"),
        # E1 InfChat Rep4 & SVP for C10
        ("dream_c10_vs_qwen_rep4_thalf", "inf_rep4", "ws5_val_qwen_ar_t10", "b0_val_dream_c10_thalf"),
        ("llada_c10_vs_llama_svp_thalf", "inf_svp", "ws5_val_llama_ar_t10", "b0_val_llada_c10_thalf"),
        ("llada_c10_vs_llama_svp_tfull", "inf_svp", "ws5_val_llama_ar_t10", "b0_val_llada_c10_tfull"),
        # E4 Base vs Inst
        ("e4_qwen_inst_vs_base_nr8", "cov_nr8", "b0_val_qwen_base_ar_t10", "ws5_val_qwen_ar_t10"),
        ("e4_llama_inst_vs_base_nr8", "cov_nr8", "b0_val_llama_base_ar_t10", "ws5_val_llama_ar_t10"),
        ("e4_dream_inst_vs_base_nr8", "cov_nr8", "b0_val_dream_base_c00_thalf", "ws5_val_dream_c00_thalf"),
        ("e4_llada_inst_vs_base_nr8", "cov_nr8", "b0_val_llada_base_c00_thalf", "ws5_val_llada_c00_thalf"),
        ("e4_llada_const05_vs_base_nr8", "cov_nr8", "b0_val_llada_base_c00_thalf", "ws5_val_llada_const05_tfull"),
    ]
    paired_tests: dict[str, Any] = {}
    pvals_raw: list[float] = []
    keys_order: list[str] = []
    for cname, kind, ra, rb in paired_contrasts_spec:
        if ra not in cov_q_cache or rb not in cov_q_cache:
            continue
        if kind == "cov_empty":
            va, vb = covqa_empty_vec(ra), covqa_empty_vec(rb)
        elif kind == "cov_nr8":
            va, vb = covqa_nr8_vec(ra), covqa_nr8_vec(rb)
        elif kind == "inf_rep4":
            va, vb = inf_vec(ra, "rep4"), inf_vec(rb, "rep4")
        elif kind == "inf_svp":
            va, vb = inf_vec(ra, "sym_valid_pair"), inf_vec(rb, "sym_valid_pair")
        else:
            continue
        res = paired_permutation_test(va, vb, n_perm=5000, seed=42)
        paired_tests[cname] = {"a": ra, "b": rb, "kind": kind, **res}
        pvals_raw.append(float(res["p_value"]))
        keys_order.append(cname)

    holm_adj = holm_bonferroni(pvals_raw)
    for k, ph in zip(keys_order, holm_adj):
        paired_tests[k]["p_holm_global"] = float(ph)

    # Save JSON + Markdown
    out_obj = {
        "zero_test_unseen_leakage": True,
        "val_unseen": val_summary,
        "covqa_only_e2_e3_e58": covqa_only_summary,
        "k32_and_4chunk_stability": k32_summary,
        "short_suite": short_summary,
        "paired_tests": paired_tests,
    }
    out_json = ROOT / "results/phase_b0/phase_a_s4_complete.json"
    out_json.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")

    # Build clean markdown tables
    md = [
        "# Phase A Complete `S4` Statistical Tables (`WS-5 + Phase B0`, `Native BF16`)",
        "",
        "- **Zero `test_unseen` leakage verified:** `0` leaked items across all runs.",
        "",
        "## 1. Full `val_unseen` (`20 CovQA + 20 InfChat`, `K=8`)",
        "",
        "| Run | `Cov Empty` | `Cov Hits` | `Cov Groups` | `Cov NR@8` | `SymClean%` | `CondDissim` | **`SymValidPair`** | `Short<12w` | `Rep4%` | `GeoPPL` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rname in sorted(val_summary):
        c = val_summary[rname]["covqa"]
        inf = val_summary[rname]["infchat"]
        ppl_s = f"{inf['macro_geo_ppl']:.2f}" if np.isfinite(inf["macro_geo_ppl"]) else "—"
        md.append(
            f"| `{rname}` | {c['empty_draws']} | {c['valid_hits']} | **{c['distinct_groups']}** | "
            f"{c['norm_recall_at8']['mean']:.3f} | {inf['sym_clean']['mean']:.3f} | {inf['cond_dissim']['mean']:.3f} | "
            f"**{inf['sym_valid_pair']['mean']:.3f}** | {inf['short_lt12w']['mean']:.3f} | "
            f"{inf['mean_rep4']['mean']:.4f} | {ppl_s} |"
        )

    md.extend([
        "",
        "## 2. Complete `short_suite` (`24q`, `K=8`)",
        "",
        "| Run | `Compliance [95% CI]` | `Overshoot` | `Empty` | `MeanWords` | `Rep4%` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for rname in sorted(short_summary):
        s = short_summary[rname]
        ci = s["compliance"]
        md.append(
            f"| `{rname}` | **{ci['mean']:.3f}** [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}] | "
            f"{s['overshoot']['mean']:.3f} | {s['empty_rate']['mean']:.3f} | "
            f"{s['mean_words']['mean']:.1f} | {s['mean_rep4']['mean']:.4f} |"
        )

    md.extend([
        "",
        "## 3. Paired Prompt-Level Permutation Tests (`b - a`, `5,000` perms)",
        "",
        "| Contrast | `diff_mean [95% CI]` | `p_raw` | `p_holm` |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for k in keys_order:
        t = paired_tests[k]
        md.append(
            f"| `{k}` | {t['diff_mean']:+.4f} [{t['diff_ci_low']:+.4f}, {t['diff_ci_high']:+.4f}] | "
            f"{t['p_value']:.4f} | {t['p_holm_global']:.4f} |"
        )

    out_md = ROOT / "results/phase_b0/PHASE_A_S4_TABLES.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[S4] Saved {out_json} and {out_md}", flush=True)


if __name__ == "__main__":
    main()
