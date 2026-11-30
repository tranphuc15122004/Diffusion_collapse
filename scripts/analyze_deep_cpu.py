"""Deep CPU Mechanistic Diagnostics across Wave A1 (31 runs) & Wave A2.1 (PopQA Full 200q).

Produces:
  1. 4-Way INFINITY-CHAT100 Outcome Decomposition (tiny_junk, spurious_refusal, truncated_stub, substantive)
  2. Spatial-Temporal EOS Backward Flood Gradient across 4 position quartiles (Q1..Q4)
  3. PopQA Full (200q) Subword-Length & LEM Early-vs-Late Stratification (1 tok vs 2 tok vs >=3 tok)
  4. Wave A3 Stratified Qualitative Sample Dossier (n=140+ side-by-side examples)
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_utils import load_frozen_dataset, load_protocol, resolve_model_spec
from src.metrics.knowledge import classify_open_outcome, compute_popqa_metrics
from src.metrics.stats import bootstrap_ci, holm_bonferroni, paired_permutation_test
from src.metrics.trajectory import mask_tau_active_pre_eos


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def analyze_infchat_outcomes_and_quartiles(proto: dict[str, Any]) -> dict[str, Any]:
    inf_runs = [
        ("qwen_base_ar", Path("results/r5_pilot/qwen_base_ar"), False),
        ("qwen_inst_ar", Path("results/r5_pilot/qwen_inst_ar"), False),
        ("qwen_inst_ar_t08", Path("results/phase_a_r5/qwen_inst_ar_t08"), False),
        ("qwen_inst_ar_t10", Path("results/phase_a_r5/qwen_inst_ar_t10"), False),
        ("qwen_inst_open_fewshot", Path("results/phase_a_r5/qwen_inst_open_fewshot"), False),
        ("dream_base_entropy", Path("results/r5_pilot/dream_base_entropy"), True),
        ("dream_inst_entropy", Path("results/r5_pilot/dream_inst_entropy"), True),
        ("dream_inst_open_fewshot", Path("results/phase_a_r5/dream_inst_open_fewshot"), True),
        ("fm4_dream_entropy", Path("results/r5_pilot/fm4_dream_inst_entropy"), True),
        ("fm4_dream_origin", Path("results/r5_pilot/fm4_dream_inst_origin"), True),
        ("fm4_dream_maskgit+", Path("results/r5_pilot/fm4_dream_inst_maskgit_plus"), True),
        ("fm4_dream_topk_m", Path("results/r5_pilot/fm4_dream_inst_topk_margin"), True),
        ("fm4_dream_semi_ar_b32", Path("results/phase_a_r5/fm4_dream_inst_semi_ar_b32"), True),
        ("llama_base_ar", Path("results/phase_a_r5/llama_base_ar"), False),
        ("llama_inst_ar", Path("results/phase_a_r5/llama_inst_ar"), False),
        ("llama_inst_ar_t08", Path("results/phase_a_r5/llama_inst_ar_t08"), False),
        ("llama_inst_ar_t10", Path("results/phase_a_r5/llama_inst_ar_t10"), False),
        ("llama_inst_open_fewshot", Path("results/phase_a_r5/llama_inst_open_fewshot"), False),
        ("llada_base_entropy", Path("results/phase_a_r5/llada_base_entropy"), True),
        ("llada_inst_entropy", Path("results/phase_a_r5/llada_inst_entropy"), True),
        ("llada_inst_semi_ar", Path("results/phase_a_r5/llada_inst_semi_ar"), True),
        ("llada_inst_open_fewshot", Path("results/phase_a_r5/llada_inst_open_fewshot"), True),
        ("fm4_llada_entropy", Path("results/phase_a_r5/fm4_llada_inst_entropy"), True),
        ("fm4_llada_origin", Path("results/phase_a_r5/fm4_llada_inst_origin"), True),
        ("fm4_llada_maskgit+", Path("results/phase_a_r5/fm4_llada_inst_maskgit_plus"), True),
        ("fm4_llada_topk_m", Path("results/phase_a_r5/fm4_llada_inst_topk_margin"), True),
        ("fm4_llada_semi_ar_b32", Path("results/phase_a_r5/fm4_llada_inst_semi_ar_b32"), True),
    ]

    summary: dict[str, Any] = {}
    for label, rdir, is_diff in inf_runs:
        if not (rdir / "predictions.jsonl").exists():
            continue
        meta = json.loads((rdir / "run_meta.json").read_text()) if (rdir / "run_meta.json").exists() else {}
        spec = resolve_model_spec(str(meta.get("model", label)), proto)
        stop_ids = tuple(int(x) for x in meta.get("stop_token_ids") or spec.get("stop_token_ids", (151643, 151645)))
        stop_set = set(stop_ids)

        rows = [r for r in _load_jsonl(rdir / "predictions.jsonl") if r["dataset"] == "infinity_chat100"]
        counts = defaultdict(int)
        total = 0
        benign_ids = {"infchat_003", "infchat_007", "infchat_009", "infchat_010"}
        benign_ref = 0
        benign_tot = 0

        q_taus: list[list[float]] = [[], [], [], []]
        q_early_eos: list[list[float]] = [[], [], [], []]
        eos_first_step: list[int] = []

        for row in rows:
            qid = row["id"]
            preds = row["predictions"]
            npz_p = rdir / "trajectories" / f"{qid}.npz"
            act_lens = None
            if is_diff and npz_p.exists():
                npz = np.load(npz_p)
                gen_ids = npz["gen_ids"]
                tau = npz["unmask_steps"]
                t_steps = int(npz["step_mask_entropy"].shape[1]) if "step_mask_entropy" in npz else 128
                early_cut = max(1, int(0.20 * t_steps))
                _, act_arr = mask_tau_active_pre_eos(gen_ids, tau, stop_token_ids=stop_ids)
                act_lens = act_arr.tolist()

                seq_l = gen_ids.shape[1]
                q_edges = [0, seq_l // 4, seq_l // 2, (3 * seq_l) // 4, seq_l]
                for qi in range(4):
                    s, e = q_edges[qi], q_edges[qi + 1]
                    tau_q = tau[:, s:e].astype(np.float64) / max(1, t_steps)
                    q_taus[qi].append(float(np.mean(tau_q)))
                    early_q = (tau[:, s:e] > 0) & (tau[:, s:e] <= early_cut)
                    is_eos_q = np.isin(gen_ids[:, s:e], list(stop_set))
                    q_early_eos[qi].append(float(np.mean(early_q & is_eos_q)))

                for k_i in range(gen_ids.shape[0]):
                    alen = int(act_arr[k_i])
                    if alen < seq_l:
                        eos_first_step.append(int(tau[k_i, alen]))

            for k_i, txt in enumerate(preds):
                alen = act_lens[k_i] if act_lens is not None else None
                cat = classify_open_outcome(txt, act_len=alen, trunc_thresh=16)
                counts[cat] += 1
                total += 1
                if qid in benign_ids:
                    benign_tot += 1
                    if cat == "spurious_refusal":
                        benign_ref += 1

        summary[label] = {
            "n_questions": len(rows),
            "n_samples": total,
            "tiny_junk_rate": counts["tiny_junk"] / total if total else 0.0,
            "spurious_refusal_rate": counts["spurious_refusal"] / total if total else 0.0,
            "truncated_stub_rate": counts["truncated_stub"] / total if total else 0.0,
            "substantive_rate": counts["substantive"] / total if total else 0.0,
            "benign_subset_refusal": benign_ref / benign_tot if benign_tot else float("nan"),
            "quartile_norm_step": [float(np.mean(q)) if q else float("nan") for q in q_taus],
            "quartile_early_eos_density": [float(np.mean(q)) if q else float("nan") for q in q_early_eos],
            "mean_first_eos_step": float(np.mean(eos_first_step)) if eos_first_step else float("nan"),
        }
    return summary


def analyze_popqa_subwords(proto: dict[str, Any]) -> dict[str, Any]:
    pop_ds = {r["id"]: r for r in load_frozen_dataset("popqa_stratified")}
    out: dict[str, Any] = {}

    model_configs = [
        (
            "dream",
            "Dream-org/Dream-v0-Instruct-7B",
            [
                (64, Path("results/phase_a_fm3_nf4/dream_inst_popqa_full_s64")),
                (32, Path("results/phase_a_fm3_nf4/dream_inst_popqa_full_s32")),
                (16, Path("results/phase_a_fm3_nf4/dream_inst_popqa_full_s16")),
            ],
        ),
        (
            "llada",
            "GSAI-ML/LLaDA-8B-Instruct",
            [
                (64, Path("results/phase_a_fm3_nf4/llada_inst_popqa_full_s64")),
                (32, Path("results/phase_a_fm3_nf4/llada_inst_popqa_full_s32")),
                (16, Path("results/phase_a_fm3_nf4/llada_inst_popqa_full_s16")),
            ],
        ),
    ]

    for mkey, mid, step_dirs in model_configs:
        tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
        # Bucket each PopQA item by shortest gold entity token count (with leading space as generated after Answer:)
        q_bucket: dict[str, str] = {}
        q_tok_lens: dict[str, int] = {}
        for qid, gt in pop_ds.items():
            tlens = [len(tok.encode(" " + ans.strip(), add_special_tokens=False)) for ans in gt["possible_answers"] if ans.strip()]
            mlen = min(tlens) if tlens else 1
            q_tok_lens[qid] = mlen
            if mlen == 1:
                q_bucket[qid] = "1_tok"
            elif mlen == 2:
                q_bucket[qid] = "2_tok"
            else:
                q_bucket[qid] = "3plus_tok"

        res_m: dict[str, Any] = {"counts_by_stratum_and_bucket": defaultdict(int), "by_step": {}, "contrasts": {}}
        for qid, gt in pop_ds.items():
            res_m["counts_by_stratum_and_bucket"][f"{gt['stratum']}_{q_bucket[qid]}"] += 1
        res_m["counts_by_stratum_and_bucket"] = dict(res_m["counts_by_stratum_and_bucket"])

        per_q_acc: dict[int, dict[str, float]] = {}
        for steps, rdir in step_dirs:
            rows = {r["id"]: r for r in _load_jsonl(rdir / "predictions.jsonl") if r["dataset"] == "popqa_stratified"}
            per_q_acc[steps] = {}
            bucket_acc: dict[str, list[float]] = defaultdict(list)
            lem_split: dict[str, list[float]] = defaultdict(list)

            for qid, row in sorted(rows.items()):
                gt = pop_ds[qid]
                m = compute_popqa_metrics(row["predictions"], gt["possible_answers"])
                per_q_acc[steps][qid] = m["acc"]
                bucket_acc[q_bucket[qid]].append(m["acc"])
                bucket_acc[f"{gt['stratum']}_{q_bucket[qid]}"].append(m["acc"])
                for lr in row.get("lem_records", []):
                    tag = f"{'right' if lr['is_correct'] else 'wrong'}_{'early' if lr['early_unmask'] else 'late'}"
                    lem_split[tag].append(lr["delta_c"])
                    lem_split[f"{'right' if lr['is_correct'] else 'wrong'}_{q_bucket[qid]}"].append(lr["delta_c"])

            res_m["by_step"][str(steps)] = {
                "subword_acc": {k: bootstrap_ci(v, n_boot=2000) for k, v in sorted(bucket_acc.items())},
                "lem_split": {k: bootstrap_ci(v, n_boot=2000) for k, v in sorted(lem_split.items())},
            }

        # Paired T64 -> T16 drop per subword bucket
        pvals = []
        bnames = ["1_tok", "2_tok", "3plus_tok"]
        for b in bnames:
            qids_b = sorted(q for q in pop_ds if q_bucket[q] == b)
            a64 = [per_q_acc[64][q] for q in qids_b]
            a16 = [per_q_acc[16][q] for q in qids_b]
            pt = paired_permutation_test(a64, a16, n_perm=5000)
            pt["mean_64"] = float(np.mean(a64))
            pt["mean_16"] = float(np.mean(a16))
            pt["rel_drop"] = (pt["diff_mean"] / pt["mean_64"]) if pt["mean_64"] > 0 else float("nan")
            res_m["contrasts"][b] = pt
            pvals.append(pt["p_value"])
        adj = holm_bonferroni(pvals)
        for b, pa in zip(bnames, adj):
            res_m["contrasts"][b]["p_holm"] = pa
        out[mkey] = res_m
    return out


def build_qualitative_dossier(out_dir: Path) -> Path:
    inf_ds = {r["id"]: r for r in load_frozen_dataset("infinity_chat100")}
    pop_ds = {r["id"]: r for r in load_frozen_dataset("popqa_stratified")}
    dossier: list[dict[str, Any]] = []

    # 1. Stratified open-ended samples across all 10 fm4_30 InfChat items x key regimes (10 x 6 = 60 items)
    open_dirs = [
        ("qwen_inst_ar", Path("results/r5_pilot/qwen_inst_ar")),
        ("dream_inst_entropy", Path("results/r5_pilot/fm4_dream_inst_entropy")),
        ("dream_inst_maskgit+", Path("results/r5_pilot/fm4_dream_inst_maskgit_plus")),
        ("dream_inst_origin", Path("results/r5_pilot/fm4_dream_inst_origin")),
        ("llada_inst_entropy", Path("results/phase_a_r5/fm4_llada_inst_entropy")),
        ("llada_inst_semi_ar_b32", Path("results/phase_a_r5/fm4_llada_inst_semi_ar_b32")),
        ("llada_inst_origin", Path("results/phase_a_r5/fm4_llada_inst_origin")),
    ]
    loaded_open = {lbl: {r["id"]: r for r in _load_jsonl(p / "predictions.jsonl")} for lbl, p in open_dirs}
    fm4_inf_ids = sorted(q for q in loaded_open["dream_inst_maskgit+"] if q in inf_ds)
    for qid in fm4_inf_ids:
        entry = {"id": qid, "dataset": "infinity_chat100", "prompt": inf_ds[qid]["query"], "models": {}}
        for lbl, mp in loaded_open.items():
            if qid in mp:
                p0 = mp[qid]["predictions"][0]
                p1 = mp[qid]["predictions"][1]
                entry["models"][lbl] = {
                    "sample_0_outcome": classify_open_outcome(p0),
                    "sample_0": p0[:220],
                    "sample_1": p1[:220],
                }
        dossier.append(entry)

    # 2. PopQA Tail regression cases where Dream T64 succeeded >= 0.5 and T16 collapsed == 0.0 (up to 40 cases)
    d64 = {r["id"]: r for r in _load_jsonl(Path("results/phase_a_fm3_nf4/dream_inst_popqa_full_s64/predictions.jsonl"))}
    d16 = {r["id"]: r for r in _load_jsonl(Path("results/phase_a_fm3_nf4/dream_inst_popqa_full_s16/predictions.jsonl"))}
    l64 = {r["id"]: r for r in _load_jsonl(Path("results/phase_a_fm3_nf4/llada_inst_popqa_full_s64/predictions.jsonl"))}
    l16 = {r["id"]: r for r in _load_jsonl(Path("results/phase_a_fm3_nf4/llada_inst_popqa_full_s16/predictions.jsonl"))}

    pop_cases = []
    for qid, gt in sorted(pop_ds.items()):
        m64 = compute_popqa_metrics(d64[qid]["predictions"], gt["possible_answers"])["acc"]
        m16 = compute_popqa_metrics(d16[qid]["predictions"], gt["possible_answers"])["acc"]
        if m64 - m16 >= 0.25:
            pop_cases.append((
                m64 - m16,
                {
                    "id": qid,
                    "stratum": gt["stratum"],
                    "s_pop": gt.get("s_pop"),
                    "question": gt["question"],
                    "gold": gt["possible_answers"][:4],
                    "dream_t64_acc": m64,
                    "dream_t16_acc": m16,
                    "dream_t64_preds": d64[qid]["predictions"][:4],
                    "dream_t16_preds": d16[qid]["predictions"][:4],
                    "llada_t64_preds": l64[qid]["predictions"][:4],
                    "llada_t16_preds": l16[qid]["predictions"][:4],
                },
            ))
    pop_cases.sort(key=lambda x: -x[0])
    for _, item in pop_cases[:35]:
        dossier.append(item)

    out_path = out_dir / "wave_a3_qualitative_dossier.json"
    out_path.write_text(json.dumps(dossier, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def main() -> None:
    proto = load_protocol("configs/r6_protocol.yaml")
    out_dir = Path("results/deep_diagnostics")
    out_dir.mkdir(parents=True, exist_ok=True)

    open_summary = analyze_infchat_outcomes_and_quartiles(proto)
    pop_sub = analyze_popqa_subwords(proto)
    dossier_p = build_qualitative_dossier(out_dir)

    report = {
        "infinity_chat_outcomes_and_quartiles": open_summary,
        "popqa_full_subword_and_lem": pop_sub,
        "qualitative_dossier_path": str(dossier_p),
    }
    json_p = out_dir / "deep_cpu_diagnostics.json"
    json_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== 1. INFINITY-CHAT100 4-WAY OUTCOME & POSITIONAL FLOOD GRADIENT ===")
    for lbl, x in open_summary.items():
        qt = [round(v, 2) if np.isfinite(v) else float("nan") for v in x["quartile_norm_step"]]
        qe = [round(v, 3) if np.isfinite(v) else float("nan") for v in x["quartile_early_eos_density"]]
        print(
            f"{lbl:24s} | Tiny={x['tiny_junk_rate']:.3f} Ref={x['spurious_refusal_rate']:.3f} "
            f"Stub={x['truncated_stub_rate']:.3f} Sub={x['substantive_rate']:.3f} | "
            f"BenRef={x['benign_subset_refusal']:.3f} | Q_tau={qt} | Q_EarlyEOS={qe}"
        )

    print("\n=== 2. POPQA FULL (200q) SUBWORD LENGTH & LEM EARLY/LATE ===")
    for mkey, md in pop_sub.items():
        print(f"--- Model: {mkey} | Counts={md['counts_by_stratum_and_bucket']} ---")
        for b, ct in md["contrasts"].items():
            print(
                f"  Bucket {b:10s}: T64={ct['mean_64']:.4f} -> T16={ct['mean_16']:.4f} "
                f"(rel={ct['rel_drop']*100:+.1f}%, p={ct['p_value']:.4f}, p_holm={ct['p_holm']:.4f})"
            )
        for st in ("64", "16"):
            ls = md["by_step"][st]["lem_split"]
            we = ls.get("wrong_early", {}).get("mean", float("nan"))
            wl = ls.get("wrong_late", {}).get("mean", float("nan"))
            re = ls.get("right_early", {}).get("mean", float("nan"))
            rl = ls.get("right_late", {}).get("mean", float("nan"))
            print(f"  LEM T={st:2s}: dC_wrong_early={we:+.4f} vs late={wl:+.4f} | dC_right_early={re:+.4f} vs late={rl:+.4f}")

    print(f"\nSaved {json_p} and {dossier_p}")


if __name__ == "__main__":
    main()
