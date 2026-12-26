"""Blind multi-judge & human evaluation toolkit for open-ended drafts (Group A5).

Subcommands:
  prepare  Extract blinded 5-arm rating tasks (LLM JSONL) + 50 pairwise human CSV from merged/ (cells_slim.jsonl.gz).
  score    Unblind LLM judge JSONL ratings and/or human CSV annotations, compute paired 95% CIs, Holm p-values, and Cohen's kappa.
"""

from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
INFCHAT_PATH = ROOT / "data" / "frozen" / "infinity_chat100.jsonl"
ARMS = ("openfirst", "det_post", "egi_paper", "tlc_off32", "daedal")
MODELS = ("llada", "dream")

RUBRIC_PROMPT = """Rate the following response to the user prompt on a 1-5 scale for overall quality (helpfulness, coherence, relevance, completeness, and fluency).
Ignore length differences unless the response is cut off, empty, repetitive, or a spurious refusal.

User prompt:
{prompt}

Assistant response:
{response}

Return JSON only: {{"score": <integer 1-5>, "reason": "<one concise sentence>"}}"""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    out: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _bootstrap_ci(vals: list[float], n_boot: int = 20000, seed: int = 0) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def _sign_flip_p(vals: list[float], n_perm: int = 20000, seed: int = 0) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, arr.size))
    perm = np.abs(signs @ arr)
    return float((1 + (perm >= abs(arr.sum()) - 1e-12).sum()) / (n_perm + 1))


def _holm(pvals: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    running = 0.0
    m = len(pvals)
    for i, (k, p) in enumerate(sorted(pvals.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def cmd_prepare(args: argparse.Namespace) -> None:
    merged = Path(args.merged)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cells_path = merged / "cells_slim.jsonl.gz"
    if not cells_path.exists():
        cells_path = merged / "cells.jsonl"
    rows = _read_jsonl(cells_path)
    prompts = {r["id"]: r.get("query") or r.get("question") or "" for r in _read_jsonl(INFCHAT_PATH)}

    # Index: (model, arm, prompt_id) -> list of rows
    idx: dict[tuple[str, str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        if r.get("data") == "inftest" and r.get("model") in MODELS and r.get("arm") in ARMS:
            idx[(r["model"], r["arm"], r["id"])].append(r)

    rng = random.Random(args.seed)
    prompt_ids = sorted({qid for (m, a, qid) in idx if m in MODELS and a == "openfirst"})
    key_map: dict[str, dict[str, Any]] = {}
    sampled: dict[tuple[str, str, str], dict[str, Any]] = {}
    llm_tasks: list[dict[str, Any]] = []

    for m in MODELS:
        for qid in prompt_ids:
            q_text = prompts.get(qid, "")
            for a in ARMS:
                cands = sorted(idx.get((m, a, qid), []), key=lambda r: int(r["seed"]))
                if not cands:
                    continue
                chosen_row = rng.choice(cands)
                draft_i = rng.randrange(len(chosen_row["texts"]))
                resp_text = (chosen_row["texts"][draft_i] or "").strip()
                blind_id = f"b_{len(key_map):04d}"
                meta = {
                    "blind_id": blind_id,
                    "model": m,
                    "prompt_id": qid,
                    "arm": a,
                    "seed": int(chosen_row["seed"]),
                    "draft_idx": int(draft_i),
                    "text": resp_text,
                }
                key_map[blind_id] = meta
                sampled[(m, qid, a)] = meta
                llm_tasks.append({
                    "blind_id": blind_id,
                    "judge_prompt": RUBRIC_PROMPT.format(prompt=q_text, response=resp_text or "[EMPTY]"),
                })

    rng.shuffle(llm_tasks)

    # Human pairwise CSV: half openfirst vs egi_paper, half openfirst vs tlc_off32, balanced across llada/dream
    n_pairs = int(args.n_human)
    pair_specs: list[tuple[str, str, str]] = []
    for rival in ("egi_paper", "tlc_off32"):
        for m in MODELS:
            avail = [qid for qid in prompt_ids if (m, qid, "openfirst") in sampled and (m, qid, rival) in sampled]
            rng.shuffle(avail)
            quota = n_pairs // 4
            if rival == "egi_paper" and m == "llada":
                quota += n_pairs - 4 * (n_pairs // 4)
            for qid in avail[:quota]:
                pair_specs.append((m, qid, rival))
    rng.shuffle(pair_specs)

    human_key: list[dict[str, Any]] = []
    human_csv_path = out_dir / "human_blind_pairs.csv"
    with open(human_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["pair_id", "prompt", "response_A", "response_B", "winner", "notes"])
        writer.writeheader()
        for i, (m, qid, rival) in enumerate(pair_specs):
            pair_id = f"p_{i:03d}"
            of_item = sampled[(m, qid, "openfirst")]
            rv_item = sampled[(m, qid, rival)]
            flip = rng.random() < 0.5
            item_a, item_b = (rv_item, of_item) if flip else (of_item, rv_item)
            writer.writerow({
                "pair_id": pair_id,
                "prompt": prompts.get(qid, ""),
                "response_A": item_a["text"] or "[EMPTY]",
                "response_B": item_b["text"] or "[EMPTY]",
                "winner": "",
                "notes": "",
            })
            human_key.append({
                "pair_id": pair_id,
                "model": m,
                "prompt_id": qid,
                "rival": rival,
                "arm_A": item_a["arm"],
                "arm_B": item_b["arm"],
            })

    (out_dir / "blind_key.json").write_text(
        json.dumps({"seed": args.seed, "items": key_map, "human_pairs": human_key}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with open(out_dir / "llm_judge_tasks.jsonl", "w", encoding="utf-8") as f:
        for t in llm_tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    print(f"Prepared {len(llm_tasks)} LLM judge tasks and {len(human_key)} blinded human pairs in {out_dir}")


def cmd_score(args: argparse.Namespace) -> None:
    from sklearn.metrics import cohen_kappa_score

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    key_data = json.loads(Path(args.key).read_text(encoding="utf-8"))
    key_items: dict[str, dict[str, Any]] = key_data["items"]
    human_key: dict[str, dict[str, Any]] = {r["pair_id"]: r for r in key_data["human_pairs"]}

    report: dict[str, Any] = {"llm_judges": {}, "llm_agreement": {}, "human": {}}
    md = ["# Blind Open-Ended Evaluation Report (Group A5)", ""]

    judge_scores: dict[str, dict[str, float]] = {}
    for jf in args.llm_ratings or []:
        jpath = Path(jf)
        jname = jpath.stem
        ratings: dict[str, float] = {}
        for row in _read_jsonl(jpath):
            bid = row["blind_id"]
            if bid in key_items and row.get("score") is not None:
                ratings[bid] = float(row["score"])
        judge_scores[jname] = ratings

        by_arm: dict[tuple[str, str], dict[str, float]] = collections.defaultdict(dict)
        for bid, sc in ratings.items():
            meta = key_items[bid]
            by_arm[(meta["model"], meta["arm"])][meta["prompt_id"]] = sc

        j_res: dict[str, Any] = {"means": {}, "paired_vs_openfirst": {}}
        md += [f"## LLM Judge: `{jname}` ({len(ratings)} ratings)", "", "| Model | Arm | n | Mean (1–5) | OpenFirst − Arm [95% CI] | p_holm |", "|---|---|---:|---:|---:|---:|"]
        for m in (*MODELS, "pooled"):
            p_raw_map: dict[str, float] = {}
            diffs_map: dict[str, list[float]] = {}
            for a in ARMS:
                if m == "pooled":
                    vals = [sc for mm in MODELS for sc in by_arm[(mm, a)].values()]
                    of_diffs = [
                        float(np.mean([by_arm[(mm, "openfirst")][q] - by_arm[(mm, a)][q] for mm in MODELS if q in by_arm[(mm, "openfirst")] and q in by_arm[(mm, a)]]))
                        for q in sorted({q for mm in MODELS for q in by_arm[(mm, "openfirst")]})
                        if any(q in by_arm[(mm, "openfirst")] and q in by_arm[(mm, a)] for mm in MODELS)
                    ] if a != "openfirst" else []
                else:
                    vals = list(by_arm[(m, a)].values())
                    common = sorted(set(by_arm[(m, "openfirst")]) & set(by_arm[(m, a)])) if a != "openfirst" else []
                    of_diffs = [by_arm[(m, "openfirst")][q] - by_arm[(m, a)][q] for q in common]
                j_res["means"][f"{m}_{a}"] = float(np.mean(vals)) if vals else float("nan")
                if a != "openfirst" and of_diffs:
                    diffs_map[a] = of_diffs
                    p_raw_map[a] = _sign_flip_p(of_diffs)
            p_holm = _holm(p_raw_map)
            for a in ARMS:
                if m == "pooled":
                    n_cnt = sum(len(by_arm[(mm, a)]) for mm in MODELS)
                else:
                    n_cnt = len(by_arm[(m, a)])
                mean_v = j_res["means"][f"{m}_{a}"]
                if a == "openfirst" or a not in diffs_map:
                    md.append(f"| `{m}` | `{a}` | {n_cnt} | {mean_v:.2f} | — | — |")
                else:
                    ci = _bootstrap_ci(diffs_map[a])
                    j_res["paired_vs_openfirst"][f"{m}_{a}"] = {"diff": ci, "p_raw": p_raw_map[a], "p_holm": p_holm[a]}
                    md.append(f"| `{m}` | `{a}` | {n_cnt} | {mean_v:.2f} | {ci[0]:+.2f} [{ci[1]:+.2f}; {ci[2]:+.2f}] | {p_holm[a]:.4f} |")
        report["llm_judges"][jname] = j_res
        md.append("")

    # Inter-LLM quadratic weighted kappa
    jnames = list(judge_scores)
    if len(jnames) >= 2:
        md += ["## Inter-LLM Judge Agreement", ""]
        for i in range(len(jnames)):
            for j in range(i + 1, len(jnames)):
                a, b = jnames[i], jnames[j]
                common = sorted(set(judge_scores[a]) & set(judge_scores[b]))
                if not common:
                    continue
                va = [int(round(judge_scores[a][k])) for k in common]
                vb = [int(round(judge_scores[b][k])) for k in common]
                qwk = float(cohen_kappa_score(va, vb, weights="quadratic"))
                exact = float(np.mean([x == y for x, y in zip(va, vb)]))
                report["llm_agreement"][f"{a}_vs_{b}"] = {"n": len(common), "qwk": qwk, "exact_agree": exact}
                md.append(f"- `{a}` vs `{b}` (`n={len(common)}`): quadratic weighted κ = **{qwk:.3f}**, exact agreement = {100*exact:.1f}%")
        md.append("")

    # Human CSV scoring
    human_maps: dict[str, dict[str, str]] = {}
    for hc in args.human_csv or []:
        hpath = Path(hc)
        hname = hpath.stem
        votes: dict[str, str] = {}
        with open(hpath, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pid = row["pair_id"].strip()
                w = (row.get("winner") or "").strip().upper()
                if pid in human_key and w in ("A", "B", "TIE"):
                    votes[pid] = w
        human_maps[hname] = votes
        per_rival: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"openfirst_win": 0, "rival_win": 0, "tie": 0})
        for pid, w in votes.items():
            hk = human_key[pid]
            if w == "TIE":
                per_rival[hk["rival"]]["tie"] += 1
            else:
                win_arm = hk["arm_A"] if w == "A" else hk["arm_B"]
                per_rival[hk["rival"]]["openfirst_win" if win_arm == "openfirst" else "rival_win"] += 1
        report["human"][hname] = dict(per_rival)
        md += [f"## Human Annotator: `{hname}` ({len(votes)} labeled pairs)", "", "| Rival | OpenFirst Win | Tie | Rival Win | Win Rate (excl. ties) |", "|---|---:|---:|---:|---:|"]
        for rival, cnt in sorted(per_rival.items()):
            dec = cnt["openfirst_win"] + cnt["rival_win"]
            wr = 100.0 * cnt["openfirst_win"] / dec if dec else float("nan")
            md.append(f"| `{rival}` | {cnt['openfirst_win']} | {cnt['tie']} | {cnt['rival_win']} | {wr:.1f}% |")
        md.append("")

    hnames = list(human_maps)
    if len(hnames) >= 2:
        for i in range(len(hnames)):
            for j in range(i + 1, len(hnames)):
                a, b = hnames[i], hnames[j]
                common = sorted(set(human_maps[a]) & set(human_maps[b]))
                if common:
                    va = [human_maps[a][k] for k in common]
                    vb = [human_maps[b][k] for k in common]
                    kap = float(cohen_kappa_score(va, vb))
                    report["human"][f"kappa_{a}_vs_{b}"] = {"n": len(common), "kappa": kap}
                    md.append(f"- Human agreement `{a}` vs `{b}` (`n={len(common)}`): Cohen's κ = **{kap:.3f}**")

    (out_dir / "blind_judge_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "blind_judge_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'blind_judge_report.md'}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Blind evaluation prep & scoring (Group A5)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--merged", required=True)
    p_prep.add_argument("--out", required=True)
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--n-human", type=int, default=50)
    p_prep.set_defaults(func=cmd_prepare)

    p_sc = sub.add_parser("score")
    p_sc.add_argument("--key", required=True)
    p_sc.add_argument("--llm-ratings", nargs="*", default=[])
    p_sc.add_argument("--human-csv", nargs="*", default=[])
    p_sc.add_argument("--out", required=True)
    p_sc.set_defaults(func=cmd_score)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
