"""Group A audit & calibration suite for OpenFirst (overlap, NoveltyBench BGE-M3 ARI, merged_audit).

Subcommands:
  overlap       Check question & gold-answer overlap across newq2[:120], covtest, newq2[120:], dev50, shared_prefix_40 (0 GPU).
  noveltybench  Compute BGE-M3 greedy & connected-component clustering ARI/NMI/Spearman vs NoveltyBench human partitions (A4000 or CPU).
  merged_audit  Run A1 (table-only), A2 (seed-matched equal-hit & covqa_016 sensitivity), A3 (hot1..4, kind routing, cost tokens, FN errors)
                on coauthor's merged/ folder (cells_slim.jsonl.gz, sims.json).
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from src.metrics.knowledge import match_coverageqa_group, normalize_text

ROOT = Path(__file__).resolve().parents[4]
SPLIT_MANIFEST = ROOT / "configs" / "split_manifest.json"
COVERAGEQA_PATH = ROOT / "data" / "frozen" / "coverageqa.jsonl"
NEWQ2_PATH = ROOT / "experiments" / "reach_dev" / "pool" / "newq2" / "newq2.jsonl"
SHARED_PREFIX_PATH = Path(__file__).resolve().parent / "data" / "shared_prefix_40.jsonl"
CAL_DIR = ROOT / "results" / "option_a_calibration"
BGE_M3_REPO = "BAAI/bge-m3"
BGE_M3_REV = "5617a9f61b028005a4858fdac845db406aefb181"
NEAR_IDS = {"covqa_016", "covqa_018", "covqa_019"}
TWO_MODELS = ("llada", "dream")
ALL_MODELS = ("llada", "dream", "dream_base", "llada_base")
RIVALS = ("det_post", "eoser", "srd", "taps", "tct", "daedal", "tlc_off32", "egi_paper")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    out: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def _clean_question(q: str) -> str:
    q = (q or "").lower()
    q = re.sub(r"only provide.*$", "", q).strip()
    return normalize_text(q)


def _alias_set(item: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for grp in item.get("answers", []):
        for alias in (grp if isinstance(grp, list) else [grp]):
            norm = normalize_text(str(alias))
            if norm:
                out.add(norm)
    return out


def _group_set(item: dict[str, Any]) -> list[frozenset[str]]:
    res: list[frozenset[str]] = []
    for grp in item.get("answers", []):
        s = frozenset(normalize_text(str(a)) for a in (grp if isinstance(grp, list) else [grp]) if normalize_text(str(a)))
        if s:
            res.append(s)
    return res


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _token_jaccard(a: str, b: str) -> float:
    stop = {"a", "an", "the", "of", "in", "on", "to", "for", "name", "give", "one", "that", "is", "are", "or", "and", "by", "from", "with", "which", "whose"}
    sa = {t for t in a.split() if t not in stop}
    sb = {t for t in b.split() if t not in stop}
    return _jaccard(sa, sb)


def _group_overlap_ratio(g1: list[frozenset[str]], g2: list[frozenset[str]]) -> tuple[int, int, int]:
    if not g1 or not g2:
        return 0, len(g1), len(g2)
    matched = sum(1 for a in g1 if any(a & b for b in g2))
    return matched, len(g1), len(g2)


def _bootstrap_ci(vals: list[float], n_boot: int = 20000, seed: int = 0) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def _load_split_items() -> dict[str, list[dict[str, Any]]]:
    manifest = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))["splits"]["coverageqa"]
    cov_all = {r["id"]: r for r in _read_jsonl(COVERAGEQA_PATH)}
    covtest = [cov_all[i] for i in manifest["test_unseen"] if i in cov_all]
    dev50 = [cov_all[i] for i in (manifest["dev_touched"] + manifest["val_unseen"]) if i in cov_all]
    newq2_sorted = sorted(_read_jsonl(NEWQ2_PATH), key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    newq2_dev120 = newq2_sorted[:120]
    newq2_rest63 = newq2_sorted[120:]
    shared_prefix = _read_jsonl(SHARED_PREFIX_PATH) if SHARED_PREFIX_PATH.exists() else []
    return {
        "newq2_dev120": newq2_dev120,
        "covtest": covtest,
        "newq2_rest63": newq2_rest63,
        "dev50": dev50,
        "shared_prefix": shared_prefix,
    }


def _find_overlaps(
    name_a: str,
    items_a: list[dict[str, Any]],
    name_b: str,
    items_b: list[dict[str, Any]],
    ans_thresh: float = 0.40,
    q_thresh: float = 0.65,
) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    pre_a = [(r, _clean_question(r.get("question", "")), _alias_set(r), _group_set(r)) for r in items_a]
    pre_b = [(r, _clean_question(r.get("question", "")), _alias_set(r), _group_set(r)) for r in items_b]
    for ra, qa, aa, ga in pre_a:
        for rb, qb, ab, gb in pre_b:
            if name_a == name_b and ra["id"] >= rb["id"]:
                continue
            a_jac = _jaccard(aa, ab)
            q_jac = _token_jaccard(qa, qb)
            exact_q = bool(qa and qb and qa == qb)
            if exact_q or a_jac >= ans_thresh or q_jac >= q_thresh:
                m_cnt, na, nb = _group_overlap_ratio(ga, gb)
                hits.append({
                    "pair": f"{name_a} vs {name_b}",
                    "id_a": ra["id"],
                    "id_b": rb["id"],
                    "question_a": ra.get("question", ""),
                    "question_b": rb.get("question", ""),
                    "exact_q": exact_q,
                    "q_token_jaccard": round(q_jac, 4),
                    "alias_jaccard": round(a_jac, 4),
                    "matched_groups_a": f"{m_cnt}/{na}",
                    "groups_b": nb,
                })
    hits.sort(key=lambda h: (-float(h["exact_q"]), -h["alias_jaccard"], -h["q_token_jaccard"]))
    return hits


def cmd_overlap(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = _load_split_items()
    pairs_to_check = [
        ("newq2_dev120", "covtest"),
        ("newq2_rest63", "newq2_dev120"),
        ("newq2_rest63", "covtest"),
        ("newq2_rest63", "dev50"),
        ("newq2_dev120", "dev50"),
        ("shared_prefix", "covtest"),
        ("shared_prefix", "newq2_rest63"),
        ("shared_prefix", "dev50"),
    ]
    report: dict[str, Any] = {
        "counts": {k: len(v) for k, v in splits.items()},
        "thresholds": {"alias_jaccard": args.ans_thresh, "q_token_jaccard": args.q_thresh},
        "overlaps": {},
    }
    md = [
        "# Contamination & Overlap Audit (Group A2)",
        "",
        "Dataset sizes: " + ", ".join(f"`{k}`={len(v)}" for k, v in splits.items()) + ".",
        f"Flag thresholds: alias Jaccard >= `{args.ans_thresh}`, content-token question Jaccard >= `{args.q_thresh}`, or exact normalized question.",
        "",
    ]
    for a, b in pairs_to_check:
        hits = _find_overlaps(a, splits[a], b, splits[b], ans_thresh=args.ans_thresh, q_thresh=args.q_thresh)
        report["overlaps"][f"{a}_vs_{b}"] = hits
        md.append(f"## {a} vs {b} — {len(hits)} flagged pair(s)")
        md.append("")
        if not hits:
            md.append("No overlapping pairs detected.")
            md.append("")
            continue
        md += [
            "| id_a | id_b | alias_jac | q_jac | groups_a matched | q_a | q_b |",
            "|---|---|---:|---:|---:|---|---|",
        ]
        for h in hits:
            qa = h["question_a"].replace("Only provide the answer without explanation or punctuation.", "").strip()
            qb = h["question_b"].replace("Only provide the answer without explanation or punctuation.", "").strip()
            md.append(
                f"| `{h['id_a']}` | `{h['id_b']}` | {h['alias_jaccard']:.3f} | {h['q_token_jaccard']:.3f} | {h['matched_groups_a']} | {qa} | {qb} |"
            )
        md.append("")

    (out_dir / "contamination_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "contamination_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'contamination_audit.md'} and contamination_audit.json")


def _resolve_bgem3_path(explicit: str | None, offline: bool) -> str:
    if explicit and Path(explicit).exists():
        return explicit
    for root in filter(None, [os.environ.get("MODELS_DIR"), "/workspace/storage-shared/nlp/users/phuctd8/models", "/workspace/storage-shared/models"]):
        cand = Path(root) / "bge-m3"
        if (cand / "config.json").exists():
            return str(cand)
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(BGE_M3_REPO, revision=BGE_M3_REV, local_files_only=True)
    except Exception:
        if offline:
            raise
        return snapshot_download(
            BGE_M3_REPO,
            revision=BGE_M3_REV,
            ignore_patterns=["*.onnx*", "onnx/*", "colbert_linear.pt", "sparse_linear.pt", "imgs/*"],
        )


def _greedy_partition(sim: np.ndarray, thresh: float) -> list[int]:
    heads: list[int] = []
    labels: list[int] = []
    for i in range(sim.shape[0]):
        found = next((cid for cid, h in enumerate(heads) if sim[i, h] >= thresh), None)
        if found is None:
            found = len(heads)
            heads.append(i)
        labels.append(found)
    return labels


def _cc_partition(sim: np.ndarray, thresh: float) -> list[int]:
    n = sim.shape[0]
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] >= thresh:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    roots: dict[int, int] = {}
    out: list[int] = []
    for i in range(n):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots)
        out.append(roots[r])
    return out


def _eval_partitions(
    gold_rows: list[dict[str, Any]],
    pred_parts: list[list[int]],
) -> dict[str, float]:
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    aris, nmis, gold_cnt, pred_cnt = [], [], [], []
    for g, p in zip(gold_rows, pred_parts):
        gp = g["gold_partition"]
        aris.append(float(adjusted_rand_score(gp, p)))
        nmis.append(float(normalized_mutual_info_score(gp, p)))
        gold_cnt.append(len(set(gp)))
        pred_cnt.append(len(set(p)))
    sp = float(spearmanr(gold_cnt, pred_cnt).statistic) if len(set(pred_cnt)) > 1 else 0.0
    pe = float(pearsonr(gold_cnt, pred_cnt).statistic) if len(set(pred_cnt)) > 1 else 0.0
    mae = float(np.mean(np.abs(np.asarray(pred_cnt) - np.asarray(gold_cnt))))
    return {
        "ari": float(np.mean(aris)),
        "nmi": float(np.mean(nmis)),
        "spearman_count": sp,
        "pearson_count": pe,
        "mae_count": mae,
        "mean_pred_distinct": float(np.mean(pred_cnt)),
        "mean_gold_distinct": float(np.mean(gold_cnt)),
    }


def _compute_bgem3_sims(
    humans: list[dict[str, Any]],
    model_path: str,
    device: str,
) -> list[np.ndarray]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path, dtype=torch.float32).eval().to(device)
    all_texts = sorted({(t or "").strip() for r in humans for t in r["generations"]}, key=len)
    vecs: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        for k in range(0, len(all_texts), 32):
            batch = all_texts[k : k + 32]
            enc = tok([t or " " for t in batch], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            emb = torch.nn.functional.normalize(model(**enc).last_hidden_state[:, 0].float(), dim=-1).cpu()
            for t, v in zip(batch, emb):
                vecs[t] = v
    sims: list[np.ndarray] = []
    for r in humans:
        mat = torch.stack([vecs[(t or "").strip()] for t in r["generations"]])
        sims.append((mat @ mat.T).numpy())
    return sims


def cmd_noveltybench(args: argparse.Namespace) -> None:
    import torch

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    humans = {r["id"]: r for r in _read_jsonl(CAL_DIR / "cache" / "humans.jsonl")}
    raw_parts = _read_jsonl(CAL_DIR / "raw_partitions.jsonl")
    ordered_humans = [humans[r["id"]] for r in raw_parts]
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model_path = _resolve_bgem3_path(args.model_path, args.offline)
    sims = _compute_bgem3_sims(ordered_humans, model_path, device)

    thresholds = [float(x) for x in args.thresholds]
    results: dict[str, dict[str, float]] = {}
    for thresh in thresholds:
        results[f"bge_m3_greedy_{thresh:.2f}"] = _eval_partitions(raw_parts, [_greedy_partition(s, thresh) for s in sims])
        results[f"bge_m3_cc_{thresh:.2f}"] = _eval_partitions(raw_parts, [_cc_partition(s, thresh) for s in sims])

    existing_keys = sorted({k for r in raw_parts for k in r.get("partitions", {})})
    for ek in existing_keys:
        subset = [r for r in raw_parts if ek in r.get("partitions", {})]
        res = _eval_partitions(subset, [r["partitions"][ek] for r in subset])
        res["n"] = len(subset)
        results[f"ref_{ek}"] = res

    payload = {"n_prompts": len(raw_parts), "model_path": model_path, "device": device, "results": results}
    (out_dir / "noveltybench_bgem3_ari.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# NoveltyBench Calibration — BGE-M3 Clustering vs Human Partitions (Group A4)",
        "",
        f"- Prompts: `{len(raw_parts)}` × 8 human generations (`results/option_a_calibration/cache/humans.jsonl`)",
        f"- Embedding: `BAAI/bge-m3` (`last_hidden_state[:, 0]`, `max_length=512`, L2-normalized, matching `b200_report.similar`)",
        f"- Device: `{device}`",
        "",
        "| Method | ARI ↑ | NMI ↑ | Spearman(count) ↑ | Pearson(count) ↑ | MAE(count) ↓ | Mean pred / gold |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in results.items():
        marker = " **" if name == "bge_m3_greedy_0.85" else ""
        end = "**" if marker else ""
        md.append(
            f"| {marker.strip()}{name}{end} | {m['ari']:.3f} | {m['nmi']:.3f} | {m['spearman_count']:.3f} | {m['pearson_count']:.3f} | {m['mae_count']:.2f} | {m['mean_pred_distinct']:.2f} / {m['mean_gold_distinct']:.2f} |"
        )
    (out_dir / "noveltybench_bgem3_ari.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'noveltybench_bgem3_ari.md'}")


def _exact_equal_hit_pair(row_a: dict[str, Any], row_b: dict[str, Any]) -> float:
    from math import comb

    def u_val(groups: list[int | None], m: int) -> float:
        hits = [g for g in groups if g is not None]
        h = len(hits)
        if m == 0 or h == 0:
            return 0.0
        counts = collections.Counter(hits)
        return float(sum(1.0 - (comb(h - c, m) / comb(h, m) if h - c >= m else 0.0) for c in counts.values()))

    ha = sum(g is not None for g in row_a["groups"])
    hb = sum(g is not None for g in row_b["groups"])
    m = min(ha, hb)
    return u_val(row_a["groups"], m) - u_val(row_b["groups"], m)


def _diff_cartesian(by_arm: dict[str, dict[str, list[dict[str, Any]]]], a: str, b: str) -> dict[str, float]:
    out = {}
    for q in sorted(set(by_arm[a]) & set(by_arm[b])):
        out[q] = float(np.mean([_exact_equal_hit_pair(x, y) for x in by_arm[a][q] for y in by_arm[b][q]]))
    return out


def _diff_seed_matched(by_arm: dict[str, dict[str, list[dict[str, Any]]]], a: str, b: str) -> dict[str, float]:
    out = {}
    for q in sorted(set(by_arm[a]) & set(by_arm[b])):
        map_a = {r["seed"]: r for r in by_arm[a][q]}
        map_b = {r["seed"]: r for r in by_arm[b][q]}
        common = sorted(set(map_a) & set(map_b))
        if common and len(map_b) > 1 and len(map_a) > 1:
            out[q] = float(np.mean([_exact_equal_hit_pair(map_a[s], map_b[s]) for s in common]))
        else:
            out[q] = float(np.mean([_exact_equal_hit_pair(x, y) for x in by_arm[a][q] for y in by_arm[b][q]]))
    return out


def _expected_table_only(row: dict[str, Any], answers: list[list[str]], category: str | None, k: int = 8) -> dict[str, float] | None:
    opts = row.get("options") or {}
    said = opts.get("said") or []
    w_raw = opts.get("w") or []
    if row.get("kind") == "decided" or not said or not w_raw or len(said) != len(w_raw):
        return None
    w = np.asarray(w_raw, dtype=np.float64)
    if w.sum() <= 0:
        return None
    w = w / w.sum()
    grp_probs: dict[int, float] = collections.defaultdict(float)
    acc = 0.0
    for text, p in zip(said, w):
        g = match_coverageqa_group(str(text), answers, category) if str(text).strip() else None
        if g is not None:
            acc += float(p)
            grp_probs[g] += float(p)
    exp_groups = float(sum(1.0 - (1.0 - pg) ** k for pg in grp_probs.values()))
    n_gold = max(1, len(answers))
    return {"acc": 100.0 * acc, "groups": exp_groups, "recall": 100.0 * exp_groups / n_gold}


def _row_acc_rec_grp(r: dict[str, Any]) -> tuple[float, float, float]:
    g = r["groups"]
    acc = 100.0 * sum(x is not None for x in g) / max(1, len(g))
    n_grp = float(len({x for x in g if x is not None}))
    rec = 100.0 * n_grp / max(1, int(r.get("gold_count") or 1))
    return acc, rec, n_grp


def _group_cells(rows: list[dict[str, Any]], model: str, data: str) -> dict[str, dict[str, list[dict[str, Any]]]]:
    dedup: dict[tuple[str, int, str], dict[str, Any]] = {}
    for r in rows:
        if r.get("model") == model and r.get("data") == data:
            dedup[(r["arm"], int(r["seed"]), r["id"])] = r
    by_arm: dict[str, dict[str, list[dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in dedup.values():
        by_arm[r["arm"]][r["id"]].append(r)
    return by_arm


def _mean_metrics(by_arm: dict[str, dict[str, list[dict[str, Any]]]], arm: str, exclude: set[str]) -> tuple[float, float, float]:
    accs, recs, grps = [], [], []
    for qid, qrows in by_arm.get(arm, {}).items():
        if qid in exclude:
            continue
        vals = [_row_acc_rec_grp(r) for r in qrows]
        accs.append(float(np.mean([v[0] for v in vals])))
        recs.append(float(np.mean([v[1] for v in vals])))
        grps.append(float(np.mean([v[2] for v in vals])))
    if not accs:
        return float("nan"), float("nan"), float("nan")
    return float(np.mean(accs)), float(np.mean(recs)), float(np.mean(grps))


def cmd_merged_audit(args: argparse.Namespace) -> None:
    merged = Path(args.merged)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cells_path = merged / "cells_slim.jsonl.gz"
    if not cells_path.exists():
        cells_path = merged / "cells.jsonl"
    rows = _read_jsonl(cells_path)
    cov_items = {r["id"]: r for r in _read_jsonl(COVERAGEQA_PATH)}
    short_items = {r["id"]: r for r in _read_jsonl(ROOT / "data" / "short_answer_suite.jsonl")} if (ROOT / "data" / "short_answer_suite.jsonl").exists() else {}

    summary: dict[str, Any] = {"a1_table_only": {}, "a2_equal_hit_audit": {}, "a2_contamination_sensitivity": {}, "a3_hot_stratified": {}, "a3_kind_routing": {}, "a3_cost_tokens": {}, "a3_false_negatives": {}}
    md: list[str] = ["# Group A Merged Audit Report (A1, A2, A3)", ""]

    # A1: Table-only vs OpenFirst full
    md += ["## A1. Table-only (2-pass greedy from saved `options`) vs OpenFirst full", "", "| Model | Questions (non-decided) | Full Acc | Table Acc | ΔAcc (Full−Table) [95% CI] | Full #Ans | Table #Ans | Δ#Ans [95% CI] | ΔR@8 [95% CI] |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in ALL_MODELS:
        by_arm = _group_cells(rows, m, "covtest")
        if "openfirst" not in by_arm:
            continue
        d_acc, d_grp, d_rec, f_acc, t_acc, f_grp, t_grp = [], [], [], [], [], [], []
        n_decided = 0
        for qid, qrows in sorted(by_arm["openfirst"].items()):
            item = cov_items.get(qid)
            if item is None:
                continue
            row0 = qrows[0]
            tbl = _expected_table_only(row0, item["answers"], item.get("category"))
            if tbl is None:
                n_decided += 1
                fa, fr, fg = zip(*[_row_acc_rec_grp(r) for r in qrows])
                tbl = {"acc": float(np.mean(fa)), "recall": float(np.mean(fr)), "groups": float(np.mean(fg))}
            vals = [_row_acc_rec_grp(r) for r in qrows]
            fa_m, fr_m, fg_m = (float(np.mean([v[i] for v in vals])) for i in range(3))
            f_acc.append(fa_m); t_acc.append(tbl["acc"])
            f_grp.append(fg_m); t_grp.append(tbl["groups"])
            d_acc.append(fa_m - tbl["acc"]); d_grp.append(fg_m - tbl["groups"]); d_rec.append(fr_m - tbl["recall"])
        ci_acc, ci_grp, ci_rec = _bootstrap_ci(d_acc), _bootstrap_ci(d_grp), _bootstrap_ci(d_rec)
        summary["a1_table_only"][m] = {"n_questions": len(d_acc), "n_decided": n_decided, "full_acc": float(np.mean(f_acc)), "table_acc": float(np.mean(t_acc)), "diff_acc": ci_acc, "full_groups": float(np.mean(f_grp)), "table_groups": float(np.mean(t_grp)), "diff_groups": ci_grp, "diff_recall": ci_rec}
        md.append(f"| `{m}` | {len(d_acc)} ({len(d_acc)-n_decided}) | {np.mean(f_acc):.2f} | {np.mean(t_acc):.2f} | {ci_acc[0]:+.2f} [{ci_acc[1]:+.2f}; {ci_acc[2]:+.2f}] | {np.mean(f_grp):.2f} | {np.mean(t_grp):.2f} | {ci_grp[0]:+.2f} [{ci_grp[1]:+.2f}; {ci_grp[2]:+.2f}] | {ci_rec[0]:+.2f} [{ci_rec[1]:+.2f}; {ci_rec[2]:+.2f}] |")
    md.append("")

    # A2a: Seed-matched equal-hit vs Cartesian
    md += ["## A2a. Seed-matched Equal-Hit vs Cartesian `final_report.diff`", "", "| Model | Comparison (OpenFirst − arm) | Seed-matched [95% CI] | Cartesian [95% CI] | Δ(mean) |", "|---|---|---:|---:|---:|"]
    for m in ALL_MODELS:
        by_arm = _group_cells(rows, m, "covtest")
        if "openfirst" not in by_arm:
            continue
        summary["a2_equal_hit_audit"][m] = {}
        for rival in RIVALS:
            if rival not in by_arm or rival == "srd":
                continue
            sm = _diff_seed_matched(by_arm, "openfirst", rival)
            ct = _diff_cartesian(by_arm, "openfirst", rival)
            ci_sm = _bootstrap_ci([sm[q] for q in sorted(sm)])
            ci_ct = _bootstrap_ci([ct[q] for q in sorted(ct)])
            delta = ci_sm[0] - ci_ct[0]
            summary["a2_equal_hit_audit"][m][rival] = {"seed_matched": ci_sm, "cartesian": ci_ct, "delta_mean": delta}
            md.append(f"| `{m}` | `{rival}` | {ci_sm[0]:+.3f} [{ci_sm[1]:+.3f}; {ci_sm[2]:+.3f}] | {ci_ct[0]:+.3f} [{ci_ct[1]:+.3f}; {ci_ct[2]:+.3f}] | {delta:+.4f} |")
    md.append("")

    # A2b: Contamination sensitivity excluding covqa_016 and NEAR
    md += ["## A2b. CoverageQA Test Sensitivity (excluding `covqa_016` and `NEAR`)", "", "| Model | Arm | All (Acc / R@8 / #Ans) | Excl. `covqa_016` | Excl. `NEAR` |", "|---|---|---|---|---|"]
    for m in ALL_MODELS:
        by_arm = _group_cells(rows, m, "covtest")
        if "openfirst" not in by_arm:
            continue
        summary["a2_contamination_sensitivity"][m] = {}
        for arm in ("openfirst", "det_post", "daedal", "egi_paper", "tlc_off32"):
            if arm not in by_arm:
                continue
            m_all = _mean_metrics(by_arm, arm, set())
            m_016 = _mean_metrics(by_arm, arm, {"covqa_016"})
            m_near = _mean_metrics(by_arm, arm, NEAR_IDS)
            summary["a2_contamination_sensitivity"][m][arm] = {"all": m_all, "excl_016": m_016, "excl_near": m_near}
            md.append(f"| `{m}` | `{arm}` | {m_all[0]:.2f} / {m_all[1]:.2f} / {m_all[2]:.2f} | {m_016[0]:.2f} / {m_016[1]:.2f} / {m_016[2]:.2f} | {m_near[0]:.2f} / {m_near[1]:.2f} / {m_near[2]:.2f} |")
    md.append("")

    # A3a: hot0..hot3 stratified by answer length (1-token vs >=2-token)
    md += ["## A3a. `hot0..hot3` Stratified by Reference Draft Length (1-word vs >=2-word)", "", "| Model | Position | Stratum | n_q | ΔAcc vs `lead` | Δ#Ans vs `lead` |", "|---|---|---|---:|---:|---:|"]
    for m in TWO_MODELS:
        by_arm = _group_cells(rows, m, "covtest")
        if "lead" not in by_arm:
            continue
        lead_len: dict[str, str] = {}
        for qid, qrows in by_arm["lead"].items():
            words = [len((t or "").strip().split()) for r in qrows for t in r.get("texts", [])]
            lead_len[qid] = "1_word" if (words and float(np.median(words)) <= 1.0) else "multi_word"
        summary["a3_hot_stratified"][m] = {}
        for arm in ("hot0", "hot1", "hot2", "hot3"):
            if arm not in by_arm:
                continue
            for stratum in ("1_word", "multi_word"):
                da, dg = [], []
                for qid in sorted(set(by_arm[arm]) & set(by_arm["lead"])):
                    if lead_len.get(qid) != stratum:
                        continue
                    v_arm = [_row_acc_rec_grp(r) for r in by_arm[arm][qid]]
                    seeds = {int(r["seed"]) for r in by_arm[arm][qid]}
                    v_lead = [_row_acc_rec_grp(r) for r in by_arm["lead"][qid] if int(r["seed"]) in seeds]
                    if not v_lead:
                        v_lead = [_row_acc_rec_grp(r) for r in by_arm["lead"][qid]]
                    da.append(float(np.mean([v[0] for v in v_arm])) - float(np.mean([v[0] for v in v_lead])))
                    dg.append(float(np.mean([v[2] for v in v_arm])) - float(np.mean([v[2] for v in v_lead])))
                if da:
                    ca, cg = _bootstrap_ci(da), _bootstrap_ci(dg)
                    summary["a3_hot_stratified"][m][f"{arm}_{stratum}"] = {"n_q": len(da), "diff_acc": ca, "diff_groups": cg}
                    md.append(f"| `{m}` | `{arm}` | {stratum} | {len(da)} | {ca[0]:+.2f} [{ca[1]:+.2f}; {ca[2]:+.2f}] | {cg[0]:+.2f} [{cg[1]:+.2f}; {cg[2]:+.2f}] |")
    md.append("")

    # A3b: Routing kind distribution
    md += ["## A3b. OpenFirst Routing (`kind`: closed / open / decided)", "", "| Model | Dataset | n_cells | closed (%) | open (%) | decided (%) |", "|---|---|---:|---:|---:|---:|"]
    for m in ALL_MODELS:
        for data in ("covtest", "inftest"):
            kinds = [r.get("kind") for r in rows if r.get("model") == m and r.get("data") == data and r.get("arm") == "openfirst" and r.get("kind")]
            if not kinds:
                continue
            cnt = collections.Counter(kinds)
            n = len(kinds)
            summary["a3_kind_routing"][f"{m}_{data}"] = {"n": n, **{k: cnt.get(k, 0) / n for k in ("closed", "open", "decided")}}
            md.append(f"| `{m}` | `{data}` | {n} | {100*cnt['closed']/n:.1f} | {100*cnt['open']/n:.1f} | {100*cnt['decided']/n:.1f} |")
    md.append("")

    # A3c: Cost tokens summary
    md += ["## A3c. Compute Cost (Mean Calls / Sequences / Input Tokens per Question)", "", "| Model | Dataset | Arm | Calls | Sequences | Input Tokens |", "|---|---|---|---:|---:|---:|"]
    for m in TWO_MODELS:
        for data in ("covtest", "inftest"):
            for arm in ("openfirst", "det_post", "egi_paper", "tlc_off32", "daedal", "tct", "taps", "eoser", "srd"):
                costs = [r["cost"] for r in rows if r.get("model") == m and r.get("data") == data and r.get("arm") == arm and isinstance(r.get("cost"), dict)]
                if not costs:
                    continue
                mc = float(np.mean([c.get("calls", 0) for c in costs]))
                ms = float(np.mean([c.get("sequences", 0) for c in costs]))
                mt = float(np.mean([c.get("tokens", 0) for c in costs]))
                summary["a3_cost_tokens"][f"{m}_{data}_{arm}"] = {"calls": mc, "sequences": ms, "tokens": mt}
                md.append(f"| `{m}` | `{data}` | `{arm}` | {mc:.1f} | {ms:.1f} | {mt:,.0f} |")
    md.append("")

    # A3d: Self-check false negatives (correct options with lowest negative odds)
    md += ["## A3d. Top Self-Check False Negatives on CoverageQA Test", "", "| Model | id | Question | Candidate (`said`) | p_raw | s (log-odds) |", "|---|---|---|---|---:|---:|"]
    for m in ALL_MODELS:
        fns: list[tuple[float, str, str, str, float]] = []
        seen_q: set[str] = set()
        for r in rows:
            if r.get("model") != m or r.get("data") != "covtest" or r.get("arm") != "openfirst" or r["id"] in seen_q:
                continue
            opts = r.get("options") or {}
            said, ps, odds = opts.get("said") or [], opts.get("p") or [], opts.get("odds") or []
            item = cov_items.get(r["id"])
            if not item or not odds or len(said) != len(odds):
                continue
            seen_q.add(r["id"])
            for txt, p_val, s_val in zip(said, ps, odds):
                if s_val < 0 and match_coverageqa_group(str(txt), item["answers"], item.get("category")) is not None:
                    fns.append((float(s_val), r["id"], item["question"], str(txt).strip(), float(p_val)))
        fns.sort(key=lambda x: x[0])
        summary["a3_false_negatives"][m] = [{"id": x[1], "said": x[3], "p": x[4], "s": x[0]} for x in fns[:8]]
        for s_val, qid, qtxt, cand, p_val in fns[:5]:
            short_q = qtxt.replace("Only provide the answer without explanation or punctuation.", "").strip()[:70]
            md.append(f"| `{m}` | `{qid}` | {short_q} | `{cand}` | {p_val:.3f} | {s_val:+.2f} |")
    md.append("")

    # Short suite quick check (e.g. 15 x 8)
    if short_items:
        bad_short = [r for r in rows if r.get("data") == "short" and r.get("arm") == "openfirst"]
        if bad_short:
            from src.metrics.short_answer import evaluate_short_answer_compliance
            md += ["## A3e. Short Suite Lowest-Compliance Prompts (`openfirst`)", "", "| Model | id | Category | Compliance | Example drafts |", "|---|---|---|---:|---|"]
            for m in TWO_MODELS:
                by_q: dict[str, list[tuple[bool, str]]] = collections.defaultdict(list)
                for r in bad_short:
                    if r.get("model") != m or r["id"] not in short_items:
                        continue
                    for t in r.get("texts", []):
                        by_q[r["id"]].append((bool(evaluate_short_answer_compliance(t or "", short_items[r["id"]])["compliant"]), (t or "").strip()[:30]))
                ranked = sorted(by_q.items(), key=lambda kv: np.mean([x[0] for x in kv[1]]))[:3]
                for qid, vals in ranked:
                    md.append(f"| `{m}` | `{qid}` | `{short_items[qid].get('category', '')}` | {100*np.mean([x[0] for x in vals]):.1f}% | {', '.join(sorted({x[1] for x in vals})[:4])} |")
            md.append("")

    (out_dir / "group_a_merged_audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "group_a_merged_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'group_a_merged_audit.md'}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Group A audit & calibration tools for OpenFirst")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ov = sub.add_parser("overlap", help="Check dataset contamination across splits (0 GPU)")
    p_ov.add_argument("--out", required=True)
    p_ov.add_argument("--ans-thresh", type=float, default=0.40)
    p_ov.add_argument("--q-thresh", type=float, default=0.65)
    p_ov.set_defaults(func=cmd_overlap)

    p_nb = sub.add_parser("noveltybench", help="Calibrate BGE-M3 clustering vs NoveltyBench human partitions")
    p_nb.add_argument("--out", required=True)
    p_nb.add_argument("--model-path", default=None)
    p_nb.add_argument("--device", default=None)
    p_nb.add_argument("--offline", action="store_true")
    p_nb.add_argument("--thresholds", nargs="+", type=float, default=[0.75, 0.80, 0.85, 0.90])
    p_nb.set_defaults(func=cmd_noveltybench)

    p_ma = sub.add_parser("merged_audit", help="Run A1/A2/A3 audits on coauthor's merged/ folder")
    p_ma.add_argument("--merged", required=True)
    p_ma.add_argument("--out", required=True)
    p_ma.set_defaults(func=cmd_merged_audit)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
