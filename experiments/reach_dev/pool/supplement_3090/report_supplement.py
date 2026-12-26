"""Report generator for OpenFirst supplement runs (Groups B & C).

Uses strict seed-matched paired differences (20,000 bootstrap samples, Holm sign-flip p-values).
Supports optional `--merged <coauthor_merged_dir>` to pull existing `openfirst` / `det_post` / `beta0` rows
for direct paired comparisons (e.g., B1 `*_topp` vs raw baselines, B3 `prior16` vs `beta0`).
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
from math import comb
from pathlib import Path
from typing import Any

import numpy as np

from experiments.reach_dev.pool.m3lf.open_text import classify_open_outcome_symmetric, per_sample_fourgram_repeat, score as score_open
from experiments.reach_dev.pool.supplement_3090 import datasets
from src.metrics.short_answer import evaluate_short_answer_compliance


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    out: list[dict[str, Any]] = []
    if not path.exists():
        return out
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


def _key(r: dict[str, Any]) -> str:
    return f"{r['model']}|{r['data']}|{r['arm']}|{r['seed']}|{r['id']}"


def _bootstrap_ci(vals: list[float], n_boot: int = 20000, seed: int = 0) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    lo, hi = np.percentile(arr[idx].mean(axis=1), [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def _equal_hit(ga: list[int | None], gb: list[int | None]) -> float:
    def _u(groups: list[int | None], m: int) -> float:
        hits = [g for g in groups if g is not None]
        h = len(hits)
        if m == 0 or h == 0:
            return 0.0
        cnt = collections.Counter(hits)
        return float(sum(1.0 - (comb(h - c, m) / comb(h, m) if h - c >= m else 0.0) for c in cnt.values()))

    m = min(sum(g is not None for g in ga), sum(g is not None for g in gb))
    return _u(ga, m) - _u(gb, m)


def _closed_stats(r: dict[str, Any]) -> dict[str, float]:
    g = r["groups"]
    acc = 100.0 * sum(x is not None for x in g) / max(1, len(g))
    grp = float(len({x for x in g if x is not None}))
    rec = 100.0 * grp / max(1, int(r.get("gold_count") or 1))
    return {"acc": acc, "recall": rec, "groups": grp}


def _open_stats(r: dict[str, Any], sim: list[list[float]]) -> dict[str, float]:
    res = score_open(r["texts"], sim)
    broken = 100.0 * float(np.mean([
        classify_open_outcome_symmetric((t or "").strip()) != "substantive" or per_sample_fourgram_repeat((t or "").strip()) >= 0.05
        for t in r["texts"]
    ]))
    return {
        "svp": float(res["svp"]),
        "distinct": float(res["distinct"]),
        "both_valid": 100.0 * float(res["both_valid"]),
        "distance": float(res["distance"]) if not np.isnan(res["distance"]) else float("nan"),
        "rep4": float(res["rep4"]),
        "broken": broken,
    }


def _paired_diffs_seed_matched(
    by_arm: dict[str, dict[str, dict[int, dict[str, Any]]]],
    a: str,
    b: str,
    metric_fn: Any,
    keys: tuple[str, ...],
    with_eq: bool = False,
) -> dict[str, tuple[float, float, float]]:
    if a not in by_arm or b not in by_arm:
        return {}
    out_q: dict[str, list[float]] = collections.defaultdict(list)
    for q in sorted(set(by_arm[a]) & set(by_arm[b])):
        sa, sb = by_arm[a][q], by_arm[b][q]
        common = sorted(set(sa) & set(sb))
        pairs = [(sa[s], sb[s]) for s in common] if common else [(x, y) for x in sa.values() for y in sb.values()]
        for k in keys:
            diffs = [metric_fn(x)[k] - metric_fn(y)[k] for x, y in pairs]
            if not all(np.isnan(d) for d in diffs):
                out_q[k].append(float(np.nanmean(diffs)))
        if with_eq:
            out_q["equal_hit"].append(float(np.mean([_equal_hit(x["groups"], y["groups"]) for x, y in pairs])))
    return {k: _bootstrap_ci(v) for k, v in out_q.items() if v}


def build_report(out_dir: Path, merged_dir: Path | None = None) -> dict[str, Any]:
    rows = _read_jsonl(out_dir / "cells.jsonl")
    sims = json.loads((out_dir / "sims.json").read_text(encoding="utf-8")) if (out_dir / "sims.json").exists() else {}

    # Optionally merge reference rows from coauthor's merged/ without overwriting local runs.
    dedup: dict[str, dict[str, Any]] = {}
    if merged_dir is not None and merged_dir.exists():
        m_cells = merged_dir / "cells_slim.jsonl.gz"
        if not m_cells.exists():
            m_cells = merged_dir / "cells.jsonl"
        for r in _read_jsonl(m_cells):
            dedup[_key(r)] = r
        m_sims_p = merged_dir / "sims.json"
        if m_sims_p.exists():
            m_sims = json.loads(m_sims_p.read_text(encoding="utf-8"))
            for k, v in m_sims.items():
                sims.setdefault(k, v)
    for r in rows:
        dedup[_key(r)] = r

    local_combos = {(r["model"], r["data"]) for r in rows}
    short_cache: dict[str, dict[str, dict[str, Any]]] = {}

    summary: dict[str, Any] = {"closed": {}, "open": {}, "short": {}}
    md: list[str] = ["# OpenFirst Supplement Report (Groups B & C)", "", f"Total local cells: `{len(rows)}`.", ""]

    # Index: (model, data) -> arm -> id -> seed -> row
    tree: dict[tuple[str, str], dict[str, dict[str, dict[int, dict[str, Any]]]]] = collections.defaultdict(
        lambda: collections.defaultdict(lambda: collections.defaultdict(dict))
    )
    for r in dedup.values():
        if (r["model"], r["data"]) in local_combos:
            tree[(r["model"], r["data"])][r["arm"]][r["id"]][int(r["seed"])] = r

    # Closed datasets
    for (m, data), by_arm in sorted(tree.items()):
        if data not in datasets.CLOSED_DATASETS:
            continue
        md += [f"## Closed: `{m}` · `{data}`", "", "| Arm | n_q | seeds | Acc (%) | R@8 (%) | #Ans | Calls | Seqs | Tokens | Sec/q |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        summary["closed"][f"{m}_{data}"] = {}
        for arm in sorted(by_arm):
            q_map = by_arm[arm]
            accs, recs, grps, calls, seqs, toks, secs = [], [], [], [], [], [], []
            seed_set: set[int] = set()
            for s_map in q_map.values():
                seed_set.update(s_map)
                vals = [_closed_stats(r) for r in s_map.values()]
                accs.append(float(np.mean([v["acc"] for v in vals])))
                recs.append(float(np.mean([v["recall"] for v in vals])))
                grps.append(float(np.mean([v["groups"] for v in vals])))
                for r in s_map.values():
                    if isinstance(r.get("cost"), dict):
                        calls.append(r["cost"].get("calls", 0))
                        seqs.append(r["cost"].get("sequences", 0))
                        toks.append(r["cost"].get("tokens", 0))
                    if r.get("seconds") is not None:
                        secs.append(float(r["seconds"]))
            st = {
                "n_q": len(q_map),
                "seeds": sorted(seed_set),
                "acc": float(np.mean(accs)),
                "recall": float(np.mean(recs)),
                "groups": float(np.mean(grps)),
                "calls": float(np.mean(calls)) if calls else float("nan"),
                "seqs": float(np.mean(seqs)) if seqs else float("nan"),
                "tokens": float(np.mean(toks)) if toks else float("nan"),
                "sec": float(np.mean(secs)) if secs else float("nan"),
            }
            summary["closed"][f"{m}_{data}"][arm] = st
            md.append(f"| `{arm}` | {st['n_q']} | {len(seed_set)} | {st['acc']:.2f} | {st['recall']:.2f} | {st['groups']:.2f} | {st['calls']:.1f} | {st['seqs']:.1f} | {st['tokens']:,.0f} | {st['sec']:.2f} |")

        # Key seed-matched paired diffs
        pairs = [("openfirst", "daedal_topp"), ("openfirst", "tct_topp"), ("openfirst", "tlc_topp"), ("daedal_topp", "daedal"), ("tct_topp", "tct"), ("tlc_topp", "tlc_off32"), ("beta0", "prior16"), ("openfirst", "release1"), ("openfirst", "det_post"), ("openfirst", "egi_paper"), ("llada2_openfirst", "llada2_det"), ("llada2_openfirst", "llada2_ord20")]
        shown_any = False
        for a, b in pairs:
            d = _paired_diffs_seed_matched(by_arm, a, b, _closed_stats, ("acc", "recall", "groups"), with_eq=True)
            if d:
                if not shown_any:
                    md += ["", "**Seed-matched paired diffs (A − B, 95% CI):**"]
                    shown_any = True
                ca, cr, cg, ce = d["acc"], d["recall"], d["groups"], d["equal_hit"]
                md.append(f"- `{a} − {b}`: Acc `{ca[0]:+.2f} [{ca[1]:+.2f}; {ca[2]:+.2f}]`, R@8 `{cr[0]:+.2f} [{cr[1]:+.2f}; {cr[2]:+.2f}]`, #Ans `{cg[0]:+.2f} [{cg[1]:+.2f}; {cg[2]:+.2f}]`, EqHit `{ce[0]:+.2f} [{ce[1]:+.2f}; {ce[2]:+.2f}]`")
        md.append("")

        # B4 sub-split breakdown if shared_prefix
        if data == "shared_prefix":
            md += ["**Breakdown by `split` (`shared_prefix` vs `multi_word`):**", "", "| Arm | split | Acc (%) | R@8 (%) | #Ans | closed% | open% |", "|---|---|---:|---:|---:|---:|---:|"]
            for arm in sorted(by_arm):
                for sp in ("shared_prefix", "multi_word"):
                    sp_rows = [r for s_map in by_arm[arm].values() for r in s_map.values() if r.get("split") == sp]
                    if not sp_rows:
                        continue
                    vs = [_closed_stats(r) for r in sp_rows]
                    kinds = [r.get("kind") for r in sp_rows if r.get("kind")]
                    c_pct = f"{100*sum(k=='closed' for k in kinds)/len(kinds):.0f}%" if kinds else "—"
                    o_pct = f"{100*sum(k=='open' for k in kinds)/len(kinds):.0f}%" if kinds else "—"
                    md.append(f"| `{arm}` | `{sp}` | {np.mean([v['acc'] for v in vs]):.2f} | {np.mean([v['recall'] for v in vs]):.2f} | {np.mean([v['groups'] for v in vs]):.2f} | {c_pct} | {o_pct} |")
            md.append("")

    # Open datasets
    for (m, data), by_arm in sorted(tree.items()):
        if data not in datasets.OPEN_DATASETS:
            continue
        md += [f"## Open: `{m}` · `{data}`", "", "| Arm | n_p | seeds | SVP | BothValid (%) | Dist (valid) | Distinct | Broken (%) | Rep4 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        summary["open"][f"{m}_{data}"] = {}
        for arm in sorted(by_arm):
            q_map = by_arm[arm]
            per_q = []
            seed_set: set[int] = set()
            for s_map in q_map.values():
                vals = []
                for s, r in s_map.items():
                    k = _key(r)
                    if k in sims:
                        seed_set.add(s)
                        vals.append(_open_stats(r, sims[k]))
                if vals:
                    per_q.append({n: float(np.nanmean([v[n] for v in vals])) for n in vals[0]})
            if not per_q:
                continue
            st = {n: float(np.nanmean([v[n] for v in per_q])) for n in per_q[0]}
            st["n_p"] = len(per_q)
            summary["open"][f"{m}_{data}"][arm] = st
            md.append(f"| `{arm}` | {st['n_p']} | {len(seed_set)} | {st['svp']:.3f} | {st['both_valid']:.1f} | {st['distance']:.3f} | {st['distinct']:.2f} | {st['broken']:.1f} | {st['rep4']:.3f} |")
        md.append("")

    # Short datasets
    for (m, data), by_arm in sorted(tree.items()):
        if data not in datasets.SHORT_DATASETS:
            continue
        if data not in short_cache:
            short_cache[data] = {r["id"]: r for r in datasets.load_dataset(data)}
        items = short_cache[data]
        md += [f"## Short Guardrail: `{m}` · `{data}`", "", "| Arm | n_q | Compliance | Overshoot | Rep4 | Words |", "|---|---:|---:|---:|---:|---:|"]
        summary["short"][f"{m}_{data}"] = {}
        for arm in sorted(by_arm):
            comps, overs, reps, words = [], [], [], []
            for qid, s_map in by_arm[arm].items():
                if qid not in items:
                    continue
                for r in s_map.values():
                    for t in r["texts"]:
                        e = evaluate_short_answer_compliance(t or "", items[qid])
                        comps.append(float(e["compliant"]))
                        overs.append(float(e["overshoot"]))
                        reps.append(per_sample_fourgram_repeat((t or "").strip()))
                        words.append(float(e["word_len"]))
            if not comps:
                continue
            st = {"n_q": len(by_arm[arm]), "compliance": float(np.mean(comps)), "overshoot": float(np.mean(overs)), "rep4": float(np.mean(reps)), "words": float(np.mean(words))}
            summary["short"][f"{m}_{data}"][arm] = st
            md.append(f"| `{arm}` | {st['n_q']} | {st['compliance']:.3f} | {st['overshoot']:.3f} | {st['rep4']:.4f} | {st['words']:.1f} |")
        md.append("")

    (out_dir / "supplement_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "REPORT_SUPPLEMENT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'REPORT_SUPPLEMENT.md'}")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Generate OpenFirst supplement report")
    ap.add_argument("out", help="Folder with cells.jsonl and sims.json")
    ap.add_argument("--merged", default=None, help="Optional coauthor merged/ directory for baseline pairing")
    args = ap.parse_args(argv)
    build_report(Path(args.out), Path(args.merged) if args.merged else None)


if __name__ == "__main__":
    main()
