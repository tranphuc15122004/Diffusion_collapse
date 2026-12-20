#!/usr/bin/env python3
"""Score the tail-admission test against the rules in docs/current/PHASE_B_METHOD.md section 8.

    python scripts/analyze_tail.py --embedder <BGE-M3 path or id> [--ppl-json cpsc/tail eval json]

Per model, with `persist` = admit tail tokens that were in the top-k at two consecutive steps:
  1  matched-substantive VS_0.5 (same m >= 4, >= 15 questions): persist beats entropy_l0 (head only) by >= 0.25, CI above 0
  2  persist beats BOTH topk (same k, no history) and random (same tail mass, no information) by >= 0.15, CI above 0
  3  persist: foreign-script share <= 0.01, truncation <= 0.15, 4-gram repeat <= 0.025
  4  corpus perplexity <= 1.15 x entropy_l0 (only if a perplexity file is given; otherwise a pass is INCOMPLETE)
PASS needs 1-3 on both models. FUTILE (history adds nothing) if persist-minus-topk has its CI upper bound below 0.15 on both.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_cpsc as A
from src.metrics.diversity import BGEEmbedder, vendi_score

FAMILIES = ("dream", "llada")
MIN_VS_OVER_HEAD, MIN_VS_OVER_CONTROLS, MAX_PPL_RATIO = 0.25, 0.15, 1.15


def arm_dirs(root: Path, family: str) -> dict[str, Path]:
    return {
        "persist": root / "phase_b_tail" / f"tail_{family}_persist",
        "topk": root / "phase_b_tail" / f"tail_{family}_topk",
        "random": root / "phase_b_tail" / f"tail_{family}_random",
        "head_only": root / "phase_b_cpsc" / f"cpsc_{family}_entropy_l0",
        "raw_t1": root / "phase_b_stop_exact" / f"se_{family}_entropy_t1",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--embedder", default="BAAI/bge-m3")
    parser.add_argument("--device", default=None)
    parser.add_argument("--ppl-json", type=Path, default=None)
    args = parser.parse_args()

    ppl = {}
    if args.ppl_json:
        for run in json.loads(args.ppl_json.read_text())["runs"]:
            ppl[run["run_name"]] = run["infinity_chat"]["corpus_geomean_ppl"]["mean"]
    embedder = BGEEmbedder(args.embedder, device=args.device)

    verdicts, futile = {}, {}
    for family in FAMILIES:
        data = {name: A.load_arm(path, embedder) for name, path in arm_dirs(args.results_root, family).items()}
        print(f"\n== {family}")
        print(f"  {'arm':10s} {'trunc':>6s} {'len':>6s} {'rep4':>6s} {'foreign':>8s} {'subst':>6s} {'VS_all':>7s}")
        rows = {}
        for name, per in data.items():
            m = lambda key: float(np.mean([v[key] for v in per.values()]))
            rows[name] = {k: m(k) for k in ("trunc", "length", "rep4", "foreign")}
            subst = float(np.mean([len(v["substantive"]) / len(v["vec"]) for v in per.values()]))
            vs_all = float(np.mean([vendi_score(v["vec"], q=0.5) for v in per.values()]))
            print(f"  {name:10s} {rows[name]['trunc']:6.3f} {rows[name]['length']:6.1f} {rows[name]['rep4']:6.3f} "
                  f"{rows[name]['foreign']:8.3f} {subst:6.3f} {vs_all:7.3f}")

        checks = {}
        for other, floor in (("head_only", MIN_VS_OVER_HEAD), ("topk", MIN_VS_OVER_CONTROLS), ("random", MIN_VS_OVER_CONTROLS), ("raw_t1", None)):
            t = A.matched_contrast(data["persist"], data[other])
            shown = "no matched question" if t["n"] == 0 else f"{t['diff_mean']:+.3f} [{t['diff_ci_low']:+.3f},{t['diff_ci_high']:+.3f}] n={t['n']}"
            if floor is not None:
                checks[f"vs_{other}"] = bool(t["n"] >= A.MIN_QUESTIONS and t["diff_ci_low"] > 0 and t["diff_mean"] >= floor)
                print(f"  persist - {other:9s} {shown} -> {'ok' if checks[f'vs_{other}'] else 'fail'}")
            else:
                print(f"  persist - {other:9s} {shown} (information only)")
            if other == "topk":
                futile[family] = bool(t["n"] >= A.MIN_QUESTIONS and t["diff_ci_high"] < MIN_VS_OVER_CONTROLS)
        r = rows["persist"]
        checks["foreign"], checks["trunc"], checks["rep4"] = r["foreign"] <= A.MAX_FOREIGN, r["trunc"] <= A.MAX_TRUNC, r["rep4"] <= A.MAX_REP4
        base, mine = ppl.get(f"cpsc_{family}_entropy_l0"), ppl.get(f"tail_{family}_persist")
        if base and mine:
            checks["ppl"] = bool(mine <= MAX_PPL_RATIO * base)
        failed = [k for k, ok in checks.items() if not ok]
        verdicts[family] = "fail" if failed else ("pass" if "ppl" in checks else "incomplete")
        print(f"  {family}: {verdicts[family].upper()}" + (f" (failed: {', '.join(failed)})" if failed else ""))

    overall = "PASS" if all(v == "pass" for v in verdicts.values()) else (
        "INCOMPLETE" if all(v in ("pass", "incomplete") for v in verdicts.values()) else "FAIL")
    note = " | history adds nothing over top-k on both models" if all(futile.values()) else ""
    print(f"\nTail admission test: {overall}{note}")
    out = args.results_root / "phase_b_tail" / "tail_verdict.json"
    out.write_text(json.dumps({"verdict": overall, "per_model": verdicts, "history_futile": futile}, indent=2))


if __name__ == "__main__":
    main()
