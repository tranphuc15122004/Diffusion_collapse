#!/usr/bin/env python3
"""Score the CPSC generation test against the rules written in docs/current/PHASE_B_THEME_COUNCIL.md section 8.

    python scripts/analyze_cpsc.py --results-dir results/phase_b_cpsc --embedder <BGE-M3 path or id> \
        [--ppl-json results/phase_b_cpsc/cpsc_eval.json]

PASS needs one same strength in {0.3, 0.5} satisfying, on BOTH models:
  1  VS_0.5 on matched substantive answers (same m >= 4 per question, >= 15 questions) beats entropy_l0 and ltr_l0
     by >= 0.25 with the paired 95% CI above 0
  2  the same measure beats entropy_freq05 and entropy_self05 with the CI above 0
  3  foreign-script share <= 0.01, truncation rate <= 0.15, 4-gram repeat <= 0.025
  4  corpus geometric-mean perplexity <= 1.15 x entropy_l0
Without a perplexity file a strength that passes 1-3 is reported as incomplete, never as passed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics.diversity import BGEEmbedder, compute_fourgram_repeat_frac, vendi_score
from src.metrics.knowledge import classify_open_outcome
from src.metrics.stats import paired_permutation_test
from src.metrics.trajectory import mask_tau_active_pre_eos

FAMILIES = ("dream", "llada")
METHODS = {"0.3": "entropy_l03", "0.5": "entropy_l05"}
PLAIN = ("entropy_l0", "ltr_l0")  # must be beaten by MIN_GAIN
MECHANISM = ("entropy_freq05", "entropy_self05")  # must be beaten, any margin
ARMS = (*PLAIN, *METHODS.values(), *MECHANISM)
MIN_GAIN, MIN_M, MIN_QUESTIONS = 0.25, 4, 15
MAX_FOREIGN, MAX_TRUNC, MAX_REP4, MAX_PPL_RATIO = 0.01, 0.15, 0.025, 1.15
TRUNC_THRESHOLD = 16


def is_foreign(text: str) -> bool:
    """Han, Hangul or Cyrillic characters in an answer to an English prompt (as in PHASE_B_RESULTS.md)."""
    return any(0x4E00 <= ord(c) <= 0x9FFF or 0xAC00 <= ord(c) <= 0xD7A3 or 0x0400 <= ord(c) <= 0x04FF for c in text)


def load_arm(run_dir: Path, embedder) -> dict[str, dict]:
    stop = json.loads((run_dir / "run_meta.json").read_text())["stop_token_ids"]
    out = {}
    with open(run_dir / "predictions.jsonl", encoding="utf-8") as handle:  # not splitlines(): answers may contain U+2028
        rows = [json.loads(line) for line in handle if line.strip()]
    for row in rows:
        traj = np.load(run_dir / "trajectories" / f"{row['id']}.npz")
        _, lengths = mask_tau_active_pre_eos(traj["gen_ids"], traj["unmask_steps"], stop_token_ids=stop)
        preds = row["predictions"]
        out[row["id"]] = {
            "vec": embedder.encode(preds, batch_size=8, max_length=256),
            "substantive": [
                i for i, (p, n) in enumerate(zip(preds, lengths.tolist()))
                if classify_open_outcome(p, n, TRUNC_THRESHOLD) == "substantive"
            ],
            "trunc": float(np.mean(lengths < TRUNC_THRESHOLD)),
            "length": float(np.mean(lengths)),
            "rep4": float(compute_fourgram_repeat_frac(preds)),
            "foreign": float(np.mean([is_foreign(p) for p in preds])),
        }
    return out


def matched_contrast(method: dict, other: dict) -> dict:
    """Paired method-minus-other VS_0.5 over questions where both arms have >= MIN_M substantive answers."""
    a, b = [], []
    for q in sorted(set(method) & set(other)):
        m = min(len(method[q]["substantive"]), len(other[q]["substantive"]))
        if m >= MIN_M:
            a.append(vendi_score(method[q]["vec"][method[q]["substantive"][:m]], q=0.5))
            b.append(vendi_score(other[q]["vec"][other[q]["substantive"][:m]], q=0.5))
    if not a:
        return {"n": 0}
    return paired_permutation_test(b, a, n_perm=20000)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--embedder", default="BAAI/bge-m3")
    parser.add_argument("--device", default=None)
    parser.add_argument("--ppl-json", type=Path, default=None)
    args = parser.parse_args()

    ppl = {}
    if args.ppl_json:
        for run in json.loads(args.ppl_json.read_text())["runs"]:
            ppl[run["run_name"]] = run["infinity_chat"]["corpus_geomean_ppl"]["mean"]
    embedder = BGEEmbedder(args.embedder, device=args.device)

    report, status = {}, {lam: {} for lam in METHODS}
    for family in FAMILIES:
        dirs = {a: args.results_dir / f"cpsc_{family}_{a}" for a in ARMS}
        data = {a: load_arm(d, embedder) for a, d in dirs.items()}
        counts = {a: len(v) for a, v in data.items()}
        if len({tuple(sorted(v)) for v in data.values()}) != 1:
            raise ValueError(f"{family}: every arm must cover the same questions, got {counts}")
        report[family] = {"arms": {}, "contrasts": {}}
        print(f"\n== {family} ({next(iter(counts.values()))} questions)")
        print(f"  {'arm':16s} {'trunc':>6s} {'len':>6s} {'rep4':>6s} {'foreign':>8s} {'subst':>6s} {'VS_all':>7s} {'PPL':>7s}")
        for arm, per in data.items():
            mean = lambda key: float(np.mean([v[key] for v in per.values()]))
            row = {
                "trunc": mean("trunc"), "length": mean("length"), "rep4": mean("rep4"), "foreign": mean("foreign"),
                "substantive_share": float(np.mean([len(v["substantive"]) / len(v["vec"]) for v in per.values()])),
                "vs_all": float(np.mean([vendi_score(v["vec"], q=0.5) for v in per.values()])),
                "ppl": ppl.get(f"cpsc_{family}_{arm}"),
            }
            report[family]["arms"][arm] = row
            shown = f"{row['ppl']:.2f}" if row["ppl"] is not None else "-"
            print(f"  {arm:16s} {row['trunc']:6.3f} {row['length']:6.1f} {row['rep4']:6.3f} {row['foreign']:8.3f} "
                  f"{row['substantive_share']:6.3f} {row['vs_all']:7.3f} {shown:>7s}")

        for lam, method in METHODS.items():
            checks, contrasts = {}, {}
            for other in (*PLAIN, *MECHANISM):
                t = matched_contrast(data[method], data[other])
                contrasts[other] = t
                enough = t["n"] >= MIN_QUESTIONS
                above = enough and t["diff_ci_low"] > 0
                checks[f"vs_{other}"] = bool(above and t["diff_mean"] >= MIN_GAIN) if other in PLAIN else bool(above)
                shown = "no matched question" if t["n"] == 0 else (
                    f"{t['diff_mean']:+.3f} [{t['diff_ci_low']:+.3f},{t['diff_ci_high']:+.3f}] n={t['n']}")
                print(f"  lam={lam} vs {other:16s} {shown} -> {'ok' if checks[f'vs_{other}'] else 'fail'}")
            row = report[family]["arms"][method]
            checks["foreign"] = row["foreign"] <= MAX_FOREIGN
            checks["trunc"] = row["trunc"] <= MAX_TRUNC
            checks["rep4"] = row["rep4"] <= MAX_REP4
            base_ppl = report[family]["arms"]["entropy_l0"]["ppl"]
            if row["ppl"] is not None and base_ppl is not None:
                checks["ppl"] = bool(row["ppl"] <= MAX_PPL_RATIO * base_ppl)
            failed = [name for name, ok in checks.items() if not ok]
            status[lam][family] = "fail" if failed else ("pass" if "ppl" in checks else "incomplete")
            report[family]["contrasts"][lam] = {"tests": contrasts, "checks": checks}
            print(f"  lam={lam}: {status[lam][family].upper()}" + (f" (failed: {', '.join(failed)})" if failed else ""))

    if any(all(v == "pass" for v in s.values()) for s in status.values()):
        verdict = "PASS"
    elif all("fail" in s.values() for s in status.values()):
        verdict = "FAIL"
    else:
        verdict = "INCOMPLETE"
    print(f"\nCPSC generation test: {verdict}")
    (args.results_dir / "cpsc_verdict.json").write_text(
        json.dumps({"verdict": verdict, "status": status, "families": report}, indent=2))


if __name__ == "__main__":
    main()
