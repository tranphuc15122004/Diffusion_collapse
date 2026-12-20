#!/usr/bin/env python3
"""Score the topk ablation against the rules in docs/current/PHASE_B_ABLATION.md.

    python scripts/analyze_topk_ablation.py --embedder <BGE-M3 path or id> [--device mps] [--ppl-json <ppl_nll json>]

Arms: topk (results/phase_b_confirm), abl_nostop / abl_nohead / abl_plain (results/phase_b_ablation).
Per cause: supported if the 98.3% CI lower bound of area(topk) - area(ablated arm) > 0 on BOTH models; practically
equivalent if the whole CI lies in [-0.05, +0.05] on both; otherwise inconclusive.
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

from analyze_phase_b_confirm import MAX_FOREIGN, N_BOOT, SEED, TRUNC_LEN, area_from, read_arm, ref_dir  # noqa: E402
from src.metrics.diversity import BGEEmbedder  # noqa: E402

FAMILIES = ("dream", "llada")
ARMS = ("topk", "abl_nostop", "abl_nohead", "abl_plain")
CAUSES = {"abl_nostop": "miễn lọc token dừng", "abl_nohead": "đầu lọc"}
LEVEL, MARGIN = 1 - 0.05 / 3, 0.05


def arm_path(family: str, arm: str) -> Path:
    base = ROOT / "results"
    return base / "phase_b_confirm" / f"pbc_{family}_topk" if arm == "topk" else base / "phase_b_ablation" / f"{arm.replace('abl_', 'abl_' + family + '_')}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedder", default="BAAI/bge-m3")
    parser.add_argument("--device", default=None)
    parser.add_argument("--ppl-json", type=Path, default=None, help="--mode ppl output holding abl_* and pbc_*_topk runs")
    args = parser.parse_args()
    embedder = BGEEmbedder(args.embedder, device=args.device)
    ppl = json.loads(args.ppl_json.read_text()) if args.ppl_json else {}
    rng = np.random.default_rng(SEED)
    verdict: dict = {"families": {}}

    for family in FAMILIES:
        data = {a: read_arm(arm_path(family, a), embedder) for a in ARMS}
        ref = read_arm(ref_dir("heldout", family), embedder)
        questions = sorted(set(ref).intersection(*[set(v) for v in data.values()]))
        keep = [q for q in questions if ref[q]["med"] >= TRUNC_LEN]
        print(f"\n== {family}: {len(questions)} questions, {len(questions) - len(keep)} naturally short dropped, {len(keep)} kept")
        idx = rng.integers(0, len(keep), size=(N_BOOT, len(keep)))
        col = {a: {m: np.array([data[a][q][m] for q in keep]) for m in ("trunc", "rep", "cd", "foreign", "len", "ahead", "vp")} for a in ARMS}
        point = {a: float(area_from(col[a]["trunc"].mean(), col[a]["rep"].mean(), col[a]["cd"].mean())) for a in ARMS}
        boot = {a: area_from(col[a]["trunc"][idx].mean(1), col[a]["rep"][idx].mean(1), col[a]["cd"][idx].mean(1)) for a in ARMS}
        print(f"  {'arm':12s} {'trunc':>6s} {'rep4':>6s} {'cdiss':>6s} {'AREA':>6s} {'95% CI':>15s} | {'foreign':>7s} {'len':>6s} {'eosEarly':>8s} {'VP':>6s} {'PPL':>7s}")
        rows = {}
        for a in ARMS:
            lo, hi = np.percentile(boot[a], [2.5, 97.5])
            c = col[a]
            run = f"pbc_{family}_topk" if a == "topk" else f"abl_{family}_{a.split('_', 1)[1]}"
            nll = ppl.get(run)
            shown = f"{np.exp(np.mean(list(nll.values()))):7.2f}" if nll else "      -"
            rows[a] = dict(area=point[a], ci=[float(lo), float(hi)], trunc=float(c["trunc"].mean()), rep4=float(c["rep"].mean()),
                           cdiss=float(c["cd"].mean()), foreign=float(c["foreign"].mean()), length=float(c["len"].mean()),
                           eos_early=float(c["ahead"].mean()), valid_pair=float(c["vp"].mean()),
                           ppl=float(np.exp(np.mean(list(nll.values())))) if nll else None)
            print(f"  {a:12s} {c['trunc'].mean():6.3f} {c['rep'].mean():6.3f} {c['cd'].mean():6.3f} {point[a]:6.3f} "
                  f"[{lo:5.3f},{hi:5.3f}] | {c['foreign'].mean():7.3f} {c['len'].mean():6.1f} {c['ahead'].mean():8.3f} {c['vp'].mean():6.3f} {shown}")
        diffs = {}
        print("  area(topk) - area(arm), 98.3% CI:")
        for a in ARMS[1:]:
            d = boot["topk"] - boot[a]
            lo, hi = np.percentile(d, [50 * (1 - LEVEL), 100 - 50 * (1 - LEVEL)])
            diffs[a] = dict(diff=point["topk"] - point[a], ci=[float(lo), float(hi)])
            tag = "topk better" if lo > 0 else ("practically equivalent" if -MARGIN <= lo and hi <= MARGIN else "inconclusive")
            print(f"    - {a:12s} {diffs[a]['diff']:+.3f} [{lo:+.3f},{hi:+.3f}] {tag}")
        verdict["families"][family] = dict(questions=len(questions), kept=len(keep), arms=rows, diffs=diffs)

    print()
    for arm, name in CAUSES.items():
        d = [verdict["families"][f]["diffs"][arm] for f in FAMILIES]
        if all(x["ci"][0] > 0 for x in d):
            result = "ĐƯỢC ỦNG HỘ"
        elif all(-MARGIN <= x["ci"][0] and x["ci"][1] <= MARGIN for x in d):
            result = "TƯƠNG ĐƯƠNG THỰC TẾ (không có đóng góp đo được)"
        else:
            result = "CHƯA KẾT LUẬN"
        verdict[arm] = result
        print(f"{name} (topk so với {arm}): {result}")
    out = ROOT / "results" / "phase_b_ablation" / "ablation_verdict.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(verdict, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
