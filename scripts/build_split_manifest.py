"""Build a forensic leak-free 3-tier split manifest across the 445 frozen questions."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_utils import load_frozen_dataset


def main() -> None:
    results_dir = ROOT / "results"
    touched_runs_by_qid: dict[str, list[str]] = {}
    for pred_file in sorted(results_dir.rglob("predictions.jsonl")):
        rel_run = str(pred_file.parent.relative_to(results_dir))
        for line in pred_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            qid = rec["id"]
            touched_runs_by_qid.setdefault(qid, []).append(rel_run)

    # Identify exact fm4_30 subset
    fm4_ref = results_dir / "phase_a5" / "all_runs" / "fact_dream_entropy_eos35_algtemp10" / "predictions.jsonl"
    fm4_ids = set()
    if fm4_ref.exists():
        for line in fm4_ref.read_text(encoding="utf-8").splitlines():
            if line.strip():
                fm4_ids.add(json.loads(line)["id"])

    rng = random.Random(42)
    splits: dict[str, Any] = {}
    summary: dict[str, dict[str, int]] = {}

    # 1. CoverageQA (145) & INFINITY-CHAT100 (100) -> dev_touched / val_unseen (20+20=40) / test_unseen (95+50=145)
    for ds_name, n_val in (("coverageqa", 20), ("infinity_chat100", 20)):
        rows = load_frozen_dataset(ds_name)
        all_ids = [r["id"] for r in rows]
        dev_touched = sorted(q for q in all_ids if q in touched_runs_by_qid)
        untouched = sorted(q for q in all_ids if q not in touched_runs_by_qid)
        shuffled = list(untouched)
        rng.shuffle(shuffled)
        val_unseen = sorted(shuffled[:n_val])
        test_unseen = sorted(shuffled[n_val:])
        assert set(dev_touched).isdisjoint(val_unseen)
        assert set(dev_touched).isdisjoint(test_unseen)
        assert set(val_unseen).isdisjoint(test_unseen)
        assert len(dev_touched) + len(val_unseen) + len(test_unseen) == len(all_ids)
        splits[ds_name] = {
            "total": len(all_ids),
            "dev_touched": dev_touched,
            "fm4_subset": sorted(q for q in dev_touched if q in fm4_ids),
            "val_unseen": val_unseen,
            "test_unseen": test_unseen,
        }
        summary[ds_name] = {
            "total": len(all_ids),
            "dev_touched": len(dev_touched),
            "val_unseen": len(val_unseen),
            "test_unseen": len(test_unseen),
        }

    # 2. PopQA stratified (200) -> all 200 were evaluated in PopQA Full BF16 (FM-3 negative control)
    pop_rows = load_frozen_dataset("popqa_stratified")
    pop_ids = sorted(r["id"] for r in pop_rows)
    pop_touched = sorted(q for q in pop_ids if q in touched_runs_by_qid)
    pop_unseen = sorted(q for q in pop_ids if q not in touched_runs_by_qid)
    splits["popqa_stratified"] = {
        "total": len(pop_ids),
        "dev_touched": pop_touched,
        "fm4_subset": sorted(q for q in pop_touched if q in fm4_ids),
        "val_unseen": [],
        "test_unseen": pop_unseen,
        "note": "PopQA Full 200q was used for the closed FM-3 negative control (R-THR=0.990/1.092, p>0.74).",
    }
    summary["popqa_stratified"] = {
        "total": len(pop_ids),
        "dev_touched": len(pop_touched),
        "val_unseen": 0,
        "test_unseen": len(pop_unseen),
    }

    manifest = {
        "seed": 42,
        "total_frozen_questions": sum(v["total"] for v in summary.values()),
        "summary": summary,
        "governance": {
            "dev_touched": "Used in Phase A/A.5/A.5+ diagnostics (pilot 30q, fm4_30, PopQA 200q). May be used for debugging/port screening only.",
            "val_unseen": "40 truly untouched questions (20 CoverageQA + 20 INFINITY-CHAT100) reserved for WS-5 / Phase B validation.",
            "test_unseen": "145 truly untouched questions (95 CoverageQA + 50 INFINITY-CHAT100) strictly held out until Phase C final evaluation.",
        },
        "splits": splits,
    }
    out_path = ROOT / "docs" / "SPLIT_MANIFEST.json"
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
