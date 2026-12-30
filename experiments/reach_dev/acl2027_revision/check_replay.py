"""Audit archived CoverageQA replays for the revision plan. Run from repository root
with python3 -m experiments.reach_dev.acl2027_revision.check_replay
"""
import json
import tarfile
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from src.metrics.knowledge import match_coverageqa_group

ARCHIVE = Path("experiments/reach_dev/pool/scout_run/ket_qua_1card_2026-12-29/ket_qua_1card.tar.gz")
ARMS = ("early_visible", "late_visible", "early_hidden", "late_hidden")
SEEDS = (1201, 1301)
MODELS = ("llada", "dream")


def rarefy(groups, m):
    """Expected unique correct groups in m draws without replacement from correct drafts."""
    if m < 2:
        return float(m)
    n = len(groups)
    return sum(1 - comb(n - c, m) / comb(n, m) for c in Counter(groups).values())


def read_archive():
    gold = {r["id"]: r for r in map(json.loads, Path("data/frozen/coverageqa.jsonl").read_text().splitlines())}
    ids = sorted(json.loads(Path("configs/split_manifest.json").read_text())["splits"]["coverageqa"]["test_unseen"])
    cells = {}
    with tarfile.open(ARCHIVE, "r|gz") as bundle:
        for member in bundle:
            if member.name != "ket_qua_1card/cells.jsonl":
                continue
            for line in bundle.extractfile(member):
                if b'timing_grid' not in line:
                    continue
                r = json.loads(line)
                if r["data"] != "T":
                    continue
                k = (r["model"], r["id"], r["seed"])
                if k in cells:
                    raise ValueError(f"Duplicate {k}")
                item = gold[r["id"]]
                arms = []
                ev, lv, eh, lh = (r["conditions"][a]["ids"] for a in ARMS)
                for u, v, x, y in zip(ev, lv, eh, lh, strict=True):
                    if u[0] != x[0] or v[0] != y[0] or x[1:] != y[1:]:
                        raise ValueError(f"Inconsistent replay tokens {k}")
                for name in ARMS:
                    a = r["conditions"][name]
                    hits = [match_coverageqa_group(t or "", item["answers"], item["category"]) for t in a["texts"]]
                    if hits != a["groups"] or len(hits) != 8:
                        raise ValueError(f"Scoring mismatch {k} {name}")
                    arms.append([x for x in hits if x is not None])
                cells[k] = arms
    if len(ids) != 95 or set(cells) != {(m, i, s) for m in MODELS for i in ids for s in SEEDS}:
        raise ValueError("Incomplete replay grid")
    return ids, cells


def summarize(ids, cells, model):
    # Treat both seeds as repeat measurements on the same question.
    batches = [cells[model, i, s] for i in ids for s in SEEDS]
    n = np.array([[len(g) for g in b] for b in batches])
    raw = np.array([[len(set(g)) for g in b] for b in batches])
    picks = np.random.default_rng(0).integers(len(ids), size=(20000, len(ids)))

    def ci(values):
        v = np.asarray(values).reshape(len(ids), len(SEEDS)).mean(1)
        return [round(float(x), 5) for x in (v.mean(), *np.quantile(v[picks].mean(1), [.025, .975]))]

    out = {"accuracy_pct": (12.5 * n.mean(0)).round(5).tolist(), "distinct": raw.mean(0).round(5).tolist()}
    for label, a, b in (("draw_early_visible", 0, 1), ("show_early_draw", 0, 2),
                        ("show_late_draw", 1, 3), ("draw_early_hidden", 2, 3)):
        minimum = n[:, [a, b]].min(1)
        out[label] = {"eligible": int((minimum >= 2).sum()),
                      "matched": ci([rarefy(d[a], m) - rarefy(d[b], m) for d, m in zip(batches, minimum)])}
    minimum = n.min(1)
    scores = np.array([[rarefy(g, m) for g in d] for d, m in zip(batches, minimum)])
    interaction = np.array([1, -1, -1, 1])
    out["common_four"] = {"eligible": int((minimum >= 2).sum()),
                          "distinct": scores.mean(0).round(5).tolist(),
                          "draw_early_visible": ci(scores[:, 0] - scores[:, 1]),
                          "draw_early_hidden": ci(scores[:, 2] - scores[:, 3]),
                          "show_early_draw": ci(scores[:, 0] - scores[:, 2]),
                          "matched_interaction": ci(scores @ interaction),
                          "raw_interaction": ci(raw @ interaction),
                          "accuracy_pp_interaction": ci(12.5 * n @ interaction)}
    return out


if __name__ == "__main__":
    ids, cells = read_archive()
    print(json.dumps(dict(arm_order=ARMS, batches_per_model=len(ids)*len(SEEDS),
                          intervals="mean, lower, upper. 20000 paired question bootstraps, RNG 0",
                          **{m: summarize(ids, cells, m) for m in MODELS}), indent=2))
