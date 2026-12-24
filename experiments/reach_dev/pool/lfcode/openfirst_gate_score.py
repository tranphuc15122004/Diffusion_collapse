"""Paired F3 screening for OpenFirst. Read-only. Refuses incomplete cells.
python -m experiments.reach_dev.pool.lfcode.openfirst_gate_score llada 1 dev_touched
Use 3 for seeds 1+2+3. No test paths. Accuracy and recall in percentage points.
"""

from collections import Counter
import json
from math import comb
from pathlib import Path
from statistics import fmean
import sys

from src.data_utils import load_frozen_dataset
from src.metrics.knowledge import match_coverageqa_group
from src.metrics.stats import bootstrap_ci, paired_non_inferiority_ci

ARMS = ("openfirst", "det", "egi", "tlc10")
SPLITS = ("dev_touched", "val_unseen")


def expected(hits, m):
    n = len(hits)
    if not 0 <= m <= n:
        raise ValueError((m, n))
    # Exact integer numerator also ensures ties at 0 and 1 hit.
    total = comb(n, m)
    return sum(total - comb(n - c, m) for c in Counter(hits).values()) / total


def ci(values):
    b = bootstrap_ci(values, n_boot=5000, seed=42)
    assert b["n"] == len(values)
    return [b[k] for k in ("mean", "ci_low", "ci_high")]


def read(model, item, seed, arm, split):
    q = item["id"]
    folder = "first_dev" if seed == 1 and arm == "openfirst" else "of_gate_dev"
    folder += "_dream" if model == "dream" else ""
    f = Path(folder) / f"dev50_chat_template_{seed}_{q}_{arm}.json"
    r = json.loads(f.read_text())
    assert [
        r[k] for k in ("model", "id", "seed", "arm", "split", "data", "prompt_mode")
    ] == [model, q, seed, arm, split, "dev50", "chat_template"], f
    assert len(r["texts"]) == len(r["groups"]) == len(r["ids"]) == len(r["order"]) == 8
    assert r["gold_count"] == len(item["answers"]) > 0 and "A30" in r["backend"]
    labels = [
        match_coverageqa_group(t, item["answers"], item.get("category")) if t else None
        for t in r["texts"]
    ]
    assert labels == r["groups"], f
    cost = r["cost"]
    if arm == "openfirst":
        size = 64 - 2 * ((r["look_rows"] + 7) // 8)
        assert cost["sequences"] == 4 * size + r["look_rows"] <= 256
        assert all(o[0] == 1 for o in r["order"])
    else:
        size = 64
        assert (cost["calls"], cost["sequences"]) == (32, 256)
    assert all(
        len(o) == len(x) == size and min(o) == 1 and max(o) == size // 2
        for x, o in zip(r["ids"], r["order"])
    ), f
    h = [g for g in labels if g is not None]
    return dict(
        acc=100 * len(h) / 8,
        recall=100 * len(set(h)) / len(item["answers"]),
        groups=len(set(h)),
        starts=len({x[0] for x in r["ids"]}),
        hits=h,
        calls=cost["calls"],
        rows=cost["sequences"],
        seconds=r["seconds"],
        backend=r["backend"],
    )


def pairs(a, b):
    x, y = a["hits"], b["hits"]
    m = min(len(x), len(y))
    return dict(
        m=m,
        eh_a=expected(x, m),
        eh_b=expected(y, m),
        eh=expected(x, m) - expected(y, m),
        pair_diff=(expected(x, 2) - expected(y, 2)) if m >= 2 else None,
        **{k: a[k] - b[k] for k in ("acc", "recall", "groups", "starts")},
    )


def decide(contrasts):
    d = contrasts["det"]
    flags = dict(
        a3=(d["recall"][0] > 0 and d["acc"][1] >= -3),
        eh_egi=contrasts["egi"]["eh"][0] > 0,
        recall_tlc10=contrasts["tlc10"]["recall"][0] > 0,
    )
    return flags, all(flags.values())


def evaluate(model, seeds, split):
    if (
        model not in ("llada", "dream")
        or seeds not in ([1], [1, 2, 3])
        or split not in (*SPLITS, "dev50")
    ):
        raise ValueError((model, seeds, split))
    if len(seeds) > 1 and split != "dev_touched":
        raise ValueError("Extra seeds only on primary DEV30")
    cfg = json.loads(Path("configs/split_manifest.json").read_text())["splits"][
        "coverageqa"
    ]
    where = {q: k for k in SPLITS for q in cfg[k]}
    assert (
        len(where) == 50
        and len(cfg["dev_touched"]) == 30
        and not set(where) & set(cfg["test_unseen"])
    )
    ids = sorted(q for q in where if split == "dev50" or where[q] == split)
    items = {
        q["id"]: q for q in load_frozen_dataset("coverageqa", allowed_ids=set(ids))
    }
    assert set(items) == set(ids)
    cells = {
        (a, q, s): read(model, items[q], s, a, where[q])
        for q in ids
        for s in seeds
        for a in ARMS
    }
    assert len({c["backend"] for c in cells.values()}) == 1

    def avg(a, q, k, ss):
        return fmean(cells[a, q, s][k] for s in ss)

    def absolute(ss):
        return {
            a: {
                k: fmean(avg(a, q, k, ss) for q in ids)
                for k in (
                    "acc",
                    "recall",
                    "groups",
                    "starts",
                    "calls",
                    "rows",
                    "seconds",
                )
            }
            for a in ARMS
        }

    comparisons = {}
    details = {}
    for ref in ARMS[1:]:
        rows = {
            (q, s): pairs(cells["openfirst", q, s], cells[ref, q, s])
            for q in ids
            for s in seeds
        }

        def mean_diff(q, k):
            return fmean(rows[q, s][k] for s in seeds)

        v = {
            k: ci([mean_diff(q, k) for q in ids])
            for k in ("acc", "recall", "eh", "eh_a", "eh_b", "groups", "starts")
        }
        ni = paired_non_inferiority_ci(
            *[[avg(a, q, "acc", seeds) / 100 for q in ids] for a in (ref, "openfirst")],
            margin=-0.03,
            n_boot=5000,
            seed=42,
        )
        assert abs(ni["ci_low"] * 100 - v["acc"][1]) < 1e-8
        common = [
            [rows[q, s]["pair_diff"] for s in seeds if rows[q, s]["m"] >= 2]
            for q in ids
        ]
        good = [fmean(vs) for vs in common if vs]
        v["pair_diff"] = ci(good) if good else None
        v["informative_prompts"] = len(good)
        v["informative_cells"] = sum(map(len, common))
        v["wins_losses"] = {
            k: [
                sum(mean_diff(q, k) > 1e-10 for q in ids),
                sum(mean_diff(q, k) < -1e-10 for q in ids),
            ]
            for k in ("acc", "recall", "eh")
        }
        v["by_gold"] = {}
        for label, lo, hi in [
            ("1-5", 1, 5),
            ("6-15", 6, 15),
            ("16+", 16, float("inf")),
        ]:
            block = [q for q in ids if lo <= len(items[q]["answers"]) <= hi]
            if block:
                v["by_gold"][label] = dict(
                    n=len(block),
                    **{
                        k: fmean(mean_diff(q, k) for q in block)
                        for k in ("acc", "recall", "eh")
                    },
                )
        v["per_seed"] = {
            s: {k: fmean(rows[q, s][k] for q in ids) for k in ("acc", "recall", "eh")}
            for s in seeds
        }
        comparisons[ref] = v
        details[ref] = {q: [rows[q, s] for s in seeds] for q in ids}
    flags, passed = decide(comparisons)
    return dict(
        model=model,
        split=split,
        seeds=seeds,
        n=len(ids),
        n_cells=len(cells),
        criteria=flags,
        pass_all=passed,
        absolute=absolute(seeds),
        by_seed={s: absolute([s]) for s in seeds},
        delta=comparisons,
        per_prompt=details,
    )


if __name__ == "__main__":
    model, count, split = sys.argv[1:]
    assert count in ("1", "3")
    print(
        json.dumps(
            evaluate(model, list(range(1, int(count) + 1)), split), allow_nan=False
        )
    )
