"""How much separation is already implicit in the wording of CoverageQA DEV?
Run in dc_headstrat with PYTHONPATH=. and local model tokenizers. No model inference.
"""

import json
from pathlib import Path
from itertools import combinations
from statistics import fmean
from collections import Counter
from math import fsum
from transformers import AutoTokenizer
from src.data_utils import load_frozen_dataset
from src.metrics.knowledge import (
    normalize_text,
    clean_qa_prediction,
    match_coverageqa_group,
)
from audit_first_dev50 import load, ci


def preview(rows, items):
    """Outcome of the short greedy previews only. Never treat as decoded results."""
    if not all("said" in r["options"] for r in rows.values()):
        return {"available": False}
    summary = []
    for item in sorted(items, key=lambda r: r["id"]):
        c = rows[item["id"]]
        o = c["options"]
        labels = [
            match_coverageqa_group(t.strip(), item["answers"], item.get("category"))
            if t.strip()
            else None
            for t in o["said"]
        ]
        assert len(labels) == len(o["tokens"]) == len(o["w"]) == len(o["p"])
        d = {}
        for k, weights in (
            ("prior", o["p"]),
            ("beta0", [p**0.25 for p in o["p"]]),
            ("check", o["w"]),
        ):
            mass = Counter()
            for y, w in zip(labels, weights):
                if y is not None:
                    mass[y] += w / fsum(weights)
            total = fsum(mass.values())
            d[k + "_hit"] = total
            d[k + "_distinct"] = fsum(1 - (1 - w) ** 8 for w in mass.values())
            d[k + "_pair"] = total**2 - fsum(w * w for w in mass.values())
        for k in ("hit", "distinct", "pair"):
            d["delta_" + k] = d["check_" + k] - d["beta0_" + k]
        summary.append(d)
    return {k: ci([d[k] for d in summary]) for k in summary[0]}


def check(model, tag, tokenizer, items):
    ids = {r["id"] for r in items}
    arms = {
        a: load(Path("first_dev" + tag), model, a, ids)
        for a in ("openfirst", "lead", "daedal", "ftl")
    }
    assert all(set(r) == ids for r in arms.values())
    support = []
    counters = {a: Counter() for a in arms}
    vals = {a: [] for a in arms}
    for item in sorted(items, key=lambda r: r["id"]):
        q = item["id"]
        gold = item["answers"]
        # Only verbatim spellings in the list. Do not tune the primary matcher.
        starts = [
            {tokenizer.encode(s, add_special_tokens=False)[0] for s in g if s.strip()}
            for g in gold
        ]
        support.append(fmean(a.isdisjoint(b) for a, b in combinations(starts, 2)))
        aliases = [{normalize_text(s) for s in g} for g in gold]
        for name, rows in arms.items():
            c = rows[q]
            assert c["gold_count"] == len(gold)
            hits = []
            for seq, g, t in zip(c["ids"], c["groups"], c["texts"]):
                if g is not None:
                    counters[name]["hits"] += 1
                    first = tokenizer.decode(seq[:1])
                    if match_coverageqa_group(first, gold, item.get("category")) == g:
                        counters[name]["first_alone_matches"] += 1
                    if sum(seq[0] in s for s in starts) >= 2:
                        counters[name]["shared_gold_prefix"] += 1
                pred = normalize_text(clean_qa_prediction(t))
                y = next((i for i, s in enumerate(aliases) if pred and pred in s), None)
                if y is not None:
                    hits.append(y)
            vals[name].append(
                [len(hits) * 100 / 8, len(set(hits)) * 100 / len(gold), len(set(hits))]
            )
    return dict(
        preview_only=preview(arms["openfirst"], items),
        disjoint_gold_pairs=ci(support),
        counts=counters,
        exact={a: list(map(fmean, zip(*v))) for a, v in vals.items()},
        minus_lead_exact=[
            ci([x - y for x, y in zip(u, v)])
            for u, v in zip(zip(*vals["openfirst"]), zip(*vals["lead"]))
        ],
    )


def main():
    cfg = json.loads(Path("configs/split_manifest.json").read_text())["splits"][
        "coverageqa"
    ]
    ids = set(cfg["dev_touched"] + cfg["val_unseen"])
    assert len(ids) == 50 and ids.isdisjoint(cfg["test_unseen"])
    items = list(load_frozen_dataset("coverageqa", allowed_ids=ids))
    assert {r["id"] for r in items} == ids
    result = {}
    for model, tag, d, rev in [
        (
            "llada",
            "",
            Path.home() / "dc_hf/models--GSAI-ML--LLaDA-8B-Instruct",
            "08b83a6feb34df1a6011b80c3c00c7563e963b07",
        ),
        (
            "dream",
            "_dream",
            Path("/dev/shm/dc_night_hf/models--Dream-org--Dream-v0-Instruct-7B"),
            "05334cb9faaf763692dcf9d8737c642be2b2a6ae",
        ),
    ]:
        tok = AutoTokenizer.from_pretrained(
            str(d / "snapshots" / rev), trust_remote_code=True, local_files_only=True
        )
        result[model] = check(model, tag, tok, items)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
