"""Run in A30's dc_headstrat folder. Reads only saved DEV generations.

Usage: python scripts/audit_openfirst_story.py > story.json
Statistics are by prompt, with no test-set access or model inference.
"""

from collections import Counter
from itertools import combinations
import json
from pathlib import Path
from statistics import fmean, median


from audit_first_dev50 import ci, compare, load


def summary(rows):
    cells = list(rows.values())
    result = {k: fmean(r[k] for r in cells) for k in ("acc", "recall", "distinct")}
    result["median_seconds"] = median(r["seconds"] for r in cells)
    result["starts"] = fmean(len({x[0] for x in r["ids"]}) for r in cells)
    if cells[0]["arm"] == "openfirst":
        result["kind"] = dict(Counter(r["kind"] for r in cells))
        result["first_step"] = sum(o[0] == 1 for r in cells for o in r["order"])
        result["first_step_width"] = dict(
            Counter(o.count(1) for r in cells for o in r["order"])
        )
        result["options_logged"] = sum("said" in r["options"] for r in cells)
        for r in cells:
            n = len(r["ids"][0])
            assert n == 64 - 2 * ((r["look_rows"] + 7) // 8)
            assert r["cost"]["sequences"] == n * 4 + r["look_rows"] <= 256
            assert all(
                len(s) == n and len(order) == n and max(order) == n // 2
                for s, order in zip(r["ids"], r["order"])
            )
            if r["options"]["tokens"]:
                assert all(
                    o[0] == 1 and log[0][1] == s[0]
                    for o, log, s in zip(r["order"], r["opening"], r["ids"])
                )
        for key in ("calls", "sequences", "tokens"):
            v = [r["cost"][key] for r in cells]
            result[key] = [min(v), fmean(v), max(v)]
    return result


def head(rows):
    # Within-prompt association, centered at the exact permutation null.
    # Avoid treating 28 pairs from one question as 28 independent units.
    stats = []
    for key, r in sorted(rows.items()):
        h = [s[0] for s in r["ids"]]
        g = r["groups"]
        nh = Counter(h)
        nhit = Counter(t for t, y in zip(h, g) if y is not None)
        pairs = list(combinations(range(8), 2))
        hit = [(i, j) for i, j in pairs if g[i] is not None and g[j] is not None]
        both_diff = [(i, j) for i, j in hit if g[i] != g[j]]
        vals = dict(
            singleton=sum(nh[t] == 1 for t in h) / 8,
            singleton_hits=sum(k == 1 for k in nhit.values()),
            hits=sum(nhit.values()),
            success=len(both_diff) / 28,
            success_diff=sum(h[i] != h[j] for i, j in both_diff) / 28,
            success_same=sum(h[i] == h[j] for i, j in both_diff) / 28,
            conflicting_validity=any(
                h[i] == h[j] and ((g[i] is None) != (g[j] is None)) for i, j in pairs
            ),
            conflicting_groups=any(h[i] == h[j] for i, j in both_diff),
        )
        for name, ps, labels in [
            ("validity", pairs, [x is not None for x in g]),
            ("group", hit, g),
        ]:
            if not ps:
                continue
            same = [(i, j) for i, j in ps if h[i] == h[j]]
            other = [(i, j) for i, j in ps if h[i] != h[j]]

            def rate(p):
                return sum(labels[i] != labels[j] for i, j in p) / len(p)

            vals[name + "_excess"] = (
                len(other) / len(ps) * (rate(other) - rate(ps)) if other else 0.0
            )
            if same and other:
                vals[name + "_within"] = rate(same)
                vals[name + "_between"] = rate(other)
                vals[name + "_gap"] = rate(other) - rate(same)
        stats.append(vals)
    return {
        k: dict(n=len(v), estimate=ci(v))
        for k in sorted(set().union(*stats))
        if (v := [d[k] for d in stats if k in d])
    }


def judgement(rows):
    """Within-prompt pairwise ranking on sampled content tokens only.
    Never use recorded probabilities as propensities (they are rounded).
    """
    stats = []
    for _, c in sorted(rows.items()):
        t = c["options"]
        scores = dict(
            zip(t["tokens"], zip(t["odds"], t["p"], t["w"], strict=True), strict=True)
        )
        z = [
            (x[0], g is not None)
            for x, g in zip(c["ids"], c["groups"])
            if x[0] in scores
        ]
        pairs = [
            (scores[i], scores[j])
            for i, good in z
            for j, bad in z
            if good and not bad and i != j
        ]
        vals = dict(n_content=len(z))
        if pairs:
            for k, name in enumerate(["check", "prior", "law"]):
                vals[name] = fmean(
                    (a[k] > b[k]) + 0.5 * (a[k] == b[k]) for a, b in pairs
                )
            vals["check_minus_prior"] = vals["check"] - vals["prior"]
            vals["law_minus_prior"] = vals["law"] - vals["prior"]
        stats.append(vals)
    return {
        k: dict(n=len(v), estimate=ci(v))
        for k in sorted(set().union(*stats))
        if (v := [d[k] for d in stats if k in d])
    }


def temperature():
    """LLaDA InfChat DEV, paired by prompt and draft. Ignore the old alias."""

    def cells(arm):
        rows = {}
        for path in Path("first_dev").glob(
            f"infchat_chat_template_101_infchat_*_{arm}.json"
        ):
            c = json.loads(path.read_text())
            assert (c["seed"], c["arm"], c["model"], c["split"]) == (
                101,
                arm,
                "llada",
                "dev_touched",
            )
            assert c["id"] not in rows
            rows[c["id"]] = c
        return rows

    def suffix(seq):
        end = next((j for j, t in enumerate(seq) if t in (126081, 126348)), len(seq))
        return tuple(seq[1:end])

    a, b = cells("open_b1"), cells("open_b4")
    cnt = Counter()
    obs = []
    for q in sorted(a.keys() & b.keys()):
        x, y = a[q], b[q]
        for k in ("kind", "look_rows", "backend", "cost"):
            assert x[k] == y[k], (q, k)
        for k in ("tokens", "p", "odds"):
            assert x["options"][k] == y["options"][k], (q, k)
        cnt[x["kind"]] += 1
        if x["kind"] != "open":
            assert x["options"]["w"] == y["options"]["w"]
            cnt["control_diffs"] += sum(i != j for i, j in zip(x["ids"], y["ids"]))
            continue
        for c, t in ((x, 1), (y, 4)):
            assert len(c["ids"]) == len(c["order"]) == 8 and all(
                o[0] == 1 for o in c["order"]
            )
            w = [p ** (1 / t) for p in c["options"]["p"]]
            assert (
                max(abs(r / sum(w) - s) for r, s in zip(w, c["options"]["w"])) < 0.002
            )
        for i, j in zip(x["ids"], y["ids"]):
            assert len(i) == len(j)
            key = "same" if i[0] == j[0] else "changed"
            cnt[key] += 1
            cnt[key + "_suffix_diff"] += suffix(i) != suffix(j)
            cnt[key + "_after_8_diff"] += suffix(i)[7:] != suffix(j)[7:]

        def diversity(c):
            return [len({i[0] for i in c["ids"]}), len({suffix(i) for i in c["ids"]})]

        obs.append([v - u for u, v in zip(diversity(x), diversity(y))])
    return dict(
        matched=len(a.keys() & b.keys()),
        counts=dict(cnt),
        delta_head_suffix=[ci(v) for v in zip(*obs)],
    )


def historical_egi(ids):
    """A separate LLaDA contrast within the older chat experiment.
    Block by question over seeds. Do not compare these seeds to OpenFirst.
    """
    out = {}
    for other in ("lfstart2", "det", "tlc_off32"):
        rows = []
        for q in sorted(ids):
            diffs = []
            for seed in (8181, 8282, 8383, 8484):

                def one(arm):
                    c = json.loads(
                        (Path("chat") / f"{seed}_{q}_{arm}.json").read_text()
                    )
                    assert (c["id"], c["seed"], c["arm"], c["prompt_mode"]) == (
                        q,
                        seed,
                        arm,
                        "chat_template",
                    )
                    assert len(c["groups"]) == 8
                    g = [v for v in c["groups"] if v is not None]
                    return [
                        100 * len(g) / 8,
                        100 * len(set(g)) / c["gold_count"],
                        len(set(g)),
                        len({x[0] for x in c["ids"]}),
                    ]

                diffs.append([x - y for x, y in zip(one("egi_paper"), one(other))])
            rows.append([fmean(v) for v in zip(*diffs)])
        out[other] = {
            k: ci(v)
            for k, v in zip(("acc", "recall", "distinct", "starts"), zip(*rows))
        }
    return out


def run():
    cfg = json.loads(Path("configs/split_manifest.json").read_text())["splits"][
        "coverageqa"
    ]
    ids = set(cfg["dev_touched"] + cfg["val_unseen"])
    assert len(ids) == 50
    report = {}
    for model, suffix in [("llada", ""), ("dream", "_dream")]:
        arms = {
            x: load(Path("first_dev" + suffix), model, x, ids)
            for x in [
                "openfirst",
                "lead",
                "ftl",
                "daedal",
                "beta0",
                "nocheck",
                "opendet",
                "egi_paper",
                "prior16",
                "release1",
                "det_post",
            ]
        }
        arms.update(
            {
                x: load(Path("night_log" + suffix), model, x, ids)
                for x in ["log_det", "log_lfstart2"]
            }
        )
        assert set(arms["openfirst"]) == ids
        full = {a: r for a, r in arms.items() if set(r) == ids}
        report[model] = dict(
            counts={a: len(r) for a, r in arms.items()},
            absolute={a: summary(r) for a, r in full.items()},
            comparison={
                a: compare(full["openfirst"], r)
                for a, r in full.items()
                if a != "openfirst"
            },
            head={a: head(r) for a, r in full.items()},
            judgement=judgement(full["openfirst"]),
        )
        block = report[model]["comparison"]["log_det"]["per_question"]
        report[model]["vs_log_det_by_split"] = {
            split: {
                k: ci([block[q][k] for q in sorted(cfg[split])])
                for k in ("acc", "recall", "eh")
            }
            for split in ("dev_touched", "val_unseen")
        }
        smoke = []
        for q, b in sorted(arms["beta0"].items()):
            a = full["openfirst"][q]
            assert a["cost"] == b["cost"] and a["kind"] == b["kind"]
            assert all(
                a["options"][k] == b["options"][k] for k in ("tokens", "p", "odds")
            )
            assert all(
                len(i) == len(j) and (i[0] != j[0] or i == j)
                for i, j in zip(a["ids"], b["ids"])
            )
            smoke.append(
                dict(
                    id=q,
                    changed=sum(i[0] != j[0] for i, j in zip(a["ids"], b["ids"])),
                    hits=[len(a["h"]), len(b["h"])],
                    distinct=[a["distinct"], b["distinct"]],
                )
            )
        report[model]["beta0_check"] = smoke
    report["llada"]["infchat"] = temperature()
    if Path("chat/8181_covqa_000_egi_paper.json").is_file():
        report["llada"]["historical_egi_minus"] = historical_egi(ids)
    return report


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
