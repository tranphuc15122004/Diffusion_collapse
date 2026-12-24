"""OpenFirst mechanism diagnostic on CoverageQA DEV only, separate from the method.
Run as a module with 'llada_smoke 0' then 'llada_fork 0' (or dream).
Score with 'llada_score' or 'dream_score'. Never pool A and B for Recall@8.
"""

import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from experiments.reach_dev.pool.lfcode import first, run_first as rf
from experiments.reach_dev.pool.m3lf import policy, run

K, BASE, FRESH = 8, 1, 303


def manifest():
    cfg = json.loads(Path("configs/split_manifest.json").read_text())["splits"][
        "coverageqa"
    ]
    ids = set(cfg["dev_touched"] + cfg["val_unseen"])
    assert len(ids) == 50 and not ids.intersection(cfg["test_unseen"])
    return ids


def source(tag, qid):
    assert qid in manifest()
    base = Path("first_dev" + tag) / f"dev50_chat_template_{BASE}_{qid}_openfirst.json"
    data = base.read_bytes()
    a = json.loads(data)
    assert (a["data"], a["prompt_mode"], a["id"], a["model"], a["seed"], a["arm"]) == (
        "dev50",
        "chat_template",
        qid,
        tag[1:] or "llada",
        BASE,
        "openfirst",
    )
    assert len(a["ids"]) == len(a["order"]) == K and a["kind"] == "closed"
    n = 64 - 2 * ((a["look_rows"] + 7) // 8)
    assert all(
        len(x) == len(o) == n and o[0] == 1 and max(o) == n // 2
        for x, o in zip(a["ids"], a["order"])
    )
    return a, hashlib.sha256(data).hexdigest()


class Replay(first.First):
    """Use a fresh random stream for every draw, including step 1's other cell."""

    def __init__(self, seen, heads):
        super().__init__(seen, None, lead=16)
        self.heads = heads
        self.steps = 0

    def tokens(self, original):
        draw = super().tokens(original)

        def sample(logits, **kw):
            out = draw(logits, **kw)
            self.steps += 1
            if self.steps == 1:
                x = out["x0"].clone()
                assert len(x) == len(self.heads) == K
                x[:, 0] = torch.as_tensor(self.heads, device=x.device)
                out["x0"] = x
                for key in ("raw", "sample", "rank"):
                    out[f"chosen_{key}_probs"] = out[f"{key}_probs"].gather(
                        -1, x[..., None]
                    )[..., 0]
            return out

        return sample


def generate(tag, model, tok, proto, table, seen, item, seed, arm, data, mode):
    from src.metrics.knowledge import match_coverageqa_group

    assert (data, mode, arm) == ("dev50", "chat_template", "headfork")
    assert seed in (BASE, FRESH)
    a, digest = source(tag, item["id"])
    n = len(a["ids"][0])
    heads = [x[0] for x in a["ids"]]
    # Only the first ids and the canvas length enter the decoder. Keep STOPs.
    s = Replay(seen, heads)
    with (
        patch.object(policy, "lfstart2", lambda: s),
        patch.dict(run.SIZE, {data: (n, n // 2)}),
    ):
        row = rf.run_open.plain(
            model, tok, proto, table, seen, item, seed, "lfstart2", data, mode
        )
    assert (
        s.steps == n // 2
        and [x[0] for x in row["ids"]] == heads
        and all(o[0] == 1 for o in row["order"])
    )
    groups = [
        match_coverageqa_group(t, item["answers"], item.get("category")) if t else None
        for t in row["texts"]
    ]
    return dict(
        row,
        arm=arm,
        groups=groups,
        gold_count=len(item["answers"]),
        source_sha256=digest,
        source_seed=BASE,
        decoder_rows=K * s.steps,
    )


def contrast(a, b):
    """Moment contrasts, not a ratio. Keep misses, including two misses."""
    assert len(a) == len(b) == K
    values = []
    for diag in [True, False]:
        pairs = [
            (x, y) for i, x in enumerate(a) for j, y in enumerate(b) if (i == j) == diag
        ]
        values.append(
            np.mean(
                [
                    (
                        x is not None and y is not None,
                        x is not None and x == y,
                        x is not None and y is not None and x != y,
                        (x is None) != (y is None),
                    )
                    for x, y in pairs
                ],
                axis=0,
            )
        )
    delta = values[0] - values[1]
    assert np.isclose(delta[0], -0.5 * delta[3]) and np.isclose(
        delta[1] - delta[0], -delta[2]
    )
    return np.array([delta[0], delta[1], -delta[2], values[0][2], values[1][2]])


def score(tag, folder):
    rows = []
    for q in sorted(manifest()):
        a, digest = source(tag, q)
        b = json.loads(
            (folder / f"dev50_chat_template_{FRESH}_{q}_headfork.json").read_text()
        )
        assert (
            b["source_sha256"] == digest
            and b["source_seed"] == BASE
            and b["seed"] == FRESH
            and b["arm"] == "headfork"
        )
        assert all(
            a[k] == b[k]
            for k in (
                "id",
                "split",
                "data",
                "prompt_mode",
                "model",
                "backend",
                "gold_count",
            )
        )
        assert len(b["ids"]) == len(b["order"]) == K
        assert all(
            i[0] == j[0]
            and o[0] == 1
            and len(i) == len(j) == len(o)
            and max(o) == len(o) // 2
            for i, j, o in zip(a["ids"], b["ids"], b["order"])
        )
        rows.append(contrast(a["groups"], b["groups"]))
    x = np.array(rows)
    idx = np.random.default_rng(42).integers(0, len(x), (5000, len(x)))
    stats = np.vstack((x.mean(0), np.percentile(x[idx].mean(1), [2.5, 97.5], axis=0))).T
    keys = [
        "var_hit",
        "var_correct_group",
        "gain_independent",
        "distinct_shared",
        "distinct_independent",
    ]
    return dict(n=len(x), estimate_lo_hi=dict(zip(keys, stats.tolist())))


def main(name, part="0"):
    model, action = name.split("_")
    assert model in ("llada", "dream") and part in ("0", "1")
    tag = "_dream" if model == "dream" else ""
    folder = Path("headfork_dev" + tag)
    if action == "score":
        print(json.dumps(score(tag, folder), indent=2))
        return
    assert action in ("smoke", "fork")
    for q in manifest():
        source(tag, q)
    rf.llada.sample_candidates_and_rank_stats = (
        rf.ml.sample_candidates_and_rank_stats
    ) = rf.lean
    rf.night.PLANS = {
        name: [
            (
                str(folder),
                "dev50",
                rf.T,
                [FRESH],
                "headfork",
                None,
                3 if action == "smoke" else 0,
            )
        ]
    }
    # Require faithful same-noise replay before spending a full batch on fresh noise.
    checked = set()

    def verified(model, tok, proto, table, seen, item, seed, arm, data, mode):
        args = (model, tok, proto, table, seen, item)
        if len(checked) < 3:
            control = generate(tag, *args, BASE, arm, data, mode)
            old, _ = source(tag, item["id"])
            if any(old[k] != control[k] for k in ("ids", "order", "groups", "texts")):
                raise SystemExit("same-noise replay mismatch: " + item["id"])
            checked.add(item["id"])
            print("same-noise replay OK", item["id"], flush=True)
        return generate(tag, *args, seed, arm, data, mode)

    rf.night.generate = verified
    torch.empty = rf.room
    rf.night.main(name, part)


if __name__ == "__main__":
    main(*sys.argv[1:])
