"""Optional one-seed CoverageQA DEV controls. No test or queue access.

Run with -m experiments.reach_dev.pool.lfcode.openfirst_controls_dev
and an explicit plan, e.g. llada_check 0, dream_check 0.
check = beta0 only, law = unflattened candidate prior, order = release
after step one, refs = EGI and post-nucleus Det. Existing cells are reused.
"""

import sys
from unittest.mock import patch

import torch

from experiments.reach_dev.pool.lfcode import run_first as rf
from experiments.reach_dev.pool.lfcode.openfirst_fork_dev import source, manifest

PLANS = {
    "check": "beta0",
    "law": "prior16",
    "order": "release1",
    "refs": "egi_paper det_post",
}
EXTRA = {"prior16": dict(heat=1.0, power=0.0, bare=1.0), "release1": {}}


class ReleaseAfterFirst(rf.openfirst.OpenFirst):
    """Identical step 1, including its other position, then plain LFstart2."""

    def order(self, solve):
        protected = super().order(solve)

        def choose(**kw):
            assert self.step >= 1
            return protected(**kw) if self.step == 1 else solve(**kw)

        return choose


def first_commit(c):
    return [
        [(i, t) for i, (t, s) in enumerate(zip(x, o, strict=True)) if s == 1]
        for x, o in zip(c["ids"], c["order"], strict=True)
    ]


def verify(a, b):
    assert a["kind"] == b["kind"] == "closed"
    assert a["cost"] == b["cost"] and a["look_rows"] == b["look_rows"]
    for k in ("tokens", "p", "odds"):
        assert a["options"][k] == b["options"][k]
    pairs, other = first_commit(a), first_commit(b)
    assert len(pairs) == len(other) == 8
    for x, y in zip(pairs, other):
        # On the observed shortened canvases, Dream writes one cell and
        # LLaDA two at step 1. Match the entire set of companion cells.
        assert x and y and x[0][0] == y[0][0] == 0 and x[1:] == y[1:]
    if b["arm"] == "release1":
        assert pairs == other and a["options"]["w"] == b["options"]["w"]
    else:
        assert b["arm"] in ("beta0", "prior16")
        assert all(x[0] != y[0] or x == y for x, y in zip(a["ids"], b["ids"]))


def generate(tag, model, tok, proto, table, seen, item, seed, arm, data, mode):
    assert (data, mode, seed) == ("dev50", "chat_template", 1)
    a, _ = source(tag, item["id"])
    cls = ReleaseAfterFirst if arm == "release1" else rf.openfirst.OpenFirst
    with patch.dict(rf.OPENERS, EXTRA), patch.object(rf.openfirst, "OpenFirst", cls):
        b = rf.counted(model, tok, proto, table, seen, item, seed, arm, data, mode)
    if arm in ("prior16", "beta0", "release1"):
        verify(a, b)
    return b


def main(name, part):
    model, plan = name.split("_")
    assert model in ("llada", "dream") and part in ("0", "1") and plan in PLANS
    tag = "_dream" if model == "dream" else ""
    for q in manifest():
        source(tag, q)
    rf.llada.sample_candidates_and_rank_stats = (
        rf.ml.sample_candidates_and_rank_stats
    ) = rf.lean
    rf.night.PLANS = {
        name: [("first_dev" + tag, "dev50", rf.T, [1], PLANS[plan], None, 0)]
    }
    rf.night.generate = lambda *args: generate(tag, *args)
    torch.empty = rf.room
    rf.night.main(name, part)


if __name__ == "__main__":
    main(*sys.argv[1:])
