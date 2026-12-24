"""OpenFirst vs the repo F3 controls on CoverageQA DEV only. GPU 2 via go_queue.
Use llada_one or dream_one. Extra seeds require a fresh, complete passing audit.
"""

import sys

import torch
from experiments.reach_dev.pool.lfcode import run_first as rf
from experiments.reach_dev.pool.lfcode.openfirst_fork_dev import source, manifest
from experiments.reach_dev.rollout import ARMS


def generate(model, tok, proto, table, seen, item, seed, arm, data, mode):
    assert data == "dev50" and mode == "chat_template" and item["id"] in manifest()
    assert seed in (1, 2, 3) and arm in ("egi", "tlc10", "det", "openfirst")
    r = rf.counted(model, tok, proto, table, seen, item, seed, arm, data, mode)
    assert len(r["groups"]) == len(r["texts"]) == len(r["ids"]) == 8
    assert r["arm"] == arm and r["seed"] == seed
    if arm != "openfirst":
        assert r["cost"]["calls"] == 32 and r["cost"]["sequences"] == 256
        assert all(len(x) == 64 for x in r["ids"])
    else:
        assert r["cost"]["sequences"] <= 256 and all(o[0] == 1 for o in r["order"])
    return r


def main(name, part):
    model, phase = name.split("_")
    assert model in ("llada", "dream") and phase in ("one", "extra", "support", "det")
    assert (
        part == "0"
        and ARMS["egi"] == {"alg": "egi"}
        and ARMS["tlc10"] == {"alg": "tlc", "tlc_tpos": 1.0}
        and ARMS["det"] == {}
    )
    tag = "_dream" if model == "dream" else ""
    for q in manifest():
        source(tag, q)
    folder = "of_gate_dev" + tag
    if phase == "extra":
        from experiments.reach_dev.pool.lfcode.openfirst_gate_score import evaluate

        report = evaluate(model, [1], "dev_touched")
        if not report["pass_all"]:
            print("Gate closed", model, flush=True)
            return
        plan = [
            (folder, "dev50", rf.T, [2, 3], "openfirst det egi tlc10", "dev_touched", 0)
        ]
    else:
        split = "val_unseen" if phase == "support" else "dev_touched"
        # Use the same two-row draw grouping as OpenFirst even for Det.
        arms = "det" if phase == "det" else "det egi tlc10"
        plan = [(folder, "dev50", rf.T, [1], arms, split, 0)]
    rf.llada.sample_candidates_and_rank_stats = (
        rf.ml.sample_candidates_and_rank_stats
    ) = rf.lean
    rf.night.PLANS = {name: plan}
    rf.night.generate = generate
    torch.empty = rf.room
    rf.night.main(name, part)


if __name__ == "__main__":
    main(*sys.argv[1:])
