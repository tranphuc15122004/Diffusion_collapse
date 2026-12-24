"""Read only archived DEV50 hand interventions and natural trajectories on A30."""

from pathlib import Path
import json

import numpy as np

for model, dirname in (("llada", "night_log"), ("dream", "night_log_dream")):
    path = Path(dirname)

    def arm(a):
        cells = [
            json.loads(f.read_text())
            for f in sorted(path.glob("dev50_chat_template_1_covqa_*_" + a + ".json"))
        ]
        assert len(cells) == len(set(c["id"] for c in cells)) == 50
        assert all(
            c["model"] == model and c["seed"] == 1 and c["data"] == "dev50"
            for c in cells
        )
        return cells

    data = arm("hand")
    B = np.random.default_rng(42).integers(0, 50, (5000, 50))
    print(model)
    for how in [
        "one1",
        "one2",
        "one3",
        "one4",
        "one8",
        "one16",
        "all1",
        "all2",
        "all4",
        "all8",
        "all16",
        "newline2",
    ]:
        x = np.log([c["first"][how][0] / c["first"]["none0"][0] for c in data])
        print(
            how,
            np.round(
                np.exp([x.mean(), *np.quantile(x[B].mean(axis=1), [0.025, 0.975])]), 3
            ),
        )
    for a in ("log_det", "log_lfstart2"):
        samples = []
        rows = arm(a)
        assert {c["id"] for c in rows} == {c["id"] for c in data}
        for c in rows:
            assert len(c["order"]) == 8
            for i, o in enumerate(c["order"]):
                b = c["first"][o[0] - 1][i]
                assert b[0]
                samples.append(
                    [
                        o[0],
                        b[3],
                        b[4],
                        float(b[1]) / c["first"][0][i][1],
                    ]
                )
        s, near, txt, ratio = np.array(samples).T
        print(
            a,
            "first step",
            sum(s == 1),
            "early boundary",
            sum(near <= 2),
            sum(near <= 4),
            "no lexical&near",
            sum((near <= 4) & (txt == 0)),
            "none",
            sum(near == 64),
            "geomean",
            np.exp(np.log(ratio).mean()).round(3),
        )
