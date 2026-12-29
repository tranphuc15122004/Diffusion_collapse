"""Bootstrap prompts, averaging matched-seed differences within each prompt."""
import json
from statistics import mean
import numpy as np

from experiments.reach_dev.pool.lfcode.b200_report import similar, key as sim_key
from experiments.reach_dev.pool.lfcode.night_tables import interval
from experiments.reach_dev.pool.m3lf.analyze import acc, rec, grp, equal
from experiments.reach_dev.pool.m3lf.open_text import score
from src.metrics.knowledge import classify_open_outcome_symmetric
from src.metrics.h1_h2 import per_sample_fourgram_repeat
from .run import ARMS, OUT, SEEDS, SIZES, load_rows, plan, resolve, save


def stats(r, sims):
    values = {"seq": r["cost"]["sequences"], "sec": r["seconds"]}
    if r["data"] == "covtest":
        values.update(Acc=acc(r), R8=rec(r), Ans=grp(r))
    else:
        o = score(r["texts"], sims[sim_key(r)])
        picks = [t.strip() for t in r["texts"]]
        bad = [classify_open_outcome_symmetric(t) != "substantive" or
               per_sample_fourgram_repeat(t) >= .05 for t in picks]
        values.update(SVP=o["svp"], Ideas=o["distinct"], Broken=100*mean(bad),
                      UsablePairs=100*o["both_valid"], Rep=o["rep4"])
    if r["model"] == "sdar":
        values["Step1"] = mean(o[0] for o in r["order"])
    return values


def panel(rows, sims, model, data):
    ids = sorted({i for m, d, a, s, i in rows if (m, d) == (model, data)})
    if len(ids) != SIZES[data][0]:
        raise ValueError(f"Incomplete {model} {data}")
    raw = lambda a, i, s: rows[model, data, a, s, i]
    by = {a: {(i, s): stats(raw(a, i, s), sims) for i in ids for s in SEEDS} for a in ARMS}
    means, contrasts = {}, {}
    for a in ARMS:
        vals = by[a]
        means[a] = {k: mean(float(v[k]) for v in vals.values()) for k in next(iter(vals.values()))}
        if a == "scout":
            continue
        diffs = {k: interval([mean(by["scout"][i,s][k] - vals[i,s][k] for s in SEEDS) for i in ids])
                 for k in means[a] if k not in ("sec", "seq")}
        if data == "covtest":
            diffs["MatchedAns"] = interval([mean(equal(raw("scout", i, s), raw(a, i, s))
                                                  for s in SEEDS) for i in ids])
        contrasts["scout - "+a] = diffs
    return {"n": len(ids), "means": means, "paired95": contrasts}


def report():
    tasks = plan()
    rows = load_rows(tasks)
    if len(rows) != len(tasks):
        raise RuntimeError("Incomplete run. Use pack to export partial rows.")
    file = OUT/"sims.json"
    sims = json.loads(file.read_text()) if file.exists() else {}
    if any(sim_key(r) not in sims for r in rows.values() if r["data"] == "inftest"):
        similar(list(rows.values()), sims, resolve("bge"))
        save(file, sims)
    result = {}
    lines = ["# SCOUT on block diffusion", "", "Eight drafts, seeds 404 and 505. "
             "95% paired intervals resample questions or prompts 20,000 times after averaging seeds. "
             "Step1 is the mean step committing token 1. Seconds include worker contention."]
    for m, d in dict.fromkeys((m, d) for m, d, *_ in tasks):
        p = result[m+"/"+d] = panel(rows, sims, m, d)
        lines += ["", f"## {m} / {d} (n={p['n']})", ""]
        for group in ("means", "paired95"):
            vals = p[group]
            keys = list(next(iter(vals.values())))
            lines += ["| "+group+" | "+" | ".join(keys)+" |", "|---|"+"---:|"*len(keys)]
            for name, numbers in vals.items():
                def fmt(v):
                    return f"{v:.4f}" if group == "means" else f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
                lines.append("| "+name+" | "+" | ".join(fmt(numbers[k]) for k in keys)+" |")
            lines.append("")
    save(OUT/"summary.json", result)
    (OUT/"BANG.md").write_text("\n".join(lines))
    (OUT/"error.log").unlink(missing_ok=True)
    print("\n".join(lines))
