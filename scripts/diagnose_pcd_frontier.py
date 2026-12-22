"""Post-hoc, CPU-only analysis of the seed-101 floor ablation."""
import json
from pathlib import Path
from statistics import fmean

import modal

app = modal.App("pcd-completion-frontier-analysis")
base = Path(__file__).resolve().parents[1] / "results"
image = (modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.3.4")
         .add_local_file(base/"modal_pcd_v3/audits/101_frontier.json", remote_path="/d/audit.json")
         .add_local_dir(base/"modal_pcd_v3/101/frontier", remote_path="/d/frontier")
         .add_local_dir(base/"modal_pcd101_v2/reference", remote_path="/d/reference"))


@app.function(image=image, retries=0, timeout=120)
def diagnose():
    import numpy as np
    root = Path("/d")
    pairs = json.loads((root/"audit.json").read_text())["comparisons"]
    def influence(values):
        total = sum(r["eh"] for r in values)
        leave_out = {r["id"]: (total-r["eh"])/(len(values)-1) for r in values}
        return dict(min=min(leave_out.values()), max=max(leave_out.values()),
                    negative={k:v for k,v in leave_out.items() if v<0},
                    wins=sum(r["eh"]>0 for r in values), losses=sum(r["eh"]<0 for r in values))
    events = pairs["reference"]["first_changes"]
    trace = {}
    rows = {}
    for j in range(30):
        for arm in ("frontier", "reference"):
            stem = root/arm/f"101_{j:02}_{arm}"
            row = json.loads(stem.with_suffix(".json").read_text())
            rows[row["id"],arm] = row
            if arm == "frontier":
                with np.load(stem.with_suffix(".npz"), allow_pickle=False) as z:
                    trace[row["id"]] = {k:z[k] for k in
                        ("draw_idx","step_idx","eta_row","novel_l","ell_L","p_0","p")}
    for e in events:
        pid,r,t = e["id"],e["draw"],e["step"]
        z = trace[pid]
        idx, = np.flatnonzero((z["draw_idx"]==r)&(z["step_idx"]==t-1))
        e["eta"] = float(z["eta_row"][idx])
        e["new_time"],e["old_time"] = [rows[pid,a]["order"][r][e["left"]]
                                         for a in ("frontier","reference")]
    z = {key:np.concatenate([t[key] for t in trace.values()]) for key in trace[events[0]["id"]]}
    on = z["eta_row"]>0
    active = on & (z["p"]>z["p_0"]+1.e-10)
    def stats(mask):
        return dict(n=int(mask.sum()), lower=int((mask & (z["eta_row"]<.05)).sum()),
                    higher=int((mask & (z["eta_row"]>.05)).sum()),
                    eta_mean=float(z["eta_row"][mask].mean()))
    return json.dumps(dict(
        influence_vs_egi=influence(pairs["egi"]["by_prompt"]),
        floor_on=stats(on), active=stats(active), first_changes=len(events),
        at_head=sum(e["left"]==0 for e in events),
        later=sum(e["new_time"]>e["old_time"] for e in events),
        earlier=sum(e["new_time"]<e["old_time"] for e in events),
        lower=sum(e["eta"]<.05 for e in events),
        mean_eta=fmean(e["eta"] for e in events),
        stop_earlier=sum(e["new_stop"]<e["old_stop"] for e in events),
        mean_head_shift=fmean(x-y for (p,a),row in rows.items() if a=="frontier"
            for x,y in zip([r[0] for r in row["order"]],[r[0] for r in rows[p,"reference"]["order"]]))),
        indent=2, allow_nan=False)
