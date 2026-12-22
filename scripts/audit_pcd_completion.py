"""CPU-only Modal gate. Mount downloaded DEV files, never the hidden split or model."""
import json
from pathlib import Path
import runpy
from statistics import fmean
import modal

app = modal.App("pcd-completion-audit")
ROOT = Path(__file__).resolve().parents[1]
REV = "08b83a6feb34df1a6011b80c3c00c7563e963b07"
ARMS = ("safe", "collision", "joint", "bound", "boost", "frontier")
image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.3.4")
for rel in ("src/metrics/knowledge.py", "src/metrics/stats.py",
            "configs/split_manifest.json", "data/frozen/coverageqa.jsonl"):
    image = image.add_local_file(ROOT / rel, remote_path="/a/" + Path(rel).name)
archive = ROOT / "experiments/reach_dev/colab_runs"
for remote, local in (
    ("refs", "20261218_151417/results/cells"),
    ("old", "llada_continued/round2/cells"),
    ("ext", "leftruns/lf19/baselines/cells"),
    ("refine", "leftruns/lf19/refine/cells"),
    ("replicate", "leftruns/lf19/replicate/cells"),
):
    image = image.add_local_dir(archive/local, remote_path="/a/" + remote,
        ignore=lambda p: not (Path(p).name.startswith(("101_", "202_", "404_"))
            and Path(p).name.endswith(("_det.json","_egi.json","_tlc10.json","_m3.json","_pl15.json",
                                       "_rcd05.json","_risk.json","_v2.json","_LFstart2.json"))))
for arm in ("reference", "nonstop", "wait"):
    image = image.add_local_dir(ROOT/"results/modal_pcd101_v2"/arm, remote_path="/a/" + arm)
image = image.add_local_dir(ROOT/"results/modal_pcd_v3", remote_path="/a/v3",
    ignore=lambda p: not (str(p).endswith((".npz",".json")) and
                          Path(p).parent.name in ARMS and
                          Path(p).parent.parent.name in ("101","202","404")))
for name in ("boost", "nonstop"):
    snapshot = ROOT/"results/a30_pcd/101"/name
    if (snapshot/"complete.json").is_file():
        image = image.add_local_dir(snapshot, remote_path=f"/a/a30/{name}")


@app.function(image=image, timeout=240, retries=0)
def audit(arm: str, pooled: bool = False, a30: bool = False):
    import numpy as np
    if arm not in ARMS or (a30 and (arm != "boost" or pooled)):
        raise ValueError(arm)
    root = Path("/a")
    def read(path):
        return json.loads((root / path).read_text())
    stats = runpy.run_path("/a/stats.py")
    match = runpy.run_path("/a/knowledge.py")["match_coverageqa_group"]
    eh = stats["exact_hypergeometric_expected_groups"]
    ids = sorted(read("split_manifest.json")["splits"]["coverageqa"]["dev_touched"])
    q = {x["id"]: x for x in map(json.loads, (root/"coverageqa.jsonl").read_text().splitlines())
         if x["id"] in ids}
    assert len(ids) == len(q) == 30
    seeds = [101, 202, 404] if pooled else [101]
    opponents = ["det", "egi", "tlc10", "pl15", "m3", "rcd05", "risk", "v2", "LFstart2"]
    if not pooled:
        opponents.extend(["reference", "nonstop", "wait"])
    if a30 and (root/"a30/nonstop/complete.json").is_file():
        opponents.append("nonstop_a30")
    cells, diagnostics = {}, {}
    for seed in seeds:
        folder = f"a30/{arm}" if a30 else f"v3/{seed}/{arm}"
        meta = read(folder + "/metadata.json")
        device, version = ("NVIDIA A30", "2.9.1+cu128") if a30 else ("NVIDIA L4", "2.6.0+cu124")
        assert (meta["config"]["solver_mode"],meta["revision"],meta["precision"],meta["device"],
                meta["seed"],meta["arm"],meta["steps"],meta["draws"],meta["torch"]) == (
            "paired_"+arm,REV,"bf16",device,seed,arm,32,8,version)
        if a30:
            assert meta["transformers"] == "4.57.3"
        assert read(folder + "/complete.json")["cells"] == 30
        traces = []
        history = {}
        for name in [arm, *opponents]:
            file_arm = "nonstop" if name == "nonstop_a30" else name
            if name == arm:
                path = folder
            elif name == "nonstop_a30":
                path = "a30/nonstop"
                other = read(path + "/metadata.json")
                assert all(meta[k] == other[k] for k in meta if k not in ("arm", "config"))
                assert other["arm"] == "nonstop" and other["config"]["solver_mode"] == "paired_nonstop"
                assert read(path + "/complete.json")["cells"] == 30
            elif name in ("reference","nonstop","wait"):
                path = name
            elif name == "LFstart2":
                path = "refine" if seed != 404 else "replicate"
            elif seed == 404:
                path = "old" if name in ("det","risk","v2","rcd05") else "ext"
            else:
                path = "refs"
            rows = cells[seed,name] = {}
            for j in range(30):
                stem = f"{path}/{seed}_{j:02}_{file_arm}"
                c = read(stem + ".json")
                if name == arm or name == "nonstop_a30":
                    assert c["backend"] == ("ssh_a30_bf16" if a30 else "modal_l4_bf16")
                pid = c["id"]
                assert pid not in rows and pid in q
                assert (c["seed"],c["arm"],c["revision"],c["nfe"],c["gold_count"]) == (
                    seed,file_arm,REV,32,len(q[pid]["answers"]))
                assert len(c["groups"]) == len(c["texts"]) == len(c["order"]) == len(c["ids"]) == 8
                assert all(sorted(order) == [j//2+1 for j in range(64)] for order in c["order"])
                assert [match(t,q[pid]["answers"],q[pid].get("category")) for t in c["texts"]] == c["groups"]
                assert c["item_seed"] == cells[seed,arm].get(pid,c)["item_seed"]
                hits = [x for x in c["groups"] if x is not None]
                rows[pid] = dict(c,h=hits,acc=len(hits)/8,rec=len(set(hits))/c["gold_count"],
                                 distinct=len(set(hits)))
                if name != arm:
                    continue
                assert not c["telemetry"]["pcd_nonfinite_steps"]
                with np.load(root/(stem+".npz"),allow_pickle=False) as z:
                    t = {k:z[k] for k in ("step_idx","draw_idx","attempt0","stop_blocked0","ambiguous0",
                        "moved0","moved1","source01","source11","w0","ns_score","gain0","theta0",
                        "future_loss","novel_l","repeat_r","matched_history","d0","d1","tv_delay",
                        "exp_D_Q","exp_D_P","kl_delay","kl_floor","proposed_d0","eta_row",
                        "attempt1","stop_blocked1","ambiguous1","proposed_d1","w","lead_L","right_R")}
                assert all(a.shape==(256,) and np.isfinite(a).all() for a in t.values())
                assert sorted(zip(t["step_idx"],t["draw_idx"])) == [(k,d) for k in range(32) for d in range(8)]
                assert np.all(t["exp_D_Q"]<=t["exp_D_P"]+1e-6)
                assert np.allclose(t["d0"]+t["d1"],t["tv_delay"],atol=1e-10,rtol=0)
                assert np.all(t["d0"][t["stop_blocked0"]|t["ambiguous0"]|(t["step_idx"]>=30)]==0)
                assert np.all(t["w0"]<=t["ns_score"]+1e-10)
                assert np.allclose(t["theta0"],4*t["gain0"]*t["w0"],rtol=0,atol=1e-10)
                for key in ("future_loss","novel_l","repeat_r"):
                    assert np.all((t[key]>=0)&(t[key]<=1))
                for k in (0,1):
                    assert np.all(~t[f"moved{k}"] | (t[f"source{k}1"] & (t[f"d{k}"]>0)))
                traces.append(t)
                history[pid] = t
            assert sorted(rows)==ids
        z = {k:np.concatenate([t[k] for t in traces]) for k in traces[0]}
        eligible = z["ns_score"]>0
        diagnostics[seed] = dict(
            **{k:float(z[k].sum()) for k in ("attempt0","stop_blocked0","ambiguous0","moved0",
                "moved1","d0","d1","kl_delay","kl_floor","proposed_d0","attempt1",
                "stop_blocked1","ambiguous1","proposed_d1")},
            positive_w=int((z["w"]>0).sum()),
            moved_draws=sum(len(set(t["draw_idx"][t["moved0"] | t["moved1"]])) for t in traces),
            moved_questions=sum(bool(np.any(t["moved0"] | t["moved1"])) for t in traces),
            positive_ns=int(eligible.sum()),positive_w0=int((z["w0"]>0).sum()),
            cold=int((eligible & (z["matched_history"]==1)).sum()),
            **{k+"_on_ns":float(z[k][eligible].mean()) if eligible.any() else None
               for k in ("novel_l","repeat_r","future_loss","w0","ns_score")},
            seconds=sum(c["seconds"] for c in cells[seed,arm].values()),
            peak_allocated_bytes=max(c["peak_allocated_bytes"] for c in cells[seed,arm].values()))
    def ci(x):
        return stats["bootstrap_ci"](x,n_boot=5000,seed=42)
    absolute = {name:{k:fmean(c[k] for s in seeds for c in cells[s,name].values())
                      for k in ("acc","rec","distinct")} for name in [arm,*opponents]}
    for name in absolute:
        against_egi = []
        for pid in ids:
            delta = []
            for s in seeds:
                h, ref = cells[s,name][pid]["h"], cells[s,"egi"][pid]["h"]
                m = min(len(h),len(ref))
                delta.append(eh(h,m)-eh(ref,m))
            against_egi.append(fmean(delta))
        absolute[name]["eh_vs_egi"] = ci(against_egi)
        absolute[name]["acc_vs_det"] = ci([fmean(
            cells[s,name][pid]["acc"] - cells[s,"det"][pid]["acc"] for s in seeds) for pid in ids])
    comparisons = {}
    for other in opponents:
        rows = []
        for pid in ids:
            for s in seeds:
                x,y = cells[s,arm][pid],cells[s,other][pid]
                m = min(len(x["h"]),len(y["h"]))
                rows.append(dict(id=pid,seed=s,m=m,acc=x["acc"]-y["acc"],rec=x["rec"]-y["rec"],
                    eh=eh(x["h"],m)-eh(y["h"],m),groups=x["distinct"]-y["distinct"]))
        comparisons[other] = {
            k:ci([fmean(v[k] for v in rows if v["id"]==pid) for pid in ids])
            for k in ("acc","rec","eh","groups")}
        comparisons[other]["informative"] = sum(r["m"]>=2 for r in rows)
        comparisons[other]["by_seed"] = {s:{k:fmean(v[k] for v in rows if v["seed"]==s)
                                           for k in ("acc","rec","eh")} for s in seeds}
        comparisons[other]["by_prompt"] = rows
        if (a30 and other == "nonstop_a30") or (not a30 and other in ("reference","nonstop","wait")):
            effects = dict(saved=0,lost=0,other_hit=0,changed_order=0,changed_text=0,
                           added_groups=0,lost_groups=0,earlier_stop_on_lost_hit=0)
            changes = []
            def stop(tokens):
                return next((i for i,v in enumerate(tokens) if v in (126081,126348)),len(tokens))
            for pid in ids:
                x,y = cells[101,arm][pid],cells[101,other][pid]
                effects["added_groups"] += len(set(x["h"])-set(y["h"]))
                effects["lost_groups"] += len(set(y["h"])-set(x["h"]))
                for r,(a,b) in enumerate(zip(x["groups"],y["groups"])):
                    effects["changed_order"] += x["order"][r]!=y["order"][r]
                    effects["changed_text"] += x["texts"][r]!=y["texts"][r]
                    effects["saved"] += a is not None and b is None
                    effects["lost"] += a is None and b is not None
                    effects["other_hit"] += a is not None and b is not None and a!=b
                    if x["order"][r] != y["order"][r]:
                        first = min(min(i,j) for i,j in zip(x["order"][r],y["order"][r]) if i!=j)-1
                        t = history[pid]
                        idx, = np.flatnonzero((t["step_idx"] == first) & (t["draw_idx"] == r))
                        l, right = int(t["lead_L"][idx]), int(t["right_R"][idx])
                        changes.append(dict(id=pid, draw=r, step=first+1, left=l, right=right,
                            before_stop=0<=right<stop(y["ids"][r]), moved=bool(t["moved0"][idx]),
                            old_group=b, new_group=a, old_text=y["texts"][r], new_text=x["texts"][r],
                            old_stop=stop(y["ids"][r]), new_stop=stop(x["ids"][r]),
                            w0=float(t["w0"][idx]), loss=float(t["future_loss"][idx]),
                            novelty=float(t["novel_l"][idx]), repeat=float(t["repeat_r"][idx])))
                    if a is None and b is not None:
                        effects["earlier_stop_on_lost_hit"] += stop(x["ids"][r]) < stop(y["ids"][r])
            comparisons[other]["effects"] = effects
            comparisons[other]["first_changes"] = changes
    drift = None
    if "nonstop_a30" in opponents:
        drift = {}
        for key in ("ids","order","texts","groups"):
            drift[key] = sum(x != y for pid in ids for x,y in zip(
                cells[101,"nonstop_a30"][pid][key],cells[101,"nonstop"][pid][key]))
    det = comparisons["det"]
    gates = dict(a3=det["acc"]["ci_low"]>=-.03 and det["rec"]["mean"]>0,
                 egi=comparisons["egi"]["eh"]["mean"]>0,
                 tlc10=comparisons["tlc10"]["rec"]["mean"]>0)
    return json.dumps(dict(arm=arm,seeds=seeds,revision=REV,n_questions=len(ids),device=device,
        diagnostics=diagnostics,absolute=absolute,comparisons=comparisons,gates=gates,
        nonstop_backend_differences=drift,
        promote=not pooled and not a30 and all(gates.values())),indent=2,allow_nan=False)
