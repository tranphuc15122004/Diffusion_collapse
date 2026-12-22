"""CPU-only audit of the downloaded pilot. No inference and no evaluation of held-out prompts.
modal run -w results/modal_pcd101/audit.json scripts/audit_modal_pcd101.py::audit
"""
from pathlib import Path
from collections import Counter
from statistics import fmean
import json
import gzip
import runpy
import math
import modal

app = modal.App("pcd101-audit")
root = Path(__file__).resolve().parents[1]
base = root / "experiments/reach_dev/colab_runs"
image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.3.4")
for file in ("src/metrics/knowledge.py", "src/metrics/stats.py",
             "configs/split_manifest.json", "data/frozen/coverageqa.jsonl"):
    image = image.add_local_file(root / file, remote_path="/audit/" + Path(file).name)
for arm in ("partner", "four", "replay"):
    image = image.add_local_dir(root / "results/modal_pcd101" / arm, remote_path="/audit/" + arm)
image = image.add_local_dir(base / "20261218_151417/results/cells", remote_path="/audit/refs",
    ignore=lambda p: not Path(p).name.startswith("101_"))
image = image.add_local_dir(base / "leftruns/lf19/refine/cells", remote_path="/audit/lf",
    ignore=lambda p: not (Path(p).name.startswith("101_") and Path(p).name.endswith("_LFstart2.json")))


@app.function(image=image, timeout=180, retries=0)
def audit():
    import numpy as np
    path = Path("/audit")
    stats = runpy.run_path(str(path / "stats.py"))
    match = runpy.run_path(str(path / "knowledge.py"))["match_coverageqa_group"]
    ci, eh = stats["bootstrap_ci"], stats["exact_hypergeometric_expected_groups"]
    read = lambda f: json.loads((path/f).read_text())
    ids = sorted(read("split_manifest.json")["splits"]["coverageqa"]["dev_touched"])
    questions = {x["id"]: x for x in map(json.loads, (path/"coverageqa.jsonl").read_text().splitlines())
                 if x["id"] in ids}
    assert len(ids) == len(questions) == 30
    arms = ["four","partner","LFstart2","det","egi","tlc10","pl15","m3","rcd05","risk","v2","pac"]
    cells, traces, replay, checks = {}, {}, [], []
    for arm in ("four","partner","replay"):
        assert read(arm+"/complete.json")["cells"] == 30
        assert read(arm+"/metadata.json")["device"] == "NVIDIA L4"
    for arm in arms:
        folder = arm if arm in ("four","partner") else ("lf" if arm=="LFstart2" else "refs")
        group = cells[arm] = {}
        for j in range(30):
            name = f"{folder}/101_{j:02}_{arm}"
            c = read(name+".json")
            pid = c["id"]
            assert pid not in group and pid in questions
            q = questions[pid]
            assert (c["arm"],c["seed"],c["nfe"],c["gold_count"]) == (arm,101,32,len(q["answers"]))
            assert len(c["groups"]) == len(c["order"]) == len(c["ids"]) == 8
            assert [match(t,q["answers"],q.get("category")) for t in c["texts"]] == c["groups"], (pid,arm)
            assert all(sorted(t) == [1 + k//2 for k in range(64)] for t in c["order"])
            group[pid] = c
            if arm in ("four","partner"):
                with np.load(path/(name+".npz"),allow_pickle=False) as tr:
                    names = tr["skip_reason_vocab"].tolist()
                    assert sorted(zip(tr["step_idx"], tr["draw_idx"])) == [(t,r) for t in range(32) for r in range(8)]
                    assert not c["telemetry"]["pcd_nonfinite_steps"]
                    arr = {col:tr[col].tolist() for col in tr.files if col!="skip_reason_vocab"}
                    for k in range(256):
                        row = {col:v[k] for col,v in arr.items()}
                        t,r = row["step_idx"], row["draw_idx"]
                        L,R = row["lead_L"], row["right_R"]
                        o = c["order"][r]
                        g = None if R < 0 else f"{int(o[L]==t+1)}{int(o[R]==t+1)}"
                        row.update(id=pid,draw=r,step=t,group=g,hit=c["groups"][r] is not None,
                                   signal_reason=names[row["skip_reason_id"]])
                        assert math.isfinite(row["w"]) and 0 <= row["w"] <= .500001
                        assert row["exp_D_Q"] <= row["exp_D_P"]+1e-6
                        if arm=="four":
                            assert abs(row["tv_delay"]-row["d0"]-row["d1"])<1e-10
                            assert t<=29 or row["d0"]==0
                            assert not (row["stop_blocked0"] and row["d0"]>0)
                        else:
                            row.update(d1=row["d"],stop_blocked1=row["signal_reason"]=="risk_guard_blocked")
                        traces.setdefault(arm,[]).append(row)
    for j in range(30):
        with gzip.open(path/f"replay/101_{j:02}_replay.json.gz","rt") as f:
            rr,cc = json.load(f)
            assert len(rr)==256 and len(cc)==32
            for x in rr:
                lf = cells["LFstart2"][x["id"]]
                order, tok = lf["order"][x["draw"]], lf["ids"][x["draw"]]
                t=x["step"]
                B=min((i for i,o in enumerate(order) if o<=t and tok[i] in (126081,126348)), default=64)
                assert x["B"]==B
                if t<31:
                    L=next((i for i,o in enumerate(order) if i<B and o>t),-1)
                    R=L+1 if L>=0 and L+1<B and order[L+1]>t else -1
                    assert (x["lead_L"],x["right_R"])==(L,R)
                assert abs(x["tv_delay"]-x["d0"]-x["d1"]) < 1e-10
            replay.extend(rr)
            checks.extend(cc)
    assert len({(r["id"],r["draw"],r["step"]) for r in replay})==7680
    for pid in ids:
        assert len({(a[pid]["item_seed"],a[pid]["revision"]) for a in cells.values()})==1
    def hits(c):
        return [x for x in c["groups"] if x is not None]
    def measures(c):
        h=hits(c)
        u=len(set(h))
        return dict(acc=len(h)/8,recall=u/c["gold_count"],distinct=u,hits=len(h),
                    dup=len(h)-u,zero=int(not h),single=int(u==1))
    def compare(a,b):
        left,right=cells[a],cells[b]
        qrows=[]
        for pid in ids:
            x,y=left[pid],right[pid]
            h,k=hits(x),hits(y)
            m=min(len(h),len(k))
            row=dict(id=pid,question=questions[pid]["question"],gold=x["gold_count"],m=m,
                     delta_eh=eh(h,m)-eh(k,m),eh_a=eh(h,m),eh_b=eh(k,m),
                     **{"delta_"+key:v-measures(y)[key] for key,v in measures(x).items()},
                     **{"changed_"+key:sum(v!=w for v,w in zip(x[key],y[key])) for key in ("groups","texts","order","ids")})
            qrows.append(row)
        metrics = {key:ci([r[key] for r in qrows]) for key in
                   ("delta_acc","delta_recall","delta_eh","delta_distinct","eh_a","eh_b")}
        metrics.update(informative=sum(r["m"]>=2 for r in qrows),
                       **{f"changed_{key}":sum(r[f"changed_{key}"] for r in qrows) for key in ("groups","texts","order","ids")})
        for key in ("delta_acc","delta_eh","delta_recall"):
            metrics[key]["wins"]=sum(x[key]>1e-10 for x in qrows)
            metrics[key]["losses"]=sum(x[key]<-1e-10 for x in qrows)
        metrics["rows"]=qrows
        return metrics
    out = dict(absolute={},paired={},diagnostics={})
    for a in arms:
        m=[measures(cells[a][i]) for i in ids]
        out["absolute"][a]={key:(fmean if key in ("acc","recall") else sum)(r[key] for r in m) for key in m[0]}
        out["paired"][a]=compare("four",a)
    out["lf_egi"]=compare("LFstart2","egi")
    out["lf_det"]=compare("LFstart2","det")
    out["lf_tlc"]=compare("LFstart2","tlc10")
    def dist(vals):
        if not vals:return dict(n=0)
        return dict(n=len(vals),mean=fmean(vals),total=math.fsum(vals),median=float(np.median(vals)),
                    p95=float(np.percentile(vals,95)),maximum=max(vals))
    def short(r):
        return {k:r[k] for k in ("id","draw","step","hit","group","w","p","rho","rho0","d0","d1","switch_prob",
                "e_R","D01","D00","d_C","d_F","proposed_d0","stop_blocked0","stop_blocked1") if k in r}
    def count(rs):
        return dict(rows=len(rs),draws=len({(r["id"],r["draw"]) for r in rs}),prompts=len({r["id"] for r in rs}))
    for name, rows in [*traces.items(),("replay",replay)]:
        pos=[r for r in rows if r["w"]>0]
        active=[r for r in rows if r["d"]>0 or r.get("d0",0)>0]
        aux=out["diagnostics"][name]=dict(n=len(rows),positive=count(pos),active=count(active),
                w_positive=dist([r["w"] for r in pos]),groups_at_positive=Counter(r["group"] for r in pos),
                d1=dist([r["d"] for r in rows if r["d"]>0]),kl_delay=sum(r["kl_delay"] for r in rows),
                kl_floor=sum(r["kl_floor"] for r in rows),floor_rate=fmean(r["floor_active"] for r in rows),
                phase=Counter(r["step"]//8 for r in pos),positive_events=list(map(short,pos)))
        for i in (0,1):
            if name=="partner" and i==0: continue
            opp=[r for r in rows if r["right_R"]>=0 and 4<=r["step"]<=29+i]
            sources=[r for r in opp if r["group"]==f"{i}1"]
            attempt=[r for r in opp if r["w"]>0 and r.get(f"attempt{i}",True)]
            blocked=[r for r in attempt if r.get(f"stop_blocked{i}",r["signal_reason"]=="risk_guard_blocked")]
            ambiguous=[r for r in attempt if r.get(f"ambiguous{i}",r["signal_reason"]=="risk_sign_ambiguous")]
            key=f"d{i}" if name!="partner" else "d"
            acted=[r for r in attempt if r[key]>0]
            srcpos=[r for r in sources if r["w"]>0]
            aux[f"branch{i}"]=dict(opportunity=count(opp),sources=count(sources),attempts=count(attempt),
                source_positive=count(srcpos),source_events=list(map(short,srcpos)),
                source_reasons=Counter(r["signal_reason"] for r in sources),
                blocked=count(blocked),ambiguous=count(ambiguous),acted=count(acted),
                reasons=Counter(r["signal_reason"] for r in opp),
                d=dist([r[key] for r in acted]),
                mass_proposed=None if name=="partner" else sum(r[f"proposed_d{i}"] for r in attempt),
                blocked_events=list(map(short,blocked)),
                zero_cost=None if name=="partner" else sum(r["D01" if not i else "d_C"]==r["D00" if not i else "d_F"]==0 for r in acted))
            if name=="replay":
                aux[f"branch{i}"]["source_stop"]=sum(r["R_is_stop"] for r in sources)
                aux[f"branch{i}"]["source_reasons_by_stop"]={str(v):Counter(r["signal_reason"] for r in sources if r["R_is_stop"]==v) for v in (True,False)}
                aux[f"branch{i}"]["rho_at_positive"]=dist([r["rho" if i else "rho0"] for r in attempt])
                aux[f"branch{i}"]["mass_if_beta_infinite"]=sum((r["p"]*r["rho"] if i else (1-r["p"])*r["rho0"]) for r in acted)
    out["fidelity"]={k:dist([abs(r[k]) for r in checks]) for k in ("binding_diff","kl_abs_error","tv_abs_error","pos0_abs_error","written_outside_nucleus")}
    out["fidelity"]["off_support_steps"]=sum(r["written_outside_nucleus"]>0 for r in checks)
    out["fidelity"]["binding_changed"]=sum(r["binding_diff"]!=0 for r in checks)
    out["fidelity"]["off_support_prompts"]=len({r["id"] for r in checks if r["written_outside_nucleus"]})
    lookup=lambda rows:{(r["id"],r["draw"],r["step"]):r for r in rows}
    f,p=map(lambda a:lookup(traces[a]),("four","partner"))
    out["changed_step_fields"]={key:sum(f[k][key]!=p[k][key] for k in f) for key in ("group","w","p","d","lead_L","right_R")}
    out["first_diffs"]=[]
    for pid in ids:
        for i,(a,b) in enumerate(zip(cells["four"][pid]["order"],cells["partner"][pid]["order"])):
            if a!=b:
                t=min(min(x,y) for x,y in zip(a,b) if x!=y)-1
                out["first_diffs"].append(dict(four=short(f[pid,i,t]),partner=short(p[pid,i,t]),
                     four_text=cells["four"][pid]["texts"][i],partner_text=cells["partner"][pid]["texts"][i]))
    out["reference_exceptions"]=[short(r) for r in replay if r["switch_prob"]>0]
    # RNG for positions is shared within one prompt. Track extra scalar group draws.
    # Every nonterminal row consumes the same M DP uniforms, plus one if L exists.
    offsets={}
    for pid in ids:
        offset=0
        for t in range(31):
            for i in range(8):
                key=(pid,i,t)
                offsets[key]=offset
                offset+=int(f[key]["lead_L"]>=0)-int(p[key]["lead_L"]>=0)
    rescued=[]
    for d in out["first_diffs"]:
        event=d["four"]
        pid,i,t=event["id"],event["draw"],event["step"]
        d["offset"]=offsets[pid,i,t]
        tok=cells["four"][pid]["ids"][i]
        stop=next((j for j,x in enumerate(tok) if x in (126081,126348)),64)
        order4=cells["four"][pid]["order"][i]
        order3=cells["partner"][pid]["order"][i]
        d["before_stop_changes"]=sum(a!=b for a,b in zip(order4[:stop],order3[:stop]))
        d["stop"]=stop
        if event["d0"]>0:
            l,r=f[pid,i,t]["lead_L"],f[pid,i,t]["right_R"]
            d.update(positions=[l,r],tokens=tok[l:r+1],orders3=[order3[l],order3[r]],
                     orders4=[order4[l],order4[r]],question=questions[pid]["question"],
                     u0=event["d0"]/((1-event["p"])*event["rho0"]))
            if not event["hit"]:
                rescued.append((pid,i))
    # Sensitivity: only the observed direct 01 -> 00 mismatches can be relabelled.
    # This is an oracle for that fixed subset, not a population bound.
    assert len(set(pid for pid,i in rescued))==len(rescued)
    vals=[r["delta_acc"]+(1/8 if r["id"] in dict(rescued) else 0) for r in out["paired"]["det"]["rows"]]
    out["rescue_acc_ci"]=ci(vals)
    for ref in ("egi","tlc10"):
        best=[]
        for pid in ids:
            x,y=hits(cells["four"][pid]),hits(cells[ref][pid])
            n=cells["four"][pid]["gold_count"]
            choices=[x]
            if pid in dict(rescued):
                choices.extend(x+[g] for g in range(n))
            def value(h):
                m=min(len(h),len(y))
                return eh(h,m)-eh(y,m)
            best.append((max(map(value,choices)),max(len(set(h))-len(set(y)) for h in choices)/n))
        out["rescue_"+ref]=[fmean(col) for col in zip(*best)]
    out["guard_sensitivity"]={}
    for i in (0,1):
        src=[r for r in replay if r[f"opportunity{i}"] and r["group"]==f"{i}1"]
        def guard(r):
            a,b=(r["d_C"],r["d_F"]) if i else (r["D01"],r["D00"])
            if max(a,b)==0:return "both_zero"
            if abs(a-b)<1e-12:return "ambiguous"
            return "block" if b>a else "pass"
        ok=[r for r in src if guard(r) in ("pass","both_zero")]
        out["guard_sensitivity"][str(i)]=dict(
            all_sources=Counter(map(guard,src)),true_stop=Counter(guard(r) for r in src if r["R_is_stop"]),
            errors_passing=count([r for r in ok if not r["hit"]]),
            passing_without_stop=count([r for r in ok if not r["R_is_stop"]]),
            passes_by_reason=Counter(r["signal_reason"] for r in ok))
    # Post-hoc only. The first *final* STOP may not be committed at decision time.
    out["where"]={}
    for source,rows,ref in (("four",traces["four"],"four"),("replay",replay,"LFstart2")):
        bins={}
        for r in rows:
            if r["right_R"]<0 or not 4<=r["step"]<=29:
                continue
            pid,j=r["id"],r["draw"]
            tok=cells[ref][pid]["ids"][j]
            o=cells[ref][pid]["order"][j]
            L,R=r["lead_L"],r["right_R"]
            stop=next((k for k,x in enumerate(tok) if x in (126081,126348)),64)
            role="before" if R<stop else ("at" if R==stop else "after")
            for tag,use in (("structural",True),("positive",r["w"]>0),("source01",r["group"]=="01"),
                            ("active",r["d0"]>0)):
                if not use:continue
                record=bins.setdefault(tag,{}).setdefault(role,dict(n=0,wrong=0,d0=0.,d1=0.,left_first=0))
                record["n"]+=1
                record["wrong"]+=int(not r["hit"])
                record["d0"]+=r["d0"]
                record["d1"]+=r["d1"]
                record["left_first"]+=int(o[L]<o[R])
        out["where"][source]=bins
    out["strata"]={}
    for a in ("four","partner","egi","tlc10","det","risk","rcd05","LFstart2"):
        bins={}
        for lo,hi in [(1,5),(6,15),(16,100000)]:
            sub=[measures(x) for x in cells[a].values() if lo<=x["gold_count"]<=hi]
            if sub:
                bins[lo]=dict(n=len(sub),recall=fmean(x["recall"] for x in sub),
                              distinct=sum(x["distinct"] for x in sub),hits=sum(x["hits"] for x in sub))
        out["strata"][a]=bins
    return json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2)
