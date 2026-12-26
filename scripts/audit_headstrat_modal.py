"""Validate Claude's completed cells, reproduce the locked estimator, and decompose effects on Modal CPU."""
import json
from pathlib import Path
import runpy
from statistics import fmean

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("headstrat-paired-audit")
img = modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.3.4")
for f in ("configs/split_manifest.json","data/frozen/coverageqa.jsonl","src/metrics/stats.py",
          "src/metrics/knowledge.py","experiments/reach_dev/headstrat/analyze.py"):
    img = img.add_local_file(ROOT/f,remote_path="/a/"+Path(f).name)
img = img.add_local_dir(ROOT/"results/headstrat_audit/cells",remote_path="/a/cells")


@app.function(image=img,timeout=300,retries=0)
def report(scope: str = "full", cohort: str = "original"):
    from collections import Counter
    import contextlib
    import io
    if scope not in ("preview","full","val_unseen","dev_touched"):
        raise ValueError(scope)
    selected = {"original":[808,909], "new":[1212,1313], "all":[808,909,1212,1313]}[cohort]
    path = Path("/a")
    locked = runpy.run_path("/a/analyze.py")
    value, arms = locked["value"],locked["ARMS"]
    stats = runpy.run_path("/a/stats.py")
    eh = stats["exact_hypergeometric_expected_groups"]
    def ci(values):
        return stats["bootstrap_ci"](values, n_boot=5000, seed=42)
    match = runpy.run_path("/a/knowledge.py")["match_coverageqa_group"]
    split = json.loads((path/"split_manifest.json").read_text())["splits"]["coverageqa"]
    labels = {i:s for s in ("dev_touched","val_unseen") for i in split[s]}
    items = {x["id"]:x for x in map(json.loads,(path/"coverageqa.jsonl").read_text().splitlines())
             if x["id"] in labels}
    assert len(labels)==len(items)==50
    rows = {}
    for f in (path/"cells").glob("*.json"):
        c = json.loads(f.read_text())
        key = s,i,a = c["seed"],c["id"],c["arm"]
        if s not in selected:
            continue
        assert key not in rows and a in arms and c["split"]==labels[i]
        assert f.name==f"{s}_{i}_{a}.json"
        assert c["revision"]=="08b83a6feb34df1a6011b80c3c00c7563e963b07"
        assert c["backend"]=="modal_NVIDIA L4_2.6.0+cu124"
        assert c["nfe"]==32 and c["gold_count"]==len(items[i]["answers"])
        assert len(c["ids"])==len(c["groups"])==len(c["order"])==len(c["texts"])==8
        assert all(len(ids)==64 and 126336 not in ids for ids in c["ids"])
        assert all(sorted(o)==[1+n//2 for n in range(64)] for o in c["order"])
        assert [match(t,items[i]["answers"],items[i].get("category")) for t in c["texts"]]==c["groups"]
        hits = [x for x in c["groups"] if x is not None]
        c.update(hitlist=hits,hits=len(hits),unique=len(set(hits)),dup=len(hits)-len(set(hits)))
        rows[key]=c
    def analyze(qids, seeds):
        keys=[(s,i) for i in sorted(qids) for s in seeds]
        assert all(len({rows[s,i,a]["item_seed"] for a in arms})==1 for s,i in keys)
        def mean_by_q(fun):
            return [fmean(fun(s,i) for s in seeds) for i in sorted(qids)]
        raw = {}
        for a in arms:
            all_cells=[rows[s,i,a] for s,i in keys]
            raw[a] = {k:fmean(float(value(c,k)) for c in all_cells)
                      for k in ("acc","recall","groups","heads","open0")}
            raw[a].update(total_groups=sum(c["unique"] for c in all_cells),
                          hits=sum(c["hits"] for c in all_cells),
                          duplicates=sum(c["dup"] for c in all_cells),empty=sum(not c["hits"] for c in all_cells),
                          single=sum(c["unique"]==1 for c in all_cells),seconds=sum(c["seconds"] for c in all_cells))
        pairs={}
        for a in ("lf_strat","lf_iid"):
            for b in ("lf_iid","det","tlc10","egi"):
                if a==b:
                    continue
                records={}
                for s,i in keys:
                    x,y=rows[s,i,a],rows[s,i,b]
                    h,g=x["hitlist"],y["hitlist"]
                    m=min(len(h),len(g))
                    ea,eb=eh(h,m),eh(g,m)
                    assert abs(ea-locked["eh"](x["groups"],m))<1e-10
                    records[s,i]=dict(id=i,seed=s,m=m,eh_a=ea,eh_b=eb,eh=ea-eb,
                        **{k:float(value(x,k)-value(y,k)) for k in ("acc","recall","groups","heads")})
                r=pairs[a+"-"+b]=dict(informative=sum(v["m"]>=2 for v in records.values()),
                    eh_a=fmean(v["eh_a"] for v in records.values()),eh_b=fmean(v["eh_b"] for v in records.values()))
                for k in ("acc","recall","groups","heads","eh"):
                    per=mean_by_q(lambda s,i:records[s,i][k])
                    r[k]=dict(ci(per),wins=sum(v>1e-9 for v in per),losses=sum(v< -1e-9 for v in per))
                    if len(per)>1:
                        r[k].update(loo_min=(sum(per)-max(per))/(len(per)-1),
                                    loo_max=(sum(per)-min(per))/(len(per)-1))
                if a=="lf_strat":
                    r["prompt_rows"]=list(records.values())
        eff=Counter()
        examples=[]
        for s,i in keys:
            x,y=rows[s,i,"lf_strat"],rows[s,i,"lf_iid"]
            eff["added_groups"]+=len(set(x["hitlist"])-set(y["hitlist"]))
            eff["lost_groups"]+=len(set(y["hitlist"])-set(x["hitlist"]))
            head=int(value(x,"heads")-value(y,"heads"))
            diff=x["unique"]-y["unique"]
            eff["heads_up"]+=head>0
            eff["heads_up_groups_up"]+=head>0 and diff>0
            eff["heads_up_groups_flat"]+=head>0 and diff==0
            eff["heads_up_groups_down"]+=head>0 and diff<0
            if diff or head:
                examples.append(dict(id=i,seed=s,gold=x["gold_count"],groups=diff,heads=head,
                    before=y["texts"],after=x["texts"]))
            for j,(u,v) in enumerate(zip(x["groups"],y["groups"])):
                eff["head_time_changed"]+=x["order"][j][0]!=y["order"][j][0]
                eff["head_changed"]+=x["ids"][j][0]!=y["ids"][j][0]
                eff["text_changed"]+=x["texts"][j]!=y["texts"][j]
                eff["saved"]+=u is not None and v is None
                eff["lost"]+=v is not None and u is None
                eff["other_hit"]+=v is not None and u is not None and u!=v
        gates={}
        for a in ("lf_strat","lf_iid"):
            det=pairs[a+"-det"]
            gates[a]=dict(a3=det["acc"]["ci_low"]>=-3 and det["recall"]["mean"]>0,
                       egi=pairs[a+"-egi"]["eh"]["mean"]>0,tlc10=pairs[a+"-tlc10"]["recall"]["mean"]>0)
        return dict(n=len(qids),blocks=len(keys),absolute=raw,pairs=pairs,mechanism=eff,examples=examples,gates=gates)
    result=dict(scope=scope,files=len(rows),seeds=selected,panels={})
    for label in ("val_unseen","dev_touched","combined"):
        if scope in labels.values() and label!=scope:
            continue
        requested={i for i in labels if label=="combined" or labels[i]==label}
        ids={i for i in requested if all((s,i,a) in rows for s in selected for a in arms)}
        if scope!="preview" and ids!=requested:
            raise ValueError(f"missing blocks in {label}: {sorted(requested-ids)}")
        if not ids:
            continue
        panel=result["panels"][label]=analyze(ids,selected)
        panel["by_seed"]={s:analyze(ids,[s]) for s in selected}
        log=io.StringIO()
        with contextlib.redirect_stdout(log):
            locked["report"]({k:v for k,v in rows.items() if k[1] in ids},label)
        panel["locked"]=log.getvalue()
    if scope=="full":
        assert len(rows)==250*len(selected)
    return json.dumps(result,ensure_ascii=False,allow_nan=False)
