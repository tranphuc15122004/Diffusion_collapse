"""Modal CPU, fixed DEV-404 bank. Analytic integration over first-opening time only."""
from pathlib import Path
import json
import runpy
import modal

ROOT = Path(__file__).resolve().parents[1]
archive = ROOT/"experiments/reach_dev/colab_runs/leftruns/lf19"
app = modal.App("pcd-head-screen")
image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.3.4")
image = image.add_local_file(ROOT/"src/metrics/stats.py",remote_path="/a/stats.py")
for name,folder in (("early","bank404/records"),("late","clock404/direct404"),
                    ("base","baselines/cells")):
    image=image.add_local_dir(archive/folder,remote_path="/a/"+name,
                              ignore=lambda p: not str(p).endswith(".json"))
image=image.add_local_dir(archive/"clock404",remote_path="/a/meta",
                          ignore=lambda p: not Path(p).name.startswith(("stats_","controls.")))


@app.function(image=image,timeout=180,retries=0)
def screen():
    from collections import defaultdict
    from math import comb,prod
    from statistics import fmean
    import numpy as np
    stats=runpy.run_path("/a/stats.py")
    eh=stats["exact_hypergeometric_expected_groups"]
    def read(s):
        return json.loads((Path("/a")/s).read_text())
    def F(m):
        total=sum(m)
        if total>1:
            assert total<1.00001
            m=[v/total for v in m]
            total=1.
        return max(0.,(sum(1-(1-v)**8 for v in m)-(1-(1-total)**8))/7)
    def lex(row):
        return {int(v):p for v,p in row if p>0}
    def hitlist(c):
        return [g for g in c["groups"] if g is not None]
    def score(dist,egi):
        # Joint Poisson multinomial, tracking number of hits and count of a
        # particular group in those hits. Integrate adaptive min(hit, H_EGI).
        labels=set().union(*(set(d) for d in dist))-{None}
        expected_hits=sum(1-d.get(None,0) for d in dist)
        expected_groups=sum(1-prod(1-d.get(g,0) for d in dist) for g in labels)
        hdist=np.array([1.])
        for d in dist:
            miss=d.get(None,0.)
            hdist=np.convolve(hdist,[miss,1-miss])
        de=-sum(mass*eh(egi,min(h,len(egi))) for h,mass in enumerate(hdist))
        for g in labels:
            z=np.zeros((9,9));z[0,0]=1
            for d in dist:
                miss=d.get(None,0.)
                y=z*miss
                y[1:,1:]+=z[:-1,:-1]*d.get(g,0.)
                y[1:,:]+=z[:-1,:]*(1-miss-d.get(g,0.))
                z=y
            assert np.allclose(z.sum(1),hdist)
            for h in range(1,9):
                m=min(h,len(egi))
                de+=sum(z[h,k]*(1-comb(h-k,m)/comb(h,m)) for k in range(1,h+1))
        return expected_hits,expected_groups,de
    controls=read("meta/controls.json")
    prompts=[]
    for j in range(30):
        snap=read(f"meta/stats_{j:02}.json")
        bank=read(f"early/{j:02}.json")
        egi=read(f"base/404_{j:02}_egi.json")
        tlc=read(f"base/404_{j:02}_tlc10.json")
        assert bank["id"]==snap["id"]==egi["id"]==tlc["id"]
        assert controls[f"404_{j:02}"]["match"] and bank["verified_against_direct"]
        base=bank["branches"]["-1"]
        forks={t:bank["branches"][str(t)] for t in range(1,8)}
        for t in range(8,31):
            forks[t]=read(f"late/404_{j:02}_force{t}.json")
            assert forks[t]["id"]==bank["id"] and forks[t]["item_seed"]==bank["item_seed"]
        # Post-hoc support diagnostic only. An unseen prefix need not be invalid.
        successful_heads={ids[0] for trajectory in (base,*forks.values())
                          for ids,label in zip(trajectory["ids"],trajectory["groups"]) if label is not None}
        opportunities=[]
        for d in range(8):
            choices=[]
            order=base["order"][d]
            for t in range(1,31):
                if min(order[:2])<=t+1 or not snap["series"][t][d][1]:
                    continue
                prev,cur=(lex(snap["lexical"][s][d]) for s in (t-1,t))
                v=F([min(p,prev.get(i,0.)) for i,p in cur.items()])
                assert v<=min(F(list(prev.values())),F(list(cur.values())))+1e-6
                assert forks[t]["order"][d][0]==t+1
                assert all((a>t and b>t) or a==b for a,b in zip(order,forks[t]["order"][d]))
                fork=forks[t]
                # Post-hoc feasibility only. These flags NEVER enter the opening law.
                right_free=(fork["ids"][d][0] not in (126081,126348)
                            and fork["order"][d][1]>t+2)
                conservative=right_free and fork["order"][d][2]!=t+2
                text=fork["texts"][d].strip().casefold()
                original=base["texts"][d].strip().casefold()
                cut=bool(text and original!=text and original.startswith(text))
                # Two independent agreeing pairs with distinct lexical types.
                pair=max(0.,sum(q*q for q in cur.values())**2-sum(q**4 for q in cur.values()))
                assert pair <= .125001
                choices.append((v,F(list(cur.values())),t,fork["groups"][d],right_free,
                                conservative,cut,base["ids"][d][0]==fork["ids"][d][0],
                                fork["ids"][d][0] in successful_heads,pair))
            opportunities.append(choices)
        prompts.append((bank["id"],base["groups"],bank["gold_count"],hitlist(egi),
                         len(set(hitlist(tlc)))/bank["gold_count"],opportunities))
    def probability(haz):
        return sum(1-prod(1-haz(c) for c in row) for *_,choices in prompts for row in choices)
    target=probability(lambda c:c[0])
    lo,hi=0.,1.
    for _ in range(55):
        mid=(lo+hi)/2
        if probability(lambda c:mid)>target:hi=mid
        else:lo=mid
    out={"available":sum(bool(r) for *_,rows in prompts for r in rows),
         "chances":sum(len(r) for *_,rows in prompts for r in rows),"matched_rate":mid}
    # On each training prompt compute its expected number of trials and
    # first swaps by time. Only the time-only curve crosses to the held-out row.
    def time_control(idx):
        counts=np.zeros((len(prompts),31,2))
        for j,(*_,rows) in enumerate(prompts):
            for row in rows:
                surv=1.
                for c in row:
                    prob=surv*c[idx]
                    counts[j,c[2]]+=(prob,surv)
                    surv-=prob
        rates={}
        for j,(pid,*_) in enumerate(prompts):
            train=counts[np.arange(len(prompts))!=j].sum(0)
            rates[pid]=np.divide(train[:,0],train[:,1],out=np.zeros(31),where=train[:,1]>0)
        return rates
    time_rates={"time_overlap":time_control(0),"time_current":time_control(1),
                "time_pair":time_control(9)}
    by_arm={}
    for arm,haz in [("det",lambda c:0.),("overlap",lambda c:c[0]),
                    ("current",lambda c:c[1]),("flat",lambda c:mid),
                    ("time_overlap",None),("time_current",None),("pair",lambda c:c[9]),
                    ("time_pair",None)]:
        data=[]
        for pid,base,gold,egi,tlc,choices in prompts:
            dist=[]
            op=tm=lost=saved=0.
            diag=defaultdict(float)
            for d,options in enumerate(choices):
                mass=defaultdict(float)
                surv=1.
                for c in options:
                    prob=surv*(haz(c) if haz else float(time_rates[arm][pid][c[2]]))
                    surv-=prob
                    mass[c[3]]+=prob
                    op+=prob
                    tm+=prob*c[2]
                    lost+=prob*(base[d] is not None and c[3] is None)
                    saved+=prob*(base[d] is None and c[3] is not None)
                    diag["eligible"]+=prob*c[4]
                    diag["eligible_strict"]+=prob*c[5]
                    if c[3] is None and c[4]:
                        diag["eligible_misses"]+=prob
                        diag["seen_head_miss"]+=prob*c[8]
                    if base[d] is not None and c[3] is None:
                        for k,b in zip(("eligible_lost","strict_lost","cut","same_head"),c[4:]):
                            diag[k]+=prob*b
                        diag["eligible_cut"]+=prob*(c[4] and c[6])
                        diag["seen_head_lost"]+=prob*(c[4] and c[8])
                mass[base[d]]+=surv
                dist.append(dict(mass))
            h,u,de=score(dist,egi)
            if arm=="det":
                hits=[x for x in base if x is not None];m=min(len(hits),len(egi))
                assert abs(de-eh(hits,m)+eh(egi,m))<1e-9 and abs(u-len(set(hits)))<1e-9
            data.append(dict(id=pid,acc=h/8,rec=u/gold,rec_tlc=u/gold-tlc,eh_egi=de,
                             groups=u,opens=op,time=tm,saved=saved,lost=lost,**diag))
        by_arm[arm]=data
        out[arm]={k:fmean(row[k] for row in data) for k in ("acc","rec","groups","eh_egi","rec_tlc")}
        out[arm].update({k:sum(row[k] for row in data) for k in ("opens","saved","lost")})
        out[arm]["mean_step"]=sum(row["time"] for row in data)/out[arm]["opens"] if out[arm]["opens"] else None
        out[arm]["diagnosis"]={k:sum(r.get(k,0.) for r in data) for k in ("eligible","eligible_strict",
            "eligible_lost","eligible_misses","strict_lost","cut","same_head","eligible_cut",
            "seen_head_miss","seen_head_lost")}
        if arm!="det":
            out[arm]["oracle"]={k:stats["bootstrap_ci"]([x["acc"]-y["acc"]+x.get(k,0.)/8
                for x,y in zip(data,by_arm["det"])],n_boot=5000,seed=42)
                for k in ("eligible_misses","eligible_lost","strict_lost","eligible_cut","seen_head_lost","seen_head_miss")}
    for arm in ("overlap","current","pair"):
        for other in ("det","flat","current","time_"+arm):
            if arm==other:continue
            out[arm+"-"+other]={k:stats["bootstrap_ci"]([x[k]-y[k] for x,y in
                zip(by_arm[arm],by_arm[other])],n_boot=5000,seed=42) for k in ("acc","rec","eh_egi","groups")}
    out["by_prompt"]=by_arm
    return json.dumps(out,ensure_ascii=False,allow_nan=False)
