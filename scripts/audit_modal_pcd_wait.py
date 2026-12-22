"""Write the paired seed-101 Markdown appendix on Modal CPU after all downloads."""
import json
from pathlib import Path
from functools import partial
import runpy
from statistics import fmean
import modal

app = modal.App("pcd-wait-audit")
root = Path(__file__).resolve().parents[1]
archive = root / "experiments/reach_dev/colab_runs"
arms = ("reference", "wait", "nonstop")
image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.3.4")
for rel in ("src/metrics/stats.py", "src/metrics/knowledge.py", "configs/split_manifest.json",
            "data/frozen/coverageqa.jsonl"):
    image = image.add_local_file(root / rel, remote_path="/audit/"+Path(rel).name)
for name in arms:
    image = image.add_local_dir(root/"results/modal_pcd101_v2"/name,remote_path="/audit/"+name)
image = image.add_local_dir(archive/"20261218_151417/results/cells",remote_path="/audit/refs",
    ignore=lambda p:not Path(p).name.startswith("101_"))
image = image.add_local_dir(archive/"leftruns/lf19/refine/cells",remote_path="/audit/lf",
    ignore=lambda p:not (Path(p).name.startswith("101_") and Path(p).name.endswith("_LFstart2.json")))


@app.function(image=image,timeout=180,retries=0)
def report(machine: bool = False):
    import numpy as np
    path = Path("/audit")
    read = lambda name: json.loads((path/name).read_text())
    stats = runpy.run_path(str(path/"stats.py"))
    ci = partial(stats["bootstrap_ci"], n_boot=5000, seed=42)
    eh = stats["exact_hypergeometric_expected_groups"]
    match = runpy.run_path(str(path/"knowledge.py"))["match_coverageqa_group"]
    ids = sorted(read("split_manifest.json")["splits"]["coverageqa"]["dev_touched"])
    questions = {q["id"]: q for q in map(json.loads,(path/"coverageqa.jsonl").read_text().splitlines())
                 if q["id"] in ids}
    assert len(ids)==len(questions)==30
    refs = ("det","egi","tlc10","pl15","m3","rcd05","risk","v2","LFstart2","pac")
    data, traces = {}, {}
    for arm in arms+refs:
        folder = arm if arm in arms else "lf" if arm=="LFstart2" else "refs"
        data[arm]={}
        if arm in arms:
            assert read(arm+"/complete.json")["cells"]==30
            meta=read(arm+"/metadata.json")
            assert meta["precision"]=="bf16" and meta["device"]=="NVIDIA L4"
            assert meta["config"]["solver_mode"]==dict(reference="paired_partner",
                wait="paired_all",nonstop="paired_nonstop")[arm]
            traces[arm]={}
        for j in range(30):
            stem=f"{folder}/101_{j:02}_{arm}"
            cell=read(stem+".json")
            pid=cell["id"]
            q=questions[pid]
            assert (cell["seed"],cell["nfe"],cell["arm"],cell["gold_count"])==(101,32,arm,len(q["answers"]))
            assert len(cell["ids"])==len(cell["groups"])==len(cell["order"])==8
            assert [match(s,q["answers"],q.get("category")) for s in cell["texts"]]==cell["groups"]
            assert all(sorted(order)==[1+x//2 for x in range(64)] for order in cell["order"])
            cell["h"]=[g for g in cell["groups"] if g is not None]
            cell["u"]=len(set(cell["h"]))
            cell["rec"]=cell["u"]/cell["gold_count"]
            data[arm][pid]=cell
            if arm in arms:
                with np.load(path/(stem+".npz"),allow_pickle=False) as z:
                    t={k:z[k] for k in ("step_idx","draw_idx","attempt0","attempt1","stop_blocked0",
                        "stop_blocked1","ambiguous0","moved0","moved1","source01","source11","w0",
                        "w","d0","d1","tv_delay","exp_D_Q","exp_D_P","lead_L","right_R",
                        "e_R","ell_L","proposed_d0","proposed_d1","ambiguous1","kl_delay","kl_floor")}
                assert sorted(zip(t["step_idx"],t["draw_idx"]))==[(a,b) for a in range(32) for b in range(8)]
                assert np.allclose(t["d0"]+t["d1"],t["tv_delay"],rtol=0,atol=1e-10)
                assert np.all(t["exp_D_Q"] <= t["exp_D_P"]+1e-6)
                assert not (t["moved0"] & ~t["source01"]).any()
                assert not (t["moved1"] & ~t["source11"]).any()
                assert not (t["moved0"] & (t["d0"]<=0)).any()
                assert not (t["moved1"] & (t["d1"]<=0)).any()
                assert not (t["moved0"] & t["moved1"]).any()
                assert not (t["d0"][t["step_idx"]>=30]>0).any()
                assert all(np.isfinite(v).all() for v in t.values())
                assert cell["telemetry"]["pcd_nonfinite_steps"]==0
                for k in np.flatnonzero(t["moved0"]):
                    order=cell["order"][t["draw_idx"][k]]
                    L,R,step=(int(t[key][k]) for key in ("lead_L","right_R","step_idx"))
                    assert 0<=L<R and R==L+1 and min(order[L],order[R])>step+1
                traces[arm][pid]=t
        assert sorted(data[arm])==ids
    assert all(len({(v[i]["revision"],v[i]["item_seed"]) for v in data.values()})==1 for i in ids)
    if machine:
        return details(ids, data, traces, ci, eh, questions)
    lines=["# Vòng hai · LLaDA BF16 · CoverageQA DEV · seed 101","",
        "Ba nhánh mới chạy cùng L4 và cùng cách cấp số ngẫu nhiên. Các đối chứng còn lại là bản lưu A100. "
        "Mỗi nhánh có 30 câu, 240 lượt. Chênh lệch với A100 dùng để sàng lọc.","",
        "| Nhánh | Hit | Accuracy | Recall@8 | Tổng nhóm đúng |",
        "|---|---:|---:|---:|---:|"]
    for arm,c in data.items():
        h=sum(len(r["h"]) for r in c.values())
        lines.append(f"| {arm} | {h} | {h/240:.2%} | {fmean(r['rec'] for r in c.values()):.3%} | {sum(r['u'] for r in c.values())} |")
    lines.extend(["","## Tín hiệu và chuyển nhóm thực tế","",
        "| Nhánh | w₀ > 0 | Chặn / đề xuất 0 | Σd₀ | Đổi 01 → 00 | w₁ > 0 | Chặn / đề xuất 1 | Σd₁ | Đổi 11 → 10 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for arm,by_pid in traces.items():
        def total(k):return sum(x[k].sum().item() for x in by_pid.values())
        def positive(k):return sum(int((x[k]>0).sum()) for x in by_pid.values())
        lines.append(f"| {arm} | {positive('w0')} | {total('stop_blocked0')}/{total('attempt0')} | "
            f"{total('d0'):.5f} | {total('moved0')} | {positive('w')} | "
            f"{total('stop_blocked1')}/{total('attempt1')} | {total('d1'):.5f} | {total('moved1')} |")
    lines.extend(["","Mẫu số 0 nghĩa là không có đề xuất. Cột chặn chỉ đếm dấu rủi ro tăng rõ ràng. "
                  "Số lần đổi nhóm đếm trực tiếp từ đồng xu chuyển sau khi rút tập gốc."])
    for arm in arms[1:]:
        changed=txt=labels=saved=lost=wrong_first=0
        rows=[]
        for i in ids:
            x,y=data[arm][i],data["reference"][i]
            tr=traces[arm][i]
            for r,(a,b) in enumerate(zip(x["order"],y["order"])):
                txt+=int(x["texts"][r]!=y["texts"][r])
                labels+=int(x["groups"][r]!=y["groups"][r])
                saved+=int(x["groups"][r] is not None and y["groups"][r] is None)
                lost+=int(x["groups"][r] is None and y["groups"][r] is not None)
                if a!=b:
                    changed+=1
                    t=min(min(k,l) for k,l in zip(a,b) if k!=l)-1
                    ix=(tr["step_idx"]==t)&(tr["draw_idx"]==r)
                    wrong_first+=int(not tr["moved0"][ix].item())
            if x["groups"]!=y["groups"]:
                rows.append(f"| {i} | {len(y['h'])} → {len(x['h'])} | {y['u']} → {x['u']} |")
        lines.extend(["",f"## {arm}","",
            f"So với reference, {changed}/240 lượt đổi lịch, {txt} đổi văn bản, {labels} đổi nhãn nhóm, "
            f"cứu {saved} hit và mất {lost} hit. Có {wrong_first} lần lệch lịch đầu tiên không đi qua moved0.","",
            "Δ lấy nhánh mới trừ đối chứng. CI ghép cặp 95% theo câu, bootstrap 5.000 lần, seed 42. "
            "Equal-hit dùng kỳ vọng siêu bội, giữ cả câu có m dưới 2.","",
            "| Đối chứng | ΔAccuracy và CI (điểm %) | ΔRecall và CI (điểm %) | ΔEH và CI | m ≥ 2 |",
            "|---|---:|---:|---:|---:|"])
        tests={}
        for b in ("reference","nonstop" if arm=="wait" else "wait")+refs:
            pairs=[(data[arm][i],data[b][i]) for i in ids]
            acc=ci([(len(x["h"])-len(y["h"]))/8 for x,y in pairs])
            rc=ci([x["rec"]-y["rec"] for x,y in pairs])
            rec=rc["mean"]
            ms=[min(len(x["h"]),len(y["h"])) for x,y in pairs]
            de=ci([eh(x["h"],m)-eh(y["h"],m) for (x,y),m in zip(pairs,ms)])
            tests[b]=(acc["ci_low"],rec,de["mean"])
            lines.append(f"| {b} | {100*acc['mean']:+.3f} [{100*acc['ci_low']:+.3f}, {100*acc['ci_high']:+.3f}] | "
                         f"{100*rec:+.3f} [{100*rc['ci_low']:+.3f}, {100*rc['ci_high']:+.3f}] | "
                         f"{de['mean']:+.4f} [{de['ci_low']:+.4f}, {de['ci_high']:+.4f}] | {sum(m>=2 for m in ms)} |")
        gate=tests["det"][0]>=-.03 and tests["det"][1]>0
        passes=gate and tests["egi"][2]>0 and tests["tlc10"][1]>0 and wrong_first==0
        lines.extend(["",f"A3 {'đạt' if gate else 'trượt'}. "
            f"{'Đủ tiêu chí xem xét thêm seed' if passes else 'Chưa đủ tiêu chí mở rộng'}. "
            "Đây là kết quả DEV một seed, chưa kiểm định đủ họ B1 hay C2."])
        if rows:
            lines.extend(["","| Câu đổi nhãn | Hit reference → mới | Nhóm reference → mới |",
                          "|---|---:|---:|",*rows])
    return "\n".join(lines)+"\n"


def details(ids, data, traces, ci, eh, questions):
    """Separate marginal effects, matched draw effects and post-hoc first-branch diagnostics."""
    import numpy as np
    from collections import Counter
    output = {"metrics": {}, "pairs": {}, "trace": {}, "events": {}, "by_prompt": {}}
    def overall(cells):
        return dict(n=len(cells), hits=sum(len(c["h"]) for c in cells),
            accuracy=fmean(len(c["h"])/8 for c in cells),recall=fmean(c["rec"] for c in cells),
            groups=sum(c["u"] for c in cells),zero=sum(not c["u"] for c in cells),
            one=sum(c["u"]==1 for c in cells),duplicates=sum(len(c["h"])-c["u"] for c in cells))
    def order_event(x,y,tr,r):
        a,b=x["order"][r],y["order"][r]
        if a==b:
            assert x["ids"][r]==y["ids"][r]
            return None
        t=min(min(u,v) for u,v in zip(a,b) if u!=v)-1
        idx,=np.flatnonzero((tr["step_idx"]==t)&(tr["draw_idx"]==r))
        L,R=int(tr["lead_L"][idx]),int(tr["right_R"][idx])
        assert L>=0 and R==L+1
        first=next((k for k,token in enumerate(y["ids"][r]) if token in (126081,126348)),64)
        old,new=y["groups"][r],x["groups"][r]
        return dict(id=x["id"],draw=r,t=t,L=L,R=R,first_stop_ref=first,
            ref_role="before" if R<first else "at" if R==first else "after",
            switch=bool(tr["moved0"][idx]),ref_01=b[L]>t+1 and b[R]==t+1,
            outcome="saved" if old is None and new is not None else "lost" if new is None and old is not None
                else "other_hit" if old!=new else "same_hit" if old is not None else "same_miss",
            old=old,new=new,ref_text=y["texts"][r],new_text=x["texts"][r],
            changed_ids=x["ids"][r]!=y["ids"][r],changed_text=x["texts"][r]!=y["texts"][r],
            order="left" if a[L]<a[R] else "right" if a[R]<a[L] else "tie",
            **{k:float(tr[k][idx]) for k in ("w0","e_R","ell_L","d0")})
    def summarize_events(events):
        return dict(n=len(events),prompts=len(set(e["id"] for e in events)),
            changed_ids=sum(e["changed_ids"] for e in events),
            changed_text=sum(e["changed_text"] for e in events),wrong_first=sum(
                not e["switch"] or not e["ref_01"] for e in events),
            order=Counter(e["order"] for e in events),outcomes=Counter(e["outcome"] for e in events))
    def describe(vals):
        return dict(n=len(vals),mean=float(np.mean(vals)),median=float(np.median(vals)),
            maximum=float(np.max(vals)),p95=float(np.percentile(vals,95))) if len(vals) else dict(n=0)
    for name,cells in data.items():
        item=output["metrics"][name]=overall(list(cells.values()))
        item["strata"]={str(lo):overall([c for c in cells.values() if lo<=c["gold_count"]<=hi])
                       for lo,hi in ((1,5),(6,15),(16,10**6))}
        if name not in traces:continue
        by_pid=traces[name]
        z={k:np.concatenate([by_pid[pid][k] for pid in ids]) for k in by_pid[ids[0]]}
        out=output["trace"][name]=dict(kl_delay=float(z["kl_delay"].sum()),
            kl_floor=float(z["kl_floor"].sum()),total=len(z["w"]),
            stop_reduction=float((z["exp_D_P"]-z["exp_D_Q"]).sum()))
        for i in (0,1):
            score=z["w" if i else "w0"]
            d=z[f"d{i}"]
            blocked=z[f"stop_blocked{i}"]
            source=z[f"source{i}1"]
            proposed=z[f"proposed_d{i}"]
            attempted=z[f"attempt{i}"]
            moved=z[f"moved{i}"]
            assert np.all(~moved | source & (d>0))
            assert np.all(d[blocked]==0)
            out[str(i)]=dict(positive_w=describe(score[score>0]),positive_d=describe(d[d>0]),
                attempted=int(attempted.sum()),blocked=int(blocked.sum()),ambiguous=int(z[f"ambiguous{i}"].sum()),
                blocked_rate=float(blocked.sum()/attempted.sum()) if attempted.any() else None,
                blocked_mass_rate=float(proposed[blocked].sum()/proposed.sum()) if proposed.sum()>0 else None,
                proposed_mass=float(proposed.sum()),mass=float(d.sum()),moved=int(moved.sum()),
                mass_blocked=float(proposed[blocked].sum()),
                source=int(source.sum()),source_positive=int((source&(d>0)).sum()),
                affected_draws=sum(len(set(t["draw_idx"][t[f"moved{i}"]])) for t in by_pid.values()))
        if name!="reference":
            events=[ev for pid in ids for r in range(8)
                    if (ev:=order_event(cells[pid],data["reference"][pid],by_pid[pid],r))]
            output["events"][name]=events
            out["events"]=summarize_events(events)
            out["by_position"]={g:summarize_events([e for e in events if e["ref_role"]==g])
                                for g in ("before","at","after")}
            out["by_order"]={g:summarize_events([e for e in events if e["order"]==g])
                             for g in ("left","tie","right")}
            out["by_stop"]={k:summarize_events([e for e in events if (e["e_R"]>=.5)==v])
                            for k,v in (("high",True),("low",False))}
        for b,opp in data.items():
            if b==name:continue
            tag=name+"-"+b
            rows=output["by_prompt"][tag]=[]
            for pid in ids:
                x,y=cells[pid],opp[pid]
                h,g=x["h"],y["h"]
                m=min(len(h),len(g))
                rows.append(dict(id=pid,question=questions[pid]["question"],gold=x["gold_count"],m=m,
                    gained=sorted(set(h)-set(g)),lost=sorted(set(g)-set(h)),
                    hits=len(h),ref_hits=len(g),groups=x["u"],ref_groups=y["u"],
                    acc=(len(h)-len(g))/8,rec=x["rec"]-y["rec"],eh=eh(h,m)-eh(g,m),
                    eh_a=eh(h,m),eh_b=eh(g,m),different=eh(h,2)-eh(g,2) if m>=2 else None,
                    diff_a=eh(h,2)-1 if m>=2 else None,diff_b=eh(g,2)-1 if m>=2 else None))
            rec=output["pairs"][tag]=dict(informative=sum(r["m"]>=2 for r in rows),
                gained=sum(len(r["gained"]) for r in rows),lost=sum(len(r["lost"]) for r in rows),
                group_set_changes=sum(bool(r["gained"] or r["lost"]) for r in rows),
                eh_a=fmean(r["eh_a"] for r in rows),eh_b=fmean(r["eh_b"] for r in rows),
                different=fmean(r["different"] for r in rows if r["m"]>=2),
                diff_a=fmean(r["diff_a"] for r in rows if r["m"]>=2),
                diff_b=fmean(r["diff_b"] for r in rows if r["m"]>=2))
            for key in ("acc","rec","eh"):
                v=[r[key] for r in rows]
                rec[key]=dict(ci(v),wins=sum(t>1e-9 for t in v),losses=sum(t< -1e-9 for t in v),
                              without_134=fmean(r[key] for r in rows if r["id"]!="covqa_134"),
                              loo_low=(sum(v)-max(v))/29,loo_high=(sum(v)-min(v))/29)
    # At the first split between Wait and NonStop, histories are identical.
    # Only Wait can move the 01 action since the modifier is in [0, 1].
    diff=[]
    for pid in ids:
        a,b=data["wait"][pid],data["nonstop"][pid]
        for r in range(8):
            event=order_event(a,b,traces["wait"][pid],r)
            if event is None:
                continue
            z=traces["nonstop"][pid]
            j,=np.flatnonzero((z["draw_idx"]==r)&(z["step_idx"]==event["t"]))
            event.update(nonstop_w0=float(z["w0"][j]),nonstop_moved=bool(z["moved0"][j]))
            diff.append(event)
    output["events"]["wait_vs_nonstop"]=diff
    output["wait_vs_nonstop"]=dict(
        all=summarize_events(diff), inconsistent=sum(e["nonstop_moved"] or e["e_R"]<=0 or
            abs(e["nonstop_w0"]-e["w0"]*(1-e["e_R"]))>1e-6 for e in diff),
        by_position={k:summarize_events([e for e in diff if e["ref_role"]==k]) for k in ("before","at","after")})
    return json.dumps(output,ensure_ascii=False,allow_nan=False,indent=2)
