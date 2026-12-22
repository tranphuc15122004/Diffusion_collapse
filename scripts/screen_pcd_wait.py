"""Remote CPU screen on the forced histories. Never estimates model accuracy."""
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("pcd-wait-screen")
image = (modal.Image.debian_slim(python_version="3.12")
         .add_local_file(ROOT / "src/pcd_wait.py",remote_path="/work/pcd_wait.py")
         .add_local_dir(ROOT / "results/modal_pcd101/replay",remote_path="/work/replay",
                        ignore=lambda p: not str(p).endswith(".json.gz")))


@app.function(image=image, timeout=180, retries=0)
def screen():
    import gzip
    import json
    import math
    import runpy
    from collections import defaultdict
    score = runpy.run_path("/work/pcd_wait.py")["left_first_score"]
    rows=[]
    for fp in sorted(Path("/work/replay").glob("*.json.gz")):
        with gzip.open(fp,"rt") as f:
            rows.extend(json.load(f)[0])
    assert len(rows)==7680
    result={}
    for variant in ("original","nonstop","all"):
        survival=defaultdict(lambda:1.)
        hits={}
        total=pre=on_source=0.
        eligible=attempts=blocked=observed=moved=0
        for r in rows:
            if r["rho0"] is None or r["M"]<6: continue
            eligible+=1
            p,q=r["p"],r["rho0"]
            w=r["w"] if variant=="original" else score(p=p,rho1=r["rho"],rho0=q,
                ell_l=r["ell_L"],e_r=r["e_R"],masks=r["M"],non_stop=variant=="nonstop")
            assert 0<=w<=.500001
            observed+=int(r["group"]=="01")
            if not (w>0 and 0<q<1 and p<1):continue
            attempts+=1
            a,b=r["D01"],r["D00"]
            u=(1-q)*(-math.expm1(-4*w))/(1-q+q*math.exp(-4*w))
            mass=(1-p)*q*u
            pre+=mass
            if max(a,b)>0 and a-b<1e-12:
                blocked+=1
                continue
            total+=mass
            if r["group"]!="01":continue
            on_source+=u
            moved+=1
            key=r["id"],r["draw"]
            survival[key]*=1-u
            hits[key]=r["hit"]
        result[variant]=dict(histories=eligible,attempts=attempts,blocked=blocked,proposed=pre,
            d0_sum=total,sources=observed,positive_sources=moved,source_u_sum=on_source,
            expected_paths=sum(1-v for v in survival.values()),
            expected_wrong_paths=sum(1-v for k,v in survival.items() if not hits[k]))
    assert abs(result["original"]["d0_sum"]-.3303656411106808)<1e-8
    print(json.dumps(result),flush=True)
    return json.dumps(result,indent=2)
