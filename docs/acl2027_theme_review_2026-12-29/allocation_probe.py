"""Prototype for closed SCOUT tables. Only the evaluator sees answer keys.
Exploratory replay, not a decoder run. Run from repository root with Python and scipy.
"""
import csv
import gzip
import json
import runpy
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]


def distribute(probs, scores, strings, k=8):
    """Return token probabilities. Input is one SCOUT closed list, before drawing.
    Floor is in verifier units. It says nothing about realized accuracy.
    """
    p, s = np.asarray(probs, dtype=float), np.asarray(scores, dtype=float)
    if not (len(p) == len(s) == len(strings) and len(p) > 0 and np.all(p >= 0)
            and np.isfinite(s).all() and np.isfinite(p).all() and p.sum() > 0 and k >= 1):
        raise ValueError("Invalid candidate list")
    x = softmax(.25*np.log(p.clip(min=1e-12)) + 2.5*s)
    if k == 1:
        return x
    # Local equivalence only. No alias table, answer IDs or corpus statistics.
    keys = [" ".join(t.casefold().split()).rstrip(".") for t in strings]
    _, group = np.unique(keys, return_inverse=True)
    x0 = np.bincount(group, weights=x)
    if len(x0) == 1:
        return x
    r = np.bincount(group, weights=x*expit(s)) / x0
    def utility(z):
        return r @ (1 - (1-z)**k)
    cons = [dict(type="eq", fun=lambda z: z.sum()-1, jac=lambda z: np.ones_like(z))]
    if np.ptp(r) > 1e-12:
        a = (r-r.min())/np.ptp(r)
        cons.append(dict(type="ineq", fun=lambda z: a @ (z-x0), jac=lambda z: a))
    fit = minimize(lambda z: -utility(z), x0, jac=lambda z: -k*r*(1-z)**(k-1),
                   constraints=cons, bounds=[(0,1)]*len(r), method="SLSQP",
                   options=dict(ftol=1e-11, maxiter=250))
    if not fit.success:
        raise ArithmeticError(fit.message)
    z = np.clip(fit.x,0,1)
    z /= z.sum()
    assert r @ (z-x0) >= -1e-8 and utility(z) >= utility(x0)-1e-8
    weights = x*z[group]/x0[group]
    assert np.isclose(weights.sum(),1) and min(weights)>=0
    return weights


def evaluate():
    matcher = runpy.run_path(str(ROOT/"src/metrics/knowledge.py"))["match_coverageqa_group"]
    with (ROOT/"data/frozen/coverageqa.jsonl").open() as f:
        keys = {r["id"]: r for r in map(json.loads,f)}
    src = ROOT/"experiments/reach_dev/pool/lfcode/night/b200/gop/cells_slim.jsonl.gz"
    res, fits = defaultdict(dict), {}
    with gzip.open(src) as f:
        for row in map(json.loads,f):
            if row["data"] != "covtest" or row["arm"] != "openfirst" or row["model"] not in ("llada","dream") or row["prompt_mode"]!="chat_template":
                continue
            assert row["kind"] == "closed"
            o = row["options"]
            p, s = np.array(o["p"]), np.array(o["odds"])
            choices = {name: softmax(.25*np.log(p.clip(min=1e-12))+beta*s) for name,beta in
                       [("v1",2.5),("beta1",1.),("beta0",0.)]}
            assert np.abs(choices["v1"]-np.array(o["w"])).max() < .005
            cachekey = json.dumps(o,sort_keys=True)
            if cachekey not in fits:
                fits[cachekey] = distribute(p,s,o["said"])
            choices["allocation"] = fits[cachekey]
            # Evaluation only. Do not use the keys for grouping during optimization.
            ref = keys[row["id"]]
            answers = ref["answers"]
            ids = [matcher(t, answers, ref["category"]) for t in o["said"]]
            obs = []
            for q in choices.values():
                z = np.zeros(len(answers))
                for i,w in zip(ids,q):
                    if i is not None:
                        z[i] += w
                u = (1-(1-z)**8).sum()
                obs.append([100*z.sum(), u, 100*u/len(z)])
            block = res[row["model"],row["id"]]
            assert row["seed"] not in block
            block[row["seed"]] = np.array(obs)
    with (OUT/"allocation_probe.csv").open("w",newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["model","rule","metric","predicted","delta_vs_v1","low","high"])
        for m in ("llada","dream"):
            ids = sorted(i for mm,i in res if mm==m)
            assert len(ids)==95 and all(set(res[m,i])=={404,505,606,707,808} for i in ids)
            x = np.stack([np.mean(list(res[m,i].values()),axis=0) for i in ids])
            rnd = np.random.default_rng(20271229).integers(95, size=(20000,95))
            for j,rule in enumerate(choices):
                for a,metric in enumerate(("accuracy_pp","distinct","recall_pp")):
                    delta = x[:,j,a]-x[:,0,a]
                    lo,hi = np.quantile(delta[rnd].mean(axis=1),[.025,.975])
                    wr.writerow([m,rule,metric,*[f"{z:.6f}" for z in [x[:,j,a].mean(),delta.mean(),lo,hi]]])
    print("Replayed",len(res)*5,"saved lists. Unique stored option tables:",len(fits))


if __name__ == "__main__":
    assert np.allclose(distribute([1,1,2],[0,0,0],["B","b.","c"]),[.25,.25,.5])
    assert np.allclose(distribute([1],[1],["only"]),[1.])
    p1 = distribute([.6,.4],[3,-3],["u","v"])
    assert p1[0] > .999
    evaluate()
