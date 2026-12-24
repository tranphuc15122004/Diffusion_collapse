"""Read-only DEV50 audit on the server. No model, GPU, test cells, or new samples."""
from collections import Counter
from itertools import combinations
import json
from math import comb, ceil
from pathlib import Path
from statistics import fmean, median

import numpy as np


def eh(groups, m):
    n = len(groups)
    return sum(1 - comb(n - count, m) / comb(n, m) for count in Counter(groups).values())


def ci(values):
    x = np.asarray(values, dtype=np.float64)
    draws = np.random.default_rng(42).integers(0, len(x), (5000, len(x)))
    means = x[draws].mean(axis=1)
    return [float(x.mean()), *np.percentile(means, [2.5, 97.5]).tolist()]


def load(folder, model, arm, ids):
    cells = {}
    for f in sorted(folder.glob("dev50_chat_template_1_covqa_*_" + arm + ".json")):
        c = json.loads(f.read_text())
        if c["arm"] != arm:
            continue
        assert (c["seed"], c["model"], c["data"], c["prompt_mode"]) == (1,model,"dev50","chat_template")
        assert c["id"] in ids and c["id"] not in cells
        assert len(c["groups"]) == len(c["texts"]) == len(c["ids"]) == 8
        h = [x for x in c["groups"] if x is not None]
        c.update(h=h, acc=100*len(h)/8, recall=100*len(set(h))/c["gold_count"],
                 distinct=len(set(h)), blank=sum(not t.strip() for t in c["texts"]))
        cells[c["id"]] = c
    return cells


def summarize(rows):
    r = list(rows.values())
    result = {k:fmean(c[k] for c in r) for k in ("acc","recall","distinct","seconds")}
    result["unique_start"] = fmean(len({seq[0] for seq in c["ids"]}) for c in r)
    result.update(hits=sum(len(c["h"]) for c in r), blank=sum(c["blank"] for c in r),
                  length=sorted({len(row) for c in r for row in c["ids"]}),
                  backend=sorted({c["backend"] for c in r}))
    if "nfe" in r[0]:
        result["reported_nfe"] = [min(c["nfe"] for c in r),median(c["nfe"] for c in r),max(c["nfe"] for c in r)]
    if "order" in r[0]:
        result["steps"] = sorted({max(o) for c in r for o in c["order"]})
        result["first_at_one"] = sum(o[0]==1 for c in r for o in c["order"])
    if "look_rows" in r[0] and any(c["look_rows"] for c in r):
        # Two greedy passes per at-most-two-option chunk. At least one verdict
        # per chunk if answers are nonempty. Cache misses can split a prefix.
        options = [list(map(len, c["options"].values())) for c in r]
        chunks = [sum(ceil(n / 2) for n in ns) for ns in options]
        assert all(c["look_rows"] == 3*sum(ns) for c,ns in zip(r,options))
        result.update(options_max=max(map(sum,options)), over_24=sum(c["look_rows"]>24 for c in r),
                      mean_look_rows=fmean(c["look_rows"] for c in r),
                      chunks_lower=fmean(chunks), max_chunks_lower=max(chunks),
                      multi_prefix=sum(len(c["options"])>1 for c in r),
                      nonempty_prefix=sum(any(c["options"]) for c in r),
                      no_look=sum(not c["look_rows"] for c in r),
                      first_after_zero=sum(len(o)>1 for c in r for o in c["opening"]))
    return result


def compare(a,b):
    assert a.keys()==b.keys()
    diff = {}
    for k in sorted(a):
        x,y = a[k],b[k]
        assert (x["split"],x["gold_count"],x["backend"]) == (y["split"],y["gold_count"],y["backend"])
        m = min(len(x["h"]),len(y["h"]))
        diff[k] = {z:x[z]-y[z] for z in ("acc","recall","distinct")}
        diff[k].update(eh=eh(x["h"],m)-eh(y["h"],m), m=m)
    # For two correct drafts: P(different group) splits by equal vs different
    # first tokens. Average fractions by prompt on the SAME m>=2 support.
    def partition(c):
        hits = [(g,seq[0]) for g,seq in zip(c["groups"],c["ids"]) if g is not None]
        pairs = list(combinations(hits,2))
        return np.array([sum((g!=h) and ((s!=t)==different) for (g,s),(h,t) in pairs)
                         for different in (False,True)])/len(pairs)
    common = [k for k,z in diff.items() if z["m"]>=2]
    diagnostic = {}
    if common:
        changes = np.stack([partition(a[k])-partition(b[k]) for k in common])
        diagnostic = {"same_start":ci(changes[:,0]),"different_start":ci(changes[:,1]),
                      "total":ci(changes.sum(axis=1))}
    # Different-start frequency and conditional conversion. Do not impute
    # a conditional probability when a prompt has no such pair.
    def counts(c):
        hits = [(g,seq[0]) for g,seq in zip(c["groups"],c["ids"]) if g is not None]
        valid = list(combinations(hits,2))
        mixed = [(g,h) for (g,s),(h,t) in valid if s!=t]
        return (len(valid), len(mixed), sum(g!=h for g,h in mixed),
                sum(g!=h for (g,_),(h,_) in valid))
    u,v = [{k:counts(arm[k]) for k in diff} for arm in (a,b)]
    for name,num,den in (("mixed_given_correct",1,0),("distinct_given_mixed_correct",2,1),
                         ("both_correct_distinct_all",3,None)):
        keys = [k for k in diff if den is None or (u[k][den] and v[k][den])]
        if keys:
            left,right = [[z[k][num]/(z[k][den] if den is not None else comb(8,2))
                           for k in keys] for z in (u,v)]
            diagnostic[name] = dict(n=len(keys), left=fmean(left), right=fmean(right),
                                    delta=ci(np.subtract(left,right)))
    strata = {}
    for key in sorted({c["split"] for c in a.values()}):
        sub = [diff[k] for k in diff if a[k]["split"]==key]
        strata[key] = dict(n=len(sub), **{z:fmean(x[z] for x in sub) for z in ("acc","recall","eh")})
    return dict(metrics={k:ci([z[k] for z in diff.values()]) for k in ("acc","recall","eh","distinct")},
                correct_pair_delta=diagnostic, by_split=strata,
                matched_start_count=sum(x[0]==y[0] for k in diff for x,y in zip(a[k]["ids"],b[k]["ids"])),
                informative=sum(z["m"]>=2 for z in diff.values()), per_question=diff)


def main():
    split = json.loads(Path("configs/split_manifest.json").read_text())["splits"]["coverageqa"]
    ids = set(split["dev_touched"] + split["val_unseen"])
    assert len(ids) == 50
    out = {}
    for model, folder in (("llada","first_dev"), ("dream","first_dev_dream")):
        rows = {a:load(Path(folder), model, a, ids) for a in
                ["ftl","lead","first","first_ask","ftf","daedal","daedal_free","egi_paper","lfstart2"]}
        for a in ("log_det","log_lfstart2"):
            rows[a] = load(Path(folder.replace("first_dev","night_log")), model, a, ids)
        full = {a:r for a,r in rows.items() if set(r)==ids}
        pairs = [(a,b) for a in ("ftl","lead","first","ftf") for b in
                 ("daedal","egi_paper","lfstart2","log_det","log_lfstart2")]
        pairs += [("ftl","lead"),("ftl","ftf"),("first","lead"),("first_ask","first"),("daedal","daedal_free")]
        out[model] = dict(counts={k:len(v) for k,v in rows.items()},
                          absolute={a:summarize(r) for a,r in full.items()},
                          pairs={a+"-"+b:compare(full[a],full[b]) for a,b in pairs if a in full and b in full})
    print(json.dumps(out, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
