"""Post-hoc diagnostics using only saved group IDs and tokens. No model inference.
From repo root: python3 -B docs/acl2027_theme_review_2026-12-29/audit_saved_runs.py
All arms, comparisons and subsets here are exploratory. NumPy and stdlib only.
"""
import csv
import gzip
import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from itertools import combinations, product
from math import comb
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
POOL = ROOT / "experiments/reach_dev/pool"
ONE = POOL / "scout_run/ket_qua_1card_2026-12-29/ket_qua_1card.tar.gz"
FIVE = POOL / "lfcode/night/b200/gop/cells_slim.jsonl.gz"
Q = ROOT / "data/frozen/coverageqa.jsonl"
MODELS = ["llada", "dream"]
SEEDS = (404, 505, 606, 707, 808)
TRIAL = (1201, 1301)
CV = ["openfirst", "det_post", "egi_paper", "beta0", "lead"]
REPLAYS = ["early_visible", "late_visible", "early_hidden", "late_hidden"]
delays = {}
natural = {}
coverage = {}
heads = {}
estimates = []


def groups(row):
    assert len(row["groups"]) == 8
    return [g for g in row["groups"] if g is not None]


def lost(keys, labels, capacity=1):
    """How many observed valid labels would be lost by a per-key cap?
    Maximum bipartite matching with one slot per allowed distinct completion.
    """
    assert len(keys) == len(labels) == 8
    graph = defaultdict(set)
    for key, g in zip(keys, labels):
        if g is not None:
            cap = capacity.get(key, 0) if isinstance(capacity, dict) else capacity
            graph[g].update((key, i) for i in range(cap))
    used = {}
    def assign(g, seen):
        for slot in graph[g]:
            if slot not in seen:
                seen.add(slot)
                if slot not in used or assign(used[slot], seen):
                    used[slot] = g
                    return True
        return False
    return len(graph)-sum(assign(g, set()) for g in graph)


def u(g, m):
    if m == 0:
        return 0.
    return sum(1 - comb(len(g) - c, m) / comb(len(g), m) for c in Counter(g).values())


def diff(g, h):
    m = min(len(g), len(h))
    return u(g, m) - u(h, m)


def report(model, code, data):
    """Input dictionary maps independent units to equal-weight within-unit replicates."""
    arr = np.array([np.mean(v) for _, v in sorted(data.items()) if len(v)])
    n = len(arr)
    assert n and np.isfinite(arr).all()
    rng = np.random.default_rng(20271229)
    means = np.concatenate([arr[rng.integers(n, size=(1000, n))].mean(axis=1) for _ in range(20)])
    lo, hi = np.quantile(means, [.025, .975])
    estimates.append([model, code, n, sum(map(len, data.values())), *[f"{x:.6f}" for x in (arr.mean(), lo, hi)]])


def read():
    with tarfile.open(ONE) as f:
        for r in map(json.loads, f.extractfile("ket_qua_1card/cells.jsonl")):
            if r["data"] == "T":
                key = (r["model"], r["id"], r["seed"])
                assert key not in delays
                delays[key] = [groups(r["conditions"][a]) for a in REPLAYS]
            if r["data"] == "E":
                key = (r["model"], r["pair"], r["b"] > 1, r["seed"], r["arm"])
                assert key not in natural
                natural[key] = r
    with gzip.open(FIVE) as f:
        for r in map(json.loads, f):
            if (r["data"] == "covtest" and r["prompt_mode"] == "chat_template" and
                    r["arm"] in CV and r["model"] in MODELS and r["seed"] in SEEDS):
                key = (r["model"], r["id"], r["seed"], r["arm"])
                assert key not in coverage
                coverage[key] = groups(r)
                if r["arm"] == "lead" or r["arm"] == "openfirst":
                    heads[key] = lost(r["head"], r["groups"])
    assert len(coverage) == 2 * 95 * 5 * len(CV) and len(delays) == 2 * 95 * 2


def analyze_coverage(model):
    with Q.open() as stream:
        cats = {r["id"]: r["category"] for r in map(json.loads, stream)}
    ids = sorted({q for m, q, _, _ in coverage if m == model})
    assert len(ids) == 95 and sum(cats[q] == "country" for q in ids) == 48
    assert set(ids) == {q for m, q, _ in delays if model == m}
    for category in ("all", "other_than_country"):
        rows = defaultdict(lambda: defaultdict(list))
        for q in ids:
            if category != "all" and cats[q] == "country":
                continue
            for s in SEEDS:
                gs = [coverage[model, q, s, a] for a in CV]
                rows["openfirst.cap1_loss"][q].append(heads[model,q,s,"openfirst"])
                rows["lead.cap1_loss"][q].append(heads[model,q,s,"lead"])
                for a, g in zip(CV, gs):
                    rows[a + ".acc_pp"][q].append(len(g)*12.5)
                    rows[a + ".distinct"][q].append(len(set(g)))
                for i, tag in [(3, "three"), (4, "four")]:
                    if min(map(len, gs[:i])) >= 2:
                        c = [2 - u(g, 2) for g in gs[:i]]
                        for a, val in zip(CV, c):
                            rows[tag + "_common.C_pp." + a][q].append(val*100)
                            if a != CV[0]:
                                rows[tag + "_common.delta_C_pp.vs_" + a][q].append((c[0]-val)*100)
            for a in CV[1:]:
                for s, t in product(SEEDS, repeat=2):
                    g, h = coverage[model, q, s, CV[0]], coverage[model, q, t, a]
                    rows["matched.vs_" + a][q].append(diff(g, h))
                    rows["informative_pct.vs_" + a][q].append(100*int(min(len(g),len(h))>=2))
                    rows["delta_acc_pp.vs_" + a][q].append(12.5*(len(g)-len(h)))
        for name, d in rows.items():
            report(model, "COV." + category + "." + name, d)


def analyze_replay(model):
    rows = defaultdict(lambda: defaultdict(list))
    for (m, q, seed), four in delays.items():
        if m != model:
            continue
        common = min(map(len, four))
        for key, vals in [
            ("raw", [len(set(g)) for g in four]),
            ("acc_pp", [len(g)*12.5 for g in four]),
            ("matched4", [u(g, common) for g in four])
        ]:
            ev, lv, eh, lh = vals
            rows[key+".interaction"][q].append((ev-lv)-(eh-lh))
            rows[key+".visible_early_minus_late"][q].append(ev-lv)
            rows[key+".hidden_early_minus_late"][q].append(eh-lh)
            if common >= 2 and key == "matched4":
                rows["matched4.informative_only.interaction"][q].append((ev-lv)-(eh-lh))
        rows["matched4.informative_pct"][q].append(100*int(common >= 2))
        rows["pairwise.early_visibility"][q].append(diff(four[0], four[2]))
        rows["pairwise.visible_early_minus_late"][q].append(diff(four[0], four[1]))
    for name, d in rows.items():
        report(model, "T." + name, d)


def pilot_position(drafts):
    # Ignore pairs that agree throughout the scan, and stop/length-only divergences.
    stops = {126081, 126348}
    cnt = Counter()
    for a, b in combinations(drafts, 2):
        for j, (x, y) in enumerate(zip(a[:6], b[:6]), 1):
            if x in stops or y in stops:
                break
            if x != y:
                cnt[j] += 1
                break
    return min(cnt, key=lambda j: (-cnt[j], j)) if cnt else 0


def analyze_pairs(model):
    pairs = sorted({key[1] for key in natural})
    assert len(pairs) == 201
    seen = set()
    rows = defaultdict(lambda: defaultdict(list))
    for p in pairs:
        for seed in TRIAL:
            contrasts = []
            for later, name in [(False,"early"),(True,"late")]:
                def arm(a):
                    return natural[model,p,later,seed,a]
                base, moving = arm("lead"), arm("scout")
                assert base["id"] == moving["id"] and base["b"] == moving["b"]
                assert all(arm(a)["id"]==base["id"] for a in ["hot_j","hot_first","egi_paper"])
                if seed == TRIAL[0]:
                    assert base["id"] not in seen
                    seen.add(base["id"])
                other = natural[model,p,later,sum(TRIAL)-seed,"lead"]
                assert base["id"] == other["id"]
                target = base["b"]
                for arm_name in ("lead","hot_first","hot_j"):
                    sample = arm(arm_name)
                    ids, labels = sample["ids"], sample["groups"]
                    first = [x[0] for x in ids]
                    def measure(label, val):
                        rows[name+"."+arm_name+"."+label][p].append(val)
                    gap = lost(first,labels)
                    measure("cap1_loss",gap)
                    measure("cap1_any_pct",100*(gap>0))
                    measure("cap2_loss",lost(first,labels,2))
                    measure("cap_prefix_b_loss",lost([tuple(x[:target]) for x in ids],labels))
                    measure("distinct",len(set(groups(sample))))
                pred = pilot_position(other["ids"])
                def add(metric, value):
                    rows[name+"."+metric][p].append(value)
                add("pilot_exact_pct",100*int(pred==target))
                add("pilot_abstain_pct",100*int(pred==0))
                add("pilot_exact_if_default_one_pct",100*int((pred or 1)==target))
                add("scout_move_exact_pct",100*int(moving["place"]==target))
                positions = [x.index(1)+1 for x in arm("egi_paper")["order"]]
                add("egi_first_exact_pct",100*np.mean(np.array(positions)==target))
                fixed = moving["fixed"] if moving["moved"] else moving
                add("route_open_pct", 100*int(fixed["kind"]=="open"))
                add("route_decided_pct", 100*int(fixed["kind"]=="decided"))
                if fixed["kind"] in ("open","closed"):
                    # Test capacity *given observed Prefix continuations*, never decode with labels.
                    keys = [x[0] for x in base["ids"]]
                    labels = base["groups"]
                    opts = fixed["options"]["tokens"]
                    assert len(opts) >= 2 and len(set(opts)) == len(opts)
                    one = lost(keys, labels, {t:1 for t in opts[:8]})
                    two = lost(keys, labels, {t:1+int(i<2) for i,t in enumerate(opts[:8])})
                    add("route_top8_loss",one)
                    add("route_top8_two_roots_loss",two)
                    add("route_extra_root_loss",one-lost(keys,labels,{t:1 for t in opts}))
                    add("route_potential",one-two)
                    add("route_open_share_of_gain_abs",(one-two)*int(fixed["kind"]=="open"))
                    add("route_closed_only_loss",one if fixed["kind"]=="open" else two)
                    add("route_all_two_loss",lost(keys,labels,{t:2 for t in opts[:8]}))
                    assert 0<=two<=one
                a, b = groups(fixed), groups(base)
                c, d = groups(arm("hot_j")), groups(arm("hot_first"))
                contrasts.append([len(set(a))-len(set(b)), diff(a,b), 12.5*(len(a)-len(b)), diff(c,d)])
                add("fixed_minus_prefix.raw",contrasts[-1][0])
                add("fixed_minus_prefix.matched",contrasts[-1][1])
                add("hot_j_minus_first.matched",diff(c,d))
                if later:
                    def opportunity(row):
                        return np.mean([int(bool(log) and log[0][2]>=2) for log in row["opening"]])
                    for a1 in ("hot_j","hot_first","hot_j_plus_1"):
                        add(a1+".opportunity_pct",100*opportunity(arm(a1)))
                    if min(opportunity(arm("hot_j")),opportunity(arm("hot_first"))) == 1:
                        add("both_all8_at_least_two.hot_j_minus_first.matched",diff(c,d))
                    if min(opportunity(arm("hot_j")),opportunity(arm("hot_j_plus_1"))) == 1:
                        add("both_all8_at_least_two.hot_j_minus_next.matched",diff(c,groups(arm("hot_j_plus_1"))))
            early, late = contrasts
            for j,k in enumerate(("raw","matched","acc_pp")):
                rows["partner_minus_shared.fixed_minus_prefix."+k][p].append(early[j]-late[j])
            rows["crossover.matched"][p].append(late[3]-early[3])
    assert len(seen)==402
    for name,d in rows.items():
        report(model,"E."+name,d)


if __name__ == "__main__":
    assert lost([1]*8, [0,1,2,None]*2)==2
    assert lost([1]*8, [0,1,2,None]*2,2)==1
    assert lost([1,2,1,2]*2, [0,0,1,1]*2)==0
    assert lost([1,2,1,2]*2,[0,1,1,0]*2,{1:1})==1
    assert u([0,0,1,1],2) == 2*(1-1/6)
    assert diff([0,0,0],[1,1]) == 0 and diff([0,1],[]) == 0
    assert pilot_position([[1,2,3],[1,3,4]]) == 2 and pilot_position([[1,126081],[1,2]]) == 0
    read()
    for m in MODELS:
        analyze_coverage(m)
        analyze_replay(m)
        analyze_pairs(m)
    with (OUT/"posthoc.csv").open("w", newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["model","contrast","n_units","n_within_unit_records","mean","ci_low","ci_high"])
        writer.writerows(estimates)
    for f in [ONE,FIVE,Q]:
        print(hashlib.sha256(f.read_bytes()).hexdigest(), f.relative_to(ROOT))
    print("Wrote", len(estimates), "exploratory estimates with 20000 paired bootstrap draws.")
