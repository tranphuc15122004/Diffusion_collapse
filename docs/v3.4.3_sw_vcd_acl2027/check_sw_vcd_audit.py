"""Independent finite examples and validation diagnostics for SW_VCD_AUDIT.md."""
from collections import Counter, defaultdict
from itertools import combinations, product
from math import exp, fsum, log, prod
from pathlib import Path
from random import Random
import json
import runpy


def coverage_pairs():
    root = Path(__file__).resolve().parents[2]
    # Avoid importing the unrelated embedding models from src.metrics.__init__.
    load = runpy.run_path(str(root / "src/data_utils.py"))["load_frozen_dataset"]
    match = runpy.run_path(str(root / "src/metrics/knowledge.py"))["match_coverageqa_group"]
    split = json.loads((root / "configs/split_manifest.json").read_text())["splits"]["coverageqa"]
    ids = set(split["val_unseen"])
    meta = {r["id"]: r for r in load("coverageqa", allowed_ids=ids, allow_test_unseen=False)}
    assert len(ids) == 20 and set(meta) == ids
    for model in ("dream", "llada"):
        different = defaultdict(Counter)
        for arm in ("b0_det", "pair_pl15", "m3_rac318"):
            totals = Counter()
            for seed in (101, 202):
                run = root / "results/stage2_phase2c" / f"p2c_{model}_covqa_{arm}_s{seed}"
                rows = [json.loads(s) for s in (run / "predictions.jsonl").read_text().splitlines()]
                assert len(rows) == len(ids) and {r["id"] for r in rows} == ids
                for row in rows:
                    q = meta[row["id"]]
                    assert len(row["predictions"]) == 8
                    freq = Counter(match(p, q["answers"], category=q.get("category"))
                                   for p in row["predictions"] if p and p.strip())
                    freq.pop(None, None)
                    n = sum(freq.values())
                    different[arm][row["id"]] += (n*n - sum(x*x for x in freq.values()))//2
                    totals.update(hits=n, groups=len(freq), valid_pairs=n*(n-1)//2,
                                  same=sum(x*(x-1)//2 for x in freq.values()))
            print(model, arm, dict(totals), "distinct valid pairs",
                  totals["valid_pairs"] - totals["same"], "out of", 2*len(ids)*28)
        for ref in ("b0_det", "pair_pl15"):
            rng = Random(42)
            delta = [(different["m3_rac318"][i] - different[ref][i])/56 for i in sorted(ids)]
            boot = sorted(fsum(rng.choices(delta, k=20))/20 for _ in range(10000))
            print(model, "M3 minus", ref, "mean, percentile interval",
                  fsum(delta)/20, boot[249], boot[9749])


def replay():
    folder = Path(__file__).resolve().parents[2] / "results/stage1_premethod/matched_state_replay"
    arms = ("lcr_det", "lcr_pl20", "strict_tpp_det", "strict_tpp_pl20")
    for model in ("dream", "llada"):
        data = json.loads((folder / f"matched_state_replay_{model}.json").read_text())
        assert data["split"] == "val_unseen"
        for task, panel in data["datasets"].items():
            cells = [panel["aggregate"][a]["buckets"]["content_tail_le03"] for a in arms]
            assert len({cell["n_sampled"] for cell in cells}) == 1
            a, b, c, d = (cell["n_selected"] for cell in cells)
            print(model, task, (a, b, c, d), "pooled ratios PL/Det, Det/Det, PL/PL",
                  *(round(x, 4) for x in (d/a, c/a, d/b)))
            for order in ("det", "pl20"):
                pairs = [(row[f"strict_tpp_{order}"]["tail_content_a_hat"],
                          row[f"lcr_{order}"]["tail_content_a_hat"])
                         for row in panel["per_prompt"].values()]
                delta = [x-y for x, y in pairs if x is not None and y is not None]
                print(order, "paired mean lift", fsum(delta)/len(delta), "n", len(delta))


def check(m, k, rng, gini):
    # Eligible masks are at even positions. Odd positions are committed.
    masks = range(0, 2*m, 2)
    B = rng.choice(list(range(1, 2*m, 2)) + [2*m - 1, 2*m])
    old = {j: rng.random() for j in range(1, B, 2)}
    c = {i: rng.choice([0., .2, .7, .99, 1.]) for i in masks}
    rho = {i: -log(rng.choice([.2, .5, .9, 1.])) for i in masks}
    mass = {i: c.get(i, 1.) for i in range(B)}
    right = {i: sum(v for j, v in mass.items() if j > i) for i in masks}
    marks = {i: sum(v for j, v in old.items() if j > i) for i in masks}
    pc = (.3, .7)
    score = [1-x if gini else -log(x) for x in pc]
    entropy = sum(p*d for p, d in zip(pc, score))
    active = [i for i in masks if i < B and (c[i] or right[i])]
    fillers = sorted(set(masks)-set(active), key=lambda i: (rho[i], i))
    n = len(active)
    scale = max(1., sum(1-c[i] for i in active))
    beta, alpha, lam = rng.choice([(4., .5, 2.), (1., 1., 1.), (4., 0., 2.), (4., .5, 0.)])
    weights = {i: exp(-beta*rho[i])*(c[i]+(1-c[i])/scale) for i in active}

    # Backward recursion. Small inputs allow direct positive weights.
    table, policy = {}, {}
    for b in range(min(k, len(fillers))+1):
        table[n, b] = exp(-beta*sum(rho[i] for i in fillers[:b])), 0.
    for j in reversed(range(n)):
        i = active[j]
        gain = alpha*(c[i]*entropy - (1-c[i])*marks[i]) - lam*(1-c[i])*right[i]
        for b in range(min(k, n-j+len(fillers))+1):
            z, tilted = {}, {}
            for a in (0, 1):
                if (j+1, b-a) in table:
                    child_z, child_v = table[j+1, b-a]
                    z[a] = weights[i]**a * child_z
                    tilted[a] = z[a]*exp(a*gain + (c[i] if a else 1.)*child_v)
            table[j, b] = sum(z.values()), log(sum(tilted.values())/sum(z.values()))
            for a in tilted:
                policy[j, b, a] = tilted[a]/sum(tilted.values())

    # Independent enumeration of subsets and all stop/content outcomes.
    ref, opt, other, reward = {}, {}, {}, {}
    error = 0.
    for count in range(max(0, k-len(fillers)), min(k, n)+1):
        for sub in combinations(active, count):
            path = tuple(int(i in sub) for i in active)
            ref[path] = prod(weights[i] for i in sub)*exp(-beta*sum(rho[i] for i in fillers[:k-count]))
            opt[path] = prod(policy[j, k-sum(path[:j]), a] for j, a in enumerate(path))
            other[path] = rng.uniform(.1, 1.)
            J = loss = 0.
            for outcomes in product(range(3), repeat=count):
                draws = dict(zip(sub, outcomes))  # 0 stop, 1 or 2 content
                prob = prod(c[i]*pc[y-1] if y else 1-c[i] for i, y in draws.items())
                end = min([B] + [i for i, y in draws.items() if y == 0])
                J += prob*(sum(score[y-1] for i, y in draws.items() if i < end)
                           - sum(v for i, v in old.items() if i > end))
                loss += prob*sum(mass[j] for j in range(end+1, B))
            alive = lambda i: prod(c[j] for j in sub if j < i)
            jl = sum(alive(i)*(c[i]*entropy-(1-c[i])*marks[i]) for i in sub)
            ll = sum(alive(i)*(1-c[i])*right[i] for i in sub)
            error = max(error, abs(J-jl), abs(loss-ll))
            reward[path] = alpha*J - lam*loss

    def divergence(q, r):
        # Obtain conditionals by summing over paths, without the Bellman recursion.
        def prefix_mass(dist):
            out = defaultdict(float)
            for path, p in dist.items():
                for j in range(n+1):
                    out[path[:j]] += p
            return out
        u, v = prefix_mass(q), prefix_mass(r)
        total = 0.
        for path, p in q.items():
            survival = 1.
            for j, a in enumerate(path):
                head, nxt = path[:j], path[:j+1]
                total += p*survival*log((u[nxt]/u[head])/(v[nxt]/v[head]))
                if a:
                    survival *= c[active[j]]
        return total

    z, value = table[0, k]
    error = max(error, abs(log(z)-log(sum(ref.values()))), abs(sum(opt.values())-1))
    for q in (opt, {s: p/sum(other.values()) for s, p in other.items()}):
        obj = sum(q[s]*reward[s] for s in q) - divergence(q, ref)
        error = max(error, abs(value-obj-divergence(q, opt)))
    assert error < 1e-11, (m, k, error)
    return error


if __name__ == "__main__":
    replay()
    coverage_pairs()
    rng = Random(20261215)
    for gini in (False, True):
        errors = [check(m, k, rng, gini) for m in range(2, 8)
                  for k in range(m+1) for _ in range(12)]
        print("Gini" if gini else "Shannon", len(errors), "max abs error", max(errors))
