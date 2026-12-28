"""Reproduce the M3 method note on CPU. No model calls or test prompts."""
import argparse
from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from src import rac_sampler as rac

SEED = 42
# Vocabulary 0=STOP, 1/2=non-STOP, -1=MASK in the canvas.
EXAMPLE = np.array([[.08, .50, .42], [0., 1., 0.], [.10, .55, .35], [.80, .20, 0.]])
CANVAS = np.array([-1, 1, -1, -1])


def oracle(p, x, m, k):
    """Sum ordered PL draws and token outcomes, without using suffix/survival code."""
    B = next((i for i, token in enumerate(x) if token == 0), len(x))
    masked = np.flatnonzero(x == -1)
    a = np.exp(m[masked] / .15)
    mass = np.where(x == -1, 1 - p[:, 0], 1.) * (np.arange(len(x)) < B)
    D = mass.sum()
    rows = []
    for idx in combinations(range(len(masked)), k):
        pair = masked[list(idx)]
        prior = 0.
        for order in (idx, idx[::-1]) if k == 2 else (idx,):
            prob, remaining = 1., a.sum()
            for j in order:
                prob *= a[j] / remaining
                remaining -= a[j]
            prior += prob
        U, loss = 0., 0.
        for tokens in product(range(3), repeat=k):
            prob = p[pair, list(tokens)].prod()
            b = min([B] + [i for i, v in zip(pair, tokens) if v == 0])
            for i, v in zip(pair, tokens):
                if i < b and 1 - p[i, 0] > 1e-8:
                    U += prob * (1 - p[i, v] / (1 - p[i, 0])) / k
            loss += prob * mass[b + 1:].sum()
        R = loss / (D + 1e-6) if D > 1e-8 else 0.
        rows.append((prior, U, R))
    q0, u, r = np.array(rows).T
    F = 3*u - 18*r
    return q0, u, r, softmax(np.log(q0) + F)


def production(p, x, m, k):
    """Capture the actual categorical law at the final sampling call."""
    probs, tokens, scores = map(torch.as_tensor, (p, x, m))
    mask = tokens == -1
    b = rac.compute_boundary_pos(tokens, mask, [0])
    z = rac.compute_stop_content_signals(probs, [0])
    with patch.object(rac, "_sample_from_probs", return_value=0) as choice:
        out = rac.evaluate_rac_subset_policy(
            scores, z["e"], z["c"], z["w"], mask, b, k, prior_mode="pl15",
            alpha=3., gamma=18., eta_h=0., gen_tokens_row=tokens, stop_token_ids=[0],
            risk_mode="all", u_mode="visible", interaction_mode="joint", kl_cap=0.)
    assert out["is_exact"]
    law = choice.call_args.args[0].numpy() if choice.called else np.ones(1)
    return law, out


def check_bridge():
    """Compare full rollouts and the covariance sum on finite branching trees."""
    rng = np.random.default_rng(SEED)
    errors = Counter()
    for _ in range(64):
        # Two actions and two possible token outcomes at each node.
        levels = []
        for t in range(3):
            prior = rng.dirichlet([1., 1.], 4**t)
            tilt = np.exp(rng.uniform(-4., 3., prior.shape))
            policy = prior * tilt
            policy /= policy.sum(1, keepdims=True)
            token = rng.dirichlet([1., 1.], (4**t, 2))
            levels.append((prior, tilt, token, policy))
        # The fourth outcome is failure and does not count as a group.
        leaves = np.eye(4)[rng.integers(4, size=64), :3]
        continuation = leaves
        increments = []
        for prior, tilt, token, policy in reversed(levels):
            kg = np.einsum('nao,naog->nag', token, continuation.reshape(-1, 2, 2, 3))
            continuation = np.einsum('na,nag->ng', prior, kg)
            Z = (prior * tilt).sum(1, keepdims=True)
            increments.append(np.einsum('na,nag->ng', prior*(tilt-Z), kg)/Z)
        state = np.ones(1)
        delta = np.zeros(3)
        for (_, _, token, policy), inc in zip(levels, reversed(increments)):
            delta += state @ inc
            state = ((state[:, None]*policy)[:, :, None]*token).ravel()
        p, q = continuation[0], state @ leaves
        weights = sum((1-p)**(7-j)*(1-q)**j for j in range(8))
        errors["group"] = max(errors["group"], float(max(abs(q-p-delta))))
        err = abs(((1-p)**8-(1-q)**8).sum() - weights @ delta)
        errors["coverage"] = max(errors["coverage"], float(err))
    assert max(errors.values()) < 1e-12
    return dict(errors)


def check():
    rng = np.random.default_rng(SEED)
    errors = Counter()
    cases = Counter()
    for n in range(3, 9):
        for k in (1, 2):
            for rep in range(24):
                x = rng.choice([-1, 0, 1], n, p=[.65, .1, .25])
                x[rng.choice(n, k, replace=False)] = -1
                p = rng.dirichlet([1., 1., 1.], n)
                if rep == 0:
                    p[:] = [1, 0, 0]
                elif rep == 1:
                    p[:] = [0, .5, .5]
                elif rep == 2:
                    x[0], x[1:] = 0, -1
                m = rng.uniform(.15, .98, n)
                q0, u, r, q = oracle(p, x, m, k)
                actual, stats = production(p, x, m, k)
                F = 3*u - 18*r
                kl = q @ np.log(q / q0)
                rev = q0 @ np.log(q0 / q)
                assert abs(q0.sum()-1) < 1e-11 and abs(actual.sum()-1) < 1e-11
                assert min(*u, *r) >= -1e-12 and max(*u, *r) <= 1 + 1e-12
                for name, diff in {
                    "policy": np.max(abs(q-actual)),
                    "expected_U": abs(q@u-stats["expected_u"]),
                    "expected_R": abs(q@r-stats["expected_r"]),
                    "prior_U": abs(q0@u-stats["q0_expected_u"]),
                    "prior_R": abs(q0@r-stats["q0_expected_r"]),
                    "KL": abs(kl-stats["policy_kl_vs_q0"]),
                    "symmetric_KL_identity": abs((q-q0)@F-kl-rev)
                }.items():
                    errors[name] = max(errors[name], float(diff))
                    assert diff < (1e-10 if name == "symmetric_KL_identity" else 2e-5), (name, diff)
                cases[k] += 1
    q0,u,r,q = oracle(EXAMPLE, CANVAS, EXAMPLE.max(1), 2)
    assert np.max(abs(production(EXAMPLE, CANVAS, EXAMPLE.max(1), 2)[0]-q)) < 2e-5
    # Independent simulation of the three unordered pairs and the local token law.
    N = 200_000
    pair_idx = rng.choice(3, size=N, p=q)
    tokens = rng.choice(3, size=N, p=EXAMPLE[0])
    conditional = np.bincount(tokens[pair_idx != 2], minlength=3)/(pair_idx != 2).sum()
    assert max(abs(conditional-EXAMPLE[0])) < .01
    assert max(abs(np.bincount(pair_idx)/N-q)) < .01
    return dict(seed=SEED, cases_by_k=dict(cases), max_abs_error=dict(errors),
                bridge_64_trees_max_abs_error=check_bridge(),
                example=dict(pairs=[[0,2],[0,3],[2,3]], PL15=q0.tolist(), U=u.tolist(),
                             R=r.tolist(), F=(3*u-18*r).tolist(), M3=q.tolist(),
                             mean_U=[float(q0@u),float(q@u)], mean_R=[float(q0@r),float(q@r)],
                             draws=N, empirical_pairs=(np.bincount(pair_idx)/N).tolist(),
                             conditional_token_0=conditional.tolist()))


def trajectories():
    """Optional local validation audit. Never inspect predictions or test trajectories."""
    root = ROOT / "results/stage2_phase2c"
    result = {}
    for model in ("dream","llada"):
        counts = Counter()
        for task in ("covqa", "infchat", "short32"):
            steps = 64 if task == "infchat" else 32
            expected = [2]*steps if model == "llada" else [1]+[2]*(steps-2)+[3]
            for seed in (101,202):
                folder = root / f"p2c_{model}_{task}_m3_rac318_s{seed}"
                meta = json.loads((folder / "run_meta.json").read_text())
                cfg = meta["rac_config"]
                assert (cfg["prior"], cfg["alpha"], cfg["gamma"], cfg["risk_mode"]) == ("pl15",3,18,"all")
                assert cfg["interaction_mode"] in (None,"joint") and cfg["u_mode"] == "visible"
                assert meta["rank_apply_top_p"] is False and meta["seed"] == seed
                files = sorted((folder/"trajectories").glob("*.npz"))
                assert len(files) == (24 if task=="short32" else 20)
                for f in files:
                    with np.load(f) as tr:
                        u = tr["unmask_steps"]
                        assert u.shape == (8, 2*steps)
                        assert all(np.array_equal(np.bincount(row), [0]+expected) for row in u)
                        counts[task] += len(u)
                        if task == "covqa":
                            left,right = u[:,:2].T
                            stop = np.isin(tr["gen_ids"][:,1], meta["stop_token_ids"])
                            counts["sum_left_steps"] += int(left.sum())
                            counts["right_first"] += int((right<left).sum())
                            counts["same_step"] += int((right==left).sum())
                            counts["right_first_stop"] += int(((right<left)&stop).sum())
        result[model] = dict(counts)
    return result


def plot(numbers):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    ex = numbers["example"]
    u,r = np.array(ex["U"]),np.array(ex["R"])
    gamma = np.linspace(0,30,301)
    q = softmax(np.log(ex["PL15"])+3*u-gamma[:,None]*r, axis=1)
    navy,teal,gold = "#16324B","#00766F","#B45421"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"text.color":navy,
                         "axes.labelcolor":navy,"xtick.color":navy,"ytick.color":navy})
    fig, axes = plt.subplots(1,2,figsize=(8.1,3.0), layout="constrained")
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.grid(axis="y",color="#DCE6EA",lw=.65)
        ax.set_axisbelow(True)
    x=np.arange(3)
    a,b=axes
    for shift,key,color in [(-.19,"PL15","#9BB0C0"),(.19,"M3",teal)]:
        bars=a.bar(x+shift,ex[key],.36,label=key,color=color)
        a.bar_label(bars,labels=[f"{v:.1%}" for v in ex[key]],padding=3,fontsize=8)
    a.set_xticks(x,["{0, 2}","{0, 3}","{2, 3}"])
    a.set_ylim(0,1.05)
    a.set_xlabel("Cặp vị trí được ghi", labelpad=7)
    a.legend(frameon=False,ncol=2,loc="upper left")
    a.set_title("A   Xác suất chọn từng cặp",loc="left",weight="bold")
    for i,c in enumerate([navy,gold,teal]):
        b.plot(gamma,q[:,i],lw=2,color=c,label="{%d, %d}" % tuple(ex["pairs"][i]))
        b.scatter(18,ex["M3"][i],color=c,s=24,zorder=5)
    b.axvline(18,color="#6A8491",lw=1,ls="--")
    b.set(ylim=(0,1.05),xlim=(0,30),xticks=[0,6,12,18,24,30])
    b.set_xlabel("Hệ số phạt γ  (giữ α = 3)",labelpad=7)
    b.legend(frameon=False,ncol=3,loc="upper left",fontsize=8,handlelength=1.4,columnspacing=1.2)
    b.set_title("B   Độ nhạy trên cùng trạng thái",loc="left",weight="bold")
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
    fig.savefig(HERE/"pair_probabilities.png",dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories",action="store_true",help="Also check local Stage II-C validation NPZs")
    parser.add_argument("--plot",action="store_true",help="Rebuild the figure")
    args = parser.parse_args()
    torch.set_num_threads(1)
    numbers = check()
    if args.plot:
        plot(numbers)
    if args.trajectories:
        numbers["validation"] = trajectories()
    print(json.dumps(numbers,indent=2,allow_nan=False))
