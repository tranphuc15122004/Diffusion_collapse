"""Reference for the *deep* route on p. 5 of METHOD_VI.
No weights, training data, answer keys or GPU. Run this file for synthetic tests.

Input:
  roots: up to 8 (token, raw probability) pairs selected by v1.
  shallow: token -> tuple of tokens, already truncated before stop, includes root.
  predict(prefix): untruncated T=1 next-token probability mapping, MASK excluded.
  tail(prefix): greedy parallel predictions AFTER prefix, through slot 16.
  judge(names): v1 scores, one per text in the given order.
The adapter should use the same prompt and 16-slot canvas for predict and tail.
Use route before build, and ready before weights. The caller implements fallback
and the actual diffusion schedule. A single-root fallback keeps the host proposal.
"""
from dataclasses import dataclass
from math import exp, isclose, isfinite, log
from random import Random


@dataclass(frozen=True)
class Leaf:
    prefix: tuple
    answer: tuple
    prior: float


def route(roots, shallow, retry_open=True):
    """Route using shallow v1 previews. A length of 12 indicates no early stop."""
    if not roots:
        return "host"
    ranked = sorted(roots, key=lambda e: (-e[1],e[0]))
    if all(len(shallow[r]) == 1 for r, _ in ranked[:2]):
        return "v1"
    if not retry_open and 2*sum(len(shallow[r]) < 12 for r,_ in roots) < len(roots):
        return "open" if len(roots)>1 else "host"
    return "deep"


def ready(leaves):
    """After build, count only the primary completion of each root."""
    first = {}
    for v in leaves:
        first.setdefault(v.prefix[0],len(v.answer))
    return bool(first) and 2*sum(n<12 for n in first.values()) >= len(first)


def step(prefix, predict):
    law = predict(prefix)
    if not law or not all(isfinite(v) and 0 <= v <= 1 for v in law.values()) or not isclose(
            sum(law.values()), 1, abs_tol=1e-5):
        raise ValueError("Supply the full T=1 law, including stops")
    ranked = sorted(law.items(), key=lambda kv: (-kv[1], kv[0]))
    first, a = ranked[0]
    # The second token is in the .95 nucleus iff the first has mass < .95.
    return first, a, (ranked[1] if a < .95 else (None, 0.0))


def expand(root, predict, tail, stops, fork=True):
    """Returns (prefix-to-commit, tentative completion, within-root mass)."""
    path, reach, best = (root,), 1., None
    def finish(seq):
        if seq[-1] in stops:
            return seq[:-1]
        rest = tail(seq)
        if len(rest) != 16 - len(seq):
            raise ValueError("Expected predictions through position 16")
        for t in rest:
            if t in stops or len(seq) == 12:
                break
            seq += (t,)
        return seq

    while len(path) < 6:
        t, a, (u, c) = step(path, predict)
        if t in stops:
            path += (t,)
            break
        merit = reach**2 * 2*a*c
        if fork and merit > 0 and u not in stops and (best is None or merit > best[0]):
            best = (merit, path+(t,), path+(u,), a, c)
        path += (t,)
        reach *= a
    main = finish(path)
    if best is None:
        return [((root,), main, 1.)]
    _, left, right, a, c = best
    other = right
    while len(other) < 6 and other[-1] not in stops:
        other += (step(other, predict)[0],)
    share = a**.25 / (a**.25 + c**.25)
    return [(left, main, share), (right, finish(other), 1-share)]


def build(roots, shallow, predict, tail, stops, *, deep=True, fork=True):
    if not 1 <= len(roots) <= 8 or len(dict(roots)) != len(roots):
        raise ValueError("Supply one to eight distinct non-stop roots")
    if any(t in stops or not 0 < p <= 1 for t, p in roots) or sum(p for _, p in roots) > 1.00001:
        raise ValueError("Invalid root law")
    leaves = []
    for i, (root, p) in enumerate(sorted(roots, key=lambda e: (-e[1],e[0]))):
        variants = (expand(root, predict, tail, stops, fork) if deep and i < 2
                    else [((root,), tuple(shallow[root]), 1.)])
        for prefix, answer, share in variants:
            if answer[:len(prefix)] != prefix or set(answer) & stops or len(answer) > 12:
                raise ValueError("Malformed candidate")
            leaves.append(Leaf(prefix, answer, p**.25 * share))
    return leaves


def weights(leaves, decode, judge, beta=2.5):
    # Same strings within a root share one check. Keep separate paths for sampling.
    keys = [(v.prefix[0], decode(v.answer).strip().rstrip('.') or '-') for v in leaves]
    unique = list(dict.fromkeys(keys))
    scores = list(judge([text for root, text in unique]))
    if len(scores) != len(unique) or not all(isfinite(s) and abs(s) <= 6.90001 for s in scores):
        raise ValueError("Expected one clipped score per candidate")
    lookup = dict(zip(unique, scores))
    logits = [log(v.prior)+beta*lookup[k] for v,k in zip(leaves,keys)]
    top = max(logits)
    w = [exp(z-top) for z in logits]
    return [a/sum(w) for a in w]


def draw(leaves, w, host_first, stops, rng, commit=True):
    """One independent draw per draft. C and D share random numbers via rng seed."""
    chosen = rng.choices(leaves, weights=w, k=len(host_first))
    return [(t,) if t in stops else (v.prefix if commit else v.prefix[:1])
            for t,v in zip(host_first,chosen)]


def self_test():
    stops = {0}
    roots = [(i,.08) for i in range(1,9)]
    shallow = {r:(r,) for r,_ in roots}
    assert route([], {}) == "host" and route(roots,shallow) == "v1"
    unfinished = {r:(r,)*12 for r,_ in roots}
    assert route(roots,unfinished) == "deep" and route(roots,unfinished,False) == "open"
    assert not ready([Leaf((1,), (1,)*12, .5), Leaf((1,), (1,2), .5)])
    queries = []
    def predict(x):
        queries.append(x)
        if len(x)==1:
            return {10:.98,11:.02}
        if len(x)==2:
            return {20:.51,21:.49}
        return {30:1.}
    def tail(x):
        queries.append(x)
        return [0]*(16-len(x))
    d = build(roots,shallow,predict,tail,stops)
    assert ready(d) and len(queries)==20 and len(d)==10
    queries.clear()
    def widest(x):
        queries.append(x)
        return {10:.51,11:.49}
    worst = build(roots,shallow,widest,tail,stops)
    assert len(queries)==22 and 1+16+len(queries)+2*len(worst)+2 == 61
    assert d[0].prefix==(1,10,20) and d[1].prefix==(1,10,21)
    assert all(len(v.answer)==6 for v in d[:4])
    zero = weights(d,str,lambda names: [0.]*len(names))
    assert isclose(sum(zero[:2]),zero[-1]) and isclose(sum(zero),1.)
    up = weights(d,str,lambda names: [1.]+[0.]*(len(names)-1))
    assert up[0] > zero[0]
    first = [0,1,2,3,4,5,6,7]
    c = draw(d,up,first,stops,Random(11),False)
    out = draw(d,up,first,stops,Random(11))
    assert c == [x[:1] for x in out] and out[0]==(0,)
    assert len(build(roots,shallow,predict,tail,stops,fork=False))==8
    assert len(build(roots,shallow,predict,tail,stops,deep=False))==8
    assert len(build(roots[:1],shallow,predict,tail,stops))==2
    assert expand(1,lambda _: {0:.6,9:.4},tail,stops)==[((1,),(1,),1.)]
    assert len(expand(1,lambda _: {2:.6,0:.4},tail,stops))==1
    assert len(expand(1,lambda _: {1:.95,2:.05},tail,stops))==1
    assert expand(1,lambda _: {2:.9,3:.1} if len(_)==1 else {4:.5,5:.5},
                  tail,stops)[0][0] == (1,2,4)
    print("Synthetic checks passed. Deep route maximum 61 sequence evaluations.")


if __name__ == "__main__":
    self_test()
