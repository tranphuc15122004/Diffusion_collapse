# Source 33 · Berend, Harremoës, and Kontorovich (2014), Pinsker bound

- **Title** Minimum KL-Divergence on Complements of L₁ Balls.
- **Authors / venue** Daniel Berend, Peter Harremoës, and Aryeh Kontorovich. *IEEE Transactions on Information Theory* 60(6), 3172–3177, 2014.
- **Primary links** [IEEE DOI](https://doi.org/10.1109/TIT.2014.2301446) · [Author paper on arXiv](https://arxiv.org/abs/1206.6544)
- **Type** Peer-reviewed primary information-theory paper; the article reviews Pinsker and develops refinements.
- **Credibility** High for the divergence inequality. IEEE Transactions on Information Theory is a primary venue, and the paper is available from the authors on arXiv.
- **Recency** 2014. The Pinsker result itself is older; the paper remains a useful source for direction and conventions.
- **Potential bias / scope** Results constrain distances between probability measures on the same outcome space. They do not translate local token-distribution divergence directly into answer accuracy without a divergence bound on complete generated outputs.
- **Verified short quote** “D(P‖Q) ≥ V²(P,Q)/2” (mathematical statement).

## Relevant result

In the paper V(P,Q)=||P−Q||₁. Hence ordinary total variation, dTV=½||P−Q||₁, satisfies

$$
d_{TV}(P,Q)\leq\sqrt{D_{KL}(P\|Q)/2}
$$

when KL is measured with natural logarithms (nats). For any event A, |P(A)−Q(A)|≤dTV(P,Q). More generally, any measurable terminal metric f with range [0,1] obeys |E_P f−E_Q f|≤dTV(P,Q).

For sequential trajectory distributions, the KL chain rule gives

$$
D_{KL}(Q_{1:T}\|P_{1:T})
=\sum_{t=1}^T\mathbb E_{Q_{<t}}D_{KL}\big(Q_t(\cdot\mid H_t)\|P_t(\cdot\mid H_t)\big).
$$

Combining the chain rule and Pinsker can bound a change in a final binary accuracy event, provided the sum is genuinely the conditional divergence over the entire path under the candidate process. A single local selector KL does not provide that path bound.

## Application boundary

Pinsker is a conservative distribution-shift bound. It neither supplies the sign of the accuracy change nor guarantees any equal-hit gain. In particular, optimizing a proxy for position stability or lexical mass does not satisfy a semantic-correctness constraint by theorem alone. A3 still needs the project's paired prompt-level bootstrap on actual accuracy outcomes.
