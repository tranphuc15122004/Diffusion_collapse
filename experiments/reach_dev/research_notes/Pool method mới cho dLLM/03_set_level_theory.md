# Set-level sampling: mechanisms, theorems and what transfers to K=8 parallel draws from a masked diffusion LM

Research date: 2026-12-23. Extends `../Method khả thi cho dLLM/guaranteed_sampling.md` (couplings, arithmetic sampling, SBS, SMC); that material is not repeated.

**How to read this note**
- **[T]** = page text fetched and queried through a summarising reader, not read line by line by me. Several long papers were cut at 100,000 characters (marked "part"). **[A]** = abstract only. **[S]** = search-result excerpt only.
- **DERIVATION** = my own, not in a source. **CHECKED** = verified numerically (scripts in the session scratchpad, `setlevel/`).
- **REPLAY** = offline simulation on stored development generations (50 questions: 30 dev + 20 val). No GPU run. No test_unseen cell was opened. These 50 questions have been reused many times and the gate values below were not pre-registered, so REPLAY numbers are hypotheses, not results.

**Five things to take away**
1. The accuracy-diversity line we keep sliding along is predicted by two numbers: how often the modal head is right (q1) and how often another head is right (c). Its slope is c/(q1 − c). No rule that ignores correctness can leave it (Q3, D5).
2. The optimal set is lopsided: one draw on each head worth opening, and **all spare draws on the best head**. Balanced repulsion (HNR, Self-Repulsion) puts spare draws on second-choice heads. That costs accuracy and adds no coverage.
3. Fixing point 2 is free. In replay it beats HNR by +4.4 accuracy points at equal groups on LLaDA. On real stored HNR generations the same correction is worth +2.4 [+0.2, +4.9] on LLaDA but about +0.2 (n.s.) on Dream.
4. Beating the default decoder on BOTH axes needs a correctness signal with within-question AUC of roughly 0.75-0.80 beyond head rank.
5. The compute for that signal already exists: in the default order the 8 draws share one identical canvas for 31 of 32 steps, so about 7/8 of the passes are duplicates.

## Q1. Image/continuous diffusion: which methods work without training, and at what quality cost?

### Takeaway
Most work without training, but nearly all buy diversity by moving each sample off the model's law, and a measurable quality cost shows up somewhere. Three design ideas transfer: act **early only**, make the push **sparse** (zero once samples differ), and act on the **predicted clean output**. HNR already has the first two at the head token, so porting more repulsion is low-value.

### Cited Findings

| Method | Mechanism | Training-free | Keeps each sample's law | Reported cost |
|---|---|---|---|---|
| Particle Guidance [T, part] | gradient of a joint pairwise potential | yes (fixed potential); a learned potential needs training | fixed: no; learned: can, at some diversity cost | authors: quality comparable to i.i.d. — [2310.13102](https://arxiv.org/html/2310.13102) |
| DiverseFlow [T] | gradient of a DPP log-likelihood with a quality term | yes | no | ImageNet CFG 4: recall 0.26 to 0.38, precision 0.69 to 0.70; memory limits batch to about 4 — [2504.07894](https://arxiv.org/html/2504.07894) |
| SPELL [T] | push only if the predicted clean output is within radius r of a peer or reference | yes | no | small on latent diffusion (precision 0.559 to 0.551); **large on SD3** (0.313 to 0.211, FID 20.1 to 35.2) — [2410.06025](https://arxiv.org/html/2410.06025v2) |
| EDDY [T, part] | antisymmetric (divergence-free) interaction | yes | approximately; exact only while particles are independent | about 10-14% runtime on FLUX; better quality than PG and DiverseFlow at matched diversity — [2605.06553](https://arxiv.org/html/2605.06553) |
| DetNO [T] | optimise the batch's initial noise by log-determinant of one-step predictions | yes | no | 4 extra passes; SDXL ImageReward 0.778 to 0.744 — [2610.22267](https://arxiv.org/html/2610.22267) |
| CNO [S] | contrastive (InfoNCE) loss on initial noise | yes | no | [2510.03813](https://arxiv.org/html/2510.03813v3) |
| CADS [A] | noise on the condition, annealed to zero | yes | no | "minimal loss of sample quality" — [2310.17347](https://arxiv.org/abs/2310.17347) |
| Limited-interval guidance [A] | guidance only at middle noise levels | yes | n/a | FID 1.81 to 1.40 on ImageNet-512; guidance is harmful early — [2404.07724](https://arxiv.org/abs/2404.07724) |
| SPARKE [A] | prompt-conditional kernel entropy guidance, O(n) | yes | no | no numbers in abstract — [2506.10173](https://arxiv.org/abs/2506.10173) |

- EDDY gives a "price of coupling": independent particles stay independent under marginal-preserving interactions, so no diversity appears from an i.i.d. start. Once particles are coupled, a bias term enters the marginal. The authors argue no method in this family preserves the marginal exactly — [2605.06553](https://arxiv.org/html/2605.06553)
- SPELL's push is active in about 40% of trajectories at t=0.8 and 21% at t=0.6. With disjoint shields it guarantees zero probability inside them; with overlapping shields the guarantee is lost — [2410.06025](https://arxiv.org/html/2410.06025v2)
- At batch size 5, log-determinant and pairwise objectives barely differ (Vendi 4.8024 vs 4.8006); the determinant's advantage grows with batch size — [2610.22267](https://arxiv.org/html/2610.22267)
- DiverseFlow cannot find modes the model has not learned, and sometimes merges two concepts in one image — [2504.07894](https://arxiv.org/html/2504.07894)

### Inferences (transfer to a masked dLLM)
- **Initial-noise selection has no direct analogue.** Every draw starts from the same all-mask canvas. The nearest equivalent is choosing the first informative commit, i.e. the head. Planning the heads is our "noise selection".
- **A determinant kernel adds nothing on short answers.** With K=8 and "same head = same answer", the kernel is close to the identity and a DPP reduces to "no repeated head". It could matter on open chat.
- **Condition annealing** maps to masking or perturbing the question early. TAPS already does this with embeddings.
- **The EDDY result has a discrete twin** (D4): at fixed per-draw law there is a hard ceiling, and stratification already sits near it.

### Gaps
- I found no batch-level "negative guidance from other samples" result with a proof about quality.
- CADS, limited-interval guidance, SPARKE and CNO were not read beyond abstract or excerpt.

## Q2. Discrete sets: which tools fit K draws over candidate heads?

### Takeaway
The best-matched theory is not DPPs but **coverage allocation**: k searchers over sites of unequal value. It gives closed forms for both the coordinated and the uncoordinated case. K-DPPs, conditional Poisson and Gumbel-top-k are ways to draw distinct items; they do not say how many draws should be distinct.

### Cited Findings
- **Uncoordinated optimum.** k identical players each pick site x with probability p(x); coverage is Σ f(x)(1 − (1 − p(x))^k). The unique best symmetric strategy is σ*(x) = 1 − α / f(x)^{1/(k−1)} on the top W sites and 0 elsewhere (Theorem 4). Its coverage exceeds (1 − 1/e) times the k best sites — Collet and Korman [T] [1805.01319](https://ar5iv.labs.arxiv.org/html/1805.01319)
- The incentive rule that produces σ* is "reward only if alone on the site"; every other congestion rule is strictly worse in the worst case (Theorem 6) — [1805.01319](https://ar5iv.labs.arxiv.org/html/1805.01319)
- **Best-of-K decoding** adds the coverage term Σ w(v)(1 − (1 − q(v))^K) with a KL anchor to the model law, solved by mirror ascent. The authors say closed forms are "hard to come by". K draws are i.i.d.; the weights w used in the experiments are not specified; no guarantee; autoregressive models only — [T, part] [2602.18292](https://arxiv.org/html/2602.18292v2)
- **PoolDPP**: draw N candidates, reweight by p^(1/T), run a K-DPP. KL bound K²ρ/(N − K + 1) for the sampling mode only. On GSM8K pass@10 falls by at most 0.01, but **per-chain accuracy falls from 0.682 to 0.502 at maximum diversity** — [T, part] [2611.25003](https://arxiv.org/html/2611.25003)
- **Conditional Poisson beams** sample K candidates without replacement with consistent estimators and lower variance than stochastic beam search — [A] [2109.11034](https://arxiv.org/abs/2109.11034)
- **Good-UCB**: to discover many distinct valuable items through several samplers, query the one with the largest Good-Turing missing-mass estimate (items seen once / n) plus a confidence term. Regret is O(√(Kt log t)). The proof needs samplers with disjoint supports, and a counterexample is given otherwise — [T] [1207.5259](https://ar5iv.labs.arxiv.org/html/1207.5259)
- **Diverse active search**: with a concave reward per class (repeats count less), approximating the optimal sequential policy is provably hard — [S] [2202.03593](https://arxiv.org/abs/2202.03593)
- **REFT** (RL training): pick 4 of the top-20 first tokens uniformly and split rollouts **equally** among them. Correctness is nearly flat across the top-20 first tokens on its reasoning tasks. No surplus rule, no theorem, no inference-only test reported — [T, part] [2605.28295](https://arxiv.org/html/2605.28295v2)
- **CoT-decoding** looks at the top-k alternative first tokens to find reasoning paths, using answer confidence to choose — [A] [2402.10200](https://arxiv.org/abs/2402.10200)

### Inferences
- **Good-Turing and Chao are the wrong tool at the head.** They estimate mass we cannot see, but a dLLM shows the full head law in one pass. What is unknown is correctness, and richness estimators say nothing about it. They stay useful for reporting coverage in open-ended chat.
- **Good-UCB needs a label** ("this item is interesting"). Without a correctness signal it reduces to "spread more".

### Gaps
- Chao's estimator and prescribed-inclusion sampling (systematic PPS, Chen-Dempster-Liu weights) were used from background knowledge; no source was opened.
- Kleinberg and Oren on allocating researchers to projects looks closely related, but I saw only excerpts [S] — [CRIS record](https://cris.iucc.ac.il/en/publications/mechanisms-for-misallocating-scientific-credit/)

## Q3. Optimal allocation under an accuracy constraint, what it must know, and when repulsion must hurt

### Takeaway
The optimum is a threshold rule: open head j only if its correctness is at least a fixed fraction of the best head's, one draw each, and give every spare draw to the best head. It needs relative correctness, not probability. Repulsion lowers accuracy exactly when crowded heads are more often correct; I found no published statement of that identity.

### Cited Findings
- **Validity limits diversity under miscalibration** [T, part] — [2605.11128](https://arxiv.org/html/2605.11128)
  - Theorem 4.2: if sequence precision is at least 1 − δ, sequence recall is at most (1 − δ)^(−C) · e^(−cm), with m the number of positions having a local trade-off.
  - Theorem 5.2: under geometric decay, any temperature-scaled law with validity at least 1 − ε has diversity at most e^(−m·c(ε)).
  - The authors conclude that no top-token filter can recover diversity and that decoders could use auxiliary validity signals. They compare methods at matched validity.
- **Breadth versus consistency** [T, part]: for language collections not identifiable in the limit, no generator with a decidable support test, which includes token-by-token LLMs, achieves both. Negative examples restore both — [2411.09642](https://arxiv.org/html/2411.09642v3)
- **Calibrated models must hallucinate** on arbitrary facts at a rate tied to the share of facts seen exactly once in training — [A] [2311.14648](https://arxiv.org/abs/2311.14648)
- **Rank-wise correctness can be calibrated cheaply** [T]: correctness versus probability is close to a line in log-log space; tokens are kept when predicted correctness is at least 0.05. On code pass@k it trails min-p, and gains shrink for larger models — [2510.05987](https://arxiv.org/html/2510.05987v1)
- **Budgeted rejection** [A]: for a fixed sampling budget there is a rejection rule that is optimal for every f-divergence — [2311.00460](https://arxiv.org/abs/2311.00460)

### Inferences: derivations
Notation: heads i with correctness q_i, different heads giving different answers (true for 90-99% of correct pairs in our data), n_i draws on head i, Σ n_i = K, q_1 the largest.

**D1. Coordinated optimum (DERIVATION, CHECKED: 0 of 300 random cases beaten by exhaustive search).**
Maximise Σ q_i·1[n_i ≥ 1] + λ Σ q_i n_i.
- Moving one spare draw from head 1 to a new head j changes distinct-correct by +q_j and hits by −(q_1 − q_j).
- So open j if and only if **q_j / q_1 ≥ λ/(1+λ) = τ**, for at most K heads, one draw each, with all K − m spare draws on head 1.
- It needs only the **ratio** q_j/q_1. A calibration error that scales all heads of a question equally cancels out. The same τ is optimal across questions, because a single constraint on mean accuracy has a single multiplier.

**D2. Uncoordinated optimum (DERIVATION, CHECKED: 0 of 200 cases beaten by random search).**
For K i.i.d. draws, p_i = max(0, 1 − ((μ − λKq_i)/(Kq_i))^{1/(K−1)}), with μ set so Σ p_i = 1. At λ = 0 this is Collet and Korman's σ*. It gives a closed form up to one scalar for the Best-of-K coverage term with a hits reward in place of the KL anchor.

**D3. When repulsion must lower accuracy (DERIVATION, CHECKED to 1e-11; 0 of 500 monotonicity violations).**
Tilt the head law by p_λ ∝ p·e^(−λr). Then **d(accuracy)/dλ = −Cov_{p_λ}(q, r)**.
- If r and q rank heads the same way, accuracy never increases for any λ (Chebyshev's association inequality). This covers temperature, power tilts and any penalty that grows with popularity.
- For a peer-count penalty with k peers, the first-order loss per unit strength is k·Cov_p(q, p). Simulation gave −0.2195 against −0.2184 predicted.
- Repulsion **raises** accuracy exactly on questions where the crowd sits on a wrong head. In our stored heads the covariance is positive on 21 questions, negative on 9 and zero on 20; the positive total is 3.6 times the negative one.

**D4. Ceiling at a fixed per-draw law (DERIVATION; the head-level bound matches published ones).**
Any coupling that keeps each draw's law p has E[distinct correct] ≤ Σ q_i·min(1, K p_i). The ratio to i.i.d. is at most 1/(1 − (1 − 1/K)^K) = 1.52 at K = 8, and the additive gain in any head's hit probability is at most (1 − 1/K)^K = 0.344. This agrees with Self-Repulsion's re-coupling bound and with the general limit e/(e − 1) = 1.58 in Q4.

**D5. Why everything slides along one line (DERIVATION).**
If a rule sees no correctness signal and every non-modal head is right with the same probability c, each hit given up buys at most c/(q_1 − c) distinct correct answers.
- With K = 8 and one accuracy point = 0.08 hits: q_1 = 0.715, c = 0.50 gives **0.186 groups per point**; q_1 = 0.72, c = 0.45 gives 0.133.
- Our measured frontier is 0.13-0.15. HNR against the default order, from the internal tables, is 1.04 groups for 6.31 points = 0.165.
- So HNR already works near the label-blind limit. **The slope can improve only by raising c**, i.e. by knowing which non-modal heads are right.

### Inferences: replay on stored development generations

**(a) Allocation shape matters (REPLAY, logged head laws, seeds 1414/1515; heads never observed count as wrong).** "Enumerate" = average the 8 draws' raw head laws at commit, open heads with p ≥ τ·p_max, one draw each, spare draws on the mode. "Claim" = the causal version using each draw's own law: take the most probable unclaimed head passing the gate, else the mode.

| Host | Policy | Acc % | Correct groups | Paired difference vs HNR replay [95% CI] |
|---|---|---:|---:|---|
| LFstart2 | i.i.d. T=0.6 | 64.9 | 1.50 | |
| | HNR | 60.8 | 2.22 | |
| | Enumerate τ=0.10 | **65.3** | **2.20** | acc +4.4 [+1.6, +7.4]; groups −0.02 [−0.12, +0.08] |
| | Enumerate τ=0.05 | 61.9 | 2.66 | acc +1.1 [−0.9, +3.3]; groups +0.44 [+0.28, +0.61] |
| | Claim τ=0.10 (causal) | 63.0 | 2.32 | acc +2.1 [+0.2, +4.3]; groups +0.10 [+0.01, +0.18] |
| | One pass at step 0, τ=0.10 | 60.6 | 2.50 | not computed |
| Default order | i.i.d. | 66.8 | 1.18 | |
| | HNR | 64.4 | 1.58 | |
| | Enumerate τ=0.10 | 66.4 | 1.78 | acc +2.0 [−0.5, +4.7]; groups +0.20 [+0.09, +0.32] |
| TLC10 | HNR | 60.2 | 2.24 | |
| | Enumerate τ=0.10 | 64.0 | 2.18 | acc +3.8 [+0.8, +7.1]; groups −0.05 [−0.16, +0.05] |

- Ablation: running HNR on the averaged law is not enough (61.9 / 1.96 on LFstart2). The gain comes from the allocation shape.
- Direction agrees on dev and val, but the accuracy gain is smaller on val (LFstart2 τ=0.10: +5.7 dev, +2.5 val).
- **Check on real HNR outputs** (6 seeds, 50 questions, spare draws re-credited at the modal head's accuracy, groups unchanged):
  - LLaDA: 19.0% of HNR draws are repeats on non-modal heads, right 62.9% of the time against 75.5% for the modal head on the same cells. Accuracy would go from 62.9 to 65.3, **+2.4 [+0.2, +4.9]**.
  - HNR on the default order (LLaDA): 20.9% repeats; +1.0 [−2.3, +4.0], not significant.
  - Dream: 15.1% repeats; +0.2 [−1.9, +2.6], so **no evidence of a gain on Dream**.

**(b) How good must a correctness signal be? (REPLAY, simulated Gaussian score added to a head-rank prior, default-order host; i.i.d. is 66.8 / 1.18.)**

| Within-question AUC of the added score | Acc % at about 2.1-2.2 groups | Acc % at about 1.4-1.5 groups |
|---|---:|---:|
| 0.5 (rank only) | 62.3 | not reached (66.2 at 1.17) |
| 0.7 | 64.3 | 68.2 |
| 0.75 | 66.4 | 68.8 |
| 0.8 | **69.3** | 71.3 |
| 0.9 | 75.1 (2.47 groups) | 77.1 (2.01 groups) |

- The plain probability-ratio gate already reaches 65.0 / 2.16 here. A score combined with rank only needs AUC of about 0.75 to pass that; combining it with the ratio itself was not simulated and may need less. At 0.80 the replay beats the default on both axes (+2.5 points, +1.0 group).
- Head probability alone already has within-question AUC 0.73-0.75 over the top 8 heads. Ranks 2-4 are right about 55% of the time and ranks 5-8 about 26-42% (partly because unseen heads count as wrong). So probability does rank heads **within** a question even though p_top does not separate safe from unsafe **questions**.

**(c) Free compute (measured on the same logs).** Mean number of distinct head laws among the 8 draws: 1.0 at each of the first 31 steps in the default order, 1.2 at the last step. That is about 32 distinct passes out of 256. LFstart2 and TLC10 diverge after step 1 (249 of 256 distinct); EGI has about 5 distinct canvases. Identical head laws are strong evidence of identical canvases, not proof.

### Gaps
- Replay assumes a head's outcome does not depend on which draw receives it. Forcing a head into a canvas that did not favour it may lower accuracy. Only generation can test this.
- Gates 0.02-0.4 were tried on three hosts on reused questions. Earlier replays were off by about 3 accuracy points in level.
- The earlier internal rejection of a "relative-probability gate" concerned HNR with a gate, which still balances spare draws. The surplus-to-mode rule was not part of it.
- One search for a published proof that repulsion lowers precision found none; that is not proof of absence.

## Q4. Which coordination schemes keep each draw's law, and what are the bounds?

### Takeaway
Couplings that act only through shared randomness keep the law and are provably never worse than independent draws when negatively dependent, but their gain is capped. Anything that reads peers' tokens and reweights changes the law, and has no general accuracy guarantee.

### Cited Findings
- **Floor**: distributions satisfying weak negative regression, which generalises negative association and negative regression, give every submodular function an expectation at least that of independent draws with the same marginals — [A] [2207.04957](https://arxiv.org/abs/2207.04957)
- **Ceiling**: for monotone submodular functions no joint law with the same marginals beats independence by more than e/(e − 1) ≈ 1.582, and this is tight — [S] [Agrawal et al.](https://ar5iv.arxiv.org/html/0902.1792), [overview](https://en.wikipedia.org/wiki/Correlation_gap)
- **Continuous exact coupling**: subtract the batch mean from Gaussian noises and rescale by √(n/(n − 1)); each stays N(0, I) with pairwise covariance −1/(n − 1) — [2605.06553](https://arxiv.org/html/2605.06553)

| Scheme | Each draw's law | Known bound |
|---|---|---|
| Stratified or lattice uniforms, arithmetic codes, randomly permuted systematic sampling | kept | min(1, K p) per event (see the earlier note) |
| Mean-subtracted Gaussian noise | kept | most negative equal correlation, −1/(n − 1) |
| EDDY | kept to first order | bias term once particles are coupled |
| Learned-potential particle guidance | can be matched | needs training |
| Gumbel-top-k, conditional Poisson, UniqueRandomizer | changed; reweighting available | exact without-replacement law |
| K-DPP, PoolDPP | changed | KL ≤ K²ρ/(N − K + 1) to the target K-DPP |
| Particle guidance (fixed), DiverseFlow, SPELL, CNO, DetNO | changed | SPELL: zero mass inside disjoint shields |
| Self-Repulsion, HNR, enumerate or claim | changed | D3 gives the sign of the accuracy change |

### Inferences
- The law-preserving route is nearly exhausted for us: with a modal head near 0.63, a law-preserving scheme must put about 5 of 8 draws on it.
- D1 explains why a small change of law is worth it: it moves draws only onto heads whose correctness ratio passes τ.

### Gaps
- The proofs of the submodular results were not read. No bound was found that covers adaptive commit order in a dLLM.

## Candidate methods, ranked by how strong a full ACL paper each would make

"Both axes" = could it beat baselines on accuracy AND coverage. Novelty statements rest on a few searches each and need a proper check before any claim.

**1. Shared trunk, verify, allocate (main proposal)**
- Mechanism: run the common early canvas once instead of 8 times; read the head law; fill in up to 8-12 candidate heads; spend the saved passes scoring each; allocate by D1 (one draw per head passing the threshold, spare draws on the best).
- Why it could move the frontier: it raises c in D5 directly, and by D5 every rule without a correctness signal is stuck on the line. Candidates 3, 4 and 5 are alternative ways to raise c.
- Extra cost: none at equal total passes (about 220 of 256 are duplicates in the default order).
- **New finding or theorem**: D5 (label-blind decoders are confined to a line of slope c/(q1 − c)), D1, and the measurement that the default dLLM decoder spends about 7/8 of a parallel budget on identical canvases.
- **Closest paper and what it lacks**: [PRISM](https://arxiv.org/html/2602.01842v2) prunes trajectories with a Yes/No self-check on LLaDA and Dream, but it targets one final answer, reports no verifier AUC, and has no set objective or allocation rule. [Best-of-K](https://arxiv.org/html/2602.18292v2) has the coverage term but i.i.d. draws, unspecified weights and no verification.
- **Both axes**: yes, if the verifier adds within-question AUC of about 0.75-0.80. Unknown today; this is the main risk.
- Cheapest falsification: 50 dev questions × 8 heads, one fill plus 1-3 scoring passes each (about 1,000-1,600 passes). Kill if the added AUC is below 0.70.

**2. Claim-or-mode: one draw per head, spare draws to the mode**
- Mechanism: when a draw commits its head, it takes the most probable unclaimed head with p ≥ τ·p_max; if none is left, it takes the mode.
- Why: removes the 15-21% of HNR draws that repeat second-choice heads.
- Extra cost: none.
- **New finding or theorem**: balanced repulsion is provably suboptimal (D1), and D3 gives the exact sign of the accuracy change.
- **Closest paper and what it lacks**: [REFT](https://arxiv.org/html/2605.28295v2) splits rollouts equally over sampled first tokens, for RL training on autoregressive models; no surplus rule, no optimality result. Self-Repulsion (2609.39560) maximises a balanced count objective.
- **Both axes**: against HNR, plausible on LLaDA (replay and real-output check), not shown on Dream. Against the default decoder, likely equal accuracy with +0.6 groups, not higher accuracy.
- Cheapest falsification: pre-register one τ; run claim against HNR on 50 dev questions × 2 new seeds. Kill if accuracy gain is below +1.5 at equal groups. Best run first, because it is also the allocation step of candidate 1.

**3. Reverse-question check (a dLLM-specific verifier)**
- Mechanism: put the candidate answer on the canvas, mask the constraint words of the question, and score how well the model recovers them compared with a canvas without the answer. "Stephen Hawking" should make "Nobel" less recoverable.
- Why: evidence in the direction P(question | answer), which is not a function of head probability, so it can add AUC beyond rank.
- Extra cost: 1-2 passes per candidate head, covered by candidate 1's savings.
- **New finding**: a masked diffusion LM can test its own answer by reading the question backwards, with no reverse model.
- **Closest paper and what it lacks**: [LEDOM](https://arxiv.org/pdf/2507.01335) [S] scores with P(x | y) but trains a separate reverse model. [Prompt infilling](https://arxiv.org/pdf/2604.03677) [S] trains for it and reports a training-inference gap after fine-tuning. [Reasoning as infilling](https://arxiv.org/html/2510.19990v1) [S] scores the reasoning given the answer, not the question.
- **Both axes**: yes through candidate 1. Risk: the reported gap may make zero-shot prompt recovery weak on instruct models.
- Cheapest falsification: same 400 heads as candidate 1; compare AUC of reverse score, Yes/No score and head probability. Kill if it adds under 0.03 AUC to the better of the other two.

**4. Slot-conditional heads (a set canvas)**
- Mechanism: one canvas with 8 answer slots; clamp the heads already claimed into some slots and read the head law of an empty slot. The model proposes "another correct answer given these" instead of us subtracting a penalty.
- Why: if P(next | others) ranks correct heads better than the renormalised nucleus, c rises.
- Extra cost: 1 pass per newly opened head (at most 7 per question).
- **New finding**: conditioning on peers replaces repulsion; only a bidirectional model can fill any slot given all others.
- **Closest paper and what it lacks**: [Verbalized Sampling](https://arxiv.org/abs/2510.01171) [A] and [Asking a Language Model for Diverse Responses](https://arxiv.org/pdf/2509.17570) [S] ask for lists; the latter conditions left to right in autoregressive models. Neither uses the list as a head law for separate draws.
- **Both axes**: possible. A plain list prompt on the same model is a mandatory baseline and may explain most of the gain.
- Cheapest falsification: on 50 dev questions, compare correctness of the top 3 new heads from the slot law and from the nucleus. Kill if the gap is under 5 points.

**5. Commit, test, return**
- Mechanism: after a non-modal head and its continuation are in place, re-mask only the head and read its probability given the rest; if it falls below the mode's by a set ratio, hand the draw back to the mode.
- Why: uses information available only after the draw, where internal signals reach AUC 0.70-0.75; before the draw they are at 0.54-0.56.
- Extra cost: 1 pass per non-modal draw, plus a refill for returned draws.
- **New finding**: a set-level version of budgeted rejection, where a rejected draw is reallocated rather than lost.
- **Closest paper and what it lacks**: [Optimal budgeted rejection sampling](https://arxiv.org/abs/2311.00460) [A] needs a discriminator and treats samples independently.
- **Both axes**: weaker than 1. Self-consistency of head and tail mostly measures fluency, and the internal AUC may be driven by differences between questions.
- Cheapest falsification: compute **within-question** AUC of the re-masked head probability on stored outputs. Kill if below 0.65 after controlling for head rank.

**6. The repulsion-accuracy law (analysis paper, no new decoder)**
- Mechanism: use D3 to predict, per question and per method, the accuracy change from any diversity method, then test it across methods and models.
- Why: does not move the frontier; explains why published methods share one.
- Extra cost: none beyond existing runs.
- **New finding or theorem**: d(accuracy) = −Cov(q, r), plus the slope c/(q1 − c).
- **Closest paper and what it lacks**: [2605.11128](https://arxiv.org/html/2605.11128) bounds diversity at fixed validity for filters and temperature on autoregressive models; no repulsion between samples and no slope prediction.
- **Both axes**: not applicable. Strong as the theory half of candidates 1 or 2, thin alone.
- Cheapest falsification: predict the accuracy change of each existing arm from logged laws. Kill if rank correlation with the observed change is below 0.6.

**7. Mode from the late canvas, spread from the early one**
- Mechanism: open new heads from the early law, but choose the surplus head from the default-order law.
- Why: a few questions flip to one strong wrong head when the head opens early, and D1 says the surplus should follow the best available estimate of q1.
- Extra cost: one shared default-order trunk (32 passes per question, or 1/8 of the budget).
- **New finding**: early and late canvases have different jobs in a set.
- **Closest paper and what it lacks**: schedule ensembles such as HEX; not checked here for any role split.
- **Both axes**: mainly protects accuracy; the modal heads differ only slightly in accuracy (about 1 point), so the expected gain is small.
- Cheapest falsification: replay on stored cells. Kill if accuracy rises by less than 1 point. It differs from the rejected 4+4 order mixing because only surplus draws use the late law.

**8. Closed-form optimal head law for independent draws**
- Mechanism: map head probability to correctness with a log-log fit, then sample each draw from the D2 law. No communication between draws.
- Why: gets part of the gain where draws cannot be synchronised (serving, RL rollouts).
- Extra cost: a small labelled calibration set, so not label-free.
- **New finding or theorem**: a closed form with an accuracy multiplier, where Best-of-K reports none.
- **Closest paper and what it lacks**: [Best-of-K](https://arxiv.org/html/2602.18292v2) (no closed form, unspecified weights); [Calibrated-ε](https://arxiv.org/html/2510.05987v1) (calibrates but does not optimise a set).
- **Both axes**: unlikely; it is dominated by candidate 2 when coordination is allowed, and close to a head-temperature change.
- Cheapest falsification: replay with leave-one-question-out calibration. Kill if it does not beat the best global head temperature.

**9. Sparse shield on the predicted answer (for open-ended chat)**
- Mechanism: at an early step decode each draw's predicted clean answer; push only pairs whose embeddings are closer than a radius, and stop as soon as they separate.
- Why: on open chat the first token does not identify the answer, so head-only methods have little to act on.
- Extra cost: a sentence encoder; no extra dLLM pass.
- **New finding**: whether "diversity is decided at the head" fails on long outputs, and where it is decided instead.
- **Closest paper and what it lacks**: [SPELL](https://arxiv.org/html/2410.06025v2) (images only). ODD, D5P4 and diversity-steered sampling already repel in feature space for dLLMs, so novelty is modest.
- **Both axes**: doubtful; SPELL's SD3 result shows quality can collapse on some models.
- Cheapest falsification: on stored chat outputs, test whether predicted-answer similarity at step 8 predicts final similarity. Kill if the correlation is below 0.4.

**10. Pooled systematic head sampling (law-preserving control)**
- Mechanism: average the 8 head laws, then assign heads by one shared systematic draw with a random permutation.
- Why: does not move the frontier beyond the D4 ceiling; it is the honest baseline that shows how much coordination alone buys.
- Extra cost: none.
- **New finding**: none beyond the ceiling.
- **Closest paper and what it lacks**: QuasiMoTTo (2607.01179) and arithmetic sampling (2210.15458); neither covers dLLMs.
- **Both axes**: no. In replay the averaged law gives 65.7 / 1.45 on LFstart2, slightly fewer groups than i.i.d. from each draw's own law (64.9 / 1.50).
- Cheapest falsification: already close to falsified as a method; keep as a control.

### Suggested order
1. Run candidate 2 now: free, ready, and needed by candidate 1.
2. In the same week, measure within-question AUC for the Yes/No check, the reverse-question check and head/tail re-masking on about 400 stored heads. That one experiment decides candidates 1, 3 and 5.
3. If any signal adds AUC of about 0.75 or more, write the paper as D5 + D3 (why everyone slides) + candidate 1 (how to get off the line), with candidate 2 as the label-free ablation. If none does, the fallback is candidate 6 with candidate 2, an honest but smaller paper.
