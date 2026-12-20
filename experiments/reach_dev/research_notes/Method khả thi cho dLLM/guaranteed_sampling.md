# Coverage/diversity sampling for K parallel samples with provable guarantees (2018 to Dec 2026), and transfer to masked diffusion LMs

Research date: 2026-12-20. "Inferences" are the researcher's own reasoning, not claims from the sources. Some pages were read only in part (abstract, method, key theorem sections).

## Marginal-preserving couplings: theorems, gains, costs, limits

### Takeaway
Arithmetic sampling with randomized QMC (lattice or stratified) is the main family that keeps every sample an exact model draw, adds almost no cost and has no tuned continuous hyperparameter. Its guarantees are at the level of exact strings and prefixes (or intervals of the codebook), not semantic answers.

### Cited Findings

Arithmetic sampling (Vilnis et al., 2022/2023)
- Each sequence or prefix gets a sub-interval of [0,1] whose length equals its probability; decoding a uniform code is exact ancestral sampling (Prop. 1); codes are drawn jointly, decoding stays embarrassingly parallel with no appreciable overhead — [arXiv 2210.15458](https://arxiv.org/abs/2210.15458)
- Definition 3: codes c_i = i/(N+1) + b mod 1 with one shared b ~ U(0,1). Prop. 3: the average of any s over the N samples is unbiased and consistent — [arXiv 2210.15458](https://arxiv.org/abs/2210.15458)
- Prop. 5: a prefix x is never sampled more than n times if P(x) < n/(N+1). Prop. 6: it is sampled at least n times if P(x) > n/(N+1) — [arXiv 2210.15458](https://arxiv.org/abs/2210.15458)
- Variance results cover step functions only: zero variance if every interval width is a multiple of 1/N (Prop. 7); lower variance than Monte Carlo with N+1 points (Prop. 8). The authors leave the general case open — [arXiv 2210.15458](https://arxiv.org/abs/2210.15458)
- T5-base experiments (translation, summarization): nearly +1 BLEU in oracle reranking, gap to beam search closed by up to 63%, estimator standard deviation more than halved; with average (not oracle) scoring, quality matches i.i.d. — [arXiv 2210.15458](https://arxiv.org/abs/2210.15458)

QuasiMoTTo (Li, Zhan, Gandhi, Goodman, Fox, July 2026)
- Three point sets: randomly shifted lattice U_i = ((i-1)/k + D) mod 1; stratified U_i ~ U[(i-1)/k, i/k] then permuted; token-level Sobol with one coordinate per token position. Each U_i is marginally uniform, so each sample is an exact LM draw — [arXiv 2607.01179](https://arxiv.org/abs/2607.01179)
- Theorem 2: for any sampler with the target marginals, pass@k <= min(1, kp), p = pass@1. I.i.d. gives 1-(1-p)^k; the gap is largest at p = 1/k (about 0.632 versus 1) — [arXiv 2607.01179](https://arxiv.org/abs/2607.01179)
- Empirical: on Countdown, Maze, Sudoku, 1D-ARC (Qwen3.5 0.8B/2B, temperature 1.0, top-p 0.95, outputs up to 32 or 280 tokens) i.i.d. pass@k is matched with 25-47% fewer samples; lattice often nearly reaches the bound and beats the other two; GRPO reaches the same pass@1 in 50% fewer steps — [arXiv 2607.01179](https://arxiv.org/abs/2607.01179)
- Sobol covers locally per token position rather than over whole sequences and is expected (and observed) to be weaker than lattice — [arXiv 2607.01179](https://arxiv.org/abs/2607.01179)
- Costs/limits: pass@k and RLOO estimators that assume independence break (they give a bootstrap pass@k estimator; RLOO becomes biased, and the lattice joint law lacks full support for an importance-sampling fix). Long chain-of-thought needs a notion of coverage over semantic equivalence classes, left open — [arXiv 2607.01179](https://arxiv.org/abs/2607.01179)

DAST (Sato, Sept 2026): vocabulary ordering
- Arithmetic sampling arms can land on different token IDs that mean the same thing. DAST reorders token IDs along a WordTour (embedding TSP, nearest neighbour + 2-OPT), one-time 21-228 s, about +2 microseconds per token; marginals unchanged — [arXiv 2609.33038](https://arxiv.org/abs/2609.33038)
- Theorem 2.1: with all token probabilities positive and K = ceil(1/P[y]) evenly spaced arms, sequence y is obtained with probability 1; no finite K does this for i.i.d. (the proof uses only the arithmetic code, not the reordering) — [arXiv 2609.33038](https://arxiv.org/abs/2609.33038)
- ProtoQA with K=3: arithmetic and DAST give about 2-4 points more coverage than i.i.d.; DAST adds at most 0.33 points over arithmetic. Models are 1.5-7B — [arXiv 2609.33038](https://arxiv.org/abs/2609.33038)
- Earlier quasi-random inference with arithmetic codes: Parashar et al. 2024 — [arXiv 2411.06251](https://arxiv.org/abs/2411.06251)

Other couplings
- Gumbel-max List Sampling (Rowan 2025): K i.i.d. draws from p are coupled with one draw from q (not with each other) with a lower bound on Pr[match]; used for multi-draft speculative decoding. A different objective from self-coverage — [arXiv 2506.05632](https://arxiv.org/abs/2506.05632v2)
- Continuous diffusion: z_i = sqrt(k/(k-1)) (u_i - mean u) gives each noise exactly N(0,I) with pairwise covariance -1/(k-1) I, the minimax most repulsive coupling (Prop. 3.1) — [arXiv 2605.11311](https://arxiv.org/html/2605.11311)

### Inferences
- With exactly 1/k spacing, an interval of length P receives floor(kP) or ceil(kP) points and is hit with probability min(1, kP). So the shifted lattice attains the QuasiMoTTo ceiling for every single string or prefix. It does not attain it automatically for a success set made of many scattered intervals.
- A lattice can be worse than i.i.d. for some events: with k=2 and A = [0,p/2] U [0.5,0.5+p/2], both points are in A or both are out, so Pr(hit) = p < 1-(1-p)^2. There is no uniform "never worse" guarantee for lattices.
- Stratified sampling does have one (own derivation, classical flavour, not found stated in the sources read): with a_i = |A ∩ stratum i| and sum a_i = p, Pr(miss A) = prod(1 - k a_i) <= (1-p)^k by AM-GM. So for any success set of sequences, pass@k is never below i.i.d. This holds for any decoder expressible as inverse-CDF from one uniform. It may be the cleanest "guaranteed, no hyperparameter" statement available.
- The Vilnis lattice as written (spacing 1/(N+1) with N points) leaves one double gap; DAST and QuasiMoTTo use spacing 1/k.
- Where the gain disappears: once a prefix has probability below about 1/k, at most one sample occupies it, and the other samples give it no further help. For long outputs nearly every full string has P << 1/k, so string-level guarantees become vacuous and the usable gain comes from early branching decisions.
- A single double-precision uniform carries about 53 bits; the rescaling u <- (u - l)/p consumes about -log2 p bits per token, so long high-entropy outputs exhaust it and need a refresh. A fresh independent uniform keeps exactness.

### Gaps
- No theorem found that bounds expected number of distinct semantic answers, or pass@k improvement, as a function of output length or entropy.
- Numeric per-sampler pass@k tables of QuasiMoTTo were in figures and not extracted.

## Without-replacement and tree-based methods: marginals, dLLM feasibility, cost

### Takeaway
Gumbel-top-k / stochastic beam search and UniqueRandomizer guarantee k distinct sequences with an exact without-replacement law and no tuning, but the samples are no longer i.i.d.-marginal (estimators need reweighting). DPP beam selection and SMC resampling give diversity or steering, not the original marginals.

### Cited Findings
- Gumbel-top-k (Theorem 1): the top-k of perturbed log-probabilities is an exact ordered sample without replacement; Stochastic Beam Search does this lazily with model evaluations linear in k and in maximum length — [arXiv 1903.06059](https://arxiv.org/abs/1903.06059)
- Inclusion probabilities are not proportional to p_i; expectations use importance weights with threshold kappa (unbiased, high variance; the normalized version is biased but consistent) — [Kool et al., PMLR](https://proceedings.mlr.press/v97/kool19a/kool19a.pdf)
- UniqueRandomizer samples without replacement, one sample at a time, from any "discrete randomized program" using a trie; a Hindsight Gumbel Estimator works for any without-replacement method — [arXiv 2002.09067](https://arxiv.org/abs/2002.09067)
- Ancestral Gumbel-top-k extends without-replacement sampling to discrete Bayesian networks — [JMLR v21](https://www.jmlr.org/beta/papers/v21/19-985.html)
- Arithmetic sampling is embarrassingly parallel, while beam-type methods need synchronization across the beam — [arXiv 2210.15458](https://arxiv.org/abs/2210.15458)
- SMC steering with without-replacement resampling keeps particles unique and keeps unbiased partition-function estimates (close to Fearnhead-Clifford 2003); autoregressive LMs — [arXiv 2306.03081](https://arxiv.org/html/2306.03081v2)
- D5P4 (2026): beam-style decoding for discrete diffusion; each step selects beams by greedy MAP of a partitioned DPP (quality from token logits, similarity from hidden states), with diversity coefficient beta; near-zero overhead beyond the beam — [arXiv 2603.19146](https://arxiv.org/abs/2603.19146)
- PoolDPP (Nov 2026) draws a candidate pool then applies a DPP to target diverse semantic sets (abstract-level only) — [arXiv 2611.25003](https://arxiv.org/abs/2611.25003)
- SR-SMC for masked diffusion: resample particles by cumulative token confidence; targets a confidence-tilted law to improve quality — [arXiv 2602.01849](https://arxiv.org/abs/2602.01849)
- LP-SMC (Oct 2026): Chopthin resampling plus weight floor to stop lineage loss; oracle coverage +1.8 to +25.6 points over multinomial SMC on LLaDA-1.5 and Dream-7B settings; has a floor/ratio setting — [arXiv 2610.25932](https://arxiv.org/abs/2610.25932)
- Discrete Feynman-Kac correctors give SMC for annealed, product or reward-tilted targets in discrete diffusion — [arXiv 2601.10403](https://arxiv.org/html/2601.10403v1)

### Inferences
- A dLLM decoder whose next position set is a deterministic function of the current canvas (greedy confidence order, fixed blocks) is a discrete randomized program once within-step tokens are serialized in any canonical order: one forward pass, then several categorical draws. UniqueRandomizer, SBS and arithmetic sampling then apply exactly to the law of that decoder (product-of-marginals within a step), which is not the model's ideal joint.
- With random position selection (tempered order, Gumbel order), position choices become extra branch variables. Uniqueness then holds over traces, not over output strings.
- Cost: all samples start from the same all-masked canvas, so one forward pass serves all paths until they branch; after branching it is one pass per distinct canvas per step, about the same as i.i.d. batched sampling. SBS adds cross-path synchronization and ranking.
- Without-replacement sampling is also never worse than i.i.d. for pass@k (each successive draw has conditional probability >= p of hitting the success set given earlier misses), but for long outputs duplicates of exact strings are already rare, so the practical gain is small.
- D5P4, SR-SMC and LP-SMC are best treated as search/steering baselines, not as marginal-preserving methods.

### Gaps
- No without-replacement dLLM (generation) paper with a theorem was found in the searches run.
- D5P4 numeric results were not extracted.

## What has or has not been applied to diffusion / masked LMs

### Takeaway
dLLM diversity work found so far changes the distribution (logit repulsion, tempered order, DPP, SMC) and mostly has tuned knobs. No paper was found that applies arithmetic sampling, QMC or antithetic couplings to masked diffusion LMs.

### Cited Findings
- ODD (Lamont et al., Mar 2026): sequential gradient repulsion on logits in pooled vocabulary space, strength alpha annealed. LLaDA-8B-Instruct 4-bit, pass@16 at temperature 1.0: GSM8K (200 problems) 81.3 -> 87.9 (alpha=64), HumanEval 42.7 -> 51.3 (alpha=8 or 16); best alpha differs by task — [arXiv 2603.04893](https://arxiv.org/abs/2603.04893)
- Self-Repulsion (Helcig and Jaggi, Sept 2026): subtract g x (number of peers that committed token v at position j) from logits; paths commit sequentially within a step. Proposition 1: at temperature 0 with penalties read at step start, all paths stay identical. Proposition 2: for shared logits and simultaneous commit, counts exactly maximize sum c_v l_v - g sum C(c_v,2) — [arXiv 2609.39560](https://arxiv.org/abs/2609.39560)
- Self-Repulsion changes the sampling law and has strength lambda (64 deployed at K=10, tau=0.6); +2.06 points over self-consistency in blocks of 32 and +14.50 under pure diffusion on GSM8K plurality vote; all K paths commit a position at the same step at only 4.9% of positions, so the optimality result rarely applies — [arXiv 2609.39560](https://arxiv.org/abs/2609.39560)
- Confidence-based unmasking gives worse diversity than left-to-right decoding because uncertain tokens are delayed; tempered low-confidence / threshold remasking (temperature T_pos) recovers AR-like pass@k; a proposition under an idealized fork-token model shows higher T_pos raises fork entropy — [arXiv 2604.09921](https://arxiv.org/abs/2604.09921)
- Gumbel-top-k is used within one sample to pick positions (MaskGIT analysis, ReMaRL), which is not coupling across samples — [arXiv 2510.04525](https://arxiv.org/abs/2510.04525), [arXiv 2611.22576](https://arxiv.org/html/2611.22576)
- Stochastic beam search HAS been applied to masked LMs for protein sequence design, as a search over single-edit neighbourhoods scored by pseudo-log-likelihood, not exact sampling from a diffusion decoder — [arXiv 2603.10302](https://arxiv.org/abs/2603.10302)
- DAST states it assumes autoregressive LLMs and treats diffusion-LM diversification as out of scope — [arXiv 2609.33038](https://arxiv.org/abs/2609.33038)

### Inferences
- "Exact-marginal coupling (arithmetic / stratified / lattice) for masked diffusion, with any-order decoding" appears open. Absence in a few searches is not proof; check OpenReview (ICLR 2027 submissions) before claiming novelty.
- Novelty of simply porting arithmetic sampling is modest (the mathematics carries over directly). The dLLM-specific content would be the choice of digit order within and across steps (next section) and what survives order adaptivity.

### Gaps
- Arithmetic sampling / QMC on dLLMs: not found. Antithetic or Gumbel coupling across dLLM samples: not found.
- OpenReview and ACL Anthology were not searched systematically.

## Coupling across multiple positions and denoising steps, keeping gain after divergence

### Takeaway
Three routes keep per-path marginals exact: one arithmetic code over a chosen decision order, a multidimensional QMC point with one coordinate per position, and Array-RQMC (re-sort paths and re-randomize a stratified point set at every step). Only Array-RQMC is designed to keep the gain after paths diverge, and its proved rates cover low-dimensional ordered states, not LMs.

### Cited Findings
- Array-RQMC (L'Ecuyer, Lécot, Tuffin): simulate n chain copies in parallel; at each step sort copies by state, use a freshly and independently randomized low-discrepancy point set, matched by rank. Each copy obeys the correct probability law, so estimators are unbiased — [Operations Research 2008](https://pubsonline.informs.org/doi/10.1287/opre.1080.0556), [author preprint](https://people.rennes.inria.fr/Bruno.Tuffin/Publis/arrayrqmc.pdf)
- Proved rates (1-D state, inversion transitions, per step with step-dependent constants): variance O(n^-3/2) under stratification with mild extra assumptions; worst-case error O(n^-1 log n) on finite state spaces. Empirical rates look much better than proved ones — [author preprint](https://people.rennes.inria.fr/Bruno.Tuffin/Publis/arrayrqmc.pdf)
- Multivariate sorts, including a Hilbert-curve sort, have been compared for high-dimensional states — [Math. Comput. Simul.](https://dl.acm.org/doi/10.1016/j.matcom.2016.07.010)
- 2026 extension to Metropolis-Hastings chains: fixed-horizon MSE O(N^-4/3) in one dimension under bounded-variation assumptions; no joint rate in particles and horizon without contraction — [arXiv 2610.36431](https://arxiv.org/abs/2610.36431)
- Multidimensional alternative: token-level Sobol assigns one coordinate per token position; coverage is per position, not over whole sequences — [arXiv 2607.01179](https://arxiv.org/abs/2607.01179)
- Particle guidance in continuous diffusion: interacting drift applied to an i.i.d. batch leaves the joint a product (no diversity), so a coupled initialization is needed; with interaction, a marginal bias term appears that antisymmetric fields do not cancel — [arXiv 2605.06553](https://arxiv.org/abs/2605.06553)
- Masked diffusion likelihood is in general an intractable sum over unmasking orders; DUEL treats deterministic position selection to get exact likelihood — [arXiv 2603.01367](https://arxiv.org/abs/2603.01367)

### Inferences (none verified experimentally or by a source for dLLMs)
1. Digit order is a free design choice in dLLMs. Tokens committed in the same step are conditionally independent given the canvas, so they can be serialized in any order determined by the canvas without changing the law. Lattice/stratified coverage is concentrated on the first log2(k)-or-so bits of the decisions, so putting the positions that matter most (e.g. most uncertain) first changes which partial events are guaranteed covered. The full-string guarantee is unaffected.
2. Position-indexed coordinates stay exact under adaptive order. Give path i a point u_i in [0,1]^L, coordinate j for position j. If each position is drawn once and the choice of which position comes next depends only on coordinates already used, then coordinate j is still independent uniform when read, so each path's marginal is exact. Randomized nets or per-coordinate stratification across paths then couple paths even when their unmasking orders differ. Remasking needs fresh coordinates per redraw. Guarantee obtained: exact marginals only; no coverage theorem once conditionals differ.
3. Array-RQMC for dLLMs: at each step, sort the K canvases by a key computed from the past (e.g. a 1-D projection of hidden states, or the CDF of a pivot position), then assign fresh stratified points by rank. Marginals stay exact for any sort key, because the point each rank receives is uniform and independent of the history. The key affects only the size of the gain. No tuned continuous hyperparameter, but the key is a design choice and no rate is proved for high-dimensional categorical states. At the all-masked first step all states coincide, where stratification is exact.
4. After divergence, aligned inverse-CDF coupling gives anti-correlation only if paths' CDFs are similar in layout. That depends on vocabulary order (DAST-like semantic ordering helps). A maximal-repulsion or optimal-transport coupling of two or more different categorical conditionals (maximize Pr[tokens differ] given marginals) is exact and computable per step: for two paths, Pr[equal] can be driven down to the minimum max(0, max_v (p_v + q_v - 1)). This follows from elementary coupling arguments; no LM paper with this construction and a multi-step theorem was found. Sequentially coupling K > 2 different conditionals optimally is a harder multi-marginal transport problem.
5. Important caveat for any per-step coupling: it must not let a path's conditional depend on peers' realized tokens in a way that reweights probabilities (that is what Self-Repulsion does, and it changes marginals). Exactness requires coupling only through the randomness, with each path's draw uniform given its own history.
6. No-regression option: stratify only the first decisions (or one uniform per path via arithmetic coding), use independent randomness afterwards. The AM-GM argument above then still gives pass@k >= i.i.d. for any success set. The argument does not automatically carry over to Array-RQMC or position-wise coupling, where later steps need their own analysis.
7. Expected size of the gain is bounded by min(1,kp) - (1-(1-p)^k); problems with p near 0 or near 1 cannot show it. Evaluation should concentrate on p around 1/k.

### Gaps
- No source gives a guarantee that coverage gain persists after trajectories diverge in language models (AR or dLLM).
- No source applies Array-RQMC or multi-step optimal-transport coupling to LM or dLLM sampling (only lightly searched).
- No theory found linking string-level coverage to answer-level (semantic) coverage.
- Whether the arithmetic-coding ceiling-saturation reported by QuasiMoTTo holds for masked diffusion decoders, long reasoning outputs or larger models is untested in the sources.
