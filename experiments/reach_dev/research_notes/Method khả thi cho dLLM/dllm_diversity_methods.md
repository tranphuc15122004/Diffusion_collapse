# Training-free methods for cross-sample diversity in masked diffusion LMs (LLaDA, Dream), 2024 to Dec 2026

Search date: 2026-12-20. "Abstract only" or "excerpt only" marks papers whose method section was not read in full. Numbers are the authors' own; none were reproduced.

## Q1. Which training-free dLLM sampling/decoding methods target diversity across samples? Claims, measurements, limitations

### Takeaway
The space is crowded: position tempering, commitment-rule changes, one-step order interventions, token repulsion, feature/gradient repulsion, DPP beam selection, embedding noise, semantic steering, SMC variants, MCMC correction and schedule ensembles all exist. The most direct "penalise what other samples did" ideas are taken (Self-Repulsion, ODD, D5P4, diversity-steered sampling).

### Cited Findings

**A. Randomising or changing position selection (order)**
- "A Tale of Two Temperatures" (Olausson et al., COLM 2026): TLC samples unmask positions from confidences tempered by a position temperature T_pos; TCT replaces the hard threshold with a sigmoid Bernoulli. LLaDA-8B and Dream-7B on GSM8K (300 items), MATH-500, HumanEval, MBPP, L=256, blocks of 32, token T=0.8; T_pos=1 (TLC), 0.1 (TCT). — [arXiv](https://arxiv.org/html/2604.09921), [COLM](https://proceedings.colm.cc/paper_files/paper/2026/hash/7b102c908e9404dd040599c65db4ce3e-Abstract-Conference.html)
  - Claim: TLC closely tracks AR pass@k except Dream on HumanEval; TCT is slightly below AR in pass@k but better in pass@NFE (about 2x fewer NFEs on MATH to exceed 70%). — [source](https://arxiv.org/html/2604.09921)
  - Limits stated: too-high T_pos hurts coherence; TLC does not close the AR gap on LLaDA-2-mini or SDAR (models with less diffusion training); TCT's self-consistency voting plateaus below AR (flatter answer distribution). — [source](https://arxiv.org/html/2604.09921)
- Jeon et al. (2026-09): the diversity loss comes mostly from low-confidence remasking (LCR: sample at all masked positions, commit the most probable sample), which suppresses non-top tokens roughly as (1-c)^m in an i.i.d. toy model. TPP (pick position by top-token probability, then sample there) gives pass@k comparable to AR on LLaDA-8B and LLaDA-1.5. On LLaDA, non-top commitments at T=1.2 are 37.6%/36.2% under TPP vs 0.7%/1.1% under LCR. — [arXiv](https://arxiv.org/html/2609.34509)
  - EGI: first commit at the highest-entropy position (T=0.9), then TPP (T=0.6). Reported above AR: Div-Self-BLEU 52.3 to 58.1 (GSM8K), 57.2 to 58.8 (HumanEval); Potential@64 93.0 to 94.0 (GSM8K), 54.5 to 69.7 (HumanEval). 64 rollouts, four benchmarks; gains extend to GRPO training. — [source](https://arxiv.org/abs/2609.34509)
- Fork-dLLM (Frković, Jazbec, Naesseth, 2026-09): in Fast-dLLM, when no position passes the threshold, commit the leftmost masked position instead of the most confident. Matches AR pass@k with 2-3x fewer NFEs on LLaDA-8B and Dream-7B. Ablation: replacing this fallback by lowest-confidence, highest-entropy or random selection scales worse. Also reports that tuned Fast-dLLM is much closer to AR than earlier comparisons suggested. — [arXiv](https://arxiv.org/abs/2609.39859)

**B. Cross-sample repulsion or coupling (batch-aware)**
- ODD, "Free Lunch for Pass@k?" (Lamont et al., 2026-03): each sample's logits take a gradient step away from the span of previous samples' features (max-pooled token probabilities), annealed over steps. LLaDA-8B-Instruct quantised to 4-bit, HumanEval and 200 GSM8K items. Pass@16 at T=1.0: GSM8K 81.3 (baseline) vs 87.9 (alpha=64); HumanEval 42.7 vs 51.3 (alpha=8/16). A DPP (DiverseFlow) variant gave smaller gains. — [arXiv](https://arxiv.org/html/2603.04893), [code](https://github.com/sean-lamont/odd)
  - Limits stated: large alpha lowers HumanEval; pass@1 can drop slightly. — [source](https://arxiv.org/html/2603.04893)
- Self-Repulsion, SR (Helcig and Jaggi, 2026-09-30): at each still-masked position, subtract from a token's logit a penalty proportional to the number of peer paths that committed it at that position; paths commit in sequence within a step (cascade). No extra forward or backward pass. K=10, LLaDA-8B (LLaDA-1.5 for GSM8K only), GSM8K, MATH, TruthfulQA. — [arXiv](https://arxiv.org/html/2609.39560)
  - Claims: GSM8K plurality 80.38% (T=0) vs 70.17% greedy; +2.06 points over self-consistency in blocks of 32 and +14.50 with no blocks at 1280 NFEs. Penalty on a path's own distribution (no peers) returns to the temperature curve. — [source](https://arxiv.org/html/2609.39560)
  - Its reproductions in blocks of 32 (GSM8K coverage): self-consistency 89.70, TAPS 91.00, ODD 92.17, SR 93.5-94.7. — [source](https://arxiv.org/html/2609.39560)
  - Limits: LLaDA family only; voting barely improves beyond K=10 although coverage rises; MATH plurality of the count variant trails self-consistency by 0.10; TruthfulQA shows little to gain; SR is below self-consistency in pass@k only at k<=2; per-sample accuracy falls in blocks. — [source](https://arxiv.org/html/2609.39560)
  - Theory claim: re-coupling samples at fixed per-sample marginals can raise coverage by at most (1-1/K)^K < 1/e over independent sampling. — [source](https://arxiv.org/html/2609.39560)
- D5P4 (Lys et al., 2026-03): beam search for discrete diffusion; each step selects beams by greedy MAP of a partitioned DPP (quality = self-certainty, kernel = last hidden states). Claims better diversity and pass@k on open-ended, QA and math with near-zero overhead. — [arXiv](https://arxiv.org/abs/2603.19146), [code](https://github.com/jonathanlys01/d5p4)
- Diversity-steered sampling (Park and Cho, 2025-10): penalise semantic entailment with previous samples using a finetuned NLI model, on partially masked states; importance reweighting to debias. Aimed at uncertainty estimation; needs an extra trained scorer and sequential sampling. — [arXiv](https://arxiv.org/abs/2510.21310)
- UAG (ACL Findings 2026): gradient penalty against banks of previous outputs/hidden states, for diffusion and transformer generators (excerpt only). — [ACL](https://aclanthology.org/2026.findings-acl.777.pdf)

**C. Perturbing inputs or single-sample guidance**
- TAPS, Time-Annealed Perturbation Sampling: Gaussian noise on prompt embeddings in early denoising, rescaled and norm-projected, then annealed to zero. LLaDA-8B and TraDo-8B; claims higher semantic and lexical diversity on WritingPrompts and Arena-Hard creative writing with quality preserved. Also reports early perturbations change semantics far more than late ones. A token-masking variant of the prompt is discussed. — [arXiv](https://arxiv.org/html/2601.22629)
- SAKE (2026-07): training-free kernel (Renyi-2) entropy guidance over tokens within one sequence; claims better fidelity-diversity trade-off and multi-sample results; about 7% throughput cost. Peers are not used. — [arXiv](https://arxiv.org/html/2608.00024)
- Soft-masking blends top-k predicted embeddings into mask tokens but needs continued training; it targets quality, not diversity. — [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/ac6bd5acdf0c9446389e56e919f62ff0-Paper-Conference.pdf)
- Adding Gaussian noise to mask embeddings to select different joint modes exists as Condor, which requires training (from scratch, TinyStories). — [arXiv](https://arxiv.org/html/2609.06324v5)

**D. Sequence-level target correction, particles, search**
- IMH, "Locally Confident, Globally Stuck" (Fang et al., 2026-04): argues confidence gating caps sequence entropy; samples an approximate power distribution q^alpha by independent Metropolis-Hastings with batched lookahead; claims better pass@1/pass@k trade-off than random or low-confidence remasking on LLaDA and WeDLM. — [arXiv](https://arxiv.org/html/2604.00375)
- PG-DLM particle Gibbs over denoising trajectories, reward-guided. — [arXiv](https://arxiv.org/abs/2507.08390)
- Self-rewarding SMC (Luo et al., 2026-02): particles weighted by product of committed-token confidences, resampled when ESS < N/2; framed against path-diversity collapse but returns one high-confidence sequence. — [arXiv](https://arxiv.org/abs/2602.01849), [code](https://github.com/Algolzw/self-rewarding-smc)
- LP-SMC (Ahmadi et al., 2026-10): Chopthin resampling plus weight floor to stop lineage loss; raises oracle coverage by 1.8 to 25.6 points (abstract only). — [arXiv](https://arxiv.org/abs/2610.25932)
- Nested / fully-adapted SMC for steering (workshop) notes parent duplication and draws distinct children. — [arXiv](https://arxiv.org/abs/2608.20123)
- S^3 (2026-04): verifier-guided expand-and-resample with diversity-preserving stratified resampling and majority vote; LLaDA (MATH-500 25.6 to 30.2). — [arXiv](https://arxiv.org/html/2604.06260v1)
- Discrete Feynman-Kac Correctors (temperature control by SMC; abstract only). — [arXiv](https://arxiv.org/abs/2601.10403)
- TReASURe: tree search branching only at commitment events, to get distinct order and token children (excerpt of method). — [arXiv](https://arxiv.org/abs/2509.23146)
- Order-Token Search (EMNLP 2026): beam over both unmask order and tokens, branching at block boundaries; targets pass@1. — [ACL](https://aclanthology.org/2026.emnlp-main.24.pdf)
- UnMaskFork (MCTS over masking-ratio actions) and SOAR (position beam search when confidence is low) (excerpts only). — [UMF](https://arxiv.org/html/2602.04344v1), [SOAR](https://arxiv.org/html/2602.10953)

**E. Ensembles over configurations, shared-state reuse**
- HEX (ICLR 2026): majority vote over block sizes {8,16,32,64,128}; large accuracy gains on GSM8K, MATH, ARC-C, TruthfulQA. Block-schedule diversity across samples is therefore claimed. — [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/4e26e507810246a2e4e86d4f99da7831-Paper-Conference.pdf)
- dVoting (2026-02): keep positions that agree across samples, remask and regenerate the rest, iterate. Uses remasking to converge, not to diversify. Reports about 50% of positions shared by at least 2 samples. — [arXiv](https://arxiv.org/html/2602.12153v1), [code](https://github.com/fscdc/dVoting)
- CAPR (2026-06, RL training): fork sibling continuations at mid-trajectory from a cached prefix. — [arXiv](https://arxiv.org/abs/2606.04396)
- ForkGRPO (2026-10, RL training): fork at high-entropy, sentence/newline boundary positions of a left-to-right reference trajectory. — [arXiv](https://arxiv.org/abs/2610.19408)

**F. Adjacent, not primarily diversity**
- DADR (2026-12-11): dependence-aware commit sets plus spaced revision; authors state its Self-BLEU diversity is worse than most baselines. Also reports confidence decoders looping in 92-96% of sampled open-ended outputs on LLaDA-8B-Base without blocks. — [arXiv](https://arxiv.org/abs/2612.18366)
- NAVIRA: decoupled stochastic remasking with temperature schedules (170M model), balances entropy against fluency. — [arXiv](https://arxiv.org/html/2606.06031)
- Shared-Gumbel coupling in dLLMs is used to reduce or preserve randomness, not to repel: speculative decoding (SPOT) and consistency distillation (MultiMDM). — [SPOT](https://arxiv.org/html/2610.22543), [MultiMDM](https://arxiv.org/abs/2607.19686)

**G. Autoregressive-side tools not found applied to dLLMs in these searches**
- Arithmetic sampling: shared-shift lattice codes give unbiased, parallel, diverse samples. — [ICML 2023](https://proceedings.mlr.press/v202/vilnis23a.html)
- Gumbel-top-k / stochastic beam search: sampling without replacement. — [ICML 2019](https://proceedings.mlr.press/v97/kool19a.html)

### Inferences
- A new method must beat at least TLC, TPP/EGI, Fork-dLLM, SR and ODD at matched NFEs, with a jointly tuned temperature baseline. Fork-dLLM's tuning finding and SR's temperature sweep show that weak baselines inflate gaps.
- ODD's gains (vs greedy/temperature, 4-bit) are much larger than the gains SR measures when reproducing ODD (BF16, blocks of 32). The settings differ, so this is not a direct contradiction.
- Open-ended/creative diversity is mainly covered by TAPS and D5P4; reasoning pass@k is where most competitors are.

### Gaps
- No independent head-to-head comparison of all of TLC, TPP/EGI, Fork-dLLM, SR, ODD, TAPS, D5P4 was found.
- Most recent works (Sep-Oct 2026) are preprints; acceptance status and several code releases unverified.
- No diversity study on Dream was found for SR or ODD (both LLaDA).

## Q2. Role of unmasking ORDER and of the first revealed (answer-head) position in diversity and accuracy

### Takeaway
Order clearly affects both, and the first step or two are disproportionately important, but the cause of the diversity loss is disputed: deferring forks (Ni) versus LCR's sample-then-filter rule (Jeon). Early commitment of the answer lowers accuracy in free-form reasoning.

### Cited Findings
- Ni et al. "The Flexibility Trap" (2026-01): arbitrary order (LCR) has flatter pass@k than AR order on LLaDA, Dream, LLaDA-1.5; at k=1024 its solved set is largely a subset of AR's (HumanEval: 21.3% AR-only vs 0.6% the reverse); pass@k falls monotonically as block size grows; connectives are deferred and their entropy collapses. — [arXiv](https://arxiv.org/html/2601.15165)
- Jeon et al.: TPP also defers uncertain positions yet matches AR, so filtering rather than order is the main cause. Contradicts the causal reading of Ni. — [arXiv](https://arxiv.org/html/2609.34509)
- EGI: changing only the first commit (highest-entropy position) raises decoding-order divergence (0.39 to 0.52 HumanEval, 0.45 to 0.52 GSM8K, vs TPP) and pass@k above AR; raising first-step temperature in AR alone gives much smaller gains. — [source](https://arxiv.org/abs/2609.34509)
- Fork-dLLM: a left-to-right fallback at the uncertain steps (about 1/8 of tokens, nearly half of token entropy) accounts for most of the diversity gain; making parallel steps greedy barely changes scaling. — [arXiv](https://arxiv.org/abs/2609.39859)
- 2-temps: under an "anchor-fork" model, raising T_pos provably raises expected fork entropy; any strategy that resolves a fork before its anchors keeps more entropy, so AR is not special. — [arXiv](https://arxiv.org/html/2604.09921)
- "Early Decisions Matter" (Kim et al., 2026-04): in non-block confidence decoding, the order clusters spatially and outcomes hinge on the first unmasked positions; a 5M-parameter trained planner for step 1 plus EOS temperature annealing improves reasoning (accuracy focus, needs training). — [arXiv](https://arxiv.org/abs/2604.10567)
- Where-to-Unmask (Asano et al., 2026-02): oracle ordering raises GSM8K LLaDA from 0.605 (margin) to 0.845; perturbing early steps degrades accuracy more than late ones. — [arXiv](https://arxiv.org/abs/2602.09501)
- SAS learns an order policy with a frozen denoiser (GSM8K pass@1 64 to 76%). — [arXiv](https://arxiv.org/html/2606.23567)
- "Answer First, Reason Later" (Yeom et al., 2026-08): restricting commits to a window of 16 past the left-most mask helps (LLaDA-8B MATH L=512 +8.1 points); delaying a reserved one-token answer slot beats delaying an equally timed reasoning token by +2.5 (LLaDA-8B), +2.2 (LLaDA-1.5), +13.9 (Dream) points. Single-sample accuracy, not diversity. — [arXiv](https://arxiv.org/html/2608.05687)
- "Thinking Out of Order" (2026-01): LLaDA loses under 15% relative accuracy when the answer is requested before reasoning, far less than AR; Dream is intermediate. — [arXiv](https://arxiv.org/html/2601.22035v1). This is in tension with "Answer First, Reason Later", which finds early answer commitment costly; prompts, metrics and samplers differ.
- LLaDA-2.1 study: changing only reveal order shifts target log-likelihood by up to 0.49 nats/token; confidence-first order is close to left-to-right on content tokens. — [arXiv](https://arxiv.org/html/2606.00997)
- TAPS: early-step perturbations move semantics much more than late ones. — [arXiv](https://arxiv.org/html/2601.22629)

### Inferences
- Because conditionals are not an exact factorisation of one joint (0.49 nats/token), different orders sample from different effective distributions; this is why order can act as a diversity knob at all.
- "First revealed position" matters in two distinct senses: the highest-entropy first commit (helps diversity, EGI) and early commitment of the answer slot (hurts accuracy). A method exploiting the first position has to separate them.

### Gaps
- No paper found that measures cross-sample diversity as a function of which token/answer position is revealed first, with answer position controlled.
- No paper found that reconciles EGI's highest-entropy first step with Fork-dLLM's finding that entropy-based fallback is worse than left-to-right.

## Q3. Which dLLM-specific mechanisms appear NOT yet used for diversity?

### Takeaway
No major mechanism (any-order, remasking, shared pre-divergence state, block parallelism) is wholly untouched. What remains are narrow combinations, chiefly cross-sample coordination of WHERE to commit and unbiased or without-replacement coupling at fork positions; their novelty is unverified beyond the searches listed here.

### Cited Findings (status of each mechanism)
- Any-order: used by TLC/TCT, TPP/EGI, Fork-dLLM, Order-Token Search, TReASURe. — [2-temps](https://arxiv.org/html/2604.09921), [EGI](https://arxiv.org/abs/2609.34509), [Fork](https://arxiv.org/abs/2609.39859), [OTS](https://aclanthology.org/2026.emnlp-main.24.pdf), [TReASURe](https://arxiv.org/abs/2509.23146)
- Cross-sample token information: used by SR (same position), ODD (pooled features), D5P4 (hidden-state DPP). SR says it couples through committed tokens; its variant using peers' predicted distributions degenerates at T=0 under start-of-step reading. — [SR](https://arxiv.org/html/2609.39560), [ODD](https://arxiv.org/html/2603.04893), [D5P4](https://arxiv.org/abs/2603.19146)
- SR lets a repelled path defer a contested position only as a side effect; its commit rule is unchanged and it does not penalise position choice. — [source](https://arxiv.org/html/2609.39560)
- Remasking: used for quality correction (PURE, CORE, T2M, ReMDM), for convergence across samples (dVoting), and for entropy preservation within a sequence (NAVIRA). — [PURE](https://aclanthology.org/2026.findings-acl.1234/), [CORE](https://proceedings.mlr.press/v306/zhai26b.html), [T2M](https://arxiv.org/html/2604.18738v3), [ReMDM](https://arxiv.org/html/2503.00307), [dVoting](https://arxiv.org/html/2602.12153v1), [NAVIRA](https://arxiv.org/html/2606.06031)
- Shared state then branch: used in search and RL (TReASURe, OTS, CAPR, ForkGRPO), and in speed-oriented BlockBatch and LoPA. — [CAPR](https://arxiv.org/abs/2606.04396), [ForkGRPO](https://arxiv.org/abs/2610.19408), [BlockBatch](https://aclanthology.org/2026.findings-emnlp.1492.pdf), [LoPA](https://arxiv.org/html/2512.16229v1)
- Block schedules across samples: HEX. — [HEX](https://proceedings.iclr.cc/paper_files/paper/2026/file/4e26e507810246a2e4e86d4f99da7831-Paper-Conference.pdf)

### Inferences (candidate gaps; "not found" is not proof of absence)
1. Cross-sample ORDER/position repulsion or stratification: give the K samples deliberately different first (or fork) positions or order prefixes, e.g. a low-discrepancy or without-replacement draw over positions. Searches found only independent randomisation (TLC, EGI) and token repulsion (SR). Risk: reads as a small extension of EGI or SR; must show gain beyond TLC with large K.
2. Shared-shift / without-replacement sampling at fork positions (arithmetic sampling, Gumbel-top-k on the first high-entropy commit, a dLLM analogue of top-K first-token branching). Not found for masked dLLMs. Unlike repulsion it can keep per-sample marginals (arithmetic sampling is unbiased). Risks: SR cites a coverage ceiling for marginal-preserving coupling and already behaves near hard exclusion at its deployed strength; reviewers may call it a direct port.
3. Fork-then-share for NFE efficiency with diversity as the objective: decode the pre-divergence common state once, then stratify at the detected fork. Pieces exist (ForkGRPO, CAPR, TReASURe, dVoting); a training-free inference-time version judged by pass@NFE was not found. Risk: high overlap.
4. Remask-to-branch: from finished samples, remask fork positions plus dependents and resample away from peers (the reverse of dVoting's sign). Not found as a diversity method. Risk: particle Gibbs (PG-DLM) and IMH are close in spirit.
5. Using the bidirectional prediction to choose forks by how much alternatives change the rest of the canvas (predicted downstream divergence) instead of by local entropy. IMH uses lookahead for quality-weighted tempering; no diversity-fork selector of this kind was found.
6. Coupling within the same forward pass of repulsion and position choice (penalise committing a position peers already committed early). Not found; close to SR.

Publication judgement (inference): a plain new "diversity trick" on LLaDA GSM8K pass@k is unlikely to be enough given at least six 2026 methods on exactly this. A publishable angle would need (a) a mechanism SR/EGI/TLC cannot express, (b) marginal preservation or another guarantee they lack, (c) both LLaDA and Dream, matched NFEs, tuned temperature and tuned Fast-dLLM baselines, and (d) semantic diversity, not only lexical.

### Gaps
- Searches were web searches via a general engine plus arXiv pages; OpenReview submissions under review (ICLR 2027) were not systematically checked and may already cover candidates 1-6.
- DUS, DAPD, GRID and similar dependency-aware parallel samplers were not examined for diversity effects.
- Whether any of candidates 1-6 works is untested.
