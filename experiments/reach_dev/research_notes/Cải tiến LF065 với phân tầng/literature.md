# Literature: diversity / multi-answer coverage when sampling diffusion LMs, plus portable AR coupling techniques (2024 – Dec 2026)

Scope note: about 18 search/fetch calls. arXiv ids below were opened unless marked **[UNVERIFIED]**. Many 2026 papers are preprints whose venue could not be confirmed. Numbers come from abstracts or HTML text. I did not read full PDFs except TLC and DAST (HTML).

## Q1. Which papers address diversity / mode collapse / homogeneity in diffusion-LM sampling?

### Takeaway
2026 brought a cluster of dLLM-specific diversity papers. Most of them blame the *unmasking-order / remasking rule* for collapse: low-confidence remasking filters out low-probability branches and defers high-entropy "fork" tokens. The main families are:
- tempered or stochastic remasking (TLC/TCT);
- initialization at a fork position (EGI);
- early-step conditioning perturbation (TAPS);
- batch repulsion (ODD, Self-Repulsion);
- batch DPP beam selection (D5P4);
- SMC.

None of them evaluates on CoverageQA. None uses law-preserving coupled RNG across draws, except via the AR-side arithmetic-sampling line (Q2).

### Cited Findings
- **TLC / TCT: "A Tale of Two Temperatures: Simple, Efficient, and Diverse Sampling from Diffusion Language Models"** (Olausson, Jazbec, Wang, Solar-Lezama, Naesseth, Mandt, Nalisnick; arXiv 2604.09921, Apr 2026; venue not listed). This is very likely the source of our TLC10 baseline. — [arXiv HTML](https://arxiv.org/html/2604.09921v1)
  - Theory: fork tokens are defined as positions whose value nearly determines the semantic outcome. Under "anchor-fork degeneracy", revealing high-confidence anchors first collapses fork entropy linearly.
  - Mechanism: a separate position temperature T_pos. TLC samples K positions without replacement with weight c_k^(1/T_pos). T_pos→0 gives LC remasking and T_pos→∞ gives uniform random order. TCT unmasks each position with probability σ((c_k−λ)/T_pos).
  - Evaluation: LLaDA-8B-Instruct and Dream-7B on GSM8K, MATH-500, HumanEval and MBPP, measured by pass@k and pass@NFE. TLC "closely tracks" the AR (left-to-right) baseline in pass@k. LC underperforms AR everywhere. TCT gives about 2x fewer NFEs than AR to reach about 70% on MATH (LLaDA).
  - Gaps: no CoverageQA, no cross-draw coupling, no first-token analysis.
- **EGI / TPP: "Low-Confidence Remasking Traps Flexibility: Realizing Arbitrary-Order Potential for Diverse Rollouts in Diffusion LLMs"** (Jeon, Jeon, Kim, Kim, No; arXiv 2609.34509, 28 Sep 2026). EGI is our baseline: Entropy-Guided Initialization. — [arXiv abs](https://arxiv.org/abs/2609.34509)
  - Diagnosis: diversity loss comes mainly from LCR, which samples a token at every masked position but keeps only the most confident one. This "exponentially suppress[es]" low-probability tokens as more positions compete.
  - TPP picks the position whose top token has the highest probability, then *samples* from that position's full distribution. It restores Pass@k to about left-to-right level.
  - EGI samples the **first token at the highest-entropy position**, then continues with TPP, and improves coverage beyond left-to-right. It is tested on LLaDA / LLaDA-1.5; the abstract gives no numbers.
  - **Closest prior art to our "control which position is decoded first for diversity" component.**
- **"The Flexibility Trap"** (Ni et al., arXiv 2601.15165, 2026). It attributes weaker Pass@k under arbitrary order to "entropy degradation": confidence ordering defers high-entropy connectors. Strict left-to-right order keeps higher Pass@k on LLaDA-Instruct. This supports our leftmost-floor schedule as a principled move toward L2R. — [summary page](https://agihunt.info/en/papers/2601.15165) (secondary aggregator; primary arXiv not opened)
- **TAPS: "Time-Annealed Perturbation Sampling: Diverse Generation for Diffusion Language Models"** (Wu et al., arXiv 2601.22629, Jan 2026). The ICML 2026 listing exists, and a NeurIPS 2026 poster appears under the title "Denoising Time Matters: Diverse Generation in Diffusion Language Models" (same abstract). — [arXiv](https://arxiv.org/abs/2601.22629v1), [ICML](https://icml.cc/virtual/2026/74370), [NeurIPS](https://neurips.cc/virtual/2026/poster/154837)
  - Mechanism: it perturbs the conditioning embedding early in denoising and anneals the perturbation away later. Early steps fix semantics and late steps fix wording.
  - Results: LLaDA and TraDo, with better semantic/lexical diversity and reasoning preserved.
  - Not law-preserving: it changes the conditional.
- **ODD: "Free Lunch for Pass@k? Low Cost Diverse Sampling for Diffusion Language Models"** (Lamont et al., arXiv 2603.04893, Mar 2026; NeurIPS 2026 poster listing; code at github sean-lamont/odd). Orthogonal Diverse Diffusion builds feature vectors from intermediate diffusion states and repels new samples from earlier ones. Tested with LLaDA-8B-Instruct on HumanEval and GSM8K, with better diversity and Pass@k. Not law-preserving (repulsion biases samples). — [arXiv](https://arxiv.org/abs/2603.04893), [NeurIPS](https://neurips.cc/virtual/2026/poster/148432)
- **Self-Repulsion (SR): "Self-Repulsive Sampling for Diffusion Language Models"** (Helcig, Jaggi; arXiv 2609.39560, 30 Sep 2026). — [arXiv abs](https://arxiv.org/abs/2609.39560)
  - Mechanism: each path lowers a token's logit in proportion to how many peers have already committed that token at that position. Commits are sequential within a batched step. It needs no extra forward passes and works even at T=0.
  - Results: LLaDA-8B-Instruct, 10 paths, 128 steps. GSM8K plurality vote is 80.38% for deterministic SR vs 70.17% for greedy. At T=0.6 it beats self-consistency by +2.06 pp (32-token blocks) and +14.50 pp (pure diffusion).
  - The authors argue voting gains come mainly from **coverage of correct answers**.
  - It changes per-sample marginals (inference from the mechanism, not stated).
- **D5P4: "Partition Determinantal Point Process for Diversity in Parallel Discrete Diffusion Decoding"** (Lys, Gripon, Marmoret, Mauch, Cardinaux, Boukli Hacene, Pasdeloup; arXiv 2603.19146, v2 Jun 2026). — [arXiv abs](https://arxiv.org/abs/2603.19146)
  - Mechanism: beam-style decoding for discrete diffusion, with intermediate beam selection solved as MAP under a partitioned DPP, a "model-internal batch objective".
  - Results: the abstract claims better diversity and pass@k coverage at matched quality. No numbers or models appeared on the abstract page.
  - Not law-preserving.
- **"Self-Rewarding Sequential Monte Carlo for Masked Diffusion Language Models"** (arXiv 2602.01849, 2026). It uses trajectory-level confidence as importance weight with resampling. Tested on MDLM, BD3-LM, LLaDA 1.5 and Dream-7B. Its aim is quality; its only diversity claim is that the population does not collapse to one particle. — [arXiv](https://arxiv.org/html/2602.01849)
- **"Re-evaluating Confidence Remasking in Masked Diffusion Language Models"** (arXiv 2606.12232, Jun 2026). Under non-greedy decoding, confidence-based remasking (WINO) improves pass@1 but **aggravates the diversity collapse** of confidence-based unmasking. Its gain over Fast-dLLM shrinks to about 0.7% at pass@64. — [arXiv](https://arxiv.org/html/2606.12232v1)
- **Order-Token Search: "Improving Diffusion Language Model Decoding through Joint Search in Generation Order and Token Space"** (arXiv 2601.20339, 2026). It compares LC, random and AR orders on LLaDA / LLaDA-1.5 by pass@1 and pass@k, and searches jointly over order and tokens. — [arXiv](https://arxiv.org/pdf/2601.20339v1)
- **ReMaRL** (arXiv 2611.22576) learns unmask/remask policies in frozen dLLMs. Only the bibliography was seen, so its diversity relevance is unclear. — [arXiv](https://arxiv.org/pdf/2611.22576)
- **LLaDA** (Nie et al., arXiv 2502.09992; NeurIPS 2025). This is the base sampler: low-confidence remasking, semi-AR blocks. — [NeurIPS PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/48b383b24230e0e6e649d9c98dae4d8c-Paper-Conference.pdf)

### Inferences
- The literature converges on the view that **order rules that defer fork tokens cause collapse**. Remedies push toward L2R (Flexibility Trap), sample positions stochastically (TLC), or start at the fork (EGI).
- LF065 (leftmost floor from step 0) sits squarely in this family. Reviewers will ask how it differs from EGI and TLC and from plain semi-AR / L2R.
- The defensible distinction is:
  - (i) a soft floor rather than a hard order;
  - (ii) the head is the *answer-start* position, which on short-answer CoverageQA is the semantic fork;
  - (iii) the combination with law-preserving cross-draw coupling, which none of the dLLM papers use.
- All batch-level dLLM diversity methods found (SR, ODD, D5P4, TAPS) change the per-sample law. Our "law-preserving coupling" angle is unoccupied in the dLLM literature as far as I found.
- Directly comparable baselines worth adding: SR (cheap, no extra passes, LLaDA-8B-Instruct, code-free description) and ODD (public code). Both target the same coverage notion.

### Gaps
- "RCD" baseline: I did not identify which paper "RCD" refers to; not searched.
- ReMDM (Wang et al., "Remasking Discrete Diffusion Models with Inference-Time Scaling", arXiv 2503.00307) is **[UNVERIFIED]** this session. It is likely relevant as a remasking sampler.
- I could not obtain numeric results for EGI, D5P4 or ODD. Their abstracts give none.
- I did not find any dLLM paper evaluated on CoverageQA or NoveltyBench.

## Q2. Coupled / correlated sampling across a batch (stratified, antithetic, QMC, arithmetic, Gumbel-top-k, SWOR) and application to diffusion LMs

### Takeaway
Head-token stratification with exact per-draw marginals is **already implied by arithmetic sampling** (Vilnis et al., ICML 2023). Arithmetic sampling is randomized-QMC systematic sampling over the whole-sequence arithmetic code, and its first-token choice is exactly stratified/systematic sampling of the first token. Follow-ups apply the same idea:
- Quasi-random Multi-Sample Inference (arXiv 2411.06251) applies it to self-consistency;
- DAST (arXiv 2609.33038) adds semantic vocabulary reordering.

This is real prior-art risk for "head-token stratification" in the AR setting. I found **no paper applying arithmetic/QMC coupling to masked diffusion LMs**; DAST explicitly leaves dLLMs out of scope.

### Cited Findings
- **Arithmetic Sampling: Parallel Diverse Decoding for Large Language Models** (Vilnis, Zemlyanskiy, Murray, Passos, Sanghai; ICML 2023, PMLR v202; arXiv 2210.15458). — [PMLR](https://proceedings.mlr.press/v202/vilnis23a.html), [arXiv](https://arxiv.org/abs/2210.15458), [ICML slides](https://ICML.cc/media/icml-2023/Slides/24273.pdf)
  - Mechanism: the LM defines an arithmetic codebook over sequences. K code points on a randomly shifted lattice give non-independent samples, decoded in parallel.
  - Unbiasedness: each shifted lattice point is marginally uniform.
  - Results: WMT. It more than halves the std of expected-BLEU estimates and closes up to 63% of the BLEU gap between sampling and beam search.
- **Quasi-random Multi-Sample Inference for Large Language Models** (arXiv 2411.06251; ICLR 2025 listing). It applies arithmetic sampling to self-consistency and MBR, reporting +3–5 pts on GSM8K and +0.45–0.89 COMET on WMT19. — [arXiv](https://arxiv.org/abs/2411.06251), [ICLR 2025](https://iclr.cc/virtual/2025/36129)
- **DAST: "Improving the Diversity of LLM Outputs without a Trade-off"** (Ryoma Sato; arXiv 2609.33038, 27 Sep 2026; preprint). — [arXiv abs](https://arxiv.org/abs/2609.33038), [HTML](https://arxiv.org/html/2609.33038)
  - Coupling: a single shared offset p ~ U[0,1] with p_i = (p + (i−1)/K) mod 1, i.e. systematic, evenly spaced arms. Each arm stays uniform, so **per-sample marginals are unchanged**; only the joint law is coupled.
  - Novel element (**TokenTour**): vocabulary IDs are reordered once per model so that semantically similar tokens are adjacent. Neighbouring CDF strata then hold synonyms, so evenly spaced arms avoid picking near-duplicates. The paper's figure example has first tokens christmas / Thanksgiving / Mother.
  - Experiments:
    - Task and metric: ProtoQA, Max Answers@3.
    - Models: SmolLM2-1.7B, Qwen2.5-1.5B/3B/7B-Instruct, with 33 samples.
    - Gains: arithmetic sampling is about +2–4 pts over i.i.d.; DAST adds up to +0.33 over arithmetic sampling (outside the CIs for Qwen-1.5B/3B).
    - Overhead: about 2 µs per step.
  - **It does not prove a non-decrease of expected distinct outputs.** Its only theorem says some finite K covers any fixed sequence with probability 1, which i.i.d. sampling cannot guarantee.
  - It mentions diffusion LMs only as out-of-scope parallel work.
- **Gumbel-top-k / Stochastic Beam Search**: Kool, van Hoof, Welling, "Stochastic Beams and Where to Find Them: The Gumbel-Top-k Trick for Sampling Sequences Without Replacement", ICML 2019 (arXiv 1903.06059). It gives exact sampling without replacement of sequences. It is cited by DAST as a related coupling. Individual samples are *not* marginally p, because SWOR changes the marginal law. — [OpenAlex/PMLR](https://proceedings.mlr.press/v97/kool19a.html); follow-up "Ancestral Gumbel-Top-k Sampling" (Kool et al., 2020) — [handle](https://hdl.handle.net/11245.1/c417653a-689d-42f6-8d7e-70f8f34ca7ab)
- **SimpleStrat** (Wong, Orlovskiy, Luo, Seshia, Gonzalez; arXiv 2410.09038). It does *semantic* stratification: the LLM proposes partitions of the answer space, then a stratum is picked at random and sampled. Not marginal-preserving (DAST notes it "can change the distribution"). It also introduces CoverageQA (see Q4). — [arXiv](https://arxiv.org/abs/2410.09038)

### Inferences (our design implications; not claims from the sources)
- **Prior-art positioning.** In an AR model, our u_i = (π(i)+v_i)/8 on the first answer token is a *jittered / Latin-hypercube* stratification (independent v_i). Arithmetic sampling and DAST use *systematic* stratification with one shared offset. Both preserve marginals, so the AR special case is effectively known.
  - What appears novel: (a) making the stratified token well defined in an order-agnostic MDM; LF065 forces the leftmost/answer-start position to be decoded first, so a "head" exists; (b) the proof that expected distinct groups do not decrease, which DAST does not have.
  - Cite Vilnis 2023, 2411.06251 and DAST explicitly, and frame the contribution as "porting law-preserving QMC coupling to MDMs, which requires an order-control schedule".
- **Constant-free multi-position extension (arithmetic continuation).** After the head token is chosen by inverse CDF with u_i, reuse the *residual* u_i' = (u_i − F(a⁻))/p(a), which is again U(0,1) given the chosen token. Use u_i' as the uniform for the next decoded token, along the realized unmasking order, and so on. This is exactly arithmetic coding applied along whatever order the sampler picks.
  - It keeps every draw's law exact, as long as position selection uses separate randomness or is deterministic given the state.
  - It extends the spread past the head: two draws that share a head token are still separated at the second fork.
  - In practice float precision limits it to a few tokens. Vilnis et al. handle this; check their implementation (T5X `arithmetic_sampling`).
- **RQMC alternative.** Draw a scrambled Sobol or rank-1 lattice point in [0,1]^d per draw, with coordinates assigned to the first d decoded positions. Each draw's marginal is uniform on [0,1]^d, so the law is exact. Joint stratification covers the 2D/3D projections better than independent per-position stratification. With n=8, a randomly shifted 2D Fibonacci/Korobov lattice is the natural choice.
- **DAST TokenTour plugs directly into our stratifier.** Sort the head-token CDF by a semantic ordering (embedding 1-D tour) instead of token ID or probability. Adjacent strata then hold synonyms, so 8 strata land in 8 different *semantic* regions. This is law-preserving and constant-free apart from a once-per-model ordering. It probably helps equal-hit diversity on CoverageQA, where surface variants ("NYC"/"New York") split strata.
- **Antithetic coupling** (u, 1−u) is the n=2 special case of systematic stratification and adds nothing beyond it.
- Gumbel-top-k / SWOR / diverse beam search violate per-draw law, so they fit only the "near-law-preserving" bucket.

### Gaps
- No source found that applies arithmetic sampling / RQMC / stratified RNG to MDMs, or that analyses arithmetic coding along an adaptive (state-dependent) unmasking order. The marginal-preservation argument for an adaptive order is my inference and should be proved (optional stopping style: order depends only on past state; separate RNG).
- I did not verify Vijayakumar et al. Diverse Beam Search (AAAI 2018) this session.

## Q3. Which token positions decide semantic diversity (forking tokens), and set-level objectives?

### Takeaway
Single "forking tokens", often early ones and sometimes punctuation, decide outcome divergence in AR LMs. dLLM papers formalise the same idea as fork positions whose entropy is destroyed when anchors are revealed first. This supports concentrating coupling on the fork (head) token. Set-level decoding objectives so far (DPP, repulsion, SR's duplication cost) are not law-preserving.

### Cited Findings
- **Forking Paths in Neural Text Generation** (Bigelow, Holtzman, Tanaka, Ullman; arXiv 2412.07961; ICLR 2025). — [arXiv](https://arxiv.org/abs/2412.07961v1), [ICLR](https://iclr.cc/virtual/2025/poster/30769)
  - Forking Tokens Hypothesis, studied with Forking Paths Analysis: resample alternatives at each position of a base path.
  - On GPT-3.5 across 7 tasks, single tokens (including punctuation) flip the outcome distribution sharply.
  - Cost: millions of tokens per base path.
- Follow-up: **"Are language models aware of the road not taken? Token-level uncertainty and hidden state dynamics"** (Zur, Geiger, Lubana, Bigelow; arXiv 2511.04527). It predicts and steers fork uncertainty from hidden activations. — [arXiv](https://arxiv.org/pdf/2511.04527)
- TLC's (ε,δ)-fork definition and anchor-fork degeneracy assumption give the dLLM analogue. — [arXiv 2604.09921](https://arxiv.org/html/2604.09921v1)
- TAPS argues early denoising steps fix high-level semantics. — [arXiv 2601.22629](https://arxiv.org/abs/2601.22629v1)
- Set-level objectives in dLLMs:
  - D5P4: partitioned-DPP MAP over the beam. — [2603.19146](https://arxiv.org/abs/2603.19146)
  - SR: total logit minus a convex duplication cost, solved exactly in the joint-commit case. — [2609.39560](https://arxiv.org/abs/2609.39560)

### Inferences
- On CoverageQA (short, list-style answers), the answer-start token is almost surely the dominant fork. This explains why head stratification already gives about +0.75 recall at equal accuracy.
- Remaining collapse should come from (a) synonymous head tokens occupying different strata (fix: TokenTour-style semantic ordering) and (b) second forks after a shared head (fix: arithmetic residual continuation or 2-D lattice).
- A cheap fork detector (TLC's fork definition, or entropy at the head as in EGI) could decide *which* position receives the stratified uniform, rather than always the leftmost. This would merge EGI and our approach without constants (argmax entropy). It must be done carefully so the position choice does not depend on the draw's own u.

### Gaps
- No study found that measures, on dLLMs, which *positions* carry semantic forks for short-answer QA.

## Q4. Multi-answer coverage evaluation (CoverageQA origin, NoveltyBench) and strong baselines

### Takeaway
CoverageQA comes from SimpleStrat (2024). NoveltyBench (COLM 2025) is the main general diversity benchmark. Neither has been used by the dLLM diversity papers above, which use pass@k on math/code. Our CoverageQA results therefore have no published dLLM numbers to compare against. Baselines must be re-run (TLC, EGI, and ideally SR/ODD).

### Cited Findings
- **SimpleStrat / CoverageQA** (arXiv 2410.09038). — [arXiv](https://arxiv.org/abs/2410.09038), [PDF](https://arxiv.org/pdf/2410.09038)
  - Dataset: underspecified questions with multiple equally plausible answers, in two splits, CoverageQA-Curated and CoverageQA-Wikipedia (Wikidata-generated).
  - Metrics: KL to uniform over valid answers (open models) and recall (proprietary).
  - Reported results: +0.05 recall over GPT-4o and −0.36 average KL vs Llama 3.
  - A later paper notes the reference lists are not surface-form exhaustive and uses an LLM judge plus coverage-n. — [arXiv 2603.20034](https://arxiv.org/abs/2603.20034) (search snippet only)
- **NoveltyBench: Evaluating Language Models for Humanlike Diversity** (Zhang, Diddee, Holm, Liu, Liu, Samuel, Wang, Ippolito; arXiv 2504.05228; COLM 2025). — [arXiv](https://arxiv.org/abs/2504.05228)
  - Data: NB-Curated (100 prompts) and NB-WildChat (1,000 prompts).
  - Metrics: number of functionally unique generations among k, and cumulative utility with patience 0.8.
  - Findings: all 20 frontier models lack diversity, and larger models in a family are less diverse.
- **ProtoQA** is the multi-answer benchmark used by DAST (Max Answers@3). — [arXiv 2609.33038](https://arxiv.org/html/2609.33038)
- Related diversity papers seen in search (not read):
  - "LLM Output Homogenization is Task Dependent" (arXiv 2509.21267) — [link](https://arxiv.org/html/2509.21267v2)
  - "Sampling More, Getting Less: Calibration is the Diversity Bottleneck in LLMs" (arXiv 2605.11128) — [link](https://arxiv.org/pdf/2605.11128)
  - "String Seed of Thought" (arXiv 2510.21150) — [link](https://arxiv.org/pdf/2510.21150)

### Inferences
- For reviewer credibility, add ProtoQA (used by the closest prior art, DAST), or at least NB-Curated, alongside CoverageQA.
- "Sampling More, Getting Less" (calibration as bottleneck) may argue that law-preserving methods are capped by model calibration. This would be worth a sentence once read.

### Gaps
- I did not extract SimpleStrat's per-model CoverageQA recall numbers, or whether its released split matches our 8-draw protocol.
- I found no dLLM results on CoverageQA or NoveltyBench.

---
### Summary table: techniques and how they plug into our sampler

| Technique | Paper (id, year) | Law-preserving? | Plug-in point | Prior-art risk to us |
|---|---|---|---|---|
| Arithmetic sampling (systematic shared-offset lattice over the sequence code) | Vilnis+ ICML'23, 2210.15458 | Yes (marginal) | Replace jittered u_i with systematic; continue residual u along the unmasking order | **High** for AR head-token stratification |
| QMC multi-sample inference | 2411.06251, ICLR'25 | Yes | Same | High (AR) |
| DAST / TokenTour (semantic vocab ordering + arithmetic sampling) | Sato, 2609.33038, Sep 2026 | Yes | Reorder head CDF semantically before stratifying | **High**: closest; AR only, no distinct-count proof |
| Gumbel-top-k SBS / SWOR | Kool+ ICML'19, 1903.06059 | No | Head-token SWOR across 8 draws | Medium |
| TLC/TCT position temperature | 2604.09921, 2026 | n/a (changes order law) | Baseline (TLC10); combine with head stratification | Medium (order-control for diversity) |
| EGI (first token at max-entropy position) + TPP | 2609.34509, Sep 2026 | n/a | Baseline; fork-selected head instead of leftmost | **High** for "control first-decoded position for diversity" |
| Flexibility Trap (L2R keeps Pass@k) | 2601.15165, 2026 | n/a | Justifies leftmost floor | Medium |
| TAPS (annealed conditioning perturbation) | 2601.22629, ICML/NeurIPS'26 | No | Orthogonal; could add | Low |
| ODD (feature repulsion) | 2603.04893, NeurIPS'26 | No | Baseline candidate (public code) | Low |
| Self-Repulsion (count penalty, sequential commits) | 2609.39560, Sep 2026 | No | Strong cheap baseline on LLaDA-8B-Instruct | Medium (batch coupling for coverage) |
| D5P4 (partitioned-DPP beam) | 2603.19146, 2026 | No | Batch-level selection | Low–Medium |
| Self-Rewarding SMC | 2602.01849, 2026 | Reweights to a tilted target | Not diversity-aimed | Low |
| Forking Paths | Bigelow+ ICLR'25, 2412.07961 | n/a | Motivation for head/fork targeting | n/a |
| SimpleStrat + CoverageQA | 2410.09038, 2024 | No | Benchmark origin; prompt-level strata | Medium (the name "stratification") |
| NoveltyBench | 2504.05228, COLM'25 | n/a | Extra eval | n/a |
