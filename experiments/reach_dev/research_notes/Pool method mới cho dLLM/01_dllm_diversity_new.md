# Diversity, coverage and mode collapse in masked diffusion LMs (2025 to 23 Dec 2026): what is published, what is open, with order-only control first

Extends `../Method khả thi cho dLLM/dllm_diversity_methods.md`; papers covered there appear only when their status changed. Internal numbers come from `00_internal_context.md`, `06_offline_premise_tests.md` and saved logs, are unpublished, and are marked "internal".
Read status: **[MAIN]** main text read, appendix not or only partly; **[PART]** some sections read; **[REV]** abstract plus public reviews, PDF not read; **[ABS]** abstract or search excerpt only. No paper was read completely including every appendix.
Status of our own claims: no candidate method was run on a GPU. For the order-only class I ran free checks on the saved head logs (`headstrat/headlog`, LLaDA, 50 dev/val questions, seeds 1414 and 1515, test split not touched) and on toy models. They are exploratory: thresholds were looked at after seeing the data.

## Q1. Order-only control (draws stay independent, token sampling law unchanged): what is published, what does theory say, and what do our logs say?

### Takeaway
Position tempering, end-of-text aware ordering, budgets and readiness rules are all published, but almost always for accuracy or speed. Nobody found treats the stop tail as the cause of lost ANSWERS. Our logs say it is: the answers the default order loses are almost all longer than one token, and most of the loss comes from the two stop tokens written right next to the first answer token.

### Cited Findings
**Position tempering and random order**
- **OSE** (18 Dec 2026) **[MAIN + App. C.9 to M]**: Plackett-Luce noise of strength 1 on the RANKS of positions; token law, temperature and steps untouched; draws independent; 0 extra passes. It proves that an order-consistent model gives the same output law under any order, and bounds the cost of randomising order by sqrt(2 I(order; output)). It says tempered conditionals are generally not order-consistent. Noise on SCORES instead of ranks would commit the padding tail early, because 97% of the relevant scores are ties. Adaptive and position-dependent noise did not beat a constant. [2612.30508](https://arxiv.org/html/2612.30508)
- **TLC/TCT**: temperature on the confidence of the sampled token; in an idealised model a higher position temperature raises expected fork entropy. The rule still looks at the drawn token. [2604.09921](https://arxiv.org/abs/2604.09921)
- **TPP/EGI**: ranks positions without looking at the drawn token, so rare tokens are not suppressed; EGI commits the highest-entropy position first at T=0.9, then continues at 0.6. [2609.34509](https://arxiv.org/abs/2609.34509)
- **FFS** proves that rules ignoring token identity multiply the majority option's odds by exactly 1, while confidence rules multiply them by about 2.3 (LLaDA) and 50 (Dream). [2610.24795](https://arxiv.org/html/2610.24795)

**Boundary and end-of-text aware ordering**
- **SRD** (10 Dec 2026) **[PART, through Results]**: closest work on the stop tail. Multiplies confidence by a field of distance from the leftmost mask and estimated progress; far positions are held back early and released late; names "back-contagion", where a committed stop tail raises stop probability in front of it. IFEval at length 1024: 57.9 vs 56.4 (block) and 33.8 (global) on LLaDA; 60.1/51.4/21.3 on Dream. Greedy, one deterministic run; no sampling, diversity or coverage. [2612.16437](https://arxiv.org/html/2612.16437)
- **Early Decisions Matter** **[PART]**: anneals the stop-token temperature only when RANKING positions, and draws the token from raw logits. 144.6 of 256 positions are stop tokens on average. Average accuracy 47.6 vs 44.8 at 32 steps; greedy. A random first position gives more pass@k than token temperature 0.9 on GSM8K. [2604.10567](https://arxiv.org/html/2604.10567)
- **Commit Frontiers** (EMNLP Findings 2026) **[PART]**: 20% of positions carry 32-89% of the downstream entropy reduction. LLaDA fix: margin-based deferral (order only, small effect). Dream fix: writes the runner-up token (changes the token law), MATH500 3.6 to 29.8. No diversity. [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.2232.pdf)
- **Fast at the Frontier** **[ABS]**: most loss comes from committing before the left text exists; early stop token is the worst case. [2611.20693](https://arxiv.org/abs/2611.20693v1)
- Training-side fixes for the stop tail exist: Rainbow Padding [2510.03680](https://arxiv.org/abs/2510.03680), VoidPadding [2606.17999](https://arxiv.org/abs/2606.17999) **[ABS]**.

**Keeping content open longer, and commit budgets**
- **Answer First, Reason Later** (also in the earlier notes): delaying the answer slot gives +2.5 (LLaDA), +2.2 (LLaDA-1.5) and +13.9 (Dream) points over delaying a reasoning token by the same amount. [2608.05687](https://arxiv.org/html/2608.05687v1)
- **Decoding order and coverage** (ICLR 2027 submission) **[REV]**: left-to-right gains 6.3 coverage points at 1 token per step and loses 2.8 and 21.6 at 2 and 4; avoiding adjacent co-commits recovers much; delaying early commits raises single-draw accuracy and LOWERS coverage. [reviews](https://acceptodds.com/papers/iclr2027-33130)
- **DADR** (also in the earlier notes): few commits early, growing as (t/K)^1.5, plus a dependence cost between co-committed positions. It is less diverse than most of its baselines. [2612.18366](https://arxiv.org/abs/2612.18366)
- **Token Commitment as a Control Surface** **[ABS]**: controls which and how many tokens to commit, using an external scorer; quality trade-off, not diversity. [2611.21669](https://arxiv.org/abs/2611.21669v1)
- Dependency-aware co-commit rules: DOS [ACL Findings 2026](https://aclanthology.org/2026.findings-acl.861.pdf), ADAS [2606.10829](https://arxiv.org/abs/2606.10829), DUS [2506.19037](https://arxiv.org/abs/2506.19037) **[ABS]**.

**Readiness and stability rules: all found are for speed or accuracy**
- LESS (confidence, top-1 persistence, distribution drift; 72.1% fewer steps, +0.91 accuracy) **[PART]** [2606.16908](https://arxiv.org/html/2606.16908); also SWD [2604.17068](https://arxiv.org/abs/2604.17068), STDec [2604.06330](https://arxiv.org/abs/2604.06330), TACG [2607.03236](https://arxiv.org/abs/2607.03236), Just on Time [2602.11133](https://arxiv.org/abs/2602.11133), RIPPLE [2612.09434](https://arxiv.org/abs/2612.09434) **[ABS]**.

**Theory on how order changes the output law**
- An ideal model is order-invariant; real error depends on the path. [Train for the Worst, ICML 2025](https://proceedings.mlr.press/v267/kim25ah.html)
- The output error splits into per-step terms weighted by the sampler's own rollout; easy-first minimises an upper bound when error grows with entropy. [2602.00286](https://arxiv.org/html/2602.00286) **[PART]**
- Sorting positions by entropy can cost KL of the order of the entropy itself, while random order stays efficient. [2603.22248](https://arxiv.org/abs/2603.22248) **[ABS]**
- An optimal number of commits per step can be derived from how information spreads over the canvas. [Lavenant and Zanella, JMLR 2026](https://jmlr.org/papers/v27/25-2766.html) **[ABS]**

**Internal: what is already closed**
- 412 arms were generated in this class; none keeps accuracy AND raises recall AND raises groups at equal hits stably over seeds. LLaDA, 30 dev questions, 6 seeds, Accuracy/Recall@8: Det 70.76/5.59, TLC10 66.39/8.33, M3 67.99/7.92, PL15 68.12/7.50, EGI 53.89/7.43, LFstart2 69.38/9.44, GuardFloor 70.42/8.37. (internal, `lf_research/best_methods.md`, `SUMMARY_2026-12-20.md`)
- M3 adds a stop/boundary risk term to a PL15 position prior, i.e. weights exp(max-prob / 0.15). OSE perturbs ranks, PL15 perturbs probabilities, so they are different rules with the same idea. (internal, `src/rac_sampler.py`)

**Internal: new offline checks (exploratory). "Groups" is the expected number of distinct correct first tokens in 8 independent draws**
- **The loss is about length.** Distinct correct answers found, LFstart2 minus Det: answers of one token +0.01 [-0.07, 0.10], two tokens +0.25 [0.13, 0.40], three or more +0.09 [0.03, 0.17]. TLC10 minus Det: -0.05, +0.29 and +0.14. The result is the same when the length of each answer is judged from other arms only.
- **The loss is late and local.** Follow the default order and open the first answer token at different moments. After the first commit step: 62.7 accuracy, 1.640 groups. When the nearest committed stop token stands 4 positions away, so three neighbours are still open: 67.0 and 1.484. One pair of stop tokens later (Det itself): 67.6 and 1.203. That last pair takes 64% of the lost groups and brings 0.6 of the 4.8 accuracy points.
- **The far tail is nearly harmless.** With 16 positions kept open after the head and the rest already committed as stops, the raw head distribution moves by a total variation of 0.12 and its entropy from 2.30 to 2.19. Under Det it moves by 0.38 and falls to 1.32.
- **This narrow guard band against known arms, by replay:** vs Det -0.6 accuracy [-5.0, 3.4] and +0.281 groups [0.14, 0.43]; vs LFstart2 +1.1 [-0.5, 2.8] and -0.064 [-0.16, 0.02]; at the accuracy of a Det/LFstart2 mixture, +0.103 groups [-0.01, 0.21]. TLC10 stands at 64.1/1.637 and EGI at 56.9/1.630, so at 8 draws both still find more groups, at lower accuracy.
- **Under Det all 8 draws compute the same thing.** Canvases are identical for the median question through all 32 passes. Under TLC10, EGI and LFstart2 they differ after the first commit.
- **Mixing order policies slides.** None of the 10 fifty-fifty mixtures of two arms beats LFstart2 on both axes. Opening the head at a uniformly random step gives -1.9 accuracy [-3.7, -0.3] and +0.059 groups [-0.048, 0.168] against LFstart2.
- **Two content tokens in one step** happen in 12% of Det draws, 4% of LFstart2, 6% of TLC10, and 66% of EGI.

### Inferences
- **Proposition 1 (checked on toy joints, error 1e-14).** For an order-consistent model, a fixed order and temperature T = 1/a without nucleus: log q(y) = a log P(y) + (a-1) x sum over steps of H_a(next position | what is already written), H_a being the Rényi entropy. So order changes the output law even for a PERFECT model as soon as T is not 1. OSE's invariance holds for T = 1; it states the tempered case only in words.
- **Proposition 2 (ideal model, tail written first).** With nucleus p, a stop-first order can only produce length l if P(length = l | length <= l) is above 1 - p. In a toy with 40% of its mass spread over longer answers, the sampled share of long answers is 13% on a canvas of 8 positions, 0.8% on 16 and 0% from 32 on; left-to-right keeps 61% at every size. Prediction to test: collapse grows with canvas length at a fixed answer length.
- Together they give a cause for our main fact: "decided at the first token" is partly "decided by the stop tokens beside it".
- Random order is mostly wasted here. With 61-63 stop positions out of 64, 94-98% of the entropy of a uniformly random order only permutes stops. This is arithmetic for uniform order; the share under PL15's weights was not measured.
- Order-only control is unlikely to match cross-draw methods on groups at 8 draws. Its real chance to win on both axes is at equal PASSES, because a deterministic tail can be computed once for all draws (O2 below).

### Gaps
- Checks cover one model, one task, two seeds, first-token replay. The guard width was read off 13 values; a new run on other questions must fix it in advance. Because Det's path is deterministic, the second seed adds no information to the guard estimate; the intervals reflect questions only.
- The check scripts (toy.py, heads.py, curve.py, gap.py, length2.py, trunk.py, eq.py) are in [pool/offline/order_theory](../../pool/offline/order_theory/).
- No Dream logs of this kind exist, and M3 and PL15 are not in the logs.
- Whether Propositions 1 and 2 are already known was not searched beyond the papers above. The autoregressive literature on local versus global temperature is the first place to look.
- The internal nearest arm is prefix17 (guard of 16 positions, 64.8/1.553 in the same logs). Only the narrow width and the length explanation are new.

## Q2. What appeared since October 2026 (or was missed earlier) on diversity, coordination between samples, fork control or homogenization in diffusion LMs?

### Takeaway
The field moved from "raise temperature" to "change the commit order", "plant the fork" and "manage the population". At least four new papers sit close to us: OSE (order noise), Fork-First Sampling (fork planting), CARP (different policy per draw) and ReTrace (later runs avoid tokens of a rejected earlier run). All four must be cited, and OSE is a zero-cost baseline we do not have. The order-only papers are in Q1.

### Cited Findings
**Order and commit rule**
- **OSE, "Sample the Order, Not the Token"** (18 Dec 2026) **[MAIN + appendices C.9 to M]**: adds Plackett-Luce (Gumbel) noise of strength 1 to the sampler's own ranking of positions; the token rule is untouched, draws are independent, answers are voted; zero extra passes. [arXiv 2612.30508](https://arxiv.org/html/2612.30508). Listed as accepted at ICLR 2027. [potentialpaper](https://potentialpaper.com/s/55615)
- **FAR, frequency-aware remasking** (7 Nov 2026) **[MAIN]**: after a warm-up, commit first the positions whose top proposal changed most often so far; used as second stage on questions a fast sampler left unsolved, which needs a correctness oracle. [arXiv 2611.10486](https://arxiv.org/html/2611.10486)
- **"When Does Decoding Order Affect Coverage"** (ICLR 2027 submission) **[REV]**: left-to-right helps coverage at 1 token per step and low temperature, and the advantage reverses at 2 and 4 tokens per step; delaying early commitments lowers coverage and raises single-sample accuracy. [reviews](https://acceptodds.com/papers/iclr2027-33130)
- **"Fast at the Frontier, Wrong at the Fallback"** (16 Nov 2026) **[ABS]**: traces every commit in four dLLMs; most accuracy loss comes from committing before the text to the left exists, worst case an early end-of-sequence token; fallback commits are 11-35% of commits but start 61-72% of the failures left-to-right avoids. [arXiv 2611.20693](https://arxiv.org/abs/2611.20693v1)

**Fork control**
- **Fork-First Sampling (FFS), "Who Gets Unmasked?"** (17 Oct 2026) **[MAIN]**: one pass on the fully masked canvas reads the model's belief about a fork (a word group such as gender, or an answer letter), draws the group from that belief or from a target, plants one token, then runs any sampler. [arXiv 2610.24795](https://arxiv.org/html/2610.24795)
- **REFT, first-token exploration for RL rollouts** (v2 Sep 2026) **[PART]**: autoregressive models, training time: choose K distinct first tokens uniformly without replacement from the top N and give each an equal share of rollouts. [arXiv 2605.28295](https://arxiv.org/html/2605.28295v2). Listed at ICLR 2027. [papercopilot](https://papercopilot.com/paper-list/iclr-paper-list/iclr-2027-paper-list/)

**Coordination between draws**
- **CARP, adaptive risk portfolios** (ICLR 2027 submission) **[REV]**: gives different commit thresholds to different draws of one batch, plus a small reserve whose accumulated confidence deficit is capped. Reviews average 2.00. [reviews](https://acceptodds.com/papers/iclr2027-51506)
- **SONAR** (ICLR 2027 submission) **[REV]**: pushes batch members apart with the gradient of a spectral overlap of hidden states at a middle layer. [reviews](https://acceptodds.com/papers/iclr2027-33619)
- **LP-SMC, "Keep the Lineages Alive"** (19 Oct 2026) **[MAIN]** (earlier note had the abstract only): resamples particles with bounded weight ratio and a weight floor, so fewer lineages die; zero extra model passes. [arXiv 2610.25932](https://arxiv.org/html/2610.25932)

**Using finished samples**
- **ReTrace** (8 Dec 2026, paper says accepted at AAAI 2027) **[MAIN]**: on short factual QA with LLaDA-8B and Dream-7B, a detector flags a risky finished or late trajectory; a new run starts from the prompt with hard bans on suspicious tokens at their positions, remasks those positions at an early step, and is accepted when its own risk is low. [arXiv 2612.13589](https://arxiv.org/html/2612.13589)
- **"Inter-Trajectory Dependence Limits Answer Coverage"** (v2 21 Dec 2026) **[PART, through 5.2]**: negative result, remask-and-regenerate chains give near-duplicate pools. [arXiv 2612.28808](https://arxiv.org/html/2612.28808)
- **Prism** (v3 May 2026, missed earlier) **[PART, Section 3.4 only]**: search that branches surviving partial states by remasking low-confidence positions around a high-confidence skeleton, to offset diversity lost in pruning. [arXiv 2602.01842](https://arxiv.org/html/2602.01842v3)

**Status changes for known work**
- TPP/EGI is listed as accepted at ICLR 2027; the rebuttal adds Dream and parallel variants. [listing](https://potentialpaper.com/s/26386), [reviews](https://acceptodds.com/papers/iclr2027-10428)
- Fork-dLLM: area chair recommends accept; its paper also contains its own RL method called ForkGRPO. [reviews](https://acceptodds.com/papers/iclr2027-33459). An author page lists it at ICLR 2027. [author page](https://metodj.github.io/)
- Self-Repulsion (SR): reviews average 2.00, no decision seen; rebuttal adds Dream. [reviews](https://acceptodds.com/papers/iclr2027-21732)
- Order-Token Search is now at EMNLP 2026 (main 24). [ACL Anthology](https://aclanthology.org/2026.emnlp-main.24.pdf)
- TAPS v3 (Sep 2026), renamed "Denoising Time Matters", now reports NoveltyBench, WritingPrompts, Dream and SDAR. [arXiv 2601.22629v3](https://arxiv.org/html/2601.22629v3)

**Homogenization theme [ABS]**
- "How Strong Is the Evidence for the Artificial Hivemind?" argues that different ideas for one prompt already exceed the usual similarity threshold in 20-32% of pairs, and that failure of one inference-time method does not speak for the others. [arXiv 2609.33936](https://arxiv.org/abs/2609.33936)
- "Are LLMs becoming similarly creative?" reports falling diversity over 68 models. [arXiv 2608.19437](https://arxiv.org/abs/2608.19437)
- A comparison of text from diffusion and autoregressive LMs reports lower n-gram entropy but higher semantic diversity for dLLMs, and attributes entropy loss to confidence decoding. [arXiv 2605.12522](https://arxiv.org/abs/2605.12522)

### Inferences
- OSE, FFS and our own finding describe the same thing from three sides: the confidence order both hides the fork and biases it. A paper from us cannot claim "the sampler, not the model, collapses diversity" as new.
- ReTrace is the nearest neighbour for any "learn from the finished draws" method on factual QA. The remaining gap is that it returns ONE answer, measures accuracy, never coverage, and trains its detector on labelled data.

### Gaps
- Decisions for SR, CARP, SONAR, LP-SMC and 2612.28808 were not found. PDFs of CARP, SONAR and the decoding-order paper were not read. OpenReview was seen only through third-party mirrors (acceptodds, potentialpaper, papercopilot).
- The search was keyword-based over arXiv, ACL Anthology and those mirrors; papers posted in the last few days may be missing.

## Q3. Which of the five specific ideas have already been published?

### Takeaway
None of the five was found in the exact form "training-free, dLLM, diversity as goal", but four have a near neighbour. "Not found" is the result of a limited search, not proof of absence.

### Cited Findings
- **Repulsion restricted to the first answer/fork token: not found for dLLMs.** Nearest: SR penalises peer tokens at every position. [2609.39560](https://arxiv.org/abs/2609.39560). FFS plants the fork, but each draw is independent. [2610.24795](https://arxiv.org/html/2610.24795). REFT separates first tokens across samples, in autoregressive RL training. [2605.28295](https://arxiv.org/html/2605.28295v2)
- **Coordinating which position or step each draw commits first: not found.** Nearest: CARP assigns static policies per draw, with no draw observing another. [reviews](https://acceptodds.com/papers/iclr2027-51506). OSE randomises order independently. [2612.30508](https://arxiv.org/html/2612.30508). The decoding-order paper shifts timing for all samples alike. [reviews](https://acceptodds.com/papers/iclr2027-33130). BlockBatch does coordinate branches with different block sizes, but merges them toward consensus for speed. [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.1492/)
- **Fork-then-share with diversity as goal at inference: not found.** Sharing a prefix and branching exists for search: Order-Token Search [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.24.pdf), Prism [2602.01842](https://arxiv.org/html/2602.01842v3), D5P4, which selects a diverse beam [2603.19146](https://arxiv.org/abs/2603.19146); and for RL rollouts: ForkGRPO [2610.19408](https://arxiv.org/abs/2610.19408), and LATR for autoregressive models [2510.24302](https://arxiv.org/abs/2510.24302).
- **Remask-to-branch from finished samples: tried, and it fails for coverage.** Pass@16 stays near 29% for remask fractions below 1 and recovers only when everything is remasked, i.e. a restart. [2612.28808](https://arxiv.org/html/2612.28808). ReTrace works for accuracy precisely because it restarts from the prompt with bans instead of continuing the old canvas. [2612.13589](https://arxiv.org/html/2612.13589)
- **Forks chosen by predicted downstream change: exists only for speed or quality.** Ripple-Pivot Search packs lookahead branches into one pass (about 15% slower) and picks the token with the lowest remaining entropy. [2608.11742](https://arxiv.org/html/2608.11742). Info-Gain Sampler [2602.18176](https://arxiv.org/html/2602.18176v2), TABES [2602.00250](https://arxiv.org/abs/2602.00250), LookUM [2511.05563](https://arxiv.org/abs/2511.05563) and Plan-Verify-Fill [EMNLP Findings 2026](https://aclanthology.org/2026.findings-emnlp.1119.pdf) also look ahead to reduce uncertainty. Anchor-and-Follower picks anchors that separate the valid answers, in order to NARROW them. [reviews](https://acceptodds.com/papers/iclr2027-23136) **[method excerpts only for all of these]**

### Inferences
- The "downstream change" family can be turned around: the same quantity that tells a speed method which commit settles the canvas tells a diversity method which commit splits it. Nobody found doing this.
- Two further searches found no dLLM work that denoises several alternative answers jointly on one canvas, lets samples attend to each other, or coordinates answer LENGTH (end-of-sequence position) across draws. An image-side analogue of the second exists. [On-the-fly Repulsion, 2603.28762](https://arxiv.org/abs/2603.28762) **[ABS]**

### Gaps
- D5P4 was not read in full, so its exact overlap with "keep one draw per head" is not settled.
- Closed-form negative guidance ("answer anything but X") for dLLMs: none found beyond SR, ODD and the earlier-noted methods; not searched exhaustively.

## Q4. For each close work: mechanism cost, models, benchmarks, and the accuracy versus coverage trade-off

### Takeaway
Free gains are reported mainly where the default sampler is almost deterministic (Dream). On LLaDA with a normal temperature, OSE's own appendix shows order noise and temperature lying on the same curve, which agrees with our internal finding that everything slides along one frontier.

### Cited Findings
- **OSE** (Dream, LLaDA, Stable-DiffCoder, LLaDA2.0-mini; GSM8K, MATH500, ARC-C, RACE, MMLU, Countdown; 0 extra passes). Dream MATH500: vote@16 58.7 vs 39.4, pass@16 73.7 vs 46.0, single draw 35.1 vs 32.8. LLaDA MATH500: pass@8 64.2 vs 46.3, single draw 36.2 vs 35.1. [2612.30508](https://arxiv.org/html/2612.30508)
- OSE, limits of the gain: on LLaDA the cell "no order noise, T=0.4" equals "order noise, T=0" on every task; adding order noise at the raised temperature adds only -0.2 to +2.2 vote points on LLaDA; combining it with HEX gives no gain; an adaptive noise level does not beat a constant. [2612.30508, App. H, J, K](https://arxiv.org/html/2612.30508)
- OSE, why Dream collapses: 98.1% of commits on GSM8K are the leftmost position and 43.7% of prompts give 8 identical outputs; at T=0.5 the ranking commits the padding tail first and MATH500 accuracy falls from 35.6 to 7.6. [2612.30508](https://arxiv.org/html/2612.30508)
- **FFS** (LLaDA-8B, LLaDA-1.5, Dream; short bios, GlobalOpinionQA; +1 pass, about 2% at 48 steps): confidence-type rules multiply the odds of the majority option by about 2.3 on LLaDA and about 50 on Dream; rules that ignore token identity multiply by 1; planting brings the calibration slope to 1.04/1.05 versus 1.88/2.54 for TLC. No pass@k or coverage is reported. [2610.24795](https://arxiv.org/html/2610.24795)
- **FAR** (LLaDA, Dream; MATH-500, HumanEval, GSM8K; 0 extra passes per draw, but an oracle routes questions): up to +3.73/+7.33 accuracy and +11.39/+10.98 HumanEval coverage over Elimination. Versus its own certainty-based control the gain is about one coverage point on HumanEval, and none beyond noise on Dream MATH-500. With 16 samples it solves 3.75% to 18.75% of questions that 100 samples left unsolved. [2611.10486](https://arxiv.org/html/2611.10486)
- **Local repair, negative** (LLaDA-8B, N=16; pass@16 independent / ODD / repair): Countdown 82.8/47.0/29.0, MATH500 63.8/49.0/37.0, HumanEval 53.0/43.3/35.6. Countdown pass@1: 25.2/6.5/24.5. Independent draws followed by 1-3 repair rounds keep coverage (pass@8 72.3 to 75.0). [2612.28808](https://arxiv.org/html/2612.28808)
- **LP-SMC** (LLaDA-1.5, Dream; MATH-500, GSM8K, HumanEval, MBPP; 0 extra passes): oracle coverage +1.8 to +25.6 in all 12 settings, accuracy up in 11 of 12. On GSM8K with LLaDA-1.5 surviving lineages rise from 5.2 to 10.0 of 16. [2610.25932](https://arxiv.org/html/2610.25932)
- **CARP** (LLaDA, Dream; MATH-500, HumanEval, MBPP, GSM8K): HumanEval pass@4 +7.26/+10.28 over TCT, but only +0.54/0.34/0.17/0.13 at k=4/8/16/32 over a plain fixed mixture of the same policies. [reviews](https://acceptodds.com/papers/iclr2027-51506)
- **SONAR** wall time 1.85x to 3.97x versus 1.08x for ODD. GSM8K pass@16 (low/medium/high temperature), LLaDA: base 76.2/81.5/82.6, ODD 87.6/87.4/88.2, SONAR 88.8/88.3/86.1. [reviews](https://acceptodds.com/papers/iclr2027-33619)
- **SR rebuttal on Dream**, GSM8K: vote 87.99 and coverage 96.00, versus 87.10 and 95.50 for plain sampling at T=1.0. Time overhead 1.3%, versus 19.5% for ODD. Tuned ODD leads on TruthfulQA. [reviews](https://acceptodds.com/papers/iclr2027-21732)
- **EGI rebuttal**, HumanEval pass@32 with parallel decoding: confidence order 57.93, TPP 63.41, EGI 70.73, at 76.7/79.1/82.1 passes. [reviews](https://acceptodds.com/papers/iclr2027-10428)
- **ReTrace** (Dream and LLaDA; SimpleQA, TruthfulQA, PopQA; 64 steps per run, up to several runs; supervised logistic detector on 294 trace features): Dream SimpleQA 2.66% to 9.35% (60 fixed, 2 damaged), LLaDA 6.70% to 9.01%, Dream PopQA 14.51% to 15.98%. Best-of-5 independent runs contain a correct answer for 73 default errors, but the detector picks only 26 of them. [2612.13589](https://arxiv.org/html/2612.13589)
- ReTrace, timing: detecting an error works only late (from step 49 of 64), changing it works best early (step 16 of 64). [2612.13589](https://arxiv.org/html/2612.13589)
- **REFT**: the top-1 first token has mean probability .653 and the rank-20 one 1.3e-5, yet final correctness is 87.69% versus 85.41%; controlling the second token or the highest-entropy position is weaker. [2605.28295](https://arxiv.org/html/2605.28295v2)
- **Pass@k theory** (autoregressive, undated) **[PART, Sections 1-3.1]**: the optimal pass@k decoder tilts the model's probability by a value term for eventual success; temperature alone is optimal only when log-probability is calibrated to correctness. [Purdue PDF](https://cs.purdue.edu/homes/spa/papers/passk.pdf)

### Inferences
- **Conflict 1: ODD.** It is worse than independent sampling in 2612.28808 and better than the base sampler in SONAR's tables and in its own paper. Settings differ (strength, temperature, block size). We should tune ODD ourselves instead of quoting either.
- **Conflict 2: is the first token cheap to change?** REFT says yes for long math reasoning. Our internal data say no for short facts (non-modal head correct about 50%, modal 71-72%). Uniform top-N heads will therefore not transfer to CoverageQA, although it may suit open-ended chat.
- The pass@k theory explains the internal frontier: any rule that only reshapes the head probability lacks the value term. The internal offline tests agree: 18 signals read from the head distribution gave question-mean AUC 0.45-0.61 on non-modal heads, all intervals containing 0.5.

### Gaps
- No paper above reports the accuracy-versus-distinct-correct-answers curve on short many-answer questions, so none of the gains can be converted to our groups-per-point scale.
- SR, SONAR, CARP and EGI rebuttal numbers come from author comments, not from checked PDFs.

## Q5. What do these papers name as open problems or limitations?

### Takeaway
The most repeated open problem is selection: pools contain far more correct answers than voting or likelihood can pick. The second is that gains vanish when the baseline is already stochastic. Reviewers now also expect strict budget matching and a fixed-mixture control.

### Cited Findings
- **Selection gap.** OSE on Dream MATH500: vote 58.7 versus pass 73.7; picking by answer-span likelihood gives 48.1 and by full likelihood 39.2. [2612.30508](https://arxiv.org/html/2612.30508). LP-SMC says the coverage-to-accuracy conversion depends on the selector. [2610.25932](https://arxiv.org/html/2610.25932). SR's vote stays flat with more paths while coverage grows 93.33/95.50/96.33. [reviews](https://acceptodds.com/papers/iclr2027-21732). ReTrace loses 47 of 73 reachable corrections at selection. [2612.13589](https://arxiv.org/html/2612.13589)
- **Prior subtraction does not help selection.** Dividing the answer-span score by an unconditional prior cost 9 points on Countdown. [2612.30508, App. C.9](https://arxiv.org/html/2612.30508)
- **False confidence.** Among GSM8K questions never solved, 45.16% repeat one wrong answer in at least 24 of 32 samples and 14.52% in all 32. [2611.10486](https://arxiv.org/html/2611.10486). ReTrace finds wrong LLaDA paths more stable and more confident than Dream's, hence harder to redirect. [2612.13589](https://arxiv.org/html/2612.13589)
- **Multi-token forks are unsolved**: FFS handles only single-token forks from a fixed lexicon; names are not covered. [2610.24795](https://arxiv.org/html/2610.24795)
- **What reviewers asked for**: for CARP, matched compute, a fixed-mixture control, paired intervals and an SR comparison [reviews](https://acceptodds.com/papers/iclr2027-51506); for SR, a TLC comparison, a second model family, and separation of the marginal effect from the dependence effect [reviews](https://acceptodds.com/papers/iclr2027-21732).

### Inferences
- SR's reviewer question applies to HNR directly: how much of the gain is a flatter head marginal and how much is coordination? A control with the same per-draw head marginal but independent draws would answer it.
- For our paper the baseline list should be: default, TLC/TCT, EGI, SR, tuned ODD, OSE, HEX, and a fixed mixture of policies across draws, each at the same number of passes.
- "Selection" is not automatically our problem: we score all 8 answers. At equal passes, a shared trunk allows more draws instead of better selection, see O2 below.

### Gaps
- No limitation sections were read for CARP, SONAR and the decoding-order paper.

## Q6. Which methods are still open? Candidates ranked by how strong a full ACL paper they would make

### Takeaway
Best bet: one order-only paper, "the stop tail decides the answer", built from O1 (narrow guard band), O2 (shared trunk) and Propositions 1 and 2. At 8 draws it should beat Det on coverage at about equal accuracy, but not TLC10 or EGI on groups; at equal passes it has a real chance on both axes. Cross-draw methods are secondary; among them S1 is strongest.

### Cited Findings
- Restarting works and local remasking does not. [2612.28808](https://arxiv.org/html/2612.28808)
- Errors are detected late and corrected early. [2612.13589](https://arxiv.org/html/2612.13589)
- Beating temperature at pass@k needs a value signal beyond token probability. [Purdue PDF](https://cs.purdue.edu/homes/spa/papers/passk.pdf)
- Packing lookahead branches in one pass costs about 15% extra time. [2608.11742](https://arxiv.org/html/2608.11742)
- Asking for a list gives higher diversity at comparable quality in chat models **[ABS]**. [doi 10.48448/kd6v-0487](https://doi.org/10.48448/kd6v-0487)
- Internal: scoring head tokens pays off only from a within-question AUC of 0.70 on top of probability; 18 free signals reach 0.45-0.61. (`06_offline_premise_tests.md`)

### Inferences
All candidates are our own proposals. "Head" is the first answer token. "Both axes" means beating the baselines on accuracy AND coverage.

**PRIMARY: order-only. Each draw independent, token sampling law unchanged**

- **O1. Narrow guard band.** *(strongest; replaces M3's risk term)*
  - *Mechanism:* a pure position rule, blind to the drawn token: the default order may write everything except the leftmost mask and the few positions right after it (three in the replay); when only those are left, commit the leftmost first, then finish left to right.
  - *Why it could move the frontier:* most of the coverage is lost in the last pair of stop tokens, most of the accuracy is gained before it. By replay +0.103 groups at equal accuracy [-0.01, 0.21], unresolved.
  - *Cost:* 0 passes.
  - *New finding or theorem:* default decoding loses only the longer answers; Proposition 2 predicts it and predicts that it worsens with canvas length.
  - *Closest paper and what it lacks:* [SRD](https://arxiv.org/html/2612.16437) sees back-contagion but suppresses the FAR tail, is greedy, and never measures which answers are lost. Internally, prefix17 is a wide guard and GuardFloor a stability rule.
  - *Both axes?* vs Det: coverage yes, accuracy about equal. vs TLC10 and EGI: accuracy yes, groups at 8 draws no.
  - *Cheapest falsification:* fix the width in advance, e.g. by the first position where the raw non-stop probability exceeds 1 - p; run 50 new questions on LLaDA and Dream against Det, TLC10, LFstart2, prefix17. Stop if groups at equal accuracy are not above LFstart2. Second test: Det on canvases of 16, 32, 64, 128 positions; if the loss of longer answers does not grow, Proposition 2 is not the cause.
- **O2. Exact shared trunk.** *(partner of O1, weak alone)*
  - *Mechanism:* while the order is deterministic and every commit is a certain stop, all draws have the same canvas; compute that part once and branch only when the guard opens.
  - *Why:* 8 draws need about 30 + 8 x 3, i.e. 54 passes, not 256, with the same law and still independent. By replay the guard law gives 1.48/1.79/2.09 groups at 8/16/32 draws at unchanged accuracy; 16 draws cost about 78 passes, against 1.64 groups for TLC10 at 256.
  - *Cost:* negative.
  - *New finding or theorem:* sharing is lossless exactly when no draw-specific choice was made before the branch; most diffusion compute on short answers is duplicated.
  - *Closest paper and what it lacks:* [ForkGRPO](https://arxiv.org/abs/2610.19408) shares rollouts for RL training; [D5P4](https://arxiv.org/abs/2603.19146) searches a beam. Neither gives independent draws with an unchanged law.
  - *Both axes?* Yes at equal passes, by replay. It returns more answers, so recall at a fixed 8 answers does not change; reviewers will ask for both views.
  - *Cheapest falsification:* compare canvases of all draws step by step on Dream and on chat prompts. Stop if they split before half of the passes.
- **O3. Decide the length first.**
  - *Mechanism:* commit first the position whose stop-versus-content choice is most uncertain, sampling its token from its own law; then the head; then the rest.
  - *Why:* length is the first real fork and the default order settles it silently. In LFstart2 length and head share 0.32 nats (0.11 under permutation), and 78% of questions show several lengths, against 18% under Det.
  - *Cost:* 0 passes.
  - *New finding or theorem:* the stop-versus-content entropy, not the token entropy, marks the fork.
  - *Closest paper and what it lacks:* [EGI](https://arxiv.org/abs/2609.34509) starts at the highest TOKEN entropy, which drifts into long outputs (57% of its draws have three or more tokens) and loses accuracy. FFS plants words, not lengths.
  - *Both axes?* vs EGI plausible; vs LFstart2 doubtful, because longer answers are less often right (51% at three or more tokens, 73% at one; not controlled for question).
  - *Cheapest falsification:* one pass on the blank canvas: does the stop-versus-content profile predict which lengths are correct for the question? If not, stop.
- **O4. Far tail fast, near positions slow.**
  - *Mechanism:* write many far stop tokens per pass early, then spend the saved passes on one commit per pass for the head and its neighbours.
  - *Why:* far stops barely move the head distribution, so they are cheap; the near positions are where co-commit errors arise.
  - *Cost:* 0 passes, or fewer.
  - *New finding or theorem:* optimal commit schedule when the canvas has an absorbing stop boundary.
  - *Closest paper and what it lacks:* [Lavenant and Zanella](https://jmlr.org/papers/v27/25-2766.html) derive schedules without a stop boundary; [DADR](https://arxiv.org/abs/2612.18366) ramps up the budget, the opposite direction.
  - *Both axes?* Mainly accuracy or speed; coverage only together with O1.
  - *Cheapest falsification:* replay-free: 20 questions, compare the head distribution after 47 far stops written in 24 passes and in 4 passes. Stop if the total variation exceeds 0.1.
- **O5. Path-entropy order.** *(strongest theory, highest risk)*
  - *Mechanism:* order positions so that outputs are not rewarded for passing through uncertain continuations: put uncertainty that is common to all outputs first, output-specific uncertainty last or spread evenly.
  - *Why:* by Proposition 1, tempering at T < 1 favours outputs with a high summed path entropy. Head-first orders may therefore favour answers with vague continuations, one possible reason they lose accuracy.
  - *Cost:* 0 passes with an estimate from current entropies, more with lookahead.
  - *New finding or theorem:* Proposition 1, plus a bound on how far an order is from global tempering through the variance of the path entropy.
  - *Closest paper and what it lacks:* [OSE](https://arxiv.org/html/2612.30508) has invariance and a mutual-information bound, no closed form at T < 1; [2602.00286](https://arxiv.org/html/2602.00286) treats model error, not tempering.
  - *Both axes?* Unknown.
  - *Cheapest falsification:* log the entropy of every commit in one LFstart2 run; within a question, do wrong draws have the higher path entropy? If AUC < 0.6, stop.
- **O6. Sentence starts first (long and open-ended text).**
  - *Mechanism:* open the first token of each sentence or clause before its continuation and before the stop tail, with the unchanged token law.
  - *Why:* transfers the head finding to chat, which the homogenization theme and our own protocol need.
  - *Cost:* 0 passes.
  - *New finding or theorem:* where the forks of long answers lie, and how much diversity they carry.
  - *Closest paper and what it lacks:* EGI has one start position; [Commit Frontiers](https://aclanthology.org/2026.findings-emnlp.2232.pdf) finds influential positions but never measures diversity.
  - *Both axes?* Open; quality needs a judge.
  - *Cheapest falsification:* in saved chat outputs, are pairs of draws that share the first sentence token semantically closer than pairs that share a random token? If not, stop.
- **O7. Noise only where order matters.** *(direct M3/PL15 repair)*
  - *Mechanism:* keep the order inside the stop tail fixed and randomise only when near positions enter relative to it.
  - *Why:* 94-98% of uniform order noise permutes stops.
  - *Cost:* 0 passes; the fixed tail also allows O2.
  - *New finding or theorem:* the information that order carries about the output splits into a tail part near zero and an interleaving part.
  - *Closest paper and what it lacks:* OSE uses global noise and reports that adaptive noise fails, without this split.
  - *Both axes?* Could beat M3 and PL15; not LFstart2 in its simplest form: a uniformly random opening step already slid (-1.9 accuracy, +0.059 groups).
  - *Cheapest falsification:* log all position weights under PL15 and compute the noise share spent on stops; below 80%, stop.
- **O8. One content token per pass.** *(only as a repair of EGI or for long text)*
  - *Mechanism:* pair each content commit with a stop or far position, never with another content token.
  - *Why:* removes the error of sampling two dependent tokens separately.
  - *Cost:* 0 passes while stops remain to pair with.
  - *New finding or theorem:* a certain stop is a free partner: the factorisation error is zero.
  - *Closest paper and what it lacks:* ADAS, DOS and DADR avoid dependent pairs but do not use stops as filler. Near our rejected adjacent-pair delay.
  - *Both axes?* Not on short answers: only 4% of LFstart2 draws have such a pair. For EGI (66%) possible.
  - *Cheapest falsification:* EGI with this rule on 50 questions; stop if accuracy stays below 60%.

*Theorem and control, not a method:* **random policy per draw.** With independent draws accuracy is linear and expected coverage concave in the answer law, so a random mixture of policies is never below the straight line between them. The gap is real but small (0.02 to 0.16 groups) and never beat LFstart2. [CARP](https://acceptodds.com/papers/iclr2027-51506) shows the same pattern without the theorem.

**SECONDARY: draws are coordinated, or extra information is used. These break the independence or the token law**

- **S1. Plant, look, assign.** *(strongest secondary)*
  - *Mechanism:* on the shared default trunk plant the top heads as branches, look 1-2 passes ahead, give the 8 draws distinct heads that the rest of the answer supports.
  - *Why / cost:* adds the missing value signal; 50-100 passes, covered by the shared trunk.
  - *New; closest and its gap; both axes:* first test of whether a dLLM's reaction to a planted token reveals correctness; [Ripple-Pivot](https://arxiv.org/html/2608.11742) looks ahead to settle the canvas, not to spread draws; yes if the AUC reaches 0.70.
  - *Falsification:* top 10 heads per question, AUC on non-modal heads; stop below 0.70.
- **S2. Two waves.**
  - *Mechanism:* finish 4 draws; restart 4 from the prompt without the used heads and without heads that lost support late.
  - *Why / cost:* late detection, early control; 0 passes, double latency.
  - *New; closest and its gap; both axes:* moves the detection-control asymmetry to a SET of answers; [ReTrace](https://arxiv.org/html/2612.13589) returns one answer with a trained detector; possible.
  - *Falsification:* within-question AUC of a label-free late score in saved trajectories; stop below 0.70.
- **S3. Sibling slots on one canvas.**
  - *Mechanism:* denoise 8 answer slots jointly as a list, keep only their heads, finish each on its own canvas.
  - *Why / cost:* the model's own joint law avoids repeats; about one extra trunk.
  - *New; closest and its gap; both axes:* joint denoising as a diversity prior; list prompting has no separate completion; possible.
  - *Falsification:* distinct correct heads against a plain list prompt; if the prompt wins, stop.
- **S4. Peers in context.**
  - *Mechanism:* draw the head after one pass where peers' answers are visible text.
  - *Why / cost:* excludes meanings, not token ids; +1 pass per draw.
  - *New; closest and its gap; both axes:* semantic instead of lexical repulsion; [SR](https://arxiv.org/abs/2609.39560) penalises tokens; possible.
  - *Falsification:* precision of its non-modal heads against 50%.
- **S5. Reverse check, p(question | answer).**
  - *Mechanism:* mask the key words of the question, plant the answer, use the restoration score as the head's value.
  - *Why / cost:* a direction absent from the head distribution; 1 pass per candidate.
  - *New; closest and its gap; both axes:* native to bidirectional models; OSE's division by a prior is a different score and failed; possible.
  - *Falsification:* AUC on saved right and wrong answers; no generation needed.
- **S6. Stratified lengths.** O3 with the 8 lengths shared out between draws. 0 passes. Closest: FFS, no coordination. Same test as O3.
- **S7. Fork positions without replacement** (long text). Draws start at different high-entropy positions. 0 passes. Closest: EGI, CARP. Test: how often do independent EGI draws share a start?
- **S8. One lineage per head.** Resampling that moves duplicate draws to unused heads and keeps one copy of the mode. 0 passes plus the score. Closest: [LP-SMC](https://arxiv.org/html/2610.25932), which has no notion of an answer head. Without an AUC of 0.70 it slides.
- **S9. HNR-type head repulsion.** Already run internally: best recall, accuracy below TLC10, breaks independence and the token law. Keep as an upper reference for coverage.

**Dropped after today's checks:** the earlier plan of 15 draws on a 17-step LFstart2 trunk (its canvases split after the first commit), reading peers' existing head distributions (AUC about 0.5), and policy mixtures as a method.

**Suggested order.** (1) O2 canvas check on Dream and chat, no new method needed. (2) O1 with a width fixed in advance plus the canvas-length test: this decides the paper. (3) O5 entropy logging in the same run. (4) O6 on chat. (5) S1 only if O1 fails or a second method is wanted.

**Controls for any of these:** OSE with strength 1 at our settings; SRD's rule with sampling; stop-temperature ranking from [2604.10567](https://arxiv.org/html/2604.10567); a fixed policy mixture; HNR's head marginal with independent draws; tuned ODD; everything reported at equal draws AND equal passes.

### Gaps
- O1's evidence is a replay of the first token with pooled correctness labels, on a width chosen after looking. Similar replays have looked good before and failed on new seeds.
- O2's pass counts assume that about three passes finish a draw after the guard opens; not run. Dream was not checked.
- The protocol asks for higher recall at 8 answers than TLC10, EGI and M3. By replay O1 does not meet that against TLC10 or EGI; the equal-pass comparison would have to be agreed as a main metric.
- Transfer to open-ended text is unknown for O1 to O5, whose evidence comes from short facts.
- Novelty was checked by a limited keyword search. Repeat it for the chosen candidate, above all for Proposition 1, the length finding and O2.
