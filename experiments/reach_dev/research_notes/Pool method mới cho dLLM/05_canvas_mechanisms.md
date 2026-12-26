# Canvas mechanisms in masked diffusion LMs, and how to use them for several different correct answers

Working note (uses our own unpublished numbers: "fact n" = 00_internal_context.md, "premise n" = 06_offline_premise_tests.md). Written 2026-12-23.
Numbers come from the cited paper unless marked "inference". How much of each source was read is listed near the end.

**Short version**
- **Best paper bet: verdict slots (candidate 1).** One forward pass holds many candidate first tokens in isolated slots, and each slot has a masked "correct? yes/no" position to the right of a still-masked answer body. This is new information at token level, which premise 2 says is required. An AR model cannot read that position without first writing the body.
- **Biggest threat and biggest possible effect: plain list prompting (candidate 2).** On AR models it raises coverage from 0.10 to 0.64 at 0.96 precision on this kind of question. I found no published test on LLaDA or Dream. It must be a baseline.
- **Slots that see each other are risky.** On LLaDA they copy each other, and the first slot of a shared yes/no canvas says "yes" 99-100% of the time. Isolated slots avoid both.
- **Remasking a finished answer is a dead end for diversity:** 1.3 unique answers out of 16, against 11.5 for independent draws.
- **New competitor not on the project's prior-art list:** Order-Space Exploration, [2612.30508](https://arxiv.org/abs/2612.30508), 18 December 2026. It reports 2-5x answer diversity at unchanged single-draw accuracy.

## Several answers in one canvas

### Takeaway
Independent slots packed in one sequence work almost as well as separate runs and are cheap. Slots that see each other tend to repeat. One-pass scoring of many candidates exists, but only for given options or finished texts, and always to pick one or to label, never to choose several different answers.

### Cited Findings
**Decoding several candidates in one pass, isolated**
- PILL packs N candidate slots after a shared context; each slot attends only to itself and the shared context. — [PILL, 2609.02108](https://arxiv.org/html/2609.02108)
- Packing loses little: average pass@1 51.6 packed vs 52.9 separate; oracle 81.9 vs 83.6 (LLaDA-8B-Base, single-line code infilling). — [PILL, Table 4](https://arxiv.org/html/2609.02108)
- Cost of the whole pipeline: +7% wall-clock over one slot, two extra passes. — [PILL, Table 2](https://arxiv.org/html/2609.02108)
- Position ids matter: a slot with spare position ids under-generates ("3" instead of "36"); padding instead of interpolation drops average pass@1 from 51.6 to 28.2-31.6. — [PILL, Sec 4.3](https://arxiv.org/html/2609.02108)

**Scoring several candidates in one pass**
- PILL scores all finished candidates in one extra pass with mask probes and a causal mask. Random pick 51.62, scored pick 71.35. It returns one candidate. — [PILL, Tables 1 and 5](https://arxiv.org/html/2609.02108)
- Prism-1 (AR, Qwen3-8B and Gemma 4 12B) gives each option its own block at the same start position, reads yes/no at the block's last token, and scores all options in one pass. It needs a given option list and LoRA training, and picks one. Letting options see each other costs 2.9-5.2 points. — [2610.22066](https://arxiv.org/html/2610.22066v2)
- Without training, isolated blocks with an answer slot reach 68% there, against 20-23% for a bidirectional prompt where options see each other. — [2610.22066, Sec 5.5](https://arxiv.org/html/2610.22066v2)
- dLLM-SetScore reads yes/no at one masked position per label on LLaDA-8B and Dream-7B. When all labels share one prompt, the first slot is predicted positive on 99.4% (GoEmotions) and 100% (Reuters) of inputs. One prompt per label fixes it: Reuters macro-F1 10.9 to 38.2 (LLaDA-Base), 67.2 with LLaDA-Instruct. — [2608.14649](https://arxiv.org/pdf/2608.14649)
- Letting its label decisions condition on each other lowered F1. — [2608.14649](https://arxiv.org/pdf/2608.14649)

**How good is self-judgement on these models?**
- Asking the model to judge its own finished answer is near chance: AUROC 0.53-0.56 (LLaDA) and 0.53-0.57 (Dream) on GSM8K, MATH, ARC-C and GPQA. A bidirectional-consistency score reaches 0.61-0.90. — [2604.16565, Table 1](https://arxiv.org/html/2604.16565v3)
- One-pass regeneration probability averages AUROC 0.637 for LLaDA-Instruct on four math sets. — [DiSE, 2603.02760, Table 2](https://arxiv.org/html/2603.02760)
- PRISM uses the same dLLM's yes/no score to prune search paths, with one extra pass per hypothesis, and reports large gains at about best-of-4 cost. — [PRISM, ICML 2026](https://proceedings.mlr.press/v306/bai26f.html)

**Slots that see each other**
- Parallel extraction slots in LLaDA-8B-Instruct attend to one another and converge to the same text. Repetition rate across slots 83.7% with full visibility, 59.5% isolated (SQuAD-8K); 42.5% vs 10.5% (HotpotQA-32K). Isolation also improves answers, on Dream too. — [PIR, EMNLP 2026, Table 2](https://aclanthology.org/2026.emnlp-main.282.pdf)
- Parallel reasoning blocks hurt untrained Dream-7B: GSM8K 68.9 to 60.2 at 1024 steps. Gains need fine-tuning. — [NAP, 2602.23225, Table 4](https://arxiv.org/html/2602.23225)
- With 2 or more commits per step, a list of distinct items cannot stay consistent: accuracy on a random permutation tends to 0 as the list grows, but stays at 1 with one commit per step for an ideal model. — [ParallelBench, 2510.04767](https://arxiv.org/html/2510.04767)
- Real models on "shuffle this list": LLaDA 21.0, Dream 87.0. — [ParallelBench, Table 7](https://arxiv.org/html/2510.04767). Its text describes LLaDA-1.5 as near-perfect on 3-6 items while the table gives 18.0, so treat these as a hint only.
- AR workers can read each other's live text without training, for speed. — [Hogwild!, 2504.06261](https://arxiv.org/abs/2504.06261)

### Inferences
- **Isolate for scoring, share for avoidance, and never open two heads in one step.** Isolation and the shared-position rule are both backed by evidence on LLaDA.
- PIR's repetition may partly come from its slots all seeing the same evidence. A canvas that says "list of different answers" could behave differently. Untested.
- Dream reads position i+1 from the output at index i (checked in this project's model loader). In Dream, a slot's first token is predicted at the separator before it, so the separator must sit inside the slot's mask block.

### Gaps
- No published LLaDA/Dream result on producing several different correct answers in one canvas, or on duplicate rate, precision or coverage of list slots.
- No self-judgement AUROC for LLaDA/Dream on short open-ended facts. The near-chance numbers are for long reasoning and multiple choice.

## Infilling and conditioning on future text

### Takeaway
LLaDA and Dream do use text to the right of the answer, and good anchors can add many points on reasoning. The effect is unstable, stock models give anchors too little attention, and nobody has measured diversity from varying the anchor.

### Cited Findings
- Poem completion, forward / backward: LLaDA-8B-Instruct 51.8 / 45.6; GPT-4o 82.7 / 34.3; Qwen2.5-7B 75.9 / 38.0. — [LLaDA, 2502.09992](https://arxiv.org/html/2502.09992v3)
- Template Infilling, GSM8K: LLaDA-Instruct 49.58 to 71.49, Dream-Instruct 35.86 to 39.80. — [2510.13870](https://arxiv.org/html/2510.13870v3)
- Prompts placed inside the masked region, LLaDA-Instruct: GSM8K +17.29, MMLU +13.10. — [ICE, 2508.10736](https://arxiv.org/abs/2508.10736)
- An answer slot reserved to the right of the reasoning makes the answer distribution readable at every step; LLaDA-Base GSM8K 13.9 to 51.2 with the template. — [2510.19990](https://arxiv.org/html/2510.19990)
- A plan from an AR model lifts LLaDA GSM8K from 75.6 to 87.2; a wrong-strategy plan costs 16.3 points. — [2603.13243](https://arxiv.org/html/2603.13243)
- **Contrary:** a later rerun finds Template Infilling below plain decoding on LLaDA-Base (49.89 vs 66.03) and about equal on Dream-Instruct. — [AnchorDLM, 2610.15097](https://arxiv.org/html/2610.15097)
- **Contrary:** masks placed on the prompt side hurt public checkpoints: Dream GSM8K 79.3 to 54.3, LLaDA 73.1 to 69.8, because fine-tuning masked only the response. — [2604.03677](https://arxiv.org/abs/2604.03677)
- In-place constraint following: LLaDA 57.5, Dream 55.1 out of 100. A moderate attention bias on the anchor tokens helps without training; too much hurts. — [IIF-Bench, 2609.07160](https://arxiv.org/pdf/2609.07160)

### Inferences
- An anchor can change **which answer is the mode**, instead of sampling the tail of one distribution. That is a route off the frontier.
- A verdict token is also an anchor, read instead of written. Put it in the response area, not the prompt.

### Gaps
- No diversity or coverage result as a function of right-side anchors on LLaDA/Dream, and no test on short open-ended QA.

## Remasking and editing

### Takeaway
Partial remasking barely moves the answer. Repair is useful only after diversified draws, for a small accuracy gain.

### Cited Findings
LLaDA-8B, Countdown, 16 candidates — [2612.28808, Tables 2 and 16](https://arxiv.org/html/2612.28808)

| Remasked fraction per round | Unique answers / 16 | pass@16 |
|---|---|---|
| 0.05 | 1.01 | 21.5 |
| 0.20 | 1.31 | 29.0 |
| 0.80 | 2.21 | 29.5 |
| 1.00 (joint restart) | 3.77 | 64.5 |
| Independent sampling | 11.46 | 82.8 |

- Dream behaves alike: 14-50 points below independent sampling at 20% remasking, level at 100%. — [2612.28808, Table 9](https://arxiv.org/html/2612.28808)
- Hiding the kept answer from attention changes little (unique 1.80 to 1.99). — [2612.28808, Sec 5.2](https://arxiv.org/html/2612.28808)
- One repair round **after** 8 independent draws: pass@8 72.3 to 74.2, unique 6.67 to 6.52. — [2612.28808, Table 3](https://arxiv.org/html/2612.28808)
- Logit repulsion can be costly: ODD's pass@1 falls from 25.2 to 6.5 on Countdown (single seed). — [2612.28808, Table 2](https://arxiv.org/html/2612.28808)
- Correct answers survive partial regeneration more often than wrong ones. Voting on this gives LLaDA +5.15 on GSM8K but +0.08 on CommonsenseQA. — [PDC, 2608.25311](https://arxiv.org/html/2608.25311)
- Partial noising is very sensitive to the noise level in a latent text diffusion model (not LLaDA). — [EdiText, 2502.19765](https://arxiv.org/html/2502.19765v2)
- Stitching the best steps of several diffusion traces with an external reward model: up to +23.8% average accuracy on math and code. — [2602.22871](https://arxiv.org/abs/2602.22871)

### Inferences
- On short answers the head fixes the answer (fact 1), so remasking the body changes nothing and remasking the head redraws from the same law.

### Gaps
- No unique-answer curve against noise level for LLaDA/Dream on questions with many valid answers. No evolutionary method aimed at answer coverage found.

## Length and end of sequence

### Takeaway
Trailing EOS tokens are a length decision that feeds back into the content. One pass exposes the model's whole length distribution, a second variable besides the head over which draws can be spread.

### Cited Findings
- The optimal EOS probability at a position equals the probability that the answer has ended by there, so one pass on a blank canvas gives the length distribution. Cropping once from it saves 1.4-6x time, with no significant accuracy difference from two adaptive methods in 6 of 8 tests. — [SmartCrop, 2603.06123](https://arxiv.org/abs/2603.06123)
- EOS spreads leftward from the tail. Blocking attention to committed EOS stops the spread in the analysed case; banning EOS lifts LLaDA GSM8K from 28.43 to 70.66. — [VoidPadding, 2606.17999](https://arxiv.org/html/2606.17999)
- Raising Dream's temperature to 1.0 commits the padding tail before the content: GSM8K 81.1 to 43.4, mean length 223 to 27 tokens. Untempered confidence rules leave 61-68% of outputs empty. — [OSE, 2612.30508](https://arxiv.org/abs/2612.30508)
- LLaDA GSM8K by canvas length 64 / 256 / 512: 47.9 / 77.8 / 83.6. — [rho-EOS, 2601.22527](https://arxiv.org/abs/2601.22527). VoidPadding reports 60.20 at 64, so values depend on the setup.

### Inferences
- About 61 of 64 positions are EOS before the head opens (fact 2), so length is fixed before content. All draws may share one hidden length choice. Existing logs can check this without a GPU.
- Cropping to about 12 tokens needs about 6 passes instead of 32. The saved passes can pay for verdict slots or extra draws, but p(head) must be rechecked after cropping.

### Gaps
- No study links EOS commitment to answer diversity. Length results are on math and code only.

## Negative context: showing earlier answers

### Takeaway
Asking for a list, or showing earlier answers and asking for another, is the strongest known diversity tool on AR models. "Do not say X" is unreliable, most of all when the model strongly wants X.

### Cited Findings
- 40 CoverageQA questions, 100 answers each, 20 per call; the last block of Table 17, which reads as the average over models. — [Verbalized Sampling, 2510.01171v4](https://arxiv.org/html/2510.01171v4)

| Method | Coverage | Precision |
|---|---|---|
| Direct | 0.10 | 1.00 |
| List in one call | 0.64 | 0.96 |
| Multi-turn "another" | 0.51 | 0.96 |
| Verbalized Sampling, multi-turn | 0.71 | 0.96 |

- An 8B AR model can do it: Llama-3.1-8B, asked to list all answers, covers 96.9% of gold answers on simple fixed-answer questions. — [2604.02319](https://arxiv.org/html/2604.02319v2)
- Quality falls along the list, and one-answer prompts have higher average quality. — [2604.02319, Fig. 5](https://arxiv.org/html/2604.02319v2)
- Showing earlier answers was the best of the prompting strategies on NoveltyBench. — [2504.05228](https://arxiv.org/html/2504.05228)
- It can cost accuracy: iterative asking drops Qwen3-14B on GSM8K from 0.94 to 0.73. — [2509.17570](https://arxiv.org/abs/2509.17570)
- **Disagreement:** DIVERGE finds lists hurt quality, more for weaker models ([2602.00238](https://arxiv.org/html/2602.00238v2)); Gacha Decoding finds a tuned list a strong baseline ([2610.01382](https://arxiv.org/html/2610.01382v1)). Both study long open-ended text.
- Qwen2.5-7B breaks a word ban in 5% of samples when the word was unlikely and in 44% when its base probability was 0.8 or more. — [2601.08070](https://arxiv.org/abs/2601.08070v2)
- On a diffusion LM, the only number I found: a "Diverse Prompt" lowers LLaDA's Sent-BERT diversity from 25.80 to 19.84. The paper's text says the opposite, so it is unreliable. — [TAPS, 2601.22629, Table 1](https://arxiv.org/html/2601.22629)

### Inferences
- Later items in real lists are other **valid** members, so list context could raise the precision of second-best answers. A logit penalty cannot.
- A dLLM can rewrite the context of a running draw at any step, so peers' answers can appear in every other draw as soon as they are committed.

### Gaps
- The table comes mostly from very large models. How much survives in LLaDA-8B and Dream-7B is unknown.

## Sources and how much was read

- **Main text in full:** 2612.28808 (plus most of its appendix), 2609.02108, 2602.23225, 2604.02319, PIR (EMNLP 2026).
- **Large parts:** 2608.14649 (to Sec 5.4), 2609.07160 (to Sec 5.2), 2610.01382 (to Sec 4), 2610.22066 (to Sec 5.1, rest by extract), 2612.30508 (to Sec 4.1, rest by extract), Tilted Temperature (introduction and problem setup).
- **Abstract and introduction only:** 2603.06123, 2602.22871, 2504.06261.
- **Search extracts of relevant sections or tables only:** every other source cited here, including PRISM, DiSE, 2604.16565 and FLORA.
- Many are 2026 preprints. OpenReview reviews and the official model repositories were not searched. Citations were not run through a reference checker.

## Candidate methods, ranked by how strong a full ACL paper each would make

Rankings are my judgement. Nothing here has been run on LLaDA/Dream for this task. "Closest" is the nearest work I found, not proof of novelty. Cost is in forward passes (NFE); the present budget is 8 x 32 = 256.

### The argument that would carry the paper (my derivation, not yet audited)
**Proposition A, a slope limit for methods that only use head logits.** Let the mode be right with probability m, and let a share s of K draws move to non-modal heads that are right with probability q. Then accuracy is m - s(m - q), and distinct correct answers are at most m + sKq. The best possible exchange rate is **Kq / (m - q)** groups per unit of accuracy. If head logits carry no information about which non-modal heads are right, every rule built on them has the same q.
- With K = 8, m = 0.71, q = 0.50 the limit is **0.19 groups per accuracy point**. Measured: 0.13-0.15 (fact 5), 0.17 for HNR vs LFstart2 (premise 3), 0.09-0.21 for gates (premise 6).
- At q = 0.60 the limit becomes 0.44. Raising q is the way out.
- Weak points: "no information" rests on only 23 questions (premise 2). m differs between questions. The chain on Det (0.22) and on EGI sits above 0.19, because the draws replaced there were less accurate than 0.71.
- Related theory: the optimal pass@k sampler is p tilted by a verifier value, and plain temperature is the special case without one. — [Tilted Temperature](https://cs.purdue.edu/homes/spa/papers/passk.pdf)

**Proposition B, a masked diffusion model can read a verifier value without rolling out.** Fix head h, leave the body masked, and put a verdict mask to its right. For a model whose predictions are the true conditionals of one joint, the verdict probability equals the average verdict over all completions of h. This is the tower rule. An AR model must generate the body before it reaches the verdict. Real checkpoints are not exactly consistent, so the gap has to be measured.

### What counts as success
- Go line (premise 3): within-question AUC >= 0.70 on heads, on top of probability.
- In that simulation AUC 0.65 gives 1.83 groups at accuracy 65.8, nominally above TLC10 on both axes (64.0 / 1.69). AUC 0.70 gives 2.05.
- **Beating HNR (61.5 / 2.28) on both is much harder:** at accuracy 65.8 it takes an AUC of about 0.9 (2.32 groups). Points between the two accuracies were not simulated. This is the next cheap calculation.
- Every candidate must beat (a) plain list prompting on the same model and (b) the same NFE spent on ordinary draws with the same selection rule.

### Tier 1: could carry a paper

**1. Verdict slots: score many heads in one pass, then spread over the valid ones**
- **Mechanism:** pack the top 12-16 heads as isolated slots "[head] [M] [M] [M]. Correct? [M]" at shared positions; read yes/no for all in one pass; give the 8 draws distinct heads sampled by probability times validity, mode included.
- **Off the frontier because:** it raises q with new token-level information, and it also moves draws off a mode judged wrong, where premise 4 says spreading gains accuracy.
- **Extra cost:** 1 NFE per question, shared by 8 draws (under 0.5%), with about 150 extra tokens.
- **New finding or theorem:** Propositions A and B together: why logit-only methods share one frontier, and a one-pass value read that only a masked model has.
- **Closest paper and what it lacks:** Prism-1 has the isolated one-pass layout but is AR, trained, needs a given option list and picks one. dLLM-SetScore has yes/no on LLaDA/Dream but needs given labels and one prompt per label. PILL and PRISM score finished text and return one. None scores unfinished answers or outputs a diverse set.
- **Beat baselines on both axes?** Yes in principle: over TLC10 from AUC about 0.65, over HNR only with a much better verifier. Main risk: published self-judgement AUROC is 0.53-0.57.
- **Cheapest falsification:** one pass per question on existing DEV head logs, labelling all top-16 heads from the gold lists. Fix at most three verdict wordings in advance. Stop if AUC < 0.60; build if >= 0.70. Same run: masked vs completed body (tests B), isolated vs visible slots, AUC by slot index, and a mismatched-question control for a general "yes" bias.

**2. List canvas with one head per step**
- **Mechanism:** one canvas, 8 slots asking for different answers; commit one head per step with used heads banned, then fill all bodies in parallel.
- **Off the frontier because:** later heads come from "another member of this list", not from the tail of the single-answer law.
- **Extra cost:** negative, about 24 NFE for 8 answers.
- **New finding or theorem:** first measurement of list generation in dLLMs, plus the rule "serial heads, parallel bodies": only heads need to differ (fact 1), and simultaneous heads collide (ParallelBench).
- **Closest paper and what it lacks:** list prompting / Verbalized Sampling is AR and sequential. PIR shows slot copying in LLaDA but fixes it by isolation, for evidence extraction, without distinct answers as a goal.
- **Beat baselines on both axes?** The largest upside of all, given 0.64 coverage at 0.96 precision on AR models. Reviewers may call it prompting, so the gain must exceed the same list prompt decoded normally.
- **Cheapest falsification:** one canvas per DEV question on both models, against the same prompt with default decoding. Stop if precision collapses after slot 3-4, or if duplicates or accuracy are no better than HNR.

**3. Right-versus-wrong contrast over all heads**
- **Mechanism:** in one packed pass read the head law under "a correct answer is" and under "a wrong answer is"; rank heads by the log ratio; spread the draws over the top heads inside the nucleus.
- **Off the frontier because:** it removes how common a word is and keeps how valid it is, using a second context. The rejected blank-canvas prior removed the question, not the validity.
- **Extra cost:** at most 1 NFE per question; covers the whole vocabulary with no candidate list.
- **New finding or theorem:** a training-free decoder from the generator-validator identity (validator odds = right-generator / wrong-generator x a frequency ratio).
- **Closest paper and what it lacks:** [FLORA, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2411.pdf) proves the identity for questions with several answers, but uses it as a training loss on AR models, not for decoding or diversity.
- **Beat baselines on both axes?** Same condition as candidate 1. Best used as its second score. Risk: 7-8B models may ignore "wrong" and return the same heads.
- **Cheapest falsification:** same probe run. Stop if the two head laws are nearly equal, or AUC < 0.60.

### Tier 2: a solid part of a paper, or a paper only if the effect is large

**4. Live ledger of siblings' answers**
- **Mechanism:** each draw's context has a line of answers already committed by other draws, updated at every step, plus a hard ban on those heads.
- **Off the frontier because:** the model re-ranks what is left by meaning, instead of renormalising the old tail.
- **Extra cost:** 0 NFE, 20-30 tokens per pass.
- **New finding or theorem:** whether sibling context raises q beyond a ban; editing the context of a running draw is native to dLLMs.
- **Closest paper and what it lacks:** Self-Repulsion (2609.39560) acts on tokens, not meaning. In-context regeneration (NoveltyBench) waits for finished answers and is AR.
- **Beat baselines on both axes?** Possible, as an upgrade of HNR: same spread, higher q.
- **Cheapest falsification:** one pass with the modal answer in the ledger; compare q of the next heads with the ban alone. Stop if equal.

**5. Slot-marginal decoding**
- **Mechanism:** list canvas with all slots masked; draw k takes its head from slot k.
- **Off the frontier because:** each draw takes the mode of a different distribution.
- **Extra cost:** none.
- **New finding or theorem:** a dLLM can read "the fifth answer" without writing the first four. Clean and striking if true.
- **Closest paper and what it lacks:** Verbalized Sampling must generate items in order. SetScore shows slot position matters, but only as a bias.
- **Beat baselines on both axes?** Unlikely: an exchangeable list has identical marginals, so slots may all agree.
- **Cheapest falsification:** one pass; stop if the slots share the same top head on most questions.

**6. Category slot to the right, stratified**
- **Mechanism:** canvas "[answer], which is a kind of [category]"; decode the category first, spread its values over draws, then fill the answer cold.
- **Off the frontier because:** each draw takes the mode inside a different category.
- **Extra cost:** 1-2 NFE, 4-8 tokens.
- **New finding or theorem:** randomness moved from the answer to a right-side variable that is safe to sample.
- **Closest paper and what it lacks:** SimpleStrat (2410.09038) writes strata into the prompt. Gacha Decoding (2610.01382) needs several AR calls. Neither conditions backwards from text to the right.
- **Beat baselines on both axes?** Possible where natural categories exist. Weak anchor following in stock models is the risk.
- **Cheapest falsification:** one pass with the model's own top 4-8 categories. Stop if the top head changes on fewer than half of the questions, or q stays near 0.50.

**7. Packed audition: complete, then judge**
- **Mechanism:** as candidate 1, but fill each slot's body first and judge the finished answers.
- **Off the frontier because:** finished answers carry more evidence (after-draw AUC 0.70-0.75, fact 6).
- **Extra cost:** 4-6 NFE per question, shared.
- **New finding or theorem:** none alone; it is the reference that shows what the masked-body read gives up.
- **Closest paper and what it lacks:** PILL and PRISM return one answer, not a diverse set.
- **Beat baselines on both axes?** More likely than candidate 1 to reach AUC 0.70, with a weaker story. Use it as the fallback.
- **Cheapest falsification:** score answers already in the logs. Stop if AUC < 0.70 within a question.

**8. Late-visible slots**
- **Mechanism:** 8 packed draws, isolated until heads open, then each sees the heads already committed.
- **Off the frontier because:** each draw keeps its accurate head law as long as possible, then avoids siblings by meaning.
- **Extra cost:** none.
- **New finding or theorem:** the attention mask as a diversity control, and when visibility turns from avoidance into copying.
- **Closest paper and what it lacks:** PIR compares only always-visible with always-isolated, for reading. Hogwild! is AR and always visible.
- **Beat baselines on both axes?** Doubtful given PIR's repetition rates. Run only if candidate 4 works.
- **Cheapest falsification:** visibility on or off at the head step only. Stop if visible heads are copied more than avoided.

**9. List, rotate, vote**
- **Mechanism:** several list canvases with different slot orders; keep the 8 distinct answers with most support.
- **Off the frontier because:** support across canvases is after-draw evidence.
- **Extra cost:** none; 8 canvases at 24 NFE is 192.
- **New finding or theorem:** cancels the position decay of lists.
- **Closest paper and what it lacks:** dVoting (2602.12153) votes for one answer. Verbalized Sampling does not vote.
- **Beat baselines on both axes?** Likely if candidate 2 works, but the novelty is small. Make it the strong version of candidate 2.
- **Cheapest falsification:** offline on candidate 2's outputs, against control (b).

### Tier 3: diagnostics, controls or low value

| # | Method and mechanism | Why it might leave the frontier | Extra cost | New finding; closest paper and what it lacks | Both axes? | Cheapest falsification |
|---|---|---|---|---|---|---|
| 10 | **Two-view head support:** keep heads supported under several prompt layouts | A second context can expose phrasing-bound errors | 0-1 NFE | Little new; self-consistency and 2510.21310 lack only the packed form | Doubtful: premise 2 found no signal in head probabilities | Same probe; stop if AUC < 0.60 |
| 11 | **Length strata:** read the length law, pin EOS at a different length per draw | Different lengths are different answers | 1 NFE | EOS fixes length before content; SmartCrop uses the law for speed only | Small gain at best, as with head strata (fact 4) | No GPU: do the 8 draws share one length, and are missed gold answers longer? |
| 12 | **EOS-blind head:** hide committed EOS from the answer positions | Tests whether 61 EOS narrow the head law | 0 | A good analysis figure; VoidPadding did it for accuracy only | Unlikely: still a head-law change | One pass, EOS visible vs hidden; stop if it only looks like a temperature |
| 13 | **Echo and swap:** remask part of each finished answer, replace those that do not return | Correct answers are more reproducible | 1-2 NFE per draw | PDC has the signal but votes for one answer | Doubtful: PDC gains +0.08 on LLaDA CommonsenseQA | Reproducibility AUC among non-modal logged answers |
| 14 | **Crop and oversample:** crop the canvas, draw about 4x more, keep 8 by support | Uses after-draw evidence | 0 | Not new; it is control (b) | Must be run as a control | Check that cropping keeps p(head), then subsample stored draws |
| 15 | **Opening crossover (chat):** join the start of one draw with the end of another, regenerate the middle | New combinations | About half a draw | 2602.22871 needs a reward model | No for short answers | 50 chat prompts against fresh draws |

### Suggested order
1. Extend the premise 3 simulation: which AUC beats HNR on both axes at accuracy 62-65?
2. One probe run on LLaDA and Dream for candidates 1, 3, 4, 5, 6, 10 and 12. One pass per layout, no sampling noise. Fix the wordings first, use all allowed DEV questions, and leave test_unseen alone.
3. Candidate 2 on both models at once, since it is a mandatory baseline.
4. If AUC >= 0.70: build candidate 1 (with 3 as a second score) and report against TLC, EGI, Self-Repulsion, OSE and the list prompt.
5. If AUC is 0.60-0.70: try candidate 7 before giving up. Below 0.60, drop verification and let candidate 2 decide.

**Suggested paper shape:** (i) the frontier has a slope limit for every method that uses only head logits; (ii) a masked model can read validity of an unfinished answer in one pass; (iii) spreading draws over valid heads leaves the frontier. Part (i) stays useful even if (iii) fails, but on its own it is an analysis paper.

**Fairness risk:** candidates 2, 4, 5, 6 and 9 change the prompt or show the model other answers. Every baseline then needs the same frame. Candidates 1 and 3 leave the generation prompt unchanged.
