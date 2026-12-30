# Too Late to Branch
## ACL 2027 revision plan | 30 December 2026

> **The discovery to remember**  
> In short factual answers, an opening does two jobs. It chooses an answer and gives the rest of the text something to complete. Under the tested confidence schedules, delaying the opening can interfere with both jobs.

**Lead with the replay experiment.** It asks a question that a comparison of decoders alone cannot resolve. If we give the model exactly the same opening token but hide it while the other positions are filled, does the model still recover as many different correct answers? On both LLaDA and Dream, coverage falls even after matching the number of correct drafts.

**Make TWIG the practical test.** The controlled experiment uses known branch positions to diagnose the problem. At inference, TWIG sees only the prompt, explores plausible prefixes and checks finished candidates. The key question is whether that works without a reference answer or an oracle telling it where to branch.

## Two results to carry through the paper

**Scientific result.** At equal correct counts on CoverageQA, drawing the opening early adds 0.19 and 0.18 distinct correct answers when it is visible during replay. Revealing an early draw adds 0.11 and 0.14. These are separate controlled contrasts. A reanalysis on page 5 tests how they interact.

**Practical result.** On 95 CoverageQA questions, eight TWIG drafts cover 1.80 and 2.04 accepted answers, versus 1.47 and 1.21 for forty confidence-order drafts. At eight drafts each, accuracy also rises by 6.82 and 16.53 percentage points.

**Primary test.** On 496 QAMPARI questions, TWIG raises the distinct count from 0.144 to 0.238 and from 0.122 to 0.332. Accuracy changes by −1.30 [−3.23, 0.54] and +3.39 [1.68, 5.18] percentage points. Pair the striking CoverageQA result with this more difficult case.

## What a strong review would reward

The [ARR review form](https://aclrollingreview.org/reviewform) calls 4 a conference recommendation and 4.5 borderline award consideration. A score cannot be guaranteed. Build the case for 4 by resolving alternative explanations and making results reproducible. The best argument for 4.5 would be a prediction about *when* early choice helps, confirmed on fresh questions before changing the decoder.

This plan uses the 30 December PDF and source in `overleaf_paper/`. Pages 2–4 cover the rewrite, pages 5–7 the evidence, and page 8 the submission sequence. Model pairs always list LLaDA first and Dream second.

# Write the paper around one question
## Recommended title

**Too Late to Branch: How Decoding Order Limits Answer Diversity in Diffusion Language Models**

Keep the existing title if space is tight. The opening sentence should immediately establish that the study concerns repeated answers to the same short factual question.

## Proposed abstract using current results

> A masked diffusion language model can repeatedly give the same correct answer even when it can generate many others. We ask how much this repetition depends on when the decoder chooses between alternatives. On LLaDA and Dream, the most useful position to explore moves when valid answers share an opening. Replaying the same decoding schedule on CoverageQA shows two costs of delay. Drawing the opening late reduces the variety of correct answers, and hiding an early choice prevents the remaining positions from adapting to it. We use these findings to design TWIG, which explores plausible prefixes and samples independently from a tree of candidate answers. On CoverageQA, eight TWIG drafts recover more distinct correct answers on average than forty confidence-order drafts on both models. On 496 QAMPARI questions, TWIG also increases coverage, while accuracy rises on Dream and is 1.3 percentage points lower on LLaDA, with the latter interval spanning zero.

## Introduction in five paragraphs

**1. Start with a concrete failure.** Dream gives Mexico or Brazil on 40 draws. Completing up to 16 likely first tokens exposes 12 accepted countries. Identify this as a selected example and point immediately to the aggregate comparison in Figure 1.

**2. State the puzzle.** A decoder rewarded for writing confident positions first can postpone the position where several answers are plausible. Ask what is lost while it waits. Define collapse as repetition among correct draws.

**3. Present the decisive intervention.** Explain how to draw early but hide the token. Describe how the same schedule and random draws let the experiment separate selection from visibility. Give one matched effect with its interval.

**4. Introduce the practical constraint.** Reference answers locate the diagnostic branch. A deployed decoder has no such information. Explain how TWIG searches likely prefixes and why completed candidates are useful for checking errors.

**5. Close with two contributions.** First, the controlled evidence identifies two costs of delay. Second, TWIG translates the insight into a reference-free decoder. Give the eight-versus-forty result and primary QAMPARI outcome. Let the rest of the evaluation establish scope.

# A standard eight-page structure
## RQ1. When do repeated correct answers hide accessible alternatives?

**1. Introduction · 1.0 page.** Use the five paragraphs on page 2. Start Figure 1 near the top of page 2 if needed. Remove the separate opening paragraphs for where, when and which. Each preview currently competes with the main finding.

**2. Related work · 0.6 page.** Establish the disagreement between [Ni et al.](https://proceedings.mlr.press/v306/ni26e.html) on postponement and [Jeon et al.](https://arxiv.org/abs/2609.34509) on filtering sampled tokens. Explain why Det selects by maximum probability independently of the sampled value. Distinguish [Che et al.](https://arxiv.org/abs/2610.24795)'s designated fork from searching unknown branches. Credit prior work on power sampling and self-evaluation.

**3. Setup and measurement · 0.9 page.** Introduce the two models, primary and diagnostic data, confidence schedule, alias groups, K = 8, raw coverage and matching. Explain why answering correctly twice with the same entity contributes one. Use the sampling curve to answer RQ1. Completing likely first tokens is a diagnostic with a different budget.

## RQ2. What does waiting cost, and why?

**4. Controlled interventions · 2.1 pages.** First move the useful exploration position via an instructed prefix and naturally shared names. Then force the opening at different steps while keeping its sampler fixed. Finally show the four replays. In each paragraph give the alternative explanation, what was held constant, the result and the remaining uncertainty. Explain that position 1 can still matter when the answers diverge later.

## RQ3. Can a decoder exploit this without reference answers?

**5. TWIG · 1.2 pages.** Follow one example through branching, scoring, drawing and continuation. Include the tree budget, stop rule, score and unfinished-leaf treatment. Move the three-prompt ranking diagnostic here as motivation, clearly separated from the single prompt used by TWIG.

**6. Evaluation · 1.9 pages.** Start with the locked QAMPARI comparison. Then show CoverageQA, ablations, costs, transfer and one short paragraph on long responses. Give meaningful exceptions beside each claim.

**7. Conclusion · 0.3 page.** Return to what the same opening can and cannot do depending on when it becomes visible. Follow with limitations, ethics and references. The allocations include figures and total eight pages under the [ARR call](https://aclrollingreview.org/cfp).

# Three figures and one main table
## Figure 1 · What does more sampling buy?

Keep the selected country example on the left. On the right, repurpose Figure A2 as two small plots of mean distinct correct answers versus returned drafts. Highlight TWIG at 8 and Det at 40. Show EGI and TWIG through 40 so the crossover remains visible. Use common y-limits, true numeric tick spacing, marker shapes, direct labels and paired intervals for the marked comparison.

**Caption sentence.** Eight TWIG drafts exceed forty Det drafts by 0.33 [0.12, 0.54] and 0.83 [0.63, 1.04] answers per question. At forty drafts EGI covers more answers than TWIG on both models. Draft counts measure the output budget. Report compute separately.

## Figure 2 · What changes when a choice is delayed?

**A. Location.** Compare broadening token 1 and token b for the 201 matched pairs. Highlight the reversal across the two question types. Include the required-prefix result in one sentence. Distinguish token positions from the supplementary word-based analysis.

**B. Timing.** Plot forced commitment step on a linear axis, with a small zoom for steps 28–32. Move the annotation about the last two steps into a qualified caption. The 99.6% and 100% figures describe batches with multiple observed openings.

**C. Visibility.** Draw the early/late by visible/hidden replay design. Show matched contrasts with 95% intervals. Use the interaction on page 5 if space allows, keeping the familiar pairwise estimates in the text. Remove the check-ranking panel.

## Figure 3 · How does TWIG work?

Use one illustrated shared prefix with two plausible continuations, one wrong answer and one unfinished branch. Show which leaves receive checks and how independent draws may repeat. Label a schematic as such. Move the detailed numeric tree to the appendix. Drop the current Table 1, which repeats this explanation.

## Table 1 · Does the decoder work?

Replace current Table 2 with two model blocks. Use one row per method and two columns per dataset, accuracy and distinct accepted answers. Put QAMPARI first, then CoverageQA. Keep Det, all seven published comparators and TWIG. Add a verified EGI+check row if it materially changes the comparison. Place matched contrasts and uncertainty immediately below in prose. Move current Table 3, recall, full pairwise intervals and Infinity-Chat breakdowns to the appendix. Preserve unfavorable comparisons.

# A stronger result from the saved replays
## Completed check · exploratory analysis

> Drawing the opening early helped more when other positions could see it. The difference in that benefit was about 0.09 distinct correct answers per eight-draft batch on both models, after matching the number of correct drafts across all four conditions.

**The design.** A donor run leaves the opening masked until the last step. The early and late distributions each supply an opening using a shared random number. A replay either shows the selected opening throughout generation or inserts it at the end. The other positions follow the recorded schedule and share random numbers. A late draw can thus be visible from the start of a *replay*.

**One denominator for all four comparisons.** For each question, seed and model, take the minimum correct count across the four conditions. Estimate each condition's expected number of distinct answers at that count. Calculate the early-minus-late gain when visible and subtract the same gain when hidden. Retain zero differences whenever the minimum is below two.

<!-- REPLAY_PLOT -->

**LLaDA.** Early selection adds 0.176 answers when visible and 0.081 when hidden. The interaction is **+0.095 [0.034, 0.163]**. Of 190 question–seed batches, 108 have at least two correct drafts in all four conditions.

**Dream.** The corresponding gains are 0.107 and 0.015. The interaction is **+0.093 [0.033, 0.156]**. The corresponding count is 97 of 190.

**Interpretation.** The two effects interact in this replay. Avoid adding the two costs or claiming an exact decomposition of TWIG's gains. The reported pairwise matched effects use a separate minimum per comparison. Common matching is a sensitivity analysis, and conditioning on observed successes limits what can be inferred about other prompts or schedules.

**Audit trail.** We rescored 12,160 stored replay texts using the project matcher, checked the paired opening tokens and hidden continuations, averaged seeds 1201 and 1301 within each of 95 questions and used 20,000 paired question bootstrap resamples. Intervals are unadjusted. See `check_replay.py` and `replay_summary.json`. The 201 QAMPARI pairs are a separate study.

# Three analyses before new generation
## 1. Does the timing effect move with the answer choice?

**Highest priority for the mechanism.** Table A3 reports a raw timing interaction of +0.22 [0.11, 0.32]. The same contrast on its accuracy column is about +5.98 percentage points. The raw interaction can reflect extra correct drafts.

Recompute each early-minus-late contrast at matched correct counts on the 201 QAMPARI pairs with passages. Define L(group, position) as the loss when that position is delayed. Estimate

> [L(shared, b) − L(partner, b)] + [L(partner, 1) − L(shared, 1)].

Report each term, both models, the pooled interval, and how often at least two correct drafts were available in both arms. Resample pairs as units. Also check a common minimum across the four arms within each question. If evidence is weak, say that the useful exploration position moves and that delaying token 1 hurts on CoverageQA. Leave the stronger timing claim open.

## 2. Did TWIG find a first answer or an additional one?

**Highest priority for the headline.** On the 496 questions the mean raw gain over Det is +0.152, versus +0.027 after matching. Against EGI the matched difference is +0.002 [−0.004, 0.008]. These estimates answer different questions. Their ratio is not a decomposition.

For each batch with D distinct accepted groups, report the probability of any hit and the mean number beyond the first. Their sum equals mean D. Report the fractions with zero, exactly one and two or more groups. Use paired question intervals for the difference in each component. If first successes drive the result, give them credit and anchor the repetition claim in the matched data.

## 3. Does the check rank answers or favor finished leaves?

**Highest priority for the method.** Table A13 removes both effects simultaneously. Restrict the same finished leaves to likelihood-only and likelihood-times-odds sampling. For each law, normalize over finished leaves, combine aliases and compute expected accuracy and distinct answers at eight draws. Compare on the same questions. Report the empty-tree rate separately.

Appendix F already gives estimated likelihood-only accuracy on finished leaves of 8.2% and 11.1% on QAMPARI. The missing result is coverage. If ranking adds little there, credit completion filtering and explain the stronger ranking evidence on CoverageQA.

# The one new run I would prioritize
## A prospective test on fresh, naturally shared prefixes

**Prediction.** When valid answers share an opening, making the distinguishing token available earlier should help matched coverage more than moving the same position on a matched question whose answers diverge at token 1. This directly tests the vulnerable generalization from Table A3.

**Freeze before decoding.** Use additional template-generated QAMPARI training questions with released evidence. Exclude every ID and normalized prompt previously used for development, evaluation, diagnostics or pilot runs. Exclude duplicate answer sets and reused members across pairs. Require five accepted groups and distinct available proof passages. Match within template, answer-set size ratio 0.8–1.25 and passage count. Use both tokenizers to establish positions 2–6 and assign each partner the corresponding position. Log exclusions and eligible counts. Describe this as new prompts from the same benchmark family.

**Design.** Aim for 200 new pairs if eligible. Use LLaDA and Dream, two fixed new seeds, eight drafts, the same 64-cell canvas, 32 steps, temperature 0.6 and top-p 0.95. In both arms write the identical prefix through b−1, then force b as early as possible or at step 32. Use identical passage order and random streams within each comparison. No gold enters token selection beyond the diagnostic position.

**Cost.** The two-arm design is 200 × 2 questions × 2 models × 2 seeds × 2 schedules = 3,200 batches, or 25,600 drafts. This is a planning cap. Estimate precision from the old paired variance before locking sample size. Time a smoke run on development prompts before committing GPU time.

**Primary test.** Estimate L(shared, b) − L(partner, b) at matched counts. Resample whole pairs, averaging seeds and models inside each pair. Report raw coverage, accuracy, both model estimates, valid counts and the paired 95% interval. This tests the b component only. Adding both token-1 schedules doubles the budget and reproduces the full interaction.

## If few fresh pairs remain

Run the cheaper robustness check on page 8 or retain a bounded conclusion. A new seed on an old question measures sampling variability. Do not describe it as independent question-level replication. If a fresh test is inconclusive or reversed, report that alongside the original result. No new model family, theorem or fifth dataset is necessary to explain the current evidence.

# Decisions before submission
## Resolve the evidence and reporting issues first

**Recover the final scored runs.** The unified protocol records previous exposure of all evaluation splits, including the 496 questions, while describing development-based selection. Explain the sequence. Preserve QAMPARI as the primary decoder evaluation and CoverageQA as the diagnostic and secondary evaluation. Identify the new analyses as retrospective. Report EGI+check and SCOUT comparisons from the same run, including misses. The per-model QAMPARI accuracy target failed on LLaDA (−1.30 points [−3.23, 0.54]). A confidence interval containing zero does not establish equivalence.

**Be precise about scope.** EGI repeats less on CoverageQA at matched correct counts. Lists plus checking can cover more. TLC is statistically unresolved on LLaDA QAMPARI. Report these facts near the relevant wins. The six-checkpoint result concerns CoverageQA. Long-form SVP can improve through fewer broken drafts and TWIG is slower there.

**Correct implementation details.** The local tree code inspects up to 64 candidate tokens per position and clips log odds at 6.9. Verify the executed version. State the cap, how often it binds if traceable, and the exact weight floor. Keep the coverage equation and sampling rule. Qualify the tree proof for cached distributions, filtering and empty outputs. Keep derivations in the appendix.

**Limit the theory to the empirical question.** With exact sequential sampling from a consistent joint distribution, any fixed order yields the same law by the chain rule. The study measures what happens with practical masked conditionals, parallel updates and truncation. A two-sentence observation makes the scope clear. The experiments do not identify which approximation is responsible.

## Order of work

**30 December.** Collect the unified archive, matching scorer inputs and protocol outcomes. Freeze the new contrast, eligibility rules and claims. Review the replay check on page 5.

**31 December.** Complete the three analyses on page 6 where the data allow. Start a fresh test only if the sampling frame and compute are viable. The fallback test repeats first versus last on the 95 prompts, ranking positions before top-p while holding token sampling fixed. Two models and two seeds require 760 batches. Compare to the same-seed original schedule.

**1–2 January.** Build Figures 1–3 and Table 1, then write the intervention section, method, results, introduction and abstract in that order. Freeze claims at the evidence available. A second reader should be able to explain the four replays from Figure 2 alone.

**3 January.** Check numbers and intervals against source records, anonymize code and paths, verify split IDs, checklist and eight-page content limit. Aim to finish before the [ACL 2027 submission deadline of 4 January](https://2027.aclweb.org/calls/main/). Use the [ARR checklist](https://aclrollingreview.org/authorchecklist) on the final compiled PDF.
