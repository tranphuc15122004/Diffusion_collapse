# Consolidated review of *Too Late to Branch*

**Why Diffusion Language Models Lose Alternative Answers**

Private working draft for the authors · 30 December 2026 · [25-page manuscript](../../overleaf_paper/main.pdf) · [LaTeX source](../../overleaf_paper/main.tex)

[Major concerns](#major-concerns-and-recommended-revisions) · [Reporting checks](#reporting-and-reproducibility) · [Revision order](#recommended-revision-order) · [Review sources and scores](#source-record-and-verification-limits)

## Overall assessment

**Lead with the discovery that a decoder can become more accurate while showing users fewer different correct answers.** The paper makes that distinction experimentally testable. Its strongest evidence comes from moving the point where answers diverge and replaying a fixed decoding schedule. TWIG makes the diagnosis useful for short answers. The evidence for needing every part of TWIG is considerably weaker.

Across seven assessments, the **median overall score is 3.5/5**. Four gave 3.5, two gave 4 and one gave 3. The disagreement is about how much the paper depends on TWIG. Review 2 and the reassessment (A) consider the diagnostic work strong enough on its own. Review 4 sees a risk that the title overstates what delay explains and a simpler sampler could recover much of the gain. The other four, including the Word report (W), want stronger attribution before giving the method more credit. These are mock assessments with overlapping arguments, so the scores describe the feedback only.

The most consequential shared request is **Prefix at temperature 1, with and without verification**. All seven raise the temperature mismatch, with A treating the additional run as conditional on the strength of the algorithmic claim. Even if a simpler sampler catches up, the experiments in §3 would still explain when a correct alternative disappears.

| Revision priority | What the evidence allows today | What would change the conclusion |
|---|---|---|
| 1. Explain the mechanism | Delay can narrow accessible answers under the tested schedules. Visibility changes the size of that effect. | A matched timing analysis on the 201 natural pairs would show how far this extends beyond opening tokens. |
| 2. Explain what TWIG adds | TWIG improves short-answer coverage over confidence order. Checking can raise accuracy while reducing coverage. | Compare the same sampling temperature, verification rule and total cost. Separate completed candidates from how they are ranked. |
| 3. Show the practical benefit | Many closed-book gains reflect getting a first correct answer. The clearest reduction in repetition is on CoverageQA against Det. | Report how often users actually see a second correct answer and how often matching can detect repetition. |
| 4. Make the comparisons auditable | Several requested controls and subgroup results already exist in project records. | Reconcile the evaluation history, seed counts and exclusions before promoting those numbers into the manuscript. |

The assessment below distinguishes **manuscript evidence**, **existing project records** and **new exploratory checks**. Paired model values always give LLaDA first and Dream second. Accuracy changes are in percentage points (pp). Coverage counts distinct correct answers in eight drafts unless stated otherwise. Brackets denote 95% intervals.

## What the paper establishes

The paper asks why repeated samples from a fixed model often yield just one or two valid answers. Det chooses positions by their highest token probability, so a rare sampled token cannot by itself lower that position’s priority. TWIG explores likely prefixes on a masked canvas, checks completed candidates, draws eight leaves independently and continues unfinished ones. Prefix runs the continuation policy from a blank canvas. Entropy-guided initialization (EGI) starts at a high-uncertainty position. The distinction between what the model can reach and what users typically receive is a strong fit for the [ACL 2027 theme on homogenization](https://2027.aclweb.org/calls/main/).

**The empirical case has three strengths worth protecting.**

- **A concrete measure of repetition.** Under Det, eight CoverageQA drafts yield 1.06 and 0.99 distinct correct answers. Among pairs of correct drafts, 81% and 75% repeat the same answer. Greedily completing up to 16 likely first tokens reaches 4.4 and 5.6 answers. That last comparison demonstrates accessibility under another procedure. It is neither an equal-budget performance comparison nor a count of everything the model knows.
- **A prediction that changes with the question.** The forced wording experiment holds the answer set fixed. More compellingly, on 201 template-matched QAMPARI training pairs with passages, the best position to broaden switches with the reference answers. The matched crossover is +0.34 [0.24, 0.44] and +0.53 [0.42, 0.64] answers per pair. Without passages, only 7 and 20 of 166 paired batches had two correct draws on both sides. Keep this inconclusive result beside the positive one (§3.2, Appendix C).
- **A controlled intervention with a surprising outcome.** Replaying the same writing schedule separates the distribution used to draw an opening from the moment other positions see it. Hiding an early draw hurts both accuracy and coverage. Drawing late with the opening visible can hurt coverage even when accuracy rises. This is the clearest advance over a generic claim that uncertain tokens matter (§3.3, Figure 2).

The paired question bootstrap, explicit negative results, whole-answer scoring check and separate compute measurements all add credibility. Preserve the distinction between the paper’s unadjusted bootstrap intervals and the Holm-adjusted tests on specified baseline families. The diagnostic interventions use two main models. The wider six-checkpoint comparison strengthens the result against Det, with a narrower scope for claims about the mechanism.

## Major concerns and recommended revisions

### 1. State exactly which loss the timing experiment explains

*§§3.2–3.3, Figure 2, Tables A3–A4 · R1, R3, R4, R5, A, W*

R1 likes the title. R4 questions whether late branching explains the most severe collapse. Both observations can be accommodated. Keep the memorable opening and consider the narrower subtitle *How Decoding Schedules Narrow the Set of Correct Answers*. The conclusion already calls postponement one source of the loss. Bring that qualification forward.

The observational split is easy to misread. Det writes token 1 in the last two steps in almost every draft **among batches with multiple openings**, yet at mean steps 7.4 and 6.4 when openings agree. Group membership depends on the output itself. Appendix B’s near-identity of shared openings and shared answers comes from **Prefix** drafts. Combining these observations cannot establish which Det batches benefit most from earlier commitment. Forcing the opening from last to first adds 0.37 and 0.55 raw answers overall. To learn who benefits, define groups using a separate reference run or prompt-level features.

The autoregressive comparisons also limit the claim. Dream under Det exceeds its Qwen initializer by 0.14 matched answers at *T* = 0.6, although Qwen always writes the first token first (Appendix G.3). Order can explain a loss within a model without explaining differences across models. The paper should make that distinction as early as the introduction.

Three experiments need separate interpretations.

| Experiment | What changes | Defensible inference |
|---|---|---|
| Natural pairs in §3.2 | Broaden one token’s sampling distribution | With passages, the best place to broaden follows the answer set at matched counts. |
| CoverageQA replay in §3.3 | Change when the opening is drawn and shown, holding the remaining schedule fixed | The timing and visibility contrasts both affect repetition. Their sizes depend on each other. |
| Natural pairs in Table A3 | Force token 1 or the branch token *b* early or late | The **relative cost in raw coverage** shifts across question types. The corresponding matched interaction remains unresolved. |

In A3, even on shared-opening questions, delaying token 1 costs 0.24 answers against 0.13 for delaying *b*. The combined contrast is +0.219 [0.113, 0.325] raw answers per pair. Applying the same contrast to accuracy gives about +5.97 pp. Use a common minimum correct count across the four position-by-time conditions within each question and seed. Keep ties below two, average seeds, and bootstrap intact question pairs. Explain that delaying *b* also fixes the preceding prefix. If the records are unavailable or the interval is wide, retain A3 as evidence about total coverage.

In §5.3, use “more leaf pairs diverge at the later reference word.” Only 29% and 32% do so, versus about 8% and 7% at that word on the partners. Most still split at word one (61% and 57%). Define the word-based calculation in A4 separately from the token-based diagnostic and explain how the required phrase is handled.

### 2. Show when matched coverage can detect repetition

*§§3.1, 5.1–5.2, Eq. 9, Appendix D · R1, R4, R5, A, W*

For each pair of batches, matched coverage averages the distinct count in a random subset of equally many correct drafts from each. The smaller correct count sets the subset size *m*. Every comparison ties when *m* is zero or one. An average near zero can therefore mean few informative comparisons, similar repetition on those comparisons, or both.

R1’s statistical concern is valid. When two arms share randomness, the smaller count can carry information about answer identity. Summing the probabilities in R1’s example gives a matched difference of −0.05420816 at eight drafts despite identical marginal answer distributions. The example establishes sensitivity to pairing. Its magnitude says nothing about the bias in this paper. Appendix D already averages all seed pairs for the main decoder comparisons and uses identical seeds for the position and timing interventions.

**New exploratory check on the archived CoverageQA replay.** I rescored 12,160 drafts across 95 questions, two seeds, four conditions and two models. The original same-seed results agree with the [saved replay summary](../../experiments/reach_dev/acl2027_revision/replay_summary.json). I then compared each arm with the other arm’s opposite seed on the same question, in both directions. Positive values favor early, visible openings.

| Contrast | Model | Same seeds | Crossed seeds [95% interval] | Crossed pairs with *m* ≥ 2 |
|---|---|---:|---:|---:|
| Early vs late, both visible | LLaDA | +0.190 | +0.181 [0.073, 0.299] | 121/190 |
| Early vs late, both visible | Dream | +0.178 | +0.171 [0.050, 0.297] | 132/190 |
| Visible vs hidden, both drawn early | LLaDA | +0.109 | +0.119 [0.057, 0.189] | 112/190 |
| Visible vs hidden, both drawn early | Dream | +0.140 | +0.130 [0.060, 0.204] | 98/190 |

**The main replay result survives this change in pairing.** Two qualifications matter. When eligible comparisons use exactly two correct draws and all other comparisons remain ties, the crossed-seed timing effect is +0.074 [0.024, 0.125] on LLaDA and +0.039 [−0.001, 0.079] on Dream. Restricting the ordinary crossed-seed analysis to 47 non-country questions gives +0.165 [0.035, 0.310] and +0.012 [−0.067, 0.093]. Dream’s result is less secure under these restrictions. These exploratory subsets do not establish a difference between models or topics.

The [existing four-condition analysis](../../experiments/reach_dev/acl2027_revision/check_replay.py) also answers R1’s interaction question. At one common count across the four same-seed arms, the early-draw benefit is larger when visible by +0.095 [0.034, 0.163] and +0.093 [0.033, 0.156]. Only 108/190 and 97/190 batches are informative. Present these as interacting effects. Adding the two pairwise estimates would overstate what the design attributes to TWIG.

Move the accuracy sentence next to the replay. Late minus early, both visible, is +1.18 [−4.54, 6.78] and +3.68 [0.59, 6.91] pp. Round the first to +1.2 pp and identify Dream as the clearest evidence that higher accuracy can accompany greater repetition.

### 3. Separate tree search, temperature and verification

*§§4–5, Tables 2, 4, 5, A13, A16 · all seven assessments*

Prefix already recovers 52% and 59% of TWIG’s raw gain over Det on CoverageQA and 46% and 58% on QAMPARI. Prefix samples at *T* = 0.6, while TWIG explores at *T* = 1. The remainder includes the effects of temperature, search, completion filtering and reweighting. The 22 baseline variants on CoverageQA help assess robustness but cannot resolve this attribution on either dataset. Table A16 also shows that some hotter baselines approach TWIG at matched counts.

**What the manuscript already shows.** Table 4 reports TWIG minus each comparator, averaged across the two main models. Positive matched differences mean fewer repeats for TWIG at the matched count.

| Dataset | Comparator | Accuracy (pp) | Raw coverage | Matched coverage [95% interval] |
|---|---|---:|---:|---:|
| QAMPARI | Det | +1.05 | +0.152 | +0.027 [0.015, 0.040] |
| QAMPARI | EGI | +5.37 | +0.111 | +0.002 [−0.004, 0.008] |
| CoverageQA | Det | +11.67 | +0.898 | +0.481 [0.362, 0.608] |
| CoverageQA | EGI | +16.55 | +0.105 | −0.149 [−0.217, −0.084] |

The last row should shape the abstract. EGI repeats less among correct draws, and at 40 drafts it also leads in raw coverage on both models. On QAMPARI, the small matched difference against EGI leaves the conditional difference unresolved. On LLaDA, TWIG’s raw advantage over TLC is +0.029 [−0.004, 0.063], with adjusted *p* = 0.10, and TLC has higher Pass@8.

**What the project records add.** These figures come from the [unified results, §§4–5](../../experiments/reach_dev/pool/next/unified/results/KET_QUA.md). They are paired, two-model averages. The manuscript includes the sampled-answer means in A13. The other two comparisons and these intervals deserve explicit reporting after checking the final seed manifest.

| TWIG minus comparison method | QAMPARI raw [95% interval] | CoverageQA raw [95% interval] | Matched, QAMPARI / CoverageQA |
|---|---:|---:|---:|
| Sampled answers, no tree | +0.076 [0.053, 0.100] | +0.134 [0.052, 0.218] | +0.004 / +0.056 |
| EGI with an opening check | +0.088 [0.062, 0.116] | −0.052 [−0.158, 0.055] | +0.010 / −0.106 |
| SCOUT, internal predecessor | +0.047 [0.023, 0.072] | −0.145 [−0.247, −0.045] | +0.013 / −0.173 |

These comparisons answer different questions.

- **Sampled answers.** The [implementation](../../experiments/reach_dev/pool/next/unified/arms.py#L37) draws left-to-right paths at *T* = 1 under the same capped nucleus and 112 search reads. It substitutes empirical frequencies for path probabilities and retains checking and continuation. A read can advance a forced span. Dividing 112 by 32 cannot establish the number of candidate answers. Report the actual pool sizes and the number of distinct finished candidates. This control changes both exploration and weighting. Its QAMPARI matched advantage for TWIG is only +0.004 [−0.004, 0.013].
- **Checked EGI.** The [archived variant](../../experiments/reach_dev/pool/position/arms.py#L1) scores tentative completions to guide the initial high-entropy position and reduces the remaining decoding budget. TWIG checks finished leaves with one prompt. Against this stronger EGI variant, TWIG’s CoverageQA accuracy advantage shrinks to +2.08 [−0.34, 4.53] pp and its matched difference is −0.106 [−0.206, −0.012]. Label this control precisely. The requested identical final-answer verifier comparison remains open.
- **SCOUT.** The [scorer](../../experiments/reach_dev/pool/next/final/score.py#L16) calls the earlier `openfirst` method SCOUT. It checks alternatives at token 1. Its CoverageQA result makes the case for asking when deeper branching pays off. The QAMPARI result shows why the answer may depend on the task.

R4 also points out that the average cost of growing the tree in confidence order hides a major difference. On CoverageQA, raw coverage falls by about 0.45 on LLaDA and 0.05 on Dream (A13). The reordered tree finishes at least one answer on just 8/95 LLaDA questions versus 86/95 on Dream. Report both results. The smaller effect occurs on the model where the comparison more cleanly isolates order.

**Most informative new comparison.** On both short-answer sets and both models, compare Prefix at *T* = 1 with and without TWIG’s single-prompt check, and EGI with the same completed-answer check. Match the prefix exploration window, top-*p* = 0.95, applicable token cap, stopping and continuation rules where possible. Describe how candidate frequencies, duplicates, empty pools and unfinished paths are handled. Hold eight delivered drafts fixed, then report a cost-matched comparison or a cost curve that charges for search, checking and continuation. Use the same question sets and comparable development tuning. Report accuracy, Pass@8, raw and matched coverage, eligibility, paired intervals, sequence counts and time.

If only accuracy improves, describe an accuracy benefit. If a matched advantage persists, identify the model, benchmark and cost at which search reduces repetition. If a simpler policy catches up, keep TWIG as a worked application and retain the diagnostic contribution.

### 4. Give the finished-only control a central role

*§§3.4, 4.2, 5.4, Tables 5, A13, A21–A22 · all seven assessments*

The strongest result about verification concerns a trade-off. The floor on unfinished prefixes shifts mass toward completed answers. Ranking the completed answers then changes which valid answers a user sees. Section 5.4 already explains much of this. Put the controlled comparison in one main-text table covering both datasets.

| Dataset | Likelihood over finished leaves, *q*<sub>F</sub> | Checked, same finished leaves | Full TWIG, observed | Expected accuracy change from ranking (pp) |
|---|---:|---:|---:|---:|
| QAMPARI | 0.257 / 0.327 | 0.240 / 0.323 | 0.238 / 0.332 | +0.48 / +0.14 |
| CoverageQA | 1.935 / 2.165 | 1.832 / 2.058 | 1.802 / 2.042 | +4.62 / +5.91 |

The first two coverage columns are expectations on the same finished candidates. The third includes sampling and continuation. A21 excludes one LLaDA QAMPARI question without a finished leaf. Use the first two columns to isolate ranking.

On QAMPARI, neither accuracy interval excludes zero and ranking reduces expected coverage on LLaDA by 0.017 [0.005, 0.030]. Whole-answer likelihood ranks correct over incorrect leaves more often than the check alone (75.6%/83.5% versus 63.5%/74.9%). This is compatible with §3.4, which compares a three-prompt check to **first-token logits on CoverageQA**. On CoverageQA, reweighting the same finished leaves costs about 0.10 raw answers per model and 0.148/0.214 matched answers while improving accuracy.

Present finished-only likelihood as a serious alternative when coverage is the goal. Specify the fallback if no finished candidate exists and measure actual cost before promising speed savings. The 31/46 QAMPARI verification sequences in A9 indicate potential savings. The very low success rate of continued unfinished leaves (0.4%/0.3%) is conditional on being unfinished, so comparing it directly to unrestricted Prefix accuracy would confound selection with continuation quality.

### 5. Give each benchmark a clear job

*§§5.1–5.5, Appendices D–G · R1–R5, A, W*

**Closed-book QAMPARI measures first hits particularly well.** First hits account for roughly 48% and 65% of the raw gains over Det. For a batch with *D* distinct correct answers, the probability of seeing at least two is bounded above by the mean of *D* minus Pass@8 expressed as a fraction. From Table 2, TWIG’s upper bounds are about **6.4% and 8.7%**. The actual rates may be lower. Report the fractions with zero, exactly one and at least two distinct correct answers for every main decoder. This also fixes the ambiguity of “at most one” on CoverageQA. Separately report the fraction of paired batches with at least two correct drafts on each side. A batch can have many correct drafts and only one distinct answer.

**CoverageQA measures repetition particularly well, with substantial topic concentration.** Of 95 questions, 48 ask about countries and 46 overlap heavily with development aliases. The higher-overlap group includes 39 country questions and has larger answer sets. Matched gains over Det are +0.78/+0.86 there and +0.12/+0.21 elsewhere. This does not isolate an effect of overlap or show leakage. The requested [47-question non-country comparison](../../experiments/reach_dev/pool/next/unified/results/KET_QUA.md#L503) already exists. The matched differences for TWIG are +0.196 [0.112, 0.288] against Det and −0.058 [−0.130, 0.012] against EGI, averaged over models. These are decoder comparisons, separate from the replay subset above. Add a leave-one-topic-out analysis if making cross-topic claims.

**Infinity-Chat tests a boundary.** On 50 prompts, only 4.8%/17.7% of sampling mass lands on finished leaves. Prefix does most of the work. TWIG adds +0.020 [0.005, 0.034] and +0.009 [−0.017, 0.032] in valid-pair diversity over Prefix. On Dream it also increases broken drafts from 4.8% to 10.3%. More usable pairs explain much of the gain over EGI. Keep this exploratory and distinguish usability, semantic distance, factuality and preference. Describe the stop penalty, prefix priority and inclusion floor from A.2 in the main text. If long-form claims remain central, compare a simple first-16 schedule and ablate the penalty and floor.

**Cost depends on the number and length of drafts.** Table A8 times eight drafts on development prompts. TWIG uses 148/168 versus 256 sequence evaluations for short answers and takes 4.09/4.22 seconds versus EGI’s 2.22/2.15 for long ones. Table A9 breaks down work on different evaluation sets. Keep those populations distinct and acknowledge implementation-specific savings. Measure one- and two-draft latency only if claiming a speed advantage at those budgets.

## Reporting and reproducibility

**Resolve before submission.** These items affect how readers interpret the comparisons. They are separate from the question of whether the proposed mechanism exists.

1. **Disclose the evaluation history.** The [internal plan](../../experiments/reach_dev/pool/next/unified/PREREG.md) records earlier access to partial predecessor results on the evaluation sets and says the change was chosen on development data. State the chronology, frozen choices and previously viewed results. The [results report](../../experiments/reach_dev/pool/next/unified/results/KET_QUA.md#L5) records three missed targets. LLaDA QAMPARI mean accuracy fell 1.30 pp versus Det, CoverageQA raw coverage did not clear all planned comparators, and mean Infinity-Chat diversity fell short of SCOUT. Distinguish point-estimate targets from statistical conclusions.
2. **Reconcile seeds and exceptions.** The archived QAMPARI TCT, TAPS and EOSER rows differ from Table 2. The [follow-up plan](../../experiments/reach_dev/pool/next/rate/plan.py) adds seed 1010, but the final merge needs verification. Align the LLaDA Base comparison in G.2 with A18/A20 or label the different seed sets. Identify the settings behind the 15 undecodable Dream runs in A16 (9 Det, 4 EGI, 2 TLC), explain the handling of failures, and document the greedy SRD change from 64/95 to 62/95. The records reviewed here do not establish the causes.
3. **Make selection and scoring reproducible.** Supply pilot exclusions, evaluation IDs, the 201 pairings, passage order, scoring code and the four QAMPARI exclusions. The [selection code](../../experiments/reach_dev/pool/next/rift/dataset.py#L9) filters previously used IDs and normalized question text. Verify the excluded rows against the original test file. Retain A7’s whole-text sensitivity check for the athlete surname rule. Add an artifact availability statement, run instructions, licenses, total compute and applicable [Responsible NLP disclosures](https://aclrollingreview.org/responsibleNLPresearch/).
4. **Align the algorithm and the code.** Algorithm A1 should cap its last batch at the remaining reads and terminate a forced run immediately on a stop. The [tree implementation](../../experiments/reach_dev/pool/next/open/leaves.py#L31) already handles both. Explain the left-to-right search and the parallel predictions used to skip forced spans. State the temperature where the tree probabilities are introduced.

**Clarifications and optional extensions**

- **Path probabilities (R1, R3, R4, W).** Proposition 1 describes a locally normalized reference sampler. The implemented method uses raw path probabilities, filters text and reweights leaves. For a fixed path, raw probability equals locally normalized probability times the product of retained masses along it. W’s concern about attenuation is plausible, but a 0.95 nucleus can retain **more** than 95%, and the 64-token cap can leave less. A fixed 5% loss per token is unjustified. Compare the two weightings on identical trees by depth if retained masses are available. The proposition can move to the appendix.
- **Mechanism (R1, R3, R4).** Inspect stops, padding and lexical suffixes before the late opening to distinguish length constraints from lexical context. The [replay code](../../experiments/reach_dev/pool/scout_batch/timing.py#L32) uses separate random streams for the donor, opening and replay. Reassigning late openings across traces would test a different dependence. For passage experiments the seed also sets [passage order](../../experiments/reach_dev/pool/next/final/arms.py#L25). Hold that order fixed when varying sampling noise.
- **Novelty (§2).** Explain the increment over delayed-choice, fork-entropy and sampled-token filtering work by Ni, Wu, Olausson, Jeon and Che. Contrast EGI’s high-entropy initialization with exploring multiple prefixes without an oracle. If space allows, discuss PRISM, Fork-dLLM and IMH. [SimpleStrat](https://arxiv.org/html/2410.09038v1) samples a prompt stratum, so distinguish it by its use of prompting. R4’s bibliographic concern is resolvable. The [workshop program](https://7amin.github.io/diffulm-neurips2026/papers.html) lists Wu et al. as poster 57 and links to [OpenReview](https://openreview.net/forum?id=Q5AwXXhKqR).
- **Presentation and ethics.** Keep Figure 2 and Table 4 prominent. Move secondary Table 3 rows and long-form columns to the appendix to make room for Prefix, the A13 control and finished-only results. Label SRD’s zero diversity as identical greedy drafts. Explain how A9 totals are rounded. Preserve the warning that verification can favor familiar entities. A thresholded check, frequency analysis, additional reasoning tasks or sampling without replacement would address follow-up questions. None is essential to the bounded diagnostic claim.

## Recommended revision order

**First, revise with existing evidence.** Put a replay estimate in the abstract. Bring the EGI reversal and finished-only comparison into the main results. Add the paired A13 intervals, non-country breakdown, checked comparators and evaluation history after reconciling their provenance. Report the shared-count interaction and the seed sensitivity separately.

**Next, recover the batch-level records.** Measure the frequency of multiple distinct answers, matched eligibility and the A3 timing contrast. The aggregate tables cannot reconstruct these quantities. Preserve the raw timing claim if the records cannot support a matched one.

**Then spend new inference on the most discriminating comparison.** Run temperature-matched Prefix and the same-verifier controls before expanding to more benchmarks. The strongest focused extension, if needed, is a set of accessible, later-diverging answers across more topics.

### Suggested wording for the abstract

> With model weights fixed, we find that the benefit of broader sampling follows the point where valid answers diverge when passages make those answers accessible. In a fixed-schedule CoverageQA replay, drawing the opening late reduced distinct correct answers at matched counts by 0.19 on LLaDA and 0.18 on Dream, even when the remaining positions could see the opening. On Dream, accuracy rose by 3.7 percentage points. Our prefix-tree decoder improves coverage over confidence order. Much of its closed-book QAMPARI gain comes from finding a first correct answer. On CoverageQA, checking completed candidates improves accuracy but concentrates probability on fewer correct answers.

## Source record and verification limits

The latest folder contains six Markdown files, a PDF and a Word report. R1’s PDF and Markdown cover the same assessment, with complementary details. A is an author-side reassessment with prior exposure to the project. R2 and R3 share substantial wording. The table records each distinct assessment once, without assuming independent reviewers. Earlier rounds concern earlier drafts and were excluded.

| Source | Overall | Soundness | Excitement | Confidence | Distinctive emphasis |
|---|---:|---:|---:|---:|---|
| R1 [text](reivew1.md) · [PDF](ACL2027_Theme_Track_Review1.pdf) | 3.5 | 3.5 | 4 | 4 | Shared randomness, interaction and second answers |
| [R2](review2.md) | 4 | 4 | 4 | 4 | Diagnostic value, checker costs and autoregressive comparisons |
| [R3](review3.md) | 3.5 | 3.5 | 4 | 4 | Search budget, continuation and early length commitment |
| [R4](review4.md) | 3 | 3 | 3 | 4 | Scope of the title, clean test of order and topic dependence |
| [R5](reivew5.md) | 3.5 | 4 | 3.5 | 3 | Finished-only alternative and informative denominators |
| [W · Word report](ACL%202027%20Review_%20Answer%20Collapse.docx) | 3.5 | 3.5 | 4 | 4 | Path normalization, compute and run accounting |
| [A · reassessment](acl_reassessment.md) | 4 | 3.5 | 4 | 4 | Archived controls, natural timing and evaluation history |

I checked the current manuscript, relevant appendix tables, local protocols, implementation details and aggregate reports. The replay check used stored outputs. I did not run model inference, reconstruct the final unified per-question export or audit the full bibliography. The new checks are retrospective and conditional on two seeds. The question bootstrap does not capture uncertainty over new model families or topic mixtures.

<details>
<summary>Reproduce the CoverageQA sensitivity checks from the repository root</summary>

The [local audit helper](../../experiments/reach_dev/acl2027_revision/check_replay.py) validates the 380 model–question–seed records, opening and hidden suffix consistency, and labels against the frozen scorer. The code below averages both pairings within each question before taking 20,000 paired bootstrap resamples with RNG seed 0. Intervals are unadjusted percentiles. Crossed seeds change the scoring pairs, leaving the generated replay trajectories intact. This check covers the two pairwise contrasts, while the common-count interaction uses the original same-seed design.

```python
import json
from pathlib import Path
import numpy as np
from experiments.reach_dev.acl2027_revision.check_replay import (
    ARMS, MODELS, SEEDS, rarefy, read_archive, summarize
)

ids, cells = read_archive()
assert SEEDS == (1201, 1301)
assert ARMS == ("early_visible", "late_visible", "early_hidden", "late_hidden")
gold = Path("data/frozen/coverageqa.jsonl").read_text().splitlines()
category = {r["id"]: r["category"] for r in map(json.loads, gold)}

def interval(values):
    x = np.asarray(values).reshape(-1, 2).mean(axis=1)
    indices = np.random.default_rng(0).integers(len(x), size=(20000, len(x)))
    return np.r_[x.mean(), np.quantile(x[indices].mean(1), [.025, .975])].round(5)

for model in MODELS:
    print(model, summarize(ids, cells, model)["common_four"])
    print("Late minus early accuracy in pp", interval([
        12.5 * (len(cells[model, q, s][1]) - len(cells[model, q, s][0]))
        for q in ids for s in SEEDS
    ]))
    for arm in (1, 2):
        for questions in (ids, [q for q in ids if category[q] != "country"]):
            for crossed in (False, True):
                rows = []
                for q in questions:
                    for j, s in enumerate(SEEDS):
                        other = SEEDS[1-j] if crossed else s
                        a = cells[model, q, s][0]
                        b = cells[model, q, other][arm]
                        m = min(len(a), len(b))
                        k = min(m, 2)
                        rows.append((m >= 2, rarefy(a,m) - rarefy(b,m),
                                     rarefy(a,k) - rarefy(b,k)))
                eligible, matched, capped = zip(*rows)
                print(ARMS[arm], len(questions), crossed, sum(eligible),
                      interval(matched), interval(capped))
```

</details>

This private synthesis used Codex and the peer-review checklist from Kassis, T., Agarwal, V., He, Y., Patel, D., and Brueckner, A. M. (2026), [Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065). The authors remain responsible for verifying any results or text used in the paper.
