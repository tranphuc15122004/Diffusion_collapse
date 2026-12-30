# Too Late to Branch · TWIG experiment handoff

**30 December 2026 · Design for implementation · Reference code `a5439cb`**

The central question from the reviews is how much of TWIG’s gain survives a warmer, simpler sampler with access to the same verifier. A separate question is whether extra correct answers reflect fewer repeats or more first hits. Keep TWIG frozen. This round covers experiments only.

**Status.** The protocol and tasks are specified. The new runner, tests and results are pending. The [preflight](03_runbook.md#preflight-available-now) works in a checkout without GPU access. Final per-question TWIG and QAMPARI packages still need recovery or verified reconstruction.

## Where to start

| Responsibility | Read | Hand over |
|---|---|---|
| Both authors | This page and [protocol.json](protocol.json) | Agree on the paired comparisons, version the protocol and record its digest before generating test outputs. |
| Data and inference | [01 · Implementation](01_implementation.md) | Audited manifest, original text pools, warm drafts and check scores. |
| Evaluation | [02 · Analysis](02_analysis.md) | Tested scorer, diagnostic contrasts, three robustness checks and paired intervals. CPU work can start with fixtures and archived replay. |
| Execution and review | [03 · Runbook](03_runbook.md) | Smoke results, measured costs, final tables, missing-block log and decisions. |

Use this directory as the reference for the TWIG follow-up. The earlier algorithm proposals are outside this round. All paths in commands start at the repository root. The JSON describes experimental settings. The accompanying documents define how to implement and validate them. If they disagree, resolve and record the change before test inference.

## Campaign

**Run one new generator.** Save its eight outputs per question and seed, then check those exact outputs. Reuse existing EGI and original Prefix texts for the same verification experiment where available. This answers the most frequent review request without three independent generation sweeps.

| Order | Study | What it resolves | Additional model work |
|---|---|---|---|
| 0 | Reconcile source runs and eligibility | Which comparisons can be paired and reproduced? | None |
| 1 | Prefix at *T* = 1 vs original Prefix and TWIG | Does warmer token sampling close the gap? | 2,934 eight-draft batches |
| 2 | Same final-answer check on warm Prefix, EGI and original Prefix | How much do verification and resampling each change the outcome? | Check saved strings only if available |
| 3 | First hits, matched counts, timing and finished leaves | Does coverage reflect more alternatives? Does timing follow the branch? | CPU analysis of saved rows, in parallel with 1–2 |
| 4 | Cost and final comparison | What does each result cost at eight outputs? | Small development timing run |
| 5 | Topic, seed and whole-answer checks | How sensitive are the conclusions to the sample and scoring rule? | CPU only |

**Minimum useful study.** Complete the original-vs-warm Prefix and TWIG comparisons on both sets, including warm Prefix with the final-answer check and its neutral resampling control. Prioritize EGI next, then checking original Prefix. Do all three checks when texts are available. Decide availability before reading any new test metrics. Report missing comparisons.

**Stop after this campaign.** No additional models, broader temperature sweep, new decoding algorithm, open-ended extension or extra benchmarks. Existing A13 and A21 address more of the mechanism than an unrelated benchmark would.

## Fixed evaluation grid

| Set | Unique questions | Seeds per model | Batches, both models | Generated drafts |
|---|---:|---|---:|---:|
| `q` · QAMPARI composition/intersection, closed book | 496 | 909, 1010 | 1,984 | 15,872 |
| `covtest` · CoverageQA evaluation | 95 | 404, 505, 606, 707, 808 | 950 | 7,600 |
| **Total per new generator** | **591** | | **2,934** | **23,472** |

Use LLaDA-8B-Instruct and Dream-v0-Instruct-7B at the revisions in [b200_plan.py](../../experiments/reach_dev/pool/lfcode/b200_plan.py), BF16, original chat templates, original instructions, 64 cells, 32 steps, *K* = 8. Preserve the stored question order for comparisons and the generator’s per-question seed mapping. Both sets have already been examined. Freeze the new contrasts before generating outputs and call them **follow-ups on previously seen sets**. Preserve the [original criteria and their outcomes](../../experiments/reach_dev/pool/next/unified/PREREG.md).

## Primary questions and decision rules

Use two prespecified pooled contrasts, both **TWIG minus direct Prefix at T = 1**.

| Contrast | Estimand | Interpretation if supported |
|---|---|---|
| QAMPARI, main practical outcome | Mean distinct correct answers at eight drafts, raw ΔD | TWIG delivers more distinct correct answers per request than warm Prefix. Decompose whether these are first hits. |
| CoverageQA, main repetition outcome | Mean difference in rarefied distinct answers at matched correct counts | TWIG reduces repetition against warm Prefix on this evaluation mix. |

For each, report paired 95% intervals and Bonferroni-adjusted **97.5% two-sided intervals** for this family of two. Use the latter for the two headline decisions. A lower bound above zero supports the scoped pooled effect. An upper bound below zero favors Prefix. An interval containing zero leaves the difference unresolved. Require both model estimates to point the same way for a cross-model summary, and show each model’s interval. Retain the family size if one contrast is unavailable. All remaining analyses are secondary, with descriptive 95% intervals. No equivalence claims from null results.

- If warm Prefix recovers the raw gain and the matched contrast is uncertain, emphasize the scheduling experiments and report how much the simple policy recovers in absolute units.
- If TWIG improves only accuracy or first hits, restrict the practical claim accordingly. If verification increases accuracy and reduces distinct answers, report both effects.
- If TWIG also beats checked baselines, qualify by candidate budget, model and metric. The strongest evidence about enumeration comes from triangulating these results with A13. A pure tree effect remains unidentified because candidate weighting and generation differ.
- A claim of efficiency requires measured costs at a comparable outcome. No new tests or per-dataset choice of the default decoder after inspecting results.


## When to stop

- [ ] Confirm split, seed, model and prompt provenance. Resolve or isolate inconsistent historical baselines.
- [ ] Run both primary comparisons and the final-answer controls for each verified block. Record coverage gaps explicitly.
- [ ] Complete the diagnostic and robustness analyses where inputs permit. Retain negative and inconclusive results.
- [ ] Reproduce the results from saved records, include cost and have the second author check the primary estimates.
- [ ] Mark each primary question supported, favors warm Prefix, unresolved or unavailable. A missing block leaves the corresponding question open.

Reserve a fresh set of later-diverging pairs for a separate decision only if the 201-pair analysis is inconclusive and a broader causal claim is essential. There is no automatic follow-up run.
