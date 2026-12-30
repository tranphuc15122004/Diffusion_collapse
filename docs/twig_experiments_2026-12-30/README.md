# Too Late to Branch · TWIG experiment handoff

**Protocol v3 · 30 December 2026 · Reference implementation `a5439cb` · Revises handoff `2186c9e`**

**Start with the practical question.** For eight drafts, does full TWIG deliver more distinct correct answers than ordinary Prefix with warmer token sampling? Then use separate comparisons to measure the contributions of verification, resampling and search. Keep both primary comparisons unchanged even if a simpler sampler wins.

**Ready now.** Run the [CPU preflight and replay audit](03_runbook.md#preflight-available-now). The inference adapter and offline comparison suite still need implementation. Recover or reconstruct the final TWIG and QAMPARI inputs before claiming complete paired results.

## Where to start

| Responsibility | Read | Hand over |
|---|---|---|
| Both authors | This page and [protocol.json](protocol.json) | Agree on the paired comparisons, version the protocol and record its digest before generating test outputs. |
| Data and inference | [01 · Implementation](01_implementation.md) | Audited manifest, original text pools, warm drafts and check scores. |
| Evaluation | [02 · Analysis](02_analysis.md) | Tested scorer, diagnostic contrasts, three robustness checks and paired intervals. CPU work can start with fixtures and archived replay. |
| Execution and review | [03 · Runbook](03_runbook.md) | Smoke results, measured costs, final tables, missing-block log and decisions. |

Use this directory as the reference for the TWIG follow-up. The earlier algorithm proposals are outside this round. All paths in commands start at the repository root. The JSON describes experimental settings. The accompanying documents define how to implement and validate them. If they disagree, resolve and record the change before test inference.

## Campaign

**One new generator on the test sets.** Reuse the existing B200 workers and check each saved proposal pool once. Run the 12-position variant on development prompts only. The budget below excludes missing comparator replications.

| Stage | Work | Compute |
|---|---|---|
| 1 | Check package hashes, reconcile seeds and score the archived replay | CPU |
| 2 | Verify Prefix sampling, including the first 12 positions on each checkpoint | Development GPU smoke test |
| 3 | Time TWIG, Prefix, warm Prefix and checked warm Prefix | 392 batches including warmups |
| 4 | Generate warm Prefix and verify its outputs, then check available EGI and original Prefix texts | 2,934 generation batches plus up to 70,416 verifier rows |
| 5 | Score paired contrasts, larger pools, finished leaves, stop positions, alternative decoders, failures and robustness | CPU on saved records |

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

## What the controls can explain

| Question | Evidence to show alongside the primary results |
|---|---|
| What happens without a verifier? | Compare likelihood over completed TWIG leaves (`q_F`) and archived `nocheck` separately against warm Prefix. These use different candidate supports. |
| What happens with the same check? | Compare full TWIG against checked warm Prefix, EGI and original Prefix. Include `no_tree` at the same search-row budget. |
| Does the check itself concentrate answers? | Hold finished leaves fixed and compare likelihood, full odds and a one-sided penalty. On sampled pools compare checked with neutral resampling. |
| Is the result driven by sampling a small pool repeatedly? | Compare uniform, weighted and top-eight selection without replacement from sixteen occurrences. Charge for all sixteen proposals. |

These are secondary comparisons. [The analysis plan](02_analysis.md) defines their limits and pairing rules. A matched correct count controls the number of correct drafts. It cannot equalize candidate support, completion filtering or compute.

## When to stop

- [ ] Confirm split, seed, model and prompt provenance. Resolve or isolate inconsistent historical baselines.
- [ ] Run both primary comparisons and the final-answer controls for each verified block. Record coverage gaps explicitly.
- [ ] Complete the diagnostic and robustness analyses where inputs permit. Retain negative and inconclusive results.
- [ ] Reproduce the results from saved records, include cost and have the second author check the primary estimates.
- [ ] Mark each primary question supported, favors warm Prefix, unresolved or unavailable. A missing block leaves the corresponding question open.

Reserve a fresh set of later-diverging pairs for a separate decision only if the 201-pair analysis is inconclusive and a broader causal claim is essential. There is no automatic follow-up run.
