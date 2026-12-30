# 02 · Scoring and robustness checks

[Study design](README.md) · [Input contract](01_implementation.md#data-contract-between-tasks) · [Protocol](protocol.json) · [Runbook](03_runbook.md)

Work under `experiments/reach_dev/acl2027_revision/`. Implement the scoring path separately from inference. Begin with small deterministic tests. Use the same persisted model outputs for every sensitivity check.

## Comparisons to report

Positive differences favor the left side for accuracy and coverage. In the table, Prefix means the original `lead` arm at T = 0.6 and warm Prefix means `prefix_t1`.

| Left minus right | What it measures | Pairing |
|---|---|---|
| TWIG − direct warm Prefix | Remaining gap in raw D on QAMPARI and matched D on CoverageQA, the two primary outcomes | Every seed pair within question and model |
| Direct warm Prefix − direct Prefix | Effect of temperature under the Prefix policy | Every seed pair |
| Neutral − direct, checked − neutral, checked − direct | Resampling, ranking and combined effects, for each proposal source | Identical candidate pool |
| TWIG − checked warm Prefix, checked EGI and checked Prefix separately | Gap after giving each alternative the same final check | Every seed pair |
| `q_F` − warm Prefix and `nocheck` − warm Prefix | Unchecked alternatives with different completion rules or opening distributions | For `q_F`, one fixed tree versus each seed on eligible IDs. For `nocheck`, all common-grid seed combinations. |
| TWIG − `no_tree` | Both use the verifier and 112 search rows. Exploration and weighting differ. | Every seed pair on the same questions |
| Checked − likelihood only on identical finished leaves | Effect of ranking, conditional on completion | One paired tree per model and question |
| TWIG − each archived alternative | Context for attribution and practical value | Every available complete comparison block |

Report both models separately. For the pooled result average within model and then equally across the two models within question, keeping identical IDs. A one-model result cannot stand in for a missing pooled result. The [decision rules](README.md#primary-questions-and-decision-rules) apply only to the two primary outcomes.

## Task 4 — Score each contrast and recover the diagnostic evidence

**Role** — Separate first hits from additional alternatives, and distinguish timing, search and ranking effects.

1. In `tests/test_controls.py` check the equations below against exhaustive enumeration for a two-candidate pool, including one incorrect answer. Include all wrong, all identical, different names for one answer, group ID zero, disjoint seed sets, equal arms and shuffled question order.
2. In `analysis.py` expose one evaluation function for in-memory records and saved rows. Use [Gold, unlike and Cell.same](../../experiments/reach_dev/pool/next/final/score.py). A group is correct if its ID is not `None`. For each arm give accuracy, Pass@8, raw distinct correct count D, recall, P(D=0), P(D=1), P(D≥2) and mean excess beyond the first. Show the additive decomposition **mean D = Pass@8 + mean max(D−1, 0)**. Report paired changes in each part in consistent units.
3. For direct batches use observed counts and rarefaction without replacement as defined below. For pools resampled independently with replacement sum occurrence probabilities for each correct group into masses r. Incorrect outcomes retain their mass. The following reference returns the distribution of the number correct, expected distinct counts for each number correct, and raw outcome probabilities.

```python
from math import comb

def pool_summary(r, k=8):
    a = min(1., sum(r))
    pn = [comb(k, n) * a**n * (1-a)**(k-n) for n in range(k+1)]
    distinct = [sum(1-(1-x/a)**m for x in r) if a else 0.
                for m in range(k+1)]
    d = sum(1-(1-x)**k for x in r)
    zero = (1-a)**k
    one = sum((1-a+x)**k-zero for x in r)
    return pn, distinct, d, zero, one, 1-zero-one
```

Validate probability inputs first. Integrate over each pair of correct counts using the product of their probabilities, with point masses for observed batches. At each pair use the smaller count m on both sides. When m < 2 keep the zero difference. Report the fraction with m ≥ 2, the conditional difference there, and a sensitivity fixing m to 2 there. For a comparison of laws on one pool, condition on that same pool. For different decoders average over every seed combination. Matched differences are comparator-specific.

4. Recover the diagnostic comparisons below from verified records.

| Analysis | Computation and validation | Scope |
|---|---|---|
| Timing on natural pairs, A3 | Expect 201 pairs × 2 members × 2 models × 2 seeds × 6 arms = 9,648 rows. Within question, model and seed use a common m over early/late × token 1/branch b. Confirm passage order and the fixed preceding prefix for b. | Let L be early minus late. Estimate [L(shared,b) − L(partner,b)] + [L(partner,1) − L(shared,1)]. Reproduce +0.219 raw, then report matched, accuracy and eligibility. Average seeds 1201 and 1301 without crossing them since passages move. Bootstrap intact pairs. If missing, keep the raw interpretation only. |
| CoverageQA replay | Reproduce the four-condition common-count interaction and the existing crossed-seed and fixed-two checks. Include all 95 questions and the exploratory subset of 47 non-country questions. | Keep same-seed timing primary for this intervention. Report model dependence, including weak Dream sensitivity results. |
| Finished leaves, A21 | On identical finished leaves compare softmax(log path weight) with softmax(log path weight + clipped check). Use `finished` triples, allowing for archived log weights rounded to four decimals. | Reproduce both laws before adding the one-sided check. Report the one LLaDA QAMPARI question without finished leaves separately. Give observed full TWIG alongside, without attributing continuation to ranking. |
| Search, A13 | Compare TWIG with `no_tree`, SCOUT, opening-checked EGI, Det and TLC on available blocks. Report recorded leaf counts, distinct finished candidates, completion rates, and rows spent. | Explain which quantities are unavailable after aggregation. For confidence-order search show both models separately, especially the 8/95 vs 86/95 finish rates. |

5. In the offline evaluator, resample intact question IDs with paired arms and both models kept together. Use 10,000 percentile replicates with NumPy default_rng(0), 20,000 for replay. Save per-question differences, eligibility denominators and interval endpoints. Confirm that averaging raw differences reproduces the difference of means and that eligibility times the conditional matched difference recovers the unconditional matched difference. Mark a zero-denominator conditional estimate unavailable.

**Acceptance** — `python3 -m pytest experiments/reach_dev/acl2027_revision/tests/test_controls.py -q` passes. On archived direct batches recover `Cell.same` within numerical tolerance. The two evaluation entry points give the same numbers. Report discrepancies before interpreting any new contrasts.

## Selection without replacement

The eight-proposal direct, neutral and checked results stay in the main comparison. The following secondary analysis asks whether a larger proposal pool can avoid resampling the same draft. Reuse saved verifier scores. No GPU calls are needed.

1. For each CoverageQA question, model and proposal source, concatenate two complete eight-draft batches in ascending seed order. Evaluate all ten unordered pairs from five seeds. Also report the average over just (404, 505) and (606, 707) as a disjoint-pair sensitivity. Do not count pairs as new questions.
2. Select eight **occurrences** from the same sixteen by three rules. Uniform selection samples each eight-subset equally. Weighted selection draws successively with probability proportional to `exp(s)` among remaining indices. Top-eight sorts by decreasing clipped score, then ascending seed and draft index. Removing one draft still permits another occurrence of the same answer. Never deduplicate by reference label.
3. Compute direct metrics on each selected batch. Uniform expectations can be enumerated over 12,870 subsets. For weighted draws use 2,048 replicates per pool. A vectorized implementation takes the eight largest values of `s + Gumbel(0, 1)` for each replicate. Reuse the same noise with zero scores for a paired uniform check. Derive a reproducible stream from seed 0 and the stable pool key using SHA-256, independent of worker order. Report Monte Carlo error separately from question uncertainty. Top-eight is deterministic.
4. Average replicates, then seed pairs within question. Bootstrap questions with both policies together. For matched comparisons use observed selected batches and rarefaction. The independent-draw formula above does not apply within a without-replacement sample. Compare the three selectors to one another at M = 16 and show the eight-proposal results alongside with their own costs.
5. Test the all-equal case against uniform selection, eight unique indices, tied scores, duplicate texts, invalid occurrences and deterministic restoration. With sixteen distinct correct proposals all three selectors must deliver D = 8. Write `selection16.csv` with the selector, pool size, seed view, cost basis and standard metrics.

## Reconstruction details

**Observed batches.** For n correct drafts grouped into counts c, the expected number of distinct correct groups in a subset of size m is the sum over groups of `1 − comb(n − c, m) / comb(n, m)`. Return zero for m = 0. Use m ≤ n. For (A, A, B) vs (C, C) at m = 2, the expected difference is 2/3. Use Pass@8 as a fraction in the decomposition. State accuracy changes in percentage points. Compute the eligibility-conditioned estimate as the weighted sum of eligible differences divided by the weighted eligible fraction. Redo both numerator and denominator inside each bootstrap.

**Natural timing.** Follow [timing arms](../../experiments/reach_dev/pool/next/final/arms.py) and [original contrasts](../../experiments/reach_dev/pool/next/final/score.py). Group by `gold["pairs"][id]["pair"]`. The `late` flag identifies the shared-opening member. Verify the same branch index b within each pair and model, identical tokens before b across b arms, and agreement of the target draw in early and hidden. The hidden arms support validation and stay outside the four-arm minimum. Test sign reversal when swapping pair members. Retain all pairs with m < 2 as ties for that member’s contrast.

**CoverageQA replay.** Start from [the working audit](../../experiments/reach_dev/acl2027_revision/check_replay.py). Reuse its validated batches for the additional crossed-seed and fixed-two views. The helper reads member `ket_qua_1card/cells.jsonl` from the [archive](../../experiments/reach_dev/pool/scout_run/ket_qua_1card_2026-12-29/ket_qua_1card.tar.gz). Select `timing_grid` rows with `data == "T"`. Require all 380 unique (model, ID, seed) keys, four conditions per key and eight drafts per condition. Recompute groups from texts and compare them with the stored labels. In protocol order EV, LV, EH, LH, check equal openings for EV/EH and LV/LH, plus equal suffixes for EH/LH. For the interaction use (EV − LV) − (EH − LH) at a shared four-way minimum. Reproduction anchors to three decimals are +0.095 and +0.093, with 108/190 and 97/190 eligible, in LLaDA/Dream order. For pairwise timing (EV − LV) and visibility (EV − EH), compare same seeds and the two opposite-seed directions. Average within question. Replay seeds are independent of the main five-seed CoverageQA design.

**Finished answers.** Read [unified leaves](../../experiments/reach_dev/pool/next/unified/arms.py) once per question and model. Keep all paths and score their strings with the same gold matcher. Sum probabilities of aliases after normalizing over every path, including incorrect paths. Never count the shared tree multiple times as independent data. Compare the two finished-only laws on the same eligible IDs. Report the full TWIG count and the eligible subset separately.

### Ranking on finished leaves

For each finished path let p be the archived path weight and s the verifier log odds clipped to ±6.9. Normalize each column of weights over the same paths. Compute expectations from the group masses. The third rule is exploratory.

| Rule | Unnormalized weight | Purpose |
|---|---|---|
| Likelihood only (`q_F`) | `p` | Unchecked reference |
| Standard | `p * exp(s)` | Original finished-leaf reweighting |
| One-sided | `p * exp(min(s, 0))` | Penalize negative judgments while preserving relative weights among nonnegative judgments |

Contrast each checked rule against `q_F` and one-sided against standard. If all s ≥ 0 the one-sided rule recovers `q_F`. If all s ≤ 0 it recovers standard. On CoverageQA, A21’s standard-minus-likelihood matched differences are −0.148 and −0.214 for LLaDA and Dream. The full TWIG differences of −0.186 and −0.239 also incorporate sampling and continuation. Keep those rows separate.

### Search pool inventory

From the recovered `ket_qua_twig` cells, report recorded `leaves`, number of `finished` entries, distinct finished strings per [the existing key](../../experiments/reach_dev/pool/next/branch.py), fraction with any finished answer, and `cost.tree` and `cost.all` for TWIG and `no_tree`. Report means, medians and ranges across questions. The [sampled-path code](../../experiments/reach_dev/pool/next/unified/arms.py#L37) aggregates repeated paths. Recorded leaves are retained entries after filtering. If original proposal multiplicities are unavailable, mark the pre-filter pool size unknown. Never infer it from 112 reads or treat a fallback entry as a finished path.

### Stop tokens before the late opening

Use the [donor schedule](../../experiments/reach_dev/pool/scout_batch/timing.py) and `conditions.donor.ids` in each replay record. For each draft take the union of positions committed in `schedule[:31]`, excluding step 32. Token 1 has zero-based index 0 and must still be masked. Assert unique positions and exactly 62 committed suffix cells on LLaDA or 61 on Dream. Use the checkpoint-specific stop IDs in the protocol. Keep the original untrimmed 64-token donor rows.

Report the earliest committed stop position, fraction of all drafts with a stop at position 2, fraction where position 2 is committed, and counts of committed stop and non-stop tokens. Distinguish tokens before the earliest stop from padding-like tokens beyond it. Report missing stops explicitly. Relate the batch averages to pre-draw opening entropy and valid mass at step 32, using the [stored trace fields](../../experiments/reach_dev/pool/scout_batch/timing.py#L86). The trace averages drafts, so aggregate at batch level before joining. Use paired question resampling. This describes context associated with late choices. It cannot establish that stops cause collapse.

### Alternative openings and continuation

Read the [archived definitions](../../experiments/reach_dev/pool/lfcode/run_first.py#L16) and [timing controls](../../experiments/reach_dev/pool/lfcode/b200_arms.py#L168). Use the same question IDs and restrict all comparators to the indicated seed set before pairing.

| Comparison | Seeds | Interpretation |
|---|---|---|
| `nocheck` vs. `lead` and warm Prefix | All five | First-token sampling at T = 1 with its own capped table, followed by cooler continuation |
| `beta0` vs. `openfirst` | All five | Set the weight on verifier odds to zero while keeping the opening-table construction and its cost |
| `opendet` vs. `openfirst` | All five | Change the continuation policy after the same opening-table procedure |
| `when1` vs. `det_post` and `lead` | 404 and 505 | Force the first position at step one and compare schedules |

Report accuracy, raw and matched D, eligibility and available costs. Several scheduling features change jointly. None of these contrasts isolates a single continuation penalty or floor.

### Undecodable Dream batches

Join the [failure log](../../experiments/reach_dev/pool/lfcode/night/b200/goc/failed.json) to successful batches by model, dataset, exact arm, seed and ID. Filter Dream CoverageQA to the A16 variants in the protocol. Expect 3 `det_post~t12`, 6 `det_post~t15`, 4 `egi_i30` and 2 `tlc_off32~t15` failures. Exclude unrelated arms. Investigate any overlap with recovered successes before assigning failures.

Reproduce the published available-case means. For the sensitivity, insert eight incorrect drafts for each unresolved failed batch and repeat the same question-level aggregation. For matched coverage these add ties at m = 0. Report denominators, changes in raw D, accuracy, Pass@8 and eligibility, plus any changed comparisons. Keep synthetic failures out of verifier inputs and the primary analyses. The log shows tokenizer decoding errors. It does not identify the offending token IDs.

## Three required sensitivity checks

Include these checks in the same offline evaluator and test suite. Apply each change individually to the eight-proposal contrasts in `sensitivity.contrasts` in the protocol. Reuse the pooled and model-specific scoring pipeline. These are descriptive 95% intervals. Never use these views to select seeds, topics or a matcher.

1. **Leave one topic out.** Map the 95 [test IDs](../../configs/split_manifest.json) to [frozen categories](../../data/frozen/coverageqa.jsonl). Drop each category once from both arms and both models. Verify six exclusions with counts country 48, physic 23, athlete 10, chemical 8, park 4 and instrument 2. Removing country leaves 47. Check that each ID is omitted exactly once. Report the full estimate, each reduced estimate, change and any sign reversal. This measures sensitivity to the observed mix.
2. **Seed stability.** On each dataset restrict both arms and models to one shared seed at a time. Then omit each shared seed in turn and recompute using all combinations of retained seeds for cross-decoder comparisons. Within-pool contrasts stay paired. Expect five singleton views and five four-seed views for CoverageQA. On QAMPARI the two singleton views already cover both omissions. Label these duplicates once. Use the same questions throughout. Report the full estimate and range without treating seeds as independent questions.
3. **Whole-answer matching.** On CoverageQA rerun the scorer on the original texts using [the existing cleaning and normalization helpers](../../src/metrics/knowledge.py). Reject refusals and empty normalized answers. Require equality of the complete normalized cleaned prediction with a nonempty normalized alias. Take the first matching group in the frozen order. Disable surname and substring credit. The helper `match_coverageqa_group_strict_symbols` only tightens single characters. Test a wrong given name with the right surname, an embedded alias, a valid alias at index 0 and a refusal. Keep verifier probabilities fixed and recompute all group masses, correct counts and eligibility. QAMPARI already uses normalized whole names. Mark any comparison lacking texts unavailable.

**Acceptance.** After implementation run `python3 -m pytest experiments/reach_dev/acl2027_revision/tests/test_controls.py -q`. Tests should reject duplicate IDs, unknown categories and asymmetric seed removal. Check that unchanged scores recover the full estimate. Export `robustness.csv` with dataset, model or pooled, comparison, view, retained IDs count, seed set, metric, estimate, full estimate, change, interval endpoints, eligibility and status. Preserve per-question estimates privately for independent verification.
