# TWIG follow-up experiments implementation plan

> **For Claude** — Use `spml:ml-subagent-dev` for task-by-task implementation in the SPML workflow.

**Goal** — Find out how much TWIG adds over a warmer Prefix decoder, how the same verifier behaves on different candidate pools, and how much of the gain is genuinely less repetition.

**Experiment directory** — `experiments/reach_dev/acl2027_revision/` (R). [Machine-readable design](2026-12-30-twig-review-controls.json) · [Review synthesis](../../../../docs/reiviewer_31_12_26/CONSOLIDATED_REVIEW.md) · [Manuscript](../../../../overleaf_paper/main.pdf)

**Hypothesis** — Compared with Prefix sampling at temperature 1, TWIG may still deliver more distinct correct answers on closed-book QAMPARI. On CoverageQA the question is whether it also reduces repetition at equal correct counts. Either claim can fail independently.

**Validation scope** — Deterministic CPU fixtures and an end-to-end development check on both checkpoints, then the full specified short-answer sets. Frozen models, no training, no changes to TWIG.

**Evaluation design** — Validate and save each batch. Report progress every 50 batches. Use the same scorer in memory and on restored outputs. Score a full comparison only after checking its manifest. No test-driven tuning or early stopping.

**Architecture** — Reuse the existing generators and scorer. Keep question selection, generation, verification and evaluation separate. Persist the unmodified candidates so the same outputs support multiple analyses.

**Status** — Proposed 30 December 2026 against `a5439cb`. Planning and input inventory only. No new inference. This addendum takes priority for the next experiment round. [The earlier plan](2026-12-30-experiments.md) remains useful for archive reconstruction. Defer its fresh-pair study and manuscript edits.

---

## Recommended campaign

**Run one new generator.** Save its eight outputs per question and seed, then check those exact outputs. Reuse existing EGI and original Prefix texts for the same verification experiment where available. This answers the most frequent review request without three independent generation sweeps.

| Order | Study | What it resolves | Additional model work |
|---|---|---|---|
| 0 | Reconcile source runs and eligibility | Which comparisons can be paired and reproduced? | None |
| 1 | Prefix at *T* = 1 vs original Prefix and TWIG | Does warmer token sampling close the gap? | 2,934 eight-draft batches |
| 2 | Same final-answer check on warm Prefix, EGI and original Prefix | How much do verification and resampling each change the outcome? | Check saved strings only if available |
| 3 | First hits, matched counts, timing and finished leaves | Does coverage reflect more alternatives? Does timing follow the branch? | CPU analysis of saved rows, in parallel with 1–2 |
| 4 | Cost and final comparison | What does each result cost at eight outputs? | Small development timing run |

**Minimum useful study.** Complete the original-vs-warm Prefix and TWIG comparisons on both sets, including warm Prefix with the final-answer check and its neutral resampling control. Prioritize EGI next, then checking original Prefix. Do all three checks when texts are available. Decide availability before reading any new test metrics. Report missing comparisons.

**Stop after this campaign.** No additional models, broader temperature sweep, new decoding algorithm, open-ended extension or extra benchmarks. Existing A13 and A21 address more of the mechanism than an unrelated benchmark would.

## Shared scaffold

### Fixed evaluation grid

| Set | Unique questions | Seeds per model | Batches, both models | Generated drafts |
|---|---:|---|---:|---:|
| `q` · QAMPARI composition/intersection, closed book | 496 | 909, 1010 | 1,984 | 15,872 |
| `covtest` · CoverageQA evaluation | 95 | 404, 505, 606, 707, 808 | 950 | 7,600 |
| **Total per new generator** | **591** | | **2,934** | **23,472** |

Use LLaDA-8B-Instruct and Dream-v0-Instruct-7B at the revisions in [b200_plan.py](../../pool/lfcode/b200_plan.py), BF16, original chat templates, original instructions, 64 cells, 32 steps, *K* = 8. Preserve the stored question order for comparisons and the generator’s per-question seed mapping. Both sets have already been examined. Freeze the new contrasts before generating outputs and call them **follow-ups on previously seen sets**. Preserve the [original criteria and their outcomes](../../pool/next/unified/PREREG.md).

### What is available

Paths below are relative to the repository root unless prefixed with R, P (`experiments/reach_dev/pool/`) or N (`P/next/`).

| Input | Inventory and use |
|---|---|
| [Unified results](../../pool/next/unified/results/KET_QUA.md) and [Prefix controls](../../pool/next/control/results/KET_QUA.md) | Aggregate means and existing intervals. Use for validation, never to manufacture paired observations. |
| `P/lfcode/night/b200/gop/cells_slim.jsonl.gz` | Confirmed all 2,850 unique CoverageQA keys for `lead`, `egi_paper`, `det_post` on both main models, with eight texts per key. Still verify prompts, seeds and scores. Strip stored labels before verification. |
| [Replay audit](../check_replay.py), [summary](../replay_summary.json) and archived replay | Existing same-seed, crossed-seed, fixed-count and non-country checks are documented in the review. No new replay inference. |
| `b200_twig9/ket_qua_twig/ket_qua_twig.tar.gz` and matching package inputs | Final per-question export absent from this checkout. Recover `cells.jsonl`, `status.json`, `package.sha256`, `models.json`, `failed.json`, `timing.jsonl`, plus `questions.jsonl`, `gold.json` and `stored.jsonl.gz` from the input package. Verify against [package metadata](../../pool/next/unified/package.json). Gold is outside the result archive. |
| `b200_doi_chung/ket_qua_doi_chung/ket_qua_doi_chung.tar.gz` | Original Prefix texts on QAMPARI. Check [control package metadata](../../pool/next/control/package.json). Recover `ket_qua_cham` and `ket_qua_o_trong` separately for the supplemental TCT/TAPS/EOSER seed and SRD audit. |

**Recovery branches.** Start with the final export. If unavailable, build CoverageQA from `configs/split_manifest.json` and `data/frozen/coverageqa.jsonl`. For QAMPARI recover the original input package or the released test file at revision `4e1a843f` and validate its digest against [questions.py](../../pool/qampari/questions.py). The raw test file is absent locally. Apply [the exclusion logic](../../pool/next/rift/dataset.py) and [prompt construction](../../pool/next/final/data.py). Verify the 496 IDs, reasons for all four exclusions and exact prompts. The local `P/qampari/questions.jsonl` is an earlier selection used for exclusions.

If prompts and scoring inputs are verified but prior outputs are missing, regenerate the missing **whole comparator block** for the affected set/model using frozen code. Label it a replication. Log the added budget before starting. If the original split cannot be verified, complete the other set and mark that contrast unavailable. Aggregate tables alone support descriptive comparisons. Never borrow individual records from older TWIG versions.

### Primary questions and decision rules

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

### Implementation conventions

Create proposed modules under `R/controls/`, tests under `R/tests/` and generated artifacts under `R/outputs/review_controls/<run_id>/`. Do not modify historical packages. Commands below specify the interface to implement. Only the replay audit already exists. Use a failing deterministic test first for each subtask, then implement it and rerun that test. Keep the stages independently reviewable. No inference component imports the scorer, reference sets or tests.

## Subtask 1 — Build and validate the input manifest

**Role** — Identify eligible comparison blocks before spending GPU time.

1. In `controls/inputs.py`, normalize each record to `(model, set, id, arm, seed)`. Expand TWIG’s outer seed 0 into its nested random draws. Count its shared tree once per question for provenance. Retain the full tree charge for each standalone request. Reject conflicting keys before dictionary insertion, missing seeds, partial lines, wrong draft counts and incomplete prompts.
2. Emit `manifest.json`, `missing.csv` and `requests.jsonl`. Include source hashes, code version, model/tokenizer revisions, prompt hashes, device settings, reuse status and reasons for exclusions. Allow only set, ID and question in the short-answer generation input. Provide label-free text pools separately for checking.
3. Reproduce each available reference row to displayed precision. Useful raw-D anchors in LLaDA/Dream order are QAMPARI Prefix 0.188/0.243 and TWIG 0.238/0.332, CoverageQA Prefix 1.44/1.61 and TWIG 1.80/2.04. Quarantine mismatches. Keep unrelated baseline issues separate.
4. In `tests/test_inputs.py`, inject duplicates, ID swaps, missing nested seeds, group index 0, wrong split, shortened drafts and unexpected reference fields. Require deterministic ordering under shuffled input.

**Acceptance** — `python3 -m pytest experiments/reach_dev/acl2027_revision/tests/test_inputs.py -q` passes. Each block has a recorded status of verified, regeneration required or unavailable.


## Subtask 2 — Implement the warm Prefix control

**Role** — Measure the effect of increasing token sampling temperature within Prefix. The comparison against TWIG measures the remaining performance gap.

1. In `tests/test_prefix.py` use fixed logits with tied confidences, a high stop probability and a prefix with a hole. Compare reference and adapted decisions on the **same** canvas. Verify that both adapters run, that full sample probabilities change as expected and that position scores, stop signals and selected positions agree. Include a second call outside the adapter to catch leaked settings.
2. In `controls/prefix.py`, route `prefix_t1` through the existing `lead` path in [control](../../pool/next/control/arms.py), [unified](../../pool/next/unified/arms.py) and [B200](../../pool/lfcode/b200_arms.py). Keep [First](../../pool/lfcode/first.py) with `lead=16`, including the parallel slot, original masks, stop handling, Dream shift, RNG and schedule. The opening-only variant `firstl` and the generic temperature override change different things.
3. Scope the adapter to the actual candidate and position functions used by [LLaDA](../../../../src/llada_sampler.py) and [Dream](../../../../src/model_loader.py). For each step the intended computation is

```python
draw = original_candidates(logits, **dict(kwargs, temperature=1.0, top_p=.95,
                            rank_temperature=.6, rank_apply_top_p=False))
policy_probs, _ = compute_rank_distribution_probs(
    logits.float(), temperature=.6, top_p=.95,
    rank_temperature=.6, rank_apply_top_p=False)
```

Use the new draw and its true sampled-token statistics. Pass the corresponding slice of `policy_probs` to `select_rcd_positions_batch` for stop and content signals. Keep confidence ranking at 0.6 before nucleus truncation. Compute the extra distribution from the same logits without another draw or forward pass. Check shapes and release temporary buffers each step. Restore all hooks even on error. Different drawn tokens can change later canvases.

4. Save texts in output order, prompt digest, effective settings, actual steps, model rows, calls, time and termination metadata if available. A passthrough at 0.6 must reproduce native Prefix on seeded development fixtures.

**Scope.** This is the ordinary warm sampler across all draws. TWIG uses a capped nucleus of up to 64 options during search over at most 12 positions and a cooler continuation. Use A13’s `no_tree` for the closer comparison at the same search depth, cap and 112 search rows. It replaces enumeration and path weights with sampling and empirical frequencies. Neither control alone isolates the tree.

**Acceptance** — `python3 -m pytest experiments/reach_dev/acl2027_revision/tests/test_prefix.py -q` passes, including checks for both imported call sites and no extra RNG consumption.

## Subtask 3 — Apply one verifier to the same proposals

**Role** — Determine whether the same final-answer check helps simple generators and how much repetition comes from resampling.

1. In `tests/test_verifier.py` cover constant scores, identical texts, duplicates with different multiplicities, trailing periods, empty answers, all-invalid batches, score clipping and a checker returning too few scores.
2. In `controls/verify.py` use the same model’s [reader](../../pool/next/final/arms.py) and [single Yes/No prompt](../../pool/next/branch.py) as TWIG. Call `reader(kit, item).check(say)` once per nonempty list of unique valid strings in first-seen order. Strip surrounding whitespace and trailing periods for the check. Keep original texts for scoring. Save the ordered list, scores and row counts. Use three-decimal log odds clipped to ±6.9. Give empty or dash-only keys per `branch.key` the floor −6.9. Retain an all-invalid pool as a failed request with zero correct drafts.
3. Treat delivered strings as final answers. Some archives lack EOS metadata. Report that limitation and track truncation on new runs. This rule cannot duplicate TWIG’s treatment of unfinished paths. Label archived `egi_check` separately because it guides the opening. The new check starts from `egi_paper`.
4. Evaluate three versions per saved pool of eight proposals.

| Version | Eight outputs | Contrast |
|---|---|---|
| Direct | Keep every original draft once | Baseline |
| Neutral | Draw with replacement, uniform over occurrences | Neutral minus direct measures the finite-pool resampling effect |
| Checked | Draw with replacement with probability proportional to exp(clipped log odds) per occurrence | Checked minus neutral measures reweighting on the same pool |

Duplicates contribute once per occurrence even though verification is cached. For eight distinct correct proposals the direct count is 8, while neutral yields **5.251** in expectation. Comparing checked only with direct would charge that loss to verification. Compute both resampled expectations exactly. The draws are independent conditional on the pool and share that pool across the request.

5. As a secondary cost sensitivity, reuse the first four candidates per seed and pool all unordered pairs of distinct seeds for sixteen candidates, always within a question and model. Keep eight delivered answers. Reuse the original per-batch scores, including their original padding context. Label these as derived estimates. Average overlapping pools within each question. No additional sampling run.

**Acceptance** — `python3 -m pytest experiments/reach_dev/acl2027_revision/tests/test_verifier.py -q` passes. Constant scores recover neutral exactly. Every occurrence has a finite weight, every pool sums to one, and verification never reads gold labels.

## Subtask 4 — Score each contrast and recover the diagnostic evidence

**Role** — Separate first hits from additional alternatives, and distinguish timing, search and ranking effects.

1. In `tests/test_metrics.py` check the equations below against exhaustive enumeration for a two-candidate pool, including one incorrect answer. Include all wrong, all identical, different names for one answer, group ID zero, disjoint seed sets, equal arms and shuffled question order.
2. In `controls/metrics.py` expose one evaluation function for in-memory records and saved rows. Use [Gold, unlike and Cell.same](../../pool/next/final/score.py). A group is correct if its ID is not `None`. For each arm give accuracy, Pass@8, raw distinct correct count D, recall, P(D=0), P(D=1), P(D≥2) and mean excess beyond the first. Show the additive decomposition **mean D = Pass@8 + mean max(D−1, 0)**. Report paired changes in each part in consistent units.
3. For direct batches use observed counts and Eq. 9 rarefaction without replacement. For resampled pools sum occurrence probabilities for each correct group into masses r. Incorrect outcomes retain their mass. The following reference returns the distribution of the number correct, expected distinct counts for each number correct, and raw outcome probabilities.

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

4. In `controls/diagnostics.py` recover the following analyses from verified records. See [earlier subtasks](2026-12-30-experiments.md) for the source mapping.

| Analysis | Computation and validation | Scope |
|---|---|---|
| Timing on natural pairs, A3 | Expect 201 pairs × 2 members × 2 models × 2 seeds × 6 arms = 9,648 rows. Within question, model and seed use a common m over early/late × token 1/branch b. Confirm passage order and the fixed preceding prefix for b. | Let L be early minus late. Estimate [L(shared,b) − L(partner,b)] + [L(partner,1) − L(shared,1)]. Reproduce +0.219 raw, then report matched, accuracy and eligibility. Average seeds 1201 and 1301 without crossing them since passages move. Bootstrap intact pairs. If missing, keep the raw interpretation only. |
| CoverageQA replay | Reproduce the four-condition common-count interaction and the existing crossed-seed and fixed-two checks. Include all 95 questions and the exploratory subset of 47 non-country questions. | Keep same-seed timing primary for this intervention. Report model dependence, including weak Dream sensitivity results. |
| Finished leaves, A21 | On identical finished leaves compare softmax(log path weight) with softmax(log path weight + clipped check). Use `finished` triples, allowing for archived log weights rounded to four decimals. | Reproduce expectations for both laws. Report the one LLaDA QAMPARI question without finished leaves separately. Give observed full TWIG alongside, without attributing continuation to ranking. |
| Search, A13 | Compare TWIG with `no_tree`, SCOUT, opening-checked EGI, Det and TLC on available blocks. Report recorded leaf counts, distinct finished candidates, completion rates, and rows spent. | Explain which quantities are unavailable after aggregation. For confidence-order search show both models separately, especially the 8/95 vs 86/95 finish rates. |

5. In `controls/report.py`, resample intact question IDs with paired arms and both models kept together. Use 10,000 percentile replicates with NumPy default_rng(0), 20,000 for replay. Save per-question differences, eligibility denominators and interval endpoints. Confirm that averaging raw differences reproduces the difference of means and that eligibility times the conditional matched difference recovers the unconditional matched difference. Mark a zero-denominator conditional estimate unavailable.

**Acceptance** — `python3 -m pytest experiments/reach_dev/acl2027_revision/tests/test_metrics.py -q` passes. On archived direct batches recover `Cell.same` within numerical tolerance. The two evaluation entry points give the same numbers. Report discrepancies before interpreting any new contrasts.

## Subtask 5 — Run, time and audit the full comparison [INTEGRATION]

**Role** — Assemble `inputs.py`, `prefix.py`, `verify.py`, `metrics.py`, `diagnostics.py` and `report.py` into `controls/run.py`. Test whether TWIG retains either primary advantage over warm Prefix and measure the cost of delivering eight answers.

1. Start with `tests/test_run.py`. Use two synthetic questions, two seeds and a fake generator and checker. Force an interruption, then resume from saved outputs. Require unique keys, identical final estimates and a rejected restore when the config digest changes. Fail on a partial row, invalid dimensions, missing checkpoint, missing checker score or nonfinite value. Run the test before and after wiring the stages.
2. Save atomic per-batch results and a checkpoint manifest. Separate model jobs from offline scoring. Log stage start, every 50 batches and stage end with counts, elapsed time, throughput, retries, model rows and peak memory. Set a stall warning based on development timings, record failed keys and exit with an incomplete status if progress cannot resume. Resume only verified keys under the same protocol, input and code hashes. Never discard hard questions or silently switch precision.
3. **L0** — Review the assembled paths for gold leakage, split overlap, unintended overrides, broken masks, incorrect RNG, hooks surviving an exception, and counters that exclude verification. Run the complete CPU tests.
4. **L1** — Use two labeled development prompts outside both evaluation sets on each checkpoint, targeting about five minutes of inference after loading. Exercise native Prefix, 0.6 passthrough, warm Prefix, verification, neutral and checked laws, TWIG and both evaluator entry points. Check 8 drafts per arm, exact passthrough, finite probabilities, correct effective settings, successful resume and consistent costs. Record measured values. No minimum accuracy on two examples. Stop and diagnose a failed check before test inference.
5. **Time the alternatives.** In `controls/benchmark.py` use the [24 clock prompts](../../pool/next/final/data.py), seed 909, two warmups per arm and three measured repetitions per prompt. Interleave arms in deterministic shuffled order. Use one worker per GPU, no competing jobs or MPS, synchronized timing, fixed precision, same device class and common inclusion of prompt handling through delivery. Time TWIG, A13 sampled paths, Prefix at both temperatures and EGI, including versions with the new check for each Prefix and EGI. Charge each request separately, including search, verification, resampling and continuation. Report median and p90 seconds, forward calls, sequence rows by stage, peak memory and hardware. Separate these development timings from test-set row counts.
6. **Estimate the full budget.** Warm Prefix costs nominally 2,934 × 8 × 32 = **751,104 model sequence rows**. Checking adds up to 23,472 rows per complete proposal source, or 70,416 for all three before deduplication. This excludes smoke tests, development timing and any missing comparator replications. Record a GPU-hour forecast by summing planned batch counts times mean measured seconds for each model and stage, then dividing by 3,600. Distinguish actual incremental checking time on stored candidates from the standalone cost of generating and checking them.
7. **Run the complete grid.** Validate all planned keys before scoring a block. Score all verified blocks, record missing ones and compare restored versus in-memory results. Produce a cost curve with measured eight-proposal results and separately marked estimates for four and sixteen proposals. For warm Prefix, charge nominally 32 × M generation rows plus up to M checking rows. Use arm-specific counters for other policies. Actual saved eight-draft jobs still cost their full amount. Report that the four-proposal estimate assumes proportional generation cost. No wall-time extrapolation from those derived pools. Identify cheaper alternatives on each metric and avoid a compute-matched claim where budgets do not overlap.
8. **Close the study.** Save the configuration digest, tests, actual smoke metrics, timing, full run counts, deviations, failures and two primary decisions to `run_report.md`. Record each completed component with its tests in a separate implementation commit when using version control. Exclude raw prompts, model files and generated outputs from code commits.

Proposed commands from the repository root after implementation

```bash
python3 -m pytest experiments/reach_dev/acl2027_revision/tests -q
runner=experiments.reach_dev.acl2027_revision.controls.run
plan=experiments/reach_dev/acl2027_revision/plans/2026-12-30-twig-review-controls.json
python3 -m "$runner" inventory --plan "$plan" --run-id review01
python3 -m "$runner" smoke --plan "$plan" --run-id review01 --dev-count 2
python3 -m "$runner" benchmark --plan "$plan" --run-id review01
python3 -m "$runner" generate --plan "$plan" --run-id review01 --resume
python3 -m "$runner" verify --plan "$plan" --run-id review01 --resume
python3 -m "$runner" evaluate --plan "$plan" --run-id review01 --full --restore
```

**Deliverables for the subsequent writing phase**

| Output | Decision it supports |
|---|---|
| `main.csv`, `paired.csv` | Show warm Prefix beside original Prefix, TWIG and the strongest alternatives. Include both primary decisions and model-specific uncertainty. |
| `first_hits.csv`, `eligibility.csv` | Quantify how often a user gets a second answer and how often matched coverage can detect repetition. |
| `verifier.csv`, `finished.csv` | Separate resampling, verification and the contribution of ranking on fixed finished candidates. |
| `timing_pairs.csv`, `replay.csv` | Decide whether timing evidence extends beyond the opening, with limits for missing or inconclusive analyses. |
| `cost.csv`, `manifest.json`, `run_report.md` | Document costs, provenance and which comparisons can be reproduced. |

**Stopping rule.** Completion means a reproducible answer to the available contrasts, regardless of direction. A null or unfavorable result changes the paper’s claim. It does not trigger a new hyperparameter sweep. Revisit a fresh timing study only if a broader causal claim remains essential after this round.
