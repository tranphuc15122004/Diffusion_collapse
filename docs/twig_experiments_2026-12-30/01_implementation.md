# 01 · Recover the inputs and implement the controls

[Study design](README.md) · [Protocol](protocol.json) · [Evaluation](02_analysis.md) · [Runbook](03_runbook.md)

## Input inventory

Paths start at the repository root. R denotes the new implementation directory `experiments/reach_dev/acl2027_revision/` and P denotes `experiments/reach_dev/pool/`. Create R if absent on a fresh checkout.

| Input | Inventory and use |
|---|---|
| [Unified results](../../experiments/reach_dev/pool/next/unified/results/KET_QUA.md) and [Prefix controls](../../experiments/reach_dev/pool/next/control/results/KET_QUA.md) | Aggregate means and existing intervals. Use for validation, never to manufacture paired observations. |
| `P/lfcode/night/b200/gop/cells_slim.jsonl.gz` | Confirmed all 2,850 unique CoverageQA keys for `lead`, `egi_paper`, `det_post` on both main models, with eight texts per key. Still verify prompts, seeds and scores. Strip stored labels before verification. |
| [CoverageQA replay archive](../../experiments/reach_dev/pool/scout_run/ket_qua_1card_2026-12-29/ket_qua_1card.tar.gz) | Use the replay recipe in [02 · Analysis](02_analysis.md). All 380 records are expected in this checkout. |
| `b200_twig9/ket_qua_twig/ket_qua_twig.tar.gz` and matching package inputs | Final per-question export absent from this checkout. Recover `cells.jsonl`, `status.json`, `package.sha256`, `models.json`, `failed.json`, `timing.jsonl`, plus `questions.jsonl`, `gold.json` and `stored.jsonl.gz` from the input package. Verify against [package metadata](../../experiments/reach_dev/pool/next/unified/package.json). Gold is outside the result archive. |
| `b200_doi_chung/ket_qua_doi_chung/ket_qua_doi_chung.tar.gz` | Original Prefix texts on QAMPARI. Check [control package metadata](../../experiments/reach_dev/pool/next/control/package.json). Recover `ket_qua_cham` and `ket_qua_o_trong` separately for the supplemental TCT/TAPS/EOSER seed and SRD audit. |

**Recovery branches.** Start with the final export. If unavailable, build CoverageQA from `configs/split_manifest.json` and `data/frozen/coverageqa.jsonl`. For QAMPARI recover the original input package or the released test file at revision `4e1a843f` and validate its digest against [questions.py](../../experiments/reach_dev/pool/qampari/questions.py). The raw test file is absent locally. Apply [the exclusion logic](../../experiments/reach_dev/pool/next/rift/dataset.py) and [prompt construction](../../experiments/reach_dev/pool/next/final/data.py). Verify the 496 IDs, reasons for all four exclusions and exact prompts. The local `P/qampari/questions.jsonl` is an earlier selection used for exclusions.

If prompts and scoring inputs are verified but prior outputs required for the minimum study are missing, replicate the missing **whole comparator block** for the affected set/model using frozen code. Label it a replication. Report the additional cost separately before launching any replication. For secondary analyses with unavailable inputs record the gap and proceed without new inference. If the original split cannot be verified, complete the other set and mark that contrast unavailable. Aggregate tables alone support descriptive comparisons. Never borrow individual records from older TWIG versions.

## Implementation conventions

Create proposed modules under `R/controls/`, tests under `R/tests/` and generated artifacts under `R/outputs/review_controls/<run_id>/`. Do not modify historical packages. The [runbook](03_runbook.md) specifies the interface to implement. Use a failing deterministic test first for each subtask, then implement it and rerun that test. Keep the stages independently reviewable. No inference component imports the scorer, reference sets or tests.

## Task 1 — Build and validate the input manifest

**Role** — Identify eligible comparison blocks before spending GPU time.

1. In `controls/inputs.py`, normalize each record to `(model, set, id, arm, seed)`. Expand TWIG’s outer seed 0 into its nested random draws. Count its shared tree once per question for provenance. Retain the full tree charge for each standalone request. Reject conflicting keys before dictionary insertion, missing seeds, partial lines, wrong draft counts and incomplete prompts.
2. Emit `manifest.json`, `missing.csv` and `requests.jsonl`. Include source hashes, code version, model/tokenizer revisions, prompt hashes, device settings, reuse status and reasons for exclusions. Allow only set, ID and question in the short-answer generation input. Provide label-free text pools separately for checking.
3. Reproduce each available reference row to displayed precision. Useful raw-D anchors in LLaDA/Dream order are QAMPARI Prefix 0.188/0.243 and TWIG 0.238/0.332, CoverageQA Prefix 1.44/1.61 and TWIG 1.80/2.04. Quarantine mismatches. Keep unrelated baseline issues separate.
4. In `tests/test_inputs.py`, inject duplicates, ID swaps, missing nested seeds, group index 0, wrong split, shortened drafts and unexpected reference fields. Require deterministic ordering under shuffled input.

**Acceptance** — `python3 -m pytest experiments/reach_dev/acl2027_revision/tests/test_inputs.py -q` passes. Each block has a recorded status of verified, regeneration required or unavailable.


## Task 2 — Implement the warm Prefix control

**Role** — Measure the effect of increasing token sampling temperature within Prefix. The comparison against TWIG measures the remaining performance gap.

1. In `tests/test_prefix.py` use fixed logits with tied confidences, a high stop probability and a prefix with a hole. Compare reference and adapted decisions on the **same** canvas. Verify that both adapters run, that full sample probabilities change as expected and that position scores, stop signals and selected positions agree. Include a second call outside the adapter to catch leaked settings.
2. In `controls/prefix.py`, route `prefix_t1` through the existing `lead` path in [control](../../experiments/reach_dev/pool/next/control/arms.py), [unified](../../experiments/reach_dev/pool/next/unified/arms.py) and [B200](../../experiments/reach_dev/pool/lfcode/b200_arms.py). Keep [First](../../experiments/reach_dev/pool/lfcode/first.py) with `lead=16`, including the parallel slot, original masks, stop handling, Dream shift, RNG and schedule. The opening-only variant `firstl` and the generic temperature override change different things.
3. Scope the adapter to the actual candidate and position functions used by [LLaDA](../../src/llada_sampler.py) and [Dream](../../src/model_loader.py). For each step the intended computation is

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

## Task 3 — Apply one verifier to the same proposals

**Role** — Determine whether the same final-answer check helps simple generators and how much repetition comes from resampling.

1. In `tests/test_verifier.py` cover constant scores, identical texts, duplicates with different multiplicities, trailing periods, empty answers, all-invalid batches, score clipping and a checker returning too few scores.
2. In `controls/verify.py` use the same model’s [reader](../../experiments/reach_dev/pool/next/final/arms.py) and [single Yes/No prompt](../../experiments/reach_dev/pool/next/branch.py) as TWIG. Call `reader(kit, item).check(say)` once per nonempty list of unique valid strings in first-seen order. Strip surrounding whitespace and trailing periods for the check. Keep original texts for scoring. Save the ordered list, scores and row counts. Use three-decimal log odds clipped to ±6.9. Give empty or dash-only keys per `branch.key` the floor −6.9. Retain an all-invalid pool as a failed request with zero correct drafts.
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


## Data contract between tasks

Store run outputs in the directory defined by `outputs_root` and the run ID. Use JSON Lines for row files, UTF-8, stable draft order and integer seeds. Keep source archives read-only. Keep references and score-bearing files out of the model workers’ input directory.

| File | Required contents |
|---|---|
| `requests.jsonl` | One row per short-answer question with `set`, `id`, `question`. Maximum 591 questions across both sets. No gold, hints, passages or answer-derived labels. |
| `pools.jsonl` | One row per `(model, set, id, arm, seed)` with eight original `texts`, prompt digest and source pointer. Store new generation settings, row counts, calls and elapsed seconds. Record missing historical metadata explicitly. |
| `checks.jsonl` | Same pool key plus digest of the ordered texts, unique checked strings, score per occurrence, invalid flags, calls, rows and elapsed seconds. Reject a digest mismatch on join. |
| `manifest.json` | Per-block expected and observed counts, file hashes, generating revision, checkpoint revisions, configuration digest, provenance, environment and status. |
| `missing.csv` | Block or key, missing field or failed check, reason, affected comparison and disposition. Include columns even for an empty report. |

Follow [unified scoring](../../experiments/reach_dev/pool/next/unified/score.py) for nested `drafts` and [final data preparation](../../experiments/reach_dev/pool/next/final/data.py) for legacy `hits`. An eight-element group-ID list can support direct coverage calculations. It cannot supply verifier text or whole-answer rescoring. Keep such records in a separate scoring-only input. Preserve `finished`, `reads`, `cost`, timing and replay metadata in the source archive for task 4.

**Historical audit.** Reconcile the added QAMPARI seed for TCT, TAPS and EOSER against the [rate schedule](../../experiments/reach_dev/pool/next/rate/plan.py). Check the LLaDA Base and PopQA seed counts, the 15 failed Dream settings and the greedy SRD change from 64/95 to 62/95 where records exist. Record unresolved differences in `missing.csv`. These checks do not expand the two-model generation grid.
