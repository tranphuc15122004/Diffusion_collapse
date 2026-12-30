# 01 · Recover the inputs and implement the controls

[Study design](README.md) · [Protocol](protocol.json) · [Evaluation](02_analysis.md) · [Runbook](03_runbook.md)

## Input inventory

Paths start at the repository root. R denotes the new implementation directory `experiments/reach_dev/acl2027_revision/` and P denotes `experiments/reach_dev/pool/`. Create R if absent on a fresh checkout.

| Input | Inventory and use |
|---|---|
| [Unified results](../../experiments/reach_dev/pool/next/unified/results/KET_QUA.md) and [Prefix controls](../../experiments/reach_dev/pool/next/control/results/KET_QUA.md) | Aggregate means and existing intervals. Use for validation, never to manufacture paired observations. |
| `P/lfcode/night/b200/gop/cells_slim.jsonl.gz` | Confirmed all 2,850 unique CoverageQA keys for `lead`, `egi_paper`, `det_post` on both main models, with eight texts per key. Still verify prompts, seeds and scores. Strip stored labels before verification. |
| Same slim archive, auxiliary controls | Expect `nocheck`, `beta0`, `opendet` and `openfirst` on all five CoverageQA seeds. `when1` uses 404 and 505 only. Keep their original arm and seed identities. |
| [Replay helper](../../experiments/reach_dev/acl2027_revision/check_replay.py) and [archive](../../experiments/reach_dev/pool/scout_run/ket_qua_1card_2026-12-29/ket_qua_1card.tar.gz) | Run the existing 380-record audit before extending it. Reuse its reader, scoring checks and `rarefy`. |
| `b200_twig9/ket_qua_twig/ket_qua_twig.tar.gz` and matching package inputs | Final per-question export absent from this checkout. Recover `cells.jsonl`, `status.json`, `package.sha256`, `models.json`, `failed.json`, `timing.jsonl`, plus `questions.jsonl`, `gold.json` and `stored.jsonl.gz` from the input package. Verify against [package metadata](../../experiments/reach_dev/pool/next/unified/package.json). Gold is outside the result archive. |
| `b200_doi_chung/ket_qua_doi_chung/ket_qua_doi_chung.tar.gz` | Original Prefix texts on QAMPARI. Check [control package metadata](../../experiments/reach_dev/pool/next/control/package.json). Recover `ket_qua_cham` and `ket_qua_o_trong` separately for the supplemental TCT/TAPS/EOSER seed and SRD audit. |

**Recovery branches.** Start with the final export. If unavailable, build CoverageQA from `configs/split_manifest.json` and `data/frozen/coverageqa.jsonl`. For QAMPARI recover the original input package or the released test file at revision `4e1a843f` and validate its digest against [questions.py](../../experiments/reach_dev/pool/qampari/questions.py). The raw test file is absent locally. Apply [the exclusion logic](../../experiments/reach_dev/pool/next/rift/dataset.py) and [prompt construction](../../experiments/reach_dev/pool/next/final/data.py). Verify the 496 IDs, reasons for all four exclusions and exact prompts. The local `P/qampari/questions.jsonl` is an earlier selection used for exclusions.

If prompts and scoring inputs are verified but prior outputs required for the minimum study are missing, replicate the missing **whole comparator block** for the affected set/model using frozen code. Label it a replication. Report the additional cost separately before launching any replication. For secondary analyses with unavailable inputs record the gap and proceed without new inference. If the original split cannot be verified, complete the other set and mark that contrast unavailable. Aggregate tables alone support descriptive comparisons. Never borrow individual records from older TWIG versions.

## Implementation boundaries

Use four functional components. The suggested filenames describe responsibilities, so the implementation can follow existing package conventions.

| Component | Suggested location | Reuse |
|---|---|---|
| Inference adapter | `R/controls/arms.py` | Existing Prefix path and TWIG reader. Implement tasks 2–3 here. |
| Plan and workers | `R/controls/` | Extend the [control package](../../experiments/reach_dev/pool/next/control/) in a sibling package. Use its scheduler, worker interface, watchdog and packer as detailed in the [runbook](03_runbook.md#reuse-the-b200-workers). Keep historical packages reproducible. |
| Offline analysis | `R/analysis.py` | Manifest inventory, archived records, scoring and exports. Reuse `R/check_replay.py` for replay. Only offline code opens gold. |
| Validation | `R/tests/test_controls.py` | Small CPU fixtures plus development checks on both checkpoints. Group tests by task. |

Store run outputs under `R/outputs/review_controls/<run_id>/`. Use the runbook commands as the planned public interface. Run all new tests with `python3 -m pytest experiments/reach_dev/acl2027_revision/tests -q`.

## Task 1 — Build and validate the input manifest

**Role** — Identify eligible comparison blocks before spending GPU time.

1. In `analysis.py`, normalize each record to `(model, set, id, arm, seed)`. Expand TWIG’s outer seed 0 into its nested random draws. Count its shared tree once per question for provenance. Retain the full tree charge for each standalone request. Reject conflicting keys before dictionary insertion, missing seeds, partial lines, wrong draft counts and incomplete prompts.
2. Emit `manifest.json`, `missing.csv` and `requests.jsonl`. Include source hashes, code version, model/tokenizer revisions, prompt hashes, device settings, reuse status and reasons for exclusions. Allow only set, ID and question in the short-answer generation input. Provide label-free text pools separately for checking.
3. Reproduce each available reference row to displayed precision. Useful raw-D anchors in LLaDA/Dream order are QAMPARI Prefix 0.188/0.243 and TWIG 0.238/0.332, CoverageQA Prefix 1.44/1.61 and TWIG 1.80/2.04. Quarantine mismatches. Keep unrelated baseline issues separate.
4. In `tests/test_controls.py`, inject duplicates, ID swaps, missing nested seeds, group index 0, wrong split, shortened drafts and unexpected reference fields. Require deterministic ordering under shuffled input.

**Acceptance** — Each block is verified, requires replication or is unavailable. Keep scoring-only records separate from the sanitized model inputs.

## Task 2 — Implement the warm Prefix control

**Role** — Measure the effect of increasing token sampling temperature within Prefix. The comparison against TWIG measures the remaining performance gap.

1. In `tests/test_controls.py` use fixed logits with tied confidences, a high stop probability and a prefix with a hole. Compare both models’ decisions on the **same** canvas. Check that chosen-token statistics follow the warm draw while the policy probabilities, position scores, stop signals and selected positions match the reference. Include a second call outside the adapter to catch leaked settings.
2. In `controls/arms.py`, route `prefix_t1` through the existing `lead` path in [control](../../experiments/reach_dev/pool/next/control/arms.py), [unified](../../experiments/reach_dev/pool/next/unified/arms.py) and [B200](../../experiments/reach_dev/pool/lfcode/b200_arms.py). Keep [First](../../experiments/reach_dev/pool/lfcode/first.py) with `lead=16`, including the parallel slot, original masks, stop handling, Dream shift, RNG and schedule. The opening-only variant `firstl` and the generic temperature override change different things.

### Preserve chunking on both models

[B200 setup](../../experiments/reach_dev/pool/lfcode/b200_arms.py#L116) installs [`run_first.lean`](../../experiments/reach_dev/pool/lfcode/run_first.py#L107). It calls the candidate function four times on two drafts, then concatenates every field in batch order. Position selection receives the full eight. A second hook carrying the last two-draft buffer would supply the wrong rows.

For **`lead` only**, compute warm token statistics first. Replace only the full `sample_probs` field used for stop and content signals before concatenation. The chosen-token probabilities and entropy must still describe the actual draw. Keep confidence ranking at T = 0.6 before truncation.

```python
from src import llada_sampler as llada
from experiments.reach_dev.pool.lfcode import run_first

# Capture the original callable before b200_arms.setup installs its wrapper.
base_candidates = llada.sample_candidates_and_rank_stats

def warm_chunk(logits, **kwargs):
    opts = dict(kwargs, temperature=1.0, top_p=.95, rank_temperature=.6,
                rank_apply_top_p=False, rank_chunk_size=1)
    draw = base_candidates(logits, **opts)
    # Reuse the destination buffer. Only one row of policy probabilities
    # needs to be live at a time. No second candidate draw is made.
    out = draw["sample_probs"]
    assert out.shape == logits.shape and len(logits) <= 2
    assert out.data_ptr() != draw["rank_probs"].data_ptr()
    for i in range(len(logits)):
        policy, _ = llada.compute_rank_distribution_probs(
            logits[i:i+1].float(), temperature=.6, top_p=.95,
            rank_temperature=.6, rank_apply_top_p=True)
        out[i:i+1].copy_(policy)
        del policy, _
    return draw

def warm_batch(logits, **kwargs):
    return run_first.lean(logits, full=warm_chunk, **kwargs)
```

The helper’s second return value is unused. The temporary call can share its two outputs because only the truncated policy probabilities are needed. The draw’s own `rank_probs` remain untruncated. Require `keep_full_probs=True` and independent storage for `sample_probs` and `rank_probs`. If either assumption fails, stop and investigate.

Pass `full=warm_chunk` explicitly because Python binds the default callable when `lean` is defined. Install `warm_batch` only around the `lead` request after model setup and before [Opening enters](../../experiments/reach_dev/pool/lfcode/opening.py#L94). Check both [LLaDA](../../src/llada_sampler.py#L780) and the [Dream adapter](../../experiments/reach_dev/pool/lfcode/run_open_dream.py#L43), which copies the active sampler into [Dream’s loop](../../src/model_loader.py#L704). Restore bindings on exceptions. Do not patch the position selector or change other arms.

### Development diagnostic and tests

- On the first two frozen `clock` prompts, seed 909, compare `prefix_t1` with `prefix_t1_first12` on each model. Warm only generated positions 1–12 in the latter. Count from the start of the answer, excluding prompt tokens. Later positions, including parallel updates, use T = 0.6. Keep schedule and policy probabilities unchanged. Record position-specific draw settings, termination, lengths and empty drafts.
- Use this smoke test to detect implementation faults. A broken invariant blocks launch until fixed. Two prompts cannot select a winning decoder. Keep global warming primary. Any larger windowed experiment requires a separately specified development comparison and budget before test scoring.
- Test that four chunks with distinct sentinel values reassemble in the original eight-row order. Compare the chosen probabilities and entropy with a T = 1 draw from the same RNG state. Confirm policy probabilities and fixed-canvas positions match native Prefix. The 0.6 passthrough must reproduce native drafts exactly. Check peak memory and no extra model pass or RNG draw.
- Save ordered texts, prompt digest, effective settings, actual steps, calls, model rows, elapsed time and available termination metadata.

**Scope.** This is the ordinary warm sampler across all draws. TWIG uses a capped nucleus of up to 64 options during search over at most 12 positions and a cooler continuation. Use A13’s `no_tree` for the closer comparison at the same search depth, cap and 112 search rows. It replaces enumeration and path weights with sampling and empirical frequencies. Neither control alone isolates the tree.

**Acceptance** — Both models pass the chunk, passthrough, fixed-canvas and cleanup checks. Different sampled tokens may change later canvases.

## Task 3 — Apply one verifier to the same proposals

**Role** — Determine whether the same final-answer check helps simple generators and how much repetition comes from resampling.

1. In `tests/test_controls.py` cover constant scores, identical texts, duplicates with different multiplicities, trailing periods, empty answers, all-invalid batches, score clipping and a checker returning too few scores.
2. In `controls/arms.py` use the same model’s [reader](../../experiments/reach_dev/pool/next/final/arms.py) and [single Yes/No prompt](../../experiments/reach_dev/pool/next/branch.py) as TWIG. Call `reader(kit, item).check(say)` once per nonempty list of unique valid strings in first-seen order. Strip surrounding whitespace and trailing periods for the check. Keep original texts for scoring. Save the ordered list, scores and row counts. Use three-decimal log odds clipped to ±6.9. Give empty or dash-only keys per `branch.key` the floor −6.9. Retain an all-invalid pool as a failed request with zero correct drafts.
3. Treat delivered strings as final answers. Some archives lack EOS metadata. Report that limitation and track truncation on new runs. This rule cannot duplicate TWIG’s treatment of unfinished paths. Label archived `egi_check` separately because it guides the opening. The new check starts from `egi_paper`.
4. Evaluate three versions per saved pool of eight proposals.

| Version | Eight outputs | Contrast |
|---|---|---|
| Direct | Keep every original draft once | Baseline |
| Neutral | Draw with replacement, uniform over occurrences | Neutral minus direct measures the finite-pool resampling effect |
| Checked | Draw with replacement with probability proportional to exp(clipped log odds) per occurrence | Checked minus neutral measures reweighting on the same pool |

Duplicates contribute once per occurrence even though verification is cached. For eight distinct correct proposals the direct count is 8, while neutral yields **5.251** in expectation. Comparing checked only with direct would charge that loss to verification. Compute both resampled expectations exactly. The draws are independent conditional on the pool and share that pool across the request.

5. For the derived cost comparison, reuse the first four occurrences per seed and pools of sixteen from all unordered same-question, same-model, same-source seed pairs. Keep all original scores and padding contexts. On CoverageQA add [selection without replacement](02_analysis.md#selection-without-replacement) on those same pools. No additional model calls.

**Acceptance** — Constant scores recover neutral weights. Every occurrence has finite mass, every pool sums to one, and the checker never sees labels. Changing a text, its order or the source seed must invalidate the cached score join.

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
