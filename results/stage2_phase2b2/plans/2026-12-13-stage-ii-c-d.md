# Stage II-C and II-D validation plan

Proposed on 13 December 2026. No runs authorized by this note. Use the same full-window M3 on both models. Preserve the II-B1 RED decision and label this a follow-up motivated by II-B2. Freeze the matrix before generating seed 101.

## Shared protocol

Use scripts/run_benchmark.py with the revisions and flags in scripts/run_phase2b2_colab.py. Use separate output directories for every family, task, arm and seed. Keep BF16, K=8, batch 8, pre-top-p ranking, rank and sample temperatures 0.6, sampling top-p 0.95, unified_fewshot QA and chat_template open prompts. Log acceptance. Set position temperature to zero except where TLC specifies its own. Keep hazard, KL cap and early window off.

| Arm | Flags beyond shared options |
|---|---|
| Det | --alg strict_tpp |
| Pair | --alg strict_tpp --rac-enable --rac-prior pl15 --rac-alpha 0 --rac-gamma 0 |
| M3 | --alg strict_tpp --rac-enable --rac-prior pl15 --rac-alpha 3 --rac-gamma 18 --rac-risk-mode all |
| U_add | M3 plus --rac-interaction-mode u_additive |
| TLC | --alg tlc --tlc-tpos 1.0 |
| EGI | --alg egi --alg-temp 0 |

Use all 20 val_unseen IDs for each task in configs/split_manifest.json. CovQA uses 64 tokens and 32 steps. InfChat uses 128 and 64. Short32 uses the 24 short_suite prompts at 64 and 32 as in scripts/run_phase2b1_colab.py. Exclude test_unseen and short_test throughout.

## Run matrix

Each job covers one model, task, arm and seed. Group by checkpoint. Costs use seconds times 9.59/3600, rounded, before session overhead.

| Stage | Models | Task | Arms | Seeds | Jobs | CU |
|---|---|---|---|---|---:|---:|
| C | Dream, LLaDA | CovQA | Det, Pair, M3 | 101, 202 | 12 | 4.04 |
| C | Dream, LLaDA | InfChat | Det, Pair, M3 | 101, 202 | 12 | 8.58 |
| C | Dream, LLaDA | Short32 | M3 | 101, 202 | 4 | 1.29 |
| C | Dream, LLaDA | InfChat | U_add | 101 | 2 | 1.49 |
| D | Dream, LLaDA | Both validation tasks | TLC | 101 | 4 | 1.94 |
| D | Dream, LLaDA | Both validation tasks | EGI | 101 | 4 | 1.94 |
| D | SDAR-8B-Chat-b32 | InfChat | Pair, M3 | 101 | 2 | 1.23 |
| D | LLaDA2.0-mini | InfChat | Pair, M3 | 101 | 2 | 4.53 |

Estimates use II-B1/B2 timing logs with warm CovQA Det proxies of 114/120 seconds and Pair/M3 of 128/134. Allow about 726 s per external baseline across four jobs. Transfer estimates of 460 s and 1,700 s per pair extrapolate from results/phase_b_stage1_logs/timing_probe_block_open_val.json with different prompts and policies. Reforecast from observed throughput. Use scripts/run_phase_b2_colab.py revisions dad945ca… for LLaDA2 and 76fd4333… for SDAR, --block-length 32 and the same full-window parameters. Use transformers 4.57.6 for Dream, LLaDA and LLaDA2. Run SDAR last in a fresh process with 4.52.4. Reserve its allocation before admitting LLaDA2.

## Evaluation and release [INTEGRATION]

1. Check each completed job for matching IDs, revision, prompt settings, seed, 8 draws, exact NFE, finite metrics, Pair KL zero and complete trajectory files. Stop and diagnose a mismatch. Resume only matching configs. Record wall time, actual CU, peak memory and the leakage audit. Use the scoring functions in scripts/analyze_phase2b2.py with explicit new directories. Its current directory maps point to historical runs.
2. Primary contrasts are M3 minus Pair on InfChat SVP for each model. Average within-prompt paired differences over seeds 101 and 202, then bootstrap 20 prompts for 95% intervals and sign-flip prompt means with Holm adjustment across two models. Show each seed separately. Keep seed 42 descriptive. Include Det, Clean, valid-pair rate, conditional dissimilarity, empty, short, Rep4 and occlusions. For CovQA report Recall@8, accuracy, groups and equal-hit rarefaction against both references.
3. Proposed spending screen per model for InfChat transfer requires positive fresh mean SVP against both references, Clean difference at least −5 pp against both and Short32 at least 0.85 on each seed. Report seed reversals. Only advance a unified CovQA claim if each model also clears the II-B1 point screen against Det (accuracy difference at least −3 pp and positive recall gain). Require the corresponding confidence bound before claiming non-inferiority. If neither model clears the InfChat screen, stop before D. If only one clears, limit D to that model’s comparators and omit block transfer. Restrict any D comparison to the matching seed 101 results. Treat transfer as exploratory.
4. For descriptive K sensitivity use ordered draws 101 then 202 for common prefixes 2, 4, 8 and 16, recomputing each metric from the prefix. Keep primary K=8 analyses seed-specific before averaging. Skip K=32, EW sweeps and causal forks. Do not infer a causal mechanism from the live ablation. Existing Proposition 3 unit tests cover a fully additive objective. Existing trajectories lack full state probabilities for offline KL matching.
5. Request standard A100 first. The II-B2 launcher currently tries high memory first. At 9.59 CU/h stop C by 106.36 billed minutes (17 CU) and D by 71.95 minutes (11.5 CU), including setup and shutdown. Use actual CU as the authority, with 101 remaining as an absolute floor. At 13.10 CU/h these limits shrink to 77.86 and 52.67 minutes. Wait for Standard if core jobs would no longer fit. Drop U_add first in C and LLaDA2 first in D if forecasts exceed caps. Admit complete comparisons only. No automatic Phase C release.
