# Gate 1 decision and proposed Stage II validation plan

13 December 2026 · R5 pilot · No change to the recorded Gate 1 verdict

## Confirmed

All measured Short32 arms cleared 0.85 on both models. PL10 cleared the joint point screen. The automated branch in `scripts/analyze_phase2b1.py` checks PL10, PL15 and PL20. PL05 has no Short32 measurement. The joint RED check precedes M3 protection. Treat any InfChat follow-up as an exploratory override.

## Exploratory

Dream M3 gained 2 hits and 1 group over PL15. Hits and accuracy measure the same outcome at fixed K. The paired accuracy difference was +1.25 pp (95% interval −3.12 to +5.63), recall +0.538 pp (permutation p = 0.436). Equal-hit rarefaction favored PL15 by 1.12 groups. M3 had 38 occluded committed tokens. See [the summary](../phase2b1_gate1_summary.json).

LLaDA PL15 → A2 changed the first selected pair in 160/160 draws and lost seven groups on five prompts. A2 → M2 changed the first pair in 1/160 draws, changed 16 final texts and lost one group each on 012 and 116. M2 and M3 returned identical texts. The independent sampling unit for uncertainty is the prompt. The seven RAC arms share random draws.

## Failed / incomplete

No RAC arm cleared the joint gate. LLaDA needs 100/160 hits to meet the point margin against Det at 104. PL10 landed exactly at 100, PL15 at 99, M2b at 98. Require a separate recall check. A point pass alone cannot establish non-inferiority.

## Highest verified rung

R5, short pilot on validation data. The [Gate 1 report](../PHASE2B1_GATE1_REPORT.md) covers one seed. No R6 full-study claim follows.

## Evidence gaps

The multiplier in `src/rac_sampler.py` caps each selection separately. For each prompt and phase in `item_metrics/*.json`, let n be n_steps and m the five-decimal mean policy_kl_vs_q0. KL is nonnegative, so at most floor(n × (m + 0.000005) / 0.10) steps in that cell could exceed 0.10. Summing over the 60 cells per LLaDA arm gives upper bounds of 0 for A2, 85 for M2, 31 for M2b and 87 for M3 out of 5,120 recorded steps each. These bounds apply to the recorded paths only. Dream M3 early mean KL was 0.11492. Log uncapped step maxima, exceedance counts and first differing draws before commissioning a cap sweep.

The LLaDA replay cited in the question uses strict PL20 reference states, K=4 and RAC(6,6) with PL15, under the legacy risk calculation. Comparing like with like gives KL 0.2989 vs 0.0177 and expected utility 0.1488 vs 0.0068 for InfChat vs CovQA. These are proxies. In the online LLaDA M2b CovQA trajectories 243/307 tokens strictly before the first stop were committed at steps 17–32, and all 160 draws placed a stop somewhere at step 1. EW can change late choices while leaving early boundaries intact.

## Recommended next

Use only the 20 validation IDs per dataset from `configs/split_manifest.json`. Keep seed 42, K=8, batch 8, BF16, pre-top-p ranking, rank and sample temperature 0.6, the pinned B1 model revisions and B1 prompt modes. Stage I InfChat bridge used post-top-p ranking. Generate fresh Det anchors. Use separate output directories. No model or sampler edits are required for these arms.

| Task | Models | New arms |
|---|---|---|
| InfChat, L=128 T=64 | Both | Det, pair PL15, M3 |
| CovQA, L=64 T=32 | LLaDA | pair PL15, pair PL10, EW pair PL10, EW M2b |
| CovQA, L=64 T=32 | Dream | pair PL15 |

Use `scripts/run_benchmark.py` with `--alg strict_tpp --alg-temp 0`. Det leaves RAC off. Pair controls set `--rac-enable --rac-prior pl15 --rac-alpha 0 --rac-gamma 0` with pl10 substituted where indicated. M3 uses pl15 and (3,18), M2b uses pl10 and (3,6). Both EW arms add `--rac-early-window-frac 0.5`. Leave eta_h, KL cap and token hazard off. Check zero KL for controls and match the first 16 unmask steps of each EW arm to its full counterpart. Reuse B1 full M2b. Compare the two EW arms to isolate RAC, each EW arm against its full counterpart to measure the window, and pair PL15 against B1 PL15 and A2 to separate sampler and tilt. Retain native PL as the external baseline.

Screen InfChat on SVP against Det and pair PL15, reporting valid-pair probability, conditional dissimilarity, Clean, empty, under 12 words and Rep4. If a quality tradeoff appears, report it. Do not promote from KL. Keep an EW-only recovery separate from evidence for RAC. If EW and EW-RAC tie, prefer EW alone. Require a new Short32 check for any new finalist. No validation rescue unlocks a test run by itself.

### Proposed spending limits

From [Dream timing](../../stage1_premethod/timing_dream_block.json), [LLaDA timing](../../stage1_premethod/timing_llada_block.json) and both B1 timing logs, allow 235–250 s per warm InfChat arm, plus 28–36 s per pair arm extrapolating the B1 overhead to 64 steps. Budget 134 s per CovQA arm and 100–235 s total for cold starts and session overhead. The proposed block estimates (6 × base + 4 × pair overhead + 5 × 134 + startup) × 9.59 / 3600 = 6.11–6.79 CU. The original 16 InfChat plus 3 CovQA jobs would cost about 11.8–12.9 CU even at 20 prompts. These are estimates.

| Stage | CU ceiling | Release condition |
|---|---:|---|
| II-B2 | 8 | Run the screen above. End the runtime by 48 billed minutes at the observed rate. |
| II-C | 18 | One finalist per model at most. Run Det, matched control and finalist on both tasks for seeds 43 and 44. Fill missing seed 42 cells first. Freeze choices before replication and distinguish seed 42 selection from fresh-seed estimates. |
| II-D | 8 | Only for survivors. Verify Short32, a strong external comparator such as TLC, and one unresolved ablation if affordable. |
| Contingency | 4 | Only for a specific unresolved decision or failed run. |
| Untouched cushion | 3.46 | Keep above the 97.57 Phase C reserve. |

Check live balance and rate before every job. Count idle, downloads and retries. End the runtime at the earlier of the block cutoff or 101.03 remaining CU, allowing time for shutdown. Skip any job whose conservative duration plus shutdown would cross either cutoff. If billing cannot be monitored, pause. No billing enforcement is installed by this note.
