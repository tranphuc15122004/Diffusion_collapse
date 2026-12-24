# M3 with a two-sided boundary risk: first screen (written before the run, 2026-12-23)

**Why.** One stop token placed 2 positions after the first answer token removes about half of its entropy (pool/wall/PREREG_WALL.md).
M3 charges a stop only for content hidden on its right. In the stored runs it writes the first token with a stop at distance 1 or 2 in 48% of draws, and at distance >= 6 in 6%.

**Arms** (LLaDA-8B-Instruct, order only, token law and independence of draws as in M3; no extra forward pass)
| Arm | Change to M3 |
|---|---|
| m3 | none (alpha 3, gamma 18) |
| m3_left | left risk, 1/d squeeze, same weight 18 as the right risk: no new constant. **Primary** |
| m3_floor | P(leftmost open position is written) >= 0.05 x its content mass, from step 2 (constants taken from LFstart2) |
| m3_both | both |
| m3_guard | the 3 positions after the leftmost open one wait for it (width chosen on old logs by the literature notes) |
| lfstart2, tlc10, det | references in the same job |

**Data.** 50 CoverageQA questions (30 dev_touched + 20 val_unseen), prompt unified_fewshot, new seeds 2121 and 2222, 8 draws, 32 steps, 64 tokens. test_unseen not used.
These questions have been used many times, so this is a screen, not a confirmation.

**Read-out.** Paired per question against m3, bootstrap by question: accuracy, Recall@8, correct groups, groups at equal hits. Also the stop distance at which the first token is written.

**Rule.** An arm moves on only if groups CI > 0 or accuracy CI > 0 against m3 while the other axis has a point estimate >= 0.
If m3_left does not move the stop distance (share at distance <= 2 not lower than m3), the left term is dropped, whatever the scores.
Next stage for an arm that passes: 2 more seeds, chat prompt, InfChat and the Short suite (where M3 is strong), then Dream. No tuning of weights on these results.
f1488ba6147c1fff6c8cd99f6cf4eed0095f1259b4a6fce938f6bb698d82254b  experiments/reach_dev/po
576af3518bc0eff43a0e5b9303301f93dc71499d3bf32cde9cfc6099710a1da4  experiments/reach_dev/po
015fced4b10cb0171093861dbde5ba60951bfd2838fd3aec64310f3a1a89325f  experiments/reach_dev/po

## Result (2026-12-23, 800 cells, read after all were done)
| Arm | Acc | Recall@8 | Groups | Acc - m3 | Groups - m3 | Equal-hit - m3 | Stop within 2 when the first token is written |
|---|---|---|---|---|---|---|---|
| m3 | 67.0 | 7.76 | 1.45 | | | | .51 |
| m3_left (primary) | 63.5 | 7.73 | 1.47 | -3.50 [-7.75, .38] | +.02 [-.11, .16] | +.07 [-.05, .18] | .03 |
| m3_floor | 65.5 | 8.05 | 1.48 | -1.50 [-3.38, .12] | +.03 [-.11, .16] | +.04 [-.08, .15] | .31 |
| m3_both | 65.5 | 7.98 | 1.58 | -1.50 [-4.75, 1.62] | +.13 [-.02, .28] | +.16 [.03, .29] | .01 |
| m3_guard | 66.2 | 7.93 | 1.50 | -.75 [-4.62, 3.38] | +.05 [-.11, .22] | +.07 [-.06, .22] | .00 |
| lfstart2 | 65.8 | 8.27 | 1.51 | -1.25 [-3.62, 1.25] | +.06 [-.07, .20] | +.05 [-.05, .16] | .34 |
| tlc10 | 62.6 | 8.45 | 1.56 | -4.38 [-7.50, -1.50] | +.11 [-.06, .28] | +.10 [-.05, .25] | .36 |
| det | 69.0 | 6.30 | 1.19 | +2.00 [-1.88, 5.88] | -.26 [-.42, -.11] | -.19 [-.34, -.06] | .61 |

**No arm passes the rule.** The left term did what it was built for (stop within 2: .51 to .03) and gained nothing: changing the order moves along the accuracy/coverage line.
The earlier advantage of LFstart2 over M3 (30 DEV questions that had been used to select it) is not confirmed here: accuracy -1.25, recall +.50, both CIs contain 0.
