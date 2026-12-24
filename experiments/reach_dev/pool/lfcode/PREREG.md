# LFstart2 with an opening (draft of 2026-12-23, 23:10; locked only when the hashes below are filled in)

**Why.** LFstart2 keeps the leftmost open position alive while stop tokens compete for the canvas, and on 115 new questions it is the most accurate order-only rule. What it still loses is repeats: 64% of its eight drafts repeat a
correct answer, and 94-97% of the pairs with the same answer already share their first token. The first token is the answer. An order rule cannot change that: the law of the first token is widest on the empty canvas, and
eight independent draws from it still collide.

**Method `open`** (`opening.py`). From the empty canvas, the leftmost open position L is written at every step until the text of a draft is its own; then LFstart2 runs unchanged.
- *Law at L:* the 8 likeliest content tokens of the model's own nucleus (temperature 1, top-p .95), weight p^.5 x P(yes | question, text so far, token)^4, P(yes) being the same model's answer to "Is the proposed answer correct?".
  Stop tokens keep the probability they have in the reference sampler, so the opening does not change when a text ends.
- *Spread:* draft k uses u_k = (U + perm(k)) / 8 through the inverse CDF of its own law. Each draft on its own follows the stated law.
- *Until:* the text so far has probability at most 1/8. The u_k are 1/8 apart, so no other draft can share it from there on.
- *Cost:* the check scores at most 8 short rows per text on offer. At the first step the eight rows are identical, so seven of the eight row evaluations of that step are free.

**How the constants were chosen.** On development data only: replay of the first token on the 115 questions of `pool/newq` (both prompts), `sweep.py`, `sweep2.py`. Rule: as many different correct answers as possible while the replayed
accuracy stays within 1 point of `lf0_vs`. Picking on half of the questions and reading the other half gives the same gain (+.66 groups, -1.1 accuracy against +.67, -.8), so the choice is not fitted to single questions. No live run was used to tune them.

**What this changes in the shared protocol.** Kept: weights, prompt, number of steps and tokens, one configuration for all tasks, no labels, no reranking or discarding of drafts, the law of every token after the opening.
Changed, and to be declared: the law of the opening tokens, the independence of the eight drafts (their codes share one random number), and one short extra scoring call. LFstart2 itself stays the version that keeps every lock.

**What is borrowed.** Evenly spaced codes through the inverse CDF are arithmetic sampling (Vilnis et al., arXiv 2210.15458), known for left-to-right models; asking the model whether an answer is right is P(True) (Kadavath et al., arXiv 2207.05221).
Ours to defend: a diffusion model has no left-to-right prefix to code along, so the opening creates one, only while drafts can still coincide, and then hands the canvas back to the order rule; stop probabilities stay untouched meanwhile.

## Development results (questions the constants were chosen on, so optimistic)
115 questions of `newq`, few-shot, seed 1, against the stored arms (seeds 1 and 2, paired on seed 1), read 23:17:

| Arm | Acc | Recall@8 | Groups | open minus this arm: accuracy | recall |
|---|---|---|---|---|---|
| **open** | **94.24** | **31.93** | 3.59 | | |
| lfstart2 | 93.86 | 20.70 | 2.29 | -.43 [-2.61, 1.96] | +11.41 [8.68, 14.20] |
| lf0_vs | 93.48 | 25.41 | 2.86 | +.87 [-.76, 2.61] | +6.26 [4.57, 8.00] |
| m3 | 91.58 | 19.32 | 2.12 | +3.48 [.65, 6.63] | +13.30 [10.85, 15.81] |
| tlc_off32 | 91.14 | 19.83 | 2.17 | +1.96 [-.43, 4.67] | +11.53 [9.24, 13.87] |
| fjs_p | 89.51 | 31.83 | 3.69 | +4.35 [2.07, 6.74] | +.19 [-3.29, 3.69] |
| det | 88.32 | 15.45 | 1.65 | +5.98 [1.52, 10.87] | +16.29 [14.03, 18.61] |
| egi_paper | 87.34 | 21.98 | 2.43 | +6.41 [3.59, 9.35] | +9.89 [7.41, 12.48] |
| list8 (one prompt asking for eight answers) | 44.89 | 30.67 | 3.18 | +49.35 | +1.26 [-3.88, 6.23] |

A draft writes 2.6 tokens in the opening on average (at most 15); 13 short rows are scored per question.

Chat prompt, 115 questions (read 23:26; the first 78 were read at 23:21, before the lock, and said the same), and both prompts pooled:

| Arm | Chat: Acc / Recall@8 / groups | Pooled: Acc / Recall@8 / groups | open minus this arm, pooled: accuracy | recall |
|---|---|---|---|---|
| **open** | **90.00 / 30.78 / 3.43** | **92.12 / 31.35 / 3.51** | | |
| lfstart2 | 89.67 / 19.68 / 2.16 | 91.77 / 20.19 / 2.22 | -.11 [-2.17, 2.07] | +11.53 [9.41, 13.68] |
| lf0_vs | 89.35 / 25.11 / 2.83 | 91.41 / 25.26 / 2.84 | +.76 [-.76, 2.50] | +5.95 [4.41, 7.54] |
| tlc_off32 | 89.78 / 18.44 / 2.06 | 90.46 / 19.13 / 2.11 | +1.20 [-.98, 3.42] | +12.16 [10.20, 14.17] |
| m3 | 89.18 / 17.95 / 1.97 | 90.38 / 18.63 / 2.04 | +2.17 [-.05, 4.51] | +12.97 [10.93, 15.08] |
| det | 82.88 / 13.24 / 1.43 | 85.60 / 14.34 / 1.54 | +6.03 [2.39, 9.84] | +16.65 [14.79, 18.54] |
| egi_paper | 80.33 / 24.93 / 2.78 | 83.83 / 23.46 / 2.61 | +7.55 [5.27, 10.00] | +7.92 [6.03, 9.88] |
| list8 | 46.36 / 31.32 / 3.26 | 45.62 / 31.00 / 3.22 | +45.76 | +.03 [-4.73, 4.66] |

## Final test (locked 2026-12-23, before any model saw these questions; hashes below)
Closed questions: the first 120 of the 183 in `newq2`, ordered by the hash of their id, both prompts, seed 1. The other 63 stay unopened. Arms in the same job: open, lfstart2, egi_paper, tlc_off32, m3, det. LLaDA-8B-Instruct, bf16. Each question runs all its arms on one
card: three to four fifths on two A30 cards, the rest on a cloud A100 (the runner reproduces the same cells on both). The size was cut from 183 to 120 at 23:22 because the user asked for speed; at the effects seen in development it still separates the arms.
Open-ended: 60 prompts of `newopen`, chat prompt, seed 1, arms open, lfstart2, egi_paper, tlc_off32, m3, after `open` has run on the partner's 30 dev prompts.
Scores: `final.py`, paired by question, 95% bootstrap intervals over questions (20,000 resamples). The verdict is read on the complete sample; an earlier look may be reported as such and changes nothing. Whatever comes out is reported.

Improvement of LFstart2 (the method is accepted if N1, N4 and N5 hold):
- **N1** open - lfstart2, both prompts pooled: Recall@8 interval above 0; accuracy difference >= -2 points with lower bound >= -4.
- **N4** open-ended, `newopen`: SVP of open - lfstart2 >= 0 with lower bound >= -.01.
- **N5** guard rails: at least 85% of the answers to the 24 short prompts obey the prompt, and no more than 3 points below lfstart2; 4-gram repetition below .02 on both suites.

Better than every baseline (claimed only if these hold as well):
- **N2** against each of egi_paper, tlc_off32, m3, det: Recall@8 interval above 0, pooled and in each prompt separately; accuracy lower bound >= -3 (the partner's margin), pooled.
- **N3** accuracy above egi_paper, interval above 0, pooled.

Reported next to them, no bar set: SVP of open against m3, tlc_off32 and egi_paper; equal-hit; seconds per question; extra rows scored.

LFstart2 itself, which keeps every lock of the partner (second reading of the result on `newq`, same bar): **L1** lfstart2 - det, - m3, - tlc_off32: Recall@8 interval above 0 with accuracy lower bound >= -3, pooled.

Second model, Dream-v0-Instruct-7B, same rule and constants, nothing tuned on it: the same 120 questions, chat prompt, seed 1, same six arms, as many questions as 45 minutes of one A100 allow (hash order).
- **D1** open - lfstart2 and open - egi_paper: Recall@8 interval above 0; accuracy lower bound >= -4. Only if D1 holds may the paper say that the opening works on both models.

After the verdict, on development questions (`newq`, seed 1), to say what each part does: open_once (one split instead of "until the text is its own"), open_nocheck (no self-check), open_indep (independent codes), open_det (confidence order after the opening), codes (LFstart2 with only the draws spread, every token law unchanged).
And on the 30 DEV questions of the partner's table (seeds 101 and 202), where all seven official baselines have scores: open and lfstart2.

Hashes (first 12 hex digits of sha256):
- `lfcode/opening.py` 81f817ca0017
- `lfcode/split.py` b47b48423f5a
- `lfcode/run_open.py` 8b889995488b
- `lfcode/run_split.py` 7131e32fe9a3
- `lfcode/run_open_dream.py` e2e5ca21c210
- `lfcode/final_job.py` 772f01cacb14
- `lfcode/dream_job.py` 8d1ed516c075
- `lfcode/final.py` c780d9ed8e7f
- `lfcode/embed.py` 3fc232a3a17c
- `m3plus/verdict.py` 5e397c1b6435
- `m3lf/policy.py` 7d8d9f146a38
- `m3lf/run.py` a994cbbce105
- `m3lf/run_ref.py` 3b8b62ed8056
- `m3lf/run_many.py` ef2d2f62898e
- `m3lf/run_base.py` 12ec899d4c99
- `m3lf/analyze.py` 755bb2219cc9
- `m3lf/open_text.py` 21bb13fac717
- `newq2/newq2.jsonl` 94e1224d5298
- `newopen/newopen.jsonl` 131887d99262

# Results (written after the lock; nothing above was changed except where the text says so)

## Dream, 120 new questions, chat prompt (720/720 cells, A100, read 2026-12-24 00:19): D1 MET
| Arm | Acc | Recall@8 | Groups | open minus this arm: accuracy | recall | equal-hit |
|---|---|---|---|---|---|---|
| **open** | 85.00 | **33.17** | **3.28** | | | |
| lfstart2 | 85.52 | 22.49 | 2.24 | -.52 [-3.85, 3.02] | +10.68 [8.37, 13.07] | +.96 [.76, 1.16] |
| tlc_off32 | 85.31 | 23.06 | 2.25 | -.31 [-4.38, 3.85] | +10.11 [7.59, 12.68] | +.91 [.68, 1.13] |
| m3 | 81.98 | 22.12 | 2.18 | +3.02 [-.94, 7.19] | +11.05 [8.51, 13.60] | +.93 [.72, 1.14] |
| egi_paper | 67.40 | 25.92 | 2.48 | +17.60 [13.23, 22.08] | +7.25 [4.96, 9.59] | +.35 [.17, .52] |
| det | 43.54 | 10.55 | .97 | +41.46 [34.58, 48.23] | +22.62 [19.90, 25.49] | +.82 [.65, .99] |

Nothing was tuned on Dream: three development questions were run once to test the wiring.

Note on "until": the claim that no two drafts leave the opening with the same text is exact when the law at L depends only on the text before it. Later positions already written by LFstart2 can change that law, so it is approximate in practice: of 1,587 drafts that left with probability <= 1/8 (both models), one equalled another. About 65% of the drafts never get there because their short answer ends first; those are the repeats that remain.

Cost on the same cards: 8.70 s per question against 8.45 s for lfstart2 and 8.96 s for m3 (A30); 4.99 / 4.83 / 5.06 s (A100); Dream 4.16 / 4.04 / 4.33 s. 16 to 17 short rows scored per question, 2.8 tokens written per draft in the opening.

## LLaDA, 120 new questions, both prompts (1,440/1,440 cells, read 2026-12-24 00:36)
| Arm | Pooled: Acc / Recall@8 / groups | Few-shot | Chat | open minus this arm, pooled: accuracy | recall | equal-hit |
|---|---|---|---|---|---|---|
| **open** | 84.74 / **32.68** / **3.17** | 89.06 / 33.52 / 3.23 | 80.42 / 31.83 / 3.11 | | | |
| lfstart2 | 85.73 / 22.31 / 2.16 | 87.60 / 22.51 / 2.17 | 83.85 / 22.11 / 2.16 | -.99 [-3.91, 1.88] | +10.37 [8.32, 12.53] | +.95 [.75, 1.15] |
| m3 | 86.25 / 20.76 / 1.98 | 87.19 / 21.21 / 1.99 | 85.31 / 20.31 / 1.96 | -1.51 [-4.69, 1.56] | +11.92 [9.87, 14.05] | +1.11 [.93, 1.31] |
| tlc_off32 | 84.53 / 20.61 / 1.98 | 85.83 / 20.98 / 1.98 | 83.23 / 20.25 / 1.98 | +.21 [-2.97, 3.39] | +12.06 [9.87, 14.38] | +1.09 [.90, 1.27] |
| det | 82.24 / 15.31 / 1.42 | 85.42 / 15.40 / 1.43 | 79.06 / 15.21 / 1.41 | +2.50 [-1.67, 6.77] | +17.37 [14.92, 19.89] | +1.46 [1.26, 1.66] |
| egi_paper | 74.64 / 22.23 / 2.20 | 78.02 / 21.28 / 2.11 | 71.25 / 23.18 / 2.28 | +10.10 [6.88, 13.39] | +10.45 [8.20, 12.75] | +.74 [.56, .92] |

- **N1 MET.** Recall interval above 0; accuracy -.99, lower bound -3.91 against a limit of -4. The accuracy half passes narrowly.
- **N2 NOT MET.** Recall is above all four baselines, pooled and in each prompt. Accuracy is within the 3-point margin of egi_paper, tlc_off32 and det, but against m3 the lower bound is -4.69: not shown. In the chat prompt alone accuracy is below m3 (-4.90 [-9.06, -.62]).
- **N3 MET.** Accuracy above egi_paper by 10.10 [6.88, 13.39].
- **L1 MET.** LFstart2 itself, which keeps every lock: recall over det +7.00 [5.46, 8.62], m3 +1.55 [.57, 2.55], tlc_off32 +1.69 [.40, 3.02]; accuracy +3.49 [.57, 6.51], -.52 [-2.24, 1.15], +1.20 [-.83, 3.28]. This repeats the result on the 115 earlier questions.
- Development was optimistic about accuracy, as expected: -.11 there, -.99 here. The recall gain held (+11.53 there, +10.37 here).
- Where accuracy goes in the chat prompt: drafts whose first token the model itself doubts (P(yes) between .3 and .65) are 28% of the drafts here against 18% in development, and only 56% of them are right against 76%.
- Partner's own bar for closed questions (recall above every baseline, accuracy at most 3 points below Det): met on Dream and on LLaDA pooled over prompts (lower bound -1.67); on LLaDA chat alone the lower bound is -4.38 with 120 questions and .00 with the 115 development questions added.

## Open-ended text, the partner's 30 development prompts, chat, seeds 101 and 202, LLaDA (read 2026-12-24 00:55; reference only, no locked criterion uses it)
| Arm | SVP | open minus this arm, by prompt |
|---|---|---|
| **open** | **.2084** | |
| egi_paper | .1646 | +.0438 [.0243, .0647] |
| tlc10 | .1637 | +.0447 [.0187, .0744] |
| lfstart2 | .1590 | +.0494 [.0148, .0850] |
| m3 | .1566 | +.0519 [.0260, .0806] |
| official TLC / EOSER / TCT / TAPS (fixed) / DAEDAL / SRD | .1501 / .0982 / .0949 / .0897 / .0884 / 0 | partner's cells or table |

Distinct valid texts per prompt 4.50, against 3.42 for egi_paper and 3.40 for lfstart2. Valid pairs .885. 4-gram repetition .0063 (lfstart2 .0035; limit .02). Only about three opening tokens differ from lfstart2, yet the 128-token texts move this far apart.
Texts read by eye: the openings vary; some wording is rough, and one reply is of the "As an AI language model" kind. On one prompt lfstart2 gave refusals or empty texts where open gave ideas.

The next version of the rule and its locked test-set run are in [PREREG_BUDGET.md](PREREG_BUDGET.md).

## N5 and N4 of `open` (read 2026-12-24 07:08)
- **N5 NOT MET.** 24 short prompts x 2 seeds, LLaDA, chat: 88.02% of the answers obey the prompt (at least 85% needed: fine), but LFstart2 has 94.27%, so `open` is 6.25 points below it [-13.54, .52]; at most 3 were allowed. 4-gram repetition is 0.
- **N4 not decided.** 204 of the 300 `newopen` cells exist; they have not been scored or read, and the prompts are kept for a later version.
- With N5 missed, `open` is not accepted by its own rule. The main version is `budget` (PREREG_BUDGET.md): 93.49% on the same short prompts, .78 below LFstart2 [-4.17, 3.39] and 3.39 below m3 [-6.77, -.52].

Parts of `open`, first questions of the 120 opened ones, LLaDA, chat, seed 1; the run was cut at 07:05, so only 35 or 36 questions: without the model's own check accuracy falls by 10.76 [5.56, 15.97] and recall rises by 4.05 [-.04, 8.39]; with independent drafts recall falls by 5.97 [1.20, 10.93] at equal accuracy; coding only the first token changes little (accuracy +2.14 [-.71, 5.36], recall -1.19 [-2.93, .54]).
