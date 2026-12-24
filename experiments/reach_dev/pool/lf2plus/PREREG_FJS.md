# FJS: fill, judge, spread (locked 2026-12-23 before any run on the new questions)

**Why.** On the 50 dev/val questions, 95% of LF0's wrong draws have a wrong first token, and its nucleus (T .6, top-p .95) holds a median of 5 first tokens, fewer than the 8 draws. The top 32 tokens of the model's own law hold 8.2 distinct correct answers per question, the nucleus 3.0.

**Method** (`wide.py`), at step 0 of LFstart2, before any stop token exists:
1. candidates: 16 most likely first tokens of the model's own law;
2. fill: each answer is completed by 2 greedy passes on a 16-mask canvas;
3. judge: c = P(yes | question, whole answer), same Yes/No prompt as before;
4. spread: distinct answers from the best c down, as many as keep mean c at or above the floor = mean c under the sampling law; left-over draws repeat from the best.
Then LFstart2 goes on unchanged. No labels, no training. `fjs` ranks by c; `fjs_p` ranks by c x p^.25 (more careful). Extra work: 32 rows of 16 masks + 16 judge rows per question.

**How it was chosen.** Replay on the candidate table of the 50 questions, chat prompt (`replay.py`). Fill depth 1/2/3/all, 16/24/32 candidates and p-weights 0/.1/.25/.5 were compared there, so results on those 50 questions are exploratory.

**Test.** 115 new closed-set questions (`pool/newq/newq.jsonl`, sha256 e41b9375ab7f...), written before any model saw them, none used above. LLaDA-8B, both prompts, seeds 1 and 2, arms fjs, fjs_p, lf0_vs, lfstart2, m3, det, tlc_off32 (authors' code), egi_paper, list8 (one greedy answer listing eight). Scores are read only when a prompt's run is complete.

**Criteria**, per prompt, bootstrap by question. "Beats X" = recall and groups CI > 0 and accuracy difference >= -1.
- F1: fjs beats lfstart2. F2: fjs beats every baseline (m3, det, tlc_off32, egi_paper, list8). F3: fjs beats lf0_vs.
- A3 (partner's gate, reported): lower CI bound of accuracy - det >= -3.
- FJS is the method only if F1 and F2 hold with both prompts. If fjs fails and fjs_p holds, fjs_p is reported as the secondary arm that worked, not as a planned win.
- Gold answers are fixed. Mistakes found later are listed and re-scored for all arms as a sensitivity check only.
- No constant is changed after this run.
dc7557c284feded425d11986c62ffa09d95602e56271d35f24055fcdba96bab7  experiments/reach_dev/pool/lf2plus/wide.py
b948059838cdf86c48e6fa8e0c1b9cf5e202cb7e8856e625f4166dd3082f1568  experiments/reach_dev/pool/lf2plus/run_wide.py
1a8fd17846457033b3fe8a44cbd25065cb9ecba63479546710372b062bc1d704  experiments/reach_dev/pool/lf2plus/probe2.py
247685abb44bbb89b6f6c7ce2d2ad5664f9b01ec7792cfdf1f61ffbdb8c4d903  experiments/reach_dev/pool/lf2plus/probe.py
4ae8bf17074a57940d3069eaed87c4185d445c82c5473ccf9dd6d0b357271130  experiments/reach_dev/pool/lf2plus/analyze_fjs.py
e41b9375ab7fd39a305b2713c23269e1c118065b23ecdff1b19e29c24b9bf0bf  experiments/reach_dev/pool/lf2plus/../newq/newq.jsonl

## Implementation check on the 50 old questions (chat, seed 9393, 100/100 cells; exploratory, the design was chosen on these questions)
| Arm | Acc | Recall@8 | Groups |
|---|---|---|---|
| **fjs** | 63.25 | **17.31** | **3.32** |
| fjs_p | **65.75** | 14.57 | 2.62 |
| lf0_vs | 61.50 | 11.67 | 2.14 |
| lfstart2 | 60.25 | 8.74 | 1.58 |
| m3 | 60.75 | 7.82 | 1.38 |
| tlc_off32 | 61.25 | 7.63 | 1.26 |
| det | 58.00 | 6.38 | 1.06 |

Replay had predicted 62.0 / 3.28 and 64.8 / 2.64. fjs - lfstart2: accuracy +3.00 [-3.25, 9.25], recall +8.57 [6.38, 10.88]. The other arms are the earlier runs with the same seed.

## Result, new questions, few-shot (2070/2070 cells, A30, read 2026-12-23 20:38): F1, F2 and F3 FAIL
| Arm | Acc | Recall@8 | Groups | s/question |
|---|---|---|---|---|
| lfstart2 | **93.86** | 20.70 | 2.29 | 10.5 |
| lf0_vs | 93.48 | 25.41 | 2.86 | 10.6 |
| m3 | 91.58 | 19.32 | 2.12 | 11.0 |
| tlc_off32 | 91.14 | 19.83 | 2.17 | 8.5 |
| fjs_p | 89.51 | 31.83 | 3.69 | 11.5 |
| det | 88.32 | 15.45 | 1.65 | 10.0 |
| egi_paper | 87.34 | 21.98 | 2.43 | 8.7 |
| fjs | 86.47 | **36.41** | **4.21** | 11.6 |
| list8 | 44.89 | 30.67 | 3.18 | 2.4 |

- F1 fails: fjs - lfstart2 accuracy -7.39 [-10.49, -4.46], recall +15.71 [12.49, 19.08].
- F2 fails: accuracy is lower than m3 (-5.11 [-8.10, -2.17]) and tlc_off32 (-4.67 [-7.77, -1.63]); det -1.85 [-6.68, 3.26]; list8 recall +5.74 [-0.33, 11.55]. Only egi_paper is beaten by the rule.
- F3 fails: fjs - lf0_vs accuracy -7.01 [-9.95, -4.24], recall +11.00 [8.21, 13.94].
- fjs_p fails too: accuracy -4.35 [-6.96, -1.79] vs lfstart2, -3.97 [-6.09, -1.90] vs lf0_vs, -2.07 vs m3, -1.63 vs tlc_off32.
- **By the locked rule FJS is not the method** (it needed both prompts), whatever the chat run says.
- list8 gives 4.55 answers per question, 79% of them right; its accuracy counts missing answers as wrong. At an equal number of correct answers it holds more groups than fjs (fjs - list8 -0.80 [-1.12, -0.50]).

**Why (post hoc).** The judge is too kind to rare answers. fjs draws from inside the sampling nucleus: mean P(yes) .865, right 92.7%; from outside: P(yes) .803, right 77.5%. The floor compares P(yes) with P(yes), so it does not see this gap. It hurts on these questions because the plain law is already right 94% of the time; on the 50 old ones it is right about 62%.

## LF0 on the same new questions, few-shot (LF0 was fixed before these questions existed; this comparison was not one of the locked criteria)
| lf0_vs minus | Acc | Recall@8 | Groups |
|---|---|---|---|
| lfstart2 | -0.38 [-2.34, 1.63] | +4.71 [3.06, 6.40] | +0.57 [0.40, 0.75] |
| m3 | +1.90 [-0.33, 4.29] | +6.10 [4.33, 7.93] | +0.73 [0.53, 0.94] |
| det | +5.16 [0.87, 9.89] | +9.97 [8.28, 11.76] | +1.21 [1.01, 1.42] |
| tlc_off32 | +2.34 [0.16, 4.62] | +5.58 [3.87, 7.38] | +0.69 [0.50, 0.89] |
| egi_paper | +6.14 [3.75, 8.75] | +3.43 [1.71, 5.27] | +0.42 [0.24, 0.61] |
| list8 | +48.59 [42.34, 54.78] | **-5.26 [-10.61, -0.13]** | -0.33 [-0.86, 0.19] |

By the same "beats" rule LF0 beats lfstart2 and every sampling baseline, and holds A3; it loses recall to list8 (one prompt asking for eight answers).

## Deviation (chat run)
Seed 1 ran on Modal A100 as planned. The seed 2 run on Modal was cut at 176/1035 cells when the laptop slept; seed 2 was then run in full (all 9 arms) on the A30 and the 176 cells are not used. Decided before any chat score was read.

## Result, new questions, chat prompt (2070/2070 cells, seed 1 on A100, seed 2 on A30, read 2026-12-23 21:35): F1, F2 and F3 FAIL again
| Arm | Acc | Recall@8 | Groups |
|---|---|---|---|
| tlc_off32 | **89.78** | 18.44 | 2.06 |
| lfstart2 | 89.67 | 19.68 | 2.16 |
| lf0_vs | 89.35 | 25.11 | 2.83 |
| m3 | 89.18 | 17.95 | 1.97 |
| fjs_p | 85.92 | 30.11 | 3.55 |
| det | 82.88 | 13.24 | 1.43 |
| fjs | 82.17 | **35.12** | **4.06** |
| egi_paper | 80.33 | 24.93 | 2.78 |
| list8 | 46.36 | 31.32 | 3.26 |

- fjs - lfstart2: accuracy -7.50 [-10.65, -4.35], recall +15.44 [12.69, 18.27]. fjs beats only det and egi_paper by the locked rule. fjs_p: accuracy -3.75 [-6.52, -.98]. **FJS is closed.**

## Both prompts pooled (230 question x prompt pairs, four runs each question). Not a locked criterion: LFstart2 and LF0 were fixed before these questions existed, but these contrasts were chosen afterwards.
| Method minus baseline | Acc | Recall@8 | Groups | Equal-hit |
|---|---|---|---|---|
| lfstart2 - det | +6.17 [3.26, 9.21] | +5.85 [4.55, 7.17] | +.68 [.55, .81] | +.46 [.36, .56] |
| lfstart2 - m3 | +1.39 [.19, 2.64] | +1.56 [.75, 2.40] | +.18 [.09, .27] | +.15 [.07, .24] |
| lfstart2 - tlc_off32 | +1.30 [.08, 2.58] | +1.06 [.24, 1.92] | +.11 [.02, .20] | +.09 [.01, .18] |
| lfstart2 - egi_paper | +7.93 [5.79, 10.14] | -3.26 [-4.42, -2.12] | -.39 [-.51, -.27] | -.45 [-.56, -.34] |
| lf0_vs - det | +5.82 [2.39, 9.38] | +10.92 [9.30, 12.54] | +1.30 [1.12, 1.48] | +1.00 [.84, 1.15] |
| lf0_vs - m3 | +1.03 [-.68, 2.77] | +6.63 [5.13, 8.14] | +.80 [.63, .97] | +.74 [.59, .89] |
| lf0_vs - tlc_off32 | +.95 [-.76, 2.72] | +6.13 [4.68, 7.62] | +.73 [.57, .89] | +.69 [.54, .84] |
| lf0_vs - egi_paper | +7.58 [5.49, 9.78] | +1.81 [.51, 3.09] | +.23 [.10, .37] | +.11 [-.01, .23] |

- LFstart2 (order only, token law kept) is better than det, M3 and official TLC on both accuracy and recall; it trades recall for accuracy against EGI.
- LF0 (changes the law of the first token, asks the model a yes/no question) is ahead of every sampling baseline on recall at equal or higher accuracy.
