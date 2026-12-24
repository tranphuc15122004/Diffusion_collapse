# LFstart2 extensions, few-shot prompt (written before the run, 2026-12-23 15:45; the chat run of PREREG_LF2.md was still going and unread)

Same method, arms, constants and analysis as `PREREG_LF2.md`. Changes: prompt unified_fewshot, new seeds 9595 (GPU2) and 9696 (GPU0) on the A30 server, and the paper's EGI as a ninth arm (900 cells).
Why: LFstart2 misses the partner's accuracy gate (A3) with this prompt, so it is the harder case for accuracy, while the verdict signal is stronger here (AUC .74). The parts were developed on these questions with this prompt,
so this run repeats them live on new seeds; it is not evidence on new questions.

Criteria L1-L4 and S1 as before, plus
- L5: lf_vs - egi_paper: accuracy CI > 0 and Recall@8 point estimate >= 0.
- A3: lf_vs - det: lower bound of accuracy >= -3 with higher recall. Expected to fail.
Decision: lf_vs is called the extended method only if L1 and L2 hold in **both** prompts. Read only when all 900 cells are done. test_unseen not used, no constant changed.
Also: egi_paper with the chat prompt on seeds 9393 and 9494 (100 cells) as a reference for the Modal run; other GPU, so descriptive.

Prediction: L1, L2, L4, L5 met; L3 met on recall, accuracy side unsure; A3 fails.
83f526268860bbb4076f5d5cb305e466aae7dcd8b1550437a8e80e8d9fa242b0  experiments/reach_dev/pool/lf2plus/run_a30.py
0f3c69cd66455bfa0e1cb036b3adc76340f6edb7b312337ee427f60e6ae185ff  experiments/reach_dev/headstrat/run_hnr.py

## Result (2026-12-23, 900/900 cells, no errors, read after all were done)
| Arm | Acc | Recall@8 | Groups |
|---|---|---|---|
| **lf_vs** | 64.25 | **9.95** | 1.96 |
| lf_ss, no verdict | 62.00 | 9.19 | 1.87 |
| lf_v | 65.25 | 9.34 | 1.75 |
| lf_strat | 64.88 | 8.50 | 1.64 |
| lfstart2 | 65.50 | 8.07 | 1.53 |
| egi_paper | 55.38 | 9.79 | **1.99** |
| tlc_off32 | 64.88 | 8.03 | 1.43 |
| m3 | 66.25 | 7.87 | 1.42 |
| det | **67.88** | 7.04 | 1.20 |

- **L2 met:** lf_vs - lf_ss: accuracy +2.25 [.88, 3.88], groups +.09. The verdict works with this prompt.
- **L1 NOT met:** lf_vs - lfstart2: groups +.43 [.26, .60], recall +1.88 [.79, 2.99], but accuracy -1.25 [-3.62, 1.25], below the -1 limit.
- **L3 NOT met:** - tlc_off32: recall +1.92 [.69, 3.11], accuracy -.62 [-4.25, 2.88]. **L4 NOT met:** - m3: groups +.54 [.35, .75], accuracy -2.00 [-4.62, .50]. **S1 NOT met:** groups +.11 [-.02, .23].
- **L5 met:** - egi_paper: accuracy +8.88 [3.50, 14.88], recall +.16 [-1.30, 1.76]. **A3 fails** as predicted: - det accuracy -3.62 [-8.13, .75].
By the locked rule lf_vs is NOT the extended method: L1 and L2 do not both hold in either prompt (chat misses L2, few-shot misses L1), each narrowly.
Post hoc, both prompts together (`pooled.py`): lf_vs - lfstart2 accuracy -.06 [-1.56, 1.50], recall +1.83 [1.12, 2.56]; verdict (lf_vs - lf_ss) accuracy +1.88 [.81, 3.06]; - tlc_off32 recall +2.35 [1.46, 3.26], accuracy +.12;
- m3 recall +2.48 [1.60, 3.37], accuracy -.44; lfstart2 - m3 recall +.65 [.07, 1.20], groups +.17 [.09, .27], accuracy -.38.
