# RCD v2 (DEV 0.1) Fail-Closed Evaluation Report

- **Process Status:** `DIAGNOSTIC_ONLY` (`production_verdict_allowed=False`, `main=88/88`, `ablation=0/48`, `f0=True`, `f2=False`, `endpoints=False`, `any_uncertified=False`)
- **Zero-Leakage DEV Audit:** `clean_zero_leakage=True` (`non_dev_touched=0`, `sealed_short_file_opened=False`, `unexpected=0`, `flagged_splits=0`)
- **RCD v2 Config Hash:** `94dd95c2fd72df39`

- **DIAGNOSTIC_ONLY Scope Restrictions:** `['mixed_hardware_qctrl_s202_l4_batch2']`

## 0. Incomplete / Invalid / Uncertified Audit

- **Missing / Undefined Endpoints:** `['B1_rollout_dream_covqa_vs_a2_cp15_risk18:nonfinite', 'B1_rollout_dream_covqa_vs_q_ctrl_v2:nonfinite', 'B2_rollout_dream_infchat_vs_b2_m3_rac318:nonfinite', 'B2_rollout_dream_infchat_vs_q_ctrl_v2:nonfinite', 'B1_fork_dream_covqa_first_eligible:missing', 'B1_rollout_llada_covqa_vs_a2_cp15_risk18:nonfinite', 'B1_rollout_llada_covqa_vs_q_ctrl_v2:nonfinite', 'B2_rollout_llada_infchat_vs_b2_m3_rac318:nonfinite', 'B2_rollout_llada_infchat_vs_q_ctrl_v2:nonfinite', 'B1_fork_llada_covqa_first_eligible:missing']`

## 1. F0 Replay & Per-Model × Task Q_ctrl Matching Audit

| Model / Task | `tau'` | `lam'` | `target_kl` | `ach_kl` | `err_kl` (`pass`) | `target_rbar` | `ach_rbar` | `err_rbar` (`pass`) | `residual_rexact` | `matching_pass` |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- | ---: | :---: |
| `dream/coverageqa` | 0.1959 | 21.5548 | 0.11975 | 0.11975 | -0.00000 (True) | 0.003158 | 0.003158 | -0.000000 (True) | -0.000000 | `True` |
| `dream/infinity_chat100` | 0.1754 | 24.5400 | 0.02260 | 0.02260 | -0.00000 (True) | 0.001982 | 0.001982 | -0.000000 (True) | +0.000003 | `True` |
| `llada/coverageqa` | 0.2593 | 30.6371 | 0.01771 | 0.01771 | -0.00000 (True) | 0.000115 | 0.000115 | -0.000000 (True) | -0.000000 | `True` |
| `llada/infinity_chat100` | 0.1716 | 28.3587 | 0.01616 | 0.01616 | +0.00000 (True) | 0.001145 | 0.001145 | +0.000000 (True) | -0.000005 | `True` |

## 2b. Per-Model Main Arm Summary (InfChat / CoverageQA / Short24 / Resources)

| Model / Arm | Inf SVP | `P(both)` | `Cond Dissim` | `Distinct-K` (G/CC) | Cov Recall@8 | Cov Acc | Short24 | NFE (Inf) | VRAM GB | Wall s (Inf) | v2 Act Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dream/rcd_v2` | 0.1512 | 0.7333 | 0.2048 | 3.50/3.02 | 7.27% | 60.62% | 0.9115 | 64.0 | 24.22 | 506.9 | 0.969 |
| `dream/a2_cp15_risk18` | 0.1414 | 0.6327 | 0.2126 | 3.40/3.02 | 6.79% | 59.79% | 0.9193 | 64.0 | 24.22 | 418.4 | — |
| `dream/b0_det` | 0.1068 | 0.5917 | 0.1894 | 2.48/2.13 | 6.24% | 60.42% | 0.9193 | 64.0 | 24.21 | 359.5 | — |
| `dream/b2_m3_rac318` | 0.1434 | 0.6631 | 0.2173 | 3.45/2.92 | 8.19% | 62.08% | 0.9349 | 64.0 | 24.21 | 411.7 | — |
| `dream/rcd05` | 0.1480 | 0.7208 | 0.2113 | 3.52/3.12 | 7.40% | 61.88% | — | 64.0 | 24.22 | 423.1 | — |
| `dream/q_ctrl_v2` | 0.1310 | 0.6244 | 0.2019 | 3.37/2.83 | 7.92% | 61.88% | — | 64.0 | 24.22 | 1206.0 | — |
| `dream/b1_pl15` | 0.1319 | 0.5768 | 0.2107 | 3.42/3.08 | 7.65% | 62.29% | — | 64.0 | 24.21 | 413.4 | — |
| `dream/egi` | 0.2025 | 0.8506 | 0.2408 | 4.45/4.03 | 7.46% | 55.00% | — | 64.0 | 24.79 | 361.0 | — |
| `dream/tlc10` | 0.1653 | 0.7488 | 0.2215 | 3.90/3.45 | 7.74% | 63.12% | — | 64.0 | 24.21 | 368.0 | — |
| `llada/rcd_v2` | 0.1504 | 0.7935 | 0.2127 | 3.23/2.87 | 7.36% | 69.38% | 0.9609 | 64.0 | 21.09 | 486.6 | 1.000 |
| `llada/a2_cp15_risk18` | 0.1383 | 0.7631 | 0.1879 | 3.18/2.62 | 6.97% | 68.12% | 0.9688 | 64.0 | 21.09 | 407.3 | — |
| `llada/b0_det` | 0.1166 | 0.7595 | 0.1556 | 2.37/2.13 | 5.36% | 70.42% | 0.9609 | 64.0 | 21.09 | 345.2 | — |
| `llada/b2_m3_rac318` | 0.1515 | 0.8000 | 0.2053 | 3.13/2.67 | 7.30% | 68.33% | 0.9557 | 64.0 | 21.09 | 398.6 | — |
| `llada/rcd05` | 0.1468 | 0.7929 | 0.1976 | 3.32/2.82 | 8.44% | 70.00% | — | 64.0 | 21.09 | 411.8 | — |
| `llada/q_ctrl_v2` | 0.1422 | 0.7726 | 0.2098 | 3.27/2.82 | 8.72% | 66.88% | — | 64.0 | 21.09 | 1207.6 | — |
| `llada/b1_pl15` | 0.1468 | 0.7595 | 0.2017 | 3.23/2.88 | 7.62% | 68.12% | — | 64.0 | 21.09 | 400.7 | — |
| `llada/egi` | 0.1601 | 0.7875 | 0.2058 | 3.57/3.23 | 6.88% | 53.54% | — | 64.0 | 21.09 | 346.7 | — |
| `llada/tlc10` | 0.1604 | 0.8280 | 0.1998 | 3.53/3.13 | 8.16% | 66.88% | — | 64.0 | 21.09 | 353.4 | — |

## 3. Decision A · Incumbent Replacement (`all_models_a_pass=False`)

| Model | Inf `ΔSVP` vs Det | `ΔDistinct-K` (Greedy / CC) | Inf `ΔSVP` vs M3 (`p_holm`) | Cov `ΔRecall@8` vs Det | Cov `ΔAcc CI_low` | Short24 Comp | Inf / Short `Rep4` | A Pass |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `dream` | +0.0444 | +1.017 / +0.883 | +0.0078 (`0.7951`) | +0.01030 | -0.0500 | 0.9115 | 0.0033 / 0.0000 | `False` |
| `llada` | +0.0337 | +0.867 / +0.733 | -0.0011 (`0.8642`) | +0.01995 | -0.0625 | 0.9609 | 0.0048 / 0.0000 | `False` |

## 4. Decision B · Mechanism Proof (Family B 10 Holm Tests, `strong_b_claim_pass=False`)

- `q_ctrl_f0_all_model_task_matching_pass=True` (`role_specificity_matching_eligible=False`)
- `b1_ni_accuracy_all_pass=False`, `b1_fork_ni_diagnostic_all_pass=False`, `all_10_family_b_holm_pass=False`

| Test ID | Effect | `95% CI` | `p_raw` | `p_holm` | `Holm Pass` | Notes |
| :--- | ---: | :--- | ---: | ---: | :---: | :--- |
| `B1_rollout_dream_covqa_vs_a2_cp15_risk18` | +0.1129 | `[+0.0068, +0.2258]` | 0.0652 | — | `False` | m>=2=39, NI_acc=True |
| `B1_rollout_dream_covqa_vs_q_ctrl_v2` | +0.0474 | `[-0.0452, +0.1417]` | 0.3463 | — | `False` | m>=2=39, NI_acc=False |
| `B2_rollout_dream_infchat_vs_b2_m3_rac318` | -0.0072 | `[-0.0355, +0.0161]` | 0.6425 | — | `False` | common=57, excl=3, dSVP=+0.0078 (y=+0.0091, d=-0.0015, out=+0.0002) |
| `B2_rollout_dream_infchat_vs_q_ctrl_v2` | +0.0030 | `[-0.0122, +0.0189]` | 0.7263 | — | `False` | common=58, excl=2, dSVP=+0.0202 (y=+0.0155, d=+0.0048, out=+0.0000) |
| `B1_fork_dream_covqa_first_eligible` | — | `[—, —]` | — | — | `False` | elig=0, m>=2=0, NI_acc_diag=False |
| `B1_rollout_llada_covqa_vs_a2_cp15_risk18` | +0.0708 | `[-0.0043, +0.1500]` | 0.1255 | — | `False` | m>=2=45, NI_acc=True |
| `B1_rollout_llada_covqa_vs_q_ctrl_v2` | -0.1162 | `[-0.2822, +0.0300]` | 0.1639 | — | `False` | m>=2=46, NI_acc=True |
| `B2_rollout_llada_infchat_vs_b2_m3_rac318` | +0.0059 | `[-0.0073, +0.0196]` | 0.4128 | — | `False` | common=56, excl=4, dSVP=-0.0011 (y=-0.0017, d=-0.0003, out=+0.0008) |
| `B2_rollout_llada_infchat_vs_q_ctrl_v2` | +0.0028 | `[-0.0191, +0.0226]` | 0.7995 | — | `False` | common=57, excl=3, dSVP=+0.0082 (y=+0.0060, d=+0.0022, out=+0.0000) |
| `B1_fork_llada_covqa_first_eligible` | — | `[—, —]` | — | — | `False` | elig=0, m>=2=0, NI_acc_diag=False |

### B1 Gold-Support Strata (`<=5 / 6-15 / >15`)

| Contrast | `<=5` (`ΔRec`, `ΔAcc`, `ΔU`) | `6-15` (`ΔRec`, `ΔAcc`, `ΔU`) | `>15` (`ΔRec`, `ΔAcc`, `ΔU`) |
| :--- | :--- | :--- | :--- |
| `B1_rollout_dream_covqa_vs_a2_cp15_risk18` | `n=2: +0.0000, +0.0000, +0.000` | `n=7: -0.0060, +0.0000, -0.043` | `n=21: +0.0089, +0.0119, +0.176` |
| `B1_rollout_dream_covqa_vs_q_ctrl_v2` | `n=2: -0.1250, -0.0625, +0.000` | `n=7: -0.0018, -0.0179, +0.007` | `n=21: +0.0032, -0.0060, +0.065` |
| `B1_rollout_llada_covqa_vs_a2_cp15_risk18` | `n=2: +0.0000, +0.0000, +0.000` | `n=7: +0.0012, -0.0089, -0.054` | `n=21: +0.0051, +0.0208, +0.119` |
| `B1_rollout_llada_covqa_vs_q_ctrl_v2` | `n=2: -0.1250, -0.0625, +0.000` | `n=7: -0.0179, +0.0446, -0.214` | `n=21: -0.0016, +0.0268, -0.095` |

## 5. Decision C · Competitive Ranking (`n=18`, `c_point_all_pass=False`, `holm=False`)

| Contrast | Delta | `95% CI` | `p_raw` | `p_holm_18` |
| :--- | ---: | :--- | ---: | ---: |
| `C1_dream_infchat_svp_vs_egi` | -0.05128 | `[-0.07905, -0.02460]` | 0.0012 | 0.0216 |
| `C1_dream_infchat_svp_vs_tlc10` | -0.01408 | `[-0.03080, +0.00462]` | 0.1394 | 1.0000 |
| `C1_dream_infchat_svp_vs_b1_pl15` | +0.01930 | `[+0.00150, +0.03754]` | 0.0524 | 0.8907 |
| `C1_dream_infchat_svp_vs_rcd05` | +0.00320 | `[-0.01278, +0.01974]` | 0.7078 | 1.0000 |
| `C2_dream_covqa_recall_vs_egi` | -0.00195 | `[-0.01605, +0.01095]` | 0.7921 | 1.0000 |
| `C2_dream_covqa_recall_vs_tlc10` | -0.00466 | `[-0.01787, +0.00708]` | 0.4922 | 1.0000 |
| `C2_dream_covqa_recall_vs_b1_pl15` | -0.00384 | `[-0.01855, +0.00972]` | 0.6188 | 1.0000 |
| `C2_dream_covqa_recall_vs_b2_m3_rac318` | -0.00923 | `[-0.02340, +0.00343]` | 0.2139 | 1.0000 |
| `C2_dream_covqa_recall_vs_rcd05` | -0.00135 | `[-0.01376, +0.00895]` | 0.8369 | 1.0000 |
| `C1_llada_infchat_svp_vs_egi` | -0.00978 | `[-0.03604, +0.01360]` | 0.4579 | 1.0000 |
| `C1_llada_infchat_svp_vs_tlc10` | -0.00999 | `[-0.03113, +0.01094]` | 0.3656 | 1.0000 |
| `C1_llada_infchat_svp_vs_b1_pl15` | +0.00352 | `[-0.01090, +0.01860]` | 0.6472 | 1.0000 |
| `C1_llada_infchat_svp_vs_rcd05` | +0.00354 | `[-0.01040, +0.01771]` | 0.6362 | 1.0000 |
| `C2_llada_covqa_recall_vs_egi` | +0.00477 | `[-0.00678, +0.01839]` | 0.4773 | 1.0000 |
| `C2_llada_covqa_recall_vs_tlc10` | -0.00807 | `[-0.02924, +0.00753]` | 0.5213 | 1.0000 |
| `C2_llada_covqa_recall_vs_b1_pl15` | -0.00264 | `[-0.02504, +0.01537]` | 0.8436 | 1.0000 |
| `C2_llada_covqa_recall_vs_b2_m3_rac318` | +0.00060 | `[-0.02408, +0.02246]` | 0.9596 | 1.0000 |
| `C2_llada_covqa_recall_vs_rcd05` | -0.01084 | `[-0.02291, -0.00042]` | 0.0685 | 1.0000 |

## 6. Ablations & 2×2 Exposure Interaction

| Model / Arm | Inf SVP | `P(both)` | `Cond Dissim` | Cov Recall@8 | Cov Acc | Inf Act Rate | Inf KL vs CP | Cov Act Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dream/rcd_v2` | 0.1512 | 0.7333 | 0.2048 | 7.27% | 60.62% | 0.969 | 0.0168 | 0.925 |
| `llada/rcd_v2` | 0.1504 | 0.7935 | 0.2127 | 7.36% | 69.38% | 1.000 | 0.0123 | 0.823 |


