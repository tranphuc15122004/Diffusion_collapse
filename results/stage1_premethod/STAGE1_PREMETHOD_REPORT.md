# Stage I Pre-Method Gap-Closure Report (`val_unseen + short_suite`, BF16)

## 0. Leakage Audit: `test_unseen = 0/145`, `short_test_30 = 0/30`, `clean = True`

## 1. InfChat No-Pos0 Validation Bridge & Pos0 EOS Audit

| Run | `Clean%` | `P(both valid)` | `E[dissim | valid]` | `SVP ↑` | `Rep4%` | `Empty%` | `Pos0 EOS (Inf / Cov)` | `Inf NFE` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dream_c00_t06` | 0.806 | 0.800 | 0.103 | **0.082** | 0.0067 | 0.100 | 16/160 vs 0/160 | 64.0 |
| `dream_c10_t06` | 0.800 | 0.700 | 0.136 | **0.100** | 0.0643 | 0.000 | 0/160 vs 0/160 | 64.0 |
| `dream_stpp_det_nopos0` | 0.831 | 0.818 | 0.132 | **0.107** | 0.0031 | 0.100 | 16/160 vs 0/0 | 64.0 |
| `dream_stpp_pl20_nopos0` | 0.794 | 0.684 | 0.213 | **0.130** | 0.0037 | 0.075 | 12/160 vs 0/0 | 64.0 |
| `dream_stpp_det_pos0` | 0.831 | 0.818 | 0.132 | **0.107** | 0.0031 | 0.000 | 0/160 vs 0/0 | 64.0 |
| `dream_stpp_pl20_pos0` | 0.794 | 0.684 | 0.213 | **0.130** | 0.0037 | 0.006 | 0/160 vs 0/0 | 64.0 |
| `llada_c00_t06` | 0.787 | 0.755 | 0.097 | **0.062** | 0.0007 | 0.000 | 0/160 vs 0/160 | 64.0 |
| `llada_c10_t06` | 0.844 | 0.777 | 0.122 | **0.096** | 0.0217 | 0.000 | 0/160 vs 0/160 | 64.0 |
| `llada_stpp_det_nopos0` | 0.875 | 0.816 | 0.169 | **0.112** | 0.0013 | 0.000 | 0/160 vs 0/0 | 64.0 |
| `llada_stpp_pl20_nopos0` | 0.900 | 0.830 | 0.186 | **0.162** | 0.0046 | 0.000 | 0/160 vs 0/0 | 64.0 |
| `llada_stpp_det_pos0` | 0.875 | 0.816 | 0.169 | **0.112** | 0.0013 | 0.000 | 0/160 vs 0/0 | 64.0 |
| `llada_stpp_pl20_pos0` | 0.900 | 0.830 | 0.186 | **0.162** | 0.0046 | 0.000 | 0/160 vs 0/0 | 64.0 |

## 2. Clean `Strict TPP` Temperature Factorial (`CovQA val_unseen`, `gamma=1.0`, `preserve_stop=False`, `K=8`)

| Cell | `Hits` | `Groups` | `Recall` | `Acc` | `d_t` | `d_t^cont` | `d_t^stop` | `a_hat(tail<=0.3)` | `StopShare` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `s1_dream_stpp_tr06_ts06_at00_k8` | 92 | **24** | 0.072 | 0.575 | 0.000 | 0.000 | 0.000 | 0.005 | 0.755 |
| `s1_dream_stpp_tr06_ts06_at20_k8` | 98 | **34** | 0.092 | 0.613 | 0.884 | 0.183 | 0.701 | 0.014 | 0.808 |
| `s1_dream_stpp_tr10_ts06_at00_k8` | 95 | **29** | 0.085 | 0.594 | 0.000 | 0.000 | 0.000 | 0.007 | 0.776 |
| `s1_dream_stpp_tr10_ts06_at20_k8` | 91 | **31** | 0.092 | 0.569 | 0.815 | 0.191 | 0.624 | 0.013 | 0.730 |
| `s1_llada_stpp_tr06_ts06_at00_k8` | 104 | **24** | 0.086 | 0.650 | 0.000 | 0.000 | 0.000 | 0.008 | 0.992 |
| `s1_llada_stpp_tr06_ts06_at20_k8` | 97 | **29** | 0.080 | 0.606 | 0.899 | 0.030 | 0.869 | 0.015 | 0.978 |
| `s1_llada_stpp_tr06_ts10_at00_k8` | 98 | **32** | 0.088 | 0.613 | 0.000 | 0.000 | 0.000 | 0.008 | 0.992 |
| `s1_llada_stpp_tr06_ts10_at20_k8` | 90 | **43** | 0.104 | 0.562 | 0.892 | 0.077 | 0.815 | 0.024 | 0.941 |
| `s1_llada_stpp_tr10_ts06_at00_k8` | 104 | **24** | 0.086 | 0.650 | 0.000 | 0.000 | 0.000 | 0.008 | 0.994 |
| `s1_llada_stpp_tr10_ts06_at20_k8` | 96 | **26** | 0.090 | 0.600 | 0.894 | 0.015 | 0.879 | 0.012 | 0.985 |
| `s1_llada_stpp_tr10_ts10_at00_k8` | 98 | **32** | 0.088 | 0.613 | 0.000 | 0.000 | 0.000 | 0.008 | 0.994 |
| `s1_llada_stpp_tr10_ts10_at20_k8` | 93 | **39** | 0.100 | 0.581 | 0.886 | 0.035 | 0.851 | 0.017 | 0.958 |

### Factorial Prompt-Level Interactions

- `llada_sample_x_order_tr06`: `I = +0.0214 [-0.0094, +0.0636]`, `p_perm = 0.3230`, `p_holm = 0.6459`
- `llada_sample_x_order_tr10`: `I = +0.0075 [-0.0094, +0.0267]`, `p_perm = 0.4659`, `p_holm = 0.6459`
- `llada_rank_x_order_ts06`: `I = +0.0094 [-0.0154, +0.0482]`, `p_perm = 0.9094`, `p_holm = 0.9873`
- `llada_rank_x_order_ts10`: `I = -0.0045 [-0.0136, +0.0064]`, `p_perm = 0.4937`, `p_holm = 0.9873`
- `llada_rank_x_sample_at00`: `I = +0.0000 [+0.0000, +0.0000]`, `p_perm = 1.0000`
- `llada_rank_x_sample_at20`: `I = -0.0138 [-0.0547, +0.0130]`, `p_perm = 0.6909`
- `dream_rank_x_order_ts06`: `I = -0.0124 [-0.0274, +0.0033]`, `p_perm = 0.1371`

## 3. Standardized Short-Answer (`L=64, T=32`) & Per-Task DAEDAL NFE

| Run | `ShortComp` | `StepsCfg` | `Mean NFE` |
| :--- | :---: | :---: | :---: |
| `dream_short32_c00` | 0.948 | 32 | 32.0 |
| `dream_short32_c10` | 0.792 | 32 | 32.0 |
| `dream_short32_daedal` | 0.870 | 32 | 20.42 |
| `dream_short32_stpp_det` | 0.948 | 32 | 32.0 |
| `dream_short32_stpp_pl20` | 0.922 | 32 | 32.0 |
| `llada_short32_c00` | 0.984 | 32 | 32.0 |
| `llada_short32_c10` | 0.854 | 32 | 32.0 |
| `llada_short32_daedal` | 0.974 | 32 | 17.79 |
| `llada_short32_stpp_det` | 0.979 | 32 | 32.0 |
| `llada_short32_stpp_pl20` | 0.969 | 32 | 32.0 |

### Separate Per-Task DAEDAL Breakdown

- `dream_covqa`: `Mean NFE = 20.25` (`Stage1 = 5.0`, `Stage2 = 15.25`, `wall_sec = 52.39`)
- `dream_infchat`: `Mean NFE = 79.3` (`Stage1 = 6.0`, `Stage2 = 73.3`, `wall_sec = 223.22`)
- `llada_covqa`: `Mean NFE = 5.45` (`Stage1 = 1.0`, `Stage2 = 4.45`, `wall_sec = 14.83`)
- `llada_infchat`: `Mean NFE = 81.7` (`Stage1 = 5.6`, `Stage2 = 76.1`, `wall_sec = 245.73`)

## 4. Recomputed Validation C6 Contrasts + Heterogeneity (`Exact Hypergeometric Rarefaction`)

- **dream_pl20_vs_c00**: Groups `25 -> 37`, Recall `0.0784 -> 0.0980` (`Δ=+0.01959`, `p=0.0591`, `p_holm=0.2364`), Acc `0.588 -> 0.625` (`NI=+0.037 [-0.044, +0.119]`, pass=`False`), Exact Raref `24.88 vs 32.64` (`p=0.0914`)
- **dream_pl20_vs_daedal**: Groups `34 -> 37`, Recall `0.0939 -> 0.0980` (`Δ=+0.00404`, `p=0.6233`, `p_holm=1.0000`), Acc `0.669 -> 0.625` (`NI=-0.044 [-0.100, +0.006]`, pass=`False`), Exact Raref `33.12 vs 36.60` (`p=0.3424`)
- **llada_pl20_vs_c00**: Groups `22 -> 29`, Recall `0.0813 -> 0.0804` (`Δ=-0.00091`, `p=0.9766`, `p_holm=1.0000`), Acc `0.619 -> 0.600` (`NI=-0.019 [-0.087, +0.050]`, pass=`False`), Exact Raref `20.75 vs 25.00` (`p=0.3767`)
- **llada_pl20_vs_stpp_det**: Groups `23 -> 29`, Recall `0.0844 -> 0.0804` (`Δ=-0.00404`, `p=0.9170`, `p_holm=1.0000`), Acc `0.631 -> 0.600` (`NI=-0.031 [-0.094, +0.031]`, pass=`False`), Exact Raref `21.75 vs 26.00` (`p=0.3767`)
- **llada_pl05_vs_c00**: Groups `22 -> 27`, Recall `0.0813 -> 0.0920` (`Δ=+0.01068`, `p=0.1725`), Acc `0.619 -> 0.625` (`NI=+0.006 [-0.037, +0.050]`, pass=`False`), Exact Raref `22.00 vs 23.00` (`p=1.0000`)
- **llada_pl05_vs_stpp_det**: Groups `23 -> 27`, Recall `0.0844 -> 0.0920` (`Δ=+0.00755`, `p=0.3256`), Acc `0.631 -> 0.625` (`NI=-0.006 [-0.044, +0.031]`, pass=`False`), Exact Raref `23.00 vs 24.00` (`p=1.0000`)
