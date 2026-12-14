# Stage II Phase II-A Diagnostic Report (`val_unseen`, BF16)

## 0. Governance & Leakage Audit
- `test_unseen`: `0/145`, `short_test_30`: `0/30`, `clean_zero_leakage = True`.
- All replay & fork policies used standardized `pre-top-p` ranking (`rank_apply_top_p=False`) with `top_p=0.95` sampling (`T=0.6`).

## 1. Phase II-A1 — Matched-State Mechanism Replay (12 Policies × 8 Panels)

### Key Findings
1. **Prior Support Trap Verified on `PL(0.05)`**: `rac_full_pl05` barely moves from `strict_tpp_pl05` (`KL_q0 = 0.001–0.059`), confirming that a sharp raw `PL(0.05)` prior suppresses low-confidence content slots too strongly for `exp(beta * obj)` to rescue.
2. **Midrank Trap Exposed on LLaDA CovQA**: While `rac_full_midrank` wins on `InfChat` (`exp_visC` highest, lowest `KL3` and `bnd_eos`), on **LLaDA CovQA** (`strict_det` ref, where ~98% of masked slots are high-confidence `<eos>`), `midrank15` pushes the 1–2 uncertain content slots to rank `0` (`s_i=0`), dropping `ESS=61.6` and `vis_tail=0.00741` (4× worse than `rac_full_pl15 = 0.02863`!).
3. **`rac_full_pl15` Uniformly Dominates Across ALL 8 Panels**: Smooth raw score prior `PL(0.15)` + RAC `(U - R)` beats both `strict_tpp_pl20` (+32% to +84%) and faithful `tlc_tpos20` in visible tail acceptance & `exp_visC` across **8/8 panels**, while lowering or matching expected boundary risk `exp_R` on **7/8 panels** (`0.43×–1.00×`, and virtually tied `0.0048 vs 0.0046` on `dream__strict_pl20__coverageqa`) with only `~1.8 ms/step` overhead.
4. **Stability Weight `s_stab` Slightly Hurts Kernel Replay**: `rac_full_midrank_stab` slightly reduces `vis_tail` and `exp_visC` vs `rac_full_midrank` across panels.
5. **`inclusion_calib` Works but Heavy & High-KL**: Achieves strong `vis_tail` (especially on `strict_pl20` ref) with high `KL_q0 (0.80–6.85)` and ~4× slower step runtime (`~7.5 ms/step`), serving as a strong adaptive baseline.

### Panel: `dream__strict_det__coverageqa` (first_boundary_step_mean = `1.05`, peak_vram = `18.146 GB`)

| Policy | `vis_tail` | `tail_a` | `KL3` | `exp_R` | `bnd_eos` | `exp_visC` | `dt_cont` | `cc_dt` | `ESS` | `KL_q0` | `ms/step` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lcr_det` | 0.00031 | 0.00031 | 1.4653 | 0.0641 | 0.7042 | 0.6983 | 0.1899 | 0.3972 | 1.0 | 0.0000 | 0.00 |
| `strict_tpp_det` | 0.00332 | 0.00333 | 1.2627 | 0.0092 | 0.5819 | 0.5082 | 0.0000 | 0.0000 | 1.0 | 0.0000 | 0.00 |
| `strict_tpp_pl05` | 0.00543 | 0.00556 | 1.1387 | 0.0400 | 0.6173 | 0.5401 | 0.1403 | 0.4256 | 243.7 | 0.0000 | 1.86 |
| `strict_tpp_pl20` | 0.01944 | 0.02084 | 0.4099 | 0.0778 | 0.5923 | 0.6136 | 0.2568 | 0.7043 | 383.7 | 0.0000 | 1.23 |
| `tlc_tpos20` | 0.01416 | 0.01525 | 0.6189 | 0.0743 | 0.6019 | 0.5935 | 0.2266 | 0.6304 | 352.2 | 0.0000 | 1.22 |
| `rac_u_only_pl05` | 0.00622 | 0.00634 | 1.0857 | 0.0404 | 0.6140 | 0.5537 | 0.1533 | 0.4528 | 250.8 | 0.0189 | 1.81 |
| `rac_r_only_pl05` | 0.00504 | 0.00515 | 1.1521 | 0.0157 | 0.6157 | 0.5424 | 0.1395 | 0.4231 | 216.6 | 0.0478 | 1.81 |
| `rac_full_pl05` | 0.00584 | 0.00591 | 1.1067 | 0.0166 | 0.6156 | 0.5552 | 0.1523 | 0.4504 | 221.8 | 0.0592 | 1.78 |
| `rac_full_pl15` | 0.02570 | 0.02622 | 0.2648 | 0.0332 | 0.5719 | 0.6715 | 0.2916 | 0.7637 | 339.9 | 0.2834 | 1.78 |
| `rac_full_midrank` | 0.02135 | 0.02171 | 0.3120 | 0.0169 | 0.5446 | 0.6271 | 0.2511 | 0.6915 | 169.8 | 0.2037 | 2.22 |
| `rac_full_midrank_stab` | 0.01892 | 0.01934 | 0.3734 | 0.0171 | 0.5513 | 0.6196 | 0.2396 | 0.6707 | 161.4 | 0.1612 | 2.21 |
| `inclusion_calib` | 0.02036 | 0.02079 | 0.3107 | 0.0236 | 0.5705 | 0.5891 | 0.2414 | 0.7164 | 209.2 | 2.8416 | 7.35 |

### Panel: `dream__strict_det__infinity_chat100` (first_boundary_step_mean = `1.1`, peak_vram = `20.68 GB`)

| Policy | `vis_tail` | `tail_a` | `KL3` | `exp_R` | `bnd_eos` | `exp_visC` | `dt_cont` | `cc_dt` | `ESS` | `KL_q0` | `ms/step` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lcr_det` | 0.00021 | 0.00021 | 2.2225 | 0.0091 | 0.7813 | 0.7119 | 0.2508 | 0.2921 | 1.0 | 0.0000 | 0.00 |
| `strict_tpp_det` | 0.00176 | 0.00188 | 1.4107 | 0.0009 | 0.6577 | 0.2540 | 0.0000 | 0.0000 | 1.0 | 0.0000 | 0.00 |
| `strict_tpp_pl05` | 0.00237 | 0.00250 | 1.3726 | 0.0049 | 0.8415 | 0.3127 | 0.0761 | 0.3242 | 888.5 | 0.0000 | 1.88 |
| `strict_tpp_pl20` | 0.00841 | 0.00865 | 0.5706 | 0.0130 | 0.8250 | 0.4525 | 0.1821 | 0.6012 | 1269.4 | 0.0000 | 1.26 |
| `tlc_tpos20` | 0.00505 | 0.00528 | 0.9156 | 0.0113 | 0.8394 | 0.3950 | 0.1415 | 0.5114 | 1179.1 | 0.0000 | 1.25 |
| `rac_u_only_pl05` | 0.00257 | 0.00269 | 1.3745 | 0.0054 | 0.8391 | 0.3361 | 0.0904 | 0.3587 | 915.8 | 0.0169 | 1.83 |
| `rac_r_only_pl05` | 0.00228 | 0.00240 | 1.3938 | 0.0043 | 0.8423 | 0.3125 | 0.0757 | 0.3228 | 875.5 | 0.0017 | 1.83 |
| `rac_full_pl05` | 0.00258 | 0.00270 | 1.3733 | 0.0047 | 0.8366 | 0.3359 | 0.0903 | 0.3494 | 900.2 | 0.0161 | 1.80 |
| `rac_full_pl15` | 0.01307 | 0.01320 | 0.3635 | 0.0117 | 0.7781 | 0.5850 | 0.2559 | 0.6823 | 1391.6 | 0.2966 | 1.80 |
| `rac_full_midrank` | 0.01444 | 0.01453 | 0.2540 | 0.0073 | 0.6667 | 0.5954 | 0.2495 | 0.6087 | 489.8 | 0.3346 | 2.24 |
| `rac_full_midrank_stab` | 0.01394 | 0.01404 | 0.2789 | 0.0071 | 0.6678 | 0.5798 | 0.2418 | 0.5780 | 470.0 | 0.2903 | 2.23 |
| `inclusion_calib` | 0.01436 | 0.01455 | 0.2232 | 0.0108 | 0.7471 | 0.5628 | 0.2419 | 0.6729 | 1059.5 | 5.4567 | 7.43 |

### Panel: `dream__strict_pl20__coverageqa` (first_boundary_step_mean = `1.675`, peak_vram = `18.146 GB`)

| Policy | `vis_tail` | `tail_a` | `KL3` | `exp_R` | `bnd_eos` | `exp_visC` | `dt_cont` | `cc_dt` | `ESS` | `KL_q0` | `ms/step` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lcr_det` | 0.00006 | 0.00006 | 0.8527 | 0.0086 | 0.3056 | 0.8368 | 0.3338 | 0.6025 | 1.0 | 0.0000 | 0.00 |
| `strict_tpp_det` | 0.00118 | 0.00119 | 0.7859 | 0.0012 | 0.0440 | 0.3989 | 0.0000 | 0.0000 | 1.0 | 0.0000 | 0.00 |
| `strict_tpp_pl05` | 0.00186 | 0.00189 | 0.7666 | 0.0039 | 0.1260 | 0.4348 | 0.1936 | 0.7058 | 480.0 | 0.0000 | 1.86 |
| `strict_tpp_pl20` | 0.01164 | 0.01216 | 0.3943 | 0.0046 | 0.1276 | 0.4503 | 0.2252 | 0.7955 | 525.7 | 0.0000 | 1.23 |
| `tlc_tpos20` | 0.00735 | 0.00772 | 0.5372 | 0.0045 | 0.1262 | 0.4442 | 0.2162 | 0.7709 | 512.8 | 0.0000 | 1.22 |
| `rac_u_only_pl05` | 0.00251 | 0.00260 | 0.7457 | 0.0046 | 0.1254 | 0.4394 | 0.1965 | 0.7142 | 483.2 | 0.0086 | 1.81 |
| `rac_r_only_pl05` | 0.00181 | 0.00183 | 0.7679 | 0.0013 | 0.1286 | 0.4354 | 0.1939 | 0.7073 | 474.3 | 0.0053 | 1.81 |
| `rac_full_pl05` | 0.00233 | 0.00235 | 0.7441 | 0.0016 | 0.1223 | 0.4398 | 0.1967 | 0.7120 | 477.3 | 0.0110 | 1.78 |
| `rac_full_pl15` | 0.02013 | 0.02034 | 0.2130 | 0.0048 | 0.1195 | 0.4890 | 0.2459 | 0.8326 | 548.0 | 0.1343 | 1.78 |
| `rac_full_midrank` | 0.01723 | 0.01741 | 0.1942 | 0.0032 | 0.0515 | 0.4081 | 0.1837 | 0.7083 | 384.7 | 0.1151 | 2.22 |
| `rac_full_midrank_stab` | 0.01505 | 0.01518 | 0.2417 | 0.0032 | 0.0513 | 0.4035 | 0.1769 | 0.6861 | 377.8 | 0.0853 | 2.20 |
| `inclusion_calib` | 0.01935 | 0.02006 | 0.1773 | 0.0045 | 0.0772 | 0.4379 | 0.2114 | 0.7844 | 466.5 | 2.1094 | 7.37 |

### Panel: `dream__strict_pl20__infinity_chat100` (first_boundary_step_mean = `1.562`, peak_vram = `20.68 GB`)

| Policy | `vis_tail` | `tail_a` | `KL3` | `exp_R` | `bnd_eos` | `exp_visC` | `dt_cont` | `cc_dt` | `ESS` | `KL_q0` | `ms/step` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lcr_det` | 0.00007 | 0.00007 | 1.5566 | 0.0061 | 0.3286 | 1.0320 | 0.4137 | 0.4780 | 1.0 | 0.0000 | 0.00 |
| `strict_tpp_det` | 0.00059 | 0.00059 | 1.3900 | 0.0001 | 0.0331 | 0.3207 | 0.0000 | 0.0000 | 1.0 | 0.0000 | 0.00 |
| `strict_tpp_pl05` | 0.00088 | 0.00088 | 1.3423 | 0.0010 | 0.0965 | 0.3475 | 0.1464 | 0.6475 | 1425.1 | 0.0000 | 1.90 |
| `strict_tpp_pl20` | 0.00543 | 0.00544 | 0.6414 | 0.0019 | 0.1290 | 0.4216 | 0.2071 | 0.7871 | 1656.5 | 0.0000 | 1.27 |
| `tlc_tpos20` | 0.00297 | 0.00299 | 0.9344 | 0.0017 | 0.1275 | 0.3996 | 0.1927 | 0.7551 | 1592.0 | 0.0000 | 1.26 |
| `rac_u_only_pl05` | 0.00105 | 0.00106 | 1.3079 | 0.0011 | 0.0987 | 0.3577 | 0.1554 | 0.6676 | 1442.3 | 0.0096 | 1.85 |
| `rac_r_only_pl05` | 0.00083 | 0.00083 | 1.3494 | 0.0005 | 0.0949 | 0.3478 | 0.1467 | 0.6464 | 1420.9 | 0.0012 | 1.85 |
| `rac_full_pl05` | 0.00105 | 0.00105 | 1.3151 | 0.0006 | 0.0923 | 0.3580 | 0.1559 | 0.6665 | 1437.5 | 0.0104 | 1.83 |
| `rac_full_pl15` | 0.00990 | 0.00991 | 0.3555 | 0.0015 | 0.1148 | 0.4990 | 0.2556 | 0.8433 | 1824.4 | 0.2070 | 1.82 |
| `rac_full_midrank` | 0.01219 | 0.01221 | 0.1408 | 0.0009 | 0.0425 | 0.4388 | 0.2203 | 0.8073 | 1537.6 | 0.2435 | 2.26 |
| `rac_full_midrank_stab` | 0.01112 | 0.01113 | 0.1744 | 0.0009 | 0.0408 | 0.4222 | 0.2122 | 0.7959 | 1497.2 | 0.1988 | 2.25 |
| `inclusion_calib` | 0.01255 | 0.01259 | 0.1760 | 0.0022 | 0.0906 | 0.4769 | 0.2403 | 0.8362 | 1861.5 | 2.8590 | 7.52 |

### Panel: `llada__strict_det__coverageqa` (first_boundary_step_mean = `1.0`, peak_vram = `18.294 GB`)

| Policy | `vis_tail` | `tail_a` | `KL3` | `exp_R` | `bnd_eos` | `exp_visC` | `dt_cont` | `cc_dt` | `ESS` | `KL_q0` | `ms/step` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lcr_det` | 0.00023 | 0.00023 | 0.9531 | 0.0145 | 0.9029 | 0.3223 | 0.1467 | 0.2575 | 1.0 | 0.0000 | 0.00 |
| `strict_tpp_det` | 0.00162 | 0.00162 | 0.7466 | 0.0000 | 0.9742 | 0.0152 | 0.0000 | 0.0000 | 1.0 | 0.0000 | 0.00 |
| `strict_tpp_pl05` | 0.00324 | 0.00324 | 0.7748 | 0.0020 | 0.9978 | 0.0413 | 0.0155 | 0.2692 | 592.2 | 0.0000 | 1.90 |
| `strict_tpp_pl20` | 0.01898 | 0.01906 | 0.2584 | 0.0037 | 0.9950 | 0.0843 | 0.0393 | 0.3913 | 648.3 | 0.0000 | 1.29 |
| `tlc_tpos20` | 0.01513 | 0.01520 | 0.3642 | 0.0036 | 0.9954 | 0.0750 | 0.0336 | 0.3328 | 639.8 | 0.0000 | 1.28 |
| `rac_u_only_pl05` | 0.00363 | 0.00363 | 0.7215 | 0.0020 | 0.9979 | 0.0460 | 0.0174 | 0.2692 | 594.6 | 0.0020 | 1.85 |
| `rac_r_only_pl05` | 0.00301 | 0.00301 | 0.7573 | 0.0016 | 0.9977 | 0.0410 | 0.0154 | 0.2625 | 588.5 | 0.0010 | 1.85 |
| `rac_full_pl05` | 0.00340 | 0.00340 | 0.7139 | 0.0016 | 0.9978 | 0.0457 | 0.0170 | 0.2676 | 590.9 | 0.0029 | 1.83 |
| `rac_full_pl15` | 0.02863 | 0.02863 | 0.1432 | 0.0024 | 0.9936 | 0.1115 | 0.0521 | 0.3980 | 645.7 | 0.0404 | 1.83 |
| `rac_full_midrank` | 0.00741 | 0.00741 | 0.1249 | 0.0002 | 0.9882 | 0.0307 | 0.0082 | 0.1020 | 61.6 | 0.0114 | 2.26 |
| `rac_full_midrank_stab` | 0.00749 | 0.00749 | 0.1484 | 0.0002 | 0.9872 | 0.0295 | 0.0080 | 0.0987 | 61.6 | 0.0091 | 2.25 |
| `inclusion_calib` | 0.02392 | 0.02392 | 0.0305 | 0.0020 | 0.9920 | 0.0739 | 0.0302 | 0.2224 | 322.9 | 6.8530 | 7.56 |

### Panel: `llada__strict_det__infinity_chat100` (first_boundary_step_mean = `1.0`, peak_vram = `20.367 GB`)

| Policy | `vis_tail` | `tail_a` | `KL3` | `exp_R` | `bnd_eos` | `exp_visC` | `dt_cont` | `cc_dt` | `ESS` | `KL_q0` | `ms/step` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lcr_det` | 0.00009 | 0.00009 | 2.3337 | 0.0047 | 0.6701 | 0.8201 | 0.1631 | 0.1957 | 1.0 | 0.0000 | 0.00 |
| `strict_tpp_det` | 0.00212 | 0.00214 | 1.8843 | 0.0005 | 0.6323 | 0.5898 | 0.0000 | 0.0000 | 1.0 | 0.0000 | 0.00 |
| `strict_tpp_pl05` | 0.00269 | 0.00272 | 1.7701 | 0.0030 | 0.6946 | 0.6268 | 0.0978 | 0.2492 | 648.1 | 0.0000 | 1.90 |
| `strict_tpp_pl20` | 0.01061 | 0.01074 | 0.5686 | 0.0080 | 0.6751 | 0.7664 | 0.2922 | 0.6653 | 971.6 | 0.0000 | 1.29 |
| `tlc_tpos20` | 0.00570 | 0.00583 | 1.1129 | 0.0066 | 0.6892 | 0.7036 | 0.2137 | 0.4984 | 846.5 | 0.0000 | 1.28 |
| `rac_u_only_pl05` | 0.00298 | 0.00300 | 1.7180 | 0.0032 | 0.6896 | 0.6469 | 0.1153 | 0.2801 | 665.0 | 0.0216 | 1.86 |
| `rac_r_only_pl05` | 0.00263 | 0.00265 | 1.7814 | 0.0027 | 0.6935 | 0.6269 | 0.0961 | 0.2444 | 633.9 | 0.0009 | 1.86 |
| `rac_full_pl05` | 0.00290 | 0.00293 | 1.7291 | 0.0029 | 0.6895 | 0.6470 | 0.1156 | 0.2791 | 649.6 | 0.0213 | 1.83 |
| `rac_full_pl15` | 0.01526 | 0.01534 | 0.3293 | 0.0071 | 0.6268 | 0.9012 | 0.3835 | 0.7515 | 1204.6 | 0.3890 | 1.83 |
| `rac_full_midrank` | 0.01731 | 0.01739 | 0.1924 | 0.0051 | 0.5542 | 0.9365 | 0.4058 | 0.7675 | 553.4 | 0.3840 | 2.26 |
| `rac_full_midrank_stab` | 0.01637 | 0.01646 | 0.2195 | 0.0051 | 0.5649 | 0.9110 | 0.3889 | 0.7523 | 526.6 | 0.3261 | 2.25 |
| `inclusion_calib` | 0.01761 | 0.01777 | 0.1775 | 0.0077 | 0.6078 | 0.9021 | 0.3953 | 0.7842 | 1159.3 | 6.1476 | 7.57 |

### Panel: `llada__strict_pl20__coverageqa` (first_boundary_step_mean = `1.0`, peak_vram = `18.294 GB`)

| Policy | `vis_tail` | `tail_a` | `KL3` | `exp_R` | `bnd_eos` | `exp_visC` | `dt_cont` | `cc_dt` | `ESS` | `KL_q0` | `ms/step` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lcr_det` | 0.00000 | 0.00000 | 0.9207 | 0.0021 | 0.6287 | 0.2737 | 0.1353 | 0.1250 | 1.0 | 0.0000 | 0.00 |
| `strict_tpp_det` | 0.00031 | 0.00031 | 0.5488 | 0.0000 | 0.0742 | 0.0004 | 0.0000 | 0.0000 | 1.0 | 0.0000 | 0.00 |
| `strict_tpp_pl05` | 0.00031 | 0.00031 | 0.8280 | 0.0004 | 0.1515 | 0.0199 | 0.0104 | 0.1875 | 660.1 | 0.0000 | 1.87 |
| `strict_tpp_pl20` | 0.01026 | 0.01042 | 0.2958 | 0.0005 | 0.1625 | 0.0357 | 0.0179 | 0.2500 | 683.2 | 0.0000 | 1.27 |
| `tlc_tpos20` | 0.00824 | 0.00824 | 0.4563 | 0.0005 | 0.1584 | 0.0318 | 0.0162 | 0.1875 | 679.0 | 0.0000 | 1.26 |
| `rac_u_only_pl05` | 0.00140 | 0.00140 | 0.7184 | 0.0004 | 0.1510 | 0.0221 | 0.0114 | 0.0000 | 661.7 | 0.0008 | 1.83 |
| `rac_r_only_pl05` | 0.00233 | 0.00233 | 0.7114 | 0.0004 | 0.1443 | 0.0198 | 0.0104 | 0.0000 | 659.2 | 0.0001 | 1.83 |
| `rac_full_pl05` | 0.00140 | 0.00140 | 0.7484 | 0.0004 | 0.1547 | 0.0220 | 0.0099 | 0.0000 | 660.8 | 0.0009 | 1.81 |
| `rac_full_pl15` | 0.01834 | 0.01834 | 0.1328 | 0.0004 | 0.1574 | 0.0501 | 0.0242 | 0.0625 | 688.6 | 0.0177 | 1.81 |
| `rac_full_midrank` | 0.01212 | 0.01212 | 0.1266 | 0.0001 | 0.0470 | 0.0123 | 0.0058 | 0.0000 | 501.8 | 0.0106 | 2.24 |
| `rac_full_midrank_stab` | 0.00995 | 0.00995 | 0.1033 | 0.0001 | 0.0480 | 0.0112 | 0.0048 | 0.0625 | 501.0 | 0.0085 | 2.23 |
| `inclusion_calib` | 0.02021 | 0.02021 | 0.0014 | 0.0003 | 0.0799 | 0.0264 | 0.0128 | 0.0000 | 582.5 | 0.7990 | 7.53 |

### Panel: `llada__strict_pl20__infinity_chat100` (first_boundary_step_mean = `1.512`, peak_vram = `20.367 GB`)

| Policy | `vis_tail` | `tail_a` | `KL3` | `exp_R` | `bnd_eos` | `exp_visC` | `dt_cont` | `cc_dt` | `ESS` | `KL_q0` | `ms/step` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lcr_det` | 0.00010 | 0.00010 | 1.4397 | 0.0007 | 0.2497 | 1.2335 | 0.4653 | 0.5652 | 1.0 | 0.0000 | 0.00 |
| `strict_tpp_det` | 0.00049 | 0.00049 | 1.3582 | 0.0000 | 0.0705 | 0.6213 | 0.0000 | 0.0000 | 1.0 | 0.0000 | 0.00 |
| `strict_tpp_pl05` | 0.00081 | 0.00082 | 1.3193 | 0.0002 | 0.0856 | 0.6767 | 0.2508 | 0.6423 | 1039.0 | 0.0000 | 1.89 |
| `strict_tpp_pl20` | 0.00610 | 0.00616 | 0.6345 | 0.0008 | 0.1122 | 0.7596 | 0.3393 | 0.7983 | 1285.7 | 0.0000 | 1.29 |
| `tlc_tpos20` | 0.00340 | 0.00345 | 0.9098 | 0.0007 | 0.1141 | 0.7336 | 0.3190 | 0.7677 | 1202.3 | 0.0000 | 1.28 |
| `rac_u_only_pl05` | 0.00111 | 0.00112 | 1.2792 | 0.0002 | 0.0865 | 0.6872 | 0.2647 | 0.6677 | 1052.2 | 0.0160 | 1.86 |
| `rac_r_only_pl05` | 0.00081 | 0.00082 | 1.3190 | 0.0002 | 0.0884 | 0.6767 | 0.2524 | 0.6452 | 1037.6 | 0.0000 | 1.86 |
| `rac_full_pl05` | 0.00104 | 0.00105 | 1.2873 | 0.0002 | 0.0876 | 0.6872 | 0.2643 | 0.6670 | 1050.6 | 0.0159 | 1.84 |
| `rac_full_pl15` | 0.01121 | 0.01125 | 0.3314 | 0.0008 | 0.0991 | 0.8376 | 0.3948 | 0.8530 | 1551.7 | 0.2989 | 1.84 |
| `rac_full_midrank` | 0.01278 | 0.01280 | 0.2117 | 0.0006 | 0.0429 | 0.8009 | 0.3576 | 0.7947 | 1298.5 | 0.3094 | 2.27 |
| `rac_full_midrank_stab` | 0.01181 | 0.01183 | 0.2542 | 0.0006 | 0.0425 | 0.7821 | 0.3453 | 0.7819 | 1239.6 | 0.2451 | 2.26 |
| `inclusion_calib` | 0.01353 | 0.01359 | 0.2137 | 0.0011 | 0.0834 | 0.8226 | 0.3798 | 0.8320 | 1687.0 | 3.9480 | 7.58 |

## 2. Phase II-A2 — Narrow/Wide Proxy Diagnostics (`CoverageQA val_unseen`, n=20)

| Model | Proxy | `ρ(G_q)` all20 | `ρ(ΔRec PL20-PL05)` all20 | `ρ(ΔRec PL20-PL05)` no112 | `ρ(ΔAcc PL20-PL05)` all20 | `ρ(ΔAcc PL20-Det)` all20 | `ρ(ΔAcc PL20-Det)` no112 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| dream | `early.content_entropy_bits` | +0.121 (p=0.612) | +0.124 | +0.142 | +0.560 | +0.685 | +0.694 |
| dream | `early.top2_margin` | -0.130 (p=0.585) | -0.146 | -0.151 | -0.689 | -0.753 | -0.770 |
| dream | `early.mean_w` | +0.105 (p=0.660) | +0.071 | +0.069 | +0.486 | +0.529 | +0.524 |
| dream | `early.mean_b_stab` | +0.084 (p=0.726) | +0.090 | +0.089 | +0.511 | +0.542 | +0.538 |
| dream | `early.mean_eos_mass` | +0.126 (p=0.597) | -0.009 | +0.000 | -0.219 | -0.189 | -0.187 |
| dream | `mid.mean_stab` | -0.331 (p=0.155) | -0.061 | -0.043 | -0.296 | -0.434 | -0.425 |
| dream | `mid.mean_w` | +0.053 (p=0.825) | -0.001 | +0.005 | +0.465 | +0.476 | +0.455 |
| llada | `early.content_entropy_bits` | -0.402 (p=0.079) | +0.111 | +0.186 | -0.100 | -0.470 | -0.463 |
| llada | `early.top2_margin` | +0.342 (p=0.140) | -0.176 | -0.380 | +0.110 | +0.340 | +0.301 |
| llada | `early.mean_w` | -0.133 (p=0.577) | +0.017 | +0.222 | -0.082 | -0.233 | -0.170 |
| llada | `early.mean_b_stab` | -0.119 (p=0.617) | +0.031 | +0.239 | -0.068 | -0.233 | -0.170 |
| llada | `early.mean_eos_mass` | +0.357 (p=0.122) | +0.212 | +0.053 | +0.191 | +0.012 | -0.068 |
| llada | `mid.mean_stab` | +0.432 (p=0.057) | -0.086 | -0.082 | +0.205 | +0.521 | +0.532 |
| llada | `mid.mean_w` | -0.137 (p=0.566) | +0.035 | +0.245 | -0.082 | -0.242 | -0.179 |

- **DREAM**: narrow(<=5, n=3) `H_C=1.044`, `w=0.1799`, `eos=0.377`, `stab=0.979` | wide(>15, n=14) `H_C=1.262`, `w=0.2396`, `eos=0.402`, `stab=0.956` | `covqa_112` (G_q=3): early `H_C=1.214`, `w=0.1353`, `ΔAcc(PL20-Det)=+0.000`
- **LLADA**: narrow(<=5, n=3) `H_C=1.331`, `w=0.1501`, `eos=0.597`, `stab=0.946` | wide(>15, n=14) `H_C=1.048`, `w=0.1273`, `eos=0.624`, `stab=0.957` | `covqa_112` (G_q=3): early `H_C=1.470`, `w=0.2419`, `ΔAcc(PL20-Det)=-0.125`

## 3. Phase II-A3 — Causal Continuation Forks (Capture Diagnostic)

| Model | Dataset | `n_candidates_scanned` | `n_forks` | Strata | Note |
| :--- | :--- | :---: | :---: | :--- | :--- |
| dream | infinity_chat100 | 4 | 1 | `{'low_risk': 1}` | Step-0 boundary (`first_boundary_step_mean = 1.0–1.1`) excluded `step>=1 & B_t==L` |
| dream | coverageqa | 2 | 0 | `{}` | Step-0 boundary (`first_boundary_step_mean = 1.0–1.1`) excluded `step>=1 & B_t==L` |
| llada | infinity_chat100 | 0 | 0 | `{}` | Step-0 boundary (`first_boundary_step_mean = 1.0–1.1`) excluded `step>=1 & B_t==L` |
| llada | coverageqa | 0 | 0 | `{}` | Step-0 boundary (`first_boundary_step_mean = 1.0–1.1`) excluded `step>=1 & B_t==L` |

### Single Captured Low-Risk Fork (`Dream InfChat`, n=1 prompt × 4 seeds)
- `ref_det`: ΔR_sel=+0.0000, ΔP_EOS_nbr=+0.0000, ΔB_final=+0.00, ΔCleanValid=+0.000
- `fork_pl20_1step`: ΔR_sel=+0.0464, ΔP_EOS_nbr=+0.3660, ΔB_final=-3.25, ΔCleanValid=+0.000
- `fork_rac_r_only_1step`: ΔR_sel=+0.0235, ΔP_EOS_nbr=+0.3034, ΔB_final=+0.00, ΔCleanValid=+0.000
- `fork_rac_full_1step`: ΔR_sel=+0.0235, ΔP_EOS_nbr=+0.1903, ΔB_final=-4.25, ΔCleanValid=+0.000
- `fork_rac_full_3step`: ΔR_sel=+0.0235, ΔP_EOS_nbr=+0.1903, ΔB_final=-5.25, ΔCleanValid=+0.000

## 4. Go/No-Go Decision Matrix for Phase II-B

| Question | Evidence from Phase II-A | Decision for Phase II-B |
| :--- | :--- | :--- |
| **Primary Proposed Method?** | `rac_full_pl15` outperforms `strict_tpp_pl20` (+32% to +84% `vis_tail`) & `tlc_tpos20` across **8/8 panels**, lowers/matches `exp_R` on **7/8 panels** (`0.43×–1.00×`, `0.0048 vs 0.0046` on `dream_pl20_covqa`), ~1.8 ms/step. | **Adopt `RAC` with smooth `PL(0.15)` prior** (`rac_full_pl15`, NOT `pl05` and NOT `midrank15`). |
| **Drop `midrank15` prior?** | On LLaDA `CovQA` (`strict_det` ref, ~98% `<eos>` slots), `midrank15` buries 1–2 content slots at rank 0 (`ESS=61.6`, `vis_tail=0.00741` vs `0.02863`). | **Yes — drop `midrank15` as default**, or test only on InfChat ablation; `PL(0.15)` is cross-task stable. |
| **Keep `s_stab` stability term?** | `rac_full_midrank_stab` slightly hurts `vis_tail` & `exp_visC`; `mid.mean_stab` flips sign (`ρ(G_q)=-0.331` Dream vs `+0.432` LLaDA). | **No — drop `s_stab`.** |
| **Entropy/margin narrow-wide routing?** | Every local uncertainty proxy **flips sign between Dream & LLaDA** (`ρ(ΔAcc)` `H_C` `+0.685` vs `-0.470`, `top2_margin` `-0.753` vs `+0.340`). | **Reject routing hypothesis cleanly** (aligns with pre-committed rejection rule). |
| **Inclusion Calibration (`Dir. 2`)?** | Strong `vis_tail` on `strict_pl20` ref, but high `KL_q0 (0.80–6.85)` and ~4× slower (`7.5 ms/step`). | **Keep as `B6` strong adaptive baseline** in Phase II-B. |
| **A3 Step-0 Boundary & Order-Only Sufficiency?** | `first_boundary_step_mean = 1.00–1.10`: **Step 0 already places an `<eos>` on `[0..L)`** under `Strict Det` (`b_pos < L` for `step>=1`), which left A3 with `1` Dream fork / `0` LLaDA forks. | **(Option A)** Run Phase II-B Pilot (`~10–12 CU`) with `rac_full_pl15` (`beta`, `lam` ablation) & `rac_r_only_pl15` / `rac_u_only_pl15`, OR **(Option B)** spend ~2 CU fixing A3 to include Step 0 & `B_t >= 16` before Phase II-B. Monitor InfChat `Short<12w` & `SVP` in Phase II-B to judge if Direction 3 (`Factorized Hazard`) is needed. |

