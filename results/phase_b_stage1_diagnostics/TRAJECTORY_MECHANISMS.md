# Stage 1 Mechanistic Trajectory Diagnostics (`val_unseen`, `K=8`)

| Run | `N_traj` | `LockIn Act@4 ↑` | `H_order (bits)` | `CommonPos` | `D_t (Early Div)` | `Pos0 Step` | `Boundary EOS` | `Earliest EOS` | `EOS<Pos0 Rate` | `ActLen (tok)` | `Branch DiffGrp` | `Branch SameGrp` | `Step1 H_mask (bits*)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dream_base_c00_t06` | 20 | 0.867 | 1.601 | 64.0 | 0.174 | 15.72 | 18.00 | 18.00 | 0.000 | 63.83 | 5.30 | 7.30 | 9.36 |
| `dream_base_c00_t10` | 20 | 0.717 | 2.288 | 64.0 | 0.466 | 7.81 | 12.25 | 12.25 | 0.000 | 60.61 | 1.90 | 2.14 | 9.36 |
| `dream_c00_t06` | 20 | 0.856 | 0.346 | 17.6 | 0.178 | 15.41 | 7.22 | 1.30 | 0.750 | 15.04 | 16.97 | 21.40 | 7.30 |
| `dream_c00_t10` | 20 | 0.734 | 0.967 | 20.4 | 0.369 | 18.76 | 13.90 | 1.15 | 0.869 | 13.32 | 22.47 | 14.16 | 7.30 |
| `dream_c10_t06` | 20 | 0.748 | 1.543 | 59.5 | 0.243 | 10.73 | 19.60 | 17.06 | 0.263 | 55.93 | 5.44 | 9.21 | 7.30 |
| `dream_c10_t10` | 20 | 0.615 | 2.160 | 62.9 | 0.416 | 10.22 | 11.54 | 3.64 | 0.550 | 52.88 | 1.47 | 2.28 | 7.30 |
| `llada_base_c00_t06` | 20 | 0.942 | 1.327 | 64.0 | 0.145 | 13.64 | 14.00 | 14.00 | 0.006 | 63.56 | 9.45 | 7.62 | 3.30 |
| `llada_base_c00_t10` | 20 | 0.834 | 2.030 | 64.0 | 0.382 | 10.84 | 8.90 | 8.90 | 0.013 | 59.09 | 2.52 | 2.36 | 8.22 |
| `llada_c00_t06` | 20 | 0.988* | 0.060 | 2.0 | 0.000 | 21.48 | 16.11 | 1.10 | 0.900 | 2.02 | 32.00 | 32.94 | 0.09 |
| `llada_c00_t10` | 20 | 0.927* | 0.183 | 1.7 | 0.000 | 29.14 | 16.96 | 1.00 | 0.950 | 1.51 | 32.00 | 32.93 | 0.47 |
| `llada_c10_t06` | 20 | 0.847 | 0.855 | 49.5 | 0.301 | 10.03 | 20.80 | 17.31 | 0.369 | 40.07 | 3.45 | 10.45 | 0.09 |
| `llada_c10_t10` | 20 | 0.811 | 1.047 | 17.8 | 0.233 | 15.22 | 21.81 | 3.14 | 0.688 | 14.25 | 2.57 | 8.80 | 0.47 |
| `oc_dream_c10` | 20 | 0.748 | 1.543 | 59.5 | 0.243 | 10.73 | 19.60 | 17.06 | 0.263 | 55.93 | 5.44 | 9.21 | 7.30 |
| `oc_dream_nonstop_order` | 20 | 0.206 | 2.629 | 63.2 | 0.833 | 12.05 | 26.40 | 25.09 | 0.169 | 60.76 | 1.06 | 1.35 | 7.30 |
| `oc_llada2_block_conf` | 20 | 1.000* | 0.070 | 6.8 | 0.000 | 5.00 | 5.66 | 1.50 | 0.500 | 6.78 | 16.00 | 29.29 | 1.23 |
| `oc_llada2_nonstop_order` | 20 | 0.685 | 1.250 | 17.4 | 0.441 | 4.42 | 6.55 | 2.89 | 0.619 | 12.89 | 1.20 | 11.43 | 1.23 |
| `oc_llada_c10` | 20 | 0.847 | 0.855 | 49.5 | 0.301 | 10.03 | 20.80 | 17.31 | 0.369 | 40.07 | 3.45 | 10.45 | 0.09 |
| `oc_llada_nonstop_order` | 20 | 0.511 | 2.008 | 57.0 | 0.612 | 7.80 | 22.56 | 20.73 | 0.237 | 43.71 | 1.23 | 6.38 | 0.09 |
| `oc_sdar_block_conf` | 20 | 0.936* | 0.373 | 3.5 | 0.013 | 12.74 | 12.56 | 1.05 | 0.950 | 3.41 | 14.86 | 27.97 | 0.90 |
| `oc_sdar_nonstop_order` | 20 | 0.817* | 0.895 | 4.5 | 0.186 | 12.25 | 12.07 | 1.12 | 0.931 | 4.03 | 10.25 | 19.25 | 0.91 |

*Note on `LockIn Act@4*`: Asterisk marks runs with `ActLen < 8` where top-4 active-position overlap is length-confounded; rely on `H_order`, `CommonPos`, and `D_t`.
*Note on `Step1 H_mask (bits*)`: All trajectories use `log2` (bits), NOT nats. However, `Dream` logs pre-temperature (`T=1.0`) logits over 64 canvas slots, `LLaDA` logs post-`(T, top_p)` logits over 64 slots, and `BlockDiff` (`LLaDA2`/`SDAR`) logs post-`(T, top_p)` logits over 32 Block-1 slots. See `STEP1_ENTROPY_PROBE.md` for unified `pos0` / `non_eos` bits.

## Dream Order-Only EOS-Shift Stratification (`|ΔFirst EOS Step| <= 2.0` vs `> 2.0`)

| Stratum | `N_prompts` | `Mean ΔFirst EOS Step` | `ΔCov Groups (Sum)` | `ΔCov Recall@8` | `ΔAcc` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Low EOS shift (`<= 2.0`) | 2 | +1.23 | -1 | -0.0132 | -0.0625 |
| High EOS shift (`> 2.0`) | 18 | +7.42 | +6 | +0.0150 | -0.0347 |
