# Stage II-F Evaluation & Fail-Closed Amendment Scorecard (`RCD`)

- **Zero Test Leakage Audit:** `clean_zero_leakage=True` (`test_unseen_touched=0/145`, `sealed_short_file_opened=False`, `unexpected_outside_allowlist=0`)

## 1. Stage II-F0 Matched-State Replay

- `dream_covqa_s101_replay`: `n_row_steps=3840`, `n_calib_states=2000`, `provenance={'n_retained': 2000, 'n_unique_prompts': 30, 'ref_policy_counts': {'strict_det': 1001, 'strict_pl15': 999}, 'strata_counts': {'strict_det/early': 334, 'strict_det/late': 334, 'strict_det/mid': 333, 'strict_pl15/early': 333, 'strict_pl15/late': 333, 'strict_pl15/mid': 333}}`
- `dream_infchat_s101_replay`: `n_row_steps=7680`, `n_calib_states=2000`, `provenance={'n_retained': 2000, 'n_unique_prompts': 30, 'ref_policy_counts': {'strict_det': 1001, 'strict_pl15': 999}, 'strata_counts': {'strict_det/early': 334, 'strict_det/late': 334, 'strict_det/mid': 333, 'strict_pl15/early': 333, 'strict_pl15/late': 333, 'strict_pl15/mid': 333}}`
- `llada_covqa_s101_replay`: `n_row_steps=3840`, `n_calib_states=2000`, `provenance={'n_retained': 2000, 'n_unique_prompts': 30, 'ref_policy_counts': {'strict_det': 1001, 'strict_pl15': 999}, 'strata_counts': {'strict_det/early': 334, 'strict_det/late': 334, 'strict_det/mid': 333, 'strict_pl15/early': 333, 'strict_pl15/late': 333, 'strict_pl15/mid': 333}}`
- `llada_infchat_s101_replay`: `n_row_steps=7680`, `n_calib_states=2000`, `provenance={'n_retained': 2000, 'n_unique_prompts': 30, 'ref_policy_counts': {'strict_det': 1001, 'strict_pl15': 999}, 'strata_counts': {'strict_det/early': 334, 'strict_det/late': 334, 'strict_det/mid': 333, 'strict_pl15/early': 333, 'strict_pl15/late': 333, 'strict_pl15/mid': 333}}`

## 4. Stage II-F3 Fresh-Seed Confirmation (`val_unseen`)

- Runs scored: `88` (`split=val_unseen`)

- **Amendment Gate Status:** `KEEP_M3_LOCKED` (`all_guardrails_pass=False`)

| Family | Inf `dSVP` vs Det | `dSVP` vs M3 (`p_holm`) | `dDistinct_k` | Cov `dRec` vs Det | Cov `acc_ci_low` | Short24 | Rep4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dream` | 0.0455 | 0.0041 (1.0) | 1.3 | 0.01488 | -0.05 | 0.9037 | 0.00427 |
| `llada` | 0.0213 | 0.0046 (1.0) | 0.45 | 0.01204 | -0.1437 | 0.9375 | 0.00444 |

## 5. Stage II-F3 Low-NFE Scalability (`k=4, 8`)

- Runs scored: `32` (`split=val_unseen`)

