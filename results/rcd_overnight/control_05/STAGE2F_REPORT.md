# Stage II-F Evaluation & Fail-Closed Amendment Scorecard (`RCD`)

- **Zero Test Leakage Audit:** `clean_zero_leakage=True` (`test_unseen_touched=0/145`, `sealed_short_file_opened=False`, `unexpected_outside_allowlist=0`)

## 1. Stage II-F0 Matched-State Replay

- `dream_covqa_s101_replay`: `n_row_steps=3840`, `n_calib_states=2000`, `provenance={'n_retained': 2000, 'n_unique_prompts': 30, 'ref_policy_counts': {'strict_det': 1001, 'strict_pl15': 999}, 'strata_counts': {'strict_det/early': 334, 'strict_det/late': 334, 'strict_det/mid': 333, 'strict_pl15/early': 333, 'strict_pl15/late': 333, 'strict_pl15/mid': 333}}`
- `dream_infchat_s101_replay`: `n_row_steps=7680`, `n_calib_states=2000`, `provenance={'n_retained': 2000, 'n_unique_prompts': 30, 'ref_policy_counts': {'strict_det': 1001, 'strict_pl15': 999}, 'strata_counts': {'strict_det/early': 334, 'strict_det/late': 334, 'strict_det/mid': 333, 'strict_pl15/early': 333, 'strict_pl15/late': 333, 'strict_pl15/mid': 333}}`
- `llada_covqa_s101_replay`: `n_row_steps=3840`, `n_calib_states=2000`, `provenance={'n_retained': 2000, 'n_unique_prompts': 30, 'ref_policy_counts': {'strict_det': 1001, 'strict_pl15': 999}, 'strata_counts': {'strict_det/early': 334, 'strict_det/late': 334, 'strict_det/mid': 333, 'strict_pl15/early': 333, 'strict_pl15/late': 333, 'strict_pl15/mid': 333}}`
- `llada_infchat_s101_replay`: `n_row_steps=7680`, `n_calib_states=2000`, `provenance={'n_retained': 2000, 'n_unique_prompts': 30, 'ref_policy_counts': {'strict_det': 1001, 'strict_pl15': 999}, 'strata_counts': {'strict_det/early': 334, 'strict_det/late': 334, 'strict_det/mid': 333, 'strict_pl15/early': 333, 'strict_pl15/late': 333, 'strict_pl15/mid': 333}}`

## 2. Stage II-F1 Dev-Touched Screening & Q_ctrl (No Amendment Decision)

- Runs scored: `46` (`split=pilot`)

