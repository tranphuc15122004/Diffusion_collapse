# Phase A Diagnostic Analysis — Consolidated Report & Decision Memo

**PPL Evaluator:** `None`

## 1. Run Summary Table (Tier-1 Output & Tier-2 Diagnostics)

| Run | N | CovQA NormRec@8 | CovQA Prec@8 | PopQA Head | PopQA Tail | VS_0.5 | Clusters | GeoMean PPL | ActLen | TruncRate | EarlyEOS% | rho_LTR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dream_inst_popqa_full_s64` | 200 | nan | nan | 0.436 | 0.126 | nan | nan | nan | nan | nan | nan | nan |
| `dream_inst_popqa_full_s32` | 200 | nan | nan | 0.430 | 0.125 | nan | nan | nan | nan | nan | nan | nan |
| `dream_inst_popqa_full_s16` | 200 | nan | nan | 0.384 | 0.069 | nan | nan | nan | nan | nan | nan | nan |
| `llada_inst_popqa_full_s64` | 200 | nan | nan | 0.369 | 0.122 | nan | nan | nan | nan | nan | nan | nan |
| `llada_inst_popqa_full_s32` | 200 | nan | nan | 0.381 | 0.111 | nan | nan | nan | nan | nan | nan | nan |
| `llada_inst_popqa_full_s16` | 200 | nan | nan | 0.371 | 0.106 | nan | nan | nan | nan | nan | nan | nan |

## 2. Paired Hypothesis Tests (Holm-Bonferroni Adjusted)

- **Dream FM-3 T64 -> T16 (PopQA Full)**: Delta Head=-0.0525 (p=0.0040), Delta Tail=-0.0575 (p_raw=0.0020, p_holm=0.0040), R-THR=0.619 [0.372, 0.875]
- **LLaDA FM-3 T64 -> T16 (PopQA Full)**: Delta Head=+0.0025 (p=0.9379), Delta Tail=-0.0163 (p_raw=0.3249, p_holm=0.3249), R-THR=0.862 [0.646, 1.051]
