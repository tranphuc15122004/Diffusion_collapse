# Phase A Diagnostic Analysis — Consolidated Report & Decision Memo

**PPL Evaluator:** `mistralai/Mistral-7B-v0.3`

## 1. Run Summary Table (Tier-1 Output & Tier-2 Diagnostics)

| Run | N | CovQA NormRec@8 | CovQA Prec@8 | PopQA Head | PopQA Tail | VS_0.5 | Clusters | Corpus GeoPPL | 4-gram Rep | ActLen | TruncRate | EarlyEOS% | rho_LTR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b0_e3_dream_c01_veto` | 20 | 0.148 | 0.588 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| `b0_e3_dream_c11_veto` | 20 | 0.117 | 0.477 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| `b0_val_dream_base_c00_thalf` | 40 | 0.117 | 0.592 | nan | nan | 3.228 | 5.55 | 21.17 | 0.023 | 120.7 | 0.000 | 0.001 | 0.423 |
| `b0_val_dream_c00_tfull` | 40 | 0.160 | 0.615 | nan | nan | 1.979 | 1.75 | 33.84 | 0.001 | 13.3 | 0.662 | 0.840 | 0.691 |
| `b0_val_dream_c01_tfull` | 40 | 0.048 | 0.300 | nan | nan | 1.271 | 0.85 | 84.54 | 0.000 | 5.4 | 0.925 | 0.864 | 0.848 |
| `b0_val_dream_c01_thalf` | 40 | 0.054 | 0.325 | nan | nan | 1.262 | 0.80 | 98.41 | 0.000 | 5.2 | 0.944 | 0.871 | 0.825 |
| `b0_val_dream_c10_tfull` | 40 | 0.148 | 0.633 | nan | nan | 2.445 | 6.40 | 10.12 | 0.036 | 58.6 | 0.256 | 0.218 | 0.717 |
| `b0_val_dream_c10_thalf` | 40 | 0.148 | 0.658 | nan | nan | 2.976 | 5.95 | 12.58 | 0.064 | 53.3 | 0.281 | 0.225 | 0.684 |
| `b0_val_qwen_base_ar_t10` | 40 | 0.333 | 0.613 | nan | nan | 4.190 | 9.15 | 12.30 | 0.001 | nan | nan | nan | nan |
