# Phase A Diagnostic Analysis — Consolidated Report & Decision Memo

**PPL Evaluator:** `mistralai/Mistral-7B-v0.3`

## 1. Run Summary Table (Tier-1 Output & Tier-2 Diagnostics)

| Run | N | CovQA NormRec@8 | CovQA Prec@8 | PopQA Head | PopQA Tail | VS_0.5 | Clusters | Corpus GeoPPL | 4-gram Rep | ActLen | TruncRate | EarlyEOS% | rho_LTR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b0_val_llada_base_c00_thalf` | 40 | 0.142 | 0.533 | nan | nan | 3.223 | 3.95 | 17.57 | 0.042 | 127.5 | 0.000 | 0.000 | 0.784 |
| `b0_val_llada_c00_tfull` | 40 | 0.154 | 0.642 | nan | nan | 1.801 | 2.40 | 44.98 | 0.001 | 27.5 | 0.675 | 0.707 | 0.704 |
| `b0_val_llada_c01_tfull` | 40 | 0.160 | 0.642 | nan | nan | 1.610 | 2.10 | 43.86 | 0.001 | 20.0 | 0.787 | 0.734 | 0.634 |
| `b0_val_llada_c01_thalf` | 40 | 0.165 | 0.621 | nan | nan | 2.059 | 3.00 | 48.51 | 0.001 | 21.8 | 0.725 | 0.734 | 0.627 |
| `b0_val_llada_c10_tfull` | 40 | 0.123 | 0.592 | nan | nan | 2.332 | 6.55 | 7.20 | 0.029 | 74.7 | 0.156 | 0.157 | 0.738 |
| `b0_val_llada_c10_thalf` | 40 | 0.117 | 0.496 | nan | nan | 2.752 | 7.65 | 9.99 | 0.022 | 70.9 | 0.194 | 0.188 | 0.686 |
| `b0_val_llama_base_ar_t10` | 40 | 0.360 | 0.482 | nan | nan | 5.252 | 12.95 | 10.63 | 0.186 | nan | nan | nan | nan |
