# Phase A Diagnostic Analysis — Consolidated Report & Decision Memo

**PPL Evaluator:** `mistralai/Mistral-7B-v0.3`

## 1. Run Summary Table (Tier-1 Output & Tier-2 Diagnostics)

| Run | N | CovQA NormRec@8 | CovQA Prec@8 | PopQA Head | PopQA Tail | VS_0.5 | Clusters | GeoMean PPL | ActLen | TruncRate | EarlyEOS% | rho_LTR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `probe1_dream_maskgit_eos35` | 20 | 0.212 | 0.850 | nan | nan | 3.194 | 12.70 | 3.10 | 124.9 | 0.025 | 0.000 | 0.348 |
| `probe1_dream_maskgit_eos70` | 20 | 0.200 | 0.850 | nan | nan | 3.143 | 13.10 | 2.97 | 127.2 | 0.000 | 0.000 | 0.339 |
| `probe1_llada_entropy_eos35` | 20 | 0.200 | 0.700 | nan | nan | 3.430 | 21.40 | 3.81 | 126.2 | 0.000 | 0.000 | 0.507 |
| `probe1_llada_maskgit_eos35` | 20 | 0.212 | 0.825 | nan | nan | 3.066 | 15.90 | 3.51 | 125.5 | 0.000 | 0.000 | 0.358 |
| `probe2_dream_maskgit_L32` | 10 | nan | nan | nan | nan | 2.002 | 2.70 | 204.99 | 18.5 | 0.600 | 0.397 | 0.700 |
| `probe2_dream_maskgit_L64` | 10 | nan | nan | nan | nan | 2.197 | 3.80 | 439.52 | 31.3 | 0.588 | 0.389 | 0.658 |
| `probe2_dream_maskgit_L256` | 5 | nan | nan | nan | nan | 1.858 | 4.40 | 23.66 | 23.4 | 0.700 | 0.900 | 0.697 |
| `probe2_llada_entropy_L32` | 10 | nan | nan | nan | nan | 2.650 | 2.70 | 484.42 | 12.1 | 0.725 | 0.542 | 0.605 |
| `probe2_llada_entropy_L64` | 10 | nan | nan | nan | nan | 2.655 | 4.60 | 225.56 | 14.8 | 0.762 | 0.625 | 0.569 |
| `probe2_llada_entropy_L256` | 5 | nan | nan | nan | nan | 1.826 | 6.40 | 19.48 | 46.8 | 0.650 | 0.770 | 0.813 |
| `probe3_llada_entropy_algtemp10` | 20 | 0.275 | 0.735 | nan | nan | 3.798 | 10.10 | 24.84 | 47.7 | 0.487 | 0.687 | 0.194 |
| `probe4_llada_semi_ar_popqa_s16` | 40 | nan | nan | 0.400 | 0.150 | nan | nan | nan | nan | nan | nan | nan |
