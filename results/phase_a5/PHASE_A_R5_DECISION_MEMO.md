# Phase A Diagnostic Analysis — Consolidated Report & Decision Memo

**PPL Evaluator:** `mistralai/Mistral-7B-v0.3`

## 1. Run Summary Table (Tier-1 Output & Tier-2 Diagnostics)

| Run | N | CovQA NormRec@8 | CovQA Prec@8 | PopQA Head | PopQA Tail | VS_0.5 | Clusters | Corpus GeoPPL | 4-gram Rep | ActLen | TruncRate | EarlyEOS% | rho_LTR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `a1_dream_inst_nf4_fp32_entropy` | 30 | 0.225 | 0.667 | nan | 0.212 | 2.641 | 3.80 | 20.70 | 0.000 | 13.8 | 0.850 | 0.790 | 0.703 |
| `a2_dream_inst_bf16_fp32_entropy` | 30 | 0.237 | 0.742 | nan | 0.212 | 2.834 | 4.80 | 17.57 | 0.000 | 18.4 | 0.838 | 0.704 | 0.709 |
| `a3_dream_inst_bf16_explicit_ltr_popqa_s16` | 40 | nan | nan | 0.456 | 0.125 | nan | nan | nan | nan | nan | nan | nan | nan |
| `a3_dream_inst_bf16_explicit_ltr_s64` | 30 | 0.263 | 0.767 | nan | 0.237 | 4.209 | 21.00 | 5.93 | 0.008 | 88.0 | 0.100 | 0.081 | 1.000 |
| `canvas_dream_entropy_L128_T128` | 15 | nan | nan | nan | nan | 2.619 | 3.80 | 21.68 | 0.000 | 14.9 | 0.833 | 0.775 | 0.635 |
| `canvas_dream_entropy_L128_T64` | 15 | nan | nan | nan | nan | 2.780 | 4.33 | 31.44 | 0.009 | 16.3 | 0.842 | 0.771 | 0.628 |
| `canvas_dream_entropy_L256_T256` | 15 | nan | nan | nan | nan | 2.360 | 2.40 | 27.61 | 0.000 | 11.6 | 0.825 | 0.897 | 0.639 |
| `canvas_dream_entropy_L256_T64` | 15 | nan | nan | nan | nan | 2.760 | 2.53 | 59.35 | 0.000 | 11.3 | 0.817 | 0.893 | 0.674 |
| `canvas_dream_entropy_L32_T32` | 15 | nan | nan | nan | nan | 2.990 | 3.60 | 16.33 | 0.000 | 19.3 | 0.550 | 0.378 | 0.714 |
| `canvas_dream_entropy_L64_T64` | 15 | nan | nan | nan | nan | 2.760 | 5.60 | 14.64 | 0.002 | 24.9 | 0.675 | 0.450 | 0.597 |
| `canvas_llada_entropy_L128_T128` | 15 | nan | nan | nan | nan | 2.507 | 4.40 | 20.93 | 0.001 | 34.6 | 0.650 | 0.678 | 0.622 |
| `canvas_llada_entropy_L128_T64` | 15 | nan | nan | nan | nan | 2.792 | 7.13 | 33.14 | 0.002 | 43.0 | 0.575 | 0.631 | 0.588 |
| `canvas_llada_entropy_L256_T256` | 15 | nan | nan | nan | nan | 2.249 | 4.67 | 39.08 | 0.006 | 27.5 | 0.800 | 0.862 | 0.680 |
| `canvas_llada_entropy_L256_T64` | 15 | nan | nan | nan | nan | 2.662 | 5.13 | 41.84 | 0.004 | 27.5 | 0.742 | 0.855 | 0.670 |
| `canvas_llada_entropy_L32_T32` | 15 | nan | nan | nan | nan | 2.530 | 2.47 | 57.60 | 0.000 | 16.8 | 0.500 | 0.454 | 0.603 |
| `canvas_llada_entropy_L64_T64` | 15 | nan | nan | nan | nan | 2.564 | 4.27 | 39.27 | 0.000 | 26.2 | 0.525 | 0.531 | 0.627 |
| `fact_dream_entropy_eos35_algtemp00` | 20 | 0.225 | 0.767 | nan | nan | 3.683 | 22.80 | 3.51 | 0.156 | 125.5 | 0.000 | 0.000 | 0.581 |
| `fact_dream_entropy_eos35_algtemp10` | 20 | 0.275 | 0.673 | nan | nan | 4.166 | 27.60 | 4.82 | 0.097 | 126.2 | 0.013 | 0.000 | 0.085 |
| `fact_dream_maskgit_eos00_algtemp10` | 20 | 0.250 | 0.647 | nan | nan | 4.147 | 13.50 | 13.34 | 0.005 | 51.6 | 0.463 | 0.616 | 0.087 |
| `fact_dream_maskgit_eos35_algtemp10` | 20 | 0.263 | 0.728 | nan | nan | 4.273 | 27.40 | 5.00 | 0.102 | 125.9 | 0.000 | 0.000 | 0.025 |
| `fact_llada_entropy_eos35_algtemp10` | 20 | 0.362 | 0.750 | nan | nan | 3.857 | 25.40 | 4.79 | 0.059 | 125.7 | 0.000 | 0.000 | 0.116 |
| `fact_llada_maskgit_eos00_algtemp10` | 20 | 0.300 | 0.830 | nan | nan | 3.674 | 11.60 | 13.36 | 0.003 | 61.2 | 0.375 | 0.556 | 0.040 |
| `fact_llada_maskgit_eos35_algtemp00` | 20 | 0.212 | 0.875 | nan | nan | 2.892 | 13.80 | 3.41 | 0.134 | 126.2 | 0.000 | 0.000 | 0.412 |
| `fact_llada_maskgit_eos35_algtemp10` | 20 | 0.375 | 0.739 | nan | nan | 3.887 | 25.40 | 5.31 | 0.047 | 125.7 | 0.000 | 0.000 | 0.020 |
