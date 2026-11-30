# Phase A Diagnostic Analysis — Consolidated Report & Decision Memo

**PPL Evaluator:** `mistralai/Mistral-7B-v0.3`

## 1. Run Summary Table (Tier-1 Output & Tier-2 Diagnostics)

| Run | N | CovQA NormRec@8 | CovQA Prec@8 | PopQA Head | PopQA Tail | VS_0.5 | Clusters | GeoMean PPL | ActLen | TruncRate | EarlyEOS% | rho_LTR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dream_base_entropy` | 100 | 0.237 | 0.667 | 0.519 | 0.175 | 3.917 | 7.70 | 15.80 | 119.4 | 0.013 | 0.001 | 1.000 |
| `dream_inst_entropy` | 100 | 0.208 | 0.627 | 0.500 | 0.163 | 3.501 | 12.97 | 11.87 | 72.7 | 0.167 | 0.113 | 1.000 |
| `qwen_base_ar` | 100 | 0.242 | 0.743 | 0.606 | 0.163 | 3.445 | 8.07 | 17.68 | nan | nan | nan | nan |
| `qwen_inst_ar` | 100 | 0.150 | 0.788 | 0.650 | 0.150 | 2.907 | 14.80 | 14.07 | nan | nan | nan | nan |
| `dream_inst_popqa_s32` | 40 | nan | nan | 0.494 | 0.156 | nan | nan | nan | nan | nan | nan | nan |
| `dream_inst_popqa_s16` | 40 | nan | nan | 0.444 | 0.069 | nan | nan | nan | nan | nan | nan | nan |
| `fm4_dream_inst_entropy` | 30 | 0.263 | 0.680 | nan | 0.212 | 4.238 | 19.60 | 10.21 | 79.1 | 0.163 | 0.109 | 1.000 |
| `fm4_dream_inst_origin` | 30 | 0.325 | 0.745 | nan | 0.188 | 4.326 | 13.30 | 20.72 | 45.5 | 0.438 | 0.634 | 0.023 |
| `fm4_dream_inst_maskgit_plus` | 30 | 0.287 | 0.712 | nan | 0.212 | 2.200 | 2.50 | 104.78 | 12.2 | 0.738 | 0.787 | 0.715 |
| `fm4_dream_inst_topk_margin` | 30 | 0.275 | 0.628 | nan | 0.188 | 2.882 | 3.40 | 135.92 | 13.2 | 0.738 | 0.785 | 0.672 |
| `fm4_dream_inst_semi_ar_b32` | 30 | 0.250 | 0.850 | nan | 0.200 | 2.148 | 2.90 | 178.56 | 21.6 | 0.600 | 0.443 | 0.682 |
| `dream_inst_open_fewshot` | 30 | nan | nan | nan | nan | 3.658 | 7.97 | 16.00 | 90.2 | 0.046 | 0.030 | 1.000 |
| `qwen_inst_open_fewshot` | 30 | nan | nan | nan | nan | 3.065 | 8.07 | 28.20 | nan | nan | nan | nan |
| `qwen_inst_ar_t08` | 100 | 0.171 | 0.788 | 0.637 | 0.150 | 3.097 | 15.90 | 17.97 | nan | nan | nan | nan |
| `qwen_inst_ar_t10` | 100 | 0.200 | 0.793 | 0.619 | 0.150 | 3.363 | 17.23 | 22.49 | nan | nan | nan | nan |
| `llada_base_entropy` | 100 | 0.179 | 0.638 | 0.438 | 0.156 | 3.125 | 5.57 | 25.85 | 126.1 | 0.004 | 0.000 | 0.886 |
| `llada_inst_entropy` | 100 | 0.171 | 0.677 | 0.406 | 0.206 | 2.489 | 4.10 | 339.68 | 31.1 | 0.662 | 0.728 | 0.546 |
| `llada_inst_semi_ar` | 100 | 0.167 | 0.669 | 0.400 | 0.150 | 2.413 | 7.97 | 25.51 | 76.4 | 0.271 | 0.247 | 0.841 |
| `llada_inst_open_fewshot` | 30 | nan | nan | nan | nan | 1.871 | 1.63 | 683.85 | 9.4 | 0.958 | 0.884 | 0.446 |
| `llama_base_ar` | 100 | 0.333 | 0.655 | 0.613 | 0.175 | 4.550 | 10.47 | 19.61 | nan | nan | nan | nan |
| `llama_inst_ar` | 100 | 0.204 | 0.760 | 0.613 | 0.113 | 2.900 | 14.57 | 13.09 | nan | nan | nan | nan |
| `llama_inst_open_fewshot` | 30 | nan | nan | nan | nan | 3.480 | 8.43 | 23.96 | nan | nan | nan | nan |
| `llama_inst_ar_t08` | 100 | 0.329 | 0.762 | 0.613 | 0.119 | 3.269 | 17.70 | 15.95 | nan | nan | nan | nan |
| `llama_inst_ar_t10` | 100 | 0.367 | 0.728 | 0.588 | 0.131 | 3.504 | 18.60 | 18.51 | nan | nan | nan | nan |
| `llada_inst_popqa_s32` | 40 | nan | nan | 0.400 | 0.150 | nan | nan | nan | nan | nan | nan | nan |
| `llada_inst_popqa_s16` | 40 | nan | nan | 0.406 | 0.169 | nan | nan | nan | nan | nan | nan | nan |
| `fm4_llada_inst_entropy` | 30 | 0.263 | 0.780 | nan | 0.212 | 2.599 | 5.30 | 154.58 | 43.2 | 0.600 | 0.610 | 0.592 |
| `fm4_llada_inst_origin` | 30 | 0.287 | 0.695 | nan | 0.175 | 3.804 | 12.90 | 20.29 | 61.0 | 0.325 | 0.522 | 0.006 |
| `fm4_llada_inst_maskgit_plus` | 30 | 0.250 | 0.780 | nan | 0.200 | 1.981 | 3.40 | 336.84 | 32.1 | 0.700 | 0.664 | 0.648 |
| `fm4_llada_inst_topk_margin` | 30 | 0.263 | 0.780 | nan | 0.200 | 2.725 | 5.70 | 158.05 | 34.5 | 0.675 | 0.649 | 0.550 |
| `fm4_llada_inst_semi_ar_b32` | 30 | 0.287 | 0.775 | nan | 0.200 | 2.482 | 7.70 | 20.97 | 66.8 | 0.400 | 0.372 | 0.783 |

## 2. Paired Hypothesis Tests (Holm-Bonferroni Adjusted)

- **Dream Base -> Inst (CovQA)** (n=30): Delta NormRecall=-0.0292 [-0.0833, +0.0208], p_raw=0.3684, p_holm=1.0000
- **Qwen Base -> Inst (CovQA)** (n=30): Delta NormRecall=-0.0917 [-0.1417, -0.0500], p_raw=0.0001, p_holm=0.0007
- **LLaDA Base -> Inst (CovQA)** (n=30): Delta NormRecall=-0.0125 [-0.0667, +0.0458], p_raw=0.7931, p_holm=1.0000
- **LLaDA Base -> Inst global (CovQA)** (n=30): Delta NormRecall=-0.0083 [-0.0584, +0.0458], p_raw=0.8939, p_holm=1.0000
- **Llama-3.1 Base -> Inst (CovQA)** (n=30): Delta NormRecall=-0.1292 [-0.1917, -0.0750], p_raw=0.0003, p_holm=0.0018
- **Dream FM-3 T64 -> T16 (PopQA Pilot)**: Delta Head=-0.0563 (p=0.1281), Delta Tail=-0.0938 (p_raw=0.1257, p_holm=0.6285), R-THR=0.477 [0.000, 1.000]
- **LLaDA FM-3 T64 -> T16 (PopQA Pilot)**: Delta Head=+0.0063 (p=1.0000), Delta Tail=+0.0187 (p_raw=0.4999, p_holm=1.0000), R-THR=1.108 [0.966, 1250000.000]
