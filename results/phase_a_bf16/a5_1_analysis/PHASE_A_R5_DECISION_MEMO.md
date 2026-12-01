# Phase A Diagnostic Analysis — Consolidated Report & Decision Memo

**PPL Evaluator:** `mistralai/Mistral-7B-v0.3`

## 1. Run Summary Table (Tier-1 Output & Tier-2 Diagnostics)

| Run | N | CovQA NormRec@8 | CovQA Prec@8 | PopQA Head | PopQA Tail | VS_0.5 | Clusters | Corpus GeoPPL | 4-gram Rep | ActLen | TruncRate | EarlyEOS% | rho_LTR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dream_base_entropy` | 100 | 0.175 | 0.615 | 0.494 | 0.194 | 3.247 | 6.50 | 13.30 | nan | 115.9 | 0.033 | 0.004 | 0.672 |
| `dream_inst_entropy` | 100 | 0.146 | 0.606 | 0.500 | 0.163 | 2.359 | 2.73 | 24.64 | nan | 12.8 | 0.808 | 0.849 | 0.636 |
| `dream_inst_open_fewshot` | 30 | nan | nan | nan | nan | 2.122 | 1.23 | 65.55 | nan | 4.8 | 0.954 | 0.956 | 0.412 |
| `dream_inst_popqa_full_s16` | 200 | nan | nan | 0.494 | 0.133 | nan | nan | nan | nan | nan | nan | nan | nan |
| `dream_inst_popqa_full_s32` | 200 | nan | nan | 0.494 | 0.138 | nan | nan | nan | nan | nan | nan | nan | nan |
| `dream_inst_popqa_full_s64` | 200 | nan | nan | 0.502 | 0.136 | nan | nan | nan | nan | nan | nan | nan | nan |
| `dream_inst_popqa_s16` | 40 | nan | nan | 0.500 | 0.156 | nan | nan | nan | nan | nan | nan | nan | nan |
| `fm4_dream_inst_entropy` | 30 | 0.212 | 0.733 | nan | 0.200 | 2.719 | 4.90 | 17.42 | nan | 19.7 | 0.800 | 0.693 | 0.702 |
| `fm4_dream_inst_maskgit_plus` | 30 | 0.212 | 0.733 | nan | 0.212 | 2.183 | 3.10 | 17.67 | nan | 15.6 | 0.912 | 0.733 | 0.719 |
| `fm4_dream_inst_origin` | 30 | 0.287 | 0.693 | nan | 0.175 | 4.507 | 14.40 | 14.66 | nan | 55.6 | 0.388 | 0.562 | 0.006 |
| `fm4_dream_inst_semi_ar_b32` | 30 | 0.212 | 0.800 | nan | 0.200 | 2.317 | 4.30 | 14.59 | nan | 24.8 | 0.588 | 0.454 | 0.718 |
| `fm4_dream_inst_topk_margin` | 30 | 0.212 | 0.733 | nan | 0.212 | 2.583 | 4.00 | 19.85 | nan | 14.7 | 0.875 | 0.741 | 0.689 |
| `fm4_llada_inst_entropy` | 30 | 0.237 | 0.775 | nan | 0.125 | 2.380 | 5.00 | 20.38 | nan | 35.8 | 0.675 | 0.642 | 0.643 |
| `fm4_llada_inst_maskgit_plus` | 30 | 0.237 | 0.775 | nan | 0.138 | 1.813 | 3.30 | 23.26 | nan | 32.2 | 0.700 | 0.660 | 0.671 |
| `fm4_llada_inst_origin` | 30 | 0.338 | 0.673 | nan | 0.188 | 3.878 | 12.40 | 14.20 | nan | 55.5 | 0.325 | 0.565 | 0.018 |
| `fm4_llada_inst_semi_ar_b32` | 30 | 0.263 | 0.800 | nan | 0.163 | 2.318 | 7.10 | 10.17 | nan | 65.7 | 0.400 | 0.376 | 0.797 |
| `fm4_llada_inst_topk_margin` | 30 | 0.237 | 0.775 | nan | 0.138 | 2.143 | 4.10 | 22.67 | nan | 31.5 | 0.688 | 0.653 | 0.590 |
| `llada_base_entropy` | 100 | 0.192 | 0.644 | 0.438 | 0.206 | 3.045 | 5.00 | 13.99 | nan | 125.7 | 0.004 | 0.000 | 0.889 |
| `llada_inst_entropy` | 100 | 0.150 | 0.636 | 0.456 | 0.113 | 2.397 | 4.07 | 33.85 | nan | 30.1 | 0.696 | 0.738 | 0.586 |
| `llada_inst_open_fewshot` | 30 | nan | nan | nan | nan | 1.810 | 1.80 | 48.30 | nan | 10.7 | 0.929 | 0.888 | 0.492 |
| `llada_inst_popqa_full_s16` | 200 | nan | nan | 0.371 | 0.106 | nan | nan | nan | nan | nan | nan | nan | nan |
| `llada_inst_popqa_full_s32` | 200 | nan | nan | 0.370 | 0.110 | nan | nan | nan | nan | nan | nan | nan | nan |
| `llada_inst_popqa_full_s64` | 200 | nan | nan | 0.391 | 0.102 | nan | nan | nan | nan | nan | nan | nan | nan |
| `llada_inst_popqa_s16` | 40 | nan | nan | 0.400 | 0.138 | nan | nan | nan | nan | nan | nan | nan | nan |
| `llada_inst_semi_ar` | 100 | 0.167 | 0.664 | 0.450 | 0.131 | 2.328 | 7.47 | 8.42 | nan | 74.3 | 0.267 | 0.248 | 0.819 |
| `llama_base_ar` | 100 | 0.329 | 0.690 | 0.644 | 0.200 | 4.359 | 11.83 | 8.55 | nan | nan | nan | nan | nan |
| `llama_inst_ar` | 100 | 0.242 | 0.773 | 0.681 | 0.138 | 2.977 | 15.73 | 6.50 | nan | nan | nan | nan | nan |
| `llama_inst_ar_t08` | 100 | 0.300 | 0.723 | 0.694 | 0.125 | 3.249 | 17.63 | 6.72 | nan | nan | nan | nan | nan |
| `llama_inst_ar_t10` | 100 | 0.338 | 0.678 | 0.700 | 0.125 | 3.464 | 20.07 | 7.43 | nan | nan | nan | nan | nan |
| `llama_inst_open_fewshot` | 30 | nan | nan | nan | nan | 3.333 | 8.40 | 10.64 | nan | nan | nan | nan | nan |
| `probe1_dream_maskgit_eos35` | 20 | 0.200 | 0.850 | nan | nan | 2.825 | 13.50 | 3.11 | nan | 126.9 | 0.000 | 0.000 | 0.448 |
| `probe1_llada_entropy_eos35` | 20 | 0.263 | 0.777 | nan | nan | 3.419 | 21.10 | 3.76 | nan | 127.5 | 0.000 | 0.000 | 0.512 |
| `probe3_dream_entropy_algtemp10` | 20 | 0.275 | 0.840 | nan | nan | 3.829 | 10.10 | 12.87 | nan | 39.8 | 0.588 | 0.766 | 0.174 |
| `probe3_llada_entropy_algtemp10` | 20 | 0.275 | 0.752 | nan | nan | 3.765 | 10.60 | 19.33 | nan | 50.9 | 0.463 | 0.669 | 0.122 |
| `probe4_llada_semi_ar_popqa_s16` | 40 | nan | nan | 0.400 | 0.113 | nan | nan | nan | nan | nan | nan | nan | nan |
| `qwen_base_ar` | 100 | 0.229 | 0.734 | 0.662 | 0.156 | 3.483 | 8.37 | 9.56 | nan | nan | nan | nan | nan |
| `qwen_inst_ar` | 100 | 0.150 | 0.766 | 0.644 | 0.150 | 2.811 | 14.13 | 8.30 | nan | nan | nan | nan | nan |
| `qwen_inst_ar_t08` | 100 | 0.167 | 0.748 | 0.600 | 0.150 | 3.005 | 15.57 | 8.54 | nan | nan | nan | nan | nan |
| `qwen_inst_ar_t10` | 100 | 0.196 | 0.738 | 0.588 | 0.144 | 3.253 | 16.30 | 9.14 | nan | nan | nan | nan | nan |
| `qwen_inst_open_fewshot` | 30 | nan | nan | nan | nan | 2.993 | 9.17 | 12.85 | nan | nan | nan | nan | nan |

## 2. Paired Hypothesis Tests (Holm-Bonferroni Adjusted)

- **Dream Base -> Inst (CovQA)** (n=30): Delta NormRecall=-0.0292 [-0.0750, +0.0125], p_raw=0.2816, p_holm=1.0000
- **Qwen Base -> Inst (CovQA)** (n=30): Delta NormRecall=-0.0792 [-0.1375, -0.0250], p_raw=0.0209, p_holm=0.1672
- **LLaDA Base -> Inst (CovQA)** (n=30): Delta NormRecall=-0.0250 [-0.0667, +0.0168], p_raw=0.3475, p_holm=1.0000
- **LLaDA Base -> Inst global (CovQA)** (n=30): Delta NormRecall=-0.0417 [-0.0958, +0.0167], p_raw=0.1903, p_holm=1.0000
- **Llama-3.1 Base -> Inst (CovQA)** (n=30): Delta NormRecall=-0.0875 [-0.1333, -0.0417], p_raw=0.0014, p_holm=0.0126
- **Dream FM-3 T64 -> T16 (PopQA Full)**: Delta Head=-0.0088 (p=0.6428), Delta Tail=-0.0037 (p_raw=0.8742, p_holm=1.0000), Tail-vs-Head diff=+0.0050 (p=0.8361), R-THR=0.990 [0.837, 1.124]
- **LLaDA FM-3 T64 -> T16 (PopQA Full)**: Delta Head=-0.0200 (p=0.3446), Delta Tail=+0.0037 (p_raw=0.7461, p_holm=1.0000), Tail-vs-Head diff=+0.0238 (p=0.2729), R-THR=1.092 [0.930, 1.298]
- **Dream FM-3 T64 -> T16 (PopQA Pilot)**: Delta Head=+0.0000 (p=1.0000), Delta Tail=-0.0063 (p_raw=1.0000, p_holm=1.0000), Tail-vs-Head diff=-0.0063 (p=1.0000), R-THR=0.962 [0.561, 1.215]
- **LLaDA FM-3 T64 -> T16 (PopQA Pilot)**: Delta Head=-0.0500 (p=1.0000), Delta Tail=+0.0063 (p_raw=1.0000, p_holm=1.0000), Tail-vs-Head diff=+0.0563 (p=0.5047), R-THR=1.179 [0.923, 1250000.000]

## 3. Paired Difference-in-Differences (dLLM vs AR Alignment Drop)

- **DiD CovQA: Qwen(B->I T0.6) vs Dream(B->I)** (n=30): Delta_A=-0.0292, Delta_B=-0.0792, DiD=-0.0500 [-0.1208, +0.0208], p_raw=0.2550, p_holm=0.7650
- **DiD CovQA: Qwen(B->I T1.0) vs Dream(B->I)** (n=30): Delta_A=-0.0292, Delta_B=-0.0333, DiD=-0.0042 [-0.0750, +0.0667], p_raw=1.0000, p_holm=1.0000
- **DiD CovQA: Llama(B->I T0.6) vs LLaDA(global)** (n=30): Delta_A=-0.0417, Delta_B=-0.0875, DiD=-0.0458 [-0.1208, +0.0292], p_raw=0.2814, p_holm=0.7650
- **DiD CovQA: Llama(B->I T0.6) vs LLaDA(semi_ar)** (n=30): Delta_A=-0.0250, Delta_B=-0.0875, DiD=-0.0625 [-0.1208, +0.0000], p_raw=0.0828, p_holm=0.3312
