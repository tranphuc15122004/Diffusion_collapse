# Group A Merged Audit Report (A1, A2, A3)

## A1. Table-only (2-pass greedy from saved `options`) vs OpenFirst full

| Model | Questions (non-decided) | Full Acc | Table Acc | ΔAcc (Full−Table) [95% CI] | Full #Ans | Table #Ans | Δ#Ans [95% CI] | ΔR@8 [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llada` | 95 (95) | 63.50 | 63.80 | -0.30 [-1.58; +0.89] | 1.87 | 1.89 | -0.02 [-0.08; +0.03] | +0.64 [-0.38; +2.05] |
| `dream` | 95 (95) | 67.84 | 67.98 | -0.14 [-1.72; +1.75] | 2.27 | 2.25 | +0.02 [-0.05; +0.09] | +0.70 [-0.11; +1.71] |
| `dream_base` | 95 (94) | 66.76 | 66.29 | +0.47 [-0.67; +1.66] | 2.37 | 2.37 | +0.00 [-0.07; +0.07] | -0.19 [-0.73; +0.31] |
| `llada_base` | 95 (95) | 59.61 | 58.32 | +1.29 [-0.58; +3.26] | 2.69 | 2.56 | +0.14 [+0.03; +0.25] | +0.87 [+0.08; +1.77] |

## A2a. Seed-matched Equal-Hit vs Cartesian `final_report.diff`

| Model | Comparison (OpenFirst − arm) | Seed-matched [95% CI] | Cartesian [95% CI] | Δ(mean) |
|---|---|---:|---:|---:|
| `llada` | `det_post` | +0.592 [+0.419; +0.774] | +0.592 [+0.419; +0.774] | +0.0003 |
| `llada` | `eoser` | +0.820 [+0.601; +1.048] | +0.821 [+0.602; +1.048] | -0.0011 |
| `llada` | `taps` | +0.541 [+0.361; +0.730] | +0.542 [+0.362; +0.730] | -0.0006 |
| `llada` | `tct` | +0.520 [+0.337; +0.712] | +0.514 [+0.333; +0.706] | +0.0053 |
| `llada` | `daedal` | +0.517 [+0.345; +0.698] | +0.516 [+0.344; +0.696] | +0.0017 |
| `llada` | `tlc_off32` | +0.544 [+0.370; +0.725] | +0.535 [+0.362; +0.715] | +0.0089 |
| `llada` | `egi_paper` | +0.033 [-0.094; +0.159] | +0.020 [-0.106; +0.145] | +0.0129 |
| `dream` | `det_post` | +0.784 [+0.583; +0.990] | +0.786 [+0.585; +0.994] | -0.0023 |
| `dream` | `eoser` | +0.865 [+0.665; +1.073] | +0.864 [+0.665; +1.072] | +0.0009 |
| `dream` | `taps` | +0.700 [+0.520; +0.887] | +0.702 [+0.522; +0.890] | -0.0019 |
| `dream` | `tct` | +0.772 [+0.589; +0.964] | +0.765 [+0.584; +0.957] | +0.0065 |
| `dream` | `daedal` | +0.756 [+0.575; +0.942] | +0.757 [+0.576; +0.943] | -0.0011 |
| `dream` | `tlc_off32` | +0.585 [+0.412; +0.764] | +0.585 [+0.412; +0.765] | -0.0001 |
| `dream` | `egi_paper` | +0.080 [-0.029; +0.191] | +0.081 [-0.027; +0.193] | -0.0017 |
| `dream_base` | `det_post` | +0.623 [+0.459; +0.789] | +0.632 [+0.471; +0.798] | -0.0098 |
| `dream_base` | `eoser` | +0.930 [+0.735; +1.129] | +0.927 [+0.731; +1.127] | +0.0031 |
| `dream_base` | `taps` | +0.934 [+0.736; +1.138] | +0.929 [+0.732; +1.133] | +0.0047 |
| `dream_base` | `tct` | +1.066 [+0.865; +1.271] | +1.066 [+0.864; +1.271] | +0.0006 |
| `dream_base` | `daedal` | +1.064 [+0.857; +1.275] | +1.066 [+0.859; +1.276] | -0.0019 |
| `dream_base` | `tlc_off32` | +0.644 [+0.462; +0.829] | +0.649 [+0.468; +0.833] | -0.0049 |
| `dream_base` | `egi_paper` | +0.606 [+0.448; +0.770] | +0.601 [+0.444; +0.764] | +0.0050 |
| `llada_base` | `det_post` | +0.938 [+0.699; +1.183] | +0.943 [+0.704; +1.187] | -0.0041 |
| `llada_base` | `eoser` | +1.237 [+0.960; +1.524] | +1.235 [+0.958; +1.521] | +0.0016 |
| `llada_base` | `taps` | +0.926 [+0.696; +1.163] | +0.928 [+0.698; +1.165] | -0.0021 |
| `llada_base` | `tct` | +1.153 [+0.893; +1.424] | +1.157 [+0.895; +1.428] | -0.0036 |
| `llada_base` | `daedal` | +1.206 [+0.932; +1.488] | +1.205 [+0.930; +1.488] | +0.0013 |
| `llada_base` | `tlc_off32` | +0.904 [+0.678; +1.138] | +0.901 [+0.675; +1.134] | +0.0032 |
| `llada_base` | `egi_paper` | +0.878 [+0.662; +1.096] | +0.873 [+0.654; +1.093] | +0.0058 |

## A2b. CoverageQA Test Sensitivity (excluding `covqa_016` and `NEAR`)

| Model | Arm | All (Acc / R@8 / #Ans) | Excl. `covqa_016` | Excl. `NEAR` |
|---|---|---|---|---|
| `llada` | `openfirst` | 63.50 / 12.08 / 1.87 | 64.02 / 12.15 / 1.87 | 63.32 / 12.04 / 1.86 |
| `llada` | `det_post` | 59.34 / 7.20 / 1.06 | 59.79 / 7.23 / 1.06 | 59.97 / 7.30 / 1.07 |
| `llada` | `daedal` | 61.34 / 8.95 / 1.20 | 61.73 / 8.98 / 1.20 | 60.92 / 8.96 / 1.20 |
| `llada` | `egi_paper` | 53.92 / 11.72 / 1.80 | 54.31 / 11.77 / 1.80 | 53.89 / 11.72 / 1.80 |
| `llada` | `tlc_off32` | 61.45 / 9.29 / 1.25 | 61.86 / 9.33 / 1.25 | 61.49 / 9.26 / 1.24 |
| `dream` | `openfirst` | 67.84 / 14.48 / 2.27 | 67.93 / 14.54 / 2.28 | 67.77 / 14.44 / 2.27 |
| `dream` | `det_post` | 51.24 / 6.45 / 0.99 | 50.72 / 6.46 / 0.99 | 51.47 / 6.52 / 1.00 |
| `dream` | `daedal` | 65.82 / 9.00 / 1.40 | 65.48 / 9.04 / 1.40 | 65.76 / 8.93 / 1.39 |
| `dream` | `egi_paper` | 46.89 / 11.86 / 1.84 | 46.81 / 11.88 / 1.84 | 46.71 / 11.78 / 1.82 |
| `dream` | `tlc_off32` | 61.66 / 10.07 / 1.56 | 61.33 / 10.12 / 1.57 | 61.09 / 9.93 / 1.54 |
| `dream_base` | `openfirst` | 66.76 / 14.75 / 2.37 | 66.76 / 14.74 / 2.37 | 66.55 / 14.51 / 2.34 |
| `dream_base` | `det_post` | 66.74 / 11.27 / 1.57 | 66.38 / 11.29 / 1.57 | 65.71 / 11.18 / 1.56 |
| `dream_base` | `daedal` | 67.08 / 8.04 / 1.09 | 66.73 / 8.07 / 1.09 | 66.01 / 8.07 / 1.09 |
| `dream_base` | `egi_paper` | 63.37 / 12.15 / 1.62 | 63.03 / 12.18 / 1.62 | 62.61 / 12.15 / 1.61 |
| `dream_base` | `tlc_off32` | 64.45 / 12.41 / 1.61 | 64.15 / 12.44 / 1.61 | 63.61 / 12.26 / 1.58 |
| `llada_base` | `openfirst` | 59.61 / 15.79 / 2.69 | 59.97 / 15.87 / 2.71 | 59.44 / 15.73 / 2.70 |
| `llada_base` | `det_post` | 59.54 / 10.76 / 1.54 | 60.04 / 10.81 / 1.55 | 59.24 / 10.86 / 1.55 |
| `llada_base` | `daedal` | 63.49 / 8.21 / 1.30 | 64.16 / 8.29 / 1.31 | 63.38 / 8.32 / 1.32 |
| `llada_base` | `egi_paper` | 62.43 / 11.69 / 1.69 | 63.03 / 11.78 / 1.70 | 62.57 / 11.85 / 1.71 |
| `llada_base` | `tlc_off32` | 61.25 / 11.90 / 1.67 | 61.90 / 12.02 / 1.69 | 61.41 / 12.06 / 1.69 |

## A3a. `hot0..hot3` Stratified by Reference Draft Length (1-word vs >=2-word)

| Model | Position | Stratum | n_q | ΔAcc vs `lead` | Δ#Ans vs `lead` |
|---|---|---|---:|---:|---:|
| `llada` | `hot0` | 1_word | 57 | -8.22 [-12.72; -4.06] | +1.29 [+1.01; +1.58] |
| `llada` | `hot0` | multi_word | 38 | -8.88 [-16.28; -1.97] | +0.13 [-0.11; +0.36] |
| `llada` | `hot1` | 1_word | 57 | -0.33 [-1.86; +1.21] | +0.04 [-0.07; +0.16] |
| `llada` | `hot1` | multi_word | 38 | -2.80 [-7.40; +1.97] | -0.09 [-0.33; +0.13] |
| `llada` | `hot2` | 1_word | 57 | -0.55 [-1.86; +0.77] | +0.01 [-0.11; +0.11] |
| `llada` | `hot2` | multi_word | 38 | +0.49 [-3.29; +4.77] | -0.01 [-0.22; +0.21] |
| `llada` | `hot3` | 1_word | 57 | -0.55 [-1.86; +0.77] | +0.01 [-0.11; +0.11] |
| `llada` | `hot3` | multi_word | 38 | +0.49 [-2.96; +4.61] | +0.00 [-0.20; +0.20] |
| `dream` | `hot0` | 1_word | 56 | -6.25 [-10.72; -1.45] | +1.37 [+1.06; +1.69] |
| `dream` | `hot0` | multi_word | 39 | -9.29 [-17.31; -1.76] | +0.14 [-0.06; +0.36] |
| `dream` | `hot1` | 1_word | 56 | -2.90 [-5.58; -0.11] | +0.00 [-0.15; +0.15] |
| `dream` | `hot1` | multi_word | 39 | -7.85 [-13.30; -3.04] | -0.19 [-0.40; +0.00] |
| `dream` | `hot2` | 1_word | 56 | +0.33 [-1.45; +2.01] | +0.05 [-0.10; +0.21] |
| `dream` | `hot2` | multi_word | 39 | -1.76 [-5.29; +1.60] | -0.17 [-0.36; -0.01] |
| `dream` | `hot3` | 1_word | 56 | +0.33 [-1.45; +2.01] | +0.05 [-0.10; +0.21] |
| `dream` | `hot3` | multi_word | 39 | -1.28 [-4.81; +2.08] | -0.13 [-0.31; +0.03] |

## A3b. OpenFirst Routing (`kind`: closed / open / decided)

| Model | Dataset | n_cells | closed (%) | open (%) | decided (%) |
|---|---|---:|---:|---:|---:|
| `llada` | `covtest` | 475 | 100.0 | 0.0 | 0.0 |
| `llada` | `inftest` | 250 | 12.0 | 76.0 | 12.0 |
| `dream` | `covtest` | 475 | 100.0 | 0.0 | 0.0 |
| `dream` | `inftest` | 250 | 2.0 | 90.0 | 8.0 |
| `dream_base` | `covtest` | 475 | 98.9 | 0.0 | 1.1 |
| `dream_base` | `inftest` | 250 | 12.0 | 86.0 | 2.0 |
| `llada_base` | `covtest` | 190 | 100.0 | 0.0 | 0.0 |
| `llada_base` | `inftest` | 100 | 20.0 | 78.0 | 2.0 |

## A3c. Compute Cost (Mean Calls / Sequences / Input Tokens per Question)

| Model | Dataset | Arm | Calls | Sequences | Input Tokens |
|---|---|---|---:|---:|---:|
| `llada` | `covtest` | `openfirst` | 38.3 | 251.6 | 20,862 |
| `llada` | `covtest` | `det_post` | 32.0 | 256.0 | 26,551 |
| `llada` | `covtest` | `egi_paper` | 32.0 | 256.0 | 26,551 |
| `llada` | `covtest` | `tlc_off32` | 32.0 | 256.0 | 26,551 |
| `llada` | `covtest` | `daedal` | 9.3 | 74.0 | 7,710 |
| `llada` | `covtest` | `tct` | 12.7 | 101.8 | 10,586 |
| `llada` | `covtest` | `taps` | 32.0 | 256.0 | 26,551 |
| `llada` | `covtest` | `eoser` | 32.0 | 256.0 | 26,551 |
| `llada` | `covtest` | `srd` | 5.5 | 5.5 | 565 |
| `llada` | `inftest` | `openfirst` | 65.4 | 506.0 | 76,767 |
| `llada` | `inftest` | `det_post` | 64.0 | 512.0 | 82,094 |
| `llada` | `inftest` | `egi_paper` | 64.0 | 512.0 | 82,094 |
| `llada` | `inftest` | `tlc_off32` | 64.0 | 512.0 | 82,094 |
| `llada` | `inftest` | `daedal` | 78.4 | 627.6 | 94,331 |
| `llada` | `inftest` | `tct` | 89.7 | 717.3 | 115,087 |
| `llada` | `inftest` | `taps` | 64.0 | 512.0 | 82,094 |
| `llada` | `inftest` | `eoser` | 64.0 | 512.0 | 82,094 |
| `llada` | `inftest` | `srd` | 69.9 | 69.9 | 11,247 |
| `dream` | `covtest` | `openfirst` | 39.7 | 251.0 | 21,572 |
| `dream` | `covtest` | `det_post` | 32.0 | 256.0 | 28,136 |
| `dream` | `covtest` | `egi_paper` | 32.0 | 256.0 | 28,136 |
| `dream` | `covtest` | `tlc_off32` | 32.0 | 256.0 | 28,136 |
| `dream` | `covtest` | `daedal` | 7.6 | 60.5 | 6,660 |
| `dream` | `covtest` | `tct` | 12.1 | 96.8 | 10,651 |
| `dream` | `covtest` | `taps` | 32.0 | 256.0 | 28,136 |
| `dream` | `covtest` | `eoser` | 32.0 | 256.0 | 28,136 |
| `dream` | `covtest` | `srd` | 4.4 | 4.4 | 483 |
| `dream` | `inftest` | `openfirst` | 64.4 | 505.5 | 79,794 |
| `dream` | `inftest` | `det_post` | 64.0 | 512.0 | 85,176 |
| `dream` | `inftest` | `egi_paper` | 64.0 | 512.0 | 85,176 |
| `dream` | `inftest` | `tlc_off32` | 64.0 | 512.0 | 85,176 |
| `dream` | `inftest` | `daedal` | 80.2 | 641.4 | 102,186 |
| `dream` | `inftest` | `tct` | 79.5 | 636.0 | 106,266 |
| `dream` | `inftest` | `taps` | 64.0 | 512.0 | 85,176 |
| `dream` | `inftest` | `eoser` | 64.0 | 512.0 | 85,176 |
| `dream` | `inftest` | `srd` | 66.2 | 66.2 | 11,037 |

## A3d. Top Self-Check False Negatives on CoverageQA Test

| Model | id | Question | Candidate (`said`) | p_raw | s (log-odds) |
|---|---|---|---|---:|---:|
| `llada` | `covqa_059` | Name a country that is a member of the ASEAN Regional Forum. | `Australia` | 0.026 | -3.91 |
| `llada` | `covqa_059` | Name a country that is a member of the ASEAN Regional Forum. | `Bangladesh` | 0.021 | -3.84 |
| `llada` | `covqa_092` | Name a female tennis singles player who has received the Associated Pr | `Rafael Nad Williams` | 0.009 | -3.66 |
| `llada` | `covqa_078` | Name a country that is part of the European Economic Area. | `Iceland` | 0.037 | -3.28 |
| `llada` | `covqa_059` | Name a country that is a member of the ASEAN Regional Forum. | `Japan` | 0.037 | -3.04 |
| `dream` | `covqa_036` | Name a country in Europe that uses the Euro and is a member of the Wor | `Bulgaria` | 0.004 | -2.94 |
| `dream` | `covqa_059` | Name a country that is a member of the ASEAN Regional Forum. | `China` | 0.005 | -2.57 |
| `dream` | `covqa_029` | Name a country in Europe that is located in the Central European Time  | `France` | 0.021 | -1.81 |
| `dream` | `covqa_029` | Name a country in Europe that is located in the Central European Time  | `Italy` | 0.002 | -1.58 |
| `dream` | `covqa_075` | Name a country that is located in the Central European Time zone. | `France` | 0.014 | -1.55 |
| `dream_base` | `covqa_075` | Name a country that is located in the Central European Time zone. | `Spain` | 0.009 | -2.65 |
| `dream_base` | `covqa_029` | Name a country in Europe that is located in the Central European Time  | `Italy` | 0.012 | -2.26 |
| `dream_base` | `covqa_029` | Name a country in Europe that is located in the Central European Time  | `France` | 0.104 | -2.20 |
| `dream_base` | `covqa_075` | Name a country that is located in the Central European Time zone. | `France` | 0.134 | -2.16 |
| `dream_base` | `covqa_075` | Name a country that is located in the Central European Time zone. | `Italy` | 0.014 | -1.99 |
| `llada_base` | `covqa_020` | Name a country in Europe that is a member of NATO. | `Spain` | 0.074 | -1.63 |
| `llada_base` | `covqa_056` | Name a country that is a federal republic. | `India` | 0.117 | -1.37 |
| `llada_base` | `covqa_020` | Name a country in Europe that is a member of NATO. | `Norway` | 0.016 | -1.29 |
| `llada_base` | `covqa_078` | Name a country that is part of the European Economic Area. | `Greece` | 0.012 | -1.28 |
| `llada_base` | `covqa_072` | Name a country that is a member of the Schengen Area. | `Iceland` | 0.018 | -1.23 |

## A3e. Short Suite Lowest-Compliance Prompts (`openfirst`)

| Model | id | Category | Compliance | Example drafts |
|---|---|---|---:|---|
| `llada` | `short_list_04` | `three_item_list` | 56.2% | **Solar**: Harnesses sunlight , - Solar energy harnesses sunli, 1. Solar Energy: Harnessing th, 1. Solar energy 
2. Wind energ |
| `llada` | `short_ent_03` | `single_entity` | 81.2% | **Jupiter**, Jupiter, Jupiter is the largest planet , Jupiter is the largest planet. |
| `llada` | `short_ent_05` | `single_entity` | 81.2% | Diamond, Diamond., Diamonds, Diamonds. |
| `dream` | `short_ent_03` | `single_entity` | 0.0% | Jupiter is the largest planet , Our solar system's largest pla, The largest planet in our sola |
| `dream` | `short_num_04` | `numeric_qa` | 0.0% | 2, 20, 20., 24 |
| `dream` | `short_list_04` | `three_item_list` | 50.0% | - Solar power harnesses sunlig, - Solar power harnesses the su, 1. Solar Power: Harnesses the , 1. Solar energy harnesses sunl |

