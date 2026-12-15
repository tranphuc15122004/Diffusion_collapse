# 02. Toàn bộ Bằng chứng Thực nghiệm & 7 Insight Cốt lõi (`V3.4.2`)

> **Nguồn kiểm chứng:** Mọi con số dưới đây được trích nguyên trạng (không ngoại suy) từ [MATCHED_TEMP_REPORT.md](../../results/phase_b_matched_temp/MATCHED_TEMP_REPORT.md), [order_control_report.json](../../results/phase_b_order_control/val_unseen/order_control_report.json), [order_control.llada_report.json](../../results/phase_b_order_control_t10/val_unseen/order_control.llada_report.json), [BLOCK_OPEN_VAL_REPORT.md](../../results/phase_b_block_open_val/BLOCK_OPEN_VAL_REPORT.md), [TRAJECTORY_MECHANISMS.md](../../results/phase_b_stage1_diagnostics/TRAJECTORY_MECHANISMS.md), [STEP1_ENTROPY_PROBE.md](../../results/phase_b_stage1_diagnostics/STEP1_ENTROPY_PROBE.md), [PHASE_A_FINAL_REPORT.md](../current/PHASE_A_FINAL_REPORT.md), và [PHASE_A5_PLUS_REPORT.md](../PHASE_A5_PLUS_REPORT.md).
> **Điểm nâng cấp đo lường `V3.4.2-Final`:** (1) Đánh dấu tường minh các run `ActLen <= 4` nơi `LockIn Act@4` bị nhiễu trần độ dài (`llada_c00`, `sdar`), ưu tiên `H_order` (kèm `length-stratified H_order`, `N_common`, và $D_t$ ở Wave 0); (2) Ghi rõ cột `First EOS Step` cũ trong Bảng 4 là **`boundary_eos_commit_step`** ($\tau(\min\{i: y_i=\mathrm{EOS}\})$), cần tách cùng **`earliest_eos_commit_step`** ($\min_{i: y_i=\mathrm{EOS}}\tau(i)$) và per-draw `eos_before_pos0_rate` ở Wave 0; (3) Tổng hợp **Bảng 5** (`WS-2 TPP/EGI`, `WS-3 BF16/E7`, `InfChat C00 vs C10`, `E6 V2 NLI`).

---

## 1. Bảng 1 — Ma trận Đồng Nhiệt độ `Card 1` (`20` Run trên `val_unseen`, `K = 8`)

Toàn bộ cặp `Base` và `Instruct` của 2 họ (`Dream/Qwen`, `LLaDA/Llama`) được đo đầy đủ ở **cả `T = 0.6` và `T = 1.0`** *(ghi chú: `GeoPPL` `Mistral-7B-v0.3` cho 12 run mới của `Card 1` sẽ chạy ~30s trên A100 BF16 ở Wave 1 đầu Phase B)*:

| Run (`val_unseen`, `K=8`) | `Cov Empty` | `Cov Hits (/160)` | `Cov Groups (Sum/20q) ↑` | `Cov Recall@8 ↑` | `Inf Clean% ↑` | `Pairwise Cos ↓` | `SymValidPair ↑` | `Rep4% ↓` | `ShortComp ↑` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dream_base_c00_t06` | 0 | 92 | **17** | 0.056 | 0.875 | 0.832 | **0.133** | 0.0221 | — |
| `dream_base_c00_t10` | 0 | 101 | **23** | 0.085 | 0.906 | 0.753 | **0.195** | 0.0156 | — |
| `qwen_base_ar_t06` | 0 | 114 | **43** | 0.109 | 0.975 | 0.830 | **0.164** | 0.0021 | — |
| `qwen_base_ar_t10` | 0 | 109 | **50** | 0.136 | 0.994 | 0.754 | **0.244** | 0.0008 | — |
| `dream_c00_t06` | 0 | 94 | **25** | 0.078 | 0.806 | 0.897 | **0.082** | 0.0067 | — |
| `dream_c00_t10` | 0 | 85 | **31** | 0.087 | 0.906 | 0.796 | **0.175** | 0.0005 | — |
| `dream_c10_t06` | 0 | 105 | **22** | 0.072 | 0.800 | 0.864 | **0.100** | 0.0643 | 0.875 |
| `dream_c10_t10` | 0 | 95 | **22** | 0.073 | 0.875 | 0.820 | **0.149** | 0.0066 | 0.875 |
| `qwen_inst_ar_t06` | 0 | 106 | **22** | 0.069 | 0.994 | 0.880 | **0.118** | 0.0017 | 1.000 |
| `qwen_inst_ar_t10` | 0 | 105 | **32** | 0.088 | 0.988 | 0.847 | **0.149** | 0.0017 | 0.995 |
| `llada_base_c00_t06` | 0 | 83 | **21** | 0.064 | 0.850 | 0.852 | **0.123** | 0.0420 | — |
| `llada_base_c00_t10` | 0 | 84 | **27** | 0.073 | 0.900 | 0.803 | **0.170** | 0.0190 | — |
| `llama_base_ar_t06` | 0 | 100 | **44** | 0.110 | 0.831 | 0.730 | **0.183** | 0.0983 | — |
| `llama_base_ar_t10` | 0 | 83 | **56** | 0.131 | 0.756 | 0.617 | **0.220** | 0.1780 | — |
| `llada_c00_t06` | 0 | 99 | **22** | 0.081 | 0.787 | 0.903 | **0.062** | 0.0007 | — |
| `llada_c00_t10` | 0 | 98 | **30** | 0.083 | 0.794 | 0.773 | **0.157** | 0.0065 | — |
| `llada_c10_t06` | 0 | 81 | **17** | 0.058 | 0.844 | 0.878 | **0.096** | 0.0217 | 0.917 |
| `llada_c10_t10` | 0 | 95 | **23** | 0.069 | 0.831 | 0.825 | **0.131** | 0.0157 | 0.917 |
| `llama_inst_ar_t06` | 0 | 92 | **32** | 0.084 | 0.950 | 0.839 | **0.151** | 0.0087 | 0.859 |
| `llama_inst_ar_t10` | 0 | 85 | **43** | 0.104 | 0.981 | 0.819 | **0.178** | 0.0054 | 0.865 |

---

## 2. Bảng 2 — 14 Phép Đối chứng Ghép cặp (`Card 1`: `b − a`, `5,000` Bootstrap & `10,000` Permutation `(b+1)/(B+1)`)

| Phép đối chứng (`b − a`) | `ΔCovRecall@8 [95% CI]` | `p_raw` | `p_holm` | `Rarefaction ΔGrps [95% CI]` | `ΔSymValidPair [95% CI]` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `matched_t06_llada_c10_vs_llama_ar` | `-0.027 [-0.053, -0.003]` | **0.0463** | 0.3704 | `-0.27 [-0.69, +0.10]` | **`-0.055 [-0.121, -0.002]`** |
| `matched_t06_dream_c10_vs_qwen_ar` | `+0.004 [-0.017, +0.027]` | 0.7565 | 1.0000 | `-0.07 [-0.46, +0.31]` | `-0.018 [-0.054, +0.019]` |
| `matched_t06_llada_base_vs_llama_base` | **`-0.046 [-0.072, -0.020]`** | **0.0044** | 0.0528 | `-0.43 [-0.92, +0.03]` | **`-0.060 [-0.119, -0.004]`** |
| `matched_t06_dream_base_vs_qwen_base` | **`-0.053 [-0.074, -0.032]`** | **0.0006** | **0.0084** | **`-0.65 [-1.19, -0.20]`** | `-0.031 [-0.088, +0.017]` |
| `matched_t10_llada_c10_vs_llama_ar` | **`-0.036 [-0.063, -0.011]`** | **0.0179** | 0.1611 | **`-0.84 [-1.60, -0.19]`** | **`-0.047 [-0.095, -0.004]`** |
| `matched_t10_dream_c10_vs_qwen_ar` | `-0.016 [-0.032, +0.001]` | 0.0975 | 0.5849 | `-0.23 [-0.53, +0.06]` | `+0.000 [-0.042, +0.041]` |
| `matched_t10_llada_base_vs_llama_base` | **`-0.058 [-0.087, -0.029]`** | **0.0007** | **0.0091** | **`-0.79 [-1.33, -0.34]`** | `-0.050 [-0.116, +0.019]` |
| `matched_t10_dream_base_vs_qwen_base` | `-0.051 [-0.101, +0.008]` | 0.0798 | 0.5585 | **`-0.87 [-1.48, -0.32]`** | `-0.049 [-0.100, +0.001]` |
| `temp_effect_llada_c10_t10_vs_t06` | `+0.011 [-0.008, +0.029]` | 0.2766 | 0.8703 | `+0.15 [-0.23, +0.53]` | `+0.035 [-0.005, +0.073]` |
| `temp_effect_dream_c10_t10_vs_t06` | **`+0.000 [-0.010, +0.010]`** | **1.0000** | 1.0000 | `+0.05 [-0.09, +0.22]` | **`+0.050 [+0.011, +0.088]`** |
| `temp_effect_llada_base_t10_vs_t06` | `+0.009 [-0.005, +0.023]` | 0.2176 | 0.8703 | `+0.15 [-0.20, +0.45]` | **`+0.048 [+0.014, +0.089]`** |
| `temp_effect_dream_base_t10_vs_t06` | `+0.029 [+0.001, +0.070]` | 0.1254 | 0.6269 | `+0.02 [-0.08, +0.15]` | **`+0.062 [+0.016, +0.115]`** |
| `temp_effect_llama_ar_t10_vs_t06` | **`+0.020 [+0.009, +0.033]`** | **0.0072** | 0.0792 | **`+0.45 [+0.13, +0.80]`** | **`+0.027 [+0.008, +0.051]`** |
| `temp_effect_qwen_ar_t10_vs_t06` | **`+0.020 [+0.007, +0.034]`** | **0.0157** | 0.1570 | **`+0.25 [+0.09, +0.44]`** | **`+0.031 [+0.016, +0.048]`** |

### Bảng 2b — Kiểm định Ghép cặp Trực tiếp `EOSER (C10) − C00` (Họ Holm riêng biệt)

| Phép đối chứng (`C10 − C00`) | `ΔCovRecall@8 [95% CI]` | `p_raw` | `p_holm` | `Rarefaction ΔGrps` | `ΔSymValidPair` (`p_raw`) | `ΔRep4` (`p_raw`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `eoser_cost_dream_t06` | `-0.006 [-0.024, +0.012]` | 0.5444 | 0.5648 | `-0.17 [-0.47, +0.10]` | `+0.017` (`0.2669`) | **`+0.0576`** (**`0.0025`**) |
| `eoser_cost_dream_t10` | `-0.015 [-0.037, +0.005]` | 0.1883 | 0.5648 | **`-0.39 [-0.84, -0.02]`** | `-0.026` (`0.0901`) | **`+0.0060`** (**`0.0302`**) |
| `eoser_cost_llada_t06` | `-0.024 [-0.065, +0.005]` | 0.2331 | 0.5648 | `-0.16 [-0.54, +0.12]` | `+0.033` (`0.1292`) | **`+0.0210`** (**`0.0060`**) |
| `eoser_cost_llada_t10` | **`-0.014 [-0.025, -0.006]`** | **0.0169** | 0.0676 | **`-0.24 [-0.44, -0.05]`** | `-0.026` (`0.3524`) | **`+0.0092`** (**`0.0365`**) |

### Đường cong Mở rộng `K = 8 → 32` (`Card 1`, `CovQA val_unseen`)

| Run (`K = 32`) | `4-Chunk K=8` | `K=8` (perm avg) | `K=16` | `K=24` | `K=32` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dream_c10_t10_k32` | `[22, 23, 23, 25]` | 22.42 | 26.56 | 29.11 | **31.00** |
| `qwen_inst_ar_t06_k32` | `[22, 20, 22, 20]` | 20.94 | 23.19 | 24.64 | **26.00** |
| `qwen_inst_ar_t10_k32` | `[32, 27, 32, 29]` | 31.14 | 39.46 | 44.84 | **49.00** |
| `llada_c10_t10_k32` | `[23, 28, 20, 22]` | 23.99 | 29.99 | 34.01 | **37.00** |
| `llama_inst_ar_t06_k32` | `[32, 32, 34, 29]` | 30.86 | 38.69 | 43.65 | **47.00** |
| `llama_inst_ar_t10_k32` | `[43, 49, 52, 43]` | 45.83 | 64.54 | 76.97 | **86.00** |

*(Đối chiếu mốc `T=0.6` đã khóa ở Phase A `E5/E8`: `LLaDA C11 T=0.6`: `[17, 20, 16, 15]`, `K=32: 22.0`; `LLaDA const05 T=0.6`: `[28, 30, 27, 29]`, `K=32: 45.0`; `Dream C00/C11 T=0.6`: `K=32: 30.0`.)*

---

## 3. Bảng 3 — Đối chứng Thuần Thứ tự (`Fixed-Scale Plackett–Luce`, `alg_temp = 0.20`, `Card 2` & `Wave 2`)

Về mặt toán học, bước chọn vị trí `torch.multinomial(softmax(scores / 0.20), k, replacement=False)` không hoàn lại trong [src/llada_sampler.py](../../src/llada_sampler.py#L86-L87) và [src/block_order_sampler.py](../../src/block_order_sampler.py#L80-L83) là **Fixed-Scale Order Sampling (Plackett–Luce)** trên tập non-stop *(lưu ý: KHÔNG tuyên bố kết quả này bác bỏ phương pháp hoàn chỉnh của `OSE` khi chưa tái lập đầy đủ cấu hình của họ)*.

| Model (`T = 0.6`, `NFE = 32`, `TAPS = 0`) | `Frac Pos Changed` | `ΔFirst EOS Step` | `K` | `Ctrl Groups` (`Recall`, `Acc`) | `Order-Only Groups` (`Recall`, `Acc`) | `ΔRecall [95% CI]` | `p_perm` | `Rarefaction ΔGrps` (`p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Dream-v0-Instruct-7B`** *(full-canvas)* | `0.929` | `+7.33` | **8** | **22.0** (`0.0724`, `0.656`) | **27.0** (`0.0846`, `0.619`) | **`+0.0122 [+0.0015, +0.0248]`** | 0.0943 | **`+0.28` (`0.0332`)** |
| | | | **16** | 25.0 (`0.0779`, `0.653`) | 31.0 (`0.0922`, `0.625`) | `+0.0143 [-0.0034, +0.0390]` | 0.3099 | `+0.29` (`0.3147`) |
| | | | **32** | 29.0 (`0.0859`, `0.650`) | 32.0 (`0.0943`, `0.622`) | `+0.0084 [-0.0044, +0.0249]` | 0.4376 | `+0.21` (`0.1850`) |
| **`LLaDA-8B-Instruct`** *(full-canvas)* | `0.653` | `+1.51` | **8** | **17.0** (`0.0577`, `0.506`) | **20.0** (`0.0611`, `0.500`) | `+0.0034 [-0.0081, +0.0141]` | 0.7502 | `+0.11` (`0.5031`) |
| | | | **24** | 21.0 (`0.0669`, `0.519`) | 26.0 (`0.0756`, `0.523`) | `+0.0087 [+0.0015, +0.0175]` | 0.1263 | `+0.15` (`0.2488`) |
| | | | **32** | 22.0 (`0.0684`, `0.512`) | 26.0 (`0.0756`, `0.519`) | `+0.0072 [+0.0000, +0.0161]` | 0.2527 | `+0.15` (`0.2488`) |
| **`LLaDA2.0-mini`** *(16B MoE, block=32)* | `0.230` | `+0.67` | **8** | **17.0** (`0.0567`, `0.781`) | **21.0** (`0.0636`, `0.812`) | `+0.0069 [+0.0000, +0.0143]` | 0.2478 | `+0.15` (`0.4991`) |
| | | | **16** | **17.0** (`0.0567`, `0.775`) | **22.0** (`0.0699`, `0.816`) | `+0.0131 [+0.0021, +0.0278]` | 0.1219 | `+0.20` (`0.2400`) |
| | | | **32** | **17.0** (`0.0567`, `0.778`) | **24.0** (`0.0733`, **`0.812`**) | **`+0.0165 [+0.0042, +0.0326]`** | 0.0615 | `+0.30` (`0.1224`) |
| **`SDAR-8B-Chat-b32`** *(dense 8B, block=32)* | `0.096` | `-0.34` | **8** | **21.0** (`0.0607`, `0.588`) | **22.0** (`0.0626`, `0.575`) | `+0.0019 [-0.0035, +0.0081]` | 0.7454 | `+0.04` (`0.7522`) |
| | | | **32** | 28.0 (`0.0748`, `0.583`) | 28.0 (`0.0746`, `0.567`) | `-0.0002 [-0.0050, +0.0045]` | 1.0000 | `-0.00` (`0.7566`) |

### Bảng 3b — Ma trận `2×2` Tương tác `LLaDA-Inst T=1.0 × Order-Only` (`Task 5A`) & Phân tầng `Dream` EOS-Shift

- **`LLaDA-8B-Instruct` tại `T = 1.0` (`frac_changed = 0.538`, `ΔFirst EOS Step = -0.44`, KHÔNG trễ EOS):**
  - `K = 8`: Control `23.0` (`Recall = 0.0689, Acc = 0.594`) → Order-Only (`0.20`) **`28.0`** (`Recall = 0.0803, Acc = 0.581`; `ΔRecall = +0.0114 [+0.0013, +0.0239], p = 0.1286`; `Rarefaction = +0.24 [+0.04, +0.49]`).
  - `K = 32`: Control `37.0` (`Recall = 0.1006, Acc = 0.619`) → Order-Only (`0.20`) **`48.0`** (`+11` nhóm! `Recall = 0.1211, Acc = 0.592`, `Rarefaction = +0.58`) — **gấp >2× mốc `T=0.6` control (`22.0`) và ngang `Qwen-Inst AR T=1.0 K=32` (`49.0`)**.
- **Phân tầng `Dream` `Card 2` theo `|ΔFirst EOS Step|` (`TRAJECTORY_MECHANISMS.md`):**
  - Nhóm dịch EOS thấp (`<= 2.0` bước, `n = 2/20` câu): `Mean ΔEOS = +1.23`, `ΔCov Groups = -1`, `ΔCov Recall@8 = -0.0132`, `ΔAcc = -0.0625`.
  - Nhóm dịch EOS cao (`> 2.0` bước, `n = 18/20` câu): `Mean ΔEOS = +7.42`, `ΔCov Groups = +6`, `ΔCov Recall@8 = +0.0150`, `ΔAcc = -0.0347`.

### Bảng 3c — Mở rộng `Order-Only` & `Block Diffusion` sang `INFINITY-CHAT100 + short_suite` (`Task 5B`, `T=0.6, K=8`)

| Model (`val_unseen`, `T=0.6`) | `Inf Clean%` (Ctrl→Order) | `Pairwise Cos ↓` (Ctrl→Order) | `SymValidPair ↑` (Ctrl→Order) | `ΔSVP [95% CI]` (`p_raw`) | `Rep4%` (Ctrl→Order) | `ShortComp` (Ctrl→Order) | `ShortOvershoot` (Ctrl→Order) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LLaDA2.0-mini`** *(block=32)* | `0.981 → 0.988` | `0.862 → 0.819` | `0.132 →` **`0.175`** | **`+0.043 [+0.009, +0.071]`** (**`0.0176`**) | `0.0021 → 0.0014` | `0.901 →` **`0.917`** | `0.068 → 0.057` |
| **`Dream-v0-Inst-7B`** *(full)* | `0.887 → 0.925` | `0.844 → 0.798` | `0.113 →` **`0.166`** | `+0.052 [+0.005, +0.106]` (`0.0590`) | `0.0200 → 0.0107` | `0.854 → 0.854` | `0.057 → 0.052` |
| **`LLaDA-8B-Inst`** *(full)* | `0.975 → 0.919` | `0.863 → 0.844` | `0.133 → 0.136` | `+0.003 [-0.019, +0.023]` (`0.7765`) | `0.0061 → 0.0161` | `0.974 → 0.938` | `0.000 → 0.042` |
| **`SDAR-8B-Chat-b32`** *(block=32)* | `0.631 → 0.625` | `0.898 → 0.867` | `0.063 → 0.079` | `+0.016 [-0.001, +0.036]` (`0.1096`) | `0.0020 → 0.0038` | `0.755 → 0.745` | `0.000 → 0.005` |

*(Ghi chú kỹ thuật Bảng 3c: Toàn bộ `16` run trong `Task 5B` chạy với `open_prompt_mode = unified_fewshot` cho cả `Control` và `Order-Only` nên phép so cặp nội bộ chuẩn xác; Phase B/C khóa thống nhất `open_prompt_mode = chat_template`.)*

---

## 4. Bảng 4 — Chẩn đoán Cơ chế Quỹ đạo (`20` Run `CovQA val_unseen`) & Gate M0 (`V3.4.2` Upgraded)

> [!IMPORTANT]
> **Hai hiệu chỉnh đo lường của `V3.4.2-Final` trên Bảng 4:**
> 1. **Cảnh báo `LockIn Act@4` & `H_order` trên chuỗi cực ngắn:** Các run có `ActLen <= 4` (`llada_c00_t06 = 2.02`, `llada_c00_t10 = 1.51`, `oc_sdar_block_conf = 3.41`, `oc_sdar_nonstop_order = 4.03`) khiến `LockIn Act@4` tự động tiến tới `1.0` một cách cơ học; bản thân `H_order` cũng chịu điều kiện hóa vào vùng active nên Wave 0 bổ sung **`length-stratified H_order`**, **`common-support size`**, và **`early-window content diversity` $D_t$**.
> 2. **Làm rõ định nghĩa `First EOS Step` cũ = `Boundary EOS Step`:** Hàm `compute_first_eos_metrics` hiện tại đo **leftmost EOS** ($\tau(\min\{i: y_i=\mathrm{EOS}\})$), chưa phải **earliest EOS** ($\min_{i: y_i=\mathrm{EOS}}\tau(i)$). Wave 0 sẽ báo cáo riêng cả hai chỉ số cùng **per-draw `eos_before_pos0_rate`** (và lưu ý minh bạch rằng `llada_base_c00_t10` cũng có `8.90 < 10.84`, không khẳng định hiện tượng này vắng mặt ở `Base`). Hơn nữa, $t_{\mathrm{EOS}} < t_{\mathrm{pos0}}$ chỉ là chỉ dấu chẩn đoán — phân loại *benign* vs *harmful EOS* dựa trên bằng chứng can thiệp đối chứng.

| Run (`CovQA val_unseen`, `K=8`) | `LockIn Act@4` | `H_order (bits)` | `Pos0 Step` | `First EOS Step` | `EOS < Pos0?` | `ActLen (tok)` | `Branch DiffGrp` | `Branch SameGrp` | `Step1 H_mask (bits*)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dream_base_c00_t06` | 0.867 | 1.601 | 15.72 | 18.00 | Không | 63.83 | 5.30 | 7.30 | 9.36 *(raw)* |
| `dream_base_c00_t10` | 0.717 | 2.288 | 7.81 | 12.25 | Không | 60.61 | 1.90 | 2.14 | 9.36 *(raw)* |
| `dream_c00_t06` | 0.856 | 0.346 | **15.41** | **7.22** | **CÓ (`-8.19`)** | 15.04 | 16.97 | 21.40 | 7.30 *(raw)* |
| `dream_c00_t10` | 0.734 | 0.967 | **18.76** | **13.90** | **CÓ (`-4.86`)** | 13.32 | 22.47 | 14.16 | 7.30 *(raw)* |
| `dream_c10_t06` (`oc_dream_c10`) | 0.748 | 1.543 | **10.73** | 19.60 | Không | 55.93 | 5.44 | 9.21 | 7.30 *(raw)* |
| `dream_c10_t10` | 0.615 | 2.160 | **10.22** | 11.54 | Không | 52.88 | 1.47 | 2.28 | 7.30 *(raw)* |
| `oc_dream_nonstop_order` (`0.20`) | **0.206** | **2.629** | 12.05 | 26.40 | Không | 60.76 | **1.06** | 1.35 | 7.30 *(raw)* |
| `llada_base_c00_t06` | 0.942 | 1.327 | 13.64 | 14.00 | Không | 63.56 | 9.45 | 7.62 | 3.30 *(post-T)* |
| `llada_base_c00_t10` | 0.834 | 2.030 | 10.84 | 8.90 | Biên (`-1.94`) | 59.09 | 2.52 | 2.36 | 8.22 *(post-T)* |
| `llada_c00_t06` | *0.988 (conf.)* | **0.060** | **21.48** | **16.11** | **CÓ (`-5.37`)** | **2.02** | 32.00 | 32.94 | **0.09** *(post-T)* |
| `llada_c00_t10` | *0.927 (conf.)* | **0.183** | **29.14** | **16.96** | **CÓ (`-12.18`)** | **1.51** | 32.00 | 32.93 | **0.47** *(post-T)* |
| `llada_c10_t06` (`oc_llada_c10`) | 0.847 | 0.855 | **10.03** | 20.80 | Không | 40.07 | 3.45 | 10.45 | **0.09** *(post-T)* |
| `llada_c10_t10` | 0.811 | 1.047 | **15.22** | 21.81 | Không | 14.25 | 2.57 | 8.80 | **0.47** *(post-T)* |
| `oc_llada_nonstop_order` (`0.20`) | **0.511** | **2.008** | 7.80 | 22.56 | Không | 43.71 | **1.23** | 6.38 | **0.09** *(post-T)* |
| `oc_llada2_block_conf` | **1.000** | **0.070** | 5.00 | 5.66 | Không | 6.78 | 16.00 | 29.29 | **1.23** *(post-T)* |
| `oc_llada2_nonstop_order` (`0.20`) | **0.685** | **1.250** | 4.42 | 6.55 | Không | 12.89 | **1.20** | 11.43 | **1.23** *(post-T)* |
| `oc_sdar_block_conf` | *0.936 (conf.)* | **0.373** | **12.74** | **12.56** | **CÓ (`-0.18`)** | **3.41** | 14.86 | 27.97 | **0.90** *(post-T)* |
| `oc_sdar_nonstop_order` (`0.20`) | *0.817 (conf.)* | 0.895 | 12.25 | 12.07 | Biên (`-0.18`) | **4.03** | 10.25 | 19.25 | **0.91** *(post-T)* |

### Bảng 4b — Gate M0: Unified Step-1 Entropy Probe (`val_unseen CovQA`, Bits `log2`)

| Model | `Canvas L` | `Raw Pos0` | `Raw NonEOS` | `Raw Canvas` | `Frac EOS Argmax` | `T=0.6 Pos0` | `T=0.6 NonEOS` | `T=0.6 Canvas` | `T=1.0 Pos0` | `T=1.0 NonEOS` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dream_base` | 64 | 4.36 | 9.35 | 9.35 | **0.000** | 1.48 | 3.76 | 3.76 | 3.62 | 8.75 |
| `dream_inst` | 64 | 5.51 | 6.34 | 7.31 | **0.869** | **1.19** | 1.68 | 1.64 | 4.69 | 5.56 |
| `llada_base` | 64 | 4.06 | 8.85 | 8.85 | **0.000** | 1.81 | 3.29 | 3.29 | 3.53 | 8.21 |
| `llada_inst` | 64 | **4.16** | 3.19 | 1.01 | **0.941** | **1.46** | 1.04 | **0.09** | **3.47** | 2.56 |
| `llada2_mini` | 32 | 1.75 | 5.25 | 5.54 | **0.661** | 0.66 | 1.74 | 1.29 | 1.43 | 4.66 |
| `sdar_8b` | 32 | 3.31 | 3.97 | 5.24 | **0.850** | 1.47 | 1.41 | 0.91 | 2.82 | 3.35 |

---

## 5. Bảng 5 — Bằng chứng Bổ trợ Đã Có trong Repo (`WS-2`, `WS-3/E7`, `InfChat C00/C10`, `E6 V2`)

Bảng tổng hợp này khóa lại các bằng chứng từ Phase A/A.5+ vốn trả lời trực diện nhiều thắc mắc của reviewer (`TPP` có tự giải bài toán không, `EOSER` có ích trên `InfChat` không, `WS-3` có tách fork rồi không, và `DeBERTa` NLI có đo idea diversity không):

| Tập bằng chứng & Nguồn | Kết quả đã xác minh (`Native BF16` / `T4`) | Ý nghĩa trực tiếp đối với Phản biện `V3.4.2` |
| :--- | :--- | :--- |
| **`WS-2`: `TPP` & `EGI` trên `fm4_30`** ([PHASE_A5_PLUS_REPORT.md](../PHASE_A5_PLUS_REPORT.md#L48-L98)) | • **`TPP (OFF, OFF)` (`T=L`):** `Dream` `Trunc = 0.875`, `ValidPair = 0.014`, `Cov NormRec = 0.212` (bằng `maskgit_plus = 0.212`); `LLaDA` `Trunc = 0.688`, `ValidPair = 0.026`, `Cov NormRec = 0.250` (vs `(ON, ON) 0.375`, `AR 0.475`).<br>• **`TPP (OFF)` (`T=L/2`):** `Trunc = 0.863 / 0.650`, `ValidPair = 0.018 / 0.020`.<br>• **`TPP + eos35` (`T=L`):** `Cov NormRec = 0.237 / 0.237`, `Rep4 = 20.6% / 10.2%`.<br>• **`EGI (OFF)` (`T=L`):** `Trunc = 0.450 / 0.275`, `ValidPair = 0.084 / 0.071`; **`EGI + eos35`:** `Rep4 = 9.7% / 9.4%`. | **Bác bỏ giả thuyết `TPP` tự giải toàn bộ coverage gap:** khi `<eos>` vẫn giữ $p_{\max} \approx 0.99$, `TPP` vẫn sụp cắt cụt và thua `(ON, ON)` khi bật `eos35`. Vẫn chạy lại `TPP` gọn tại `Gate B1` (`val_unseen`) cùng `C10`/`SAS` để đóng tuyệt đối đối chứng `LCR vs TPP`. |
| **`InfChat` `C00` vs `C10 (EOSER)` (`val_unseen T=0.6`)** ([PHASE_A_FINAL_REPORT.md](../current/PHASE_A_FINAL_REPORT.md#L33-L45)) | • **`Dream`:** `Short<12w: 0.650 → 0.306`, `GeoPPL: 39.85 → 12.58`, `SymValidPair: 0.082 → 0.100`.<br>• **`LLaDA`:** `Short<12w: 0.681 → 0.212`, `GeoPPL: 42.98 → 9.99`, `SymValidPair: 0.062 → 0.096`. | Chứng minh `EOSER` **thực sự cải thiện usable yield trên `InfChat T=0.6`**, vì vậy **`I3` là một đánh đổi 2 chiều xuyên tác vụ** chứ không phải chỉ lỗi trên `CovQA`. |
| **`WS-3 BF16 / E7`: Matched-State 3-Arm Fork** ([PHASE_A_FINAL_REPORT.md](../current/PHASE_A_FINAL_REPORT.md#L21-L86)) | • **`40/40` (`100%`) early-`<eos>` incidence** tại `seed=42` (`15 InfChat + 15 CovQA`).<br>• Lan truyền `<eos>` tiền tố `1–4 tok` = `+0.415 / +0.243` (`95% CI > 0`).<br>• Đổi 1 quyết định `<eos>` thành content (`Branch C`, `n=60` rollouts) kéo `ActLen` `6.3→27.9` (LLaDA) và `1.3→26.5` (Dream) nhưng nhóm đáp án hầu như đứng yên (`16→18`, `20→18`). | Trả lời phần lớn mục đích của Priority 1 (đã có causal fork tại matched state cho thấy bỏ `<eos>` đơn lẻ không tự mở mode nếu chưa gỡ rối `Order` + `LCR`). |
| **`E6 V2`: `DeBERTa-v3-large` & 3 Embedders** ([PHASE_A_FINAL_REPORT.md](../current/PHASE_A_FINAL_REPORT.md#L81-L85)) | • `DeBERTa-v3-large` NLI: `0/76` & `0/63` bỏ sót đồng nghĩa trên `LLaDA C11`; **`InfChat NLI-Distinct Idea Clusters`:** `Llama-AR 5.80` vs `LLaDA C00 3.20 / C11 4.50`.<br>• `e5-large-v2` $\rho = 0.9813$, `contriever` $\rho = 0.9190$ (`n = 30` runs). | Khẳng định `V3.4.1` đã có kiểm toán phân cụm ý tưởng bằng NLI ngoài `BGE-M3` cosine; Wave 0 tiếp tục chạy cho toàn bộ run Stage 1/Phase B. |

---

## 6. Tổng hợp 7 Insight → Tổ chức quanh 3 Scientific Discoveries (`V3.4.2-Final`)

Để bản thảo 8 trang tập trung và dễ nhớ, 7 insight (`I1–I7`) được gom thành **3 Discoveries** (khóa cấu trúc câu hỏi, giữ mở kết luận cơ chế cuối cùng theo kết quả `Gate B1` & `Phase C`):

### Discovery 1 — Restricted Answer Reachability Beyond Preference Alignment (`I1 + I2`)
1. **`I1` — Khoảng cách Reachability xuất hiện ngay tại `Base` model và bất biến qua nhiệt độ:** Ở cả `T=0.6` và `T=1.0`, Base dLLM chỉ đạt ~40–50% độ phủ của Base AR (`17 vs 43` & `23 vs 50` Dream/Qwen; `21 vs 44` & `27 vs 56` LLaDA/Llama; `p_holm = 0.0084 / 0.0091`). Kết hợp với các can thiệp trên cùng trọng số (*same-weight*), kết quả mở rộng góc nhìn homogenization ra ngoài preference alignment.
2. **`I2` — Bất đối xứng nhạy nhiệt độ (`AR` mở nhanh, `dLLM` mở chậm):** Nâng `T = 0.6 → 1.0` mở mạnh AR (`Qwen-Inst K=32: 26→49`, `Llama-Inst K=32: 47→86`), mở vừa `C00`, còn `Dream C10` đứng yên (`22→22`).

### Discovery 2 — Stopping Trade-off: Benign vs Harmful EOS & Hidden Cost of `EOSER` (`I3 + I4`)
3. **`I3` — `EOSER (C10)` là đánh đổi 2 chiều xuyên tác vụ:** `EOSER` cải thiện mạnh usable yield trên `InfChat T=0.6` (`Short<12w 65–68% → 21–31%`, `GeoPPL 40–43 → 10–13`), nhưng trên `CovQA` nó kéo `Pos0 Step` lên sớm (`LLaDA 21.48→10.03`, `Dream 15.41→10.73`), tăng `Rep4%` ở cả 4 cặp `C10−C00` (`p_raw=0.0025–0.0365`), làm tụt `Cov Groups` so với `C00`, và khóa cứng `Dream` ở `T=1.0` (`22→22`).
4. **`I4` *(Causal Case Study)* — `TAPS` gây sập rỗng `pos-0 <eos>` đặc thù trên `Dream`:** Đúng bước kích hoạt $s^\star$, `P(stop@0)` vọt `>110×–186×` (`74–96/160` rỗng); veto duy nhất `pos-0` khôi phục `74 → 0` (`7→22` nhóm, `p_holm = 0.032`). Giữ trong paper như causal case study về độ nhạy của `<eos>`.

### Discovery 3 — Confidence-Role Entanglement (`I5 + I6 + I7` → Khóa cuối tại `Gate B1`)
5. **`I6` — Tương tác `Stopping × Filtering × Temperature × Order` (`Gate M0-B` + `Gate B1`):**
   - **Gate M0-B** bác bỏ giả thuyết cũ "Pos0 Entropy Collapse" (`LLaDA-Inst T=0.6 Pos0 = 1.46 bits`, ngang `SDAR 1.47` và `Dream-Base 1.48`). Trên các ô `NonEOS`, `LLaDA-Inst` sắc nhất ở `T=0.6` (`1.04 bits`) và bật `2.46×` lên `2.56 bits` ở `T=1.0`.
   - Cấu hình `Fixed-Scale Plackett–Luce (alg_temp = 0.20)` đơn lẻ ở `T=0.6` hầu như kẹt trên `LLaDA-Inst` (`K=32: 22→26`, `InfChat SVP: 0.133→0.136`), nhưng khi mở **`T = 1.0` + `Order-Only`** (`Task 5A`, `ΔEOS = -0.44`), `LLaDA-Inst` bật mạnh lên **`K=32: 48`** (`>2×`). **`Gate B1`** sẽ tách dứt điểm phần đóng góp của `LCR` vs `Strict TPP`, `T_rank` vs `T_sample`, và empirical acceptance $\hat{a}(B)$.
6. **`I5` — Nồng độ thứ tự cam kết cao xuyên kiến trúc (*Commitment-Order Concentration*):** Trong các giao thức block diffusion fixed-budget confidence-based được đánh giá, `LLaDA2.0-mini` đạt `H_order = 0.070 bits` (đóng băng `17.0` nhóm qua `K=8..32`) và `SDAR-8B-Chat-b32` đạt `0.373 bits`; nhiễu thứ tự mở khóa `LLaDA2` (`CovQA K=32: 17→24`, `Acc 0.781→0.812`; `InfChat SVP 0.132→0.175, p_raw=0.0176`). *(Wave 0 bổ sung length-stratified `H_order`, `N_common`, và $D_t$.)*
7. **`I7` *(Method Design Motivation)* — Lệch thang điểm confidence giữa các kiến trúc:** Cùng `alg_temp = 0.20` (Fixed-Scale Plackett–Luce) đảo `92.9%` vị trí trên `Dream` (kéo theo `ΔEOS=+7.33`, `ΔAcc=-3.75%`), `65.3%` trên `LLaDA`, `23.0%` trên `LLaDA2`, và chỉ `9.6%` trên `SDAR` (`28→28`) — tạo động cơ kiểm chứng hiệu quả calibration của **`SN-COE`** qua chỉ số local commitment-set displacement $d_t$.
