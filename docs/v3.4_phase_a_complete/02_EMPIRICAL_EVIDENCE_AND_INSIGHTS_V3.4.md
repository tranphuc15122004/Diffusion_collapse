# 02. Toàn bộ Bằng chứng Thực nghiệm & 7 Insight Cốt lõi (`V3.4`)

> **Nguồn kiểm chứng:** Mọi con số dưới đây được trích trực tiếp từ [MATCHED_TEMP_REPORT.md](../../results/phase_b_matched_temp/MATCHED_TEMP_REPORT.md), [order_control_report.json](../../results/phase_b_order_control/val_unseen/order_control_report.json), [TRAJECTORY_MECHANISMS.md](../../results/phase_b_stage1_diagnostics/TRAJECTORY_MECHANISMS.md), và [PHASE_A_FINAL_REPORT.md](../current/PHASE_A_FINAL_REPORT.md) (`Native BF16` trên `NVIDIA A100-SXM4-40GB`, `val_unseen` + `short_suite`, `0` câu từ `test_unseen`).

---

## 1. Bảng 1 — Ma trận Đồng Nhiệt độ `Card 1` (`20` Run trên `val_unseen`, `K = 8`)

Toàn bộ cặp `Base` và `Instruct` của 2 họ (`Dream/Qwen`, `LLaDA/Llama`) được đo đầy đủ ở **cả `T = 0.6` và `T = 1.0`**:

| Run (`val_unseen`, `K=8`) | `Cov Empty` | `Cov Hits (/160)` | `Cov Groups ↑` | `Cov Recall@8 ↑` | `Inf Clean% ↑` | `Pairwise Cos ↓` | `SymValidPair ↑` | `Rep4% ↓` | `ShortComp ↑` |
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

## 3. Bảng 3 — Đối chứng Thuần Thứ tự & Block Diffusion (`Card 2`, `T = 0.6`, `TAPS = 0`, giữ nguyên `<eos>`, `NFE = 32`, `alg_temp = 0.20`)

| Model | `Frac Pos Changed` | `ΔFirst EOS Step` | `K` | `Ctrl Groups` (`Recall`, `Acc`) | `Order-Only Groups` (`Recall`, `Acc`) | `ΔRecall [95% CI]` | `p_perm` | `Rarefaction ΔGrps` (`p`) |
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

---

## 4. Bảng 4 — Chẩn đoán Cơ chế Quỹ đạo (`20` Run trên `CovQA val_unseen`, `K = 8`)

> [!IMPORTANT]
> **Minh bạch chuẩn đo `Step1 H_mask`:** Qua kiểm tra mã nguồn trực tiếp ([src/trajectory_logger.py](../../src/trajectory_logger.py#L64-L66) vs [src/llada_sampler.py](../../src/llada_sampler.py#L130-L148) và [src/block_order_sampler.py](../../src/block_order_sampler.py#L75)):
> - Trên **`Dream`** (`DreamTrajectoryLogger`), `Step1 H_mask` là entropy Shannon (bits) trên **logit thô trước chia nhiệt độ (`raw softmax(logits)`)** — vì vậy giống hệt nhau ở `T=0.6` và `T=1.0` (`7.30` / `9.36` bits).
> - Trên **`LLaDA`, `SDAR`, `LLaDA2.0-mini`** (`_sample_block_predictions`), `Step1 H_mask` là entropy Shannon (bits) trên **phân phối sau chia nhiệt độ & `top_p=0.95` (`TopP(softmax(logits / T))`)**. Do đó so sánh giữa **`LLaDA-Base`, `LLaDA-Inst`, `LLaDA2.0-mini`, `SDAR`** là hoàn toàn đồng chuẩn (*apples-to-apples*), còn `Dream` không được so số thô trực tiếp với 3 model kia mà đọc theo nội bộ `Dream-Base` (`9.36`) vs `Dream-Inst` (`7.30`).

| Run (`CovQA val_unseen`, `K=8`) | `LockIn Act@4` | `LockIn All@4` | `H_order (bits)` | `First EOS Step` | `ActLen (tok)` | `Pos0 EOS` | `Branch DiffGrp` | `Branch SameGrp` | `Step1 H_mask (bits)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dream_base_c00_t06` | 0.867 | 0.867 | 1.601 | 18.00 | 63.83 | 0.000 | 5.30 | 7.30 | 9.36 *(raw)* |
| `dream_base_c00_t10` | 0.717 | 0.722 | 2.288 | 12.25 | 60.61 | 0.000 | 1.90 | 2.14 | 9.36 *(raw)* |
| `dream_c00_t06` | 0.856 | 0.859 | 0.346 | 7.22 | 15.04 | 0.000 | 16.97 | 21.40 | 7.30 *(raw)* |
| `dream_c00_t10` | 0.734 | 0.635 | 0.967 | 13.90 | 13.32 | 0.000 | 22.47 | 14.16 | 7.30 *(raw)* |
| `dream_c10_t06` (`oc_dream_c10`) | 0.748 | 0.746 | 1.543 | 19.60 | 55.93 | 0.000 | 5.44 | 9.21 | 7.30 *(raw)* |
| `dream_c10_t10` | 0.615 | 0.579 | 2.160 | 11.54 | 52.88 | 0.000 | 1.47 | 2.28 | 7.30 *(raw)* |
| `oc_dream_nonstop_order` (`0.20`) | **0.206** | **0.207** | **2.629** | 26.40 | 60.76 | 0.000 | **1.06** | 1.35 | 7.30 *(raw)* |
| `llada_base_c00_t06` | 0.942 | 0.942 | 1.327 | 14.00 | 63.56 | 0.000 | 9.45 | 7.62 | **3.30** *(post-T)* |
| `llada_base_c00_t10` | 0.834 | 0.847 | 2.030 | 8.90 | 59.09 | 0.000 | 2.52 | 2.36 | **8.22** *(post-T)* |
| `llada_c00_t06` | 0.988 | 1.000 | 0.060 | 16.11 | 2.02 | 0.000 | 32.00 | 32.94 | **0.09** *(post-T)* |
| `llada_c00_t10` | 0.927 | 1.000 | 0.183 | 16.96 | 1.51 | 0.000 | 32.00 | 32.93 | **0.47** *(post-T)* |
| `llada_c10_t06` (`oc_llada_c10`) | 0.847 | 0.789 | 0.855 | 20.80 | 40.07 | 0.000 | 3.45 | 10.45 | **0.09** *(post-T)* |
| `llada_c10_t10` | 0.811 | 0.713 | 1.047 | 21.81 | 14.25 | 0.000 | 2.57 | 8.80 | **0.47** *(post-T)* |
| `oc_llada_nonstop_order` (`0.20`) | **0.511** | **0.470** | **2.008** | 22.56 | 43.71 | 0.000 | **1.23** | 6.38 | **0.09** *(post-T)* |
| `oc_llada2_block_conf` | **1.000** | **1.000** | **0.070** | 5.66 | 6.78 | 0.000 | 16.00 | 29.29 | **1.23** *(post-T)* |
| `oc_llada2_nonstop_order` (`0.20`) | **0.685** | **0.682** | **1.250** | 6.55 | 12.89 | 0.000 | **1.20** | 11.43 | **1.23** *(post-T)* |
| `oc_sdar_block_conf` | **0.936** | **1.000** | **0.373** | 12.56 | 3.41 | 0.037 | 14.86 | 27.97 | **0.90** *(post-T)* |
| `oc_sdar_nonstop_order` (`0.20`) | 0.817 | 0.889 | 0.895 | 12.07 | 4.03 | 0.031 | 10.25 | 19.25 | **0.91** *(post-T)* |

---

## 5. Tổng hợp 7 Insight Cốt lõi (`I1–I7`)

1. **`I1` — Khoảng cách Base dLLM vs AR là thực chất và bất biến qua nhiệt độ:** Ở cả `T = 0.6` và `T = 1.0`, dLLM Base chỉ đạt ~40–50% độ phủ của AR Base cùng backbone (`17 vs 43` và `23 vs 50` trên Dream/Qwen; `21 vs 44` và `27 vs 56` trên LLaDA/Llama). Đồng nhất hóa ở dLLM bắt đầu ngay tại cơ chế giải mã trước cả khi căn chỉnh RLHF.
2. **`I2` — Bất đối xứng nhạy nhiệt độ (AR mở nhanh, dLLM mở chậm, `Dream C10` bị khóa cứng):** Tăng `T = 0.6 → 1.0` mở mạnh AR (`Qwen-Inst 22→32`, `K=32: 26→49`; `Llama-Inst 32→43`, `K=32: 47→86`) và mở khá tốt `Dream C00` (`25→31`), `LLaDA C00` (`22→30`), nhưng `Dream C10` bị khóa chết **`22 → 22`** (`p = 1.000`).
3. **`I3` — Cái giá ẩn của `EOSER (C10)` là ép cam kết `pos-0` quá sớm:** `EOSER` giải quyết sạch lỗi rỗng (`0/160`) và bảo vệ `ShortComp` (`0.875–0.917`), nhưng bằng cách nén trọng số `<eos>` toàn cục từ sớm, nó đẩy `pos-0` (vốn chỉ được mở ở bước cuối `32` trên `C00`) lên mở ở các bước đầu (`2–8`), gây (a) chimera thực thể khi mở song song ở `T = L/2` (ví dụ `covqa_095`: `Serena Williams` `8/8 → 0/8` thành `Serena Federer/Agassi`), (b) co cụm sớm làm tụt `Cov Groups` so với chính `C00` ở cả `T = 0.6` lẫn `T = 1.0`, và (c) triệt tiêu lợi ích tăng nhiệt độ trên `Dream`.
4. **`I4` — `TAPS` gây sập rỗng `pos-0 <eos>` đặc thù trên `Dream` (độc lập với `EOSER`):** Tại đúng bước kích hoạt $s^\star$ (`step 4` / `step 7`), ngay cả $\sigma = 0.05$ làm tăng `P(stop@pos0)` lên `>110×–186×` (`74–96/160` rỗng trên `C01`); cấm duy nhất vị trí `pos-0` (`--forbid-stop-at-pos0`) loại bỏ hoàn toàn sập rỗng (`74 → 0`, khôi phục `7 → 22` nhóm, `p_holm = 0.032`).
5. **`I5` — Khóa quỹ đạo (`Trajectory Lock-In`) còn nghiêm trọng hơn ở Block Diffusion hiện đại (`b = 32`):** `LLaDA2.0-mini` bản chuẩn khóa `100%` tập 4 vị trí đầu (`LockIn Act@4 = 1.000`, `H_order = 0.070 bits`) và hoàn toàn đóng băng `17.0` nhóm xuyên suốt `K = 8..32`; `SDAR-8B-Chat-b32` cũng khóa `0.936`. Cả hai có độ dài hoạt động cực ngắn (`3.41` và `6.78` token) do block confidence chốt `<eos>` sớm.
6. **`I6` — Nhiễu thứ tự thuần chỉ mở được độ phủ khi bước đầu còn độ bất định (`Step-1 Entropy` Gate):**
   - Khi còn entropy bước đầu (`Dream`, `LLaDA2.0-mini: 1.23 bits`), `alg_temp = 0.20` đẩy thời điểm phân nhánh đáp án (`Branch DiffGrp`) từ giữa/cuối quỹ đạo (`5.44` / `16.00`) về ngay **bước 1** (`1.06` / `1.20`), mở khóa rõ rệt độ phủ (`Dream 22→27`, `p_raref = 0.033`; `LLaDA2 17→24` ở `K=32` kèm tăng accuracy `0.781 → 0.812`).
   - Khi post-training đã nén entropy sau nhiệt độ bước 1 của `LLaDA-Inst` xuống **`0.09 bits` (`T=0.6`)** — giảm **`36.7×`** so với `LLaDA-Base` (`3.30 bits`) và **`13.7×`** so với `LLaDA2.0-mini` (`1.23 bits`) — thì phá khóa thứ tự (`LockIn: 0.847 → 0.511`, `Branch DiffGrp: 3.45 → 1.23`) vẫn chỉ mở được `17 → 20` (`K=8`) / `22 → 26` (`K=32`), vì mọi vị trí đều đã sụp vào cùng một token xác suất ~1.0 ngay tại `t = 0`.
7. **`I7` — Biên độ nhiễu thứ tự cố định (`alg_temp = 0.20`) không bất biến theo thang điểm kiến trúc:** Cùng `alg_temp = 0.20`, `Dream` dịch chuyển `92.9%` vị trí, `LLaDA` `65.3%`, `LLaDA2` `23.0%`, còn `SDAR` chỉ `9.6%` (`Branch DiffGrp` vẫn ở bước `10.25`, `Cov Groups` đi ngang `28 → 28`). Vì vậy phương pháp Phase B cần **chuẩn hóa thang điểm / thích nghi theo entropy chọn vị trí**, thay vì hardcode một hằng số `alg_temp`.
