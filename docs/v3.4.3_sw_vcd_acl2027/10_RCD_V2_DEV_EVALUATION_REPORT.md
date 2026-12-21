# Báo cáo Tổng hợp Toàn diện: Thực nghiệm Đánh giá RCD v2 (DEV 0.1)

**Báo cáo đánh giá DEV 0.1 · 20/12/2026 · DIAGNOSTIC_ONLY · Config hash `94dd95c2fd72df39`**

> [!IMPORTANT]
> **Trạng thái tổng thể:** `DIAGNOSTIC_ONLY` (`production_verdict_allowed = False`, `exit_code_strict = 3`, `rcd_v2_version = 0.1`, `rcd_v2_config_hash = 94dd95c2fd72df39`).
> Toàn bộ **88/88 tác vụ chính (20,352 lượt sinh)** trên tập DEV đã hoàn thành và qua kiểm toán không rò rỉ dữ liệu, nhưng báo cáo chưa đạt mức kết luận chính thức do 4 ô `q_ctrl_v2` seed 202 chạy trên phần cứng khác (`mixed_hardware_qctrl_s202_l4_batch2`), thiếu F2 fork (`seed 303`) và chưa chạy 48 ablation.

---

## 1. Tóm tắt Điều hành (Executive Summary)

### Phạm vi hoàn thành & Kiểm toán quy trình
- **Main DEV 0.1 rollouts:** **88/88 ô hợp lệ** (`MAIN_88_VERIFIED`, ngày 19/12/2026 lúc 16:43 UTC), tổng cộng **20,352 lượt sinh** trên 2 mô hình (`Dream-v0-Instruct-7B`, `LLaDA-8B-Instruct`), 2 seed (`101`, `202`), ngân sách $K = 8$.
- **F0 Replay & hiệu chỉnh `Q_ctrl`:** **4/4 cặp model × task đạt** (`matching_pass = True`).
- **Zero-leakage audit:** **Sạch tuyệt đối** (`clean_zero_leakage = True`, `non_dev_ids_touched = 0`, `sealed_short_file_opened = False`, `unexpected_count = 0`, `flagged_meta_splits = []`, đã quét 88 `run_meta.json`, 88 `predictions.jsonl`, 4 file F0).
- **Chứng nhận bộ giải toán học:** **0 bước `uncertified`** (`any_uncertified_steps = False`).
- **Chưa hoàn tất:**
  - F2 fork (`seed 303`): **0/2** (`f2_complete = False`, lý do `missing_f2_dream`).
  - Ablation: **0/48** (`ablation_signal` 24 ô, `ablation_timing` 8 ô, `ablation_2x2` 16 ô).
  - Tập test Phase C: vẫn đang **niêm phong**.

### Lý do bị giới hạn `DIAGNOSTIC_ONLY`
- **`mixed_hardware_qctrl_s202_l4_batch2`**: 84/88 ô chạy trên GPU A100; riêng 4 ô `q_ctrl_v2` seed 202 được chạy bổ sung trên GPU L4 với `batch_size = 2`. Điều này làm thời gian chạy tăng ~4.6–4.8×, VRAM đỉnh giảm từ 18.2–24.2 GB xuống 15.6–16.7 GB, đồng thời thay đổi cách chia batch và chuỗi RNG. Vì vậy, mọi đối chiếu có `q_ctrl_v2` chỉ mang tính bổ sung/chẩn đoán.

### Kết luận Quyết định (theo khóa [04_PHASE_II_RESEARCH_LOCK.md](04_PHASE_II_RESEARCH_LOCK.md))

| Cột quyết định | Mục tiêu | Trạng thái | Tóm tắt bằng chứng |
| :--- | :--- | :---: | :--- |
| **Decision A** | Thay thế incumbent `M3 RAC(3,18)` | **TRƯỢT** (`all_models_a_pass = False`) | Đạt A1 & A4, trượt A2 (`p_holm = 0.7951 / 0.8642`) và A3 (`ΔAcc CI_low = -5.00 / -6.25 pp < -3 pp`) trên cả hai mô hình. |
| **Decision B** | Chứng minh cơ chế (họ 10 kiểm định Holm) | **TRƯỢT / THIẾU ENDPOINT** (`strong_b_claim_pass = False`) | Thiếu 2 kiểm định F2 fork (`seed 303`) nên `p_holm` không xác định; 8 kiểm định rollout cũng không cho tín hiệu vượt `Q_ctrl` / `M3`. |
| **Decision C** | Xếp hạng cạnh tranh (18 đối chiếu Holm) | **TRƯỢT** (`c_point_all_pass = False`, `holm = False`) | Dream SVP xếp 3/5 (thua EGI `p_holm_18 = 0.0216`), Recall xếp 6/6; LLaDA SVP xếp 3/5, Recall xếp 4/6. |

- **Mức xác minh cao nhất (Highest Verified Rung):** `R5` (đánh giá thử trên DEV).
- **Khuyến nghị hành động chính:** **Tiếp tục giữ `M3 RAC(3,18)` làm phương pháp chính đã khóa (Freeze II-E)**; chưa có cơ sở chi thêm compute cho toàn bộ 48 ablation của cấu hình RCD v2 `94dd95c2fd72df39`.

---

## 2. Bối cảnh Dự án & Thiết kế Thuật toán RCD v2

```mermaid
flowchart LR
    P1["Phase I (RQ1–RQ3)"] --> P2AD["Stage II-A..D"]
    P2AD --> P2E["Stage II-E (Freeze M3 RAC(3,18))"]
    P2E --> P2F["Stage II-F (RCD-05 trượt F3)"]
    P2F --> V2["RCD v2 DEV 0.1 (88/88 Main · DIAGNOSTIC_ONLY)"]
    V2 --> PC["Phase C (Test niêm phong - Đang khóa)"]
```

### Động cơ thiết kế sau khi RCD-05 trượt F3
Trong Stage II-F, RCD-05 coi mọi vị trí chắc chắn ghi nội dung (lexical) là ngang nhau về cơ hội từ vựng, đồng thời độ lệch phân phối thực tế rất nhỏ (TV trung bình từng ô F0 DEV chỉ từ `0.00583` đến `0.02475`).

RCD v2 ([05_RCD_V2_METHOD_SPEC.md](05_RCD_V2_METHOD_SPEC.md)) khắc phục bằng cách:
1. Chấm điểm cạnh tranh từ vựng bằng **điểm hai cặp cùng lặp lại**:
   $$g_j = b_j \sqrt{8\bigl(C_2(i)^2 - C_4(i)\bigr)}, \qquad C_s(i) = \sum_{v \in \mathrm{LEX}} p_i(v)^s$$
2. Can thiệp **tối đa một lần** trong phần đầu quỹ đạo (`window_mode = "early_quarter"`).
3. Giải bài toán tối ưu đối ngẫu bị ràng buộc bởi KL, cơ hội nội dung, độ tự tin (confidence) và rủi ro biên dừng (boundary risk), sau đó quay về chính sách tham chiếu $P$ (`CP15 + Risk18`).

### Cấu hình RCD v2 đã khóa (`hash = 94dd95c2fd72df39`)
- **Tham số thuật toán:** `tau = 0.15`, `lam = 18.0`, `beta = 8.0`, `kappa = 0.75`, `eps_a = 0.05`, `eps_c = 0.15`, `eps_r = 0.01`, `gamma = 0.005`, `score_mode = "g"`, `window_mode = "early_quarter"`, `enforce_exposure_constraints = True`, `intervention_enable = True`.
- **Tham số bộ giải:** `dual_gap_tol = 1e-8`, `max_dual_iters = 80`, `pgd_fallback_iters = 500`.
- **Giao thức đánh giá:**
  - Mô hình: `Dream-v0-Instruct-7B` và `LLaDA-8B-Instruct` (BF16), nhiệt độ rank & sample `0.6`, top-$p$ `0.95`, $K = 8$ lượt sinh độc lập, seed `101, 202`.
  - Dữ liệu DEV: 30 prompt `CoverageQA` (`L=64, T=32`), 30 prompt `Infinity Chat` (`L=128, T=64`), 24 câu ngắn `Short24` (`L=64, T=32`).
  - Thống kê: trung bình 2 seed trong từng prompt rồi so sánh ghép cặp; 5,000 mẫu bootstrap ghép cặp cho 95% CI; kiểm định đổi dấu ghép cặp hai phía 10,000 lần; seed thống kê `42`.

---

## 3. Kiểm toán Dữ liệu, F0 Replay & Hiệu chỉnh `Q_ctrl`

### Kiểm toán không rò rỉ dữ liệu (`zero_test_leakage`)
- `dev_only = True`, `sealed_short_file_opened = False`, `non_dev_ids_touched = 0`, `unexpected_count = 0`, `flagged_meta_splits = []`.
- Đã quét đầy đủ: **88** `run_meta.json`, **88** `predictions.jsonl`, **4** file F0, **0** file F2.

### Hiệu chỉnh `Q_ctrl` trên F0 Replay (2,000 trạng thái / cặp model × task)
Trạng thái hiệu chỉnh lấy từ 30 prompt pilot, cân bằng `strict_det = 1001` / `strict_pl15 = 999`, `seed = 101`, `k_draws = 2`.

| Model / Task | `tau'` | `lam'` | `target_kl` | `ach_kl` | `residual_kl` (`pass`) | `target_rbar` | `ach_rbar` | `residual_rbar` (`pass`) | `residual_rexact` | `matching_pass` |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- | ---: | :---: |
| `dream/coverageqa` | 0.1959 | 21.5548 | 0.11975 | 0.11975 | `-1.60e-7` (`True`) | 0.003158 | 0.003158 | `-2.79e-9` (`True`) | `-1.15e-7` | `True` |
| `dream/infinity_chat100` | 0.1754 | 24.5400 | 0.02260 | 0.02260 | `-8.86e-8` (`True`) | 0.001982 | 0.001982 | `-1.22e-9` (`True`) | `+2.59e-6` | `True` |
| `llada/coverageqa` | 0.2593 | 30.6371 | 0.01771 | 0.01771 | `-5.52e-8` (`True`) | 0.000115 | 0.000115 | `-1.06e-10` (`True`) | `-9.99e-9` | `True` |
| `llada/infinity_chat100` | 0.1716 | 28.3587 | 0.01616 | 0.01616 | `+4.54e-7` (`True`) | 0.001145 | 0.001145 | `+3.80e-9` (`True`) | `-4.71e-6` | `True` |

### Phân tích độ lệch KL theo pha (`early / mid / late`)
Dù trung bình KL khớp sát tới $10^{-7}$–$10^{-8}$, **phân bổ thời điểm của KL giữa RCD v2 và `Q_ctrl` khác hẳn nhau**:

| Model / Task | Target KL (`early / mid / late`) | `Q_ctrl` Achieved KL (`early / mid / late`) |
| :--- | :---: | :---: |
| `dream/coverageqa` | `0.2344 / 0.0774 / 0.0474` | `0.1947 / 0.0977 / 0.0669` |
| `dream/infinity_chat100` | `0.0437 / 0.0091 / 0.0150` | `0.0251 / 0.0162 / 0.0264` |
| `llada/coverageqa` | `0.0459 / 0.0071 / 0.0001` | `0.0097 / 0.0169 / 0.0266` |
| `llada/infinity_chat100` | `0.0416 / 0.0037 / 0.0032` | `0.0170 / 0.0164 / 0.0150` |

> [!NOTE]
> RCD v2 dồn gần như toàn bộ ngân sách KL vào pha `early` (bước đầu quỹ đạo), trong khi `Q_ctrl` rải đều KL sang pha `mid` và `late`. Vì vậy, matching trung bình không cô lập hoàn toàn yếu tố thời điểm can thiệp.

---

## 4. Kết quả Định lượng Chi tiết trên DEV 0.1

### 4.1. Decision A — Thay thế Incumbent (`M3 RAC(3,18)`)

- **A1 (InfChat vs Det):** SVP và Distinct-K đều tăng.
- **A2 (InfChat vs M3):** $\Delta\mathrm{SVP} > 0$ và $p_{\mathrm{holm}} < 0.05$ trên cả hai mô hình.
- **A3 (CoverageQA vs Det):** Macro Recall@8 tăng và cận dưới CI 95% của $\Delta\mathrm{Acc} \ge -3.00$ điểm phần trăm.
- **A4 (Chất lượng):** Compliance `Short24` $\ge 85\%$ và `Rep4` $< 2\%$ riêng trên InfChat và Short24.

| Mô hình | A1 (`ΔSVP` / `ΔDistinct-K` G/CC vs Det) | A2 (`ΔSVP [95% CI]` vs M3, `p_raw` / `p_holm`) | A3 (`ΔRecall@8` / `ΔAcc CI95` vs Det) | A4 (`Short24` / `Rep4` Inf & Short) | `all_a_pass` |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Dream 7B** | **Đạt** (`+0.0444` / `+1.017, +0.883`) | **Trượt** (`+0.0078 [-0.0093, +0.0255]`, `0.3976` / `0.7951`) | **Trượt** (`+1.03 pp [+0.05, +2.04]` / `[-5.00, +4.79] pp`) | **Đạt** (`91.15%` / `0.33%` & `0.00%`) | **`False`** |
| **LLaDA 8B** | **Đạt** (`+0.0337` / `+0.867, +0.733`) | **Trượt** (`-0.0011 [-0.0138, +0.0124]`, `0.8642` / `0.8642`) | **Trượt** (`+1.99 pp [+0.79, +3.55]` / `[-6.25, +3.96] pp`) | **Đạt** (`96.09%` / `0.48%` & `0.00%`) | **`False`** |

### 4.2. So sánh Toàn diện 9 Chính sách

*(Dấu `*` trên `q_ctrl_v2`: seed 202 chạy trên L4 batch 2; dấu `—`: chính sách không chạy bộ ngắn.)*

#### Dream 7B

| Chính sách | Inf SVP | `P(both)` | `Cond Dissim` | `Distinct-K` (G/CC) | Cov Hits | Mean Groups | Cov Recall@8 | Cov Acc | Short24 | Rep4 Inf / Short |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `rcd_v2` | 0.1512 | 0.7333 | 0.2048 | 3.50/3.02 | 291 | 1.483 | 7.27% | 60.62% | 91.15% | 0.33% / 0.00% |
| `b2_m3_rac318` | 0.1434 | 0.6631 | 0.2173 | 3.45/2.92 | 298 | 1.550 | 8.19% | 62.08% | 93.49% | 0.77% / 0.00% |
| `b0_det` | 0.1068 | 0.5917 | 0.1894 | 2.48/2.13 | 290 | 1.300 | 6.24% | 60.42% | 91.93% | 0.03% / 0.00% |
| `a2_cp15_risk18` (P) | 0.1414 | 0.6327 | 0.2126 | 3.40/3.02 | 287 | 1.350 | 6.79% | 59.79% | 91.93% | 0.24% / 0.00% |
| `q_ctrl_v2` (`*`) | 0.1310 | 0.6244 | 0.2019 | 3.37/2.83 | 297 | 1.467 | 7.92% | 61.88% | — | 0.40% / — |
| `rcd05` | 0.1480 | 0.7208 | 0.2113 | 3.52/3.12 | 297 | 1.483 | 7.40% | 61.88% | — | 0.25% / — |
| `b1_pl15` | 0.1319 | 0.5768 | 0.2107 | 3.42/3.08 | 299 | 1.450 | 7.65% | 62.29% | — | 0.68% / — |
| `egi` | 0.2025 | 0.8506 | 0.2408 | 4.45/4.03 | 264 | 1.483 | 7.46% | 55.00% | — | 0.36% / — |
| `tlc10` | 0.1653 | 0.7488 | 0.2215 | 3.90/3.45 | 303 | 1.533 | 7.74% | 63.12% | — | 0.44% / — |

**Đối chiếu ghép cặp Dream 7B (`RCD v2 − Đối chứng`, Recall/Acc tính theo điểm phần trăm, biên NI Acc `−3.00 pp`):**

| Đối chứng | `ΔSVP [95% CI]` | `ΔRecall [95% CI]` | `ΔAcc [95% CI]` | Biên Acc `−3 pp` |
| :--- | ---: | ---: | ---: | :---: |
| `M3` | `+0.0078 [-0.0093, +0.0255]` | `-0.9227 [-2.3401, +0.3425]` | `-1.4583 [-4.5833, +1.6667]` | Trượt |
| `Det` | `+0.0444 [+0.0251, +0.0649]` | `+1.0299 [+0.0460, +2.0405]` | `+0.2083 [-5.0000, +4.7917]` | Trượt |
| `P` | `+0.0098 [-0.0018, +0.0208]` | `+0.4836 [-0.0968, +1.0609]` | `+0.8333 [-1.4583, +2.9167]` | Đạt |
| `Q-ctrl` (`*`) | `+0.0202 [+0.0079, +0.0329]` | `-0.6530 [-2.7541, +0.8641]` | `-1.2500 [-4.5833, +1.8750]` | Trượt |
| `RCD-05` | `+0.0032 [-0.0128, +0.0197]` | `-0.1354 [-1.3764, +0.8948]` | `-1.2500 [-4.7917, +1.8750]` | Trượt |
| `EGI` | `-0.0513 [-0.0791, -0.0246]` | `-0.1955 [-1.6045, +1.0948]` | `+5.6250 [+1.6667, +9.5833]` | Đạt |
| `TLC10` | `-0.0141 [-0.0308, +0.0046]` | `-0.4661 [-1.7867, +0.7082]` | `-2.5000 [-7.0833, +1.6667]` | Trượt |
| `PL15` | `+0.0193 [+0.0015, +0.0375]` | `-0.3835 [-1.8553, +0.9715]` | `-1.6667 [-5.4167, +1.4583]` | Trượt |

#### LLaDA 8B

| Chính sách | Inf SVP | `P(both)` | `Cond Dissim` | `Distinct-K` (G/CC) | Cov Hits | Mean Groups | Cov Recall@8 | Cov Acc | Short24 | Rep4 Inf / Short |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `rcd_v2` | 0.1504 | 0.7935 | 0.2127 | 3.23/2.87 | 333 | 1.517 | 7.36% | 69.38% | 96.09% | 0.48% / 0.00% |
| `b2_m3_rac318` | 0.1515 | 0.8000 | 0.2053 | 3.13/2.67 | 328 | 1.450 | 7.30% | 68.33% | 95.57% | 0.59% / 0.01% |
| `b0_det` | 0.1166 | 0.7595 | 0.1556 | 2.37/2.13 | 338 | 1.167 | 5.36% | 70.42% | 96.09% | 0.87% / 0.00% |
| `a2_cp15_risk18` (P) | 0.1383 | 0.7631 | 0.1879 | 3.18/2.62 | 327 | 1.417 | 6.97% | 68.12% | 96.88% | 0.37% / 0.02% |
| `q_ctrl_v2` (`*`) | 0.1422 | 0.7726 | 0.2098 | 3.27/2.82 | 321 | 1.633 | 8.72% | 66.88% | — | 0.49% / — |
| `rcd05` | 0.1468 | 0.7929 | 0.1976 | 3.32/2.82 | 336 | 1.700 | 8.44% | 70.00% | — | 0.40% / — |
| `b1_pl15` | 0.1468 | 0.7595 | 0.2017 | 3.23/2.88 | 327 | 1.467 | 7.62% | 68.12% | — | 0.62% / — |
| `egi` | 0.1601 | 0.7875 | 0.2058 | 3.57/3.23 | 257 | 1.500 | 6.88% | 53.54% | — | 1.15% / — |
| `tlc10` | 0.1604 | 0.8280 | 0.1998 | 3.53/3.13 | 321 | 1.600 | 8.16% | 66.88% | — | 0.55% / — |

**Đối chiếu ghép cặp LLaDA 8B (`RCD v2 − Đối chứng`, Recall/Acc tính theo điểm phần trăm, biên NI Acc `−3.00 pp`):**

| Đối chứng | `ΔSVP [95% CI]` | `ΔRecall [95% CI]` | `ΔAcc [95% CI]` | Biên Acc `−3 pp` |
| :--- | ---: | ---: | ---: | :---: |
| `M3` | `-0.0011 [-0.0138, +0.0124]` | `+0.0604 [-2.4081, +2.2464]` | `+1.0417 [-2.9167, +4.7917]` | Đạt |
| `Det` | `+0.0337 [+0.0125, +0.0572]` | `+1.9946 [+0.7922, +3.5492]` | `-1.0417 [-6.2500, +3.9583]` | Trượt |
| `P` | `+0.0120 [-0.0006, +0.0252]` | `+0.3869 [-0.1111, +0.8833]` | `+1.2500 [-0.6250, +3.5417]` | Đạt |
| `Q-ctrl` (`*`) | `+0.0082 [-0.0064, +0.0242]` | `-1.3641 [-3.4379, +0.1222]` | `+2.5000 [-0.6250, +5.8333]` | Đạt |
| `RCD-05` | `+0.0035 [-0.0104, +0.0177]` | `-1.0838 [-2.2912, -0.0420]` | `-0.6250 [-4.1667, +2.2917]` | Trượt |
| `EGI` | `-0.0098 [-0.0360, +0.0136]` | `+0.4769 [-0.6775, +1.8389]` | `+15.8333 [+5.4167, +27.2917]` | Đạt |
| `TLC10` | `-0.0100 [-0.0311, +0.0109]` | `-0.8066 [-2.9238, +0.7528]` | `+2.5000 [-2.9167, +7.7083]` | Đạt |
| `PL15` | `+0.0035 [-0.0109, +0.0186]` | `-0.2639 [-2.5042, +1.5371]` | `+1.2500 [-2.2917, +4.7917]` | Đạt |

### 4.3. Decision B — Chứng minh Cơ chế (Họ 10 kiểm định Holm)

> [!WARNING]
> **Vì sao `p_holm` trống (`—`) và 8 endpoint rollout bị gắn nhãn `:nonfinite`?**
> Theo khóa Phase II, họ B gồm cố định **10 kiểm định** (8 rollout + 2 F2 fork `seed 303`). Do F2 fork chưa chạy, trình chấm fail-closed từ chối tính `p_holm` cho toàn bộ họ 10 phép thử.

| Test ID | Hiệu ứng | `95% CI` | `p_raw` | `p_holm` | Ghi chú (`m>=2`, `NI_acc`, hỗ trợ chung & phân rã `ΔSVP`) |
| :--- | ---: | :--- | ---: | :---: | :--- |
| `B1_rollout_dream_covqa_vs_a2_cp15_risk18` | `+0.1129` | `[+0.0068, +0.2258]` | 0.0652 | — | `m>=2 = 39`, `NI_acc = True` (`ΔAcc CI [-1.46, +2.92]`) |
| `B1_rollout_dream_covqa_vs_q_ctrl_v2` | `+0.0474` | `[-0.0452, +0.1417]` | 0.3463 | — | `m>=2 = 39`, `NI_acc = False` (`ΔAcc CI [-4.58, +1.88]`) |
| `B2_rollout_dream_infchat_vs_b2_m3_rac318` | `-0.0072` | `[-0.0355, +0.0161]` | 0.6425 | — | `common = 57/60`, `excl = 3`, `ΔSVP=+0.0078 (y=+0.0091, d=-0.0015, out=+0.0002)` |
| `B2_rollout_dream_infchat_vs_q_ctrl_v2` | `+0.0030` | `[-0.0122, +0.0189]` | 0.7263 | — | `common = 58/60`, `excl = 2`, `ΔSVP=+0.0202 (y=+0.0155, d=+0.0048, out=0.0000)` |
| `B1_fork_dream_covqa_first_eligible` | — | `[—, —]` | — | — | Thiếu (`F2 chưa chạy`) |
| `B1_rollout_llada_covqa_vs_a2_cp15_risk18` | `+0.0708` | `[-0.0043, +0.1500]` | 0.1255 | — | `m>=2 = 45`, `NI_acc = True` (`ΔAcc CI [-0.63, +3.54]`) |
| `B1_rollout_llada_covqa_vs_q_ctrl_v2` | `-0.1162` | `[-0.2822, +0.0300]` | 0.1639 | — | `m>=2 = 46`, `NI_acc = True` (`ΔAcc CI [-0.63, +5.83]`) |
| `B2_rollout_llada_infchat_vs_b2_m3_rac318` | `+0.0059` | `[-0.0073, +0.0196]` | 0.4128 | — | `common = 56/60`, `excl = 4`, `ΔSVP=-0.0011 (y=-0.0017, d=-0.0003, out=+0.0008)` |
| `B2_rollout_llada_infchat_vs_q_ctrl_v2` | `+0.0028` | `[-0.0191, +0.0226]` | 0.7995 | — | `common = 57/60`, `excl = 3`, `ΔSVP=+0.0082 (y=+0.0060, d=+0.0022, out=0.0000)` |
| `B1_fork_llada_covqa_first_eligible` | — | `[—, —]` | — | — | Thiếu (`F2 chưa chạy`) |

**Phân rã bổ trợ (`P` và `M3` equal-hit từ báo cáo tiếng Việt):**
- `dream / P`: `ΔU = +0.1129`, `ΔD = -0.0116 [-0.0296, +0.0044]`, `56/60` cặp, phân rã `ΔSVP`: yield `+0.01344`, khoảng cách `-0.00500`, ngoài hỗ trợ chung `+0.00138`.
- `llada / P`: `ΔU = +0.0708`, `ΔD = +0.0151 [-0.0027, +0.0370]`, `55/60` cặp, phân rã `ΔSVP`: yield `+0.00599`, khoảng cách `+0.00412`, ngoài hỗ trợ chung `+0.00190`.
- `dream / M3` equal-hit: `ΔU = -0.0513 [-0.1943, +0.0876]`.
- `llada / M3` equal-hit: `ΔU = +0.0717 [-0.0938, +0.2351]`.

#### Phân tầng số nhóm đáp án chuẩn trên CoverageQA (B1 Gold-Support Strata)

| Đối chiếu | `≤5` (`n=2`: `ΔRec`, `ΔAcc`, `ΔU`) | `6–15` (`n=7`: `ΔRec`, `ΔAcc`, `ΔU`) | `>15` (`n=21`: `ΔRec`, `ΔAcc`, `ΔU`) |
| :--- | :--- | :--- | :--- |
| `dream` vs `P` | `+0.0000, +0.0000, +0.000` | `-0.0060, +0.0000, -0.043` | `+0.0089, +0.0119, +0.176` |
| `dream` vs `Q_ctrl` (`*`) | `-0.1250, -0.0625, +0.000` | `-0.0018, -0.0179, +0.007` | `+0.0032, -0.0060, +0.065` |
| `llada` vs `P` | `+0.0000, +0.0000, +0.000` | `+0.0012, -0.0089, -0.054` | `+0.0051, +0.0208, +0.119` |
| `llada` vs `Q_ctrl` (`*`) | `-0.1250, -0.0625, +0.000` | `-0.0179, +0.0446, -0.214` | `-0.0016, +0.0268, -0.095` |

### 4.4. Decision C — Xếp hạng Cạnh tranh (18 đối chiếu Holm)

**Thứ hạng ước lượng điểm (không hàm ý ý nghĩa thống kê):**
- **Dream 7B · SVP (5 arm):** `EGI (0.2025) > TLC10 (0.1653) > RCD v2 (0.1512) > RCD-05 (0.1480) > PL15 (0.1319)` — **hạng 3/5**.
- **Dream 7B · Recall@8 (6 arm):** `M3 (8.19%) > TLC10 (7.74%) > PL15 (7.65%) > EGI (7.46%) > RCD-05 (7.40%) > RCD v2 (7.27%)` — **hạng 6/6**.
- **LLaDA 8B · SVP (5 arm):** `TLC10 (0.1604) > EGI (0.1601) > RCD v2 (0.1504) > PL15 (0.1468) > RCD-05 (0.1468)` — **hạng 3/5**.
- **LLaDA 8B · Recall@8 (6 arm):** `RCD-05 (8.44%) > TLC10 (8.16%) > PL15 (7.62%) > RCD v2 (7.36%) > M3 (7.30%) > EGI (6.88%)` — **hạng 4/6**.

**Kiểm định Holm-18 đáng chú ý nhất:**
- `C1_dream_infchat_svp_vs_egi`: **`-0.05128 [-0.07905, -0.02460]`**, `p_raw = 0.0012`, **`p_holm_18 = 0.0216`** — RCD v2 thua có ý nghĩa thống kê trước EGI về SVP trên Dream; bù lại RCD v2 giữ được CovQA Accuracy cao hơn EGI **`+5.63 pp`** (Dream) và **`+15.83 pp`** (LLaDA).
- Tất cả **17 đối chiếu C còn lại** đều có `p_holm_18 >= 0.8907` (trong đó 16/18 bằng `1.0000`; `C1_dream_infchat_svp_vs_b1_pl15` là `+0.01930`, `p_raw = 0.0524`, `p_holm_18 = 0.8907`).

---

## 5. Telemetry Nội bộ, Chứng nhận Số học & Chi phí Tính toán

| Model / Task | Tỷ lệ bật (TB, `s101/s202`) | Bước bật đầu (`s101/s202`) | Active KL vs P | Active TV vs P | TV mọi bước | Max Dual Gap | Max Primal Viol | NFE | VRAM | Wall v2 (s) | Wall M3 (s) | `Δ Wall` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dream/covqa` | 92.5% (`92.1/92.9%`) | 0.14 (`0.136/0.148`) | 0.6256 | 0.3457 | 0.00999 | `6.77e-9` | `4.44e-16` | 32 | 19.8 GB | 189.9 | 174.0 | **+9.2%** |
| `dream/infchat` | 96.9% (`97.1/96.7%`) | 0.19 (`0.193/0.181`) | 0.6228 | 0.2950 | 0.00447 | `8.47e-9` | `5.55e-16` | 64 | 24.2 GB | 506.9 | 411.7 | **+23.1%** |
| `dream/short24` | 98.7% (`97.9/99.5%`) | 0.16 (`0.149/0.173`) | 0.5707 | 0.2167 | 0.00668 | `9.41e-9` | `4.44e-16` | 32 | 19.3 GB | 121.6 | 110.4 | **+10.1%** |
| `llada/covqa` | 82.3% (`83.3/81.2%`) | 0.30 (`0.315/0.287`) | 0.5207 | 0.1709 | 0.00439 | `8.54e-9` | `4.44e-16` | 32 | 18.2 GB | 191.3 | 181.3 | **+5.5%** |
| `llada/infchat` | 100.0% (`100.0/100.0%`) | 0.00 (`0.000/0.000`) | 0.6774 | 0.3452 | 0.00539 | `7.64e-9` | `5.55e-16` | 64 | 21.1 GB | 486.6 | 398.6 | **+22.1%** |
| `llada/short24` | 95.8% (`95.8/95.8%`) | 0.00 (`0.000/0.000`) | 0.6799 | 0.2992 | 0.00896 | `4.00e-9` | `4.44e-16` | 32 | 18.0 GB | 114.1 | 104.7 | **+9.0%** |

- **Microbenchmark CUDA ([wallclock_benchmark_v2.json](../../results/rcd_v2_colab/finish/dev/f0_replay/wallclock_benchmark_v2.json), `bsz=8`, `k=2`, `vocab=152064`):**
  - `M = 64`: `93.857 ms/step` (RCD v2) vs `93.222 ms/step` (P-only) → chỉ **`+0.64 ms/step`**.
  - `M = 128`: `175.433 ms/step` (RCD v2) vs `174.709 ms/step` (P-only) → chỉ **`+0.72 ms/step`**.
  - Tuy nhiên, thời gian **end-to-end trên InfChat chậm hơn M3 `+22.1%–23.1%`**, cho thấy phần lớn overhead đến từ Python/đồng bộ host-device trong vòng lặp rollout chứ không phải riêng bộ giải toán học.
- **Sai khác phần cứng `q_ctrl_v2` (A100 `s101` vs L4 batch 2 `s202`):**
  - `s101` (A100): CovQA `166.7–173.7 s`, InfChat `418.9–429.9 s`, VRAM `18.2–24.2 GB`.
  - `s202` (L4 batch 2): CovQA `755.3–831.7 s`, InfChat `1982.1–1996.3 s`, VRAM `15.6–16.7 GB`.

---

## 6. Đặt trong Bối cảnh Toàn Dự án (Stage II-E & II-F)

- **Stage II-E ([STAGE2_FREEZE_AND_PREREG_AMENDMENT.md](../../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md)):** Đã khóa `M3 RAC(3,18)` cho Phase C (`LOCKED_FOR_PHASE_C`, 14/12/2026) sau 101 tác vụ GPU với bằng chứng đa seed trên Dream/LLaDA và transfer zero-tuning sang `SDAR-8B-Chat-b32` / `LLaDA2.0-mini`.
- **Stage II-F ([STAGE2F_REPORT.md](../../results/rcd_overnight/validation_0.05/STAGE2F_REPORT.md)):** RCD-05 đã trượt cổng F3 trên `val_unseen` (seed `404, 505`, 88 runs): `ΔSVP vs M3 = +0.0041 / +0.0046` (`p_holm = 1.0` ở cả hai mô hình), `Cov ΔAcc CI_low = -5.00 / -14.37 pp`, dẫn tới phán quyết **`KEEP_M3_LOCKED`**.
- **RCD v2 (DEV 0.1):** Kết quả lặp lại kịch bản tương tự trên DEV (`all_models_a_pass = False`), vẫn chưa đủ cơ sở để sửa Freeze II-E.

> [!CAUTION]
> Tập **DEV 0.1** (30 prompt, seed `101, 202`) và tập **F3** (`val_unseen`, seed `404, 505`) dùng các split và seed khác nhau. Không gộp hoặc so sánh trực tiếp số tuyệt đối giữa hai bảng này.

---

## 7. Chẩn đoán Nguyên nhân Gốc rễ (Root-Cause Analysis)

1. **Can thiệp một lần ở bước 0 không vượt qua được khám phá phân tán đa bước:** RCD v2 kích hoạt gần như ngay lập tức ở bước `0.00–0.30` với TV lớn (`0.17–0.35`), giải quyết được hạn chế "can thiệp quá nhỏ" của RCD-05. Tuy nhiên, trên CoverageQA nó lại thua `Q_ctrl`, `M3` và `TLC10` — các phương pháp duy trì khám phá thứ tự phân tán ở cả pha mid/late.
2. **Tăng SVP chủ yếu đến từ `yield` ($\Delta f$), không tăng thực chất độ đa dạng có điều kiện ($\Delta D$):** Phân rã đối xứng cho thấy so với `P` và `Q_ctrl`, phần lớn $\Delta\mathrm{SVP}$ đến từ tỷ lệ cặp hợp lệ `P(both valid)` tăng, trong khi $\Delta D \approx 0$ (`+0.0030` Dream, `+0.0028` LLaDA vs `Q_ctrl`; `-0.0072` Dream vs `M3`).
3. **Nút thắt A3 (Accuracy CI trên cỡ mẫu DEV `n = 30`):** Dù ước lượng điểm $\Delta\mathrm{Acc}$ so với `Det` gần 0 (`+0.21 pp` Dream, `-1.04 pp` LLaDA), cận dưới CI 95% lại lần lượt là `-5.00 pp` và `-6.25 pp`, vượt xa biên `-3.00 pp`. Điều này cũng thể hiện ở tầng câu hỏi ít/trung bình đáp án (`≤5`, `6–15`), nơi lợi ích tập trung hầu hết ở nhóm `>15` đáp án (`n=21`).
4. **Hiệu quả chi phí kém hơn `M3`:** Tốn thêm `+22.1–23.1%` thời gian chạy end-to-end trên InfChat nhưng không vượt `M3` về SVP, Recall hay Compliance.

---

## 8. Khoảng trống Bằng chứng & Lộ trình Khuyến nghị

### Các khoảng trống hiện tại
- Thiếu F2 fork (`seed 303`) cho cả Dream và LLaDA.
- Thiếu toàn bộ 48 ablation (`signal` 24, `timing` 8, `2x2` 16).
- Sai khác phần cứng trên 4 ô `q_ctrl_v2` seed 202 (L4 batch 2 so với A100).
- Chưa có tập xác nhận độc lập ngoài DEV và Phase C (vốn đang niêm phong).

### Ba phương án quyết định tiếp theo
1. **Phương án 1 (Khuyến nghị chính — Đóng nhánh RCD v2 `94dd95c2fd72df39`):** Giữ nguyên **`M3 RAC(3,18)`** theo Freeze II-E để chuẩn bị/triển khai Phase C. Dừng chi thêm compute cho 48 ablation của cấu hình RCD v2 hiện tại.
2. **Phương án 2 (Tùy chọn hoàn thiện bằng chứng âm cho bài báo):** Chỉ chạy bổ sung **F2 fork (`seed 303`, 2 mô hình)** và chạy lại **4 ô `q_ctrl_v2` seed 202 trên A100** để nâng báo cáo DEV từ `DIAGNOSTIC_ONLY` thành kết quả bác bỏ sạch hoàn chỉnh.
3. **Phương án 3 (Tùy chọn cải tiến thuật toán trên DEV — RCD v2.1):** Nghiên cứu chuyển từ can thiệp 1 lần ở bước 0 sang can thiệp phân bổ nhiều bước có kiểm soát rủi ro trên nhóm prompt ít đáp án, giữ nguyên toàn bộ tiêu chí A/B/C.

---

## 9. Phụ lục — Tài liệu & Dữ liệu Nguồn

- [RCD_V2_DEV_REPORT.md](../../results/rcd_v2_colab/finish/dev/RCD_V2_DEV_REPORT.md) — Báo cáo chấm điểm fail-closed tiếng Anh
- [RCD_V2_BAO_CAO.md](../../results/rcd_v2_colab/finish/dev/RCD_V2_BAO_CAO.md) — Báo cáo tóm tắt tiếng Việt
- [RCD_V2_BAO_CAO.html](../../results/rcd_v2_colab/finish/dev/RCD_V2_BAO_CAO.html) — Bản HTML trực quan
- [rcd_v2_dev_summary.json](../../results/rcd_v2_colab/finish/dev/rcd_v2_dev_summary.json) — Dữ liệu JSON gốc đầy đủ
- [wallclock_benchmark_v2.json](../../results/rcd_v2_colab/finish/dev/f0_replay/wallclock_benchmark_v2.json) — Benchmark tốc độ CUDA
- [04_PHASE_II_RESEARCH_LOCK.md](04_PHASE_II_RESEARCH_LOCK.md) — Khóa mục tiêu và tiêu chí A/B/C
- [05_RCD_V2_METHOD_SPEC.md](05_RCD_V2_METHOD_SPEC.md) — Đặc tả phương pháp RCD v2
- [STAGE2_FREEZE_AND_PREREG_AMENDMENT.md](../../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md) — Đóng băng `M3 RAC(3,18)` (Stage II-E)
- [STAGE2F_REPORT.md](../../results/rcd_overnight/validation_0.05/STAGE2F_REPORT.md) — Kết quả kiểm chứng F3 của RCD-05 (Stage II-F)
