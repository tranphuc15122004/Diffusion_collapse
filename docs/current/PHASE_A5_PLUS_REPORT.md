# Báo cáo Nâng cấp Phase A.5+ (`WS-1` → `WS-3`) & Quyết định Gate 4B

> **Hội nghị mục tiêu:** ACL 2027 Main Conference — Special Theme Track (*Homogenization and Knowledge Collapse in LLMs*)
> **Quyết định Gate 4B:** **KỊCH BẢN A/B — STRONG CONDITIONAL GO** (chính thức khóa [PROBLEM_SCOPE_V3.1.md](PROBLEM_SCOPE_V3.1.md), đủ điều kiện chuyển sang **Phase B**)
> **Dữ liệu kiểm chứng gốc:**
> - **WS-1 (`H1` vs `H2` & `2×2` Factorial trên `37` run `BF16+FP32`):** [ws1_h1_h2_report.json](../../results/phase_a5_plus/ws1_h1_h2_report.json) | [WS1_H1_H2_ANALYSIS.md](../../results/phase_a5_plus/WS1_H1_H2_ANALYSIS.md)
> - **WS-2 (`29` run Modal `A100` mới: `TPP`, `EGI`, `DAEDAL`, `LLaDA Explicit LTR`, `T = L/2` song song & Noise Timing):** [ws2_complete_analysis.json](../../results/phase_a5_plus/ws2_complete_analysis.json) | [WS2_COMPLETE_ANALYSIS.md](../../results/phase_a5_plus/WS2_COMPLETE_ANALYSIS.md) | [ws2_eval.json](../../results/phase_a5_plus/ws2_eval.json)
> - **WS-3 (`5` prompt vi-can thiệp EOS 3 nhánh tại cùng $i^*$, `Tesla T4` `$0`):** [ws3_eos_intervention.json](../../results/phase_a5_plus/ws3_eos_intervention.json) | [WS3_EOS_INTERVENTION.md](../../results/phase_a5_plus/WS3_EOS_INTERVENTION.md)
> **Ghi chú minh bạch nhãn NFE:** Trong bảng WS-2, cột `Mean NFE (Cov+Inf)` là trung bình số forward pass trên cả `10 CovQA` (`T=64` ở chế độ đầy đủ / `32` ở `T=L/2`) và `10 InfChat` (`T=128` đầy đủ / `64` ở `T=L/2`): vì vậy `96.0 = (64+128)/2` cho `T=L`, `48.0 = (32+64)/2` cho `T=L/2`, còn `DAEDAL` là động (`56.5` Dream / `39.6` LLaDA).

---

## 0. Tóm tắt Quyết định: Tại sao Gate 4B là Scenario A/B (Strong Conditional GO)?

Vòng kiểm chứng `Phase A.5+` đã kiểm tra nghiêm ngặt mọi phản biện về lỗi chọn mẫu hậu xử lý (`H1` vs `H2`), cạnh tranh với các paper 2026 (`TPP`, `EGI`, `DAEDAL`, `Explicit LTR` ở `T=L` & `T=L/2`), lịch trình nhiễu vị trí (`H_tilde_pi`), và cơ chế lan truyền EOS 3 nhánh (`55/55` unit tests pass):

1. **Chấp nhận trung thực vai trò `H1` trong `entropy (OFF, OFF)`, đồng thời xác nhận `H2` tồn tại ở các chế độ bảo toàn độ dài (`Semi-AR`, `(ON, OFF) vs (ON, ON)`).**
2. **Không có bất kỳ baseline 2026 hiện có nào đồng thời giải quyết được bài toán:** `TPP`, `EGI`, `DAEDAL` (ICLR'26), `Semi-AR B=32`, `Fixed (ON, ON)`, và `Parallel Explicit LTR (T=L/2)` đều mắc kẹt giữa 3 đỉnh của **Failure Transmutation**: *cắt cụt sớm (`15%–87.5%`)* ↔ *bão hòa độ dài & lặp 4-gram (`5.5%–21.3%`)* ↔ *nén độ đa dạng ngữ nghĩa & độ phủ `CovQA`*.
3. **Nền tảng cơ chế cho Phase B đã lộ rõ:** `High → Low` đánh bại hoàn toàn `Low → High` (đảo ngược thời gian) và `First-Step` (`H_tilde_pi = 0.007`), còn vi-can thiệp 3 nhánh xác nhận 1 quyết định EOS đơn lẻ đẩy vọt $P_{\text{EOS}}$ lân cận lên `+66.8 pp` (`A - C` ở cự ly `1–4`). Khoảng trống trên **`ValidPair Diversity (Clean)`** (`0.014–0.119` so với `AR T=1.0` `0.205–0.210`) chính là mục tiêu định lượng trung tâm của **Phase B**.

---

## 1. WS-1 — Phân tách `H1` vs `H2` & Thống kê `2×2` Factorial Hoàn chỉnh

### 1.1. Tách biến trên Common-Support & ValidPair Diversity

- **Trên `entropy (OFF, OFF)` (`pilot 30q`):** `Clean%` (`Substantive` và `4-gram Repeat < 0.05`) chỉ còn **`19.2%` (`Dream`, `n=6` prompt chung ở `m=4`)** và **`29.6%` (`LLaDA`, `n=8`)**. Trên đúng các prompt đủ điều kiện chung đó, `ValidVS m=4` của `Dream-Inst` (`2.208`) xấp xỉ `Qwen T=1.0` (`2.221`, $p_{\text{holm}}=1.000$), và `LLaDA-Inst` (`1.754`) xấp xỉ `Llama T=0.6` (`1.767`, $p_{\text{holm}}=1.000$). Do đó, **sự sụp đổ thô của `entropy (OFF, OFF)` phần lớn đi qua con đường cắt cụt (`H1`)**.
- **Trên các chế độ ít cắt cụt hơn, `H2` (Direct Semantic Homogenization) vẫn hiện diện rõ:**
  - **`LLaDA Semi-AR B=32` (`pilot 30q`, `Clean%=65.0%`, `n=21` prompt chung ở `m=4`):** vẫn thua xa `Llama T=1.0` trên **`ValidVS m=4` (`1.771` vs `2.080`, $p_{\text{holm}} < 0.0001$)**, **`ValidPair Clean` (`0.041` vs `0.160`, $p_{\text{holm}} < 0.0001$)**, và **`CovQA NormRecall` (`0.167` vs `0.338`, $p_{\text{holm}} < 0.0001$)**.
  - **Tương phản kiểm soát termination sạch nhất `(ON, OFF)` → `(ON, ON)` (`Words ≈ 92–98`, `Trunc ≈ 0%`, `fm4_30`):** bật nhiễu vị trí (`alg_temp=1.0`) kéo `ValidPair Clean` tăng mạnh trên `MaskGIT+`: **`0.036 → 0.119`** trên Dream ($p_{\text{holm}}=0.0120$) và **`0.039 → 0.114`** trên LLaDA ($p_{\text{holm}}=0.0072$); `Prefix W=32` tăng `2.781 → 4.557` (Dream) và `2.725 → 4.223` (LLaDA, đều $p_{\text{holm}}=0.0072$).
  - **Hồi quy OLS độ dài (`uncond_vs_05 ~ log1p(mean_words)`):** chỉ đạt **`R² = 0.048`** (Dream, `n_obs=160`) và **`R² = 0.005`** (LLaDA, `n_obs=140`), xác nhận độ dài đơn thuần không tự giải thích phương sai đa dạng giữa các sampler.

### 1.2. Thống kê Tương tác `2×2` Factorial (`I_AB = Y11 - Y10 - Y01 + Y00`)

- Trên `uncond_vs_05`, ước lượng điểm $I_{AB}$ âm trên cả 4 cặp (`-0.516` đến `-0.946`, $p = 0.0408\text{–}0.4120$), cho thấy hai can thiệp mang tính **bổ trợ (*complementary*)** hơn là siêu cộng tính (*synergistic*).
- Tuy nhiên, trên **`mean_rep4`**, tương tác $I_{AB}$ **âm có lợi trên cả 4 cặp** (`Dream maskgit+: -0.137, p=0.0128`; `Dream entropy: -0.065, p=0.0432`; `LLaDA maskgit+: -0.091, p=0.0248`; `LLaDA entropy: -0.047, p=0.0600`), chứng minh thêm `alg_temp=1.0` thực sự triệt giảm một phần lặp do chặn EOS gây ra — dù chưa xóa hết (`4.6%–9.7%` còn dư).

---

## 2. WS-2a/b — Đối chứng Baselines 2026 ở `T = L` (`TPP`, `EGI`, Faithful `DAEDAL`, `Explicit LTR`)

Toàn bộ kết quả trên `fm4_30` (`10 CovQA + 10 InfChat`, `K=8`, `Native BF16 + FP32`):

### 2.1. Bảng Dream-7B-Instruct (`T = L` / Dynamic `DAEDAL` vs Baselines)

| Chế độ (`Dream-7B-Inst`) | `Uncond VS` | `Clean%` | `ValidPair (Clean)` | `ValidVS m=4 (n)` | `Rep4%` | `ActLen` | `Trunc` | `Macro GeoPPL` | `Mean NFE (Cov+Inf)` | `Cov NormRec / Prec` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `entropy (OFF, OFF)` | `2.719` | `0.200` | `0.045` | `2.527 (2)` | `0.0%` | `19.7` | `0.800` | `17.42` | `96.0` | `0.212 / 0.733` |
| `maskgit_plus (OFF, OFF)` | `2.183` | `0.087` | `0.005` | `2.476 (1)` | `0.0%` | `15.6` | `0.912` | `17.67` | `96.0` | `0.212 / 0.733` |
| `semi_ar_b32` | `2.317` | `0.412` | `0.047` | `1.987 (4)` | `0.0%` | `24.8` | `0.588` | `14.59` | `96.0` | `0.212 / 0.800` |
| **`tpp (OFF, OFF)`** | `2.630` | `0.125` | `0.014` | `2.134 (2)` | `0.0%` | `18.7` | **`0.875`** | `16.62` | `96.0` | `0.212 / 0.765` |
| `tpp + eos35` | `3.677` | `0.562` | `0.066` | `2.179 (6)` | **`20.6%`** | `127.3` | `0.000` | `3.36` | `96.0` | `0.237 / 0.723` |
| **`egi (OFF, OFF)`** | `4.343` | `0.525` | `0.084` | `2.377 (6)` | `0.2%` | `29.4` | **`0.450`** | `18.02` | `96.0` | `0.263 / 0.662` |
| `egi + eos35` | `3.947` | `0.625` | `0.080` | `2.248 (6)` | **`9.7%`** | `126.5` | `0.000` | `4.00` | `96.0` | `0.250 / 0.747` |
| **`daedal` (ICLR'26 port)** | `3.547` | `0.688` | **`0.090`** | `2.148 (7)` | `0.3%` | `79.5` | **`0.312`** | **`8.53`** | **`56.5`** | **`0.212 / 0.817`** |
| `explicit_ltr` (`A3`) | `4.209` | `0.850` | **`0.155`** | `2.523 (9)` | `0.8%` | `88.0` | `0.100` | `5.93` | `96.0` | `0.263 / 0.767` |
| `entropy (ON, ON)` | `4.166` | `0.675` | `0.096` | `2.326 (6)` | `9.7%` | `126.2` | `0.013` | `4.82` | `96.0` | **`0.275`** `/ 0.673` |
| `maskgit+ (ON, ON)` | `4.273` | `0.713` | `0.119` | `2.475 (8)` | `9.6%` | `125.9` | `0.000` | `5.00` | `96.0` | `0.263 / 0.728` |
| `Qwen2.5-7B-Inst (AR T=1.0)` | `3.824` | `1.000` | **`0.205`** | `2.448 (10)` | `0.1%` | — | — | — | — | `0.263 / 0.877` |

### 2.2. Bảng LLaDA-8B-Instruct (`T = L` / Dynamic `DAEDAL` vs Baselines)

| Chế độ (`LLaDA-8B-Inst`) | `Uncond VS` | `Clean%` | `ValidPair (Clean)` | `ValidVS m=4 (n)` | `Rep4%` | `ActLen` | `Trunc` | `Macro GeoPPL` | `Mean NFE (Cov+Inf)` | `Cov NormRec / Prec` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `entropy (OFF, OFF)` | `2.380` | `0.325` | `0.018` | `1.699 (3)` | `0.2%` | `35.8` | `0.675` | `20.38` | `96.0` | `0.237 / 0.775` |
| `maskgit_plus (OFF, OFF)` | `1.813` | `0.300` | `0.013` | `1.511 (3)` | `0.1%` | `32.2` | `0.700` | `23.26` | `96.0` | `0.237 / 0.775` |
| `semi_ar_b32` | `2.318` | `0.562` | `0.033` | `1.713 (6)` | `0.7%` | `65.7` | `0.400` | — | `96.0` | `0.263 / 0.800` |
| **`tpp (OFF, OFF)`** | `2.378` | `0.312` | `0.026` | `1.867 (3)` | `0.2%` | `34.5` | **`0.688`** | `21.02` | `96.0` | `0.250 / 0.825` |
| `tpp + eos35` | `3.504` | `0.637` | `0.079` | `2.076 (6)` | **`10.2%`** | `126.1` | `0.000` | `3.72` | `96.0` | `0.237 / 0.875` |
| **`egi (OFF, OFF)`** | `3.484` | `0.650` | `0.071` | `2.079 (7)` | `0.3%` | `51.3` | **`0.275`** | `11.40` | `96.0` | `0.250 / 0.700` |
| `egi + eos35` | `3.744` | `0.637` | `0.077` | `2.210 (6)` | **`9.4%`** | `125.9` | `0.000` | `3.82` | `96.0` | `0.263 / 0.727` |
| **`daedal` (ICLR'26 port)** | `2.621` | `0.588` | **`0.039`** | `1.762 (6)` | `0.3%` | `65.0` | **`0.400`** | `18.18` | **`39.6`** | **`0.212 / 0.742`** |
| **`explicit_ltr`** | `3.499` | `0.762` | **`0.104`** | `2.278 (8)` | `3.7%` | `81.9` | `0.188` | `6.65` | `96.0` | `0.250 / 0.740` |
| `entropy (ON, ON)` | `3.857` | `0.675` | `0.082` | `2.318 (7)` | `5.7%` | `125.7` | `0.000` | `4.79` | `96.0` | **`0.362`** `/ 0.750` |
| `maskgit+ (ON, ON)` | `3.887` | `0.787` | `0.114` | `2.473 (9)` | `4.6%` | `125.7` | `0.000` | `5.31` | `96.0` | **`0.375`** `/ 0.739` |
| `Llama-3.1-8B-Inst (AR T=1.0)` | `3.832` | `1.000` | **`0.210`** | `2.439 (10)` | `0.1%` | — | — | — | — | `0.475 / 0.759` |

**Kết luận WS-2a/b:**
- **`TPP` đơn thuần hoàn toàn thất bại:** vẫn sụp cắt cụt `87.5% / 68.8%`; thêm `eos35` lại bật lặp `20.6% / 10.2%`.
- **`EGI` mở khóa đáng kể nhưng chưa đủ:** bước 1 high-entropy giảm cắt cụt xuống `45.0% / 27.5%` với gần như `0%` lặp, **nhưng vẫn cắt cụt 1/3 đến gần 1/2 số câu** và không chống nổi lặp khi bật `eos35` (`9.7% / 9.4%`).
- **`DAEDAL` (ICLR'26):** hiệu quả về chi phí NFE (`56.5 / 39.6`) và `Rep4 = 0.3%`, **nhưng vẫn để lại `31.2%–40.0%` cắt cụt**, `ValidPair` chỉ đạt `0.039` trên LLaDA (thua xa `(ON, ON) = 0.114`, $p_{\text{raw}}=0.0160$), và kéo `CovQA NormRecall` xuống đáy (`0.212` trên cả hai mô hình).

---

## 3. WS-2c — Đối chứng Song song `T = L/2` Iso-NFE (`64` InfChat / `32` CovQA, `Mean NFE = 48.0`)

| Mô hình & Sampler (`T = L/2`) | `Uncond VS` | `Clean%` | `ValidPair` | `ValidVS m=4 (n)` | `Rep4%` | `ActLen` | `Trunc` | `Macro GeoPPL` | `Cov NormRec / Prec` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Dream explicit_ltr (T=L/2)`** | `4.690` | `0.613` | `0.096` | `2.627 (8)` | **`12.8%`** | `81.6` | `0.150` | **`21.87`** | `0.263 / 0.767` |
| `Dream entropy (T=L/2)` | `3.011` | `0.163` | `0.022` | `2.590 (2)` | `1.3%` | `21.2` | `0.812` | `21.67` | `0.287 / 0.757` |
| `Dream tpp (T=L/2)` | `2.926` | `0.125` | `0.018` | `2.349 (1)` | `0.1%` | `16.8` | `0.863` | `21.87` | `0.250 / 0.742` |
| `Dream egi (T=L/2)` | `4.650` | `0.525` | `0.081` | `2.553 (6)` | `0.1%` | `28.0` | `0.450` | `25.63` | `0.212 / 0.702` |
| **`Dream (ON, ON) (T=L/2)`** | `4.163` | **`0.700`** | **`0.107`** | `2.381 (7)` | **`9.2%`** | `124.5` | **`0.025`** | `5.38` | **`0.325 / 0.775`** |
| **`LLaDA explicit_ltr (T=L/2)`** | `4.185` | `0.675` | `0.097` | `2.418 (7)` | **`5.1%`** | `80.4` | `0.150` | **`21.29`** | `0.225 / 0.660` |
| `LLaDA entropy (T=L/2)` | `2.879` | `0.412` | `0.029` | `1.863 (5)` | `0.2%` | `46.1` | `0.588` | `24.48` | `0.275 / 0.775` |
| `LLaDA tpp (T=L/2)` | `2.624` | `0.350` | `0.020` | `1.751 (3)` | `0.2%` | `37.4` | `0.650` | `22.02` | `0.275 / 0.775` |
| `LLaDA egi (T=L/2)` | `4.117` | `0.588` | `0.070` | `2.189 (6)` | `0.3%` | `50.0` | `0.325` | `15.92` | `0.250 / 0.617` |
| **`LLaDA (ON, ON) (T=L/2)`** | `3.732` | **`0.700`** | `0.081` | `2.222 (7)` | **`7.3%`** | `126.7` | **`0.000`** | `5.18` | **`0.325 / 0.690`** |

**Điểm chốt bảo vệ Diffusion Decoding ở chế độ Song song (`T = L/2`):**
Ngay khi nén bước giải mã xuống `T = L/2`, **`Explicit LTR` suy giảm mạnh về chất lượng & độ phủ**: lặp 4-gram trên Dream **nhảy vọt 16× (`0.8% → 12.8%`)**, `MacroGeoPPL` trên cả Dream lẫn LLaDA vọt lên **`21.87 / 21.29`**, `ValidPair` trên Dream rơi từ `0.155 → 0.096`, và cắt cụt còn `15.0%`. Trong khi đó, giải mã phi tuần tự `(ON, ON)` tại cùng `T = L/2` **vượt `Explicit LTR` về độ phủ `CovQA` (`0.325` cả 2 mô hình vs `0.263 / 0.225`), xóa cắt cụt (`0%–2.5%` vs `15.0%`), và đạt `Clean% = 70%`** — chỉ còn khuyết tật duy nhất là lặp 4-gram (`7.3%–9.2%`) do bão hòa khung `126` token.

---

## 4. WS-2d — Kiểm chứng Thời điểm Nhiễu (`Noise Timing` có đối chứng $\widetilde{H}_\pi$)

Tất cả chạy với `entropy + eos35` (`T = L`), trong đó `high_to_low`, `low_to_high`, `const05` có cùng `alg_temp` trung bình `= 0.5`:

| Lịch trình (`entropy + eos35`) | Dream `VS` | Dream `ValidPair` | Dream `Rep4%` | Dream $\widetilde{H}_\pi$ | LLaDA `VS` | LLaDA `ValidPair` | LLaDA `ValidVS m=4` | LLaDA `Rep4%` | LLaDA $\widetilde{H}_\pi$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `const00` (`(ON, OFF)`) | `3.682` | `0.076` | `15.6%` | `0.000` | `3.419` | `0.062` | `2.111 (6)` | `10.3%` | `0.000` |
| **`first_step` (`1.0` ở bước 1)** | `3.621` | `0.065` | **`21.3%`** | `0.007` | `3.456` | `0.063` | `2.082 (6)` | `10.4%` | `0.007` |
| `low_to_high` (`0.0 → 1.0`) | `3.790` | `0.068` | `14.8%` | `0.610` | `3.448` | `0.087` | `2.139 (6)` | `9.5%` | `0.605` |
| **`high_to_low` (`1.0 → 0.0`)** | **`4.114`** | `0.081` | `10.0%` | `0.660` | **`3.880`** | **`0.100`** | **`2.404 (8)`** | **`5.5%`** | `0.685` |
| `const05` (`0.5` hằng số) | `4.040` | **`0.096`** | **`7.5%`** | `0.692` | `3.745` | `0.098` | `2.313 (8)` | `8.1%` | `0.712` |
| `const10` (`(ON, ON)`) | `4.166` | `0.096` | `9.7%` | — | `3.857` | `0.082` | `2.318 (7)` | `5.7%` | — |

- **`first_step` sụp đổ hoàn toàn dưới `eos35`** (`Rep4 = 21.3%` Dream, `ValidPair = 0.065`, $p_{\text{holm}}=0.0372$ thua `const05`), chứng minh chỉ mở khóa ngẫu nhiên ở bước 1 là không đủ.
- **`high_to_low` thắng toàn diện đảo ngược thời gian `low_to_high` trên cả 2 mô hình** (`VS: 4.114 vs 3.790` Dream; `3.880 vs 3.448` LLaDA; `Rep4: 10.0% vs 14.8%` Dream; `5.5% vs 9.5%` LLaDA), cung cấp bằng chứng thực nghiệm trực tiếp ủng hộ **khám phá vị trí đa bước ở pha sớm**. Tuy nhiên, vì chặn EOS cố định 35% vẫn ép `ActLen = 123–127`, nên riêng lịch trình annealing **không tự triệt tiêu lặp (`5.5%–10.0%`)** nếu thiếu cơ chế kết thúc thích ứng theo trạng thái.

---

## 5. WS-3 — Vi-can thiệp EOS 3 Nhánh tại Cùng Vị trí $i^*$ (`Dream-7B-Inst`, T4 `$0`)

Tại đúng trạng thái $x_t$ ở bước sớm ($t \le 7$) và đúng cùng vị trí $i^*$: **Nhánh A** (`commit EOS @ i*`), **Nhánh B** (`keep MASK @ i*`), **Nhánh C** (`commit top non-EOS content @ i*`):

| Khoảng cách tiền tố $d = i^* - j$ | Số vị trí `[MASK]` | $\overline{\Delta P}_{\text{EOS}}(A - B)$ | $\overline{\Delta P}_{\text{EOS}}(A - C)$ |
| :--- | :---: | :---: | :---: |
| **`1–4` token trước $i^*$** | `20` | **`+0.4223`** | **`+0.6678`** |
| **`5–16` token trước $i^*$** | `56` | `+0.1926` | `+0.2522` |
| **`17–64` token trước $i^*$** | `100` | `+0.2056` | `+0.2562` |
| `>64` token trước $i^*$ | `97` | `+0.0130` | `+0.0152` |

- **Hệ quả hạ nguồn (`K=4` matched NFE continuation từ A vs C):** chỉ thay đúng **1 quyết định EOS sớm** bằng content token tại cùng vị trí $i^*$, `TruncRate` trên cả 3 prompt mở rộng (`infchat_001`, `017`, `031`) giảm từ **`0.75–1.00 → 0.00`** (`ActLen`: `15.2 → 21.0`, `11.8 → 127.0`, `11.5 → 128.0`) với `Rep4 = 0.000–0.029`, còn prompt ngắn `infchat_032` & `infchat_035` tự kết thúc ngắn gọn ở `ActLen = 15.0`.

---

## 6. Quyết toán Ngân sách Modal Thực tế (Sau toàn bộ Phase A + A.5 + A.5+)

| Tài khoản / Phần cứng | Credits đã tiêu (`modal billing summary`) | Free Credit còn lại | Billed Cost | Ghi chú sẵn sàng cho Phase B & C |
| :--- | :---: | :---: | :---: | :--- |
| **Modal `tdphuc-work`** | `$6.32` | **`~$23.68 / $30`** | **`$0.00`** | Dư cho Phase B & Full `445q` Dream/Qwen |
| **Modal `phuclk30`** | `$8.94` | **`~$21.06 / $30`** | **`$0.00`** | Dư cho Phase B Ablations & GPU Eval |
| **Modal `no1ceboy`** | `$10.93` | **`~$19.07 / $30`** | **`$0.00`** | Dư cho Phase B & Full `445q` LLaDA/Llama |
| **Colab CLI** | `0 units` | **`200.00 units`** | **`$0.00`** | Dự phòng nguyên vẹn |
| **Local `Tesla T4`** | Miễn phí | Miễn phí | **`$0.00`** | Sẵn sàng R1–R2 debug cho Phase B |
