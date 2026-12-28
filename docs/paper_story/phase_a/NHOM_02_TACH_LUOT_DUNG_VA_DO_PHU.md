# Phase A · Nhóm 2 — Tách số lượt đúng khỏi độ phủ trên cùng trọng số (`Same-Weight Yield Loss vs. Hard Concentration`)

## 0. Thẻ phân loại & Gán nhãn (`Dossier Card`)

| Trường | Nội dung |
| :--- | :--- |
| **Mã nhóm** | `PHASE_A · NHÓM 2` |
| **Tên nhóm** | Tách số lượt đúng khỏi độ phủ trên cùng trọng số (`Same-Weight Yield Loss vs. Hard Concentration`) |
| **Nhãn vai trò chính (`Story Role`)** | **`MECHANISM_DIAGNOSIS`** — Bóc tách 2 chế độ suy giảm khác nhau ở cùng trọng số: *mất lượt hợp lệ (`yield loss`)* vs. *cô đặc đáp án (`hard concentration`)* |
| **Nhãn vai trò phụ** | **`CONTROL_GUARDRAIL`** — Loại trừ giả thuyết *"do xui seed"* (`4` chunk độc lập), *"do thiếu ngân sách `K`"* (`K = 8 → 32`), và tách bạch biến nhiễu nhiệt độ/số bước |
| **Mức bằng chứng (`Evidence Grade`)** | `CORE_MAIN_TABLE` *(mạnh nhất ở đối chứng cùng trọng số, `4-chunk zero overlap` trên LLaDA, cân bằng lượt đúng hypergeometric chính xác; lưu ý giới hạn `N = 20` câu `val_unseen`, lệch `steps_ratio` giữa `C00/C11 (T=L/2)` vs `const05 (T=L)` ở `K = 32`, và bản vá chuẩn hóa `TAPS` ở commit `4a7f3c2`)* |
| **Vị trí dự kiến trong paper (`Paper Slot`)** | Section 3 — *Two Distinct Decoding Failure Modes at Fixed Weights: Yield Loss vs. Hard Concentration* |
| **Thẻ phạm vi kỹ thuật (`Scope Tags`)** | `SAME_WEIGHT_DECODER` · `DECODING_REACHABILITY_NOT_KNOWLEDGE_LOSS` · `EQUAL_HIT_RAREFACTION` · `K_SCALING_CEILING` · `MULTI_SEED_ZERO_OVERLAP` · `TWO_FAILURE_MODES` · `MATCHED_TEMP_K32_AUDIT` · `TAPS_SCALE_RECONCILIATION` |
| **Nguồn số liệu gốc** | [nhom_02_supplemental_stats.json](../../../results/phase_b0/nhom_02_supplemental_stats.json) · [B0_CLOSURE_SUMMARY.md](../../../results/phase_b0/B0_CLOSURE_SUMMARY.md) · [b0_closure_summary.json](../../../results/phase_b0/b0_closure_summary.json) · [MATCHED_TEMP_REPORT.md](../../../results/phase_b_matched_temp/MATCHED_TEMP_REPORT.md) · [phase_a_s4_complete.json](../../../results/phase_b0/phase_a_s4_complete.json) · [PHASE_A_FINAL_REPORT.md](../../PHASE_A_FINAL_REPORT.md) |

> **Quy ước bộ nhãn vai trò (`Story Role`) dùng xuyên suốt các nhóm thực nghiệm:**
> `PROBLEM_MOTIVATION` (chứng minh/gợi mở vấn đề) · `MECHANISM_DIAGNOSIS` (bóc tách cơ chế gây lỗi) · `METHOD_DESIGN_INSIGHT` (gợi ý hướng giải quyết / thiết kế thuật toán) · `CONTROL_GUARDRAIL` (loại trừ giả thuyết nhiễu / rào chắn an toàn) · `METHOD_VALIDATION` (kiểm chứng hiệu quả phương pháp).

---

## TL;DR *(Đoạn mô tả ngắn để lắp ghép câu chuyện paper)*

Sau khi Nhóm 1 xác lập khoảng cách độ phủ giữa dLLM và AR nhưng còn trộn yếu tố khác checkpoint, **Nhóm 2 khóa cùng trọng số dLLM** trên `20` câu **CoverageQA `val_unseen`** (kèm đối chiếu đối xứng trên `20` câu **INFINITY-CHAT `val_unseen`** và `24` câu `short_suite`) để bóc tách biểu hiện thực tế của **suy giảm độ phủ đáp án khi giải mã (`decoding-time reachability`)** — nhấn mạnh rằng tri thức vẫn nằm trong trọng số chứ không hề mất đi. Bằng cân bằng lượt đúng chính xác theo từng câu (*exact hypergeometric equal-hit rarefaction*), chỉ số cô đặc cấp câu hỏi (`Top-1 Mode Share`, `Effective Modes`, `NormEntropy`), đường cong `K = 8 → 32` **đã khớp lại nhiệt độ**, và `4` chunk seed độc lập, Nhóm 2 chứng minh tồn tại **2 chế độ suy giảm tách biệt**: (1) **Yield Loss / Early-Stop** — mất lượt dùng được hoặc cắt quá ngắn (xảy ra ngay trên **`Default C00` ở `INFINITY-CHAT`**: `Dream C00` có **`10.0%` rỗng ở `pos 0`**, **`65.0% < 12` từ**; `LLaDA C00` có **`68.1% < 12` từ**; còn ở trường hợp stress-test `Dream C11` dùng `TAPS` chưa chuẩn hóa trên CovQA, `167/640` lượt rỗng nhưng tăng lên `K = 32` vẫn bắt kịp `Dream C00` ở **`30 vs 30`** nhóm); và (2) **Hard Concentration** — `0` output rỗng, số lượt đúng rất cao nhưng bị khóa cứng vào một nhóm đáp án (điển hình **`LLaDA C11`: `10/13 = 76.9%` câu sụp đổ về 1 chế độ ở `K = 8`**, kẹt tại **`22` nhóm ở `K = 32`** so với **`45` nhóm của `LLaDA const05` cùng trọng số** và **`47` nhóm của `Llama-AR @ T=0.6`**, tức ở `T = 0.6` gần như toàn bộ khoảng cách LLaDA–Llama đến từ decoder).

---

## 1. Câu hỏi nghiên cứu & Vị trí trong mạch lập luận

Nhóm 2 trả lời 4 câu hỏi trọng tâm nối tiếp từ Nhóm 1:
1. Ở **cùng trọng số checkpoint dLLM**, chênh lệch số nhóm đáp án đúng giữa các decoder có biến mất sau khi **cân bằng số lượt đúng theo từng câu hỏi** (*equal-hit rarefaction*) không?
2. Trên **từng câu hỏi có nhiều lượt đúng**, các lượt đúng phân bố đều hay **dồn cục vào 1 đáp án phổ biến nhất** (`Top-1 Mode Share`, `single-mode collapse`, `Effective Modes`) — đặc biệt ở nhóm câu rộng `wide_gt15`?
3. Khi **khớp lại đúng nhiệt độ** (`T = 0.6` vs `T = 1.0`) và **tăng gấp 4× ngân sách mẫu (`K = 8 → 32`)**, cấu hình nào bắt kịp được (*yield lag*) và cấu hình nào chạm trần cứng (*hard concentration*), có bền vững qua **`4` chunk seed độc lập** không?
4. Hai chế độ suy giảm này có xuất hiện **đối xứng trên bài toán sinh mở (`INFINITY-CHAT`)** ngay từ bản `Default C00` (không cần `TAPS`) hay không?

**Dòng lịch sử dẫn tới bộ số liệu chuẩn Nhóm 2:** `WS-1` (`CovQA` same-weight spread) → `WS-5` (`val_unseen`, `short_suite`) → `Phase B0 E5 + E8` (`K = 8 → 32`, 4-chunk stability, prompt-matched rarefaction) → **Kiểm toán bổ sung Zero-GPU** ([analyze_phase_a_nhom2.py](../../../scripts/analyze_phase_a_nhom2.py) xuất [nhom_02_supplemental_stats.json](../../../results/phase_b0/nhom_02_supplemental_stats.json)): khớp nhiệt độ `T = 0.6` cho bảng `K = 32`, bổ sung rarefaction cho `C00`, thêm metric cô đặc + phân tầng $G_q$ (`narrow ≤5`, `mid 6–15`, `wide >15`), đối chiếu `INFINITY-CHAT`, và kiểm soát rò rỉ `zero_test_unseen_leakage = True`.

---

## 2. Thiết kế thực nghiệm chi tiết

| Thành phần | Thiết lập |
| :--- | :--- |
| **Checkpoint dLLM (Instruct)** | `Dream-org/Dream-v0-Instruct-7B` · `GSAI-ML/LLaDA-8B-Instruct` *(cố định trọng số trong từng họ)* |
| **Tham chiếu AR (Instruct)** | `Qwen/Qwen2.5-7B-Instruct` · `meta-llama/Llama-3.1-8B-Instruct` (`T ∈ {0.6, 1.0}`, `top-p = 0.95`) |
| **Các decoder cùng trọng số** | `C00` (Default `maskgit_plus`), `C10` (`+EOSER`), `C11` (`EOSER + TAPS`, lưu ý chưa chuẩn hóa `sigma` trên Dream — xem §4), `DAEDAL` (adaptive budget), `ON+ON` (`T=L/2`), `const05` (`T=L`, triệt tiêu `<eos>` cứng) |
| **Dữ liệu & Ranh giới split** | `20` câu **CoverageQA `val_unseen`** (`3` `narrow_le5`, `3` `mid_6_15`, `14` `wide_gt15`) + `20` câu **INFINITY-CHAT `val_unseen`** + `24` câu **`short_suite`**; đã xác minh **`0` ID trùng `test_unseen`** (`zero_test_unseen_leakage = True`) |
| **Ngân sách & Precision** | Native `BF16` (`A100`), `K = 8` (`160` lượt/cấu hình) cho bảng chính; `K = 32` (`640` lượt, tách thành `4 × 8` chunk độc lập) cho đường cong scaling & độ ổn định seed |
| **Phép đo chính** | `Empty`, `Hits`, `Distinct Groups`, `NormRecall@8` · **Exact Hypergeometric Equal-Hit Rarefaction** (`10.000` paired sign-flip permutations + Holm-Bonferroni theo họ; `5.000` bootstrap CI) · **Top-1 Mode Share**, tỷ lệ **1-mode collapse** ($U_q = 1$ khi $h_q \ge 2$), **Effective Modes** ($\exp H_q$), **Normalized Entropy** ($H_q / \ln\min(h_q, G_q)$) · `InfChat` (`Empty%`, `Short<12w`, `SymClean%`, `CondDissim`, `SymValidPair`, `Rep4%`, `GeoPPL`) & `ShortComp` |

> **Công khai sai lệch thiết lập lịch sử (quan trọng khi đọc §3.4):** Trong gói chạy cũ `b0_e58`, toàn bộ `5` run dLLM chạy ở **`T = 0.6`**, trong khi `Qwen-AR` / `Llama-AR` của `b0_e58` chạy ở **`T = 1.0`**. Audit Zero-GPU này ghép lại **đúng nhiệt độ `T = 0.6`** bằng các run AR `K = 32` có sẵn từ `phase_b_matched_temp`. Đồng thời lưu ý thêm sai lệch **số bước (`steps_ratio`)**: `C00/C10/C11` ở `K = 32` chạy `T = L/2` (`steps_ratio = 0.5`, `32` bước trên CovQA), còn `llada_const05_k32` chạy `T = L` (`64` bước) — cách khóa sạch hoàn toàn sai lệch này nằm ở **§7 (Ưu tiên 1)**.

---

## 3. Kết quả định lượng chi tiết

### 3.1 `K = 8` cùng trọng số trên CoverageQA `val_unseen` (`T = 0.6`, `160` lượt/cấu hình)

| Cấu hình | Budget | `Empty / 160` | `Hits / 160` | `Distinct Groups` | `NR@8` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Dream C00` *(Default)* | `T=L/2` / `T=L` | 0 / 0 | 94 / 97 | **25 / 24** | 0.167 / 0.160 |
| `Dream C10` *(+EOSER)* | `T=L/2` / `T=L` | 0 / 0 | 105 / 103 | **22 / 22** | 0.148 / 0.148 |
| `Dream C11` *(E+T, chưa scale)* | `T=L/2` / `T=L` | **41 / 50** | 69 / 67 | **18 / 15** | 0.123 / 0.104 |
| `Dream ON+ON` *(cùng trọng số)* | `T=L/2` | 0 | 92 | **34** | 0.223 |
| `Dream DAEDAL` *(cùng trọng số)* | adaptive | 0 | 107 | **34** | 0.223 |
| `Dream const05` *(cùng trọng số)* | `T=L` | 0 | 96 | **33** | 0.227 |
| `Qwen2.5-7B-Inst AR` *(ref)* | `T=0.6` / `T=1.0` | 0 / 0 | 106 / 105 | **22 / 32** | 0.148 / 0.210 |
| `LLaDA C00` *(Default)* | `T=L/2` / `T=L` | 0 / 0 | 99 / 102 | **22 / 23** | 0.158 / 0.154 |
| `LLaDA C10` *(+EOSER)* | `T=L/2` / `T=L` | 0 / 0 | 81 / 97 | **17 / 18** | 0.117 / 0.123 |
| `LLaDA C11` *(E+T)* | `T=L/2` / `T=L` | **0 / 0** | **84 / 97** | **17 / 17** | 0.117 / 0.117 |
| `LLaDA ON+ON` *(cùng trọng số)* | `T=L/2` | 0 | 89 | **27** | 0.179 |
| `LLaDA DAEDAL` *(cùng trọng số)* | adaptive | 0 | 102 | **24** | 0.160 |
| `LLaDA const05` *(cùng trọng số)* | `T=L` | 0 | 96 | **28** | 0.185 |
| `Llama-3.1-8B-Inst AR` *(ref)* | `T=0.6` / `T=1.0` | 0 / 0 | 92 / 85 | **32 / 43** | 0.210 / 0.279 |

### 3.2 Cân bằng lượt đúng theo từng câu (*Exact Hypergeometric Equal-Hit Rarefaction*, `K = 8`)

Tất cả cặp `Family A` (cùng trọng số, khớp `T = 0.6` và cùng budget bước ở từng dòng tương ứng) và `Family B` (khớp `T = 0.6` với AR) trích nguyên văn từ [nhom_02_supplemental_stats.json](../../../results/phase_b0/nhom_02_supplemental_stats.json).

**Họ A — Cùng trọng số dLLM (`T = 0.6`, 10 tương phản):**

| Tương phản (`A vs B`) | Thiết lập | Matched hits (`n_info/20`) | Nhóm kỳ vọng (`A vs B`) | Mean prompt diff `[95% CI]` | `p_raw` | `p_holm` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LLaDA C00 vs const05` | `T=L` | 92 (`13`) | 22.00 vs 26.00 | `-0.200 [-0.600, +0.150]` | 0.5004 | 1.0000 |
| `LLaDA C10 vs const05` | `T=L` | 89 (`13`) | 18.00 vs 26.00 | `-0.400 [-0.800, -0.100]` | 0.0647 | 0.5777 |
| **`LLaDA C11 vs const05`** | `T=L` | 89 (`13`) | **17.00 vs 26.00** | **`-0.450 [-0.800, -0.150]`** | **0.0350** | 0.3500 |
| `LLaDA C00 vs ON+ON` | `T=L/2` | 84 (`13`) | 20.75 vs 25.71 | `-0.248 [-0.707, +0.179]` | 0.3536 | 1.0000 |
| `LLaDA C11 vs C00` | `T=L/2` | 79 (`12`) | 16.00 vs 20.00 | `-0.200 [-0.600, +0.050]` | 0.4996 | 1.0000 |
| `Dream C00 vs const05` | `T=L` | 82 (`12`) | 22.05 vs 25.67 | `-0.181 [-0.635, +0.217]` | 0.5003 | 1.0000 |
| `Dream C10 vs const05` | `T=L` | 88 (`13`) | 20.55 vs 27.00 | `-0.322 [-0.685, -0.036]` | 0.0642 | 0.5777 |
| `Dream C00 vs ON+ON` | `T=L/2` | 83 (`12`) | 23.00 vs 29.74 | `-0.337 [-0.832, +0.017]` | 0.2458 | 1.0000 |
| `Dream C00 vs DAEDAL` | `T=0.6` *(adaptive)* | 93 (`13`) | 25.00 vs 29.93 | `-0.246 [-0.568, +0.017]` | 0.2532 | 1.0000 |
| **`Dream C11 vs C00`** | `T=L/2` | 61 (`10`) | **16.00 vs 15.07** | **`+0.046 [-0.152, +0.261]`** | **0.7498** | 1.0000 |

- **Đọc đúng kết quả Họ A:** Mọi cặp so `C00 / C10 / C11` với trần cùng trọng số (`const05 / ON+ON / DAEDAL`) đều **cùng chiều âm (`-0.181` đến `-0.450` nhóm/câu)** — kể cả **`C00` mặc định chưa bật EOSER/TAPS**. Riêng `Dream C11 vs C00` có diff gần `0` (`+0.046`, `p = 0.7498`), chứng minh sự tụt nhóm của `Dream C11` thuần túy do mất lượt hợp lệ (*yield loss*). Ngược lại, vì chỉ có **`N = 20` (`n_info = 10–13`)** và hiệu chỉnh Holm cho `10` phép thử, **chưa cặp nào đạt `p_holm < 0.05`** (`0.35–1.00`) — đây là bằng chứng định lượng trực tiếp cho **Ưu tiên 2 ở §7** (mở rộng lên `50` câu).

**Họ B — Khớp nhiệt độ `T = 0.6` vs. AR Instruct (`5` tương phản) & Tham chiếu chéo nhiệt độ lịch sử (`T = 1.0`):**

| Tương phản (`A vs B`) | Matched hits (`n_info/20`) | Nhóm kỳ vọng (`A vs B`) | Mean prompt diff `[95% CI]` | `p_raw` | `p_holm` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LLaDA C00 (T=L/2) vs Llama-AR T=0.6` | 79 (`12`) | 19.79 vs 25.00 | `-0.261 [-0.861, +0.389]` | 0.5674 | 1.0000 |
| `LLaDA C11 (T=L/2) vs Llama-AR T=0.6` | 68 (`11`) | 15.97 vs 22.39 | `-0.321 [-0.724, +0.029]` | 0.1835 | 0.9174 |
| **`LLaDA const05 (T=L) vs Llama-AR T=0.6`** | 81 (`12`) | **26.38 vs 26.00** | **`+0.019 [-0.412, +0.450]`** | **1.0000** | 1.0000 |
| `Dream C00 (T=L/2) vs Qwen-AR T=0.6` | 90 (`13`) | 23.75 vs 20.61 | `+0.157 [-0.180, +0.564]` | 0.5036 | 1.0000 |
| `Dream const05 (T=L) vs Qwen-AR T=0.6` | 89 (`13`) | 28.00 vs 21.02 | `+0.349 [-0.151, +0.899]` | 0.2621 | 1.0000 |
| *Tham chiếu lịch sử (khác T): `LLaDA C11 T=L @0.6 vs Llama-AR @1.0`* | 71 (`12`) | 16.98 vs 34.00 | `-0.851 [-1.553, -0.300]` | 0.0087 | — |
| *Tham chiếu lịch sử (khác T): `Dream C11 T=L/2 @0.6 vs Qwen-AR @1.0`* | 57 (`11`) | 17.25 vs 20.20 | `-0.148 [-0.371, +0.059]` | 0.2097 | — |

*(Đối chiếu chéo với [b0_closure_summary.json](../../../results/phase_b0/b0_closure_summary.json): số nhóm kỳ vọng khớp tới 2 chữ số thập phân; `p_raw` chênh ≤ 0.006 do `analyze_b0_closure.py` hiện dùng `n_perm = 10.000` thay vì `5.000` cũ.)*

### 3.3 Định lượng độ tập trung ở cấp từng câu hỏi & phân tầng $G_q$

Tính trên các câu có `≥ 2` lượt đúng (`n_hits_ge2`), và xem riêng nhóm **`wide_gt15` (`14/20` câu `val_unseen`)**:

**Tại `K = 8`:**

| Cấu hình | `n ≥ 2` | `Top-1 Share [95% CI]` | `1-mode collapse` | `Eff. Modes` ($\exp H$) | `NormEnt` | `wide_gt15` (`hits / grp / top1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dream C00 (T=L/2, @0.6)` | 13 | 0.802 `[0.658, 0.937]` | 7/13 (`53.8%`) | 1.65 | 0.234 | 70 / 18 / 0.818 |
| `Dream C10 (T=L/2, @0.6)` | 13 | 0.913 `[0.817, 0.990]` | 9/13 (`69.2%`) | 1.36 | 0.106 | 80 / 15 / 0.938 |
| `Dream C11 (T=L/2, @0.6)` | 11 | 0.898 `[0.773, 1.000]` | 8/11 (`72.7%`) | 1.30 | 0.176 | 50 / 14 / 0.859 |
| `Dream DAEDAL (@0.6)` | 15 | 0.771 `[0.640, 0.889]` | 6/15 (`40.0%`) | 1.99 | 0.293 | 83 / **27** / 0.755 |
| `Dream const05 (T=L, @0.6)` | 14 | 0.814 `[0.684, 0.932]` | 8/14 (`57.1%`) | 1.79 | 0.222 | 71 / 24 / 0.816 |
| `Qwen-AR (@0.6 / @1.0)` | 14 / 15 | 0.885 / 0.798 | 57.1% / 33.3% | 1.39 / 1.73 | 0.134 / 0.285 | 18 / 26 nhóm |
| `LLaDA C00 (T=L/2, @0.6)` | 14 | 0.884 `[0.777, 0.973]` | 9/14 (`64.3%`) | 1.45 | 0.135 | 68 / 17 / 0.819 |
| `LLaDA C10 (T=L/2, @0.6)` | 12 | 0.893 `[0.787, 0.979]` | 8/12 (`66.7%`) | 1.30 | 0.103 | 49 / 12 / 0.855 |
| `LLaDA C11 (T=L/2, @0.6)` | 12 | 0.903 `[0.796, 1.000]` | **9/12 (`75.0%`)** | 1.26 | 0.088 | 52 / 13 / 0.855 |
| **`LLaDA C11 (T=L, @0.6)`** | 13 | **0.913 `[0.817, 1.000]`** | **10/13 (`76.9%`)** | **1.23** | **0.077** | 65 / 13 / 0.875 |
| `LLaDA DAEDAL (@0.6)` | 14 | 0.870 `[0.756, 0.964]` | 9/14 (`64.3%`) | 1.49 | 0.151 | 71 / 19 / 0.832 |
| `LLaDA const05 (T=L, @0.6)` | 14 | 0.848 `[0.741, 0.946]` | 7/14 (`50.0%`) | 1.65 | 0.181 | 65 / **23** / 0.825 |
| `Llama-AR (@0.6 / @1.0)` | 15 / 15 | 0.732 / **0.610** | 53.3% / **26.7%** | 1.97 / **2.65** | 0.312 / **0.507** | 28 / **39** nhóm |

**Tại `K = 32` (`640` lượt, độ tập trung kéo dài đến hết ngân sách):**
- `LLaDA C11 (T=L/2, @0.6)`: `top1 = 0.896`, `1-mode = 8/14 (57.1%)`, `eff = 1.29`, `NormEnt = 0.068`, `wide_14 = 17` nhóm (`w_top1 = 0.858`).
- `LLaDA C00 (T=L/2, @0.6)`: `top1 = 0.883`, `1-mode = 10/16 (62.5%)`, `eff = 1.46`, `NormEnt = 0.085`, `wide_14 = 21` nhóm.
- **`LLaDA const05 (T=L, @0.6)`**: `top1 = 0.837`, `1-mode = 7/17 (41.2%)`, `eff = 1.83`, `NormEnt = 0.150`, **`wide_14 = 37` nhóm** *(sát `Llama-AR @0.6`: `39` nhóm)*.
- `Dream C00` vs `Dream C11` (`T=L/2, @0.6`): `wide_14 = 22` vs **`23`** nhóm (`eff = 1.57` vs **`1.80`**), xác nhận khi đủ lượt không rỗng, `Dream C11` thoát khỏi tụt nhóm và thậm chí có `NormEnt` cao hơn `C00` (`0.278 vs 0.117`).
- `Llama-AR @1.0` (`K = 32`): `top1 = 0.560`, `1-mode = 3/18 (16.7%)`, `eff = 3.67`, `NormEnt = 0.409`, **`wide_14 = 75` nhóm**.

### 3.4 Mở rộng `K = 8 → 32` **đã khớp nhiệt độ** & độ ổn định `4` chunk seed

**Bảng A — Khớp nhiệt độ `T = 0.6` (`CovQA val_unseen`):**

| Cấu hình | `steps` | `Empty/640` (`c0/160`) | `Hits/640` | `4 chunk K=8 [min,max]` | `K=8` (avg) | `K=16` | `K=24` | **`K=32`** | `Δ(8→32)` (`+mỗi 8 lượt`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dream C00` | `T=L/2` | 0 (0) | 380 | `[25, 23, 23, 22]` `[22, 25]` | 22.82 | 26.53 | 28.73 | **30** | `+7.18` (`+2.39`) |
| `Dream C10` *(từ Card 1)* | `T=L/2` | — | 416 | `[22, 22, 24, 20]` `[20, 24]` | 21.52 | 25.17 | 27.52 | **29** | `+7.48` (`+2.49`) |
| **`Dream C11`** | `T=L/2` | **167 (41)**\* | 262 | `[18, 15, 20, 13]` `[13, 20]` | 16.05 | 21.57 | 25.98 | **30** | **`+13.95` (`+4.65`)** |
| `Qwen-AR @0.6` | AR | 0 (0) | 429 | `[22, 20, 22, 20]` `[20, 22]` | 21.09 | 23.20 | 24.67 | **26** | `+4.91` (`+1.64`) |
| `LLaDA C00` | `T=L/2` | 0 (0) | 405 | `[22, 22, 23, 19]` `[19, 23]` | 21.95 | 25.43 | 27.08 | **28** | `+6.05` (`+2.02`) |
| `LLaDA C10` *(từ Card 1)* | `T=L/2` | — | 328 | `[17, 19, 16, 16]` `[16, 19]` | 17.41 | 19.56 | 20.90 | **22** | `+4.59` (`+1.53`) |
| **`LLaDA C11`** | `T=L/2` | **0 (0)** | 338 | **`[17, 20, 16, 15]` `[15, 20]`** | 17.48 | 19.58 | 20.92 | **22** | **`+4.52` (`+1.51`)** |
| **`LLaDA const05`** | **`T=L`** | 0 (0) | 382 | **`[28, 30, 27, 29]` `[27, 30]`** | 28.81 | 36.94 | 41.45 | **45** | **`+16.19` (`+5.40`)** |
| `Llama-AR @0.6` | AR | 0 (0) | 369 | **`[32, 32, 34, 29]` `[29, 34]`** | 30.86 | 38.55 | 43.53 | **47** | `+16.14` (`+5.38`) |

*\*Đính chính provenance: Trong `B0_CLOSURE_SUMMARY.md`, con số `167` nằm dưới nhãn cột `Empty/160` của dòng `b0_e58_dream_c11_k32` thực chất là tổng số lượt rỗng trên toàn bộ **`640` lượt (`26.1%`)**; số lượt rỗng của chunk đầu (`160` lượt) là `41` (`25.6%`).*

**Bảng B — Nhiệt độ `T = 1.0` (`CovQA val_unseen`, chưa có `C00` và `const05` — xem §7):**

| Cấu hình | `steps` | `Empty/640` | `Hits/640` | `4 chunk K=8 [min,max]` | `K=8` (avg) | `K=16` | `K=24` | **`K=32`** | `Δ(8→32)` (`+mỗi 8 lượt`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dream C10 @1.0` | `T=L/2` | 0 | 378 | `[22, 23, 23, 25]` `[22, 25]` | 22.48 | 26.55 | 29.08 | **31** | `+8.52` (`+2.84`) |
| `Qwen-AR @1.0` | AR | 0 | 407 | `[32, 27, 32, 29]` `[27, 32]` | 31.45 | 39.45 | 44.86 | **49** | `+17.55` (`+5.85`) |
| `LLaDA C10 @1.0` | `T=L/2` | 0 | 396 | `[23, 28, 20, 22]` `[20, 28]` | 23.89 | 29.85 | 33.89 | **37** | `+13.11` (`+4.37`) |
| `Llama-AR @1.0` | AR | 0 | 368 | `[43, 49, 52, 43]` `[43, 52]` | 45.69 | 64.65 | 77.02 | **86** | `+40.31` (`+13.44`) |

- **Phát hiện quan trọng từ việc khớp lại nhiệt độ:** Ở `T = 0.6`, **`LLaDA const05` (`45`, `+5.40/8`) gần bắt kịp hoàn toàn `Llama-AR T=0.6` (`47`, `+5.38/8`)**, trong khi `LLaDA C11/C10` kẹt cứng ở **`22`** (`+1.51/8`, **zero overlap** qua cả 4 chunk: `[15, 20]` vs `[27, 30]` vs `[29, 34]`). Trên Dream, ở `T = 0.6`, `C00 (30)` và `C10 (29)` **không thua** `Qwen-AR T=0.6 (26)` — khoảng cách Dream–Qwen chỉ mở to ở **`T = 1.0` (`31 vs 49`)**.

### 3.5 Đối xứng 2 chế độ lỗi trên bài toán sinh mở (`INFINITY-CHAT val_unseen`, `K = 8`) & `short_suite`

| Cấu hình | Temp (`steps`) | `Empty%` | `Short<12w` | `SymClean%` | `CondDissim` (`n`) | `SymValidPair` | `Rep4%` | `GeoPPL` | `ShortComp` (`24q`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Dream C00` *(Default)*** | 0.6 (`T=L/2`) | **10.0%** | **65.0%** | 0.806 | **0.103** (`16`) | 0.082 | 0.0067 | 39.85 | 0.917 |
| `Dream C10` *(+EOSER)* | 0.6 (`T=L/2`) | 0.0% | 30.6% | 0.800 | 0.136 (`19`) | 0.100 | **0.0643** | 12.58 | 0.875 |
| `Dream C11` *(E+T)* | 0.6 (`T=L/2`) | 0.0% | 43.8% | 0.787 | 0.210 (`19`) | 0.139 | **0.0701** | 14.14 | **0.604** |
| `Dream DAEDAL` | 0.6 *(adapt)* | **12.5%** | 45.0% | 0.769 | 0.106 (`17`) | 0.074 | 0.0169 | 15.96 | 0.911 |
| `Dream const05` | 0.6 (`T=L`) | 0.0% | 3.1% | 0.700 | 0.178 (`19`) | 0.076 | **0.0698** | 5.02 | **0.141** |
| `Qwen-AR @0.6 / @1.0` | 0.6 / 1.0 | 0.0 / 0.0% | — / 15.0% | 0.994 / 0.988 | — / 0.153 | 0.118 / 0.149 | 0.0017 / 0.0017 | 9.02 / 9.62 | 1.000 / 0.995 |
| **`LLaDA C00` *(Default)*** | 0.6 (`T=L/2`) | 0.0% | **68.1%** | 0.787 | **0.097** (`18`) | 0.062 | 0.0007 | 42.98 | 1.000 |
| `LLaDA C10` *(+EOSER)* | 0.6 (`T=L/2`) | 0.0% | 21.3% | 0.844 | 0.122 (`19`) | 0.096 | **0.0217** | 9.99 | 0.917 |
| `LLaDA C11` *(E+T)* | 0.6 (`T=L/2`) | 0.0% | 22.5% | 0.838 | 0.122 (`19`) | 0.096 | **0.0271** | 9.93 | 0.865 |
| `LLaDA DAEDAL` | 0.6 *(adapt)* | 0.0% | 35.0% | 0.787 | 0.125 (`17`) | 0.090 | 0.0122 | 15.44 | 0.974 |
| `LLaDA const05` | 0.6 (`T=L`) | 0.0% | 0.0% | 0.656 | 0.145 (`19`) | 0.051 | **0.0512** | 4.56 | **0.005** |
| `Llama-AR @0.6 / @1.0` | 0.6 / 1.0 | 0.0 / 0.0% | — / 8.1% | 0.950 / 0.981 | — / 0.181 | 0.151 / 0.178 | 0.0087 / 0.0054 | 5.93 / 6.77 | 0.859 / 0.865 |

---

## 4. Lưu ý đồng nhất luận điểm với bản vá `TAPS` (commit `4a7f3c2`)

Trong Phase C (`commit 4a7f3c2`), nhóm phát hiện độ lệch chuẩn embedding đầu vào của **`Dream-v0-Instruct-7B` (`0.01143`) nhỏ hơn `10.8×`** so với `LLaDA-8B-Instruct` (`0.12331`). Khi `TAPS` trong Phase A dùng `sigma` tuyệt đối chưa chuẩn hóa, nhiễu đầu vào phá prompt và gây ra lỗi rỗng cực đoan trên `Dream C01/C11` (`41–96/160` lượt rỗng trên CovQA); sau khi chuẩn hóa `sigma` ở `4a7f3c2`, `official_taps` trên Dream **hết lỗi rỗng 100%** (`DEV Clean 0.000 → 0.750`, `Cov R@8 0.00% → 6.27%`).

**Quy tắc định vị bắt buộc khi viết paper để không tự mâu thuẫn:**
- **Failure Mode 1 (*Yield Loss / Early-Stop*):** Neo chính vào **`Default C00` (không có `TAPS`)** trên `INFINITY-CHAT` (`Dream C00: 10.0%` rỗng tại `pos 0`, `65.0% < 12` từ; `Dream DAEDAL: 12.5%` rỗng; `LLaDA C00: 68.1% < 12` từ). Trường hợp `Dream C11` với `TAPS` chưa chuẩn hóa trên CovQA chỉ trình bày như **stress-test minh họa độ nhạy biên dừng `pos 0`** (khi bị mất lượt thì tăng `K = 32` vẫn bắt kịp `C00`: `30 vs 30`).
- **Failure Mode 2 (*Hard Concentration / Reachability Bottleneck*):** Neo vào **`LLaDA C00 / C10 / C11` vs. `const05`** và **`Dream C00` vs. `DAEDAL / const05`** trên `CoverageQA` — nơi `0/160` rỗng, số lượt đúng cao, nhưng vẫn dồn vào `1` đáp án và bị kẹt trần dù tăng `K` lên `32`.

---

## 5. Tổng hợp Insight & Tag chi tiết

| Tag kỹ thuật | Vai trò paper | Kết luận ngắn gọn | Mức bằng chứng |
| :--- | :--- | :--- | :--- |
| `DECODING_REACHABILITY_NOT_KNOWLEDGE_LOSS` · `SAME_WEIGHT_DECODER` | `MECHANISM_DIAGNOSIS` | Ở cùng trọng số `LLaDA`, đổi decoder từ `C11/C10` sang `const05` mở `22 → 45` nhóm (`K=32 @ T=0.6`), chứng minh tri thức vẫn nằm trong trọng số nhưng bị decoder chặn. | Rất mạnh (`zero overlap` 4 chunk; lưu ý `steps_ratio` khác nhau ở `K=32`). |
| `MATCHED_TEMP_K32_AUDIT` | `CONTROL_GUARDRAIL` | Khi khớp nhiệt độ `T = 0.6`, `LLaDA const05 (45)` gần bắt kịp `Llama-AR (47)` và `Dream C00 (30)` không thua `Qwen-AR (26)`; khoảng cách Dream–Qwen chỉ mở ở `T = 1.0` (`31 vs 49`). | Định lượng trực tiếp trên `K = 32` (còn thiếu `C00/const05 @ 1.0`). |
| `TWO_FAILURE_MODES` | `MECHANISM_DIAGNOSIS` | Tách rõ **Yield Loss** (`Default C00` trên `InfChat`; `Dream C11` stress-test trên CovQA bắt kịp `C00` ở `K=32`) vs. **Hard Concentration** (`LLaDA C11`: `76.9%` 1-mode collapse @ `K=8`, `22` nhóm @ `K=32`). | Mạnh về mô tả & đối chiếu hai họ; cần thêm `N=50` để `p_holm < 0.05`. |
| `MULTI_SEED_ZERO_OVERLAP` | `CONTROL_GUARDRAIL` | Qua `4` chunk `K = 8` độc lập, `LLaDA C11 [15, 20]` không chồng lấp với `const05 [27, 30]` hay `Llama-AR @0.6 [29, 34]`. | Rất mạnh (`0` overlap qua 4 chunk). |
| `CONCENTRATION_STRATA_WIDE` | `MECHANISM_DIAGNOSIS` | Chênh lệch ở `K = 32` dồn chủ yếu vào `14` câu `wide_gt15` (`LLaDA C11: 17`, `C00: 21`, `const05: 37`, `Llama-AR @0.6: 39`, `@1.0: 75`). | Xác nhận trực tiếp từ phân tầng $G_q$. |
| `EOSER_CONST05_GUARDRAIL_COST` | `CONTROL_GUARDRAIL` | `const05` mở trần độ phủ tối đa trên CovQA nhưng phá nát `short_suite` (`0.005` LLaDA, `0.141` Dream) và tăng `Rep4%` (`0.051–0.070`). | Xác nhận rõ ràng trên `24q` `short_suite` & `20q` `InfChat`. |

---

## 6. Phạm vi kết luận, giới hạn & Problem bàn giao sang Nhóm tiếp theo

- **Khẳng định được:** Trên cùng trọng số `LLaDA-8B-Instruct` và `Dream-v0-Instruct-7B`, độ phủ đáp án bị giới hạn ở thời điểm giải mã (`reachability`, không phải mất tri thức); hai chế độ lỗi (**Yield Loss** và **Hard Concentration**) có biểu hiện khác hẳn nhau khi cân bằng lượt đúng và mở rộng `K = 8 → 32`, và kết quả không do nhiễu seed ngẫu nhiên (`4` chunk không chồng lấp).
- **Chưa khẳng định được (giới hạn trung thực):**
  1. Cỡ mẫu **`N = 20` câu `val_unseen`** (`n_info = 10–13` trong rarefaction) khiến các tương phản `Family A` cùng chiều âm nhưng chưa vượt `p_holm < 0.05`.
  2. Ở `K = 32 @ T = 0.6`, `LLaDA const05` chạy `T = L` (`64` bước) trong khi `C00/C10/C11` chạy `T = L/2` (`32` bước); `T = 1.0` thiếu `C00` và `const05`.
  3. Mới kiểm chứng trên 2 kiến trúc full-sequence dLLM (`Dream`, `LLaDA`), chưa mở rộng sang block-diffusion (`SDAR`, `LLaDA2.0-mini`).
- **Problem bàn giao cho các nhóm tiếp theo trong Phase A:**
  - *Nhóm 3 (Can thiệp trực tiếp `<eos>`):* Vì sao `pos 0` sinh `<eos>` sớm (`Dream C00 InfChat`, `Dream TAPS`), và cấm `<eos>` có khôi phục độ phủ hay chỉ cứu tính khả dụng?
  - *Nhóm 4 (Ma trận decoder & đánh đổi):* `const05` mở `45` nhóm nhưng phá `short_suite` (`0.005`) và tăng `Rep4%` — đâu là ranh giới giữa chống dừng sớm và giữ tuân thủ độ dài?
  - *Nhóm 5 (Thứ tự chọn vị trí token):* Khi `0` output rỗng như `LLaDA C00/C11`, tại sao vẫn có `64%–77%` câu sụp đổ về 1 chế độ? Cơ chế xếp hạng vị trí và chọn token đóng vai trò gì?

---

## 7. Đề xuất bổ sung thực nghiệm (GPU) để khóa kín Nhóm 2

Các mục 0-GPU (khớp nhiệt độ `T = 0.6` cho `K = 32`, rarefaction cho `C00`, `Top-1 Share / Eff. Modes / NormEntropy`, phân tầng $G_q$, đối chiếu `INFINITY-CHAT`, và đồng nhất commit `4a7f3c2`) **đã hoàn tất** trong tài liệu này. Để Nhóm 2 kín kẽ tuyệt đối trước phản biện ACL, đề xuất `3` gói GPU theo thứ tự ưu tiên:

| Ưu tiên | Gói thực nghiệm GPU | Thiết lập cụ thể | Lỗ hổng đóng được | Chi phí ước tính |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Ma trận `K = 32` khớp đồng thời cả `T` và `steps`** | ~`6` run trên `val_unseen` (`20q`, `K = 32`, `T = L`): `LLaDA C00 (T=L, @0.6)`, `Dream C00 (T=L, @0.6)`, `Dream const05/DAEDAL (@0.6)`, `LLaDA C00 (T=L, @1.0)`, `Dream C00 (T=L, @1.0)`, `LLaDA const05 (T=L, @1.0)` | Khóa sạch biến nhiễu `steps_ratio` (`T=L/2` vs `T=L`) và lấp ô trống trần cùng trọng số trên `Dream` và ở `T = 1.0` | Rất nhẹ (~6 run `20q × K=32` trên 3090/B200) |
| **2** | **Mở rộng cỡ mẫu chẩn đoán lên `50q` (không lộ `test_unseen`)** | Gộp `dev_touched (30q) + val_unseen (20q) = 50q` cho bộ lõi (`C00`, `C10`, `const05`, `AR`) trên cả `Dream` & `LLaDA` *(giữ `0/95` rò rỉ `test_unseen`)* | Tăng `n_info` từ `10–13` lên `~25–35` câu, thu hẹp CI và đưa các tương phản `Family A` qua ngưỡng `p_holm < 0.05` | Vừa phải (tận dụng được `20q` đã có, chỉ chạy thêm `30q` `dev_touched`) |
| **3** | **Khái quát hóa ngoài full-sequence dLLM** | Chạy `K = 8 → 32` / equal-hit rarefaction cùng trọng số (`Det` vs `PL/stochastic`) trên **`SDAR`** và **`LLaDA2.0-mini`** | Xác định 2 failure modes là hiện tượng riêng của full-sequence dLLM hay xuất hiện cả ở block-diffusion *(có thể gộp với Nhóm 5)* | Nhẹ (tận dụng pipeline sẵn trong `phase_b_block_open_val` / `stage2_phase2d`) |
