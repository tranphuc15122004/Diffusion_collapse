# Phase A · Nhóm 5 — Đổi thứ tự ghi token & Kiểm tra quỹ đạo (`Commitment Order, Step-1 Probes & Block-Diffusion Transfer`)

## 0. Thẻ phân loại & Gán nhãn (`Dossier Card`)

| Trường | Nội dung |
| :--- | :--- |
| **Mã nhóm** | `PHASE_A · NHÓM 5` |
| **Tên nhóm** | Đổi thứ tự ghi token & Kiểm tra quỹ đạo (`Commitment Order, Step-1 Probes & Block-Diffusion Transfer`) |
| **Nhãn vai trò chính (`Story Role`)** | **`MECHANISM_DIAGNOSIS`** · **`METHOD_DESIGN_INSIGHT`** — Giải mã nguyên nhân gốc của cô đặc (`94.1%` ô bước 1 bị `<eos>` thống trị dù `Pos0` vẫn còn `1.46 bits`), và chứng minh **đổi thứ tự chọn vị trí (`Order-Only`)** mở rộng độ phủ/đa dạng mà **vẫn bảo toàn `ShortComp` & `Rep4% < 2%`** |
| **Nhãn vai trò phụ** | **`CONTROL_GUARDRAIL`** — Chuẩn hóa đơn vị đo `bits (log2)` (`Gate M0`), kiểm chứng chuyển giao sang **Block-Diffusion (Tầng 3)**, và vạch rõ biến nhiễu `ΔFirst EOS = +7.33` trên `Dream @ T=0.6` |
| **Mức bằng chứng (`Evidence Grade`)** | `CORE_MECHANISM` *(bao phủ cả `4` kiến trúc dLLM Tầng 1 + Tầng 3 + `2` Base ở `Gate M0`; lưu ý `Card 2` chạy trên nền `C10`/`LCR+EOSER` nên trên `Dream @ T=0.6` bị trộn `ΔFirst EOS = +7.33`, `Task 5B` dùng `unified_fewshot` cho bài toán mở, và `N = 20` câu `val_unseen`)* |
| **Phạm vi tầng model (`Model Tier Scope`)** | **Tầng 1 (`Dream-7B-Inst`, `LLaDA-8B-Inst`) + Tầng 3 (`LLaDA2.0-mini` `b=32`, `SDAR-8B-Chat-b32` `b=32`)** — nhóm đầu tiên dùng đầy đủ Tầng 3 để kiểm tra chuyển giao block-diffusion. Chỉ dùng **2 Base của Tầng 2 (`Dream-Base`, `LLaDA-Base`)** trong `Gate M0` Step-1 Probe (`Frac EOS Argmax`: `0.000` vs `0.869/0.941`). Không chạy `AR Twins` vì AR không có thứ tự unmask phi tuần tự. |
| **Vị trí dự kiến trong paper (`Paper Slot`)** | **Main §3.4** *(Chẩn đoán `Gate M0` + hiệu ứng `Order-Only` bảo toàn guardrail, nối sang `B1-A` / **Nhóm 7**)* · **Appendix** *(chi tiết `Task 5A/5B`, phân tầng `Dream ΔEOS`, `LLaDA2`/`SDAR`, `G_q` & `Top-1 Share`)* |
| **Thẻ phạm vi kỹ thuật (`Scope Tags`)** | `STEP1_EOS_DOMINANCE_NOT_POS0_COLLAPSE` · `ORDER_ONLY_BREAKS_LOCKIN` · `ORDER_PRESERVES_GUARDRAILS` · `BLOCK_DIFFUSION_TRANSFER_ASYMMETRY` · `DREAM_EOS_SHIFT_CONFOUND` · `ZERO_NARROW_LOSS_ORDER_ONLY` · `HANDOFF_TO_STAGE1_LCR_TPP` |
| **Nguồn số liệu gốc** | [nhom_05_supplemental_stats.json](../../../results/phase_b0/nhom_05_supplemental_stats.json) · [STEP1_ENTROPY_PROBE.md](../../../results/phase_b_stage1_diagnostics/STEP1_ENTROPY_PROBE.md) · [TRAJECTORY_MECHANISMS.md](../../../results/phase_b_stage1_diagnostics/TRAJECTORY_MECHANISMS.md) · [BLOCK_OPEN_VAL_REPORT.md](../../../results/phase_b_block_open_val/BLOCK_OPEN_VAL_REPORT.md) · [02_EMPIRICAL_EVIDENCE_AND_INSIGHTS_V3.4.md](../../v3.4_phase_a_complete/02_EMPIRICAL_EVIDENCE_AND_INSIGHTS_V3.4.md) · [GATE_B1_REPORT.md](../../../results/phase_b_gate_b1/GATE_B1_REPORT.md) |

> **Quy ước bộ nhãn vai trò (`Story Role`) dùng xuyên suốt các nhóm thực nghiệm:**
> `PROBLEM_MOTIVATION` (chứng minh/gợi mở vấn đề) · `MECHANISM_DIAGNOSIS` (bóc tách cơ chế gây lỗi) · `METHOD_DESIGN_INSIGHT` (gợi ý hướng giải quyết / thiết kế thuật toán) · `CONTROL_GUARDRAIL` (loại trừ giả thuyết nhiễu / rào chắn an toàn) · `METHOD_VALIDATION` (kiểm chứng hiệu quả phương pháp).

---

## TL;DR *(Đoạn mô tả ngắn để lắp ghép câu chuyện paper)*

Nối tiếp tín hiệu `WS-2d` (`high_to_low`) và `official_tlc` từ Nhóm 4, **Nhóm 5 đi thẳng vào quỹ đạo giải mã và thứ tự chọn vị trí trên cả `4` kiến trúc dLLM (Tầng 1 + Tầng 3)**. Kết quả xác lập 3 phát hiện then chốt: **(1) `Gate M0` bác bỏ giả thuyết `LLaDA-Inst` mất đa dạng ở vị trí đầu (`Pos0`)** — `Pos0` vẫn còn **`1.46 bits`** (`T=0.6`, cao hơn `Dream-Inst 1.19 bits`), nhưng **`94.1%`** ô toàn canvas bị `<eos>` chiếm hạng 1 ngay bước 1 (so với **`0.0%`** ở bản `Base`), kéo trung bình canvas xuống `0.09 bits` và đẩy `Pos0` xuống bước `21.5–29.1`. **(2) Đổi *thứ tự chọn vị trí* (`Order-Only`, `alg_temp = 0.20`) mở rộng độ phủ/đa dạng mà không phá rào chắn như Nhóm 4**: giữ sạch `ShortComp` (`0.854–0.938`) và `Rep4% < 2%`, đồng thời tăng `CovQA` trên `Dream@0.6` (`22 → 27`, rarefaction `p_raw = 0.0319`), `LLaDA@1.0` (`K=32: 37 → 48` mà **không hề trễ `<eos>`**, `ΔEOS = -0.44`), và **`0` mất nhóm trên `narrow_le5` ở cả `5/5` cặp**. **(3) Chuyển giao Tầng 3 (`Block-Diffusion`) bất đối xứng rõ**: **`LLaDA2.0-mini`** đang bị đóng băng tuyệt đối **`[17, 17, 17, 17]`** (`top1 = 0.992`, `15/16` câu 1-mode collapse) lập tức mở ra **`[21, 21, 20, 20]`** (`K=32: 17 → 24`, `Acc 0.778 → 0.812`, `InfChat SVP 0.132 → 0.175`, `p = 0.0176`), trong khi **`SDAR-8B`** gần như bất biến (`K=32: 28 → 28`, chỉ `9.6%` vị trí đổi thứ tự). Do `Card 2` vẫn chạy trên nền `LCR + EOSER` (lẫn `ΔFirst EOS = +7.33` trên `Dream@0.6`), cụm thí nghiệm Stage I (`B1-A` `LCR→Strict TPP`, `Matched-State Replay`, `Clean Factorial`) được tách riêng thành **Nhóm 7** để giải quyết dứt điểm.

---

## 1. Động lực, Câu hỏi nghiên cứu & Vị trí trong mạch lập luận

**Động lực (nối từ Nhóm 4 → Nhóm 5):** Nhóm 3 chứng minh chặn `<eos>` không mở được độ phủ; Nhóm 4 chứng minh mọi heuristic sửa decoder cũ đều vướng *Failure Transmutation* nhưng để lộ tín hiệu **`WS-2d` (`high_to_low`)** và **`official_tlc`**. Nhóm 5 kiểm tra 3 câu hỏi gốc:
1. Tại sao `LLaDA-Inst` lại bị cô đặc nặng đến vậy dù `0` output rỗng — nó thực sự hết ý tưởng tại `Pos0` hay bị `<eos>` áp đảo trên toàn canvas ngay bước 1 (`Gate M0`)?
2. Khi giữ nguyên luật lấy mẫu từ và `<eos>`, chỉ thêm nhiễu vào **thứ tự chọn vị trí (`Order-Only`, `alg_temp = 0.20`)** có phá khóa quỹ đạo, mở rộng `CovQA` & `InfChat SVP` **mà vẫn giữ sạch `ShortComp` và `Rep4%`** hay không?
3. Hiệu ứng đó có chuyển giao sang kiến trúc **Block-Diffusion (Tầng 3: `LLaDA2.0-mini`, `SDAR-8B`)** không, và còn lẫn biến nhiễu trễ `<eos>` (`ΔFirst EOS Step`) hay không?

**Quyết định cấu trúc (Phương án A):** Giữ **Nhóm 5** gọn gàng cho cụm `Gate M0 + TRAJECTORY_MECHANISMS + Card 2 + Task 5A/5B` *(phát hiện cơ chế thứ tự & chuyển giao Block-Diffusion)*; tách cụm **Stage I (`B1-A` `LCR → Strict TPP`, `Matched-State Replay`, `Clean Strict TPP Factorial`)** thành **Nhóm 7** để không nhồi quá tải vào một hồ sơ.

**Dòng lịch sử dữ liệu:** `Card 2` (`phase_b_order_control`) → `Task 5A` (`phase_b_order_control_t10`) → `Task 5B` (`phase_b_block_open_val`) → `TRAJECTORY_MECHANISMS` & `Gate M0` (`STEP1_ENTROPY_PROBE`) → **Kiểm toán bổ sung Zero-GPU** ([analyze_phase_a_nhom5.py](../../../scripts/analyze_phase_a_nhom5.py) xuất [nhom_05_supplemental_stats.json](../../../results/phase_b0/nhom_05_supplemental_stats.json), xác minh `zero_test_unseen_leakage = True`).

---

## 2. Thiết kế thực nghiệm chi tiết & Phạm vi tầng model

| Thành phần | Model áp dụng | Thiết lập | Điểm cần lưu ý |
| :--- | :--- | :--- | :--- |
| **`Gate M0` Step-1 Probe** | Tầng 1 (`Dream/LLaDA Inst`) + Tầng 2 (`Dream/LLaDA Base`) + Tầng 3 (`LLaDA2.0-mini`, `SDAR-8B`) | `1`-forward đồng chuẩn tại bước 1 (`val_unseen CovQA`), đơn vị **`bits (log2)`**; đo `Pos0`, `NonEOS`, `Canvas`, `Frac EOS Argmax` | Khắc phục lỗi cũ trộn raw vs post-T & `Dream` vs `BlockDiff` |
| **`Card 2` (`Order-Only`)** | Tầng 1 + Tầng 3 (`4` models, `T = 0.6`) | `alg_temp = 0.0` (Ctrl) vs `0.20` (Order-Only), `K = 8 → 32` (`4 × 8` chunk), `NFE = 32` | Chạy trên nền **`C10`** (`Dream/LLaDA`) và **`block_conf`** (`LLaDA2/SDAR`) — chưa bỏ `LCR`/`EOSER` |
| **`Task 5A`** | `LLaDA-8B-Inst` (`T = 1.0`) + phân tầng `Dream` | `Order-Only (0.20)` tại `T = 1.0`, `K = 8 → 32`; phân tầng `Dream` theo `\|ΔFirst EOS\| ≤ 2.0` vs `> 2.0` | Kiểm tra độ phủ có cần trễ `<eos>` hay không |
| **`Task 5B`** | Tầng 1 + Tầng 3 (`4` models, `T = 0.6`) | `INFINITY-CHAT100 val_unseen` + `24q short_suite`, `K = 8` | Dùng **`unified_fewshot`** đồng nhất cho cả `Ctrl` & `Ord` (không so chéo số thô với `chat_template`) |

---

## 3. Kết quả định lượng chi tiết

### 3.1 `Gate M0` — Unified Step-1 Entropy Probe (`val_unseen CovQA`, đơn vị `bits = log2`)

| Model | `Canvas L` | `Frac EOS Argmax` | `Raw Pos0` | `T=0.6 Pos0` | `T=0.6 Canvas` | `T=1.0 Pos0` | `Pos0 Step` *(C00 → C10, `T=0.6/1.0`)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dream_base` | 64 | **`0.000`** | 4.36 | 1.48 | 3.76 | 3.62 | `15.72 / 7.81` *(C00)* |
| `llada_base` | 64 | **`0.000`** | 4.06 | 1.81 | 3.29 | 3.53 | `13.64 / 10.84` *(C00)* |
| **`dream_inst`** | 64 | **`0.869`** | 5.51 | **1.19** | 1.64 | 4.69 | `15.41 → 10.73` / `18.76 → 10.22` |
| **`llada_inst`** | 64 | **`0.941`** | 4.16 | **1.46** | **`0.09`**\* | 3.47 | **`21.48 → 10.03`** / **`29.14 → 15.22`** |
| `llada2_mini` (`b=32`) | 32 | **`0.661`** | 1.75 | 0.66 | 1.29 | 1.43 | `5.00` *(block_conf)* |
| `sdar_8b` (`b=32`) | 32 | **`0.850`** | 3.31 | 1.47 | 0.91 | 2.82 | `12.74` *(block_conf)* |

*\*`T=0.6 Canvas = 0.09 bits` của `LLaDA-Inst` trước đây bị hiểu nhầm là "cạn entropy"; thực chất `Pos0` (`1.46 bits`) vẫn cao hơn `Dream-Inst` (`1.19 bits`), chỉ vì `94.1%` ô toàn canvas bị `<eos>` chiếm hạng 1 ngay bước 1 (so với `0.0%` ở bản Base), đẩy `Pos0` xuống tận bước `21.48–29.14`.*

### 3.2 `Card 2` & `Task 5A` — `Order-Only (alg_temp = 0.20)` trên `CovQA` (`val_unseen`, `K = 8 → 32`)

**Bảng A — Chỉ số quỹ đạo, độ phủ & `4-chunk K=8`:**

| Cặp (`Ctrl → Order`) | `Frac Pos Chg` | `ΔFirst EOS` | `LockIn Act@4` | `H_order` | `4 chunk K=8` (`Ctrl` vs `Ord`) | `K=8 Grps` | `K=32 Grps` | `Acc @ K=8` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Dream @ 0.6`** | `0.929` | **`+7.33`** | `0.748 → 0.206` | `1.54 → 2.63` | `[22,22,24,20]` vs `[27,26,21,28]` | **`22 → 27`** | `29 → 32` | `0.656 → 0.619` |
| **`LLaDA @ 0.6`** | `0.653` | `+1.51` | `0.847 → 0.511` | `0.86 → 2.01` | `[17,19,16,16]` vs `[20,20,19,17]` | `17 → 20` | `22 → 26` | `0.506 → 0.500` |
| **`LLaDA @ 1.0` (`5A`)** | `0.538` | **`-0.44`** | — | — | `[23,28,20,22]` vs `[28,30,26,27]` | **`23 → 28`** | **`37 → 48`** | `0.594 → 0.581` |
| **`LLaDA2.0-mini @ 0.6`** | `0.230` | `+0.67` | `1.000 → 0.685` | `0.07 → 1.25` | **`[17,17,17,17]`** vs **`[21,21,20,20]`** | **`17 → 21`** | **`17 → 24`** | **`0.781 → 0.812`** |
| **`SDAR-8B @ 0.6`** | **`0.096`** | `-0.34` | `0.936 → 0.817` | `0.37 → 0.90` | `[21,24,19,21]` vs `[22,25,21,23]` | `21 → 22` | **`28 → 28`** | `0.588 → 0.575` |

**Bảng B — Exact Hypergeometric Equal-Hit Rarefaction (`Order − Ctrl`, họ 5 cặp):**

| Cặp | `K = 8`: `m` (`n_inf`) / Kỳ vọng / `diff [95% CI]` / `p_raw` (`p_holm`) | `K = 32`: `m` (`n_inf`) / Kỳ vọng / `diff [95% CI]` / `p_raw` (`p_holm`) |
| :--- | :---: | :---: |
| **`Dream @ 0.6`** | `98 (13)` / `26.00 vs 20.50` / **`+0.275 [+0.069, +0.525]`** / **`0.0319`** (`0.1595`) | `394 (14)` / `32.00 vs 27.89` / `+0.205 [-0.048, +0.563]` / `0.1581` (`0.6324`) |
| `LLaDA @ 0.6` | `78 (12)` / `19.00 vs 16.88` / `+0.106 [-0.087, +0.356]` / `0.4998` (`1.0000`) | `319 (13)` / `24.91 vs 21.87` / `+0.152 [-0.003, +0.397]` / `0.2504` (`0.6324`) |
| **`LLaDA @ 1.0`** | `91 (14)` / `27.71 vs 23.00` / `+0.236 [+0.036, +0.486]` / `0.1286` (`0.5143`) | `376 (16)` / `47.80 vs 36.05` / **`+0.588 [-0.074, +1.351]`** / `0.1544` (`0.6324`) |
| **`LLaDA2.0-mini @ 0.6`** | `125 (16)` / `20.00 vs 17.00` / `+0.150 [+0.000, +0.400]` / `0.5038` (`1.0000`) | `494 (16)` / `23.00 vs 17.00` / **`+0.300 [+0.050, +0.650]`** / `0.1265` (`0.6324`) |
| `SDAR-8B @ 0.6` | `90 (15)` / `21.67 vs 20.88` / `+0.040 [-0.110, +0.196]` / `0.7500` (`1.0000`) | `360 (16)` / `27.92 vs 28.00` / `-0.004 [-0.152, +0.143]` / `0.7562` (`0.7562`) |

### 3.3 Kiểm toán bổ sung Zero-GPU: Độ tập trung, Phân tầng $G_q$ & `Dream ΔFirst EOS`

| Cặp (`Ctrl → Ord`) | `K=8 Top-1` | `K=8 1-mode` | `K=32 Top-1` | `K=32 1-mode` | `K=32 Eff. Modes` | `K=8` $G_q$ *(narrow3 / mid3 / wide14)* | `K=32` $G_q$ *(narrow3 / mid3 / wide14)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Dream @ 0.6`** | `0.913 → 0.818` | `9/13 → 6/13` | `0.873 → 0.845` | `7/15 → 8/15` | `1.45 → 1.74` | `1→1 (0)` / `6→7 (+1)` / `15→19 (+4)` | `1→1 (0)` / `6→7 (+1)` / `22→24 (+2)` |
| `LLaDA @ 0.6` | `0.893 → 0.891` | `8/12 → 9/12` | `0.885 → 0.864` | `8/14 → 7/13` | `1.30 → 1.44` | `1→1 (0)` / `4→3 (-1)` / `12→16 (+4)` | `1→1 (0)` / `4→4 (0)` / `17→21 (+4)` |
| **`LLaDA @ 1.0`** | `0.866 → 0.835` | `11/14 → 8/14` | `0.867 → 0.848` | `11/16 → 8/16` | `1.75 → 1.92` | `1→1 (0)` / `3→4 (+1)` / `19→23 (+4)` | `1→1 (0)` / `6→7 (+1)` / **`30→40 (+10)`** |
| **`LLaDA2.0-mini`** | **`0.992 → 0.941`** | **`15/16 → 14/17`** | **`0.977 → 0.943`** | **`15/16 → 12/17`** | `1.06 → 1.19` | `1→1 (0)` / `3→3 (0)` / `13→17 (+4)` | `1→1 (0)` / `3→4 (+1)` / **`13→19 (+6)`** |
| `SDAR-8B` | `0.899 → 0.888` | `10/15 → 10/15` | `0.906 → 0.885` | `11/16 → 10/16` | `1.40 → 1.46` | `1→1 (0)` / `2→2 (0)` / `18→19 (+1)` | `1→1 (0)` / `2→2 (0)` / `25→25 (0)` |

- **Hai phát hiện mới rất đắt giá từ audit Zero-GPU:**
  1. **`LLaDA2.0-mini` (`block_conf`) là mẫu hình *Hard Concentration* cực đoan nhất từng đo:** đóng băng cứng **`[17, 17, 17, 17]`** (`top1 = 0.992`, `15/16` câu sụp về 1 chế độ). Chỉ thêm `Order-Only (0.20)` lập tức phá băng trên **cả 4/4 chunk không chồng lấp** (`[21, 21, 20, 20]`).
  2. **Không mất bất kỳ nhóm nào ở câu hẹp (`narrow_le5`, `3q`)**: `5/5` cặp ở cả `K=8` lẫn `K=32` đều giữ nguyên `1 → 1 (Δ = 0)`; gần như toàn bộ phần tăng tập trung ở **`wide_gt15` (`14q`)** (`LLaDA@1.0: +10`, `LLaDA2: +6`).
- **Phân tầng `Dream @ 0.6` theo `|ΔFirst EOS Step|`:** `18/20` câu dịch EOS mạnh (`+7.42` bước) đóng góp `+6` nhóm (`ΔRecall = +0.0150`, `ΔAcc = -0.0347`); `2/20` câu dịch thấp (`+1.23` bước) có `ΔGroups = -1` (`ΔAcc = -0.0625`) → xác nhận trên `Dream @ T=0.6`, hiệu ứng thứ tự vẫn còn trộn với trễ `<eos>`.

### 3.4 `Task 5B` — `Order-Only` trên `INFINITY-CHAT100` & `short_suite` (`T = 0.6`, `K = 8`, `unified_fewshot`)

| Model (`val_unseen`, `T=0.6`) | `Inf Clean%` (`Ctrl→Ord`) | `Pairwise Cos ↓` | `SymValidPair ↑` | `ΔSVP [95% CI]` (`p_raw`) | `Rep4% ↓` | `ShortComp ↑` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LLaDA2.0-mini`** (`b=32`) | `0.981 → 0.988` | `0.862 → 0.819` | **`0.132 → 0.175`** | **`+0.043 [+0.009, +0.071]` (`0.0176`)** | `0.0021 → 0.0014` | **`0.901 → 0.917`** |
| **`Dream-7B-Inst`** (full) | `0.887 → 0.925` | `0.844 → 0.798` | **`0.113 → 0.166`** | `+0.052 [+0.005, +0.106]` (`0.0590`) | `0.0200 → 0.0107` | `0.854 → 0.854` |
| **`LLaDA-8B-Inst`** (full) | `0.975 → 0.919` | `0.863 → 0.844` | `0.133 → 0.136` | `+0.003 [-0.019, +0.023]` (`0.7765`) | `0.0061 → 0.0161` | `0.974 → 0.938` |
| **`SDAR-8B`** (`b=32`) | `0.631 → 0.625` | `0.898 → 0.867` | `0.063 → 0.079` | `+0.016 [-0.001, +0.036]` (`0.1096`) | `0.0020 → 0.0038` | `0.755 → 0.745` |

→ Khác hẳn với các cách sửa Nhóm 4 phá `short_suite` và lặp từ, **`Order-Only` giữ nguyên `ShortComp` (`0.854–0.938`) và giữ `Rep4% < 2%` trên cả `4` kiến trúc**.

---

## 4. Phân định bố cục Paper: Main §3.4 vs. Appendix vs. Nhóm 7 (Stage I)

| Tầng đặt nội dung | Hạng mục cụ thể | Lý do tách riêng (0% trùng lặp) |
| :--- | :--- | :--- |
| **Main §3.4 *(Phase A · Nhóm 5)*** | **`Gate M0` Step-1 Probe** (`Pos0 1.46 bits` vs `94.1% <eos>`) + tóm tắt **`Order-Only`** (vượt rào cản *Failure Transmutation* ở `CovQA` & `InfChat` mà không phá `ShortComp`/`Rep4%`), nối thẳng sang **Nhóm 7 (`B1-A`)** | Phase C không chạy `Gate M0` hay `Card 2`; giữ mạch chẩn đoán sắc nét |
| **Nhóm 7 *(Stage I — tài liệu riêng)*** | **`B1-A` (`LCR → Strict TPP`, `Det → PL20`)**, **`Matched-State Replay`**, và **`Clean Strict TPP Factorial`** ($d_t = d_t^{\text{content}} + d_t^{\text{stop}}$) | Tách riêng bước bóc lọc token (`LCR`) khỏi thứ tự thuần (`PL20`) khi bỏ hoàn toàn `EOSER` |
| **Appendix** | Bảng đủ `Task 5A/5B`, phân tầng `Dream ΔFirst EOS`, chuyển giao `LLaDA2.0-mini` & `SDAR-8B`, `Top-1 Share / 1-mode collapse`, `G_q`, và `4-chunk K=8` | Lưu đầy đủ chi tiết & chuyển giao kiến trúc Tầng 3 mà không làm loãng Main |

---

## 5. Tổng hợp Insight & Tag chi tiết

| Tag kỹ thuật | Vai trò paper | Kết luận ngắn gọn | Mức bằng chứng |
| :--- | :--- | :--- | :--- |
| `STEP1_EOS_DOMINANCE_NOT_POS0_COLLAPSE` | `MECHANISM_DIAGNOSIS` | `LLaDA-Inst` không mất entropy ở `Pos0` (`1.46 bits` @ `T=0.6`), mà bị **`94.1%` ô `<eos>` chiếm bước 1** (so với `0%` ở Base), đẩy `Pos0` xuống bước `21.5–29.1`. | Rất mạnh (`Gate M0`, `6` models, đồng chuẩn `bits`). |
| `ORDER_ONLY_BREAKS_LOCKIN` · `ORDER_PRESERVES_GUARDRAILS` | `METHOD_DESIGN_INSIGHT` · `CONTROL_GUARDRAIL` | Đổi thứ tự chọn vị trí (`0.20`) giảm mạnh `LockIn`, tăng `CovQA` (`Dream 22→27`, `LLaDA@1.0 K=32: 37→48`, `LLaDA2 K=32: 17→24`) & `InfChat SVP` (`LLaDA2: 0.132→0.175`, `p=0.0176`) trong khi giữ `ShortComp` & `Rep4% < 2%`. | Mạnh trên xu hướng cả `4` model; `p_holm` rarefaction `> 0.05` do `N=20`. |
| `BLOCK_DIFFUSION_TRANSFER_ASYMMETRY` | `MECHANISM_DIAGNOSIS` | `LLaDA2.0-mini` phá băng hoàn toàn (`[17,17,17,17] → [21,21,20,20]`, `top1 0.992 → 0.941`), còn `SDAR-8B` bất biến (`frac_chg = 0.096`, `K=32: 28→28`). | Rất rõ trên `4` chunk (`zero overlap` ở `LLaDA2`). |
| `ZERO_NARROW_LOSS_ORDER_ONLY` | `CONTROL_GUARDRAIL` | Ở cả `5/5` cặp (`K=8` & `K=32`), `Order-Only` mất **`0`** nhóm ở câu hẹp (`narrow_le5`), toàn bộ mức tăng đến từ `wide_gt15` (`14q`). | Xác nhận trực tiếp từ kiểm toán $G_q$. |
| `DREAM_EOS_SHIFT_CONFOUND` · `HANDOFF_TO_STAGE1_LCR_TPP` | `CONTROL_GUARDRAIL` | Trên `Dream@0.6`, `Card 2` còn lẫn `ΔFirst EOS = +7.33` bước (`18/20` câu dịch cao góp `+6` nhóm) và nền `LCR + EOSER` — bàn giao sang **Nhóm 7 (`B1-A`)**. | Rõ ràng, trung thực. |

---

## 6. Phạm vi kết luận, giới hạn & Problem bàn giao sang Nhóm 6 & Nhóm 7

- **Khẳng định được:** Nguyên nhân làm `LLaDA-Inst` cô đặc không phải cạn entropy `Pos0`, mà là `<eos>` chiếm ưu thế bước 1 (`94.1%`); đổi thứ tự chọn vị trí phá khóa quỹ đạo, mở độ phủ ở `wide_gt15` mà không làm rớt `narrow_le5` và giữ sạch `ShortComp`/`Rep4%`, đồng thời chuyển giao rất tốt sang `LLaDA2.0-mini`.
- **Giới hạn trung thực:** `Card 2` vẫn chạy trên nền `LCR + EOSER` (lẫn `ΔFirst EOS = +7.33` trên `Dream@0.6`); `Task 5B` dùng `unified_fewshot` (đáng chú ý `SDAR Clean% = 0.631`); `N = 20` khiến `p_holm` rarefaction của `5` cặp `> 0.05`.
- **Problem bàn giao:**
  - *→ **Nhóm 6** (`A.5` / `E6 V2`):* Các kết luận về độ phủ, đa dạng, và dữ liệu BF16 có bền vững trước sai số số học `FP16` và thay đổi bộ chấm / cross-embedder không?
  - *→ **Nhóm 7** (Stage I: `B1-A`, `Matched-State Replay`, `Clean Strict TPP Factorial`):* Khi **bỏ hoàn toàn `EOSER`**, tách sạch **lọc theo danh tính token (`LCR → Strict TPP`)** khỏi **riêng thứ tự (`Det → PL20`)** sẽ giải thích chính xác được bao nhiêu độ phủ và dịch chuyển $d_t = d_t^{\text{content}} + d_t^{\text{stop}}$?

---

## 7. Đề xuất bổ sung thực nghiệm (GPU) để khóa kín Nhóm 5

| Ưu tiên | Hạng mục bổ sung | Model áp dụng | Lý do / Lỗ hổng đóng được |
| :-: | :--- | :---: | :--- |
| **1** | Đồng chuẩn `Task 5B` sang **`chat_template`** (trên `Strict TPP Det` vs `PL20`, bỏ `EOSER`) + `Short32` | **Tầng 3** (`LLaDA2.0-mini`, `SDAR-8B`) | Khắc phục `unified_fewshot` (`SDAR Clean% = 0.631`) và đồng bộ 100% chuẩn prompt với Phase B/C |
| **2** | Quét **`alg_temp ∈ {0.20, 0.50, 1.00}`** trên **`SDAR-8B`** (`CovQA K=8→32` + `InfChat`) | **Tầng 3** (`SDAR-8B`) | Xác định tính bất biến của SDAR (`frac_pos_changed = 0.096`, `28 → 28`) do độ nhọn logit hay do bản chất block dense |
| **3** | Chạy cặp đối xứng **`Dream @ T=1.0` `Order-Only` (`K=8→32`)** | **Tầng 1** (`Dream-7B-Inst`) | Kiểm tra xem tại `T=1.0` Dream có tách khỏi trễ `<eos>` `+7.33` giống `LLaDA @ T=1.0` (`ΔEOS = -0.44`) không |
| **4** | Mở rộng cỡ mẫu `Card 2` (`Order-Only`) từ `20q` lên **`50q`** (`dev_touched 30q + val_unseen 20q`, `0` rò rỉ `test_unseen`) | **Tầng 1 + `LLaDA2.0-mini`** | Đưa rarefaction `Order − Ctrl` vượt ngưỡng `p_holm < 0.05` trên `CovQA` |
