# Phase A · Nhóm 3 — Can thiệp trực tiếp vào token kết thúc (`Direct Causal EOS Interventions`)

## 0. Thẻ phân loại & Gán nhãn (`Dossier Card`)

| Trường | Nội dung |
| :--- | :--- |
| **Mã nhóm** | `PHASE_A · NHÓM 3` |
| **Tên nhóm** | Can thiệp trực tiếp vào token kết thúc (`Direct Causal EOS Interventions`) |
| **Nhãn vai trò chính (`Story Role`)** | **`MECHANISM_DIAGNOSIS`** — Chứng minh nhân quả cơ chế lan truyền `<eos>` hai chiều (*bidirectional EOS contagion*) gây cắt cụt độ dài, tách rõ khỏi nguyên nhân cô đặc đáp án |
| **Nhãn vai trò phụ** | **`METHOD_DESIGN_INSIGHT`** · **`CONTROL_GUARDRAIL`** — Loại bỏ hướng thiết kế *"chỉ chặn `<eos>` / cấm `pos 0` là giải được độ phủ"*, và khoanh vùng đúng phạm vi của `E3` (`TAPS` chưa chuẩn hóa) |
| **Mức bằng chứng (`Evidence Grade`)** | `CORE_MECHANISM` *(can thiệp nhân quả tại cùng trạng thái $z_t$ ở `Native BF16`; ghi nhận thẳng 3 giới hạn kỹ thuật cần đóng bằng bổ sung GPU ở §7: `WS-3` chạy trên `entropy` policy thay vì `maskgit_plus`, tỷ lệ điểm fork biên phải `right-edge` cao ở `Dream CovQA` & `LLaDA InfChat`, và thiếu rollout cho `Branch B`)* |
| **Phạm vi tầng model (`Model Tier Scope`)** | **Chỉ dùng Tầng 1 (`Dream-v0-Instruct-7B`, `LLaDA-8B-Instruct`).** Không chạy **Tầng 2** (`AR` không có canvas hai chiều để có lan truyền `<eos>`; `Base CovQA` chỉ có `n = 1` sự kiện `<eos>` sớm). Không bắt buộc **Tầng 3** (`block-diffusion` giới hạn lan truyền trong từng block `b = 32`, lệch mục tiêu full-canvas). |
| **Vị trí dự kiến trong paper (`Paper Slot`)** | Section 3.2 — *Causal EOS Contagion Explains Early Truncation, Not Coverage Collapse* |
| **Thẻ phạm vi kỹ thuật (`Scope Tags`)** | `EARLY_EOS_UNIVERSAL_INCIDENCE` · `CAUSAL_BIDIRECTIONAL_EOS_CONTAGION` · `EOS_BLOCKING_NO_COVERAGE_GAIN` · `POS0_VETO_USABILITY_ONLY` · `TAPS_POS0_SENSITIVITY_STRESS_TEST` · `SINGLE_TIER_MODEL_SCOPE` |
| **Nguồn số liệu gốc** | [nhom_03_supplemental_stats.json](../../../results/phase_b0/nhom_03_supplemental_stats.json) · [WS3_DREAM_BF16.md](../../../results/phase_a5_ws5/ws5_ws3_bf16/WS3_DREAM_BF16.md) · [WS3_LLADA_BF16.md](../../../results/phase_a5_ws5/ws5_ws3_bf16/WS3_LLADA_BF16.md) · [WS3_DREAM_BF16_COVERAGEQA.md](../../../results/phase_b0/b0_ws3_covqa/WS3_DREAM_BF16_COVERAGEQA.md) · [WS3_LLADA_BF16_COVERAGEQA.md](../../../results/phase_b0/b0_ws3_covqa/WS3_LLADA_BF16_COVERAGEQA.md) · [e3_dream_taps_onset.json](../../../results/phase_b0/b0_e3_onset/e3_dream_taps_onset.json) · [STAGE1_PREMETHOD_REPORT.md](../../../results/stage1_premethod/STAGE1_PREMETHOD_REPORT.md) · [PHASE_A_FINAL_REPORT.md](../../PHASE_A_FINAL_REPORT.md) · [run_ws3_eos_intervention.py](../../../scripts/run_ws3_eos_intervention.py) |

> **Quy ước bộ nhãn vai trò (`Story Role`) dùng xuyên suốt các nhóm thực nghiệm:**
> `PROBLEM_MOTIVATION` (chứng minh/gợi mở vấn đề) · `MECHANISM_DIAGNOSIS` (bóc tách cơ chế gây lỗi) · `METHOD_DESIGN_INSIGHT` (gợi ý hướng giải quyết / thiết kế thuật toán) · `CONTROL_GUARDRAIL` (loại trừ giả thuyết nhiễu / rào chắn an toàn) · `METHOD_VALIDATION` (kiểm chứng hiệu quả phương pháp).

---

## TL;DR *(Đoạn mô tả ngắn để lắp ghép câu chuyện paper)*

Sau khi Nhóm 2 tách được hai triệu chứng (*Yield Loss / Early-Stop* vs. *Hard Concentration*), **Nhóm 3 can thiệp nhân quả trực tiếp vào token `<eos>` tại cùng trạng thái $z_t$** trên đúng 2 model Tầng 1 (`Dream-7B-Inst`, `LLaDA-8B-Inst`). Kết quả chỉ ra một sự phân tách rất rõ: **(1) `<eos>` sớm là thủ phạm nhân quả thật của cắt cụt độ dài** — ứng viên `<eos>` sớm xuất hiện ở **`40/40 (100%)`** câu `val_unseen` (`median step 1.0–2.5`), và ép ghi `1` `<eos>` tại $i^*$ kéo $\Delta P_{\text{EOS}}$ của các ô lân cận cả trái lẫn phải tăng vọt ngay sau 1 bước (`InfChat 1–4 tok`: `+0.522/+0.563` Dream, `+0.224/+0.274` LLaDA, 95% CI `> 0`), đẩy tỷ lệ câu quá ngắn `<12` từ từ `0%` lên `81.8%–100%` trên tập nội biên (`interior`). **(2) Nhưng chặn `<eos>` / cấm `pos 0` KHÔNG mở khóa được độ phủ đáp án** — trên `LLaDA CovQA` (`15/15` nội biên), `A → C` kéo độ dài `6.27 → 27.87` token nhưng chỉ nhích nhóm `16 → 18`; cấm `pos 0` trên `Dream C01` giảm rỗng `74 → 0` (`p_holm = 0.0320`) nhưng `Recall` không qua Holm (`p_holm = 0.1918`); còn trên `Dream InfChat` không có `TAPS`, cấm `pos 0` giảm `Empty%` `10.0% → 0.0%` nhưng **`Clean%` (`0.831`), `SVP` (`0.107`) và toàn bộ `distinct_k_valid` giữ nguyên 100%**. Kiểm toán Zero-GPU cũng bóc trần một điểm quan trọng: gần như toàn bộ cú tăng `Cutoff` (`28.3%`/`50.0%`) và `Rep4%` (`1.64%`/`4.73%`) trong báo cáo gộp `WS-3` cũ thực chất phát sinh từ các điểm fork **biên phải (`i* ≥ L - 2`)**, chứ không phải từ tập nội biên (`Cutoff = 2.3%` Dream, `0.0%` LLaDA).

---

## 1. Động lực, Câu hỏi nghiên cứu & Vị trí trong mạch lập luận

**Động lực (nối từ Nhóm 2 → Nhóm 3):** Trong dLLM, các vị trí nhìn thấy nhau hai chiều. Nghi phạm trực quan nhất giải thích cả câu rỗng/ngắn lẫn tụt độ phủ là **token `<eos>` bị chốt quá sớm** rồi "lây" sang các ô bên cạnh. Nhóm 3 kiểm tra nhân quả xem nghi phạm này thực sự chịu trách nhiệm tới đâu, và trả lời 3 câu hỏi:
1. Ứng viên `<eos>` sớm có xảy ra có hệ thống không, và `1` `<eos>` ghi sớm có **nhân quả** kéo tăng $P_{\text{EOS}}$ ở cả hai phía (trái/phải) tại cùng trạng thái $z_t$ không?
2. Nếu **chặn `<eos>` tại vị trí $i^*$** (`Branch C`), độ dài, tính mạch lạc (`Cutoff`, `Rep4%`) và **số nhóm đáp án đúng (`CovQA`)** thay đổi ra sao?
3. Nếu chỉ dùng biện pháp sửa đơn giản nhất là **cấm `<eos>` ở vị trí đầu (`pos 0` veto)** — cả trong stress-test `TAPS` (`E3`) lẫn trường hợp tự nhiên không có `TAPS` (`InfChat No-Pos0 Bridge`) — ta cứu được tính khả dụng hay cứu được cả độ phủ?

**Dòng lịch sử dẫn tới bộ số liệu chuẩn Nhóm 3:** `E3` (`TAPS` onset & Pos-0 veto) → `WS-3` (`InfChat BF16`, nâng từ `5q` NF4 lên `15q` BF16 cả hai model) → `E7` (`CovQA BF16 15q` + `40q` incidence) → `Stage I InfChat No-Pos0 Bridge` → **Kiểm toán pháp y Zero-GPU** ([analyze_phase_a_nhom3.py](../../../scripts/analyze_phase_a_nhom3.py) xuất [nhom_03_supplemental_stats.json](../../../results/phase_b0/nhom_03_supplemental_stats.json)): tách `interior` vs `right_edge`, kiểm chứng `zero_test_unseen_leakage = True`, và kiểm tra bất biến `Option A distinct_k_valid`.

---

## 2. Thiết kế thực nghiệm chi tiết

| Thành phần | Model áp dụng | Thiết lập | Điểm cần lưu ý khi đọc |
| :--- | :--- | :--- | :--- |
| **`E7` Incidence (`40q`)** | Tầng 1: `Dream-7B-Inst`, `LLaDA-8B-Inst` | Quét `20` CovQA + `20` InfChat (`val_unseen`), `seed = 42` và `3` seeds | Xác nhận hiện tượng `<eos>` sớm là hệ thống, không phải ngoại lệ |
| **`WS-3` InfChat & `E7` CovQA (`15q` each)** | Tầng 1: `Dream-7B-Inst`, `LLaDA-8B-Inst` | Tại bước đầu tiên có ứng viên `<eos>` tại $i^*$, giữ nguyên $z_t$, tách `3` nhánh: **`A`** (ép `<eos>`), **`B`** (giữ `[MASK]`), **`C`** (ép token từ vựng không phải dấu câu). Đo bước 1 (`ΔP_EOS` theo khoảng cách) và rollout `4` lượt/câu (`60` lượt) | **Công khai giới hạn code:** [run_ws3_eos_intervention.py](../../../scripts/run_ws3_eos_intervention.py#L73-L76) dùng **`entropy` (`neg_ent`)**, KHÔNG phải `maskgit_plus` (`C00`); chỉ rollout **`A` vs `C`** (chưa rollout `B`) |
| **`E3` Onset & Pos-0 Veto (`20q × K=8`)** | Tầng 1: `Dream-7B-Inst` (`CovQA val_unseen`) | Đứng tại đúng canvas trước onset (`T=32: step 4`, `T=64: step 7`), bơm `sigma ∈ {0.00..0.30}` chưa chuẩn hóa; sau đó bật `--forbid-stop-at-pos0` trên `Dream C01` và `C11` | Đọc như **stress-test độ nhạy `pos 0`** dưới nhiễu embedding chưa chuẩn hóa (đồng nhất commit `4a7f3c2`, §4) |
| **`InfChat No-Pos0 Bridge` (`20q × K=8`)** | Tầng 1: `Dream-7B-Inst`, `LLaDA-8B-Inst` | Bật/tắt `forbid_stop_at_pos0` trực tiếp trên `Strict TPP` (`Det` & `PL20`), **KHÔNG bật `TAPS`** | Kiểm tra tác động thuần túy của cấm `pos 0` trong điều kiện `<eos>` tự nhiên |

**Lý do chỉ áp dụng Tầng 1 (nguyên tắc linh hoạt theo nhóm):**
- **Tầng 2 (`AR` & `Base`)**: `AR` sinh trái-sang-phải nên không có canvas hai chiều để có lan truyền `<eos>`. Bản `Base CovQA` theo [09_STAGE1_PREMETHOD_CLOSURE_REPORT.md](../../v3.4.3_sw_vcd_acl2027/09_STAGE1_PREMETHOD_CLOSURE_REPORT.md) chỉ có `n = 1` prompt xuất hiện `<eos>` sớm — không đủ sự kiện để can thiệp rẽ nhánh.
- **Tầng 3 (`LLaDA2.0-mini`, `SDAR-8B-Chat-b32`)**: Giải mã theo từng khối `b = 32` khiến lan truyền `<eos>` bị chặn trong từng block, khác cơ chế full-canvas `L = 64/128` là trọng tâm của paper.

---

## 3. Kết quả định lượng chi tiết

### 3.1 Tần suất `<eos>` sớm (`E7` incidence, `val_unseen 40q`)

| Model (`BF16`) | `InfChat` (`seed=42` / `3 seeds`) | `median step` | `CovQA` (`seed=42` / `3 seeds`) | `median step` |
| :--- | :---: | :---: | :---: | :---: |
| `Dream-7B-Inst` | **`20/20 (100%)`** / `20/20` | `2.5` | **`20/20 (100%)`** / `20/20` | `2.0` |
| `LLaDA-8B-Inst` | **`20/20 (100%)`** / `20/20` | `2.0` | **`20/20 (100%)`** / `20/20` | `1.0` |

### 3.2 Lan truyền `<eos>` hai chiều tại bước 1 (`WS-3` InfChat & `E7` CovQA, `n = 15` mỗi tập)

Ô bảng ghi: **`ΔP_EOS (A−B) / (A−C)` (`n_prompts`)**.

| Bài toán & Khoảng cách từ $i^*$ | Dream `Prefix (j < i*)` | Dream `Suffix (j > i*)` | LLaDA `Prefix (j < i*)` | LLaDA `Suffix (j > i*)` |
| :--- | :---: | :---: | :---: | :---: |
| **InfChat `1–4` tok** | `+0.522 / +0.772` (`15`) | `+0.563 / +0.895` (`11`) | `+0.224 / +0.606` (`15`) | `+0.274 / +0.929` (`8`) |
| **InfChat `5–16` tok** | `+0.328 / +0.450` (`15`) | `+0.429 / +0.638` (`11`) | `+0.147 / +0.320` (`15`) | `+0.248 / +0.534` (`6`) |
| **InfChat `17–64` tok** | `+0.171 / +0.236` (`12`) | `+0.316 / +0.433` (`11`) | `+0.050 / +0.108` (`14`) | `+0.131 / +0.283` (`6`) |
| **InfChat `>64` tok** | `+0.022 / +0.032` (`7`) | `+0.140 / +0.126` (`7`) | `+0.001 / +0.005` (`10`) | `+0.055 / +0.121` (`5`) |
| **CovQA `1–4` tok** | `-0.134 / +0.142` (`15`)\* | — (`0`)\* | **`+0.415 / +0.932`** (`15`) | **`+0.243 / +0.999`** (`15`) |
| **CovQA `5–16` tok** | `-0.182 / -0.083` (`15`)\* | — (`0`)\* | `+0.318 / +0.558` (`14`) | `+0.178 / +0.908` (`15`) |
| **CovQA `17–64` tok** | `-0.061 / +0.006` (`15`)\* | — (`0`)\* | `+0.078 / +0.138` (`5`) | `+0.080 / +0.460` (`14`) |

*\*Cả `15/15` điểm fork trên `Dream CovQA` rơi vào đúng ô cuối `i* = 63` (xem kiểm toán tách biên ở §3.3).*

### 3.3 Kiểm toán pháp y Zero-GPU: Tách **Nội biên (`Interior`) vs. Biên phải (`Right-Edge`)**

Ngưỡng biên phải: **`i* ≥ 126`** trên `InfChat` (`L = 128`) và **`i* ≥ 62`** trên `CovQA` (`L = 64`). Mọi con số trích nguyên văn từ [nhom_03_supplemental_stats.json](../../../results/phase_b0/nhom_03_supplemental_stats.json) (đối chiếu khớp tuyệt đối `4` chữ số thập phân với `aggregate_continuation` gốc).

| Tập & Phân tầng | `n` | `Prefix A−B / A−C` | `Suffix A−B / A−C` (`n`) | `ActLen (A→C)` | `Short<12w (A→C)` | `SymSub (A→C)` | `Cutoff (A→C)` | `Rep4% (A→C)` | `CovQA Hits / Grps` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`InfChat Dream` — All** | 15 | `+0.171 / +0.261` | `+0.372 / +0.503` (`11`) | `15.52 → 76.20` | `0.667 → 0.000` | `0.767 → 1.000` | `0.000 → 0.283` | `0.0009 → 0.0164` | — |
| ↳ **`Interior` (`i* < 126`)** | **11** | **`+0.187 / +0.290`** | **`+0.372 / +0.503`** (`11`) | `12.52 → 57.36` | **`0.818 → 0.000`** | **`0.773 → 1.000`** | **`0.000 → 0.023`** | **`0.0000 → 0.0024`** | — |
| ↳ `Right-Edge` (`i* ≥ 126`) | 4 | `+0.129 / +0.180` | — (`0`) | `23.75 → 128.00` | `0.250 → 0.000` | `0.750 → 1.000` | **`0.000 → 1.000`** | **`0.0034 → 0.0547`** | — |
| **`InfChat LLaDA` — All** | 15 | `+0.089 / +0.182` | `+0.111 / +0.491` (`8`) | `35.00 → 92.03` | `0.550 → 0.000` | `0.933 → 1.000` | `0.067 → 0.500` | `0.0044 → 0.0473` | — |
| ↳ **`Interior` (`i* < 126`)** | **6** | **`+0.194 / +0.351`** | **`+0.148 / +0.324`** (`6`) | `10.50 → 40.33` | **`1.000 → 0.000`** | **`0.833 → 1.000`** | **`0.125 → 0.000`** | **`0.0000 → 0.0082`** | — |
| ↳ `Right-Edge` (`i* ≥ 126`) | 9 | `+0.020 / +0.069` | `+0.000 / +0.990` (`2`) | `51.33 → 126.50` | `0.250 → 0.000` | `1.000 → 1.000` | **`0.028 → 0.833`** | **`0.0073 → 0.0733`** | — |
| **`CovQA Dream` — All** | 15 | `-0.089 / -0.002` | — (`0`) | `1.33 → 26.47` | `1.000 → 1.000` | `0.000 → 0.000` | `0.000 → 0.000` | `0.0000 → 0.0000` | `0.867→0.833` / **`20→18`** |
| ↳ **`Interior` (`i* < 62`)** | **`0`** | — | — | — | — | — | — | — | — |
| ↳ `Right-Edge` (`i* ≥ 62`) | 15 | `-0.089 / -0.002` | — (`0`) | `1.33 → 26.47` | `1.000 → 1.000` | `0.000 → 0.000` | `0.000 → 0.000` | `0.0000 → 0.0000` | `0.867→0.833` / **`20→18`** |
| **`CovQA LLaDA` — All (`Interior`)** | **15** | **`+0.302 / +0.635`** | **`+0.141 / +0.646`** (`15`) | `6.27 → 27.87` | `1.000 → 1.000` | `0.000 → 0.000` | `0.000 → 0.000` | `0.0000 → 0.0000` | `0.817→0.783` / **`16→18`** |

**Ý nghĩa quan trọng của kiểm toán tách biên:**
- **Đính chính lớn so với báo cáo gộp cũ:** Gần như **toàn bộ mức tăng `Cutoff` (`28.3%` Dream, `50.0%` LLaDA) và `Rep4%` (`1.64%`, `4.73%`)** ở `WS-3 InfChat` đến từ các điểm fork **biên phải** (`Cut = 100%` Dream, `83.3%` LLaDA; `Rep4 = 5.47%` / `7.33%`). Trên ví dụ `infchat_004` (`i*=126`, LLaDA), câu nhánh `A` vốn đã hoàn chỉnh `126` từ — ép thêm `' privacy'` vào ô `126` chỉ cắt mất dấu chấm cuối thành `128` từ (`cut = True`).
- **Tín hiệu nội biên (`Interior`) sạch và mạnh hơn hẳn:** Trên `LLaDA InfChat interior (n=6)`, `Prefix A−B` tăng từ `+0.089` lên **`+0.194`**, `Short<12w` rơi `100% → 0%`, `SymSub` tăng `83.3% → 100%`, **`Cutoff = 0.0%`**, `Rep4 = 0.0082`. Trên `Dream InfChat interior (n=11)`, `Prefix A−B = +0.187`, `Suffix A−B = +0.372`, `Short<12w` rơi `81.8% → 0%`, **`Cutoff = 2.3%`**, `Rep4 = 0.0024`. Ví dụ điển hình `infchat_002`:
  - `Dream` (`i*=60`, `tok=' and'`): `A` cho `''` (`0` tok) vs `C` cho `"By the grace of God, I promise to you, my beloved..."` (`63` tok, `cut=False`).
  - `LLaDA` (`i*=92`, `tok=' and'`): `A` cho `'\u200b'` (`1` tok) vs `C` cho `'Here\'s the first verse of a wedding vow:...'` (`95` tok, `cut=False`).
- **Trên `CovQA`:** `LLaDA (15/15 interior)` xác nhận rõ ràng cả lan truyền `<eos>` hai chiều mạnh (`P(A−B) = +0.302 [0.250, 0.351]`, `S(A−B) = +0.141 [0.089, 0.196]`) lẫn việc **chặn `<eos>` không mở khóa độ phủ** (`ActLen: 6.27 → 27.87`, nhưng `Hits: 0.817 → 0.783`, `Groups: 16 → 18`). Riêng `Dream CovQA` rơi **`15/15`** vào ô cuối `i* = 63` (như `covqa_022`: cả `A` và `C` đều trả `'France'`, chỉ đổi `act_len 1 → 64`) nên **không được dùng** để kết luận về suffix spillover hay độ dài trên Dream — cần chạy lại ở `WS-3 v2` (§7).

### 3.4 `E3` — Lật logit tại `pos 0` dưới nhiễu `TAPS` & Causal Pos-0 Veto (`Dream CovQA`, `20q × K=8`)

| Budget & Bước onset | `sigma = 0.00` (`P(stop@0)` / margin / top1) | `sigma = 0.05` | `sigma = 0.10` | `sigma = 0.20` | `sigma = 0.30` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`T = 32` (`step 4`)** | `0.0052` / `+6.982` / `0.0%` | **`0.5740`** / `-3.110` / **`88.1%`** | `0.4502` / `-4.241` / `72.5%` | `0.4087` / `-4.615` / `69.4%` | `0.4004` / `-4.580` / `68.1%` |
| **`T = 64` (`step 7`)** | `0.0038` / `+6.923` / `0.0%` | **`0.7083`** / `-4.092` / **`94.4%`** | `0.6529` / `-8.629` / `77.5%` | `0.6355` / `-10.185` / `75.6%` | `0.6332` / `-10.276` / `75.0%` |

- **Tác động của `--forbid-stop-at-pos0` (`T = L/2`, `K = 8`):**
  - `Dream C01 → C01+veto`: `Empty` **`74 → 0 / 160`** (`diff = -0.4625 [-0.6625, -0.2500]`, `p_raw = 0.0020`, **`p_holm = 0.0320`**); `Hits` `53 → 90`; `Groups` `7 → 22`; `NR@8` `0.054 → 0.148` (`diff = +0.0938 [+0.0250, +0.1750]`, `p_raw = 0.0274`, **`p_holm = 0.1918` — không qua Holm**).
  - `Dream C11 → C11+veto`: `Empty` **`41 → 6 / 160`** (`diff = -0.2188 [-0.3375, -0.1062]`, `p_raw = 0.0022`, **`p_holm = 0.0320`**); `Hits` `69 → 68`; `Groups` `18 → 17`.

### 3.5 Cầu nối `InfChat No-Pos0 Bridge` (KHÔNG có `TAPS`, `val_unseen`, `T = 0.6`)

| Cấu hình | `Pos0 EOS` (`Inf / Cov`) | `Empty%` (`Inf`) | `Clean%` | `SVP ↑` | `Rep4%` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dream_c00_t06` | `16/160` vs `0/160` | `10.0%` | `0.806` | `0.082` | `0.0067` |
| `dream_c10_t06` *(+EOSER)* | `0/160` vs `0/160` | `0.0%` | `0.800` | `0.100` | `0.0643` |
| `dream_stpp_det_nopos0` → `pos0` | **`16/160 → 0/160`** | **`10.0% → 0.0%`** | **`0.831 → 0.831`** | **`0.107 → 0.107`** | `0.0031 → 0.0031` |
| `dream_stpp_pl20_nopos0` → `pos0` | **`12/160 → 0/160`** | **`7.5% → 0.6%`** | **`0.794 → 0.794`** | **`0.130 → 0.130`** | `0.0037 → 0.0037` |
| `llada_c00_t06` / `c10_t06` | `0/160` vs `0/160` | `0.0%` | `0.787 / 0.844` | `0.062 / 0.096` | `0.0007 / 0.0217` |
| `llada_stpp_det_nopos0` → `pos0` | `0/160 → 0/160` | `0.0% → 0.0%` | `0.875 → 0.875` | `0.112 → 0.112` | `0.0013 → 0.0013` |
| `llada_stpp_pl20_nopos0` → `pos0` | `0/160 → 0/160` | `0.0% → 0.0%` | `0.900 → 0.900` | `0.162 → 0.162` | `0.0046 → 0.0046` |

- **Kiểm tra bất biến `Option A distinct_k_valid` trên `Dream Strict TPP + PL20` (`nopos0` vs `pos0`):** Trùng khít `100%` trên mọi bộ chấm (`mean_valid_draws = 6.35`, `nb_0102 = 3.20`, `nb_0500 = 4.85`, `nli_060 = 5.15`, `nli_070 = 5.30`, `mistral_valid = 2.40`, `mistral_cc = 2.00`).
- **Ví dụ nguyên văn `infchat_002` (`Dream PL20`):** `nopos0` sinh `['', '', 'I do', 'Today I stand...', '', '', "Today, I, [groom's first name]...", 'I promise']` → `pos0` chỉ đổi 4 ô rỗng thành mẩu 1 ký tự `['I', '.', ..., '.', 'e', ...]` vì `pos ≥ 1` vẫn đóng `<eos>` ngay lập tức.

---

## 4. Lưu ý đồng nhất luận điểm với bản vá `TAPS` (commit `4a7f3c2`)

Ở commit `4a7f3c2`, `Dream-v0-Instruct-7B` có `emb_weight_std = 0.01143`, nhỏ hơn **`10.8×`** so với `LLaDA-8B-Instruct` (`0.12331`). Khi `E3` bơm `sigma = 0.05..0.30` tuyệt đối chưa chuẩn hóa, biên `pos 0` bị đảo dấu cực đoan (`P(stop@0): 0.005 → 0.574–0.708`, `top1_stop: 88.1%–94.4%`). Trong paper:
- **`E3`** được định vị chặt chẽ là **stress-test độ nhạy biên `pos 0` dưới nhiễu embedding chưa chuẩn hóa**, tuyệt đối không viết thành hành vi mặc định của `Dream C00`.
- **Bằng chứng `<eos>` tự nhiên (không có `TAPS`)** neo hoàn toàn vào **`E7` incidence**, **`WS-3` tập nội biên (`interior`)** và **`InfChat No-Pos0 Bridge`**.

---

## 5. Tổng hợp Insight & Tag chi tiết

| Tag kỹ thuật | Vai trò paper | Kết luận ngắn gọn | Mức bằng chứng |
| :--- | :--- | :--- | :--- |
| `EARLY_EOS_UNIVERSAL_INCIDENCE` | `MECHANISM_DIAGNOSIS` | Ứng viên `<eos>` sớm xuất hiện ở `40/40 (100%)` câu `val_unseen` trên cả Dream & LLaDA (`median step 1.0–2.5`). | Rất mạnh (`40/40` ở cả `seed=42` và `3` seeds). |
| `CAUSAL_BIDIRECTIONAL_EOS_CONTAGION` | `MECHANISM_DIAGNOSIS` | Ghi `1` `<eos>` tại $i^*$ kéo tăng vọt $\Delta P_{\text{EOS}}$ cả trái lẫn phải trên tập `interior` (`Dream InfChat +0.187/+0.372`; `LLaDA InfChat +0.194/+0.148`; `LLaDA CovQA +0.302/+0.141`) và gây câu ngắn `<12` từ (`81.8%–100%` → `0%`). | Mạnh trên `interior`; cần `WS-3 v2` trên `maskgit_plus` để khóa tuyệt đối. |
| `EOS_BLOCKING_NO_COVERAGE_GAIN` | `METHOD_DESIGN_INSIGHT` · `MECHANISM_DIAGNOSIS` | Trên `LLaDA CovQA` (`15/15` interior), `A → C` kéo dài `6.27 → 27.87` token nhưng `Hits` giảm (`0.817 → 0.783`) và `Groups` chỉ nhích `16 → 18`. (Lưu ý `Cutoff`/`Rep4%` cao trong báo cáo gộp cũ chủ yếu là nhiễu biên phải.) | Rõ trên `LLaDA CovQA`; thiếu `Branch B` rollout & `Dream CovQA interior`. |
| `POS0_VETO_USABILITY_ONLY` | `METHOD_DESIGN_INSIGHT` · `CONTROL_GUARDRAIL` | Cấm `pos 0` giảm rỗng (`10.0% → 0.0%` trên `Dream` không TAPS; `74 → 0` trên `C01`, `p_holm = 0.032`), nhưng không đổi `Clean%`/`SVP`/`distinct_k_valid` vì `pos ≥ 1` vẫn đóng sớm, và `NR@8` ở `E3` không qua Holm (`p_holm = 0.1918`). | Rất thuyết phục trên `Strict TPP` & `E3`. |
| `TAPS_POS0_SENSITIVITY_STRESS_TEST` | `CONTROL_GUARDRAIL` | `E3` (`sigma = 0.05` lật `P(stop@0)`) giải thích hành vi cực đoan của `TAPS` chưa chuẩn hóa trên Dream (đồng nhất commit `4a7f3c2`). | Chặt nếu định vị đúng là stress-test. |
| `SINGLE_TIER_MODEL_SCOPE` | `CONTROL_GUARDRAIL` | Chỉ chạy Tầng 1 (`Dream`, `LLaDA`); loại trừ có cơ sở Tầng 2 (`AR` / `Base n=1`) và Tầng 3 (`block b=32`). | Hợp lý, khớp scope paper. |

---

## 6. Phạm vi kết luận, giới hạn & Problem bàn giao sang Nhóm tiếp theo

- **Khẳng định được:** Trên cả 2 model Tầng 1 (`Dream`, `LLaDA`), `<eos>` sớm xảy ra phổ quát và gây lan truyền hai chiều mang tính nhân quả làm cắt cụt độ dài câu mở; cấm `<eos>` ở `pos 0` chỉ chuyển rỗng thành mẩu rác 1-token chứ không cải thiện `Clean%`/`SVP`/`distinct_k_valid`; và trên `LLaDA CovQA`, ép chặn `<eos>` không mở khóa được độ phủ.
- **Chưa khẳng định được (giới hạn trung thực cần công khai):**
  1. `WS-3` hiện tại chạy trên decoder `entropy` (`neg_ent`), chưa phải `maskgit_plus` (`C00`).
  2. `Dream CovQA` rơi `15/15` vào `i* = 63` (`0` nội biên); `LLaDA InfChat` có `9/15` điểm fork rơi vào biên phải `i* ∈ {126, 127}`.
  3. `WS-3` chỉ rollout `A` vs `C` (chưa rollout nhánh trung lập `B` giữ `[MASK]`).
  4. Cỡ mẫu nhỏ (`n = 15`, khi tách nội biên `LLaDA InfChat` chỉ còn `n = 6`).
- **Problem bàn giao cho các nhóm tiếp theo trong Phase A:**
  - *Nhóm 4 (Ma trận decoder & đánh đổi):* Khi chặn `<eos>` đơn lẻ không mở được độ phủ, các bộ điều tiết `<eos>` và decoder hiện có (`EOSER`, `TAPS`, `DAEDAL`, `ON+ON`, `const05`, `LTR`) đánh đổi cụ thể ra sao giữa độ phủ, `Rep4%` và tuân thủ `short_suite`?
  - *Nhóm 5 (Thứ tự chọn vị trí & quy tắc ghi token):* Khi `<eos>` sớm không phải nguyên nhân gốc của cô đặc đáp án (`Hard Concentration`), **thứ tự mở khóa vị trí và cơ chế chấp nhận token** giải thích được bao nhiêu độ phủ bị mất?

---

## 7. Đề xuất bổ sung thực nghiệm (GPU) để khóa kín Nhóm 3 *(Chỉ chạy Tầng 1: `Dream`, `LLaDA`)*

| Ưu tiên | Lỗ hổng kỹ thuật cần đóng | Thực nghiệm GPU đề xuất | Giá trị phản biện |
| :-: | :--- | :--- | :--- |
| **1 (Cao nhất)** | `WS-3` dùng `entropy` thay vì `maskgit_plus (C00)`, dính `right-edge` (`15/15` Dream CovQA, `9/15` LLaDA InfChat), thiếu rollout `Branch B` | **`WS-3 v2`** trên đúng **`maskgit_plus (C00)`**: lọc fork nội biên **`i* ≤ L - 16`**, rollout đủ **`3` nhánh `A` (ghi `<eos>`), `B` (giữ `[MASK]` 1 bước rồi thả tự nhiên), `C` (ghi từ nội dung)** | Bịt cùng lúc 3 lỗ hổng lớn nhất (*sai decoder*, *nhiễu biên phải*, *thiếu đối chứng trung lập `B`*) |
| **2** | `InfChat No-Pos0 Bridge` mới chạy trên `Strict TPP`, chưa chạy trực tiếp trên `C00` và chưa thử cửa sổ cấm `pos < w` | Quét **`Prefix EOS-Veto Window`** `w ∈ {0, 1, 4, 8, 16}` trực tiếp trên **`Dream C00` & `LLaDA C00`** (`CovQA + InfChat + short_suite`) | Trả lời dứt điểm câu hỏi *"cấm `pos 0` không đủ thì cấm `4–16` vị trí đầu thì sao?"* |
| **3** | `E3` dùng `sigma` chưa chuẩn hóa, cần khóa logic với commit `4a7f3c2` | Chạy kiểm tra gọn **`E3 onset` có chuẩn hóa `sigma`** (`sigma_eff = sigma × 0.01143 / 0.12331`) trên `Dream` tại `T = 32/64` | Chứng minh cú lật `P(stop@0) = 0.5% → 88–94%` biến mất ngay khi scale đúng theo `emb_weight_std` |
| **4** | Cỡ mẫu `n = 15` (`interior LLaDA InfChat` chỉ còn `n = 6`, `Suffix` còn `n = 5–8`) | Mở rộng **`WS-3 v2`** lên **`50q`** (`dev_touched 30q + val_unseen 20q`, giữ `0` rò rỉ `test_unseen`) | Đảm bảo lực thống kê chặt cho mọi bin `Prefix`/`Suffix` và `CovQA Groups (A vs B vs C)` |
