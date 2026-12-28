# Phase A · Nhóm 4 — Thử các cách sửa decoder hiện có & Đo đánh đổi (`Decoder Remedies & Failure Transmutation`)

## 0. Thẻ phân loại & Gán nhãn (`Dossier Card`)

| Trường | Nội dung |
| :--- | :--- |
| **Mã nhóm** | `PHASE_A · NHÓM 4` |
| **Tên nhóm** | Thử các cách sửa decoder hiện có & Đo đánh đổi (`Decoder Remedies & Failure Transmutation`) |
| **Nhãn vai trò chính (`Story Role`)** | **`PROBLEM_MOTIVATION`** · **`CONTROL_GUARDRAIL`** — Chứng minh không có hướng sửa decoder training-free hiện có nào vượt qua đồng thời cả 3 trục (*độ phủ CovQA* – *đa dạng mở InfChat* – *rào chắn độ dài/lặp*) |
| **Nhãn vai trò phụ** | **`METHOD_DESIGN_INSIGHT`** — Khóa bộ rào chắn an toàn bắt buộc cho Phase B và chỉ ra tín hiệu thiết kế **khám phá vị trí đa bước ở pha sớm (`high_to_low > low_to_high > first_step`)** |
| **Mức bằng chứng (`Evidence Grade`)** | `CORE_MAIN_TABLE` *(ma trận đa baseline rộng nhất Phase A trên `val_unseen`, `24q short_suite`, `E2` sweep, `Short32`, và đối chiếu nhất quán với bản chính thức upstream `official_baselines_b200`; lưu ý `WS-2` sàng lọc trên `fm4_30` `10q` và `Dream C01/C11` ở Phase A dùng `sigma` chưa chuẩn hóa)* |
| **Phạm vi tầng model (`Model Tier Scope`)** | **Tầng 1 (`Dream-v0-Instruct-7B`, `LLaDA-8B-Instruct`)** làm trục chính so sánh cùng trọng số + **2 AR Instruct của Tầng 2 (`Qwen2.5-7B-Inst`, `Llama-3.1-8B-Inst`)** làm mốc trần rào chắn (`Rep4%`, `ShortComp`, `SVP`, `GeoPPL`). Không chạy **Base** hay **Tầng 3** (`block-diffusion`) vì phần lớn decoder so sánh (`EOSER`, `TAPS`, `DAEDAL`, `Explicit LTR`, `const05`) nhắm vào full-canvas Instruct. |
| **Vị trí dự kiến trong paper (`Paper Slot`)** | **Main §3.3** *(chỉ giữ stress-test cơ chế nội bộ `const05/ON+ON`, `Explicit LTR`, `WS-2d` & khóa 5 Guardrails)* · **Bảng đối thủ literature chính thức đẩy hoàn toàn sang Main §6 (`Phase C`)** · **`E2` sweep, `WS-2` đầy đủ & `DAEDAL` per-task NFE đẩy xuống Appendix** |
| **Thẻ phạm vi kỹ thuật (`Scope Tags`)** | `FAILURE_TRANSMUTATION` · `HYPERPARAM_INVARIANCE_E2` · `EOSER_HIDDEN_COST` · `DAEDAL_OPEN_NFE_AND_SVP_BOTTLENECK` · `LTR_PARALLEL_DEGRADATION` · `EARLY_ORDER_NOISE_INSIGHT` · `OFFICIAL_UPSTREAM_CONSISTENCY` · `RELATED_WORK_COVERAGE_AUDIT` |
| **Nguồn số liệu gốc** | [nhom_04_supplemental_stats.json](../../../results/phase_b0/nhom_04_supplemental_stats.json) · [PHASE_A_S4_TABLES.md](../../../results/phase_b0/PHASE_A_S4_TABLES.md) · [PHASE_A5_PLUS_REPORT.md](../../PHASE_A5_PLUS_REPORT.md) · [PHASE_A5_WS5_REPORT.md](../../PHASE_A5_WS5_REPORT.md) · [STAGE1_PREMETHOD_REPORT.md](../../../results/stage1_premethod/STAGE1_PREMETHOD_REPORT.md) · [OFFICIAL_BASELINES_REPORT.md (DEV)](../../../results/official_baselines_b200/dev/OFFICIAL_BASELINES_REPORT.md) · [OFFICIAL_BASELINES_REPORT.md (Phase C)](../../../results/official_baselines_b200/phase_c/OFFICIAL_BASELINES_REPORT.md) · [LITERATURE_SURVEY_2025_2026.md](../../LITERATURE_SURVEY_2025_2026.md) · [references_v343.bib](../../v3.4.3_sw_vcd_acl2027/references_v343.bib) · [official_baselines_b200.yaml](../../../configs/official_baselines_b200.yaml) |

> **Quy ước bộ nhãn vai trò (`Story Role`) dùng xuyên suốt các nhóm thực nghiệm:**
> `PROBLEM_MOTIVATION` (chứng minh/gợi mở vấn đề) · `MECHANISM_DIAGNOSIS` (bóc tách cơ chế gây lỗi) · `METHOD_DESIGN_INSIGHT` (gợi ý hướng giải quyết / thiết kế thuật toán) · `CONTROL_GUARDRAIL` (loại trừ giả thuyết nhiễu / rào chắn an toàn) · `METHOD_VALIDATION` (kiểm chứng hiệu quả phương pháp).

---

## TL;DR *(Đoạn mô tả ngắn để lắp ghép câu chuyện paper)*

Sau khi Nhóm 3 chứng minh chặn `<eos>` đơn lẻ không mở khóa được độ phủ, **Nhóm 4 khảo sát toàn bộ các hướng sửa decoder training-free hiện có** — chặn `<eos>` cứng (`ON+ON`, `const05`), trì hoãn `<eos>` mềm (`EOSER / C10`), mở rộng độ dài động (`DAEDAL`), nhiễu prompt (`TAPS / C01`, `C11`), giải mã trái-sang-phải (`Explicit LTR`), khởi tạo bước 1 (`EGI`, `first_step`), và lịch nhiễu thời gian (`high_to_low` vs `low_to_high`). Kiểm toán tự động 3 trục xác nhận **`0 / 16` cấu hình dLLM ở Phase A** vượt qua đồng thời mọi rào chắn (trong khi cả hai tham chiếu AR đều đạt `100%`) — hiện tượng **Chuyển hóa lỗi (`Failure Transmutation`)**. `E2` sweep xác nhận nút thắt không phải do chọn nhầm siêu tham số; `WS-2d` chỉ ra tín hiệu thiết kế **khám phá vị trí đa bước pha sớm (`high_to_low > low_to_high > first_step`)**; và đối chiếu `official_baselines_b200` (sau bản vá `4a7f3c2`) xác nhận cùng kết luận trên các bản cài đặt chính thức (`official_eoser`, `official_daedal`, `official_taps`, `official_tct`, `official_srd`), đồng thời đặt `official_tlc` làm cầu nối trực tiếp sang **Nhóm 5**. Kiểm toán độ phủ Related Works cũng chỉ ra **`FFS` (`arXiv:2610.24795`)** là khoảng trống thực nghiệm lớn nhất cần bổ sung cho toàn paper (§4, §7).

---

## 1. Động lực, Câu hỏi nghiên cứu & Vị trí trong mạch lập luận

**Động lực (nối từ Nhóm 3 → Nhóm 4):** Nếu can thiệp `<eos>` đơn thuần chỉ cứu cắt cụt độ dài chứ không cứu độ phủ, trước khi đề xuất phương pháp mới ở Phase B, ta phải trả lời 3 câu hỏi nền tảng:
1. Liệu các phương pháp giải mã training-free đã công bố (`EOSER`, `TAPS`, `DAEDAL`, `TPP/EGI`, `Explicit LTR`, hoặc chặn `<eos>` cứng `ON+ON`/`const05`) có đồng thời giải quyết được độ phủ `CovQA`, đa dạng mở `InfChat`, và giữ sạch `Rep4%` / `Short` hay chỉ **chuyển hóa từ lỗi này sang lỗi khác**?
2. Kết quả kém của `EOSER` và `TAPS` có phải do **siêu tham số mặc định** (`min_gamma`, `sigma`) chưa phù hợp hay không (`E2`)?
3. Các thuật toán đã thử trong Nhóm 4 **đã phủ đủ các nghiên cứu liên quan** chưa, và còn thuật toán nào bắt buộc phải bổ sung?

**Dòng lịch sử dữ liệu:** `WS-2` (`fm4_30`, `T=L`, `T=L/2`, `WS-2d` noise timing) → `WS-5` & `E1/E2` (`val_unseen` + `24q short_suite`) → `Stage I` (`Short32 L=64, T=32` & tách `DAEDAL NFE` theo tác vụ) → Đối chiếu độc lập với **`official_baselines_b200` (`DEV` & `Phase C`)** → **Kiểm toán tổng hợp Zero-GPU** ([analyze_phase_a_nhom4.py](../../../scripts/analyze_phase_a_nhom4.py) xuất [nhom_04_supplemental_stats.json](../../../results/phase_b0/nhom_04_supplemental_stats.json)).

---

## 2. Ánh xạ Thuật toán ↔ Related Works & Thiết kế thực nghiệm

### 2.1 Bảng ánh xạ thuật toán ↔ nghiên cứu gốc

| Thuật toán ở Nhóm 4 | Nghiên cứu gốc (Tác giả, Venue / năm, ID) | Cơ chế chính | Trạng thái trong repo |
| :--- | :--- | :--- | :--- |
| **`C00` (`maskgit_plus`) & `Semi-AR B=32`** | **LLaDA** (Nie et al., 2025, `arXiv:2502.09992`) · **Dream-7B** (Ye et al., 2025, `arXiv:2508.15487`) | Unmasking mặc định theo độ tự tin | Baseline lõi Phase A–C |
| **`EOSER` (`C10`) & `EOSER + ASS`** | **Taming MDLMs via Consistency Trajectory RL** (Yang et al., 2025, `arXiv:2509.23924`) | Giảm tuyến tính điểm tự tin vị trí dự đoán `<eos>` (`c_i ← γ_s · c_i`) | Phase A: controlled port `C10`; upstream `official_eoser` (`DEV` & `Phase C`) |
| **`TAPS` (`C01`, `origin+TAPS`)** | **Denoising Time Matters: Diverse Generation in dLLMs** (Wu et al., NeurIPS 2026, `arXiv:2601.22629`) | Nhiễu Gaussian giảm cosine vào embedding prompt + chiếu chuẩn | Phase A: port chưa scale `sigma`; upstream vá scale `official_taps` (`4a7f3c2`) |
| **`DAEDAL`** | **Beyond Fixed: Training-Free Variable-Length Denoising** (Li et al., ICLR 2026) | Mở rộng độ dài canvas động theo độ tự tin `<eos>` ban đầu | Phase A: faithful port; upstream `official_daedal` (`DEV` & `Phase C`) |
| **`TPP` & `EGI`** | **Low-Confidence Remasking Traps Flexibility** (Jeon et al., 2026, `arXiv:2609.34509`) | Tách chọn vị trí khỏi token lấy mẫu (`TPP`); khởi tạo bước 1 high-entropy (`EGI`) | Phase A (`WS-2`): port trên `fm4_30`; `egi_paper` (`DEV` & `Phase C`), `Strict TPP` ở Stage I |
| **`Explicit LTR`** | *Đối chứng thứ tự trái-sang-phải* *(gần hướng tham chiếu **Fork-dLLM**, `arXiv:2609.39859`, không đại diện hybrid Fork-dLLM)* | Giải mã tuần tự trái-sang-phải trong chế độ song song | Đã chạy `WS-2` (`fm4_30`) và `WS-5` (`val_unseen`) |
| **`TLC` & `TCT`** *(đồng bộ từ upstream)* | **A Tale of Two Temperatures** (Olausson et al., 2026, `arXiv:2604.09921`) | Hai nhiệt độ độc lập: nhiệt độ vị trí $T_{\text{pos}}$ & token $T_{\text{tok}}$ | Đã có `official_tlc` & `official_tct` trên `DEV` & `Phase C` *(cầu nối Nhóm 5)* |
| **`SRD`** *(đồng bộ từ upstream)* | **Lost in the Canvas: Suppress-Release Decoding** (Fan et al., AAAI 2027, `arXiv:2612.16437`) | Ức chế–giải phóng chống thoái hóa & dừng sớm theo chiều dài | Đã có `official_srd` (mặc định greedy) trên `DEV` & `Phase C` |
| **`ON+ON`, `const05`, `WS-2d` schedules** | *Ablation thiết kế nội bộ* | Chặn `<eos>` cứng 35% đầu + lịch nhiễu thứ tự vị trí `alg_temp` | Đo trần cùng trọng số & thời điểm khám phá pha sớm |

### 2.2 Bốn lớp thực nghiệm & phạm vi tầng model

| Lớp | Tập dữ liệu & Quy mô | Precision / Budget | Vai trò |
| :--- | :--- | :--- | :--- |
| **`WS-2` (`fm4_30`)** | `10` CovQA + `10` InfChat (`dev_touched`) | `BF16`, `T=L` & `T=L/2`, `K=8` | Sàng lọc `TPP`, `EGI`, `DAEDAL`, `Explicit LTR`, `WS-2d` noise timing ($\widetilde{H}_\pi$) |
| **`WS-5` + `E1`** | `20` CovQA + `20` InfChat (`val_unseen`) + `24q short_suite` | `BF16`, `T=0.6` dLLM / `1.0` AR, `K=8` | Ma trận `2×2` (`C00`, `C01`, `C10`, `C11`) + `DAEDAL`, `Explicit LTR`, `ON+ON`, `const05`, `AR` |
| **`E2` Sweep** | `20` CovQA (`val_unseen`, `15` runs) | `BF16`, `T=L/2`, `K=8` | Quét `min_gamma ∈ {0.2..0.8}` (`C10`) & `sigma ∈ {0.05..0.30}` (`C01/C11`) |
| **Stage I & Cross-Ref** | `24q Short32` (`L=64, T=32`) + `DAEDAL` per-task NFE + `official_baselines_b200` (`DEV` & `Phase C`) | `BF16` (`4a7f3c2`) | Chuẩn hóa `Short32`, tách chi phí `DAEDAL`, xác nhận lại bằng code chính thức upstream |

*(Giải trình tầng model: dùng **Tầng 1 `Dream/LLaDA`** làm trục chính cùng trọng số + **2 AR Instruct của Tầng 2** làm mốc rào chắn; không chạy `Base` hay Tầng 3 `block-diffusion` vì các phương pháp sửa decoder nhắm vào full-canvas Instruct.)*

---

## 3. Kết quả định lượng chi tiết

### 3.1 Tam giác đánh đổi trên `val_unseen` (`20 CovQA + 20 InfChat`) & `short_suite` (`Short24` / `Short32`)

Ngưỡng kiểm toán 3 trục tự động trong [nhom_04_supplemental_stats.json](../../../results/phase_b0/nhom_04_supplemental_stats.json): `Cov & Inf Empty = 0`, `Rep4% < 2%`, `Short24 ≥ 0.85`, `Short32 ≥ 0.85` (nếu có), `Cov Groups ≥ C00`, `Inf SVP ≥ 0.12`. **Kết quả: `0 / 16` cấu hình dLLM vượt qua (`2 / 2` AR Instruct vượt qua).**

| Cấu hình (`T = 0.6` dLLM / `1.0` AR) | `Cov Empty` (`Inf Empty`) | `Cov Groups` (`NR@8`) | `Inf SVP ↑` | `Short<12w ↓` | `Rep4% ↓` | `GeoPPL ↓` | `Short24 ↑` | `Short32 ↑` | Trục gãy chính |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Dream-7B-Inst** | | | | | | | | | |
| `C00` *(Default `T=L/2`)* | 0 (`10.0%`) | 25 (`0.167`) | `0.082` | `65.0%` | `0.67%` | 39.85 | `0.917` | `0.948` | `Inf Empty`, cắt ngắn `65%`, `SVP` thấp |
| `C01` *(TAPS, chưa scale)* | **74** | 7 (`0.054`) | `0.018` | `91.9%` | `0.00%` | 98.41 | `0.635` | — | Rỗng cực đoan (`sigma` chưa scale), gãy `Short24` |
| `C10` *(EOSER `T=L/2`)* | 0 (`0.0%`) | **22** (`0.148`) | `0.100` | `30.6%` | **`6.43%`** | 12.58 | `0.875` | **`0.792`** | Vỡ `Rep4%`, tụt Cov, trượt `Short32` |
| `C11` *(E+T, chưa scale)* | **41** (`0.0%`) | 18 (`0.123`) | `0.139` | `43.8%` | **`7.01%`** | 14.14 | **`0.604`** | — | Vỡ `Empty`, `Rep4%`, `Cov`, `Short24` |
| `DAEDAL` *(adaptive)* | 0 (`12.5%`) | **34** (`0.223`) | **`0.074`** | `45.0%` | `1.69%` | 15.96 | `0.911` | `0.870` | `Inf Empty`, `Inf SVP` thấp (`0.074`) |
| `Explicit LTR` *(`T=L/2`)* | 0 (`0.0%`) | 29 (`0.192`) | `0.150` | `20.6%` | **`5.87%`** | **`35.24`** | *(chưa chạy)* | *(chưa chạy)* | Vỡ `Rep4%` & `GeoPPL` |
| `ON+ON` (`T=L/2`) / `const05` (`T=L`) | 0 / 0 | **34 / 33** | `0.092 / 0.076` | `1.9 / 3.1%` | **`5.75 / 6.98%`** | `5.81 / 5.02` | **`0.115 / 0.141`** | — | Phá `Short24` (`Overshoot 85–88%`), vỡ `Rep4%` |
| *`Qwen2.5-7B-Inst AR (T=1.0)`* | 0 (`0.0%`) | 32 (`0.210`) | **`0.149`** | `15.0%` | **`0.17%`** | `9.62` | **`0.995`** | — | **Đạt tất cả rào chắn** |
| **LLaDA-8B-Inst** | | | | | | | | | |
| `C00` *(Default `T=L/2`)* | 0 (`0.0%`) | 22 (`0.158`) | `0.062` | `68.1%` | `0.07%` | 42.98 | `1.000` | `0.984` | Cắt ngắn `68.1%`, `SVP` đáy |
| `C01` *(TAPS `T=L/2`)* | 2 | 23 (`0.165`) | `0.064` | `72.5%` | `0.09%` | 48.51 | `1.000` | — | Không cải thiện so với `C00` |
| `C10` *(EOSER `T=L/2`)* | 0 (`0.0%`) | **17** (`0.117`) | `0.096` | `21.2%` | **`2.17%`** | 9.99 | `0.917` | `0.854` | Tụt Cov, `Rep4 > 2%`, `SVP` thấp |
| `C11` *(E+T `T=L/2`)* | 0 (`0.0%`) | **17** (`0.117`) | `0.096` | `22.5%` | **`2.71%`** | 9.93 | `0.865` | — | Cô đặc cứng `17` nhóm, `Rep4 > 2%` |
| `DAEDAL` *(adaptive)* | 0 (`0.0%`) | 24 (`0.160`) | **`0.090`** | `35.0%` | `1.22%` | 15.44 | `0.974` | `0.974` | `Inf SVP` thấp (`0.090`) |
| `Explicit LTR` *(`T=L/2`)* | 0 (`0.0%`) | 23 (`0.154`) | `0.106` | `16.9%` | **`10.70%`** | **`18.23`** | *(chưa chạy)* | *(chưa chạy)* | Vỡ nặng `Rep4%` (`10.7%`) & `GeoPPL` |
| `ON+ON` (`T=L/2`) / `const05` (`T=L`) | 0 / 0 | **27 / 28** | `0.072 / 0.051` | `0.0 / 0.0%` | **`4.44 / 5.12%`** | `5.53 / 4.56` | **`0.005 / 0.005`** | — | Phá hủy `Short24` (`Overshoot 98–99%`), vỡ `Rep4%` |
| *`Llama-3.1-8B-Inst AR (T=1.0)`* | 0 (`0.0%`) | **43** (`0.279`) | **`0.178`** | `8.1%` | **`0.54%`** | `6.77` | `0.865` | — | **Đạt tất cả rào chắn** |

*(Tham chiếu AR ở `T = 0.6`: `Qwen-AR` đạt `Cov 22`, `SVP 0.118`, `Short24 1.000`, `GeoPPL 9.02`; `Llama-AR` đạt `Cov 32`, `SVP 0.151`, `Short24 0.859`, `GeoPPL 5.93`.)*

**Kiểm định ghép cặp `E1` chính (đã hiệu chỉnh Holm):**
- `Dream C10 vs Qwen-AR` (`Rep4%`, `T=L/2`): **`+0.0626 [+0.0218, +0.1176]`**, **`p_holm = 0.0336`**.
- `LLaDA C10 vs Llama-AR` (`Cov NR@8`, `T=L/2`): **`-0.1625 [-0.2625, -0.0813]`**, **`p_holm = 0.0238`**.
- `LLaDA C10 vs Llama-AR` (`Inf SVP`): `T=L/2` **`-0.0821` (`p_holm = 0.0374`)**; `T=L` **`-0.1083` (`p_holm = 0.0000`)**.
- `Dream C11 vs C10` (`Cov Empty`): `T=L/2` **`+0.2562` (`p_holm = 0.0320`)**; `T=L` **`+0.3125` (`p_holm = 0.0374`)**.

### 3.2 `E2` — Quét siêu tham số (`val_unseen CovQA`, `T = L/2`)

| Cấu hình quét | Dải tham số | `Empty / 160` | `Hits / 160` | `Distinct Groups` | `NR@8` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Dream C10 (EOSER)` | `min_gamma ∈ {0.2, 0.6, 0.8}` | `0, 0, 0` | `105, 101, 102` | **`22, 22, 26`** | `0.148, 0.148, 0.173` |
| `LLaDA C10 (EOSER)` | `min_gamma ∈ {0.2, 0.6, 0.8}` | `0, 0, 1` | `77, 89, 90` | **`17, 16, 17`** | `0.117, 0.110, 0.117` |
| `Dream C01 (TAPS, chưa scale)` | `sigma ∈ {0.05, 0.10, 0.30}` | **`74, 74, 74`** | `53, 53, 53` | **`7, 7, 7`** | `0.054, 0.054, 0.054` |
| `Dream C11 (E+T, chưa scale)` | `sigma ∈ {0.05, 0.10, 0.30}` | **`51, 52, 39`** | `64, 64, 67` | **`13, 13, 15`** | `0.092, 0.092, 0.104` |
| `LLaDA C11 (E+T)` | `sigma ∈ {0.05, 0.10, 0.30}` | `0, 0, 0` | `81, 84, 87` | **`16, 18, 19`** | `0.110, 0.123, 0.129` |

→ Không có giá trị siêu tham số nào giải quyết được nút thắt trên cả hai model.

### 3.3 `WS-2` (`fm4_30`): Song song `T = L/2`, chi phí `DAEDAL`, và **Lịch nhiễu thời gian `WS-2d`**

- **`Explicit LTR` suy giảm mạnh khi song song hóa `T = L/2` (`fm4_30`):** Dream `Rep4 = 12.84%`, `GeoPPL = 21.87`, `Trunc = 15.0%`, `NR = 0.263`; LLaDA `Rep4 = 5.06%`, `GeoPPL = 21.29`, `Trunc = 15.0%`, `NR = 0.225` — đều thua `entropy (ON, ON)` tại cùng `T = L/2` về `NR` (`0.325`) và `Trunc` (`0.0%–2.5%`).
- **Tách chi phí `DAEDAL` theo từng tác vụ (`Stage I`):**
  - `Dream`: `CovQA Mean NFE = 20.25` (`52.39s`) vs **`InfChat Mean NFE = 79.3` (`223.22s`)**.
  - `LLaDA`: `CovQA Mean NFE = 5.45` (`14.83s`) vs **`InfChat Mean NFE = 81.7` (`245.73s`)**.
- **`WS-2d` — Lịch nhiễu vị trí có đối chứng entropy $\widetilde{H}_\pi$ (`fm4_30`, `entropy + eos35`):**

> **Giải thích ngắn về `WS-2d` và $\widetilde{H}_\pi$:** Giải mã dLLM có 2 nguồn ngẫu nhiên độc lập — **`temperature`** (ngẫu nhiên khi rút *từ gì*) và **`alg_temp`** (ngẫu nhiên khi chọn *vị trí nào* được mở khóa trước). `WS-2d` giữ nguyên model, `temperature`, `eos35`, và cùng mức `alg_temp` trung bình `= 0.5`, **chỉ đổi thời điểm bật nhiễu vị trí**: `first_step` (chỉ bước 1), `low_to_high` (`0.0 → 1.0`, cuối câu mới xáo trộn), `high_to_low` (`1.0 → 0.0`, đầu câu khám phá đa bước rồi ổn định dần), và `const05` (đều `0.5`). **$\widetilde{H}_\pi \in [0, 1]$** là *entropy chuẩn hóa của phân phối chọn vị trí* (*normalized selection entropy*) đo lượng độ ngẫu nhiên thứ tự thực sự được tiêm vào suốt quỹ đạo — xác nhận `high_to_low` (`0.660–0.685`) và `low_to_high` (`0.605–0.610`) cùng ngân sách nhiễu, còn `first_step` gần như bằng `0` (`0.007`).

| Lịch trình | Dream `VS` | Dream `ValidPair` | Dream `Rep4%` | Dream $\widetilde{H}_\pi$ | LLaDA `VS` | LLaDA `ValidPair` | LLaDA `Rep4%` | LLaDA $\widetilde{H}_\pi$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `const00` (`alg_temp=0.0`) | `3.682` | `0.076` | `15.56%` | — | `3.419` | `0.062` | `10.34%` | — |
| **`first_step`** *(bước 1)* | `3.621` | `0.065` | **`21.30%`** | `0.007` | `3.456` | `0.063` | `10.41%` | `0.007` |
| `low_to_high` (`0.0 → 1.0`) | `3.790` | `0.068` | `14.83%` | `0.610` | `3.448` | `0.087` | `9.48%` | `0.605` |
| **`high_to_low` (`1.0 → 0.0`)** | **`4.114`** | `0.081` | `10.04%` | `0.660` | **`3.880`** | **`0.100`** | **`5.47%`** | `0.685` |
| `const05` (`0.5` đều) | `4.040` | **`0.096`** | **`7.49%`** | `0.692` | `3.745` | `0.098` | `8.11%` | `0.712` |
| `const10` (`alg_temp=1.0`) | `4.166` | `0.096` | `9.69%` | — | `3.857` | `0.082` | `5.71%` | — |

- Tương phản `WS-2d` trên `uncond_vs_05`: `Dream const05 vs low_to_high`: `diff = -0.251`, **`p_holm = 0.048`**; `Dream const05 vs first_step`: `diff = -0.420`, `p_raw = 0.0178` (`p_holm = 0.089`). **Vì sao mở thẳng sang Nhóm 5:** `first_step` thất bại vì chỉ 1 bước đầu là quá yếu (từ bước 2 quay về lối mòn tất định); `low_to_high` thua vì khi cuối câu mới xáo trộn thì khung đáp án đã bị khóa cứng từ pha sớm; **`high_to_low` thắng** vì khám phá thứ tự mở khóa ở **nhiều bước đầu** giúp rẽ nhánh nội dung trước khi canvas đóng khung — gợi ý trực tiếp tách và nghiên cứu sạch *thứ tự chọn vị trí* ở **Nhóm 5** (dù vẫn chưa tự xóa được lặp `5.5%–10.0%` khi còn đi kèm `eos35`).

### 3.4 Đối chiếu nhất quán với `official_baselines_b200` (`DEV` & `Phase C`, sau bản vá `4a7f3c2`)

*(Lưu ý ranh giới split: số liệu `Phase C` dưới đây là **external pre-authorized official baselines**, không dùng để tinh chỉnh phương pháp; chỉ dùng ở đây để kiểm tra chéo xem kết luận Failure Transmutation của Nhóm 4 có đứng vững trên code chính thức upstream hay không.)*

| Arm (upstream / paper) | `Dream DEV` (`SVP / Rep4 / R@8 / Acc / S24`) | `LLaDA DEV` (`SVP / Rep4 / R@8 / Acc / S24`) | `Dream Phase C` (`SVP / Rep4 / R@8 / Acc / S30`) | `LLaDA Phase C` (`SVP / Rep4 / R@8 / Acc / S30`) |
| :--- | :---: | :---: | :---: | :---: |
| `b0_det` *(tham chiếu)* | — | — | `0.081 / 1.16% / 5.95% / 50.9% / 89.8%` | `0.081 / 0.15% / 6.61% / 60.3% / 95.2%` |
| `official_eoser` | `0.108 / 3.49% / 4.31% / 54.4% / 85.2%` | `0.098 / 3.35% / 3.39% / 66.0% / 88.5%` | `0.076 / 5.96% / 6.45% / 54.0% / 88.5%` | `0.095 / 5.16% / 6.51% / 60.5% / 90.4%` |
| `official_taps` *(sau `4a7f3c2`)* | `0.095 / 1.60% / 6.27% / 56.7% / 91.9%` | `0.090 / 2.24% / 5.07% / 63.8% / 93.0%` | `0.081 / 3.35% / 7.40% / 48.0% / 91.0%` | `0.098 / 5.26% / 7.89% / 58.9% / 94.8%` |
| `official_daedal` | `0.082 / 1.17% / 5.93% / 63.3% / 91.4%` | `0.088 / 1.69% / 4.62% / 64.2% / 97.4%` | `0.064 / 3.04% / 8.92% / 66.3% / 86.9%` | `0.075 / 2.68% / 9.35% / 61.8% / 95.0%` |
| `official_tct` | `0.084 / 1.44% / 6.68% / 67.5% / 89.3%` | `0.095 / 1.68% / 4.86% / 64.4% / 94.8%` | `0.062 / 2.82% / 8.56% / 65.0% / 86.5%` | `0.088 / 3.37% / 8.88% / 61.6% / 94.0%` |
| `official_srd` *(greedy)* | `0.000 / 2.04% / 3.91% / 63.3% / 79.2%` | `0.000 / 1.51% / 2.77% / 63.3% / 100%` | `0.000 / 4.23% / 5.48% / 67.4% / 83.3%` | `0.000 / 4.92% / 4.74% / 62.1% / 93.3%` |
| **`egi_paper`** | `0.170 / 1.09% / 9.46% / 48.8% / 83.1%` | `0.165 / 1.20% / 10.14% / 60.0% / 87.0%` | `0.156 / 1.90% / 12.38% / 46.5% / 90.6%` | `0.146 / 1.39% / 11.83% / 56.3% / 90.6%` |
| **`official_tlc`** *(cầu nối Nhóm 5)* | `0.150 / 1.27% / 6.73% / 61.3% / 88.0%` | `0.150 / 1.25% / 6.81% / 66.0% / 91.9%` | `0.137 / 2.34% / 9.81% / 61.0% / 90.8%` | `0.136 / 1.91% / 9.34% / 60.6% / 92.5%` |

- **Xác nhận hoàn toàn:** Mọi bản chính thức (`EOSER`, `TAPS` sau vá scale, `DAEDAL`, `TCT`, `SRD`) đều tái khẳng định **Failure Transmutation**. `egi_paper` đẩy mạnh `SVP`/`R@8` nhưng đánh đổi rõ `Cov Acc` (`Dream 50.9% → 46.5%`, `LLaDA 60.3% → 56.3%`). **`official_tlc`** (nhiệt độ thứ tự vị trí $T_{\text{pos}}$) nổi bật nhất — nối trực tiếp sang **Nhóm 5**.

---

## 4. Đánh giá độ phủ Related Works & Phân loại khoảng trống khảo sát

Đối chiếu với [LITERATURE_SURVEY_2025_2026.md](../../LITERATURE_SURVEY_2025_2026.md) (`22` bài) và [references_v343.bib](../../v3.4.3_sw_vcd_acl2027/references_v343.bib), Nhóm 4 **đã phủ gọn 4/5 nhánh giải mã training-free** (*EOS suppression*, *variable-length*, *prompt perturbation*, *order/init*), nhưng **CHƯA phủ 100%** — chia rõ 3 nhóm:

- **Nhóm A — Đã có trong `official_baselines_b200`, cần đồng bộ vào mạch bài:**
  - **`TLC` & `TCT`** (*A Tale of Two Temperatures*, Olausson et al., `arXiv:2604.09921`): đặt `TCT` ở Nhóm 4 và **`TLC` làm cầu nối sang Nhóm 5**.
  - **`SRD`** (*Suppress-Release Decoding*, Fan et al., AAAI 2027, `arXiv:2612.16437`): đưa vào Nhóm 4, kèm lưu ý bản mặc định hiện là greedy (cần kiểm chứng bản stochastic ở §7).
- **Nhóm B — Đang THIẾU thực nghiệm trong toàn repo (xếp theo rủi ro phản biện):**
  1. **`FFS` (*Fork-First Sampling*, Che et al., `arXiv:2610.24795`) — Thiếu lớn nhất:** cùng phạm vi training-free `i.i.d.` single-sample và chính bài này đã nghiên cứu *sampler-induced homogenization* trên đúng **`Dream` & `LLaDA`**. Hiện chưa có trong `third_party/` hay `official_baselines_b200.yaml`.
  2. **`RPD` (*Reliable Parallel Decoding*, `arXiv:2609.36452`):** trì hoãn commit theo *cumulative prefix entropy* & độ ổn định theo tầng — đối thủ cơ chế gần nhất nếu Phase B dùng độ bất định tiền tố để hoãn ghi.
  3. **`ReMDM` / `ReMDM-cap`** (`arXiv:2503.00307`): đại diện cả nhánh *post-hoc remasking*; không bắt buộc trong Nhóm 4 nhưng phải giữ làm đối chứng khớp NFE ở Phase C.
  4. **Nhánh batch-coupled (`Self-Repulsive Sampling / SR`, Helcig & Jaggi, `arXiv:2609.39560`; `SAKE`, ICML 2026, `arXiv:2608.00024`):** phạt lặp *giữa $K$ quỹ đạo song song*. Lưu ý `SR` đã được partner cài tại [srep.py](../../../experiments/reach_dev/headstrat/srep.py); vì paper chính khóa chế độ **`i.i.d.` single-sample**, nên đặt ở Related Work / đối chiếu phụ Phase C thay vì trộn vào Nhóm 4.
- **Nhóm C — Khác phạm vi (chỉ khảo sát trong Related Work, KHÔNG chạy ở Nhóm 4):**
  - *Training-time:* `Rainbow Padding` (`ICLR 2026`, `2510.03680`), `VoidPadding` (`2606.17999`), `The Flexibility Trap / JustGRPO` (`ICML 2026`, `2601.15165`), `ForkGRPO` (`2609.39859`), `CJ-GRPO` (`2509.23924`).
  - *Mục tiêu/chi phí khác:* `IMH` (`COLM 2026`, `2604.00375`), `LR-DLLM` (`2602.07546`), `Survival-Guided Length Control` (`EMNLP 2026`, `2608.26374`), `Verbalized Sampling` (`2510.01171`), `SimpleStrat` (`NeurIPS 2024`).
  - *Đo lường / chẩn đoán hiện tượng:* `Artificial Hivemind` (`2025`), `NoveltyBench` (`COLM 2025`), `Sourati et al.` (`2508.01491`), `Wright et al.` (`EMNLP 2026`), `2604.16027` (*Post-Training Diversity Collapse*), `Fortier et al.` (`EMNLP 2026`), `Qiu et al.` (`2026`), `Yeom et al.` (`2608.05687`), `Re-evaluating Confidence Remasking` (`NeurIPS 2026`, `2606.12232`).

---

## 5. Tổng hợp Insight & Tag chi tiết

| Tag kỹ thuật | Vai trò paper | Kết luận ngắn gọn | Mức bằng chứng |
| :--- | :--- | :--- | :--- |
| `FAILURE_TRANSMUTATION` | `PROBLEM_MOTIVATION` · `CONTROL_GUARDRAIL` | Kiểm toán 3 trục tự động xác nhận **`0/16` cấu hình dLLM** ở Phase A đạt đồng thời mọi rào chắn, trong khi `2/2` AR Instruct đạt 100%. | Rất mạnh (`val_unseen` + `24q` + `Short32` + upstream cross-check). |
| `HYPERPARAM_INVARIANCE_E2` | `CONTROL_GUARDRAIL` | Quét `min_gamma ∈ [0.2..0.8]` (`C10`) và `sigma ∈ [0.05..0.30]` (`C01/C11`) không giải quyết được nút thắt (`LLaDA C10`: `16–17`, `C11`: `16–19`). | Xác nhận định lượng (`15` runs `E2`). |
| `EOSER_HIDDEN_COST` | `PROBLEM_MOTIVATION` | `EOSER` xóa rỗng nhưng kéo tụt `CovQA` (`22 → 17` LLaDA, `25 → 22` Dream), tăng `Rep4%` (`Dream 6.43%`, `p_holm = 0.0336`) và trượt `Short32` (`0.792`). | Mạnh (`E1` Holm + upstream `official_eoser`). |
| `DAEDAL_OPEN_NFE_AND_SVP_BOTTLENECK` | `CONTROL_GUARDRAIL` | `DAEDAL` giữ sạch `Short`/`Rep4%` nhưng `Inf SVP` thấp (`0.074/0.090`) và phình NFE bài toán mở (`79.3/81.7` vs `20.25/5.45` CovQA). | Xác nhận rõ qua Stage I & upstream. |
| `LTR_PARALLEL_DEGRADATION` | `CONTROL_GUARDRAIL` | Khi song song hóa `T = L/2`, `Explicit LTR` gãy `Rep4%` (`5.87%–12.84%`) và `GeoPPL` (`18.2–35.2`). | Rõ trên cả `fm4_30` và `val_unseen`. |
| `EARLY_ORDER_NOISE_INSIGHT` | `METHOD_DESIGN_INSIGHT` | `WS-2d` chứng minh khám phá đa bước pha sớm (`high_to_low`) thắng `low_to_high` (`p_holm = 0.048` Dream `const05 vs l2h`) và `first_step`. | Sàng lọc `fm4_30` (`n=10`); nên kiểm chứng thêm trên `val_unseen` nếu lên Main. |
| `OFFICIAL_UPSTREAM_CONSISTENCY` | `CONTROL_GUARDRAIL` | `official_eoser`, `official_daedal`, `official_taps` (sau `4a7f3c2`), `official_tct`, `official_srd` đều lặp lại đúng bức tranh Failure Transmutation; `official_tlc` là đối thủ mạnh nhất. | Rất mạnh (`DEV` + `Phase C`). |
| `RELATED_WORK_COVERAGE_AUDIT` | `CONTROL_GUARDRAIL` | Đã phủ 4/5 nhánh training-free; lỗ hổng lớn nhất còn thiếu là **`FFS` (`arXiv:2610.24795`)** (cộng `RPD`, `ReMDM-cap`, `SRD` stochastic). | Đã đối chiếu đầy đủ 22 bài & `third_party/`. |

---

## 6. Phân định vai trò bố cục Paper: Main §3.3 (Phase A) vs. Main §6 (Phase C) vs. Appendix

Để **tránh dẫm chân** giữa bảng chẩn đoán ở §3 và bảng benchmark chính ở §6 (đồng thời tránh mâu thuẫn giữa bản port nội bộ Phase A với code chính thức upstream ở Phase C sau commit `4a7f3c2`), toàn bộ nội dung Nhóm 4 được tách rành mạch thành 4 tầng:

| Tầng đặt nội dung | Hạng mục cụ thể | Lý do tách riêng (0% trùng lặp) |
| :--- | :--- | :--- |
| **Main §3.3 *(Phase A · Nhóm 4)*** | Chỉ giữ **stress-test cơ chế nội bộ** (1 đoạn + 1 bảng/hình gọn): **`const05 / ON+ON`** (phá `short_suite = 0.005`), **`Explicit LTR (T=L/2)`** (gãy `Rep4%`/`GeoPPL`), **`WS-2d`** (`high_to_low > low_to_high > first_step`) → khóa **5 Guardrails** và dẫn sang **Nhóm 5** | Phase C **không chạy** `const05`, `ON+ON`, `Explicit LTR`, `WS-2d` — thuần chẩn đoán cơ chế, 0% trùng bảng đối thủ |
| **Main §6 *(Phase C — 1 bảng duy nhất)*** | Toàn bộ **đối thủ từ literature trên `test_unseen` (`95q / 50q / 30q`)** theo 1 chuẩn code chính thức: `b0_det`, `official_eoser`, `official_taps` *(post-`4a7f3c2`)*, `official_daedal`, `official_tct`, `official_tlc`, `official_srd` *(+ bản stochastic)*, `egi_paper`, **`FFS`**, **`ReMDM-cap`** (và **`RPD`** nếu cần) + **Method của ta** | Chỉ xuất hiện **đúng 1 lần** bằng 1 chuẩn code chính thức duy nhất; không tốn GPU chạy lặp ở Phase A |
| **Appendix** | Bảng đầy đủ **`E2` sweep (`15` runs)**, **`WS-2` (`fm4_30`)**, **`Short24 / Short32`**, **`DAEDAL` per-task NFE**, **`DEV` (`30q`) official baselines**, **`egi_paper_t06`** | Đảm bảo minh bạch, tái lập và trả lời phản biện chi tiết mà không làm loãng 8 trang Main |
| **Kho nội bộ *(không đưa vào bài)*** | Bản port lịch sử `C01 / C11` *(chưa scale `sigma` trên Dream)*, mã cổng nội bộ `State 4` | Lưu provenance trong `docs/paper_story/`; không đặt cạnh `official_taps` đã vá scale ở Phase C |

---

## 7. Phạm vi kết luận, giới hạn & Problem bàn giao sang Nhóm 5

- **Khẳng định được & Khóa Guardrail cho Phase B:** Mọi hướng sửa decoder hiện có đều vướng chuyển hóa lỗi; phương pháp mới ở Phase B bắt buộc đồng thời đạt: **`CovQA Coverage ↑` + `InfChat SVP ↑` + giữ `Accuracy` + `Rep4% < 2%` + `Short32 ≥ 0.85` + không phình `NFE`**.
- **Giới hạn trung thực:** `WS-2` & `WS-2d` chạy trên `fm4_30` (`n = 10` prompt mỗi bài toán); `Explicit LTR` chưa có `short_suite`; `official_srd` hiện chạy mặc định greedy; `FFS` chưa có trong repo.
- **Problem bàn giao sang Nhóm 5:** *Vì `WS-2d` (`high_to_low`) và `official_tlc` là hai tín hiệu hứa hẹn duy nhất, khi giữ nguyên luật lấy mẫu token và không phá `<eos>`, **riêng việc đổi thứ tự chọn vị trí ghi token** thay đổi quỹ đạo và độ phủ ra sao — trên cả full-canvas (`Dream`, `LLaDA`) lẫn block-diffusion (`LLaDA2.0-mini`, `SDAR`)?*

---

## 8. Đề xuất bổ sung thực nghiệm (GPU) — Phân định rõ Phase A vs. Phase B/C

| Ưu tiên | Hạng mục bổ sung | Thuộc giai đoạn nào | Thiết lập cụ thể (Tầng 1: `Dream`, `LLaDA`) | Lý do / Phản biện đóng được |
| :-: | :--- | :---: | :--- | :--- |
| **1 (Quan trọng nhất)** | **Cài đặt & chạy `FFS` (*Fork-First Sampling*, `arXiv:2610.24795`)** | **Phase B/C** *(`official_baselines_b200.yaml`, chạy 1 lần)* | Chạy đối chứng `FFS` training-free `i.i.d.` trên `DEV/VAL` & `Phase C` cùng ngân sách NFE *(KHÔNG chạy lặp ở Phase A)* | **Đóng lỗ hổng Related Work lớn nhất** — chính bài `FFS` nghiên cứu *sampler-induced homogenization* trên đúng `Dream` & `LLaDA` |
| **2** | **Công bằng hóa `SRD` & tách biến `EGI`** | **Phase B/C** *(`official_baselines_b200.yaml`, chạy 1 lần)* | Chạy **`SRD` bản stochastic** (`T=0.6, top-p=0.95`) và **`egi_paper_t06`** *(đã cấu hình sẵn trong `official_baselines_b200.yaml`)* | Tránh phản biện so greedy (`SVP = 0.0000`) với stochastic, và tách tác động bước 1 của `EGI` khỏi nhiệt độ khởi tạo cao `T_init = 0.9` |
| **3** | **Đồng bộ `short_suite` & `val_unseen` cho stress-test cơ chế** | **Phase A · Nhóm 4** | Bổ sung **`short_suite`** cho `Explicit LTR`; kiểm chứng lại `WS-2d` (`high_to_low` vs `low_to_high`) trên **`val_unseen 20q`** nếu đưa bảng `WS-2d` vào Main | Lấp ô trống `None` của `Explicit LTR` và nâng lực thống kê `WS-2d` từ `n=10` lên `n=20` |
| **4** | **Hoàn thiện nhánh tiền tố & remasking** | **Phase B/C** *(theo ranh giới đã khóa)* | **`RPD`** (`arXiv:2609.36452`) nếu phương pháp Phase B dùng độ bất định tiền tố; **`ReMDM-cap`** (`arXiv:2503.00307`) khớp NFE ở Phase C | Khép kín 5/5 cụm trong [LITERATURE_SURVEY_2025_2026.md](../../LITERATURE_SURVEY_2025_2026.md) |
