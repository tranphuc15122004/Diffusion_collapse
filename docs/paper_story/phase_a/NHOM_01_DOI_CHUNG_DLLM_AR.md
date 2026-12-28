# Phase A · Nhóm 1 — Đối chứng độ phủ giữa dLLM và AR (`Matched-Temperature Control`)

## 0. Thẻ phân loại & Gán nhãn (`Dossier Card`)

| Trường | Nội dung |
| :--- | :--- |
| **Mã nhóm** | `PHASE_A · NHÓM 1` |
| **Tên nhóm** | Đối chứng độ phủ đáp án giữa dLLM và AR ở nhiệt độ khớp (`Matched-Temperature Control`) |
| **Nhãn vai trò chính (`Story Role`)** | **`PROBLEM_MOTIVATION`** — Thiết lập hiện tượng & gợi mở vấn đề cốt lõi của paper |
| **Nhãn vai trò phụ** | **`CONTROL_GUARDRAIL`** — Loại trừ nghi vấn lệch nhiệt độ và kiểm tra tính bền vững khi bật bộ xử lý `<eos>` chuẩn (`+EOSER`) |
| **Mức bằng chứng (`Evidence Grade`)** | `CORE_MAIN_TABLE` *(mạnh nhất ở 2 cặp Base & kiểm soát khớp nhiệt độ; lưu ý giới hạn `N = 20` câu `val_unseen` và `CROSS_CHECKPOINT`)* |
| **Vị trí dự kiến trong paper (`Paper Slot`)** | Section 2/3 — *Empirical Motivation: Establishing the Coverage Gap* (bảng chính đối chứng Base/Instruct + hình scaling `K = 8 → 32`) |
| **Thẻ phạm vi kỹ thuật (`Scope Tags`)** | `BASE_VS_AR` · `MATCHED_TEMPERATURE` · `EQUAL_HIT_CONCENTRATION` · `INSTRUCT_DECODER_DEPENDENT` · `EOSER_HIDDEN_COST` · `CROSS_CHECKPOINT_OPEN_ATTRIBUTION` |
| **Nguồn số liệu gốc** | [MATCHED_TEMP_REPORT.md](../../../results/phase_b_matched_temp/MATCHED_TEMP_REPORT.md) · [matched_temp_report.json](../../../results/phase_b_matched_temp/matched_temp_report.json) *(thư mục lịch sử mang tên `phase_b_matched_temp`, nhưng thuộc **Phase A** theo quy ước 3 phase hiện tại)* |

> **Quy ước bộ nhãn vai trò (`Story Role`) dùng xuyên suốt các nhóm thực nghiệm:**
> `PROBLEM_MOTIVATION` (chứng minh/gợi mở vấn đề) · `MECHANISM_DIAGNOSIS` (bóc tách cơ chế gây lỗi) · `METHOD_DESIGN_INSIGHT` (gợi ý hướng giải quyết / thiết kế thuật toán) · `CONTROL_GUARDRAIL` (loại trừ giả thuyết nhiễu / rào chắn an toàn) · `METHOD_VALIDATION` (kiểm chứng hiệu quả phương pháp).

---

## TL;DR *(Đoạn mô tả ngắn để lắp ghép câu chuyện paper)*

Nhóm thực nghiệm này đối chứng trực tiếp hai cặp dLLM–AR cùng quy mô tham số (**Dream-7B vs. Qwen2.5-7B** và **LLaDA-8B vs. Llama-3.1-8B**, cả bản **Base** lẫn **Instruct**) trên 20 câu **CoverageQA `val_unseen`** khi khớp nhiệt độ lấy mẫu token (`T ∈ {0.6, 1.0}`, `top-p = 0.95`, `K = 8` và mở rộng `K = 32`). Kết quả cho thấy **khoảng cách độ phủ đã xuất hiện rõ rệt ngay từ bản Base**: điển hình nhất là `LLaDA Base` so với `Llama Base` ở `T = 1.0` có số lượt đúng gần như bằng nhau (**84 vs 83 / 160 lượt**), nhưng số nhóm đáp án đúng kém hơn một nửa (**27 vs 56**; sau khi cân bằng lượt đúng riêng từng câu vẫn chênh **23.14 vs 39.00**, `p_sign_flip = 0.0092`, `Recall@8 p_holm = 0.0091`). Phát hiện này bác bỏ giả thuyết cho rằng sự suy giảm độ phủ chỉ đến từ lệch nhiệt độ hoặc từ bước instruction tuning, đồng thời cho thấy cả việc **tăng nhiệt độ** (`0.6 → 1.0`), **tăng số lượt sinh** (`K = 8 → 32`), lẫn **bật bộ xử lý `<eos>` training-free phổ biến (`+EOSER`, Yang et al., 2025)** đều không khép được khoảng cách — ngược lại `+EOSER` còn làm giảm số nhóm đúng và tăng `Rep4%`. Vì đối chiếu chéo checkpoint chưa tách được phần chênh do huấn luyện hay do giải mã, Nhóm 1 đóng vai trò bàn đạp đặt trực tiếp câu hỏi mở sang các nhóm chẩn đoán giữ nguyên trọng số checkpoint.

---

## 1. Câu hỏi nghiên cứu & Vị trí trong mạch lập luận

Nhóm 1 trả lời 3 câu hỏi nền tảng trước khi đi sâu vào cơ chế giải mã:
1. Ở cùng bộ câu hỏi, cùng số lượt lấy mẫu và **cùng nhiệt độ token**, dLLM có tìm được ít nhóm đáp án đúng hơn AR không?
2. Khoảng cách đó có biến mất sau khi **cân bằng số lượt đúng theo từng câu hỏi** (*equal-hit rarefaction*) không, hay các lượt đúng của dLLM bị cô đặc vào ít nhóm đáp án hơn?
3. Xu hướng thay đổi thế nào giữa bản **Base**, bản **Instruct `Default`**, và bản **Instruct `+EOSER`**?

**Dòng lịch sử dẫn tới bộ số liệu chuẩn `Card 1`:** Pilot `R5` đặt câu hỏi trên `Dream/Qwen` → `Wave A1` mở rộng sang `LLaDA/Llama` → `B0` bổ sung đối chứng Base trên `val_unseen` → `Card 1` hoàn tất ma trận khớp nhiệt độ `T ∈ {0.6, 1.0}` và scaling `K = 8 → 32`. Mọi số liệu bên dưới trích từ `Card 1`.
[Pilot R5](../../R5_PILOT_FULL_REPORT.md#L64) · [Wave A1](../../PHASE_A_FINAL_DIAGNOSTIC_REPORT.md#L50) · [B0](../../PHASE_A_FINAL_REPORT.md#L12) · [Card 1](../../../results/phase_b_matched_temp/MATCHED_TEMP_REPORT.md)

---

## 2. Thiết kế thực nghiệm chi tiết

| Thành phần | Thiết lập |
| :--- | :--- |
| **Cặp đối chiếu** | `Dream-7B / Qwen2.5-7B` và `LLaDA-8B / Llama-3.1-8B` |
| **Phiên bản mô hình** | **Base vs. Base** (dLLM `Default`) và **Instruct vs. Instruct** (dLLM `Default` và `+EOSER`) |
| **Dữ liệu & Prompt** | 20 câu **CoverageQA `val_unseen`**, định dạng `unified_fewshot` đồng nhất cho AR/dLLM/Base/Instruct |
| **Ngân sách & Nhiệt độ** | `K = 8` lượt/câu (160 lượt/cấu hình), `T ∈ {0.6, 1.0}`, `top-p = 0.95`, native `BF16` |
| **Quy mô ma trận** | 20 cấu hình chính (`8 Base + 12 Instruct`) + phân tích mở rộng `K = 8 → 32` cho 8 cấu hình Instruct |
| **Phép đo** | `Hits / 160`, `Distinct Groups` (cộng trên 20 câu), `Recall@8` (trung bình theo câu), `Equal-Hit Rarefaction`, `Rep4%`, `SymValidPair` (INFINITY-CHAT), `ShortComp` |

### Quy ước tên decoder dLLM trong Nhóm 1
- **`Default`** *(mã lưu trữ trong JSON/báo cáo gốc: `C00`)*: decoder mặc định của dLLM, không áp dụng can thiệp `<eos>` ngoài quy tắc gốc.
- **`+EOSER`** *(mã lưu trữ trong JSON/báo cáo gốc: `C10`; nguồn: **Yang, Chen, Hu, & Shao, 2025**, [arXiv:2509.23924](https://arxiv.org/abs/2509.23924))*: kỹ thuật training-free giảm điểm tin cậy của các vị trí đang dự đoán `<eos>` theo lịch tuyến tính (`gamma: 0.4 → 1.0`), **không chỉnh sửa logits lấy mẫu token**.
- **Vì sao đưa `+EOSER` vào nhánh Instruct?** Để kiểm chứng xem một giải pháp xử lý `<eos>` chuẩn, an toàn (`0/160` lượt rỗng, `ShortComp ≥ 0.875`) có giúp dLLM Instruct bắt kịp AR về độ phủ hay không — hay chính việc can thiệp `<eos>` lại tạo ra chi phí ẩn.

*Ghi chú provenance:* Nhóm 1 **không chạy `TAPS`**; các ký hiệu `C00`/`C10` trong JSON và báo cáo gốc chỉ là mã thư mục kế thừa từ bảng đặt tên chung của repo.

---

## 3. Kết quả định lượng chi tiết

### 3.1 Base vs. Base (`K = 8`, 160 lượt/cấu hình)

Cột cân bằng lượt đúng lấy $m_q = \min(\text{hits}_{\text{dLLM}}(q), \text{hits}_{\text{AR}}(q))$ ở **từng câu hỏi**, tính số nhóm đúng kỳ vọng (hypergeometric rarefaction) rồi cộng trên 20 câu. `n_info` là số câu có $m_q \ge 2$ (thực sự phân biệt được mức độ lặp).

| Cặp Base (`dLLM / AR`) | Temp | Lượt đúng (`Hits/160`) | Nhóm đúng quan sát | Matched hits (`n_info`) | Nhóm kỳ vọng sau cân bằng | *p* sign-flip (Rarefaction) | Recall@8, *p* Holm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dream / Qwen | 0.6 | 92 / 114 | **17 / 43** | 85 (`12/20`) | **17.00 / 29.91** | **0.0286** | **0.0084** |
| Dream / Qwen | 1.0 | 101 / 109 | **23 / 50** | 86 (`14/20`) | **21.89 / 39.22** | **0.0090** | 0.5585 |
| LLaDA / Llama | 0.6 | 83 / 100 | **21 / 44** | 64 (`11/20`) | **20.01 / 28.65** | 0.1222 | 0.0528 |
| LLaDA / Llama | 1.0 | 84 / 83 | **27 / 56** | 61 (`11/20`) | **23.14 / 39.00** | **0.0092** | **0.0091** |

- Cả **4/4** đối chiếu Base đều cùng chiều (dLLM thấp hơn AR trên cả nhóm quan sát lẫn nhóm kỳ vọng sau cân bằng lượt đúng).
- **2/4** đối chiếu đạt `p_holm < 0.05` trên `Recall@8`, và **3/4** đối chiếu đạt `p_sign_flip < 0.05` trên `equal-hit rarefaction`.

### 3.2 Instruct vs. Instruct (`K = 8`) và chi phí ẩn của `+EOSER`

Ô bảng ghi: **`Nhóm đúng` (`Lượt đúng / 160`)**.

| Cặp Instruct (`dLLM / AR`) | Temp | dLLM `Default` | dLLM `+EOSER` | AR Instruct |
| :--- | :---: | :---: | :---: | :---: |
| Dream / Qwen | 0.6 | 25 (`94`) | 22 (`105`) | 22 (`106`) |
| Dream / Qwen | 1.0 | 31 (`85`) | 22 (`95`) | 32 (`105`) |
| LLaDA / Llama | 0.6 | 22 (`99`) | 17 (`81`) | 32 (`92`) |
| LLaDA / Llama | 1.0 | 30 (`98`) | 23 (`95`) | 43 (`85`) |

- **Đối chiếu `+EOSER` vs. AR Instruct:** nổi bật nhất là **`LLaDA +EOSER` vs. `Llama AR` ở `T = 1.0`** — sau cân bằng lượt đúng (`eq_hits = 76`, `n_info = 13`), số nhóm kỳ vọng là **21.25 vs 38.00** (`p_sign_flip = 0.0254`; `ΔRecall@8 = −0.036`, `p_raw = 0.0179`, `p_holm = 0.1611`). Ba cặp còn lại không đạt ngưỡng ý nghĩa (`p_holm = 0.3704–1.0000`, `p_sign_flip = 0.1974–0.7227`).
- **Tương phản ghép cặp `+EOSER − Default` (họ Holm riêng):** số nhóm đúng giảm ở cả 4 ô (nhóm kỳ vọng sau cân bằng: Dream `19.51 vs 23.00` tại `0.6` và `19.25 vs 27.00` tại `1.0`; LLaDA `16.60 vs 19.75` tại `0.6` và `23.00 vs 27.78` tại `1.0`; `p_holm` trên `Recall@8` từ `0.0676` đến `0.5648`), đồng thời **làm tăng `Rep4%` có ý nghĩa thống kê ở cả 4 cặp**:
  - `Dream @ 0.6`: `ΔRep4 = +0.0576` (`p_raw = 0.0025`)
  - `Dream @ 1.0`: `ΔRep4 = +0.0060` (`p_raw = 0.0302`)
  - `LLaDA @ 0.6`: `ΔRep4 = +0.0210` (`p_raw = 0.0060`)
  - `LLaDA @ 1.0`: `ΔRep4 = +0.0092` (`p_raw = 0.0365`)

### 3.3 Độ nhạy theo nhiệt độ (`T = 0.6 → 1.0`)

- **AR Instruct** mở rộng độ phủ rõ rệt theo `equal-hit rarefaction`: `Llama AR +0.45 grps/q` (`p_sign_flip = 0.0230`), `Qwen AR +0.25 grps/q` (`p_sign_flip = 0.0128`).
- **Cả 4 cấu hình dLLM** (`Dream Base`, `LLaDA Base`, `Dream +EOSER`, `LLaDA +EOSER`) đều **không** đạt mức tăng có ý nghĩa thống kê (`p_sign_flip = 0.5021–1.0000`, `p_holm = 0.6269–1.0000`). Đáng chú ý, **`Dream +EOSER` bị khóa cứng ở `22 → 22` nhóm** (`ΔRecall = 0.000`, `p = 1.0000`).

### 3.4 Mở rộng số lượt sinh `K = 8 → 32` (Instruct, CoverageQA `val_unseen`)

| Cấu hình | Temp | `K = 8` | `K = 16` | `K = 24` | `K = 32` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Dream +EOSER` | 0.6 | 21.52 | 25.17 | 27.52 | **29.00** |
| `Qwen AR` | 0.6 | 20.94 | 23.19 | 24.64 | **26.00** |
| `LLaDA +EOSER` | 0.6 | 17.41 | 19.56 | 20.90 | **22.00** |
| `Llama AR` | 0.6 | 30.86 | 38.69 | 43.65 | **47.00** |
| `Dream +EOSER` | 1.0 | 22.42 | 26.56 | 29.11 | **31.00** |
| `Qwen AR` | 1.0 | 31.14 | 39.46 | 44.84 | **49.00** |
| `LLaDA +EOSER` | 1.0 | 23.99 | 29.99 | 34.01 | **37.00** |
| `Llama AR` | 1.0 | 45.83 | 64.54 | 76.97 | **86.00** |

Ở `T = 1.0`, tăng ngân sách lấy mẫu lên `4×` **không thu hẹp được khoảng cách** (`Dream 31 vs Qwen 49`; `LLaDA 37 vs Llama 86`).

---

## 4. Tổng hợp Insight & Tag chi tiết

| Tag kỹ thuật | Vai trò paper | Kết luận ngắn gọn | Mức bằng chứng |
| :--- | :--- | :--- | :--- |
| `BASE_VS_AR` · `MATCHED_TEMPERATURE` | `PROBLEM_MOTIVATION` | Khoảng cách độ phủ xuất hiện ngay từ bản **Base** ở cùng nhiệt độ trên cả 2 cặp khảo sát, trước instruction tuning. | Mạnh trên 2 cặp (`2/4 p_holm < 0.05` Recall@8; `4/4` cùng chiều). |
| `EQUAL_HIT_CONCENTRATION` | `PROBLEM_MOTIVATION` | Sau khi khớp số lượt đúng riêng từng câu (`11–14` câu thông tin), các lượt đúng của dLLM vẫn tập trung vào ít nhóm hơn AR. | Mạnh (`3/4 p_sign_flip < 0.05`; rõ nhất `LLaDA/Llama @ 1.0`: `23.14 vs 39.00`). |
| `TEMP_AND_K_INSENSITIVITY` | `CONTROL_GUARDRAIL` | Tăng nhiệt độ (`0.6 → 1.0`) hoặc tăng `K` (`8 → 32`) không giải quyết được khoảng cách ở `T = 1.0` (`Dream +EOSER` khóa cứng `22 → 22`). | Xác nhận định lượng (`p_sf = 0.50–1.00` ở dLLM vs `0.013–0.023` ở AR). |
| `INSTRUCT_DECODER_DEPENDENT` · `EOSER_HIDDEN_COST` | `CONTROL_GUARDRAIL` · `PROBLEM_MOTIVATION` | Sang Instruct, độ phủ phụ thuộc decoder: `+EOSER` giữ `0/160` rỗng nhưng kéo tụt số nhóm ở cả 4 ô và tăng `Rep4%` có ý nghĩa thống kê (`p_raw = 0.0025–0.0365`). | Định lượng rõ ở `Rep4%`; xu hướng giảm độ phủ nhất quán (`p_holm = 0.068–0.565`). |
| `CROSS_CHECKPOINT_OPEN_ATTRIBUTION` | `CONTROL_GUARDRAIL` | Phép so dLLM vs AR đồng thời đổi checkpoint, lịch sử huấn luyện và cơ chế sinh — chưa định lượng riêng đóng góp của decoder. | Giới hạn thiết kế cần giữ trung thực khi viết paper. |

---

## 5. Phạm vi kết luận, giới hạn & Problem bàn giao sang Nhóm tiếp theo

- **Khẳng định được:** Trên hai cặp Base đã khảo sát ở nhiệt độ khớp, dLLM có độ phủ thấp hơn và cô đặc đáp án hơn AR; hiện tượng không tự biến mất khi tăng nhiệt độ, tăng `K`, hay bật `+EOSER`.
- **Chưa khẳng định được (giới hạn trung thực):** So sánh chéo checkpoint chưa tách riêng huấn luyện vs. giải mã; mới khớp số lượt lấy mẫu chứ chưa khớp FLOPs/NFE; kích thước mẫu `N = 20` câu `val_unseen` (`11–14` câu có `m_q ≥ 2` trong phép cân bằng lượt đúng).
- **Problem bàn giao cho các nhóm tiếp theo trong Phase A:** *Khi giữ nguyên trọng số checkpoint, câu hỏi và số lượt lấy mẫu, cơ chế giải mã nào gây ra sự tập trung đáp án (số lượt đúng vs. độ phủ, quy tắc dừng `<eos>`, thứ tự mở khóa token) và đổi decoder có khôi phục được bao nhiêu độ phủ?*
- **Khi nào cần bổ sung:** Nếu paper muốn mở rộng khẳng định sang "mọi dLLM nói chung" (cần thêm cặp checkpoint độc lập) hoặc đưa bảng đối chứng vào đánh giá quy mô lớn (chuyển sang tập test khóa ở Phase C).
