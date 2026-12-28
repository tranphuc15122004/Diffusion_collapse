# Hồ sơ câu chuyện Paper (`docs/paper_story/`)

Thư mục này tập trung toàn bộ **hồ sơ phân loại, gán nhãn và TL;DR** cho từng nhóm thực nghiệm để dễ kiểm soát mức bằng chứng và lắp ghép mạch lập luận cho paper.

## 1. Quy ước 3 Phase

| Phase | Phạm vi | Thư mục con |
| :--- | :--- | :--- |
| **Phase A** | Toàn bộ thực nghiệm chẩn đoán và insight *(gồm cả các kết quả nằm ở thư mục lịch sử như `phase_b_matched_temp`)* | `phase_a/` |
| **Phase B** | Phát triển phương pháp và thực nghiệm trên `Dev` | `phase_b/` *(tạo khi có nhóm đầu tiên)* |
| **Phase C** | Đánh giá đầy đủ mọi khía cạnh cần thiết và hoàn thiện paper | `phase_c/` *(tạo khi có nhóm đầu tiên)* |

## 2. Bộ 5 nhãn vai trò chuẩn (`Story Role`)

- **`PROBLEM_MOTIVATION`** — Thiết lập hiện tượng & gợi mở vấn đề cốt lõi của paper
- **`MECHANISM_DIAGNOSIS`** — Bóc tách cơ chế gây lỗi / suy giảm độ phủ
- **`METHOD_DESIGN_INSIGHT`** — Gợi ý hướng giải quyết hoặc trực giác thiết kế thuật toán
- **`CONTROL_GUARDRAIL`** — Loại trừ giả thuyết nhiễu / kiểm tra tính bền vững & rào chắn an toàn
- **`METHOD_VALIDATION`** — Kiểm chứng hiệu quả phương pháp đề xuất

## 3. Quy ước Ma trận Model 3 Tầng *(áp dụng linh hoạt theo nhóm)*

Thống nhất theo phạm vi paper ([03_EXPERIMENTAL_SYSTEM_MODELS_DATASETS_METRICS_V3.4.2.md](../v3.4.3_sw_vcd_acl2027/03_EXPERIMENTAL_SYSTEM_MODELS_DATASETS_METRICS_V3.4.2.md) và [official_baselines_b200.yaml](../../configs/official_baselines_b200.yaml)): **chỉ chạy những tầng model thực sự cần cho câu hỏi nghiên cứu của từng nhóm**, và ghi rõ lý do loại trừ các tầng còn lại ngay trong `Dossier Card` của nhóm đó.

| Tầng | Bộ model | Vai trò | Áp dụng khi nào |
| :--- | :--- | :--- | :--- |
| **Tầng 1 — Lõi chính (`Core dLLMs`)** | `Dream-v0-Instruct-7B` · `LLaDA-8B-Instruct` | Trục chính full-canvas (AR-init vs. from-scratch) | Bắt buộc ở mọi nhóm Phase A / B / C |
| **Tầng 2 — Đối chứng nguồn gốc** | `Dream/LLaDA Base` · `Qwen2.5-7B` & `Llama-3.1-8B` (Base/Inst AR) | Tách pre-training / SFT & tham chiếu trần AR | Nhóm đối chứng chéo (Nhóm 1, 2) và tham chiếu nếu cần |
| **Tầng 3 — Khái quát hóa kiến trúc** | `inclusionAI/LLaDA2.0-mini` (`b=32`) · `JetLM/SDAR-8B-Chat-b32` (`b=32`) | Kiểm tra chuyển giao sang block-diffusion | Nhóm thứ tự/quỹ đạo (Nhóm 5) & transfer check |

## 4. Mục lục các nhóm đã xử lý

| Mã nhóm | Hồ sơ chi tiết | Nhãn vai trò (`Story Role`) | Mức bằng chứng | Tóm tắt 1 câu |
| :--- | :--- | :--- | :--- | :--- |
| **Phase A · Nhóm 1** | [NHOM_01_DOI_CHUNG_DLLM_AR.md](./phase_a/NHOM_01_DOI_CHUNG_DLLM_AR.md) | `PROBLEM_MOTIVATION` · `CONTROL_GUARDRAIL` | `CORE_MAIN_TABLE` | Khoảng cách độ phủ dLLM vs. AR đã xuất hiện ngay từ bản **Base** ở nhiệt độ khớp (`LLaDA Base` vs. `Llama Base` @ `T=1.0`: 84 vs 83 lượt đúng nhưng 27 vs 56 nhóm) và không biến mất khi tăng `T`, tăng `K = 8→32`, hay bật `+EOSER`. |
| **Phase A · Nhóm 2** | [NHOM_02_TACH_LUOT_DUNG_VA_DO_PHU.md](./phase_a/NHOM_02_TACH_LUOT_DUNG_VA_DO_PHU.md) | `MECHANISM_DIAGNOSIS` · `CONTROL_GUARDRAIL` | `CORE_MAIN_TABLE` | Trên cùng trọng số dLLM, suy giảm độ phủ tách thành **Yield Loss** (ngay trên `Default C00` ở `InfChat`, và `Dream C11` bắt kịp `C00` `30 vs 30` ở `K=32`) vs. **Hard Concentration** (`LLaDA C11`: `76.9%` 1-mode collapse @ `K=8`, kẹt `22` vs `45` nhóm của `const05` @ `K=32`, khớp `T=0.6` gần sát `Llama-AR = 47`). |
| **Phase A · Nhóm 3** | [NHOM_03_CAN_THIEP_EOS.md](./phase_a/NHOM_03_CAN_THIEP_EOS.md) | `MECHANISM_DIAGNOSIS` · `METHOD_DESIGN_INSIGHT` · `CONTROL_GUARDRAIL` | `CORE_MECHANISM` | Chỉ dùng Tầng 1 (`Dream`, `LLaDA`): lan truyền `<eos>` hai chiều gây cắt cụt câu mở ở tập nội biên (`InfChat`), nhưng chặn `<eos>` (`LLaDA CovQA`: `16 → 18` nhóm) hay cấm `pos 0` (`Clean%`/`SVP`/`distinct_k_valid` đứng yên 100%) đều không mở khóa độ phủ; kiểm toán tách biên cũng đính chính `Cutoff`/`Rep4%` cao cũ là do fork biên phải. |
| **Phase A · Nhóm 4** | [NHOM_04_DANH_DOI_DECODER.md](./phase_a/NHOM_04_DANH_DOI_DECODER.md) | `PROBLEM_MOTIVATION` · `CONTROL_GUARDRAIL` · `METHOD_DESIGN_INSIGHT` | `CORE_MAIN_TABLE` | Kiểm toán 3 trục xác nhận **`0/16` cấu hình dLLM** đạt đồng thời mọi rào chắn (*Failure Transmutation*); đã tách sạch vai trò: giữ stress-test cơ chế (`const05/ON+ON`, `Explicit LTR`, `WS-2d`) ở **Main §3.3**, đẩy toàn bộ bảng đối thủ literature chính thức & bổ sung **`FFS` (`arXiv:2610.24795`)** sang **Main §6 (Phase C)**, và `E2`/chi tiết xuống **Appendix**. |
| **Phase A · Nhóm 5** | [NHOM_05_THU_TU_VA_QUY_DAO.md](./phase_a/NHOM_05_THU_TU_VA_QUY_DAO.md) | `MECHANISM_DIAGNOSIS` · `METHOD_DESIGN_INSIGHT` · `CONTROL_GUARDRAIL` | `CORE_MECHANISM` | Dùng cả Tầng 1 & Tầng 3: `Gate M0` bác bỏ cạn entropy ở `Pos0` (`1.46 bits`, bị `94.1%` ô `<eos>` áp đảo bước 1); `Order-Only (0.20)` phá băng `LLaDA2` (`[17,17,17,17] → [21,21,20,20]`, `SVP p=0.0176`), tăng `LLaDA@1.0 K=32` (`37→48`, `ΔEOS = -0.44`), mất `0` nhóm `narrow_le5` & giữ sạch `ShortComp`/`Rep4%`; bàn giao tách `LCR→TPP` sang **Nhóm 7 (Stage I)**. |
