Bạn đang tham gia **phiên trao đổi chiến lược 3 bên (Vòng 1 — Lập trường độc lập)** giữa **Astra 6.3**, **Claude Opus 5.5**, và **Neon** nhằm **chấm dứt vòng lặp phản biện luẩn quẩn** của bài báo *"First Token, Last Choice? Tracing Answer Collapse in Masked Diffusion Language Models"* (`SCOUT`).

## RÀNG BUỘC ĐỌC & ĐỘ DÀI
- **CHỈ ĐỌC DUY NHẤT 1 FILE:** `/home/tuantb/.gemini/antigravity-cli/brain/d9060fbf-09ee-42bf-8b09-17ef5fe8376a/scratch/consensus_3way/convergence_brief.md`. KHÔNG duyệt repo, PDF, ảnh PNG hay log phản biện cũ.
- **STRICTLY READ-ONLY** (không tạo/sửa/xóa file).
- **Viết bằng tiếng Việt**, giữ nguyên thuật ngữ/tên kỹ thuật tiếng Anh.
- **Ngắn gọn, sắc bén, quyết đoán (1.000–1.500 từ tối đa)** — dùng bảng và gạch đầu dòng cô đọng, tuyệt đối KHÔNG viết văn chương dài dòng hay liệt kê mọi mong muốn kiểu "ước gì có thêm".

## 6 MỤC BẮT BUỘC (PHẢI CHỌN DỨT KHOÁT, KHÔNG NƯỚC ĐÔI)

1. **Chẩn đoán vòng lặp (Anti-Loop Diagnosis):**
   Trả lời thẳng: *Quy trình hiện tại có đang luẩn quẩn không?* Chỉ rõ 2–3 nguyên nhân gốc khiến thêm 11 file ở Vòng 2 nhưng điểm ARR vẫn kẹt ở `2.5/5`.

2. **Chốt DUY NHẤT 1 Bản sắc Bài báo & Mục tiêu Nộp (Pick ONE):**
   - **Option A — Mechanistic Analysis-First Paper** (*First-Token / Branch-Point / Timing Diagnosis* + `SCOUT`/`List-only` chỉ đóng vai operational probe & simple short-QA baseline, KHÔNG bán như universal SOTA decoder)
   - **Option B — Method-First Decoding Paper** (phải thắng wall-clock Pareto trước `EGI-16`, có `AR+SCOUT`, tự định vị `b` không dùng reference, và thắng trên held-out độc lập)
   - **Option C — Narrow & Ship Findings ngay (`2027-01-04 AoE`) / Defer Main sang chu kỳ ARR kế tiếp**
   Ghi rõ **tại sao chọn phương án này** và **tại sao bác 2 phương án còn lại** xét trên ràng buộc **`7 ngày` tới hạn `2027-01-04 AoE`**, phần cứng `1× B200 + 3090/A4000`, và khả năng đạt **Clear Accept**.

3. **Danh sách Thực nghiệm BẮT BUỘC TỐI THIỂU (HARD CAP: TỐI ĐA 4–5 MỤC!):**
   Áp dụng bài test tàn nhẫn: *"Bỏ 1 mục này là chắc chắn Reject; làm đạt là điểm nhảy thực chất."* Cấm nhồi nhét >5 mục. Trình bày dạng bảng gồm:
   `# | Thí nghiệm (thiết kế tối giản) | Đóng Kill-Shot nào | Ước tính GPU | Tiêu chí PASS / PIVOT / STOP dạng số`

4. **Danh sách CẮT BỎ / CẤM LÀM THÊM (HARD KILL LIST — tối thiểu 6–8 mục):**
   Chỉ đích danh những thí nghiệm, bảng biểu, claim, control hoặc hướng mở rộng **phải CẮT, thu gọn xuống Appendix, hoặc CẤM chạy thêm** (kể cả những đề xuất từ chính phản biện trước nếu ROI thấp hoặc tự mở mặt trận bị chém!).

5. **Hợp đồng Clear Accept & Cổng DỪNG để NỘP (≤ 8 tiêu chí nhị phân PASS/FAIL):**
   Đạt đủ các tiêu chí này (sau khi dọn vệ sinh lỗi code/text đã biết) thì **DỪNG vòng lặp và NỘP ngay**, không mở thêm vòng phản biện mở rộng scope nữa.

6. **2 Điểm bạn dự kiến BẤT ĐỒNG nhất với 2 biên còn lại** (để tranh biện trực tiếp ở Vòng 2).
