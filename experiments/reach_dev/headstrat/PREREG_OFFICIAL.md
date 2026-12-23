# HNR so với EGI và TLC bản chính thức (khóa 2026-12-22 23:20, trước khi sinh)

Lý do: các phép so trước dùng EGI và TLC nội bộ (EGI: T = 0,6 ở mọi bước). Bản `egi_paper` của partner theo đúng Thuật toán 1 (arXiv 2609.34509: bước đầu chốt đúng 1 token
ở vị trí entropy cao nhất với T = 0,9) cho Recall và số nhóm cao hơn hẳn trên 30 câu DEV. Lượt đó còn dùng prompt chat_template, khác prompt few-shot của chúng tôi, nên không so thẳng được.

Nhánh cùng job (LLaDA-8B-Instruct BF16, A30, prompt few-shot, 8 lượt, 32 bước, 64 vị trí, T = 0,6, cùng quy tắc seed và bộ chấm):
lf_hnr (không đổi); det; tlc10 và egi (nội bộ, để nối với các lượt cũ); egi_paper (T đầu 0,9); tlc_off32 (code gốc của tác giả, T_pos = 1, khối 32, mặc định);
tlc_off64 (như trên, cả canvas). Code gốc của TLC không dùng top-p và không cấm token mask; giữ nguyên, ghi `mask_left`.
50 câu (30 DEV + 20 val_unseen), seed 7171, 7272 (GPU0), 7373, 7474 (GPU2), 1.400 ô, chỉ xem khi đủ. Bootstrap 5.000 lần theo câu. test_unseen không mở.

Tiêu chí (cận dưới CI 95% > 0, trên 50 câu):
- E1: ΔEH lf_hnr − egi_paper. E2: Recall@8 lf_hnr − egi_paper.
- T1: Recall@8 lf_hnr − tlc_off32 VÀ lf_hnr − tlc_off64.
Báo cáo thêm Acc của từng cặp, A3 với det, và riêng val. HNR "bị vượt" nếu có nhánh nào có cả Acc và Recall (ước lượng điểm) ≥ lf_hnr.
Nếu E1 hoặc E2 trượt: rút câu "HNR hơn EGI" và thay bằng kết quả của lượt này. Nếu T1 trượt: tương tự với TLC. Không chỉnh HNR theo kết quả này.
Dự đoán: E1 đạt nhưng nhỏ hơn +0,5 của lượt cũ; E2 đạt; T1 đạt.
Hạn chế biết trước: một dạng prompt; so với chat_template cần lượt riêng.
