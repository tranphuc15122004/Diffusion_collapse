# HNR với prompt chat trên LLaDA (khóa 2026-12-23 01:27, trước khi sinh)

Mọi lượt trước dùng prompt few-shot; partner dùng chat_template. Câu hỏi: kết quả của HNR có phụ thuộc dạng prompt không?
LLaDA-8B-Instruct BF16, A30, chat_template, còn lại y như `PREREG_OFFICIAL.md`. HNR không đổi hằng số nào.
Nhánh cùng job: lf_hnr, lfstart2, det, egi_paper, tlc_off32. 50 câu, seed 8181, 8282 (GPU0), 8383, 8484 (GPU2), 1.000 ô, chỉ xem khi đủ. test_unseen không mở.
Trình chạy kiểm tra từng ô rằng mọi nhánh nhận đúng cùng chuỗi token đầu vào.

Tiêu chí (cận dưới CI 95% > 0): C1 Recall@8 − tlc_off32. C2 Acc − egi_paper. C3 Recall@8 − lfstart2 (tác dụng của riêng lực đẩy).
Báo cáo thêm Recall và ΔEH so với egi_paper, A3 so với det, riêng val, và có nhánh nào hơn HNR ở cả Acc lẫn Recall không.
Dự đoán: C1 và C3 đạt; C2 không chắc. Tiêu chí nào trượt thì ghi rõ kết quả chỉ đúng với prompt few-shot. Không chỉnh HNR theo lượt này.
