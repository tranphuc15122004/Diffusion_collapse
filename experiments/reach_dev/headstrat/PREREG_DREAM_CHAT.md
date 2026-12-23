# HNR với prompt chat trên Dream-7B (khóa 2026-12-23 09:47, trước khi sinh)

Lý do: baseline chính thức của partner (commit 6b4e9a7) dùng chat_template trên cả hai mô hình; HNR trên Dream mới chạy few-shot.
Dream-v0-Instruct-7B, Modal L4, chat_template, còn lại như `PREREG_DREAM_OFFICIAL.md`. HNR không đổi hằng số nào.
Nhánh cùng job: lf_hnr, egi_paper, tlc_off32. 50 câu, seed 4141, 4242, 4343, 4444, 600 ô, chỉ xem khi đủ. test_unseen không mở.

Tiêu chí (cận dưới CI 95% > 0): K1 Recall@8 − tlc_off32. K2 Recall@8 − egi_paper. K3 Acc − egi_paper.
Mô tả thêm: trên 30 câu DEV, so theo từng câu với 7 nhánh của partner (khác máy, khác seed, 2 seed), Recall, ΔEH và Acc.
Đã thấy trước số tổng của partner, chưa thấy HNR trên Dream với prompt chat. Dự đoán: K1, K2 đạt; K3 đạt. Không chỉnh HNR theo lượt này.
