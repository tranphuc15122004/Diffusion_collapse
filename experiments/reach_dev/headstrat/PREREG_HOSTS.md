# HNR gắn vào TLC10 và EGI (khóa 2026-12-22 12:41, trước khi sinh)

Câu hỏi: lợi ích của HNR có riêng cho nền LFstart2 không? Công thức giữ nguyên (g = 64/7, trong nucleus, chỉ token đầu, predict=False như lf_hnr).
Nhánh cùng job: tlc10_hnr, tlc10, egi_hnr, egi, det. 50 câu (30 DEV + 20 val_unseen), seed 2626, 2727 (GPU0), 2828, 2929 (GPU2). A30, 1.000 ô.
Chỉ xem khi đủ ô. Bootstrap theo câu, gộp 4 seed. test_unseen không mở.
P1: Recall tlc10_hnr − tlc10, cận dưới > 0. P2: Recall egi_hnr − egi, cận dưới > 0. Báo cáo kèm ΔAcc, ΔEH, và Acc so với Det.
Không dùng kết quả này để thay method đã chốt (lf_hnr) trên cùng 50 câu. lf_hnr không có trong job nên không so trực tiếp với nó.
