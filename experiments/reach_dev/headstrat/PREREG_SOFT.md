# LFstart2 + phạt mềm token đầu (khóa 2026-12-22 10:33, trước khi sinh)

Bối cảnh: HNR trên A30 (seed 1616–1919, `hnr_final_a30.txt`, đã xem): lf_hnr đạt H1 và H2, trượt A3 (Acc − Det −6,06 [−11,13; −1,19]).
Mục đích: (1) xem phạt mềm có đổi được đa dạng lấy accuracy tốt hơn phạt cứng không; (2) lặp lại lf_hnr trên seed mới.

Method `lf_soft2`: như lf_hnr nhưng trọng số q/(1+c)^2 thay cho q·exp(−g·c/T). Số mũ 2 chọn từ phát lại offline (seed 1414/1515).
Nhánh cùng job: lf_soft2, lf_hnr, det, lfstart2, tlc10, egi. 50 câu (30 DEV + 20 val_unseen). test_unseen không mở.
Seed 2222, 2323 (A30 GPU0), 2424, 2525 (A30 GPU2). Phân tích: `analyze.py`, bootstrap theo câu, gộp 4 seed, chỉ xem khi đủ 1.200 ô.

Với lf_soft2: S1 Recall − TLC10, cận dưới > 0. S2 ΔEH − EGI, cận dưới > 0. S3 (A3) cận dưới ΔAcc − Det ≥ −3.
S4 ΔAcc − lf_hnr, cận dưới > 0. Với lf_hnr: lặp lại S1 và S2.
Dự đoán ghi trước: S1, S2 đạt; S3 nhiều khả năng trượt, vì riêng nền LFstart2 đã kém Det 3,19 điểm.
50 câu này đã dùng nhiều lần khi phát triển, nên kết quả chỉ xác nhận trên seed mới, không xác nhận trên câu mới.
