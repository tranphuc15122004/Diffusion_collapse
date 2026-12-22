# Nâng accuracy của HNR (khóa 2026-12-22 15:45, trước khi sinh)

Căn cứ (thăm dò trên seed CŨ, `acc_diag.txt`): (1) cổng rho: chỉ cho chọn token đầu có q ≥ rho·max q. Phát lại trên LFstart2: rho = 0,1 đưa Acc 60,1 -> 62,9
(TLC10 63,2, Det 66,6), nhóm 2,17 -> 1,88 (TLC10 1,64). (2) đuôi: nếu mỗi token đầu luôn cho kết quả đa số của nó thì Acc 63,1 -> 64,8; đây là ước lượng
lạc quan, giả định chọn đuôi khả dĩ nhất sẽ cho kết quả đa số.

Nhánh cùng job (LLaDA, A30): lf_hnr; hnr10 (rho = 0,1); hnr10c (rho = 0,1 + sau khi chốt token đầu thì các vị trí khác lấy token khả dĩ nhất);
det; det_c (đối chứng: Det với mọi vị trí trừ token đầu lấy token khả dĩ nhất); tlc10.
50 câu, seed 5151, 5252 (GPU0), 5353, 5454 (GPU2), 1.200 ô, chỉ xem khi đủ. Bootstrap theo câu. test_unseen không mở.

Cho hnr10 và hnr10c: A1 Recall − TLC10, cận dưới > 0. A2 (A3 cũ) cận dưới ΔAcc − Det ≥ −3. A3' ΔAcc − lf_hnr, cận dưới > 0.
Báo cáo thêm ΔAcc với det_c: nếu lợi ích chỉ đến từ đuôi lạnh thì det_c cũng được hưởng.
Quy tắc chọn: bản đạt A1 và A3' thay lf_hnr làm ứng viên chính (cả hai đạt thì lấy bản có Acc cao hơn). Không bản nào đạt thì giữ lf_hnr.
Dự đoán: A1 đạt; A3' đạt với hnr10c; A2 trượt (cần ước lượng khoảng +2 so với Det mới chắc).
Đây là lần chỉnh accuracy duy nhất trên 50 câu này; bản được chọn vẫn cần xác nhận trên câu mới.
