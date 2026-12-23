# HNR trên test_unseen, LLaDA, prompt chat (khóa 2026-12-23 09:57, trước khi sinh)

Chủ dự án đồng ý mở test_unseen một lần cho lượt này (2026-12-23), chạy trên Modal. Đây là lần duy nhất; không chỉnh HNR rồi chạy lại trên tập này.
LLaDA-8B-Instruct BF16 rev 08b83a6f, Modal L4, chat_template, 8 lượt, 32 bước, 64 vị trí, T 0,6, top-p 0,95. HNR giữ nguyên mọi hằng số (g = 64/7, nền LFstart2).
Nhánh cùng job: lf_hnr, lfstart2, egi_paper, tlc_off32, det. 95 câu, seed 404, 505, 9191, 9292, 1.900 ô. Chỉ xem khi đủ; nhật ký chạy không in điểm. Chạy thử bằng câu DEV.
CI 95% bootstrap 5.000 lần theo câu (`analyze.py`).

**Tiêu chí chính** (cận dưới CI > 0): U1 Recall@8 − tlc_off32. U2 Recall@8 − egi_paper.
**Phụ, luôn báo cáo:** ΔEH so với cả hai; Acc so với tlc_off32, egi_paper, lfstart2; A3 (cận dưới Acc − det ≥ −3); Recall − lfstart2.
"Vượt hết baseline" chỉ được viết cho chỉ số mà HNR hơn rõ mọi baseline.

**Mô tả:** so theo từng câu với 7 baseline + Det của partner (commit 6b4e9a7, `phase_c`, seed 404, 505, RTX 3090): khác máy, khác seed. TAPS ghi riêng vì có câu trả lời rỗng trên DEV.
Đã thấy trước: bảng tổng `phase_c` của partner. Chưa thấy: mọi kết quả của HNR hay LFstart2 trên tập này; chưa mở kết quả từng câu của partner.
Dự đoán: U1 đạt; U2 không chắc (50 câu cũ: +1,87 [+0,32; +3,61]); HNR kém tlc_off32 về Acc theo ước lượng điểm; A3 không chắc.
