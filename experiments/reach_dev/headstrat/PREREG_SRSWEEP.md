# Self-Repulsion với lực yếu hơn (khóa 2026-12-22 14:28, trước khi sinh)

Phản biện cần trả lời: Self-Repulsion (λ = 64 theo bài gốc) đa dạng hơn HNR nhưng mất nhiều accuracy; có λ nào vừa đa dạng vừa chính xác hơn HNR không?
LLaDA, A30. Nhánh cùng job: lf_hnr, sr_det1, sr_det4, sr_det16 (λ = 1, 4, 16, mọi phần khác theo công thức gốc, trên Det), det.
50 câu, seed 4141, 4242 (GPU0), 4343, 4444 (GPU2), 1.000 ô, chỉ xem khi đủ. Bootstrap theo câu.
Báo cáo cả đường cong (Acc, Recall, EH). HNR "không bị Self-Repulsion vượt" nếu KHÔNG có λ nào có cả Acc và Recall (ước lượng điểm) ≥ lf_hnr.
Nếu có λ như vậy thì phải ghi rõ là HNR bị vượt. λ = 64 đã đo ở job khác (seed 1616–1919), chỉ đặt cạnh để tham khảo.
