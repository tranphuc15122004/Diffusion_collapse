# Self-Repulsion trên CÙNG nền với HNR (khóa 2026-12-22 16:25, trước khi sinh)

Lý do: lượt quét λ (`sweep_final.txt`) không trả lời được câu hỏi. Trên Det, cả 24 bước đầu (cửa sổ có phạt của Self-Repulsion) chỉ chốt token kết thúc 126081,
còn token đầu chốt sau bước 24. λ = 1 trùng Det 200/200 ô, λ = 4 trùng 190/200. Vậy so HNR với Self-Repulsion trên Det là bất lợi cho Self-Repulsion.
Nhánh cùng job (LLaDA, A30, nền LFstart2): lf_hnr; sr_lf4, sr_lf16, sr_lf64 (λ = 4, 16, 64); sr_lf4x, sr_lf16x (không phạt token kết thúc 126081, 126348).
Không có dây chuyền trong bước (per_step = 0), giống lf_hnr, vì max_prob không dự đoán được tập chốt của LFstart2. Cửa sổ phạt vẫn là 3/4 số bước.
50 câu, seed 6161, 6262 (GPU0), 6363, 6464 (GPU2), 1.200 ô, chỉ xem khi đủ. Bootstrap theo câu. test_unseen không mở.
Tiêu chí: HNR "không bị vượt" nếu KHÔNG nhánh sr_* nào có cả Acc và Recall (ước lượng điểm) ≥ lf_hnr. Nếu có, ghi rõ HNR bị vượt. Báo cáo CI từng cặp.
Bản có x là để cho Self-Repulsion điều kiện tốt nhất, không có trong bài gốc.
