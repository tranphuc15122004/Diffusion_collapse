# Phân tầng token đầu như plug-in cho baseline (khóa 2026-12-22, trước khi sinh)

Câu hỏi: gắn phân tầng token đầu (như `PREREG.md`) lên chính EGI và TLC10 có tăng độ đa dạng mà không mất accuracy không?
Kỳ vọng từ cơ chế (RESULTS.md): tác dụng lớn hơn khi vị trí 0 mở sớm. EGI mở ở bước ~9 (lượt đầu ở bước 1), TLC10 ở ~20.

Nhánh (cùng nhiễu ghép cặp, chỉ khác số ngẫu nhiên của vị trí 0): `egi_iid`, `egi_strat`, `tlc10_iid`, `tlc10_strat`.
Dữ liệu: 50 câu (30 DEV + 20 val_unseen), seed 808, 909 trước; thêm 1212, 1313 nếu còn thời gian. test_unseen không mở.
Máy: NVIDIA A30 (GPU2, aiotlab), LLaDA-8B-Instruct BF16, cùng revision và tham số sinh.

Giả thuyết (gộp seed trong câu, bootstrap 5.000 lần theo câu):
- P1: egi_strat − egi_iid: ΔEH > 0 và Recall@8 > 0; Acc ≈ 0.
- P2: tlc10_strat − tlc10_iid: như P1.
- P3 (mô tả): hiệu ứng ở EGI lớn hơn ở TLC10.
Mọi kết quả đều báo cáo.
