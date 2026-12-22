# LF065 + phân tầng token đầu: kiểm tra trên seed và câu mới (khóa 2026-12-22, trước khi sinh)

Chọn ứng viên: trong bảng `results_tables/all_arms_dev_touched.csv`, LF065 (sàn LEX bình phương η=0,065 trên mask trái nhất
từ bước 0, trên nền rcd05) là nhánh duy nhất vượt cả ba mốc trên seed 101/202 DEV: Recall −TLC10 +2,04, ΔEH −EGI +0,109,
Acc −Det −0,42. Lựa chọn này dựa trên 2 seed DEV, nên kiểm tra phải dùng seed và câu chưa dùng để chọn.

Method `lf065_strat`: LF065 + phân tầng token đầu (`PREREG.md`). Nhánh trong cùng job, cùng máy:
`lf065_strat`, `lf065_iid`, `det`, `tlc10`, `egi`.
Dữ liệu: 50 câu (30 DEV + 20 val_unseen), seed 808, 909, 1212, 1313 (chưa từng dùng để chọn LF065). test_unseen không mở.
Máy: NVIDIA A30 (GPU2), LLaDA-8B-Instruct BF16, revision 08b83a6f, 32 bước, 64 token, nhiệt độ 0,6, top-p 0,95.
Phân tích: `analyze.py` (gộp seed trong câu, bootstrap 5.000 lần theo câu, rng 42), gộp 4 seed là kết quả chính.

Giả thuyết cho `lf065_strat`:
- B1: Recall@8 − TLC10 > 0, cận dưới CI 95% > 0.
- B2: ΔEH − EGI > 0, cận dưới > 0.
- B3 (A3): cận dưới ΔAcc − Det ≥ −3 điểm.
- B4: so với `lf065_iid`: Recall ≥ 0, Acc ≈ 0.
Báo cáo mọi kết quả, kể cả khi trượt; báo cáo riêng val_unseen.
