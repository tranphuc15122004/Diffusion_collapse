# Lượt ghi log cho phát lại luật token đầu (khóa 2026-12-22, trước khi sinh)

Mục đích: quyết định offline biến thể nào đáng chạy đầy đủ (báo cáo `reports/Cải tiến LF065 với phân tầng.md`, hội đồng).
Đây là bước sàng lọc. Mọi biến thể thắng phải được xác nhận trên seed chưa dùng (không dùng 808–1515).

Chạy `log_head.py` trên A30 GPU2: 50 câu (30 DEV + 20 val_unseen), seed 1414 và 1515, 5 nhánh iid cùng nhiễu:
`lfstart2`, `prefix17` (Det + khóa vị trí 1..16 khi vị trí 0 còn mask, đề xuất của Gemini neon), `det`, `tlc10`, `egi`.
GuardFloor không chạy được trong bộ chạy này (cần bộ máy adaptive và tham số khóa từ Colab), ghi rõ là thiếu.
Log mỗi bước: top-128 token của vị trí 0 theo xác suất gốc, xác suất gốc, xác suất lấy mẫu, cờ còn mask.

Phát lại (offline, viết sau khi có log, trước khi xem kết quả phát lại thì khóa lưới): nhiệt độ token đầu
{0,5; 0,6; 0,775; 1,0}, thứ tự từ vựng {id, prior bước 0, hai đầu}, ghép {iid, jitter, độ lệch chung}; token đầu chưa
từng thấy đúng trong câu đó tính là sai. Cổng đi tiếp: ≥ 1,80 nhóm/câu và Acc − Det dự phóng ≥ −1,5 điểm.
Báo cáo thêm trực tiếp từ lượt chạy: Acc, Recall, nhóm của `prefix17` so với Det, TLC10, EGI (không cần phát lại).
