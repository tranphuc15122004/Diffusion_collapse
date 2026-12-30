# Prefix ở nhiệt độ 1, chốt ngày 31/12/2026 trước khi chạy

Theo kế hoạch bản 3 của đồng tác giả (`docs/twig_experiments_2026-12-30`). TWIG đã khoá và không đổi. Kết quả không dùng để chọn phương pháp hay chỉnh tham số.

**Đã biết trước khi chốt.** Kết quả của TWIG, Prefix ở .6 và các phương pháp nền trên cả hai tập. Chưa có ô nào của Prefix ở nhiệt độ 1, chưa có phép kiểm nào trên bản nháp của Prefix. Hai tập này đã được xem ở các lượt trước, nên đây là đối chứng bổ sung, không phải một lần thử trên câu mới.

**Khác kế hoạch của đồng tác giả.** Bỏ phép kiểm trên bản nháp của EGI và mọi so sánh với SCOUT, theo quyết định của tác giả ngày 31/12.

## Chạy gì

- `prefix_t1`: đúng chương trình của Prefix (`lead`), nhưng mọi token được rút ở nhiệt độ 1, top-p .95. Việc chọn ô để viết vẫn dựa trên bảng xác suất ở .6 như cũ. 496 câu QAMPARI (seed 909, 1010) và 95 câu CoverageQA (seed 404 đến 808), LLaDA và Dream: 2.934 ô, mỗi ô tám bản nháp.
- Phép kiểm một câu hỏi của TWIG trên tám bản nháp đó, và trên 2.934 ô Prefix gốc đã có.
- Đo giờ TWIG, Prefix, `prefix_t1`, `prefix_t1` + phép kiểm trên 24 câu phát triển.

## Hai so sánh chính

TWIG trừ `prefix_t1`, trung bình hai mô hình theo từng câu:

1. QAMPARI: #Ans, số câu trả lời đúng khác nhau trong tám bản nháp.
2. CoverageQA: #Ans khi cùng số bản nháp đúng.

Khoảng tin cậy 97,5% (hai so sánh, Bonferroni), bootstrap 10.000 lần theo câu hỏi, seed 0.

- Khoảng nằm hẳn trên 0: TWIG hơn Prefix ở cùng nhiệt độ trên tập đó.
- Khoảng chứa 0: chưa phân biệt được. Không viết là hai cách bằng nhau.
- Khoảng nằm hẳn dưới 0: Prefix ở nhiệt độ 1 hơn TWIG trên tập đó.

Kết quả ở tập này không thay cho tập kia. Báo từng mô hình riêng bên cạnh.

## Số phụ, khoảng 95%, chỉ mô tả

- `prefix_t1` trừ Prefix gốc: tác dụng của nhiệt độ.
- Mỗi bộ tám bản nháp có ba cách nộp: giữ nguyên; rút lại đều có hoàn lại; rút lại theo tỉ lệ odds. Cách thứ ba trừ cách thứ hai là tác dụng của phép kiểm. Hai cách rút tính kỳ vọng chính xác.
- TWIG trừ `prefix_t1` + phép kiểm, TWIG trừ Prefix gốc + phép kiểm.
- Tách #Ans thành "có ít nhất một câu đúng" và "số câu đúng thêm ngoài câu đầu"; tỉ lệ cặp ô có từ hai bản nháp đúng ở cả hai bên.
- Trên CoverageQA: chọn 8 trong 16 bản nháp không hoàn lại; bỏ từng chủ đề; từng seed; chấm khớp nguyên câu.

Thời gian đo của `prefix_t1` gồm cả một lần tính bảng xác suất thứ hai ở mỗi bước, do mã phải giữ bảng .6 để chọn ô. Số dòng đi qua mô hình của nó bằng Prefix gốc.

Kết quả ra sao cũng báo, kể cả khi bất lợi cho TWIG. Không chạy lại với cài đặt khác, không thêm nhiệt độ khác.
