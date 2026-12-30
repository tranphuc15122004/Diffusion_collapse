# Hai lượt đối chứng, chốt ngày 30/12/2026 trước khi chạy

TWIG đã khoá và không đổi. Hai lượt này chỉ để hiểu phần nào của TWIG tạo ra kết quả, không dùng để chọn phương pháp hay chỉnh tham số.

**Đã biết trước khi chốt.** Prefix (`lead`) trên Infinity-Chat đã có sẵn hai seed 404 và 505. TWIG và các phương pháp nền đã có đủ kết quả. Chưa có ô nào của `egi_lead`, và chưa có ô Prefix nào trên 496 câu QAMPARI.

## Lượt 1: câu trả lời dài (Infinity-Chat, 50 yêu cầu, LLaDA và Dream, năm seed)

- `lead` (Prefix): bộ viết tiếp của TWIG chạy từ khung trống, không có cây. Chạy thêm seed 606, 707, 808.
- `egi_lead` (EGI + viết tiếp): token đầu theo đúng EGI (ô có entropy lớn nhất, nhiệt độ 0.9, top-p 0.95), phần còn lại do đúng bộ viết tiếp của TWIG viết. Seed 404 đến 808. Khác EGI gốc một điểm: bước đầu ghi hai ô như mọi bước khác của bộ viết tiếp, EGI ghi một ô.

Số chính: SVP, TWIG trừ `lead` và TWIG trừ `egi_lead`, khoảng tin cậy 95% bootstrap theo yêu cầu (10.000 lần), từng mô hình riêng.

- Khoảng nằm hẳn trên 0 ở cả hai mô hình: cây làm tăng đa dạng ngoài phần do bộ viết tiếp.
- Khoảng chứa 0: chưa thấy phần riêng của cây ở mô hình đó.
- Khoảng nằm hẳn dưới 0: cây làm giảm đa dạng ở mô hình đó.

Báo cùng: tỉ lệ cặp dùng được, khoảng cách trong các cặp dùng được, số ý, bản nháp hỏng, lặp.

## Lượt 2: Prefix trên 496 câu QAMPARI (LLaDA và Dream, seed 909 và 1010)

Báo TWIG trừ Prefix cho Acc, Pass@8, #Ans, R@8 và #Ans khi cùng số câu đúng, cùng cách tính như bảng chính. Đọc khoảng tin cậy như trên.

Kết quả ra sao cũng đưa vào bài, kể cả khi bất lợi cho TWIG. Không chạy lại với cài đặt khác.
