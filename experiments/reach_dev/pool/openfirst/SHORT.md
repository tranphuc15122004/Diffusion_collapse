# OpenFirst, bản rút gọn chưa chạy (ghi chú để trên máy, không đưa lên repo)

[openfirst.py](openfirst.py) và [method_short.tex](method_short.tex) là một bản ngắn hơn: chỉ hỏi một câu, dùng q ∝ exp(4·s), không có luật viết từ trái sang. Mình không khuyên dùng bản này, vì hai lý do:

- Nó chưa có số thật, cả trên dev lẫn test. Ước tính trên câu dev, so với bản đã khoá: Acc +1,3 [−1,2; 3,9] ở 50 câu CoverageQA, −2,8 [−4,3; −1,5] ở 120 câu tự soạn; Recall@8 gần như không đổi.
- Bỏ luật viết từ trái sang là mất thật. Trên test, với cùng bảng token đầu, bản nháp hỏng ở văn bản mở tăng từ 5,1% lên 11,2% (LLaDA) và từ 6,4% lên 17,1% (Dream). Recall@8 trên LLaDA còn 11,13, thấp hơn EGI (11,72).

Nếu vẫn muốn gọn hơn thì chỉ nên bỏ hai câu hỏi phụ và p^(1/4), giữ luật viết từ trái sang. Khi đó phải chọn lại trên câu dev, khoá, rồi chạy test một lần, và ghi trong bài rằng tập test đã mở cho các bản trước.

## Góp ý OpenFirst-Lite (26/12/2026)

Góp ý này đề nghị còn 8 lựa chọn, chỉ hỏi bằng danh sách đọc hai chiều, bỏ cổng đóng/mở và bỏ mọi thứ tự riêng. Nó đọc bảng hai seed ngày 24/12, khi nhóm C2 trên B200 chưa về.

Kiểm bằng [lite_check.py](lite_check.py). Bốn dòng đầu là ước tính trên 170 câu dev: chỉnh độ sắc để Recall@8 trung bình bằng bản đã khoá, rồi so Acc. Hai dòng cuối là số đã chạy trên test.

| Bỏ gì | Mất gì | Bỏ được không |
|---|---|---|
| Ba câu hỏi, chỉ còn danh sách | Acc −3,2 [−4,5; −2,1]; riêng 50 câu CoverageQA −5,1 [−7,4; −3,0] | không |
| Ba câu hỏi, chỉ còn câu "có đủ mọi điều kiện không" | Acc −0,4 [−1,6; 0,8]: +1,5 [−0,6; 3,6] ở CoverageQA, −2,3 [−3,5; −1,1] ở câu tự soạn | được, nhưng phải chạy lại |
| 16 lựa chọn, còn 8 | Acc −1,1 [−2,1; −0,2] với ba câu hỏi, −1,5 [−2,8; −0,2] với một câu | không |
| Cổng đóng/mở (câu viết chưa xong thì s = 0) | Câu hỏi đóng: Acc lệch không quá 0,3 điểm. Văn bản mở: chưa đo | trên câu đóng thì được |
| Cả hai lớp thứ tự, về Det | Bản nháp hỏng 5,1 → 11,2% (LLaDA), 6,4 → 17,1% (Dream); Recall@8 −0,95 [−2,33; −0,01] và −0,47 [−1,05; −0,01]; SVP không khác rõ | không |
| Viết từ trái sang, chỉ giữ LFstart2 hoặc M3 | Riêng LFstart2 và M3 vẫn hỏng 12,0–14,1%; thêm luật viết 16 ô đầu từ trái sang thì còn 3,1% và 4,6% | không |

Hai dòng cuối là số test, chỉ dùng để mô tả bản đã khoá, không được dùng để chọn bản mới. Chưa có số cho bản viết 16 ô đầu từ trái sang rồi phần còn lại theo Det.

## Dựng lại hình và ước tính

Hai lệnh này cần dữ liệu từng câu, chỉ có trên máy của mình.

- Hình: `python -m experiments.reach_dev.pool.openfirst.figure <thư mục>` (thêm `short` để vẽ cho bản rút gọn)
- Ước tính trên câu dev: `python -m experiments.reach_dev.pool.openfirst.dev_table`
