# Dự đoán cho các bản bỏ từng phần, viết trước khi chúng chạy

Viết ngày 24/12/2026, 17:20. Lúc này trên tập test mới có `openfirst` và DAEDAL cho câu hỏi đóng; chưa có ô nào của `beta0`, `nocheck`, `lead`, `opendet`. Đây là phần mô tả thêm, không thay tiêu chí nào trong `PREREG_FIRST.md`.

## Ý tưởng
OpenFirst lập bảng cho token đầu trước khi viết bản nháp nào: mỗi lựa chọn đã có sẵn một câu trả lời viết nốt. Nếu kết quả của tám bản nháp nằm gần hết ở token đầu, thì chỉ cần bảng này là đoán được Acc và số đáp án đúng khác nhau của từng cách rút token đầu, không cần chạy bộ giải mã.

Với mỗi câu, gọi q là xác suất rút từng lựa chọn, π_g là tổng q của các lựa chọn có câu trả lời viết nốt thuộc đáp án đúng g. Dự đoán: Acc = Σ π_g và số đáp án đúng khác nhau trong tám bản nháp = Σ [1 − (1 − π_g)^8], lấy trung bình trên 95 câu.

## Kiểm tra với bản đã chạy
| | LLaDA, dự đoán | LLaDA, thật | Dream, dự đoán | Dream, thật |
|---|---|---|---|---|
| `openfirst`, Acc | 63,80 | 63,82 | 67,98 | 66,51 |
| `openfirst`, số đáp án | 1,89 | 1,90 | 2,25 | 2,26 |

## Dự đoán cho các bản chưa chạy
| Bản | Luật của token đầu | LLaDA: Acc / số đáp án | Dream: Acc / số đáp án |
|---|---|---|---|
| `beta0` | p^(1/4), bỏ tự chấm | 47,1 / 2,32 | 43,2 / 2,48 |
| `nocheck` | luật gốc, T = 1 | 56,0 / 1,82 | 54,0 / 1,97 |
| `lead` | luật gốc, T = 0,6 | 59,2 / 1,45 | 59,0 / 1,55 |

`opendet` không dự đoán: nó dùng cùng bảng nhưng viết phần còn lại theo thứ tự của Det, đúng phần mà bảng không nói tới.

**Đọc thế nào.** Dự đoán coi là đúng nếu nằm trong khoảng tin cậy 95% của số thật (bootstrap theo câu, trung bình hai seed), đọc riêng từng ô trong 12 ô. Báo đủ cả 12, kể cả ô sai. Nếu phần lớn đúng thì bài được viết: "với câu trả lời ngắn và token đầu viết trước, kết quả của tám bản nháp gần như đã nằm trong bảng của token đầu". Không viết điều này cho văn bản mở, hay cho Det.

## Cách đọc thứ hai, chặt hơn (thêm lúc 17:30, vẫn chưa có ô nào của bốn bản trên)
Khoảng tin cậy của Acc rộng khoảng 16 điểm vì câu hỏi khó dễ khác nhau, nên cách đọc trên khá dễ đạt. Vì vậy báo thêm độ lệch *dự đoán trừ thật* tính theo từng câu, bootstrap theo câu: khoảng chứa 0 thì coi là không lệch rõ. Báo cả hai cách, kèm độ lệch trung bình. Chương trình: `predict_check.py`.

Trên `openfirst`, bản đã chạy trước khi ghi dự đoán:

| | LLaDA | Dream |
|---|---|---|
| Acc, dự đoán trừ thật | 0,0 [−1,5; 1,5] | +1,5 [−0,1; 3,0] |
| Số đáp án, dự đoán trừ thật | −0,01 [−0,10; 0,08] | −0,01 [−0,11; 0,09] |
