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

## Kết quả (thêm lúc 23:24 cùng ngày, sau khi bốn bản chạy xong; phần trên giữ nguyên)

| Bản | Luật của token đầu | Mô hình | Đại lượng | Dự đoán đã ghi | Thật [khoảng 95%] | Trong khoảng | Dự đoán trừ thật, theo từng câu |
|---|---|---|---|---|---|---|---|
| `openfirst` | làm phẳng và tự chấm | LLaDA | Acc | 63,8 | 63,8 [55,7; 71,7] | có | +0,0 [−1,5; +1,5] |
| `openfirst` | làm phẳng và tự chấm | LLaDA | số đáp án | 1,89 | 1,90 [1,63; 2,17] | có | −0,01 [−0,10; +0,08] |
| `openfirst` | làm phẳng và tự chấm | Dream | Acc | 68,0 | 66,5 [58,8; 74,0] | có | +1,5 [−0,1; +3,0] |
| `openfirst` | làm phẳng và tự chấm | Dream | số đáp án | 2,25 | 2,26 [1,95; 2,58] | có | −0,01 [−0,11; +0,09] |
| `beta0` | làm phẳng, bỏ tự chấm | LLaDA | Acc | 47,1 | 47,7 [40,5; 54,9] | có | −0,6 [−2,3; +1,1] |
| `beta0` | làm phẳng, bỏ tự chấm | LLaDA | số đáp án | 2,32 | 2,39 [2,04; 2,76] | có | −0,07 [−0,19; +0,05] |
| `beta0` | làm phẳng, bỏ tự chấm | Dream | Acc | 43,2 | 47,7 [40,6; 54,9] | có | **−4,5 [−6,8; −2,2]** |
| `beta0` | làm phẳng, bỏ tự chấm | Dream | số đáp án | 2,48 | 2,66 [2,25; 3,06] | có | **−0,18 [−0,31; −0,06]** |
| `nocheck` | luật gốc, T = 1 | LLaDA | Acc | 56,0 | 57,4 [49,5; 65,2] | có | −1,5 [−3,5; +0,5] |
| `nocheck` | luật gốc, T = 1 | LLaDA | số đáp án | 1,82 | 1,90 [1,65; 2,15] | có | −0,08 [−0,19; +0,03] |
| `nocheck` | luật gốc, T = 1 | Dream | Acc | 54,0 | 56,8 [48,9; 64,7] | có | **−2,9 [−4,6; −1,2]** |
| `nocheck` | luật gốc, T = 1 | Dream | số đáp án | 1,97 | 2,06 [1,76; 2,37] | có | −0,08 [−0,21; +0,04] |
| `lead` | luật gốc, T = 0,6 | LLaDA | Acc | 59,2 | 60,5 [52,2; 68,6] | có | −1,3 [−2,9; +0,3] |
| `lead` | luật gốc, T = 0,6 | LLaDA | số đáp án | 1,45 | 1,44 [1,24; 1,64] | có | +0,01 [−0,09; +0,10] |
| `lead` | luật gốc, T = 0,6 | Dream | Acc | 59,0 | 61,0 [52,5; 69,2] | có | **−2,0 [−3,9; −0,2]** |
| `lead` | luật gốc, T = 0,6 | Dream | số đáp án | 1,55 | 1,61 [1,36; 1,86] | có | −0,05 [−0,17; +0,06] |

Không kể `openfirst` (đã chạy trước khi ghi dự đoán): 12 trên 12 ô nằm trong khoảng; 8 trên 12 ô không lệch rõ khi so theo từng câu. Lệch trung bình 2,1 điểm Acc và 0,08 đáp án.

In đậm: khoảng của độ lệch không chứa 0, tức dự đoán lệch thật.

Đọc: cách thứ nhất đạt 12 trên 12 ô, cách chặt hơn đạt 8 trên 12. Bốn ô lệch đều ở Dream và bảng đều đoán thấp hơn thật. `opendet` không có dự đoán; kết quả của nó gần như trùng `openfirst` (Acc thấp hơn 0,4 và 0,8 điểm, khoảng tin cậy chứa 0).
