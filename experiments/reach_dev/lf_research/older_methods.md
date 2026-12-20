# Phương pháp đáng giữ ngoài 72 bản vượt partner

[Điểm và tất cả chênh lệch](../colab_runs/leftruns/analysis/history_review/history.csv) · [Các giai đoạn](../colab_runs/leftruns/analysis/history_review/periods.csv)

## Kết luận

Giữ LFstart1 làm thành phần có ưu thế accuracy trên bốn seed đầu, LFstart2 làm đối chứng Recall và LFrise làm đối chứng equal-hit. Ngoài ra LF065 đáng giữ cho kiểm tra cơ chế với sàn cố định cao hơn. Mỗi bản có một điểm yếu rõ khi đặt cùng điều kiện của dự án. Không có bản cũ nào đạt đồng thời A3, EH cao hơn EGI và Recall cao hơn TLC10 trên các tập gộp 2, 4 hoặc 6 seed đã chấm.

## Cách kiểm tra

Chấm lại trên Colab CPU từ các lượt LLaDA đã lưu. Cùng 30 câu CoverageQA DEV, 8 lượt mỗi câu mỗi seed, 32 NFE. Đối chiếu revision, item_seed và số nhóm chuẩn trước khi ghép. Gộp bằng trung bình seed trong từng câu, bootstrap 5.000 lần theo câu với seed 42. L là phân vị 2,5% của chênh lệch accuracy so Det. A3 cần L ≥ −3 điểm và Recall cao hơn Det. EH tính trực tiếp với EGI trên số hit nhỏ hơn của từng cặp. ΔR tính với TLC10. Các mốc gốc có thể đã dùng Risk hoặc RCD-05 làm đối chứng EH, nên thứ hạng có thể khác. Bản v2 có dữ liệu bốn seed đầu, không điền giá trị còn thiếu vào báo cáo sáu seed.

Có 45 bản ngoài tám đối chứng trên 101/202, 10 trong số đó còn có 404/505 và 4 có thêm 606/707. Các tập lồng nhau. Đánh giá theo seed mới ở đây vẫn dùng cùng prompt. Không gọi đây là kiểm định trên dữ liệu chưa thấy.

## Tách theo độ dài lịch sử

| Bản | Seed | Acc % | Recall % | L | ΔEH EGI | ΔR TLC10 |
|---|---|---:|---:|---:|---:|---:|
| PAC | 101, 202 | 67,29 | 7,112 | −8,13 | −0,145 | −1,051 |
| floorBand | 101, 202 | 69,17 | 8,818 | −5,83 | −0,116 | +0,655 |
| floorDelay | 101, 202 | 70,21 | 8,797 | −3,96 | −0,078 | +0,634 |
| LF065 | 101, 202 | 70,00 | 10,203 | −5,83 | +0,109 | +2,040 |
| LFready | 101, 202 | 70,42 | 10,559 | −5,42 | +0,060 | +2,396 |
| LFsettle | 101, 202 | 71,04 | 9,994 | −4,79 | +0,093 | +1,831 |
| LFstart1 | 4 đầu | 71,15 | 9,288 | −2,82 | −0,067 | +1,069 |
| leftFloor | 4 đầu | 71,67 | 9,316 | −2,92 | −0,132 | +1,097 |
| LFready | 4 đầu | 70,63 | 9,035 | −3,23 | −0,079 | +0,816 |
| LFrise | 4 đầu | 69,48 | 8,689 | −4,79 | +0,012 | +0,470 |
| LFstart1 | 6 | 69,44 | 9,069 | −5,35 | −0,095 | +0,739 |
| LFstart2 | 6 | 69,38 | 9,435 | −5,97 | −0,096 | +1,105 |
| LFrise | 6 | 68,82 | 8,959 | −5,97 | −0,037 | +0,630 |
| leftFloor | 6 | 70,07 | 9,020 | −4,86 | −0,147 | +0,690 |

**LFstart1.** Trên bốn seed đầu, hơn RCD-05 về accuracy, Recall và EH lần lượt +1,25 điểm, +0,930 điểm và +0,057 nhóm. So với v2 là +2,708, +1,835 và +0,199. Đồng thời qua A3 nhưng còn thiếu 0,067 nhóm so với EGI. Riêng 606/707, accuracy rơi xuống 66,04% khi Det đạt 71,67%. Cần theo dõi riêng chênh lệch trên 606.

**LFstart2.** Recall hơn TLC10 ở 5/6 seed. Cả ba trung bình cao hơn RCD-05 trên sáu seed (+0,347 điểm accuracy, +1,428 điểm Recall, +0,046 nhóm EH). Chỉ 1/6 seed có ΔEH dương so với EGI. Ưu thế với partner không đủ để đạt mục tiêu bài.

**LFrise.** ΔEH trên 101/202 là +0,155, trên 404/505 là −0,130 và trên 606/707 là −0,135. Ưu thế hai seed đầu không lặp lại. Đây là bản gốc gần EGI nhất trong nhóm sáu seed, nhưng điểm accuracy thấp hơn Det 1,944 điểm. Trong 11/45 bản hơn cả EGI và TLC10 ở hai seed đầu, chưa bản nào qua A3. LF065 có cả hai chênh lệch dương ở từng seed 101 và 202, nhưng thiếu các seed sau.

**Vì sao phải giữ seed đối chứng.** Từ 101/202 sang 606/707, accuracy Det tăng 70,42% → 71,67%, Recall TLC10 tăng 8,163% → 8,552%, và ΔEH của Det so EGI giảm từ −0,418 xuống −0,508. Đồng thời cả bốn bản LF lâu đời giảm accuracy. Đánh giá một seed có thể thay đổi mạnh theo cả ứng viên và đối chứng.

