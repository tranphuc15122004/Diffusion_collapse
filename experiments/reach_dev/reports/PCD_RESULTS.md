# Tổng hợp kết quả họ PCD (LLaDA, CoverageQA DEV, seed 101)

30 câu × 8 lượt × 32 bước, 64 vị trí, T = 0,6, top-p 0,95, BF16. **Một seed duy nhất**: chỉ dùng để sàng lọc.
Nhánh PCD chạy trên L4 hoặc A30; baseline là bản lưu chạy trên A100, nên chênh lệch giữa hai nhóm có thể lẫn khác biệt phần cứng.
CI: bootstrap 5.000 lần theo câu. ΔEH: số nhóm đúng khi lấy cùng số câu đúng, so với EGI.

## Các bản PCD

| Phương án | GPU | Acc (%) | Recall@8 (%) | Nhóm đúng (tổng) | Acc − Det [CI 95%] | ΔEH − EGI [CI 95%] |
|---|---|---:|---:|---:|---|---|
| PCD v0.3 (d04754c) | L4 | 68,33 | 8,272 | 52 | −1,25 [−5,83; +2,92] | −0,04 [−0,28; +0,20] |
| PCD-Wait | L4 | 68,33 | 8,661 | 51 | −1,25 [−6,25; +3,33] | −0,07 [−0,34; +0,17] |
| PCD-NonStop | L4 | 67,92 | 8,661 | 51 | −1,67 [−6,67; +2,92] | −0,07 [−0,34; +0,17] |
| PCD-safe | L4 | 67,92 | 8,272 | 52 | −1,67 [−6,25; +2,50] | −0,04 [−0,28; +0,20] |
| PCD-bound | L4 | 68,33 | 8,272 | 52 | −1,25 [−5,83; +2,92] | −0,04 [−0,28; +0,20] |
| PCD-collision | L4 | 68,33 | 8,272 | 52 | −1,25 [−5,83; +2,92] | −0,04 [−0,28; +0,20] |
| PCD-joint | L4 | 68,33 | 8,272 | 52 | −1,25 [−5,83; +2,92] | −0,04 [−0,28; +0,20] |
| PCD-boost | L4 | 68,33 | 8,272 | 52 | −1,25 [−5,83; +2,92] | −0,04 [−0,28; +0,20] |
| PCD-frontier | L4 | 67,50 | 8,415 | 54 | −2,08 [−6,67; +1,67] | +0,02 [−0,19; +0,25] |
| PCD-NonStop | A30 | 67,50 | 8,496 | 53 | −2,08 [−7,92; +3,75] | −0,04 [−0,23; +0,16] |
| PCD-boost | A30 | 68,33 | 8,774 | 54 | −1,25 [−6,67; +4,58] | −0,04 [−0,23; +0,17] |

PCD v0.3 là lượt chạy lại với cách cấp số ngẫu nhiên sửa ở vòng hai. Ở vòng một, v0.3 và bản bốn nhóm (four_group) cho cùng 240 chuỗi token: Acc 67,92, Recall@8 7,890, 51 nhóm.

## Baseline

| Phương án | GPU | Acc (%) | Recall@8 (%) | Nhóm đúng (tổng) | Acc − Det [CI 95%] | ΔEH − EGI [CI 95%] |
|---|---|---:|---:|---:|---|---|
| LFstart2 | A100 | 69,58 | 9,775 | 55 | +0,00 [−7,92; +8,76] | −0,00 [−0,25; +0,25] |
| TLC10 | A100 | 67,50 | 8,680 | 51 | −2,08 [−10,42; +5,42] | −0,04 [−0,31; +0,20] |
| EGI | A100 | 55,83 | 7,237 | 47 | −13,75 [−25,83; −2,50] | +0,00 [+0,00; +0,00] |
| Det | A100 | 69,58 | 5,325 | 34 | +0,00 [+0,00; +0,00] | −0,47 [−0,81; −0,17] |
| PL15 | A100 | 67,08 | 7,760 | 45 | −2,50 [−9,17; +4,17] | −0,25 [−0,59; +0,06] |
| M3 | A100 | 67,92 | 7,673 | 46 | −1,67 [−7,50; +4,17] | −0,19 [−0,54; +0,11] |
| RCD-05 | A100 | 68,75 | 8,044 | 50 | −0,83 [−5,83; +4,17] | +0,01 [−0,24; +0,23] |
| RCD v2 | A100 | 67,08 | 6,628 | 42 | −2,50 [−8,33; +2,50] | −0,27 [−0,49; −0,09] |

## Tiêu chí của vòng cuối (theo ước lượng ở seed 101)

| Bản | A3 (Acc so với Det) | Equal-hit so với EGI | Recall@8 so với TLC10 | Được đi tiếp |
|---|---|---|---|---|
| PCD-safe (L4) | trượt | trượt | trượt | không |
| PCD-bound (L4) | trượt | trượt | trượt | không |
| PCD-collision (L4) | trượt | trượt | trượt | không |
| PCD-joint (L4) | trượt | trượt | trượt | không |
| PCD-boost (L4) | trượt | trượt | trượt | không |
| PCD-frontier (L4) | trượt | đạt | trượt | không |
| PCD-boost (A30) | trượt | trượt | đạt | không |

## Đọc kết quả

- Không bản nào đạt A3 và không bản nào được đi tiếp sang seed khác.
- Không bản nào vượt LFstart2 về Recall@8.
- Các bản bound, collision, joint và boost (L4) có Acc, Recall và số nhóm trùng PCD v0.3: thay đổi gần như không chạm tới đáp án.
- frontier là bản duy nhất hơn EGI theo equal-hit, còn boost (A30) là bản duy nhất hơn TLC10 về Recall. Cả hai chênh lệch đều nhỏ, và CI của equal-hit chứa 0.

Phân tích chi tiết và cơ chế: `PCD 4 nhóm trên LLaDA seed 101.md`. Kết quả từng câu và file trong `results/` không đưa lên git, nên một số liên kết trong các báo cáo sẽ không mở được.
