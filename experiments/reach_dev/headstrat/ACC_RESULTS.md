# Nâng accuracy của HNR: không bản nào đạt, giữ lf_hnr

Thiết kế khóa: `PREREG_ACC.md`. LLaDA, A30, seed 5151–5454, 1.200/1.200 ô. Bảng: `acc_final.txt`. 50 câu phát triển dùng lại.

| Nhánh | Acc | Recall@8 | Nhóm đúng |
|---|---:|---:|---:|
| lf_hnr | 62,50 | 11,67 | 2,30 |
| hnr10 (cổng rho = 0,1) | 64,00 | 9,71 | 1,87 |
| hnr10c (cổng + đuôi lạnh) | 64,12 | 9,72 | 1,88 |
| Det | 68,81 | 7,28 | 1,26 |
| det_c | 69,62 | 6,95 | 1,24 |
| TLC10 | 62,38 | 8,44 | 1,58 |

| Tiêu chí | hnr10 | hnr10c |
|---|---|---|
| A1 Recall − TLC10, cận dưới > 0 | +1,27 [+0,25; +2,35] ĐẠT | +1,28 [+0,26; +2,36] ĐẠT |
| A2 Acc − Det, cận dưới ≥ −3 | −4,81 [−9,25; −0,50] TRƯỢT | −4,69 [−9,19; −0,31] TRƯỢT |
| A3' Acc − lf_hnr, cận dưới > 0 | +1,50 [−0,94; +3,75] TRƯỢT | +1,63 [−0,81; +3,88] TRƯỢT |

Kết luận theo quy tắc đã khóa: giữ lf_hnr. Không chỉnh accuracy thêm trên 50 câu này.
- Đổi chác: cổng rho được khoảng +1,5 Acc (chưa chắc) nhưng mất 1,96 Recall [−3,17; −0,94] và 0,42 ΔEH [−0,61; −0,25] (chắc).
- Dấu không đồng nhất: dev +3,13 [+1,15; +5,42], val −0,94 [−6,09; +3,28]. Lợi ích chỉ thấy trên phần dev.
- Đuôi lạnh gần như không có tác dụng: hnr10c − hnr10 = +0,13 [−0,13; +0,38]. Ước lượng lạc quan +1,7 không thành sự thật.
- lf_hnr lặp lại: Recall − TLC10 +3,23 [+2,07; +4,42], ΔEH +0,62 [+0,41; +0,84], Acc − TLC10 +0,13 [−3,13; +3,25], Acc − Det −6,31 [−10,88; −1,75].
- Dự đoán ghi trước: A1 đúng, A2 trượt đúng, A3' của hnr10c SAI (đã đoán đạt). Đừng trích riêng con số dev.
