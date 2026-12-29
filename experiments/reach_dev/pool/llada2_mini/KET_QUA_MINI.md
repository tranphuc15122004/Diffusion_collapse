# LLaDA2.0-mini trên CoverageQA test

288 ô. Chấm lại từ văn bản: 0 trong 2304 bản nháp khác điểm lưu trong ô.

| Lượt | Bản | Câu | Acc (%) | Recall@8 (%) | #Ans | Chuỗi mỗi câu | Giây mỗi câu |
|---|---|---:|---:|---:|---:|---:|---:|
| seed 404, RTX 3090 (báo cáo của partner) | Det | 94 | 66.89 | 7.08 | 0.83 | 256 | 64.57 |
| seed 404, RTX 3090 (báo cáo của partner) | ord20 | 94 | 67.02 | 8.7 | 0.99 | 256 | 65.53 |
| seed 404, RTX 3090 (báo cáo của partner) | OpenFirst | 94 | 67.15 | 8.94 | 1.34 | 286.8 | 108.61 |
| seed 404, A100 | Det | 1 | 100.00 | 3.85 | 1.00 | 256.0 | 14.5 |
| seed 404, A100 | ord20 | 1 | 100.00 | 3.85 | 1.00 | 256.0 | 14.6 |
| seed 404, A100 | OpenFirst | 1 | 100.00 | 7.69 | 2.00 | 267.0 | 18.5 |
| seed 505, A100 | Det | 95 | 68.42 | 7.17 | 0.82 | 256.0 | 14.4 |
| seed 505, A100 | ord20 | 95 | 68.95 | 8.76 | 0.95 | 256.0 | 14.6 |
| seed 505, A100 | OpenFirst | 95 | 69.87 | 9.22 | 1.33 | 286.5 | 23.7 |

## Chênh lệch ở seed 505, khoảng 95% lấy mẫu lại theo câu

| So | Câu | Acc (điểm) | Recall@8 (điểm) | #Ans | #Ans ở cùng số bản đúng |
|---|---:|---:|---:|---:|---:|
| OpenFirst − Det | 95 | +1.45 [-5.79, 8.55] | +2.05 [-0.25, 4.20] | +0.51 [0.35, 0.66] | +0.41 [0.27, 0.55] |
| OpenFirst − ord20 | 95 | +0.92 [-6.05, 7.63] | +0.46 [-2.62, 3.01] | +0.38 [0.21, 0.55] | +0.33 [0.19, 0.48] |

Quy tắc đã chốt (cận dưới của #Ans ở cùng số bản đúng lớn hơn 0 và cận dưới của Acc lớn hơn −3 điểm): **KHÔNG ĐẠT**.
