# Kết quả tạm tính trên máy

15926/15926 ô

Trên CoverageQA, InfChat, PopQA và 40 câu chẩn đoán, nhánh `scout` chỉ gồm những câu mà nó chuyển vị trí; các câu còn lại trùng bản cố định đã lưu nên không chạy lại (riêng CoverageQA seed 404 chạy đủ).

| Mô hình | Tập | Nhánh | Ô | Acc (%) | #Ans | Recall@8 (%) |
|---|---|---|---:|---:|---:|---:|
| dream | E tách muộn | det_post | 402 | 45.52 | 0.652 | 9.08 |
| dream | E tách muộn | egi_check | 402 | 37.53 | 1.077 | 14.90 |
| dream | E tách muộn | egi_paper | 402 | 34.83 | 1.152 | 15.21 |
| dream | E tách muộn | fixed | 402 | 35.45 | 0.913 | 12.37 |
| dream | E tách muộn | hot_first | 402 | 38.84 | 1.289 | 17.28 |
| dream | E tách muộn | hot_j | 402 | 53.51 | 1.925 | 25.08 |
| dream | E tách muộn | hot_j_plus_1 | 402 | 56.93 | 1.376 | 18.20 |
| dream | E tách muộn | lead | 402 | 58.43 | 1.341 | 17.81 |
| dream | E tách muộn | scout | 402 | 33.92 | 0.940 | 12.64 |
| dream | E tách ở token 1 | det_post | 402 | 28.89 | 0.381 | 5.54 |
| dream | E tách ở token 1 | egi_paper | 402 | 31.78 | 0.995 | 13.39 |
| dream | E tách ở token 1 | fixed | 402 | 38.00 | 1.047 | 14.39 |
| dream | E tách ở token 1 | hot_first | 402 | 36.50 | 1.410 | 19.11 |
| dream | E tách ở token 1 | hot_j | 402 | 40.30 | 1.025 | 13.98 |
| dream | E tách ở token 1 | lead | 402 | 42.07 | 1.020 | 13.85 |
| dream | E tách ở token 1 | scout | 402 | 37.97 | 1.037 | 14.25 |
| dream | T | donor | 190 | 49.21 | 0.989 | 6.32 |
| dream | T | early_hidden | 190 | 38.16 | 0.889 | 6.06 |
| dream | T | early_visible | 190 | 59.87 | 1.537 | 10.27 |
| dream | T | late_hidden | 190 | 48.62 | 0.968 | 6.46 |
| dream | T | late_visible | 190 | 63.55 | 1.305 | 8.36 |
| dream | covsentence | det_post | 190 | 63.95 | 1.195 | 6.66 |
| dream | covsentence | egi_check | 190 | 64.93 | 1.516 | 9.58 |
| dream | covsentence | egi_paper | 190 | 55.13 | 1.547 | 10.41 |
| dream | covsentence | openfirst | 190 | 64.28 | 1.416 | 10.44 |
| dream | covsentence | scout | 190 | 63.36 | 2.258 | 13.31 |
| dream | covtest | hidden | 190 | 35.92 | 1.079 | 7.50 |
| dream | covtest | scout | 99 | 68.56 | 2.222 | 14.29 |
| dream | popqa | scout | 34 | 67.65 | 0.676 | 67.65 |
| dream | shared_prefix | scout | 40 | 96.88 | 2.500 | 40.88 |
| llada | E tách muộn | det_post | 402 | 32.46 | 0.430 | 6.44 |
| llada | E tách muộn | egi_check | 402 | 21.11 | 0.677 | 9.90 |
| llada | E tách muộn | egi_paper | 402 | 23.60 | 0.883 | 12.58 |
| llada | E tách muộn | fixed | 402 | 20.30 | 0.590 | 8.13 |
| llada | E tách muộn | hot_first | 402 | 25.93 | 0.970 | 13.26 |
| llada | E tách muộn | hot_j | 402 | 39.86 | 1.420 | 19.17 |
| llada | E tách muộn | hot_j_plus_1 | 402 | 42.35 | 1.067 | 14.50 |
| llada | E tách muộn | lead | 402 | 43.16 | 1.007 | 13.49 |
| llada | E tách muộn | scout | 402 | 20.09 | 0.600 | 8.46 |
| llada | E tách ở token 1 | det_post | 402 | 29.23 | 0.328 | 4.78 |
| llada | E tách ở token 1 | egi_paper | 402 | 19.53 | 0.607 | 8.25 |
| llada | E tách ở token 1 | fixed | 402 | 22.20 | 0.704 | 9.55 |
| llada | E tách ở token 1 | hot_first | 402 | 25.12 | 1.012 | 14.01 |
| llada | E tách ở token 1 | hot_j | 402 | 28.98 | 0.692 | 9.54 |
| llada | E tách ở token 1 | lead | 402 | 29.07 | 0.662 | 9.16 |
| llada | E tách ở token 1 | scout | 402 | 22.20 | 0.697 | 9.43 |
| llada | T | donor | 190 | 58.49 | 1.074 | 7.35 |
| llada | T | early_hidden | 190 | 55.46 | 1.105 | 7.68 |
| llada | T | early_visible | 190 | 61.05 | 1.495 | 10.72 |
| llada | T | late_hidden | 190 | 57.11 | 1.032 | 6.91 |
| llada | T | late_visible | 190 | 62.24 | 1.168 | 8.49 |
| llada | covsentence | det_post | 190 | 55.13 | 1.353 | 7.89 |
| llada | covsentence | egi_check | 190 | 59.28 | 1.584 | 9.35 |
| llada | covsentence | egi_paper | 190 | 53.09 | 1.589 | 9.67 |
| llada | covsentence | openfirst | 190 | 52.37 | 1.400 | 8.48 |
| llada | covsentence | scout | 190 | 53.62 | 2.126 | 10.80 |
| llada | covtest | hidden | 190 | 48.68 | 1.242 | 7.92 |
| llada | covtest | scout | 111 | 62.16 | 1.757 | 11.52 |
| llada | popqa | scout | 29 | 34.05 | 0.448 | 44.83 |
| llada | shared_prefix | scout | 44 | 85.23 | 1.909 | 30.26 |

## Số câu SCOUT chuyển khỏi token 1

| Mô hình | Tập | Câu chuyển |
|---|---|---:|
| dream | E | 88 |
| dream | covsentence | 95 |
| dream | covtest | 1 |
| dream | inftest | 5 |
| dream | popqa | 34 |
| dream | shared_prefix | 20 |
| llada | E | 67 |
| llada | covsentence | 95 |
| llada | covtest | 4 |
| llada | inftest | 8 |
| llada | popqa | 29 |
| llada | shared_prefix | 22 |

## Chênh lệch, lấy trung bình các seed theo câu rồi bốc lại theo câu (95%)

| Mô hình | Tập | So sánh | Câu | #Ans ở cùng số lượt đúng | Acc (điểm) |
|---|---|---|---:|---:|---:|
| dream | E tách muộn | scout − fixed | 201 | +0.037 [0.004, 0.073] | -1.52 [-3.08, -0.09] |
| dream | E tách muộn | scout − det_post | 201 | +0.186 [0.126, 0.253] | -11.60 [-16.76, -6.56] |
| dream | E tách muộn | scout − egi_paper | 201 | -0.023 [-0.080, 0.031] | -0.90 [-4.60, 2.95] |
| dream | E tách muộn | scout − egi_check | 201 | -0.006 [-0.068, 0.052] | -3.61 [-7.34, 0.16] |
| dream | E tách muộn | hot_j − hot_first | 201 | +0.275 [0.200, 0.354] | +14.68 [11.38, 18.00] |
| dream | E tách muộn | hot_j − lead | 201 | +0.544 [0.449, 0.641] | -4.91 [-6.84, -2.99] |
| dream | E tách muộn | hot_j − hot_j_plus_1 | 201 | +0.493 [0.398, 0.594] | -3.42 [-5.50, -1.37] |
| dream | E tách ở token 1 | scout − fixed | 201 | -0.002 [-0.020, 0.010] | -0.03 [-0.87, 0.78] |
| dream | E tách ở token 1 | scout − det_post | 201 | +0.227 [0.161, 0.297] | +9.08 [5.07, 13.15] |
| dream | E tách ở token 1 | scout − egi_paper | 201 | +0.003 [-0.057, 0.065] | +6.19 [2.55, 9.83] |
| dream | E tách ở token 1 | hot_j − hot_first | 201 | -0.255 [-0.325, -0.189] | +3.79 [0.72, 6.84] |
| dream | E tách ở token 1 | hot_j − lead | 201 | +0.021 [0.002, 0.043] | -1.77 [-2.80, -0.90] |
| dream | covsentence | scout − openfirst | 95 | +0.736 [0.545, 0.939] | -0.92 [-5.00, 3.23] |
| dream | covsentence | scout − det_post | 95 | +0.855 [0.627, 1.101] | -0.59 [-5.79, 4.87] |
| dream | covsentence | scout − egi_paper | 95 | +0.487 [0.274, 0.710] | +8.22 [4.41, 12.43] |
| dream | covsentence | scout − egi_check | 95 | +0.677 [0.472, 0.901] | -1.58 [-5.53, 2.37] |
| llada | E tách muộn | scout − fixed | 201 | +0.015 [-0.010, 0.045] | -0.22 [-1.06, 0.72] |
| llada | E tách muộn | scout − det_post | 201 | +0.099 [0.057, 0.146] | -12.38 [-16.79, -8.02] |
| llada | E tách muộn | scout − egi_paper | 201 | -0.046 [-0.082, -0.011] | -3.51 [-6.50, -0.31] |
| llada | E tách muộn | scout − egi_check | 201 | -0.007 [-0.043, 0.029] | -1.03 [-4.01, 2.15] |
| llada | E tách muộn | hot_j − hot_first | 201 | +0.138 [0.078, 0.202] | +13.93 [10.70, 17.26] |
| llada | E tách muộn | hot_j − lead | 201 | +0.374 [0.284, 0.469] | -3.30 [-4.85, -1.74] |
| llada | E tách muộn | hot_j − hot_j_plus_1 | 201 | +0.314 [0.227, 0.407] | -2.49 [-4.20, -0.78] |
| llada | E tách ở token 1 | scout − fixed | 201 | +0.000 [-0.007, 0.007] | +0.00 [-0.19, 0.16] |
| llada | E tách ở token 1 | scout − det_post | 201 | +0.153 [0.104, 0.207] | -7.03 [-11.19, -2.98] |
| llada | E tách ở token 1 | scout − egi_paper | 201 | +0.012 [-0.030, 0.053] | +2.67 [-0.34, 5.72] |
| llada | E tách ở token 1 | hot_j − hot_first | 201 | -0.200 [-0.272, -0.131] | +3.86 [1.46, 6.34] |
| llada | E tách ở token 1 | hot_j − lead | 201 | +0.009 [-0.003, 0.023] | -0.09 [-0.72, 0.50] |
| llada | covsentence | scout − openfirst | 95 | +0.625 [0.419, 0.845] | +1.25 [-3.03, 5.79] |
| llada | covsentence | scout − det_post | 95 | +0.633 [0.427, 0.850] | -1.51 [-6.25, 3.55] |
| llada | covsentence | scout − egi_paper | 95 | +0.486 [0.302, 0.676] | +0.53 [-3.75, 5.26] |
| llada | covsentence | scout − egi_check | 95 | +0.560 [0.369, 0.766] | -5.66 [-9.74, -1.32] |
