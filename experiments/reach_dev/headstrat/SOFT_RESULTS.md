# Phạt mềm (lf_soft2) và lần lặp thứ hai của lf_hnr

> **Lưu ý (2026-12-23):** EGI ở đây là bản nội bộ (T = 0,6), yếu hơn EGI theo bài báo (T đầu 0,9). So với bản theo bài báo, ΔEH chưa rõ (`OFFICIAL_RESULTS.md`). Đừng trích "hơn EGI" từ file này.

Thiết kế khóa: `PREREG_SOFT.md`. 50 câu, seed 2222, 2323, 2424, 2525, A30, 1.200/1.200 ô. Bảng: `soft_final.txt`. test_unseen không mở.

| Nhánh | Acc | Recall@8 | Nhóm đúng |
|---|---:|---:|---:|
| lf_soft2 | 63,38 | 9,83 | 1,89 |
| **lf_hnr** | 62,44 | **11,47** | **2,23** |
| Det | 69,00 | 6,22 | 1,17 |
| LFstart2 | 64,31 | 8,03 | 1,52 |
| TLC10 | 61,38 | 8,05 | 1,54 |
| EGI | 49,81 | 7,08 | 1,46 |

| Giả thuyết | lf_soft2 | lf_hnr (lặp lại) |
|---|---|---|
| S1 Recall − TLC10 > 0 | đạt +1,78 [+0,70; +2,96] | đạt +3,42 [+1,91; +5,07] |
| S2 ΔEH − EGI > 0 | trượt (sát) +0,124 [−0,003; +0,254] | đạt +0,39 [+0,23; +0,58] |
| S3 (A3) cận dưới ΔAcc − Det ≥ −3 | trượt −5,63 [−9,81; −1,75] | trượt −6,56 [−11,25; −2,00] |
| S4 ΔAcc − lf_hnr > 0 | trượt +0,94 [−0,75; +2,56] | – |

lf_soft2 kém lf_hnr 1,64 Recall [−2,48; −0,97] mà không có mức lợi accuracy chắc chắn. Dự đoán ghi trước: S1 đúng, S3 đúng, S2 sai (đã đoán đạt).

Quyết định: giữ **lf_hnr**, bỏ phạt mềm. lf_hnr nay đạt H1 và H2 ở ba lượt độc lập về seed (A30 4 seed, Modal 2 seed, A30 4 seed), và trượt A3 ở cả ba.
Phần lớn khoảng cách với Det đến từ nền LFstart2 (−4,69 điểm trong lượt này), nên đổi dạng lực đẩy không cứu được A3.
