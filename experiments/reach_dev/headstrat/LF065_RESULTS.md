# LF065 + phân tầng token đầu: kết quả xác nhận (A30, seed 808, 909, 1212, 1313; 50 câu; 1.000/1.000 ô)

Thiết kế khóa: `PREREG_LF065.md`. Bảng đầy đủ: `lf065_final.txt`. test_unseen không mở.

| Nhánh | Acc | Recall@8 | Nhóm |
|---|---:|---:|---:|
| lf065_strat | 64,81 | 8,79 | 1,63 |
| lf065_iid | 64,62 | 8,08 | 1,48 |
| Det | 69,50 | 6,13 | 1,15 |
| TLC10 | 63,50 | 8,19 | 1,54 |
| EGI | 51,12 | 7,39 | 1,49 |

| Giả thuyết | Kết quả (CI 95%) | |
|---|---|---|
| B1 Recall − TLC10 > 0 | +0,60 [−0,11; +1,34] | trượt |
| B2 ΔEH − EGI > 0 | −0,05 [−0,16; +0,06] | trượt |
| B3 cận dưới ΔAcc − Det ≥ −3 | −4,69 [−9,25; −0,50] | trượt |
| B4 so với iid | Recall +0,72 [+0,18; +1,30]; Acc +0,19 [−1,19; +1,56] | đạt |

Riêng val_unseen (20 câu): Recall − TLC10 +0,09 [−0,97; +1,33]; strat − iid +0,45 [−0,44; +1,56]; Acc − Det −9,06 [−17,97; −1,88].
Phần lợi so với TLC10 nằm ở các câu DEV (+0,94 [+0,09; +1,81]), là các câu đã dùng khi phát triển.

Kết luận: LF065 bị loại làm method chính. Phân tầng token đầu lặp lại được mức tăng trên một nền khác: LFstart2 +0,75 (L4, 4 seed,
cùng 50 câu) và LF065 +0,72 (A30, 4 seed), accuracy gần như không đổi. Chưa tách riêng được hiệu ứng trên val_unseen.
