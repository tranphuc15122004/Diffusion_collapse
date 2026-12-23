# HNR trên Dream-v0-Instruct-7B (không chỉnh hằng số nào)

> **Lưu ý (2026-12-23):** EGI ở đây là bản nội bộ (T = 0,6), yếu hơn EGI theo bài báo (T đầu 0,9). So với bản theo bài báo, ΔEH chưa rõ (`OFFICIAL_RESULTS.md`). Đừng trích "hơn EGI" từ file này.

> **Lưu ý (2026-12-22, 16:30):** các con số so với Self-Repulsion ở đây dùng Self-Repulsion trên nền Det. Trên LLaDA (và một phần trên Dream), nền này bất lợi cho nó: cửa sổ phạt phần lớn
> chạm token kết thúc (`SRSWEEP_RESULTS.md`). Đừng trích mức hơn về accuracy làm luận điểm; xem phép so trên cùng nền LFstart2, LLaDA (`FAIR_RESULTS.md`).

Thiết kế khóa: `PREREG_DREAM.md`. 50 câu (30 DEV + 20 val), seed 3131, 3232, Modal L4, 600/600 ô. Bảng: `dream_final.txt`.

| Nhánh | Acc | Recall@8 | Nhóm đúng |
|---|---:|---:|---:|
| **lf_hnr** | **64,38** | 13,19 | 2,47 |
| LFstart2 | 64,38 | 9,38 | 1,67 |
| Det | 62,75 | 7,21 | 1,38 |
| TLC10 | 62,12 | 9,35 | 1,68 |
| EGI | 61,50 | 8,27 | 1,53 |
| Self-Repulsion trên Det | 51,88 | 15,25 | 2,89 |

| Giả thuyết | Kết quả | |
|---|---|---|
| D1 Recall − TLC10 > 0 | +3,84 [+2,01; +5,76] | đạt |
| D2 ΔEH − EGI > 0 | +0,73 [+0,46; +1,02] | đạt |
| D3 (A3) cận dưới ΔAcc − Det ≥ −3 | +1,63 [−4,75; +7,75] | trượt (chưa đủ chắc: ước lượng dương nhưng CI rộng) |
| D4 Recall − LFstart2 > 0 | +3,82 [+2,48; +5,31]; Acc 0,00 [−2,75; +2,75] | đạt |

So với Self-Repulsion: Acc +12,50 [+5,13; +19,63], nhưng Recall −2,06 [−5,06; +0,90] và ΔEH −0,34 [−0,65; −0,07]: Self-Repulsion đa dạng hơn.
Riêng val (20 câu): Recall − TLC10 +3,20 [−0,20; +6,93] (CI chứa 0); ΔEH − EGI +0,81 [+0,31; +1,37].

## Lần lặp trên 4 seed mới (`PREREG_DREAM2.md`, seed 3333–3636, 1.200/1.200 ô, bảng `dream2_final.txt`)

| Nhánh | Acc | Recall@8 | Nhóm đúng |
|---|---:|---:|---:|
| **lf_hnr** | 61,50 | 13,10 | 2,49 |
| LFstart2 | 63,12 | 9,02 | 1,66 |
| Det | 61,50 | 6,94 | 1,31 |
| TLC10 | 62,50 | 8,95 | 1,76 |
| EGI | 61,62 | 8,27 | 1,49 |
| Self-Repulsion trên Det | 49,19 | 14,73 | 2,81 |

- D1 đạt: Recall − TLC10 +4,15 [+2,55; +5,88]; val +3,22 [+0,91; +5,93].
- D2 đạt: ΔEH − EGI +0,83 [+0,53; +1,15]; val +0,87 [+0,36; +1,50].
- D3 (A3) trượt: Acc − Det 0,00 [−5,44; +5,56]. Bằng nhau về ước lượng, CI vẫn quá rộng.
- D4 đạt: Recall − LFstart2 +4,07 [+2,78; +5,49]; Acc −1,63 [−4,00; +0,88].
- Gộp 6 seed (gộp sau khi xem, chỉ là phụ, `dream6_final.txt`): Acc − Det +0,54 [−5,04; +6,13]. CI gần như không hẹp lại khi thêm seed: biến thiên nằm ở giữa các CÂU,
  nên muốn kết luận A3 phải có thêm câu, không phải thêm seed. Theo prereg, không chạy thêm seed cho D3.
