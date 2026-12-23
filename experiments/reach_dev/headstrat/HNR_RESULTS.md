# HNR (đẩy nhau ở token đầu, trong nucleus): kết quả xác nhận trên A30

> **Lưu ý (2026-12-23):** EGI ở đây là bản nội bộ (T = 0,6), yếu hơn EGI theo bài báo (T đầu 0,9). So với bản theo bài báo, ΔEH chưa rõ (`OFFICIAL_RESULTS.md`). Đừng trích "hơn EGI" từ file này.

> **Lưu ý (2026-12-22, 16:30):** các con số so với Self-Repulsion ở đây dùng Self-Repulsion trên nền Det. Trên LLaDA, nền này bất lợi cho nó: cửa sổ phạt gần như
> chỉ chạm token kết thúc (`SRSWEEP_RESULTS.md`). Đừng trích mức hơn về accuracy làm luận điểm; xem phép so trên cùng nền LFstart2, LLaDA (`FAIR_RESULTS.md`).

Thiết kế khóa: `PREREG_HNR.md`. 50 câu (30 DEV + 20 val_unseen), seed 1616, 1717, 1818, 1919, 1.400/1.400 ô. Bảng đầy đủ: `hnr_final_a30.txt`.

| Nhánh | Acc | Recall@8 | Nhóm đúng | Token đầu khác nhau |
|---|---:|---:|---:|---:|
| **lf_hnr** | 62,31 | **12,11** | **2,29** | 4,28 |
| det_hnr | 66,38 | 8,69 | 1,61 | 2,67 |
| Det | 68,38 | 6,93 | 1,23 | 1,91 |
| LFstart2 | 65,19 | 8,66 | 1,61 | 2,90 |
| TLC10 | 63,88 | 8,61 | 1,59 | 2,98 |
| EGI | 50,44 | 7,35 | 1,50 | 3,18 |
| Self-Repulsion trên Det | 43,12 | 12,24 | 2,29 | 6,82 |

| | lf_hnr | det_hnr |
|---|---|---|
| H1 Recall − TLC10 > 0 | **đạt** +3,50 [+2,27; +4,81] | trượt +0,08 [−1,10; +1,24] |
| H2 ΔEH − EGI > 0 | **đạt** +0,50 [+0,30; +0,71] | trượt +0,05 [−0,13; +0,24] |
| H3 (A3) cận dưới ΔAcc − Det ≥ −3 | trượt −6,06 [−11,13; −1,19] | trượt −2,00 [−4,56; +0,44] |

lf_hnr so với các mốc khác:
- Self-Repulsion: Recall −0,13 [−3,02; +2,30], Acc +19,19 [+13,50; +24,75], nhưng ΔEH −0,28 [−0,46; −0,11] (kém hơn khi cùng số câu đúng).
- TLC10: Acc −1,56 [−5,00; +1,69]. EGI: Acc +11,88 [+4,94; +19,06].
- Nền LFstart2: Recall +3,45 [+2,38; +4,60], Acc −2,88 [−5,50; −0,25].

Riêng val_unseen (20 câu), lf_hnr: Recall − TLC10 +2,97 [+1,22; +4,82]; ΔEH − EGI +0,41 [+0,11; +0,78]; Acc − Det −4,38 [−13,44; +3,91].

## Hiểu kết quả
- lf_hnr vượt rõ TLC10 và EGI về đa dạng, trên cả DEV lẫn val. Nó KHÔNG vượt mọi baseline trên mọi mặt: trượt A3, và Self-Repulsion
  có EH cao hơn (với giá là accuracy 43 %).
- Phần mất accuracy so với Det đến từ hai nguồn cỡ ngang nhau: lịch LFstart2 (−3,19) và lực đẩy (−2,88).
- LFstart2 trong lượt này cũng chỉ ngang TLC10 về Recall; phần hơn đến từ lực đẩy.

## Giới hạn
- 50 câu này đã dùng nhiều lần khi phát triển; HNR được chọn từ log của chính 50 câu này (seed khác). Đây là xác nhận trên seed mới, không phải câu mới.
- Một bộ dữ liệu, một mô hình.

## Lần lặp trên Modal L4 (seed 2020, 2121) và gộp 6 seed
Bảng: `hnr_final_modal.txt`, `hnr_final_six.txt`. Số của lf_hnr:

| So với | Modal, 2 seed | Gộp 6 seed | Gộp 6 seed, riêng val |
|---|---|---|---|
| Recall − TLC10 | +3,87 [+2,61; +5,20] | +3,63 [+2,47; +4,86] | +3,26 [+1,63; +4,97] |
| ΔEH − EGI | +0,49 [+0,29; +0,71] | +0,50 [+0,31; +0,70] | +0,43 [+0,13; +0,79] |
| Acc − Det | −4,38 [−10,00; +1,38] | −5,50 [−10,63; −0,50] | −4,58 [−13,44; +3,96] |
| Acc − TLC10 | +2,00 [−0,50; +4,88] | −0,38 [−3,13; +2,42] | +2,92 [−1,88; +8,44] |
| Recall − Self-Repulsion | +0,28 [−2,55; +2,55] | +0,01 [−2,73; +2,11] | −2,09 [−8,13; +2,01] |
| ΔEH − Self-Repulsion | −0,10 [−0,28; +0,06] | −0,22 [−0,37; −0,07] | −0,18 [−0,42; +0,05] |

H1 và H2 lặp lại trên phần cứng khác; A3 vẫn trượt.
