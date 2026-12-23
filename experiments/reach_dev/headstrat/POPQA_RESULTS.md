# HNR trên PopQA: cái giá khi chỉ có một đáp án đúng

> **Lưu ý (2026-12-22, 16:30):** các con số so với Self-Repulsion ở đây dùng Self-Repulsion trên nền Det. Trên LLaDA, nền này bất lợi cho nó: cửa sổ phạt gần như
> chỉ chạm token kết thúc (`SRSWEEP_RESULTS.md`). Đừng trích mức hơn về accuracy làm luận điểm; xem phép so trên cùng nền LFstart2, LLaDA (`FAIR_RESULTS.md`).

Thiết kế khóa: `PREREG_POPQA.md`. 100 câu dev_touched, seed 3030, 8 lượt mỗi câu, Modal L4, 500/500 ô. Bảng: `popqa_final.txt`; số từng câu: `popqa_rows.txt`.

| Nhánh | Acc | any@8 | Token đầu khác nhau |
|---|---:|---:|---:|
| lf_hnr | 23,25 | 36,0 | 5,23 |
| LFstart2 | 24,88 | 34,0 | 3,75 |
| Det | 24,88 | 29,0 | 3,01 |
| TLC10 | 23,88 | 37,0 | 4,21 |
| Self-Repulsion trên Det | 15,25 | 35,0 | 7,28 |

| lf_hnr so với | Acc | any@8 |
|---|---|---|
| LFstart2 (giá của lực đẩy) | −1,62 [−3,25; −0,12] | +2,0 [−2,0; +6,0] |
| Det | −1,62 [−3,75; +0,38] | +7,0 [+1,0; +14,0] |
| TLC10 | −0,62 [−2,75; +1,25] | −1,0 [−6,0; +3,0] |
| Self-Repulsion | +8,00 [+4,25; +11,88] | +1,0 [−5,0; +8,0] |

## Đối chiếu dự đoán ghi trước
- "Mất nhiều Acc hơn trên CoverageQA (−2,7)": SAI theo điểm tuyệt đối (−1,62). Nhưng Acc nền ở đây chỉ ~25 % nên ít chỗ để mất; tính theo tỉ lệ
  thì mất ~6,5 % Acc nền, so với ~4,1 % trên CoverageQA (2,67/65,58). Không nên viết là "PopQA rẻ hơn".
- "Mất ít hơn Self-Repulsion": đúng (Self-Repulsion −9,62 so với Det).
- "any@8 không giảm": đúng so với nền; cũng không hơn TLC10.

## Giới hạn
Một seed; bộ chấm theo alias khắt khe (ví dụ "Comedy" không khớp "comedy film"); câu dev, không phải val. Acc nền thấp, nên phép đo ít nhạy với các câu
mô hình biết chắc, là chỗ lực đẩy có thể hại nhất.
