# HNR và Self-Repulsion trên cùng nền LFstart2

Thiết kế khóa: `PREREG_SRFAIR.md`. LLaDA, 50 câu, seed 6161–6464, A30, 1.200/1.200 ô, 0 lỗi. Bảng: `fair_final.txt`. test_unseen không mở.
Nhánh có x: không phạt token kết thúc. Đây là bản chúng tôi thêm để Self-Repulsion có điều kiện tốt nhất, không có trong bài gốc (λ gốc = 64).

| Nhánh | Acc | Recall@8 | Nhóm đúng | Acc: lf_hnr − nhánh | Recall: lf_hnr − nhánh | ΔEH: lf_hnr − nhánh |
|---|---:|---:|---:|---|---|---|
| **lf_hnr** | 62,50 | 11,89 | 2,29 | | | |
| λ = 4 | 61,94 | 9,96 | 1,89 | +0,56 [−2,06; +2,88] | +1,94 [+0,88; +3,09] | +0,34 [+0,19; +0,51] |
| λ = 4x | 63,62 | 10,00 | 1,89 | −1,13 [−3,75; +1,25] | +1,90 [+0,80; +3,08] | +0,36 [+0,21; +0,53] |
| λ = 16 | 51,62 | 12,65 | 2,48 | +10,88 [+6,38; +15,38] | −0,76 [−1,83; +0,39] | −0,27 [−0,43; −0,12] |
| λ = 16x | 59,88 | 12,60 | 2,49 | +2,63 [−0,88; +6,06] | −0,71 [−1,80; +0,48] | −0,17 [−0,36; −0,01] |
| λ = 64 (gốc) | 49,00 | 14,36 | 2,77 | +13,50 [+8,13; +18,94] | −2,47 [−3,74; −1,26] | −0,53 [−0,76; −0,32] |

**Tiêu chí đã khóa: HNR không bị vượt.** Không nhánh nào có cả Acc và Recall ≥ lf_hnr.

## Đọc kết quả
- So với bản gốc λ = 64 trên cùng nền: HNR giữ thêm 13,5 điểm accuracy, đổi lại ít đa dạng hơn. Mức chênh accuracy lớn không chỉ do nền Det.
- So với λ = 4 / 4x: accuracy ngang nhau, HNR đa dạng hơn rõ.
- So với λ = 16x: **không phân thắng bại rõ**. HNR +2,63 Acc và −0,71 Recall, cả hai CI chứa 0; equal-hit nghiêng về λ = 16x (cận trên −0,005, sát 0).
- Phần lớn accuracy mà λ = 16 mất là do phạt token kết thúc: bỏ phạt đó, Acc từ 51,6 lên 59,9.

## Được viết và không được viết
- Được: "HNR nằm trên đường đánh đổi accuracy–đa dạng, không bị cấu hình Self-Repulsion nào đã thử vượt ở cả hai trục, và không phải chỉnh λ."
- Không: "HNR vượt Self-Repulsion". Self-Repulsion đa dạng hơn ở λ ≥ 16, và bản 16x (đã sửa cho mô hình này) là đối thủ ngang tầm.
- "Không bị vượt" xét theo ước lượng điểm, trên 50 câu đã dùng khi phát triển.
