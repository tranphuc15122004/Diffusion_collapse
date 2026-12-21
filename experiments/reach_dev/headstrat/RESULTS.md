# LFstart2 + phân tầng token đầu: kết quả (22/12/2026, 4 seed)

Thiết kế khóa trong `PREREG.md` (seed 1212/1313 thêm sau khi xem 808/909, ghi trước khi sinh). LLaDA-8B-Instruct BF16 trên
Modal L4, 50 câu CoverageQA (30 DEV + 20 val_unseen), seed 808, 909, 1212, 1313, 8 lượt mỗi câu. 1.000 ô, mọi nhánh trong cùng
job. Gộp seed trong câu, bootstrap 5.000 lần theo câu. Số đầy đủ: `final4.txt` (4 seed), `final_new2.txt` (2 seed mới),
`final.txt` (808/909). Chi phí Modal khoảng 6 USD.

## Bảng chính (50 câu × 4 seed)

| Nhánh | Acc % | Recall@8 % | Nhóm đúng / câu | Token đầu khác nhau | Bước mở vị trí 0 |
|---|---:|---:|---:|---:|---:|
| **lf_strat** | 64,44 | **8,71** | **1,61** | 2,85 | 16,8 |
| lf_iid | 64,31 | 7,96 | 1,46 | 2,65 | 16,8 |
| Det | 68,62 | 6,51 | 1,18 | 1,91 | 31,7 |
| TLC10 | 62,25 | 8,43 | 1,60 | 2,99 | 19,7 |
| EGI | 50,50 | 7,30 | 1,50 | 3,26 | 9,2 |

| So sánh | 4 seed | Chỉ val, 4 seed | Chỉ 2 seed mới |
|---|---|---|---|
| H1 strat − iid, Recall@8 | **+0,75 [+0,26; +1,33]** (20↑ 6↓) | **+0,99 [+0,16; +2,00]** | +0,34 [−0,35; +1,07] |
| H1 strat − iid, ΔEH | **+0,15 [+0,07; +0,23]** | **+0,12 [+0,01; +0,24]** | +0,11 [−0,01; +0,24] |
| H1 strat − iid, Acc (định lý: 0) | +0,13 [−1,44; +1,56] | −0,47 | −0,38 |
| H2 − TLC10, Recall@8 | +0,28 [−0,48; +1,29] | −0,44 [−1,18; +0,29] | +0,42 |
| H3 − EGI, ΔEH | −0,07 [−0,21; +0,05] | −0,13 [−0,33; +0,06] | **−0,18 [−0,34; −0,03]** |
| H4 − Det, Acc | −4,19 [−9,13; +0,44] | −7,66 [−16,7; −0,8] | −5,63 |
| − TLC10, Acc | +2,19 [−0,38; +4,75] | 0,00 | +1,25 |
| − EGI, Acc / Recall | **+13,9** / **+1,40 [+0,20; +2,88]** | +15,0 / +0,92 | +14,5 / +1,10 |

## Đọc kết quả

1. **H1 đạt trên 4 seed gộp, cả riêng val**: phân tầng token đầu thêm 0,75 điểm Recall@8 và 0,15 nhóm khi cân bằng hit,
   accuracy không đổi. Chỉ trên 2 seed mới thì cùng chiều nhưng chưa có ý nghĩa: hiệu ứng thật nhỏ hơn con số 808/909
   (+1,15) ban đầu. Định lý chỉ bảo đảm không âm theo kỳ vọng.
2. **Cơ chế**: Det mở vị trí 0 ở bước ~32, nên phân tầng không có tác dụng; LFstart2 mở ở bước ~17.
3. **So với baseline: không vượt về độ đa dạng.** Ngang TLC10 về recall và equal-hit, accuracy cao hơn 2,2 điểm nhưng CI chứa 0
   (trên val bằng 0). Thua EGI nhẹ về equal-hit (−0,07; trên 2 seed mới −0,18 có ý nghĩa), nhưng accuracy +13,9 và recall +1,4.
   Phân tầng thu hẹp khoảng cách LFstart2 − EGI từ −0,19 (có ý nghĩa) xuống −0,07.
4. **A3 trượt** (cận dưới −9,1 so với Det), do LFstart2.

**Kết luận cho bài**: đóng góp vững là phân tầng token đầu như một thành phần giữ nguyên luật, không hằng số, có hiệu ứng nhỏ
nhưng có ý nghĩa khi vị trí đầu được mở sớm. Chưa có bằng chứng method vượt TLC10 hay EGI về độ đa dạng.
