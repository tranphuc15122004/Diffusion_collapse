# HNR so với EGI theo bài báo và TLC chính thức trên Dream-7B

Thiết kế khóa: `PREREG_DREAM_OFFICIAL.md`. 50 câu, seed 3737–4040, Modal L4, 800/800 ô, 0 lỗi. Bảng: `dream_off_final.txt` (cột open0 của tlc_off32 không có nghĩa). test_unseen không mở.

| Nhánh | Acc | Recall@8 | Nhóm đúng |
|---|---:|---:|---:|
| **lf_hnr** | **62,75** | **12,67** | **2,43** |
| egi_paper | 61,75 | 8,47 | 1,52 |
| tlc_off32 | 60,81 | 8,28 | 1,52 |
| det | 61,19 | 7,07 | 1,37 |

| lf_hnr trừ | Acc | Recall@8 | ΔEH |
|---|---|---|---|
| egi_paper | +1,00 [−1,63; +3,63] | +4,20 [+2,78; +5,76] | +0,80 [+0,52; +1,10] |
| tlc_off32 | +1,94 [−0,88; +4,88] | +4,39 [+2,54; +6,39] | +0,79 [+0,49; +1,11] |
| det | +1,56 [−3,94; +7,13] | +5,60 [+3,72; +7,70] | +0,77 [+0,52; +1,05] |

- **O1 đạt, O3 đạt, O4 đạt. O2 trượt**: accuracy ngang EGI, không hơn. Dự đoán: O1, O4 đúng; O2 sai.
- Riêng val: Recall − tlc_off32 +3,12 [+0,17; +6,39]; Recall − egi_paper +3,99 [+1,70; +6,71]; ΔEH − egi_paper +0,81 [+0,33; +1,41].
- A3 vẫn trượt: cận dưới −3,94, ngưỡng −3. Ước lượng điểm dương.
- Theo ước lượng điểm, HNR đứng đầu cả Acc, Recall và số nhóm. Phần hơn về Acc chưa rõ với nhánh nào.

So với LLaDA (`OFFICIAL_RESULTS.md`): trên LLaDA, lợi thế so với EGI nằm ở accuracy, còn đa dạng ở cùng số câu đúng chưa rõ; trên Dream thì ngược lại.
