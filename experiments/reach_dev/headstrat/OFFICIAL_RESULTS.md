# HNR so với EGI và TLC bản chính thức

Thiết kế khóa: `PREREG_OFFICIAL.md`. LLaDA, 50 câu, seed 7171–7474, A30, 1.400/1.400 ô, 0 lỗi; mọi nhánh 32 bước, không còn token mask. Bảng: `off_final.txt`
(cột open0 của tlc_off* bằng 0 vì code gốc không ghi thứ tự chốt; bỏ qua). test_unseen không mở.

| Nhánh | Acc | Recall@8 | Nhóm đúng |
|---|---:|---:|---:|
| **lf_hnr** | 63,06 | **11,65** | **2,28** |
| egi_paper (theo bài báo, T đầu 0,9) | 54,81 | 10,04 | 1,98 |
| egi (nội bộ, T = 0,6) | 50,12 | 7,22 | 1,46 |
| tlc_off32 (code tác giả, mặc định) | 65,50 | 8,08 | 1,51 |
| tlc_off64 (code tác giả, cả canvas) | 64,50 | 7,54 | 1,41 |
| tlc10 (nội bộ) | 63,62 | 8,42 | 1,58 |
| det | 68,69 | 6,11 | 1,14 |

| lf_hnr trừ | Acc | Recall@8 | ΔEH |
|---|---|---|---|
| egi_paper | +8,25 [+3,19; +13,63] | +1,62 [+0,02; +3,17] | +0,17 [−0,04; +0,39] |
| tlc_off32 | −2,44 [−5,94; +1,00] | +3,58 [+2,26; +4,96] | +0,69 [+0,46; +0,93] |
| tlc_off64 | −1,44 [−4,56; +1,88] | +4,11 [+2,95; +5,34] | +0,77 [+0,54; +1,03] |
| det | −5,63 [−11,00; −0,19] | +5,54 [+3,82; +7,45] | +0,94 [+0,67; +1,23] |

## Đối chiếu tiêu chí
- **E1 TRƯỢT**: ΔEH so với egi_paper có CI chứa 0.
- **E2 đạt, sát nút**: cận dưới Recall chỉ +0,02. Riêng val: +0,56 [−2,00; +2,86], không rõ.
- **T1 ĐẠT** với cả hai cài đặt; val cũng đạt (+3,46 [+1,27; +5,71] và +3,96 [+2,37; +5,70]).
- A3 vẫn trượt. Không nhánh nào hơn HNR ở cả Acc và Recall.
- Dự đoán ghi trước: E1 SAI (đã đoán đạt), E2 và T1 đúng.

## Hệ quả (theo quy tắc đã khóa)
- Rút câu "HNR đa dạng hơn EGI". Các mức ΔEH − EGI khoảng +0,4 đến +0,8 ở các lượt trước là so với EGI nội bộ T = 0,6, yếu hơn bản theo bài báo.
- Được viết: "so với EGI theo bài báo, HNR có accuracy cao hơn 8 điểm và Recall@8 không thấp hơn; độ đa dạng ở cùng số câu đúng chưa phân biệt được".
- Luận điểm so với TLC được củng cố: đứng vững trước code gốc của tác giả.
- Chưa có egi_paper trên Dream, và chưa thử prompt chat_template.
