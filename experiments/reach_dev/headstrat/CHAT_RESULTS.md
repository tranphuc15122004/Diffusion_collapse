# HNR với prompt chat trên LLaDA

Thiết kế khóa: `PREREG_CHAT.md`. LLaDA-8B-Instruct, chat_template, 50 câu, seed 8181–8484, A30, 1.000/1.000 ô. Bảng: `chat_final.txt` (cột open0 của tlc_off32 không có nghĩa). test_unseen không mở.
Lệch kế hoạch: 8181 và 8282 chạy trên GPU2 thay vì GPU0. Lượt trên GPU0 hết bộ nhớ trước khi ghi ô nào, vì người khác vào dùng; bảng chưa được xem khi đổi.

| Nhánh | Acc | Recall@8 | Nhóm đúng |
|---|---:|---:|---:|
| **lf_hnr** | 59,00 | **12,10** | **2,14** |
| lfstart2 | **61,81** | 8,31 | 1,45 |
| egi_paper | 56,06 | 10,23 | 1,89 |
| tlc_off32 | 60,62 | 7,94 | 1,38 |
| det | 57,75 | 5,98 | 1,07 |

| lf_hnr trừ | Acc | Recall@8 | ΔEH |
|---|---|---|---|
| tlc_off32 | −1,63 [−5,06; +1,81] | +4,15 [+2,53; +6,04] | +0,60 [+0,38; +0,84] |
| egi_paper | +2,94 [−0,50; +6,31] | +1,87 [+0,32; +3,61] | +0,15 [−0,01; +0,33] |
| lfstart2 | −2,81 [−5,38; −0,44] | +3,79 [+2,36; +5,54] | +0,60 [+0,41; +0,82] |
| det | +1,25 [−3,25; +5,88] | +6,12 [+4,11; +8,45] | +0,73 [+0,48; +1,00] |

- **C1 đạt, C3 đạt. C2 trượt**: phần hơn EGI về accuracy chưa rõ với prompt chat, nên kết quả +8,25 trên LLaDA chỉ đúng với prompt few-shot. Dự đoán: C1, C3 đúng; C2 đã ghi là không chắc.
- **Cái giá**: HNR mất 2,81 Acc so với chính nền LFstart2, khoảng tin cậy không chứa 0.
- Riêng val: Recall − tlc_off32 +4,22 [+1,36; +8,07] và − lfstart2 +4,67 [+2,12; +8,40] rõ; Recall − egi_paper +1,06 [−0,97; +3,45] chưa rõ.
- A3 trượt sát nút: cận dưới −3,25, ngưỡng −3.
- Không nhánh nào hơn HNR ở cả Acc lẫn Recall (theo ước lượng điểm).
- Kiểm tra: mọi ô đều qua kiểm tra trùng token đầu vào, không còn mask. Câu trả lời rỗng: 8/8.000 mẫu. egi_paper có 35/1.600 câu dài hơn 6 từ, các nhánh khác 0.
