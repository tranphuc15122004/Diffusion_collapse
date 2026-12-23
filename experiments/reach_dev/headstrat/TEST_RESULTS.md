# HNR trên 95 câu test_unseen (LLaDA, prompt chat): kết quả một lần duy nhất

Thiết kế khóa: `PREREG_TEST.md`. Seed 404, 505, 9191, 9292, Modal L4, 1.900/1.900 ô. Bảng: `test_final.txt` (cột open0 của tlc_off32 không có nghĩa).
Không chỉnh HNR theo kết quả này và không chạy lại trên tập này.

| Nhánh | Acc | Recall@8 | Nhóm đúng |
|---|---:|---:|---:|
| **lf_hnr** | 58,16 | **13,16** | **1,99** |
| egi_paper | 53,95 | 11,87 | 1,81 |
| lfstart2 | 61,15 | 10,12 | 1,40 |
| tlc_off32 | **61,51** | 9,63 | 1,27 |
| det | 60,46 | 7,52 | 1,12 |

| lf_hnr trừ | Acc | Recall@8 | ΔEH |
|---|---|---|---|
| tlc_off32 | **−3,36 [−6,05; −0,72]** | +3,53 [+2,08; +5,17] | +0,61 [+0,44; +0,79] |
| egi_paper | +4,21 [+1,58; +7,07] | +1,29 [+0,03; +2,64] | +0,09 [−0,01; +0,19] |
| lfstart2 | −2,99 [−5,13; −0,92] | +3,04 [+1,87; +4,45] | +0,52 [+0,37; +0,68] |
| det | −2,30 [−5,79; +1,15] | +5,64 [+3,75; +7,72] | +0,63 [+0,46; +0,80] |

- **U1 đạt.** Recall hơn TLC chính thức.
- **U2 đạt, nhưng sát nút**: cận dưới +0,025. Không hiệu chỉnh cho hai tiêu chí; nếu hiệu chỉnh thì U2 nhiều khả năng không đạt.
- **HNR kém rõ TLC và nền LFstart2 về accuracy.** A3 trượt (cận dưới −5,79, ngưỡng −3).
- Đa dạng ở cùng số câu đúng so với EGI: chưa rõ.
- Không nhánh nào hơn HNR ở cả Acc lẫn Recall. Dự đoán: đúng (U1 đạt; U2 đã ghi là không chắc; Acc kém TLC).

## So với baseline của partner trên cùng 95 câu (mô tả: khác máy, partner 2 seed)

| Baseline | Acc | Recall@8 | HNR trừ: Acc | HNR trừ: Recall | HNR trừ: ΔEH |
|---|---:|---:|---|---|---|
| egi_paper | 56,25 | 11,83 | +1,91 [−0,76; +4,74] | +1,33 [−0,46; +3,31] | +0,13 [+0,01; +0,25] |
| official_daedal | 61,84 | 9,35 | −3,68 [−7,70; +0,36] | +3,81 [+2,06; +5,67] | +0,56 [+0,39; +0,74] |
| official_tlc | 60,59 | 9,34 | −2,43 [−5,30; +0,33] | +3,82 [+2,15; +5,70] | +0,64 [+0,45; +0,84] |
| official_tct | 61,58 | 8,88 | −3,42 [−7,47; +0,59] | +4,28 [+2,45; +6,25] | +0,59 [+0,43; +0,76] |
| b0_det | 60,33 | 6,61 | −2,17 [−5,92; +1,38] | +6,55 [+4,77; +8,58] | +0,70 [+0,53; +0,88] |
| official_eoser | 60,53 | 6,51 | −2,37 [−6,91; +2,07] | +6,65 [+4,79; +8,78] | +0,88 [+0,65; +1,10] |
| official_srd | 62,11 | 4,74 | −3,95 [−10,20; +1,88] | +8,42 [+6,40; +10,65] | +0,96 [+0,72; +1,21] |
| official_taps | 35,13 | 4,66 | không tính | không tính | trả lời rỗng 568/1.520 |

Recall của HNR cao nhất trong mọi nhánh; hơn rõ mọi baseline có số hợp lệ trừ EGI bản partner chạy (chưa rõ).
Accuracy: ước lượng điểm thấp hơn mọi baseline có số hợp lệ trừ EGI. Bộ chấm của chúng tôi cho lại đúng số của partner.

**Viết được:** Recall@8 cao nhất; hơn EGI cùng job ở cả Recall (sát nút) và accuracy. **Không viết được:** "vượt mọi baseline" không kèm chỉ số; "giữ nguyên accuracy".
Chưa làm: Dream trên tập này; Infinity-Chat; bộ câu trả lời ngắn; Self-Repulsion với prompt chat.
