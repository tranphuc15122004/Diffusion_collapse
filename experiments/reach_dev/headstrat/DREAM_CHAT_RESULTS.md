# HNR với prompt chat trên Dream-7B

Thiết kế khóa: `PREREG_DREAM_CHAT.md`. 50 câu, seed 4141–4444, Modal L4, 600/600 ô. Bảng: `dream_chat_final.txt` (cột open0 của tlc_off32 không có nghĩa).

| Nhánh | Acc | Recall@8 | Nhóm đúng |
|---|---:|---:|---:|
| **lf_hnr** | **64,50** | **13,38** | **2,55** |
| egi_paper | 48,25 | 9,77 | 1,85 |
| tlc_off32 | 61,62 | 7,76 | 1,38 |

| lf_hnr trừ | Acc | Recall@8 | ΔEH |
|---|---|---|---|
| tlc_off32 | +2,88 [−0,81; +6,81] | +5,62 [+4,16; +7,16] | +0,84 [+0,56; +1,14] |
| egi_paper | +16,25 [+11,62; +21,25] | +3,61 [+1,85; +5,69] | +0,14 [−0,00; +0,30] |

- **K1, K2, K3 đều đạt**; cũng đạt trên riêng 20 câu val. Dự đoán đúng cả ba. Không có nhánh Det trong lượt này nên không xét A3.
- Đa dạng ở cùng số câu đúng so với EGI: chưa rõ. Recall hơn EGI phần lớn đi cùng việc đúng nhiều hơn.

## So với 7 baseline của partner (30 câu DEV, mô tả: khác máy, khác seed, partner 2 seed)
HNR trên 30 câu này: Acc 65,31, Recall 11,93.

| Baseline | Acc | Recall@8 | HNR trừ: Acc | HNR trừ: Recall | HNR trừ: ΔEH |
|---|---:|---:|---|---|---|
| egi_paper | 48,75 | 9,46 | +16,56 [+11,35; +22,19] | +2,47 [+0,70; +4,34] | −0,07 [−0,26; +0,13] |
| official_tlc | 61,25 | 6,73 | +4,06 [−0,73; +9,27] | +5,20 [+3,28; +7,34] | +0,64 [+0,38; +0,92] |
| official_tct | 67,50 | 6,68 | −2,19 [−8,33; +4,27] | +5,24 [+3,27; +7,35] | +0,76 [+0,41; +1,14] |
| official_daedal | 63,33 | 5,93 | +1,98 [−4,90; +9,48] | +6,00 [+4,22; +7,85] | +0,76 [+0,44; +1,11] |
| official_eoser | 54,38 | 4,31 | +10,94 [+2,19; +19,90] | +7,61 [+5,13; +10,29] | +0,66 [+0,36; +1,00] |
| official_srd | 63,33 | 3,91 | +1,98 [−10,83; +14,79] | +8,02 [+5,84; +10,41] | +1,18 [+0,70; +1,72] |
| official_taps | 0,00 | 0,00 | không tính | không tính | trả lời rỗng toàn bộ |

Recall: HNR hơn rõ cả 6 baseline có số hợp lệ. Accuracy: hơn rõ EGI và EOSER, không kém rõ baseline nào.
