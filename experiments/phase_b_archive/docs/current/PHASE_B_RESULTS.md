# Phase B — Kết quả thí nghiệm `stop-exact` (lượt chạy 2026-12-01/02)

> **Thiết lập:** [PHASE_B_COUNCIL.md](PHASE_B_COUNCIL.md) mục 5. 30 câu `INFINITY-CHAT100` pilot (SHA-256 khớp), `chat_template`, `K=8`, `L=T=128`, `BF16`, cùng seed theo câu. Dream trên A100 40 GB, LLaDA trên A100 được cấp bản 80 GB (tính giá 40 GB).
> **Trạng thái:** đủ 12/12 nhánh, 30 câu mỗi nhánh (xong 00:42, 2026-12-02). Kết luận của script: **`supported`**. Chi phí theo Modal: 5,53 USD, trừ vào tín dụng, tiền phải trả 0.
> Dữ liệu thô: `results/phase_b_stop_exact/` (không commit).

## 1. Quy tắc đặt trước

| | Dream | LLaDA |
|---|---|---|
| **P1** `entropy`: `TruncRate` giảm ≥ 0,30 | **+0,704** [0,562; 0,829] — đạt | **+0,504** [0,358; 0,642] — đạt |
| **P2** khoảng cách `ActLen` với trái-sang-phải giảm ≥ 50% | 59,4 → 0,9 — đạt | 58,1 → 17,7 — đạt |
| **P3** LCR stop-exact cụt hơn `entropy` stop-exact ≥ 0,20 | +0,283 [0,150; 0,421] — đạt | +0,150 [0,054; 0,258] — **trượt** |

P1 đạt trên cả hai mô hình, nên theo quy tắc cơ chế nhiệt độ được **ủng hộ**. P3 trượt trên LLaDA, và LCR stop-exact vẫn giảm cụt nhiều so với `entropy` mặc định: dự đoán của giả lập rằng LCR không cứu được là **quá mạnh**.

## 2. Số đo theo nhánh

`rep4`: tỷ lệ 4-gram lặp. `dist2`: Distinct-2 trên 8 mẫu. `ngoại ngữ`: tỷ lệ câu trả lời có chữ Hán, Hangul hoặc Cyrillic (prompt tiếng Anh).

| Dream | Cụt | Độ dài | rep4 | dist2 | Từ chối | ngoại ngữ |
|---|---|---|---|---|---|---|
| `entropy` mặc định | 0,779 | 16,2 | 0,001 | 0,394 | 0,317 | 0,000 |
| `entropy` `T=1` | 0,075 | 69,8 | 0,009 | 0,806 | 0,029 | 0,000 |
| **`entropy` stop-exact** | **0,075** | 78,1 | **0,051** | 0,579 | 0,067 | 0,000 |
| LCR stop-exact | 0,358 | 45,3 | 0,016 | 0,419 | 0,083 | 0,000 |
| trái sang phải | 0,146 | 75,5 | 0,013 | 0,631 | 0,008 | 0,004 |
| trái sang phải stop-exact | 0,146 | 77,2 | 0,015 | 0,623 | 0,013 | 0,004 |

| LLaDA | Cụt | Độ dài | rep4 | dist2 | Từ chối | ngoại ngữ |
|---|---|---|---|---|---|---|
| `entropy` mặc định | 0,700 | 30,0 | 0,002 | 0,440 | 0,142 | 0,000 |
| `entropy` `T=1` | 0,200 | 73,5 | 0,007 | 0,826 | 0,046 | **0,358** |
| **`entropy` stop-exact** | **0,196** | 72,4 | 0,016 | 0,532 | 0,058 | 0,000 |
| LCR stop-exact | 0,346 | 57,4 | 0,015 | 0,361 | 0,067 | 0,000 |
| trái sang phải | 0,158 | 88,1 | 0,026 | 0,559 | 0,033 | 0,000 |
| trái sang phải stop-exact | 0,158 | 90,1 | 0,028 | 0,562 | 0,033 | 0,000 |

Nhánh mặc định tái hiện Phase A.5 (cụt 0,808 Dream, 0,696 LLaDA).

## 3. Đọc kết quả (phân tích phụ, khám phá)

Kiểm định ghép cặp theo câu, Holm trên 40 phép so.

1. **Tương tác nhiệt độ × thứ tự.** Đổi cách rút quyết định dừng làm tỷ lệ cụt giảm 0,50–0,70 khi chọn vị trí theo `entropy`, nhưng gần như không đổi khi đi trái sang phải (LLaDA 0,158 → 0,158; Dream 0,146 → 0,146). Đây là phát hiện rõ nhất.
2. **So với `T=1`:** tỷ lệ cụt bằng nhau (chênh 0,000 và 0,004). Việc tách nhiệt độ **không giảm cụt thêm**; lợi ích của nó là chữ: LLaDA `T=1` có 36% câu lẫn chữ ngoại ngữ, stop-exact 0%. Đổi lại, lặp nhiều hơn và Distinct-2 thấp hơn (`p_holm ≤ 0,015`).
3. **So với trái sang phải:** stop-exact **không hơn rõ ràng**. Dream: cụt thấp hơn 0,07 (`p_holm=0,16`) nhưng lặp nhiều hơn (+0,038, `p_holm=0,036`). LLaDA: cụt cao hơn 0,037 (`p_holm=0,68`).
4. **Mục tiêu Phase B chưa đạt:** `TruncRate` 0,075 và 0,196 (mục tiêu < 0,05); `rep4` Dream 0,051 (mục tiêu < 0,02).

## 4. Giới hạn

- 30 câu, một seed, một bộ dữ liệu; chưa đo độ phủ CovQA, perplexity, chưa chấm tay.
- `TruncRate` tính cả câu trả lời đúng mà ngắn. Từ chối và ngoại ngữ là luật so chuỗi.
- Các chỉ số ở mục 2–3 ngoài `Cụt` và `Độ dài` (kể cả mục 5) được tính bằng hàm trong `src/metrics` qua script tạm `results/phase_b_stop_exact/tools/`, không commit.
- Chỉ P1–P3 là đặt trước; còn lại là khám phá.

## 5. Đa dạng ngữ nghĩa — quy tắc ghi trước khi tính

`BGE-M3`, `VS_0.5` trên 8 câu trả lời mỗi câu hỏi (như `evaluate_run.py`), ghép cặp theo câu.

- **Chính:** `entropy` stop-exact so với trái sang phải (mặc định) trên mọi câu trả lời.
- **Kiểm soát chất lượng:** chỉ giữ câu trả lời `substantive` (không cụt, không từ chối), lấy cùng số mẫu `m` ở hai nhánh cho từng câu hỏi, bỏ câu có `m < 4`.
- **Giải mã tự do được coi là có giá trị riêng** chỉ khi chênh lệch dương, khoảng tin cậy 95% không chứa 0, **trên cả hai mô hình và ở cả hai cách tính**.
- Các cặp khác (mặc định, `T=1`) chỉ là khám phá.

### Kết quả: **không đạt** trên cả hai mô hình

| Nhánh | Dream `VS_0.5` | Dream cụm ý | LLaDA `VS_0.5` | LLaDA cụm ý |
|---|---|---|---|---|
| `entropy` mặc định | 2,45 | 3,3 | 2,48 | 3,5 |
| `entropy` `T=1` | **4,25** | **18,0** | **4,55** | **19,5** |
| `entropy` stop-exact | 3,48 | 14,0 | 2,93 | 9,7 |
| LCR stop-exact | 2,61 | 6,5 | 2,19 | 4,8 |
| trái sang phải | 3,52 | 13,4 | 3,17 | 12,2 |
| trái sang phải stop-exact | 3,56 | 13,8 | 3,18 | 12,5 |

Chênh lệch `VS_0.5`, `entropy` stop-exact trừ nhánh so (khoảng tin cậy 95%; `p_holm` trên 20 phép so):

| So với | Mọi câu trả lời | Chỉ `substantive`, cùng `m` |
|---|---|---|
| Dream, trái sang phải | −0,04 [−0,32; +0,21] | −0,08 [−0,27; +0,11], 24 câu |
| LLaDA, trái sang phải | **−0,24** [−0,44; −0,02], `p_holm=0,24` | **−0,20** [−0,37; −0,01], `p_holm=0,35`, 25 câu |
| Dream, `T=1` | −0,76 [−1,00; −0,56] | −0,69 [−0,90; −0,52], 26 câu |
| LLaDA, `T=1` | −1,62 [−1,90; −1,34] | −1,25 [−1,48; −1,00], 24 câu |
| Dream, mặc định | +1,03 [+0,63; +1,46] | +0,07 [−0,07; +0,23], 7 câu |
| LLaDA, mặc định | +0,45 [+0,06; +0,88] | −0,05 [−0,14; +0,04], 10 câu |

- **So với trái sang phải:** Dream không khác; LLaDA thấp hơn (khoảng tin cậy không chứa 0 nhưng không qua Holm). Số cụm ý trên LLaDA cũng thấp hơn 2,4, một phần có thể do câu ngắn hơn (72 so với 88 token).
- **So với mặc định:** phần tăng đa dạng biến mất khi chỉ so các câu `substantive` (ít câu so được: 7 và 10). Dữ liệu phù hợp với việc phần tăng chủ yếu đến từ bớt câu cụt.
- **So với `T=1`:** trên Dream, `T=1` cụt bằng nhau, lặp ít hơn, đa dạng hơn và không lẫn chữ ngoại ngữ, nên **stop-exact không có lợi thế nào đo được**. Trên LLaDA, đa dạng của `T=1` có thể bị thổi lên bởi 36% câu lẫn chữ ngoại ngữ.

## 6. Kết luận và hướng tiếp

- **Đứng được:** lũ EOS dưới thứ tự tự do phụ thuộc mạnh vào cách rút quyết định dừng ở `T < 1` (P1 trên cả hai mô hình).
- **Không đứng được:** `stop-exact` như một method. Nó không hơn trái sang phải về đa dạng, chưa hơn rõ về tỷ lệ cụt, và trên Dream thua `T=1` thường.
- **Chưa kiểm:** (a) trái sang phải ở `T=1`, đối chứng còn thiếu để biết đa dạng của `entropy` `T=1` đến từ nhiệt độ hay từ thứ tự; (b) quét nhiệt độ cho cả hai thứ tự để so đường đánh đổi chất lượng – đa dạng ở cùng mức chất lượng; (c) chấm tay.

Chỉ nên giữ hướng giải mã tự do nếu (b) cho thấy đường của nó nằm trên đường của trái sang phải. Nếu không, đóng góp hợp lý hơn là phân tích tương tác nhiệt độ × thứ tự (mục 3), sau khi kiểm lại tính mới.
