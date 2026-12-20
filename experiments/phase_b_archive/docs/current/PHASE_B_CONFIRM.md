# Phase B — thí nghiệm xác nhận ở T=L/2 (quy tắc chốt TRƯỚC khi chạy, 2026-12-03)

## 1. Câu hỏi
Từ các lần chạy trước, công thức `top-k` (T=1, đầu lọc α=0,1, `top-k` 20, xác suất dừng giữ nguyên) có diện tích tam giác lớn hơn mọi baseline đã đo ở T=L và T=L/2 trên 30 câu pilot. Hai câu hỏi cần trả lời bằng dữ liệu mới:

- **Q1 (công thức có thắng ngoài mẫu không?)** Trên 70 câu InfChat chưa từng dùng (`--split heldout`), `top-k` có hơn từng baseline, kể cả `Semi-AR B=32` và hướng của partner (`pa_default`), ở T=L/2 không?
- **Q2 (hai cơ chế của partner có thêm gì không?)** Đặt cổng dừng theo trạng thái (`eos_gate=defer`) và nhiễu vị trí cao→thấp (`tau` giảm tuyến tính về 0 sau nửa số bước) lên trên `top-k`: diện tích có tăng không?

## 2. Thiết kế
- Mô hình: Dream-7B-Instruct, LLaDA-8B-Instruct (BF16, A100-40GB). K=8, seed theo câu hỏi như các lần trước, `max_new_tokens=128`, 64 bước (iso-NFE, forwards == 64).
- Dữ liệu xác nhận: 70 câu InfChat không thuộc pilot (`heldout`). Dữ liệu thăm dò: 30 câu pilot (đã dùng để chọn công thức, chỉ báo cáo, không dùng để quyết định).
- Nhánh (T=L/2, trừ nhánh tham chiếu):

| Tên | Cấu hình |
|---|---|
| `default` | `entropy`, T=0,6, top-p 0,95 |
| `raw_t1` | `entropy`, T=1, top-p 1 |
| **`topk`** | `entropy`, T=1, `--tail-admission topk` (công thức) |
| `topk_gate` | `phase_aware` + `topk`, chỉ cổng dừng (`tau_max=0`) |
| `topk_noise` | `phase_aware` + `topk`, chỉ nhiễu vị trí (`eos_gate=off`) |
| `topk_gate_noise` | `phase_aware` + `topk`, cả hai (cấu hình mặc định, **chưa chỉnh tham số**) |
| `pa_default` | `phase_aware` mặc định, T=0,6, top-p 0,95 (hướng partner đúng như họ mô tả, không `top-k`) |
| `on_on` | `entropy`, `alg_temp=1`, `eos35` |
| `ltr_t1head` | trái sang phải, T=1, đầu lọc |
| `semi_ar` | `semi_ar_b32`, mặc định |
| `ref_ltr_L` | trái sang phải mặc định ở T=L (chỉ để xác định câu ngắn tự nhiên) |

  Không chạy TPP, EGI, DAEDAL (kết quả của partner cho thấy cụt 31–88% và không đổi bài toán); ghi rõ là chưa so.
- Tham số của `phase_aware` (`eos_defer_threshold=0,5`, `tau_max=1`, `anneal_end_frac=0,5`, tuyến tính) giữ nguyên mặc định, không điều chỉnh trên dữ liệu xác nhận.

## 3. Chỉ số (cố định, theo từng mô hình)
- **Chỉ số chính: diện tích tam giác** như mục 12 của `PHASE_B_THEME_COUNCIL.md`: `s1 = 1 − TruncRate`, `s2 = 1 − min(1, rep4/0,10)`, `s3 = min(1, độ khác nhau có điều kiện giữa các câu sạch / 0,21)`, diện tích = (√3/4)(s1·s2 + s2·s3 + s3·s1). TruncRate đếm độ dài hoạt động < 16 và chỉ tính trên câu có đáp án tự nhiên dài; câu ngắn tự nhiên = độ dài hoạt động trung vị của `ref_ltr_L` < 16.
- Chốt chặn: tỷ lệ câu lẫn chữ lạ (Hán, Hàn, Kirin) ≤ 0,01 và tỷ lệ câu chạm đáy khung (≥ 120 token) trên câu ngắn tự nhiên báo kèm. Một nhánh vi phạm chốt chặn chữ lạ bị loại khỏi mọi kết luận "thắng".
- Báo kèm (không quyết định): từng trục, `ValidPair` và `CleanValid` theo `src/metrics/h1_h2.py`, Vendi khớp số câu hợp lệ (`VS_0.5`, m ≥ 4), độ dài hoạt động trung bình, tỷ lệ câu có `<eos>` sớm (token dừng đầu tiên nằm trước vị trí 32 và được chốt khi còn vị trí trước nó chưa chốt). Định nghĩa đầu tiên (mọi token dừng chốt trước tiền tố) cho ≈ 0,91–0,99 trên dữ liệu T=L/2 cũ vì phần đệm cuối câu luôn được chốt sớm, nên bị bỏ trước khi có số liệu mới.
- Perplexity (Mistral-7B-v0.3, bf16, độ dài tối đa 256 token, NLL trung bình mỗi câu hỏi rồi lấy trung bình hình học theo câu hỏi, chạy bằng `--mode ppl` của `scripts/modal_phase_a_bf16.py`): báo cho mọi nhánh, ghép cặp theo câu hỏi. Quy tắc chốt trước: nếu PPL của `topk` lớn hơn 2 lần PPL của `default` trên cùng câu hỏi (ở một mô hình), thắng về diện tích của `topk` ở mô hình đó được ghi là *chưa xác nhận về độ trôi chảy*. PPL thấp không phải bằng chứng tốt vì vòng lặp làm PPL tụt (đã thấy ở `(ON, ON)`).

## 4. Thống kê
Bootstrap ghép cặp theo câu hỏi (5000 lần), khoảng tin cậy 95% cho so sánh với baseline; khoảng 98,3% (hiệu chỉnh Bonferroni cho 3 so sánh) cho Q2. Câu hỏi là đơn vị lấy mẫu, K=8 mẫu trong câu được gộp.

## 5. Quy tắc kết luận
- **Q1 đạt** nếu, trên **cả hai** mô hình, cận dưới khoảng tin cậy 95% của (diện tích `topk` − diện tích baseline) > 0 với mọi baseline trong {`default`, `on_on`, `ltr_t1head`, `semi_ar`, `pa_default`} và `topk` qua chốt chặn chữ lạ. Nếu một baseline không đạt, báo cụ thể baseline nào và mô hình nào.
- **Q2 đạt cho một cơ chế** nếu, trên **cả hai** mô hình, cận dưới khoảng 98,3% của (diện tích nhánh − diện tích `topk`) > 0 và nhánh qua chốt chặn. Nếu không đạt, cơ chế đó chỉ được báo là ablation (không thuộc method).
- Ngoài hai quy tắc trên, mọi so sánh khác (từng trục, `ValidPair`...) là mô tả.
- Kết quả pilot (30 câu) chỉ để kiểm tra hướng; nếu trái với held-out thì held-out thắng.

## 6. Giới hạn đã biết trước khi chạy
Một seed cơ sở; 70 câu cho độ rộng khoảng tin cậy vừa phải; một bộ tham số `phase_aware`; không có perplexity hay chấm tay; `s3` chạm trần 1,0 có thể làm các nhánh đầu bảng khó phân biệt; sampler phase-aware là bản của nhóm (partner chưa push bản của họ), nên `pa_default` chỉ gần đúng hướng của họ.

## 7. Kết quả (2026-12-03; 70 câu held-out, 63 câu giữ lại ở Dream và 65 ở LLaDA sau khi bỏ câu ngắn tự nhiên; T=L/2, một seed)

Mã chấm: `scripts/analyze_phase_b_confirm.py --stage heldout`, `scripts/analyze_ppl_confirm.py`; kết quả thô: `results/phase_b_confirm/confirm_verdict.json`, `ppl_report_confirm.json`.

| Nhánh | Diện tích Dream | Diện tích LLaDA | PPL Dream / LLaDA | Cụt Dream / LLaDA | Rep4 Dream / LLaDA |
|---|---|---|---|---|---|
| `default` | 0,36 | 0,40 | 42,9 / 39,6 | 0,57 / 0,53 | 0,010 / 0,003 |
| `semi_ar` | 0,44 | 0,45 | 28,4 / 12,0 | 0,38 / 0,17 | 0,003 / 0,042 |
| `on_on` | 0,66 | 0,61 | 5,6 / 5,5 | 0,00 / 0,00 | 0,051 / 0,051 |
| `pa_default` | 0,77 | 0,80 | 9,5 / 8,0 | 0,04 / 0,01 | 0,034 / 0,029 |
| `ltr_t1head` | 0,87 | 0,72 | 40,2 / 28,8 | 0,07 / 0,03 | 0,044 / 0,064 |
| `raw_t1` | 1,17 | 1,23 (62,5% chữ lạ) | 37,3 / 127,5 | 0,07 / 0,05 | 0,008 / 0,003 |
| **`topk`** | **1,15** | **1,15** | **26,5 / 23,7** | 0,04 / 0,05 | 0,013 / 0,013 |
| `topk_gate` | 1,17 | 1,09 | 19,6 / 17,0 | 0,01 / 0,00 | 0,015 / 0,019 |
| `topk_noise` | 1,15 | 1,11 | 22,5 / 16,7 | 0,05 / 0,05 | 0,011 / 0,008 |
| `topk_gate_noise` | 1,07 | 1,06 | 14,0 / 12,1 | 0,02 / 0,00 | 0,013 / 0,012 |

**Q1 đạt trên cả hai mô hình.** Diện tích `topk` hơn từng baseline, cận dưới khoảng tin cậy 95% đều > 0: so với `default` +0,79 / +0,75; `on_on` +0,50 / +0,54; `ltr_t1head` +0,28 [+0,16; +0,46] / +0,43 [+0,25; +0,60]; `semi_ar` +0,71 / +0,70; `pa_default` +0,38 / +0,35.

**Q2 không đạt cho cả ba cơ chế, trên cả hai mô hình.** Hiệu diện tích so với `topk` (khoảng 98,3%): `topk_gate` +0,013 [−0,06; +0,08] Dream, −0,063 [−0,14; +0,04] LLaDA; `topk_noise` −0,004 / −0,036; `topk_gate_noise` −0,081 [−0,17; +0,01] / −0,092 [−0,17; +0,04]. Mọi khoảng đều chứa 0; theo quy tắc đã chốt, các cơ chế này chỉ là ablation.

**Thứ tự quy tắc perplexity:** PPL(`topk`)/PPL(`default`) = 0,62 [0,43; 0,87] ở Dream và 0,60 [0,39; 0,88] ở LLaDA, nên nằm trong ngưỡng 2×; `topk` còn trôi chảy hơn `default`. Lưu ý PPL chỉ tính trên các câu hỏi mà mọi nhánh đều có đáp án đủ dài (58 câu ở Dream, 70 ở LLaDA). PPL của `on_on` (5,5), `pa_default` (8–9), nhánh có cổng dừng (12–20) thấp vì đáp án bị đệm hoặc lặp, không phải vì tốt hơn.

### Phân tích
1. **`top-k` không phải nhánh có diện tích cao nhất ở mọi chỗ.** `raw_t1` có diện tích cao hơn một chút (Dream 1,17 so với 1,15, chưa kiểm định; LLaDA 1,23), nhưng ở LLaDA 62,5% câu lẫn chữ lạ và PPL 127,5, nên bị loại bởi chốt chặn. Ở Dream, `topk` thắng ở độ trôi chảy (PPL 26,5 [23,1; 30,5] so với 37,3 [32,6; 43,0]) và cụt thấp hơn (0,038 so với 0,071); ở LLaDA, cắt đuôi là bắt buộc.
2. **Cổng dừng xóa `<eos>` sớm nhưng chuyển lỗi sang bão hòa độ dài.** Tỷ lệ `<eos>` sớm giảm về 0,000, nhưng độ dài trung bình tăng từ 75 lên 112 (Dream) và 77 lên 112 (LLaDA), và 32% (Dream) / 12,5% (LLaDA) câu trả lời cho câu hỏi ngắn tự nhiên bị đệm gần hết khung (so với 0% và 2,5% của `topk`). Độ khác nhau giữa các câu cũng giảm (0,229 xuống 0,216 ở Dream, 0,211 xuống 0,198 ở LLaDA). Đây đúng là chuyển hóa lỗi mà tài liệu V3.1 mô tả.
3. **Nhiễu vị trí gần như trung tính** (−0,004 và −0,036); ghép với cổng thì tệ hơn (−0,08 và −0,09).
4. **Hướng partner đúng như họ mô tả (`pa_default`, T=0,6) cải thiện mặc định** (0,77 / 0,80 so với 0,36 / 0,40, cụt 0,04 / 0,01) nhưng còn kẹt ở đa dạng (độ khác nhau 0,150 / 0,140 so với 0,229 / 0,211 của `topk`): khi giữ cổng dừng mà bỏ T=1 thì chuyển từ đỉnh "cụt" sang đỉnh "nén đa dạng". Nhiệt độ mới là phần quyết định.
5. **Trái sang phải ở T=L/2 lặp nhiều** (rep4 0,044 / 0,064, trên ngưỡng 0,02), phù hợp với ghi nhận của partner rằng nó vỡ khi chạy song song; `on_on` lặp 0,051 và chạm đáy khung ở 89–98% câu ngắn.
6. **So với Gate B của partner (trừ CovQA, Distinct-2, kiểm tra người):** `topk` đạt cụt < 0,05 ở Dream (0,038), LLaDA sát ngưỡng (0,052); rep4 0,013 < 0,02; CleanValid 0,891 / 0,902 ≥ 0,85; ValidPair 0,177 / 0,172 ≥ 0,15.

### Giới hạn
Một seed cơ sở; không có CovQA, kiểm tra người, TPP, EGI, DAEDAL; sampler phase-aware là bản của nhóm, tham số cổng giữ mặc định (chưa chỉnh, có thể còn dư địa); PPL chỉ tính trên các câu có đáp án đủ dài ở mọi nhánh; khoảng tin cậy bootstrap theo câu hỏi, 63–65 câu.

