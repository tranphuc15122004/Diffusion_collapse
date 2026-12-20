# Phase B — Báo cáo kết quả và các phương pháp (2026-12-03)

Báo cáo này tổng hợp mọi thí nghiệm Phase B đã chạy trên Dream-7B-Instruct và LLaDA-8B-Instruct: các phương pháp giải mã, bảng kết quả, cách đọc từng chỉ số, phân tích và giới hạn. Phần xác nhận chính (mục 5) là thí nghiệm được chốt quy tắc trước khi chạy (`PHASE_B_CONFIRM.md`); các phần còn lại là thăm dò hoặc kết quả trước đó.

## Mục lục
1. Tóm tắt một trang
2. Bối cảnh và câu hỏi
3. Các phương pháp
4. Chỉ số và cách đọc
5. Kết quả xác nhận (70 câu held-out, T=L/2)
6. Kết quả thăm dò (30 câu pilot)
7. Kết quả trước đó ở T=L và các hướng đã thất bại
8. Phân tích
9. Giới hạn và điều chưa biết
10. Khả năng tái lập, chi phí, tệp liên quan
11. Việc tiếp theo

---

## 1. Tóm tắt một trang

- **Bài toán:** dLLM giải mã mặc định (T=0,6, thứ tự `entropy`) cho câu trả lời bị cụt sớm; các cách chữa đã biết chuyển lỗi sang bão hòa độ dài/lặp hoặc sang nén đa dạng ("tam giác chuyển hóa lỗi" của partner: cụt sớm, bão hòa và lặp, nén đa dạng hợp lệ).
- **Phương pháp đề xuất từ dữ liệu:** lấy mẫu **T=1, cắt đuôi nội dung (đầu lọc 0,1 và top-k 20), giữ nguyên xác suất dừng**. Không huấn luyện, không thêm lượt forward (forwards == T).
- **Kết quả xác nhận (70 câu mới, T=L/2, 64 bước):**
  - **Q1 đạt:** diện tích tam giác của `topk` (1,15 ở cả hai mô hình) hơn mọi baseline đã chạy (`default`, `semi_ar`, `(ON, ON)`, trái sang phải T=1, hướng partner `pa_default`); cận dưới khoảng tin cậy 95% của mọi hiệu đều > 0.
  - **Q2 không đạt:** cổng dừng và nhiễu vị trí cao→thấp của partner, đặt lên `topk`, không thêm diện tích (mọi khoảng 98,3% chứa 0). Cổng dừng xóa `<eos>` sớm nhưng làm câu trả lời bị đệm gần hết khung.
  - **Perplexity:** PPL của `topk` bằng 0,62 lần (Dream) và 0,60 lần (LLaDA) so với `default`, nên không đổi chất lượng lấy đa dạng.
- **Hiểu đúng mức:** đây là một công thức tối thiểu, không phải cơ chế mới; giá trị của bài nằm ở chẩn đoán nguyên nhân (nhiệt độ làm xác suất dừng nhọn thêm dưới thứ tự `entropy`) và ở chứng minh rằng sửa đúng chỗ đó là đủ. Một seed, không có CovQA, kiểm tra người, TPP, EGI, DAEDAL.

## 2. Bối cảnh và câu hỏi

Mục tiêu: bài ACL 2027, theme track "Homogenization and knowledge collapse in LLMs". Partner định nghĩa (V3.1) ba đỉnh lỗi ở inference:

| Đỉnh | Biểu hiện | Chỉ số |
|---|---|---|
| 1. Cụt sớm | Đáp án quá ngắn (độ dài hoạt động < 16 token) | TruncRate |
| 2. Bão hòa và lặp | Đáp án bị đệm đến cuối khung (~126 token) hoặc lặp 4-gram | rep4, tỷ lệ chạm đáy |
| 3. Nén đa dạng hợp lệ | Các mẫu K=8 giống nhau, hoặc đa dạng chỉ do rác | độ khác nhau có điều kiện, ValidPair |

Tiêu chí thành công do người dùng đặt ra (2026-12-02): **diện tích tam giác ba đỉnh của phương pháp của mình phải lớn hơn diện tích của các baseline**, thay vì qua mọi ngưỡng tuyệt đối của Gate B.

Câu hỏi của thí nghiệm xác nhận:
- **Q1:** `topk` có hơn từng baseline trên dữ liệu chưa dùng, ở T=L/2, trên cả hai mô hình không?
- **Q2:** thêm cổng dừng theo trạng thái và/hoặc nhiễu vị trí cao→thấp (hai cơ chế partner đề xuất) lên `topk` có tăng diện tích không?

## 3. Các phương pháp

Mọi nhánh dùng chung: chat template, 128 token sinh, K=8 mẫu mỗi câu, seed cố định theo mã câu hỏi, BF16, A100-40GB. Thứ tự vị trí mặc định là `entropy` (chốt vị trí có entropy thấp nhất trước). "T=L/2" nghĩa là 64 bước, chốt hai token mỗi bước (iso-NFE: số lượt forward = số bước).

### 3.1 Baseline

| Nhánh | Cấu hình | Ý nghĩa |
|---|---|---|
| `default` | `entropy`, T=0,6, top-p 0,95 | Mặc định của cả hai mô hình; gây cụt sớm |
| `semi_ar` | `semi_ar_b32`: giải mã từng khối 32 token, mặc định | Baseline Semi-AR của partner |
| `on_on` | `entropy`, `alg_temp=1.0` (nhiễu vị trí) và `eos35` (chặn token dừng ở 35% bước đầu) | "(ON, ON)" của partner |
| `ltr_t1head` | trái sang phải, T=1, đầu lọc (α=0,1), xác suất dừng gốc | Giải mã tuần tự, cùng tầng lấy mẫu với `topk` |
| `raw_t1` | `entropy`, T=1, top-p 1, không lọc | Chỉ thay nhiệt độ |
| `pa_default` | `phase_aware` mặc định (cổng dừng + nhiễu vị trí), T=0,6, top-p 0,95 | Hướng partner đúng như họ mô tả, không `top-k` |
| `ref_ltr_L` | trái sang phải, mặc định, 128 bước (T=L) | Chỉ để xác định câu ngắn tự nhiên |

### 3.2 Công thức đề xuất: `topk`

Tại mỗi vị trí đang bị che, với phân phối mô hình `p` trên toàn từ vựng (`src/tail_admission.py`, chế độ `topk`):

1. **Tách token dừng ra.** Các token dừng (`<eos>`, `<|im_end|>`...) giữ nguyên xác suất gốc `p_stop` của mô hình.
2. **Tập được phép cho token nội dung** = `{token trong top-20 xác suất cao nhất}` ∪ `{token có p ≥ 0,1 × p_max của nội dung}` (đầu lọc).
3. **Chuẩn hóa lại** trong tập được phép và nhân với `(1 − p_stop)`; lấy mẫu ở **T=1** từ phân phối này.
4. Ở lượt forward đầu tiên chưa có lịch sử nên chỉ dùng tập này như trên (chế độ `topk` không dùng lịch sử).

Vì sao thiết kế như vậy: T=1 trả lại xác suất dừng đúng của mô hình (T thấp làm xác suất dừng nhọn thêm, gây cụt); nhưng lấy mẫu T=1 trên toàn từ vựng rút ra token rác từ đuôi dài (LLaDA: 62,5% câu lẫn chữ lạ), nên cắt đuôi nội dung; quyết định dừng không bị lọc.

### 3.3 Các cơ chế của partner (cài trong `src/phase_aware_sampler.py`, bản của nhóm)

- **Cổng dừng theo trạng thái (`eos_gate=defer`):** vị trí đầu tiên còn bị che (frontier) mới được phép chốt token dừng. Vị trí xa hơn mà khối lượng xác suất dừng ≥ 0,5 thì bị hoãn; vị trí khác bị cấm rút token dừng. Ngoài ra vị trí đầu không bao giờ là token dừng. Ý đồ: token dừng không được chốt trước tiền tố.
- **Nhiễu vị trí cao→thấp (`tau`):** thêm nhiễu Gumbel với nhiệt độ `tau` giảm tuyến tính từ 1 về 0 trong nửa số bước đầu vào điểm chọn vị trí. Ý đồ: khám phá thứ tự sớm rồi tinh chỉnh.
- **Tham số mặc định, chưa chỉnh** (`eos_defer_threshold=0,5`, `tau_max=1`, `anneal_end_frac=0,5`, tuyến tính, `min_active_tokens=1`).

Bốn nhánh kết hợp:

| Nhánh | Cấu hình |
|---|---|
| `topk_gate` | `topk` + chỉ cổng dừng (`tau_max=0`) |
| `topk_noise` | `topk` + chỉ nhiễu vị trí (`eos_gate=off`) |
| `topk_gate_noise` | `topk` + cả hai |
| `pa_default` | cả hai, nhưng T=0,6 và top-p 0,95, không `top-k` |

### 3.4 Các hướng đã thử trước đó (xem mục 7)
`stop-exact`, CPSC (đối chiếu với canvas trống), `persist` (nhận lại token đuôi bền qua hai bước), trộn thứ tự; đều không thành method.

## 4. Chỉ số và cách đọc

**Câu hỏi và đơn vị thống kê.** Mỗi câu hỏi có K=8 mẫu; mọi chỉ số tính theo câu rồi lấy trung bình trên các câu. Khoảng tin cậy là bootstrap ghép cặp theo câu hỏi (5000 lần; cùng một lần lấy lại mẫu cho mọi nhánh).

**Câu ngắn tự nhiên.** Một câu hỏi là "ngắn tự nhiên" nếu độ dài hoạt động trung vị của `ref_ltr_L` < 16 token. Các câu này bị bỏ khỏi TruncRate và diện tích (vì đáp án đúng vốn ngắn, đếm là cụt sẽ phạt oan): 7/70 ở Dream (còn 63), 5/70 ở LLaDA (còn 65); ở pilot là 4/30 và 5/30.

**Ba trục của diện tích** (điểm càng cao càng tốt, thang 0–1):
- `s1` = 1 − TruncRate (độ dài hoạt động < 16 token).
- `s2` = 1 − min(1, rep4 / 0,10), rep4 = tỷ lệ 4-gram lặp trung bình.
- `s3` = min(1, `cdiss` / 0,21), `cdiss` = độ khác nhau (1 − cosine, BGE-M3) trung bình giữa các cặp câu "sạch" (đủ dài và lặp thấp); 0,21 là mức của AR sinh đôi. **Không nhân với tỷ lệ hợp lệ** để không tính trùng với trục 1 và 2.
- **Diện tích** = (√3/4)(s1·s2 + s2·s3 + s3·s1), tối đa 1,299 khi cả ba trục bằng 1.

**Chỉ số báo kèm:**
| Ký hiệu | Nghĩa |
|---|---|
| `foreign` | Tỷ lệ câu lẫn chữ Hán, Hàn, Kirin trong đáp án cho câu hỏi tiếng Anh. Chốt chặn: ≤ 0,01 |
| `sat/short` | Tỷ lệ câu trả lời chạm ≥ 120 token trên các câu hỏi ngắn tự nhiên (đo mức bị đệm oan) |
| `VP` | ValidPair của partner: tổng độ khác nhau giữa mọi cặp câu hợp lệ chia số cặp tối đa (tính cả tỷ lệ hợp lệ) |
| `clean` | Tỷ lệ câu "sạch hợp lệ" (đủ dài, rep4 < 0,05) |
| `len` | Độ dài hoạt động trung bình (token) |
| `eosEarly` | Tỷ lệ câu có token dừng đầu tiên nằm trước vị trí 32 và được chốt khi còn vị trí trước nó chưa chốt |
| PPL | Perplexity của Mistral-7B-v0.3, bf16, tối đa 256 token; NLL trung bình theo câu hỏi rồi lấy trung bình hình học; câu quá ngắn (< 2 token) không có giá trị |
| VS₀.₅ ghép | Vendi score (q=0,5) trên các câu sạch, ghép cùng số mẫu m ≥ 4 giữa hai nhánh |

**Cách đọc cẩn thận.**
- PPL thấp **không** có nghĩa tốt: vòng lặp và đoạn đệm làm PPL tụt (ví dụ `on_on` 5,5).
- Diện tích không đo chất lượng; chốt chặn chữ lạ và PPL là hai rào chắn bổ sung.
- `s3` có trần 1,0 và nhiều nhánh đầu bảng đã chạm trần ở một số mô hình, nên diện tích của các nhánh đứng đầu chủ yếu phản ánh hai trục còn lại.

**Quy tắc kết luận đã chốt trước** (`PHASE_B_CONFIRM.md`):
- Q1 đạt khi, trên cả hai mô hình, cận dưới khoảng tin cậy 95% của (diện tích `topk` − diện tích baseline) > 0 với mọi baseline trong {`default`, `on_on`, `ltr_t1head`, `semi_ar`, `pa_default`} và `topk` qua chốt chặn chữ lạ.
- Q2 đạt cho một cơ chế khi, trên cả hai mô hình, cận dưới khoảng tin cậy 98,3% (Bonferroni cho 3 so sánh) của (diện tích nhánh − diện tích `topk`) > 0 và nhánh qua chốt chặn; nếu không, cơ chế đó chỉ là ablation.
- Quy tắc perplexity: nếu PPL(`topk`) > 2 × PPL(`default`) ở một mô hình, thắng của `topk` ở mô hình đó ghi là "chưa xác nhận về độ trôi chảy".

## 5. Kết quả xác nhận: 70 câu held-out, T=L/2 (64 bước)

Dữ liệu: 70 câu InfChat không thuộc pilot, chưa dùng để chọn công thức. Dream giữ 63 câu, LLaDA giữ 65 câu sau khi bỏ câu ngắn tự nhiên. Một seed cơ sở.

### 5.1 Dream-7B-Instruct

| Nhánh | Cụt | rep4 | cdiss | **Diện tích** [95% CI] | foreign | sat/short | VP | clean | len | eosEarly |
|---|---|---|---|---|---|---|---|---|---|---|
| `default` | 0,573 | 0,010 | 0,071 | 0,360 [0,257; 0,473] | 0,000 | 0,000 | 0,037 | 0,397 | 18,6 | 0,627 |
| `semi_ar` | 0,383 | 0,003 | 0,056 | 0,444 [0,348; 0,541] | 0,000 | 0,000 | 0,047 | 0,597 | 20,8 | 0,764 |
| `on_on` | 0,002 | 0,051 | 0,145 | 0,656 [0,538; 0,760] | 0,000 | 0,893 | 0,084 | 0,756 | 125,2 | 0,012 |
| `pa_default` | 0,042 | 0,034 | 0,150 | 0,774 [0,635; 0,892] | 0,000 | 0,054 | 0,094 | 0,790 | 93,0 | 0,000 |
| `ltr_t1head` | 0,067 | 0,044 | 0,214 | 0,870 [0,680; 1,001] | 0,000 | 0,000 | 0,130 | 0,772 | 64,4 | 0,000 |
| `raw_t1` | 0,071 | 0,008 | 0,248 | 1,174 [1,123; 1,218] | 0,000 | 0,000 | 0,190 | 0,889 | 65,1 | 0,206 |
| **`topk`** | 0,038 | 0,013 | 0,229 | **1,152** [1,100; 1,198] | 0,000 | 0,000 | 0,177 | 0,891 | 75,2 | 0,145 |
| `topk_gate` | 0,008 | 0,015 | 0,216 | 1,166 [1,101; 1,208] | 0,000 | 0,321 | 0,179 | 0,917 | 112,1 | 0,000 |
| `topk_noise` | 0,048 | 0,011 | 0,207 | 1,148 [1,058; 1,198] | 0,000 | 0,071 | 0,158 | 0,879 | 79,0 | 0,198 |
| `topk_gate_noise` | 0,020 | 0,013 | 0,184 | 1,071 [0,999; 1,140] | 0,000 | 0,339 | 0,151 | 0,915 | 111,2 | 0,000 |

### 5.2 LLaDA-8B-Instruct

| Nhánh | Cụt | rep4 | cdiss | **Diện tích** [95% CI] | foreign | sat/short | VP | clean | len | eosEarly |
|---|---|---|---|---|---|---|---|---|---|---|
| `default` | 0,527 | 0,003 | 0,068 | 0,400 [0,307; 0,500] | 0,000 | 0,000 | 0,033 | 0,460 | 31,1 | 0,562 |
| `semi_ar` | 0,169 | 0,042 | 0,084 | 0,450 [0,304; 0,582] | 0,004 | 0,000 | 0,052 | 0,700 | 68,8 | 0,212 |
| `on_on` | 0,000 | 0,051 | 0,130 | 0,612 [0,472; 0,743] | 0,000 | 0,975 | 0,078 | 0,725 | 126,6 | 0,000 |
| `pa_default` | 0,012 | 0,029 | 0,140 | 0,795 [0,644; 0,921] | 0,002 | 0,025 | 0,106 | 0,865 | 97,7 | 0,000 |
| `ltr_t1head` | 0,027 | 0,064 | 0,206 | 0,722 [0,525; 0,868] | 0,002 | 0,050 | 0,121 | 0,788 | 80,2 | 0,000 |
| `raw_t1` | 0,048 | 0,003 | 0,309 | 1,234 [1,196; 1,264] | **0,625** | 0,025 | 0,276 | 0,931 | 77,2 | 0,206 |
| **`topk`** | 0,052 | 0,013 | 0,211 | **1,148** [1,045; 1,201] | 0,000 | 0,025 | 0,172 | 0,902 | 77,4 | 0,212 |
| `topk_gate` | 0,002 | 0,019 | 0,198 | 1,085 [0,999; 1,158] | 0,002 | 0,125 | 0,152 | 0,892 | 111,6 | 0,000 |
| `topk_noise` | 0,054 | 0,008 | 0,191 | 1,112 [1,031; 1,186] | 0,004 | 0,050 | 0,150 | 0,912 | 83,1 | 0,169 |
| `topk_gate_noise` | 0,004 | 0,012 | 0,176 | 1,056 [0,987; 1,132] | 0,006 | 0,250 | 0,149 | 0,940 | 111,0 | 0,000 |

### 5.3 Q1: `topk` so với từng baseline (hiệu diện tích, khoảng tin cậy 95%)

| Baseline | Dream | LLaDA |
|---|---|---|
| `default` | +0,793 [+0,689; +0,889] | +0,748 [+0,609; +0,840] |
| `on_on` | +0,496 [+0,391; +0,604] | +0,537 [+0,398; +0,659] |
| `ltr_t1head` | +0,282 [+0,157; +0,461] | +0,427 [+0,254; +0,603] |
| `semi_ar` | +0,708 [+0,616; +0,800] | +0,698 [+0,566; +0,795] |
| `pa_default` | +0,378 [+0,258; +0,497] | +0,353 [+0,236; +0,440] |

**Q1: ĐẠT** (mọi cận dưới > 0 trên cả hai mô hình; `topk` qua chốt chặn chữ lạ).

### 5.4 Q2: cơ chế của partner đặt lên `topk` (hiệu so với `topk`, khoảng tin cậy 98,3%)

| Nhánh | Dream | LLaDA | Kết luận |
|---|---|---|---|
| `topk_gate` | +0,013 [−0,057; +0,080] | −0,063 [−0,140; +0,039] | Không thêm |
| `topk_noise` | −0,004 [−0,115; +0,058] | −0,036 [−0,100; +0,071] | Không thêm |
| `topk_gate_noise` | −0,081 [−0,168; +0,013] | −0,092 [−0,166; +0,037] | Không thêm |

**Q2: KHÔNG ĐẠT cho cả ba nhánh.** Theo quy tắc đã chốt, các cơ chế này chỉ là ablation.

### 5.5 Perplexity (Mistral-7B-v0.3)

Tính trên các câu hỏi mà mọi nhánh đều có đáp án đủ dài để chấm (58 câu ở Dream, 70 ở LLaDA); gồm cả câu ngắn tự nhiên.

| Nhánh | Dream PPL [95% CI] | LLaDA PPL [95% CI] |
|---|---|---|
| `default` | 42,9 [28,5; 66,8] | 39,6 [25,8; 63,2] |
| `semi_ar` | 28,4 [18,2; 45,8] | 12,0 [8,9; 17,0] |
| `on_on` | 5,6 [5,3; 5,9] | 5,5 [5,2; 5,8] |
| `pa_default` | 9,5 [7,7; 11,8] | 8,0 [6,9; 9,5] |
| `ltr_t1head` | 40,2 [32,7; 49,7] | 28,8 [24,7; 34,1] |
| `raw_t1` | 37,3 [32,6; 43,0] | **127,5** [106,9; 152,0] |
| **`topk`** | 26,5 [23,1; 30,5] | 23,7 [20,7; 27,6] |
| `topk_gate` | 19,6 [16,9; 23,2] | 17,0 [15,3; 19,0] |
| `topk_noise` | 22,5 [18,1; 28,9] | 16,7 [14,2; 19,8] |
| `topk_gate_noise` | 14,0 [12,1; 16,3] | 12,1 [10,8; 13,8] |

PPL(`topk`) / PPL(`default`) = **0,62** [0,43; 0,87] (Dream), **0,60** [0,39; 0,88] (LLaDA): nằm trong ngưỡng 2×, và `topk` trôi chảy hơn `default`. PPL của `on_on`, `pa_default` và các nhánh có cổng dừng thấp vì đáp án bị đệm hoặc lặp, không phải vì chất lượng cao hơn.

### 5.6 Vendi ghép (mô tả, hiệu `topk` trừ nhánh khác, trên câu sạch, m ≥ 4)

| Nhánh so | Dream | LLaDA |
|---|---|---|
| `default` | +0,754 (n=29) | +0,795 (n=32) |
| `raw_t1` | −0,134 (n=61) | −0,726 (n=63) |
| `topk_gate` | +0,052 | +0,101 |
| `topk_noise` | +0,143 | +0,213 |
| `topk_gate_noise` | +0,308 | +0,283 |
| `pa_default` | +0,591 | +0,574 |
| `on_on` | +0,548 | +0,528 |
| `ltr_t1head` | +0,065 | +0,093 |
| `semi_ar` | +1,227 (n=38) | +0,947 (n=50) |

`raw_t1` có Vendi cao hơn `topk`, đặc biệt ở LLaDA (−0,726), nhưng phần dư này đến từ token rác (62,5% câu lẫn chữ lạ), không phải đa dạng ngữ nghĩa thật.

## 6. Kết quả thăm dò: 30 câu pilot, T=L/2

Dữ liệu đã dùng khi chọn công thức, nên chỉ để kiểm tra hướng. Dream giữ 26 câu, LLaDA giữ 25 câu.

| Nhánh | Diện tích Dream [CI] | Diện tích LLaDA [CI] | Cụt D / L | Rep4 D / L | sat/short D / L |
|---|---|---|---|---|---|
| `default` | 0,189 [0,075; 0,322] | 0,380 [0,249; 0,527] | 0,793 / 0,470 | 0,007 / 0,010 | 0 / 0 |
| `semi_ar` | 0,247 [0,123; 0,391] | 0,540 [0,395; 0,691] | 0,663 / 0,125 | 0,000 / 0,027 | 0 / 0 |
| `on_on` | 0,572 [0,327; 0,818] | 0,708 [0,582; 0,840] | 0,005 / 0,000 | 0,067 / 0,035 | 0,938 / 0,950 |
| `pa_default` | 0,913 [0,723; 1,077] | 0,745 [0,549; 0,929] | 0,062 / 0,010 | 0,026 / 0,032 | 0 / 0,150 |
| `ltr_t1head` | 0,979 [0,790; 1,120] | 0,917 [0,664; 1,099] | 0,058 / 0,030 | 0,032 / 0,042 | 0,031 / 0,125 |
| `raw_t1` | 1,132 [1,052; 1,203] | 1,238 [1,176; 1,283] (foreign 0,655) | 0,120 / 0,025 | 0,008 / 0,005 | 0 / 0,075 |
| **`topk`** | **1,203** [1,147; 1,248] | **1,149** [1,012; 1,234] | 0,029 / 0,035 | 0,008 / 0,009 | 0 / 0,075 |
| `topk_gate` | 1,099 [0,982; 1,194] | 0,999 [0,822; 1,163] | 0,019 / 0,000 | 0,021 / 0,018 | 0,219 / 0,275 |
| `topk_noise` | 1,187 [1,139; 1,222] | 1,092 [0,978; 1,206] | 0,053 / 0,040 | 0,008 / 0,008 | 0,031 / 0,025 |
| `topk_gate_noise` | 1,217 [1,110; 1,251] | 0,998 [0,871; 1,133] | 0,010 / 0,000 | 0,009 / 0,013 | 0,250 / 0,450 |

Cùng hướng với held-out: `topk` thắng mọi baseline (Q1 trên pilot: đạt), không cơ chế nào của partner thêm diện tích (Q2 trên pilot: không đạt; `topk_gate_noise` ở LLaDA thấp hơn `topk` −0,151 [−0,231; −0,042]). Kết quả pilot thua held-out thì held-out thắng theo quy tắc chốt trước.

## 7. Kết quả trước đó ở T=L và các hướng đã thất bại

### 7.1 Diện tích ở T=L (128 bước, 30 câu pilot, một seed)

| Nhánh | Dream | LLaDA |
|---|---|---|
| `entropy` mặc định T=0,6 | 0,24 | 0,28 |
| `stop-exact` | 0,62 | 0,69 |
| trái sang phải T=0,6 | 0,99 | 0,69 |
| trái sang phải T=1 + đầu lọc | 1,08 | 0,92 |
| `entropy` T=1 thô | 1,20 [1,03; 1,26] | 1,15 nhưng 41,5% câu lẫn chữ lạ (bị loại) |
| `entropy` `top-k` 20 + đầu lọc | 1,15 | 1,11 [0,98; 1,20] |
| `persist` | 1,19 | 1,00 |

Thứ hạng giữ nguyên qua 5 cách chuẩn hóa trục; mặc định luôn đứng cuối. `top-k` không làm mất diện tích khi chuyển từ T=L sang T=L/2 (+0,05 và +0,04, trong khoảng tin cậy).

### 7.2 Các hướng đã chạy và không thành method

- **`stop-exact`** (quyết định dừng ở xác suất gốc, nhiệt độ và top-p chỉ áp lên nội dung): giảm cụt một phần nhưng không đủ; còn đổi cả thứ tự chốt (vị trí chốt đầu tiên khác mặc định ở 60–63% mẫu) nên không cô lập được tác động của riêng quyết định dừng.
- **Cơ chế gốc rễ:** dưới thứ tự `entropy`, 94–99% vị trí dừng được chốt trước vị trí nội dung trung vị; T thấp làm xác suất dừng nhọn thêm. Bộ mô phỏng nhỏ `toy_order_temperature.py` cho thấy tương tác nhiệt độ × thứ tự lên quyết định dừng.
- **CPSC** (đối chiếu với canvas trống, tương đương CFG với canvas che hoàn toàn): trượt bài kiểm tra sinh (2026-12-02), không còn ứng viên.
- **`persist`** (nhận lại token đuôi bền qua hai bước): kém `top-k` đơn thuần, nên lịch sử không thêm thông tin.
- **Trộn thứ tự, bất đồng thứ tự:** không cải thiện.
- **`phase_aware` giai đoạn 1** ghi trong `PHASE_B_METHOD.md` mục 7: không chạy theo thiết kế cũ; được thay bằng thí nghiệm xác nhận ở mục 5.

## 8. Phân tích

1. **Nhiệt độ mới là phần quyết định, không phải cơ chế thêm vào.** `pa_default` (cổng + nhiễu ở T=0,6) cải thiện mặc định nhiều (0,77 / 0,80 so với 0,36 / 0,40; cụt 0,04 / 0,01) nhưng độ khác nhau chỉ 0,150 / 0,140 so với 0,229 / 0,211 của `topk`. Giữ cổng mà bỏ T=1 chuyển lỗi từ đỉnh cụt sang đỉnh nén đa dạng.
2. **Cổng dừng xóa `<eos>` sớm nhưng chuyển lỗi sang bão hòa độ dài.** `eosEarly` giảm về 0,000, nhưng độ dài trung bình tăng từ 75 lên 112 (Dream) và từ 77 lên 112 (LLaDA); 32% (Dream) và 12,5% (LLaDA) câu trả lời cho câu hỏi ngắn tự nhiên bị đệm gần hết khung (so với 0% và 2,5% của `topk`); độ khác nhau giảm (0,229 xuống 0,216 Dream, 0,211 xuống 0,198 LLaDA). Đây là chuyển hóa lỗi mà tài liệu V3.1 mô tả, nhưng do chính cổng dừng gây ra.
3. **Nhiễu vị trí gần như trung tính**; ghép với cổng thì tệ hơn (−0,08 và −0,09) nhưng khoảng tin cậy chứa 0.
4. **Vai trò của cắt đuôi khác nhau theo mô hình.** Dream: T=1 thô đã tốt (diện tích 1,17, không chữ lạ); `topk` hơn ở độ trôi chảy (PPL 26,5 so với 37,3 [32,6; 43,0]) và tỷ lệ cụt (0,038 so với 0,071). LLaDA: T=1 thô lẫn chữ lạ ở 62,5% câu và PPL 127,5, nên cắt đuôi là bắt buộc.
5. **Trái sang phải vỡ khi chạy song song:** rep4 0,044 (Dream) và 0,064 (LLaDA), trên ngưỡng 0,02; `on_on` lặp 0,051 và chạm đáy khung ở 89–98% câu ngắn. Khớp với ghi nhận của partner.
6. **Semi-AR vẫn cụt nặng** (38% Dream, 17% LLaDA) và đa dạng thấp.
7. **So với Gate B của partner** (trừ CovQA, Distinct-2, kiểm tra người): `topk` qua cụt < 0,05 ở Dream (0,038), LLaDA sát ngưỡng (0,052, chưa qua); rep4 0,013 < 0,02; CleanValid 0,891 / 0,902 ≥ 0,85; ValidPair 0,177 / 0,172 ≥ 0,15.
8. **Mức độ mới của công thức.** T=1, top-k và đầu lọc là kỹ thuật quen thuộc. Phần có thể đứng được là chẩn đoán (nhiệt độ làm xác suất dừng nhọn thêm dưới thứ tự `entropy`), chứng minh rằng giữ quyết định dừng ở xác suất gốc cùng cắt đuôi nội dung là đủ cho cả ba đỉnh theo tiêu chí diện tích, và phản chứng cho cổng dừng. Phải xác minh trước khi trích các công trình gần (Two Temperatures, Fast at the Frontier, VoidPadding, Early Decisions Matter, TAPS, Self-Repulsion) và so sánh trực tiếp.

## 9. Giới hạn và điều chưa biết

- **Một seed cơ sở**; khoảng tin cậy chỉ bắt được dao động theo câu hỏi (63–65 câu), không bắt dao động theo seed.
- **Chưa đo:** CovQA, Distinct-2, kiểm tra người, TPP, EGI, DAEDAL trên cùng các câu; PopQA.
- **Sampler phase-aware là bản của nhóm**, vì partner chưa push bản của họ; `pa_default` chỉ gần đúng hướng của họ. Tham số cổng và nhiễu giữ mặc định, chưa chỉnh, nên có thể còn dư địa nếu chỉnh (nhưng chỉnh trên held-out sẽ làm mất giá trị xác nhận).
- **Diện tích chưa đo chất lượng.** `s3` có trần 1,0; chốt chặn chữ lạ chỉ bắt rác thô; PPL tụt khi lặp. Cần chấm tay hoặc kiểm tra người để khẳng định đa dạng thật.
- **PPL** chỉ tính trên các câu có đáp án đủ dài ở mọi nhánh (58 câu ở Dream); thiên lệch nhẹ về phía các nhánh ít cụt.
- **Trunc LLaDA của `topk`** là 0,052, sát ngưỡng 0,05 của Gate B; chưa có khoảng tin cậy riêng cho điểm này.
- **Lỗi của partner đã phát hiện:** Dream `semi_ar` truyền `log_sel_entropy` cho hàm không nhận tham số này, nên mọi kết quả Semi-AR trên Dream từ code đó bị ảnh hưởng. Bản sửa nằm cục bộ ở `scripts/run_benchmark.py`.

## 10. Khả năng tái lập, chi phí, tệp liên quan

**Tệp chính**
- Quy tắc chốt trước: `docs/current/PHASE_B_CONFIRM.md`; ghi chép hội đồng và các kết quả trước đó: `docs/current/PHASE_B_THEME_COUNCIL.md`, `PHASE_B_RESULTS.md`, `PHASE_B_METHOD.md`.
- Mã: `src/tail_admission.py` (`top-k` và `persist`), `src/phase_aware_sampler.py` (cổng và nhiễu), `src/prior_contrast.py` (CPSC), `scripts/run_benchmark.py`, `scripts/modal_phase_a_bf16.py` (các suite `pbc_heldout_*`, `pbc_pilot_*`, chế độ `--mode ppl`).
- Chấm điểm: `scripts/analyze_phase_b_confirm.py --stage {heldout,pilot}`, `scripts/analyze_ppl_confirm.py`.
- Kết quả thô: `results/phase_b_confirm/` (held-out, kèm `confirm_verdict.json`, `ppl_report_confirm.json`), `results/phase_b_confirm_pilot/`, `results/phase_b_half/`, `results/phase_b_stop_exact/`, `results/phase_b_tail/`, `results/phase_b_cpsc/`.

**Chạy lại** (ví dụ chấm held-out):
```bash
python scripts/analyze_phase_b_confirm.py --stage heldout --embedder <BGE-M3 path> --device mps
python scripts/analyze_ppl_confirm.py results/phase_b_confirm/ppl_nll_confirm.json --prefix pbc
```

**Chi phí và nơi chạy.** Tổng ước tính khoảng 15–16 USD hôm nay (nick `bienkieugiang` khoảng 12,4 USD; hai nick `bien14112005`, `bien7a14112005` khoảng 1,8 USD mỗi nick). Mô hình Dream, LLaDA và Mistral nằm trong volume `diffusion-collapse-bf16` của hai nick sau; kiểm tra dashboard Modal trước khi chạy thêm ở nick đầu.

## 11. Việc tiếp theo

1. Soạn đề xuất sửa `PROBLEM_SCOPE_V3.1` (thêm dòng "dLLM ở T=1", viết lại Insight 3 về nhiệt độ × thứ tự, chuyển Gate B sang tiêu chí tương đối, bỏ tính trùng trong ValidPair) và gửi partner cùng báo lỗi `semi_ar`.
2. Thêm seed thứ hai (hoặc ba) để chặt khoảng tin cậy; chạy lại cho hai nhánh quan trọng nhất (`topk`, `default`) nếu chi phí là hạn chế.
3. Đo CovQA, so TPP, EGI, DAEDAL khi code của partner được merge.
4. Chấm tay một tập nhỏ để xác nhận đa dạng thật, đặc biệt `topk` so với `raw_t1` ở Dream.
5. Nếu muốn một method có thành phần mới: thử chỉnh tham số của cổng dừng trên một tập dev riêng (không dùng held-out), vì cổng hiện làm bão hòa độ dài.
