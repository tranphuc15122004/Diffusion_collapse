# Phase B — ablation của `topk` (quy tắc chốt TRƯỚC khi chạy, 2026-12-03)

## 1. Câu hỏi
`topk` của nhóm khác top-k chuẩn ở hai chỗ: (a) token dừng được **miễn lọc** (giữ xác suất gốc, token nội dung chia phần còn lại), (b) tập được phép là **top-20 hợp đầu lọc** (p ≥ 0,1 × p cao nhất của nội dung) thay vì đúng 20 token. Chưa có bằng chứng trực tiếp rằng hai chỗ này cần thiết; kết luận "miễn lọc là cần" đến từ phân tích gián tiếp (nhiệt độ × thứ tự, `stop-exact`). Thí nghiệm này kiểm tra trực tiếp.

## 2. Thiết kế
Cùng dữ liệu và thiết lập với `PHASE_B_CONFIRM.md`: 70 câu InfChat held-out, K=8, 64 bước (T=L/2), seed theo câu hỏi, Dream-7B-Instruct và LLaDA-8B-Instruct, `entropy`, T=1, top-p 1. Nhánh `topk` đã có (`results/phase_b_confirm/pbc_*_topk`) dùng làm đối chứng ghép cặp; các nhánh mới:

| Nhánh | Token dừng | Tập được phép | So với `topk` đổi gì |
|---|---|---|---|
| `topk` (đã có) | miễn lọc, xác suất gốc | top-20 ∪ đầu lọc | — |
| `abl_nostop` | **qua bộ lọc như token thường** | top-20 ∪ đầu lọc | chỉ bỏ miễn lọc |
| `abl_nohead` | miễn lọc, xác suất gốc | **top-20 thuần, không đầu lọc** | chỉ bỏ đầu lọc |
| `abl_plain` | **qua bộ lọc như token thường** | **top-20 thuần** | bỏ cả hai = top-k chuẩn (như `top_k` của Dream) |

Không có nhánh cô lập tác động lên thứ tự chốt vị trí (bộ lọc áp trước khi tính độ tự tin, nên nó ảnh hưởng cả vị trí lẫn token); ghi là giới hạn, không thử ở đây.

## 3. Chỉ số
Giống `PHASE_B_CONFIRM.md`: diện tích tam giác (cùng định nghĩa, cùng tập câu ngắn tự nhiên theo `ref_ltr_L`), cụt, rep4, độ khác nhau có điều kiện, chốt chặn chữ lạ (≤ 0,01), độ dài, tỷ lệ `<eos>` sớm, PPL (Mistral-7B-v0.3). Mã: `scripts/analyze_topk_ablation.py`.

## 4. Thống kê
Bootstrap ghép cặp theo câu hỏi (5000 lần), khoảng tin cậy 98,3% cho ba hiệu so với `topk` (Bonferroni). Biên tương đương thực tế: ±0,05 diện tích (cỡ 4% thang tối đa 1,3).

## 5. Quy tắc kết luận (từng cơ chế; cần đúng trên **cả hai** mô hình)
- **Miễn lọc token dừng được ủng hộ** nếu cận dưới của (diện tích `topk` − diện tích `abl_nostop`) > 0.
- **Đầu lọc được ủng hộ** nếu cận dưới của (diện tích `topk` − diện tích `abl_nohead`) > 0.
- **Tương đương thực tế** nếu toàn bộ khoảng nằm trong [−0,05; +0,05]: khi đó cơ chế đó không có đóng góp đo được ở thiết lập này và bài không được dùng nó như một phần của đóng góp.
- Mọi trường hợp khác: **chưa kết luận**.
- Báo kèm (không quyết định): hiệu về cụt, độ dài, `<eos>` sớm, PPL, và hiệu `topk − abl_plain`.
- Ràng buộc chất lượng: một nhánh vi phạm chốt chặn chữ lạ bị loại khỏi kết luận "thắng"; PPL của `topk` phải không vượt 2 lần PPL của nhánh so sánh ở cả hai mô hình, nếu không ghi "chưa xác nhận về độ trôi chảy".

## 6. Giới hạn biết trước
Một seed; 63–65 câu giữ lại; không cô lập tác động lên thứ tự chốt; chỉ T=L/2 và k=20, α=0,1 (không quét tham số); PPL chỉ trên câu có đáp án đủ dài ở mọi nhánh.

## Kết quả (2026-12-03, held-out 70 câu/model, 1 seed; chưa chạy PPL cho các arm ablation)

Nguồn: `results/phase_b_ablation/ablation_verdict.json` (chấm bằng `scripts/analyze_topk_ablation.py`, quy tắc như đã đăng ký ở trên).

| Model | Arm | trunc | rep4 | cdiss | AREA [95% CI] | độ dài | eosEarly |
|---|---|---|---|---|---|---|---|
| Dream | topk | 0.038 | 0.013 | 0.229 | 1.152 [1.100,1.198] | 75.2 | 0.145 |
| Dream | nostop | 0.083 | 0.008 | 0.228 | 1.157 | 62.0 | 0.232 |
| Dream | nohead | 0.038 | 0.014 | 0.227 | 1.149 | 75.7 | 0.139 |
| Dream | plain | 0.083 | 0.009 | 0.227 | 1.155 | 62.2 | 0.230 |
| LLaDA | topk | 0.052 | 0.013 | 0.211 | 1.148 [1.045,1.201] | 77.4 | 0.212 |
| LLaDA | nostop | 0.069 | 0.012 | 0.197 | 1.091 | 74.0 | 0.244 |
| LLaDA | nohead | 0.052 | 0.012 | 0.211 | 1.149 | 77.4 | 0.212 |
| LLaDA | plain | 0.069 | 0.012 | 0.198 | 1.094 | 74.0 | 0.244 |

Hiệu area(topk) − arm, CI 98.3%:
- **Miễn lọc token dừng (nostop):** Dream −0.005 [−0.053,+0.037]; LLaDA +0.057 [−0.050,+0.162] → **CHƯA KẾT LUẬN** (CI rộng, 70 câu không đủ lực). Hướng nhất quán: bỏ miễn lọc làm tăng cắt cụt (0.038→0.083 Dream, 0.052→0.069 LLaDA), giảm độ dài và tăng eosEarly.
- **Đầu lọc (nohead):** Dream +0.003 [−0.002,+0.016]; LLaDA −0.001 [−0.002,+0.007] → **TƯƠNG ĐƯƠNG THỰC TẾ**: đầu lọc không đóng góp đo được.
- `plain` (top-20 thuần) gần như trùng `nostop` ⇒ toàn bộ phần "không phải top-k thuần" chỉ còn ở việc miễn lọc token dừng, và nó chưa được chứng minh bằng area.

Hệ quả cho paper: không được viết rằng "đầu lọc" hay "miễn lọc token dừng" là đóng góp đã chứng minh. Đóng góp trung thực: cắt đuôi từ vựng (top-k=20, T=1) cho area cao; miễn lọc dừng chỉ có bằng chứng mô tả (giảm cắt cụt, kéo dài câu). Chưa có arm tách riêng ảnh hưởng lên thứ tự chọn vị trí.
