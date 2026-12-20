# Phase B — Hội đồng phản biện và đề xuất method `stop-exact`

> **Ngày:** 2026-12-01. **Thành phần:** Claude (điều phối), Gemini `4-neon-xhigh` qua `agy`, Codex `gpt-6.2-astra` (`xhigh`).
> **Kết quả chạy thật:** [PHASE_B_RESULTS.md](PHASE_B_RESULTS.md).
> **Trạng thái trước khi chạy:** đã cài vào sampler, runner và Modal (test bằng mô hình giả trên CPU). Chứng cứ khoa học vẫn chỉ từ giả lập; **chưa chạy trên Dream/LLaDA**.
> Đề xuất cuối (mục 4) hình thành sau vòng 2 nên **chưa được Codex và Gemini phản biện**.

## 1. Công trình đã có (ảnh hưởng đến tính mới)

Đều làm trên dLLM. Mới đọc tóm tắt và các đoạn chính.

| Ý | Công trình |
|---|---|
| Lũ EOS, khung dài thì câu ngắn | Rainbow Padding, [2510.03680](https://arxiv.org/abs/2510.03680) |
| `p_EOS` ban đầu ≈ CDF độ dài; EOS lan ngược (định lý cho argmax) | VoidPadding, [2606.17999](https://arxiv.org/html/2606.17999) |
| Chỉ cho EOS ở frontier | Fast at the Frontier, [2611.20693](https://arxiv.org/html/2611.20693v1) |
| Giới hạn cửa sổ chốt token | Answer First, Reason Later, [2608.05687](https://arxiv.org/pdf/2608.05687) |
| Giảm nhiệt EOS khi xếp hạng vị trí | Early Decisions Matter, [2604.10567](https://arxiv.org/abs/2604.10567) |
| Đoán độ dài từ một lượt chạy | Survival-Guided Length, [2608.26374](https://arxiv.org/abs/2608.26374); ρ-EOS, [2601.22527](https://arxiv.org/html/2601.22527v2) |
| Nhiễu chọn vị trí tăng đa dạng | Two Temperatures, [2604.09921](https://arxiv.org/abs/2604.09921) |
| Thứ tự tự do giảm đa dạng | Flexibility Trap, [2601.15165](https://arxiv.org/abs/2601.15165) |
| LCR làm lệch phân phối; ở `T=1`, chọn vị trí không phụ thuộc token rút được thì bảo toàn phân phối | LCR và TPP, [2609.34509](https://arxiv.org/abs/2609.34509) |

Hệ quả: chẩn đoán lũ EOS, EOS-ở-frontier (kể cả `phase_aware` trong [PHASE_B_METHOD.md](PHASE_B_METHOD.md)), đoán độ dài và nhiễu vị trí **không còn là đóng góp mới**.

## 2. Tranh luận

| Điểm | Kết quả | Quyết bằng | Trạng thái |
|---|---|---|---|
| So sánh "dLLM vượt AR" trộn tập 10 và 30 câu | Ba bên cùng tìm ra độc lập | Bảng A5-1, A5-3 | Chốt |
| A (Codex vòng 1: cách ly EOS, xác nhận hai lần, cửa sổ, cấm lặp 4-gram) | Cấm lặp làm chỉ tiêu lặp **đạt do cấu trúc**; ghép các mảnh đã công bố | Gemini và Codex tự phản biện | Loại |
| B (Gemini vòng 1: cửa sổ ở frontier, `L_min=16`, nhiễu ủ) | `L_min=16` làm `TruncRate < 16` bằng 0 **do cấu trúc**; chữ viết trước ở xa chặn việc dừng | Codex và Gemini | Loại |
| H (Claude: trừ `p_EOS` hai ô kề để khử đệm) | Đẳng thức đúng cục bộ nhưng lấy mẫu sai: độ dài 2 hoặc 4 đều nhau, chọn ô 3 trước thì H ép viết chữ, mất hẳn trường hợp ngắn | Phản ví dụ của Codex | Loại |
| `alg_temp=1.0` với `maskgit_plus` gần như ngẫu nhiên | Đúng: trọng số chọn chỉ chênh tối đa khoảng 2,6 lần giữa xác suất 0,99 và 0,05 | Tính trực tiếp; `rho_LTR` 0,02–0,09 | Chốt |
| Hướng bài | Codex: đo xem SFT có khuếch đại đồng nhất hóa sau khi đã kiểm soát lỗi giải mã. Gemini: lấy mẫu độ dài rồi giải mã ngẫu nhiên, kèm quét nhiệt độ AR | — | Còn mở |

## 3. Chỉ tiêu Phase B cần sửa

- `TruncRate (ActLen < 16)` đạt được chỉ bằng cách ép độ dài tối thiểu; nó cũng tính câu trả lời đúng mà ngắn là lỗi.
- `4-gram Repeat < 2%` đạt được chỉ bằng cách cấm 4-gram.
- Cần thêm: phân phối độ dài so với đối chứng, chấm tay câu ngắn, quét AR `T > 1`.

## 4. Đề xuất: `stop-exact`

**Giả thuyết.** Với mô hình nhất quán, `T = 1` và điểm chọn vị trí không nhìn vào token đã rút, thì thứ tự nào cũng cho đúng phân phối độ dài (quy tắc chuỗi; đã được nêu trong tài liệu). Dự án lại dùng `T = 0.6`, `top_p = 0.95` cho cả quyết định dừng. Phép làm sắc đó **tương tác với thứ tự**: hỏi "vị trí xa này đã hết câu chưa" theo thứ tự tự do khác với hỏi "dừng ngay ở frontier không" theo thứ tự trái sang phải, nên cùng một nhiệt độ làm lệch độ dài khác nhau.

**Method.** Mỗi vị trí được chọn:

1. Rút quyết định dừng bằng xác suất gốc: `P(stop) = Σ softmax(z)[stop_ids]`.
2. Nếu không dừng, rút token nội dung với `T = 0.6`, `top_p = 0.95` **chỉ trên các token không phải stop**.
3. Chọn vị trí bằng điểm không phụ thuộc token đã rút (`entropy` hoặc margin). Không dùng `maskgit_plus` hiện tại: nó là LCR.

Không huấn luyện, không ngưỡng, không cửa sổ, không thêm forward.

**Cài đặt.** Cờ `--stop-exact` của [run_benchmark.py](../../scripts/run_benchmark.py); hàm `stop_exact_probs` trong [llada_sampler.py](../../src/llada_sampler.py). LLaDA dùng cho mọi quy tắc chọn vị trí (kể cả `semi_ar_b32`, `explicit_ltr`). Dream: [trajectory_logger.py](../../src/trajectory_logger.py) đưa log của phân phối đã tính xong vào `diffusion_generate`, rồi gọi với `T=1`, không `top_p`; chưa hỗ trợ `semi_ar_b32` trên Dream. Không dùng chung với `phase_aware`. `unmask_probs` vẫn là xác suất `T=1` gốc.

**Chứng cứ giả lập** ([toy_order_temperature.py](../../scripts/toy_order_temperature.py), mô hình hiệu chuẩn hoàn hảo, độ dài thật trung bình 29,0, `P(<16)=0,151`):

| Thứ tự | Mặc định `T=0.6`: độ dài / `P(<16)` | `stop-exact` |
|---|---|---|
| Trái sang phải | 33,7 / 0,000 | 29,1 / 0,148 |
| Ngẫu nhiên | 13,8 / 0,676 | 28,9 / 0,153 |
| `entropy` | 5,0 / 1,000 | 29,1 / 0,149 |
| LCR (`maskgit_plus`) | 3,6 / 1,000 | 4,7 / 1,000 (không cứu được) |
| Chỉ cho EOS ở frontier + `entropy` | 64,0 / 0,000 (kín khung) | — |

Thứ tự cụt (`entropy`, LCR > ngẫu nhiên > trái sang phải) giống định tính với số của dự án. Đó **không phải** bằng chứng cho mô hình thật.

**Giới hạn.**

- Cần mô hình hiệu chuẩn. Khi cố ý làm lệch hiệu chuẩn trong giả lập, thứ tự lại quan trọng dù `T=1`: mô hình quá tự tin cho độ dài trung bình 16 (`entropy`) so với 47 (trái sang phải).
- Hướng lệch của lấy mẫu mặc định phụ thuộc số token nội dung và hình dạng phân phối độ dài (xem các bảng robustness).
- Chưa nói gì về đa dạng, độ phủ hay lặp.
- Chưa thấy công trình nào tách nhiệt độ của quyết định dừng theo cách này trong các lần tìm; đây **không phải** bằng chứng là chưa ai làm. Phần bất biến theo thứ tự và lệch do LCR đã được công bố.

## 5. Thí nghiệm quyết định (ước tính 1–1,5 GPU-giờ)

Cả hai dLLM Instruct, **30 câu `INFINITY-CHAT100` pilot**, `chat_template`, `K=8`, `L=T=128`, `BF16`, cùng seed theo câu. (Bản đầu ghi 20 câu; đổi trước khi chạy lần nào, để dùng nguyên một split thay vì `--max-items`.)

| Nhánh (`se_<model>_…`) | Thiết lập |
|---|---|
| `entropy_default` | `entropy`, `T=0.6`, `top_p=0.95` |
| `entropy_t1` | `entropy`, `T=1.0`, `top_p=1.0` |
| `entropy_stopexact` | `entropy --stop-exact` |
| `lcr_stopexact` | `maskgit_plus --stop-exact` |
| `ltr_default` | `explicit_ltr` |
| `ltr_stopexact` | `explicit_ltr --stop-exact` |

| Dự đoán (ngưỡng cố định trong mã) | Quy tắc |
|---|---|
| P1: `entropy` bớt cụt | `TruncRate` giảm ≥ 0,30 so với mặc định trên **cả hai** mô hình |
| P2: thứ tự bớt quan trọng | Khoảng cách `ActLen` giữa `entropy` và trái sang phải giảm ≥ 50%; không tính nếu khoảng cách ban đầu dưới 1 token |
| P3: LCR vẫn cụt | `TruncRate` của LCR stop-exact cao hơn `entropy` stop-exact ≥ 0,20 |

Kết luận do [analyze_stop_exact.py](../../scripts/analyze_stop_exact.py) đưa ra: `rejected` nếu P1 trượt ở bất kỳ mô hình nào, `supported` nếu P1 đạt trên cả hai, `incomplete` nếu mới có một. P2, P3 được báo riêng. Giá trị p và khoảng tin cậy ghép cặp theo câu được in kèm, chưa hiệu chỉnh đa kiểm định.

**P1 trượt:** nhiệt độ không phải nguyên nhân chính (lệch hiệu chuẩn hoặc điều mô hình đã học chiếm ưu thế). Khi đó chuyển sang hướng của Codex: đo tương tác SFT × cách giải mã trên cặp Base/Instruct.

`TruncRate` cũng tính câu trả lời đúng mà ngắn (mục 3); đọc kèm `ActLen` và xem mẫu.

### Cách chạy

Chạy thử trên T4 (VRAM **chưa đo**):

```bash
python3 scripts/run_benchmark.py --model Dream-org/Dream-v0-Instruct-7B --arch dream --precision nf4 --alg entropy --stop-exact --datasets infinity_chat100 --split smoke10 --open-prompt-mode chat_template --max-items 2 --out-dir results/phase_b_smoke/se_dream
```

```bash
modal run scripts/modal_phase_a_bf16.py --suite stop_exact_dream --out-subdir phase_b_stop_exact
```

```bash
modal run scripts/modal_phase_a_bf16.py --suite stop_exact_llada --out-subdir phase_b_stop_exact
```

Tải các thư mục `se_*` của cả hai suite về chung `results/phase_b_stop_exact/` (ví dụ bằng `modal volume get diffusion-collapse-bf16 results/phase_b_stop_exact results/`, kiểm tra lại đường dẫn sau khi tải), rồi chấm trên CPU:

```bash
python3 scripts/analyze_stop_exact.py --results-dir results/phase_b_stop_exact
```
