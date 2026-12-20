# Phase B — Bộ giải mã `phase_aware` (thẻ method R0)

> **Trạng thái (2026-12-01):** đã cài đặt và test bằng mô hình giả trên CPU. **Chưa chạy trên Dream/LLaDA thật, chưa có số liệu nào.**
> Gate 4 chưa được ký chính thức; làm method trước theo quyết định của nhóm. Các điểm cần sửa ở Phase A.5 vẫn mở (mục 6).
> **Cập nhật:** EOS-ở-frontier đã được công bố, nên method này không còn mới; xem [PHASE_B_COUNCIL.md](PHASE_B_COUNCIL.md).
> **Mã:** [src/phase_aware_sampler.py](../../src/phase_aware_sampler.py) | **Test:** [sampler](../../tests/test_phase_aware_sampler.py), [runner](../../tests/test_phase_aware_runner.py)

## 1. Ý tưởng

Mỗi bước dùng đúng một forward (iso-NFE), không huấn luyện lại, dùng chung cho Dream và LLaDA.

**(a) Hoãn EOS theo tiền tố.** Gọi *frontier* là vị trí `[MASK]` đầu tiên; chỉ ở đó toàn bộ phần đứng trước đã chốt.

| Vị trí | Xử lý |
|---|---|
| Frontier | Dùng nguyên phân phối của mô hình, được phép chốt EOS |
| Sau frontier, khối xác suất EOS ≥ `θ` | Hoãn: giữ `[MASK]` |
| Sau frontier, khối xác suất EOS < `θ` | Được chốt, nhưng bỏ EOS khỏi phân phối (lệch tối đa `θ` theo total variation) |
| `min_active_tokens` vị trí đầu | Không bao giờ là EOS |
| Bước cuối | Chốt mọi vị trí còn lại bằng nguyên phân phối |

Hệ quả: trước bước cuối, không EOS nào được chốt trước tiền tố của nó, nên lũ EOS ngược bị chặn ngay từ cấu trúc. Khác với `eos_suppress_frac`, cách này không ép mô hình sinh chữ vào chỗ nó muốn kết thúc.

`θ` nối hai thái cực: `θ = 0` là đi hẳn từ trái sang phải; `θ` gần 1 gần với chặn EOS cứng ở mọi vị trí sau frontier.

**(b) Nhiễu chọn vị trí giảm dần.** Điểm chọn là `score / τ(t) + Gumbel`; `τ` giảm tuyến tính từ `tau_max` về 0 tại `anneal_end_frac · T`, sau đó chọn theo `score` thuần.

**(c) Tùy chọn:** đổi `score` ở pha sau (`late_alg`, ví dụ `topk_margin`).

**Chưa làm:** phạt lặp n-gram. Lộ trình ghi "chỉ thêm nếu ablation cho thấy có ích"; chờ số `4-gram Repeat` của R4.

## 2. Tham số (`--pa-config`, JSON)

| Khóa | Mặc định | Ý nghĩa |
|---|---|---|
| `base_alg` | `entropy` | `entropy`, `maskgit_plus`, `topk_margin` |
| `late_alg`, `switch_frac` | `null`, `0.5` | Điểm chọn pha sau |
| `tau_max`, `anneal_end_frac` | `1.0`, `0.5` | Biên độ và điểm kết thúc nhiễu |
| `schedule` | `linear` | `linear`, `cosine`, `constant` |
| `eos_gate` | `defer` | `defer`, `off` |
| `eos_defer_threshold` (`θ`) | `0.5` | Ngưỡng hoãn |
| `min_active_tokens` | `1` | Độ dài tối thiểu |

`eos_gate=off` cùng `tau_max=0` cho kết quả trùng từng token với baseline `entropy` trên LLaDA (có test). Trên Dream, vòng lặp tự viết dùng lịch chuyển token của Dream nhưng **chưa được đối chiếu với `diffusion_generate` gốc trên mô hình thật**.

## 3. Thí nghiệm R4 (`fm4_30`, CovQA + InfChat, 10 + 10 câu, `K=8`, `BF16`)

**Câu hỏi:** mỗi cơ chế đóng góp gì vào tỷ lệ cụt, lặp, đa dạng và độ phủ?

| Biến thể | Ghi đè | Tách tác động |
|---|---|---|
| `full` | — | Method đầy đủ |
| `no_gate` | `eos_gate=off` | Hoãn EOS |
| `no_noise` | `tau_max=0` | Nhiễu vị trí |
| `constant_noise` | `schedule=constant` | Việc giảm dần nhiễu |
| `theta08` | `θ=0.8` | Độ nhạy với ngưỡng |
| `late_margin` | `late_alg=topk_margin` | Đổi điểm chọn pha sau |

Baseline chạy kèm trong cùng suite: AR `T=1.0` (Qwen, Llama) và `explicit_ltr` cho LLaDA. Baseline đã có từ Phase A.5 trên cùng câu hỏi: `(ON, ON)`, Probe 1, Probe 3, `semi_ar_b32`, `origin`, `explicit_ltr` của Dream (lọc về CovQA + InfChat). Một số lượt trong nhóm này chạy bằng code trước bản sửa `FP32` và dùng seed cũ; nếu chênh lệch sát ngưỡng thì chạy lại.

```bash
modal run scripts/modal_phase_a_bf16.py --suite phase_b_r4_dream --out-subdir phase_b_r4/dream
```

```bash
modal run scripts/modal_phase_a_bf16.py --suite phase_b_r4_llada --out-subdir phase_b_r4/llada
```

```bash
modal run scripts/modal_phase_a_bf16.py --mode eval --eval-relpath results/phase_b_r4/dream
```

```bash
modal run scripts/modal_phase_a_bf16.py --mode eval --eval-relpath results/phase_b_r4/llada
```

Chạy thử R2 trên T4 trước (kiểm tra VRAM và đầu ra):

```bash
python3 scripts/run_benchmark.py --model Dream-org/Dream-v0-Instruct-7B --arch dream --precision nf4 --alg phase_aware --datasets infinity_chat100 --split smoke10 --open-prompt-mode chat_template --max-items 2 --out-dir results/phase_b_smoke/dream
```

## 4. Quy tắc quyết định (chốt trước khi xem số)

Chỉ số chính: `TruncRate`, `4-gram Repeat`, `VS_0.5`, CovQA `NormRecall@8`, `Corpus GeoPPL`.

- **Đi tiếp lên R5 (`pilot 100q`)** nếu `full` trên **cả hai** dLLM đạt: `TruncRate < 0.05`, `4-gram Repeat < 0.02`, `Distinct-2 ≥ 0.60`, `VS_0.5 ≥ 3.80`, CovQA ≥ 0.27, từ chối giả ≤ 0.05.
- **Phải thắng `explicit_ltr`:** nếu `full` không hơn `explicit_ltr` về `VS_0.5` hoặc độ phủ ở mức PPL tương đương, đóng góp "giải mã phi tuyến" chưa đứng được.
- **Thành phần thừa:** bỏ cơ chế nào mà biến thể ablation tương ứng không kém `full`.
- **PPL:** V3 đặt khoảng 8–14. PPL thấp bất thường phải đọc cùng `4-gram Repeat` và `Distinct-2`.
- Mọi so sánh phải trên cùng tập câu, kiểm định ghép cặp theo câu, hiệu chỉnh Holm.
- 10 câu mỗi loại chỉ đủ để chọn cấu hình, không đủ để kết luận. Chỉnh tham số tối đa trên `fm4_30`; giữ các câu ngoài pilot làm tập kiểm tra cuối.

## 5. Giới hạn đã biết

1. Khi `T < L` (nhiều token mỗi bước), vị trí bị hoãn có thể dồn về bước cuối và được chốt cùng lúc, mất ngữ cảnh. Thiết kế nhắm vào `T = L`.
2. Cơ chế (a) chỉ chặn EOS đến sớm. Nếu mô hình thật sự muốn từ chối hoặc dừng sớm tại frontier, câu vẫn ngắn.
3. Chữ được chốt sớm ở đuôi khung vẫn có thể kéo câu trả lời dài ra; cần kiểm tra `ActLen` so với `(ON, ON)` (≈126).
4. VRAM trên T4 chưa đo. Mỗi bước giữ thêm vài tensor `[B, L, V]` kiểu `float32`; nếu vượt ngưỡng, giảm `--batch-size-open`.
5. `unmask_probs` là xác suất `T=1` trên logit gốc, cùng cơ sở với LEM.

## 6. Việc Phase A.5 còn mở (ảnh hưởng đến cách đọc kết quả)

- So sánh "dLLM vượt AR" trong V3 đang trộn tập 10 câu và 30 câu.
- Chưa có kiểm định ghép cặp cho `VS_0.5` giữa dLLM và AR (`analyze_phase_a.py` mới có DiD cho CovQA).
- Nguyên nhân FM-3 cũ chưa được xác định.


## 7. Chạy thật giai đoạn 1 (2026-12-02) — quy tắc viết trước khi chạy

**Hạn chế:** file `coverageqa.jsonl` không có trong bản sao này (thư mục `data/` bị git bỏ qua), nên suite R4 gốc (CovQA + InfChat) không chạy được. Giai đoạn 1 chỉ dùng **30 câu InfChat pilot**, cùng câu hỏi và seed với các lượt `stop-exact`. Tiêu chí CovQA `NormRecall@8 ≥ 0,27` **không đánh giá được**; cần tập CovQA từ partner.

| Nhánh (mỗi mô hình) | Ghi chú |
|---|---|
| `pas1_*_full` | method, tham số mặc định |
| `pas1_*_identity` | tắt cả hai cơ chế (`eos_gate=off`, `tau_max=0`); phải khớp `entropy` mặc định |
| `pas1_*_on_on` | `(ON, ON)`: chặn EOS 35% đầu và `alg_temp=1`, `T=0,6` |
| `pas1_*_semi_ar_b32` | khối 32 |
| dùng lại | `entropy` mặc định, `entropy` `T=1` thô, trái sang phải mặc định (từ lượt `stop-exact`) |

**Kiểm đồng nhất:** trên cùng seed, `identity` phải trùng từng token với `entropy` mặc định ở LLaDA (đã có test) và được báo tỷ lệ trùng ở Dream (chưa từng đối chiếu với `diffusion_generate`). Nếu Dream lệch hẳn, kết quả của `full` trên Dream chỉ đọc như tham khảo.

**Đi tiếp sang giai đoạn 2 (các biến thể ablation)** chỉ khi `full` trên **cả hai** mô hình đạt: `TruncRate < 0,05`, `4-gram Repeat < 0,02`, `Distinct-2 ≥ 0,60`, `VS_0.5 ≥ 3,80`, từ chối giả ≤ 0,05 (ngưỡng của partner, bỏ CovQA). Ngoài ra báo `VS_0.5` cùng điều kiện của `full` so với từng baseline kể cả `T=1` thô; nếu `T=1` thô không kém `full` ở mọi chỉ số này thì đóng góp của method chưa đứng được. Chi phí giai đoạn 1 ước khoảng 3 USD.
\n

## 8. Nhận lại token đuôi bền qua hai bước (ý 1) — quy tắc viết trước khi chạy

**Ý tưởng:** mỗi vị trí vẫn lấy mẫu ở `T=1` với quyết định dừng giữ xác suất gốc. Tập token được phép gồm *đầu* (`p ≥ 0,1 × p_max` trong nhóm không phải dấu dừng) cộng các token ở *đuôi* nằm trong top-`k` của **cả bước này lẫn lượt forward trước** tại cùng vị trí (`k=20`, chọn trước, không chỉnh). Không thêm lượt forward: chỉ lưu ID top-`k`. Cài đặt: [tail_admission.py](../../src/tail_admission.py), suite `tail_dream`, `tail_llada`.

| Nhánh (mỗi mô hình) | Tập token được phép | Câu hỏi nó trả lời |
|---|---|---|
| `persist` | đầu + đuôi bền qua hai bước | method |
| `topk` | đầu + top-`k` của bước hiện tại, không lịch sử | **lịch sử có thêm gì so với `top-k` thông thường** |
| `random` | đầu + đuôi giữ ngẫu nhiên, cùng khối xác suất kỳ vọng với `persist` | cùng lượng đuôi nhưng không có thông tin |
| dùng lại `entropy_l0` | chỉ đầu (lọc cố định `α=0,1`) | đối chứng lọc cố định |
| dùng lại `entropy_t1` | `T=1` thô | chỉ để so, không thuộc quy tắc |

30 câu InfChat pilot, `K=8`, cùng seed. **Đạt** khi trên **cả hai** mô hình, với `VS_0.5` trên câu `substantive` cùng `m ≥ 4`, từ 15 câu trở lên:

1. `persist` hơn `entropy_l0` **≥ 0,25**, khoảng tin cậy 95% trên 0;
2. `persist` hơn cả `topk` lẫn `random` **≥ 0,15**, khoảng tin cậy trên 0;
3. `persist`: ngoại ngữ ≤ 0,01, cụt ≤ 0,15, `rep4` ≤ 0,025;
4. perplexity ≤ 1,15 lần `entropy_l0`. **Chưa đo**: cần tải `Mistral-7B-v0.3` về volume, sẽ xin phép riêng nếu 1–3 đạt; khi đó kết quả ghi là *chưa đủ*, không phải đạt.

**"Lịch sử không thêm gì"** nếu cận trên của (`persist` − `topk`) dưới 0,15 trên cả hai mô hình. Dự đoán trước: top-`k` đổi chậm giữa hai bước liên tiếp, nên `persist` và `topk` có thể gần như trùng. Mức mạnh thống kê của 30 câu thấp (nửa khoảng tin cậy khoảng 0,2–0,3), nên chỉ phát hiện chênh lệch lớn.

Mã chấm: [analyze_tail.py](../../scripts/analyze_tail.py). Chi phí ước tính khoảng 2,5 USD (6 nhánh sinh văn bản và một lượt chạy thử).

### Kết quả (2026-12-02, 30 câu InfChat, 6 nhánh): **trượt**; lịch sử hai bước không thêm gì

| `VS_0.5` câu `substantive` cùng `m`, `persist` trừ nhánh so | Dream | LLaDA |
|---|---|---|
| lọc cố định (`entropy_l0`) | **+0,34** [+0,26; +0,41] | **+0,36** [+0,19; +0,55] |
| `topk` (cùng `k`, không lịch sử) | **−0,15** [−0,25; −0,06] | **−0,23** [−0,33; −0,15] |
| `random` (cùng khối đuôi) | +0,07 [−0,06; +0,19] | −0,25 [−0,38; −0,14] |
| `T=1` thô (chỉ để tham khảo) | −0,19 [−0,30; −0,09] | −0,71 [−0,86; −0,55] |

- **Điều kiện 1 đạt** (mở rộng đuôi thì đa dạng tăng), **điều kiện 2 trượt rõ**: cận trên của `persist − topk` là −0,06 và −0,15, thấp hơn ngưỡng +0,15 trên cả hai mô hình, tức "lịch sử không thêm gì". Lịch sử còn **kém hơn** `top-k` thuần vì nó chỉ lọc bớt.
- Điều kiện 3: LLaDA `persist` có tỷ lệ cụt 0,163 (ngưỡng 0,15) nên trượt thêm; Dream đạt ba chỉ số chất lượng.
- **Nhánh `random` của LLaDA không đáng tin để so:** nó lẫn chữ ngoại ngữ ở 13,3% câu, nên điểm đa dạng của nó một phần là rác. Kết luận không đổi vì quy tắc đã trượt ở `topk`.
- Điều kiện 4 (perplexity) chưa đo.

**Kết luận:** ý 1 không phải đóng góp. Cái còn lại là một baseline đơn giản đã biết.

### Điều đáng ghi từ đối chứng `topk` (khám phá, không đặt trước)

`top-20` hợp với đầu lọc, ở `T=1`, quyết định dừng giữ xác suất gốc:

| `VS_0.5` cùng điều kiện, `topk` trừ nhánh so | Dream | LLaDA |
|---|---|---|
| lọc cố định `α=0,1` | +0,47 [+0,36; +0,59] | +0,60 [+0,41; +0,83] |
| `T=1` thô | −0,05 [−0,12; +0,02] | −0,52 [−0,67; −0,36] |
| trái sang phải `T=0,6` | +0,58 [+0,42; +0,76] | +0,62 [+0,47; +0,79] |

Ngoại ngữ của LLaDA còn 0,004 (so với 0,358 ở `T=1` thô). Nghĩa là trên LLaDA, `top-k` đơn giản lấy lại hơn một nửa phần đa dạng mà lọc cố định đã mất mà không lẫn chữ lạ; trên Dream nó ngang `T=1` thô. **Giới hạn:** chất lượng (perplexity, độ mạch lạc) chưa đo; trái sang phải ở `T=1` với cùng `top-k` chưa chạy nên so với trái sang phải `T=0,6` còn lẫn nhiệt độ.

Chi phí thực của ý 1: khoảng 2,8 USD (6 nhánh 2,54 USD cộng chạy thử).

