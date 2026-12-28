# Vòng 2 — Claude Opus 5.5: Tranh biện chéo & Phiếu chốt

## 1. Những điểm khóa cứng ngay (không bàn lại)

- **Option A (Mechanistic Analysis-First)**, nộp ARR **`2027-01-04 AoE`**, chọn ô Main. Findings là mức sàn tự nhiên, không chủ động hạ mục tiêu.
- **Xóa toàn bộ claim superiority/SOTA/Pareto** của `SCOUT`. Giữ tên `SCOUT` nhưng chỉ ở vai trò *operational probe*, xếp đóng góp thứ 3.
- **Cắt khỏi main và cấm chạy thêm:** `Infinity-Chat`/SVP/self-check/LLM-judge, `Eq.(5)`, ghost `M3`/`LFstart2`, grid `122` configs, tuning `β`/temperature/top-p, bộ tự định vị `b̂`, block-diffusion, `EGI-32/64`, MDLM thứ 3, task mới.
- **Sửa vệ sinh bắt buộc:** alias `106/3,150`, `rank_chunk_size=1`, latency lệch `3×`, ref `ICLR 2027 To appear`, ẩn danh `momo4382`. Main **≤8 trang, ≤5–6 hình**.
- Áp **`top-p=0.95` đồng loạt cho mọi baseline**. `EGI-16`, `Prompt-5`, `List-only` nằm trong bảng chính.

## 2. Phản biện và Veto

**(a) AR baseline: CHẠY, nhưng chỉ 1 model. Veto bản 2 model của Neon, bác lệnh cấm của Astra.**
- **Bác Astra:** cả 3 reviewer đều hỏi *"tại sao phải dùng diffusion?"*. Bỏ claim diffusion-exclusive không trả lời được câu đó: reviewer sẽ hỏi lại *"vậy phát hiện này nói gì riêng về MDLM?"*. Với bài phân tích, kết quả AR ra chiều nào cũng là một finding, nên chạy không có rủi ro thua.
- **Veto Neon:** cặp `Llama-3-8B` thứ hai không mua thêm được kết luận nào. Chỉ cần `Qwen2.5-7B-Instruct`, vì đó là model cha AR của `Dream-7B`. Đây là phép so sánh sạch nhất có thể (cùng tokenizer, cùng pretraining).
- **Phạm vi:** `Det` + sampling `K=8` + `List-only`-style, chạy trên CoverageQA và tập ở #3. Chạy **≤4h trên 3090/A4000, không chiếm B200**. **Cấm `AR+SCOUT`.** Đến `31/12` mà chưa có số thì cắt luôn, không gia hạn.

**(b) `Eq.(3)`: chọn cách của Astra. Giữ đúng heuristic đang chạy, xóa claim Bayes.**
- **Tôi rút đề xuất của mình (sửa thành `σ(s(v))`).** Đổi công thức là đổi thuật toán, khi đó mọi số `SCOUT` phải chạy lại. Đây đúng là kiểu "vá đẻ lỗi" mà Vòng 2 đã mắc.
- **Veto Neon (xóa hẳn):** xóa công thức thì method không còn mô tả được nữa, Reproducibility vốn đang `2.5` sẽ tụt thêm. Cách làm: ghi đúng công thức đang chạy, gọi là *heuristic*, kèm 1 câu nêu nó không phải posterior Bayes.

**(c) Tập held-out: veto việc xây mới 150–200 câu có kiểm chứng tay (Astra #3, Neon E4).**
- Trong 7 ngày, với 1 người kiểm tay, 150–200 câu đa đáp án mới gần như chắc chắn tạo ra một lỗi alias/scorer mới, đúng loại lỗi `106/3,150` đang phải sửa. Ngoài ra còn ăn mất ngân sách viết lại bài.
- **Chốt:** gộp `Claude E3` và `Neon E3` thành **N=80 câu prefix-free rút từ pool có sẵn** (PopQA/QAMPARI loại phần sàn, thêm CoverageQA non-overlap). Lọc tự động: không có tiền tố bắt buộc trong prompt, alias round-trip đạt `100%`, `0%` trùng template. Sàn cứng là **≥40 câu/tokenizer** sau lọc. Kiểm tay đúng **20 câu** để đo lỗi scorer. Danh sách câu được khóa và hash **trước** khi chạy.
- Cách này vẫn trả lời được Kill-Shot adaptive reuse, vì tập con này không dùng để chọn cấu hình.

**(d) Kết quả âm: để trong main text, gọn. Veto đề xuất đẩy hết xuống Appendix của Neon.**
- Tính trung thực là điểm mạnh duy nhất cả 3 reviewer cùng công nhận. Giấu `63-Claude`/`QAMPARI-500` xuống Appendix sẽ bị đọc thành *burying evidence*.
- Phân bổ: `EGI-16`/`Prompt-5`/`List-only` nằm trong **bảng chính**. `63-Claude` và `QAMPARI-500` mỗi cái **1 câu có số liệu** trong Limitations ở main, bảng chi tiết để Appendix.

**(e) Kỳ vọng: giữ lập trường của tôi, ARR `3.0–3.5`.**
- **Bác ngưỡng `≥3.8–4.0` của Neon.** Từ `2.5` lên `4.0` trong 7 ngày sau khi đổi bản sắc thì chưa có tiền lệ. Dùng ngưỡng đó làm mục tiêu chính là lý do để đẻ thêm thí nghiệm, tức là vòng lặp quay lại.
- Astra cũng đã nói *"không đạt Clear Accept"*, nên đây thực chất là 2/3 đồng thuận.

## 3. Nhượng bộ

1. **Cho Astra về `Eq.(3)`:** rút đề xuất sửa thành Bayes như đã nêu ở (b).
2. **Cho Astra về chuẩn thống kê:** chấp nhận khóa trước ngưỡng `D(1)−D(2) ≥ 0.10`, paired bootstrap, Holm. Thắt PASS của E2: **cùng dấu trên cả 2 model** và CI dưới `>0` trên ít nhất 1 model. Không chấp nhận "1 model đạt là đủ".
3. **Cho Neon về `β`:** rút ý "chọn `β` bằng tiêu chí nội tại", vì đó vẫn là tuning trá hình. Dùng `β` mặc định cố định và ghi công khai. Bảng Pareto công bằng (E5 cũ của tôi) gộp vào bước sửa bug, không còn là thí nghiệm riêng.
4. **Cho Astra về AR:** AR **không phải** gate nộp bài. Nếu thất bại kỹ thuật thì cắt, bài vẫn nộp.

## 4. Phiếu chốt cuối cùng (FINAL BINDING VOTE)

**Bản sắc bài báo:** *Trong MDLM, tập đáp án bị chốt tại lần commit token nội dung đầu tiên; bài này định vị, can thiệp nhân quả, và lượng hóa hệ quả thực dụng (`List-only`/`SCOUT` là probe, không phải decoder).*

**Kỳ vọng và lịch nộp:**
- Kỳ vọng: ARR `3.0–3.5`, Findings chắc, Main có cơ hội.
- `28–29/12`: sửa bug, khóa protocol và hash tập #3.
- `29–31/12`: chạy #1–#4.
- **`31/12 18:00`: checkpoint STOP.**
- `01–02/01`: viết lại bài, cấm mở scope.
- `03/01`: Verification Gate.
- `04/01 AoE`: nộp.

**Danh sách chốt (HARD CAP):**

| # | Hạng mục | GPU | PASS / STOP |
|---|---|---|---|
| **#0** (sửa bug, **0 thí nghiệm mới**) | Alias `3,150/3,150`; `rank_chunk_size`; latency một nguồn; chạy lại các bảng bị ảnh hưởng với top-p đồng loạt và `β` cố định; ghi lại `Eq.(3)` là heuristic; xóa ghost; sửa refs/ẩn danh | `4–6h` B200 | **PASS:** 0 collision, text–table lệch ≤5%. **STOP Main:** kết luận §4 đổi dấu, khi đó hạ xuống Findings và viết lại đúng mức |
| **#1** | First-token intervention: `D(1)` vs `D(2)` ở nhóm `b=1`, schedule và RNG ghép cặp, `K=8` | `6–10h` B200 | **PASS:** `D(1)−D(2) ≥ 0.10`, CI dưới `>0`, cùng dấu 2 model. **STOP:** CI chứa 0 cả 2 model, xóa claim first-token đặc biệt |
| **#2** | Timing causal sạch: `hidden` khóa schedule, `rewritten` dùng ≥3 seed mới, thêm arm `k=1` token/bước | `10–14h` B200 | **PASS:** như #1. **PIVOT:** chỉ LLaDA đạt thì claim là "LLaDA-specific". **STOP:** xóa timing khỏi đóng góp chính |
| **#3** | Prefix-free natural branch: N=80 câu từ pool có sẵn (sàn ≥40/tokenizer), can thiệp tại `1`, `b`, `>b` | `6–8h` B200 | **PASS:** tái lập #1 và `D(b)−D(1)` có CI `>0` ở nhóm `b≥2`. **PIVOT:** chỉ giữ claim pos-1. **STOP Main:** không tái lập được first-token effect |
| **#4** | AR control: `Qwen2.5-7B-Instruct`, Det/sampling/`List-only`-style trên CoverageQA và tập #3 | `≤4h` 3090 | **PASS:** có số collapse AR vs Dream (kết quả chiều nào cũng hợp lệ). **Cắt** nếu đến `31/12` chưa có số |

Tổng: `26–38h` B200 cộng `≤4h` 3090.

**Danh sách đỏ (cắt bỏ, cấm làm thêm):**
- Tập held-out mới 150–200 câu kiểm tay; cặp AR thứ hai; `AR+SCOUT`
- Đổi `Eq.(3)` sang Bayes; tuning `β`/T/top-p; cấu hình thứ 123
- `EGI-32/64`, latency sweep, tối ưu kernel
- `Infinity-Chat`, `Eq.(5)`, LLM-judge, Fork-First/Replay trong main
- `b̂` tự định vị, MDLM thứ 3, dataset/task mới, figure/ref "cho đủ"
- Mọi claim SOTA, Pareto, "universal decoder"

**Quy tắc chống luẩn quẩn (Stop-Loop Rule):**
1. Chỉ chạy đúng #0 → #4. Kết quả nào cũng được ghi theo nhánh PASS/PIVOT/STOP đã khóa trước, **không chạy lại để "cứu" số**.
2. Sau `02/01`, scope thí nghiệm bị **đóng băng**.
3. Ngày `03/01` chạy **đúng 1 lượt Verification Gate**, chỉ kiểm tra vệ sinh: script grep chéo số text–table–figure, 0 ghost baseline, refs/ẩn danh sạch, ≤8 trang, tái sinh bảng chính từ raw predictions, và 1 người đọc nguội tóm đúng luận điểm trong ≤2 câu.
4. Gate phát hiện lỗi thì **sửa chữ/số, không thêm thí nghiệm**.
5. Qua gate thì **nộp**. Không có ngoại lệ "thêm một thí nghiệm nữa", không mở thêm vòng phản biện trước ngày `04/01`.
