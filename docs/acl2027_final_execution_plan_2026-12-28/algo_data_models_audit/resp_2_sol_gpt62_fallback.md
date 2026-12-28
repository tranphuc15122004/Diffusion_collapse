## 1. Phiếu thuật toán — `UPGRADE-PROBE`

Xây `v2` như một **mechanism-derived intervention / proof-of-concept**. Câu hỏi là liệu đổi thứ tự commit tại một latent branch point có giữ được các nhánh đáp án hợp lệ hay không. `SCOUT v1` cố định vị trí 1 và từng làm xác suất một đáp án đúng thứ cấp giảm từ `7.06%` xuống `0.07%`. `List-only` gần ngang `Full` và nhanh hơn `6.6–7.2×`. Vì vậy, `v2` phải chứng minh giá trị của can thiệp khi giữ ngân sách giải mã tương đương.

`v2` có đúng ba thành phần.

1. **Ước lượng $\hat b$ phi-oracle.** Từ cùng một checkpoint sớm, lấy `8` preview draws với ngân sách cố định. Chuẩn hóa prefix theo quy tắc khóa trước, rồi chọn vị trí content token đầu tiên mà hai nhánh khác nhau đều xuất hiện ít nhất hai lần. Nếu thiếu tín hiệu, giữ schedule mặc định và ghi nhận abstention. Gold answers, verifier và nhãn $b$ chỉ dùng để chấm. Tính toàn bộ preview vào chi phí.
2. **Branch-before-context.** Ưu tiên commit $\hat b$ trước các vị trí hậu cảnh, template và EOS còn masked, giữ nguyên số vị trí được commit mỗi bước. Trên block-diffusion, chỉ đổi thứ tự trong active block. Arm đối chứng dùng chung checkpoint, preview draws và ngân sách, với lịch commit mặc định.
3. **Giữ trọng số sampling gốc.** Dùng posterior gốc tại lượt commit, không nhân $\exp(\beta s)$ hay thêm calibrated gate. Báo cáo riêng valid mass $M_t$ và $N_{\mathrm{eff},t}$ trên các nhánh hợp lệ để phân biệt mất đáp án đúng với tái phân bổ giữa những đáp án còn lại.

Giữ `SCOUT v1` và `List-only` chạy song song sau `#0` làm ablation ngoài. Đối chứng cùng preview và ngân sách là ablation trực tiếp của schedule. **`0` grid-search trên 122 config, `0` nhìn `EGI` để chọn bất kỳ thành phần hay ngưỡng nào.** Khóa cấu hình, seed, preprocessing và tiêu chí trên dev riêng trước khi mở dữ liệu đánh giá. Chạy `EGI-16` cho fair table với kết quả niêm phong đến khi khóa cấu hình. Giữ `Prompt-5`, `Det`, `REFT` và công bố cả số draws lẫn chi phí end-to-end.

**`PASS`** nếu trên từng full-canvas Instruct, `#2` cho thấy `v2` tăng geometric mean của $N_{\mathrm{eff},t}$ ít nhất `10%` so với đối chứng cùng ngân sách, với paired `95% CI` của hiệu ứng nằm trên `0`. Trên `#4`, cận dưới paired `95% CI` của chênh lệch tỷ lệ câu có ít nhất một đáp án đúng so với `List-only` phải đạt `−2 pp` trở lên. NFE end-to-end phải nằm trong `1.05×` đối chứng schedule. **`ABORT`** nếu trượt bất kỳ cổng nào. Giữ kết quả âm và phân tích cơ chế, dừng đầu tư thêm vào `v2`. Bootstrap theo câu, không theo draw.

## 2. Ma trận dữ liệu cuối cùng

| Dataset | Quyết định | Vai trò |
|---|---|---|
| `CoverageQA (95)` | **GIỮ, chạy lại phần bị ảnh hưởng** | Vá alias ở `#0`, dùng cho `#1 Fair Table` và đối chứng $b=1$. Báo cáo riêng nhóm `47/95` overlap cao với dev. `87/88` câu multi-answer có $b=1$, nên tập này chỉ cho bằng chứng hạn chế về latent branch alignment. |
| `QAMPARI (500 + 86)` | **GIỮ, giới hạn rerun** | `500` simple cho kết quả dưới knowledge floor thấp, chỉ bù ô thiếu để so sánh công bằng. `86` shared-opening đưa Appendix kèm số cặp đủ hits và CI. Số cặp đủ hits hiện là `14/166` và `30/166`. |
| `popqa_stratified` | **CẮT khỏi lịch chạy** | Ưu tiên tài nguyên cho các tập trực tiếp nhận diện $b>1$ và backward suppression. |
| `Claude-63` | **GIỮ kết quả hiện có** | Công bố chênh lệch âm so với `EGI` trên cả hai model cùng CI. Chấm lại từ outputs nếu có và evaluator thay đổi. Loại khỏi tuning. |
| `Infinity-Chat` | **GIỮ `IC-C (Hybrid)`** | Tối đa hai câu *Boundary Condition* ở Main, một bảng Appendix có distance, self-check, prefix/full và format. `0h` GPU mới. |
| `#3 Natural Shared-Prefix` | **CHẠY THÊM, `N≥80`** | Cặp đáp án có shared prefix tự nhiên, không ép prefix, không LLM-gen. Chú giải $b$ độc lập rồi ánh xạ sang tokenizer từng model. Báo cáo toàn tập và lát knowledge floor xác định bằng baseline độc lập, khóa trước. |
| `#4 Clean Held-Out` | **CHẠY THÊM, `N≥150`** | Kiểm tra trùng và gần trùng với dev theo câu hỏi và nguồn, tách khỏi `#3`. Khóa tập và cấu hình trước khi mở kết quả, báo cáo riêng lát $b>1$. |
| `#5b` | **CHẠY THÊM, Countdown / Game-of-24 đa nghiệm** | Dùng solver xác định để đếm nghiệm và chấm biểu thức. Giữ cả trường hợp phân kỳ tại content token đầu và trường hợp các nghiệm tự nhiên chia sẻ content prefix. |

**Phiếu `#5b` duy nhất là Countdown / Game-of-24 đa nghiệm.** Dùng biến thể bốn số, độ dài đầu ra ngắn, có thể đo độ khó trên dev của LLaDA và Dream. Verifier dùng số học chính xác, kiểm tra mỗi toán hạng được dùng đúng số lần và chuẩn hóa cây biểu thức để các hoán vị giao hoán không thổi phồng số nhánh. Đo $b$ trên content tokens của nghiệm, bỏ dấu ngoặc mở và boilerplate khỏi phép đếm prefix. Với reviewer ACL, phép thử này giúp loại hai giải thích thay thế cụ thể là lỗi alias và khác biệt về kiến thức thực thể. `Constrained Path/Graph` với `12–32` actions dễ lẫn lỗi lập kế hoạch dài hạn. `Short Multi-Solution SQL / Python` đòi hỏi thêm kiểm soát schema, test coverage và tương đương ngữ nghĩa trước khi đếm nghiệm đáng tin cậy.

**Có cần thêm benchmark ngoài bảng? KHÔNG.**

## 3. Ma trận `Model × Nhóm Thực Nghiệm`

`✓ (4.0)` chạy cho `Clear 4.0`. `★ (4.5)` bổ sung khi qua cổng cơ chế và còn ngân sách. `✗ (BỎ)` loại khỏi lịch.

| Model | `#0/#1 Fair Table` | `#2 Timing + Backward Suppression` | `#3 Natural Crossover` | `#4 Held-Out` | `#5b Verifier Task` |
|---|---|---|---|---|---|
| `LLaDA-8B-Instruct` | ✓ (4.0) | ✓ (4.0) | ✓ (4.0) | ✓ (4.0) | ✓ (4.0) |
| `LLaDA-8B-Base` | ✗ (BỎ) | ★ (4.5) | ✗ (BỎ) | ✗ (BỎ) | ✗ (BỎ) |
| `Dream-v0-Instruct-7B` | ✓ (4.0) | ✓ (4.0) | ✓ (4.0) | ✓ (4.0) | ✓ (4.0) |
| `Dream-v0-Base-7B` | ✗ (BỎ) | ★ (4.5) | ✗ (BỎ) | ✗ (BỎ) | ✗ (BỎ) |
| `LLaDA2.0-mini` | ✗ (BỎ) | ✓ (4.0) | ★ (4.5) | ✗ (BỎ) | ✗ (BỎ) |
| `SDAR-8B-Chat-b32` | ✗ (BỎ) | ★ (4.5) | ✗ (BỎ) | ✗ (BỎ) | ✗ (BỎ) |
| `Qwen2.5-7B-Instruct` | ✗ (BỎ) | ✓ (4.0) | ★ (4.5) | ✗ (BỎ) | ✗ (BỎ) |
| `Qwen2.5-7B` Base | ✗ (BỎ) | ★ (4.5) | ✗ (BỎ) | ✗ (BỎ) | ✗ (BỎ) |
| `Llama-3.1-8B-Instruct` | ✗ (BỎ) | ✓ (4.0) | ★ (4.5) | ✗ (BỎ) | ✗ (BỎ) |
| `Llama-3.1-8B` Base | ✗ (BỎ) | ★ (4.5) | ✗ (BỎ) | ✗ (BỎ) | ✗ (BỎ) |

Ở `#2`, đánh giá full-canvas tại cùng tiến độ $t^*$ khi $b$ còn masked ở cả hai arm. Đổi thời điểm commit cùng nội dung hậu cảnh lấy từ checkpoint chung, khớp số commit bằng vị trí placebo, rồi đo $M_t$, $H_t$ và collision $C_t$. Với block-diffusion, kiểm tra suppression **intra-block** và kiểm tra logits tại $b$ bất biến với hậu cảnh trong block tương lai chưa được cấp vào model. Với causal AR, so logits bước $b$ dưới cùng prefix và hai suffix tương lai chưa được cấp. Đây là negative control cho **đường tác động ngược**, kể cả khi AR cũng có điểm phân kỳ tự nhiên tại $b>1$.

Ưu tiên `LLaDA2.0-mini` cho phép thử biên block. Pilot 20 câu dev cho `Acc 78.1→81.3%` khi random order, đủ để ưu tiên chạy, chưa xác nhận cơ chế. `SDAR` là phép lặp độc lập ở `b=32`, dùng venv riêng với `transformers==4.52.4`. Các cặp Base ở `#2` cho biết kết quả có lặp lại ngoài checkpoint Instruct hay không.

**Có cần tải thêm `LLaDA-1.5`, `MMaDA`, `DiffuCoder` hay dLLM mở khác? KHÔNG.**

## 4. Wall-clock và lịch đúng ba batch

| Mốc | Tổng giờ B200 | Wall-clock lý tưởng trên `2× B200` | Dự trù wall-clock GPU | Ngày công kỹ thuật / dữ liệu / phân tích và viết |
|---|---:|---:|---:|---:|
| `Clear 4.0` | `37–88h` | `18.5–44h` | `22–51h` | `2–3 / 3–4 / 2–3` → **`7–10`** |
| `Strong 4.5` | `66.5–124h` | `33.25–62h` | `39–72h` | `3–4 / 4–6 / 4–6` → **`11–16`** |

Tôi dùng tổng giờ B200 trong dossier làm trần lập lịch, cộng `15%` dự phòng cho mất cân bằng và rerun ngắn, rồi làm tròn lên. Ngày công là ước lượng lập kế hoạch. Cho `3090` chạy verifier, rescoring và AR controls theo hàng đợi riêng. Dự trù `4–10h` local cho `Clear`, `8–16h` lũy kế cho `Strong`, chồng với các lượt B200. Xác nhận throughput bằng smoke run đầu tiên sau `#0`.

1. **Batch 1 — `#0 → #1` và pilot khóa.** Hoàn tất `#0` trước mọi run mới, gồm alias, chunking, latency, `top-p=0.95` và đồng bộ bảng, hình. GPU 0 chạy fair table và pilot dev LLaDA. GPU 1 làm tương ứng với Dream. `3090` kiểm verifier Countdown. **`GO`** khi `#0` qua kiểm tra, run tái lập được, cấu hình đã khóa, $\hat b$ nằm trong `±1` content token trên ít nhất `60%` toàn bộ câu dev có $b>1` trên từng model, tính abstention là miss. `#5b` cần ít nhất `25%` câu dev có nghiệm hợp lệ trong `8` draws trên từng model. Trượt cổng nào thì dừng nhánh tương ứng.
2. **Batch 2 — `#2 → #3`.** GPU 0 chạy LLaDA rồi các shard intra-block của `LLaDA2.0-mini`. GPU 1 chạy Dream rồi nhận các shard block còn lại. `3090` chạy hai AR Instruct controls. **`GO`** sang Batch 3 khi cả hai full-canvas đạt cổng `#2` và `#3` cho thấy hiệu ứng dịch theo $b$ thay vì bám vị trí 1. Nếu trượt, dừng mở rộng `v2` và các ô `★`. Giữ `#4/#5b` cho các câu hỏi cơ chế độc lập còn kiểm định được.
3. **Batch 3 — khóa kết quả `#4 → #5b`, sau đó mới chạy ô `★`.** GPU 0 chạy held-out và verifier task của LLaDA. GPU 1 chạy tương ứng với Dream. Sau khi khóa các ô `✓`, GPU 0 chạy `SDAR` trong venv riêng và LLaDA Base. GPU 1 chạy Dream Base và `LLaDA2.0-mini` trên `#3`. `3090` hoàn tất AR Base và crossover AR. **`STOP`** mở rộng khi vượt trần GPU hoặc `v2` trượt cổng `#4`.

**Dời chu kỳ.** Dùng `2× B200` để hoàn thành `Clear 4.0` trước và chỉ mở rộng lên `Strong 4.5` khi các phép thử cơ chế qua cổng. Với hạn `2027-01-04 23:59 AoE`, đường găng là vá evaluator, dựng và khóa `#3/#4/#5b`, rồi kiểm tra kết quả trước khi viết. Hai B200 rút thời gian chạy model, còn chuỗi công việc đó đã cần `7–10` ngày công ngay ở mốc `Clear 4.0`.