# Phán Quyết Thiết Kế Thực Nghiệm (`2× B200`) — Senior Area Chair (`Neon`)

*Cơ sở thẩm định duy nhất: [dossier_algo_data_models.md](./dossier_algo_data_models.md).*

---

## 1. Nâng Cấp Thuật Toán `v2` Dựa Trên Core Insight Mới

**Phiếu chốt dứt khoát: `UPGRADE-PROBE`.**

- **Loại `KEEP-V1-FROZEN`:** `SCOUT v1` đóng cứng vị trí `1` (trùng giả định với `REFT`, sụp ngay khi $b>1$), bỏ qua hoàn toàn trụ **Bidirectional Late-Context Backward Suppression `(b, t*)`**, để `Eq. (3)` `exp(β s)` bóp chết đáp án thứ cấp (`Tesla 7.06% → 0.07%`), và `List-only` ngang `Full` (`64.08/1.85` vs `63.50/1.87`). Nếu bài chẩn đoán hai cơ chế đặc thù MDLM ở §3–4 rồi chỉ đem một heuristic vị trí 1 ra đánh giá ở §5, reviewer sẽ bắn ngay lỗi *disconnect between mechanism and method*.
- **Loại `FULL-DECODER-V2`:** Bán `v2` như SOTA universal decoder để đua trực diện với `Prompt-5` (`2.42/2.36`) hay `EGI-16` ở mọi benchmark sẽ kích hoạt làn sóng phản biện về *unfair compute/prompt baselines*, làm loãng đóng góp cơ chế mới, và tự đẩy bài về lại vết xe đổ over-engineering của `v1`.

### Đúng 3 thành phần tối giản của `v2` (suy thẳng từ cơ chế)
1. **Non-Oracle Branch-Point Estimator ($\hat{b}$):** Thay vị trí cố định `1` bằng vị trí masked nội dung đầu tiên vượt ngưỡng phân kỳ sớm $\hat{b} = \min\{j \ge 1 : H(p_j^{(t)}) \ge \tau_H,\; j \notin \text{EOS/pad}\}$ (hoặc $N_{\mathrm{eff},j}^{(t)} = \exp(H_j^{(t)}) \ge \tau_N$). Vận hành trực tiếp **Trụ 1**, xử lý thống nhất cả $b=1$ và $b>1$ (so với oracle $b$ trong phần phân tích để định lượng sai số phát hiện).
2. **Branch-First / Late-Context Deferral Schedule (`0` extra NFE):** Khi $\hat{b}$ chưa được unmask, khóa cứng việc commit mọi vị trí hậu cảnh $j > \hat{b}$ (đặc biệt `<EOS>`, padding, dấu câu/hậu tố template) cho tới bước $t \ge t_{\hat{b}}$. Vận hành trực tiếp **Trụ 2** bằng ràng buộc lịch unmask thuần túy, không thêm forward pass. Trên Block-Diffusion, luật này tự nhiên chỉ tác động *nội block* chứa $\hat{b}$.
3. **Bounded Calibrated Bayes Gating:** Tại bước sample $\hat{b}$, thay thế `exp(β s)` không chặn bằng cổng Bayes hiệu chuẩn có chặn dưới $\tilde{p}_v \propto p_v \cdot \big[\epsilon + (1-\epsilon)\,\sigma((s_v - \tau)/T)\big]$ (với $\tau, T$ hiệu chuẩn 1 lần bằng NLL/ECE trên dev sạch) nhằm bảo vệ sàn accuracy mà không xóa sổ các đáp án hợp lệ thứ cấp. Luôn chạy ablation cộng dồn 3 nấc: `(1)+(2)` (`0` extra NFE) → `(1)+(2)+(3)`.

### Định vị so với `SCOUT v1` & Quy tắc chống overfit
- **Định vị:** `v2` được đóng khung chặt là **mechanism-derived causal intervention / proof-of-concept** chứng minh tháo gỡ đúng `(b, t*)` khôi phục đa dạng mà không đánh đổi tri thức. **CÓ chạy song song và giữ `SCOUT v1` (+ `List-only`) làm đối chứng ablation có kiểm soát** trên `#0/#1`, `#3`, `#4` — đặt `v1` đúng bản chất là *Position-1 baseline* (cùng họ điểm cố định với `REFT`) để đối chiếu trực tiếp cú nhảy cơ chế khi chuyển từ `pos=1` sang $\hat{b}$ + chống nén ngược.
- **Quy tắc chống overfit (cứng):**
  - **`0` grid-search 122 config:** tối đa `≤3` tham số vật lý ($\tau_H$, và cặp hiệu chuẩn $\tau, T$ fit 1 lần trên `≤50` câu dev sạch).
  - **`0` nhìn `EGI` hay test:** xóa hoàn toàn kiểu chọn `β` theo `EGI` (`tables/grid.tex:35`); hash và khóa cứng `config_lock.json` trước khi đụng `#3`, `#4`, `#5b`.
  - **Matched budget:** mọi so sánh `v2` với `EGI`, `Det`, `Temp`, `v1` phải cùng số draw $K$ và báo cáo đủ NFE/latency; `Prompt-5` tách riêng thành *multi-answer elicitation baseline*, không trộn vào *single-response decoding*.

### Tiêu chí `PASS / ABORT` dạng số
- **`PASS` (đưa `v2` vào Main như Mechanism-Derived Intervention):**
  1. Trên **`#3` ($b>1$):** `(1)+(2)` không oracle tăng distinct valid answers trên tập có `≥1` hit thêm **$\ge +15\%$ tương đối** (hoặc $\ge +0.20$ đáp án, 95% bootstrap CI `> 0`) so với confidence unmasking chuẩn, **thắng `v1` ($b=1$) với CI `> 0`**, và triệt tiêu **$\ge 40\%$** độ tụt entropy do backward suppression ($\Delta H_{t^*}$).
  2. Trên **`#4` Held-Out (`0%` overlap):** ngang hoặc thắng `EGI` ở matched $K$ (95% CI hiệu `v2 − EGI` có cận dưới $\ge -0.05$ đáp án), Accuracy tụt **$\le 1.5\text{ pp}$**, và bảo toàn xác suất đáp án thứ cấp $\ge 0.5\times$ pre-gate (chấm dứt lỗi `Tesla 7.06% → 0.07%`).
  3. Trên **`#5b`:** tăng unique verified solutions@K **$\ge +10\%$ tương đối** (95% CI `> 0`), validity@1 tụt **$\le 2.0\text{ pp}$**.
- **`ABORT`:**
  - Nếu Component 3 không vượt `(1)+(2)` quá `+0.05` đáp án hoặc làm tụt Accuracy `> 2.0 pp` → **ABORT Component 3 ngay tại Gate 1**, giữ `v2` thuần là lịch không tham số `(\hat{b} + Branch-First)`.
  - Nếu ngay cả `(1)+(2)` cũng có CI cắt `0` trên `#3` và `#4` ở cả `LLaDA` lẫn `Dream` → **ABORT câu chuyện thuật toán**, khóa bài ở dạng *pure mechanistic & diagnostic analysis*.

---

## 2. Chốt Ma Trận Tập Dữ Liệu Cuối Cùng

| Tập dữ liệu | Quyết định | Vai trò & Quy tắc thực thi |
| :--- | :--- | :--- |
| **`CoverageQA (95)`** | **GIỮ (Vá `#0` + Hạ cấp)** | Vá bug `106/3,150` alias (`40/95` câu), chạy lại `#0/#1` Fair Table. Đóng vai **mốc đối chứng lịch sử & chế độ $b=1$** (`87/88` câu); bắt buộc báo cáo tách `Clean-48` vs `Overlap-47` ở bảng phụ/chú thích. Không dùng làm bằng chứng khái quát hóa chính. |
| **`QAMPARI (500 + 86)`** | **GIỮ `500` (Phụ) / CẮT `86` khỏi Main** | `500` simple giữ ở **Appendix / Stress-test low-knowledge-floor** (thêm `LLaDA2.0-mini` ở `4.5` để chứng minh tác động của sàn tri thức). `86` shared-opening (`14/166` & `30/166` cặp đủ hits, CI chứa `0`) **CẮT khỏi claim chính**, chỉ giữ 1 dòng giải thích lý do cần dựng `#3`. |
| **`popqa_stratified`** | **CẮT BỎ** | Chủ yếu single-answer/long-tail, không phục vụ $b>1$ hay backward suppression; chạy thêm chỉ đốt giờ B200 và làm loãng bài. *(Cắt luôn `short_answer_suite` / `short_test_30`.)* |
| **`Claude-63`** | **GIỮ (Chạy lại công bằng)** | Đã lộ kết quả âm của `v1` (`−0.41` LLaDA, `−0.16` Dream) nên **cấm giấu**. Chạy lại `v2` trên `63` câu (tốn vài phút B200) làm **historical held-out check** chứng minh `v2` vá được điểm yếu của `v1`; đặt ở bảng đối chứng phụ (không thay `#4`). |
| **`Infinity-Chat`** | **GIỮ (`IC-C Hybrid`, `0h` GPU)** | Đã khóa `3–0`: `≤2` câu *Boundary Condition* ở Main + `1` bảng minh bạch đầy đủ ở Appendix. Tuyệt đối **`0h` GPU mới**. |
| **`#3` Natural Shared-Prefix** | **CHẠY THÊM (Trụ Main #1)** | Dựng mới `N = 80–100` câu (`0` ép prefix, `0` LLM-gen câu hỏi), lọc trước độ phổ biến thực thể để bảo đảm `≥50–60%` prompts có `≥2` hits trên cả LLaDA và Dream. Trận đánh trực tiếp cho $b>1$ và `(b, t*)`. |
| **`#4` Clean Held-Out (`N≥150`)** | **CHẠY THÊM (Trụ Main #2)** | Dựng mới `N = 150–200`, **`0%` overlap** thực thể/template với dev và `Claude-63`, cân bằng ~50% $b=1$ / ~50% $b>1$, gold set đa đáp án đã kiểm định. Khóa config trước khi chạy 1 lần duy nhất; thay `CoverageQA` làm bảng khái quát hóa chính. |
| **`#5b` Verifier Task** | **CHẠY THÊM (Trụ Main #3)** | `N = 100–150`, thay slot Main của `Infinity-Chat`, chứng minh hiệu ứng đa token phi-factoid với verifier xác định 100%. |

### Bỏ phiếu `#5b`: Chọn ĐÚNG 1 ứng viên — **`Constrained Path/Graph` (Multi-Route Symbolic DAG)**
*Quy cách cụ thể:* Đồ thị có hướng nhỏ `8–12` đỉnh kèm danh sách kề tường minh, có `2–4` đường đi ngắn nhất hợp lệ từ `S` đến `G`, **siết độ dài về `4–8` bước (`~12–24` tokens)** (tránh mê cung lưới 2D dài 32 bước dễ làm model 8B sai tọa độ), trong đó cấu trúc đồ thị tự nhiên có một nhánh chung `1–3` bước trước ngã rẽ $b$.

- **Vì sao `Constrained Path/Graph` thắng áp đảo:**
  1. **Vừa tầm năng lực LLaDA/Dream:** Không phụ thuộc tri thức thế giới (triệt tiêu hoàn toàn bẫy knowledge floor kiểu QAMPARI); ở `4–8` bước trên đồ thị tường minh, validity@1 của model 7–8B ổn định ở `70–95%`.
  2. **Tự nhiên có `b > 1` và kiểm soát nhân quả được $b$:** Điểm phân nhánh $b$ là ngã rẽ vật lý của đồ thị — tự nhiên không ép prompt, và cho phép quét độ sâu $b \in \{1,2,3,4\}$.
  3. **Biểu hiện sách giáo khoa của Backward Suppression:** Đích `G` và `<EOS>` nằm ở cuối canvas nên Full-Canvas MDLM rất hay unmask `... → u_k → G` *trước*, nén ngược trực tiếp lựa chọn tại ngã rẽ $b$ — đồng thời trên Block-Diffusion cho phép kiểm chứng ranh giới *trong block vs qua block*, còn AR chỉ đi xuôi `S → b → G` (`0` backward suppression).
  4. **Verifier & tính khác biệt sạch 100%:** Kiểm tra cạnh hợp lệ bằng 10 dòng code; hai lộ trình khác nhau khi và chỉ khi chuỗi đỉnh khác nhau (`0%` nhiễu tương đương cú pháp), và khớp truyền thống benchmark *path-finding / planning* nổi tiếng ở cộng đồng ACL/ICML về điểm yếu giải mã nhân quả vs hai chiều.
- **Vì sao loại 2 ứng viên còn lại:**
  - *Countdown / Game-of-24 đa nghiệm:* Không có CoT dài, độ chính xác của `LLaDA-8B`/`Dream-7B` trên bài 4 số rất thấp (lặp lại bẫy floor của QAMPARI); nhánh rẽ thường rơi ngay token `1` ($b=1$) và tính giao hoán/kết hợp (`a+b` vs `b+a`) gây nhiễu định nghĩa "nghiệm khác biệt".
  - *Short Multi-Solution SQL / Python:* Thảm họa chuẩn hóa tương đương ngữ nghĩa (đổi tên biến/alias giả làm đa dạng), lỗi cú pháp khi unmask ngẫu nhiên trên model 8B lặp lại confound định dạng của `Infinity-Chat`, và có quá nhiều điểm rẽ đan xen khiến khó bóc tách `(b, t*)`.

**Có cần thêm bất kỳ benchmark nào nữa ngoài bảng trên không?** — **`KHÔNG.`** Bộ trên đã phủ kín 6 trục phản biện (đối chứng lịch sử $b=1$, tự nhiên $b>1$, held-out sạch `0%` overlap, đa token phi-factoid, sàn tri thức thấp, biên open-ended `IC-C`). Thêm nữa chỉ loãng bài và tăng rủi ro bug.

---

## 3. Hệ Model dLLM Ngoài `LLaDA-8B` và `Dream-7B`

### Ma trận `Model × Nhóm Thực Nghiệm`

| Hệ Model (Kiến trúc) | `#0/#1` Fair Table | `#2` Timing + Back. Supp. | `#3` Natural Crossover | `#4` Held-Out | `#5b` Verifier Task |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`LLaDA-8B-Instruct`** *(Full-Canvas MDLM)* | **`✓ (4.0)`** | **`✓ (4.0)`** | **`✓ (4.0)`** | **`✓ (4.0)`** | **`✓ (4.0)`** |
| **`LLaDA-8B-Base`** *(Full-Canvas MDLM)* | `✗ (BỎ)` | **`✓ (4.0)`** | **`★ (4.5)`** | `✗ (BỎ)` | `✗ (BỎ)` |
| **`Dream-v0-Instruct-7B`** *(Full-Canvas MDLM)* | **`✓ (4.0)`** | **`✓ (4.0)`** | **`✓ (4.0)`** | **`✓ (4.0)`** | **`✓ (4.0)`** |
| **`Dream-v0-Base-7B`** *(Full-Canvas MDLM)* | `✗ (BỎ)` | **`✓ (4.0)`** | **`★ (4.5)`** | `✗ (BỎ)` | `✗ (BỎ)` |
| **`LLaDA2.0-mini`** *(Block-Diffusion)* | **`★ (4.5)`** | **`✓ (4.0)`** | **`✓ (4.0)`** | **`★ (4.5)`** | **`★ (4.5)`** |
| **`SDAR-8B-Chat-b32`** *(Block-Diff `b=32`, venv riêng)* | `✗ (BỎ)` | **`★ (4.5)`** | **`★ (4.5)`** | `✗ (BỎ)` | `✗ (BỎ)` |
| **`Qwen2.5-7B-Instruct`** *(AR Twin — Dream)* | `✗ (BỎ)` | **`✓ (4.0)`** | **`✓ (4.0)`** | **`★ (4.5)`** | **`✓ (4.0)`** |
| **`Qwen2.5-7B-Base`** *(AR Twin Base)* | `✗ (BỎ)` | **`★ (4.5)`** | `✗ (BỎ)` | `✗ (BỎ)` | `✗ (BỎ)` |
| **`Llama-3.1-8B-Instruct`** *(AR Twin — LLaDA)* | `✗ (BỎ)` | **`✓ (4.0)`** | **`✓ (4.0)`** | **`★ (4.5)`** | **`✓ (4.0)`** |
| **`Llama-3.1-8B-Base`** *(AR Twin Base)* | `✗ (BỎ)` | **`★ (4.5)`** | `✗ (BỎ)` | `✗ (BỎ)` | `✗ (BỎ)` |

### Giá trị khoa học của phổ 3 tầng kiến trúc
1. **Full-Canvas MDLM (`LLaDA-8B`, `Dream-7B`):** Attention hai chiều toàn canvas → hậu cảnh ở bất kỳ khoảng cách nào (`<EOS>`, padding, đỉnh đích `G`) khi unmask sớm đều gây **global backward suppression** lên điểm rẽ $b$. Kèm cặp **Base vs Instruct** ở `#2` chứng minh đây là tính chất cấu trúc của quá trình unmask, không phải tác dụng phụ riêng của SFT/RLHF.
2. **Block-Diffusion (`LLaDA2.0-mini` ngay từ `4.0`, cộng `SDAR-8B-Chat-b32` ở `4.5`):** Nhân quả *giữa các block*, hai chiều *trong từng block* → tạo **phép thử đối chứng nhân quả sắc như dao**: backward suppression chỉ xuất hiện **nội block** (khi hậu cảnh/đích nằm cùng block với $b$) và **tắt hẳn khi vượt ranh giới block** (đặc biệt dễ chứng minh tại biên `b=32` của `SDAR` và trên đường đi ngắn/dài của `#5b` với `LLaDA2.0-mini`). Hơn nữa `LLaDA2.0-mini` có sàn tri thức vượt trội (`Acc 78.1% → 81.3%` so với `50.6%` / `65.6%`), dập tắt nghi ngờ rằng hiệu ứng chỉ xảy ra ở model yếu.
3. **Matched Causal AR Twins (`Qwen2.5-7B`, `Llama-3.1-8B`):** Mặt nạ nhân quả hoàn toàn → **zero backward suppression** theo định nghĩa, tạo đường cơ sở đối chứng trực tiếp cho thế giới `REFT` ngay trên `#2`, `#3`, `#5b`.

**Có cần tải thêm hệ dLLM mở nào khác ngoài server offline (`LLaDA-1.5`, `MMaDA`, `DiffuCoder`) không?** — **`KHÔNG CẦN.`** Server offline đã có trọn phổ 3 tầng gồm 10 checkpoint (4 Full-Canvas + 2 Block-Diffusion độc lập + 4 Matched AR Twins). `LLaDA-1.5` chỉ là bản hậu huấn luyện VRPO trên cùng kiến trúc LLaDA (thêm nhiễu RL mà không mở trục kiến trúc mới); `MMaDA` (đa phương thức) và `DiffuCoder` (chuyên code) lệch phạm vi bài và gây tốn công vận chuyển/cài đặt trên node offline mà không thêm giá trị cơ chế.

---

## 4. Tác Động Thực Tế Của `2× B200` & Lịch Chạy 3 Batch Tối Ưu

### Bảng đối chiếu Wall-Clock GPU (`2× B200`) vs Ngày Công Kỹ Thuật

| Mốc mục tiêu | Wall-Clock GPU trên `2× B200` (+ `1× 3090` dev) | Ngày công kỹ thuật, dữ liệu & viết bài *(Nút thắt thật)* |
| :--- | :--- | :--- |
| **`Clear 4.0`** | **~20–40h** *(~1–2 ngày chạy máy song song; giảm 50% từ 37–88h 1×B200)* + ~8h local `3090` | **10–14 ngày công tập trung** (`#0` vá 8 lỗi: 1.5–2d; code & unit-test `v2`: 1.5–2d; dựng & kiểm định sạch `#3`, `#4`, `#5b`: 3–4d; phân tích thống kê, vẽ lại hình & viết lại khung câu chuyện: 4–6d) |
| **`Strong 4.5`** | **~35–62h** *(~2–3 ngày chạy máy song song; giảm 50% từ 66.5–124h 1×B200)* + ~10h local `3090` | **16–22 ngày công tập trung** *(thêm 2–3d thiết lập venv `transformers==4.52.4` cho `SDAR` + thí nghiệm biên block; thêm 3–5d đào sâu đối thoại với `REFT`/`FFS`/`EGI`, ablation & biên tập camera-ready)* |

`2× B200` giải phóng hoàn toàn nút thắt tính toán, nhưng **không rút ngắn dù 1 giờ** thời gian thiết kế dữ liệu sạch `0%` overlap và tái cấu trúc bài viết.

### Lịch chạy tối ưu đúng `3 Batch` (Chặn đốt GPU vô ích)

*(Tiền điều kiện trên `1× RTX 3090` cục bộ — `0h` B200: hoàn tất vá `#0`, chạy unit-test `v2`, kiểm tra `0%` overlap & verifier `#5b`, smoke-test 10 câu pass 100% mới đồng bộ lên server offline.)*

- **`Batch 1 — Vá `#0` + Chứng minh Cơ chế `#2` + Pilot `v2` (`~8–12h` wall-clock):**
  - **GPU 0:** `LLaDA-8B` (`Instruct` + `Base`) chạy `#0/#1` Fair Table (`CoverageQA-95` vá alias + `Claude-63`: `Det`, `Temp`, `EGI`, `v1`, `List-only`, `v2` 3-step ablation) + `#2` Timing & Backward Suppression + `Llama-3.1-8B-Instruct` trên `#2`.
  - **GPU 1:** `Dream-7B` (`Instruct` + `Base`) chạy song song toàn bộ `#0/#1` và `#2` + `Qwen2.5-7B-Instruct` trên `#2`.
  - **Cổng `STOP/GO #1`:** Chỉ `GO` khi (i) `#0` sạch 100% lỗi, (ii) Backward Suppression trên `#2` dương rõ (CI `> 0`) trên cả Base lẫn Instruct MDLM và `≈ 0` trên AR Twins, (iii) quyết định giữ hay cắt Component 3 của `v2` dựa trên `CoverageQA-dev` (`≤50` câu). **Sau cổng này: hash & khóa cứng `config_lock.json`, cấm chỉnh sửa hyperparam vĩnh viễn.**

- **`Batch 2 — Khái quát hóa `#3/#4/#5b` & Phổ 3 Tầng (`Hoàn thiện Clear 4.0`, `~12–22h` wall-clock):**
  - **GPU 0:** `LLaDA-8B-Instruct` + `Llama-3.1-8B-Instruct` chạy trọn `#3` Natural Shared-Prefix, `#4` Clean Held-Out (`N≥150`, config khóa), và `#5b` Constrained Path/Graph DAG (`LLaDA` đủ baselines matched $K$; AR chạy standard control trên `#3` & `#5b`).
  - **GPU 1:** `Dream-v0-Instruct-7B` + `Qwen2.5-7B-Instruct` chạy song song trọn `#3`, `#4`, `#5b`; sau đó **`LLaDA2.0-mini`** chạy ngay **`#2` (intra-block suppression)** và **`#3` Natural Crossover** (chia đôi tải sang GPU 0 khi GPU 0 xong).
  - **Cổng `STOP/GO #2`:** Chấm toàn bộ tiêu chí `PASS` ở Mục 1. Nếu validity trên `#5b` hoặc hit-rate trên `#3` dưới `50%` → **`STOP`**, sửa chất lượng dữ liệu trước khi chạy thêm bất kỳ model nào. Nếu đạt đủ `PASS` → đã nắm chắc gói **`Clear 4.0`**, mở khóa Batch 3.

- **`Batch 3 — Củng cố `Strong 4.5` & Biên Block-Diffusion (`~15–22h` wall-clock):**
  - **GPU 0:** **`LLaDA2.0-mini`** chạy `#4` Held-Out, `#5b` Verifier Task (so sánh trực tiếp đường đi *nội block* vs *vượt ranh giới block*), và `#0/#1` (`CoverageQA-95` + `QAMPARI-500`); kế tiếp chạy `LLaDA-Base`/`Dream-Base` trên `#3` và `Qwen2.5-Base`/`Llama-3.1-Base` trên `#2` để khóa ma trận $2\times 2$ `{MDLM, AR} × {Base, Instruct}`.
  - **GPU 1 *(venv riêng `transformers==4.52.4`)*:** **`SDAR-8B-Chat-b32`** chạy tập trung `#2` (kiểm chứng trực diện biên `block=32`) và `#3` Natural Crossover; xong chuyển lại venv chính chạy `Qwen2.5-Instruct` & `Llama-3.1-Instruct` trên `#4` Held-Out.
  - **Cổng `STOP/GO #3` (Freeze):** Nếu venv `SDAR` phát sinh lỗi kéo dài `>4h` debug → **CẮT `SDAR` không thương tiếc** (vì `LLaDA2.0-mini` đã gánh trọn trụ Block-Diffusion). Đóng băng toàn bộ logs và kết xuất bảng/hình tự động cục bộ.

### Kết luận dứt khoát về hạn nộp `2027-01-04 AoE`
**KHÔNG ráng nộp `2027-01-04 AoE` — dời dứt khoát sang chu kỳ ARR tiếp theo để đánh trọn gói `Clear 4.0 / Strong 4.5`.** Với chỉ ~7 ngày còn lại, `2× B200` chỉ giải quyết được `1–2` ngày chạy GPU, trong khi nút thắt thực sự là **10–14 ngày công** cho việc vá dứt điểm `#0`, dựng sạch 3 bộ dữ liệu mới không rò rỉ (`#3`, `#4`, `#5b`), kiểm định thống kê, và viết lại toàn bộ khung lập luận trước mũi giáo trực tiếp của `REFT` (cùng tác giả senior với `EGI`) và `FFS`. Cố ép vào `2027-01-04` sẽ buộc phải đốt cháy giai đoạn kiểm định dữ liệu hoặc viết vội phần cơ chế — tự hạ một bài tiềm năng `4.0–4.5` thành bản nộp nhiều vết xước dễ bị loại sớm; ngược lại, dành thêm 2–3 tuần chuẩn bị kỷ luật trên lợi thế `2× B200` sẽ biến bài thành một công trình cơ chế MDLM kín kẽ ở đẳng cấp Accept rõ ràng.
