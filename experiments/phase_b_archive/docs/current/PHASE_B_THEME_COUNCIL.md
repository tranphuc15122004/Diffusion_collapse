# Phase B — Hội đồng vòng 2: method nào viết được cho theme track ACL 2027

> **Ngày:** 2026-12-02. **Thành phần:** Claude (điều phối, kiểm chứng), Gemini `4-neon-xhigh` qua `agy`, Codex `gpt-6.2-astra` (`xhigh`).
> **Đầu vào:** [PHASE_B_RESULTS.md](PHASE_B_RESULTS.md), bảng số Phase A.5, công trình đã biết, mã sampler và metric.
> **Kết luận ngắn:** không tìm được decoder hay metric mới nào đủ vững để làm đóng góp chính. Hướng khả thi nhất là **bài phân tích ngắn (4 trang)**.
> **Cập nhật vòng 3 (mục 6–7):** nhóm cần method mới riêng cho dLLM. Còn **một** ứng viên chưa bị loại (CPSC), chưa được chứng minh.

## 1. Yêu cầu của theme track

Nguồn: [trang CFP chính thức](https://2027.aclweb.org/calls/main/), đọc ngày 2026-12-02.

- Theme: *Homogenization and Knowledge Collapse in LLMs*; nhận cả bài dài và ngắn.
- Hạn nộp ARR: **2027-01-04** (AoE), còn khoảng 33 ngày.
- Chủ đề liệt kê gồm metric và phương pháp đo; cơ chế gây đồng nhất hóa (có *decoding methods*) *"along with proposals for mitigation"*; đánh đổi giữa mạch lạc, an toàn và đa dạng.
- Trang CFP chung nói bài kết quả âm tính cũng được nhận.
- Trang CFP nhắc một chính sách phản biện mới của ACL từ 10/2026; **chưa đọc**, cần xem trước khi nộp.

## 2. Các đề xuất đã xét

| Đề xuất | Từ | Kết cục | Lý do |
|---|---|---|---|
| Đẩy các mẫu trong cùng batch ra xa nhau | Claude, vòng 0 | Loại | Self-Repulsion và ODD đã làm |
| **L-CRD**: đẩy theo "bản xem trước" cả canvas, cắm vài token neo rồi giải mã trái sang phải | Gemini, vòng 1 | Gemini tự loại; Codex chỉ cho phép một phép thử thành phần | ODD đã dùng phân phối dự đoán ở mọi vị trí `[MASK]` cộng token đã chốt; phần mới còn lại nhỏ. Ở bước đầu mọi canvas giống nhau nên vector xem trước bằng 0 (Codex) |
| **Coupled Semantic Forks**: chọn một "điểm rẽ" ngữ nghĩa rồi chia đều các nhánh cho 8 mẫu | Codex, vòng 1 | Codex tự rút | Fork-First đã đọc và cắm điểm rẽ từ lượt chạy đầu; QuasiMoTTo đã ghép nhiễu giữ nguyên phân phối biên; bộ chọn điểm rẽ không bảo đảm chọn đúng khác biệt ngữ nghĩa |
| **Giao thức đo đa dạng có kiểm soát tính hợp lệ** làm "method" | Gemini, vòng 2; Codex, vòng 2 | Không được coi là mới | Đã có điểm Vendi nhân chất lượng, "effective semantic diversity", GroupEval, và phân rã đa dạng theo câu đúng |

Hai worker đồng ý ở điểm cuối cùng: **không tiếp tục hứa một decoder mới**.

## 3. Công trình giới hạn tính mới (bổ sung cho [PHASE_B_COUNCIL.md](PHASE_B_COUNCIL.md))

Mức đọc: tóm tắt và trích đoạn, trừ khi ghi khác.

| Công trình | Đã làm gì |
|---|---|
| [Self-Repulsion, 2609.39560](https://arxiv.org/abs/2609.39560) (9/2026) | `K` mẫu khuếch tán song song, phạt token mà mẫu khác đã chốt, không thêm forward |
| [ODD, 2603.04893](https://arxiv.org/abs/2603.04893) (3/2026) | Đẩy mẫu theo đặc trưng từ phân phối dự đoán cả chuỗi, giảm dần theo bước |
| [Who Gets Unmasked?, 2610.24795](https://arxiv.org/abs/2610.24795) (10/2026), đọc mục 2–3 | Fork-First; nêu rõ ở `T ≠ 1` **thứ tự chốt làm đổi đầu ra** kể cả với mô hình nhất quán (minh họa trên mô hình giả lập) |
| [TAPS, 2601.22629](https://arxiv.org/abs/2601.22629) | Nhiễu sớm giảm dần để tăng đa dạng, có thử viết sáng tạo |
| [QuasiMoTTo, 2607.01179](https://arxiv.org/html/2607.01179) | Ghép mẫu quasi-Monte Carlo, giữ phân phối biên |
| [Quality-Weighted Vendi, 2405.02449](https://arxiv.org/abs/2405.02449) | Vendi nhân điểm chất lượng |
| [Effective semantic diversity, 2504.12522](https://arxiv.org/abs/2504.12522) | Đa dạng chỉ tính trên đầu ra hợp lệ |
| [GroupEval, 2609.33947](https://arxiv.org/abs/2609.33947) (9/2026) | Chấm chất lượng và đa dạng theo nhóm đầu ra của dLLM; cũng chỉ ra cấu hình sampler gây kết luận sai |
| [Đa dạng sụp ở đâu sau hậu huấn luyện, 2604.16027](https://arxiv.org/abs/2604.16027) | Tách đa dạng do lỗi khỏi thu hẹp thật trong các câu đúng |

**Hệ quả:** phát hiện "nhiệt độ × thứ tự" không còn mới về lý thuyết. Phần còn lại là **đo độ lớn** của nó, dưới dạng câu cụt, trên câu hỏi mở với hai dLLM.

## 4. Hướng đề xuất: bài phân tích ngắn

**Câu hỏi trung tâm (Claude đề xuất, chưa qua phản biện):** *Bao nhiêu phần đồng nhất hóa của dLLM là do cấu hình giải mã? Khi đã chỉnh cấu hình và chỉ so câu hợp lệ, dLLM còn kém mô hình AR cùng cặp không?*

Câu hỏi này kiểm lại luận điểm trung tâm của [PROBLEM_SCOPE_V3.md](PROBLEM_SCOPE_V3.md), vốn so các tập câu hỏi khác cỡ và chưa kiểm soát tính hợp lệ.

Đóng góp có thể nhận:

1. Độ lớn của tương tác nhiệt độ × thứ tự lên câu cụt trên câu hỏi mở. `stop-exact` đổi vai: từ method thành **phép can thiệp chẩn đoán** cho thấy quyết định dừng là đòn bẩy.
2. So dLLM với mô hình AR trên **cùng câu hỏi**, theo đường đánh đổi chất lượng – đa dạng, dùng các metric đã có (trích dẫn, không nhận là mới).
3. Kết quả âm tính: `stop-exact` không hơn trái sang phải; `FM-3` bị bác bỏ; lỗi `fp16 NaN`.

**Mitigation:** khuyến nghị cấu hình giải mã đã kiểm trên tập giữ riêng. Đây **không phải** decoder mới và bài phải nói rõ.

### Về phép thử quyết định mà hai worker đề xuất

Cả hai đề xuất chạy trái sang phải ở `T=1` rồi xét `I = (Cụt_entropy,0.6 − Cụt_entropy,1) − (Cụt_LTR,0.6 − Cụt_LTR,1)`, đạt nếu cận dưới 95% lớn hơn 0,25.

Phép thử này **gần như đã định trước**: với số đã có, `I = 0,558 + x` (Dream) và `0,342 + x` (LLaDA), trong đó `x ≥ 0` là tỷ lệ cụt của trái sang phải ở `T=1`. Ước lượng điểm vượt 0,25 với mọi `x`; chỗ dễ trượt nhất là cận dưới trên LLaDA. Vẫn nên chạy vì đây là đối chứng còn thiếu, nhưng xác nhận phải làm trên **câu hỏi mới** (70 câu của `INFINITY-CHAT100` ngoài pilot; cần kiểm tra Phase A đã dùng câu nào). Phép so này cũng đang đổi cả `T` lẫn `top_p`, nên cần tách hai yếu tố.

### Thí nghiệm theo bậc

| Bậc | Chạy gì | Chi phí ước tính | Quyết định |
|---|---|---|---|
| 1 | 30 câu pilot: trái sang phải `T=1` (2 nhánh dLLM) và Qwen2.5, Llama-3.1 ở `T=0.6`, `T=1.0` (4 nhánh) | khoảng 3 USD (chi phí nhánh AR chưa đo) | Khoảng cách dLLM–AR còn lại bao nhiêu khi so câu hợp lệ |
| 2 | Đường nhiệt độ `0.6/0.8/1.0` cho `entropy`, trái sang phải, AR, trên tập đủ lớn | dưới 30 USD | Kết luận chính |
| 3 | Chấm tay một mẫu để kiểm metric tự động | công người | Độ tin cậy của "hợp lệ" |

Quy tắc đạt/trượt của bậc 1 và 2 phải được viết **trước khi chạy**. Với 30 câu, nửa khoảng tin cậy của `VS_0.5` là khoảng 0,2–0,3, nên bậc 1 chỉ phát hiện được chênh lệch lớn.

### Nếu vẫn muốn thử một decoder mới

Phép thử thành phần của Codex (khoảng 4 USD): đặc trưng cả canvas so với chỉ token đã chốt, × có và không có token neo. Claude **khuyên không làm**: kể cả đạt, phần mới so với ODD và Self-Repulsion vẫn nhỏ, và vẫn phải so với các phương pháp đó.

## 5. Độ tin cậy và rủi ro

- Cả hai worker đánh giá thấp khả năng có bài dài được nhận.
- Mảng đa dạng của dLLM đang ra bài rất dày (nhiều công trình trong 9–11/2026); danh sách trên chắc chắn chưa đủ.
- Dữ liệu hiện có: 30 câu, một seed, chưa chấm tay.

## 6. Vòng 3 (cùng ngày): chỉ tìm method riêng cho dLLM

Yêu cầu của nhóm: bài phải có method mới cho dLLM; không lấy mô hình AR làm trọng tâm. Mục này thay cho định hướng so với AR ở mục 4.

### Ứng viên đã thử trên dữ liệu cũ (không tốn GPU)

| Ứng viên | Quy tắc đặt trước | Kết quả |
|---|---|---|
| **Trộn thứ tự giải mã trong một nhóm** (Claude): 4 mẫu `entropy` stop-exact + 4 mẫu trái sang phải | `VS_0.5` hơn thứ tự đơn tốt nhất, khoảng tin cậy trên 0, cả hai mô hình, cả hai cách tính | **Trượt**: Dream +0,05 [−0,08; +0,17], LLaDA −0,02 [−0,10; +0,08]; chỉ câu hợp lệ −0,01 và −0,03 |
| **Chuẩn hóa attention cho token kết câu dư thừa** (Codex) | Hệ số chuẩn hóa giữa mức phơi nhiễm và độ giống nhau ≥ 0,10 trên cả hai mô hình | **Trượt**: Dream +0,064 [−0,09; +0,24] (30 câu), LLaDA +0,014 [−0,24; +0,29] (25 câu). Phép thử quan sát, tương quan với độ dài −0,76 và −0,86 nên độ mạnh thấp |

Trong phép trộn, các cặp có `entropy` `T=1` hoặc LCR còn kém rõ so với thứ tự đơn tốt nhất.

### Số đo mới

Thời điểm chốt token trung bình (0 = bước đầu, 1 = bước cuối): dưới `entropy`, nội dung 0,63–0,73, phần kết câu và đệm 0,23–0,48. Ở `T=1` hoặc stop-exact, **94–99% vị trí kết câu được chốt trước token nội dung ở giữa**. Trái sang phải: nội dung 0,32–0,36, phần kết 0,80–0,86. Tức là dưới thứ tự tự do, độ dài gần như được quyết trước khi viết nội dung (phù hợp hướng đã công bố về lũ EOS).

`unmask_probs` lưu ở `float16`, xác suất rất nhỏ thành đúng 0; khi lấy log cần đổi sang `float64` rồi chặn dưới.

### Công trình trùng thêm (đọc tóm tắt)

- [Frequency-Aware Remasking, 2611.10486](https://arxiv.org/abs/2611.10486): chốt trước các token hay đổi để mẫu tách nhau.
- [Token Commitment as a Control Surface, 2611.21669](https://arxiv.org/abs/2611.21669): chọn vị trí chốt theo đóng góp phản thực.
- [Locally Confident, Globally Stuck, 2604.00375](https://arxiv.org/abs/2604.00375): Metropolis–Hastings cho đánh đổi chất lượng – khám phá.
- [Re-evaluating Confidence Remasking, 2606.12232](https://arxiv.org/abs/2606.12232): remask theo độ tin cậy làm đa dạng sụp thêm.

### Ý kiến Codex sau khi ứng viên của họ trượt

Không còn bảo vệ được ứng viên nào đồng thời **mới**, riêng cho dLLM và làm được trong 33 ngày với vài chục USD. Ràng buộc khó nhất là "mới": nới tính mới thì làm được ngay một nghiên cứu giảm thiểu thực nghiệm; giữ tính mới thì cần thêm cả thời gian lẫn tính toán.

## 7. Đề xuất của Gemini ở vòng 3 và kết quả kiểm

| Ứng viên | Ý chính | Phép thử tiền đề Gemini đặt | Kiểm đối chứng | Kết luận |
|---|---|---|---|---|
| **BPAR** | Nháp 32 bước, giữ vài token có xác suất vừa phải làm neo, che lại phần còn lại rồi điền trái sang phải | Đạt theo ngưỡng | 60% tập "kết câu + token chung" là token kết câu, bị loại 100% **do định nghĩa**. Riêng token nội dung chung so với token hiếm: Dream 0,517 và 0,506; LLaDA 0,568 và 0,635. Dải xác suất **không phân biệt** được | **Loại** |
| **KL-Wave** | Cắm một neo giữa canvas, rồi chốt theo `KL(p_t ‖ p_0)` | Đạt theo ngưỡng | Điều kiện "giữa đa dạng hơn đầu câu" đạt cả với trái sang phải (do lệch vị trí cộng dồn); điều kiện "vị trí bất định chốt muộn" đúng **theo định nghĩa** của thứ tự `entropy`. Gần Info-Gain Sampler ([2602.18176](https://arxiv.org/abs/2602.18176)) và KLASS ([2511.05664](https://arxiv.org/abs/2511.05664)) | **Không có bằng chứng**, tính mới hẹp; không ưu tiên |
| **CPSC** | Từ bước 1, trừ `λ·log p_0` (dự đoán ở canvas toàn `[MASK]`) khỏi logit, trong tập token đủ khả dĩ | Đạt theo ngưỡng | Mô hình ngẫu nhiên không có ngôn ngữ cũng cho "token chung có xác suất cao hơn token hiếm" (0,363 và 0,094): phép thử **đúng sẵn** | **Còn lại**, chưa được kiểm |

**Công trình gần CPSC:** [Guidance for Diffusion LMs](https://tam-albert.github.io/diffusion-guidance/index.html) (đối chiếu với mô hình nhỏ hơn; biến thể lấy mẫu cho kết quả kém), FoCore (2026: đối chiếu với bản che lại token cốt lõi, tốn thêm forward; mới đọc tóm tắt trên trang tổng hợp), DCGC ([2608.25428](https://arxiv.org/abs/2608.25428), hiệu chỉnh kiểu guidance trên bản nháp), contrastive decoding. Chưa thấy đúng quy tắc "trừ dự đoán canvas trống, không thêm forward" trong các lần tìm; đó không phải bằng chứng là chưa ai làm.

**Rủi ro chính của CPSC (đánh giá của Claude):** có thể chỉ tương đương phạt token phổ biến; `p_0` của token kết câu cao ở phần đuôi nên phép trừ có thể thành một dạng chặn EOS; contrastive thường làm giảm độ trôi chảy.

### Phép thử tiền đề thật cho CPSC — viết trước khi chạy

- **Cần thêm:** một lượt forward canvas toàn `[MASK]` cho mỗi câu hỏi và mô hình để lấy `p_0` (Dream phải dịch logit giống `trajectory_logger`).
- **Dữ liệu:** token nội dung (bỏ token kết câu) trong câu trả lời `entropy` stop-exact; nhãn *chung* (≥ 4/8 mẫu) so với *hiếm* (≤ 2/8).
- **Hai mô hình logistic**, bỏ từng câu hỏi ra để chấm: nền = xác suất lúc chốt + tần suất token tính từ **các câu hỏi khác** + log vị trí; mở rộng = nền + `log p_0` của token tại vị trí đó.
- **Đạt** chỉ khi AUROC tăng ≥ 0,03 và cận dưới 95% (bootstrap theo câu hỏi) lớn hơn 0, **trên cả hai mô hình**. Ngưỡng 0,03 là lựa chọn của Claude.
- **Nếu đạt:** chạy phép thử GPU của Gemini (khoảng 4 USD), **thêm đối chứng** thay `p_0` bằng tần suất token tĩnh. Với 30 câu, ngưỡng +0,25 của `VS_0.5` có độ mạnh thấp.
- **Nếu trượt:** loại CPSC; khi đó không còn ứng viên.

### Kết quả phép thử tiền đề (2026-12-02): **đạt** trên cả hai mô hình

Mã: [modal_blank_prior_probe.py](../../scripts/modal_blank_prior_probe.py), [analyze_blank_prior.py](../../scripts/analyze_blank_prior.py). Dữ liệu: `results/phase_b_cpsc_premise_a100/` (không commit).

| | Dream | LLaDA |
|---|---|---|
| Kiểm khớp, sai lệch phân vị 95 (ngưỡng 0,02, đặt trong mã trước khi chạy) | 0,0002 | 0,014 |
| Số token / tỷ lệ token chung | 17 218 / 0,72 | 16 208 / 0,78 |
| AUROC nền → thêm `p_0` | 0,788 → 0,916 | 0,764 → 0,906 |
| Mức tăng [khoảng tin cậy 95%] | **+0,128** [0,108; 0,149] | **+0,142** [0,118; 0,168] |
| Đối chứng khám phá: `p_0` của câu hỏi khác | −0,000 | −0,001 |

**Lượt đo lại:** lượt đầu (L4, batch 1) cho Dream sai lệch phân vị 95 là 0,043, nên theo quy tắc là **trượt** (LLaDA đạt). Các lượt cũ cho xác suất trùng nhau giữa mọi nhánh trên cùng đầu vào, nên Dream được đo lại đúng điều kiện cũ (A100 40 GB, batch 8); sai lệch còn 0,0002 (lượt này đổi cả GPU lẫn batch, chưa tách yếu tố nào gây lệch). **Quy tắc và ngưỡng không đổi.** Mức tăng của Dream gần như y hệt giữa hai lượt (+0,128). LLaDA dùng số đo của lượt đầu. Chi phí hai lượt theo Modal: khoảng 0,11 USD.

**Điều kết quả này nói:** `p_0` (có điều kiện theo câu hỏi, canvas trống) chứa nhiều thông tin về token nào lặp giữa các mẫu, ngoài xác suất lúc chốt, tần suất token và vị trí.

**Điều nó chưa nói:**

- Trừ `p_0` có làm câu trả lời đa dạng hơn hay không.
- Một mô hình nhất quán gần như đương nhiên có `p_0` đoán được token hay lặp, nên phép thử này **dễ đạt** dù method đúng hay sai.
- `p_0` của câu hỏi khác không giúp gì: thông tin gắn riêng với đề bài. Trừ nó có thể **phạt chính những từ cần để trả lời đúng đề**.

**Bước tiếp (chưa chạy):** cài CPSC cho hai sampler; chạy `entropy` với `λ ∈ {0; 0,3; 0,5}`, trái sang phải `λ = 0`, và đối chứng thay `p_0` bằng tần suất token tĩnh: 10 nhánh, ước khoảng 5 USD. Ngưỡng đạt theo Gemini: `VS_0.5` hơn mọi đối chứng ≥ 0,25 (khoảng tin cậy trên 0, chỉ câu `substantive`), ngoại ngữ ≤ 1%, cụt ≤ 0,15, `rep4` ≤ 0,025, perplexity tăng ≤ 15%, trên cả hai mô hình. Với 30 câu, độ mạnh thống kê cho mức +0,25 thấp. Cần kiểm tính mới kỹ hơn (đọc toàn văn) trước khi viết thành đóng góp.

## 8. Phép thử sinh văn bản cho CPSC — viết trước khi chạy

### Kiểm tính mới (đọc toàn văn, 2026-12-02)

- **Đại số:** lấy `log p_t − λ·log p_0` rồi softmax **trùng** với công thức guidance `(1+w)·log p_t − w·log p_0` ở nhiệt độ `1+w`, với `w = λ/(1−λ)`. `λ = 0,3` ứng với `w ≈ 0,43`, `T ≈ 1,43`; `λ = 0,5` ứng với `w = 1`, `T = 2`. Nhánh "vô điều kiện" ở đây là cùng đề bài với **toàn bộ câu trả lời bị che**.
- [A-CFG, 2505.20199](https://arxiv.org/html/2505.20199): guidance với nhánh vô điều kiện che lại một tỷ lệ `ρ` token đã sinh (chọn token kém tin cậy), thử `ρ` từ 0,1 đến 0,9. `ρ = 1` chính là nhánh của CPSC. Bài này còn mô tả che toàn bộ phần đích là cách làm tĩnh phổ biến.
- Mã [LLaDA chính thức](https://github.com/ML-GSAI/LLaDA/blob/main/generate.py) thì guidance bằng cách che **đề bài**, khác CPSC.
- [Chatterbox-Flash, 2605.30748](https://arxiv.org/html/2605.30748v3) (tổng hợp giọng nói): trừ tiên nghiệm canvas che toàn bộ, tính một lần, để **xếp thứ tự** chốt.
- FoCore ([2605.01373](https://arxiv.org/abs/2605.01373)): đối chiếu với bản che lại token cốt lõi, hai forward.

**Đánh giá:** chưa thấy ai dùng đúng quy tắc này để tăng đa dạng đầu ra, nhưng **về method thì tính mới yếu**: người phản biện có thể coi đây là một đầu mút của guidance đã có, tính một lần, cộng nhiệt độ.

### Thiết lập

30 câu pilot, `K=8`, `L=T=128`, cùng seed theo câu. Mọi nhánh: `T=1`, tập token đủ khả dĩ `α=0,1`, quyết định dừng giữ xác suất gốc, không trừ gì khi canvas còn che toàn bộ. Cài đặt: [prior_contrast.py](../../src/prior_contrast.py); suite `cpsc_dream`, `cpsc_llada`.

| Nhánh | Thứ tự | `λ` | Trừ gì | Vai trò |
|---|---|---|---|---|
| `entropy_l0` | `entropy` | 0 | — | đối chứng |
| `entropy_l03` | `entropy` | 0,3 | canvas trống | method |
| `entropy_l05` | `entropy` | 0,5 | canvas trống | method |
| `ltr_l0` | trái sang phải | 0 | — | đối chứng |
| `entropy_freq05` | `entropy` | 0,5 | tần suất token của các câu hỏi khác | đối chứng "chỉ phạt token phổ biến" |
| `entropy_self05` | `entropy` | 0,5 | dự đoán hiện tại | đối chứng "chỉ là nhiệt độ 2" |

### Quy tắc đạt

Đạt khi **cùng một** `λ ∈ {0,3; 0,5}` thỏa mọi điều sau trên **cả hai** mô hình:

1. `VS_0.5` chỉ trên câu `substantive`, cùng `m ≥ 4`, ít nhất 15 câu: hơn `entropy_l0` và `ltr_l0` **≥ 0,25**, khoảng tin cậy 95% trên 0.
2. Cũng phép đo đó: hơn `entropy_freq05` và `entropy_self05`, khoảng tin cậy trên 0 (không đòi mức tối thiểu).
3. Ngoại ngữ ≤ 0,01; cụt ≤ 0,15; `rep4` ≤ 0,025.
4. Perplexity (`Mistral-7B-v0.3`, trung bình nhân trên toàn bộ câu) ≤ 1,15 lần `entropy_l0`.

`VS_0.5` trên mọi câu trả lời được báo kèm, không dùng để quyết định. Chọn một trong hai `λ` trên cùng dữ liệu nên đạt chỉ có nghĩa là **qua vòng lọc**, cần xác nhận trên câu hỏi mới. Chi phí ước tính: 12 nhánh sinh văn bản khoảng 6 USD, chưa gồm chấm perplexity.

### Kết quả sơ bộ (2026-12-02, 4 trong 6 nhánh mỗi mô hình): **CPSC trượt điều kiện 1**

Chấm lại bằng đúng quy tắc trên (mã `results/phase_b_stop_exact/tools/cpsc_partial.py`, dùng hàm của [analyze_cpsc.py](../../scripts/analyze_cpsc.py)). Các nhánh đối chứng tần suất và nhiệt độ chỉ phục vụ điều kiện 2, nên không thể cứu điều kiện 1.

| `VS_0.5` câu `substantive` cùng `m`, method trừ đối chứng | Dream | LLaDA |
|---|---|---|
| `λ=0,3` so với `λ=0` | +0,057 [−0,055; +0,168], n=27 | −0,001 [−0,108; +0,101], n=24 |
| `λ=0,5` so với `λ=0` | +0,065 [−0,056; +0,187], n=27 | +0,081 [−0,009; +0,164], n=24 |
| `λ=0,3` so với trái sang phải | −0,041 [−0,194; +0,095] | −0,240 [−0,385; −0,096] |
| `λ=0,5` so với trái sang phải | −0,007 [−0,175; +0,142] | −0,158 [−0,331; +0,006] |

Cận trên của mọi khoảng so với `λ=0` đều dưới 0,19, thấp hơn ngưỡng +0,25, nên đây là kết luận chắc chứ không phải thiếu độ mạnh. Điều kiện 3 cũng trượt: `rep4` của Dream 0,028 và 0,027 (ngưỡng 0,025); tỷ lệ cụt của LLaDA 0,179 và 0,183 (ngưỡng 0,15).

**Nhìn rộng hơn từ cùng dữ liệu** (khám phá, `VS_0.5` cùng điều kiện, `T=1` thô là nhánh `entropy_t1` cũ):

| Cặp (hiệu thứ nhất trừ thứ hai) | Dream | LLaDA |
|---|---|---|
| `λ=0` (T=1, lọc đuôi) − `T=1` thô | −0,53 [−0,65; −0,41] | −1,07 [−1,29; −0,87] |
| `λ=0` (thứ tự `entropy`) − trái sang phải cùng cấu hình | −0,11 [−0,25; +0,04] | −0,24 [−0,41; −0,07] |
| trái sang phải T=1 lọc đuôi − trái sang phải T=0,6 | +0,19 [+0,11; +0,28] | +0,27 [+0,21; +0,33] |

- Lọc đuôi (`α=0,1`) giữ chữ sạch (ngoại ngữ LLaDA từ 0,358 xuống 0,004) nhưng **tốn phần lớn đa dạng**; phần đa dạng thêm của `T=1` thô nằm ở các token đuôi.
- Trên Dream, `T=1` thô không lẫn ngoại ngữ (0,000), `rep4` 0,009, cụt 0,075, và đa dạng hơn mọi cấu hình khác (+0,63 so với trái sang phải T=0,6). Chất lượng thật (perplexity, tính mạch lạc) **chưa đo**.
- Trái sang phải cũng tăng đa dạng khi tăng nhiệt độ, nên nhiệt độ, không phải thứ tự, là đòn bẩy chính.
- Thứ tự tự do vẫn không vượt trái sang phải ở cùng cấu hình lấy mẫu.

**Kết luận:** CPSC **không cho cải thiện đo được** so với cùng cấu hình không trừ gì. Còn lại không có ứng viên method nào qua kiểm tra.

## 9. Bốn đề xuất method mới (bản dán vào, 2026-12-02) — đối chiếu

| # | Đề xuất | Công trình gần (đã mở và đọc) | Đối chiếu với số liệu của nhóm | Nhận định |
|---|---|---|---|---|
| 1 | Cho token đuôi quay lại tập lấy mẫu nếu nó nằm trong top-`k` ở cả bước hiện tại lẫn bước trước | [LESS, 2606.16908](https://arxiv.org/html/2606.16908), [Stability-Weighted Decoding, 2604.17068](https://arxiv.org/abs/2604.17068), RACC: dùng độ ổn định theo thời gian để chọn **vị trí** chốt, không phải token nào được lấy mẫu. Không thấy bài dùng nó để chọn token đuôi | Đúng đòn bẩy đã đo: lọc đuôi `α=0,1` làm mất 0,53 (Dream) và 1,07 (LLaDA) điểm `VS_0.5` so với `T=1` thô, nhưng giữ chữ sạch | **Đáng thử nhất.** Rủi ro: sau `T=1` thô, ít chỗ để hơn; phải thắng cả `T=1` thô trên Dream (vốn đã sạch) |
| 2 | Che đoạn trùng ý rồi điền lại | ODD, Self-Repulsion | Cần gom cụm ý, thêm lượt forward, không đồng NFE | Thấp: dễ thua "sinh thêm mẫu độc lập rồi chọn" |
| 3 | Chuyển tạm sang trái–phải khi sắp chốt EOS ở xa | Fast at the Frontier; `phase_aware` đã làm gần giống | Trái sang phải đã là đối chứng mạnh | Không mới |
| 4 | Chọn cặp vị trí bất đồng nhất giữa hai thứ tự, chia mẫu cho cả hai | [Path-Dependent Denoising, 2605.09303](https://arxiv.org/abs/2605.09303): định nghĩa "order curl" và KL hai thứ tự để **chẩn đoán**, không phân bổ mẫu; [Order-Token Search, 2601.20339](https://arxiv.org/abs/2601.20339): rẽ nhánh theo thứ tự và token nhưng để **chọn một** đầu ra, tìm độ chính xác | Trộn thứ tự 4+4 không hơn thứ tự đơn (mục 6). Bài của Kim chứng minh curl bằng 0 với mô hình tối ưu, nên curl cao là **mô hình không nhất quán**, không phải "chỗ có nhiều ý" | Ít khả năng; xem phép thử bên dưới |

### Phép thử tiền đề cho #4 trên dữ liệu cũ (quy tắc viết trước khi tính)

Mức câu hỏi, không phải mức cặp vị trí: `bất đồng` = khoảng cách cosine giữa trung bình embedding của 8 câu `entropy` stop-exact và 8 câu trái sang phải; `lợi ích trộn` = `VS_0.5` của 4+4 trừ thứ tự đơn tốt hơn. Đạt khi trên **cả hai** mô hình Spearman ≥ 0,30 (p < 0,05) và lợi ích trung bình ở một phần ba câu bất đồng nhất ≥ +0,15.

| | Dream | LLaDA |
|---|---|---|
| Spearman | −0,16 (p=0,41) | +0,03 (p=0,89) |
| Lợi ích trộn, một phần ba bất đồng nhất | −0,24 | −0,19 |
| Lợi ích trộn, hai phần ba còn lại | −0,13 | −0,07 |

**Không đạt.** Ở những câu hỏi mà hai thứ tự khác nhau nhiều nhất, trộn còn tệ hơn. Giới hạn: đo ở mức câu hỏi, còn đề xuất chọn theo cặp vị trí trong một canvas dở; phép thử mức cặp cần chạy mô hình và chấm "ý hợp lệ", chưa làm.

**Cập nhật (ý 1 đã chạy):** trượt; lịch sử hai bước kém hơn `top-k` thuần ở cả hai mô hình. Chi tiết và phát hiện phụ về `top-k` ở mục 8 của [PHASE_B_METHOD.md](PHASE_B_METHOD.md).

## 10. Ba đỉnh của "tam giác chuyển hóa lỗi", đo bằng độ đo của partner (2026-12-02)

Dùng `src/metrics/h1_h2.py` của commit `27bcce7` (chưa gộp, đọc từ remote) trên các nhánh đã chạy, 30 câu InfChat pilot, `K=8`, `T=L`. Mã: `results/phase_b_stop_exact/tools/gateb_corners.py`. Ngưỡng Gate B (bỏ CovQA vì thiếu dữ liệu): đỉnh 1 cụt `< 0,05` và từ chối giả `≤ 0,05`; đỉnh 2 `rep4 < 0,02`, `CleanValid ≥ 0,85`, không bão hòa độ dài; đỉnh 3 `ValidPair (Clean) ≥ 0,15`.

| Nhánh | cụt | `rep4` | `CleanValid` | độ dài | `ValidPair` [KTC 95%] | đỉnh đạt |
|---|---|---|---|---|---|---|
| **Dream** `entropy` mặc định `T=0,6` | 0,779 | 0,001 | 0,196 | 16,2 | 0,025 | không |
| Dream `entropy` `T=1` thô | 0,075 [0,021; 0,142] | 0,009 | 0,850 [0,762; 0,925] | 69,8 | **0,179** [0,141; 0,219] | 2, 3 |
| Dream `top-k` 20 + đầu lọc | 0,083 | 0,014 | 0,829 | 76,3 | 0,164 [0,128; 0,201] | 3 |
| Dream trái sang phải `T=0,6` | 0,146 [0,058; 0,254] | 0,013 | 0,767 | 75,5 | 0,108 | không |
| **LLaDA** `entropy` mặc định | 0,700 | 0,002 | 0,287 | 30,0 | 0,019 | không |
| LLaDA `entropy` `T=1` thô | 0,200 [0,096; 0,317] | 0,007 | 0,733 | 73,5 | 0,153 [0,115; 0,195] | 3 (nhưng 36% câu lẫn chữ lạ) |
| LLaDA `top-k` 20 + đầu lọc | 0,179 | 0,006 | 0,775 | 74,3 | 0,122 | không |
| LLaDA trái sang phải `T=0,6` | 0,158 [0,050; 0,283] | 0,026 | 0,754 | 88,1 | 0,082 | không |

Trên 10 câu đầu (cùng tập con partner dùng), `ValidPair` của Dream `T=1` thô là 0,227 so với 0,205 của Qwen `T=1` trong bảng của partner (khác tập câu nên chỉ để tham khảo).

**Điều rút ra**

1. Trên Dream ở `T=L`, một cấu hình không có gì ngoài `T=1` đã nằm ngoài tam giác ở đỉnh 2 và 3; thứ còn thiếu là đỉnh 1 (0,075 so với 0,05). Mọi baseline của partner đều ở `T=0,6`.
2. **Đỉnh 1 gần như là hệ quả của cách đo.** Chỉ số cụt đếm mọi câu dưới 16 token. Dưới trái sang phải, một bộ giải mã không có lỗi EOS sớm, các câu ngắn đều hợp lệ ("Tell me about cats in three words", "one-liner title", một lời từ chối đúng). Vì vậy ngưỡng `< 0,05` thấp hơn mức sàn của câu ngắn hợp lệ và chỉ đạt được bằng cách ép độ dài, tức rơi vào đỉnh 2. Gợi ý: đo "cụt sớm" theo độ dài tham chiếu của từng câu hỏi (ví dụ từ bản AR sinh đôi mà partner có sẵn) thay vì ngưỡng 16 token cố định.
3. Phần thật sự còn mở là **`T=L/2`** (chưa chạy với cấu hình này) và **LLaDA** (`CleanValid` 0,73–0,78, chữ lạ ở `T=1`).

Giới hạn: 30 câu, một seed, không có CovQA; `ValidPair` của Dream `T=1` có khoảng tin cậy chứa 0,15 ở cận dưới 0,141; chất lượng thật (perplexity, chấm tay) chưa đo.

## 11. Hội đồng neon + astra: insight cho cả ba đỉnh (2026-12-02)

Gói gửi đi: bản tóm số liệu đã đo, scope V3.1 và báo cáo A.5+ (bỏ phần ngân sách), mã sampler và `h1_h2.py`; đã kiểm không có tên tài khoản. Nhận định của Claude được ghi trước khi đọc câu trả lời. Một vòng độc lập; hai bên hội tụ nên không có vòng phản biện chéo, thay vào đó chạy các phép kiểm offline mà neon đặt ra.

| | Claude (vòng 0) | neon | astra |
|---|---|---|---|
| Nguyên nhân chung | Một lỗi: làm sắc phân phối biên ở chỗ quyết định cấu trúc | Hai lỗi do cách đo + một lỗi thật: chốt số token cố định mỗi bước, bỏ qua phụ thuộc giữa các token chốt cùng lúc | Nhiều cơ chế khác nhau, và đỉnh 1 bị tính lại trong đỉnh 3 |
| Đề xuất | `T=1`, cắt đuôi, chọn vị trí ít phụ thuộc ở `T=L/2` | CBF: chốt theo cụm bị chặn bởi entropy, dừng ngay khi gặp EOS; nhưng tự nhận gần như chắc chắn thua baseline đơn giản | Không có decoder mới; kiểm toán độ đo, chạy baseline ở `T=L/2` |
| Độ tin cậy | thấp | thấp | thấp |

**Điểm hai bên đồng ý:** (1) ngưỡng cụt `<0,05` và `CleanValid ≥ 0,85` mâu thuẫn nhau do chỉ số cụt đếm cả câu ngắn tự nhiên; (2) `ValidPair` tính cụt hai lần; (3) baseline `T=1` kèm cắt đuôi chưa từng chạy ở `T=L/2` nên chưa thể tuyên bố cần decoder mới; (4) nếu baseline đó qua thì dừng nghiên cứu decoder.

**Công trình gần:** neon dùng quy tắc chặn tổng entropy giống [Entropy Bounded Unmasking, 2505.24857](https://huggingface.co/papers/2505.24857) (mình thấy mô tả trong tài liệu `diffusers`, chưa đọc toàn văn); astra báo đã mở toàn văn [PUNT, 2510.21961](https://arxiv.org/html/2510.21961v1) cho việc chọn cặp vị trí độc lập có điều kiện, [Early Decisions Matter](https://arxiv.org/html/2604.10567v2), [Two Temperatures](https://arxiv.org/html/2604.09921), [GroupEval](https://arxiv.org/html/2609.33947v1). Mình chưa mở lại các bài đó. Tính mới của CBF hẹp.

### Kết quả các phép kiểm offline

**1. Tách `ValidPair` thành hệ số hợp lệ × độ khác nhau thật** (astra): ở `T=1` thô, độ khác nhau thật của Dream là 0,248 và của LLaDA là 0,287, **cao hơn** AR sinh đôi (0,205 và 0,210 theo bảng của partner, vì AR có 100% câu hợp lệ). Phần "khoảng cách" còn lại là hệ số hợp lệ (0,64–0,77).

**2. `stop-exact` đổi cả thứ tự chốt** (astra): cùng seed, cùng canvas trống, vị trí chốt đầu tiên khác nhau ở 60% mẫu Dream và 63% LLaDA, vì entropy để chọn thứ tự tính trên phân phối đã sửa. Nên kết luận "nguyên nhân là làm sắc xác suất dừng" chưa tách sạch; cần nhánh chọn thứ tự theo phân phối mặc định nhưng rút quyết định dừng bằng xác suất gốc (chưa chạy).

**3. Bỏ các câu hỏi có đáp án ngắn tự nhiên** (neon; mốc là trái sang phải `T=0,6` có độ dài trung vị dưới 16: 4/30 câu ở Dream, 5/30 ở LLaDA; xác định sau khi thấy dữ liệu, cùng tập 30 câu, không giữ riêng):

| | cụt | `CleanValid` | `ValidPair` |
|---|---|---|---|
| Dream `T=1` thô (26 câu) | **0,014** | **0,904** | **0,195** |
| Dream `top-k` 20 | 0,014 | 0,889 | 0,178 |
| Dream trái sang phải `T=0,6` | 0,048 | 0,861 | 0,122 |
| LLaDA `T=1` thô (25 câu) | 0,090 | 0,840 | 0,177 (36% câu lẫn chữ lạ) |
| LLaDA `top-k` 20 | 0,060 | 0,895 | 0,144 |
| LLaDA trái sang phải `T=0,6` | 0,020 | 0,875 | 0,096 |

Sau hiệu chỉnh này, **Dream `T=1` thô đạt đồng thời cả ba đỉnh ở `T=L`**; LLaDA `top-k` suýt đạt (cụt 0,060 so với 0,05, `ValidPair` 0,144 so với 0,15), chưa có khoảng tin cậy.

**4. Cặp chốt cùng bước ở `T=L/2`** (neon; ghép các lần chốt ở bước 2s−1 và 2s trong quỹ đạo một-token-mỗi-bước; "rủi ro" = cả hai token có xác suất gốc dưới 0,5 và hai vị trí cách nhau tối đa 2):

| | gần nhau (cách 1) | rủi ro |
|---|---|---|
| Dream `entropy` `T=1` thô | 0,58 | 0,26 |
| Dream `top-k` 20 | 0,53 | 0,22 |
| Dream trái sang phải | 1,00 | 0,18–0,22 |
| LLaDA `entropy` `T=1` thô | 0,56 | 0,28 |
| LLaDA `top-k` 20 | 0,49 | 0,14 |
| LLaDA trái sang phải | 1,00 | 0,14–0,17 |

Điều kiện làm thất bại tiền đề của neon (dưới 5% cặp rủi ro ở `entropy`) **không xảy ra**: 14–28% cặp là cặp bất định và gần nhau, ngang hoặc cao hơn trái sang phải (vốn gãy ở `T=L/2`). Vì vậy không thể giả định `entropy` bất khả xâm phạm ở `T=L/2`; đây là xấp xỉ bậc nhất, chưa phải phép đo thật.

### Kết luận hội đồng

**Insight:** tam giác là hai hiện tượng do cách đo (câu ngắn hợp lệ bị đếm là cụt; `ValidPair` đếm tính hợp lệ hai lần) cộng một vấn đề thật còn mở. Khi sửa hai cái đầu, một cấu hình không có gì ngoài `T=1` đã đạt ba đỉnh ở `T=L` trên Dream. Vấn đề thật còn lại là **giải mã song song `T=L/2`** và **LLaDA**. Chưa có căn cứ để cần một decoder mới; việc cần làm trước là chạy baseline đơn giản ở `T=L/2`.

**Chưa kiểm:** `T=L/2` thật, perplexity và chất lượng (độ khác nhau cao ở `T=1` có thể một phần là nhiễu), CovQA, khoảng tin cậy sau hiệu chỉnh, và thử nghiệm trên câu hỏi giữ riêng.

## 12. Tiêu chí "diện tích tam giác lớn hơn baseline" (2026-12-02)

**Định nghĩa** (cố định trước khi tính; mã `results/phase_b_stop_exact/tools/triangle_area.py`; theo từng mô hình; ba trục ở 120 độ, điểm càng cao càng tốt):

- `s1` (đỉnh 1) = 1 − tỷ lệ cụt trên các câu hỏi có đáp án tự nhiên dài. Câu hỏi có đáp án ngắn tự nhiên là câu mà trái sang phải `T=0,6` có độ dài trung vị dưới 16 (4/30 ở Dream, 5/30 ở LLaDA); các câu này bị bỏ.
- `s2` (đỉnh 2) = 1 − min(1, `rep4` trung bình / 0,10).
- `s3` (đỉnh 3) = min(1, độ khác nhau thật giữa các câu sạch / 0,21), với 0,21 là mức của AR sinh đôi. **Không nhân với tỷ lệ hợp lệ**, để không tính trùng đỉnh 1 và 2.
- Diện tích = (√3/4)(s1·s2 + s2·s3 + s3·s1); tối đa 1,299; đối xứng theo ba trục nên thứ tự trục không ảnh hưởng.
- Kèm hai chốt chặn: tỷ lệ câu lẫn chữ lạ và tỷ lệ câu chạm đáy khung (≥120 token) trên các câu hỏi ngắn tự nhiên.

**Kết quả ở `T=L`** (30 câu InfChat pilot; khoảng tin cậy 95% bootstrap theo câu hỏi):

| Diện tích | Dream | LLaDA |
|---|---|---|
| `entropy` mặc định `T=0,6` | 0,24 | 0,28 |
| `stop-exact` | 0,62 | 0,69 |
| Trái sang phải `T=0,6` | 0,99 | 0,69 |
| Trái sang phải `T=1` + đầu lọc | 1,08 | 0,92 |
| `entropy` `T=1` thô | **1,20** [1,03; 1,26] | 1,15, nhưng **41,5% câu lẫn chữ lạ** nên bị chốt chặn loại |
| `entropy` `top-k` 20 + đầu lọc | 1,15 | **1,11** [0,98; 1,20] (chữ lạ 0,5%) |
| `persist` (ý 1) | 1,19 | 1,00 |

| Hiệu diện tích | Dream | LLaDA |
|---|---|---|
| `T=1` thô trừ mặc định | +0,96 [+0,75; +1,11] | (bị loại) |
| `T=1` thô (Dream) hoặc `top-k` (LLaDA) trừ trái sang phải `T=0,6` | +0,22 [+0,07; +0,31] | +0,41 [+0,26; +0,60] |
| `top-k` trừ trái sang phải `T=0,6` | +0,17 [−0,03; +0,32] | +0,41 [+0,26; +0,60] |
| `T=1` thô trừ `stop-exact` | +0,58 [+0,38; +0,80] | +0,46 |

**Độ bền:** thứ hạng giữ nguyên qua 5 cách chuẩn hóa (`rep4` chặn 0,05/0,10/0,20; độ khác nhau chặn 0,21/0,30; giữ cả câu ngắn). Ba nhánh đứng đầu luôn là `T=1` thô, `top-k`, `persist`; mặc định `T=0,6` luôn đứng cuối.

**Điều tiêu chí này nói và không nói**

1. Ở `T=L`, một cấu hình không có gì ngoài `T=1` (kèm `top-k` để bỏ chữ rác ở LLaDA) và quyết định dừng ở xác suất gốc đã thắng mọi baseline đã chạy, gấp 3–5 lần mặc định. **Không cơ chế bổ sung nào của nhóm (`stop-exact`, CPSC, `persist`) thêm được diện tích.**
2. Độ rộng của chiến thắng còn nhỏ so với trái sang phải ở Dream (khoảng tin cậy của `top-k` chạm 0).
3. Diện tích **không đo chất lượng**: `s3` có thể được thổi phồng bằng nhiễu. Chốt chặn chữ lạ bắt được rác kiểu LLaDA nhưng không bắt được vô nghĩa tinh vi hơn. Cần perplexity hoặc chấm tay (chưa đo).
4. Diện tích bù trừ giữa các trục: một nhánh yếu trục này vẫn có thể bù bằng trục kia, nên phải báo kèm giá trị từng trục.
5. Chưa có: `T=L/2`, baseline của partner trên cùng 30 câu (`(ON, ON)`, Semi-AR, TPP, EGI, DAEDAL), perplexity, CovQA.

## 13. Kết quả T=L/2 (64 bước, hai token mỗi bước; 2026-12-03)

Cùng 30 câu InfChat pilot, K=8, một seed, cùng định nghĩa diện tích của mục 12 (tập câu ngắn tự nhiên giữ nguyên). Mã chấm: `half_area.py` (scratchpad). Dữ liệu: `results/phase_b_half/`.

| Diện tích ở T=L/2 | Dream | LLaDA |
|---|---|---|
| `entropy` mặc định T=0,6 | 0,19 | 0,38 |
| `(ON, ON)` (`alg_temp=1`, `eos35`) | 0,57 (chạm đáy khung 94% câu ngắn) | 0,71 (95%) |
| Trái sang phải T=1 + đầu lọc | 0,98 | 0,92 |
| `entropy` T=1 thô | 1,13 | 1,24, nhưng 65,5% câu lẫn chữ lạ nên bị loại |
| `entropy` `top-k` 20 + đầu lọc | **1,20** [1,15; 1,25] | **1,15** [1,01; 1,23] |

Hiệu diện tích của `top-k` (khoảng tin cậy 95% bootstrap theo câu hỏi): so với mặc định +1,01 / +0,77; so với `(ON, ON)` +0,63 / +0,44; so với trái sang phải T=1 +0,22 [+0,12; +0,37] / +0,23 [+0,03; +0,48]. So với chính nó ở T=L: +0,05 / +0,04, trong khoảng tin cậy, tức T=L/2 không làm mất diện tích.

Điều đọc được:
1. Tiêu chí "diện tích lớn hơn baseline" được thỏa ở T=L/2 bởi `top-k` 20 + đầu lọc + xác suất dừng gốc ở T=1, trên cả hai mô hình. `(ON, ON)` mất diện tích vì trục lặp (`s2` 0,33 / 0,65) và chạm đáy khung.
2. T=1 thô ở Dream tụt trục cụt (`s1` 0,986 → 0,880); `top-k` giữ nó ở 0,971. Ở LLaDA T=1 thô lẫn chữ lạ nhiều hơn khi chạy song song.
3. Giới hạn: `s3` chạm trần 1,0 ở bốn nhánh nên không còn phân biệt được chúng; chưa có Semi-AR, TPP, EGI, DAEDAL trên 30 câu này; chưa có perplexity hay chấm tay; một seed.
4. Hệ quả cho bài: cấu hình thắng chỉ là T=1 + `top-k` + đầu lọc + giữ xác suất dừng gốc. Không cơ chế mới nào của nhóm thêm diện tích ở cả T=L lẫn T=L/2.

