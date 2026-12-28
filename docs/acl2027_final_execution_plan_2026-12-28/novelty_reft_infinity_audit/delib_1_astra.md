# Phản biện bổ sung — Senior Reviewer / Area Chair

**Lá phiếu của tôi: đảo quyết định `2–1` trước đây, chọn `Branch-Point Alignment` làm giả thuyết trung tâm, chọn `IC-C`, và không đặt cược mục tiêu `4.0` vào deadline `04/01`.**

Điểm yếu lớn nhất hiện nay là khoảng cách giữa điều bài báo muốn chứng minh và điều thiết kế thực nghiệm hiện tại có thể nhận diện được. Thêm `REFT` khiến khoảng cách này trở thành vấn đề sống còn về novelty.

Toàn bộ nhận định dưới đây dựa duy nhất trên dossier được chỉ định. Các ngưỡng PASS/STOP và phần ngân sách bổ sung là đề xuất của tôi, chưa phải kết quả thực nghiệm.

## 1. Novelty trước `REFT + EGI + FFS`

### 1.1. Bỏ phiếu lại — **CÓ**

`REFT` đánh sập phương án sử dụng **`First-Content-Token Commitment` như đóng góp khoa học trung tâm** cho mục tiêu `Clear 4.0–4.5`.

Ba công trình đã chiếm ba thành phần quan trọng nhất của câu chuyện cũ.

- **REFT** đã xác lập first-token concentration, leverage đối với continuation và giá trị của việc phân bổ exploration budget tại token đầu.
- **EGI** đã chuyển trọng tâm sang MDLM, chỉ ra tác hại của confidence filtering và lợi ích của exploration ngay bước đầu.
- **FFS** đã tiến thêm một bước về mặt cơ chế, chỉ ra rằng context được commit trước có thể áp đặt thiên lệch lên semantic fork.

Việc Albert No đồng tác giả `REFT` và `EGI` làm tăng khả năng reviewer nhận ra sự liên tục giữa hai hướng nghiên cứu. Tuy nhiên, chính sự chồng lấn khoa học mới quyết định lá phiếu.

Đổi `<think>` thành first content token, đổi RLVR thành factual QA và đổi `Pass@k` thành coverage vẫn để lại một đóng góp ứng dụng có ích. Tôi sẽ chấm novelty khoảng `2.5–3.0`, khó đạt `4.0`.

### 1.2. Core Insight cần bảo vệ

> **Answer collapse in MDLMs depends on the alignment between commitment order and the location at which valid answer alternatives diverge. Committing downstream context before that divergence can selectively suppress otherwise valid alternatives.**

Đóng góp mạnh nhất nằm ở **sự tương tác giữa vị trí phân nhánh, thứ tự commit và phân phối xác suất trên các nhóm đáp án hợp lệ**.

| REFT | EGI | FFS | Bài của ta |
|---|---|---|---|
| **1. Exploration locus** — First token cố định sau `<think>` | Masked position có entropy lớn nhất | Semantic fork định trước | Vị trí phân kỳ `b` thay đổi theo prompt giữa các valid alternatives |
| **2. When** — Phân bổ rollout ngay lúc bắt đầu | Step 1 exploration, sau đó TPP | Quyết định fork trước context gây bias | Đo tác động của commitment trước, tại và sau `b`, bao gồm downstream-before-branch |
| **3. Estimand** — Rollout diversity, `Pass@k` | Rollout diversity, `Pass@k` | Semantic bias, stereotype/opinion diversity | Conditional collision, valid-group mass, trajectory \(H_t,N_{\mathrm{eff},t}\), paired suppression |
| **4. MDLM vs AR** — AR left-to-right | Arbitrary-order sampling, LCR | Confidence-based peeking trong MDLM | MDLM cho phép commit token bên phải khi `b` còn masked. AR chuẩn không có trạng thái này |
| **5. Falsifiable prediction** — Đa dạng hóa first token cải thiện rollout | High-entropy-first phục hồi flexibility | Fork-first giảm context-induced bias | Khi `b>1`, lợi ích exploration dịch theo `b`. Downstream commit làm giảm support của valid alternatives trước khi `b` được quyết định |

**Đối thủ nguy hiểm nhất thực ra là `FFS`.** Nếu chỉ chứng minh rằng semantic fork cần được quyết định sớm, reviewer hoàn toàn có thể coi đây là một replication trên factual QA.

Phần có khả năng tách biệt là phát hiện **fork biến thiên tự nhiên**, đo **mức độ và thời điểm mất valid support**, sau đó kiểm chứng bằng intervention phi-oracle. Chưa có căn cứ gọi insight này là bất khả xâm phạm trước khi các phép thử đó PASS.

### 1.3. Introduction — đúng bốn câu

> Kim and No (REFT) show that diversifying the first token can substantially alter autoregressive reasoning trajectories, even when that token carries little task-specific information. Jeon et al. (EGI) identify confidence-based filtering as a source of reduced exploration in diffusion language models, while Che et al. (FFS) show that early contextual commitments can bias predefined semantic forks. These findings motivate a question about answer-level homogenization: does the location of effective exploration track where valid alternatives diverge, and can downstream commitments suppress those alternatives before that divergence is resolved? We investigate this question through naturally shared answer prefixes, controlled commitment-order interventions, and trajectories of probability mass over valid answer groups.

## 2. Infinity-Chat — giữ bằng chứng, hạ đúng cấp độ

### 2.1. Vì sao chưa chứng minh được long-output diversity?

Tác giả có lý khi lo ngại việc loại bỏ toàn bộ dữ liệu ngoài factoid QA. Tuy nhiên, `Infinity-Chat` hiện tại trả lời một câu hỏi hẹp hơn đáng kể.

**Thứ nhất, long canvas chưa đồng nghĩa với long output.** Canvas dài `128` token nhưng median output của `SCOUT` chỉ đạt `24/21` từ trên LLaDA/Dream, so với `30/21.5` của `EGI` và `10/9` của `Det`.

**Thứ hai, SVP tăng chủ yếu đi kèm cải thiện usability.**

- `SVP` tăng `+0.022 [0.007, 0.038]` và `+0.024 [0.008, 0.041]`.
- `Usable pairs` tăng `+9.2 [4.5, 14.5] pp` và `+7.6 [2.6, 12.6] pp`.
- `Distance` trong các cặp usable thay đổi `−0.003/+0.010`, cả hai CI đều chứa 0.

Vì SVP gán `0` cho cặp broken, giảm broken tự nó đã có thể nâng SVP. Chưa có bằng chứng thống kê đủ mạnh cho semantic diversity có điều kiện.

**Thứ ba, attribution của SCOUT gần như sụp đổ.** Self-check chỉ hoạt động trên `6/50` và `1/50` prompt, tương ứng tắt `88%/98%`. Riêng prefix preference đã nâng usable pairs `11.96/12.07 pp`. So với ordinary prefix sampling, full SCOUT còn giảm `3.14/3.39 pp` usable pairs.

**Thứ tư, trade-off đáng kể.** Strict-format compliance giảm `100% → 94.5%` và `95.6% → 84.6%`. Dataset cũng không có ground-truth branch point.

Giữ nguyên trong Main khiến reviewer có thể kết luận nhóm tác giả đang dùng một composite metric để che sự thiếu bằng chứng về cơ chế và chất lượng đầu ra.

### 2.2. Lá phiếu duy nhất — **IC-C (Hybrid)**

Giữ tối đa hai câu Main về `Infinity-Chat`, một bảng Appendix công khai `SVP`, conditional `Distance`, usability, self-check activation, prefix-only control và format compliance.

Giá trị khoa học còn lại rất đáng giữ. Khi chuyển sang open-ended generation, continuation order có thể ảnh hưởng mạnh tới khả năng sinh output sử dụng được. Đây là **Boundary Condition** hữu ích cho câu chuyện về commitment order.

Đồng thời, bắt buộc bổ sung một tác vụ **constrained multi-solution path generation**.

- Sinh đường đi hợp lệ trên graph/grid có nhiều đường tối ưu, với output gồm `12–32` hành động.
- Verifier xác định kiểm tra từng bước, đích đến và độ dài tối ưu.
- Tạo các instance có đoạn đường chung tự nhiên trước khi phân nhánh, không ép generated prefix.
- Nhóm lời giải theo hành lang hoặc nhánh đường đi có ý nghĩa cấu trúc, tránh đếm khác biệt format thành diversity.

Tác vụ này kiểm tra trực tiếp khả năng duy trì nhiều lời giải hợp lệ qua một chuỗi quyết định dài hơn. Nếu PASS, có thể bảo vệ **multi-token, non-factoid generality**. Claim về long-form open-ended semantic diversity vẫn phải để ngỏ.

## 3. Phá Catch-22 — sửa tối thiểu `#0–#6`

### `#0–#1` — Giữ nguyên, đưa về đúng vai trò

Vá toàn bộ mười nhóm lỗi trước khi diễn giải bất kỳ effect size nào. Riêng alias bug ảnh hưởng `106/3,150` alias trên `40/95` câu `test_unseen`, đủ lớn để làm thay đổi kết luận về valid-group coverage.

Giữ `List-only`, `Prompt-5`, `EGI`, clean latency và kết quả âm. Với replay `64.08/1.85` so với Full `63.50/1.87`, nhanh hơn `6.6–7.2×`, không còn lý do để đặt verification pipeline ở trung tâm.

### `#2` — Thăng Late-Context Backward Suppression thành thí nghiệm chủ lực

Tách hai câu hỏi vốn đang bị trộn lẫn. **Token nào được khám phá? Thông tin nào đã được commit trước khi khám phá token đó?**

Từ cùng một trạng thái có `b` còn masked, randomize ba intervention với ngân sách tương đương.

1. Commit tại `b` trước.
2. Commit downstream context có khả năng phân biệt các alternative trước `b`.
3. Commit matched control context ít mang thông tin phân biệt trước `b`.

Giữ schedule, số lần forward, sampling parameters và continuation policy đồng nhất trong phạm vi intervention cho phép. Dùng `k=1`, tách riêng bước parallel commit `31→32`, tối thiểu ba fresh seeds.

Tại từng trạng thái, dùng independent continuation rollouts để ước lượng \(p_{g,t}\), rồi tính

\[
M_t=\sum_g p_{g,t},\qquad
\pi_{g,t}=\frac{p_{g,t}}{M_t},
\]

\[
H_t=-\sum_g\pi_{g,t}\log\pi_{g,t},\qquad
N_{\mathrm{eff},t}=e^{H_t},\qquad
C_t=\sum_g\pi_{g,t}^2.
\]

Báo cáo riêng trạng thái \(M_t=0\). Entropy giảm đơn thuần có thể xuất hiện do conditioning bình thường. Phải chứng minh **excess suppression so với matched control**, đồng thời theo dõi valid mass để phân biệt mất alternative với sinh output sai.

Đây là contrast đặc thù MDLM mạnh nhất trước `REFT`. Đối với `FFS`, giá trị bổ sung nằm ở trajectory định lượng trên tập valid solutions.

### `#3` — Natural Shared-Prefix Crossover trở thành bắt buộc

`CoverageQA` có `87/88` câu nhánh tại token 1. Diagnostic later-branch có `19/20` câu ép prefix. Natural QAMPARI hiện chỉ đạt `−0.002/+0.043`, hai CI chứa 0, với `14/166` và `30/166` cặp đủ hits.

**Hiện chưa có bằng chứng xác nhận Branch-Point Alignment.**

Khóa trước `N≥80` câu natural `b>1` nếu khả thi, có stratum `b=1` đối chứng. So sánh `1`, `b`, `b+1` với cùng exploration budget, thêm phân tích theo vị trí tuyệt đối để loại trừ giải thích đơn giản rằng một token muộn cố định luôn tốt hơn.

Primary endpoint là paired valid-group coverage hoặc collision đã đăng ký trước. Bootstrap theo prompt, không coi draws là independent observations.

Nếu `b` không thắng cả `1` lẫn `b+1`, phải hạ claim về localization. Nếu chỉ thắng `1`, dữ liệu mới chứng minh lợi ích của delayed exploration.

### `#4–#6` — Chuyển ngân sách sang ba phép thử quyết định

- **Reference-free \(\hat b\)** — Dùng independent pilot samples tạo token trie, chọn vị trí phân kỳ sớm nhất vượt ngưỡng support khóa trên dev. Không dùng reference, verifier hoặc evaluation draws để chọn vị trí. Tính cả pilot cost. Oracle `b` chỉ dùng cho diagnosis.
- **AR / REFT-style counterfactual** — Đưa `#5` lên trước `#4`. Chạy Qwen2.5-7B-Inst với standard sampling và uniform top-\(N\) first-token allocation, thêm branch-position allocation dưới prefix sinh tự nhiên. Nếu AR cũng có crossover, thừa nhận phần đó là hiện tượng chung. Novelty MDLM phải dựa vào backward intervention.
- **Multi-token verifier task** — Tách khỏi gói `#6` kéo dài nhiều tuần, chạy trước cross-family expansion. Giữ `#4` clean held-out, hoãn calibrated gating nếu không phục vụ kiểm định cơ chế.

Main chỉ cần một bảng fair comparison, một hình crossover, một hình suppression trajectory và một bảng transfer. Gộp ablation theo giả thuyết, tránh xây thêm một Appendix cho từng decoder.

## 4. Lộ trình `4.0` và `4.5`

### 4.1. Deadline `2027-01-04 AoE` — **KHÔNG**

**Trần thực tế tôi dự báo là `3.5/5`, mức kỳ vọng `3.0–3.5`.**

Từ snapshot `28/12`, nhóm còn khoảng tám ngày. GPU-giờ có thể đủ cho một số run, nhưng việc xác minh lại mười nhóm lỗi, tuyển natural shared-prefix, thiết kế intervention, kiểm tra estimator và xử lý null results tạo thành chuỗi phụ thuộc khó nén.

Nếu `#3` hoặc suppression thất bại, thêm tài nguyên cũng không tự tạo ra novelty. Đây là rủi ro khoa học.

### 4.2. Gói thực nghiệm đề xuất

Quy ước `B` là B200 GPU-giờ, `R` là 3090 GPU-giờ. Các mốc dưới đây là ngân sách kế hoạch và ngưỡng quyết định đề xuất. CI mặc định `95%` theo prompt, hiệu chỉnh multiplicity cho primary contrasts.

| TN | Gói tối thiểu `4.0` | Gói trọn vẹn `4.5` | Thời gian dự kiến | PASS / STOP |
|---|---:|---:|---|---|
| `#0` Forensic repair | `0.5–4 B` | `0.5–4 B` | 1–2 ngày | `0` alias round-trip lỗi, `0` baseline vô danh, `0` latency conflict. STOP nếu chưa sạch |
| `#1` Fair comparison | `4–8 B` | `4–8 B` | 1–2 ngày | `100%` arm khai báo config, `0` test-tuned parameters, `100%` negative results công khai |
| `#2` Timing + suppression | `10–22 B` | `10–22 B` | 3–5 ngày | `≥3` seeds, excess suppression giảm \(N_{\mathrm{eff}}\) `≥10%` so với control, CI loại 0 trên hai MDLM. STOP claim nếu không tái lập |
| `#3` Natural crossover | `6–12 B` | `6–12 B` | 3–7 ngày | `N≥80`, `0` forced prefix, `b` thắng cả hai control với CI loại 0 trên pooled analysis và cùng dấu hai model. `4.5` yêu cầu CI riêng từng model loại 0 |
| `#4` Locked held-out | `16–18 B` | `16–18 B` | 2–4 ngày | `N≥150`, overlap `0%`, giữ `≥70%` effect cơ chế trên dev, CI loại 0. STOP generalization nếu đảo dấu |
| `#5` AR counterfactual | `≤4 R` | `10–12 R` | 1–3 ngày | `≥1/2` AR models tương ứng hai mức, `≥3` seeds, matched rollout budget. STOP claim MDLM-exclusive nếu contrast tương ứng xuất hiện trên AR |
| `#6a` Verifier task + \(\hat b\) | `12–24 B` | `12–24 B` | 1–2 tuần | `N≥100`, median `≥12` actions, \(\hat b\) giữ `≥70%` oracle gain, CI gain loại 0, validity giảm `≤2 pp` |
| `#6b` Cross-family + rescue | Hoãn | `18–36 B` | 2–5 tuần | `≥1` MDLM family mới, replication crossover và suppression cùng dấu, CI loại 0, rescue `≥50%` phần support mất đi |
| **Tổng** | **`48.5–88 B + ≤4 R`** | **`66.5–124 B + 10–12 R`** | **Khoảng 3–4 / 5–8 tuần**, có chạy chồng | **Không thăng claim khi primary test thất bại** |

Ngân sách `#2` đã cộng `4–8 B` cho intervention mới. `#6a/#6b` phân bổ lại tổng `30–60 B` hiện có. Cần pilot để xác nhận chi phí continuation rollouts và statistical power. `N≥80` là ngưỡng tuyển mẫu đề xuất, không bảo đảm đủ power.

**`4.0`** đòi hỏi một phát hiện cơ chế đáng tin cậy, có phản chứng và transfer ngoài factual QA. **`4.5`** cần thêm replication độc lập trên kiến trúc khác và causal rescue phi-oracle đủ mạnh. Không mức nào có thể được bảo đảm trước khi nhìn thấy kết quả.

## 5. Danh sách CẮT / CẤM bổ sung

1. **CẤM** làm lại toàn bộ `Infinity-Chat` hoặc mở thêm 3–4 benchmark chat để tìm metric thuận lợi.
2. **CẤM** biến SCOUT thành `REFT` phiên bản diffusion bằng cách tối ưu top-\(N\), temperature và first-token allocation thành một decoder mới.
3. **CẤM** dùng forced prefix, LLM-generated examples hoặc lọc theo observed gain để cứu natural crossover.
4. **CẤM** sử dụng oracle `b` trong inference rồi báo cáo như phương pháp triển khai được.
5. **CẤM** diễn giải entropy giảm, SVP tăng hoặc output dài hơn thành bằng chứng độc lập về semantic diversity.
6. **CẤM** ưu tiên Bayes gating, verifier sophistication hoặc thêm model trước khi `#2–#3` có kết luận.
7. **CẤM** đổi primary endpoint sau khi xem kết quả, giấu null results hoặc phục hồi claim SOTA khi một bảng phụ thắng baseline.

---

**Kết luận AC:** Tôi sẽ giữ tiêu đề *First Token, Last Choice?* nếu dấu hỏi thực sự dẫn đến một phép kiểm định có khả năng bác bỏ giả thuyết first-token. Nếu natural crossover và backward suppression cùng PASS, bài báo có cơ hội trở thành một nghiên cứu cơ chế đáng nhớ cho Special Theme. Nếu cả hai thất bại, cần chấp nhận rằng đóng góp hiện tại chưa đạt `Clear 4.0`, kể cả khi SCOUT cải thiện một số metric.