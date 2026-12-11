# 06. Phản biện Đánh giá Reviewer ACL 2027 & Sổ tay Rebuttal (`V3.4.2`)

> **Mục đích tài liệu:** Ghi lại toàn bộ quá trình phản biện đối với bản *"Đánh giá nghiên cứu V3.4.1 dưới góc nhìn reviewer ACL 2027"*, phân tách rõ **những điểm reviewer đánh đúng (đã tiếp thu vào `V3.4.2`)**, **những điểm reviewer bỏ sót hoặc đánh giá lệch so với bằng chứng repo & literature**, và **6 câu trả lời Rebuttal chuẩn bị sẵn cho ARR tháng 01/2027**.

---

## 1. Nhận định Tổng quan về Bài Đánh giá Reviewer ACL 2027

Bài đánh giá về `V3.4.1` là một **bản review chất lượng rất cao, đúng tầm reviewer nghiêm khắc tại ACL Main**:
- **Đánh đúng mạch sống còn của paper:** Khẳng định đúng rằng sức mạnh lớn nhất là phân tích cơ chế *decoding-induced restriction of reachability* (khớp `9.5/10` với Special Theme ACL 2027), không phải bán `SAS + SN-COE` theo kiểu mẹo kỹ thuật (Direction A `6.5/10` vs Direction B `8.5/10`), và chỉ ra đúng 3 điểm cần siết: *(i) cỡ mẫu `val_unseen n=20` chưa đủ lực confirmatory*, *(ii) coupling `LCR` & `T_rank = T_sample` trong `maskgit_plus`*, *(iii) sai số tiềm ẩn của `LockIn Act@4` trên câu ngắn và cách diễn giải `Frac EOS Argmax`*.
- **Tuy nhiên, không thể tiếp thu nguyên văn 100%**, vì bản review có **4 chỗ bỏ sót dữ liệu đã chạy trong repo**, **2 nhận định lệch về mức độ trùng lặp literature**, và **1 mâu thuẫn nghiêm trọng về ngân sách/tiến độ** (`137.35 CU` và `24` ngày còn lại tới `2027-01-04 AoE`) nếu tách thành các vòng thí nghiệm dàn trải theo Priority 0–2.

---

## 2. Bảng Kiểm toán Chi tiết 12 Luận điểm của Reviewer

| # | Luận điểm trong bài Review | Phán quyết | Bằng chứng Repo / Literature Đối chiếu | Hành động Cụ thể trong `V3.4.2` |
| :---: | :--- | :---: | :--- | :--- |
| **1** | **§2.2:** `n=20` prompt trên `val_unseen` mới mang tính exploratory, cần `Phase C` (`95+50`) để thành confirmatory. | **Tiếp thu 100%** | Khớp đúng bản chất `HYPOTHESIS-LOCKED ON VAL (n=20)` trong `V3.4.1`; `0/4` phép thử Card 2 đạt `p_holm < 0.05` ở `n=20`. | Giữ nguyên `Phase C` (`Card 4`) làm trọng tâm sinh tử; dồn CU cho `test_unseen 145q`. |
| **2** | **§2.3:** `SymValidPair` mới kiểm tra văn bản sạch + whole-response cosine, chưa chứng minh *distinct valid ideas*. | **Tiếp thu một phần** *(bổ sung repo)* | Reviewer **bỏ sót** `E6 V2` Tier 2 đã chạy `DeBERTa-v3-large` NLI-Distinct Ideas (`Llama-AR 5.80` vs `LLaDA C00 3.20 / C11 4.50`) và 3 embedder (`0.919–0.981`). | Chạy `DeBERTa` NLI cho Stage 1/Phase B (`0 CU`) + chốt **`Card 5 Option A`** với **2 Strong Judges chuẩn `NoveltyBench v1.1`** (`distinct_k`, `utility_k`, `12/12` gate) + công khai 100% JSONL. |
| **3** | **§3.3:** Không nên nói `EOSER` luôn cải thiện yield vì `C00` cũng có `0` empty trên `CovQA`. | **Phản biện + Chỉnh sắc thái** | Reviewer chỉ nhìn `CovQA` mà **bỏ sót `InfChat T=0.6`**: `C00` cụt nặng (`Short<12w = 65.0% / 68.1%`, `GeoPPL = 39.85 / 42.98`), còn `EOSER` cứu xuống `30.6% / 21.2%` (`GeoPPL = 12.58 / 9.99`). | Khung hóa rõ `I3` là **đánh đổi 2 chiều xuyên tác vụ**: `EOSER` cứu yield open-ended `T=0.6`, nhưng đẩy `Pos0 Step` sớm & làm tụt `CovQA` + tăng `Rep4%`. |
| **4** | **§3.4:** `I4` (`TAPS` pos-0 collapse) nên giữ làm causal case study, tránh quy chụp toàn bộ phương pháp `TAPS`. | **Tiếp thu 100%** | `E3` có bằng chứng nhân quả mạnh (`>110×` tại $s^\star$, veto `74→0`), nhưng đặc thù cho `Dream` trong điều kiện port hiện tại. | Định vị `I4` là **causal case study về độ mong manh của `<eos>`**, ghi rõ phạm vi thử nghiệm. |
| **5** | **§3.5:** `LockIn Act@4` tự động bị kéo gần `1.0` trên các câu trả lời rất ngắn. | **Tiếp thu 100%** | Kiểm tra [TRAJECTORY_MECHANISMS.md](../../results/phase_b_stage1_diagnostics/TRAJECTORY_MECHANISMS.md): `llada_c00` có `ActLen = 2.02 / 1.51`, `sdar` có `ActLen = 3.41`. | Cấm dùng `LockIn Act@4` khi `ActLen < 8`; bổ sung **`order_rank_stability_kendall`** & dùng **`H_order (bits)`** (`0.070–0.373` bits). |
| **6** | **§3.6:** `Frac EOS Argmax = 66%–94%` trên canvas 64 cho đáp án ngắn tự nó không phải bệnh lý. | **Tiếp thu + Đào sâu** | Dữ liệu [TRAJECTORY_MECHANISMS.md](../../results/phase_b_stage1_diagnostics/TRAJECTORY_MECHANISMS.md#L7-L24) cho thấy bản chất bệnh lý nằm ở **thứ tự thời gian**: ở `C00`, **`First EOS Step < Pos0 Step`** (`7.22 < 15.41`, `16.11 < 21.48`). | Chuyển trọng tâm `I6` từ mật độ `<eos>` tĩnh sang **`First EOS < Pos0`** + độ sắc `NonEOS` + `T × Order`. |
| **7** | **§4:** Overlap novelty với *Answer First, Reason Later*, *LCR/TPP*, *OSE*, *Flexibility Trap*, *UNCODE*. | **Phản biện mạnh về Literature** | *Answer First* (`2608.05687`) làm về **CoT math accuracy**, không làm `<eos>`/homogenization; review **bỏ sót `FFS` (`2610.24795`) & `RPD` (`2609.36452`)**; và **`Task 5A` (`22→48`) + `SDAR` (`9.6%`) bác bỏ trực tiếp khẩu hiệu của `OSE`**. | Cập nhật bảng định vị `§2` chính xác tuyệt đối, thêm đối chứng `FFS`, `RPD`, và biến `OSE` thành bằng chứng củng cố luận điểm của ta. |
| **8** | **§5.1 & Priority 0:** `maskgit_plus` dùng `LCR`; lo ngại *"liệu `TPP` có tự giải quyết phần lớn coverage gap?"*. | **Phản biện bằng `WS-2` + Chạy `Gate B1` gọn** | Toy model $p(B)^N$ **bỏ qua thực tế `<eos>` $p_{\max}\approx 0.99$** và bỏ qua **`WS-2`** (`TPP OFF` vẫn cắt cụt `87.5%/68.8%`, `Cov NormRec = 0.212/0.250`; `TPP+eos35` nổ `Rep4 = 20.6%/10.2%`). | Gộp kiểm chứng `2×2` `{LCR, TPP} × {Det, SN-COE}` vào **`Gate B1` (`~5 CU`)** đầu Phase B thay vì dựng Phase A mới. |
| **9** | **§5.2:** `sample_probs` bị dùng chung cho cả sampling token lẫn xếp hạng vị trí (`T_rank = T_sample`). | **Tiếp thu 100%** | Xác nhận trực tiếp tại [src/llada_sampler.py](../../src/llada_sampler.py#L129-L143) và [src/model_loader.py](../../src/model_loader.py#L288-L320). | Thêm `--rank-temperature` (`Task 1.2`) và chạy đối chứng `T_rank=0.6, T_sample=1.0` trên `LLaDA-Inst` ở `Gate B1`. |
| **10** | **§5.3 & Priority 1:** `Order-Only` vẫn có thể đổi context và ảnh hưởng gián tiếp `<eos>` ở bước sau; đề xuất fork 4 nhánh mới. | **Tiếp thu hạn chế + Không chạy lại** | `WS-3 BF16 / E7` **đã thực hiện** 3-arm matched-state fork (`15 InfChat + 15 CovQA`, `n=60` rollouts) và chứng minh đổi `<eos> → content` (`Branch C`) kéo `ActLen 6.3→27.9` nhưng nhóm đáp án hầu như đứng yên (`16→18`). | Ghi nhận trung thực rò rỉ gián tiếp ở `Order-Only` (như `Dream ΔEOS = +7.33` đã phân tầng), giữ `WS-3` làm bằng chứng gốc, không đốt CU dựng lại Priority 1. |
| **11** | **§6 & §7:** Gộp `SAS + SN-COE` dễ bị chê thiếu algorithmic novelty; nên định vị Direction B (Mechanism-centric). | **Tiếp thu 100%** | Hoàn toàn đúng với tiêu chí ACL 2027 Special Theme. | Đóng khung bằng nguyên lý thống nhất ***Confidence-Role Entanglement*** (`§1–§6`), định vị `SAS + SN-COE` là phép gỡ rối tối giản kiểm chứng cơ chế. |
| **12** | **§8 & §9:** Khuyên làm Priority 0–3 đầy đủ + 10 baseline + Non-Inferiority check cho Accuracy. | **Tiếp thu Non-Inferiority; Tái cân đối CU** | Quỹ còn `137.35 CU`, còn `24` ngày. Chạy cả 10 baseline lên `test_unseen` sẽ đội chi phí quá biên an toàn. | Khóa **Non-Inferiority $\delta_{\text{NI}} = -0.03$**; chạy Baseline 3 Tầng trên `val_unseen` (`Card 3`) rồi **sàng lọc 7–8 comparator mạnh nhất** cho `test_unseen`. |

---

## 3. Phân tích Chuyên sâu 5 Phản biện Kỹ thuật Cốt lõi

### 3.1 Vì sao Toy Model $p(B)^N$ trong §5.1 không đồng nghĩa `TPP` sẽ tự xóa sạch Coverage Gap?
- **Lập luận của reviewer:** Với $N=4$ vị trí content cân bằng cùng $P(B)=0.2$, `LCR` ép xác suất commit token đuôi $B$ xuống $0.2^4 = 0.16\%$, trong khi `TPP` giữ nguyên $20\%$.
- **Thực tế trong dLLM Instruct (`WS-2`):** Trong [PHASE_A5_PLUS_REPORT.md](../PHASE_A5_PLUS_REPORT.md#L48-L98), `TPP` **đã được chạy** trên `fm4_30` ở cả `T=L` và `T=L/2`:
  - `TPP (OFF, OFF)` (`T=L`): `Dream` cắt cụt **`87.5%`**, `Cov NormRec = 0.212` (bằng đúng `maskgit_plus = 0.212`), `ValidPair = 0.014`; `LLaDA` cắt cụt **`68.8%`**, `Cov NormRec = 0.250` (vs `maskgit_plus 0.237`, `(ON, ON) 0.375`).
  - Ngay cả khi ghép `eos35`, `TPP + eos35` vẫn chỉ đạt `Cov NormRec = 0.237 / 0.237` và nổ `Rep4% = 20.6% / 10.2%`.
- **Nguyên nhân cơ chế:** Trên canvas Instruct, cuộc đua top-$k$ không diễn ra giữa $N$ vị trí content cân bằng, mà giữa **các vị trí `<eos>` có `max_prob ≈ 0.99`** (thắng cả dưới `TPP` lẫn `LCR`) với các vị trí content.
- **Cách giải quyết triệt để (`Gate B1`):** Không tranh luận suông — chạy đối chứng `2×2` `{LCR, TPP} × {Det, SN-COE}` ngay trên nền dừng sạch (`C10`/`SAS`) tại đầu Phase B để định lượng chính xác phần đóng góp của `TPP` vs `Order`.

### 3.2 Đảo ngược Đe dọa Novelty từ `OSE` (*Sample the Order, Not the Token*, ICLR 2027 sub)
- **Thực trạng mã nguồn:** `select_nonstop_positions` ([src/llada_sampler.py](../../src/llada_sampler.py#L86-L87)) dùng `torch.multinomial(softmax(scores / tau), k, replacement=False)` — về mặt toán học **chính là lấy mẫu Plackett–Luce không hoàn lại** như `OSE`.
- **Vì sao `V3.4.1` không bị `OSE` đè bẹp, mà ngược lại phản biện chính `OSE`:**
  1. `OSE` khẳng định *"chỉ cần sample order bằng Plackett–Luce mà không cần tăng token temperature"*. Dữ liệu của ta cho thấy luận điểm đó **chỉ đúng một phần trên reasoning đáp án dài có độ bất định sẵn**, nhưng **thất bại trên `LLaDA-Inst T=0.6`** (`CovQA K=32: 22→26`, `InfChat SVP: 0.133→0.136`). Chỉ khi **tăng cả token temperature (`T=1.0`) + Order** (`Task 5A`), `LLaDA-Inst` mới mở bùng **`K=32: 22 → 48` (`>2×`)** mà `ΔEOS = -0.44`.
  2. Thang Plackett–Luce cố định của `OSE` **không bất biến xuyên kiến trúc**: `alg_temp = 0.20` đảo `92.9%` vị trí trên `Dream` (làm trễ EOS `+7.33` bước & tụt Acc `-3.75%`) nhưng chỉ đảo `9.6%` trên `SDAR` (`28→28`).
- **Với *Answer First, Reason Later* (`arXiv:2608.05687`):** Đã kiểm chứng bài này xử lý thứ tự *answer vs CoT reasoning* để tránh tụt accuracy toán học (GSM8K/MATH-500), **không** xử lý `<eos>` canvas dominance hay epistemic/open-ended homogenization. Ngược lại, trong `§2 Related Work` cần đối chiếu kỹ hơn với **`FFS` (`arXiv:2610.24795`)** và **`RPD` (`arXiv:2609.36452`)**.

### 3.3 Giải mã `First EOS < Pos0` cho §3.3 và §3.6
- Reviewer chỉ ra rất đúng rằng `Frac EOS Argmax = 94%` tự nó có thể chỉ phản ánh câu trả lời ngắn trên canvas 64.
- Bằng chứng bổ sung từ [TRAJECTORY_MECHANISMS.md](../../results/phase_b_stage1_diagnostics/TRAJECTORY_MECHANISMS.md#L7-L24) giải quyết sạch phản biện này:
  - Ở `C00`, `First EOS Step` diễn ra **trước** `Pos0 Step`: `dream_c00_t06` (`7.22 < 15.41`), `dream_c00_t10` (`13.90 < 18.76`), `llada_c00_t06` (`16.11 < 21.48`), `llada_c00_t10` (`16.96 < 29.14`), `sdar` (`12.56 < 12.74`).
  - Trong khi ở **Base models**, không có hiện tượng ép sớm tương tự theo kiểu `EOS Argmax = 0.941` (`Frac EOS Argmax = 0.000`, `First EOS >= Pos0`).
  - Điều đó chứng minh sự thống trị của `<eos>` mang tính bệnh lý ở **trình tự thời gian**: decoder **chốt ranh giới kết thúc trước khi mở token nội dung đầu tiên**, khóa chặt kích thước khung trả lời ngay từ các bước đầu!

### 3.4 & 3.5 Cân đối Ngân sách `137.35 CU` & Tránh lặp lại `WS-3 BF16 / E7`
- Trong [04_GATE_G1_...md](04_GATE_G1_VERDICT_AND_PHASE_BC_ROADMAP_V3.4.2.md#L64-L90), quỹ còn `137.35 CU` cho `24` ngày tới `2027-01-04 AoE`.
- `WS-3 BF16 / E7` ([PHASE_A_FINAL_REPORT.md](../current/PHASE_A_FINAL_REPORT.md#L86)) đã chạy fork tại trạng thái ghép cặp `(x_t, i*)` trên `30` prompt (`15 InfChat + 15 CovQA`) với `n=60` rollouts. Do đó, gộp Priority 0 + §5.2 vào **`Gate B1 (~5–7 CU)`** ở đầu Phase B và **sàng lọc comparator trước khi mở `test_unseen`** là phương án duy nhất vừa giải quyết sạch các confound cơ chế, vừa bảo đảm còn **`~20–46 CU` đệm** để hoàn tất `Phase C` đúng hạn.

---

## 4. Đồng bộ với Session Song song: Vì sao Chốt `Card 5 Option A` & Baseline 3 Tầng?

- **Tại sao chốt `Option A` (Zero Human Table, 100% Verifiable Multi-Judge Audit):**
  - Trong bối cảnh 2025–2026, thuê crowdworker ngoài dễ gặp *annotator AI-spam*, còn nếu quy trình tuyển người ngoài không có kiểm toán phức tạp (với chi phí và thời gian gấp rút trong 24 ngày) thì Reviewer ACL dễ nghi ngờ tính khách quan.
  - `CoverageQA` (ground truth đa nhóm + 4-matcher `0.53%` gap + `DeBERTa` NLI) và `Short-Answer` (luật tất định) đã **khách quan 100% bằng code**.
  - Với riêng `INFINITY-CHAT100`, `Option A` dựng hàng rào kiểm chứng không thể làm giả: **3 họ embedder** ($\rho = 0.92\text{–}0.98$) + **`DeBERTa-v3-large` NLI-Ideas** + **2 Strong LLM Judges thuộc 2 họ độc lập** (`Qwen2.5-72B/Llama-3.3-70B` + `GPT-4o/Gemini`) theo chuẩn **`NoveltyBench v1.1`** (với bằng chứng ARI `0.90–0.97` so với con người) **bắt buộc vượt `12/12` adversarial gate** + **công khai 100% JSONL đầu ra `test_unseen`** và **bảng ví dụ nguyên văn** trong `§7`.
- **Tại sao Baseline 3 Tầng là nước đi chiến lược:**
  - Tầng 1 (`C00`, `origin`, `C10`, `TAPS`, `OSE`-style Order-Only, `TPP`, `EGI`, `DAEDAL`, `ReMDM-cap`, `SAS+SN-COE`) khóa chặt phạm vi *`i.i.d.`, matched-NFE*.
  - Tầng 2 (`Self-Repulsive SR` + `SAS+SN-COE+SR` + `AR Twins`) đặt ở khối `\midrule` riêng cho thấy: phương pháp `i.i.d.` của ta thu hồi được bao nhiêu % khoảng cách tới *coupled-batch* `SR` mà không cần giao tiếp giữa các mẫu, **và có cộng dồn trực giao với `SR` khi bật batching**.

---

## 5. Pre-Emptive ACL ARR Rebuttal Playbook (6 Q&A Chuẩn bị Sẵn)

1. **Q1 (*LCR vs TPP*): *"Gain từ Order-Only có phải thực chất đến từ việc nới lỏng LCR confidence filtering (`chosen_sample_probs`) thay vì mở khóa thứ tự?"***
   - **Trả lời chuẩn:** *"Trong `WS-2` (`T=L` và `T=L/2`), `TPP (OFF)` vẫn bị cắt cụt `68.8%–87.5%` và `TPP + eos35` làm `Rep4%` vọt lên `10.2%–20.6%`, vì các ô `<eos>` có $p_{\max}\approx 0.99$ thắng cả `TPP` lẫn `LCR`. Hơn nữa, tại `Gate B1`, chúng tôi tách trực giao `{LCR, TPP} × {Deterministic, SN-COE}` trên cùng cơ chế dừng và đặt `SAS + SN-COE` lên đúng nền sạch hơn đã được kiểm chứng."*
2. **Q2 (*OSE / Novelty*): *"Cơ chế Plackett–Luce order sampling giống với OSE (ICLR'27 sub) và EGI/RPD — đóng góp mới là gì?"***
   - **Trả lời chuẩn:** *"Chúng tôi đóng khung đóng góp theo **Confidence-Role Entanglement** chứ không phải một heuristic chọn thứ tự đơn lẻ. Thứ nhất, chúng tôi chỉ ra nghịch lý thời gian `First EOS Step < Pos0 Step` ở `C00` và cái giá hai chiều của `EOSER` (`Pos0` sớm, `Rep4` tăng, khóa `Dream T=1.0`). Thứ hai, chính `Task 5A` (`LLaDA T=0.6` kẹt trần vs `T=1.0 × Order` bật `22→48`) và sự lệch thang trên `SDAR` (`9.6%` vs `Dream 92.9%`) bác bỏ giả định 'chỉ cần sample order, giữ nguyên token temp và một thang nhiễu cố định' của pure Plackett–Luce (`OSE`)."*
3. **Q3 (*Zero Human Table / Option A*): *"Vì sao tác vụ mở `INFINITY-CHAT100` không có bảng Human Evaluation?"***
   - **Trả lời chuẩn:** *"Chúng tôi chọn minh bạch tái lập tuyệt đối thay vì một bảng human eval quy mô nhỏ khó kiểm chứng: 2/3 benchmark của paper (`CoverageQA` và `Short-Answer`) đã có ground truth/luật tất định; trên `INFINITY-CHAT100`, chúng tôi báo cáo đồng thuận của 3 họ embedder độc lập, `DeBERTa-v3-large` NLI-Distinct Ideas, và 2 Strong LLM Judges độc lập (Open-Weight 70B + Frontier API) theo rubric `NoveltyBench v1.1` (`distinct_k`, `utility_k`) đều qua `12/12` adversarial gate, kèm công khai 100% JSONL `test_unseen` và ví dụ đối chiếu nguyên văn."*
4. **Q4 (*Statistical Power & Quality Preservation*): *"Các chỉ số Phase A mới đo trên `n=20` và việc Accuracy không có `p < 0.05` chưa đủ chứng minh bảo toàn chất lượng."***
   - **Trả lời chuẩn:** *"Đúng — trong paper mọi tuyên bố trên `n=20` được tách riêng là phân tích chẩn đoán trên `val_unseen`; toàn bộ kiểm định confirmatory (`p_holm`, Equal-Hit Rarefaction) được chạy một lần duy nhất trên `test_unseen (95 CovQA + 50 InfChat)` và `short_test (30q)`. Riêng bảo toàn Accuracy được kiểm định bằng **Paired Non-Inferiority** với biên tiền đăng ký $\delta_{\text{NI}} = -0.03$ trên CI 95% ghép cặp."*
5. **Q5 (*`LockIn Act@4` & `Frac EOS Argmax`*): *"Một câu trả lời factual dài 2–3 token tất nhiên có `LockIn Act@4 ≈ 1.0` và >90% ô `<eos>`, vậy sao gọi là collapse?"***
   - **Trả lời chuẩn:** *"Chúng tôi không dùng `Frac EOS Argmax` hay `LockIn Act@4` trên chuỗi `ActLen <= 4` làm bằng chứng collapse. Bằng chứng khóa quỹ đạo trên chuỗi ngắn dựa vào `H_order (bits)` và `Kendall rank stability` trên vùng tiền-`<eos>`; còn bằng chứng bệnh lý của `<eos>` dựa vào **thứ tự cam kết theo bước (`First EOS Step < Pos0 Step`)** và kết quả can thiệp `EOS` + `Order` giúp khôi phục thêm nhiều đáp án hợp lệ khác nhau ở cùng `Per-Draw Accuracy` (Equal-Hit Rarefaction)."*
6. **Q6 (*`TAPS` & `EOSER` Fairness*): *"Lỗi sập rỗng `TAPS` trên `Dream` có phải do port sai không?"***
   - **Trả lời chuẩn:** *"Chúng tôi công bố minh bạch đây là controlled port trong điều kiện `maskgit_plus` `L=64/128` và đóng gói `I4` như một causal case study về độ nhạy của `<eos>` tại vị trí `0` đúng bước khởi phát $s^\star$ (`P(stop@0)` nhảy `>110×`, veto duy nhất `pos-0` khôi phục `74→0`). Phương pháp đề xuất `SAS + SN-COE` không dùng nhiễu prompt của `TAPS` và vượt `C10 (EOSER)` một cách độc lập với case study này."*
