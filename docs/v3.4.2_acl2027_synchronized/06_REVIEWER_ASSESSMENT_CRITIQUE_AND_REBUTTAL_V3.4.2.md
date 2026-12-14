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
  - Trong khi ở **Base models**, `Frac EOS Argmax = 0.000` (tuy lưu ý minh bạch rằng `llada_base_c00_t10` vẫn có `boundary_eos = 8.90 < Pos0 = 10.84`, nên không khẳng định hiện tượng này vắng mặt 100% ở Base).
  - Hơn nữa, $t_{\mathrm{EOS}} < t_{\mathrm{pos0}}$ chỉ là **chỉ dấu chẩn đoán** — việc phân biệt *benign EOS* với *harmful EOS* cần dựa trên kết quả can thiệp đối chứng xem có khôi phục được valid modes hay không (kèm tách rõ `earliest_eos` vs `boundary_eos` ở Wave 0).

### 3.4 & 3.5 Cân đối Ngân sách `137.35 CU` & Tránh lặp lại `WS-3 BF16 / E7`
- Trong [04_GATE_G1_...md](04_GATE_G1_VERDICT_AND_PHASE_BC_ROADMAP_V3.4.2.md#5-experiment-ledger-thứ-tự-cắt-giảm-cu--lịch-24-ngày-13735-cu), quỹ còn `137.35 CU` cho `24` ngày tới `2027-01-04 AoE`.
- `WS-3 BF16 / E7` ([PHASE_A_FINAL_REPORT.md](../current/PHASE_A_FINAL_REPORT.md#L86)) đã chứng minh nhân quả `<eos>` lên dynamics/active length trên `30` prompt (`15 InfChat + 15 CovQA`, `n=60` rollouts) — không cần dựng lại Priority 1, nhưng cần kết nối với `Gate B1` & `SAS` để hoàn thiện lập luận về reachability.

---

## 4. Đồng bộ Quyết định Thực thi: `Card 5 Option A` & Ưu tiên Baseline P0/P1 vs P2

- **Chốt `Option A` (Calibrated Multi-Evaluator — Zero Human Table):**
  - `CoverageQA` (ground truth + 4-matcher `0.53%` + `DeBERTa` NLI) giữ vai trò **primary ground-truth evidence**; `Short-Answer` là luật tất định 100%.
  - Với `INFINITY-CHAT100`, `Option A` là **complementary automated multi-evaluator evidence** (không claim "human-validated"): **3 họ embedder** ($\rho = 0.92\text{–}0.98$) + **`DeBERTa-v3-large` NLI-Ideas** + **2 Strong LLM Judges độc lập** theo **`NoveltyBench-style protocol`** (hiệu chuẩn **sớm** trên nhãn người công khai của NoveltyBench có kiểm tra provenance pairwise vs partition + `12/12` regression gate + **shuffled-order ARI**) + **công khai 100% JSONL `test_unseen`** và Qualitative Appendix.
- **Tối ưu ưu tiên Baseline cho `137.35 CU`:**
  - Giữ toàn bộ **P0/P1** phục vụ trực tiếp Core RQ (`C00`, `C10`, `LCR vs Strict TPP`, `Fixed-Scale Plackett–Luce sweep`, `EGI`, factorial `SAS × SN-COE`, `DAEDAL`, `origin`, `AR Base/Inst`, `TAPS`), và chuyển **`ReMDM-cap`, `Self-Repulsive (SR)`, `Method + SR`, `native block parity` xuống P2 (tùy chọn)** để ưu tiên dồn CU xác nhận **đồng thời Mechanism (`C3–C5`) lẫn Method (`C6`)** trên `test_unseen 145q`.

---

## 5. Pre-Emptive ACL ARR Rebuttal Playbook (6 Q&A Chuẩn bị Sẵn)

1. **Q1 (*LCR vs Strict TPP*): *"Gain từ Order-Only có phải thực chất đến từ việc nới lỏng LCR confidence filtering (`chosen_sample_probs`) thay vì mở khóa thứ tự?"***
   - **Trả lời chuẩn:** *"Trong `WS-2` (`T=L` và `T=L/2`), `TPP (OFF)` vẫn bị cắt cụt `68.8%–87.5%` và `TPP + eos35` làm `Rep4%` vọt lên `10.2%–20.6%`. Hơn nữa, tại `Gate B1` Panel `B1-A`, chúng tôi tách sạch `{LCR, Strict Select-then-Sample TPP} × {Det, Stoch}` **không có `EOSER` hay stop-preservation phụ thuộc `x0`**, đồng thời đo trực tiếp candidate-level empirical acceptance $\hat{a}(B)$ để định lượng rõ phần đóng góp của filtering vs order."*
2. **Q2 (*FFS / OSE / Novelty*): *"Cơ chế Plackett–Luce giống OSE và ý tưởng sampler bias giống FFS / LCR / RPD — đóng góp mới là gì?"***
   - **Trả lời chuẩn:** *"Chúng tôi không claim là người đầu tiên phát hiện sampler bias hay đề xuất Plackett–Luce (và gọi đối chứng là `Fixed-Scale Order Sampling (Plackett–Luce)`, không claim bác bỏ OSE). Đóng góp cốt lõi của chúng tôi là formalize và kiểm chứng qua Commitment Kernel $p_{\mathrm{commit}} \propto p_{\mathrm{sample}} \cdot a_t(i,v)$ **sự tương tác giữa ba cơ chế** — stopping-token competition (`EOSER` trade-off), sampled-token filtering (`LCR/Strict TPP`), và temperature/order commitment — hạn chế finite-budget reachability của đáp án hợp lệ dưới trọng số cố định."*
3. **Q3 (*Option A / Zero Human Table*): *"Vì sao tác vụ mở `INFINITY-CHAT100` không có bảng Human Evaluation?"***
   - **Trả lời chuẩn:** *"Chúng tôi lấy `CoverageQA` (ground truth đa đáp án) làm bằng chứng chính và `INFINITY-CHAT100` làm bằng chứng bổ trợ (*complementary multi-evaluator evidence*, không claim human-validated). Trên `InfChat`, chúng tôi kết hợp 3 họ embedder độc lập, `DeBERTa-v3-large` NLI-Ideas, và 2 Strong LLM Judges độc lập theo `NoveltyBench-style protocol` đã được hiệu chuẩn sớm trên dữ liệu nhãn người công khai của NoveltyBench (đúng provenance), pass `12/12` regression gate, kiểm tra shuffled-order ARI, kèm công khai 100% JSONL `test_unseen`."*
4. **Q4 (*Statistical Power & Quality Preservation*): *"Các chỉ số Phase A mới đo trên `n=20` và việc Accuracy không có `p < 0.05` chưa đủ chứng minh bảo toàn chất lượng."***
   - **Trả lời chuẩn:** *"Đúng — toàn bộ bằng chứng `n=20` chỉ đóng vai trò chẩn đoán trên `val_unseen`. Trên `test_unseen (95 CovQA + 50 InfChat)`, chúng tôi xác nhận **đồng thời cả cơ chế (`C3–C5`) lẫn mitigation (`C6`)** bằng cấu trúc kiểm định phân tầng khóa trước, báo cáo $N_{\mathrm{common}}$ & $N_{\mathrm{informative}}$ cho `Equal-Hit Rarefaction`, và áp dụng **Joint Success Criterion**: $\Delta\mathrm{Recall@8} > 0$ (`p_holm < 0.05`) VÀ **paired bootstrap Non-Inferiority `CI_low(ΔAcc) >= -0.03`**."*
5. **Q5 (*`LockIn Act@4`, `H_order` & `EOS Timing`*): *"Một câu trả lời factual dài 2–3 token tất nhiên có `LockIn Act@4 ≈ 1.0` và `EOS` xuất hiện sớm, vậy sao gọi là collapse?"***
   - **Trả lời chuẩn:** *"Chúng tôi không dùng `LockIn Act@4` trên chuỗi `ActLen < 8` hay $t_{\mathrm{EOS}} < t_{\mathrm{pos0}}$ đơn lẻ để kết luận collapse. Chúng tôi tách rõ `earliest_eos_commit_step` vs `boundary_eos_commit_step` + per-draw `eos_before_pos0_rate`, báo cáo `length-stratified H_order` kèm `common-support` và `early-window content diversity` $D_t$; còn kết luận `harmful EOS` hay reachability restriction luôn dựa trên kết quả **can thiệp đối chứng cùng trọng số** (`CovQA` + `Equal-Hit Rarefaction`)."*
6. **Q6 (*`TAPS` & `EOSER` Fairness*): *"Lỗi sập rỗng `TAPS` trên `Dream` có phải do port sai không?"***
   - **Trả lời chuẩn:** *"Chúng tôi công bố minh bạch đây là controlled port trong điều kiện `maskgit_plus` `L=64/128` và đóng gói `I4` như một causal case study về độ nhạy của `<eos>` tại vị trí `0` đúng bước $s^\star$ (`P(stop@0)` nhảy `>110×`, veto `pos-0` khôi phục `74→0`). Phương pháp `Decoupled Commitment` không dùng nhiễu prompt của `TAPS` và độc lập với case study này."*

---

## 6. Tổng hợp Vòng Phản biện 2 (Đánh giá `V3.4.2` & End-to-End Master Plan — `2026-12-11`)

Vòng kiểm toán thứ 2 soi trực tiếp vào mã nguồn ([src/ws5_samplers.py](../../src/ws5_samplers.py#L70-L79), [src/llada_sampler.py](../../src/llada_sampler.py#L338-L355), [src/metrics/trajectory.py](../../src/metrics/trajectory.py#L86-L135), [scripts/analyze_stage1_trajectories.py](../../scripts/analyze_stage1_trajectories.py#L75-L100)) đã phát hiện **3 lỗi thiết kế thật** trước khi chạy GPU và đưa ra **11 mục Hardening Checklist** đã được tích hợp trọn vẹn vào `V3.4.2-Final`:

1. **3 lỗi kỹ thuật thật đã vá trước `Gate B1`:**
   - *Lỗi 1 (`Strict TPP` vs `EOSER C10`):* `EOSER` kiểm tra `x0 == stop_id` nên phá vỡ tính độc lập của `Strict TPP` → **Sửa:** tách **Panel `B1-A` (clean, không `x0`-EOSER/stop preservation)** và **Panel `B1-B` (stopping độc lập `x0`)**.
   - *Lỗi 2 (Trộn `post-top-p` cũ và `pre-top-p` mới trong Temperature Factorial):* Gây nhiễu hiệu ứng tương tác → **Sửa:** chạy đồng nhất cả **8 ô `LLaDA-Inst` cùng chuẩn `pre-top-p`** ở `K=8`, mở `K=32` cho lát cắt cố định `T_rank`, kiểm định prompt-level interaction $I_r(q)$.
   - *Lỗi 3 (Thiếu mẫu số cho empirical acceptance $a_t(i,v)$):* File `.npz` cũ chỉ lưu ô đã commit → **Sửa:** thêm **candidate-level acceptance histogram** trong vòng lặp `Gate B1` (`0` extra NFE).
2. **Đính chính Fact-Check `NoveltyBench v1.1`:** Tài liệu gốc `novelty-bench/novelty-bench` xác nhận **ARI `0.90–0.97` đúng là agreement với human-generated partitions** (và `0.89` cho shuffled-order stability) ở cấu hình judge chuẩn của họ. Tuy nhiên, vì ta dùng cặp judge tùy chọn, `V3.4.2-Final` vẫn tiếp thu yêu cầu **calibrate sớm trên nhãn người công khai của NoveltyBench có kiểm tra đúng provenance** (pairwise Accuracy/F1 vs complete partition ARI) và đổi tên thành `NoveltyBench-style protocol`.
3. **11 mục Final Hardening Checklist (Tất cả đã khóa trong `01–05`, chuyển thẳng sang code — KHÔNG mở vòng doc `V3.4.3`):**
   - **7 P0:** (1) Candidate-level acceptance logging, (2) Clean `Strict TPP` tách khỏi `x0`-EOSER, (3) 8-cell uniform `pre-top-p` temperature factorial, (4) Prompt-level interaction contrast $I_r(q)$, (5) Factorial `2×2` ablation `SAS × SN-COE`, (6) 3 kịch bản xử lý kết quả âm/bán phần tại `Gate B`, (7) Held-out mechanism contrasts (`C3`, `C4`, `C5a/b/c`) trên `Phase C`.
   - **4 P1:** (8) Invariants ngân sách & fallback rate cho `SAS-Commit` (thử `SAS-Pos0` trước), (9) Early Option A judge calibration + provenance check, (10) Experiment Ledger đo CU thực tế qua pilot, (11) Viết khung manuscript 8 trang song song ngay từ Wave 0.
