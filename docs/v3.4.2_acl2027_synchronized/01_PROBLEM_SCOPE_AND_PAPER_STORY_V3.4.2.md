# 01. Problem Formulation, Theoretical Story & Locked 8-Page ACL Outline (`V3.4.2-Final`)

> **Mục tiêu tài liệu:** Khóa **câu chuyện khoa học Discovery-Driven / Mechanism-Centric**, formalization toán học bằng **Commitment Kernel** cho ***Confidence-Role Entanglement*** (3 dự đoán bác bỏ được `M1–M3`), cấu trúc **3 Discoveries**, **bố cục 8 trang chuẩn ACL (`§1–§7`, `Related Work` tại `§2`)**, **bản đồ Claim `C0–C6`**, và **9 ranh giới khẳng định** cho ACL 2027 Special Theme Track (*Homogenization and Knowledge Collapse in LLMs*).

---

## 1. Tiêu đề Định hướng & Phát biểu Bài toán (*Problem Formulation*)

- **Tiêu đề chính khuyến nghị (`V3.4.2-Final`, bỏ lặp ý *Disentangling/Entanglement*):**
  > *Which Answers Remain Reachable? Confidence-Role Entanglement in Diffusion Language Models*
  *(Phương án dự phòng an toàn nếu `Gate B1` chỉ hỗ trợ một số coupling cụ thể: Beyond Token Sampling: How Commitment Policies Restrict Answer Reachability in Diffusion Language Models.)*
- **Câu hỏi nghiên cứu trung tâm (*Core Research Question*):**
  > Khi truy vấn độc lập nhiều lần ($K = 8 \to 32$, `i.i.d.`) một mô hình ngôn ngữ khuếch tán rời rạc (dLLM) dưới **trọng số cố định**, vì sao xác suất bất định nội tại (*predictive uncertainty*) không chuyển hóa hiệu quả thành độ phủ các đáp án đúng và ý tưởng hợp lệ (*valid-answer reachability*) — và chính sách cam kết dựa trên confidence (*confidence-based commitment policy*) đóng vai trò nhân quả nào trong quá trình biến dạng phân phối đó?
- **Định nghĩa tường minh của *Reachability*:**
  - *Reachability* là **phần phân phối tri thức và ý tưởng hợp lệ thực sự chạm tới được** dưới cặp `(trọng số cố định, bộ giải mã cố định)` với ngân sách lấy mẫu hữu hạn $K$ (`K = 8` bảng chính, `K = 32` kiểm tra bão hòa) và ngân sách suy luận khớp (`NFE`).
  - Phân tách rõ **2 trục suy giảm độc lập**:
    1. **Suy giảm tỷ lệ dùng được (*Usable-Answer Yield Loss*):** Đầu ra rỗng (`pos-0 <eos>`), cụt sớm (`<12w`), từ chối giả, lặp 4-gram (`Rep4`), hoặc vượt độ dài quy định (`Short-Answer Overshoot`).
    2. **Co cụm trong các phản hồi hợp lệ (*Within-Valid Mode Concentration*):** Đầu ra vẫn hợp lệ (`0` rỗng, accuracy bảo toàn), nhưng hội tụ vào 1–2 nhóm đáp án hoặc cùng một ý tưởng dù trọng số vẫn chứa tri thức rộng hơn (đo bằng `Equal-Hit Rarefaction` kèm $N_{\mathrm{informative}}$ và `SymValidPair` / `NoveltyBench-style distinct_k`).

---

## 2. Formalization Cốt lõi: *Confidence-Role Entanglement* qua Commitment Kernel

> [!IMPORTANT]
> **Nguyên lý khoa học trọng tâm (Mechanism-Centric):**
> Thay vì coi *Confidence-Role Entanglement* chỉ là một nhãn định tính cho các lỗi rời rạc, paper formalize cơ chế bằng **commitment kernel** $q_{\mathcal{D}}(S_t \mid z_t, \hat{\mathbf{y}}_t)$: *một confidence-based commitment policy đang ghép nối các quyết định có mục tiêu và bất định khác nhau, khiến can thiệp vào một quyết định làm biến dạng các quyết định còn lại.*

### 2.1 Khung toán học: Từ Predictive Distribution đến Realized Committed Distribution

Tại bước khử nhiễu $t$ với trạng thái canvas $z_t$ và tập vị trí đang bị che $\mathcal{M}_t$, bộ giải mã tạo ứng viên $\hat{\mathbf{y}}_t \sim \prod_{i \in \mathcal{M}_t} p_{\mathrm{sample}}(y_i \mid z_t)$, rồi chọn tập vị trí commit $S_t \sim q_{\mathcal{D}}(S \mid z_t, \hat{\mathbf{y}}_t)$ để cập nhật $z_{t+1} = \operatorname{Commit}(z_t, \hat{\mathbf{y}}_t, S_t)$. Khi $q_{\mathcal{D}}$ phụ thuộc trực tiếp vào ứng viên đã sample (như trong `maskgit_plus`), phân phối token thực tế sau cam kết tại vị trí $i$ tuân theo:

$$p_{\mathrm{commit}}(v \mid i, z_t) \;\propto\; p_{\mathrm{sample}}(v \mid i, z_t) \cdot a_t(i, v), \qquad a_t(i, v) = P(i \in S_t \mid \hat{y}_i = v, z_t)$$

trong đó $a_t(i, v)$ là **xác suất chấp nhận cam kết (*commitment acceptance probability*)**.

- **Lưu ý khoa học quan trọng (tránh lập luận thô sơ "càng nhiều entropy càng tốt"):** Biến dạng phân phối $p_{\mathrm{commit}} \ne p_{\mathrm{sample}}$ **không phải lúc nào cũng có hại** (lọc confidence thấp giúp loại bỏ nhiều token sai và giữ độ trôi chảy). Mục tiêu của paper là xác định **khi nào $a_t(i, v)$ vô tình triệt tiêu các phương án hợp lệ (*valid alternatives*)**.
- **Bốn cơ chế bị ghép nối trong decoder mặc định** ([src/llada_sampler.py](../../src/llada_sampler.py#L129-L143), [src/model_loader.py](../../src/model_loader.py#L288-L320), [src/block_order_sampler.py](../../src/block_order_sampler.py#L75)):
  - *Hai cơ chế cạnh tranh / phụ thuộc trực tiếp:* (1) **EOS Competition** (ứng viên `<eos>` và nội dung tranh cùng ngân sách $k_t$), (2) **LCR Token Filtering** (chọn vị trí phụ thuộc xác suất của token vừa sample).
  - *Hai cơ chế ghép cặp / nhạy thang đo do tham số hóa:* (3) **Temperature Coupling** (dùng chung phân phối sau $T$ cho cả sampling lẫn ranking), (4) **Scale Sensitivity** (độ nhạy của stochastic position policy theo biên độ điểm của từng kiến trúc).

### 2.2 Ba Dự đoán Cơ chế có thể Bác bỏ (*Falsifiable Mechanistic Predictions `M1–M3`*)

| Dự đoán | Phát biểu có thể kiểm chứng / bác bỏ tại `Gate B1` & `Phase B2` | Cách đo trực tiếp |
| :---: | :--- | :--- |
| **`M1`** | **Token selection distortion:** Xác suất chấp nhận $\hat{a}(B)$ của các tail tokens hợp lệ thấp hơn rõ rệt dưới `LCR`; chênh lệch này thu hẹp đáng kể dưới `Strict Select-then-Sample TPP`. | Candidate-level acceptance histogram $\hat{a}(B)$ trong `Gate B1` Panel `B1-A`. |
| **`M2`** | **EOS competition:** Ứng viên `<eos>` chiếm ngân sách $k_t$ và kéo tụt acceptance của các ứng viên nội dung ở cùng trạng thái; ngược lại, hạ điểm `<eos>` toàn cục (`EOSER`) ép nội dung commit sớm vào mode xác suất cao nhất. | `Gate B1` Panel `B1-A/B1-B`, `WS-3/E7`, và đối chứng `C00` vs `C10` vs `SAS-Pos0/Commit`. |
| **`M3`** | **Exploration recovery:** Gỡ rối commitment policy (`Decoupled Commitment`) khôi phục acceptance của các phương án hợp lệ và tăng valid-mode coverage (giữ nguyên `Per-Draw Accuracy` trong biên NI `-0.03`). | `Gate B1` factorial (`Sample × Order` ở fixed `T_rank`) + `Phase B2/C` `Rarefaction` & `NI`. |

### 2.3 Cấu trúc 3 Scientific Discoveries (Khóa cấu trúc, giữ mở kết luận đến sau `Gate B1`)

```mermaid
flowchart TD
    RQ["Core RQ: Why do valid answers become difficult to reach under fixed dLLM weights?"] --> D1["Discovery 1 (Phenomenon): Restricted Answer Reachability Beyond Preference Alignment\nBase dLLM vs AR matched-T (0.6 & 1.0) + Temperature sensitivity asymmetry (I1 + I2)"]
    RQ --> D2["Discovery 2 (Stopping Trade-off): Benign vs Harmful EOS & Hidden Cost of EOSER\nEOSER rescues InfChat yield but cuts CovQA coverage & raises Rep4; TAPS pos-0 case study (I3 + I4)"]
    RQ --> D3["Discovery 3 (Mechanism): Confidence-Role Entanglement\np_commit(v|i,z_t) prop p_sample * a_t(i,v) — Gate B1 disentangles LCR/TPP, T_rank/T_sample, EOS, Order"]
    D1 --> B1["Gate B1: Clean Causal Disentanglement (B1-A + B1-B + 8-cell pre-top-p Factorial)"]
    D2 --> B1
    D3 --> B1
    B1 --> M["Method: Decoupled Commitment (chỉ giữ thành phần được Gate B1/B2 xác nhận)\nToken-Position (Strict TPP/LCR) | Stop-Content (SAS-Pos0/Commit) | Calibrated Exploration (SN-COE)"]
    M --> C["Phase C Confirmatory Study (test_unseen 145q + short_test 30q)\nXác nhận ĐỒNG THỜI Mechanism (C3-C5) & Method (C6)"]
```

- **Discovery 1 — Restricted Answer Reachability Beyond Preference Alignment (`I1 + I2`):** Khoảng cách reachability xuất hiện ngay trên Base model ở cùng nhiệt độ (mở rộng góc nhìn homogenization ra ngoài preference alignment), và same-weight interventions chứng minh decoder đóng góp trực tiếp vào khoảng cách này.
- **Discovery 2 — Stopping Trade-off (`I3 + I4`):** Phân biệt **Benign EOS** (chốt sớm nhưng không có bằng chứng cản trở valid modes) với **Harmful EOS** (can thiệp EOS dưới cùng checkpoint & NFE khôi phục valid alternatives); chứng minh đánh đổi xuyên tác vụ của `EOSER` (`InfChat` vs `CovQA`) và case study `TAPS` trên `Dream`.
- **Discovery 3 — Confidence-Role Entanglement (`I5 + I6 + I7 + Gate B1`):** Xác định cụ thể cơ chế coupling nào thực sự chi phối reachability loss trên các checkpoint được kiểm tra (*thu hẹp kết luận đúng theo phạm vi kết quả `Gate B1` — không mở rộng quá mức bằng chứng*).

---

## 3. Bố cục 8 Trang Chuẩn ACL Đã Chốt (`§1 → §7` + Appendix, Viết song song từ Wave 0)

| Mục | Tên mục | Dung lượng | Trọng tâm nội dung |
| :---: | :--- | :---: | :--- |
| **`§1`** | **Introduction** | **`1.00p`** | Bài toán *Reachability*, Teaser Figure (Commitment Kernel + 3 Discoveries), tóm tắt 3 đóng góp (Phenomenon, Mechanism, Decoupled Commitment). |
| **`§2`** | **Related Work** | **`0.75p`** | 2 cụm gọn (*LLM Homogenization* & *dLLM Commitment/Stopping/Exploration*) + Bảng định vị trực diện với **`FFS`**, **`LCR/TPP`**, **`RPD`**, **`EOSER`**, **`Answer First`**, **`Fixed-Scale Plackett–Luce / OSE`**, **`DAEDAL`**, **`TAPS`**. |
| **`§3`** | **Formalization & Protocol (`C0`)** | **`1.00p`** | Định nghĩa Reachability, **Commitment Kernel** ($p_{\mathrm{commit}} \propto p_{\mathrm{sample}} \cdot a_t$) & dự đoán `M1–M3`, 10 model, 3 benchmark, giao thức đánh giá đối xứng (`E6 V2` + `Option A` calibrated). |
| **`§4`** | **Mechanistic Analysis (`C1–C5`)** | **`2.25p`** | **Trái tim của paper (3 tiểu mục):**<br>• `§4.1` *What is restricted?* (Discovery 1: Matched-T & temperature asymmetry)<br>• `§4.2` *Why does stopping matter?* (Discovery 2: EOSER trade-off, benign vs harmful EOS, `WS-3/E7`, `TAPS` case study)<br>• `§4.3` *Why is exploration ineffective?* (Discovery 3: Gate B1 `LCR/Strict TPP`, 8-cell `T_rank×T_sample`, empirical $\hat{a}(B)$, `H_order`/`D_t`). |
| **`§5`** | **Decoupled Commitment (`C6`)** | **`1.00p`** | Thiết kế tối giản rút trực tiếp từ `Gate B1` (3 nguyên lý: *Token–Position*, *Stop–Content* `SAS-Pos0/Commit` với invariants ngân sách, *Calibrated Exploration* `SN-COE` + local displacement $d_t$). |
| **`§6`** | **Confirmatory Results** | **`1.50p`** | Kết quả `test_unseen (145q) + short_test (30q)` xác nhận **ĐỒNG THỜI Mechanism (`C3`, `C4`, `C5a/b/c`) lẫn Method (`C6`)**, 2 Primary Comparisons, Rarefaction (+ $N_{\mathrm{common}}, N_{\mathrm{informative}}$), Factorial `2×2` ablation, Accuracy Non-Inferiority (`-0.03`), Block Diffusion, và tóm tắt `Option A` Multi-Evaluator. |
| **`§7`** | **Discussion & Conclusion** | **`0.50p`** | Hàm ý khoa học (*predictive uncertainty alone is insufficient*) & kết luận ngắn gọn. |
| **App.** | **Limitations, Ethics & Appendix** | *(ngoài 8p)* | Chi tiết calibration `Option A`, model revisions, Experiment Ledger, seed stability, full factorial/trajectory tables, qualitative trajectory case studies, ACL Checklist. |

### 3.1 Ma trận Định vị `§2 Related Work` (Chống đè Novelty 2025–2026)

| Công trình / Nhóm | Mức overlap | Đối chiếu chính xác & Ranh giới Novelty của `V3.4.2-Final` |
| :--- | :---: | :--- |
| **`Who Gets Unmasked? (FFS)`** (`arXiv:2610.24795`) | **Rất cao** *(model belief vs realized distribution)* | Nghiên cứu trực tiếp biến dạng phân phối do sampler trên `Dream`/`LLaDA` (tập trung demographic/viewpoint forks). Ta bổ sung **tương tác ba chiều giữa stopping (`EOS`), token filtering (`LCR/TPP`) và commitment order** lên finite-budget factual & open-ended reachability. |
| **`LCR Traps Flexibility (TPP/EGI)`** (`arXiv:2609.34509`) | **Rất cao** *(token filtering)* | Quy một phần lớn suy giảm diversity cho LCR filtering. Ta kiểm chứng trực tiếp bằng **Panel `B1-A` (`LCR` vs `Strict TPP`)** trên nền kiểm soát stopping và chứng minh `TPP` đơn lẻ vẫn thất bại khi stopping chưa được gỡ rối (`WS-2`: `87.5%/68.8%` trunc). |
| **`Sample the Order, Not the Token (OSE)`** *(ICLR'27 sub)* | **Cao** *(stochastic ordering)* | Dùng Plackett–Luce position perturbation cho test-time scaling. **KHÔNG tuyên bố "bác bỏ OSE"** khi chưa đọc bản đầy đủ; gọi đối chứng trong code là **`Fixed-Scale Order Sampling (Plackett–Luce)`** và chứng minh phạm vi hạn chế của fixed-scale ordering khi không tách stopping/temperature/scale. |
| **`Answer First, Reason Later`** (`arXiv:2608.05687`) | **Cao** *(commitment-order)* | Nghiên cứu premature commitment làm giảm **CoT math accuracy** (GSM8K/MATH-500). Ta phân biệt rõ accuracy trên chuỗi lập luận với **valid-mode coverage & stopping trade-off**. |
| **`Reliable Parallel Decoding (RPD)`** (`arXiv:2609.36452`) | **Trung bình–cao** *(prefix gating)* | Dùng prefix entropy/stability trì hoãn commit. Do đó không claim "prefix gating là hoàn toàn mới"; nhấn mạnh phân tích nhân quả `EOS` competition và decoupling tối giản (`SAS-Pos0/Commit`). |
| **`EOSER`** (`2509.23924`), **`DAEDAL`** (ICLR'26), **`TAPS`** (NeurIPS'26) | **Cao** *(stopping / inference)* | Ta phát hiện cái giá 2 chiều của `EOSER`, thực hiện controlled case study trên `TAPS`, và đối chiếu trực diện `DAEDAL` ở cùng nhiệt độ (kèm `Mean NFE`). |
| **`Self-Repulsive (SR)`** (`2609.39560`), **`ReMDM`** (`2503.00307`), **`Rainbow/VoidPadding`** | **Khác giao thức** | `Rainbow/VoidPadding` đòi train lại; `SR` phá vỡ `i.i.d.` (chuyển thành optional P2); `ReMDM-cap` là remasking hậu kiểm (optional P2 nếu còn CU). |

- **Novelty Claim mục tiêu (hẹp, chắc chắn, khó bác bỏ):**
  > *We identify how interactions between stopping-token competition, sampled-token filtering, and confidence-based commitment policies restrict the finite-budget reachability of valid factual answers and open-ended responses, even under fixed model weights.*

---

## 4. Bản đồ Claim Đã Khóa (`C0–C6`, Phiên bản `V3.4.2-Final`)

| ID | Nội dung Claim | Bằng chứng trực tiếp | Trạng thái | Ranh giới & Điều kiện Xác nhận |
| :---: | :--- | :--- | :---: | :--- |
| **C0** | Bộ đo đối xứng (`CovQA` + `InfChat` + `short_suite`) không thiên vị AR vs dLLM và được hiệu chuẩn minh bạch. | `E6 V2` (4-matcher `0.53%`, `DeBERTa` NLI `0/76`, 3 embedders `0.919–0.981`) + **`Option A` Calibrated**. | **`CONFIRMED (E6 V2); OPTION A LOCKED`** | `CovQA` là primary ground-truth evidence; `InfChat` là complementary automated multi-evaluator evidence (calibrated sớm trước Phase C). |
| **C1** | `TAPS` gây sập rỗng `pos-0 <eos>` ngay tại bước $s^\star$ trên `Dream` (độc lập với `EOSER`). | `E1–E3` (`>110×–186×`, veto `74→0`, `p_holm = 0.032`), `E8`. | **`CONFIRMED (Causal Case Study)`** | Giới hạn là causal case study trong điều kiện port trên `Dream`. |
| **C2** | Cam kết `<eos>` sớm lan truyền hai chiều (`40/40`), nhưng chặn cứng `<eos>` đơn thuần không đủ khôi phục độ phủ mà gây lặp/overshoot. | `WS-3 BF16 / E7` (`15 InfChat + 15 CovQA`, `n=60` rollouts) + `WS-5`. | **`CONFIRMED (Multi-Tier)`** | Chứng minh tác động nhân quả lên dynamics/active length; nối tiếp bởi `Gate B1` & `SAS` cho reachability. |
| **C3** | Reachability gap đã tồn tại trên `Base` dLLM ở cùng nhiệt độ (`T=0.6` & `1.0`) trước preference alignment. | `Card 1` (`val_unseen`) + **Phase C (`C3` Base pair trên `test_unseen`)**. | **`HYPOTHESIS-LOCKED → CONFIRMATORY IN PHASE C`** | Không quy toàn bộ khác biệt cross-model cho decoder; kết hợp same-weight interventions để cô lập phần của decoder. |
| **C4** | `EOSER (C10)` tạo đánh đổi xuyên tác vụ (cứu `InfChat T=0.6` nhưng kéo `Pos0` sớm, tăng `Rep4%`, giảm `CovQA` coverage và khóa `Dream T=1.0`). | `Card 1` (`eoser_cost_*`) + `TRAJECTORY_MECHANISMS` + **Phase C (`C4` `C00` vs `C10` trên `test_unseen`)**. | **`HYPOTHESIS-LOCKED → CONFIRMATORY IN PHASE C`** | Bổ sung phân tách `earliest_eos` vs `boundary_eos` & per-draw `eos_before_pos0_rate` ở Wave 0. |
| **C5** | Confidence-based commitment policies ghép nối token filtering (`LCR/Strict TPP`), temperature coupling (`T_rank/T_sample`), và order concentration (`H_order`, $D_t$) trên Full-Canvas & Block Diffusion. | `Card 2` + `Gate M0-B` + `Task 5A/5B` + **`Gate B1`** (`B1-A/B`, 8-cell `pre-top-p`) + **Phase C (`C5a/b/c` trên `test_unseen`)**. | **`HYPOTHESIS-LOCKED → DISENTANGLED AT GATE B1 & PHASE C`** | Kết luận cuối tuân theo dữ liệu `Gate B1` (mở kết luận theo bảng diễn giải, không khẳng định vượt phạm vi checkpoint kiểm chứng). |
| **C6** | **`Decoupled Commitment`** (chỉ giữ thành phần được `Gate B1/B2` xác nhận: `Strict TPP/LCR`, `SAS-Pos0/Commit`, `SN-COE`) đạt **joint success** trên `test_unseen`: tăng `Coverage Recall@8` (`ΔRecall > 0`) và giữ Accuracy trong biên **Non-Inferiority `CI_low >= -0.03`** ở matched-NFE. | **`Phase B2` (`2×2` factorial ablation + Gate B)** + **`Phase C` (`C6` trên `test_unseen 145q + short_test 30q`)**. | **`TARGET FOR PHASE B–C (CONDITIONAL ON GATE B)`** | Có sẵn 3 kịch bản tại `Gate B` (Strong / Partial / Fail); không ép giữ module không mang lại gain. |

---

## 5. Ranh giới Khẳng định Nghiêm ngặt (*9 Explicit Scope & Non-Claims*)

1. **Giữ sạch phạm vi `i.i.d.` single-sample & fixed-weight:** Không trộn với training-time (`Rainbow/VoidPadding`) hay batch-coupled (`SR` là tùy chọn P2 ngoài bảng lõi).
2. **Đối chứng nhân quả chính diễn ra trên cùng bộ trọng số:** Cross-model AR/Base chỉ là mốc tham chiếu.
3. **Không khẳng định `const05` là thuần thứ tự**, và **không tuyên bố "bác bỏ `OSE`"** (gọi chính xác là *Fixed-Scale Order Sampling (Plackett–Luce)*).
4. **Phạm vi Block Diffusion chuẩn xác:** Diễn đạt là *"severe commitment-order concentration in evaluated fixed-budget confidence-based block diffusion protocols"* (trừ khi bổ sung native sampler parity ở P2); không đồng nhất matched-NFE với matched-runtime/FLOPs (báo cáo thêm wall-clock runtime).
5. **Zero Leakage `test_unseen (145q)` & `short_test (30q)`:** Giữ nguyên `0` rò rỉ đến khi khóa xong `Gate B` & Pre-Registration.
6. **Trung thực cỡ mẫu `val_unseen (n=20)`:** Mọi xác nhận chính thức (`C3–C6`) chỉ tuyên bố sau `Phase C (95 CovQA + 50 InfChat)`.
7. **Joint Success Criterion cho Mitigation:** Phải đạt đồng thời $\Delta\mathrm{Recall@8} > 0$ (thống kê vững) **VÀ** paired bootstrap $\mathrm{CI}_{\mathrm{lower}}(\Delta\mathrm{Accuracy}) \ge -0.03$ trên `test_unseen (n=95)`.
8. **Chuẩn prompt đồng nhất `chat_template`** cho mọi Instruct/Block model trên open-ended & `short_suite`/`short_test` từ Phase B trở đi.
9. **Minh bạch `Option A` (Calibrated Multi-Evaluator):** Không tuyên bố open-ended results là "human-validated"; trình bày rõ là automated multi-evaluator evidence đã hiệu chuẩn trên nhãn người công khai của NoveltyBench + công khai 100% JSONL `test_unseen`.
