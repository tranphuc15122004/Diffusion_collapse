# Phản biện Senior Reviewer / Area Chair — ACL 2027 Main Conference

**Paper:** *Which Answers Remain Reachable? Confidence-Role Entanglement in Diffusion Language Models*  
**Version:** V3.4.2-Final, kết thúc Wave 2  
**Track:** Homogenization and Knowledge Collapse in LLMs  
**Recommendation:** **Borderline Reject — chưa sẵn sàng chạy Phase C**  
**Reviewer confidence:** 9/10

---

## 1. Phán quyết tổng quan và bảng điểm

### 1.1. Executive verdict

**Tôi chưa đề nghị chạy Wave 3 với pre-registration hiện tại.**

Paper có một câu hỏi nghiên cứu rất phù hợp với Special Theme ACL 2027, một lượng thực nghiệm đáng kể và một số phát hiện có khả năng trở thành đóng góp khoa học thực sự. Đặc biệt, việc phân biệt *predictive uncertainty*, *candidate acceptance*, *commitment order* và *valid-answer reachability* có giá trị hơn đáng kể so với một bài báo chỉ cải thiện decoding diversity.

Tuy nhiên, sau khi đối chiếu manuscript, synthesis, JSON, trajectory validation và mã nguồn, tôi phát hiện **năm vấn đề đủ nghiêm trọng để ngăn Clear Accept**.

1. **Không có comparator nào trong bốn comparator C6 vượt Joint Success Criterion trên validation hiện tại**, kể cả trước Holm correction.
2. **Cấu hình InfChat được dùng để khóa phương pháp khác cấu hình thực sự được pre-register.**
3. **Mean NFE đang được tổng hợp sai phạm vi**, ảnh hưởng trực tiếp đến tuyên bố hiệu quả tính toán trước DAEDAL.
4. **Option A chưa có đủ artifact để tái lập những kết quả calibration quan trọng nhất.**
5. **25.82 CU không đủ cho ma trận Phase C đã công bố**, ngay cả dưới một số giả định tính toán khá lạc quan.

Điểm tích cực là phần lớn những vấn đề này vẫn có thể xử lý trước khi mở held-out test.

### 1.2. Reviewer scorecard

| Tiêu chí | Điểm /10 | Nhận định |
|---|---:|---|
| Theme Relevance | **9.5** | Trực tiếp nghiên cứu decoding-induced homogenization và hạn chế truy cập tri thức |
| Problem Significance | **8.7** | Câu hỏi quan trọng, có ý nghĩa vượt ra ngoài benchmark reasoning |
| Novelty & Differentiation | **6.2** | Có tiềm năng ở empirical mechanism, chịu áp lực lớn từ TPP, FFS và stochastic ordering |
| Mechanistic & Formal Rigor | **5.8** | Commitment kernel hợp lý, nhưng các dự đoán M1–M3 chưa được xác nhận đồng đều |
| Code–Paper Fidelity | **4.8** | Có sai lệch về stopping configuration, NFE, calibration, SN-COE và statistical reporting |
| Empirical & Statistical Evidence | **5.9** | Validation phong phú, song nhiều kết luận dựa trên descriptive gains và exploratory tests |
| Proposed Method Contribution | **4.5** | Minimal intervention hữu ích, algorithmic novelty thấp, chưa chứng minh được superiority |
| Wave 3 / Budget Readiness | **2.5** | Thiếu runner hoàn chỉnh, ma trận vượt ngân sách, lock còn thiếu chi tiết |
| Clarity & Visual Presentation | **5.4** | Nhiều thông tin nhưng thiếu phân cấp, một số hình truyền đạt sai statistical evidence |
| Clear Accept Probability Assessment | **1.5** | Xác suất chủ quan hiện tại khoảng 10–15% nếu giữ chiến lược hiện hành |

**Overall scientific assessment: 5.4/10.**

Đây là điểm đánh giá chuyên môn của tôi, không phải thang điểm chính thức của ARR hay một xác suất được hiệu chuẩn từ lịch sử quyết định ACL.

### 1.3. Các kịch bản quyết định

| Kịch bản | Đánh giá dự kiến |
|---|---|
| Submit nguyên trạng, chưa có Phase C | Reject |
| Chạy Phase C hiện tại, hết CU giữa chừng | Reject |
| Phase C hoàn tất, C6 thất bại, giữ nguyên tuyên bố method | Weak Reject / Findings |
| C6 thất bại nhưng mechanism được xác nhận mạnh và framing được sửa | Findings → Weak Accept Main |
| C6 pass đầy đủ nhưng mechanism và evaluator vẫn còn các lỗi hiện tại | Weak Accept |
| Mechanism được xác nhận, C6 pass, reproducibility và calibration được xử lý | Clear Accept có cơ sở |

Điểm quan trọng nhất về chiến lược là [CFP chính thức ACL 2027](https://2027.aclweb.org/calls/main/) chào đón nghiên cứu thực nghiệm, lý thuyết và phân tích các cơ chế gây homogenization, bao gồm decoding methods. Một bài diagnostic xuất sắc hoàn toàn có thể cạnh tranh Main Conference dù mitigation có giới hạn.

---

## 2. Claim-to-Data & Code Fidelity Audit

### Phạm vi kiểm toán

Tôi đã đọc toàn bộ bốn tài liệu được yêu cầu, các báo cáo và JSON tương ứng, kiểm tra mã nguồn sampler, runner, evaluator, statistical pipeline, năm hình đính kèm, đồng thời tính lại một số contrast từ vector per-prompt validation.

Tôi chỉ sử dụng chế độ đọc. Không sửa file, không chạy inference, không chạy pytest và không mở nội dung các file test bị cấm.

Để giữ phần phản biện dễ đọc, tôi sử dụng các ký hiệu đường dẫn sau. Các số sau dấu `:` là dòng trong file.

| Ký hiệu | Đường dẫn |
|---|---|
| `D/` | `docs/v3.4.2_acl2027_synchronized/` |
| `M` | `D/MANUSCRIPT_V3.4.2_DRAFT.md` |
| `S` | `D/07_COMPLETE_RESULTS_SYNTHESIS_THROUGH_WAVE2_V3.4.2.md` |
| `R` | `D/06_REVIEWER_ASSESSMENT_CRITIQUE_AND_REBUTTAL_V3.4.2.md` |
| `P` | `D/01_PROBLEM_SCOPE_AND_PAPER_STORY_V3.4.2.md` |
| `Roadmap` | `D/04_GATE_G1_VERDICT_AND_PHASE_BC_ROADMAP_V3.4.2.md` |
| `MT/` | `results/phase_b_matched_temp/` |
| `Diag/` | `results/phase_b_stage1_diagnostics/` |
| `B1/` | `results/phase_b_gate_b1/` |
| `B2/` | `results/phase_b2/` |
| `OA/` | `results/option_a_calibration/` |
| `Lock` | `B2/gate_b_pre_registration_lock.json` |

---

### 2.1. Discovery 1 — Base reachability gap

**Verdict: Có bằng chứng tốt cho hiện tượng, nhưng manuscript đang diễn giải quá mạnh.**

Nguồn đối chiếu gồm `M:94–105`, `S:74–81` và `MT/MATCHED_TEMP_REPORT.md:7–45`.

| Base comparison | Groups | Mức thiếu hụt tính lại | ΔRecall@8 | p Holm |
|---|---:|---:|---:|---:|
| Dream/Qwen, T=.6 | 17/43 | **60.47%** | −.053 | **.0084** |
| LLaDA/Llama, T=.6 | 21/44 | **52.27%** | −.046 | .0528 |
| Dream/Qwen, T=1 | 23/50 | **54.00%** | −.051 | .5585 |
| LLaDA/Llama, T=1 | 27/56 | **51.79%** | −.058 | **.0091** |

#### Sai lệch thứ nhất — Khoảng phần trăm

`M:9,30,94` ghi thiếu hụt **47–60%**. Tính trực tiếp từ bốn dòng Table 2 cho kết quả **51.8–60.5%**.

`S:80` ghi Base dLLM đạt 40–54% số groups của AR. Khoảng thực tế là **39.5–48.2%**.

Cần sửa đồng bộ abstract, introduction, Table 2 và synthesis.

#### Sai lệch thứ hai — P-value được gắn với đại lượng khác

Các p-value `.0084` và `.0091` kiểm định **prompt-level Coverage Recall@8**. Figure 2 và phần TL;DR khiến người đọc dễ hiểu chúng là kiểm định trực tiếp tổng Distinct Groups.

Chỉ **2/4** matched-temperature Base contrasts đạt Holm-adjusted significance.

Tôi vẫn đánh giá cao bằng chứng này vì cả bốn effect estimates cùng hướng. Equal-Hit Rarefaction cũng âm ở cả bốn điều kiện. Tuy nhiên, cần báo cáo đầy đủ hai kết quả không significant.

#### Sai lệch thứ ba — “Completely frozen”

Dream C10 thực sự có:

- K=8, Groups `22 → 22`.
- ΔRecall xấp xỉ `+.0001`, CI `[−.010,+.010]`, `p=1`.
- K=32, Groups `29 → 31`.

Trong khi đó, Qwen và Llama AR tăng `26 → 49` và `47 → 86` ở K=32.

Nguồn `MT/MATCHED_TEMP_REPORT.md:40–45,60–67`.

`p=1` không chứng minh invariance hay equivalence. Hơn nữa, hai temperature contrasts của AR ở K=8 có `p_holm=.1570` và `.0792`.

**Cách viết đề xuất**

> Dream C10 exhibited negligible observed temperature responsiveness at K=8, while AR models showed larger descriptive gains, particularly at K=32.

Muốn khẳng định *temperature responsiveness asymmetry*, cần kiểm định trực tiếp interaction giữa model family và temperature.

---

### 2.2. Discovery 2 — Stopping trade-off

#### A. Những số liệu đúng

GeoPPL mới đã được đồng bộ đúng ở các điều kiện chính.

| Model | C00 | C10 |
|---|---:|---:|
| Dream, T=.6 | 39.76 | 12.58 |
| LLaDA, T=.6 | 43.83 | 10.10 |
| Dream, T=1 | 46.63 | 28.33 |
| LLaDA, T=1 | 47.19 | 21.22 |

Nguồn `MT/card1_geoppl_summary.json:2–25`.

Điểm này đã sửa được các giá trị cũ vẫn còn trong `R:21`. Cần ghi rõ evaluator sử dụng Mistral-7B-v0.3 **NF4**.

#### B. Những số liệu sai trong Table 3 và synthesis

| Chỉ số | Manuscript / synthesis | JSON thực tế |
|---|---:|---:|
| LLaDA-Base Short<12w, T=.6 | 20.0% | **35.625%** |
| LLaDA C00 Short<12w, T=1 | 46.9% | **54.375%** |
| LLaDA C10 Short<12w, T=1 | 23.1% | **41.25%** |
| Dream C10 Short<12w, T=1 trong synthesis | 30.6% | **41.25%** |

Nguồn:

- `M:117,119`
- `S:97–100`
- `MT/matched_temp_report.json:767–768,1227–1228,1457–1458,2147–2148,2607–2608`

Đây là lỗi numerical fidelity thực sự. Tuyên bố mọi kết quả đều “trace verbatim” tại `M:4` và `S:21` hiện chưa đúng.

#### C. C4 chưa xác nhận factual cost ở mức corrected significance

| EOSER contrast | ΔRecall | p raw | p Holm |
|---|---:|---:|---:|
| Dream T=.6 | −.006 | .5444 | .5648 |
| Dream T=1 | −.015 | .1883 | .5648 |
| LLaDA T=.6 | −.024 | .2331 | .5648 |
| LLaDA T=1 | −.014 | .0169 | .0676 |

Nguồn `MT/MATCHED_TEMP_REPORT.md:47–54`.

**0/4 contrast vượt Holm correction.**

Có thể nói factual coverage giảm nhất quán về hướng trên validation. Chưa thể tuyên bố EOSER đã được chứng minh làm suy giảm factual reachability một cách tổng quát.

Tương tự, `M:122` ghi Rep4 tăng significant ở mọi contrast dựa trên `p_raw=.0025–.0365`. Nếu điều chỉnh Holm riêng cho bốn Rep4 contrasts, hai điều kiện T=1 sẽ có adjusted p khoảng `.0604`.

#### D. Có một lỗi cơ chế quan trọng hơn lỗi numerical

`M:123` và `S:103` dùng kết quả `pos0_eos_rate=0.000` để giải thích vì sao SAS-Pos0 không thể cứu open-ended truncation.

Tuy nhiên, sampler diagnostics tại:

- `scripts/analyze_stage1_trajectories.py:389–400`
- `Diag/TRAJECTORY_MECHANISMS.md:5–16`

đang phân tích **CovQA trajectories**.

Tôi kiểm tra trực tiếp `gen_ids[:,0]` và `stop_token_ids` từ các trajectory validation của C00.

| Model | CovQA Pos0 EOS | InfChat Pos0 EOS |
|---|---:|---:|
| Dream C00 | 0/160 | **16/160** |
| LLaDA C00 | 0/160 | 0/160 |

Nguồn `results/phase_a5_ws5/ws5_s2_{dream,llada}/ws5_val_{dream,llada}_c00_thalf/trajectories/*.npz`, chỉ các trajectory validation, cùng `B2/phase_b2_report.json:3917–3926`.

**Kết luận “Pos0 không đóng vai trò gì trên InfChat” sai đối với Dream.**

Pos0 veto có thể xử lý một loại empty-output failure, trong khi premature non-pos0 EOS vẫn tạo ra câu trả lời cực ngắn. Đây thực ra là một kết quả khoa học thú vị hơn kết luận hiện tại.

#### E. Earliest EOS chưa đủ chứng minh harmful EOS

Việc tách `earliest_eos_commit_step` và `boundary_eos_commit_step` là cải tiến đúng.

Nhưng cần chú ý rằng tại `scripts/analyze_stage1_trajectories.py:95–131`, mean EOS step chỉ được tính trên các trường hợp có EOS phù hợp. Rate sử dụng mẫu số rộng hơn.

Đặc biệt:

- Dream-Base earliest EOS = 18.0 chỉ dựa trên **n=1 prompt hữu hiệu**.
- LLaDA-Base earliest EOS = 14.0 cũng chỉ dựa trên **n=1**.

Nguồn `Diag/trajectory_mechanisms.json:88–92,916–920`.

Figure 3B hiện khiến các con số này trông có độ tin cậy tương đương với các dòng Instruct có n=20.

Ngoài ra, *earliest EOS anywhere* có thể xuất hiện ở cuối canvas từ rất sớm mà vẫn cho phép câu trả lời hữu ích. Nên báo cáo thêm:

- Boundary EOS before Pos0.
- Earliest EOS before first content.
- Position của EOS sớm nhất.
- Active length và outcome sau khi phân tầng.
- Tỷ lệ không xuất hiện EOS.

#### F. WS-3 và TAPS đang bị diễn giải sai phạm vi

`M:123` và `S:104` ghi nhận spillover trên `40/40` prompts.

Hai báo cáo BF16 gốc cho thấy:

| Intervention | Prefix 1–4 | Suffix 1–4 |
|---|---:|---:|
| Dream InfChat | +.5219, n=15 | +.5632, n=11 |
| LLaDA CovQA | +.4154, n=15 | +.2432, n=15 |

Nguồn:

- `results/phase_a5_ws5/ws5_ws3_bf16/WS3_DREAM_BF16.md:3–13`
- `results/phase_b0/b0_ws3_covqa/WS3_LLADA_BF16_COVERAGEQA.md:3–13`

Các effect sizes đúng. Mẫu số `40/40` không phải mẫu số của hai intervention này.

Với TAPS, `M:125` đặt `p_holm=.032` cạnh kết quả `7 → 22 groups`. Báo cáo `results/phase_b0/PHASE_A_S4_TABLES.md:67–69` cho thấy:

- Empty reduction có `p_holm=.0320`.
- Normalized Recall recovery có `p_holm=.1918`.

Cần tách hai kết luận.

---

### 2.3. Discovery 3 — Entropy và Commitment Kernel

#### A. Entropy probe hỗ trợ một claim hẹp hơn

`Diag/STEP1_ENTROPY_PROBE.md:5–10` cho kết quả:

| Model | Raw Pos0 entropy | Pos0 entropy tại T=.6 | EOS argmax fraction |
|---|---:|---:|---:|
| Dream-Base | 4.36 | 1.48 | .000 |
| Dream-Inst | 5.51 | 1.19 | .869 |
| LLaDA-Base | 4.06 | 1.81 | .000 |
| LLaDA-Inst | 4.16 | 1.46 | .941 |
| LLaDA2-mini | 1.75 | .66 | .661 |
| SDAR | 3.31 | 1.47 | .850 |

`M:18` gộp Base và Instruct thành khoảng `4.16–5.51`, bỏ sót LLaDA-Base `4.06`.

Quan trọng hơn, raw token entropy cao không chứng minh mô hình chứa nhiều factual modes hợp lệ. Entropy có thể đến từ punctuation, synonyms, formatting, incorrect answers hoặc lexical alternatives không mang tri thức mới.

**Claim được dữ liệu hỗ trợ** là predictive uncertainty vẫn tồn tại ở một số vị trí trong khi decoder tạo ra ít valid modes.

**Claim chưa được chứng minh** là những factual modes bị thiếu chắc chắn tồn tại trong weights và bị confidence policy loại bỏ.

#### B. Commitment Kernel đúng toán học, nhưng đóng góp lý thuyết hiện còn mỏng

`M:67–76` nên viết dạng chuẩn hóa:

\[
P(\hat Y_i=v\mid i\in S_t,z_t)
=
\frac{
p_{\mathrm{sample}}(v\mid i,z_t)a_t(i,v)
}{
\sum_u p_{\mathrm{sample}}(u\mid i,z_t)a_t(i,u)
}.
\]

Với điều kiện \(P(i\in S_t\mid z_t)>0\).

Nếu position selection độc lập với sampled identity tại state đã cho:

\[
a_t(i,v)=a_t(i),
\]

thì:

\[
p_{\mathrm{commit}}(v\mid i,z_t)
=
p_{\mathrm{sample}}(v\mid i,z_t).
\]

Đây là một proposition hữu ích, có thể kiểm chứng trực tiếp.

Tuy nhiên, nó là một identity cục bộ từ Bayes' rule. Nó chưa bảo đảm sequence-level mode recovery, factual accuracy hay semantic diversity vì mỗi chính sách tiếp tục tạo ra phân phối trạng thái \(z_{t+1}\) khác nhau.

Paper cần phân biệt ba tầng chứng cứ:

1. Local token-selection distortion.
2. Trajectory-level propagation.
3. Answer-level valid coverage.

Hiện tại manuscript thường chuyển từ tầng 1 đến tầng 3 trong cùng một câu.

---

### 2.4. Strict TPP thực sự được implement như thế nào?

**Verdict: Cơ chế clean Strict TPP về cơ bản đúng, nhưng mô tả thuật toán chưa chính xác tuyệt đối.**

| Component | Code | Nhận xét |
|---|---|---|
| Sampling/ranking distribution | `src/llada_sampler.py:118–146` | Tách `sample_probs` và `rank_probs` |
| Candidate sampling | `src/llada_sampler.py:224–250` | Sample `x0` trước, sau đó tính `max_prob` |
| LLaDA selection | `src/llada_sampler.py:469–492,603–625` | Strict TPP dùng max rank probability, PL không hoàn lại |
| Dream custom hook | `src/model_loader.py:147–162,315–353,371–393,473–490` | Shift logits, sample candidates, rank bằng max probability |
| Block diffusion | `src/block_order_sampler.py:94–116,187–206` | Cùng nguyên lý trong active block, loại MASK khỏi logits |
| Validation flags | `scripts/run_benchmark.py:191–208` | Cấm EOSER và stop preservation phụ thuộc candidate với Strict TPP |

#### Điểm cần sửa trong manuscript

`M:167` mô tả position selection diễn ra trước candidate sampling.

Code thực tế sample toàn bộ candidates trước. Sau đó chọn vị trí bằng score không phụ thuộc identity của candidate trong clean branch.

Hai quy trình tương đương về phân phối khi điều kiện độc lập được thỏa mãn. Nên viết:

> We sample candidates in parallel for implementation convenience, while selecting positions independently of their sampled identities.

Ngoài ra, score thực tế là:

\[
c_i=\max_v p_{\mathrm{rank}}(v\mid z_t),
\]

với cấu hình mặc định sử dụng temperature và top-p truncation. Không nên viết đơn giản \(c_i=\max_v p_\theta(v\mid z_t)\) nếu \(p_\theta\) được hiểu là raw model distribution.

#### PL(0.20) thực tế

Ba implementation đều vận hành theo dạng:

\[
w_i=\exp(c_i/0.20),
\]

sau đó lấy mẫu không hoàn lại.

Điểm này quan trọng khi so sánh với prior work sử dụng \(c_i^{1/\tau}\) hoặc log-confidence. Hai parameterization có độ nhạy rất khác nhau.

Có thêm một vấn đề reproducibility. Strict TPP dùng position RNG riêng, trong khi một số LCR stochastic branches tiêu thụ RNG chung. Điều này có thể làm giảm hiệu quả của common-random-number pairing giữa các ablation.

Nguồn `src/llada_sampler.py:351–355,608–613`, `src/model_loader.py:196–201,479–484`.

---

### 2.5. Lỗi P0 — InfChat của phương pháp khóa vẫn dùng SAS-Pos0

Đây là **phát hiện quan trọng nhất trong code–paper fidelity audit**.

`Lock:17–26` và `S:216` khóa phương pháp với các flags:

```text
--alg strict_tpp
--alg-temp 0.20
--alg-temp-schedule constant
--eoser-min-gamma 1.0
```

Không có `--forbid-stop-at-pos0`.

Nhưng `scripts/analyze_phase_b2.py:113–129` tạo dòng PL20 bằng cách ghép:

- CovQA từ `panel_b1_a`.
- InfChat từ `panel_b1_b/...strict_tpp_pos0_inf_at20`.
- ShortComp từ B2 short suite.

Trong khi `scripts/run_gate_b1_colab.py:193–212` đặt:

```python
forbid_stop_at_pos0=True
```

Các metadata thực tế xác nhận:

| Run | Pos0 veto | Mean NFE |
|---|---|---:|
| Dream Strict PL20 CovQA | False | 32 |
| Dream Strict PL20 InfChat | **True** | 64 |
| LLaDA Strict PL20 InfChat | **True** | 64 |
| PL20 trong merged B2 metadata | False | 32 |

Nguồn:

- `B1/val_unseen/panel_b1_b/b1b_dream_strict_tpp_pos0_inf_at20/run_meta.json:6–32`
- `B1/val_unseen/panel_b1_b/b1b_llada_strict_tpp_pos0_inf_at20/run_meta.json:27–32`
- `B2/phase_b2_report.json:948–952`

Lỗi nằm ở `_merge_val_pair()` tại `scripts/analyze_phase_b2.py:81–93`. Hàm giữ `run_meta` của CovQA và bỏ metadata của InfChat.

#### Hệ quả khoa học

Các kết quả:

- Dream SVP `.130`.
- LLaDA SVP `.162`.
- LLaDA NLI `5.05`.
- Dream/LLaDA Rep4 `.37%/.46%`.

đều chưa đủ để chứng minh hiệu quả open-ended của **chính xác cấu hình Phase C đã khóa**.

Các contrast nội bộ B1-B vẫn có giá trị vì cùng sử dụng veto. Tuy nhiên, B2 InfChat factorial cũng bị nhiễu khi ô Det tái sử dụng B1-B có veto, còn các ô SAS/SN-COE mới sử dụng cấu hình khác.

**P0 bắt buộc:** chạy validation bridge cho Strict Det và Strict PL20 trên cả Dream và LLaDA, vô hiệu hóa Pos0 veto, giữ mọi thông số khác cố định.

---

### 2.6. Lỗi P0 — Mean NFE 32.0, 48.0 và 49.8

`B2/PHASE_B2_REPORT.md:7–34` đang đặt cạnh nhau các giá trị không cùng phạm vi tổng hợp.

| Policy | Mean NFE hiển thị | Nguồn thực tế |
|---|---:|---|
| Dream/LLaDA C00 | 48.0 | 20 CovQA + 20 InfChat |
| Dream/LLaDA C10 | 48.0 | 20 CovQA + 20 InfChat |
| Strict TPP Det | 32.0 | Metadata CovQA được giữ sau merge |
| Strict TPP PL20 | 32.0 | Metadata CovQA được giữ sau merge |
| SAS / SN-COE / EGI | 48.0 | Mixed-task run |
| Dream DAEDAL | 49.77 | Mixed-task run |
| LLaDA DAEDAL | 43.58 | Mixed-task run |
| Qwen/Llama AR | null | Runner không ghi NFE cùng định nghĩa |

Nguồn `B2/phase_b2_report.json:952,3806,4440,8536,9170,9489` và `scripts/run_benchmark.py:488–516,667`.

Mean NFE của fixed-step decoding được giải thích đơn giản:

\[
\frac{20\times32+20\times64}{40}=48.
\]

**32 và 48 ở đây không cho thấy PL20 giảm 33% compute.**

PL20 và C00 có cùng fixed-step budget trên từng task, nếu các cấu hình khác được kiểm soát.

#### DAEDAL còn nghiêm trọng hơn

`M:246` ghi rõ DAEDAL có Mean NFE `49.8/43.6` trên CovQA.

Metadata gốc `results/phase_a5_ws5/ws5_s2_dream/ws5_val_dream_daedal/run_meta.json:22,31–36` cho thấy 49.77 được tổng hợp trên **40 prompts**.

Tôi kiểm tra thêm `step_mask_entropy` trong 20 trajectory CovQA và 20 trajectory InfChat của mỗi DAEDAL run.

| Model | Số cột entropy trung bình, CovQA | InfChat |
|---|---:|---:|
| Dream DAEDAL | **15.25** | 73.30 |
| LLaDA DAEDAL | **4.45** | 76.10 |

Tại `src/daedal_sampler.py:107–137,162–208,372–385`, mỗi cột này tương ứng một vòng Stage 2 denoising. Stage 1 với CovQA bắt đầu ở 32 tokens, mở rộng từng 8 tokens tới giới hạn 64.

Theo implementation hiện có, giả sử run gốc sử dụng cùng code và một batch K=8, NFE CovQA ước tính nằm trong khoảng:

- Dream DAEDAL khoảng **16.25–20.25**.
- LLaDA DAEDAL khoảng **5.45–9.45**.

Đây là khoảng suy ra từ trajectory và code, chưa phải exact per-task NFE được log trực tiếp. Runner cũng có logic padding entropy khi có nhiều chunks tại `scripts/run_benchmark.py:562–569`.

**Tôi đặc biệt cảnh báo rằng lợi thế compute mà manuscript ngầm gợi ý có thể đảo chiều trên CovQA.**

DAEDAL còn dùng Gumbel sampling trên logits tại `src/daedal_sampler.py:185–193`, và runner không truyền `top_p` vào nhánh này tại `scripts/run_benchmark.py:373–385`.

Cần thay mọi tuyên bố efficiency bằng báo cáo theo từng task:

- NFE theo batch và theo prompt.
- Tổng forward passes.
- Generated-token capacity.
- Wall-clock, throughput, peak VRAM.
- Batch size và dynamic canvas length.

Có thể tiếp tục claim **zero additional model evaluations relative to the corresponding fixed-step baseline**.

---

### 2.7. Short<12w và ShortComp là hai đại lượng khác nhau

| Model / policy | InfChat Short<12w ↓ | ShortComp ↑ |
|---|---:|---:|
| Dream C00 | 65.00% | .917 |
| Dream Strict PL20, có veto trên InfChat | 47.50% | .922 |
| Qwen-Inst AR | 13.75% | 1.000 |
| LLaDA C00 | 68.125% | 1.000 |
| LLaDA Strict PL20, có veto trên InfChat | 43.125% | .969 |

Nguồn `B2/phase_b2_report.json:766–774,3917–3925,5496–5503,8647–8654,9606–9614` và `B2/PHASE_B2_REPORT.md:7–29`.

`src/metrics/knowledge.py:63–77` phân loại:

- Dưới ba từ là `tiny_junk`.
- Dưới 12 từ là `short_output`.

`src/metrics/short_answer.py:14–64` kiểm tra các ràng buộc riêng của từng short-answer prompt.

Vì vậy, model có thể trả lời quá ngắn trên InfChat đồng thời đạt ShortComp cao trên short suite.

Một sai lệch khác cần sửa là generation budget:

- Short C00/C10 legacy dùng 64 steps với `steps_ratio=.5`.
- B2 PL20 Short dùng 32 steps, 64-token canvas.

Nguồn:

- `results/phase_a5_ws5/ws5_s2_dream/ws5_short_dream_c00_thalf/run_meta.json:6–9,22`
- `results/phase_b0/b0_s2_llada/b0_short_llada_c10_thalf/run_meta.json:6–9,26`
- `B2/short_suite/b2_dream_pl20_short/run_meta.json:7–16,40`

`M:81` mô tả Short Suite thống nhất \(L=64,T=32\), nhưng các run được tổng hợp chưa hoàn toàn thống nhất theo protocol đó.

---

### 2.8. Kiểm toán các tuyên bố statistical significance tại Gate B1

Tôi tính lại các contrast từ per-prompt arrays trong `B1/gate_b1_report.json`, sử dụng paired sign-flip, 10.000 permutations, seed 42 và paired percentile bootstrap 5.000 lần theo `src/metrics/stats.py:10–80,205–282`.

#### A. Clean filtering × order factorial

| Contrast | Dream p raw | LLaDA p raw |
|---|---:|---:|
| Strict PL20 vs LCR Det, Recall | .0591 | .9766 |
| Strict PL20 vs LCR PL20, Recall | **.0315** | 1.0000 |
| Strict PL20 vs Strict Det, Recall | .1143 | .9170 |
| **Filtering × Order interaction, Recall** | **.1879** | **.9567** |
| Strict PL20 vs LCR Det, SVP | .0123 | .0002 |
| Strict PL20 vs Strict Det, SVP | .2450 | .0470 |
| **Filtering × Order interaction, SVP** | **.8084** | **.4819** |

Nguồn dữ liệu `B1/gate_b1_report.json:3–1899,4273–5721`.

Tôi xác nhận `p=.0315`, `.0123` và `.0002` có thể tái lập.

Nhưng:

- Dream `.0315` là **Recall contrast với LCR+PL**, không phải với C00.
- SVP `.0123/.0002` là tổng hiệu ứng của việc thay đổi cả filtering và order trong B1-B.
- Không có bằng chứng significant cho filtering × order synergy trong bốn interaction trên.

`results/experiment_ledger.json:67` sử dụng `.0365` và `.0010` cho các kết luận tương ứng mà không ghi rõ endpoint hoặc contrast khác. Đây là điểm cần reconcile.

#### B. Rank × Order — Kết quả có thật, nhưng chưa phải confirmatory evidence

Trong `B1/gate_b1_report.json:8568–8597`, chỉ có ba interaction chính thức:

| Interaction | Estimate | p raw |
|---|---:|---:|
| Sample × Order, rank=.6, K=8 | +.01030 | .2226 |
| Sample × Order, rank=.6, K=32 | +.01376 | .1638 |
| Sample × Order, rank=1, K=8 | −.00929 | .2505 |

Đây cũng chính là các contrast được implement tại `scripts/analyze_gate_b1.py:127–155`.

Tôi tính độc lập Rank × Order từ tám ô per-prompt.

| Fixed sample temperature | Interaction | Bootstrap 95% CI | MC p | Exact sign-flip p |
|---|---:|---:|---:|---:|
| .6 | +.01252 | [.00223,.02395] | **.0485** | .046875 |
| 1.0 | −.00708 | [−.02292,.00430] | .3773 | .3750 |

`S:142` ghi CI `[.0019,.0237]`, gần nhưng chưa trùng với phép tính sử dụng protocol đã công bố.

Điều đáng lưu ý nhất là kết quả `.0485` chỉ có **bảy prompt với interaction khác 0**, tức 128 tổ hợp sign flips hữu hiệu.

Nếu correction chỉ giới hạn trong hai Rank × Order contrasts trên, adjusted p nhỏ nhất đã là khoảng **.0970**.

Vì thế:

> Rank × Order là một exploratory signal đáng để kiểm định lại trên held-out data.

`M:20,38,153–156` đang mô tả nó như một discovery đã xác nhận.

#### C. Manuscript đang trộn hai contrast khác nhau

`M:153` và `S:142` diễn giải việc nâng \(T_{\rm rank}\) làm Groups tăng `18 → 24`.

Từ `B1/GATE_B1_REPORT.md:48–59`:

| T_rank | T_sample | Det Groups | PL20 Groups | PL20 Acc |
|---|---:|---:|---:|---:|
| .6 | .6 | 19 | 19 | .506 |
| 1.0 | .6 | 18 | 24 | .613 |

Do đó:

- Hiệu ứng nâng rank temperature khi giữ PL20 là **19 → 24**.
- Hiệu ứng bật PL20 khi giữ rank=1 là **18 → 24**.

Hai intervention này cần được viết riêng.

#### D. Temperature factorial chưa trực tiếp giải thích locked method

`scripts/run_gate_b1_colab.py:244–282` cho thấy B1 temperature factorial sử dụng:

```text
alg = maskgit_plus
rank_pre_top_p = True
eoser_min_gamma = 0.4
preserve_stop_commitments = True
```

Trong khi minimal policy cuối cùng dùng Strict TPP, gamma=1 và không preserve stop.

Đây là một khác biệt scientific protocol quan trọng. Không thể suy trực tiếp rằng kết quả Rank × Order giải thích hiệu quả PL20 trong chính sách cuối cùng.

Còn một sai lệch về aggregation. Các ô rank=.6 chạy K=32 và lấy prefix K=8 để score, nhưng acceptance và \(d_t\) vẫn được lấy từ toàn bộ run.

Tôi cộng lại các histogram và xác nhận:

- Rank=.6 có 40.960 selected positions.
- Rank=1 có 10.240 selected positions.

Nguồn `scripts/analyze_gate_b1.py:67–79,118–125`, `B1/gate_b1_report.json:5723–8567`.

Cần ghi chính xác sample support của từng diagnostic.

---

### 2.9. Candidate acceptance và Local \(d_t\)

#### Claim “5× tail acceptance” cần chỉnh

Tôi cộng trực tiếp numerator và denominator của ba bins tail trên `B1/gate_b1_report.json`.

| Model | LCR Det | Strict PL20 | Hệ số |
|---|---:|---:|---:|
| Dream | 82/25.435 = .00322 | 210/14.185 = .01480 | **4.59×** |
| LLaDA | 33/2.015 = .01638 | 27/1.686 = .01601 | **.98×** |

`M:156` và Figure 4 suy ra 5× bằng cách chia hai số đã làm tròn `.015/.003`.

Quan trọng hơn, **LLaDA gần như không có tail-acceptance gain**, dù Groups tăng `22 → 29`.

Điều này trực tiếp giới hạn khả năng tổng quát hóa M1.

#### Histogram chưa đo “valid tail candidates”

`src/llada_sampler.py:169–198` lưu probability bin, stop status, eligibility, sampled count và selected count.

`scripts/analyze_gate_b1.py:29–64` gộp chúng thành tail acceptance.

Không có trường nào xác định candidate đó sẽ dẫn tới factual answer hợp lệ.

Ngoài ra:

- `int(p*10)` và `prob_bin<=2` tương ứng \(p<.3\).
- Histogram tổng hợp qua nhiều thời điểm denoising.
- Các policy tự tạo ra trajectory distribution khác nhau.
- Candidate denominator thay đổi đáng kể giữa hai policy.

Do đó, đây là *marginal acceptance of low-probability non-stop candidates*.

#### Local displacement chưa phải thước đo useful exploration

\[
d_t=1-\frac{|S_t\cap S_t^{det}|}{k_t}.
\]

Implementation tại `src/llada_sampler.py:175–178` phù hợp với định nghĩa cho các bước còn quyền lựa chọn.

Nhưng \(d_t\) cao có thể đến từ:

- Thay đổi các EOS slots có confidence gần như bằng nhau.
- Tie-breaking của `topk`.
- Hoán đổi position sau boundary EOS.
- Thay đổi content positions có ý nghĩa.

Các trường hợp này có ý nghĩa hoàn toàn khác nhau đối với reachability.

**Phải bổ sung trước Phase C** ít nhất \(d_t^{content}\), \(d_t^{stop}\), displacement theo solver progress và matched-state replay giữa LCR/TPP.

Một phép phân tích hữu ích nữa là đo xác suất commit vào vùng trước boundary EOS, đồng thời tách riêng forced final steps và các bước có confidence ties.

---

### 2.10. SAS-Commit và SN-COE — Quyết định prune có hợp lý?

**Có. Tôi ủng hộ việc prune cả hai.** Tuy nhiên, các kết luận về nguyên nhân cần thu hẹp.

#### SAS-Commit

`src/ws5_samplers.py:122–141,219–256` cho thấy:

- Eligibility phụ thuộc trực tiếp `x0` có phải stop token hay không.
- Gate hoạt động khi chưa đủ prefix content hoặc còn masked positions bên trái.
- Nếu thiếu eligible slots, fallback lấy các gated positions ngoài cùng bên phải.

Điều này bảo toàn số vị trí commit, nhưng branch SAS không còn hoàn toàn độc lập với sampled candidate identity.

Dữ liệu `B2/PHASE_B2_REPORT.md:15–32` xác nhận:

- Rep4 từ 4.20% đến 6.31% trên các SAS variants.
- Full SAS+SN có ShortComp `.688/.708`.
- LLaDA Full giảm Acc `.631 → .500`.
- LLaDA LOO thậm chí giảm xuống `.475`.

Cần lưu ý ShortComp `.688/.708` chỉ được đo ở Full variants. SAS-only chưa có ShortComp trong report.

Tôi cũng tính lại active length từ trajectory validation của Full variants.

| Full SAS+SN | CovQA | InfChat |
|---|---:|---:|
| Dream | 62.68 | 96.61 |
| LLaDA | 58.97 | 106.01 |

Nguồn `B2/val_unseen/b2_{dream,llada}_s1_c1_full_val/trajectories/*.npz`.

Khoảng `62.7–106.0` tại `M:209` bỏ sót LLaDA CovQA `58.97`. Nên báo theo task.

#### SN-COE

`M:169` viết z-scored log-confidence.

Code `src/ws5_samplers.py:157–185` thực hiện z-score trực tiếp trên incoming scores. Với Strict TPP, đó là max probability.

Công thức thực tế:

\[
z_i=\frac{c_i-\mu_c}{\sigma_c},
\qquad
p_i(\tau)=\operatorname{softmax}(z_i/\tau).
\]

Bisection điều chỉnh tổng initial probability mass của deterministic top-k set.

Trong sampling không hoàn lại với \(k>1\), đại lượng này không đồng nhất với expected set overlap:

\[
\mathbb E[d_t]
=
1-\frac{1}{k_t}
\sum_{i\in S_t^{det}}P(i\in S_t).
\]

Vì vậy, kết luận SN-COE thất bại do EOS ties tại `M:210`, `S:214`, `Lock:15` chưa được cô lập đầy đủ. Chính calibration target có thể là một nguyên nhân.

#### Factorial effects

`B2/PHASE_B2_REPORT.md:38–55` cho thấy:

| SAS × SN-COE | Dream p | LLaDA p |
|---|---:|---:|
| CovQA | .8120 | .3375 |
| InfChat | .8514 | .0903 |

Có cơ sở thực dụng để prune. Chưa có bằng chứng strong interaction hoặc cơ sở bác bỏ toàn bộ lớp calibrated exploration.

Đặc biệt, LLaDA SN-COE có Acc `.644`, cao hơn PL20 `.600`, cùng NLI `5.05`, Rep4 thấp hơn.

Từ “strictly outperformed” tại `M:210` cần thay bằng mô tả cụ thể rằng PL20 đạt Groups và SVP cao hơn trong validation này.

---

## 3. Major Concerns — Clear Accept Dealbreakers

### Major Concern 1 — Novelty sau pruning

Nếu tôi là Reviewer 2, phản biện trực diện nhất sẽ là:

> The final intervention combines an existing token-independent position-selection rule with standard stochastic ordering. What new scientific conclusion could not have been obtained from existing work?

Đây là phản biện rất mạnh.

#### Prior art trực tiếp

| Prior work | Nội dung chồng lấn |
|---|---|
| [Jeon et al., Low-Confidence Remasking Traps Flexibility](https://arxiv.org/abs/2609.34509) | LCR lọc sampled tokens, suppression của tail probabilities, TPP và EGI |
| [Che et al., Who Gets Unmasked?](https://arxiv.org/abs/2610.24795) | Sampler-induced bias, commitment policy, Dream và LLaDA |
| [Olausson et al., A Tale of Two Temperatures](https://arxiv.org/abs/2604.09921) | Tách token temperature và position temperature nhằm tăng diversity |
| Fixed-scale PL / OSE | Stochastic position ranking, đã được tác giả thừa nhận trong `R:44–48` |

Đặc biệt, *A Tale of Two Temperatures* cần được bổ sung vào Table 1. Việc điều chỉnh stochastic order bằng position temperature đã có prior art trực tiếp.

Với OSE, tôi chưa xác minh được bản primary publication đầy đủ để khẳng định priority hoặc venue. Không nên claim bác bỏ OSE khi chưa đối chiếu đúng implementation và estimand.

#### Novelty khả thi nhất của paper

Tôi thấy bốn đóng góp có thể bảo vệ được:

1. **Finite-budget reachability** trên factual questions đa đáp án.
2. **Tách usable-answer yield khỏi within-valid concentration** bằng equal-hit controls.
3. **Phân tích tương tác giữa stopping, candidate filtering và order** trên cùng model weights.
4. **Characterization of failure regimes**, đặc biệt khi stopping intervention tăng độ dài nhưng không tăng factual modes hoặc làm suy giảm task compliance.

`P:13–18` đã có taxonomy tốt hơn cách trình bày hiện tại trong manuscript.

Tôi đề xuất định vị paper bằng luận điểm trung tâm sau:

> We study when confidence-based commitment restricts access to valid answers under finite sampling budgets, and identify conditions under which removing candidate filtering or randomizing commitment order helps, fails, or introduces quality costs.

Có thể giữ title hiện tại. Nên đổi tên Section 5 thành:

**Minimal Interventions and Failure Modes of Confidence-Based Commitment**

`R:29,79` thực ra đã tiếp thu đúng hướng reviewer trước. Tuy nhiên, `M:11–12,20,38–40,240` vẫn còn tư duy quảng bá một method có hiệu quả tổng quát.

Tôi đánh giá framing hiện nay mới chuyển được khoảng **hai phần ba** sang mechanism-centric.

---

### Major Concern 2 — Joint Success Criterion C6 có rủi ro rất cao

Đây là phần tôi cho rằng tác giả cần xem kỹ nhất trước khi quyết định phân bổ CU.

#### 3.2.1. Tính lại toàn bộ bốn primary comparator

Tôi sử dụng vector Recall và Acc per-prompt trong:

- `B2/phase_b2_report.json:527–570,3846–3889,4480–4523`
- `B2/phase_b2_report.json:4758–4801,5257–5300,8576–8619`

Với cùng statistical protocol tại `src/metrics/stats.py`.

| PL20 so với | Groups | ΔRecall [95% CI] | p raw | ΔAcc [95% CI] | NI |
|---|---:|---:|---:|---:|---|
| Dream C00 | 25→37 | +.01959 [.00137,.03826] | .0591 | +.03750 [−.04375,.11875] | Fail |
| Dream DAEDAL | 34→37 | +.00404 [−.00891,.01709] | .6233 | −.04375 [−.10000,.00625] | **Fail** |
| LLaDA C00 | 22→29 | −.00091 [−.04494,.02952] | .9766 | −.01875 [−.08750,.05000] | Fail |
| LLaDA Strict Det | 23→29 | −.00404 [−.04717,.02602] | .9170 | −.03125 [−.09375,.03125] | **Fail** |

Hai contrast với C00 khớp JSON tại `B2/phase_b2_report.json:11759–11777,11920–11938`.

Hai contrast với strongest comparator được tôi tính lại độc lập. Chúng chưa được xuất thành C6 contrasts trong report hiện có. Pipeline hiện vẫn ưu tiên PL20 vs C10 tại `scripts/analyze_phase_b2.py:267–272`.

**Tổng kết validation:**

- Recall superiority với p raw < .05 — **0/4**.
- Accuracy non-inferiority dựa trên CI — **0/4**.
- Joint success — **0/4**.

Đây là stress test trên validation, không phải phán quyết cuối cùng cho held-out test.

Một chi tiết cần giải thích cho reviewer là Dream vs C00 có percentile bootstrap CI dương nhưng sign-flip p=.0591. Exact sign-flip cho contrast này là .0625. Hai thủ tục suy luận khác nhau có thể đưa ra kết quả như vậy trên mẫu nhỏ và nhiều ties. Phải tuân thủ criterion đã khóa.

#### 3.2.2. Vì sao LLaDA Groups tăng nhưng Recall giảm?

Tại `scripts/analyze_phase_b2.py:54–64`:

\[
\mathrm{Groups}=\sum_{q=1}^{n} U_q,
\]

\[
\mathrm{Recall@8}
=\frac1n\sum_{q=1}^{n}\frac{U_q}{G_q},
\]

trong đó \(U_q\) là số valid groups được tìm thấy, \(G_q\) là tổng gold groups của prompt.

Hai metrics gán trọng số khác nhau cho một group bổ sung.

Kết quả thực tế:

| Metric | LLaDA C00 | LLaDA PL20 |
|---|---:|---:|
| Valid hits /160 | 99 | 96 |
| Distinct Groups | 22 | 29 |
| Coverage Recall@8 | .081295 | .080381 |
| Normalized Recall@8 | .158333 | .191667 |
| Accuracy | .61875 | .60000 |

Nguồn `B2/phase_b2_report.json:5232–5300,8514–8619`.

**Tôi đã đối chiếu từng prompt validation.**

| Validation ID | C00 Recall | PL20 Recall | Δ |
|---|---:|---:|---:|
| covqa_012 | .0833 | .2083 | +.1250 |
| covqa_034 | .2083 | .1667 | −.0417 |
| covqa_046 | .0741 | .0370 | −.0370 |
| covqa_058 | .0333 | .1000 | +.0667 |
| covqa_061 | .0263 | .0526 | +.0263 |
| covqa_074 | .0000 | .0263 | +.0263 |
| **covqa_112** | **.3333** | **.0000** | **−.3333** |
| covqa_116 | .0000 | .0625 | +.0625 |
| covqa_137 | .0000 | .0870 | +.0870 |

11 prompt còn lại không thay đổi Recall.

Thứ tự ID đã đối chiếu với `MT/matched_temp_report.json:1868–1888`.

Riêng `covqa_112` đóng góp:

\[
-\frac{0.3333}{20}=-0.01667.
\]

Tổng đóng góp của 19 prompt còn lại khoảng \(+.01575\).

Kết quả cuối cùng:

\[
\Delta R=-.01667+.01575=-.000914.
\]

**Đây là sự khác biệt về estimand hoàn toàn hợp lệ.** Một phương pháp có thể mở thêm nhiều nhóm đáp án ở những câu có gold support rộng, đồng thời đánh mất một đáp án có trọng số lớn ở câu có gold support hẹp.

Nó cũng cho thấy một cơ hội đóng góp khoa học rất tốt. Paper nên phân tích heterogeneity theo gold-support size, hit rate và baseline concentration.

Tuyệt đối không loại `covqa_112` hoặc đổi primary metric sau khi quan sát held-out results.

#### 3.2.3. Equal-Hit Rarefaction chưa cứu được C6

| Strict Det → PL20 | Rarefied Groups | N_common | N_informative | p |
|---|---:|---:|---:|---:|
| Dream | 26.87→33.78 | 15 | 13 | .1528 |
| LLaDA | 21.74→26.00 | 14 | 13 | .3791 |

Nguồn `B2/phase_b2_report.json:11797–11819,11958–11980`.

Cả hai có hướng tích cực. Bằng chứng CI và significance chưa đủ mạnh để xác nhận within-valid mode expansion.

`M:156` còn báo rarefaction `35.51 vs 30.88, p=.0498` cho Dream PL20 vs LCR+PL. Contrast này không có artifact tương ứng trong `gate_b1_report.json`, vì `scripts/analyze_gate_b1.py:143–155` loại `q_data` trước khi serialize và không xuất rarefaction contrast đó.

Cần bổ sung artifact tái lập.

Ngoài ra, `M:83` nói dùng 5.000 rarefaction resamples. Thực tế:

- Matched-temperature dùng 500 tại `scripts/analyze_matched_temp_control.py:286`.
- Phase B2 dùng 2.000 tại `scripts/analyze_phase_b2.py:274–276`.
- Sign-flip rarefaction dùng 5.000 tại `scripts/analyze_b0_closure.py:153–154`.

Tôi khuyến nghị thay Monte Carlo rarefaction bằng kỳ vọng hypergeometric chính xác:

\[
E[U_q(m)]
=
\sum_g\left[
1-\frac{\binom{h_q-h_{qg}}{m}}{\binom{h_q}{m}}
\right].
\]

Với K=8, chi phí CPU rất nhỏ và có thể loại bỏ một nguồn Monte Carlo noise.

#### 3.2.4. Power tại n=95

`Lock:40–45` lưu paired SD cho C00 và LLaDA C10. C10 không phải comparator chính được khóa. Hai SD quan trọng còn thiếu là Dream DAEDAL và LLaDA Strict Det.

Tôi tính lại:

| Contrast | Paired SD Recall | Paired SD Acc | ΔAcc quan sát gần đúng cần đạt để CI_low ≥ −.03 tại n=95 |
|---|---:|---:|---:|
| Dream vs C00 | .0442 | .1818 | +.0066 |
| Dream vs DAEDAL | .0305 | .1235 | −.0052 |
| LLaDA vs C00 | .0880 | .1585 | +.0019 |
| LLaDA vs Strict Det | .0867 | .1455 | −.0007 |

Cột cuối dựa trên normal approximation:

\[
\widehat{\Delta A}
\gtrsim
\frac{1.96s_{\Delta A}}{\sqrt{95}}-.03.
\]

Đây là phép tính planning với giả định SD validation có tính đại diện, chưa phải guaranteed bootstrap power.

Với bốn Recall contrasts trong cùng một Holm family, nếu dùng ngưỡng bảo thủ đầu tiên \(\alpha=.0125\), MDE xấp xỉ cho 80% power lần lượt là:

- Dream vs C00 — **.0151**.
- Dream vs DAEDAL — **.0105**.
- LLaDA vs C00 — **.0302**.
- LLaDA vs Strict Det — **.0297**.

So với effect sizes quan sát được, cả hai LLaDA contrasts và Dream vs DAEDAL đều có rủi ro lớn.

**Nâng n từ 20 lên 95 giúp giảm uncertainty. Nó không tự biến effect size âm thành effect size dương.**

#### 3.2.5. Nếu Groups và SVP significant nhưng Recall không dương thì sao?

Theo `Lock:39–50` và `M:217`, criterion là:

\[
[\Delta R>0 \land p_{\mathrm{Holm}}<.05]
\land
[\mathrm{CI}_{low}(\Delta A)\geq-.03].
\]

Nếu LLaDA có:

- Groups tăng significant.
- SVP tăng significant.
- Rarefaction tăng.
- Recall@8 bằng 0 hoặc âm.

thì **C6 thất bại cho contrast tương ứng**.

Nếu paper yêu cầu cả hai comparator trên cả hai model đều pass, global C6 cũng thất bại.

Pre-registration hiện ghi hai loại comparator nhưng chưa xác định đủ rõ có bốn independent claims, hai model-specific conjunctions hay một global conjunction.

Tôi khuyến nghị khóa bốn model–comparator contrasts riêng, giữ C6 global là conjunction, đồng thời cho phép báo cáo từng kết quả đạt hoặc không đạt một cách minh bạch.

Không được dùng C10 làm comparator thay thế sau khi DAEDAL hoặc Strict Det không pass.

---

### Major Concern 3 — Ngân sách 25.82 CU không khả thi cho ma trận đã khóa

#### 3.3.1. Reconciliation chi phí thực tế

| Wave | Số runs | Benchmark wall-time | CU báo cáo |
|---|---:|---:|---:|
| B1-A | 8 | 914.87 s | |
| B1-B | 18 | **3.578,76 s** | |
| B1-Temp | 8 | 2.053,52 s | |
| **Wave 1** | **34** | **6.547,15 s** | **24.95** |
| B2-A | 18 | 4.181,95 s | |
| B2-B | 6 | 1.063,39 s | |
| **Wave 2** | **24** | **5.245,34 s** | **17.57** |

Tôi cộng trực tiếp `wall_sec` của từng task trong:

- `B1/timing_b1_a_clean.json:5–42`
- `B1/timing_b1_b_stopping.json:5–92`
- `B1/timing_b1_temp_factorial.json:5–42`
- `B2/timing_b2_a_factorial.json:5–92`
- `B2/timing_b2_b_transfer.json:5–32`

`results/experiment_ledger.json:44–51` ghi B1-B là 3.478,76 giây và tổng là 6.447,15 giây.

**Ledger thiếu đúng 100 giây.**

Ngoài ra, ledger ghi:

- 76.85 → 46.47 CU sau Gate B1, chênh **30.38 CU**.
- Estimated Wave 1 consumption chỉ 24.95 CU.
- Balance trước Wave 2 còn 44.18 CU.
- 44.18 → 25.82 CU, chênh **18.36 CU**.

`S:17` có giải thích `.79 CU` settlement của Wave 2. Chênh lệch trước đó vẫn cần được reconcile.

#### 3.3.2. Khả năng chạy còn lại

Dùng session Wave 1 làm operating estimate:

\[
r=\frac{24.95}{7162}\times3600
\approx12.54\ \mathrm{CU/hour}.
\]

Do đó:

\[
25.82\ \mathrm{CU}\approx7{,}412\ \mathrm{s}
\approx123.5\ \mathrm{minutes}.
\]

Nếu giữ 15% dự phòng, còn khoảng **105 phút** cho công việc dự kiến.

Đây là tốc độ suy ra từ ledger và session timing trong repo. Không phải cam kết giá Colab của phiên tiếp theo.

#### 3.3.3. Ước tính theo từng cell thực tế

Tôi dùng `run_sec` để loại phần lớn model-loading overhead, do đó các con số sau tương đối lạc quan.

| Cell | Validation runtime | Extrapolation held-out | CU ước tính |
|---|---:|---:|---:|
| Dream CovQA K8 | 87–91 s /20q | 413–432 s /95q | 1.44–1.50 |
| LLaDA CovQA K8 | 93–97 s /20q | 442–461 s /95q | 1.54–1.61 |
| Dream InfChat K8 | 208–214 s /20q | 520–535 s /50q | 1.81–1.86 |
| LLaDA InfChat K8 | 204–211 s /20q | 510–528 s /50q | 1.78–1.84 |
| Short 32-step | 74–83 s /24q | 93–104 s /30q | .32–.36 |
| LLaDA2 CovQA Det | 365.23 s /20q | 1.735 s /95q | 6.04 |
| LLaDA2 CovQA PL20 | 385.14 s /20q | 1.829 s /95q | 6.37 |

Nguồn gồm:

- `B1/val_unseen/panel_b1_a/*/run_meta.json:49–51`
- `B1/val_unseen/panel_b1_b/*_pos0_inf_*/run_meta.json:49–51`
- `B1/val_unseen/panel_b1_b/b1b_llada2_strict_tpp_at{00,20}/run_meta.json:48–50`
- `B2/short_suite/b2_{dream,llada}_pl20_short/run_meta.json:57–59`

#### 3.3.4. Một phép tính đủ bác bỏ feasibility hiện tại

| Cụm thí nghiệm | Runtime extrapolated | CU |
|---|---:|---:|
| C5a, 2 models × 4 cells, CovQA | 3.487,55 s | 12.15 |
| C5b, 4 cells LLaDA K8, CovQA | 1.816,54 s | 6.33 |
| C5c, chỉ hai LLaDA2 cells, CovQA | 3.564,26 s | 12.42 |
| **Tổng** | **8.868,35 s** | **30.90** |

Chưa tính:

- C3 Base dLLM và AR.
- C4 EOSER.
- SDAR.
- Dream DAEDAL.
- InfChat.
- Short30.
- K=32.
- Model loads, dependency setup, checkpoint download, retry và session settlement.

Ngay cả khi thu C5a xuống một model LLaDA theo `Roadmap:78`, ba cụm trên vẫn khoảng **25.01 CU**, gần hết toàn bộ số dư.

#### 3.3.5. C6 riêng nó có thể tiêu bao nhiêu?

Ước tính năm fixed-step policy configurations:

- Dream C00, PL20.
- LLaDA C00, Strict Det, PL20.

Cho cả CovQA, InfChat và Short30:

| Thành phần | CU ước tính |
|---|---:|
| 5 CovQA cells | 7.62 |
| 5 InfChat cells | 9.06 |
| 5 Short cells | 1.69 |
| **Tổng trước DAEDAL** | **18.36** |

Dream DAEDAL có runtime legacy 263.94 giây cho 20 CovQA + 20 InfChat. Dùng hệ số ngoại suy từ 2.5 đến 4.75 theo task mix, cộng giả định 100 giây cho Short, toàn bộ C6 hẹp vào khoảng **21.0–23.1 CU trước overhead**.

Đây là phép ngoại suy quy hoạch, có sử dụng runtime proxy cho C00 và các cấu hình chưa được đo đồng nhất. Cần pilot validation để xác nhận.

**C6 hẹp có khả năng chạy vừa ngân sách. C6 cùng toàn bộ C3–C5 chắc chắn vượt ngân sách theo throughput quan sát được.**

Điều này phù hợp với chính kế hoạch gốc `Roadmap:68–87,110–117`, vốn dành:

- C3–C5 khoảng 22–28 CU.
- C6 khoảng 38–47 CU.
- Tổng Phase C khoảng **60–75 CU**.

Khoản thiếu so với kế hoạch ban đầu là **34.18–49.18 CU**.

#### 3.3.6. Runner chưa sẵn sàng

Tôi không tìm thấy `scripts/run_phase_c_colab.py`.

Các runner có sẵn là:

- `scripts/run_gate_b1_colab.py`
- `scripts/run_phase_b2_colab.py`
- `scripts/run_benchmark.py`

`run_benchmark.py:75–90` có hỗ trợ lựa chọn `test_unseen` và `short_test`. Tuy nhiên, các thành phần sau chưa được đóng thành một Phase C orchestration hoàn chỉnh:

- Run matrix bất biến.
- Dependency validation.
- Budget watchdog.
- Resume có kiểm tra configuration identity.
- Atomic per-task metadata.
- Complete-family statistical aggregation.
- Kiểm tra đủ toàn bộ comparator trước khi kết luận.

Tại `scripts/run_benchmark.py:228–231,288–300,611–629,646–667`, runner có thể skip IDs đã xử lý, trong khi các bộ đếm NFE, displacement và acceptance lại được khởi tạo ở invocation mới. Resume có nguy cơ tạo metadata chỉ phản ánh phần chạy cuối.

Đây là rủi ro lớn khi chỉ có một lần mở test được phép.

---

### Major Concern 4 — Option A chưa đủ mạnh để bảo vệ semantic diversity

#### 3.4.1. Markdown và JSON không đồng bộ

| Evaluator | Báo cáo Markdown | JSON gốc |
|---|---|---|
| DeBERTa-NB .102 | Acc .800, F1 .818, ARI .271 | **Khớp** |
| DeBERTa-NB .500 | ARI .548, rho .428 | **Không có** |
| DeBERTa-NLI .60/.70 | ARI .540/.562 | **Không có** |
| Mistral listwise | ARI .237, rho .413, shuffle .388 | **Khớp, n=30** |
| Mistral partition_pairwise | ARI .361, rho .469, shuffle .668 | **Không có** |
| Mistral pairwise equivalence | Acc .625, F1 .706 | **Khớp, n=40** |

Nguồn:

- `OA/OPTION_A_CALIBRATION_REPORT.md:11–19`
- `OA/option_a_calibration_report.json:14–53`
- `S:199–205`
- `Lock:52–64`

Tôi kiểm tra tiếp generator `scripts/calibrate_noveltybench_option_a.py:196–212,229–251,275–302,325–345`.

Script này:

- Tạo DeBERTa classifier threshold .102.
- Chạy Mistral listwise partition trên 30 human prompts mặc định.
- Chạy Mistral pairwise equivalence trên 40 validation pairs.
- Xuất hai dòng evaluator trong Markdown.

**Không có pipeline tương ứng để tái tạo đầy đủ năm dòng hiện đang xuất hiện trong Markdown final.**

Điều này không đủ để cáo buộc số liệu bị bịa đặt. Có thể các tác giả có một thí nghiệm ad hoc chưa được đóng gói. Nhưng từ bằng chứng repo hiện tại, những kết quả đó chưa đạt reproducibility standard.

#### 3.4.2. `n=25` thực sự đến từ đâu?

Tôi xác nhận cache NoveltyBench public human partitions có:

- 100 prompts với mean gold distinct_k = 5.58.
- 25 prompt đầu tiên có mean gold distinct_k = 5.48.

Như vậy, số 5.48 trong báo cáo tương thích với một subset 25 prompt.

Tuy nhiên, tôi không tìm được prediction partition gốc chứng minh `5.88`, ARI `.361`, rho `.469` và shuffle `.668` của Mistral pairwise trên subset đó.

Ngay cả khi xác nhận được các con số này, `M:85` và `OA/OPTION_A_CALIBRATION_REPORT.md:18` viết “eliminates cluster-count bias” vẫn quá mạnh.

\[
5.88-5.48=+0.40.
\]

Bias quan sát được vẫn dương.

#### 3.4.3. Những tín hiệu yếu cần công khai

`OA/option_a_calibration_report.json:14–51` còn có:

- DeBERTa-NB adversarial pass **9/12**.
- Human-partition ARI **.2714**.
- Distinct-count Spearman **.0804**.
- Cross-judge ARI giữa NB và Mistral listwise chỉ **.0195**.

Mistral Val Acc .625 tương ứng 25/40. Wilson 95% CI xấp xỉ **[.470,.758]**.

Các evaluator có thể hữu ích như robustness measurements. Tôi sẽ không chấp nhận diễn giải rằng chúng đã xác minh human-level semantic novelty.

#### 3.4.4. Pairwise clustering có lỗi thiết kế tiềm tàng

`scripts/audit_noveltybench_option_a.py:35–49` dùng greedy clustering theo cluster heads.

Hệ quả:

- Kết quả phụ thuộc response order.
- Pairwise equivalence có thể không transitive.
- Representative đầu tiên ảnh hưởng các membership về sau.

Tại `:69–105`, script sử dụng tám predictions đầu tiên, không lọc chỉ các valid responses trước khi tính distinct_k.

Như vậy, empty output, malformed answer hoặc refusal vẫn có thể tạo cluster riêng.

Tôi yêu cầu báo cáo song song:

- `distinct_k_all`.
- `distinct_k_valid`.
- Valid yield.
- Utility và relevance.
- Shuffle variance.
- Cross-judge agreement.

#### 3.4.5. Có bắt buộc human evaluation không?

ACL không đặt một yêu cầu chung rằng mọi bài diagnostic đều phải có human evaluation.

Tuy nhiên, với **ARI .361 trên benchmark bên ngoài**, không có human evaluation trực tiếp trên InfChat và claim về “distinct valid ideas”, tôi đánh giá đây là một rủi ro đáng kể cho Clear Accept.

Khuyến nghị:

- 30–50 InfChat prompts.
- Hai annotators độc lập, blinded policy labels.
- Chấm relevance, usefulness, completeness, redundancy và semantic equivalence.
- Báo cáo agreement và adjudication.
- Cố định sampling plan trước khi xem held-out outputs.

Nếu nguồn lực không cho phép, giới hạn InfChat thành complementary automated evidence. CoverageQA phải giữ vai trò primary evidence.

---

### Major Concern 5 — Có thực sự mở thêm valid knowledge modes?

#### E6 V2 chưa xác minh tuyệt đối matcher

`M:83` và `S:183–184` tuyên bố 0/805 missed synonyms và max normalization gap `.0073`.

JSON `B2/phase_b2_e6_v2_audit.json:477–487,610–658` xác nhận:

- 805 non-empty unmatched samples.
- 0 synonym được NLI phục hồi ở threshold .60.
- 23 strict-vs-default matcher disagreements.
- Family-mean gap tối đa .0073.

Tuy nhiên, một individual run có gap **.0125** tại `:293–305`.

Hai giới hạn nữa:

1. 12 run E6 audit ở đây không bao gồm các PL20 run tái sử dụng từ B1.
2. `scripts/audit_covqa_e6_v2.py:503–543` có logic deduplication và lựa chọn alias. Kết quả 0 recovered phụ thuộc khả năng nhận diện của NLI và cách dựng đối chứng.

Câu phù hợp là:

> The specified NLI audit recovered no additional synonyms among 805 unmatched validation outputs.

Chưa thể loại trừ hoàn toàn normalization bias hoặc false negatives của ground-truth coverage.

Các cross-embedder correlations cũng cần attribution đúng. `B2/phase_b2_e6_v2_audit.json:716,771` đặt Spearman là `null`. Những số `.9813/.9190` có nguồn ở `results/phase_b0/e6_v2_final_t1_t4.json:1444,1603`, thuộc audit trước đó.

#### Transfer bốn kiến trúc chưa thuyết phục

| Model | Det→PL20 Groups | Recall | Acc |
|---|---:|---:|---:|
| Dream | 27→37 | .083→.098 | .606→.625 |
| LLaDA | 23→29 | .084→.080 | .631→.600 |
| LLaDA2 | 17→23 | .057→.067 | .781→.769 |
| SDAR | 23→26 | .065→.070 | .575→.556 |

SDAR có `p=.4497`, NI CI low `−.11875` tại `B2/phase_b2_report.json:11982–12000`.

Đối với SDAR:

- NLI clusters giảm `5.65 → 5.55`.
- GeoPPL tăng `21.31 → 22.66`.
- Clean rate giảm `.931 → .906`.

Nguồn `B2/phase_b2_nli_geoppl_summary.json:2–40`.

LLaDA2 chỉ có CovQA trong bảng tổng hợp. SDAR chưa có ShortComp cho hai policy này.

Do đó `M:12,240` viết “passing every guardrail” và “transfers zero-tuning across four models” cần giới hạn thành **descriptive group-count transfer**.

---

### Major Concern 6 — Selection bias khi chọn PL20 và strongest comparator

Đây là một vấn đề reviewer hoàn toàn có thể phát hiện.

`Roadmap:55` dự kiến fixed PL sweep `{.1,.2,.5}`. B2 runner thực tế tại `scripts/run_phase_b2_colab.py:192–195` chạy thêm `.05`.

Kết quả `B2/PHASE_B2_REPORT.md:26–27`:

| LLaDA | Groups | Recall | Acc |
|---|---:|---:|---:|
| PL(.05) | 27 | **.092** | **.625** |
| PL(.20) | **29** | .080 | .600 |

PL05 có Recall và Acc cao hơn PL20, dù Groups thấp hơn.

PL05 xuất hiện tại `S:178` nhưng bị bỏ khỏi Table 6 ở `M:173–199`.

PL05 thiếu InfChat và ShortComp nên chưa đủ điều kiện được xác nhận là strongest compliant comparator. Tuy nhiên, việc loại nó khỏi manuscript trong khi tuyên bố khóa PL20 theo empirical evidence sẽ tạo cảm giác cherry-picking.

Cách xử lý hợp lý:

- Giữ nguyên PL20 đã chọn.
- Báo cáo đầy đủ PL05.
- Nêu rõ rationale chọn một fixed scale dùng chung cho nhiều model.
- Công khai các deviation khỏi dự kiến sweep.
- Định nghĩa comparator eligibility bằng quy tắc tái lập.

Không nên mở một vòng hyperparameter tuning lớn mới để tìm winner.

---

### Major Concern 7 — Zero Leakage và reproducibility governance

Tôi kiểm tra metadata của `configs/split_manifest.json` và xác nhận:

| Dataset | Dev | Validation | Test | Validation/test intersection |
|---|---:|---:|---:|---:|
| CoverageQA | 30 | 20 | 95 | 0 |
| INFINITY-CHAT100 | 30 | 20 | 50 | 0 |

`results/experiment_ledger.json:4–18` ghi nhận 0 test touches, 0 short-test touches và số dư 25.82 CU.

**Tôi không đọc prompt hay mẫu test nào.**

Tuy nhiên, có một khác biệt cần chủ động giải quyết giữa *statistical leakage* và *physical data access*.

`src/data_utils.py:80–98` thực hiện `json.loads` trên từng dòng frozen dataset. Các script sau lọc ID sau khi gọi loader:

- `scripts/run_benchmark.py:75–82`.
- `scripts/analyze_gate_b1.py:88–91`.
- `scripts/analyze_phase_b2.py:102–106`.
- `scripts/audit_noveltybench_option_a.py:60–62`.

Theo implementation này, một validation job sử dụng loader có thể deserialize cả frozen file trước khi giữ lại validation records.

Không có bằng chứng trong audit này rằng tác giả dùng test outcomes để tuning. Tuy nhiên, câu `M:248` khẳng định tuyệt đối chưa từng access bất kỳ test item nào không được bảo chứng bởi implementation hiện tại.

Cần:

- Tách storage hoặc dùng indexed split-specific reader.
- Kiểm tra allowlist trước khi deserialize nội dung ngoài split.
- Log split, prompt IDs hoặc hashes và artifact provenance.
- Phân biệt “no test evaluation or model selection” với “no physical access”.

`M:248` cũng nói ledger lưu toàn bộ git commits, exact configurations và seeds. File ledger hiện tại chủ yếu gồm wave summaries, hardware, timing và đường dẫn. Các metadata chi tiết nằm phân tán trong từng run.

Tôi chưa xác minh được claim `104/104 pytest` bằng một lần thực thi độc lập trong audit chỉ đọc này.

---

## 4. Những điểm tích cực thực sự đáng giữ

Sau hàng loạt vấn đề trên, tôi muốn nhấn mạnh paper vẫn có nền tảng đáng đầu tư.

### 4.1. Taxonomy hai loại collapse

`P:13–18` phân biệt:

- Usable-answer yield loss.
- Within-valid mode concentration.

Đây nên là trục chính của toàn bộ paper. Nó kết nối được accuracy, stopping, rarefaction, semantic diversity và negative results tốt hơn cách kể chuyện theo Wave/Gate hiện tại.

### 4.2. Stopping intervention là một negative result có giá trị

Discovery 2 vẫn có đóng góp lớn dù SAS-Pos0 và SAS-Commit bị prune.

Nó cho thấy:

- Empty outputs, short outputs và valid-mode concentration có thể xuất phát từ những cấu phần khác nhau.
- Ngăn EOS tại vị trí đầu tiên có ích trong một số failure modes.
- Suppression rộng có thể làm tăng độ dài nhưng đồng thời tạo repetition hoặc overshoot.
- GeoPPL thấp vẫn có thể đồng hành với chất lượng kém.

Ví dụ Full SAS có GeoPPL `8.47/6.57`, trong khi repetition vượt guardrail.

Đây là bằng chứng thực nghiệm tốt cho luận điểm rằng fluency proxy đơn lẻ không đủ để đánh giá mitigation.

### 4.3. Việc loại bỏ các module do chính tác giả đề xuất

Đây là một scientific strength nếu manuscript trình bày trung thực bằng factorial results, costs và failure conditions.

Một bài paper sẵn sàng công khai intervention thất bại thường đáng tin hơn một bài chỉ trình bày winner sau tuning.

### 4.4. Một số phản biện trước đã được xử lý đúng

Đối chiếu `R:93–102` với implementation:

| Reviewer concern trước | Trạng thái sau Wave 2 |
|---|---|
| LCR và TPP bị trộn với candidate-dependent EOSER | Đã cải thiện trong B1-A |
| Trộn pre-top-p và post-top-p factorial | Đã sửa trong B1-Temp |
| Không có denominator cho acceptance | Đã bổ sung |
| Earliest và boundary EOS chưa tách | Đã sửa phần lớn |
| Thiếu NI criterion | Đã implement đúng về cơ bản |
| Direct interaction contrasts | Mới hoàn thành một phần |
| Hai strong judges và regression gate | Chưa đạt như cam kết |
| Ledger và CU feasibility | Chưa đạt |
| Held-out mechanism confirmation | Chưa thực hiện |

---

## 5. Minor Issues, Manuscript và Figures QA

### 5.1. Bản thảo 8 trang hiện chưa đạt độ hoàn thiện của ACL Main

Tôi không cho rằng paper thiếu nội dung. Vấn đề là tỷ lệ giữa bằng chứng, diễn giải, phương pháp và thông tin vận hành chưa hợp lý.

Bản Markdown dài khoảng 6.188 từ theo phép đếm whitespace, với rất nhiều số liệu, bảng rộng và code identifiers. PDF hiện có chín trang A4, references bắt đầu ở trang cuối. Việc này chưa tự chứng minh paper vi phạm giới hạn nội dung, vì [ACL 2027 áp dụng giới hạn tám trang nội dung cho long paper](https://2027.aclweb.org/calls/main/) theo quy định ARR.

Nhưng bản thảo đọc giống một **extended experimental report** hơn một research paper đã được biên tập.

Những dấu hiệu rõ nhất:

- Abstract tại `M:18–20` quá dày số liệu.
- TL;DR lặp lại abstract và introduction.
- Wave, Gate, CU, version và pre-registration boilerplate xuất hiện quá nhiều.
- Table 4–6 có nhiều cột nhưng thiếu paired uncertainty ở contrast quan trọng.
- Section 6 chỉ là placeholders.
- Formalization mới dừng ở một identity và ba prediction statements.
- Phần limitations quá ngắn so với mức độ phức tạp của intervention.

### 5.2. Cấu trúc 8 trang tôi đề xuất

| Nội dung | Trang |
|---|---:|
| Introduction và contributions | .90 |
| Related work, novelty boundaries | .70 |
| Formalization và mechanistic hypotheses | 1.25 |
| Experimental protocol và metrics | .85 |
| Base gap và stopping evidence | 1.15 |
| Filtering × order và temperature mechanisms | 1.35 |
| Held-out evidence, minimal intervention, negative results | 1.45 |
| Discussion và conclusion | .35 |
| **Tổng** | **8.00** |

Limitations, ethics, references và supplementary artifacts được bố trí theo quy định submission tương ứng.

### 5.3. Kiểm tra Table 1–8

| Bảng | Vấn đề | Đề xuất |
|---|---|---|
| Table 1 | Claim superiority và novelty hơi mạnh | Bổ sung *A Tale of Two Temperatures*, định nghĩa rõ estimation target của từng prior |
| Table 2 | p-value Recall cạnh group counts, GeoPPL thuộc task khác | Thêm Hits/Acc, làm rõ task và đơn vị rarefaction |
| Table 3 | Sai một số Short<12w, EOS support không rõ | Chia thành stopping outcomes và trajectory diagnostics |
| Table 4 | Gộp CovQA không veto với InfChat có veto | Tách panel, ghi flags và paired contrasts |
| Table 5 | Thiếu Recall từng cell, thiếu ba interaction null | Báo đầy đủ coefficient, CI, p và K support |
| Table 6 | Thiếu NFE, equal-hit, PL05, LLaDA LOO, paired NI | Tách main comparison và appendix factorial |
| Table 7 | Gom nhiều models, endpoints và comparisons trong một hàng | Mỗi primary statistical hypothesis có một dòng |
| Table 8 | Thiếu valid-only distinct_k, utility, order sensitivity | Bổ sung evaluator agreement và uncertainty |

**Table 6 chưa nên gọi là Complete Factorial.** Có các run thiếu Short, một số ablation bị bỏ khỏi manuscript, và aggregation across tasks chưa nhất quán.

### 5.4. Kiểm tra qualitative examples

Tôi đối chiếu ba ví dụ trong manuscript với predictions validation.

#### `infchat_002` tại `M:124`

Dream được trích:

```text
['.', '.', 'I', '"']
```

Chuỗi này khớp:

`B1/val_unseen/panel_b1_b/b1b_dream_maskgit_plus_pos0_inf_at00/predictions.jsonl:1`

Trong khi:

`results/phase_a5_ws5/ws5_s2_dream/ws5_val_dream_c00_thalf/predictions.jsonl:21`

có tám chuỗi rỗng.

Ví dụ đang gắn nhãn C00 cho output thực tế thuộc cấu hình có Pos0 veto.

Ngoài ra, câu `Dearest love,` trong LLaDA example chỉ có hai từ, sẽ bị chính `classify_open_outcome_symmetric()` tại `src/metrics/knowledge.py:63–71` xếp thành `tiny_junk`.

Cụm “four distinct clean verses” không đứng vững theo metric của paper.

#### `covqa_012` tại `M:202`

Các predictions Dream C00 và PL20 khớp với B1-A `predictions.jsonl:1`. Đây là qualitative example tốt, nên giữ.

#### `short_num_03` tại `M:203`

Tại `B2/short_suite/b2_dream_s1_c1_full_short/predictions.jsonl:18`, output đầu tiên chứa đoạn được trích nhưng tiếp tục đến hết câu. Tôi không thấy ending bị cắt đúng như `"note tha"` trong các predictions của example này.

Nên trích đúng draw index, nguyên văn và outcome theo verifier. Nếu cắt để tiết kiệm trang, cần đánh dấu rõ việc rút gọn do tác giả.

---

### 5.5. Bibliography chưa đạt chuẩn “Selected Verified Bibliography”

Các dòng `M:254–267` cần sửa nghiêm túc.

| Entry | Vấn đề |
|---|---|
| LLaDA và Dream | Cần BibTeX đầy đủ, official title, venue/status |
| Sourati / Wright | Gộp hai công trình và hai năm trong một entry |
| NoveltyBench | Thiếu thông tin thư mục đầy đủ và protocol version |
| EOSER | Title không khớp arXiv ID |
| TAPS | Tên bài và cách mở rộng acronym không khớp nguồn |
| TPP | Title sai, LCR được mở rộng sai |
| FFS | Title sai |
| Flexibility Trap / Answer First | Gộp hai paper riêng biệt |
| OSE | Có trong Table 1 nhưng thiếu bibliographic entry tái kiểm chứng |
| DAEDAL | Thiếu đầy đủ author và primary reference |

Một số nguồn tôi đã đối chiếu trực tiếp:

- [Yang et al., arXiv:2509.23924](https://arxiv.org/abs/2509.23924) — *Taming Masked Diffusion Language Models via Consistency Trajectory Reinforcement Learning with Fewer Decoding Step*.
- [Wu et al., arXiv:2601.22629](https://arxiv.org/abs/2601.22629) — *Denoising Time Matters: Diverse Generation in Diffusion Language Models*.
- [Jeon et al., arXiv:2609.34509](https://arxiv.org/abs/2609.34509) — LCR là **Low-Confidence Remasking**.
- [Che et al., arXiv:2610.24795](https://arxiv.org/abs/2610.24795) — *Who Gets Unmasked? Sampler-Induced Bias in Diffusion Language Models*.
- [Yeom et al., arXiv:2608.05687](https://arxiv.org/abs/2608.05687) — *Answer First, Reason Later: When Commitment Order Costs Accuracy in Diffusion Language Models*.

Đây là lỗi rất dễ làm giảm reviewer trust, nhất là khi related work quyết định trực tiếp mức novelty.

---

## 6. Đánh giá trực quan năm hình

Tôi đã kiểm tra cả năm PNG đính kèm và generator `scripts/generate_v342_figures.py`.

Độ phân giải 300 DPI đủ cho raster export. Hạn chế chính nằm ở lượng text, khả năng đọc khi thu nhỏ và fidelity với statistical evidence.

### Figure 1 — Framework

**Điểm: 4/10.**

- Quá nhiều chữ cho một framework figure.
- Trộn scientific mechanism, operational workflow, calibration và CU budget.
- Heading Wave 3 gần chạm biên phải.
- Nhiều thuật ngữ nội bộ như `Gate B1`, `Option A`, `CU`, `Wave 2` không giúp độc giả mới hiểu cơ chế.
- Dòng `Rank × Order significant` chưa phản ánh exploratory status.

**Đề xuất:** thay toàn bộ bằng một sơ đồ canvas nhỏ với hai candidate positions, hai token distributions, LCR selection, TPP selection và PL exploration. Phần cuối minh họa khác biệt giữa valid yield và within-valid coverage.

Đưa workflow dự án sang appendix hoặc bỏ.

### Figure 2 — Base gap và temperature scaling

**Điểm: 6.5/10.**

Panel A có một lỗi presentation nghiêm trọng. Ba nhóm dùng p Holm, riêng Dream T=1 thay bằng `Raref=-0.87`.

Code xác nhận tại `scripts/generate_v342_figures.py:305–309`.

Giá trị bị thay thế là `p_holm=.5585`, cũng là kết quả yếu nhất trong bốn Base comparisons. Reviewer có thể xem đây là selective annotation.

Panel B có hai vấn đề:

- Annotation “K=8 frozen” trỏ vào **K=16**, do `xy=(16,25)` tại `:337–339`.
- Figure vẽ prefix distinct groups tại `:334`, còn matched-temperature report trình bày mean over resampled subsets tại K trung gian.

Phải thống nhất estimand, thêm CI và giảm số đường trên một panel.

### Figure 3 — Stopping trade-off

**Điểm: 5/10.**

- Các nhãn `18.0 18.0` và `14.0 14.0` dính sát nhau.
- Panel A gộp phần trăm, GeoPPL, Groups và Rep4 nhân 10 trên một trục.
- Phải đọc kỹ mới biết tăng ở metric nào là tốt.
- Panel B không cho biết Base EOS timing chỉ có n=1 hữu hiệu.
- Chưa chỉ rõ timing thuộc CovQA trong khi panel A có nhiều số liệu InfChat.

Nên thay bằng small multiples hoặc paired effect plots. Mỗi metric có scale riêng và direction rõ ràng.

### Figure 4 — Mechanistic disentanglement

**Điểm: 5.5/10.**

Có lỗi chính xác tại `scripts/generate_v342_figures.py:531`:

```python
f"Dream p=.0305 vs LCR+PL\n..."
```

Giá trị tái lập là **.0315**.

Các vấn đề khác:

- Panel B sử dụng dual y-axis.
- Panel C có mũi tên cắt qua vùng annotation.
- Legend che một phần bar area.
- Panel C nêu Rank × Order `.0485` nhưng không trình bày các Sample × Order null results.
- Candidate acceptance được làm nổi bật trên Dream, thiếu counterexample LLaDA.

**Đây nên là hình trung tâm của paper**, nhưng cần thiết kế lại dưới dạng factorial interaction plots với uncertainty.

### Figure 5 — Pareto và transfer

**Điểm: 6/10.**

Đây là hình có ý tưởng khoa học tốt nhất trong bộ hiện tại.

Tuy nhiên:

- Nhãn tập trung ở vùng Recall `.08–.09`, SVP `.10–.12`, khó đọc khi thu nhỏ.
- Không có uncertainty.
- Pareto status chưa được định nghĩa toán học.
- `scripts/generate_v342_figures.py:635–665` hard-code các trạng thái pass/fail.
- LLaDA EGI được đánh pass với Acc `.481` vì legend chỉ xét Rep4 và ShortComp. Điều này dễ bị nhầm với full quality eligibility.
- Panel B chỉ trình bày Groups, che mất LLaDA Recall giảm và SDAR NLI giảm.
- Khối Option A calibration chiếm diện tích lớn, không liên quan trực tiếp tới transfer axis.

Tôi sẽ giữ Panel A sau khi sửa, thay Panel B bằng paired forest plot của ΔRecall, ΔAcc và ΔSVP trên từng architecture.

**Khuyến nghị chung:** chỉ giữ 3 hình chính trong main paper, xuất vector PDF và kiểm tra readability sau khi đặt đúng kích thước ACL two-column.

---

## 7. Kế hoạch hành động trước Wave 3

## P0 — Bắt buộc hoàn thành trước khi mở test

| ID | Công việc | Acceptance criterion |
|---|---|---|
| P0.1 | Khóa lại scientific framing | Mechanistic/diagnostic primary, minimal intervention secondary |
| P0.2 | Sửa merged metadata | Mỗi dataset có `run_meta`, config hash và NFE riêng |
| P0.3 | Validation bridge không Pos0 veto | Dream/LLaDA × Strict Det/PL20, InfChat |
| P0.4 | Chuẩn hóa Short protocol | Cùng L=64, steps=32, K=8, template và verifier |
| P0.5 | Recompute four C6 contrasts | Có đủ ΔRecall, p, Holm, NI CI, paired SD, rarefaction |
| P0.6 | Sửa NFE accounting | Có task-specific NFE và wall-clock, DAEDAL stage summaries |
| P0.7 | Hoàn thiện Option A provenance | Có raw partitions, thresholds, subset IDs, shuffle seeds và JSON tái lập |
| P0.8 | Sửa Phase C pre-registration | Có hypothesis registry, comparator, decision rule và failure policy |
| P0.9 | Xây dựng Phase C runner | Dry-run thành công trên validation, resume kiểm tra hash, đủ metadata |
| P0.10 | Chốt ngân sách thực | Forecast đầy đủ cộng overhead và reserve nằm trong số dư thực tế |
| P0.11 | Harden split governance | Validation loader không deserialize ngoài allowlist |
| P0.12 | Sửa numerical và statistical claims | Tất cả bảng, hình, abstract được sinh hoặc kiểm tra từ cùng artifact |

### P0.3 cần ngân sách riêng

Bốn bridge runs InfChat dựa trên timing B1 có thể tiêu khoảng **3 CU trước overhead** nếu tiếp tục dùng Colab A100.

Nên ưu tiên nguồn compute khác hoặc bổ sung ngân sách cho validation bridge. Nếu dùng chính 25.82 CU, phải trừ khoản này trước khi khóa ma trận held-out.

---

### 7.1. Ma trận Phase C đề xuất

Tôi đưa ra hai phương án.

#### Phương án A — Giữ mục tiêu Clear Accept cao nhất

**Bổ sung compute trước khi chạy.**

Giữ phạm vi Phase C gần với `Roadmap:68–87`.

| Claim | Ma trận tối thiểu đề xuất |
|---|---|
| C3 | Ít nhất một Base dLLM–AR pair, T=.6 và 1.0 |
| C4 | Dream, LLaDA × C00/C10, CovQA + InfChat |
| C5a | Dream, LLaDA × LCR/Strict × Det/PL20 |
| C5b | LLaDA fixed-rank Sample × Order, 4 cells |
| C5c | LLaDA2 và SDAR × Det/PL20 |
| C6 | Dream PL20/C00/DAEDAL và LLaDA PL20/C00/Strict Det |
| Quality | Short30 cho các primary policies, Rep4, GeoPPL |
| Evaluator | Locked InfChat audit trên local GPU |

Các cells trùng nhau phải được reuse khi configuration hash giống nhau.

Tôi sẽ sử dụng **60–75 CU tổng cho Phase C làm planning envelope ban đầu** theo roadmap, sau đó xác nhận lại bằng pilot và ma trận cụ thể. Cần thêm khoảng 34–49 CU so với hiện tại, chưa kể validation repairs nếu cùng sử dụng Colab.

Đây là phương án phù hợp nhất nếu mục tiêu ưu tiên là Clear Accept.

---

#### Phương án B — Giới hạn tuyệt đối 25.82 CU

Phải thực hiện **pre-test protocol amendment**, công khai thay đổi so với roadmap.

Tôi ưu tiên phương án mechanism-centric sau.

| Dataset | Cells | Nội dung | CU dự kiến |
|---|---:|---|---:|
| CovQA 95 | 8 | Dream/LLaDA × LCR/Strict × Det/PL20 | 12.15 |
| InfChat 50 | 4 | Dream/LLaDA × C00/Strict PL20 | 7.29 |
| Short30 | 4 | Cùng bốn policy chính | 1.36 |
| **Tổng generation** | **16** | | **20.80** |
| **Dư cho overhead và contingency** | | | **5.02** |

Ước tính này chưa bao gồm validation bridge, sử dụng các runtime proxy trên validation và giả định generation throughput tương đương.

**Phương án B xác nhận được:**

- Clean C5a factorial trên hai model.
- C6 vs C00.
- LLaDA C6 vs Strict Det trên CovQA.
- Open-ended complementary evidence.
- Short-answer guardrails.
- Candidate-level mechanism diagnostics.

**Phương án B không xác nhận đầy đủ:**

- Dream C6 vs DAEDAL.
- C3, C4, C5b và C5c trên held-out.
- Full four-architecture method claim.

Nếu chọn phương án này, phải viết lại scope trước khi mở test và thừa nhận C6 global theo protocol cũ chưa được kiểm định đầy đủ.

Một phương án khác nếu ưu tiên C6 hơn mechanism là giữ sáu CovQA primary cells, bốn InfChat C00/PL20 và sáu Short30 cells. Tôi ước tính khoảng **21.3 CU trước overhead**, với DAEDAL được dự toán bảo thủ từ mixed-task timing.

Tôi vẫn ưu tiên phương án mechanism-centric nếu không thể bổ sung ngân sách, bởi statistical outlook hiện tại của C6 khá yếu.

---

### 7.2. Pre-registration cần khóa lại những gì?

`Lock:39–50` hiện chưa đủ để một evaluator độc lập thực thi và đưa ra cùng phán quyết.

#### Family 1 — Phenomenon và stopping

- Liệt kê chính xác từng model, temperature, task.
- Chỉ định endpoint chính của C3 và C4.
- Xác định correction family cho Recall, SVP và Rep4.
- Phân biệt directional consistency với statistical confirmation.

#### Family 2 — Mechanistic hypotheses

Cần tách ít nhất:

\[
I_{\mathrm{filter}\times\mathrm{order}}
=
(R_{\mathrm{TPP,PL}}-R_{\mathrm{TPP,Det}})
-
(R_{\mathrm{LCR,PL}}-R_{\mathrm{LCR,Det}}).
\]

\[
I_{\mathrm{sample}\times\mathrm{order}\mid r}
=
(R_{r,1,PL}-R_{r,1,Det})
-
(R_{r,.6,PL}-R_{r,.6,Det}).
\]

\[
I_{\mathrm{rank}\times\mathrm{order}\mid s}
=
(R_{1,s,PL}-R_{1,s,Det})
-
(R_{.6,s,PL}-R_{.6,s,Det}).
\]

Nếu không chạy đủ ba loại contrast, giới hạn claim theo contrast thực sự được kiểm định. Không sử dụng Rank × Order để thay cho Sample × Order đã đăng ký.

#### Family 3 — C6

Khóa bốn contrasts:

1. Dream PL20 vs C00.
2. Dream PL20 vs DAEDAL.
3. LLaDA PL20 vs C00.
4. LLaDA PL20 vs Strict TPP Det.

Ghi rõ:

- Prompt là independent statistical unit.
- K=8.
- Coverage Recall@8 là primary superiority endpoint.
- Paired ΔAcc, margin −.03.
- Bootstrap percentile 95% CI, seed và số lần resampling.
- Two-sided sign-flip với Holm correction.
- Xử lý missing/corrupted samples.
- Quy tắc model-level và global success.
- Groups, Normalized Recall, Equal-Hit Rarefaction và SVP là secondary endpoints.

Nên giữ nguyên joint criterion. Việc đổi endpoint chỉ vì validation Recall bất lợi sẽ làm reviewer nghi ngờ tính độc lập của quyết định.

---

## P1 — Nâng từ Findings lên Main Conference

### P1.1. Matched-state mechanism replay

Trên các state validation có sẵn hoặc được capture khi chạy confirmation:

- Giữ nguyên logits và canvas.
- Dùng cùng candidate draws.
- Tính LCR, Strict Det và Strict PL position sets.
- Phân tầng stop/content, candidate probability, step và eligibility.
- Báo cáo paired differences theo prompt.

Điều này sẽ nâng chất lượng mechanistic evidence đáng kể mà không nhất thiết cần thêm model forward cho mỗi counterfactual policy.

### P1.2. Heterogeneity của Recall và Groups

Phải phân tích:

- Gold-support size.
- Baseline hit count.
- Prompts có số đáp án hợp lệ ít và nhiều.
- Prompts được cứu khỏi zero coverage.
- Prompts mất toàn bộ previously reachable groups.
- Concentration trong các valid draws.

Tôi đặc biệt muốn giữ trường hợp LLaDA `22 → 29 groups` nhưng `.081 → .080 Recall`. Đây có thể là một trong những kết quả thú vị nhất của paper nếu được phân tích nghiêm túc, vì nó minh họa trực tiếp giới hạn của việc dùng aggregate diversity làm proxy cho knowledge coverage.

### P1.3. Quality-conditioned semantic diversity

Tách:

\[
\mathrm{SVP}
=
P(\text{both valid})
\times
E[\mathrm{dissimilarity}\mid\text{both valid}].
\]

LLaDA B1-B có mean valid draws tăng `6.3 → 7.2`, đồng thời NLI clusters tăng `3.20 → 5.05`, theo `B1/gate_b1_inf_nli.json:53–64,89–100`.

Cần định lượng phần gain do yield và phần gain do within-valid diversity.

### P1.4. Human evaluation nhỏ nhưng đúng mục tiêu

Một blinded human audit trực tiếp trên outputs của paper có thể mang giá trị cao hơn việc bổ sung một evaluator tự động thứ tư.

### P1.5. Robustness của randomness

Nếu còn compute:

- Replicate một số primary cells trên validation với seed khác.
- Ghi rõ inference randomness và bootstrap randomness.
- Kiểm tra seed sensitivity đối với Groups, Recall và \(d_t\).

Không cần mở rộng K=32 trên toàn bộ policies trước khi hoàn thành các việc trên.

---

## P2 — Hoàn thiện manuscript và submission

1. Viết lại abstract khoảng 180–220 từ, chỉ giữ những con số quyết định chính.
2. Bỏ ngôn ngữ `Gate`, `Wave`, `CU`, `LOCK`, `PRUNE` khỏi main scientific narrative.
3. Thêm proposition về conditional commitment distribution và scope conditions.
4. Chuyển candidate acceptance curves, raw factorial tables và calibration details sang appendix.
5. Thay mọi hard-coded figure annotation bằng số liệu đọc từ artifact.
6. Chuẩn hóa BibTeX, official titles và author attribution.
7. Đổi `proves`, `completely frozen`, `strictly outperforms`, `without accuracy loss`, `eliminates bias` thành phát biểu tương ứng với bằng chứng thực tế.
8. Xây dựng artifact manifest có model revisions, hashes, commands, generation budgets, seeds và per-task statistics.

---

## 8. Điều kiện để tôi nâng recommendation lên Clear Accept

Tôi sẽ xem xét mức **8–9/10** nếu manuscript cuối cùng đáp ứng đồng thời các điều kiện sau.

| Điều kiện | Yêu cầu |
|---|---|
| Scientific novelty | Chỉ ra kết luận mới có thể kiểm chứng vượt khỏi TPP, stochastic ordering và FFS |
| Mechanism | Có matched-state evidence cùng held-out contrasts, phân biệt local filtering và trajectory effects |
| Statistical integrity | Không tráo endpoint, comparison hoặc correction family, báo cáo cả null results |
| Code fidelity | Mọi bảng map được tới đúng run configuration, task và budget |
| Knowledge reachability | Chứng minh hoặc giới hạn rõ within-valid mode expansion qua equal-hit analysis |
| Quality | NI và guardrails được kiểm tra đúng protocol |
| External validity | Scope transfer tương ứng bằng chứng trên từng architecture |
| Evaluator validity | Calibration tái lập, xử lý validity và order sensitivity, có human evidence hoặc giới hạn claim phù hợp |
| Presentation | Main paper truyền đạt rõ một scientific argument xuyên suốt |

C6 pass đầy đủ sẽ là một lợi thế lớn. Nếu C6 thất bại, con đường đến Clear Accept vẫn tồn tại nhưng đòi hỏi mechanism hoặc negative finding thực sự nổi bật, được xác nhận độc lập và có giá trị tổng quát.

---

## 9. Phán quyết cuối cùng của Area Chair

> **Recommendation: Borderline Reject, with substantial potential for revision into a strong empirical and mechanistic paper.**
>
> The submission addresses an important question directly aligned with the ACL 2027 special theme. Its strongest contribution is the systematic investigation of how confidence-based commitment can restrict finite-budget access to valid answers. However, the current manuscript overstates the generality of its mechanistic conclusions, presents an incompletely validated minimal intervention, and contains material inconsistencies in experimental provenance and inference-budget accounting. Confirmatory evidence and a substantially strengthened reproducibility protocol are necessary before acceptance.

**Quyết định của tôi cho thời điểm hiện tại là NO-GO đối với Wave 3 theo ma trận đã khóa.**

Ba việc cần thực hiện ngay, theo đúng thứ tự:

1. **Sửa fidelity và provenance**, đặc biệt InfChat Pos0 veto, NFE và Option A.
2. **Khóa lại scientific hypotheses và decision rules**, giữ nguyên sự trung thực của C6 ngay cả khi kết quả âm.
3. **Bổ sung compute hoặc chính thức thu hẹp Phase C trước khi mở test.**

Nếu tôi là PI của dự án này, tôi sẽ không dùng 25.82 CU cuối cùng để cố xác nhận rằng PL20 là một phương pháp vượt trội trên mọi model. Tôi sẽ đầu tư ngân sách đó vào những phép kiểm định có khả năng trả lời thuyết phục nhất câu hỏi trong chính tiêu đề paper — **những đáp án nào còn reachable, cơ chế nào khiến chúng biến mất, và trong điều kiện nào decoder có thể khôi phục chúng mà vẫn bảo toàn chất lượng**.

Đó là đóng góp có triển vọng nhất để cạnh tranh **ACL 2027 Main Conference — Special Theme Track**.