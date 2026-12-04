**Nếu nộp với các claim hiện tại, tôi nghiêng về Reject.** Hiện tượng đáng nghiên cứu, nhưng V3.1 đang tuyên bố mạnh hơn bằng chứng: metric đối xử bất đối xứng với AR/dLLM, kết luận về weights chưa được định danh nhân quả, “triangle” chưa phải một kết quả hình thức, và literature audit có lỗi trích dẫn thực sự.

Tôi đã đọc bốn tài liệu, đối chiếu các sampler/metric và JSON kết quả WS-1/2/3; đồng thời kiểm tra các nguồn gốc liên quan. Tôi không chạy lại GPU. WS-5 dưới đây được đánh giá như **kế hoạch chưa thực thi**.

**1. Problem scope, causal rigor và metric validity**

**1.1. Lỗi P0: cùng một câu trả lời có thể được coi là hợp lệ ở AR nhưng “truncated” ở dLLM.**

Trong [`classify_open_outcome`, dòng 50–60](/home/tuantb/diffusion_collapse/src/metrics/knowledge.py:50):

- Dưới ba từ → `tiny_junk`.
- Có chuỗi refusal → `spurious_refusal`.
- Có `act_len` và `act_len < 16` → `truncated_stub`.
- Còn lại → `substantive`.

Đây là **heuristic về độ dài**, chưa phải bộ đo tính hoàn chỉnh hay tính đúng.

Nghiêm trọng hơn, [`_compute_run_per_prompt`, dòng 211–216](/home/tuantb/diffusion_collapse/scripts/analyze_h1_h2_homogenization.py:211) chỉ lấy `act_lens` khi có trajectory. Các thư mục AR tôi kiểm tra không có trajectory; runner cũng chỉ lưu trajectory trong nhánh `is_diff` ở [dòng 363](/home/tuantb/diffusion_collapse/scripts/run_benchmark.py:363).

Tôi gọi trực tiếp hàm hiện tại với cùng câu:

```text
"Best Health Tips for Busy People", act_len=15   → truncated_stub
"Best Health Tips for Busy People", act_len=None → substantive
```

**Do đó `Clean%=100%` của AR và chênh lệch `ValidPair` đang chịu một bất đối xứng đánh giá có thể làm AR có lợi thế.** Chưa thể biết mức ảnh hưởng nếu chưa tính lại.

Repo tự cung cấp phản ví dụ:

- `infchat_032` yêu cầu tiêu đề một dòng, dưới 100 ký tự.
- `infchat_035` yêu cầu một câu có ít nhất hai R-colored vowels. Xem [dữ liệu, dòng 33 và 36](/home/tuantb/diffusion_collapse/data/frozen/infinity_chat100.jsonl:33).
- Báo cáo gọi kết quả `ActLen=15` là kết thúc tự nhiên; nhưng [WS-3, dòng 9–10](/home/tuantb/diffusion_collapse/results/phase_a5_plus/WS3_EOS_INTERVENTION.md:9) chấm cả hai `Trunc=1.00`.

Nếu hai prompt này đều được trả lời ngắn và đúng với dưới 16 token, trên mười InfChat prompt, hệ thống có thể đạt chất lượng thực tế tốt nhưng bị chấm **`Trunc≥20%`, `Clean≤80%`**, không thể qua Gate B `Trunc<5%`, `Clean≥85%`.

**Phải sửa định nghĩa trước khi thiết kế thuật toán tối ưu theo nó.** Giữ `ActLen<16` dưới tên `ShortOutputRate`; đánh giá premature termination bằng rubric hoàn chỉnh theo yêu cầu của prompt, áp dụng giống nhau cho mọi model.

---

**1.2. `ValidPair (Clean)` hữu ích, nhưng không phải thước đo thuần của H2.**

Công thức thực thi tại [`h1_h2.py:82`](/home/tuantb/diffusion_collapse/src/metrics/h1_h2.py:82) là:

\[
D_{\mathrm{VP}}(q)
=\frac{1}{\binom K2}\sum_{i<j}v_iv_jd_{ij}
=\frac{n_v(n_v-1)}{K(K-1)}\,\overline d_{\mathrm{valid}}.
\]

Với `K=8`:

| Số câu hợp lệ | Hệ số nhân với diversity có điều kiện |
|---|---:|
| 8 | 1.000 |
| 7 | 0.750 |
| 4 | 0.214 |

Giữ nguyên diversity giữa các câu hợp lệ, chỉ tăng số câu hợp lệ từ bốn lên tám đã làm metric tăng **4.67 lần**.

Điều này phù hợp nếu mục tiêu là **lợi ích tổng hợp của một pool tám câu trả lời**. Nhưng tăng `ValidPair` chưa chứng minh sampler đã giảm *direct semantic compression*: nó có thể chỉ sửa validity.

Tôi yêu cầu báo cáo đồng thời:

1. `CleanValidRate`.
2. Tỷ lệ cặp hợp lệ.
3. `conditional_dissimilarity`.
4. `ValidPair`.
5. Diversity của ý tưởng được người đánh giá xác nhận.

Code đã tính `conditional_dissimilarity`; không có lý do để chỉ đưa composite metric lên làm kết luận trung tâm.

Ngoài ra, “Clean” hiện chỉ là `substantive && Rep4<0.05` tại [`h1_h2.py:40`](/home/tuantb/diffusion_collapse/src/metrics/h1_h2.py:40). Nó **không xác nhận factuality, relevance, instruction following hay ý tưởng khác nhau**. Một câu dài, trôi chảy, lạc đề và không lặp vẫn có thể “Clean”.

---

**1.3. Common-support sửa được một vấn đề, đồng thời tạo ra estimand hẹp hơn.**

`size_matched_vendi_score` trả `NaN` khi không đủ `m` câu hợp lệ; contrast chỉ giữ prompt hữu hạn ở cả hai phía. Xem [`h1_h2.py:120`](/home/tuantb/diffusion_collapse/src/metrics/h1_h2.py:120) và [dòng 156](/home/tuantb/diffusion_collapse/src/metrics/h1_h2.py:156).

Vì vậy, common-support trả lời:

> Trên những prompt mà cả hai phương pháp đều tạo đủ câu hợp lệ, diversity khác nhau thế nào?

Nó không trả lời cho toàn bộ phân phối prompt. Eligibility vẫn phụ thuộc kết quả sau can thiệp.

Các kích thước mẫu trong [report, dòng 27](/home/tuantb/diffusion_collapse/docs/current/PHASE_A5_PLUS_REPORT.md:27) chỉ là `n=6/8`; bảng WS-2 có những ô `ValidVS m=4` chỉ còn **một hoặc hai prompt** ở [dòng 48–51](/home/tuantb/diffusion_collapse/docs/current/PHASE_A5_PLUS_REPORT.md:48).

Đặc biệt:

**`p_holm=1.0` không chứng minh tương đương.** Với mẫu nhỏ, nó có thể phản ánh thiếu power. Muốn viết “matches AR”, cần equivalence/non-inferiority margin được xác định trước và khoảng tin cậy đáp ứng margin ấy.

---

**1.4. Cỡ mẫu thực tế nhỏ hơn cách trình bày “20q, K=8” gợi ra.**

Theo [report:42](/home/tuantb/diffusion_collapse/docs/current/PHASE_A5_PLUS_REPORT.md:42), WS-2 có `10 CovQA + 10 InfChat`.

Nhưng:

- Kết luận diversity chủ yếu dựa trên **mười InfChat prompt**.
- Kết luận coverage dựa trên **mười CovQA prompt**.
- Tám response của một prompt không thay thế tám prompt mới.
- Hai mươi tám pair trong một pool `K=8` phụ thuộc nhau.
- Hai prompt ngắn chỉ là **hai đơn vị khái quát hóa**, dù sinh thêm hàng trăm response.

Ngay trong giả định lạc quan coi 16 response từ hai prompt là Bernoulli độc lập, quan sát không lỗi vẫn có cận trên một phía 95% khoảng **17.1%**. Điều đó chưa hỗ trợ “overshoot đã được giải quyết trên short prompts”; cấu trúc theo prompt còn làm suy luận quần thể khó hơn.

`fm4_30` phù hợp để debug và lựa chọn ứng viên. **Không phù hợp để kết luận “mọi baseline 2026 đều mắc kẹt”.**

---

**1.5. `Prompt-Macro GeoPPL`: tên mới đúng hơn, nhưng vai trò phải giữ rất hẹp.**

Pipeline lấy NLL trung bình mỗi response, rồi trung bình trong prompt, sau đó trung bình giữa prompt; xem [`evaluate_run.py:184`](/home/tuantb/diffusion_collapse/scripts/evaluate_run.py:184) và [`fluency.py:41`](/home/tuantb/diffusion_collapse/src/metrics/fluency.py:41).

Nó tương ứng với:

\[
\exp\left(\frac1Q\sum_q\frac1{K_q}
\sum_k\overline{\mathrm{NLL}}_{qk}\right),
\]

không phải token-weighted corpus perplexity.

Ba hạn chế cần ghi rõ:

- Scorer nhận **response**, không nhận prompt; xem [`fluency.py:91`](/home/tuantb/diffusion_collapse/src/metrics/fluency.py:91). Nó không đo instruction following.
- Response rỗng hoặc quá ngắn có thể bị loại khỏi NLL aggregation.
- Lặp văn bản dễ đoán có thể kéo PPL xuống.

Việc bỏ hard PPL target là đúng. Nhưng roadmap vẫn giữ “Strict Pareto win” có `Corpus GeoPPL` tại [dòng 43](/home/tuantb/diffusion_collapse/docs/current/MASTER_EXECUTION_ROADMAP.md:43), trong khi [dòng 115](/home/tuantb/diffusion_collapse/docs/current/MASTER_EXECUTION_ROADMAP.md:115) nói chỉ là diagnostic. **Gate chưa thực sự thống nhất.**

---

**1.6. Causal claim đang vượt bằng chứng ở ba chỗ.**

**Thứ nhất: “purely inference-time” và “weights have not lost diversity” chưa được chứng minh.**

[Scope:38–45](/home/tuantb/diffusion_collapse/docs/current/PROBLEM_SCOPE_V3.1.md:38) suy từ đổi sampler làm tăng diversity sang kết luận về weights.

Giữ weights cố định và đổi sampler cho phép xác định **tác động của sampler trong checkpoint đang xét**. Nó không loại trừ việc post-training đã làm mất một phần diversity. Hai hiện tượng có thể cùng tồn tại.

Hơn nữa, bảng chính ghi `ValidPair` của `(ON,ON)` là **`0.119/0.114`**, trong khi AR là **`0.205/0.210`** tại [scope:63–67](/home/tuantb/diffusion_collapse/docs/current/PROBLEM_SCOPE_V3.1.md:63). Unconditional Vendi cao hơn AR chưa chứng minh **valid diversity** cao hơn.

Câu có thể bảo vệ được là:

> Trên các checkpoint và prompt đã khảo sát, một phần suy giảm diversity có thể phục hồi bằng thay đổi sampler mà không cập nhật weights.

**Thứ hai: WS-3 có giá trị nhân quả cục bộ, không phải kết luận quần thể.**

Điểm tốt là giữ cùng trạng thái và vị trí, so sánh EOS/MASK/non-EOS. Nhưng:

- Chỉ năm prompt, một model.
- Artifact ghi rõ **`precision="nf4"`**, tại [JSON:3](/home/tuantb/diffusion_collapse/results/phase_a5_plus/ws3_eos_intervention.json:3), trong khi scope đặt kết quả dưới “BF16+FP32 Evidence”.
- Script tìm qua seed `42,43,44` và chọn trạng thái có ứng viên EOS tại [`run_ws3_eos_intervention.py:149`](/home/tuantb/diffusion_collapse/scripts/run_ws3_eos_intervention.py:149).
- Hai mươi vị trí gần EOS không phải hai mươi can thiệp độc lập.
- Các “content token” thực tế đều là dấu câu: `"`, `.`, `!`; xem [WS-3:9–13](/home/tuantb/diffusion_collapse/results/phase_a5_plus/WS3_EOS_INTERVENTION.md:9).
- Hai rollout thay EOS chuyển sang `ActLen=127/128`: tránh ngưỡng ngắn chưa chứng minh kết thúc đúng hay hữu ích hơn.

Tôi chấp nhận “EOS có thể gây spillover trong các trạng thái đã chọn”. Tôi chưa chấp nhận “đây là root cause phổ quát, với effect size +66.8pp”.

**Thứ ba: bằng chứng noise timing chưa chứng minh lịch được chọn là tối ưu.**

Ngay [report:114–115](/home/tuantb/diffusion_collapse/docs/current/PHASE_A5_PLUS_REPORT.md:114):

- Dream `high_to_low`: `ValidPair=0.081`, `Rep4=10.0%`.
- Dream `const05`: **`ValidPair=0.096`, `Rep4=7.5%`**.

Contrast trực tiếp cũng không có ý nghĩa thống kê cho chênh lệch này; xem [analysis:173–177](/home/tuantb/diffusion_collapse/results/phase_a5_plus/WS2_COMPLETE_ANALYSIS.md:173).

`high_to_low` có điểm ước lượng tốt hơn `low_to_high`; nó chưa thắng constant trên objective chính. `first_step` có tổng lượng nhiễu thấp hơn rất nhiều, nên thất bại của nó chưa cô lập được riêng “thời điểm nhiễu”. Mean temperature bằng nhau cũng không đồng nghĩa effective exploration bằng nhau: chính bảng ghi \(\widetilde H_\pi\) khác nhau.

---

**1.7. “Failure Transmutation Triangle” hiện là cách tổ chức quan sát, chưa phải formalization/proof.**

[Survey:72](/home/tuantb/diffusion_collapse/docs/current/LITERATURE_SURVEY_2025_2026.md:72) dùng “Formalization & Proof”, nhưng repo chưa đưa ra:

- Ba biến kết quả được định nghĩa tách bạch.
- Miền sampler/budget mà kết luận áp dụng.
- Điều kiện xác định một “transmutation”.
- Bằng chứng rằng trade-off là tất yếu.

Góc thứ ba còn trộn **semantic compression** với **parallel breakdown**. Một cái là thuộc tính đầu ra, một cái là thay đổi khi đổi budget.

Nên gọi là **empirical failure pattern**, biểu diễn bằng Pareto plots và các contrast can thiệp. Muốn gọi “transmutation”, cần chứng minh trên cùng prompt rằng can thiệp cải thiện lỗi A nhưng làm xấu lỗi B, kèm độ bất định. Một phương pháp không đạt ba ngưỡng tùy chọn chưa tạo thành “tam giác bất khả thi”.

**2. Positioning và novelty: reviewer có thể đánh rớt ở đâu?**

**Trước hết, “22 verified papers” đang sai ở mức kiểm tra định danh.**

| Vị trí trong survey | Lỗi xác minh |
|---|---|
| [Dòng 53](/home/tuantb/diffusion_collapse/docs/current/LITERATURE_SURVEY_2025_2026.md:53) | `2606.07921` là [bài về Weyl semimetals](https://arxiv.org/abs/2606.07921). Bài remasking đúng là [`2606.12232`](https://arxiv.org/abs/2606.12232). |
| [Dòng 62](/home/tuantb/diffusion_collapse/docs/current/LITERATURE_SURVEY_2025_2026.md:62) | `2510.07210` là [HyPlan về autonomous driving](https://arxiv.org/abs/2510.07210). Công trình Wright đúng là [`2510.04226`](https://arxiv.org/abs/2510.04226), bản hiện tại đã đổi tiêu đề. |

Bài remasking còn có tên trong [danh sách NeurIPS 2026 chính thức](https://neurips.cc/Downloads/2026); mô tả chỉ là ICML workshop đã thiếu cập nhật. Đây là lỗi P0 về độ tin cậy của literature audit, không phải lỗi trình bày nhỏ.

Đánh giá novelty của tôi:

| Công trình/cụm | Rủi ro đối với bài của các bạn |
|---|---|
| **TAPS** | Early exploration/late refinement đã là trọng tâm của họ. Đổi nơi áp nhiễu sang position order có thể là extension, chưa đủ tự thành đóng góp chính. [Nguồn gốc](https://arxiv.org/html/2601.22629v3). |
| **EOSER** | EOS trap và điều khiển EOS theo bước đã có. “State-dependent” cần chứng minh thêm giá trị vượt baseline này, không chỉ đổi tên penalty. [Paper](https://arxiv.org/html/2509.23924v1). |
| **DAEDAL** | Variable-length inference đã có phương pháp training-free. Kết quả port của các bạn đáng báo cáo, nhưng không phủ định phương pháp trên toàn miền hoạt động. [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/940380c12da75e64351cceff4c880557-Abstract-Conference.html). |
| **SAKE** | Đã có điều khiển diversity theo trạng thái semantic redundancy; “state-dependent exploration” nói chung không mới. [Paper](https://arxiv.org/abs/2608.00024). |
| **Locally Confident, Globally Stuck** | Confidence-based commitment hạn chế exploration đã có phân tích lý thuyết. H2 không thể được quảng bá như phát hiện mới hoàn toàn. [Paper](https://arxiv.org/abs/2604.00375). |
| **TPP/EGI** | Họ phân biệt filtering bias với order bias. Kết luận “position determinism trực tiếp gây H2” của các bạn cần tách hai cơ chế này. [Paper](https://arxiv.org/abs/2609.34509). |
| **RPD** | Đây là đối thủ sát Phase B: commitment dựa trên độ ổn định và bất định của prefix đã là điều khiển theo trạng thái. [Paper](https://arxiv.org/abs/2609.36452). |
| **Fork-dLLM** | Pure LTR thất bại không phản bác hybrid fallback. Chính họ giữ parallel decoding ngoài những bước bất định. [Paper](https://arxiv.org/abs/2609.39859). |
| **Who Gets Unmasked?/FFS** | Đã nối sampler commitment với stereotype và opinion collapse trên Dream/LLaDA. Claim “first dLLM homogenization diagnosis” quá rộng. [Paper](https://arxiv.org/abs/2610.24795). |
| **Rainbow/VoidPadding** | Backward EOS propagation đã được nêu trước. WS-3 có thể bổ sung counterfactual evidence, không nên nhận quyền phát hiện cơ chế gốc. [Rainbow](https://arxiv.org/abs/2510.03680), [VoidPadding](https://arxiv.org/abs/2606.17999). |
| **ReMDM và SR** | Có thể giới hạn scope ở i.i.d./fixed budget, nhưng đó là ràng buộc nghiên cứu, không tự tạo novelty hoặc chứng minh các phương pháp kia kém. [ReMDM](https://arxiv.org/abs/2503.00307), [SR](https://arxiv.org/abs/2609.39560). |

**Cú tương phản với AR `2604.16027` hiện là điểm dễ bị đánh mạnh nhất.**

Paper đó khảo sát các lineage post-training của **OLMo 3**, tách generation format và quality-filtered diversity. Nó không chứng minh mọi AR đều không thể phục hồi diversity bằng mọi sampler. [Nguồn](https://arxiv.org/abs/2604.16027).

Các bạn dùng checkpoint, dữ liệu, evaluator và can thiệp khác. Do đó chưa có cơ sở cho đối lập:

> AR collapse nằm trong weights; dLLM collapse chỉ nằm trong inference.

“Matched twins” cũng cần hạ xuống. LLaDA được tác giả mô tả là **trained from scratch**; Llama là performance comparator, không phải cùng pretrained weights. [Model card chính thức](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct). Dream/Qwen có quan hệ gần hơn nhưng vẫn không đồng nhất lịch sử training.

**Positioning mạnh hơn:** nghiên cứu mức diversity *có thể truy cập bằng decoding*, dưới ràng buộc chất lượng và chi phí, trên hai họ dLLM với AR reference curves. Muốn nói post-training retention, cần ma trận `Base/Inst × sampler`, cùng giao thức và quality filtering.

Theme fit là tốt: CFP chính thức mời nghiên cứu decoding, cơ chế homogenization và mitigation. Nó cũng chấp nhận empirical analysis; **không bắt buộc phải phát minh thuật toán mới**. [ACL 2027 CFP](https://2027.aclweb.org/calls/main/).

**3. Phản biện WS-5 và thiết kế tôi sẽ chấp nhận**

**3.1. EOSER: nguy cơ strawman nằm ngay ở toán tử can thiệp.**

Mã chính thức thực hiện:

\[
c_i=p_\theta(\hat x_i\mid x_t),\qquad
c_i\leftarrow\gamma_s c_i
\quad\text{nếu }\hat x_i=\mathrm{EOS},
\]

rồi chọn vị trí theo confidence. Nó **không sửa EOS logits để thay phân phối lấy mẫu token**. Xem [`sampling`, dòng 69–84, và `eoser_generate`](https://github.com/yjyddq/EOSER-ASS-RL/blob/main/eval/generate.py).

Trong khi đó, EOS suppression hiện tại của các bạn sửa logits thành `-1e4` trước sampling tại [`llada_sampler.py:196`](/home/tuantb/diffusion_collapse/src/llada_sampler.py:196).

Nếu WS-5 chỉ thay hard cutoff bằng một logit ramp rồi gọi EOSER, tôi sẽ coi đó là **port không trung thành**.

Yêu cầu:

- Tách **EOSER confidence-ranking** khỏi một biến thể `EOS-logit-ramp`.
- Khóa confidence được tính từ raw hay temperature/top-p distribution. Repo hiện dùng sampling probabilities cho nhiều selection score tại [`llada_sampler.py:88`](/home/tuantb/diffusion_collapse/src/llada_sampler.py:88).
- Khai báo EOS nào bị tác động; repo dùng nhiều stop IDs.
- Kiểm tra endpoint `γ=1` phục hồi baseline.

**Có bắt buộc ASS không?** EOSER-only là ablation hợp lệ vì paper định nghĩa riêng nó. Nhưng nếu kết luận về toàn bộ decoding recipe, phải có một kiểm tra `EOSER+ASS`. ASS thay số token commit mỗi bước; không thể ép nó thành `T=L` bằng các forward dư rồi coi đó là so sánh tự nhiên. [Thiết kế gốc](https://arxiv.org/html/2509.23924v1#S3.SS3).

**3.2. TAPS: dùng được trên cả hai backbone, nhưng không phải cùng một cấu hình decoding.**

Paper đã thử cả Dream/LLaDA. Cấu hình nêu `σ=.20`, `ψ=.90`, cosine, window `[.90,.30]`; Dream dùng `origin`, LLaDA dùng `low_confidence`, `B=128`. Phép biến đổi gồm **noise → rescale → mix với clean embedding → token-norm projection**. [Appendix A và §3.4](https://arxiv.org/html/2601.22629v3#A1).

Hệ quả đối với thiết kế của các bạn:

- Chạy perturbation trên một sampler nền khác cần gọi rõ là adapted variant.
- Hook phải tác động đúng conditioning span, tôn trọng padding và không làm nhiễu generation embeddings ngoài thiết kế.
- Dream có dịch logits một vị trí tại [`model_loader.py:203`](/home/tuantb/diffusion_collapse/src/model_loader.py:203); LLaDA không dịch tại [`llada_sampler.py:194`](/home/tuantb/diffusion_collapse/src/llada_sampler.py:194).
- Kiểm tra `σ=0`, thời điểm bật/tắt và norm trước khi chạy sweep.
- Khóa chiều thời gian; không suy diễn trực tiếp `[.90,.30]` thành phần trăm bước tăng dần.
- Noise RNG phải độc lập giữa sample, tách khỏi token/order RNG để có contrast ghép cặp dễ diễn giải.

Một vấn đề tổ hợp: **EOSER gốc tác động ranking, còn `origin` chọn vị trí ngẫu nhiên.** Gắn penalty ranking vào `origin` có thể không có tác dụng trực tiếp lên lựa chọn vị trí. Vì vậy phải xác định sampler nền của `EOSER+TAPS`; không thể bỏ trống chi tiết này.

**3.3. Ba card có thể trở thành factorial tốt; hiện tại còn thiếu control được xác định rõ.**

Thiết kế cần bốn ô trên cùng sampler nền:

| | Không TAPS | Có TAPS |
|---|---|---|
| Không EOSER | `C00` | `C01` |
| Có EOSER | `C10` | `C11` |

Chạy trên hai model × hai budget = **16 ô cấu hình**. Có thể tái sử dụng `C00` nếu xác nhận cùng code path/config và kiểm tra identity khi intervention bằng không.

`σ_high` chỉ ở TAPS-only không cho biết combo đã được tune công bằng. Với budget nhỏ, tôi ưu tiên **control đúng và validation mới** hơn một mức nhiễu mạnh thêm.

**3.4. Ba metric bổ sung chưa đủ để phân biệt quality loss.**

**Prompt–Response Alignment.** BGE-M3 là embedding model cho retrieval; cosine không phải factuality hoặc instruction-compliance verifier. [Model card](https://huggingface.co/BAAI/bge-m3). Câu nhắc lại prompt có thể có cosine cao; câu trả lời đúng nhưng diễn đạt gián tiếp có thể thấp. Chi tiết bịa vẫn có thể rất liên quan về chủ đề.

Dùng nó như tín hiệu screening. Calibration phải có các cặp được sửa có chủ đích: đổi entity/số liệu, vi phạm độ dài, lạc đề, paraphrase đúng.

**CovQA Precision@8.** Code hiện không phải factual precision của toàn response. Nó là tỷ lệ **unique matched groups / unique matched-or-invalid predictions**, với substring matching tại [`knowledge.py:74–148`](/home/tuantb/diffusion_collapse/src/metrics/knowledge.py:74).

Tôi kiểm tra trực tiếp bằng ví dụ tổng hợp:

```text
prediction: "Paris is the capital of Germany"
answer_groups: [["Paris"], ["Berlin"]]

precision = 1.0
hallucination_rate = 0.0
```

Matcher tìm thấy alias hợp lệ và bỏ qua chi tiết sai. Vì vậy metric này không thể đứng một mình để tuyên bố “không factual drift”. Cần thêm single-entity compliance và per-response correctness; audit phần giải thích nếu model sinh thêm.

**Mid-Sentence Fragmentation.** Điều kiện `16≤ActLen<120` và thiếu dấu cuối có ba lỗi:

1. Bullet/code/title/Markdown có thể hoàn chỉnh mà thiếu dấu trong tập đã chọn.
2. Câu dang dở vẫn có thể kết thúc bằng `"` hoặc `)`.
3. Mẫu từ 120 token trở lên bị loại, dù có thể bị cắt giữa câu.

Nên đổi tên thành **punctuation-based cutoff flag**, phân tầng theo format, và xác nhận bằng audit. Báo cả mẫu số toàn bộ response lẫn mẫu số eligible; không để phương pháp “cải thiện rate” bằng cách đẩy output ra ngoài khoảng.

**Short-Prompt Overshoot.** Hai prompt là case study. Với `032`, đo trực tiếp `one-line`, prefix và số ký tự; với `035`, đo đáp ứng yêu cầu ngữ âm. `ActLen` chỉ là biến chẩn đoán, không thay thế completion correctness.

**3.5. Trong ~$1.5–$3, tôi ưu tiên gì?**

Đây là phân bổ thiết kế dựa trên estimate các bạn cung cấp, chưa phải chi phí đã benchmark:

| Mức | Ưu tiên |
|---|---|
| **~$1.5: screening** | Giữ 12 run intervention chính; thay hai `σ_high` bằng control còn thiếu hoặc sanity native recipe. Tái dùng baseline chỉ sau identity check. Không đưa ra kết luận xác nhận quần thể. |
| **~$3: screening + validation** | Hoàn thiện bốn ô factorial; khóa ứng viên; chạy ứng viên và control mạnh nhất trên một validation set mới ở `T=L/2` trước. Dùng phần còn lại cho native-recipe/ASS sanity và seed bổ sung. |

**Bắt buộc:** `C00`, zero-intervention identity, baseline đúng sampler nền, `(ON,ON)` và LTR hiện có làm reference, audit output, một tập validation ngoài dữ liệu đã dùng chọn thiết kế.

**Có thể hoãn:** `σ_high`, PPL rescoring mọi run, port hàng loạt SAKE/RPD/ReMDM ngay trong WS-5. Nhưng trước claim phương pháp Phase B có novelty mạnh, phải so với ít nhất những đối thủ gần cơ chế nhất; không được loại chúng chỉ vì port tốn công.

**3.6. Ba decision rules hiện chưa phải pre-commitment đủ chặt.**

- **Kịch bản 1:** Combo thất bại chỉ bác bỏ cấu hình đã thử sau khi port đạt chuẩn. Nó không chứng minh state-dependent termination là cần thiết.
- **Kịch bản 2:** “Alignment giảm” chưa có margin/control; `Precision−8pp` chưa có CI; punctuation flag ≥20% có thể chỉ phản ánh format. Không được tự động nâng scope thành “xung đột bốn chiều”.
- **Kịch bản 3:** `≥4/5 Gate B` cho phép bỏ qua đúng tiêu chí quan trọng nhất. Criterion 5 còn bao gồm human audit Phase C, chưa thể xác nhận trong WS-5.

Tôi đề nghị bốn trạng thái:

1. **Port chưa đạt:** sửa port.
2. **Bằng chứng chưa đủ:** chưa kết luận; validation tiếp.
3. **Baseline đạt các quality constraints bắt buộc và mục tiêu chính:** dừng thêm thuật toán, chuyển sang xác nhận và bài diagnosis.
4. **Baseline thất bại có tính lặp lại trên validation:** mới đầu tư Phase B.

**4. Kế hoạch P0 / P1 / P2**

**P0 — làm trước khi chi thêm GPU**

1. **Sửa validity đối xứng AR/dLLM.** Tách `ShortOutputRate` khỏi `PrematureTermination`; tính lại `Clean`, `ValidPair`, common-support và Gate B.
2. **Hạ claim trong Scope:** bỏ “purely inference-time”, “weights have not lost diversity”, “AR ceiling”, “all 2026 baselines”, “proof of triangle”. Thay bằng kết luận giới hạn theo checkpoint/prompt/config đã thử.
3. **Sửa literature audit:** hai ID sai, phiên bản/venue và claim hỗ trợ cho từng nguồn. Bỏ nhãn “verified” cho đến khi audit hoàn tất.
4. **Sửa WS-3 provenance:** ghi NF4; công bố cách chọn trạng thái/seed; giữ hai prompt `ActLen=15` như phản ví dụ của metric cũ.
5. **Khóa WS-5 bằng bảng cấu hình thực thi:** sampler nền, confidence distribution, EOS IDs, TAPS span/time convention, gamma/noise settings và controls. Chưa có những mục này thì “14 runs” chưa phải một experiment card tái lập được.
6. **Sửa split governance.** Roadmap gọi `non-fm4_30` là unseen tại [dòng 109](/home/tuantb/diffusion_collapse/docs/current/MASTER_EXECUTION_ROADMAP.md:109), nhưng report đã phân tích pilot 30 InfChat/30 CovQA, và scope đã dùng full PopQA 200q. **`non-fm4_30` không đồng nghĩa chưa từng được dùng.** Lập manifest theo lịch sử sử dụng; tách development, validation và final test thật.
7. **Thống nhất Gate B:** một primary outcome; quality constraints không được bỏ qua; practical margins, mẫu số và xử lý NaN được khóa trước. Bỏ quy tắc 4/5.

**P1 — các thí nghiệm có giá trị quyết định cao nhất**

1. **Chạy factorial EOSER×TAPS đúng port**, rồi xác nhận ứng viên trên validation mới. Resampling theo prompt; không coi response/pair là đơn vị độc lập.
2. **Mở rộng short-answer suite** sang ít nhất khoảng 20–30 prompt có constraint kiểm tra được: tiêu đề, một câu, entity, số, danh sách ngắn. Khóa trước khi xem output.
3. **Lặp WS-3 trên BF16 và LLaDA**, lấy trạng thái theo quy tắc xác định trước; thêm nhiều non-EOS controls, hai hướng khoảng cách và prompt-level CI. Đánh giá completion correctness sau rollout.
4. **Kiểm tra dose/timing công bằng:** giữ `const05` làm baseline bắt buộc; phân biệt matched temperature budget và realized selection entropy.
5. **Đánh giá cost–quality frontier:** NFE, latency, độ dài canvas được xử lý và overhead. DAEDAL hiện dùng `56.5/39.6` NFE so với `96`; không thể gộp bảng ấy thành mọi baseline đã được kiểm tra iso-NFE.
6. **Đưa human audit lên sớm**, trước khi khóa metric. Annotator phải đánh giá relevance, completeness, factuality và distinct ideas; báo agreement như kết quả đo, không coi `α≥.70` là bằng chứng phương pháp tốt.

**P2 — Phase B và cấu trúc bài báo**

1. **Chỉ làm controller mới nếu WS-5 để lại khoảng trống đã xác nhận.** So với step-only EOSER, constant schedule, TAPS và đối thủ commitment gần nhất như RPD; ablate từng thành phần.
2. **Chứng minh controller dùng thông tin trạng thái có ích:** cùng decoding time nhưng trạng thái khác phải dẫn đến quyết định EOS khác, và khác biệt đó phải dự đoán chất lượng trên prompt mới. “Thêm entropy/prefix-length vào công thức” chưa đủ novelty.
3. **Thiết kế phép đo theme đúng đối tượng:** số ý tưởng/claim hợp lệ, coverage và phân phối quan điểm; không suy từ embedding distance sang epistemic pluralism.
4. **Viết đóng góp quanh điều đã chứng minh.** Nếu baseline có sẵn giải quyết được vấn đề, một bài diagnosis tốt—chỉ ra metric confound, cơ chế commitment và điều kiện phục hồi diversity—có giá trị hơn một controller được thêm vào để giữ C4.

**Bước tiếp theo có lợi nhất cho xác suất Accept là tính lại bảng chính sau khi sửa validity đối xứng, rồi chạy WS-5 như một phép thử factorial có khả năng bác bỏ giả thuyết của chính nhóm. Hiện tại, thêm 14 run mà giữ nguyên metric và claim sẽ chủ yếu làm tăng số lượng bằng chứng cho một kết luận chưa được định nghĩa đúng.**