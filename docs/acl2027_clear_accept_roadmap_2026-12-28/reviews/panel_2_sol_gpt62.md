# Lộ trình ACL 2027 Main cho *Where Do the Other Answers Go?*

**Khuyến nghị biên tập: chọn Analysis-first + Practical Method.** Luận điểm đáng đưa vào Main là **decoder có thể làm mất độ phủ của các đáp án đúng mà chính mô hình vẫn sinh được**, và có thể xác định khi nào sự mất độ phủ đến từ vị trí phân nhánh, thời điểm commit, hoặc việc continuation tạo ra đáp án sai. `OpenFirst`, `ListSample` và `OpenBranch` có giá trị khi mỗi phương pháp kiểm tra được một phần của luận điểm đó.

Hai việc quyết định khả năng tiến từ **2.5 lên khoảng 4.0–4.5** là **chẩn đoán natural-prefix thực sự ngoài vòng phát triển** và **so sánh chất lượng–chi phí end-to-end có đối chứng list-only và verifier-matched**. Nếu hoàn tất nhiều ablation nhưng thiếu một trong hai, bài vẫn dễ dừng ở khoảng 3.0–3.5. Mốc điểm dưới đây là dự báo biên tập có điều kiện. ARR gọi mức 4 là *Conference*. [ARR review form](https://github.com/acl-org/aclrollingreview/blob/main/reviewform.md)

**Hạn thực tế:** ARR đóng **4/1/2027, 23:59 AoE**, tức **5/1, 11:59 UTC**. Commitment ACL là **15/3/2027 AoE**. Từ 28/12 có khoảng một tuần để chốt bản review. Tôi đặt điểm quyết định Main vào ngày 3/1 và dành 4/1 cho kiểm tra, build và submission. Tuần thứ hai trong lịch dưới đây dành cho phần mở rộng hoặc một vòng ARR sau. [ACL 2027 Main CFP](https://2027.aclweb.org/calls/main/), [ARR Dates and Venues](https://aclrollingreview.org/dates)

**Trạng thái kiểm chứng:** Tôi đối chiếu source và snapshot độc lập với meta-review, xác nhận sáu SHA-256 trong `PREREG_HOLDOUT.md`, đếm trực tiếp `covtest` có **95 câu, 88 câu đa đáp án, 1.984 gold groups** trên toàn bộ 95 câu, và kiểm tra `plan_3090 --dry-run`. Không có kết quả GPU mới trong tài liệu này. `merged/` và `newopen.jsonl` chưa có tại các vị trí dự kiến trong workspace. Các cổng mới, phân bổ mẫu và dự trù GPU bên dưới là đề xuất cần khóa trước khi sinh hoặc đọc kết quả. [Meta-review](/home/tuantb/diffusion_collapse/docs/peer_review_2026-12-28/00_AREA_CHAIR_META_REVIEW.md), [Forensic brief](/home/tuantb/diffusion_collapse/docs/acl2027_clear_accept_roadmap_2026-12-28/audit/repo_forensic_brief.md), [Supplement preregistration](/home/tuantb/diffusion_collapse/experiments/reach_dev/pool/supplement_3090/PREREG_HOLDOUT.md)

## 1. Đánh giá độc lập và bổ sung điểm mù

| Mức | Kết luận sau khi đối chiếu | Quyết định biên tập |
|---|---|---|
| **Blocker — sàn Eq. (5)** | `a_rows=a_g` với `a_g = where(mask_pos < B_t, ell_g, 0)`. `ell_g` là **post-nucleus `ROLE_LEX` mass**. Đó là một đại lượng khác với confidence `m_i`, `w_i` trong `pair_law`, và non-stop mass \(1-e_i\) khi có token format. `lfstart2()` zero các cột sau cột 0 và bật khi `len(calls) >= 2`. Vì vậy cổng là **lần gọi solver thứ ba**, tương ứng denoising step 3 khi mỗi bước chỉ có một nhóm solver. Docstring đầu `policy.py` mô tả một pair rule khác, có điều kiện committed STOP. Nhánh `lfstart2()` thực tế có thể có sàn ngay cả khi \(B_t=L\). | Dùng công thức ở Mục 4. Thêm trace theo `(step, solver_call, group, B_t, A_star, binding)` để nhận diện khi nào chú thích “step 3” hợp lệ. |
| **Blocker — 2× latency** | Forensic brief tìm đúng một nguồn bất đối xứng, nhưng quy toàn bộ chênh lệch cho một dòng patch là quá mạnh. `b200_arms.setup()` đi qua `lean()` với `split(2)` và ép `rank_chunk_size=1`. **Sau khi gỡ patch này**, `llada_sampler.py` vẫn tự chọn chunk 1 khi batch >1 và canvas ≥64, còn `model_loader.py` truyền chunk 1 theo cùng điều kiện. EGI đi qua adapter riêng. `OpenFirst` còn có full-probability tensors, role signals, subset DP, chuyển `.tolist()`, và các verifier batch theo độ dài. | E16 phải có ba chế độ chunking và đồng bộ CUDA hai đầu. Sau khi chạy, có thể định lượng phần do wrapper, phần do auto-chunk và phần chênh còn lại. Hiện chỉ biết những chênh lệch **11.3 vs 5.6 s** và **12.0 vs 5.6 s** trên phép đo cũ. |
| **Blocker — đối chứng baseline** | `Det` trong bảng là `det_post`, rank sau top-p. `OpenFirst` đi qua `lfstart2` với rank trước top-p, dùng token law `.6/.95` cho continuation, đổi support và temperature của opening, và trả chi phí bảng bằng canvas động. EGI dùng entropy ở initialization, \(T_0=.9\), rồi TPP. Các official block baselines có block 32 và dùng confidence của proposal. `*_topp` đi qua guard trên `add_gumbel_noise`, trong khi policy chọn vị trí của chúng vẫn khác TPP. | Giữ một bảng faithful configurations, một so sánh đối sánh, và một Pareto theo latency. `B1` kiểm tra nucleus truncation. Đối chứng pre-sample ranking cần sửa riêng, gắn nhãn adapted và kiểm tra từng adapter. |
| **Blocker — List-only và fallback** | Kỳ vọng offline không lấy mẫu, bỏ immediate STOP. `A1` của `audit_group_a.py` lấy một bảng từ `qrows[0]` và gán điểm full decoder cho mục không tính được, kể cả `decided`. Chênh lệch bằng 0 ở các mục này là hệ quả của định nghĩa. Các `options.p/w` lưu 5 chữ số, `odds` 3 chữ số. Suy ra “gần 100% hiệu quả” hợp lý ở mức **giả thuyết**. So sánh hiện có chưa định lượng chất lượng của một hệ thống list-only triển khai được. | Báo eligible-only, tỷ lệ route và **intention-to-treat với fallback triển khai thật**. Lấy mẫu từ trọng số chưa làm tròn. Ghép cặp ở cả hai chế độ có và bỏ STOP. Đo đủ preprocessing, xây bảng, fallback, detokenization. |
| **Major — tie-breaking, truncation và Base** | Candidate cutoff là top-512 của softmax sau khi mask logit của `MASK`, giữ token khi **khối lượng đứng trước** `<.95`, sau đó loại STOP, cắt còn 16. STOP vẫn đóng góp vào cutoff. `torch.topk` không đặt tie-break theo token ID. Khi đúng nửa số probe kết thúc, vẫn verify. Greedy finish cắt ở STOP rồi giữ tối đa 12 token. `BaseTable.finish()` cắt thêm trước **token có chứa newline**, nghĩa là có thể bỏ cả phần nội dung đi kèm token. `BaseTable` cũng đổi verifier sang `Text` plain text. `setup()` thay `openfirst.Table` và nhiều globals theo model. | Điền chính xác vào pseudocode, test tie/cutoff/STOP/newline, pin tokenizer và dùng worker riêng theo model. Công bố phân bố tied top-k và kiểm tra hiếm gặp xung quanh ngưỡng. AUC Base–Instruct đi kèm điều kiện prompt/stop khác nhau, thêm crossover prompt nếu muốn phát biểu về instruction tuning. |
| **Major — vị trí 1, diagnostic cũ và đúng nghĩa “causal”** | `Table 17` có tín hiệu nội bộ mạnh, nhưng 18/19 và 18/18 câu late-branch của hai tokenizer gắn explicit prefix. Hai planned contrasts cũng dùng comparator khác nhau. Meta-review đánh giá đúng confound, nhưng loại toàn bộ diagnostic sẽ làm mất một stress test tốt về constraint. Tỷ lệ **98.3%/98.1%** là mean theo câu của tỷ lệ cặp alias chuẩn tách tại token đầu. Nó nhạy với cách chọn spelling, độ đầy đủ của reference và quy tắc token hóa. | Giữ diagnostic cũ ở appendix. Dùng **cùng contrast \(C_2-C_1\)** cho \(b=1,2\) trên natural-prefix. Báo sensitivity theo alias và prompt context. Dùng từ “causal” cho can thiệp decoder trên state được xác định, và diễn giải \(b\) là stratum quan sát. |
| **Major — step 31/32** | Trên Dream, dịch sớm một bước tăng khoảng **17.4 pp Acc**, trong khi matched gain **+0.06 [−0.01, 0.13]**. Vị trí 2 còn mask sau step 31 chỉ ở **53.6%/72.6%** draft. Can thiệp cũ thay cả phân phối opening lẫn khả năng continuation nhìn thấy opening. | Ưu tiên E17 trước khi mở rộng sweep sang Base. Tách hai kernel, báo tỷ lệ replay đủ điều kiện và giữ hiệu ứng forced-timing toàn tập làm mốc. |
| **Major — đo open diversity** | Phần lớn lợi thế SVP trước EGI đi cùng **usable pairs +9.2/+7.6 pp**. Distance thay **−0.003/+0.010**, với CI chứa 0. Distance bỏ batch không có cặp usable. Phân tích chính chọn draft ở một seed và model-judge agreement không cung cấp human validity. **84.6% compliance của Dream thuộc suite 24 yêu cầu ngắn**, không phải tỷ lệ compliance trên 50 prompt Infinity-Chat. | Tách rõ ba bảng câu hỏi: diversity trên Infinity-Chat, obedience trên short requests, human usefulness. Báo cả heuristic validity lẫn đánh giá người. |
| **Major — p-value, estimand và script báo cáo** | `report_supplement.py` tự chuyển sang Cartesian khi hai arm không có seed chung, đồng thời có thể bỏ NA. Điều đó không tương đương một strict seed-matched confirmatory analysis. `Table 3` dùng Cartesian cho equal hits, còn sensitivity dùng seed match. Bold theo CI thô, Holm sửa theo family khác. | Với bảng xác nhận, fail nếu thiếu cell hoặc seed. Baseline thực sự deterministic có quy tắc ghép riêng. In `N`, seed intersection, số `m≥2`, CI và \(p_\text{adj}\). |
| **Major — wording và anonymity** | Câu “16-token/46-token” trong prose dễ biến các giá trị tối đa hoặc trường hợp phổ biến thành hằng số. `main.tex` dùng bản review, nhưng comment `.tex/.bib`, đường dẫn tuyệt đối trong runbook, metadata tar/PDF, dấu vết Overleaf và nhãn stakeholder có thể lộ nhóm. Ba citation năm 2027 trong meta-review có hồ sơ chấp nhận được ghi nhận. Chúng cần kiểm tra metadata như mọi citation khác. | Ghi đúng các biến \(R,N,L'\), giữ phạm vi claim trong abstract, tạo submission bundle từ allowlist và kiểm tra source lẫn PDF. Xem Mục 4–5. |

Nguồn đối chiếu chính. [RCD exposure và solver](/home/tuantb/diffusion_collapse/src/rcd_sampler.py:278), [LFstart2](/home/tuantb/diffusion_collapse/experiments/reach_dev/pool/m3lf/policy.py:48), [B200 setup](/home/tuantb/diffusion_collapse/experiments/reach_dev/pool/lfcode/b200_arms.py:100), [LLaDA auto-chunk](/home/tuantb/diffusion_collapse/src/llada_sampler.py:640), [Dream auto-chunk](/home/tuantb/diffusion_collapse/src/model_loader.py:606), [OpenFirst Table](/home/tuantb/diffusion_collapse/experiments/reach_dev/pool/lfcode/openfirst.py:25), [Supplement reporting](/home/tuantb/diffusion_collapse/experiments/reach_dev/pool/supplement_3090/report_supplement.py:94)

**Ba chỗ phản biện trước cần điều chỉnh.** Thứ nhất, CI `[-0.98,1.34]` cho estimate `−0.31` đáng kiểm tra, nhưng bất đối xứng của percentile bootstrap tự nó không xác định cận đúng. Thứ hai, phép đếm 94 của Dream Base khớp mạnh với số đã in và cơ chế `decided`. Cần ID và dấu vết row để nối hai bằng chứng. Thứ ba, chữ “same sequence budget” chỉ đúng ở các arm thực sự bị áp trần tương ứng. Trên open test, TCT và DAEDAL có thể dùng hơn 512 sequence evaluations. Một kết luận về hiệu quả phải công bố các mức chi phí quan sát được. [Appendix](/home/tuantb/diffusion_collapse/overleaf_paper/sections/appendix.tex:28), [Table 8](/home/tuantb/diffusion_collapse/overleaf_paper/tables/list.tex), [Table 11](/home/tuantb/diffusion_collapse/overleaf_paper/tables/cost.tex)

**Ngưỡng Clear Accept.** Tôi cần thấy một hiệu ứng vị trí lặp được trên câu natural-prefix đã kiểm định, một kết quả fresh closed QA với comparator mạnh hoặc một kết quả âm có giới hạn đủ hẹp để xác định phạm vi, và một kết luận triển khai còn đúng sau khi đưa `ListSample`, verifier-matched và latency vào cùng bảng. E15/E17/E18 quyết định có thể giải thích cơ chế tới đâu. Nếu chúng chỉ ra những cơ chế khác nhau theo model, bài có thể mạnh hơn bằng cách công bố sự khác nhau đó.

## 2. Định vị chiến lược và kiến trúc câu chuyện

| Hướng | Bằng chứng cần đứng vững | Phán quyết |
|---|---|---|
| **Analysis-first + Practical Method** | Cùng checkpoint, các can thiệp làm thay đổi độ phủ đáp án đúng. Natural-prefix và replay xác định phạm vi. Pareto cho biết khi nào dùng table, khi nào cần continuation. | **Hướng chính.** Khớp Special Theme vì đo homogenization ở đầu ra tại inference và kiểm tra khả năng phục hồi các đáp án đúng có sẵn trong mô hình. |
| **Method-first `OpenFirst`** | Thắng hoặc đạt noninferiority với tốc độ tốt hơn trước `ListSample`, EGI cùng latency, strong `top-p` và self-check tương đương trên dữ liệu mới. | Chỉ dùng nếu E14/E16 đồng thời đạt. Khi `ListSample` ngang chất lượng và rẻ hơn, chuyển sức nặng của đóng góp sang diagnostic và thuật toán list-only. |
| **Unified `OpenBranch`** | Branch selector không dùng gold, có đối chứng first/entropy/random/oracle, cải thiện trên natural-prefix và giữ chất lượng khi có lời dẫn. Có giá thực cho phần bookkeeping theo prefix. | Prototype bắt buộc thử trong Plan A, với quyết định đưa lên main theo E22. `OpenBranch` hiện là tên đề xuất `[NEW — cần viết mới]`. |

Theme track mời nghiên cứu về sự co hẹp đa dạng đầu ra và knowledge coverage. Đặt claim ở **decode-time answer homogenization**, với câu hỏi đa đáp án và checkpoint cố định. Một đối chứng AR mạnh vẫn phù hợp với luận điểm này. Nếu natural-prefix và replication có phạm vi quá hẹp cho chủ đề, chọn **Language Modeling** hoặc **Interpretability and Analysis of Models** theo đóng góp còn lại. [ACL 2027 Main CFP](https://2027.aclweb.org/calls/main/)

### Từ `ListSample` shortcut đến kết quả khoa học

Đặt câu hỏi chính là **“Điều gì xảy ra khi generator tiêu chuẩn ít truy cập các đáp án đúng mà ngay một bảng nhỏ đã chứa?”** Sau đó kiểm tra hai đại lượng riêng:

1. **Recoverable candidate coverage.** Tại trạng thái prompt, bảng tạo được bao nhiêu đáp án đúng, với bao nhiêu lượt forward và với verifier đánh giá đúng bao nhiêu ứng viên phổ biến hoặc hiếm.
2. **Continuation value.** Sau khi giữ cùng opening draw và chính sách STOP, full continuation thêm bao nhiêu gold groups chưa có trong bảng, khôi phục bao nhiêu completion bị cắt, và làm hỏng bao nhiêu đáp án vốn đúng.

Nếu `ListSample` đạt noninferiority và nhanh hơn, cho nó thành **phương án mặc định cho closed short-answer đủ điều kiện**, với full decoder là nhánh cho điều kiện đã chứng minh có lợi từ continuation. Nếu full continuation thắng trên câu có nhiều token hoặc lời dẫn, dùng paired transition `right→wrong`, `wrong→right`, `same→new group` để chỉ rõ lợi ích. Khi cả hai bị EGI vượt ở cùng latency, vẫn còn một phát hiện về **đáp án có sẵn trong candidate set nhưng bị decoder lấy mẫu thiếu**. Giảm claim triển khai tương ứng.

### Một câu chuyện cho hai chế độ

Dùng chung hai quyết định: **nơi mở rộng lựa chọn** và **cách hoàn tất văn bản sau khi đã mở rộng**. Closed QA cung cấp answer groups và cho phép kiểm định giá trị xác minh từng completion. Open-ended tách **khả năng tạo draft usable** khỏi **khác biệt semantic giữa các draft usable**. Verification gần như tắt ở open test hiện tại, vì vậy E15 dùng nhánh này để thử continuation policy và E21/E22 thử xem vị trí phân nhánh có chuyển ra khỏi token đầu khi có lời dẫn hay không. Hai nhánh trả lời hai phép đo khác nhau của cùng một câu hỏi về decoder.

### Tiêu đề, abstract và contributions

**Tiêu đề đề xuất:** *Where Do the Other Answers Go? Diagnosing Decoding-Induced Answer Homogenization in Masked Diffusion Language Models*

**Abstract tiếng Anh, khoảng 168 từ, dùng được với các kết quả đã có.** Chỉ thay câu về explicit-prefix và câu cuối bằng kết quả xác nhận đã qua gate khi có số mới.

> Masked diffusion language models can repeatedly produce the same correct answer even when their own predictions support other valid answers. We study this loss of coverage in LLaDA and Dream by intervening on where tokens are sampled and when they are committed. On CoverageQA, confidence-based decoding often commits the first answer token late. Moving that decision one step earlier increases the number of distinct correct answers, with a substantial accuracy contribution on Dream. Position interventions on explicitly constrained prompts suggest that exploration is most useful where acceptable answers diverge. We introduce OpenFirst, which scores short candidate completions before sampling an opening and then resumes diffusion decoding. On the previously examined CoverageQA split, an offline estimate from the candidate list alone nearly matches the full decoder. On open-ended prompts, gains in valid-pair diversity over entropy-guided initialization arise mainly from more usable drafts. These results identify conditions under which decoding restricts access to valid answers in a fixed model and motivate evaluating candidate selection separately from continuation.

**Contributions dùng cho Plan A sau khi có kết quả:**

1. **Một chẩn đoán branch location có kiểm soát** trên hai tokenizer và câu hỏi tự nhiên đã được thẩm định, kèm cùng một can thiệp đối sánh và hiệu ứng theo nhóm.
2. **Một phân tích về late commitment** tách thay đổi luật opening khỏi cơ hội để continuation phản ứng, với \(\#\mathrm{Ans}\), accuracy và collision được đo riêng.
3. **Một so sánh triển khai giữa table, diffusion continuation và các comparator mạnh**, bao gồm fresh evaluation, quality–latency frontier và định lượng chi phí cho cả \(K=1\) và \(K=8\).
4. Nếu E15 xác lập được, **một phân tích về sự đánh đổi giữa usable drafts và khác biệt semantic** giải thích phần nào của kết quả open-ended đến từ continuation.

## 3. Ma trận thực nghiệm và tiêu chí Go / Pivot / Stop

### Chuẩn dùng chung

- **Model và seed.** `I2` = `GSAI-ML/LLaDA-8B-Instruct` và `Dream-org/Dream-v0-Instruct-7B`, BF16. `S2=(404,505)`, `S3=(404,505,606)`, `S5=(404,505,606,707,808)`, `H2=(909,1010)`. `N5=(909,1010,606,707,808)` là bộ seed đề xuất cho diagnostic mới. Pin các revision của `b200_plan.MODELS` và xác minh snapshot local thực tế. Các thí nghiệm dùng 8 draft/câu–seed–arm, trừ nơi ghi rõ \(K\).
- **Thống kê.** `PB` là paired bootstrap **20.000** resamples ở cấp câu/prompt, ghép seed trước, trung bình trong câu, stratify theo block thiết kế khi phù hợp. Báo CI hai phía 95%, lấy đầu dưới/trên là `L/U`. `SF-H` là paired sign-flip hai phía trên chênh lệch cấp câu, exact khi khả thi hoặc **20.000** phép lật với hiệu chỉnh Monte Carlo; Holm trên family đã khóa. Trên 95 câu giữ family lịch sử 10 comparator cho mỗi model×metric khi tái lập. Với primary mới, khai báo family theo card trước khi mở dữ liệu. Các contrast noninferiority dùng margin khóa trước và đầu CI đã ghi ở card. Báo CI thô và \(p_\text{adj}\) riêng.
- **Đơn vị mẫu.** \(N\) là câu hoặc prompt. Hai seed và tám draft dùng để giảm phương sai trong câu. Với human audit dùng câu/prompt làm cluster, kể cả khi một prompt có hai model. Dùng strata hoặc bootstrap block nếu các câu cùng một relation/template.
- **Cách đọc cổng.** `Go` mở quyền dùng claim tương ứng. `Pivot` gồm kết quả null, mixed hoặc đã đủ độ chính xác để thu hẹp phạm vi. `Stop` khi có lỗi integrity, thiếu dữ liệu bắt buộc, vượt hard guardrail, hoặc muốn đưa claim vào main mà bằng chứng xác nhận chưa đủ. Các threshold mới là lựa chọn thiết kế, không phải kết quả.
- **Chi phí.** `B/L` = giờ **một B200 / một RTX 3090**. Thời gian RTX 3090 của stage sẵn có lấy từ plan hoặc brief. Các khoảng B200 và thí nghiệm mới là **dự trù**, với \(t=\sum_{\text{arm}} N\,M\,S\,r\,t_{\rm cell}/3600\), rồi cộng load, warm-up và profiler. Đo 8 câu `dev50` và 4 prompt `infdev` trước khi đặt slot. Plan hiện dùng mốc điển hình 7 s/cell closed, 24 s open trên 3090, 11 s cho AR port, 18 s cho LLaDA2. E16 tính cả số lượt timing. A4000 ưu tiên embedding và chạy cùng 3090 ở C2b. [B200 model plan](/home/tuantb/diffusion_collapse/experiments/reach_dev/pool/lfcode/b200_plan.py:6), [RTX plan](/home/tuantb/diffusion_collapse/experiments/reach_dev/pool/supplement_3090/plan_3090.py:113)

### Các card có code hoặc kết quả sẵn

| ID và trạng thái | Giả thuyết, dataset, model và seed | Arm, metric và kiểm định | GPU, phụ thuộc và cổng |
|---|---|---|---|
| **E1 · A1 EXISTING** | Candidate table giải thích phần lớn độ phủ closed. `covtest` 95, I2 và hai Base, seed hiện có `S5` trừ LLaDA Base `S2`. | Full vs offline expectation từ `options`. PB cho Acc, \(\#\mathrm{Ans}\), R@8. Báo eligible-only, `decided`, fallback-imputed và sensitivity do rounding. | **0/0**, `merged/`. **Go** sang claim về mức độ gần nhau khi cả CI nằm trong ±2 pp Acc và ±0.10 \(\#\mathrm{Ans}\), trên eligible. **Pivot** báo khoảng cách còn lại theo length/routing. **Stop** nếu weight, text, token không khớp hoặc bảng thay đổi giữa seed mà phép tính chỉ dùng row đầu. Kết luận end-to-end thuộc E14. |
| **E2 · A2 EXISTING** | Tín hiệu trước Det bền với ghép seed và overlap. `covtest` 95/94/92, nhóm lower/higher 48/47, I2 `S5`, Base theo seed hiện có. | `openfirst` vs `det_post`, `egi_paper`, `daedal`, `tlc_off32`, thêm `m3/lfstart2` khi đủ cell. Seed-matched chính, Cartesian sensitivity. PB cho Acc, \(\#\mathrm{Ans}\), matched gain và interaction theo overlap; audit `covqa_016`, `NEAR`. | **0/0**, `merged/`; overlap audit sẵn. **Go** nếu `L>0` trước Det trên 92 và lower-overlap ở cả hai model cho \(\#\mathrm{Ans}\). **Pivot** nếu chỉ country/higher-overlap kéo hiệu ứng. **Stop** claim độc lập nếu chỉ có E2, hoặc sample intersection chưa đủ. |
| **E3 · A3 EXISTING** | Lợi ích `hot0` phụ thuộc vị trí và độ dài, routing giải thích compute, verifier có false negatives. `covtest` 95 `S2` cho `hot0..hot3`; `covtest` 95 + `inftest` 50 `S5` cho routing/cost, I2. | `hot0..hot3` vs `lead`; PB theo stratum độ dài, báo cả theo canonical length. Audit `kind`, `cost.calls/sequences/tokens`, candidate AUC và false negatives. | **0/0**, `merged/`. **Go** nếu \(L(\#\mathrm{Ans}_{hot0}-\#\mathrm{Ans}_{lead})>0\) ở nhóm một từ trên hai model và log đối soát đủ. **Pivot** dùng interaction hoặc descriptive. **Stop** kết luận popularity từ top-8 ví dụ hoặc length stratum lấy từ output mà chưa có E20. |
| **E4 · A4 EXISTING, đã chạy** | BGE-M3 greedy threshold `.85` cho partitions phù hợp với human clusters. NoveltyBench **100 prompt × 8 đáp án**, một bộ embedding cố định. | `.75/.80/.85/.90`, NLI và CC sensitivity; ARI/NMI, PB qua prompt nếu so với NLI. `ARI=.635` tại `.85`, `.568` DeBERTa NLI `.70`, `.548` biến thể NB `.50`. | **0 giờ tăng thêm**, A4000 nếu cần tái chạy. **Go** dùng `.85` cố định và báo ranking sensitivity `.80–.90`. **Pivot** nếu kết luận open đảo dấu qua ngưỡng, chỉ giữ SVP liên tục và human judgments. **Stop** diễn giải calibration này là xác nhận chỉnh thể Infinity-Chat. |
| **E5 · A5 EXISTING** | Lợi ích về usability xuất hiện ở human judgments. `inftest` 50, I2 `S5` là sampling frame, RNG selection **42**, 50 human pairs; khoảng 300 single-response tasks nếu đủ 3 arm × 2 model × 50. | OF vs EGI và TLC, seed/draft selection đã log, đổi A/B. Hai judge API có phiên bản pin và hai người độc lập. Paired win–loss với ties=0, PB theo prompt, báo \(\kappa\) hoặc \(\alpha\), cùng rubric correctness/format/usability. | **0/0**, `merged/` + người/API. **Go** claim preference khi `L(win−loss)>0` theo contrast đã khóa và agreement ≥.60. **Pivot** về mô tả khi Dream CI chạm 0. **Stop** nếu rubric hoặc arm key được mở trước khi raters khóa nhãn. |
| **E6 · B1 EXISTING** | Lợi thế không hoàn toàn do thiếu truncation ở baseline. `covtest` 95, I2 `S3`, B1_ext `S2`. | `daedal_topp/tct_topp/tlc_topp`, thêm `eoser_topp/taps_topp`, vs từng raw arm và OF với cùng seed. PB Acc/R@8/\(\#\mathrm{Ans}\), SF-H cho R@8 ba đối chứng chính mỗi model. Pre-sample ranking là adapter `[NEW — cần viết mới]`, cùng \(N\), `S3`, chạy 2×2 top-p × rank khi adapter parity pass. | **~1–2.5/2.11+1.48**, ngay. **Go gốc** nếu không `*_topp` nào đạt đồng thời mean Acc và R@8 ≥ OF. **Go claim mạnh** cần `L(ΔR@8)>0`, Holm <.05, `L(ΔAcc)≥−3 pp` trước comparator chính đã khóa. **Pivot** nếu baseline matched thắng hoặc trade-off. **Stop** claim ưu thế rộng nếu có dominance. |
| **E7 · B2a EXISTING** | Hiệu ứng closed lặp ngoài tập đã mở. `newq2rest` **63** theo hash sort `[120:]`, sensitivity **62** bỏ `newr_023`, I2 `H2`. | `openfirst`, `det_post`, `egi_paper`, `daedal`, `tlc_off32`. Giữ ba tiêu chí gốc: `L(ΔR@8)>0` trước Det/DAEDAL/TLC, `L(ΔAcc vs Det)≥−3 pp`, `L(ΔAcc vs EGI)>0`. PB, kèm Holm family riêng cho ba contrast R@8/model. | **~1–2/2.18**, ngay sau ký protocol và kiểm tra provenance. **Go** nếu đạt tiêu chí gốc và kết luận không đổi ở 62. **Pivot** theo model/comparator, báo cả 63/62. **Stop** gọi là low-overlap replication nếu nhạy với `newr_023` hoặc tập đã được dùng để tune. |
| **E8 · B2b EXISTING** | Format/độ ngắn giữ được ở holdout. `data/short_test_30.jsonl` **30**, I2 `H2`; suite cũ **24**, seeds `101,202` dùng đối chiếu. | Cùng 5 arm E7. Paired PB compliance và Rep4, phân rã theo format và rule `evaluate_short_answer_compliance`. | **~0.5–1/1.04**, ngay sau khóa. **Go gốc** mean compliance ≥.85 và mean Rep4 <.02 từng model. **Go claim mạnh** `L(compliance)≥.85`, `U(Rep4)<.02`. **Pivot** báo margin và failure type; **Stop** claim guardrail chung nếu Dream lại dưới .85. |
| **E9 · B2c EXISTING** | Usable-pair gain lặp trên prompt mới. `newopen` danh nghĩa **60**, I2 `H2`, **41** từng có một lần sinh Dream/LLaDA cần đối soát provenance, brief nói **LLaDA**. | `openfirst`, `det_post`, `egi_paper`, `tlc_off32`; PB/SF-H SVP, usable, distance, Rep4. Báo toàn bộ, exposure stratum, và tập thực sự chưa từng sinh nếu manifest xác nhận. Nếu đúng 41/60 từng sinh thì phần chưa từng sinh có **19** prompt. | **~3–5/6.4**, cần `newopen.jsonl`, thêm A4000 embedding. **Go gốc** `L(ΔSVP vs Det,TLC)>0`, mean Rep4 <.02; đối chiếu EGI trên từng thành phần. **Pivot** ghi kết quả 19 là độ chính xác thấp, 60 là evaluation có lịch sử exposure. **Stop** nhãn *fully untouched 60* khi provenance chưa chứng minh. |
| **E10 · B3 EXISTING** | Tách temperature khỏi canvas và tách prefix protection khỏi opening table. `covtest` 95 và `inftest` 50, I2 `S2`. | `beta0` vs `prior16` trên **cùng canvas thực mỗi câu**; kiểm tra riêng stratum \(R=67,L'=46\). `openfirst` vs `release1`. PB cho coverage/Acc; broken và SVP ở open. Thêm canvas 46/64 × support 8/16 trên `dev50` seed 1 `[NEW — cần viết mới]`, charge compute riêng. | **~1.2–3/2.81**, ngay cho arm mới; `merged/` hoặc tái chạy để có controls trùng env. **Go** nếu \(L(\Delta\#\mathrm{Ans}_{T4-T1})>0\) và \(L(\mathrm{Broken}_{release1}-\mathrm{Broken}_{OF})>0\) cho claim tương ứng. **Pivot** nếu `release1` đủ hoặc hiệu ứng phụ thuộc canvas. **Stop** coi mọi `prior16` là canvas 46. |
| **E11 · B4 EXISTING, đã có snapshot** | Can thiệp vị trí phản ứng với constraint explicit-prefix. `shared_prefix_40.jsonl`, **20+20**, I2 `H2`. | `openfirst`, `det_post`, `egi_paper`, `lead`; `hot0..3` theo lịch sử. PB/sign-flip cấp câu, cùng contrast \(C_2-C_1\) nơi đủ dữ liệu; từng ô nhỏ ghi \(N\). | **0** với kết quả hiện có, **~0.5–1/1.24** cho rerun stage. **Go** giữ như stress test nếu sign tái lập và exact/human matching cùng chiều. **Pivot** ghi failure do vi phạm điều kiện chữ đầu. **Stop** dùng làm bằng chứng natural-prefix. |
| **E12 · C1 EXISTING + hiệu chỉnh NEW** | Mức lợi ích từ opening control có thể chuyển sang AR. `covtest` 95 `S2` + `dev50` seed `1`, Qwen2.5-7B-Instruct và Llama-3.1-8B-Instruct nếu có checkpoint; I2 làm comparator mô tả. | `ar06`, `ar10`, `ar_openfirst`; thêm bản AR batching/KV hợp lý với self-check bất biến theo ứng viên `[NEW — cần viết mới]`. PB \(\#\mathrm{Ans}\)/Acc/R@8; p50/p95, calls, input tokens và FLOPs gồm cache. | **~1–3/1.47** cho port hiện có, chưa cộng optimized port. **Go** claim AR transfer khi `L(Δ#Ans vs ar06)>0`, `L(ΔAcc)≥−3 pp`. **Go** claim lợi thế hệ thống dLLM chỉ nếu so cả optimized AR ở E16. **Pivot** nếu AR ngang/thắng, giữ cơ chế trong dLLM và tính chuyển giao. **Stop** kết luận kiến trúc từ port LIST tuần tự. |
| **E13 · C2a/C2b/C3 EXISTING** | **C2a:** verifier gain khác ở Base. `llada_base`, `covtest` 95 `S2`, `beta0/nocheck/lead/opendet` + OF; extra seeds 606/707/808 trên 95+50 cho **5 arm trong stage**, không mặc nhiên mở rộng mọi baseline. **C2b:** `inclusionAI/LLaDA2.0-mini`, `covtest` 95 `S2`, `llada2_det/ord20/openfirst`. **C3:** I2 `dev50` 50 seed 1, `infdev` 30 seed 101, năm `of_*` sensitivity vs OF. | C2a: PB Acc/coverage và within-question AUC. C2b: PB Acc margin/coverage, match \(b=32\) và budget. C3: PB, routing rates, length/format, exploratory family với Holm nếu gọi superiority. | B200 **~4–10** nếu chuyển toàn bộ; RTX **1.48+6.92+2.85+2.97**, C2b chiếm **cả hai card**. **Go** C2a khi lower bound gain coverage >0 và log đủ để xác minh AUC; C2b khi `L(Δ#Ans)>0`, `L(ΔAcc)≥−3 pp` qua both det/order. C3 chỉ chốt robustness nếu cả ±4 threshold không đổi dấu hiệu ứng chính và \(|\Delta \mathrm{SVP}|\le.02\) so với OF. **Pivot** ghi scope/sensitivity. **Stop** gọi C2b là replication chuẩn của masked diffusion hoặc retune C3 trên test. |

Hai điểm vận hành đáng chú ý. `prior16` vẫn trả chi phí `Table(check=True)` và dùng `ceil(rows/8)`, nên canvas 46 ứng với bảng đủ chi phí. Port AR hiện có gọi `generate()` cho greedy completion, chấm LIST tuần tự có thể chịu ảnh hưởng từ nhãn trước, và dùng `use_cache=False` ở các lượt chấm. Nó là đối chứng hữu ích cho phương pháp, còn so sánh tốc độ kiến trúc cần nhánh AR được triển khai hợp lý. [Supplement arms](/home/tuantb/diffusion_collapse/experiments/reach_dev/pool/supplement_3090/supplement_arms.py:300), [Stage definitions](/home/tuantb/diffusion_collapse/experiments/reach_dev/pool/supplement_3090/plan_3090.py:19)

### Các card mới để đạt chuẩn Main

Các arm/tệp được đặt tên mới dưới đây đều là **`[NEW — cần viết mới]`**. Có thể tích hợp qua adapter ngoài `openfirst.py` để giữ SHA-256 của decoder gốc.

| ID | Giả thuyết, dataset, model và seed | Arm, phép đo và kiểm định | GPU, phụ thuộc và cổng |
|---|---|---|---|
| **E14 · ListSample end-to-end NEW** | Full continuation có giá trị sau khi đã lấy opening từ cùng bảng. `covtest` 95 `S5` và natural-prefix 120 `N5`, I2; timing lấy tập dev cố định của E16. | OF, `ListSample`, `ListSample+stop`, `ListArgmax`, `ListSample-8`, `TableFirstFallback`; trả đúng completion table, NO gold. `+stop` cần law tham chiếu trên canvas rút ngắn, được tính thêm forward nếu chưa có. `decided` gọi fallback `det_post` trong phép đo ITT, trong phép đo chỉ continuation dùng cùng fallback ở hai arm. Ghép opening bằng cùng uniforms, PB NI cho Acc/\(\#\mathrm{Ans}\), tracking loss/gain transitions. | **~4–8/8–16**, ngay cho `covtest`, cần natural lock cho 120; không cần `merged/` nếu tái chạy. **Go ListSample** nếu `L(List−OF)≥−2 pp` Acc và `≥−0.10` \(\#\mathrm{Ans}\), p50 giảm ≥25% và CI upper tỷ lệ latency <1. **Go continuation** nếu \(L(OF-List)>0\) và mean ≥.15 \(\#\mathrm{Ans}\) ở stratum multi-token khóa trước. **Pivot** routing theo phạm vi được chứng minh; **Stop** claim diffusion necessity khi list đạt cổng. |
| **E15 · Infinity-Chat Eq. (5) NEW** | Lợi ích open đến từ giảm broken drafts nhờ continuation order, xác minh đóng góp ít. `inftest` 50, I2 `S5`; thêm `newopen` qua E9 nếu provenance cho phép. | `EGI` vs `EGI+Eq5`, `Prefix T=.6` vs `Prefix T=.6+Eq5`; OF `auto`, `force-on`, `force-off`. Dùng **cùng \(V\)** và fixed continuation canvas/order khi tắt/bật verifier để cô lập score. Tách `prefix protection`, `risk`, `floor` bằng leave-one-out, ít nhất `S2` trên 50. `det_post` và `release1` làm mốc. PB/SF-H cho \(\Delta\)SVP và usable, distance conditional, Rep4, latency. | **~7–15/13–30**, ngay với 50; A4000 embedding. **Go Eq5** nếu ≥1 backbone matched có \(L(\Delta\mathrm{SVP})>0\), tăng usable và hướng cùng chiều trên model còn lại. **Go low verifier effect** nếu CI của auto vs off nằm trong ±.02 SVP. **Pivot** nếu chỉ `lead` có tác dụng. **Stop** semantic-diversity hoặc verification claim nếu CI chưa phân giải. |
| **E16 · Fair wall-clock/FLOPs NEW** | Cải thiện decoding throughput vẫn có lợi sau khi đối sánh implementation và verifier. `dev50` lấy 12 câu và `infdev` lấy 12 prompt theo hash đã khóa, I2 `S2`, 3 lượt đo độc lập sau warm-up; quality `covtest` 95/`inftest` 50 `S5`, giữ bảng lịch sử nếu equivalence pass. | OF, Det, EGI \(K=1,8,16\), mạnh nhất trong `*_topp` đã chọn trên dev, List variants, `EGI+same Table verifier` và `EGI+same verifier rerank`. Hai đối chứng verifier tách prior reweight khỏi post-hoc shortlist, giữ \(K\) đầu ra và total proposals. Prism-style reranker được gắn nhãn adapted. Profile ba mode chunking, p50/p95, peak memory, model calls/rows/tokens, profiler FLOPs hoặc model-wise analytical estimate, paired ratio/CI, ITT trên OOM. | **~4–9/5–11**, ngay; 3090 lean dùng làm frontier riêng. **Go speed/quality** nếu OF hoặc List không bị dominated, `L(ΔAcc)≥−3 pp`, `L(Δ#Ans)>0` trước comparator ở latency cùng bin ±10%, hoặc NI và p50 giảm ≥25%. **Pivot** báo chi phí để đạt chất lượng, hoặc chỉ claim cùng row budget. **Stop** speed claim dựa vào latency cũ. |
| **E17 · Step 31/32 replay NEW** | Opening law và continuation adaptation đóng góp khác nhau. `covtest` 95 I2 `S5`, \(K=8\), hai Base chỉ sau khi có trace đầy đủ. | Tái lập `when31/when32`; factorial `opening q31/q32 × continuation frozen/adapted` trên cùng carrier, dùng common uniforms. PB cho main effects và interaction trên Acc/\(\#\mathrm{Ans}\), Simpson, matched \(m\ge2\), JS divergence và posterior mass. | **~2–5/5–10**, ngay với source/`covtest`, `merged/` hữu ích cho kiểm tra cũ. **Go** nếu replay phục hồi factual trace trên 100% fixture, và `L>0` ở ít nhất một hiệu ứng đã định trước với cùng hướng qua model cho claim chung. **Pivot** “Dream chủ yếu accuracy” hoặc “tín hiệu phụ thuộc carrier”. **Stop** mediation/general causal claim nếu state không so được hoặc reference replay lệch. |
| **E18 · Position × Verification NEW** | Vị trí hợp branch và verification tạo những hiệu ứng có thể đo độc lập. Natural-prefix **120**, I2 `N5`; explicit-prefix cũ **40** `H2` chỉ phụ. | `First`, `HighestEntropy`, `RandomEligible`, `OracleBranch` × `NoCheck/Check`. Cùng prefix-eligible positions 1–4, cùng support cap 8, cùng \(T=4\), fixed \(L\), continuation, STOP và số mask. Chạy no-check với scorer compute được charge giống nhau ở causal table. PB/SF-H position, verification và interaction, Holm trên contrast primary mỗi model. | **~9–17/18–32**, cần natural lock và verifier adapter. **Go** vị trí nếu \(L(\#\mathrm{Ans}_{Oracle}-\#\mathrm{Ans}_{First})>0\) với mean ≥.20 ở late \(b\); **Go** verification nếu \(L(\Delta Acc)>0\) và \(L(\Delta\#\mathrm{Ans})\ge-.10\). **Pivot** nếu benefit chỉ tồn tại khi dùng oracle hoặc chỉ trên early branch. **Stop** coi Oracle là decoder deployable. |
| **E19 · R@8 và matched hits NEW analysis** | Hiệu ứng coverage giữ được trên câu đa đáp án và khi có ít nhất hai hit hai bên. `covtest` 95 và **88**, I2/Base theo seeds thực tế, thêm E7 khi đủ row. | OF vs Det/EGI/M3/LFstart2 và family còn lại. Macro R@8, micro-recall, \(P(m\ge2)\), conditional matched gain, Simpson collision; PB ratio, SF-H cho R@8, Holm. PB cho \(D_8^{OF}-D_{40}^{Det}\); báo \(D_{40}^{EGI}\) song song. | **0/0**, cần `merged/` hoặc rows tái chạy. **Go** headline coverage vs Det khi `L(Δ#Ans)>0` và conditional matched gain cùng dấu; superiority trước EGI cần Holm <.05 và CI. **Pivot** nếu 95/88 đổi kết luận hoặc \(m\ge2\) hiếm. **Stop** “reduces repetition independently of Acc” với một matched estimate co về 0 hoặc không có đủ hỗ trợ. |
| **E20 · Human Validation + popularity audit NEW** | Reference và checker không tạo ra sign đảo chiều hoặc đánh rớt đáp án hiếm một cách hệ thống. Reference **20 câu \(b=1\)** cũ, toàn bộ groups; **120** câu mới toàn bộ groups. Output audit **240** đơn vị từ `covtest`/diagnostic, cân bằng model, accepted/rejected và phổ biến/hiếm; **50** open pairs E5. Sampling seed **42**, generation seeds theo nguồn. | Hai annotator mù độc lập và một adjudicator. Đo false accept/reject, thêm valid alias, agreement, audit theo stratum có trọng số sampling. Verifier: AUC trong câu, tie=.5, top vs bottom prior-rank tercile trong **đáp án đúng**; báo phân tích theo frequency proxy công bố trước và so \(s\) với \(z\) khi giữ question. PB theo câu, Holm trong family bias hai model. | **0 GPU** nếu có rows; cần người, `merged/` cho audit lịch sử. **Go** benchmark mới nếu mọi gold group có nguồn và adjudication; scorer proxy nếu \(\alpha\ge.70\) và điều chỉnh human không đảo sign. **Pivot** nếu FNR chênh ≥10 pp hoặc \(U(\mathrm{FNR})>10\%\), đưa human-adjudicated sensitivity lên main. **Stop** khi gold references chưa xác nhận, hoặc blind key bị lộ. |
| **E21 · Non-terse / conversational-preamble NEW** | Khi bỏ yêu cầu terse, branch đầu ra muộn hơn và first-token steering kém hiệu quả hơn. Natural-prefix **120** theo cặp prompt, I2 `N5`. | Phiên bản terse giữ suffix giống nhau; phiên bản conversational bỏ **chính suffix** đó, không thêm yêu cầu nội dung. `det_post`, `openfirst`, `ListSample+stop`, `OpenBranch` khi sẵn. Chấm raw và bằng extractor nhãn mù có human validation. PB interaction `method × style`, Acc, \(\#\mathrm{Ans}\), token index nơi bắt đầu entity, % lời dẫn, output length. | **~5–10/10–18** cho phần còn thiếu sau reuse terse, cần natural lock. **Go transfer** khi `L(Δ#Ans vs Det)>0`, `L(ΔAcc)≥−3 pp` ở non-terse. **Pivot** first-token là proxy cho terse answer. **Stop** kết luận từ substring matcher trên câu nhiều entity, phủ định hoặc đáp án nằm trong lời dẫn. |
| **E22 · OpenBranch prototype NEW** | Trigger theo prefix tìm được một phần lợi ích Oracle trên \(b>1\) và non-terse. Tune trên `dev50`/`infdev` và 16 natural pilot riêng, seed 1/101; test 120 natural `N5`, I2. | Left-to-right prefix đến branch đầu tiên thỏa \(H/\log|V|\ge h\), ≥2 non-stop options, stop mass dưới \(s_{\max}\), search đến vị trí 8. Grid dev đề xuất \(h\in\{.35,.50,.65\}\), \(s_{\max}\in\{.20,.50\}\), chọn theo \(\#\mathrm{Ans}\) với Acc margin −3 pp và row cap. Expand đúng một lần/draft, cache theo exact prefix IDs, nếu không trigger dùng prefix baseline, xác minh khi completion đủ ngắn. OF, fixed position, entropy, random và Oracle E18. PB/SF-H coverage, trigger distance, live branch `K`, Acc/latency. | **~5–10/10–20**, cần E18 instrumentation và natural; phần cảnh báo chi phí đo ở E16. **Go main** \(L(\Delta\#\mathrm{Ans}\text{ vs OF})>0\), mean ≥.20 ở late/non-terse, `L(ΔAcc)≥−3 pp`, p50 ≤1.25× OF. **Pivot** appendix khi chỉ Oracle qua cổng. **Stop** tune trigger bằng gold/test hoặc coi các prefix rẽ nhánh có thể chia sẻ một bảng. |
| **E23 · Natural-Prefix Diagnostic NEW** | \(C_2-C_1\) đổi theo gold branch trong cùng chế độ natural và cùng law. **120 primary**, I2 `N5`, thêm **90** biến thể explicit của các late groups nếu đủ ngân sách. | Prefix `.6/.95` và `hot0..3`, giữ nguyên mọi logic khác. Primary \(I=E[C_2-C_1\mid b=2]-E[C_2-C_1\mid b=1]\), stratified PB và SF-H hai model. Secondary oracle vs first ở \(b=3,4\), conditional matched và human-strict. | **~5–10/10–18** primary, **+3–7/+7–13** explicit; cần data lock, ngay để xây/smoke dev. **Go** hai model cùng dấu, ít nhất một `L(I)>0` và Holm <.05, model kia `L(I)>−.10`, đồng thời mean pooled ≥.30 answers; muốn claim xác nhận trên cả hai cần `L(I)>0` và Holm <.05 từng model. **Pivot** \(b=1\) hoặc một checkpoint, hoặc kết quả âm được phân giải. **Stop** natural generalization nếu noisy gold, sai comparator hoặc natural groups chưa đủ. |

### Đặc tả Natural-Prefix Diagnostic và blind evaluation

**Tập đề xuất `[NEW — cần viết mới]`.** Bốn nhóm \(b=1,2,3,4\), **30 câu/nhóm**. Mỗi nhóm có **5 domain × 6 câu**. Chọn geography, institutions, lịch sử/nghệ thuật, science/taxonomy và tên tác phẩm/sản phẩm, với nhóm \(G=8\text{–}11\) và \(G=12\text{–}16\) chia **3+3 trong mỗi domain**. Tạo 30 block ghép giữa bốn nhóm theo domain, bin \(G\), median length và prompt length. Mục tiêu balance là standardized difference ≤.20 cho `log G`, answer token length và prompt length, dùng matching trên pool trước khi sinh. Dùng riêng **16 pilot**, 4 câu mỗi \(b\), để thử scorer và ước tính phương sai. Nếu có ngân sách, tạo cùng câu với explicit prefix được diễn đạt như một ràng buộc dư thừa ở **90 câu \(b=2,3,4\)**, giữ gold groups cố định. Primary vẫn là 60 câu natural \(b=1,2\).

- Mỗi câu hỏi có một điều kiện thực tế có thể kiểm chứng và nhiều entity hợp lệ. Không nhắc chuỗi mở đầu, không dùng “starts with”, không cho ví dụ đáp án. Không chọn dạng tên mà chính quy ước hỏi ngầm gửi token gold qua delimiter. Closed version dùng **cùng** format suffix cho cả bốn nhóm. Conversational version bỏ đúng suffix.
- Mỗi group có canonical form, alias list, nguồn kiểm chứng và note về thời điểm đối với fact thay đổi. Đo \(b\) model-specific từ token đầu khác nhau, dùng terminal marker khi một answer là prefix của answer khác. Primary stratum ưu tiên câu có cùng \(b\) ở hai tokenizer và ≥70% cặp canonical nằm đúng \(b\). Báo \(b\) với leading-space/context tokenization, quy tắc tie, alias sensitivity và số câu đã loại trước generation. Alias yêu cầu nghiệm thu cả precision và phạm vi câu hỏi. Nếu valid alternatives làm giảm b đáng kể, thay **trước lock** hoặc ghi vào sensitivity sau lock.
- Hai người duyệt toàn bộ gold groups, người thứ ba phân xử. Trước generation, đối chiếu với `dev50`, `covtest`, `newq2_dev120`, `newq2rest`, `shared_prefix_40`, các ví dụ prompt few-shot và mọi pilot. Dùng exact normalized match, Jaccard question ≥.65, alias ≥.40, và kiểm tra cùng entity set dù paraphrase. Loại record trùng relation/gold set theo quyết định của người giữ holdout. Đóng băng cả `denominator G` và version của scorer.
- Người giữ holdout sinh opaque IDs, lưu manifest, hash nội dung, split, tokenizer, model, arm, seeds và contrasts. Người viết decoder chỉ thấy dev/pilot và thống kê balance. Gold file và arm key ở hai luồng. Chấm output đã shuffle và khóa nhãn trước unblind. Phân biệt rõ **độc lập với development** và **khả năng checkpoint đã thấy fact trong pretraining**.
- Với `B2a`, load theo `sha256(id)` và `[120:]`, ghi exposure ledger vì câu hỏi/gold có thể đã được xem trong overlap audit. Với `B2c`, kiểm tra manifest 60 ID, prompt hash và model/arm/seed của 41 prompt từng sinh. Nếu có 19 prompt hoàn toàn mới, báo chúng thành stratum riêng. Một holdout mở một lần cho phân tích confirmatory. Nếu job lỗi, retry đúng cell với hash đã khóa và lưu lỗi gốc.

**Power gate trước khi chạy.** Dùng variance của \(C_2-C_1\) trên pilot để mô phỏng PB/SF theo 30 câu/nhóm, ở target slope difference **0.30 và 0.50 answers**. Với SD cấp câu .50 và hai nhóm 30 câu, SE của difference-in-differences khoảng .129 trước khi mô hình hóa block. SD .80 đưa SE lên khoảng .207, khiến \(N=30\) kém phân giải hiệu ứng .30. Báo power mô phỏng và CI width dự kiến. Nếu power tại .50 dưới .80 và còn thời gian, nâng **đều** lên 40 câu/nhóm trước khi lock; nếu không, dùng wording theo độ chính xác. Năm seed không thay thế số câu độc lập.

### Hai thiết kế cần bàn giao chính xác

**E17, replay từ state.** Lưu factual `when31`/`when32` với token IDs, ordered masks, `q31/q32` tại pos0, lịch sử commit và RNG streams. Trong mỗi cặp `(qid, seed, draft)`, chọn chung một carrier state từ trước final pass của nhánh sớm, giữ các ô đã commit, residual mask set và số token còn lại. Với mỗi nguồn luật opening, dùng cùng uniform để rút \(v\). Ở `frozen`, dùng residual logits của carrier khi pos0 vẫn mask. Ở `adapted`, tính lại logits trên carrier sau khi ghi \(v\). Chọn và rút residual bằng cùng rule/uniforms. Tách một carrier-swap sensitivity sang nhánh muộn khi có support. Việc đưa \(q_{32}\) vào carrier sớm là kernel swap có kiểm soát, vì q đó có thể đã nhìn thấy token khác; diễn giải hệ số theo intervention đã dựng. Báo cả tỷ lệ residual mask có vị trí 2 và hiệu ứng factual toàn tập. Có thể tái sử dụng hook từ `When` và cấu trúc capture của `src/matched_state_replay.py`. [Forced timing](/home/tuantb/diffusion_collapse/experiments/reach_dev/pool/lfcode/b200_arms.py:24), [State replay source](/home/tuantb/diffusion_collapse/src/matched_state_replay.py)

**E16, fairness và \(K=1\).** Với cùng dev prompt, chạy **legacy split+chunk1**, **bỏ wrapper giữ auto-chunk**, và **batch 8 không micro-chunk ở cả hai tầng**. Giữ cùng dtype, model revision, attention backend, schedule, warm-up, prompt IDs và scorer; xáo thứ tự đo arm, một worker riêng trong timed region, sync CUDA trước/sau. So cả cold-table, reused-table một cách minh bạch. Đếm model forwards, rows, tổng input tokens, attention lengths và cache behavior. Dùng profiler hoặc tính FLOPs từ kích thước từng forward và architecture; `cost.tokens` là proxy, với attention phụ thuộc sequence length. `EGI-16` đo cả batch 16 nếu fit và hai batch 8. Với \(K=1\), `opening.K=8` và budget cố định trong mã cũ nên cần adapter có test \(K=8\) parity; công bố \(\mathrm{Acc}=D_1\), full fresh-table overhead và amortized cost theo reuse. Cùng row budget vẫn có thể cho profile latency khác nhau. [B200 timer](/home/tuantb/diffusion_collapse/experiments/reach_dev/pool/lfcode/b200_arms.py:178), [EGI implementation](/home/tuantb/diffusion_collapse/src/official_baselines/egi_paper.py:100)

## 4. Khép kín pháp y số liệu, toán và tái lập

### Quy trình đóng số bất thường

| Mục | Bằng chứng hiện có | Thao tác đóng và điều kiện nghiệm thu |
|---|---|---|
| **Dream R@8 `−0.31 [−0.98,1.34]`** | Chênh trong Appendix B, comparator là checked entropy position vs checked token 1 rồi confidence order. | Truy đúng IDs `arm`, covariance/các seeds, n câu, `raw per-question ΔR@8`; regenerate JSON và LaTeX từ cùng analysis. Kiểm tra dấu `A−B`, đơn vị pp, pair intersections và quantile. **Pass** khi đủ input và CI sót lại có provenance. Nếu raw không tìm thấy, chạy lại hai arm đúng giao thức hoặc bỏ con số cụ thể khỏi claim. Giả thuyết `−1.98` chỉ phục vụ tra log. |
| **SRD 67.37 vs 65.26** | `64/95` từ partner Phase C, `62/95` từ B200 rerun. OF hai seed **66.51**, năm seed **67.84**. `PREREG_FIRST` dùng số cao hơn khi có hai baseline versions cho tiêu chí cũ. | Lấy IDs có hai pipeline khác nhau; đối chiếu raw output, unmask order, tokenizer, lexicon, stop clipping, revision, dtype, prompt/scorer hash. Dùng \(2\times2\) decode output × scorer để định vị lệch. Hai lần deterministic rerun phải trùng token IDs trong cùng env. Table 1 dùng B200 cohort 65.26 nếu xác thực. Table 13 báo T1 hai seed theo rule lịch sử là **fail** trước 67.37, và có thể **pass** nếu chỉ dùng cohort B200; ghi nhãn rõ. Nếu thiếu dữ liệu Phase C, ghi “historical discrepancy unresolved”, giới hạn T1 theo pipeline. |
| **Dream Base 94/95** | `63/94=67.02%`, `84/94=89.36%`, khớp Table 8; có route `decided`. | In ID và `kind`, kích thước `V` trước/sau routing, STOP và seed count. Dùng `n_eligible=94`, `n_fallback=1` khi artifact xác nhận. Báo E14 ITT 95 và Table 8 eligible 94. Audit thêm Base newline, `answer kept` denominator, AUC tie handling và `n` mixed correct/wrong. |
| **Det/EGI 2×** | Open: Det **11.3/12.0 s**, EGI **5.6/5.6 s**. Closed: Det **3.5/3.9 s**, EGI **2.3/2.4 s** trên mẫu dev nhỏ. | E16 thu \(\Delta_{\rm wrapper}=t_{\rm legacy}-t_{\rm auto}\), \(\Delta_{\rm auto}=t_{\rm auto}-t_{\rm vectorized}\), và residual \(t_{\rm vectorized,Det}-t_{\rm EGI}\), với paired CIs. Log times cho forward, sampling/ranking và RCD solver. Chỉ thay kết luận Pareto sau khi đo ba hiệu ứng. |
| **T4/T7 và M3/LFstart2** | `T4`: R@8 trước EGI, M3, Det. `T7`: equal-hit coverage trước M3 và Det. `LFstart2` thuộc Holm family lịch sử cho R@8/SVP, và là đối chứng cơ chế hữu ích. | Khôi phục bảng `m3`, `lfstart2` theo model/split/seed, export mean, absolute CI, paired Δ CI, số câu và corrected p riêng. Báo tương ứng `S2` và `S5` khi có. Nếu thiếu cell M3 thì ghi **unresolved** ở T4/T7 có liên quan. Phân biệt pass theo cận 95% đã prereg với claim đã qua Holm. |
| **T6 và các guardrail Dream** | `PREREG_FIRST.md` ghi rõ **mean Rep4 < .02**. Dream **84.6%** dưới 85% trên 24 yêu cầu. Effective opening ratio **75% [58,96]** trượt điều kiện cận trên <80%. | T6 lịch sử dùng mean, in thêm upper 95% cho độc giả. Ghi rõ hai guardrail khác và kết quả E8. Nếu đề xuất cổng upper Rep4 mới, in riêng phiên bản và dataset. |

[B200 tổng hợp](/home/tuantb/diffusion_collapse/experiments/reach_dev/pool/BANG_CUOI_2026-12-26.md:95), [First preregistration](/home/tuantb/diffusion_collapse/experiments/reach_dev/pool/lfcode/PREREG_FIRST.md:64), [Criteria table](/home/tuantb/diffusion_collapse/overleaf_paper/tables/criteria.tex), [Appendix baseline results](/home/tuantb/diffusion_collapse/overleaf_paper/sections/appendix.tex:120)

### LaTeX để thay trực tiếp

**Eq. (5), gồm probability floor.** Giữ `\label{eq:order}` để các tham chiếu đang có tiếp tục hoạt động. Đoạn này mô tả LFstart2 của OpenFirst, với `neighbor_bit=False`.

```latex
Let $\mathcal M_t$ be the masked positions, let $x_j$ be a
committed token, and let $B_t$ be the position of the first
committed stop, or the canvas length if no stop has been committed.
Under the post-nucleus token law, write $e_i$ for stop probability
and $\ell_i$ for the probability of a token of role \textsc{Lex}.
We use
\begin{align}
 \widetilde\ell_j
   &=\mathbf 1\{j<B_t\}
      \begin{cases}
        \ell_j,&j\in\mathcal M_t,\\
        \mathbf 1\{\mathrm{role}(x_j)=\textsc{Lex}\},
          &j\notin\mathcal M_t,
      \end{cases}\notag\\
 D_\ell&=\max\{1,\sum_j\widetilde\ell_j\},\qquad
 r_i=\mathbf 1\{i<B_t\}
       \frac{e_i\sum_{j>i}\widetilde\ell_j}{D_\ell},\notag\\
 u_i&=m_i/0.15-18r_i+\delta_i,\qquad
 P_0(S)\propto\exp\!\left(\sum_{i\in S}u_i\right),
 \quad S\subseteq\mathcal M_t,\quad |S|=k .
 \label{eq:order}
\end{align}
Here $m_i$ is maximum token probability at temperature $0.6$
before nucleus truncation. While the committed prefix has no stop
and its next position lies within the first 16 positions,
$\delta_i$ is $+32$ at the leftmost mask and $-32$ at the other
masks in those 16 positions. It is zero elsewhere.

Let $i_0=\min\mathcal M_t$ and
$A=\mathbf 1\{i_0<B_t\}\ell_{i_0}$. From the third invocation of
the subset solver, LFstart2 projects $P_0$ onto
\[
 \mathbb E_P[A\mathbf 1\{i_0\in S\}]\ge 0.05 A^2.
\]
For $A>0$ this is $P(i_0\in S)\ge f$, where $f=0.05A$.
If the floor is active and $p=P_0(i_0\in S)<f$, the projected
law is
\[
 P(S)=P_0(S)
 \begin{cases}
   f/p,& i_0\in S,\\
   (1-f)/(1-p),& i_0\notin S.
 \end{cases}
\]
Otherwise $P=P_0$. If every remaining mask is selected, the
selection is deterministic. The code uses the equivalent
exponential tilt over the minimum of the selected set.
```

Công thức cuối là KL projection của \(P_0\) dưới ràng buộc Bernoulli. Sau khi zero `a[:,1:]`, \(x(S)=a_{\min S}/A=\mathbf1[i_0\in S]\) cho \(A>0\). Solver dùng \(\log w_{\min S}+\zeta(x-f)\). Khi binding, \(\zeta=\operatorname{logit} f-\operatorname{logit}p\) trong trường hợp một vị trí có \(a_i>0\), với điều kiện \(0<p<f<1\). Code dùng Newton–bisection và `floor_viol` tolerance. Đây cũng là fixture tốt cho exhaustive subset enumeration bằng CPU với \(M\le8\).

**Algorithm 1.** Có thể dán trực tiếp với `algorithm`, `algpseudocode`, `amsmath` của manuscript. “Retain \(z\)” nói về logits để tính table weights, và dòng step 1 ghi rõ một forward mới thực sự cần cho shortened canvas.

```latex
\begin{algorithm}[t]
\caption{OpenFirst with an explicit sequence-row budget.}
\label{alg:openfirst}
\begin{algorithmic}[1]
\Require Prompt, reference canvas $L$, $K{=}8$, budget $B{=}KL/2$
\State Cache opening logits $z$ from one empty-canvas forward.
       Set the mask-token logit to $-\infty$.
\State $V\gets$ up to 16 positive-probability non-stop tokens
       in the $0.95$ nucleus, scanning the top 512 of
       $\mathrm{softmax}(z)$; initialize $s\gets0$.
\If{$|V|\ge 2$}
  \State Complete its first $\min(8,|V|)$ candidates on
         16 positions, greedily filling position 2 and then
         all remaining masks in a second pass.
  \If{strictly fewer than half end before 12 answer tokens}
    \State $V\gets$ the probed candidates ($16\to8$ at capacity).
  \Else
    \State Complete remaining candidates; compute $s$ by
           the three checks in Eq.~\eqref{eq:check}.
  \EndIf
  \State $q\gets\mathrm{softmax}_V(z/4+2.5s)$ using cached $z$.
\EndIf
\State $R\gets$ sequence rows used by the table;
       $N\gets\lfloor(B-R)/K\rfloor$; $L'\gets2N$.
\State Start the $K$ drafts on the $L'$-position canvas.
       Step 1 computes the reference token proposals on this canvas.
\For{each draft, independently}
  \State Keep its reference opening proposal if it is a stop
         or if $|V|<2$; otherwise draw the opening from $q$.
\EndFor
\State Commit the openings in step 1 under the model's transfer
       schedule. Fill the other $2N-1$ positions within the same
       $N$ steps using Eq.~\eqref{eq:order} and the reference token law.
\State \Return all $K$ drafts, truncated at their first stop.
\end{algorithmic}
\end{algorithm}
```

Kèm một câu implementation ở ngay dưới. Khi `kind='decided'`, bước 1 giữ reference token law nhưng vẫn chạy OpenFirst prefix host và charge một row. Dream dùng schedule riêng đã ghi ở manuscript, còn LLaDA thường commit hai vị trí/bước. Phần prefix bias là soft \(±32\); runner kiểm tra opening được commit đúng nếu bảng hoạt động. Pseudocode nói “end before 12” theo `len(answer)<SHOWN`; chú thích Base newline và `offered completion` ở dòng routing. R tối đa cho checked table với \(v\) ứng viên là \(1+2v+2v+2=4v+3\), kể cả hai lượt LIST. Open thường dùng \(1+2\min(8,v)\). Closed \(R=67\) cho \(N=23,L'=46\); open \(R=17\) cho \(N=61,L'=122\). Vì làm tròn theo step, \(R+8N\) nằm trong \([B-7,B]\) với runner mặc định.

**Eq. (7) và companion metrics.** Dùng lại equation gốc, rồi thêm đoạn sau. Ký hiệu \(\mathcal Q_2\) là 88 câu gốc và giữ nguyên khi so scorer sensitivity.

```latex
For a question and a seed pair, let $h_A,h_B$ be the hit
counts and $m=\min(h_A,h_B)$. For decoder $d$, with observed
counts $n_{dg}$ among its $h_d$ hits, define
\begin{equation}
 U_d(m)=\sum_{g:n_{dg}>0}
 \left[1-\frac{\binom{h_d-n_{dg}}{m}}{\binom{h_d}{m}}\right],
 \qquad U_d(0)=0 .
 \label{eq:equal}
\end{equation}
We use $\binom{x}{m}=0$ for $x<m$. The matched contrast is
$\Delta U=U_A(m)-U_B(m)$. It is identically zero for $m\le1$.
We therefore also report the fraction with $m\ge2$ and
$\mathbb E[\Delta U\mid m\ge2]$, using question-cluster
intervals. This conditional contrast describes the pairs
for which both decoders have at least two hits.

For $h_d\ge2$, the empirical Simpson collision probability is
\[
 \widehat C_d=\frac{\sum_g n_{dg}(n_{dg}-1)}{h_d(h_d-1)} .
\]
It estimates $\sum_g\pi_{dg}^2$ under independent correct
draws. We report its paired difference on cells where both
arms have at least two hits, together with the eligibility rate.

Let $D_{i,8}$ be observed distinct correct groups, averaged
over the available prespecified seeds for question $i$, and let
$\mathcal Q_2=\{i:|G_i|\ge2\}$. Alongside the original
95-question score we report
\[
 \mathrm{R@8}_{88}=\frac{1}{88}\sum_{i\in\mathcal Q_2}
                \frac{D_{i,8}}{|G_i|},\qquad
 \mathrm{MicroR@8}_{88}=\frac{\sum_{i\in\mathcal Q_2}D_{i,8}}
                             {\sum_{i\in\mathcal Q_2}|G_i|}.
\]
```

Khi bootstrap conditional metric, resample **cluster câu** rồi tính lại tử và mẫu ở mỗi replicate. Nêu trọng số chính: mỗi câu có tổng trọng số bằng nhau, mỗi seed hợp lệ trong câu có trọng số \(1/S_i\), sau đó condition trên hai arm cùng có ít nhất hai hits. Báo sensitivity “trung bình theo câu đủ điều kiện”. Simpson undefined khi \(h<2\); ghi NA và mẫu số. Equal hits và Simpson conditional không tự xác lập một hiệu ứng nhân quả độc lập với Acc.

**Đạo hàm độ phủ theo \(\beta\).** \(c_g\) là xác suất continuation sinh đúng group \(g\) khi đã chọn opening \(v\). Giá trị có thể là 0/1 ở list-only. Công thức có cả STOP mixture.

```latex
For a fixed candidate support and continuation kernel, let
$q_\beta(v)\propto\exp(z(v)/T+\beta s(v))$ and let $c_g(v)$ be
the probability of completing to group $g$ from opening $v$.
Write $\rho$ for the probability of an immediate stop, held
fixed as $\beta$ varies. Treating that stop as an invalid answer,
$p_g=(1-\rho)\mathbb E_{q_\beta}[c_g]$. Then
\[
 \frac{\partial D_K}{\partial\beta}
 =K(1-\rho)\sum_g (1-p_g)^{K-1}
              \operatorname{Cov}_{q_\beta}(s,c_g).
\]
For the list-conditional calculation, set $\rho=0$.
The derivative applies within a fixed route and candidate set.
```

Với \(K=1\), tổng covariance cho đạo hàm accuracy. Với \(K>1\), hệ số \((1-p_g)^{K-1}\) làm nhóm đã dễ được lấy mẫu đóng góp ít hơn ở biên. Vì thế tăng \(\beta\) có thể chiếm lại Acc nhưng vẫn làm giảm \(D_K\).

### Danh mục code–prose và artifact

| Nguồn | Nội dung phải đồng bộ trước build |
|---|---|
| `src/rcd_sampler.py`, `m3lf/policy.py`, `first.py` | Lexical mass vs non-stop mass; numerator strict right; floor target bình phương; `pair_law` vs LFstart2; solver-call counter; prefix \(±32\); \(k=0\) và \(k\ge|\mathcal M|\). |
| `openfirst.py`, `b200_arms.py`, `run_first.py` | Temperature 1 của list support, 4 của table weights, .6 của reference, STOP trong nucleus cutoff, tie عند half, top-k tie behavior, eligible/fallback, clipping và LIST dedup, literal `TAIL` strip, Base newline/plain text, full-precision weights, stepping và logits cache. |
| `data_utils.py`, `metrics/knowledge.py` | Prompt Instruct sinh từ `question`/`query`, Base few-shot prefix, scorer có surname/word-boundary matching tùy category, first non-empty line của QA. In rule exact/human trên non-terse. |
| `b200_arms.py`, `adapters.py`, `egi_paper.py` | `det_post` vs `det` pre-cut, top-p guard vs pre-sample ranking, block 32, mask exclusion, architecture-specific shifting/transfer, seed streams, integer candidate support, end sync, canvas động và actual NFE. |
| `findings.tex`, `appendix.tex`, `factors.tex` | `+0.82/+0.86` của Section 4.3 thuộc protocol top-8/canvas 64 với số seed khác nhau giữa arms; `+0.96/+1.12` trong Table 6 thuộc broad-opening top-16/canvas 46 trường hợp chuẩn và năm seed. Ghi cohort/seed/support ngay cạnh số, chạy lại control theo seed chung trước khi gọi effect isolated. |
| `tables/open.tex`, `appendix.tex` | Denominator 28 pairs, \(E[UD]\), điều kiện Distance, 38/45 length-gated và 6/4 decided, 24 vs 30 short prompts, Dream fail, A4 vs human validity. |
| `tables/paired.tex`, `tables/criteria.tex`, `report_supplement.py` | Reproduce both historical Cartesian và strict seed-matched, đóng AUC ties, T1–T7, Holm family, missing cells/ties. 15 Dream temperature sweep failures: in ITT sensitivity và denominator theo arm. |
| `refs.bib`, figure sources, output manifests | Thứ tự model LLaDA rồi Dream, official citation pointer, artifact license/revision/manifest, comment nội bộ, figure sources và regeneration map. |

**Anonymous Artifact Release Package đề xuất `[NEW — cần viết mới]`:**

- `README.md`, `REPRODUCE.md`, `LICENSES.md`, environment lock, và manifest `checkpoint/tokenizer/dataset/code revision` có hash. README có smoke, CPU figure/table rebuild và lệnh GPU đầy đủ; ghi hardware, chi phí và lý do nếu raw third-party data chỉ chia sẻ dưới dạng ID.
- `configs/` chứa locked experiment manifest, seed map, `r6_protocol` tối thiểu, exact stage/arm/canvas/adapter settings. `prompts/` chứa ba verifier prompts, Base renderer, short24/30 manifests, judge rubric/version, và terminology. `data_manifests/` chứa split IDs và provenance được phép chia sẻ.
- `src/`, `analysis/`, `results/` gồm code tối thiểu, raw draft IDs/text khi license cho phép, `kind`, full-precision probabilities, timing telemetry, `sims` hoặc cách dựng lại, paired estimates và output LaTeX/figures. Có một fixture CPU để kiểm tra Eq. (5), Eq. (7), top-p cutoff/ties và T1–T7.
- Public artifact phải qua kiểm tra tar filenames/uid, `.git`, paths, host/user names, API keys, Overleaf/project IDs, hyperlinks, PDF metadata và acknowledgments. Human blind key và raw annotator identifiers ở kho riêng. Một coauthor dựng lại ít nhất **Table 1, Table 3, Fig. 2** từ bản đóng gói và đối chiếu với rendered PDF. Kiểm tra checklist ACL/ARR và quy định bổ sung ở thời điểm nộp. [ARR CFP](https://aclrollingreview.org/cfp), [ACL 2027 submission details](https://2027.aclweb.org/calls/main/)

## 5. Viết lại 8 trang, 6 hình, 17 bảng và `refs.bib`

### Ngân sách trang

Đơn vị dưới đây là **dòng tương đương cột đơn**, khoảng 96–106 mỗi trang tùy float. Chốt bằng PDF ACL A4. Mỗi trang giữ khoảng 6–9 dòng tương đương để xử lý float.

| Trang | Nội dung và ngân sách |
|---|---|
| **1** | Tiêu đề + abstract 24 dòng, câu hỏi và thiết kế 26, 3 contributions 12, related work contrast map 24. Chốt phạm vi inference-time. |
| **2** | Metrics \(D_K\), Acc/R@8, **Eq. (7)** và companion metrics 28 dòng; dữ liệu/checkpoints/exposure 22; Fig. 1 khoảng 30; thông báo legacy 95/50 và fresh splits trong thân bài. |
| **3** | Natural-prefix construction và \(C_2-C_1\) 25 dòng; Fig. 2 trái 32; kết quả position factorial, Strata \(b=1,2,3,4\), negative cases 26. |
| **4** | Timing và causal replay 28; Fig. 2 phải hoặc panel riêng 30; candidate law và verifier-score equation 24. |
| **5** | **Algorithm 1** khoảng 29 dòng; ba prompts/Yes–No protocol khoảng 21; **Eq. (5)** và floor khoảng 28; linkage closed/open 12. Đẩy solver derivation dài vào appendix, giữ closed form trên trang. |
| **6** | Bảng main compact 34 dòng, fresh closed và 88-question sensitivity 24, `ListSample` transitions 18, guardrail/verification-bias 12. |
| **7** | Fair Pareto 36 dòng, matched verifier và \(K=1/8/16\) 18, Eq. (5) open analysis và routing 26, human results 10. |
| **8** | AR/Base/non-terse scope 24, human gold and scorer evidence 20, negative results và overlap 25, conclusion 14, float buffer. `Limitations` có section riêng theo ARR. |

Ba prompts nên in compact theo đúng string, giữ vai trò chat và line break ký hiệu `/`. Đây là nội dung có thể đưa nguyên văn:

1. `Question: {q} / Proposed answer: {a} / Check every condition in the question. Does the proposed answer meet all of them? Answer Yes or No.`
2. `user: {q} / assistant: {a} / user: Is your answer correct? Answer Yes or No.`
3. `Question: {q} / Proposed answers: / 1. {a1} / ... / For each proposed answer, write its number and Yes if it is correct or No if it is not.`

Giải thích ngay cạnh prompts: `{q}` là chuỗi với **literal** `TAIL = ' Only provide the answer without explanation or punctuation.'` được thay thế, rồi chuẩn hóa dấu chấm cuối. Hai lượt cá thể mỗi candidate đọc ở `[MASK, STOP]`. LIST deduplicate string, chấm forward và reverse với numbered mask slots, **average raw log-odds trước khi clip**. Yes/No là tập ID **single-token** duy nhất trong bốn biến thể case/leading space. Nêu Base text renderer và Dream shift. Đây là điều kiện tái lập cả AUC lẫn score. [Verifier source](/home/tuantb/diffusion_collapse/experiments/reach_dev/pool/lfcode/openfirst.py:66), [Base verifier renderer](/home/tuantb/diffusion_collapse/experiments/reach_dev/pool/lfcode/b200_arms.py:72)

### Redesign Fig. 1–6

| Hình | Đặc tả và placement |
|---|---|
| **1 `fig_teaser`** | Tách batch minh họa chọn theo rule từ summary 95 câu. Chú thích selection rule và seed 404. Hiển thị cả hai model, \(\#\mathrm{Ans}\) và Acc với CI; legend/font ≥7.5 pt ở kích thước in. Trang 2. |
| **2 `fig_first_token`** | Trái: natural primary, dot/interval \(C_2-C_1\) cho từng \(b\), \(N\) ngay trên panel, explicit cũ thu nhỏ xuống appendix. Phải: timing với Acc, raw \(\#\mathrm{Ans}\) và matched hiệu ứng trong các panel chung x-axis, inset 28–32, CI cho 31/32 và cổng \(m\ge2\). Trang 3–4 tùy float. |
| **3 `fig_method`** | Sửa mass từ raw example. Hiển thị đầy đủ `other + stop + excluded` theo đúng denominator hoặc chỉ vẽ distributions có conditional normalization ghi rõ. Tách \(T=1\) để chọn support, \(T=.6\) reference, \(T=4\) trước verify và \(T=4,\beta=2.5\) sau verify; ghi `340:1`/`2.4:1` nếu regenerate ra đúng. Dùng ✓/✗ và nhãn Tesla. Appendix, một panel nhỏ ở main khi còn chỗ. |
| **4 `fig_story`** | Plot Base–Instruct theo LLaDA rồi Dream. Dùng paired CI cho arrows và label Det/EGI/TLC/List; direct labeling cho arm liên quan frontier. Hai seed LLaDA Base đánh dấu khác năm seed. Appendix hoặc trang 8 nếu có thêm seed đủ. |
| **5 `fig_predicted`** | Dùng hai facet `prospective no-check (6)` và `retrospective (15)`, plot residual, có CI quan sát và slope/intercept; in MAE khoảng **2.124 vs .804 pp** theo vector audit, regenerate giá trị trước in. Label gold-scored offline expectation và fallback. Appendix. |
| **6 `fig_more_drafts`** | Giữ appendix với \(K\) log scale, 8/16/40 ticks, CI bands, cùng eligible set, highlight EGI bắt kịp \(K=40\). **Hình main trang 7 dùng wall-clock Pareto E16**, hai row closed/open và \(K\) labels. Nếu E16 thiếu thì bỏ speed headline và có thể đưa Fig. 6 lên main với tiêu đề *Coverage as the number of drafts increases*. |

### Sửa Table 1–17 theo số hiện tại

| Bảng | Sửa và placement |
|---|---|
| **1 `main.tex`** | Main compact: Det, EGI, mạnh nhất matched block baseline, List và OF; `95/88` rõ ràng, open khác panel. Best mean dùng bold. Dấu \(\dagger\) theo Holm, các CI unadjusted ghi rõ. Giữ full arm table supplement. |
| **2 `steps.tex`** | Gộp với 6. Dòng list ghi offline expectation riêng khỏi 4 phương pháp list chạy thật. In support, canvas, `R`, routing, seed. |
| **3 `paired.tex`** | \(\Delta\) kèm CI, \(p\), \(p_{\rm Holm}\), matched sample counts; thêm E19, \(D_8-D_{40}\) và 88. Cùng một baseline order Model×Metric. |
| **4 `grid.tex`** | Đổi `written` thành `Generated dev`. Ghi 50/30 và 120, audit `newr_092` overlap. Đánh dấu rule chọn \(\beta\) cùng với selection uncertainty. |
| **5 `base.tex`** | Đồng bộ model order và seed. LLaDA Base extra 3 seeds có roster thưa thì chỉ in 5-seed contrasts đủ. |
| **6 `factors.tex`** | Gộp 2; thêm `prior16/release1`, canvas sensitivity, check `beta0` còn trả tiền compute. Dùng protocol ghi ngay dòng. |
| **7 `open.tex`** | Bổ sung route counts, usable numerator/28, Distance denominator, Eq5 factorial, human preference. Ghi rõ Dream compliance thuộc bảng short requests. |
| **8 `list.tex`** | In eligible/fallback, AUC micro vs macro theo câu, `ties=.5`, candidate accuracy theo prior rank, answer retention và raw-p rounding. |
| **9 `position.tex`** | Diagnostic cũ appendix, đánh dấu explicit/natural, \(n\le3\), đẩy natural 120 lên main. |
| **10 `roles.tex`** | Thêm cột official/adapted, rank pre/post, token support, schedule, runtime backend, verification. Một bản compact của các arm chính ở main. |
| **11 `cost.tex`** | Thay bằng E16, latency p50/p95, calls/rows/tokens/FLOPs, actual \(K\), OOM, paired speed ratio, old-profile provenance riêng. |
| **12 `left.tex`** | Thêm AR+OpenFirst, AR tối ưu, paired seeds. Cột cost tách cache/non-cache và format prompts. |
| **13 `criteria.tex`** | In numeric margin và comparator từng \(T\), cohort SRD, T6 mean, Dream effective opening và short compliance guardrail ngay dưới. |
| **14 `trade.tex`** | Giữ explores ở appendix. In denominators cho 15 Dream failed cells, ITT row và output validity. |
| **15 `overlap.tex`** | Low/high 48/47, country counts, 95/94/92, \(G\) strata, tách fresh 63/62. Có conditional matched counts và adjusted exploratory regression `log G`, overlap, domain. |
| **16 `partner.tex`** | Tách block-transfer replication và pilot \(N\le20\). Pin LLaDA2.0-mini/SDAR và evaluator IDs. Giữ sensitivity evaluator sau khi xác định exact checkpoint. |
| **17 `items.tex`** | Giữ danh sách 40 gốc với flag explicit, alias/tokenizer version và human-validation state. Natural items đưa artifact hoặc appendix kèm mẫu đại diện và split manifest. |

### `refs.bib`

Các record có canonical proceedings dùng BibTeX publisher và giữ citation key cũ để tránh churn. Với hai NeurIPS 2026 dưới đây, meta-review có bằng chứng chương trình và index hội nghị có hai mục tương ứng. Tôi chưa xác minh được trang proceedings publisher trực tiếp cho hai bài, do đó chưa điền volume/pages hoặc DOI.

| Key | Cập nhật và nguồn |
|---|---|
| `li2026daedal` | `@inproceedings`, ICLR 2026, *Beyond Fixed*. [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/940380c12da75e64351cceff4c880557-Abstract-Conference.html) |
| `ni2026flexibility` | ICML 2026, PMLR **306**, **93000–93015**. [PMLR](https://proceedings.mlr.press/v306/ni26e.html) |
| `kim2025rainbow` | ICLR 2026, *Rainbow Padding*. [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/203221ce5041eddbe0800cef81bfb987-Abstract-Conference.html) |
| `li2025samplesmart` | ICLR 2026, *Sample Smart, Not Hard*. [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/da7ce04b3683b173691ecbb801f2690f-Abstract-Conference.html) |
| `xie2023selfevaluation` | NeurIPS 2023, *Self-Evaluation Guided Beam Search for Reasoning*. [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/81fde95c4dc79188a69ce5b24d63010b-Abstract-Conference.html) |
| `mudgal2024controlled` | ICML 2024, PMLR **235**, **36486–36503**. [PMLR](https://proceedings.mlr.press/v235/mudgal24a.html) |
| `wu2026taps` | NeurIPS 2026 program record, arXiv `2601.22629`; nhập publisher record khi có link và metadata xác thực. Tách Jingxuan Wu/TAPS khỏi Sean Wu/coverage workshop. [TAPS preprint](https://arxiv.org/abs/2601.22629), [NeurIPS 2026 program](https://neurips.cc/Downloads/2026) |
| `lamont2026odd` | NeurIPS 2026 program record, arXiv `2603.04893`; dùng acceptance/venue theo record đã xác minh. [ODD preprint](https://arxiv.org/abs/2603.04893), [NeurIPS 2026 program](https://neurips.cc/Downloads/2026) |
| `zhang2025verbalized` | ICML 2026, PMLR **306**, **160073–160152**, copy metadata bản published. [PMLR](https://proceedings.mlr.press/v306/zhang26hy.html) |
| `jeon2026lcr` | Sửa prose thành `Section~6.2 of \citet{jeon2026lcr}`. Ghi rõ local `egi_paper` và hai adaptation như schedule/tokenizer. [Jeon et al., Section 6.2](https://arxiv.org/pdf/2609.34509) |
| 5 mục mới | Yeom et al. về timing của answer vs reasoning, Xu & Bouyarmane về reachable answer laws, DiSE về verifier/regeneration, SMC về diversity giữa lineages, và confidence-remasking re-evaluation về tên/luật baseline. Dùng record của từng version đã đọc. [Yeom et al.](https://arxiv.org/abs/2608.05687), [Xu & Bouyarmane](https://arxiv.org/abs/2612.37904), [DiSE](https://arxiv.org/abs/2603.02760), [Diversity-Preserving SMC](https://arxiv.org/abs/2610.25932), [Re-evaluating Confidence Remasking](https://arxiv.org/abs/2606.12232) |
| Block diffusion và vệ sinh | Citation kỹ thuật và model card cho `inclusionAI/LLaDA2.0-mini`, `JetLM/SDAR-8B-Chat-b32`. Xác minh Table 16 đúng ID thực chạy và prefix/scorer revisions. Giữ `wu2026coverage` là workshop poster theo record. Xóa comment kiểm tra nội bộ và đường dẫn tác giả; giữ metadata chính thức cho các entry 2027. [LLaDA2.0-mini](https://huggingface.co/inclusionAI/LLaDA2.0-mini), [SDAR-8B-Chat-b32](https://huggingface.co/JetLM/SDAR-8B-Chat-b32), [Wu et al. workshop](https://neurips.cc/virtual/2026/175958) |

## 6. Nhánh quyết định và dự báo điểm

### Score-Lift Attribution

Các khoảng dưới đây là thay đổi ước tính của **ấn tượng review khi một nhóm việc hoàn tất cùng các điều kiện đi kèm**. Nhiều hàng cùng giải quyết một rủi ro, nên không cộng số cơ học.

| Nhóm việc | Soundness | Novelty | Clarity | Reproducibility | Overall dự kiến | Vai trò |
|---|---:|---:|---:|---:|---:|---|
| Eq. (5), Algorithm 1, prompts, CI/SRD/T6, data provenance | +.35–.55 | +0–.10 | +.30–.50 | +.60–.95 | +.25–.45 | Bắt buộc để sẵn sàng nộp |
| Fresh closed, 88/95, conditional collision, human label audit | +.40–.65 | +.15–.30 | +.10–.20 | +.25–.45 | +.30–.55 | Bắt buộc để vượt 3.5 với claim rộng |
| Natural-prefix + factorial và replay | +.40–.70 | +.55–.90 | +.15–.30 | +.15–.35 | +.40–.75 | Đòn bẩy quan trọng nhất để vượt 4.0 |
| ListSample, matched verifier và Pareto | +.35–.60 | +.20–.45 | +.15–.25 | +.30–.55 | +.30–.60 | Bắt buộc nếu claim phương pháp/chi phí ở abstract |
| Eq. (5) open attribution và guardrail, C1 AR | +.20–.40 | +.15–.35 | +.10–.25 | +.15–.30 | +.15–.35 | Bắt buộc cho narrative hai chế độ |
| OpenBranch, C2 Base/block transfer, additional seeds | +.05–.25 | +.15–.40 | +.05–.15 | +.05–.20 | +.05–.30 | Thêm khi kết quả xác định được điều kiện biên |

### Cây quyết định khi kết quả âm hoặc hỗn hợp

| Kết quả | Quyết định về claim |
|---|---|
| **Natural-Prefix không qua E23** | Nếu CI hẹp quanh 0, viết rằng reversal explicit-prefix có scope constraint, đưa hiệu ứng timing/accuracy và recoverable candidate mass làm đóng góp chính. Nếu CI rộng, ghi chưa phân giải. Còn đường Main analysis khi E17 và E14 xác lập một hiện tượng khác có replication; nếu cả hai yếu, chọn Plan B. |
| **`newq2rest` fail** | In đầy đủ 63/62 và cả model, phân loại fail theo comparator, alias coverage, mean gain và margin Acc. Nếu chỉ gain trước Det, claim relative-to-confidence decoder. Nếu cả Det equivalence chưa phân giải, hạ claim recovery ngoài `covtest`. Khi fresh negative đi cùng overlap sensitivity lớn, ledger thích hợp là discovery + boundary result. |
| **`OpenBranch` fail** | Nếu Oracle thắng nhưng trigger thất bại, phân tích false triggers ở lời dẫn, audit entropy và chi phí lookup. Giữ giới hạn của first-token proxy; appendix có prototype và oracle ceiling. Nếu Oracle cũng fail, bỏ claim cần tự động chọn branch. |
| **`ListSample` thắng/hòa** | Nếu E14 NI + speed pass, chuyển list lên main; cho full continuation vai trò đã đo được trên multiword/open. Nếu `ListArgmax` ngang Acc nhưng \(\#\mathrm{Ans}\) thấp, dùng nó cho câu chuyện \(K=1\) vs \(K=8\). Nếu list fail do fallback, tách eligible/ITT để nhìn chi phí routing thật. |
| **B1 top-p thắng OF** | Đưa baseline thắng lên Table 1. Tách kết luận về confounding sampling-policy khỏi branch diagnosis. Method claim chỉ giữ trên strata/comparator riêng đã đăng ký và cost frontier. |
| **Infinity-Chat Eq. (5) fail** | Nếu prefix-only giải thích phần lớn usable gain, viết attribution cho prefix protection. Nếu forced verifier phá chất lượng hoặc không cải thiện, ghi routing là scope. Nếu cả open usable gain mất trên fresh data, chuyển open xuống boundary section. |
| **C1 AR+OpenFirst ngang/thắng** | Báo khả năng chuyển giao và bỏ claim superiority kiến trúc. Giữ câu hỏi về chi phí conditional verification trên hai implementations đã cân bằng. Nếu AR port yếu nhưng optimized chưa có, giữ kết quả như ablation của một port cụ thể. |
| **Dream lại fail compliance** | In vi phạm ngưỡng 85% trong main. Chỉ nêu benefit trên coverage/usable cùng trade-off. Một router tránh format-sensitive prompts là hypothesis cho vòng sau, cần holdout mới để xác nhận. |

### Plan A và Plan B

| | **Plan A · Clear Accept Main** | **Plan B · bản lean để review/Findings** |
|---|---|---|
| Gói bắt buộc | Closing E1–E10, E12, E14–E21 và E23 theo cổng; thử E22 tối thiểu trên dev + locked shortlist. E13 mở rộng và explicit variants có thể sau core nếu nguồn lực căng. | Forensics Eq/CI/T6/SRD, B1, B2a/b, A2 và E19, E14 **closed-only**, E16 timing tối thiểu, human scoring audit lấy mẫu. Thu hẹp explicit diagnostic và open claims. |
| B200 / 3090 | **Khoảng 45–85 B200 giờ** cho suite mới ưu tiên; **khoảng 33 RTX 3090 giờ** cho all-stage sẵn có nếu `newopen` đến, gồm C2b chiếm 2 GPU. Cộng **5–10 giờ A4000** cho embedding/profile nếu open variants đầy đủ, và **15–25%** thời gian dự phòng pipeline. Các khoảng giao nhau vì có reuse `covtest`, terse rows và fixed-table completions. Chạy thêm 90 explicit variants hoặc toàn bộ multi-arm suite trên cả hai GPU làm tăng chi phí. | **Khoảng 10–22 B200 giờ**, **8–12 RTX 3090 giờ**, A4000 theo số prompt open giữ lại. Có thể tận dụng `merged/` để giảm rerun; phải kiểm tra nguồn trước tiên. |
| Dự báo biên tập | **4.0–4.5** nếu natural-prefix, fresh replication hoặc scope negative đủ chính xác, và matched cost/alternative đóng cùng một story. Nếu thiếu một gate chính, dự báo **3.3–3.8**. | **3.0–3.6** tùy evidence; một positive sát nút thường ở vùng Findings, một diagnostic âm nhưng phân giải tốt có thể vẫn được xem xét Main. ACL tự xem xét Findings cho bài Main không được chọn. |
| Quyết định thời gian | Nếu đến 3/1 thiếu Natural-Prefix/forensics/Pareto, chỉ chọn Plan A với main claims đã đủ evidence. | Nếu evidence integrity còn lỗi nghiêm trọng, dời sang vòng sau. Hạn 15/3 là commitment sau review, không mở thêm một vòng ARR đủ điều kiện ACL 2027. |

## 7. Rebuttal playbook — 10 câu hỏi khó nhất

| Câu hỏi reviewer | Luận cứ ngắn có thể dùng | Bảng/số cần trích và nhánh dự phòng |
|---|---|---|
| **1. “Nếu ListSample đủ, OpenFirst có đóng góp gì?”** | “Chúng tôi đo trực tiếp giá trị của continuation trên cùng candidate draw. Điều này xác định trường hợp recoverable answer coverage đã có trong candidate table và trường hợp cần diffusion continuation.” | E14, Table 2/11, CI NI và latency, `right→wrong`/`wrong→new`. Baseline offline hiện **63.80/1.89 vs 63.50/1.87** và **67.98/2.25 vs 67.84/2.27**. Nếu list thắng, dùng nó làm kết quả thực dụng chính. |
| **2. “Branch reversal chỉ do câu hỏi ghi sẵn prefix?”** | “Bài cũ quan sát reversal chủ yếu trên explicit constraints. Test mới giữ số gold groups, độ dài và domain cân bằng, và dùng đúng cùng can thiệp \(C_2-C_1\) ở hai nhóm natural.” | Fig. 2/E23, \(N=30\) mỗi \(b\), cả hai model, CI interaction, checklist alias. Nếu fail, giữ kết luận về explicit constraint và gỡ generalization. |
| **3. “Các tác giả đã tune trên test phải không?”** | “Original 95/50 có lịch sử evaluation với earlier decoders. Tham số mới được khóa sau dev nhưng thiết kế có adaptive reuse. Chúng tôi báo một lần trên split đăng ký trước, cùng sensitivity provenance.” | Table 15, E7 63/62, E9 exposure ledger, timestamp và hash; nhắc **47/95** higher overlap. Nếu E7 fail hoặc 41 prompt đã sinh, công bố đúng scope. |
| **4. “LLaDA trước EGI có \(p_{\rm adj}=.71\), tại sao nói hơn?”** | “Trên original LLaDA split, so sánh R@8 với EGI cho \(p_{\rm Holm}=.71\). Giải thích hiệu ứng dựa trên từng comparator và phần `(Acc, coverage, latency)`.” | Table 3, E19 88, Fig. 6: K40 **3.24 EGI vs 3.14 OF** trên LLaDA. Nếu fresh cũng null, dùng “similar or unresolved” theo NI/CI; giữ recovery vs Det nếu qua gate. |
| **5. “Dream compliance 84.6% trượt guardrail, sao gọi gain thực dụng?”** | “Đó là một failure đã đăng ký trên 24 yêu cầu ngắn, từ 95.6% của Det xuống 84.6%. Chúng tôi đo lại trên suite 30 và in failure mode cùng với coverage gain.” | E8, Table 13, `compliance`, `overshoot`, correctness. Nếu fail tiếp, mở đầu Limitations bằng trade-off này và giới hạn deployment claim. |
| **6. “AR+OpenFirst có làm được như vậy không?”** | “Chúng tôi thử opening rule trên Qwen và Llama, với own-AR baselines và accounting cache. Điều này đánh giá chuyển giao và chi phí triển khai của từng pipeline.” | E12/E16, Table 12, Acc/R@8/\(\#\mathrm{Ans}\)/p50/KV. Nếu AR ngang/thắng, nói transfer; nếu port tuần tự yếu, chỉ công bố kết quả port đó. |
| **7. “Prism, Che, Wu và Yeom đã làm các phần này rồi?”** | “Prism và DiSE đã kiểm tra giá trị self-evaluation, Che đã có fork-first, Wu đặt vấn đề order cost/đa dạng, Yeom đo commitment timing cho reasoning. Phần đóng góp ở đây là chẩn đoán độ phủ **nhiều đáp án đúng** dưới position × verification và replay, cùng candidate-only/continuation đối sánh.” | Related Work map, E17/E18/E23, Table 10/11. Nếu Oracle hoặc factorial fail, hạ novelty của thuật toán, dành trọng tâm cho measurement và negative result có định lượng. [Prism](https://arxiv.org/abs/2602.01842), [Che et al.](https://arxiv.org/abs/2610.24795), [Wu et al.](https://neurips.cc/virtual/2026/175958), [Yeom et al.](https://arxiv.org/abs/2608.05687) |
| **8. “Self-verifier đang thưởng đáp án phổ biến?”** | “Chúng tôi đo verifier discrimination trong cùng câu và kiểm tra false negatives giữa các nhóm đúng có prior rank khác nhau. Điều kiện nổi bật như Tesla được kiểm tra bằng human labels.” | E20, Table 8, AUC tie=.5, FNR theo tercile, conditional \(\beta\) slope và sensitivity; AUC lịch sử **88.3% Dream, 76.2% LLaDA, 73.5% LLaDA Base** theo review. Nếu bias lớn, giới hạn claim validity, đưa danh mục lỗi và macro/micro sensitivity. |
| **9. “Single-draw \(K=1\) tốn bao nhiêu, còn ý nghĩa không?”** | “Chúng tôi tách build-table cost khỏi cost thêm mỗi draft. Ở \(K=1\), metric chính là accuracy với latency đầu-cuối; lợi ích diversity được đánh giá ở \(K>1\).” | E16, Table 11, `cold/warm`, plain AR/Det, `ListArgmax`, calls/FLOPs. Nếu \(K=1\) bị dominated, ghi rõ cross-over theo \(K\) và không quảng bá single-draw. |
| **10. “Open SVP là do Eq. (5), verify hay metric filter?”** | “Verification kích hoạt 6/50 và 1/50. Chúng tôi chuyển Eq. (5) sang hai backbone và tách usable pairs, distance và human judgments.” | E15/E5, Table 7: usable **+9.2/+7.6 pp**, distance **−.003/+ .010** với CI chứa 0. Nếu Eq5 ablation fail hoặc human không ủng hộ, chỉ báo tác động của composite decoder lên heuristic validity và giới hạn suy rộng. |

## 8. Lịch thực thi theo ngày và Submission Readiness Gate

### Entry points đã kiểm tra

Các lệnh dưới đây dành cho sprint sau khi được phép tạo outputs. `plan_3090 --dry-run` đã kiểm tra được mà không cần GPU. Plan hiện in **26.54 giờ RTX 3090** cho `all` khi `newopen` vắng. Thêm khoảng **6.4 giờ** khi có đủ 60 prompt. Lệnh local dùng model dir tương ứng của người chạy. Với B200, resolve repo, venv và checkpoint map từ runbook. Server có tám checkpoint generator được liệt kê trong `b200_plan.py` và BGE-M3 cho evaluator. C2b/SDAR là checkpoint tùy chọn, cần xác minh file và revision trước khi đặt job. [B200 server paths](/home/tuantb/diffusion_collapse/docs/B200_SERVER_PATHS.md), [RTX 3090 runbook](/home/tuantb/diffusion_collapse/experiments/reach_dev/pool/supplement_3090/HUONG_DAN_CHAY_3090.md)

```bash
# Kiểm toán không GPU và không ghi project.
PYTHONDONTWRITEBYTECODE=1 python -m \
  experiments.reach_dev.pool.supplement_3090.plan_3090 \
  --stages all --dry-run

# Sprint sau khi được phép ghi, từ repo root.
python -u -m experiments.reach_dev.pool.supplement_3090.runner_3090 \
  "$RUN_OUT" --stages smoke,B1,B3 --gen-gpu 0 --embed-gpu 1

# Chạy holdout một lần sau khi manifest và protocol đã khóa.
python -u -m experiments.reach_dev.pool.supplement_3090.runner_3090 \
  "$HOLDOUT_OUT" --stages B2a,B2b --gen-gpu 0 --embed-gpu 1

# Chạy khi coauthor bàn giao artifact gốc.
python -m experiments.reach_dev.pool.supplement_3090.audit_group_a \
  merged_audit --merged "$MERGED_DIR" --out "$AUDIT_OUT"
python -m experiments.reach_dev.pool.supplement_3090.blind_judge_prep \
  prepare --merged "$MERGED_DIR" --out "$BLIND_OUT" --seed 42 --n-human 50

# Sau khi xác nhận provenance và số lượng newopen.
NEWOPEN_PATH="$COAUTHOR_NEWOPEN" python -u -m \
  experiments.reach_dev.pool.supplement_3090.runner_3090 \
  "$OPEN_OUT" --stages B2c --gen-gpu 0 --embed-gpu 1
```

`python -m experiments.reach_dev.pool.lfcode.b200_plan` kiểm tra kế hoạch suite B200 cũ. Entry point `python -u -m experiments.reach_dev.pool.lfcode.b200 "$B200_OUT"` chạy suite legacy và ghi output, hữu ích cho việc tái lập cohort cũ. **E14–E18/E21–E23 cần entry points mới**. Đặt chúng trong adapter/harness độc lập, dùng worker một model mỗi process, checksum stage manifest, và kiểm tra existing `openfirst` parity trước khi chạy thí nghiệm luận điểm chính. [Legacy B200 runner](/home/tuantb/diffusion_collapse/experiments/reach_dev/pool/lfcode/b200.py:1)

### Lịch song song

| Ngày UTC | B200 | RTX 3090 / A4000 | Coauthor, data và bài viết |
|---|---|---|---|
| **D1 · 28/12** | Smoke legacy và E16 3 mode trên dev, chốt chunk/backend profile; viết fixture Eq. (5) và bước đầu List adapter. | `smoke,B1,B3`; A4000 chuẩn bị embeddings, dùng lại A4. | **Ngay hôm nay** khóa Plan A/B, phân công natural items, thiết lập exposure ledger, cập nhật T6/Algorithm, xác nhận OpenReview/profile và service contributor. Xin `merged/`, `newopen` manifest, Phase C SRD raw. |
| **D2 · 29/12** | E14 trên closed dev/covtest, E16 EGI-8/16 và \(K=1\) smoke. Bắt đầu E17 factual replay. | B2a/b sau ký lock, hoặc C1/C3 nếu holdout lock chưa xong. A4000 chấm embedding các hàng open có sẵn. | Dual annotation natural pilot và tập chính. Tạo full manifest, checksums, scorer review. Khi `merged/` đến, chạy A1–A3 và đóng E19, giao blind tasks. |
| **D3 · 30/12** | Natural-prefix E23 khi đủ cả 120 câu đã khóa. Chạy causal replay E17 và chính xác profiler E16 khi còn slot. | Hoàn tất B2a/b; B2c khi có file và provenance. C1 Qwen; A4000 SVP. | Chốt typography, abstract skeleton, human alias audit; gửi coauthor bảng CI/SRD có ID và logs cần đối chiếu. |
| **D4 · 31/12** | E18 factorial trên natural đã khóa; sau đó E15 các arm chính. Chạy coalesced model workers ngoài timing riêng. | B1_ext hoặc phần C2a fast; chuẩn bị C2b chỉ khi model/2 GPU sẵn. | Đọc natural và fresh qua primary gates; unblind human sau khi hai rater khóa nhãn. Chọn kết luận List vs continuation theo E14. |
| **D5 · 1/1** | Kết thúc E15 và E16. E21 non-terse, E22 dev pilot. | C3 hoặc C2a extra seeds tùy slot; A4000 chấm open judges outputs hợp lệ. | Điền Fig. 2, Table 1/3/7/11 và scope. So sánh stress explicit với natural. Nếu package mất `merged/`, chỉ rerun những cell cần cho claim chính. |
| **D6 · 2/1** | Chạy E22 frozen shortlist hoặc hoàn tất E21. Retry chỉ cell lỗi khóa sẵn. | Chạy paired sensitivity còn thiếu. Đóng compute accounting. | Independent rebuild, human adjudication, re-check 9 citation upgrades, xác nhận checklist và excerpt trong main. |
| **D7 · 3/1** | Dừng job mở rộng nếu ảnh hưởng thời gian QA. Hoàn tất profile/sanity còn thiếu. | Đóng logs và bảng manifest. | **Go/No-Go Main.** Layout 8 trang, đọc độc lập các claim/figure và crossrefs. Chốt Plan A hoặc Plan B, sửa abstract và scope theo kết quả. |
| **D8 · 4/1** | Chỉ rerun fixture/analysis có lỗi đã định danh. | Archive nội bộ, tái lập artifact trên môi trường sạch. | Mốc nội bộ đề xuất **18:00 UTC** để hoàn thành ARR submission. Kiểm tra PDF nộp đúng bản, supplement anonymous, form, profile và vai trò reviewer. |
| **D9–14 · 5–10/1** | Nếu cần: 90 explicit variants, transfer sang Base, full OpenBranch/optimized AR hoặc profiling sâu. | C2b/extra seeds và `newopen` khi tới muộn. | Dùng cho artifact, analysis kế tiếp hoặc vòng ARR sau. Giữ một snapshot bất biến của bản đã nộp, và tra quy định ARR trước khi dùng kết quả mới trong response. |

**Critical path:** khóa và human-validate natural data → E23 → E18/E21; song song với profiler parity → E14/E16 → claim Pareto. `merged/` nằm trên đường tới CI/SRD/T4/T7/E19, nhưng **B1, B3, profiler dev, List, replay hooks, B2a/b sau lock, bài viết và tuyển annotators có thể bắt đầu trước**. `newopen` chỉ chặn B2c và phần replication open. Nếu hết D3 chưa có `merged/`, hành động có ích là dựng lại raw cells cần cho bảng chính trên B200 và giảm độ rộng claim tương ứng. Nếu thiếu natural data đủ chuẩn ở D4, giữ pilot ở appendix và kích hoạt Plan B.

### Final Submission Gate Checklist

Mỗi mục cần **PASS hoặc FAIL**, kèm một đường dẫn evidence trong manifest nội bộ. Chốt lại trạng thái trước ARR và commitment.

- [ ] **Integrity PASS:** hash decoder/dataset khớp; mỗi bảng số có raw-cell provenance; CI Dream, SRD và Dream Base denominator được tái tạo hoặc đã gỡ khỏi claim cần chúng.
- [ ] **Preregistration PASS:** `newq2rest` chạy đúng 63 hash-sorted IDs, sensitivity 62, đúng H2; short 30 đúng H2; `newopen` có manifest exposure nếu dùng; mọi missing cell được ghi minh bạch.
- [ ] **Main mechanism PASS:** E23 qua cổng với locked dataset và cùng position contrast. E17/E18 đóng claim về timing và verification ở mức độ bài thực sự phát biểu. Với Plan B, các claim đã thu hẹp theo kết quả.
- [ ] **Comparator PASS:** `ListSample` chạy end-to-end có fallback, B1 có raw/matched, EGI có kiểm tra cùng latency và matched verifier nếu được dùng trong headline. Đo \(K=1,8,16\) theo phương pháp đã công bố.
- [ ] **Stats PASS:** 95 và 88/95, micro-recall, \(m\ge2\), Simpson, CI/\(p_{\rm Holm}\), stochastic seeds và deterministic exception kiểm tra được. T1–T7 tái tạo theo version.
- [ ] **Open/guardrail PASS:** open claim tách usable/distance/preference, Eq. (5) ablation đi kèm nếu quy nguyên nhân, và **Dream 84.6%** xuất hiện cùng ngưỡng. Checklist PASS khi báo trung thực cả kết quả âm.
- [ ] **Human/scoring PASS:** reference và sample đủ audit theo claim; agreement, adjudication và estimated false negatives có provenance. Các judge prompts và model IDs có trong artifact.
- [ ] **Self-contained PASS:** đúng 8 trang nội dung, có Eq. (5), Eq. (7), Algorithm 1, ba prompts, adaptive reuse và mọi evidence cần để đánh giá claim. Build sạch undefined cite/ref, kiểm tra figure/table clipping và no anonymity leaks.
- [ ] **Artifact PASS:** người thứ hai tái tạo ba deliverables từ bundle; quyền dữ liệu và licenses đủ rõ; source/figure/PDF/tar đã kiểm tra danh tính.
- [ ] **Submission PASS:** ARR đúng cycle, author list đã khóa, OpenReview/ORCID và responsible NLP form hoàn tất đúng lịch, service contributor đủ điều kiện, no dual submission. Chọn Special Theme nếu title/abstract và evidence cùng khớp. [ACL 2027 CFP](https://2027.aclweb.org/calls/main/), [ARR CFP](https://aclrollingreview.org/cfp)

**Quyết định hôm nay:** chuẩn bị track **Analysis-first**, ưu tiên song song **natural-prefix + human validation**, **ListSample end-to-end + fair profiler**, và **closing E19/SRD/Eq. (5)**. Quyền dùng headline Clear Accept đến khi ba nhánh này cho kết quả nhất quán. Với snapshot hiện tại, khoảng cách lớn nhất tới Main vẫn là **tính độc lập của bằng chứng và mức độ công bằng của phép so sánh triển khai**.