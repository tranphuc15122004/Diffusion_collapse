## 1. Chẩn đoán xung đột giữa Bản 28/12 và Bản Codex CLI 29/12

**Phán quyết AC ngày 29/12/2026: phiên bản hiện tại ở mức 3.0–3.5/5.** Tôi sẽ bảo vệ bài ở mức 4.0 nếu nhóm xác nhận được cơ chế trên dữ liệu độc lập. Mức 4.5 đòi hỏi thêm một dự đoán cơ chế đủ mạnh để phân biệt các kiến trúc hoặc một can thiệp phi-oracle thực sự thành công.

Tôi đã đọc đủ tám nguồn yêu cầu, đối chiếu implementation, manuscript và log gốc, tái tạo **316/316 dòng `posthoc.csv`**, chạy synthetic tests của `branch_core.py` và thực hiện thêm các kiểm tra CPU trong bộ nhớ. Không sửa file, không chạy GPU. Các cặp số dưới đây theo thứ tự LLaDA/Dream.

| Hạng mục | Bản 28/12 | Bản 29/12 | Phán quyết |
|---|---|---|---|
| Research identity | Mechanistic analysis-first rất đúng | Bám sát failure thực tế hơn | Giữ định vị 28/12, dùng bằng chứng 29/12 |
| Branch localization | Quá tin vào \(\hat b\) | Phát hiện giới hạn của single-point estimator | Bỏ \(\hat b\) chính xác khỏi điều kiện sống còn |
| Backward suppression | Dự đoán mạnh, chưa được chứng minh | Có replay interaction thực sự | Hợp nhất thành một hypothesis có thể bác bỏ |
| Algorithm | Đơn giản nhưng thiếu cơ chế phục hồi accuracy | Deep-2 có căn cứ thực nghiệm tốt hơn | Đưa Deep-2 qua shoot-out, chưa phong làm phương pháp cuối |
| Evaluation | Quá nhiều dataset, model, gate | Thiếu kiểm định độc lập và audit scorer | Thu nhỏ ma trận, nâng chuẩn xác nhận |
| Statistical rigor | Có estimand đúng nhưng nhiều ngưỡng tùy ý | Post-hoc tốt nhưng dễ diễn giải quá mức | Đóng băng estimand, comparator và test family mới |

**Bốn sai lầm lớn của bản 28/12**

- **Đánh giá thấp manuscript hiện tại.** [tracing.tex:40–70](overleaf_paper/sections/tracing.tex#L40) đã có within-question shift, 201 cặp tự nhiên và common-schedule replay. Dựng lại toàn bộ `#3` từ đầu là lãng phí. Khoảng trống thật sự là independent replication và kiểm soát competing explanations.
- **Nhầm hypothesis với finding.** Global backward suppression, phase transition \(t^*\), rescue của \(N_{\mathrm{eff}}\) và phổ ba tầng đều chưa có bằng chứng trực tiếp đủ mạnh.
- **`UPGRADE-PROBE` có mâu thuẫn ngân sách.** Với \(K=8\), pilot \(m=8\) để lại zero evaluation drafts nếu tính pilot vào \(K\). Khi chỉ còn một vị trí prefix hợp lệ nhưng scheduler phải commit hai token, không thể đồng thời giữ nguyên \(k_t\), chặn mọi suffix và cam kết zero extra NFE mà không thiết kế lại lịch.
- **Một số forensic claims đã lỗi thời.** `experiments.tex` hiện ghi đúng 4.1/4.0 giây. `method.tex` hiện trình bày exponential reweighting, không tuyên bố Bayes posterior. Split overlap thực tế là **46 high/49 low**, không phải `Clean-48/Overlap-47`.

**Ba vấn đề tôi xác minh thêm ở bản 29/12**

1. **Có bug trong chính `posthoc.csv`.** [audit_saved_runs.py:166–178](docs/acl2027_theme_review_2026-12-29/audit_saved_runs.py#L166) hard-code stop IDs của LLaDA cho cả Dream. Dream thực sự dùng `151643,151645` theo [run_open_dream.py](experiments/reach_dev/pool/lfcode/run_open_dream.py#L10). Tính lại trên 402 lô shared-opening làm thay đổi 22 dự đoán Dream.

   | Pilot Prefix cross-seed | LLaDA | Dream |
   |---|---:|---:|
   | Exact \(b\), CSV cũ | 24.13% | 27.11% |
   | Exact \(b\), sửa stop IDs | 24.13% | **26.12%** |
   | Trong ±1, tính abstention là miss | 41.54% | 37.31% |

   Kết luận chống single-point localization vẫn đứng vững. Tuy nhiên, đây là modal pairwise divergence của tám Prefix drafts, chưa phải phép thử trực tiếp mọi biến thể trie của ngày 28/12.

2. **`L(h)` là oracle capacity diagnostic.** Phép matching dùng các tên đúng đã quan sát từ Prefix. Nó đo phần không thể biểu diễn trong bảng hữu hạn. Nó không chứng minh Deep-2 tìm được các tên đó, cũng không đặt upper bound lên coverage của decoder sinh tiếp ngẫu nhiên.

3. **201 cặp không tương đương 201 cấu trúc độc lập.** Tôi đếm được chỉ **30 templates**, ba template lớn nhất chiếm 110/201 cặp. Bootstrap lại theo template cho crossover 95% CI **[0.168, 0.531] / [0.348, 0.740]**. Kết quả vẫn dương, củng cố finding chính, nhưng interval rộng hơn đáng kể.

**Kết luận:** Bản 28/12 thắng về câu hỏi khoa học. Bản 29/12 thắng về chẩn đoán dữ liệu. Cả hai đều chưa đủ điều kiện khóa algorithm production.

## 2. Câu chuyện Insight cuối cùng cần chốt — Story Architecture cho 8 trang ACL Main

**Giữ title hiện tại** *Lost at the Branch Point: Tracing and Reducing Answer Collapse in Diffusion Language Models*. Nếu intervention thất bại, đổi `Tracing and Reducing` thành `Tracing`.

Luận điểm trung tâm nên là:

> Inference-time answer collapse depends on where valid answers diverge, when that choice is resolved, and how the decoder redistributes probability among the alternatives it can represent.

Một câu chuyện duy nhất gồm ba mắt xích.

**① WHERE — Branch-Point Alignment**

\(b\) là modal first divergence giữa các cặp canonical answers theo tokenizer, có sử dụng references trong phân tích.

- CoverageQA có 98.3%/98.1% answer pairs diverge tại token 1.
- QAMPARI 201 cặp có passages cho matched crossover **+0.338 [0.239, 0.442] / +0.530 [0.424, 0.639]**.
- Khi cả hai vị trí đều có ít nhất hai lựa chọn non-stop trong cả tám drafts, lợi thế \(b\) so với token 1 vẫn là **+0.292/+0.385**, trên 94/96 câu.

Đây là finding mạnh nhất hiện tại. Khoảng trống còn lại là entropy, probability displacement và intervention opportunity chưa được khớp đầy đủ. Riêng đối chứng \(b+1\) sau lọc chỉ còn 21/15 câu, Dream CI chứa zero.

**② WHEN — Selection × Visibility và Backward Suppression**

Đưa interaction thành kết quả chính của replay hiện có:

\[
I=(U_{EV}-U_{LV})-(U_{EH}-U_{LH}),
\qquad m=\min(n_{EV},n_{LV},n_{EH},n_{LH}).
\]

| Estimand | LLaDA | Dream |
|---|---:|---:|
| \(I\), matched \(U(m)\) | **+0.095 [0.034, 0.163]** | **+0.093 [0.034, 0.157]** |
| \(I\), raw #Ans | +0.253 | +0.311 |
| \(I\), Acc pp | +0.46 [−5.07, 6.25] | +6.78 [2.30, 11.18] |
| Lô có \(m\ge2\) | 108/190 | 97/190 |

**Diễn giải chính xác:** lựa chọn sớm có giá trị cao hơn khi continuation nhìn thấy lựa chọn đó. Đây là superadditivity trên thang matched coverage, dưới lịch replay đã ghi. Chưa thể kết luận suffix gây backward suppression lên phân phối valid answers.

Phép thử quyết định tiếp theo là cùng trạng thái còn masked tại \(b\), cùng prefix, cùng RNG, thay đổi **informative suffix / matched placebo suffix / masked suffix**. Đo ảnh hưởng tới phân phối và continuation outcomes.

Dự đoán theo kiến trúc cần khóa trước:

- **Full-Canvas MDLM:** có thể có ảnh hưởng từ suffix gần và xa.
- **Block-Diffusion:** ảnh hưởng trong active block, bất biến với future block khi causal mask đúng.
- **Causal AR:** bất biến với suffix tương lai theo cấu trúc.

AR invariance tự nó chỉ là implementation sanity check. Discovery đáng giá nằm ở **excess suppression do nội dung suffix và sự suy giảm khi vượt block boundary**. Phải kiểm soát khoảng cách và vị trí tương đối trong block.

**③ HOW — Representation bottleneck và Verification–Homogenization trade-off**

Dùng direct collision làm metric Theme Track trung tâm:

\[
\widehat C=2-U(2)
=\frac{\sum_g n_g(n_g-1)}{n(n-1)},\qquad n\ge2.
\]

| SCOUT v1 trừ đối chứng | ΔCollision LLaDA | ΔCollision Dream |
|---|---:|---:|
| Det, giao ba phương pháp | −31.92 pp | −33.50 pp |
| EGI, cùng giao | −0.90 pp | −2.32 pp |
| β=0, giao bốn phương pháp | **+23.31 pp** | **+15.57 pp** |

So với EGI, cả hai collision CI đều chứa zero. Lợi ích được xác lập là **Acc +9.58/+20.95 pp**.

So với β=0, verification tăng Acc **+14.82/+18.29 pp** trên toàn bộ 95 câu. Tôi tính thêm trên chính giao dùng cho collision, được **+16.15 [10.01, 22.45] / +18.66 [14.36, 23.38] pp**. Đây là cách trình bày trade-off thuyết phục hơn vì cùng mẫu số.

Đưa \(L(h)\) vào làm lời giải thích cho failure trên tên dài. Trên Prefix, \(L(1)\) chuyển từ **0.004/0.008** ở CoverageQA sang **0.266/0.396** ở shared-opening. Một đại diện cho mỗi root trở thành giả định tồi khi branch dịch sâu.

**Định vị novelty sau khi kiểm tra công trình gốc**

| Công trình | Họ đã giải quyết | Khoảng trống của bài này |
|---|---|---|
| [REFT](https://arxiv.org/abs/2605.28295) | First-token exploration cho RLVR | Natural answer divergence thay đổi vị trí và conditional answer collision |
| [EGI](https://arxiv.org/abs/2609.34509) | LCR filtering, TPP và step-1 maximum entropy | Answer collapse còn tồn tại dưới non-peeking confidence order, và \(b\) có giá trị vượt entropy hay không |
| [FFS](https://arxiv.org/abs/2610.24795) | Fork-first intervention cho semantic choices được chỉ định | Data-dependent multi-answer branches, Selection × Visibility và giới hạn biểu diễn |

FFS là đối thủ novelty nguy hiểm nhất. Cấm lấy “resolve the fork early” làm đóng góp độc lập. Branch alignment cũng có thể xuất hiện trên AR. Phần đặc thù diffusion là quyền commit suffix trước branch và hệ quả đo được của thứ tự này.

**Phân bổ đúng tám trang**

| Trang | Nội dung |
|---|---|
| 1 | Hook bằng cặp câu thật, research questions, contributions |
| 2 | Related work, \(b\), \(C\), \(U(m)\), protocols |
| 3–4 | Position crossover, opportunity controls, replay interaction |
| 5 | Backward suppression và architecture boundary |
| 6 | Failure v1, \(L(h)\), intervention v2 |
| 7 | Locked confirmation, ablation, accuracy–collision frontier |
| 8 | Cost, list-only, failure cases, scope và conclusion |

Không tuyên bố parametric knowledge collapse. QAMPARI kèm năm proof passages kiểm tra khả năng **truy cập và phân bổ đáp án được cung cấp trong context**.

## 3. Phán quyết thiết kế thuật toán `v2`

**Chọn một kiến trúc ứng viên chính: Deep-2 với bounded verification và prefix commitment.** Giữ Online Prefix-First làm đối chứng cạnh tranh bắt buộc. Loại pilot-trie khỏi đường chính.

### Audit kỹ thuật `branch_core.py`

[branch_core.py](docs/acl2027_theme_review_2026-12-29/branch_core.py) có ba quyết định thiết kế đáng giữ:

- Mở sâu tối đa hai root có probability lớn nhất. Trên bảng thật, oracle capacity loss giảm **0.273→0.061 / 0.381→0.091**. Mở cả tám root chỉ đạt 0.061/0.088.
- Chia probability mass trong root trước verification, tránh thưởng cơ học cho root có nhiều leaves.
- Tách candidate generation, leaf selection và prefix commitment để ablate.

Nhưng có sáu điểm chết.

**1. `exp(2.5s)` thực tế có chặn, song quá yếu.** Dòng 114 kiểm tra \(|s|\le6.9\), dòng 117–120 dùng stable softmax. Tỷ lệ nhân giữa hai cực vẫn đạt \(e^{34.5}\approx9.6\times10^{14}\). Không có numerical overflow điển hình ở đây. Vấn đề là **probability concentration** và verifier miscalibration.

**2. `reach²·2ac` là heuristic có thiên hướng chọn sớm.** Nó đo xác suất hai đường đi trùng greedy prefix rồi rẽ sang hai token cụ thể theo raw sequential law. Nó không đo expected valid-answer coverage. Nó bỏ qua nhánh thứ ba, semantic equivalence, stop-versus-continuation và tính đúng của subtree.

**3. `route()` không biết \(b\).** Hai completions dài một token không chứng minh câu thuộc \(b=1\). Ngược lại, một câu có \(b=1\) vẫn có thể cần hoàn thành entity dài. `ready()` còn phụ thuộc vào primary completion của những root không được mở sâu.

**4. Single-root path chưa tương thích trực tiếp với v1.** [openfirst.py:36–38](experiments/reach_dev/pool/lfcode/openfirst.py#L36) xóa `tokens` khi có dưới hai candidates. Deep-2 cần giữ sole root để tiếp tục dò. Phải sửa adapter và tách rõ `no root`, `sole root`, `sole leaf`, `host stop`.

**5. 61 sequence evaluations không chứng minh nhanh hơn 67.** Synthetic test xác nhận upper bound \(1+16+22+20+2=61\). Deep-2 thêm serial dependency qua các vị trí 2–6. Ba prompt checks thực tế gồm hai individual checks và list check hai chiều. Latency v1 hiện là 4.1/4.0 giây so với EGI 2.3/2.4 giây trên 12 câu CoverageQA dev. Chưa có phép đo tách riêng chi phí verifier.

**6. `draw()` mới trả prefix.** Chưa có diffusion scheduler thực thi việc khóa nhiều token, không ghi đè, giữ stop, điều chỉnh remaining masks, xử lý Dream shifted logits và kiểm soát canvas. Synthetic PASS chưa phải model PASS.

### Vì sao LLaDA vẫn mất 7.0 pp trên \(b=1\)?

Tôi phân rã thêm log QAMPARI partner theo route của fixed v1:

| LLaDA, \(b=1\) | Số lô | Acc v1 | Acc Det | Acc Prefix |
|---|---:|---:|---:|---:|
| `closed` | 253 | 27.22% | 35.18% | 36.22% |
| `open` | 144 | 12.76% | 18.40% | 16.32% |
| `decided` | 5 | 40.00% | 40.00% | 35.00% |

Trên 3.175 Prefix draws có root tìm được trong bảng v1, tentative completion đúng **16.0%**, trong khi final Prefix draft đúng **29.01%**.

Vì vậy, sai vị trí không giải thích được failure này. Các nguyên nhân cạnh tranh gồm completion fidelity, temperature flattening, verifier errors, route và continuation schedule. Đặc biệt, `open` chiếm **35.82%** trên partner LLaDA, thậm chí cao hơn shared-opening 33.08%. Đây là phân tích mô tả theo route, chưa xác lập causal attribution.

Xóa câu *“The obstacle is locating the branch from imperfect completions”* tại [experiments.tex:70](overleaf_paper/sections/experiments.tex#L70).

### Kiến trúc v2 đề xuất khóa để thử nghiệm

1. **Proposal:** nucleus \(0.95\), raw \(T=1\), tối đa tám non-stop roots. Giữ immediate-stop probability của host.
2. **Preview:** hai lượt trên canvas 16. Nếu top-two đều kết thúc ở token 2, dùng shallow path. Nếu chưa, mở sâu top-two đến vị trí 6, kể cả lô v1 gọi là `open`.
3. **Fork:** mỗi root tối đa hai continuations, dùng `reach²·2ac` làm quy tắc mặc định. Tối đa mười leaves.
4. **Verification:** giữ ba checks để cô lập thay đổi thuật toán, thay exponential tilt bằng gate cố định

\[
q_\ell\propto p(r)^{1/4}\rho_{\ell|r}
\left[0.1+0.9\sigma(s_\ell)\right].
\]

   Gate giới hạn tỷ lệ nhân ở 10×. Không gọi đây là calibrated Bayes gate khi chưa kiểm định calibration. Nếu preview vẫn không đủ điều kiện, fallback sang Prefix thay vì broadening không kiểm tra.

5. **Commit:** khóa prefix tới \(j\), không commit suffix trước prefix. Sinh mới phần sau bằng host schedule. Trong ablation cơ chế giữ cùng 46 slots, 23 steps, \(K=8\), tổng ngân sách tối đa 256 sequence evaluations.

Đây là **thiết kế đề xuất**, chưa có kết quả GPU. Không cộng thêm online router, learned estimator hay adaptive β vào kiến trúc này.

### Rung 1 — Dev Shoot-out tối giản

Dùng 40–60 cặp QAMPARI đã xem làm engineering dev, thêm CoverageQA-dev 50 câu. Khóa danh sách trước khi thử.

| Arm | Thiết kế | Câu hỏi quyết định |
|---|---|---|
| A | 8 roots, two-pass | Giá phải trả khi giảm 16→8 roots |
| B | Deep completion, 1 leaf/root | Completion fidelity có phải bottleneck? |
| C | Deep-2, commit token 1 | Thêm leaf có tăng valid support? |
| D | Deep-2, commit tới \(j\) | Cam kết branch có giá trị? |
| E | Như D, fork tại first eligible position | `reach²·2ac` có cần thiết? |
| O | Online Prefix-First, broaden một lần ở vị trí đầu có ≥2 non-stop options | Phương án rẻ nhất có đủ tốt? |

A–E dùng cùng bounded gate. D chạy thêm β=0, β=2.5 và direct-return trên cùng candidate tables. O dùng \(T=4\) cho một điểm, \(T=0.6\) ở phần còn lại, scan tối đa sáu vị trí. Có thể tái sử dụng ý tưởng `Adaptive` đã tồn tại trong [scout_batch/arms.py](experiments/reach_dev/pool/scout_batch/arms.py#L52).

Không gọi O là zero-overhead cho tới khi scheduler chứng minh được. `lead` hiện tại vẫn có thể commit một token phía sau song song với prefix.

**Quy tắc lựa chọn:** nếu O nằm trong 0.03 matched answers và 1 pp Acc của D, chọn O. Nếu B giải thích toàn bộ gain, chọn B và bỏ claim branching. Không đào tạo thêm router để cứu D.

**`List-only ≈ Full` phải được nâng lên Main.** CoverageQA đạt 64.08/1.85 và 68.61/2.24, so với full 63.50/1.87 và 67.84/2.27. Full chỉ thêm 0.015 [−0.013, 0.046] / 0.029 [−0.006, 0.069] answers. Direct-return nhanh hơn 7.2×/6.6× trên 12 câu dev. Nếu xác nhận equivalence, trả trực tiếp cho short-answer route. Chỉ giữ full continuation ở nơi nó chứng minh được giá trị.

## 4. Danh mục vá lỗi nền `#0` bắt buộc trước khi chạy GPU và vệ sinh thực nghiệm

| P0 | Phát hiện đã kiểm tra | Điều kiện đóng |
|---|---|---|
| **F0.1 — Scorer** | [knowledge.py:128–155](src/metrics/knowledge.py#L128) dùng first matching group, substring và athlete surname | Canonical entity IDs, exact-first, longest unambiguous match, adjudication table, rescore toàn bộ cache |
| **F0.2 — Latency** | `b200_arms.py:121`, `llada_sampler.py:640`, `model_loader.py:612` ép chunk 1. `run_first.py:107` còn split batch thành từng cặp | Legacy replay và native-batch8 riêng biệt. Kiểm tra distribution/RNG parity, throughput, peak VRAM |
| **F0.3 — Timing** | Lỗi 1.37s cũ đã hết trong Main hiện tại | Một timing harness, CUDA synchronize, warm-up, ≥3 repeats, median và p90, cùng hardware/cache |
| **F0.4 — Comparator** | Holm family 10 tests, bảng chỉ hiển thị tám baselines | Công bố đủ hypotheses, định nghĩa M3/LFstart2, giữ lịch sử T4 thất bại trên LLaDA |
| **F0.5–7 — Fairness** | β chọn dựa vào EGI trên dev, 122 configs, top-p sensitivity chưa thống nhất hoàn toàn | Freeze v1 historical, harmonized sampling controls riêng, không tune v2 theo EGI |
| **F0.8 — Citation** | Năm `To appear`, link mirror `momo4382/QAMPARI` | Kiểm tra nguồn xuất bản, giữ provenance và revision, audit anonymity |
| **F0.9–10 — Artifacts** | Hình và local supplement có nguy cơ dùng nguồn/precision khác | Regenerate từ canonical outputs, không dùng local runner chưa kiểm định |
| **R03 — Seeds** | Table 3 trộn năm seed visible với hai seed hidden | Thêm hàng visible 404/505, ghi seed từng hàng |
| **S5 — Independence** | 95 CoverageQA và 201 cặp đã được dùng để phân tích thiết kế | Manifest mới, disjoint IDs và clusters, khóa trước confirmation |
| **Audit mới** | `pilot_position` sai Dream stops | Model-specific stop tests và regenerate CSV trước trích dẫn |

**F0.1 nghiêm trọng hơn mô tả cũ.** Tôi xác nhận **106/3.150 alias instances sai group, 40/95 câu bị ảnh hưởng, 54 groups không có alias nào tự ánh xạ đúng**. Đồng thời phát hiện **84 khóa `(question, normalized alias)` thuộc nhiều group**. Vì vậy gate `3.150/3.150` theo original group index là bất khả thi với deterministic scorer.

Gate đúng là 100% round-trip **sau canonicalization**, không còn unresolved collisions, cập nhật cả mẫu số Recall và \(b\). Kiểm tra sensitivity tạm thời chỉ ưu tiên exact match trên các lượt đã được credit cho thấy interaction và các \(\Delta C\) chính không đổi. Đây chưa phải full canonical rescore.

**F0.2:** chưa có bằng chứng định lượng trực tiếp chứng minh Det bị chậm đúng 2×. Phải benchmark. Tách `sequence evaluations`, model calls, processed tokens và wall-clock. Giữ nguyên official implementations trong bảng historical và thêm optimized comparison.

**F0.8 có hai đính chính quan trọng.** [REFT v2](https://arxiv.org/abs/2605.28295v2) thực tế có tựa *Diversifying RLVR Rollouts via First-Token Exploration*, đúng với `refs.bib` hiện tại. Hai bài [Hashemzadeh et al.](https://arxiv.org/abs/2612.30508) và [Lin et al.](https://arxiv.org/abs/2612.28808) có ghi trạng thái ICLR 2027 trên arXiv. Không đủ căn cứ gọi là bịa acceptance. Dùng arXiv nếu chưa đối chiếu được proceedings chính thức. Username của public mirror cũng chưa tự động chứng minh deanonymization.

**R03:** visible đúng hai seed là **63.42/65.72**, hidden **48.68/35.92**, cho chênh **14.74/29.80 pp**. Không trừ trực tiếp hai hàng đang in của [steps.tex](overleaf_paper/tables/steps.tex). Đây là phép thử khác replay 1201/1301.

**Statistical hygiene khóa chung**

- Paired bootstrap 20.000 lần, aggregate seed trong question trước, resample theo pair cho crossover, thêm cluster-by-template sensitivity.
- Primary \(U(m)\) dùng cùng seed, common-\(m\) cho factorial. Đưa 25 cross-seed pairings cũ thành sensitivity.
- Báo \(C\) trên giao đủ điều kiện, số câu/lô, informative fraction, raw #Ans, Acc và Recall. Công bố cả kết quả không đủ power.
- Tách \(M_t=0\), không gán collision bằng zero khi không có valid mass. `scout_batch/timing.py` hiện đo **valid first-token mass**, chưa phải phân phối valid answer groups.
- Giữ log full precision cho intervention probabilities, token IDs, stops, route, candidate list, realized schedule, RNG và cost. Không cần lưu full-vocabulary logits cho mọi bước của mọi baseline.
- Báo trung thực Claude-63 **−0.41/−0.16** so với EGI, Prompt-5 **2.42/2.36**, EGI-16 thắng SCOUT-8 và QAMPARI không passages.

## 5. Ma trận Dataset, Model và Thí nghiệm tối giản đủ tầm 4.0–4.5/5

**Cắt hoàn toàn `#5b Constrained Path/Graph DAG` trong cycle này.** DAG kiểm tra thêm graph reasoning, instruction following, serialization và length sensitivity. Verifier tất định không loại bỏ các confound đó. Một synthetic benchmark thành công cũng không cứu được failure trên natural entities.

**Rút Infinity-Chat xuống Boundary Condition.** Giữ tối đa hai câu Main và một bảng Appendix. Trên 50 prompts, SVP tăng +0.022/+0.024 so với EGI, usable pairs tăng 9.2/7.6 pp, chưa có thay đổi semantic distance đáng tin cậy. Không chạy thêm judges hay mở rộng NoveltyBench.

| Dataset | Quyết định | Vai trò |
|---|---|---|
| CoverageQA 50 dev | Giữ | Engineering, calibration và regression |
| CoverageQA 95 | Giữ, rescore | Historical replication, \(C\), replay, list-only |
| QAMPARI 201 cặp có proof passages | Giữ | Discovery và dev shoot-out |
| **QAMPARI-S5 mới** | **P0 duy nhất cần dựng thêm** | Locked confirmation, hai strata \(b=1\), \(2\le b\le6\) |
| QAMPARI 500 và shared no-passage | Appendix | Low-knowledge-floor boundary |
| Claude-63, Infinity-Chat, NoveltyBench | Appendix | Negative controls và scope |
| DAG, Countdown, benchmark mới khác | Cắt | Không phân bổ GPU |

**Thiết kế S5**

- Mục tiêu ban đầu **200–300 cặp mới**, điều chỉnh bằng power analysis trên dev trước khi khóa.
- Loại 402 question IDs cũ, 40 pilot pairs, các câu đã sử dụng ở những phân tích khác, duplicate subject/entity và near-duplicate questions. Kiểm tra overlap alias, proof ID, relation và template.
- Ghép cùng template trong cặp, answer-set ratio 0.8–1.25, tối thiểu năm groups, cùng procedure chọn năm proofs và cắt 96 tokens.
- Tính riêng \(b_{\mathrm{all}}\), \(b_{\mathrm{proof5}}\), theo từng tokenizer. Báo sensitivity với aliases, strict prefix và discrepancies.
- Giữ một stratum unseen-template nếu đủ dữ liệu. Không hứa 0% template overlap trước khi kiểm kê nguồn.
- Không lọc theo gain hay accuracy của model đang được đánh giá.

**Rủi ro thực tế:** workspace hiện có `scout_batch/items.jsonl`, manifest và passages của các cặp đã chọn. Tôi không tìm thấy raw `train_data.jsonl` đầy đủ trong workspace. Vì vậy chưa thể xác nhận còn đủ 200–300 cặp hợp lệ. Đây là dependency đầu tiên của Rung 0. Nếu pool không đủ, mở rộng nguồn câu tự nhiên theo protocol đã khóa, không tái sử dụng 201 cặp để xác nhận.

**Ma trận model trên 2× B200**

| Model | Position | Suppression | v2 confirmation | Ưu tiên |
|---|---|---|---|---|
| LLaDA-8B-Instruct | Full | Full | Full | P0 — GPU 0 |
| Dream-v0-Instruct-7B | Full | Full | Full | P0 — GPU 1 |
| LLaDA2.0-mini | Subset | Intra/cross-block | Không bắt buộc | P0 cho claim ba tầng |
| Llama-3.1-8B-Instruct | Subset | AR invariance | Không | P0 |
| Qwen2.5-7B-Instruct | Subset | AR invariance | Không | P0 |
| LLaDA/Dream Base | Historical + subset | Subset | Không | P1 |
| SDAR-8B-Chat-b32 | Subset | Independent block replication | Không | P1 hướng 4.5 |
| AR Base | Cắt | Cắt | Cắt | — |

Một chi tiết quan trọng: cả [SDAR adapter](experiments/reach_dev/pool/block_scout/sdar.py#L21) và [mini adapter](experiments/reach_dev/pool/supplement_3090/supplement_arms.py#L440) dùng block 32, prompt được căn biên. Với \(b\le6\), future-block suffix tự nhiên nằm xa hơn đáng kể. Phải tạo **boundary-shifted diagnostic layouts** với cùng content và khoảng cách, kiểm tra attention mask/position IDs. Nếu không thực hiện được, chỉ báo structural invariance.

**Chỉ chạy bốn experiment families**

1. **E1 — Measurement:** canonical rescore, direct collision, verification trade-off, list-only.
2. **E2 — Where:** crossover, \(b+1\), entropy-matched/random positions, logged intervention strength.
3. **E3 — When:** common-schedule factorial, informative/placebo suffix, block boundary, AR invariance. Đo answer-level rollouts tại vài mốc đã khóa thay vì mọi \(t\).
4. **E4 — Intervention:** Prefix, Det, EGI, frozen v1, winner v2 và tối đa hai decisive ablations. EGI-16 chỉ cần cho matched-latency comparison.

## 6. Cổng quyết định PASS / PIVOT / ABORT và lộ trình thực thi

Các ngưỡng sau là **đề xuất preregistration nội bộ**, không phải kết quả đã đạt hoặc tiêu chuẩn chính thức của ACL.

| Rung | PASS | PIVOT / ABORT |
|---|---|---|
| **0 — CPU/Forensic** | 100% canonical round-trip, zero unresolved alias conflicts, tái tạo 316 dòng legacy, sửa Dream pilot, zero duplicate S5 IDs, synthetic budget/stop tests PASS | Thiếu S5 hoặc scorer chưa ổn → chưa chạy confirmation GPU |
| **1A — Candidate audit** | B−A tăng tentative Acc ≥5 pp trên shared openings. C−B thêm ≥0.10 distinct valid groups/table trên cả hai model | B không cải thiện → bỏ Deep completion. C không thêm support → bỏ fork |
| **1B — Dev shoot-out** | Winner so với Prefix trên \(b>1\) đạt ΔU ≥+0.10, ΔAcc ≥−3 pp, partner ≥−3 pp, không vượt 256 sequence evaluations | O gần bằng D → chọn O. D không vượt B hoặc C ít nhất 0.05 → bỏ claim tương ứng. Không arm nào đạt → dừng phát triển v2 |
| **2A — Locked mechanism** | Crossover ≥+0.15, lower 95% CI >0 trên từng model. \(b\) vượt matched-opportunity control với pooled CI >0 và cùng dấu hai model | Không vượt uncertainty control → hạ claim branch-specific leverage |
| **2B — Suppression** | \(C_{\rm informative}-C_{\rm placebo}\ge0.04\), lower CI >0 trên hai Full-Canvas. Intra-block cùng chiều, cross-block và AR đạt tolerance đã khóa | Chỉ replay interaction PASS → giữ Selection × Visibility, bỏ causal suppression và architecture-spectrum claim |
| **2C — Locked v2** | So Prefix trên shared openings, lower CI ΔU >0 và lower CI ΔAcc >−3 pp trên **cả hai** model. Bảo vệ partner bằng cùng accuracy margin | CI không đủ hẹp → inconclusive. Thất bại rõ → bỏ claim general-purpose decoder |
| **Paper Freeze** | Mọi claim truy về raw outputs, audit độc lập một bảng và một replay, công khai negative results, tám trang đúng trọng tâm | Không thêm dataset, threshold, architecture hay tuning sau khi mở S5 |

Áp dụng Holm cho các họ kết luận riêng đã định trước. Giữ một primary comparison cho phương pháp. Đặt \(C\) làm primary suppression endpoint, \(N_{\mathrm{eff}}\) là secondary diagnostic để tránh chọn metric thuận lợi sau khi xem kết quả.

**Cảnh báo quan trọng về power.** Từ 201 cặp hiện tại, tôi tính được SD của paired ΔAcc giữa fixed v1 và Prefix trên shared openings là **29.95/33.96 pp** sau averaging hai seed. Nếu v2 có dispersion tương tự và true ΔAcc bằng zero, xấp xỉ

\[
N_{80\%}\approx
\left(\frac{2.8\sigma_{\Delta\mathrm{Acc}}}{3}\right)^2
\]

cho khoảng **782/1.004 câu shared-opening** để đạt non-inferiority margin 3 pp với lower two-sided 95% bound. Đây là ước lượng planning, chưa phải power của v2.

Vì vậy 200–300 cặp có thể đủ cho mechanism nhưng thiếu power để xác nhận accuracy non-inferiority. Ước lượng lại bằng paired variance của winner trên dev trước khi khóa S5. Không nới margin sau khi nhìn test.

**Lộ trình thực thi**

| Thời gian dự kiến | Công việc |
|---|---|
| Ngày 1–3 | Scorer, rescore, audit, kiểm kê pool S5, protocol và tests |
| Ngày 4–6 | Adapter Deep-2, Online control, scheduler, profiling và dev shoot-out |
| Ngày 7–9 | Khóa winner, sample size, manifests, configs và confirmatory contrasts |
| Ngày 10–14 | Hai B200 chạy đối xứng E2–E4, interleave block và AR controls |
| Ngày 15–17 | Statistical audit, figure regeneration, rewrite và paper freeze |

Đây là lịch planning có điều kiện. Riêng log QAMPARI hiện tại cho Prefix khoảng 10 giây/lô. Với 250 cặp, ba seed và tám arms, quy mô đã là 12.000 lô/model, tương đương khoảng 33 giờ/model nếu trung bình 10 giây/lô, chưa tính replay hay rollout bổ sung. Không cam kết lịch GPU trước profiling. Tôi sẽ không ép bản nâng cấp này vào mốc 04/01/2027.

**Nếu v2 trượt, phương án chốt bài 4.0 vẫn khả thi.**

Xuất bản một mechanistic analysis với ba đóng góp được xác nhận độc lập:

1. Natural branch-point crossover sau kiểm soát intervention opportunity và uncertainty.
2. Selection × Visibility interaction cùng causal suffix intervention, với phạm vi kiến trúc đúng bằng chứng.
3. Verification–homogenization trade-off và single-root representation bottleneck giải thích giới hạn của first-token interventions.

Giữ SCOUT v1 như một intervention có hiệu quả trên short answers, công khai list-only và thất bại trên shared-opening. Nếu cả controlled crossover lẫn causal timing đều không đứng vững, tôi sẽ không bảo vệ mức 4.0 chỉ nhờ thêm decoder hay benchmark.

**Quyết định khóa cuối cùng:** đầu tư GPU trước hết để xác nhận cơ chế. Deep-2 bounded-gate là ứng viên được quyền cạnh tranh với Online Prefix-First. S5 độc lập, canonical scoring và causal controls là điều kiện bắt buộc. DAG, benchmark mới và ma trận mười model bị cắt. Đây là đường ngắn nhất tới một bài ACL Main có luận điểm đủ mạnh để AC bảo vệ.