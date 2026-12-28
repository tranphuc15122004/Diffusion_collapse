# Phán quyết Area Chair — Chốt thiết kế thực nghiệm `2× B200`

**Lá phiếu của tôi là `UPGRADE-PROBE` · chọn `Constrained Path/Graph` cho `#5b` · bổ sung `LLaDA2.0-mini` ở mốc 4.0 và `SDAR` ở mốc 4.5 · dời chu kỳ nộp.**

Hai B200 thay đổi đáng kể ngân sách kiểm chứng giả thuyết. Giá trị lớn nhất của khoản compute này là khả năng kiểm chứng **cùng một cơ chế trên ba kiến trúc có phạm vi bidirectional attention khác nhau**. Đây là hướng tôi đánh giá có tiềm năng nâng bài từ 4.0 lên 4.5 cao nhất.

Các số liệu hiện trạng dưới đây lấy duy nhất từ dossier. Ngưỡng quyết định và ngày công là đề xuất của tôi.

---

## 1. Thuật toán — `UPGRADE-PROBE`

### Vì sao cần `v2`?

Nếu core insight là collapse bám theo $b$ và chịu tác động của late-context commitment, trong khi phương pháp đề xuất vẫn can thiệp tại vị trí 1, reviewer có thể hỏi rất chính đáng rằng tác giả đã thực sự hiểu cơ chế đến mức dự đoán được một can thiệp hữu ích chưa.

`SCOUT v1` còn mang ba bất lợi thực nghiệm lớn. `List-only` gần ngang `Full` và nhanh hơn `6.6–7.2×`, `Prompt-5` thắng SCOUT, còn `EGI` thắng cả trên Claude-63. Việc tiếp tục tối ưu reranker cũ khó tạo thêm giá trị khoa học.

### Đúng 3 thành phần của `v2`

| Thành phần | Thiết kế tối giản |
|---|---|
| **① Non-oracle branch localization** | Dùng 4 pilot draws theo decoder gốc, dựng token trie trên phần answer. Chọn $\hat b$ là vị trí phân kỳ đầu tiên của các continuation tại common prefix. Loại EOS và token định dạng khỏi bằng chứng phân kỳ. Không sử dụng gold answers. |
| **② Confidence gate** | Chỉ kích hoạt khi có ít nhất 3 pilot answers hợp lệ về format và ít nhất 2 continuation khác nhau tại cùng prefix. Nếu không đủ bằng chứng, fallback decoder gốc. Không học thêm tham số. |
| **③ Branch-before-context schedule** | Ưu tiên commit prefix và $\hat b$ trước các vị trí nội dung phía sau, EOS và template có khả năng gây suppression. Sau khi commit branch, trả về schedule gốc. Tắt exponential reranking của Eq. (3). |

Tôi **chưa đưa calibrated Bayes gating** vào phiên bản này. Calibration tạo thêm nhu cầu dữ liệu và mở thêm một trục tuning. Hard gate đủ để kiểm định giả thuyết ban đầu.

Cần thừa nhận failure mode quan trọng nhất. Khi cả 4 pilot draws đã collapse, $\hat b$ có thể không quan sát được. Phải báo cáo activation rate, localization accuracy và kết quả trên toàn bộ câu hỏi, kể cả fallback.

### Định vị và đối chứng

Giữ `SCOUT v1` sau `#0` làm frozen historical control. Giữ cả `List-only`. Chạy `v2` song song với `Det`, `Prompt-5`, `REFT`, `EGI-16` trên bảng chính phù hợp.

Ba ablation quan trọng là thay $\hat b$ bằng vị trí 1, thay bằng random position và bỏ thay đổi schedule. Oracle-$b$ chỉ dùng làm diagnostic upper bound.

**Chống overfit:** 0 grid-search 122 config, 0 nhìn kết quả `EGI` để chọn cấu hình. Chốt một cấu hình trên dev, tính cả 4 pilot draws vào ngân sách 16 draws, báo cáo thêm matched latency/NFE. Khóa cấu hình trước `#3` và `#4`.

### Cổng `PASS / ABORT` đề xuất

| Kiểm định | `PASS` |
|---|---|
| Localization trên `#3`, nhóm $b>1$ | Activation ≥50%, exact $\hat b=b$ ≥60% trong nhóm kích hoạt. |
| Mechanism rescue | $N_{\mathrm{eff}}$ tại branch tăng ≥10% so với matched context-first intervention, paired 95% CI loại 0. |
| Behavioral rescue trên `#3` | Unique correct answers@16 tăng ≥0.15/câu so với position-1 control, pooled paired 95% CI loại 0, cùng chiều trên hai MDLM. |
| Generalization trên `#4` | Accuracy giảm không quá 2 pp theo point estimate, đồng thời công bố CI và kết quả theo $b$. |

Nếu localization hoặc mechanism rescue thất bại, **ABORT phát triển `v2`**, giữ negative result. Nếu chỉ behavioral rescue thất bại, giữ intervention trong phần causal analysis và bỏ claim cải thiện decoding. Không mở vòng tuning mới trên test.

---

## 2. Ma trận dữ liệu cuối cùng

| Dataset | Quyết định | Vai trò và phạm vi |
|---|---|---|
| **CoverageQA (95)** | **GIỮ + CHẠY LẠI** | `#0/#1` fair comparison sau vá alias. Báo riêng overlap và non-overlap. `87/88` multi-answer có $b=1$, nên chỉ làm reference cho cơ chế. |
| **QAMPARI (500 + 86)** | **GIỮ, THU HẸP** | Appendix external validity và knowledge-floor failure. Re-score nếu metric bị ảnh hưởng. Không mở sweep mới. |
| **popqa_stratified** | **CẮT** | Chưa chứng minh được lợi ích riêng cho natural branch-point identification. |
| **Claude-63** | **GIỮ** | Historical external control, công khai thất bại trước `EGI`. Đã nhìn kết quả nên không dùng làm clean held-out mới. |
| **Infinity-Chat** | **GIỮ `IC-C`** | ≤2 câu Main, 1 bảng Appendix, giữ cả null result và format failure. **0 giờ GPU mới.** |
| **#3 Natural Shared-Prefix** | **DỰNG MỚI — P0** | Mục tiêu 80 câu $b>1$, thêm 40 matched controls $b=1$ nếu đủ dữ liệu. Không ép prefix, không LLM-gen. |
| **#4 Clean Held-Out** | **DỰNG MỚI — P0** | ≥150 câu, 0% dev overlap, kiểm tra cả entity/relation/template leakage. Freeze trước khi inference. |
| **#5b** | **DỰNG MỚI — P1** | `Constrained Path/Graph`, pilot 30 instances rồi mở rộng 150–200 nếu vượt knowledge/skill floor. |

### `#3` là dataset quyết định sự sống còn của bài

Cần gán $b$ từ tập đáp án hợp lệ đã được kiểm tra, tính riêng theo tokenizer từng model. Phân biệt lexical branching giữa các đáp án thực sự khác nhau với sự phân kỳ giữa hai alias của cùng entity.

Dùng pilot độc lập để chọn loại câu hỏi có knowledge floor khả thi. Tôi đặt ngưỡng ban đầu ≥40% câu có ít nhất một correct hit@16 trên mỗi MDLM trong pilot. Không lọc test theo việc `v2` thành công hay baseline thất bại.

Phép kiểm định chính phải cho thấy lợi ích của branch-aware intervention thay đổi theo $b$, với interaction giữa treatment và nhóm $b=1$/$b>1$. Đây là bằng chứng trực tiếp hơn một con số diversity trung bình.

### Lá phiếu `#5b` — **Constrained Path/Graph**

Thiết kế graph nhỏ dạng DAG, diễn đạt bằng natural-language constraints, yêu cầu sinh đường đi hợp lệ khoảng 12 actions ở giai đoạn đầu. Tạo graph có 2–6 nghiệm, kiểm soát số cạnh bắt buộc trước junction đầu tiên.

Ưu điểm quyết định là **có thể điều khiển $b$ thông qua cấu trúc bài toán**. Các đường đi hợp lệ tự nhiên chia sẻ một đoạn đầu. Verifier kiểm tra cạnh, đích và constraints chính xác. Có thể enumerate toàn bộ nghiệm để tính coverage, collision và valid-solution diversity.

- **Loại Countdown/Game-of-24.** Arithmetic errors có thể chi phối kết quả. Các biểu thức tương đương do hoán vị và giao hoán làm phức tạp định nghĩa nghiệm khác nhau, còn $b>1$ khó kiểm soát tự nhiên.
- **Loại SQL/Python.** Chi phí xây verifier và xác định semantic equivalence cao. Shared prefix dễ đến từ syntax/boilerplate, gây nhiễu trực tiếp cho claim về latent branching.

Graph vẫn có nguy cơ quá khó với 7–8B. Chỉ mở rộng nếu pilot đạt valid@16 ≥40% trên cả hai model và ≥20% instances quan sát được hai nghiệm hợp lệ khác nhau trong pooled baseline draws. Nếu thất bại, giảm độ sâu trên dev một lần rồi dừng.

**Có cần thêm benchmark ngoài bảng trên không? KHÔNG.** Cắt luôn hai short-answer suite nội bộ khỏi kế hoạch chính.

---

## 3. Ma trận `Model × Nhóm Thực Nghiệm`

`✓` = bắt buộc cho **Clear 4.0** · `★` = bổ sung cho **Strong 4.5** · `✗` = bỏ.

| Model | #0/#1 Fair Table | #2 Timing + Backward Suppression | #3 Natural Crossover | #4 Held-Out | #5b Verifier |
|---|:---:|:---:|:---:|:---:|:---:|
| LLaDA-8B-Instruct | ✓ | ✓ | ✓ | ✓ | ✓ |
| LLaDA-8B-Base | ✗ | ✓ | ★ | ✗ | ✗ |
| Dream-v0-Instruct-7B | ✓ | ✓ | ✓ | ✓ | ✓ |
| Dream-v0-Base-7B | ✗ | ✓ | ★ | ✗ | ✗ |
| **LLaDA2.0-mini** | ✗ | **✓** | ★ | ✗ | ★ |
| **SDAR-8B-Chat-b32** | ✗ | **★** | ★ | ✗ | ✗ |
| Qwen2.5-7B-Instruct | ✗ | ✓ | ✓ | ✗ | ★ |
| Qwen2.5-7B-Base | ✗ | ★ | ✗ | ✗ | ✗ |
| Llama-3.1-8B-Instruct | ✗ | ✓ | ✓ | ✗ | ★ |
| Llama-3.1-8B-Base | ✗ | ★ | ✗ | ✗ | ✗ |

`#2` trên Base chỉ cần diagnostic subset. `#3` trên AR dùng matched branching controls phù hợp với causal generation. Không triển khai MDLM schedule giả lập trên AR.

### Thí nghiệm đáng tiền nhất trên hai B200

| Kiến trúc | Can thiệp hậu cảnh | Dự đoán cần kiểm chứng |
|---|---|---|
| Full-Canvas MDLM | Commit token bên phải khi $b$ còn masked | Có thể gây suppression kể cả ở khoảng cách xa. |
| Block-Diffusion | So sánh hậu cảnh trong block chứa $b$ và ngoài block | Suppression có thể xuất hiện **intra-block**, biến mất qua causal block boundary. |
| Causal AR | Thay đổi suffix trong kiểm tra teacher-forced, giữ nguyên prefix | Phân phối tại $b$ bất biến trong sai số số học. |

Ở `#2`, lấy cùng trạng thái trước commit, fork thành hai nhánh `context-first` và `context-masked`, giữ nguyên các biến còn lại. Đo $\Delta M_t$, $\Delta H_t$, $\Delta N_{\mathrm{eff},t}$, $\Delta C_t$ tại $b$ và recovery khi đảo thứ tự commit.

Với block-diffusion, kiểm soát khoảng cách từ hậu cảnh tới branch khi so sánh hai phía boundary. Xác minh attention mask thực tế trước khi diễn giải kết quả. Kiến trúc cho phép backward influence chưa đủ để kết luận nó thực sự gây suppression.

**Ưu tiên LLaDA2.0-mini** vì pilot `78.1→81.3%` cho thấy triển vọng giảm knowledge-floor confound. Pilot 20 câu chưa đủ chứng minh hiệu quả. `SDAR` có giá trị replication với block size 32 rõ ràng, nhưng cần venv riêng `transformers==4.52.4`.

**Có cần tải thêm LLaDA-1.5, MMaDA hoặc DiffuCoder? KHÔNG.** Danh mục offline đã đủ cho ba tầng kiến trúc và hai cặp Base/Instruct.

---

## 4. Ngân sách `2× B200` và lịch chạy

### Wall-clock và ngày công

Tôi giữ nguyên GPU-hours gốc trong dossier, tính thêm kịch bản hiệu suất song song 80% để dự phòng lệch tải, barrier giữa các batch và overhead.

| Hạng mục | Clear 4.0 | Strong 4.5 |
|---|---:|---:|
| Tổng B200 GPU-hours gốc | 37–88h | 66.5–124h |
| `2× B200` lý tưởng | 18.5–44h | 33.25–62h |
| `2× B200` thực dụng, 80% | **23–55h** | **42–78h** |
| RTX 3090 chạy song song, dự trù | 8–16h | 16–30h |
| Engineering, instrumentation, validation | 3–5 ngày công | 5–8 ngày công |
| Dựng và audit dữ liệu | 4–6 ngày công | 6–9 ngày công |
| Statistics, figures, writing | 3–5 ngày công | 5–7 ngày công |
| **Tổng lao động** | **10–16 ngày công** | **16–24 ngày công** |

3090 dành cho evaluator, smoke test, kiểm tra scoring và các control vừa VRAM. Không quy đổi cơ học sang B200-hours. Các ước tính gốc chưa có breakdown cho toàn bộ `v2` và matrix mở rộng, nên cần benchmark throughput trong Batch 1 trước khi cam kết ngân sách cuối cùng.

### Đúng 3 Batch

| Batch | B200 GPU 0 | B200 GPU 1 | STOP/GO |
|---|---|---|---|
| **1 — Correctness & feasibility** | Sau `#0`, LLaDA-Instruct fair rerun và pilot `#2` | Dream-Instruct fair rerun và pilot `#2` | **GO** khi alias, latency, sampling và ranking đã đồng nhất, trace tái lập được. **STOP** nếu còn metric mismatch hoặc intervention không thực sự thay đổi trạng thái cần đo. |
| **2 — Mechanism & crossover** | LLaDA Instruct/Base → LLaDA2.0-mini → Llama AR | Dream Instruct/Base → Qwen AR → SDAR nếu nhắm 4.5 | **GO** khi hai full-canvas có hiệu ứng suppression cùng chiều, AR invariance đạt, `#3` đủ floor. Áp cổng `v2` riêng. Nếu cơ chế thất bại, dừng mở rộng claim. |
| **3 — Locked generalization** | LLaDA `#4` + `#5b` → block replication tùy ngân sách | Dream `#4` + `#5b` → AR/SDAR extensions cho 4.5 | Chỉ chạy sau freeze. Không tuning lại từ `#4`. Báo cáo đầy đủ null results và paired CI. |

Trong Batch 1–2, dựng `#3/#4`, chạy graph verifier và audit leakage song song trên CPU/3090. Không để B200 chờ việc annotation. Nếu `v2` bị ABORT nhưng cơ chế vẫn đứng vững, Batch 3 tiếp tục với frozen probes và causal controls.

### Kết luận về `2027-01-04 AoE`

**DỜI CHU KỲ.** Với khoảng bảy ngày còn lại, hai B200 đủ sức giải quyết phần lớn inference nhưng chưa giải quyết được 10–16 ngày công cho Clear 4.0, nhất là khi cả `#3`, `#4`, `#5b` đều chưa dựng và `#0` còn lỗi ảnh hưởng 40/95 câu. Tôi sẽ dùng tuần này để hoàn thành `#0`, Batch 1 và kiểm chứng causal signature quan trọng nhất của Batch 2. Sau đó khóa **Clear 4.0** làm mục tiêu bắt buộc, nâng lên **Strong 4.5** nếu xuất hiện bằng chứng intra-block suppression và natural crossover đủ mạnh. Đây là cách sử dụng hai B200 có kỳ vọng khoa học cao nhất cho bài này.