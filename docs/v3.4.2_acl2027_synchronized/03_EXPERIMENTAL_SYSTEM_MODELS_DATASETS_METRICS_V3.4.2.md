# 03. Hệ thống Thực nghiệm & Giao thức Đo lường Toàn diện (`V3.4.2`: Models, Evaluators Option A, Datasets, 4-Tier Metrics, Infra)

> **Mục tiêu tài liệu:** Đặc tả chính xác 100% với mã nguồn & cấu hình ([configs/r6_protocol.yaml](../../configs/r6_protocol.yaml), [configs/split_manifest.json](../../configs/split_manifest.json), `src/`, `scripts/`, `tests/`) cho hệ thống thực nghiệm `V3.4.2`, bao gồm nâng cấp **Card 5 Option A (Multi-Judge Audit)**, **Non-Inferiority Margin**, và các chỉ số quỹ đạo mới.

---

## 1. Phạm vi Mô hình (`10` Generator Checkpoints + Hệ thống Đánh giá `Option A`)

### 1.1 Mô hình Sinh (*Generators* — `Native BF16` trên `NVIDIA A100-SXM4-40GB`)

| Nhóm kiến trúc | Model ID (HuggingFace) | Arch / Block | Revision pin (`Card 2`) / Config | `mask_token_id` | `stop_token_ids` | `shift_logits` | `transformers` pin |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Full-Canvas dLLM** *(AR-init Qwen2.5)* | `Dream-org/Dream-v0-Instruct-7B` | `dream` (full) | `05334cb9faaf763692dcf9d8737c642be2b2a6ae` | `151666` | `[151643, 151645]` | `true` | `4.57.6` |
| **Full-Canvas dLLM** *(Base)* | `Dream-org/Dream-v0-Base-7B` | `dream` (full) | `r6_protocol.yaml` | `151666` | `[151643, 151645]` | `true` | `4.57.6` |
| **Full-Canvas dLLM** *(From-scratch)* | `GSAI-ML/LLaDA-8B-Instruct` | `llada` (full) | `08b83a6feb34df1a6011b80c3c00c7563e963b07` | `126336` | `[126081, 126348]` | `false` | `4.57.6` |
| **Full-Canvas dLLM** *(Base)* | `GSAI-ML/LLaDA-8B-Base` | `llada` (full) | `r6_protocol.yaml` | `126336` | `[126081, 126348]` | `false` | `4.57.6` |
| **Block Diffusion** *(16B MoE, b=32)* | `inclusionAI/LLaDA2.0-mini` | `llada2` (`b=32`) | `dad945cac317da394b390f82c7b40691d8a881ed` | `156895` | `[156892]` | `false` | `4.57.6` |
| **Block Diffusion** *(8B dense, b=32)* | `JetLM/SDAR-8B-Chat-b32` | `sdar` (`b=32`) | `76fd4333a0c7e14a92e9873f05c295fd6954991a` | `151669` | `[151645, 151643]` | `false` | **`4.52.4`** *(yêu cầu `flash_attn`)* |
| **AR Twin** *(Instruct)* | `Qwen/Qwen2.5-7B-Instruct` | `ar` | `r6_protocol.yaml` | — | `[151643, 151645]` | — | `4.57.6` |
| **AR Twin** *(Base)* | `Qwen/Qwen2.5-7B` | `ar` | `r6_protocol.yaml` | — | `[151643, 151645]` | — | `4.57.6` |
| **AR Twin** *(Instruct)* | `meta-llama/Llama-3.1-8B-Instruct` | `ar` | `r6_protocol.yaml` | — | `[128001, 128008, 128009]` | — | `4.57.6` |
| **AR Twin** *(Base)* | `meta-llama/Meta-Llama-3.1-8B` | `ar` | `r6_protocol.yaml` | — | `[128001]` | — | `4.57.6` |

*(Ghi chú: `inclusionAI/LLaDA2.0-flash` revision `744c3f8c6c8317d2377d6d16d8a3d4be2caef563` vẫn có cấu hình dự phòng trong `configs/r6_protocol.yaml` và `scripts/run_order_control.py`, nhưng tiếp tục giữ ngoài bảng chính để tập trung ngân sách vào 10 checkpoint lõi trên A100 40GB.)*

### 1.2 Bộ Đánh giá Độc lập (`Option A LOCKED` — Ngoài cả hai họ Qwen/Dream và Llama/LLaDA)

| Vai trò | Model / Công cụ | Nhiệm vụ & Tiêu chuẩn Cổng |
| :--- | :--- | :--- |
| **Embedder chính (`InfChat`)** | `BAAI/bge-m3` | `Mean Pairwise Cosine (clean) ↓` & `SymValidPair ↑`. |
| **Cross-Embedder Audit #1** | `intfloat/e5-large-v2` | Bất biến thứ hạng (`Spearman rho = 0.9813`, `p < 10^-20` ở `E6 V2`). |
| **Cross-Embedder Audit #2** | `facebook/contriever` | Bất biến thứ hạng (`Spearman rho = 0.9190`, `p < 10^-12` ở `E6 V2`). |
| **NLI Synonym & Idea Audit** | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | Kiểm tra đáp án đồng nghĩa bị bỏ sót (`CovQA`) & `NLI-Distinct Idea Clusters` (`InfChat`). |
| **External Fluency (`GeoPPL`)** | `mistralai/Mistral-7B-v0.3` | Đo độ trôi chảy văn bản độc lập ngoài 2 họ mô hình sinh. |
| **Option A Strong Judge #1 *(Open-Weight 70B)*** | `Qwen/Qwen2.5-72B-Instruct` hoặc `meta-llama/Llama-3.3-70B-Instruct` *(khóa rõ API/quantization & chi phí trước `test_unseen`)* | **`NoveltyBench-style functional-equivalence evaluation`** (`distinct_k` + `utility_k`). Hiệu chuẩn **SỚM** (song song Gate B1/Phase B2) trên tập nhãn người công khai của NoveltyBench (kiểm tra rõ provenance: pairwise Accuracy/F1 vs complete partition ARI) + `12/12` regression gate + **shuffled-order ARI**. |
| **Option A Strong Judge #2 *(Frontier API)*** | Frontier API model khác họ (`GPT-4o` / `Gemini`, pin revision & decoding settings) | Hiệu chuẩn độc lập trên cùng dữ liệu NoveltyBench + `12/12` regression gate + **shuffled-order ARI**; báo cáo **Cross-Judge ARI / Spearman** và **disagreement cases** trên 100% `test_unseen InfChat`. *(Không chọn judge dựa trên kết quả của method.)* |

---

## 2. Phạm vi Dữ liệu, Quản trị Split & Quy tắc Prompt

### 2.1 Quản trị Split Nghiêm ngặt ([configs/split_manifest.json](../../configs/split_manifest.json), `seed = 42`)

| Bộ dữ liệu | Tệp đóng băng | Tổng số câu | `dev_touched` *(chỉ debug/FM3-4)* | `val_unseen` *(Phase A + Phase B)* | `test_unseen` *(KHÓA CHO PHASE C)* | Mục đích đo |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`CoverageQA`** | [data/frozen/coverageqa.jsonl](../../data/frozen/coverageqa.jsonl) | `145` | `30` (`fm4 = 10`) | **`20`** | **`95`** (`0` rò rỉ) | Độ phủ tri thức đa đáp án (factual multi-answer reachability). |
| **`INFINITY-CHAT100`** | [data/frozen/infinity_chat100.jsonl](../../data/frozen/infinity_chat100.jsonl) | `100` | `30` (`fm4 = 10`) | **`20`** | **`50`** (`0` rò rỉ) | Đa dạng ý tưởng mở (*Artificial Hivemind* open-ended diversity). |
| **`Short-Answer Suite`** | [data/short_answer_suite.jsonl](../../data/short_answer_suite.jsonl) | `24` *(+ `30` `short_test_30` Phase C)* | — | **`24`** (`5` nhóm: `one_line_title=5`, `one_sentence=5`, `single_entity=5`, `numeric_qa=5`, `three_item_list=4`) | **`30`** *(tạo & khóa ở Wave 0 trước Phase C)* | Guardrail chống "gian lận tăng độ dài / chặn `<eos>` mù". |
| **`PopQA Stratified`** | [data/frozen/popqa_stratified.jsonl](../../data/frozen/popqa_stratified.jsonl) | `200` | `200` *(đã đóng FM-3)* | `0` | `0` | Đối chứng âm FM-3 (`R-THR = 0.990/1.092, p > 0.74`); không đưa vào bảng chính. |

### 2.2 Ngân sách Giải mã & Chuẩn Prompt Thống nhất (`Native BF16`)

| Tác vụ | Độ dài Canvas (`L`) | Bước chuẩn (`T = L/2`) | `K` lấy mẫu | Nhiệt độ (`temperature`, `top_p`) | Quy tắc Prompt (`V3.4.2` Khóa cứng) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`CoverageQA`** | `64` | `32` (`NFE = 32`) | `K = 8` chính; `K = 32` cho lát cắt scaling | **`0.6`** & **`1.0`** (`top_p = 0.95`) | `unified_fewshot` (đồng nhất 100% giữa Base/Inst/Block/AR). |
| **`INFINITY-CHAT100`** | `128` | `64` (`NFE = 64`) | `K = 8` | **`0.6`** & **`1.0`** (`top_p = 0.95`) | **Khóa `chat_template`** cho mọi Instruct/Chat model (gồm `LLaDA2` & `SDAR`); `unified_fewshot` chỉ cho `Base`. |
| **`Short-Answer Suite / Test`** | `64` | `32` (`NFE = 32`) | `K = 8` | **`0.6`** & **`1.0`** (`top_p = 0.95`) | **Khóa `chat_template`** cho mọi Instruct/Chat model. |
| **Block Diffusion (`b=32`)** | `64` (`CovQA`) / `128` (`InfChat`) | `32` (`16`/block) / `64` (`16`/block) | `K = 8` & `K = 32` (`CovQA`) | **`0.6`** & **`1.0`** (`top_p = 0.95`) | `unified_fewshot` (`CovQA`); **`chat_template`** (`InfChat` & `short`). |
| **Decoupled Temp Factorial (`Gate B1`)** | `64` | `32` | `K = 8` (đủ 8 ô) & `K = 32` (lát cắt cố định `T_rank`) | **`T_rank ∈ {0.6, 1.0}`** (`pre-top-p`), **`T_sample ∈ {0.6, 1.0}`** (`top_p = 0.95`) | `unified_fewshot` trên `LLaDA-Inst` (`CovQA`); tất cả 8 ô dùng cùng chuẩn `pre-top-p` ranking. |

---

## 3. Hệ thống Metric & Kiểm định Thống kê (`4 Tầng Chuẩn hóa V3.4.2`)

### Tầng A — Metric Bảng Kết quả Chính (*Paper Main Tables*)
Đơn vị thống kê luôn là **prompt** (tính theo từng prompt với mẫu số đúng bằng $K$, rồi lấy trung bình qua $N$ prompt):

| Tác vụ | Metric chính | Định nghĩa & Nguồn code |
| :--- | :--- | :--- |
| **`CoverageQA`** | **`Coverage Recall@K ↑`**, `Distinct Groups ↑`, `Per-Draw Accuracy ↑`, `Empty Rate ↓` | [src/metrics/knowledge.py](../../src/metrics/knowledge.py): `Recall@K` = số nhóm đúng phân biệt / $G_q$; `Per-Draw Accuracy` = tỷ lệ lượt khớp đáp án đúng trong $K$ lượt (mẫu số luôn là $K$). |
| **`INFINITY-CHAT100`** | **`Mean Pairwise Cosine (clean) ↓`**, `Clean Response Rate ↑`, **`SymValidPair ↑`**, **`NoveltyBench distinct_k / utility_k ↑`**, `Empty Rate ↓` | [src/metrics/h1_h2.py](../../src/metrics/h1_h2.py): Cosine `BGE-M3` trên cặp clean ($\ge 3$ từ, không từ chối giả, `Rep4 < 5%`); `distinct_k` & `utility_k` từ 2 Strong Judges (`Option A`). |
| **`Short-Answer Suite / Test`** | **`Strict Compliance ↑`**, `ShortOvershoot ↓` | [src/metrics/short_answer.py](../../src/metrics/short_answer.py): Tỷ lệ phản hồi thỏa toàn bộ ràng buộc định dạng/độ dài/đáp án. |
| **Chất lượng & Chi phí** | **`Rep-4% ↓`**, **`GeoPPL ↓`**, **`Mean NFE`** | `Rep-4 = 1 − (# 4-gram phân biệt / tổng # 4-gram)` trung bình theo prompt; `GeoPPL` (`Mistral-7B-v0.3`); báo cáo `Mean NFE` thực tế (quan trọng với `DAEDAL`). |

### Tầng B — Metric Tách Bạch & Kiểm chứng Minh bạch (`Option A`)
- **Prompt-Matched Equal-Hit Rarefaction:** Với mỗi prompt $q$ có $h_A(q), h_B(q) > 0$, lấy mẫu lặp `5,000` lần đúng $m_q = \min(h_A(q), h_B(q))$ lượt đúng từ mỗi decoder. **Bắt buộc báo cáo kèm:**
  - $N_{\mathrm{common}} = |\{q: h_A(q) > 0,\ h_B(q) > 0\}|$ (số prompt thuộc common-support),
  - **$N_{\mathrm{informative}} = |\{q: \min(h_A(q), h_B(q)) \ge 2\}|$** (vì prompt chỉ có $m_q = 1$ không mang thông tin về within-valid diversity) + phân phối của $m_q$ & sensitivity analysis theo ngưỡng support.
- **`K = 8 → 32` Scaling & `4-Chunk K=8` Stability:** Hoán vị `500` lần ở `K = 8, 16, 24, 32` ([scripts/analyze_b0_closure.py](../../scripts/analyze_b0_closure.py)).
- **`E6 V2` + `Option A` Calibrated Multi-Evaluator Audit:** (1) `3` embedders (`BGE-M3`, `E5-large-v2`, `Contriever`), (2) `DeBERTa-v3-large` NLI-Ideas, (3) `2` Strong LLM Judges (`NoveltyBench-style protocol`) hiệu chuẩn **sớm** trên nhãn người công khai của NoveltyBench (đúng metric theo provenance: pairwise Accuracy/F1 vs complete partition ARI) + `12/12` regression test + shuffled-order ARI, (4) **Công khai 100% tệp JSONL đầu ra `test_unseen`** + Qualitative Appendix. *(Diễn giải rõ: `CovQA` là primary ground-truth evidence; `InfChat` là complementary multi-evaluator evidence, không claim "human-validated".)*

### Tầng C — Chẩn đoán Cơ chế Quỹ đạo (`0 CU` + Logging `0` Extra NFE trong `Gate B1`)
- **`Earliest EOS Commit Step` vs `Boundary EOS Commit Step` *(Tách rõ ở `V3.4.2-Final`)*:**
  - `earliest_eos_commit_step`: $\min_{i: y_i = \mathrm{EOS}} \tau(i)$ (khi `<eos>` đầu tiên xuất hiện theo thời gian).
  - `boundary_eos_commit_step`: $\tau(\min\{i: y_i = \mathrm{EOS}\})$ (khi `<eos>` quyết định ranh giới câu kết quả được commit — tương ứng cột `First EOS Step` cũ).
- **Per-Draw `EOS-before-Pos0 Rate` & `EOS-before-Content Rate`:** Tính trực tiếp trên từng draw hợp lệ thay vì so sánh 2 trung bình khác tập mẫu.
- **Length-Stratified `H_order`, `Common-Support Size` & `Early-Window Content Diversity` $D_t$:**
  - Gắn cờ `ActLen < 8` cho `LockIn Act@4`; báo cáo `H_order (bits)` phân tầng theo `ActLen` kèm số vị trí & số cặp trajectory thực sự đóng góp.
  - Đo trực tiếp đa dạng sự kiện commit nội dung sớm $E_t^{(k)} = \{(i, y_i) : \tau_i^{(k)} \le t,\ i\text{ is content}\}$ qua $D_t = 1 - \frac{2}{K(K-1)}\sum_{a<b} J(E_t^{(a)}, E_t^{(b)})$.
- **Candidate-Level Empirical Acceptance $\hat{a}(B)$ *(Mới cho `Gate B1`, `0` extra NFE)*:** Ghi histogram gọn theo `(step, prob_bin, is_stop_candidate, is_eligible, is_selected, is_selected_by_det)` ngay trong vòng lặp sampler để ước lượng đúng mẫu số $\hat{a}(B) = \#\text{Committed in }B / \#\text{Sampled in }B$ (không dùng log `.npz` cũ chỉ chứa ô đã commit).
- **Local Realized Commitment-Set Displacement $d_t$ *(Mới cho `Gate B1 / Phase B2`)*:** $d_t(S_t, S_t^{\mathrm{det}}) = 1 - |S_t \cap S_t^{\mathrm{det}}| / k_t$ tính **tại đúng cùng canvas state $z_t$ và cùng tập candidates** (phân biệt rõ *local displacement* với *trajectory displacement*), kèm **wall-clock runtime** song song với `NFE`.

### Tầng D — Chuẩn Kiểm định Thống kê Phân tầng ([src/metrics/stats.py](../../src/metrics/stats.py))
- **Khoảng tin cậy 95%:** Bootstrap ghép cặp theo prompt `5,000` lần (`seed = 42`).
- **Kiểm định giả thuyết:** Paired sign-flip permutation test `10,000` lần với sàn Monte Carlo **`(b + 1) / (B + 1)`** (`p >= 1/10001`).
- **Hierarchical Confirmatory Families (khóa trước khi mở `test_unseen`):**
  1. *Primary:* `Coverage Recall@8` (`Method vs C00` và `Method vs Strongest Validation Comparator` — Holm-Bonferroni khóa trước).
  2. *Key Secondary:* `Equal-Hit Rarefaction` (kèm $N_{\mathrm{common}}, N_{\mathrm{informative}}$).
  3. *Quality Safeguard:* **Paired Bootstrap Non-Inferiority** trên `Per-Draw Accuracy` với margin $\delta_{\mathrm{NI}} = -0.03$ (`ci_low >= -0.03` là tiêu chuẩn confirmatory trên **Phase C `n=95`**; không dùng shifted sign-flip permutation, và trên `val_unseen n=20` chỉ dùng point estimate `ΔAcc >= -0.03` + CI minh bạch).
  4. *Mechanism Contrasts:* Kiểm định prompt-level interaction $I_r(q) = [R_{r,1,1}(q)-R_{r,1,0}(q)] - [R_{r,0,1}(q)-R_{r,0,0}(q)]$ kèm CI 95% (không chỉ trừ tổng distinct groups).
  5. *Generalization & Exploratory:* `SymValidPair`, `NoveltyBench-style distinct_k / utility_k`, `K=32` scaling, và nhánh P2 tùy chọn.

---

## 4. Bản đồ Mã nguồn, Kiểm thử & Tài nguyên

- **Các module lõi hiện có (`90/90` unit tests PASS):**
  - [src/llada_sampler.py](../../src/llada_sampler.py): `generate_llada_batch`, `_sample_block_predictions`, `select_nonstop_positions`, `compute_step_alg_temp`, hỗ trợ sẵn `maskgit_plus`, `tpp`, `egi`, `topk_margin`, `entropy`, `explicit_ltr`, `origin`, `semi_ar_b32`.
  - [src/model_loader.py](../../src/model_loader.py): `generate_dream_batch`, `_generate_dream_custom_batch`, `generate_dream_semi_ar_batch`, `generate_ar_batch`.
  - [src/block_order_sampler.py](../../src/block_order_sampler.py): `generate_block_order_batch` cho `sdar` & `llada2`.
  - [src/daedal_sampler.py](../../src/daedal_sampler.py) & [src/ws5_samplers.py](../../src/ws5_samplers.py): `DAEDAL`, `EOSER`, `TAPS`, `apply_pos0_stop_veto`, `ASS`.
  - [src/metrics/stats.py](../../src/metrics/stats.py) & [src/metrics/trajectory.py](../../src/metrics/trajectory.py): `bootstrap_ci`, `paired_permutation_test`, `holm_bonferroni`, `safe_decode_ids`, `H_order`, `rho_LTR`.
  - [scripts/run_phase_b_stage1_colab.py](../../scripts/run_phase_b_stage1_colab.py) & [scripts/launch_colab_stage1.sh](../../scripts/launch_colab_stage1.sh): Pipeline Colab A100 tự động `uv` env (`torch==2.6.0+cu124`, `flash_attn v2.7.4.post1`, switch `transformers` `4.57.6 ↔ 4.52.4`).
- **Tài nguyên tính toán còn lại (tính đến `2026-12-11`):** **`137.35 CU`** trên Colab A100-SXM4-40GB + Local Tesla T4 / CPU `0 CU`.
