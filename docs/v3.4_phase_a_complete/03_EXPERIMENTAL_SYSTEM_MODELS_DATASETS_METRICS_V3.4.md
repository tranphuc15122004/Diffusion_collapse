# 03. Hệ thống Thực nghiệm & Phạm vi Kỹ thuật Toàn diện (`V3.4`: Models, Datasets, Metrics, Infra)

> **Mục tiêu tài liệu:** Đặc tả đầy đủ và khớp 100% với mã nguồn + cấu hình đang chạy ([configs/r6_protocol.yaml](../../configs/r6_protocol.yaml), [configs/split_manifest.json](../../configs/split_manifest.json), `src/`, `scripts/`) cho mọi thành phần liên quan của hệ thống thực nghiệm `V3.4`.

---

## 1. Phạm vi Mô hình (`10` Checkpoint Active + `5` Neutral Evaluators)

Hệ thống mở rộng từ `8` checkpoint ở V3.3 lên **`10` checkpoint chính** trải rộng trên **3 mô thức kiến trúc**, bảo đảm đối chứng đồng thời ở 3 chiều (*same-weight decoders* × *Base vs Instruct* × *dLLM vs parameter-matched AR* × *Full-Canvas vs Block Diffusion*):

### 1.1 Mô hình Sinh (`Generators` — toàn bộ chạy `Native BF16` trên `NVIDIA A100-SXM4-40GB`)

| Nhóm kiến trúc | Model ID (HuggingFace) | Arch / Block | Vai trò trong Paper | `mask_token_id` | `stop_token_ids` | `shift_logits` | `transformers` pin |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Full-Canvas dLLM** *(khởi tạo từ AR Qwen2.5)* | `Dream-org/Dream-v0-Instruct-7B` | `dream` (full) | Mô hình chính (Phase A/B/C): lỗi `TAPS`, `EOSER`, order control, method. | `151666` | `[151643, 151645]` | `true` | `4.57.6` |
| **Full-Canvas dLLM** *(Base)* | `Dream-org/Dream-v0-Base-7B` | `dream` (full) | Đối chứng trước RLHF ở `T=0.6` & `T=1.0`. | `151666` | `[151643, 151645]` | `true` | `4.57.6` |
| **Full-Canvas dLLM** *(huấn luyện từ đầu)* | `GSAI-ML/LLaDA-8B-Instruct` | `llada` (full) | Mô hình chính (Phase A/B/C): trần độ phủ, `Frac EOS Argmax = 0.941` (`Pos0 = 1.46 bits`), `T=1.0 × Order-Only` `22→48`. | `126336` | `[126081, 126348]` | `false` | `4.57.6` |
| **Full-Canvas dLLM** *(Base)* | `GSAI-ML/LLaDA-8B-Base` | `llada` (full) | Đối chứng trước RLHF ở `T=0.6` & `T=1.0` (`Frac EOS Argmax = 0.000`, `Pos0 = 1.81/3.53 bits`). | `126336` | `[126081, 126348]` | `false` | `4.57.6` |
| **Block Diffusion** *(16B MoE, b=32)* | `inclusionAI/LLaDA2.0-mini` | `llada2` (`b=32`) | Tổng quát hóa sang block diffusion 2025–2026 (khóa cứng `1.000`, phá băng `17→24`). | `156895` | `[156892]` | `false` | `4.57.6` |
| **Block Diffusion** *(8B dense, b=32)* | `JetLM/SDAR-8B-Chat-b32` | `sdar` (`b=32`) | Tổng quát hóa sang block diffusion AR-adapted (khóa `0.936`, biên độ margin dốc). | `151669` | `[151645, 151643]` | `false` | **`4.52.4`** *(cần `LossKwargs` + `flash_attn`)* |
| **AR Twin** *(Instruct)* | `Qwen/Qwen2.5-7B-Instruct` | `ar` | Tham chiếu đồng backbone cho `Dream-Inst` ở cả `T=0.6` & `T=1.0`. | — | `[151643, 151645]` | — | `4.57.6` |
| **AR Twin** *(Base)* | `Qwen/Qwen2.5-7B` | `ar` | Tham chiếu đồng backbone cho `Dream-Base` ở cả `T=0.6` & `T=1.0`. | — | `[151643, 151645]` | — | `4.57.6` |
| **AR Twin** *(Instruct)* | `meta-llama/Llama-3.1-8B-Instruct` | `ar` | Tham chiếu đồng quy mô cho `LLaDA-Inst` ở cả `T=0.6` & `T=1.0`. | — | `[128001, 128008, 128009]` | — | `4.57.6` |
| **AR Twin** *(Base)* | `meta-llama/Meta-Llama-3.1-8B` | `ar` | Tham chiếu đồng quy mô cho `LLaDA-Base` ở cả `T=0.6` & `T=1.0`. | — | `[128001]` | — | `4.57.6` |

*(Ghi chú: `inclusionAI/LLaDA2.0-flash` có sẵn cấu hình dự phòng trong `r6_protocol.yaml` nhưng chưa bật ở Stage 1 vì `LLaDA2.0-mini` và `SDAR-8B-Chat-b32` đã cho tín hiệu cơ chế hoàn chỉnh trong phạm vi A100 40GB.)*

### 1.2 Mô hình Đánh giá Độc lập (`Independent Neutral Evaluators` — ngoài cả hai họ Qwen/Dream và Llama/LLaDA)

| Vai trò | Model ID | Dùng cho |
| :--- | :--- | :--- |
| **Embedder chính (`InfChat`)** | `BAAI/bge-m3` | `Mean Pairwise Cosine ↓` & `SymValidPair ↑`. |
| **Cross-Embedder Audit #1 (`E6 V2`)** | `intfloat/e5-large-v2` | Xác minh bất biến thứ hạng ($\rho = 0.9813$, $p < 10^{-20}$). |
| **Cross-Embedder Audit #2 (`E6 V2`)** | `facebook/contriever` | Xác minh bất biến thứ hạng ($\rho = 0.9190$, $p < 10^{-12}$). |
| **NLI Synonym & Idea Audit (`E6 V2`)** | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | Kiểm tra đáp án đồng nghĩa bị bỏ sót (`0/76` trên `LLaDA C11`) & `NLI-Distinct Idea Clusters`. |
| **External Fluency (`GeoPPL`)** | `mistralai/Mistral-7B-v0.3` | Đo độ trôi chảy độc lập ngoài hai họ mô hình sinh. |

---

## 2. Phạm vi Dữ liệu, Quản trị Split & Ngân sách Giải mã

### 2.1 Quản trị Split Nghiêm ngặt ([configs/split_manifest.json](../../configs/split_manifest.json), `seed = 42`)

| Bộ dữ liệu | Tệp đóng băng | Tổng số câu | `dev_touched` *(chỉ debug/FM3-4)* | `val_unseen` *(Phase A/B)* | `test_unseen` *(KHÓA CHO PHASE C)* | Mục đích đo |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`CoverageQA`** | [data/frozen/coverageqa.jsonl](../../data/frozen/coverageqa.jsonl) | `145` | `30` (`fm4 = 10`) | **`20`** | **`95`** (`0` rò rỉ) | Độ phủ tri thức đa đáp án (factual multi-answer reachability). |
| **`INFINITY-CHAT100`** | [data/frozen/infinity_chat100.jsonl](../../data/frozen/infinity_chat100.jsonl) | `100` | `30` (`fm4 = 10`) | **`20`** | **`50`** (`0` rò rỉ) | Đa dạng ý tưởng mở (*Artificial Hivemind* open-ended diversity). |
| **`Short-Answer Suite`** | [data/short_answer_suite.jsonl](../../data/short_answer_suite.jsonl) | `24` *(+ `30` `short_test` Phase C)* | — | **`24`** (`5` nhóm: `one_line_title=5`, `one_sentence=5`, `single_entity=5`, `numeric_qa=5`, `three_item_list=4`) | **`30`** *(khóa trước khi chạy Phase C)* | Guardrail chống "gian lận tăng độ dài / chặn `<eos>` mù". |
| **`PopQA Stratified`** | [data/frozen/popqa_stratified.jsonl](../../data/frozen/popqa_stratified.jsonl) | `200` | `200` *(đã đóng FM-3)* | `0` | `0` | Đối chứng âm FM-3 (`R-THR = 0.990/1.092, p > 0.74`); **không đưa vào bảng chính**. |

### 2.2 Ngân sách Giải mã & Quy tắc Khớp Chuẩn (`Native BF16`)

| Tác vụ | Độ dài Canvas (`L`) | Số bước chuẩn (`T = L/2`) | Kiểm tra độ nhạy (`T = L`) | `K` lấy mẫu | Nhiệt độ (`temperature`, `top_p`) | Prompt Format |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`CoverageQA`** | `64` | `32` (`NFE = 32`) | `64` (`NFE = 64`) | `K = 8` chính; `K = 32` cho scaling & Card 2 | **`0.6`** & **`1.0`** (`top_p = 0.95`) | `unified_fewshot` (đồng nhất AR/dLLM/Base/Inst). |
| **`INFINITY-CHAT100`** | `128` *(nhất quán 100% với toàn bộ `.npz` đã chạy)* | `64` (`NFE = 64`) | `128` (`NFE = 128`) | `K = 8` | **`0.6`** & **`1.0`** (`top_p = 0.95`) | `chat_template` cho Instruct; `unified_fewshot` cho Base. |
| **`Short-Answer Suite`** | `64` | `32` (`NFE = 32`) | — | `K = 8` | **`0.6`** & **`1.0`** (`top_p = 0.95`) | `chat_template` cho Instruct. |
| **Block Diffusion (`Card 2`)** | `64` (`2` block × `b=32`) | `32` (`16` steps/block, `NFE = 32`) | — | `K = 32` (chấm ở `8, 16, 24, 32`) | `0.6` (`top_p = 0.95`), `alg_temp ∈ {0.0, 0.20}` | `unified_fewshot` (khớp tuyệt đối với full-canvas `CovQA`). |

---

## 3. Hệ thống Metric & Kiểm định Thống kê (`4 Tầng Chuẩn hóa`)

### Tầng A — Metric cho Bảng Kết quả Chính của Paper (*Paper Main Tables*)
Đơn vị thống kê luôn là **prompt** (tính theo prompt với mẫu số đúng bằng $K$, rồi lấy trung bình qua các prompt):

| Tác vụ | Metric chính | Định nghĩa chính xác & Nguồn code |
| :--- | :--- | :--- |
| **`CoverageQA`** | **`Coverage Recall@K ↑`** + `Distinct Groups ↑` + `Per-Draw Accuracy ↑` + `Empty Rate ↓` | `Recall@K` = số nhóm đáp án đúng phân biệt tìm được trong $K$ lượt / tổng số nhóm tham chiếu $G_q$ ([src/metrics/knowledge.py](../../src/metrics/knowledge.py)). `Per-Draw Accuracy` = tỷ lệ lượt khớp đáp án đúng trong $K$ lượt (mẫu số luôn là $K$, kể cả lượt rỗng/sai). |
| **`INFINITY-CHAT100`** | **`Mean Pairwise Cosine (clean) ↓`** + `Clean Response Rate ↑` + `SymValidPair ↑` + `Empty Rate ↓` | Cosine trên vector `BGE-M3` chuẩn hóa L2 giữa mọi cặp phản hồi phân biệt cùng qua bộ lọc clean text-only ($\ge 3$ từ, không từ chối giả, `Rep4 < 5%`). `SymValidPair` kết hợp tỷ lệ cặp clean với độ khác biệt $1 - \cos$ ([src/metrics/h1_h2.py](../../src/metrics/h1_h2.py)). |
| **`Short-Answer Suite`** | **`Strict Compliance ↑`** | Tỷ lệ phản hồi thỏa toàn bộ ràng buộc định dạng/độ dài/đáp án theo chuẩn strict ([src/metrics/short_answer.py](../../src/metrics/short_answer.py)). |
| **Chất lượng & Chi phí** | **`Rep-4% ↓`** + `GeoPPL ↓` + **`NFE`** | `Rep-4 = 1 − (# 4-gram phân biệt / tổng # 4-gram)` trung bình theo prompt; `GeoPPL` bằng `Mistral-7B-v0.3`; báo cáo `NFE` thực tế. |

### Tầng B — Metric Tách Bạch & Kiểm chứng Công bằng (*Decomposition & Fairness Audit*)
- **Prompt-Matched Equal-Hit Rarefaction:** Với mỗi prompt $q$ có số lượt đúng $h_A(q), h_B(q) > 0$, lấy mẫu lặp `5,000` lần đúng $m_q = \min(h_A(q), h_B(q))$ lượt đúng từ mỗi decoder để so số nhóm phân biệt ở **cùng ngân sách hit** (loại bỏ hoàn toàn nhiễu accuracy/empty).
- **`K = 8 → 32` Scaling & `4-Chunk K=8` Exchangeable Stability:** Chia `K = 32` thành 4 khối độc lập `8` lượt + tính trung bình hoán vị `500` lần ở `K = 8, 16, 24, 32` ([scripts/analyze_b0_closure.py](../../scripts/analyze_b0_closure.py)).
- **`E6 V2` 4-Tier Audit:** 4-matcher sensitivity (`0.53%`), alias-free `UniqueNormAnswers`, `DeBERTa-v3-large` NLI (`0/76` missed), và 3-embedder Spearman rank invariance (`0.919–0.981`).

### Tầng C — Hệ thống Chẩn đoán Cơ chế Quỹ đạo Mới (`V3.4` — [scripts/analyze_stage1_trajectories.py](../../scripts/analyze_stage1_trajectories.py))
Tính `0-CU` trực tiếp từ các tệp `.npz` quỹ đạo đã lưu:

| Chỉ số cơ chế | Công thức / Định nghĩa chính xác | Ý nghĩa chẩn đoán |
| :--- | :--- | :--- |
| **`LockIn Act@4`** | Jaccard trung bình theo cặp (giữa các lượt $K$) của tập `4` vị trí **tiền-`<eos>`** được mở khóa sớm nhất. | Đo mức độ khóa cứng trật tự mở khóa phần nội dung hoạt động (`1.000` = mở y hệt nhau mọi lượt). |
| **`LockIn All@4`** | Như trên nhưng tính trên toàn bộ canvas `0..L-1` (gồm cả vùng hậu-`<eos>`). | Phát hiện trường hợp mọi lượt mở khóa sớm vùng đệm `<eos>` phía sau. |
| **`H_order (bits)`** & **`rho_LTR`** | Entropy thứ tự mở khóa (bits) và tương quan Spearman với thứ tự trái-sang-phải trên phần tiền-`<eos>` ([src/metrics/trajectory.py](../../src/metrics/trajectory.py)). | Phân biệt mở khóa tất định (`H_order → 0`) vs linh hoạt (`H_order > 1.5`). |
| **`First EOS Step`**, **`ActLen`**, **`Pos0 EOS`** | Bước trung bình commit `<eos>` đầu tiên, độ dài hoạt động tiền-`<eos>` (tokens), và tỷ lệ `<eos>` rơi đúng vị trí `0`. | Kiểm tra rò rỉ gián tiếp sang thời điểm dừng (`delta_first_eos_step`) và sập rỗng `pos-0`. |
| **`Branch DiffGrp` / `Branch SameGrp`** | Bước khử nhiễu sớm nhất mà hai lượt hợp lệ chạm **nhóm đáp án khác nhau** (vs **cùng nhóm**) bắt đầu phân tách ở tập `(pos, token)` đã mở. | Chứng minh thời điểm nhánh đáp án được quyết định (`step 1.06` vs `step 16.00`). |
| **`Step1 H_mask (bits*)` & Gate M0 Probe** | `Step1 H_mask` lưu **bits (`log2`)**, nhưng trộn `raw`/`post-T` và bị pha loãng bởi `<eos>`. Probe đồng chuẩn ([scripts/probe_step1_entropy.py](../../scripts/probe_step1_entropy.py)) đo `pos0_bits`, `non_eos_slots_bits`, và `frac_eos_argmax`. | Phân tách `<eos>` canvas dominance (`0.66–0.94` trên Instruct vs `0.00` Base) khỏi entropy thực tại `pos0` (`1.46 bits` ở `LLaDA-Inst T=0.6`). |
| **`frac_changed` (Card 2)** | Tỷ lệ vị trí trên canvas có `unmask_step` khác nhau giữa nhánh control và nhánh order-only ở cùng seed/prompt. | Xác nhận phép can thiệp thứ tự có thực sự thay đổi lịch trình mở khóa hay bị confidence margin áp đảo (`SDAR = 9.6%` vs `Dream = 92.9%`). |

### Tầng D — Chuẩn Kiểm định Thống kê ([src/metrics/stats.py](../../src/metrics/stats.py))
- **Khoảng tin cậy 95%:** Bootstrap ghép cặp theo prompt `5,000` lần (`seed = 42`).
- **Kiểm định giả thuyết:** Paired sign-flip permutation test `10,000` lần với công thức **Monte Carlo floor `(b + 1) / (B + 1)`** (không bao giờ báo `p = 0.0` giả tạo; sàn tối thiểu `1/10001 ≈ 0.0001`).
- **Hiệu chỉnh đa kiểm định:** **Holm-Bonferroni (`p_holm`)** cho các họ đối chứng chính.

---

## 4. Phạm vi Hạ tầng Mã nguồn, Kiểm thử & Tài nguyên Tính toán

### 4.1 Bản đồ Mã nguồn Cốt lõi Đã Nâng cấp
- **Samplers & Loaders (`src/`):**
  - [src/model_loader.py](../../src/model_loader.py): Native BF16 loader cho `Dream`, `LLaDA`, `AR` + tích hợp `safe_decode_ids` chống crash token đệm ở `T = 1.0`.
  - [src/llada_sampler.py](../../src/llada_sampler.py): White-box reverse diffusion sampler cho `LLaDA` hỗ trợ `EOSER`, `TAPS`, `select_nonstop_positions`, `compute_step_alg_temp`, `log_sel_entropy`, `safe_decode_ids`.
  - [src/block_order_sampler.py](../../src/block_order_sampler.py): Sampler thuần thứ tự cho block diffusion (`SDAR-8B-Chat-b32`, `LLaDA2.0-mini`) bảo toàn quyết định `<eos>` top-k và ghi đầy đủ quỹ đạo `.npz`.
  - [src/daedal_sampler.py](../../src/daedal_sampler.py) & [src/ws5_samplers.py](../../src/ws5_samplers.py): `DAEDAL`, `EOSER`, `TAPS`, `pos0 stop veto`, `ASS`.
  - [src/metrics/trajectory.py](../../src/metrics/trajectory.py) & [src/metrics/stats.py](../../src/metrics/stats.py): `safe_decode_ids`, `mask_tau_active_pre_eos`, `H_order`, `rho_LTR`, Monte Carlo `(b+1)/(B+1)` floor.
- **Runners & Analyzers (`scripts/`):**
  - [scripts/run_phase_b_stage1_colab.py](../../scripts/run_phase_b_stage1_colab.py): Điều phối `smoke`, `card1_ar_t06`, `card1_dllm_t10`, `card2_full_canvas`, `card2_block_diff`, `card2_llada_fallback_t050`, tự động chuyển `transformers==4.52.4` cho `SDAR` và `4.57.6` cho các model còn lại + dọn HF cache giữa các model.
  - [scripts/launch_colab_stage1.sh](../../scripts/launch_colab_stage1.sh): Tự động xin A100, tạo môi trường cô lập `uv` (`Python 3.12 + torch==2.6.0+cu124 + prebuilt flash_attn v2.7.4.post1` kiểm tra ABI tự động), chạy detached remote chống rớt websocket, `upload_retry`/`download_retry`, luôn sync kết quả từng stage kể cả khi có lỗi.
  - [scripts/run_order_control.py](../../scripts/run_order_control.py): Runner & evaluator cho Card 2 (`4` model, `K = 8..32`, `first_eos_step_shift`, equal-hit rarefaction).
  - [scripts/analyze_matched_temp_control.py](../../scripts/analyze_matched_temp_control.py): Evaluator cho Card 1 (`20` run `val_unseen`, `K=32`, `short_suite`, `14` paired contrasts).
  - [scripts/analyze_stage1_trajectories.py](../../scripts/analyze_stage1_trajectories.py): Evaluator cơ chế quỹ đạo `0-CU` (`Pos0 Step`, `Dream EOS-shift` stratification) cho toàn bộ 20 run Stage 1.
  - [scripts/probe_step1_entropy.py](../../scripts/probe_step1_entropy.py) & [scripts/analyze_block_open_val.py](../../scripts/analyze_block_open_val.py): Probe Gate M0 (`6` dLLMs) và chấm điểm mở rộng `INFINITY-CHAT100 + short_suite` (`Task 5B`).
- **Bộ kiểm thử tự động (`tests/`):** **`82 / 82` tests PASS (`15.83s`)** (`test_metrics.py`, `test_phase_b_stage1_colab.py`, `test_stage1_trajectories.py`, v.v.).

### 4.2 Hồ sơ Chi phí & Thời gian Thực tế Stage 1 (`Colab A100-SXM4-40GB`)

| Stage đã chạy | Số tác vụ (`rc = 0`) | Tổng thời gian GPU thực tế | Kết quả đã sync về local |
| :--- | :---: | :---: | :--- |
| `smoke` (`Qwen`, `LLaDA2`, `SDAR`) | `3/3` | `4.0` phút (`242.7s`) | [timing_smoke.json](../../results/phase_b_stage1_logs/timing_smoke.json) |
| `card1_ar_t06` (`Qwen` + `Llama` Base/Inst, `K=32`, `short`) | `8/8` | `18.7` phút (`1123.4s`) | [results/phase_b_matched_temp/val_unseen/](../../results/phase_b_matched_temp/val_unseen/) |
| `card1_dllm_t10` (`Dream` + `LLaDA` Base/Inst, `K=32`, `short`) | `10/10` | `50.8` phút (`3046.7s`) | [results/phase_b_matched_temp/val_unseen/](../../results/phase_b_matched_temp/val_unseen/) |
| `card2_full_canvas` (`Dream` + `LLaDA` `K=32` paired) | `2/2` | `26.7` phút (`1602.9s`) | [results/phase_b_order_control/val_unseen/](../../results/phase_b_order_control/val_unseen/) |
| `card2_block_diff` (`LLaDA2` + `SDAR` `K=32` paired + eval) | `3/3` | `65.4` phút (`3922.4s`) | [results/phase_b_order_control/val_unseen/](../../results/phase_b_order_control/val_unseen/) |
| **Tổng cộng Stage 1** | **`26/26` PASS** | **~2.76 giờ A100** | **Số dư Colab còn lại: `159.67 CU`** *(đủ dư dả cho cả Phase B & Phase C)* |
