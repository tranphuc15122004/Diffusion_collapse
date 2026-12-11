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
| **Option A Strong Judge #1 *(Open-Weight 70B)*** | `Qwen/Qwen2.5-72B-Instruct` hoặc `meta-llama/Llama-3.3-70B-Instruct` *(chạy qua API / quantize kiểm chứng)* | Chấm theo chuẩn **`NoveltyBench v1.1`**: phân hoạch *Functional Equivalence* (`distinct_k`) + `utility_k`. **Bắt buộc đạt `12/12` adversarial gate** (thay `Mistral-7B` chỉ đạt `9/12` ở `E6 V2`). |
| **Option A Strong Judge #2 *(Frontier API)*** | Frontier API model khác họ (`GPT-4o` / `Gemini`) | Kiểm định chéo độc lập theo đúng cùng prompt `NoveltyBench v1.1` + **bắt buộc đạt `12/12` adversarial gate**; đo **Cross-Judge ARI & Spearman** trên 100% `test_unseen` `INFINITY-CHAT100`. |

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
| **Decoupled Temp Probe (`Gate B1`)** | `64` | `32` | `K = 8` & `K = 32` | **`T_rank = 0.6`**, **`T_sample = 1.0`** | Dùng `--rank-temperature 0.6 --temperature 1.0` trên `LLaDA-Inst` (`CovQA`). |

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
- **Prompt-Matched Equal-Hit Rarefaction:** Với mỗi prompt $q$ có $h_A(q), h_B(q) > 0$, lấy mẫu lặp `5,000` lần đúng $m_q = \min(h_A(q), h_B(q))$ lượt đúng từ mỗi decoder để tách thuần túy độ phủ trong nhóm đúng khỏi Accuracy/Empty.
- **`K = 8 → 32` Scaling & `4-Chunk K=8` Stability:** Hoán vị `500` lần ở `K = 8, 16, 24, 32` ([scripts/analyze_b0_closure.py](../../scripts/analyze_b0_closure.py)).
- **`E6 V2` + `Option A` 4-Pillar Audit:** (1) `3` embedders (`BGE-M3`, `E5-large-v2`, `Contriever`), (2) `DeBERTa-v3-large` NLI-Distinct Ideas, (3) `2` Strong `NoveltyBench v1.1` Judges (`12/12` gate + Cross-Judge ARI), (4) **Công khai 100% tệp JSONL đầu ra `test_unseen`** + Bảng đối chiếu nguyên văn (*Qualitative Trajectory Case Studies*).

### Tầng C — Chẩn đoán Cơ chế Quỹ đạo (`0 CU` — [scripts/analyze_stage1_trajectories.py](../../scripts/analyze_stage1_trajectories.py))
- **`EOS Before Pos0 Rate` *(Mới trong `V3.4.2`)*:** Tỷ lệ lượt (hoặc prompt) mà `first_eos_step < pos0_commit_step`, định lượng trực tiếp việc decoder chốt ranh giới `<eos>` trước khi mở khóa token nội dung đầu tiên.
- **`Pos0 Step`:** Bước trung bình vị trí `0` được mở khóa (`unmask_steps[:, 0]`).
- **`H_order (bits)` & Length-Guarded `LockIn Act@4` *(Nâng cấp `V3.4.2`)*:** `LockIn Act@4` chỉ báo cáo không cảnh báo khi `ActLen >= 8`; với `ActLen < 8` (`llada_c00`, `sdar`), chỉ sử dụng `H_order (bits)` và **`order_rank_stability_kendall`** (tính trên phần tử chung tiền-`<eos>` để không phụ thuộc trần độ dài 4).
- **`First EOS Step`**, **`ActLen (tok)`**, **`Pos0 EOS`**, **`Branch DiffGrp` / `Branch SameGrp`**, **`frac_changed`**, và **`Step1 Probe Bits`** (`pos0_bits`, `non_eos_slots_bits`, `frac_eos_argmax`).

### Tầng D — Chuẩn Kiểm định Thống kê ([src/metrics/stats.py](../../src/metrics/stats.py))
- **Khoảng tin cậy 95%:** Bootstrap ghép cặp theo prompt `5,000` lần (`seed = 42`).
- **Kiểm định giả thuyết:** Paired sign-flip permutation test `10,000` lần với sàn Monte Carlo **`(b + 1) / (B + 1)`** (`p >= 1/10001`).
- **Hiệu chỉnh đa kiểm định:** **Holm-Bonferroni (`p_holm`)** theo từng họ đối chứng tách biệt (không gộp họ chẩn đoán vào họ chính).
- **Pre-Registered Accuracy Non-Inferiority *(Mới trong `V3.4.2`)*:** Để khẳng định phương pháp Phase B bảo toàn Accuracy, ngưỡng giới hạn dưới của CI 95% ghép cặp (`method − baseline`) trên `Per-Draw Accuracy` bắt buộc thỏa **`ci_low >= -0.03`** (margin $\delta_{\text{NI}} = -0.03$), kết hợp `One-Sided Paired Non-Inferiority p-value`.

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
