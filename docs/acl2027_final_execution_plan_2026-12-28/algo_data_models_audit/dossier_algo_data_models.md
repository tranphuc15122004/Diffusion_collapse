# Dossier Thẩm Định Thiết Kế Thực Nghiệm (`2× B200`): Thuật Toán `v2` · Tập Dữ Liệu · Hệ Model dLLM

> **Tài liệu nguồn duy nhất cho hội đồng 3 bên (`Astra 6.3` × `Claude Opus 5.5` × `Neon`).** Mọi thông tin trích trực tiếp từ `00_FINAL_STORY_AND_TIERED_EXECUTION_PLAN.md`, `03_NOVELTY_REFT_INFINITY_CHAT_AUDIT.md`, `docs/B200_SERVER_PATHS.md`, `data/frozen/`, và `tables/partner.tex`.

---

## Phần A — Core Insight Đã Khóa (`3–0`) & Giới Hạn Của `SCOUT v1`

- **Phán quyết đồng thuận `3–0` mới nhất (`2026-12-28`):**
  - `REFT` (`arXiv:2605.28295`, Soeun Kim & **Albert No** — cùng tác giả senior với **`EGI` `arXiv:2609.34509`**) + `FFS` (`arXiv:2610.24795`) **đánh sập** phương án lùi về `First-Content-Token Commitment`.
  - **Core Insight mới (2 trụ chỉ MDLM mới có):**
    1. **Latent Branch-Point Alignment (`b`):** điểm sụp bám theo vị trí phân kỳ tự nhiên $b$ của các đáp án hợp lệ ($b>1$ dưới natural shared prefix; ước lượng phi-oracle $\hat{b}$), thay vì cố định token 1 (`REFT`), global $\arg\max H$ (`EGI`), hay slot định trước (`FFS`).
    2. **Bidirectional Late-Context Backward Suppression (`(b, t*)`):** token hậu cảnh / EOS / template được commit *sớm hơn về thời gian* khi `b` còn masked và **nén ngược** phân phối các đáp án hợp lệ ($M_t$, $H_t$, $N_{\mathrm{eff},t}=\exp(H_t)$, collision $C_t=\sum_g \pi_{g,t}^2$) — bất khả thi về cấu trúc trên AR nhân quả (`REFT`).
  - **`Infinity-Chat`:** khóa **`IC-C (Hybrid)`** — ≤2 câu *Boundary Condition* ở Main + 1 bảng Appendix minh bạch (`Distance −0.003/+0.010` n.s., `self-check off 88%/98%`, `prefix +11.96/+12.07 pp` vs full `−3.14/−3.39 pp`, format `94.5%/84.6%`, `0h` GPU mới) + thay slot Main bằng **ĐÚNG `1` tác vụ multi-token phi-factoid có verifier xác định (`#5b`)**.
- **Các điểm yếu đã chứng minh của `SCOUT v1`:**
  1. Dùng proxy cố định **vị trí 1** (sụp khi có required prefix / $b>1$).
  2. `Eq. (3)` dùng linear log-odds `exp(β s)` (không phải Bayes calibration), đè đáp án đúng thứ cấp (`Tesla 7.06% → 0.07%`).
  3. **`List-only` ≈ `Full`** (`64.08/1.85` vs `63.50/1.87`, nhanh `6.6–7.2×`).
  4. **`Prompt-5`** (`2.42/2.36`) thắng `SCOUT` (`1.90/2.26`); **`EGI-16`** thắng `SCOUT-8` (`+0.47/+0.29`); **`Claude-63` held-out** thua `EGI` trên LLaDA (`−0.41 [−0.64, −0.18]`), Dream (`−0.16 [−0.38, 0.06]`); `QAMPARI` LLaDA `EGI 0.849 > SCOUT 0.839`.
  5. Luật chọn `β` nhìn thẳng `EGI` (`tables/grid.tex:35`).
- **Tiền điều kiện `#0` (bắt buộc làm trước mọi thực nghiệm mới):** sửa bug alias `src/metrics/knowledge.py` (`106/3,150` alias trên `40/95` câu `test_unseen`), gỡ ép `rank_chunk_size=1` ở 3 file, thống nhất latency (`1.37s` vs `4.1/4.0s`), xóa ghost `M3`/`LFstart2`, đồng bộ `top-p=0.95` Table 1, cập nhật `kim2026reft` tựa v2, sửa `ICLR 2027 To appear` & ẩn danh `momo4382/QAMPARI`, sửa 3 hình vẽ.

---

## Phần B — Hạ Tầng Mới (`2× B200`) & Danh Mục Model (`docs/B200_SERVER_PATHS.md`)

- **Compute mới xác nhận:** **`2× B200`** (node offline, có thể chạy song song 2 model / 2 arm cùng lúc → **giảm ~50% wall-clock GPU** so với ước tính `1× B200` trước đây!) + máy cục bộ **`1× RTX 3090 (24 GB)`** + **`1× RTX A4000 (16 GB)`**.
- **Tác giả tuyên bố:** *"chúng ta hoàn toàn có thể chạy lại nếu cần thiết, tôi có 2 card B200."*
- **Danh mục model theo `docs/B200_SERVER_PATHS.md` (node offline):**
  - **Full-Canvas MDLMs (đã dùng chính):**
    - `GSAI-ML/LLaDA-8B-Base` & `GSAI-ML/LLaDA-8B-Instruct` (Pair 2)
    - `Dream-org/Dream-v0-Base-7B` & `Dream-org/Dream-v0-Instruct-7B` (Pair 1)
  - **Matched AR Twins (có sẵn tại `/workspace/storage-shared/models/`):**
    - `Qwen/Qwen2.5-7B` & `Qwen/Qwen2.5-7B-Instruct` (Pair 1 — matched cho Dream)
    - `meta-llama/Meta-Llama-3.1-8B` & `meta-llama/Meta-Llama-3.1-8B-Instruct` (Pair 2 — matched cho LLaDA)
  - **Block-Diffusion / dLLM thế hệ 3 *(ghi là tùy chọn trong `B200_SERVER_PATHS.md`, đã từng chạy pilot 20 câu dev ở `tables/partner.tex`)*:**
    - **`inclusionAI/LLaDA2.0-mini`**: block-diffusion; pilot `tables/partner.tex` (chuyển sang random order, 8 draws): `Answers 17→21`, **`Acc 78.1% → 81.3%`** (knowledge floor cao hơn hẳn LLaDA `50.6%` và Dream `65.6%`!), `SVP .132 → .175`.
    - **`JetLM/SDAR-8B-Chat-b32`**: block-diffusion (`block=32`); pilot `tables/partner.tex`: `Answers 21→22`, `Acc 58.8% → 57.5%`, `SVP .063 → .079`. *Lưu ý môi trường:* cần `transformers==4.52.4` (venv tách riêng so với LLaDA/Dream).
  - **Evaluators có sẵn:** `BAAI/bge-m3`, `mistralai/Mistral-7B-v0.3`.
- **Phổ kiến trúc 3 tầng cực đắt giá:**
  - *Full-Canvas MDLM* (`LLaDA-8B`, `Dream-7B`): bidirectional toàn canvas → **backward suppression toàn cục** (kể cả từ EOS/padding ở xa).
  - *Block-Diffusion* (`LLaDA2.0-mini`, `SDAR-8B-Chat-b32`): causal giữa các block, bidirectional **trong từng block** → **backward suppression chỉ xảy ra nội block**, kiểm chứng rạch ròi cơ chế kiến trúc!
  - *Causal AR Twins* (`Qwen2.5-7B`, `Llama-3.1-8B`): causal trái-sang-phải → **zero backward suppression**.
- **Lưu ý hạn nộp:** ACL 2027 ARR `2027-01-04 23:59 AoE` (còn ~7 ngày). Mốc `Clear 4.0` trước đây ước tính `~37–88h B200` (tương đương **`~18.5–44h wall-clock` trên `2× B200`**!), `Strong 4.5` ước tính `~66.5–124h B200` (**`~33–62h wall-clock` trên `2× B200`**).

---

## Phần C — Tập Dữ Liệu Đang Có (`data/frozen/` + Paper) & Ứng Viên Bổ Sung

| Dataset | Trạng thái | Ghi chú thực nghiệm đã biết |
| :--- | :--- | :--- |
| **`CoverageQA`** | Có sẵn (`data/frozen/coverageqa.jsonl`) | `50` dev + `95` test; `87/88` multi-answer có `b=1`; **`47/95` câu overlap cao với dev** (`91%/83%` matched gain); bug `106/3,150` alias cần vá ở `#0`. |
| **`QAMPARI`** | Đã dùng (`500` simple + `86` shared-opening) | Knowledge floor rất thấp (`73/500` LLaDA, `102/500` Dream có ≥1 hit); `86` câu shared-opening chỉ có `14/166` & `30/166` cặp đủ hits, matched CI chứa `0`. |
| **`popqa_stratified.jsonl`** | Có sẵn (`data/frozen/`, `71.7 KB`) | Chưa dùng làm bảng chính trong bản thảo hiện tại. |
| **`short_answer_suite.jsonl` / `short_test_30.jsonl`** | Có sẵn (`data/`, `5.6 KB` / `7.1 KB`) | Bộ phụ trợ nhỏ nội bộ. |
| **`Claude-63` held-out** | Có sẵn (ngoài repo/coauthor hoặc logs) | Đã dùng ở `controls.tex:73`: `SCOUT` thua `EGI` `−0.41` (LLaDA), `−0.16` (Dream). |
| **`Infinity-Chat100`** | Có sẵn (`data/frozen/`, `50` eval) | Khóa `IC-C (Hybrid)`: ≤2 câu Boundary Condition ở Main + 1 bảng Appendix, `0h` GPU mới. |
| **`#3` Natural Shared-Prefix** | Chưa dựng (`N≥60–80`, `0` ép prefix, `0` LLM-gen) | Cần knowledge floor đủ cao trên các model đánh giá. |
| **`#4` Clean Held-Out** | Chưa dựng (`N≥150`, `0%` dev overlap) | Khóa cứng toàn bộ cấu hình trước khi chạy. |
| **`#5b` Multi-token Verifier Task** | Chưa dựng (chọn **ĐÚNG `1`** trong 3) | Ứng viên từ phiên trước: **(1) Countdown / Game-of-24 đa nghiệm**, **(2) Constrained Path/Graph (`12–32` actions)**, **(3) Short Multi-Solution SQL / Python**. |
