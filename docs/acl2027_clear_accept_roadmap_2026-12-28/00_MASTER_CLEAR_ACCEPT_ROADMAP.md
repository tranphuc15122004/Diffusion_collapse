# 00 — Master Clear Accept Roadmap (Tổng hợp Area Chair: `Astra` + `Sol` + `Neon`)

> **Tài liệu này là bản hợp nhất điều hành** đối chiếu cả 3 lộ trình độc lập ([`Astra`](./reviews/panel_1_astra_gpt63.md), [`Sol` (fallback cho 429 `Opus`)](./reviews/panel_2_sol_gpt62.md), [`Neon`](./reviews/panel_3_neon_gemini4.md)) và kiểm chứng trực tiếp trên mã nguồn/dữ liệu của repository. Mọi điểm bất đồng giữa 3 chuyên gia đều được giải quyết tường minh kèm lý do kỹ thuật.

---

## 1. Phán quyết Chiến lược & Định vị ACL 2027

### Đồng thuận 3/3 chuyên gia: **Analysis-first + Practical Method (Special Theme Track)**
- **Không** chạy đua làm "thuật toán decode thần thánh mới" đối đầu trực diện `EGI` hay `Prism`/`Che`/`Wu` về kiến trúc lấy mẫu phức tạp.
- **Định vị trung tâm:** **ACL 2027 Special Theme Track — *Homogenization and Knowledge Collapse in LLMs***.
- **Cụm từ vận hành chuẩn:** thay vì lạm dụng thuật ngữ triết học/vague *"answer collapse"*, dùng **"decoding-induced answer homogenization"** (đồng nhất hóa đáp án do cơ chế giải mã) với thước đo vận hành rõ ràng (`#Ans`, `R_macro,2@8`, `R_micro,2@8`, `ΔU_{≥2}`, `Ĉ`, `SVP`, `Rep4`).
- **Tái định vị `ListSample` (`OpenFirst-Fast`) thành phát hiện khoa học trung tâm:**  
  Thay vì bị xem là "phản chứng giết chết OpenFirst", sự tương đương giữa `ListSample` (chỉ 2-pass hoàn thành danh sách ứng viên ở `Pos0` rồi lấy mẫu từ `q(v)`) và `OpenFirst` đầy đủ là bằng chứng thực nghiệm sắc nét của **First-Token Sufficiency** (tính đủ của token đầu trong closed-QA ngắn): *một khi tập ứng viên tại vị trí đầu được mở rộng (`T=4`) và tự kiểm chứng (`β=2.5`), phần lớn lợi ích độ phủ đã bị khóa ngay ở token đầu tiên.*
  - Trên **closed-QA ngắn**: trình bày `OpenFirst-Fast` (`ListSample`) như bộ giải mã nhanh, tiết kiệm compute, minh bạch cơ chế.
  - Trên **open-ended (`Infinity-Chat`)**: trình bày `OpenFirst` đầy đủ + nhân tử **`Eq. (5)`** như giải pháp hai chế độ (*two-regime narrative*).
  - **`OpenBranch`**: **chỉ** giữ ở vai trò *conditional prototype / extension* (bước đầu tổng quát hóa sang natural multi-token prefix); **không** đặt cược Clear Accept Main vào kết quả của `OpenBranch`.

### Đề xuất Title, Abstract Framework & 4 Đóng góp Sắc nét
- **Title đề xuất:**  
  > *"Where Do the Other Answers Go? Decoding-Induced Answer Homogenization and First-Token Sufficiency in Masked Diffusion Language Models"*
- **Cấu trúc Abstract (5 câu chuẩn ACL):**
  1. **Vấn đề:** Masked dLLM thường trả lời lặp lại dù xác suất tại vị trí mở đầu còn đa dạng — nhưng sự đồng nhất hóa đó đến từ phân phối bị bẹp hay từ cơ chế giải mã?
  2. **Chẩn đoán:** Chúng tôi cô lập cơ chế **natural branch-point** (cân bằng `G`, không nhắc trước prefix) cùng thiết kế causal replay `Step 31 vs 32` và phát hiện **two-regime bottleneck** giữa closed-QA (bị khóa tại token đầu) và open-ended (bị nén bởi thứ tự lộ sớm `<eos>`).
  3. **Phương pháp & Phát hiện:** Phân tích nguyên lý dẫn tới **OpenFirst** (`q(v) ∝ exp(log p(v)/4 + 2.5 s(v))`) cho phép phát hiện **First-Token Sufficiency**: phiên bản rút gọn `OpenFirst-Fast` đạt xấp xỉ chất lượng full decoding trên closed-QA với chi phí thấp hơn đáng kể, trong khi cơ chế tiếp nối `Eq. (5)` xử lý phần đồng nhất hóa trên văn bản mở.
  4. **Kiểm chứng công bằng:** Chúng tôi sửa lỗi ánh xạ alias trong `CoverageQA` scorer, đo lại công bằng wall-clock/FLOPs cùng chế độ batching trên B200, kiểm chứng trên **hold-out mới niêm phong** (`newq2rest63/62/54`, `short_test_30`, `F80`), đối chứng `AR+OpenFirst` và `LLaDA2.0-mini`, kèm kiểm định người dùng.
  5. **Ý nghĩa:** Kết quả chỉ ra phần lớn "knowledge collapse" trong dLLM hiện hành là hiện tượng có thể đo và can thiệp ở tầng decoding, đồng thời cung cấp tiêu chuẩn đánh giá + artifact ẩn danh tái lập đầy đủ.
- **4 Contributions (gọn trong 1 bulleted list ở cuối Trang 1):**
  1. **Empirical Mechanism:** Natural-prefix diagnostic + causal replay `Step 31/32` + Position×Verification factorial tách biệt ràng buộc thứ tự (`<eos>`-first) khỏi sự suy giảm đa dạng nội tại của dLLM.
  2. **Closed-Form Theory & Two-Regime Algorithm:** Dạng đóng chính xác của `Eq. (5)` (exact KL-projected exponential tilt), đạo hàm `∂D_K/∂β` giải thích đánh đổi Accuracy–Coverage, cùng `OpenFirst` / `OpenFirst-Fast` (`ListSample`) công khai đầy đủ `Algorithm 1` và 3 prompt kiểm chứng.
  3. **Controlled Hold-out & Fair Efficiency Evaluation:** Scorer đã phân xử canonical, so sánh matched `top-p`, equal-hit `ΔU_{≥2}` & `R_macro,2/micro,2@8`, wall-clock/FLOPs cùng backend batch-8 trên B200, `AR+OpenFirst`, `LLaDA2.0-mini`, và hold-out chưa mở.
  4. **Reproducibility & Diagnostics:** Audit độ tin cậy người dùng, kiểm định thiên lệch phổ biến (*popularity bias*), và gói anonymous artifact đầy đủ manifest SHA-256.

---

## 2. Phát hiện Pháp y Mới (So Với Vòng Phản biện `28/12`)

Các kiểm toán mã nguồn trực tiếp ngày `28/12` đã phát hiện **7 lỗi hệ thống quan trọng** chưa xuất hiện trong [`00_AREA_CHAIR_META_REVIEW.md`](../peer_review_2026-12-28/00_AREA_CHAIR_META_REVIEW.md) (hoặc đã hiểu sai trước đó):

| # | Phát hiện | Tệp & Dòng ĐÃ XÁC MINH | Tác động & Cách xử lý bắt buộc |
| :---: | :--- | :--- | :--- |
| **F-N1** | **CoverageQA scorer không bảo toàn alias** (`test_unseen`: `95` câu, `1,984` nhóm, `3,150` alias) | [`../../src/metrics/knowledge.py`](../../src/metrics/knowledge.py#L128-L155), `data/frozen/coverageqa.jsonl`, `configs/split_manifest.json` | **`106/3,150` alias** (`40/95` câu, `55` tên đầu tiên, **`54` nhóm không có alias nào tự khớp trên `37` câu**, `45` nhóm bị che sau / `84` chuỗi alias trùng trên `32` câu; Astra cũng báo `42` nhóm trên `31` câu khi so trùng *toàn bộ tập normalized alias*) bị ánh xạ sai nhóm (vd. `covqa_057`: `Equatorial Guinea`→`Guinea`; `covqa_054`: `DRC`→`Republic of the Congo`, `China` ở nhóm `1/15/80`; `covqa_003`: `Glacier Bay`; `covqa_018`: `Lutetium`). **Bắt buộc phân xử & chạy lại toàn bộ bảng `CoverageQA`.** |
| **F-N2** | **Auto micro-chunking 3 tầng làm lệch `Det` vs `EGI`** | [`b200_arms.py:120-121`](../../experiments/reach_dev/pool/lfcode/b200_arms.py#L120-L121), [`llada_sampler.py:640`](../../src/llada_sampler.py#L640), [`model_loader.py:611`](../../src/model_loader.py#L611), [`openfirst.py:76-80`](../../experiments/reach_dev/pool/lfcode/openfirst.py#L76-L80) | Không chỉ monkey-patch `b200_arms.py` (`split(2)+rank_chunk_size=1`); chính `llada_sampler` & `model_loader` đều tự đặt `rank_chunk_size=1` khi `bsz>1 && max_new_tokens>=64`, và `openfirst.py` bucket judge theo đúng độ dài chưa pad. **Phải đo cả 3 chế độ chunking trên B200.** |
| **F-N3** | **`TAIL` mismatch trên chẩn đoán `b=1`** | [`verdict.py:11`](../../experiments/reach_dev/pool/m3plus/verdict.py#L11) (`TAIL = ' Only provide the answer without explanation or punctuation.'`) | Gần như toàn bộ câu `b=1` chứa hậu tố ép trả lời ngắn khác biệt cấu trúc với câu mở/đa từ. Thiết kế **Natural-Prefix** mới phải strip/đồng nhất `TAIL` bằng regex ngay trước khi sinh. |
| **F-N4** | **5 bug trong `supplement_3090/` phải sửa trước khi chạy** | `audit_group_a.py:34,496-501`, `supplement_arms.py:362,598`, `report_supplement.py:109`, `blind_judge_prep.py:112`, `runner_3090.py:237-259` | ① `NEAR_IDS` ghi nhầm `{016,018,019}` thay vì `{016,057,128}`; ② `A1` fallback `qrows[0]`; ③ `ar_openfirst` chạy `use_cache=False` single-row loop; ④ `llada2_openfirst` ghi cứng `saved_rows=0`; ⑤ `report_supplement.py` silent Cartesian fallback khi giao seed rỗng; ⑥ `blind_judge_prep.py` sinh ID tuần tự `b_0000` (trước khi shuffle JSONL nhưng vẫn lộ thứ tự tạo trong `blind_key`); ⑦ `runner_3090.py` bỏ qua model thiếu mà không fail-fast. |
| **F-N5** | **`newq2rest63` split & 9 ID overlap** | `experiments/reach_dev/pool/newq2/newq2.jsonl`, `contamination_audit.json` | Sort `sha256(id)[120:]` (`772` nhóm) chỉ trùng **`20/63`** ID với 63 dòng cuối vật lý! Có `37` cặp flagged vs `newq2_dev120` chạm **`9` rest IDs** (`newr_001, 002, 006, 010, 011, 015, 023, 047, 082`). Báo đủ `63` (primary), `62` (bỏ `newr_023`), `54` (bỏ cả 9, exploratory). |
| **F-N6** | **Làm tròn `p`/`odds`/`w` trước khi lưu `options`** | [`run_first.py:72`](../../experiments/reach_dev/pool/lfcode/run_first.py#L72), [`b200_report.py:279`](../../experiments/reach_dev/pool/lfcode/b200_report.py#L279) | `p` làm tròn 5 chữ số thập phân, `odds` 3 chữ số, `w` 5 chữ số → tạo tie giả khi tính AUC (`+0.5*(==)`). Ghi rõ hoặc lưu full precision ở các run mới. |
| **F-N7** | **Nhầm lẫn cũ của Biên Carbon về `z` cache** | [`run_first.py:66-70`](../../experiments/reach_dev/pool/lfcode/run_first.py#L66-L70) | Cả 3 chuyên gia (`Astra`, `Sol`, `Neon`) **xác nhận**: `Table.__init__` tính `z` trên canvas tham chiếu `L=64/128` (`1` seq) CHỈ để tính `q(v)`; Step 1 chạy forward pass MỚI trên canvas rút ngắn `L'=2N` (`46`/`122`, `8` seqs) và tự quyết định stop thông thường. |

---

## 3. Bảng Đối chiếu & Hòa giải Điểm Bất đồng Giữa 3 Chuyên gia

| Chủ đề | `Astra` (`gpt-6.3-astra`) | `Sol` (`gpt-6.2-sol`, thay `Opus`) | `Neon` (`gemini-4-neon-xhigh`) | **Quyết định Hợp nhất Chính thức** |
| :--- | :--- | :--- | :--- | :--- |
| **Hạn nộp ARR** | **4/1/2027 23:59 AoE** (~7–8 ngày) | **4/1/2027 23:59 AoE** (5/1 11:59 UTC), ACL commit **15/3/2027** | Giả định sprint 10 ngày | **Theo `Astra & Sol`:** Khóa lịch cứng **D1–D8 (`28/12 – 04/01 AoE`)** cho bản ARR; D9–D14 hậu nộp / artifact / chuẩn bị rebuttal. |
| **Ngân sách GPU thực tế** | `45–75h` B200 + `30–45h` 3090 | `45–85h` B200 + `~33h` 3090 (`plan_3090 --dry-run`: `26.54h` + `6.40h` B2c) | `~16–18h` B200 + `~12h` 3090 (quá lạc quan) | **Theo `Astra & Sol`:** Lấy `plan_3090 --dry-run` (`26.54h` chưa gồm `newopen`) làm sàn 3090; **bắt buộc pilot tốc độ `CD50/ID30` trên B200 ở D1** trước khi khóa slot B200. |
| **Quy mô Natural-Prefix** | `N120` (`b=1,2,3,4` × 30, cân bằng `G`/length/domain) | `N120` hoặc `N90` cân bằng, fallback `N60` | `N60` (`b=1,2` × 30) | **Mục tiêu `N90` (`b=1,2,3–4` × 30; mở rộng `N120` nếu pilot B200 nhanh), fallback tối thiểu `N60` (`b=1,2` × 30) khóa TRƯỚC khi sinh dữ liệu.** Tuyệt đối 0 câu `"starts with..."`. |
| **`-0.31 [-0.98, 1.34]`** | Percentile bootstrap *có thể* bất đối xứng — không đoán `-1.98` | Đồng tình: kiểm tra trực tiếp raw `merged/` | Nghi gõ nhầm `-1.98` | **Không sửa tay.** Yêu cầu recompute trực tiếp từ `merged/` của coauthor; chỉ sửa sau khi thấy raw output. |
| **`newopen` provenance** | Hỏi log 41 prompt từng chạy | Cảnh báo xung đột `41/60` đã chạy 1 seed LLaDA (`19` untouched) | Xử lý như `B2c` 60p | **Kiểm tra manifest trước khi gọi hold-out sạch.** Nếu thiếu log xác nhận, báo riêng 19 prompt sạch và 41 prompt có lịch sử 1 seed. |
| **Số `R@8` & `T6`** | `T6` = **mean Rep4 < 0.02** (PREREG_FIRST:71); `|Q_2|=88, ΣG=1,977` | Cùng kết luận | Có chỗ nêu upper CI `T6` | **Theo `PREREG_FIRST.md:71`:** `T6` xét `mean Rep4 < 0.02`; đồng thời in kèm upper 95% CI như thông tin mô tả. |
| **`M3` vs `LFstart2`** | `M3` bắt buộc cho `T4/T7`; `LFstart2` là order-only trong 10-comparator Holm | Đồng tình | Đôi chỗ gộp vai trò | **Giữ tách bạch:** `M3` cho cổng `T4/T7`, `LFstart2` trong họ Holm 10 comparator. |
| **Cập nhật `refs.bib` PMLR** | Dùng ICML/NeurIPS program IDs (`ni` 61998, `zhang` 60489, `wu` 154837, `lamont` 148432) | Bổ sung PMLR pages xác thực (`ni`: `306:93000–93015`, `zhang`: `306:160073–160152`, `mudgal`: `235:36486–36503`) | Tóm tắt 9 venues | **Hợp nhất cả hai** — chỉ giữ URL/volume/pages đã xác minh trực tiếp, không tự điền pages cho 2 bài NeurIPS 2026 chưa có publisher link (`wu2026taps`, `lamont2026odd`). |
| **Chế độ kiểm chứng `OpenFirst` trên `Det` vs `EGI`** | Nhắc 3 tầng chunking (`b200_arms`, `llada_sampler`, `model_loader`) | Nhắc khác backend/adapter `egi_paper.py` | Gợi ý gỡ `b200_arms.py:118-119` có thể giảm 2× | **Thận trọng theo `Astra & Sol`:** Đo benchmark thực 3 cấu hình (`legacy_chunk1`, `auto_chunk_off`, `native_batch8`) + `EGI-16` trước khi tuyên bố tốc độ. |

---

## 4. Đóng góp Điểm Dự kiến (Score-Lift Attribution: `2.5/5 → 4.0–4.4/5`)

| Gói Nâng cấp | Vấn đề `28/12` được đóng | Soundness Δ | Novelty Δ | Eval Δ | Clarity/Repro Δ | Overall Δ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Gói 1 — Pháp y & Canonical Scorer** (`106/3,150` alias, `Eq.5`, `Alg.1`, `SRD`, `Dream 94/95`, `-0.31 CI`, `PREREG`) | Bug số liệu & tái lập | `+0.6` | `0.0` | `+0.4` | `+0.8` | **`+0.45`** |
| **Gói 2 — Natural-Prefix + `2×2` Replay + `Position×Verify`** | Confound `"starts with..."` & nhân quả Token 1 | `+0.5` | `+0.4` | `+0.5` | `+0.1` | **`+0.40`** |
| **Gói 3 — End-to-End `ListSample` (`OpenFirst-Fast`) + Two-Regime Narrative + `∂D_K/∂β`** | Phản chứng `ListSample` & novelty | `+0.3` | `+0.6` | `+0.2` | `+0.4` | **`+0.35`** |
| **Gói 4 — Fair B200 Pareto (`3` chunk modes, `EGI-16`, `Prism-style`) + `B1` top-p** | Latency lệch 2× & so sánh bất công | `+0.2` | `+0.1` | `+0.5` | `+0.2` | **`+0.25`** |
| **Gói 5 — Hold-outs sạch (`newq2rest63/62/54`, `short_test_30`, `F80`) + `AR+OpenFirst` + `LLaDA2.0-mini` + Human Audit** | Adaptive reuse & external validity | `+0.3` | `+0.3` | `+0.6` | `+0.2` | **`+0.35`** |
| **Gói 6 — 8 Trang Self-Contained + `Fig. 1–6` + `refs.bib` + Artifact ẩn danh** | Hình/bảng rối, prompt ẩn, citation cũ | `0.0` | `+0.1` | `0.0` | `+0.4` | **`+0.15`** |
| **Tổng cộng dự kiến (Plan A hoàn tất)** | — | **`4.4`** | **`4.0`** | **`4.2`** | **`4.4`** | **`4.2 / 5` (Clear Accept Main)** |

*Ghi chú thận trọng:* Các mức cộng là **kỳ vọng có điều kiện** nếu `Natural-Prefix` lặp lại hiệu ứng `C_2 - C_1`, canonical scorer không đảo chiều các chênh lệch chính, và hold-out sạch xác nhận kết quả. Xem cây quyết định nếu kết quả âm tại Mục 5.

---

## 5. So sánh Plan A vs Plan B & Cây Quyết định Rủi ro

| Tiêu chí | **Plan A — Full Clear Accept (ACL 2027 Main)** | **Plan B — Lean Strong Main / Safe Findings** |
| :--- | :--- | :--- |
| **Mục tiêu nộp** | **ACL 2027 Main (Special Theme Track)** | **ACL 2027 Main Borderline / Findings** (hoặc dời sang chu kỳ ARR tiếp theo nếu hỏng P0) |
| **Thí nghiệm bắt buộc** | Đủ P0 Pháp y + Canonical Scorer + Natural-Prefix (`N90`/`N120`) + `2×2` Replay + `ListSample` E2E + `Eq.(5)` InfChat factorial + Fair B200 Pareto (`EGI-16`, `Prism-style`) + `B1` top-p + `newq2rest63/62/54` + `short_test_30` + `F80` + `AR+OpenFirst` + `LLaDA2.0-mini` + Human Audit + `OpenBranch` (nếu còn giờ) | P0 Pháp y + Canonical Scorer + Natural-Prefix (`N60`) + `ListSample` E2E + `B1` top-p + `newq2rest63/62` + `short_test_30` + `AR+OpenFirst` + Fair B200 timing (bỏ `OpenBranch`, `F80`, `LLaDA2.0-mini`, `Eq.(5)` 4-way đầy đủ) |
| **Ngân sách GPU thực tế** | **`45–85h` B200** (pilot ở D1 để định chính xác) + **`~30–40h` RTX 3090/A4000** | **`~15–25h` B200** + **`~15–20h` RTX 3090/A4000** |
| **Cổng chuyển nhánh (Decision Gate)** | Mặc định Plan A nếu coauthor bàn giao `merged/` chậm nhất **D2 (`29/12`)** và pilot B200 đạt tốc độ đủ hoàn tất P0 trước **D5 (`01/01`)** | Tự động chuyển sang **Plan B** nếu đến **`2027-01-02` (D6)** còn thiếu Natural-Prefix hoàn chỉnh, thiếu `merged/` forensic, hoặc thiếu Pareto timing |

### Cây Quyết định Nhanh Khi Kết quả Âm / Hỗn hợp
- **Canonical scorer đổi hạng `CoverageQA`:** Dừng ngay mọi claim phụ thuộc `Δ#Ans`; phân xử thủ công toàn bộ `106` alias lỗi, tái tính bằng `match_strict_canonical`, công bố bảng so sánh trước–sau trong Appendix.
- **Natural-Prefix `C_2 - C_1 ≈ 0`:** **Pivot câu chuyện** sang *"explicit-prefix sensitivity & decoding bottleneck"* (bỏ khẳng định natural first-token collapse tổng quát); không cố chấp bảo vệ giả thuyết bị bác bỏ.
- **`ListSample` bằng hoặc thắng `OpenFirst` full trên closed-QA:** **Đây là kết quả TỐT** — đẩy `OpenFirst-Fast` lên headline (`First-Token Sufficiency`), định vị full `OpenFirst` cho open-ended (`Infinity-Chat`).
- **`Eq. (5)` giải thích phần lớn gain `Infinity-Chat`:** Đổi claim sang **"Two-Component Decomposition"**: `Eq. (5)` cứu chất lượng/phân tán đầu câu mở, `OpenFirst` cứu đa dạng closed-QA. Không che giấu ablation!
- **`LLaDA R@8 p_adj = 0.71` vẫn không có ý nghĩa:** Tuyệt đối **không** tuyên bố cải thiện `R@8` toàn tập trên LLaDA; báo đúng `#Ans`, `R_macro,2@8`, `R_micro,2@8`, `ΔU_{≥2}`, và `Acc` kèm `p_Holm`.
- **`Dream` compliance `84.6%` trên câu ngắn:** Báo thành guardrail trung thực ở bảng/limitations (chỉ rõ *mẫu số* `short prompts`), **không** giấu xuống cuối appendix.

---

## 6. Lịch Trình Thực Thi Tổng Thể (Bám Hạn Cứng `ARR 2027-01-04 AoE`)

| Ngày | B200 Server (Chính) | RTX 3090 + A4000 (Local) | Tác giả / Coauthor (CPU & Writing) | Gate cuối ngày |
| :--- | :--- | :--- | :--- | :--- |
| **D1 · `28/12`** | Pilot tốc độ `CD50/ID30` (3 chế độ chunking), kiểm tra checkpoint & `bge-m3` | Fix 5 bug `supplement_3090`, chạy dry-run + `B1` (`daedal/tct/tlc_topp`, `~2.1h` + `1.5h ext`) | Xin `merged/` + `newopen.jsonl` + 10 mục coauthor; phân xử thủ công `106` alias `CoverageQA`; ký nháp Research Lock v2.1 | Khóa budget B200 thực + sạch bug `supplement_3090` |
| **D2 · `29/12`** | Fair B200 Pareto (`native_batch8` vs `chunk1`, `EGI-16`, `Prism-style`) + `ListSample` E2E (`K=1/8/16`) | `B3` (`prior16`, `release1`, `~2.8h`) + `C1` (`Qwen2.5-7B-Inst ar_openfirst`, `~1.5h`) | Chạy `A1/A2/A3` trên `merged/`; đóng `-0.31 CI`, `SRD 67.37/65.26`, `Dream 94/95`; thiết kế & kiểm tra **Natural-Prefix `N90`/`N120`** (0 `"starts with"`) | **Chốt Go/No-Go `N90` & `merged/`** |
| **D3 · `30/12`** | Chạy **Natural-Prefix `N90`/`N120`** (5 seeds, LLaDA + Dream) + **`2×2` Step 31/32 Replay** | **`B2b` `short_test_30`** (locked, `~1.0h`) + **`B2a` `newq2rest63`** (sort `sha256(id)[120:]`, `~2.2h`) | Chạy `A5` blind LLM judges + chuẩn bị CSV người chấm (`50` cặp InfChat + stratified `b=1` diagnostic + verifier FN); cập nhật `refs.bib` (9 venues + 5 bài thiếu) | Có số Natural-Prefix sơ bộ & hold-out locked |
| **D4 · `31/12`** | **`Infinity-Chat Eq.(5)` factorial** + **`Position × Verification`** + `Llama-3.1-8B-Inst ar_openfirst` | `C2a` (`LLaDA-Base` ablations `~1.5h`) + `C2b` (`LLaDA2.0-mini`, `~2.9h`, gộp `0,1`) | Chấm tay **Human Audit** (độc lập 2 người tính Cohen's $\kappa$); chạy Non-terse probe spec & `F80` (nếu Plan A); bắt đầu viết **LaTeX canonical (`Eq.5`, `Alg.1`, `Eq.7`)** | Toàn bộ thực nghiệm P0 hoàn tất hoặc ≥85% |
| **D5 · `01/01`** | `OpenBranch` prototype (chỉ khi Plan A còn dư) + `C3` sensitivity + bổ sung `newopen` (nếu đã có provenance) | Tái tính toàn bộ `sims.json` trên A4000, chạy `F80` / Non-terse probe (`~3h`), vá các cell lỗi | Chốt bảng canonical mới (`CoverageQA` sau phân xử); khóa **Fig. 1–6** (`font ≥7.5pt`, Okabe-Ito); viết nháp bản **8 trang self-contained** | **Đóng băng số liệu thực nghiệm (Feature Freeze)** |
| **D6 · `02/01`** | Buffer chạy bù seed/OOM (nếu còn) — **không mở thí nghiệm mới** | Buffer kiểm chứng / repro script từ clean dir | **Cổng Plan A vs Plan B cứng!** Viết xong toàn bộ thân 8 trang + Limitations + Ethics + Appendix; xóa comments nội bộ (`gop`, `partner`, paths) | Bản nháp PDF đủ trang, compile `0` error |
| **D7 · `03/01`** | Đóng gói Anonymous Artifact (tarball, strip paths/UIDs/IDs, dry-run verify) | Chạy smoke-test script tái lập bảng từ tarball ẩn danh | **Hostile internal read-through** (20–30 con số đối chiếu trực tiếp raw JSON/CSV); kiểm tra Overleaf anonymity, PDF metadata, figure PNG/PDF readability | Zero discrepancy, zero leak |
| **D8 · `04/01`** | — | — | Nộp **ARR trước `2027-01-04 23:59 AoE`** (khuyến nghị submit buffer trước `18:00 AoE`), điền OpenReview/ORCID & Responsible NLP checklist | **Submitted! (`2027-01-04 AoE`)** |
| **D9–D14 · `05–10/01`** | Optional: mở rộng `LLaDA-Base` +3 seeds (`606,707,808`), hoàn tất `OpenBranch` mở rộng nếu có | Kiểm thử cộng đồng / clean Docker hoặc `uv` repro | Cập nhật artifact readme, hoàn thiện rebuttal matrix cho 10 câu hỏi sát thủ, chuẩn bị response plan cho giai đoạn ARR reviews → **ACL commitment `2027-03-15 AoE`** | Rebuttal-ready |
