# Area Chair Meta-Review — Phản biện Mù 3 Biên Vòng 2 (`SCOUT`)

- **Bản thảo:** *"First Token, Last Choice? Tracing Answer Collapse in Masked Diffusion Language Models"* (`\ours` = `SCOUT`)
- **Overleaf Project ID:** `6b289bc01bdca6126f524560`
- **Snapshot phản biện (đóng băng):** **`2026-12-28 12:05 UTC`** (`57` files pulled, `36` active `.tex`, `11` hình PDF render 150 DPI PNG, `54` entries `refs.bib`, **25 trang** khổ A4; `0` lỗi LaTeX, `0` undefined ref/cite, `0` overfull `\hbox >= 5pt`, `1` `Underfull \vbox (badness 10000)`).
  - Ranh giới trang: thân chính trước `Limitations` gói gọn trong **8 trang** (`Limitations` bắt đầu Trang 8; `Ethical Considerations` & `References` Trang 9–11; `Appendix A` từ Trang 12–25).
- **Cảnh báo chỉnh sửa trực tiếp (Live Overleaf):** Sau khi đóng băng snapshot lúc `12:05 UTC` để cả 3 biên cùng đọc chung 1 phiên bản, lúc `12:57 UTC` `olcli diff` ghi nhận **22 file** đang tiếp tục được cập nhật trực tiếp trên Overleaf (chủ yếu chỉnh caption, `main.tex` `\thetable{A\arabic{table}}`, `refs.bib` `yang2025eoser`/`jiang2025hivemind`, `tables/position.tex`, v.v.). **Không** có file nào bị AI sửa hay ghi đè trong `overleaf_paper/`.

> **Liên kết liên quan:** [Vòng 1 (`OpenFirst`, `2.5/5`)](../peer_review_2026-12-28/00_AREA_CHAIR_META_REVIEW.md) · [Roadmap chi tiết](../acl2027_clear_accept_roadmap_2026-12-28/README.md) · [Kế hoạch Thực thi Cuối cùng (Khóa Cứng)](../acl2027_final_execution_plan_2026-12-28/00_FINAL_STORY_AND_TIERED_EXECUTION_PLAN.md)

---

## 1. Hội đồng 3 Biên (100% Đủ 3 Model Thật — Không Fallback)

| Biên | Model & Harness | Thời gian / Quy mô | Trạng thái | Tệp toàn văn |
| :--- | :--- | :---: | :---: | :--- |
| **Biên 1 — Astra 6.3** | `gpt-6.3-astra` (`--effort xhigh`, `read-only`, Codex CLI) | `20m0s` · **`135 KB`** (`3,272` dòng) | ✅ `exit 0` · 10/10 mục | [`reviews/review_1_astra_gpt63.md`](./reviews/review_1_astra_gpt63.md) |
| **Biên 2 — Claude Opus 5.5** | `claude-opus-5-5-high` (`--sandbox`, AGY CLI) *(chạy sau reset 5h `12:42 UTC`)* | `13m15s` · **`48 KB`** (`362` dòng) | ✅ `exit 0` · 10/10 mục | [`reviews/review_2_claude_opus55.md`](./reviews/review_2_claude_opus55.md) |
| **Biên 3 — Neon** | `gemini-4-neon-xhigh` (`--sandbox`, AGY CLI) | `13m51s` · **`122 KB`** (`421` dòng) | ✅ `exit 0` · 10/10 mục | [`reviews/review_3_neon_gemini4.md`](./reviews/review_3_neon_gemini4.md) |

Cả 3 biên đều **blind & read-only**, chỉ truy cập snapshot đóng băng `12:05 UTC` và 11 ảnh PNG độ phân giải 150 DPI (không đọc repo code hay báo cáo Vòng 1).

---

## 2. Ma trận Chấm điểm Vòng 2 & Biến động So Với Vòng 1

| Tiêu chí | Biên 1 — Astra 6.3 | Biên 2 — Claude Opus 5.5 | Biên 3 — Neon | **Đồng thuận Vòng 2 (`SCOUT`)** | *So với Vòng 1 (`OpenFirst`)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Soundness (1–5)** | `3.0` | `3.0` | `2.5` | **`2.8 / 5`** | `↑ +0.3` *(2.5 → 2.8)* |
| **Excitement / Novelty (1–5)** | `3.5` | `2.5` | `3.0` | **`3.0 / 5`** | `→ ~0.0` *(3.0–3.5 → 3.0)* |
| **Clarity (1–5)** | `4.0` | `2.0` | `2.5` | **`2.8 / 5`** | `↓ −0.7` *(3.5 → 2.8: trôi float, `M3`/`LFstart2`, dày số)* |
| **Reproducibility (1–5)** | `2.5` | `3.0` | `2.0` | **`2.5 / 5`** | `→ ~0.0` *(2.5–3.0 → 2.5)* |
| **Overall ARR (1–5)** | **`2.5 / 5`** | **`2.5 / 5`** | **`2.5 / 5`** | **`2.5 / 5`** | **`→ 0.0` (tuyệt đối đồng thuận 3/3)** |
| **NeurIPS / ICML (1–10)** | **`5.0 / 10`** | **`4.0 / 10`** | **`4.5 / 10`** | **`4.5 / 10`** | `↑ +0.5` *(4.0 → 4.5)* |
| **Confidence (1–5)** | `4.5` | `4.0` | `4.5` | **`4.3 / 5`** | `↑ +0.3` *(4.0 → 4.3)* |
| **Verdict — ACL Main** | **Weak Reject** | **Weak Reject** | **Weak Reject** | **Weak Reject (3/3)** | Không đổi |
| **Verdict — ACL Findings** | **Weak Accept** | **Borderline** | **Borderline / Weak Reject** | **Borderline → Weak Accept** | `↑` nhẹ *(nhiều control hơn)* |

> **Nhận định cốt lõi của Area Chair:** Cả 3 reviewer độc lập **đều chốt đúng `2.5/5` ARR và `Weak Reject` cho ACL Main**. Chất lượng thực nghiệm, minh bạch và số học đã **tăng rõ rệt** so với Vòng 1 (cả 3 đều khen bài trung thực, kiểm toán chéo >100 ô gần như 0 lỗi cộng trừ thô). Tuy nhiên, **chính sự minh bạch mới** lại phơi bày sắc nét hơn 5 nút thắt cốt lõi chặn đường lên ACL Main!

---

## 3. Đối chiếu Vòng 1 → Vòng 2: Đã Sửa Gì, Còn Gì, Phát Sinh Gì?

### Đã cải thiện đáng kể
- **Thêm nhiều đối chứng mà Vòng 1 đòi hỏi:** `sections/natural.tex` (QAMPARI 83/86 câu shared-prefix tự nhiên), `sections/controls.tex` (QAMPARI 500 câu transfer, PopQA 200, `Fork-First`, `Prompt-5`, `Replay`, `Required openings`, `Continuation order`, `Generated 63/39/60`, `top-p=0.95` `fig_cut.png`, `fig_story.png`), 5 hình mới (`fig_beta`, `fig_cut`, `fig_long`, `fig_overlap`, `fig_timing`), `refs.bib` nâng `42 → 54` entries (`0` unused, `0` malformed).
- **Minh bạch hóa hạn chế:** công khai prior evaluation (`details.tex:27`), overlap `91%/83%` (`experiments.tex:24`), `List-only replay` (`experiments.tex:31`), `Dream 84.6%` (`experiments.tex:60`), `15` Dream failed runs (`appendix.tex:50`), `SRD 64/95 → 62/95`, `verification 6/50 & 1/50` (`experiments.tex:50`).
- **Độ khớp số học nội bộ cao:** cả 3 reviewer độc lập tái tính bảng `main/base/paired/steps/factors/grid/open/overlap/method/items` và đều xác nhận **không có lỗi cộng trừ lớn làm đảo chiều kết luận**.

### Vẫn chưa đóng từ Vòng 1 (tái xuất hiện nặng hơn)
1. **Adaptive test-set reuse + overlap `91%/83%` (`47` câu, `40` câu quốc gia) + thiếu held-out sạch thắng được `EGI`.**
2. **Đứt mạch Analysis → Method:** `branch point b` không được `SCOUT` dùng (`method.tex:4`); trên QAMPARI tự nhiên `matched Branch − First` ≈ `0` (`-0.002`, `+0.043`); proxy vị trí 1 sụp khi có tiền tố bắt buộc.
3. **Không thắng `EGI` về matched `#Ans` (`0.02`, `0.08`, CI chứa 0), LLaDA R@8 Holm `p=.709` (`TLC/DAEDAL/TCT p=.081`), và thua `EGI-16` ở cùng wall-clock (`-0.47`, `-0.29`).**
4. **Confound nhân quả `Step 31 → 32`** (parallel factorization + schedule change ở *hidden* + RNG reuse ở *rewritten*).
5. **Thiếu `AR + SCOUT-style`, `Det/EGI + check` đồng nhất, `top-p=0.95` trong Table 1, và block diffusion (`SDAR`/`LLaDA2.0-mini`) mới chỉ là pilot 20 câu random-order.**
6. **Cite `ICLR 2027, To appear`** cho 2 bài arXiv tháng 12/2026 (`hashemzadeh2026order`, `lin2026repair`).

### Điểm mù / vấn đề MỚI phát lộ ở Vòng 2 (đã xác minh trực tiếp trên snapshot `12:05 UTC`)
1. **Mâu thuẫn 3× về độ trễ trên cùng "12 dev questions"** *(3/3 biên bắt được!)*: `sections/experiments.tex:31` ghi `1.37s` cho cả 2 full decoder, còn `tables/cost.tex:11` ghi **`4.1s` / `4.0s`**.
2. **Hai ghost baselines `M3` và `LFstart2` chưa từng được định nghĩa** *(3/3 biên bắt được!)* — trong khi `M3` quyết định **`T4 = no`** trên Dream Base (`tables/criteria.tex:13,20`) và nằm trong họ Holm 10-arm (`appendix.tex:56`) lẫn LLM judge (`appendix.tex:115`)!
3. **Kết quả âm trên 63 câu hold-out bị đẩy xuống dòng cuối trang 25** (`sections/controls.tex:73`): `SCOUT` thua có ý nghĩa **`EGI` `-0.41 [-0.64, -0.18]`** trên LLaDA và `-0.16 [-0.38, 0.06]` trên Dream!
4. **Lỗ hổng thiết kế toán học `Eq. (3)` (Neon bắt rất sắc):** dùng log-odds tuyến tính `exp(β s(v))` thay vì Bayes `σ(s(v))` làm khuếch đại chênh lệch giữa 2 đáp án *đều đúng* (`Ford` vs `Chrysler` `5.5:1`, `Tesla` từ `7.06% → 0.07%` ở `fig_method.png`) → tự gây dốc âm `D'_8 < 0`! *(Ghi chú Area Chair: Astra và Claude xác nhận đại số KL của Eq. (3) đúng; Neon nhấn mạnh thiết kế mục tiêu Bayes bị lệch — cả hai nhận định đều đúng và bổ sung cho nhau.)*
5. **Bất đối xứng `experiments.tex:24` bỏ sót `EGI` khi tóm tắt QAMPARI:** `controls.tex:14,17` cho thấy **EGI (`0.849`) cũng cao hơn `SCOUT` (`0.839`)** trên LLaDA, không chỉ `TLC` & `DAEDAL` *(Claude & Neon bắt được)*.
6. **Luật chọn `β` tham chiếu trực tiếp `EGI`** (`tables/grid.tex:35`: *"not below that of EGI in any group"*) — khiến "giữ recall, tăng Acc" phần lớn là hệ quả của tiêu chí chọn *(Claude bắt sắc)*.
7. **Rò rỉ ẩn danh tiềm ẩn** *(Claude bắt riêng)*: `tables/data.tex:26` trỏ mirror HuggingFace `momo4382/QAMPARI`; `appendix.tex:115` nhắc tên model nội bộ/hiếm `Gemini 4 Neon`, `Gemini 4 Hydrogen`, `Claude Opus 5.6` (cần kiểm tra tên công khai/giữ ẩn danh).
8. **Lỗi trực quan xác minh trực tiếp trên PNG:** `fig_timing.png` có đường lưới dọc **`x = 0.3` đậm bất thường**; `fig_beta.png` cong vồng lên **`>3.0` và `~5.0` giữa `β=0` và `β=1`** mà không có điểm lưới hay chú thích cách vẽ; `fig_long.png` nối chéo `LLaDA`–`Dream` và thiếu CI; `fig_story.png` không ghi rõ `raw` `#Ans`; `fig_more_drafts.png` trộn 5 run có danh sách `V` khác nhau ở 19/24 câu hỏi.

---

## 4. Top 5 Kill-Shots Đồng thuận (Chặn ACL 2027 Main)

1. **Adaptive test reuse + overlap `91%/83%` + rớt transfer (`QAMPARI`, `63q hold-out -0.41`, `One example is -0.42`).** (`3/3` biên)
2. **Đứt mạch Analysis → Method & không đặc thù diffusion:** `List-only` nhanh gấp ~7× và Acc cao hơn trên QA ngắn; thiếu `AR + SCOUT-style`; `branch point` không dùng trong `SCOUT`; `check` tắt ở `88–98%` prompt `Infinity-Chat`. (`3/3` biên)
3. **Thua `EGI-16` ở cùng wall-clock (`-0.47`, `-0.29`), matched `#Ans` vs `EGI` chứa 0 (`0.02`, `0.08`), LLaDA R@8 Holm `p=.709`, và bất đối xứng `top-p=0.95` trong Table 1.** (`3/3` biên)
4. **Confound nhân quả `Step 31 → 32` (parallel factorization + schedule change + RNG reuse) & `18/18–19` prompt ép tiền tố ở §4.1** (natural `Branch − First` matched ≈ 0). (`3/3` biên)
5. **Lỗi tái lập & nhất quán:** ghost baselines `M3`/`LFstart2` (ẩn nguyên nhân `T4=no`), mâu thuẫn `4.1s` vs `1.37s`, `Eq. (5)` thiếu định nghĩa `lexical token` & thuật toán lấy mẫu $k$-subset, `ICLR 2027 To appear` đáng ngờ, cộng thêm `momo4382` anonymity check. (`3/3` biên)

---

## 5. Lộ trình Sửa Ưu tiên (P0 / P1 / P2) Ánh xạ Tới File

### P0 — Bắt buộc trước khi kỳ vọng ACL 2027 Main
- **Đóng `M3` / `LFstart2` & mâu thuẫn latency:** định nghĩa rõ `M3`/`LFstart2` (hoặc gỡ khỏi Holm/criteria nếu là biến thể nội bộ), giải thích **`4.1s/4.0s` (`tables/cost.tex:11`) vs `1.37s` (`sections/experiments.tex:31`)**, thống nhất cohort `SRD Dream` (`67.37` vs `65.26`).
- **Held-out độc lập thật + công khai kết quả âm:** bổ sung ≥1 benchmark đa-đáp-án hoàn toàn mới (answer/category-disjoint, nhãn kiểm chứng độc lập, Acc không bị sàn như QAMPARI); đưa kết quả `63q` (`controls.tex:73`), `EGI 0.849` (`experiments.tex:24`), và phân tích `overlap` lên thân chính & `limitations.tex`.
- **Đối chứng công bằng (Fairness & Non-diffusion):** thêm **`AR + SCOUT-style`** (`Llama-3.1-8B`/`Qwen2.5-7B`), **`EGI + Eq. (5)`** trên Infinity-Chat, **`EGI + check`** & **`Fork-First`** lên bảng chính; bật **`top-p = 0.95` cho mọi baseline ngay ở Table 1** và đổi ký hiệu `°` sang **Holm-adjusted $p$**; vẽ đường **Pareto theo wall-clock/FLOPs** (kèm live `List-only`).
- **Kiểm tra Bayes `Eq. (3)` & hoàn thiện `Eq. (5)` / `Alg. 1`:** thử thay `β s(v)` bằng `β log σ(s(v))` (hoặc clip 1 phía) để trị `Ford/Chrysler/Tesla` over-concentration; định nghĩa rõ `lexical token`, thuật toán conditional Poisson $k$-subset, sàn `f=0.05ℓ_L`, canvas `B/4` vs `16` vs `2N`.
- **Sửa `refs.bib` & ẩn danh:** xác minh/hạ `hashemzadeh2026order` và `lin2026repair` khỏi *"ICLR 2027, To appear"* nếu chưa có quyết định chấp nhận; kiểm tra/thay `momo4382/QAMPARI` (`tables/data.tex:26`) và tên model judge (`appendix.tex:115`).

### P1 — Nâng điểm mạnh lên Clear Accept
- **Timing sạch:** chạy lại *late, rewritten* với **fresh RNG**, giữ/replay schedule cho *hidden*, tách lỗi parallel commit bước 32 vs context narrowing, thêm entropy/support ≥2 seed.
- **Natural branch & block diffusion:** thiết kế `b-1, b, b+1` cân bằng (không ép prefix) + thử nghiệm biến thể tự tìm `b` từ completion tạm; chạy `SCOUT` trên ít nhất 1 **block-diffusion** (`SDAR-8B-Chat-b32` hoặc `LLaDA2.0-mini`) và hoàn tất 5 seed `LLaDA Base`.
- **Sửa `fig_more_drafts.png` & Infinity-Chat judge:** tính `K=16/24/40` trên 1 danh sách `V` cố định; chấm đa seed **có tính truncation** + human eval; chạy đủ `50/50` câu dev Dream (`tables/grid.tex`) và tách luật chọn `β` không tham chiếu `EGI`.

### P2 — Polish Trình bày & Hình vẽ
- **Sửa đồ họa 11 hình:** xóa đường lưới đậm `x=0.3` ở `fig_timing.png`; giải thích đường cong giữa `0..1` ở `fig_beta.png`; thêm CI & bỏ đường nối chéo LLaDA–Dream ở `fig_long.png`; ghi `"raw"` ở `fig_story.png`; ghi log-scale ở `fig_more_drafts.png`; thêm `n` & sửa trục phi tuyến ở `fig_first_token.png`; đánh dấu số seed ở `fig_cut.png`; thêm `n=48/47` ở `fig_overlap.png`.
- **Tự chứa 8 trang & vệ sinh văn bản:** kéo `fig_method` (bản gọn) và tóm tắt `overlap` lên main text; đồng nhất thứ tự `LLaDA → Dream` trên 6 bảng bị đảo (`Table 3,5,8,15,16,18`); thêm `\FloatBarrier` dứt điểm trôi float Appendix & `Underfull \vbox`; đổi tên `Det → Conf`; bỏ giọng audit nội bộ ở `tables/data.tex:28` & `sections/details.tex:22`.
- **Nâng cấp `refs.bib`:** đối chiếu các `@misc` 2025–2026 lên proceedings chính thức, bổ sung `MaskGIT`, `SEDD`, `BD3-LM`, Zheng et al. (bf16 categorical sampling precision).
