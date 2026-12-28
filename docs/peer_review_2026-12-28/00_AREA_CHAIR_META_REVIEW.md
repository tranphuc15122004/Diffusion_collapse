# Area Chair Meta-Review — Phản biện 3 Biên (Blind A\* Peer Review)

- **Bản thảo:** *Where Do the Other Answers Go? Tracing Answer Collapse in Masked Diffusion Language Models*
- **Overleaf Project ID:** `6b289bc01bdca6126f524560` (kéo sạch về [overleaf_paper](../../overleaf_paper); xác nhận `olcli diff`: **0 thay đổi ngoài ý muốn**)
- **Bản PDF kiểm định:** 23 trang, khổ A4 (`595.276 × 841.89 pts`), template `\usepackage[review]{acl}`, **8 trang nội dung chính** (kết thúc `Conclusion` ở dòng 582 trang 8; `Limitations` bắt đầu trang 8; `Ethical Considerations` + `References` trang 9–11; `Appendix A–E` trang 11–23)
- **Trạng thái build:** `0` lỗi LaTeX, `0` undefined ref/cite, `0` overfull `\hbox >= 5pt`, `2` cảnh báo `Underfull \vbox (badness 10000)`
- **Thời điểm đánh giá:** `2026-12-28`

---

## 1. Thành phần Hội đồng 3 Biên & Minh bạch Trạng thái Chạy

> [!WARNING]
> **Ghi chú minh bạch về slot Biên 2 (`claude-opus-5-5-high`):** Lượt chạy Claude Opus 5.5 qua AGY CLI chạm hạn mức 5 giờ của nhóm model bên thứ ba (`HTTP 429 RESOURCE_EXHAUSTED`, reset lúc **`2026-12-28 08:41 UTC`**; CLI `claude` độc lập chưa đăng nhập). Để giữ đủ hội đồng 3 biên độc lập chạy song song, mình đã chạy thay thế bằng **Gemini Carbon (`gemini-4-carbon-high`)** và lưu sẵn lệnh chạy lại Claude sau giờ reset trong [review_2_claude.md](./reviews/review_2_claude_opus55_status.md).

| Biên | Model & Harness | Trạng thái & Độ phủ | File toàn văn |
| :--- | :--- | :--- | :--- |
| **Biên 1** | **Astra** (`gpt-6.3-astra`, `xhigh`, `read-only`, Codex CLI) | Hoàn tất 100% (`exit 0`, 24m58s, **158 KB / 4.323 dòng**). Kiểm tra vector PDF hình vẽ, exact sign-flip/bootstrap trên Table 17, tra cứu xác thực online toàn bộ `refs.bib`. | [review_1_astra.md](./reviews/review_1_astra_gpt63.md) |
| **Biên 2** | **Gemini Carbon** (`gemini-4-carbon-high`, `--sandbox`, AGY CLI) *(thay thế tạm Claude Opus 5.5 bị 429)* | Hoàn tất Mục 1–9.1 (**98 KB / 347 dòng**), chạm `--print-timeout 20m` ngay đầu Mục 9.2 (chưa có bảng điểm Mục 10). Kiểm toán toàn bộ 334 khoảng tin cậy 95% và phân tích sâu `R@8`, `Algorithm 1`, `Eq. (5)`. | [review_2_carbon.md](./reviews/review_2_carbon_gemini4.md) |
| **Biên 3** | **Gemini Neon** (`gemini-4-neon-xhigh`, `--sandbox`, AGY CLI) | Hoàn tất 100% (`exit 0`, 10m33s, **48 KB / 203 dòng**, viết bằng tiếng Anh). Không in bảng điểm số ARR/NeurIPS; phân tích sắc sảo Major 1–5, minor & roadmap. | [review_3_gemini.md](./reviews/review_3_neon_gemini4.md) |
| *(Chờ reset)* | **Claude Opus 5.5** (`claude-opus-5-5-high`, AGY CLI) | Chặn quota (`429`), reset `2026-12-28 08:41 UTC`. | [review_2_claude.md](./reviews/review_2_claude_opus55_status.md) |

---

## 2. Ma trận Chấm điểm 3 Biên & Kết luận Area Chair

| Tiêu chí | Biên 1 — Astra (`gpt-6.3-astra`) | Biên 2 — Carbon (`gemini-4-carbon-high`) | Biên 3 — Neon (`gemini-4-neon-xhigh`) | **Area Chair Consensus** |
| :--- | :---: | :---: | :---: | :---: |
| **Soundness (1–5)** | 2.5 | *(N/A — timeout trước Mục 10)* | *(N/A — không chấm số)* | **2.5 – 3.0 / 5** |
| **Excitement / Novelty (1–5)** | 3.5 | *(Phân tích: mạnh; Thuật toán: trung bình)* | *(N/A)* | **3.0 – 3.5 / 5** |
| **Clarity (1–5)** | 4.0 | *(Súc tích nhưng thiếu tự chứa ở 8 trang)* | *(Gọn rõ nhưng nhiều detail ở Appendix)* | **3.5 / 5** |
| **Reproducibility (1–5)** | 3.0 | *(Trừ điểm mạnh `Eq. (5)`, `Algorithm 1`, thiếu prompt/rubric)* | *(Nêu rõ lỗ hổng prompt/code/`Eq. (5)`)* | **2.5 – 3.0 / 5** |
| **ARR Overall (1–5)** | **2.5 / 5** | *(Chặt tay: 4 Fatal + 6 Major)* | *(Chặt tay: 5 Major + 7 Minor)* | **2.5 / 5 (Borderline Findings)** |
| **ACL Main Verdict** | **Weak Reject** | **Weak Reject** *(suy từ 4 Fatal)* | **Borderline / Weak Reject** | **Weak Reject (ACL Main)** |
| **ACL Findings Verdict** | **Borderline** | — | — | **Borderline Findings** |
| **NeurIPS / ICML (1–10)** | **4 / 10 (Weak Reject)** | — | — | **4 / 10 (Weak Reject)** |
| **Confidence (1–5)** | 4 / 5 | — | — | **4 / 5** |

**Nhận định tổng quan của Area Chair:** Cả 3 biên đều **đồng thuận cao** rằng bản thảo có một phát hiện thực nghiệm đáng giá, độ minh bạch thống kê cao hơn mặt bằng chung, toán học chính (`Eq. (1)`, `Eq. (4)`, `Eq. (7)`) đúng, **nhưng chưa đủ độ chặt cho ACL Main** vì khoảng cách lớn giữa độ chắc chắn của bằng chứng đo được và độ rộng của kết luận khoa học. Điểm yếu **không** nằm ở lỗi biên dịch hay ngụy tạo số liệu, mà nằm ở **confounding thiết kế**, **tính công bằng của so sánh**, **khoảng trống tái lập**, và **cái bóng của candidate-list shortcut**.

---

## 3. Lỗ hổng Đồng thuận Mức Chí mạng (2/3 hoặc 3/3 Biên cùng phát hiện — ĐÃ KIỂM CHỨNG TRÊN SOURCE)

Mọi mục dưới đây đã được **kiểm chứng trực tiếp trên file `.tex` / `.bib` gốc** trong [overleaf_paper](../../overleaf_paper).

| # | Phát hiện (đồng thuận) | Vị trí source xác minh | Verdict Fact-Check | Tác động Reject-Blocking |
| :-: | :--- | :--- | :---: | :--- |
| **C-1** | **Branch-point diagnostic bị confound gần như tuyệt đối với ràng buộc tiền tố tường minh trong prompt** (`3/3`) | [items.tex:9-49](../../overleaf_paper/tables/items.tex#L9-L49), [position.tex:11-23](../../overleaf_paper/tables/position.tex#L11-L23), [findings.tex:18-31](../../overleaf_paper/sections/findings.tex#L18-L31), [appendix.tex:10](../../overleaf_paper/sections/appendix.tex#L10) | **Verified** | Trong nhóm `2 ≤ b ≤ 4`, **18/19 câu LLaDA (94.7%)** và **18/18 câu Dream (100%)** ghi sẵn tiền tố trong đề bài (*"starts with the word New/Santa/Gulf of..."*); câu duy nhất tự nhiên (*peace treaty*, dòng 33) có `b=5` trên Dream nên bị loại khỏi contrast. Ngoài ra `b=3,4` chỉ có **`n=2–3` câu**, và 20 câu `b=1` dùng reference lists chưa human-validate (`G=13–18`). |
| **C-2** | **Candidate-list shortcut (`List only`) tái tạo gần như 100% kết quả chính nhưng vứt bỏ 73% ngân sách** (`3/3`) | [steps.tex:13,19](../../overleaf_paper/tables/steps.tex#L13), [method.tex:52,57](../../overleaf_paper/sections/method.tex#L52), [appendix.tex:94](../../overleaf_paper/sections/appendix.tex#L94) | **Verified** | `List only (expected)` đạt **63.80 / 1.89** (LLaDA) và **67.98 / 2.25** (Dream) — ngang hoặc nhỉnh hơn full `OpenFirst` (**63.50 / 1.87** và **67.84 / 2.27**) mà chỉ cần tối đa `67/251` seq evals (`26.7%`). Chưa có thực nghiệm end-to-end `ListSample` & đo latency. |
| **C-3** | **Bất đối xứng baseline, thiếu self-verification baseline và thua `EGI` theo wall-clock latency** (`3/3`) | [experiments.tex:9-11,80](../../overleaf_paper/sections/experiments.tex#L9-L11), [appendix.tex:42-44,135](../../overleaf_paper/sections/appendix.tex#L42-L44), [cost.tex:12-20](../../overleaf_paper/tables/cost.tex#L12-L20), [main.tex:10-19](../../overleaf_paper/tables/main.tex#L10-L19) | **Verified** | `OpenFirst` độc quyền 3-prompt self-verification (chậm nhất trên closed QA: **4.1s/4.0s** vs `EGI` **2.3s/2.4s**, `TLC` **1.8s/1.7s**, `TCT` **0.8s/0.7s**); 5 block baselines tắt `top-p=0.95` (`TLC` dev: `1.43 → 1.62` khi đổi truncation+blocks). Ở ~4.1–4.6s, `EGI` sinh được 16 drafts và **vượt `OpenFirst` 8 drafts `+0.47/+0.29` #Ans**. |
| **C-4** | **Infinity-Chat: verification hầu như tắt, lợi ích `SVP` đến từ `Eq. (5)` chưa được định nghĩa đóng & chưa ablate** (`3/3`) | [experiments.tex:73-77](../../overleaf_paper/sections/experiments.tex#L73-L77), [appendix.tex:127,129,133](../../overleaf_paper/sections/appendix.tex#L127), [details.tex:39-44](../../overleaf_paper/sections/details.tex#L39-L44), [open.tex:17-19](../../overleaf_paper/tables/open.tex#L17-L19) | **Verified** | Verification chỉ chạy trên **6/50 (LLaDA)** và **1/50 (Dream)** prompts; `Distance` gần như không đổi (`-0.003/+0.010`). `Eq. (5)` thiếu công thức đóng cho `r_i` và phép reweighting sàn `0.05 b`, thiếu ablation `EGI + Eq. (5)` / `Prefix T=0.6 + Eq. (5)`. Dream compliance tụt **`95.6% → 84.6%`** (trượt ngưỡng tiên định 85%). |
| **C-5** | **Tái sử dụng tập test nhỏ (`N=95, 50`) & 47/95 câu trùng overlap từ vựng cao gánh 83–91% mức tăng matched** (`3/3`) | [details.tex:22-26](../../overleaf_paper/sections/details.tex#L22-L26), [appendix.tex:102-107](../../overleaf_paper/sections/appendix.tex#L102-L107), [overlap.tex:10-17](../../overleaf_paper/tables/overlap.tex#L10-L17) | **Verified** | Đã chạy `M3`/`LFstart2`/baselines trên chính 95 câu test trước khi khóa `OpenFirst`. Chỉ `6/95` không trùng alias với dev. Nhóm `Higher overlap (n=47, 40 country)` gánh **`90.7%`** (LLaDA) và **`83.3%`** (Dream) tổng weighted matched gain; trên `Lower overlap (n=48)`, `EGI` nhỉnh hơn `#Ans` trên LLaDA (`1.09 vs 1.03`). |
| **C-6** | **Sai lệch không giải thích được ở baseline tất định `SRD`: `67.37%` (`64/95`) vs `65.26%` (`62/95`)** (`3/3`) | [criteria.tex:21](../../overleaf_paper/tables/criteria.tex#L21) vs [main.tex:12](../../overleaf_paper/tables/main.tex#L12), [experiments.tex:9](../../overleaf_paper/sections/experiments.tex#L9), [appendix.tex:54](../../overleaf_paper/sections/appendix.tex#L54) | **Verified** | Chênh đúng **2/95 câu (2.11 pp)** đối với bộ giải mã được tuyên bố *"deterministic and requires one run"*. Ảnh hưởng trực tiếp tới tiêu chí `T1` trên Dream. |
| **C-7** | **Thiên lệch co rút cơ học của `Eq. (7)` (equal hits) khi `m ∈ {0, 1}`** (`3/3`) | [appendix.tex:62-71](../../overleaf_paper/sections/appendix.tex#L62-L71), [paired.tex:22,25](../../overleaf_paper/tables/paired.tex#L22), [findings.tex:46](../../overleaf_paper/sections/findings.tex#L46) | **Verified** | `U(0)=0` và `U(1)≡1` nên mọi cặp `m ≤ 1` đóng góp đúng bằng `0`. Chưa báo tỷ lệ `m ≥ 2` hay conditional diff trên `m ≥ 2`. |
| **C-8** | **LLaDA-8B-Instruct không vượt ngưỡng ý nghĩa thống kê trên `R@8` sau Holm & `EGI` bắt kịp tại `K=40`** (`2/3` nhấn mạnh, `3/3` ghi nhận) | [main.tex:10-19](../../overleaf_paper/tables/main.tex#L10-L19), [paired.tex:9-17](../../overleaf_paper/tables/paired.tex#L9-L17), [appendix.tex:59](../../overleaf_paper/sections/appendix.tex#L59), `fig_more_drafts.png` | **Verified** | LLaDA `R@8` trượt `T4`: vs `EGI` `p_adj=0.71`, vs `TLC/TCT/DAEDAL` `p_adj=0.08`; `Acc` chứa 0 trước 7/8 baselines (`^\circ`). Tại `K=40`, `EGI` đạt `3.24` > `OpenFirst` `3.14` (LLaDA). |
| **C-9** | **`Figure 3` (`fig_method.png`) thiếu `11%` mass ở cột trái (`89%`) & trộn nhiệt độ `T=1` với `T=0.6` (`340:1` vs `2.4:1` không in trên hình)** (`3/3`) | `fig_method.png`, [method.tex:24-42](../../overleaf_paper/sections/method.tex#L24-L42) | **Verified** | `33+21+10+8+4+1+1+11 = 89%` (khác cột phải `100%`). Tiêu đề giữa rút gọn công thức 3-prompt mean clipping. |
| **C-10** | **Không đồng bộ giao thức Section 4.3 vs Table 2/6 (`+0.82/+0.86` vs `+0.96/+1.12`) & thiếu tự chứa `Algorithm 1` / prompts / `Eq. (5)`** (`3/3`) | [findings.tex:51](../../overleaf_paper/sections/findings.tex#L51) vs [factors.tex:11-16](../../overleaf_paper/tables/factors.tex#L11-L16), [details.tex:9-15,39-44](../../overleaf_paper/sections/details.tex#L9-L15) | **Verified** | Section 4.3 dùng top-8/canvas 64/2 seeds vs 5 seeds; Table 6 dùng top-16/canvas 46/5 seeds nhưng không chú thích chéo. |

---

## 4. Phát hiện Độc đáo & Giá trị Cao nhất của Riêng Từng Biên (ĐÃ KIỂM CHỨNG)

### Từ Biên 1 — Astra (`gpt-6.3-astra`)
1. **Mẫu số `Dream Base` trong `Table 8` là `94`, KHÔNG phải `95`** (`Verified` — [list.tex:13](../../overleaf_paper/tables/list.tex#L13)): `67.0 [57.4, 76.6]` và `89.4 [83.0, 94.7]` không thể tạo ra bởi mẫu số `95` (`63/95=66.32%`, `64/95=67.37%`), nhưng khớp **tuyệt đối** với mẫu số `94` (`63/94=67.02%`, `84/94=89.36%`, CI `54/94..72/94` và `78/94..89/94`). Caption chưa công bố `n_eligible` / `n_fallback`.
2. **Sai cross-document pointer tới `EGI`** (`Verified` source — [appendix.tex:42](../../overleaf_paper/sections/appendix.tex#L42)): ghi *"Algorithm 1 of Jeon et al."*, nhưng theo tra cứu của Astra trên arXiv `2609.34509` (PDF & HTML), EGI nằm ở **Section 6.2**, không có Algorithm 1. *(Lưu ý: cần mở trực tiếp bản gốc trước khi sửa nếu dùng version khác.)*
3. **Audit online toàn bộ `refs.bib`** (42/42 entries hợp lệ — **3 bài `year = 2027` "To appear" là bài chấp nhận thật** trên arXiv: `fan2026canvas` AAAI 2027, `hashemzadeh2026order` ICLR 2027, `lin2026repair` ICLR 2027; **9 entry `@misc` đã có proceedings công khai** nên nâng cấp: `li2026daedal` ICLR'26, `ni2026flexibility` ICML'26, `kim2025rainbow` ICLR'26, `li2025samplesmart` ICLR'26, `xie2023selfevaluation` NeurIPS'23, `mudgal2024controlled` ICML'24, `wu2026taps` NeurIPS'26, `lamont2026odd` NeurIPS'26, `zhang2025verbalized` ICML'26; và **5 công trình liên quan trực tiếp còn thiếu**: *Yeom et al. Answer First, Reason Later*, *Xu & Bouyarmane Reveal Policies*, *DiSE*, *Diversity-Preserving SMC*, *Re-evaluating Confidence Remasking*).
4. **Phân tích vector `fig_predicted.pdf` (`Figure 5`)**: MAE toàn bộ 21 runs là `1.181 pp` / `0.0545`, nhưng **6 cấu hình prospective no-check có MAE `2.124 pp` (và cả 6 đều dự đoán thấp hơn đo được)** so với `0.804 pp` của 15 cấu hình retrospective.
5. **Kiểm định exact sign-flip & leave-one-question-out trên `Table 17`**: khẳng định tín hiệu đảo chiều trên chính bộ 40 câu rất vững (`b=1`: `p=0.0024/0.0030`; `b=2–4`: `p=3.05e-5/7.63e-6`; không đảo dấu khi bỏ bất kỳ câu nào).
6. **Không tái lập được `T4`/`T7` trong `Table 13`** vì thiếu số liệu & CI của `M3` (`LFstart2` cũng vậy), và `T6 (Rep < .02)` chưa rõ dùng mean hay upper 95% bound ([criteria.tex:21](../../overleaf_paper/tables/criteria.tex#L21)).
7. **Kích thước chữ quá nhỏ khi in A4**: `Fig. 1` (~`3.7–4.3 pt`), `Fig. 4` (~`5.0–5.3 pt`).
8. **Chứng minh thêm đạo hàm độ phủ theo `β`**: `∂D_K/∂β = K Σ_g (1-p_g)^{K-1} Cov_q(s, c_g)`.

### Từ Biên 2 — Gemini Carbon (`gemini-4-carbon-high`)
1. **Lỗi đánh máy / bất đối xứng cực đoan ở CI 95% của Dream `R@8` trong Appendix B** (`Verified` — [appendix.tex:28](../../overleaf_paper/sections/appendix.tex#L28)): **`-0.31 [-0.98, 1.34]`** — tâm khoảng tin cậy nằm ở **`+0.18`** (trái dấu với `-0.31`!), là khoảng tin cậy bất đối xứng bất thường duy nhất trong **334 CIs** của toàn bài (khả năng rất cao gõ nhầm từ **`[-1.98, 1.34]`**!).
2. **`R@8` suy biến thành `Pass@8` trên 7 câu đơn đáp án (`|G|=1`)** (`Verified` — [appendix.tex:7](../../overleaf_paper/sections/appendix.tex#L7), [coverage.tex:7,19](../../overleaf_paper/sections/coverage.tex#L7)): 7 câu bị loại khỏi branch-point analysis nhưng vẫn giữ trong `Table 1–6`; mỗi câu `|G|=1` có trọng số nặng gấp **`22×`** so với 1 đáp án mới trên câu trung vị (`|G|=22`).
3. **Mơ hồ giữa `^\circ` và in đậm trong `Table 1`** (`Verified` — [main.tex:10-22](../../overleaf_paper/tables/main.tex#L10-L22)): `^\circ` chỉ đánh dấu trên 3 cột (`Acc, R@8, SVP`), nhưng bold áp dụng cả 6 cột (`#Ans` bold `1.87` cạnh `1.80` không `^\circ`).
4. **3 lỗ hổng kỹ thuật trong `Algorithm 1`** (`Verified` — [algorithm.tex:12,20,22](../../overleaf_paper/sections/algorithm.tex#L12)): (i) dòng 12 âm thầm cắt `V` từ 16 xuống 8 khi skip verification; (ii) dòng 20 dễ hiểu nhầm gọi thêm 1 forward pass thay vì tái sử dụng `z` đã cache; (iii) dòng 22 viết `"fill 2N positions in N steps with the chosen opening"` trong khi đã điền 1 vị trí (chỉ còn `2N-1` vị trí).
5. **Bất nhất ẩn giữa câu *"Dream meets all seven prespecified criteria"* ([appendix.tex:120](../../overleaf_paper/sections/appendix.tex#L120)) với 2 tiêu chí tiên định khác bị trượt** ([appendix.tex:79](../../overleaf_paper/sections/appendix.tex#L79): `75% [58,96]` trượt `<80%`; [appendix.tex:133](../../overleaf_paper/sections/appendix.tex#L133): `84.6%` trượt `85%`).
6. **Bằng chứng phi đơn điệu của `Eq. (7)` trong `Table 3`** (`Verified` — [paired.tex:22,25](../../overleaf_paper/tables/paired.tex#L22), [main.tex:13,15](../../overleaf_paper/tables/main.tex#L13)): trên Dream, `DAEDAL` vượt `TAPS` cả `Acc` (`65.82 vs 47.66`) lẫn `#Ans` (`1.40 vs 1.11`), nhưng `OpenFirst − DAEDAL` equal hits (`+0.76`) lại **lớn hơn** `OpenFirst − TAPS` (`+0.70`).
7. **Bất thường latency `Det` vs `EGI` gấp 2× ở cùng `512` seqs** (`Verified` — [cost.tex:13-14](../../overleaf_paper/tables/cost.tex#L13-L14)): `11.3s/12.0s` (`Det`) vs `5.6s/5.6s` (`EGI`) dù cùng 512 sequence evaluations.
8. **Thiếu đối chứng `AR + OpenFirst opening rule` trong `Table 12`** (`Verified` — [left.tex:10-31](../../overleaf_paper/tables/left.tex#L10-L31)) và **cắt bỏ format instruction khỏi `{q}` khi verify** (`Verified` — [details.tex:9](../../overleaf_paper/sections/details.tex#L9)).

### Từ Biên 3 — Gemini Neon (`gemini-4-neon-xhigh`)
1. **Nhấn mạnh độ lệch `Acc` / `matched` ở `Fig. 2 Right`**: đề nghị vẽ kèm đường `Accuracy` và `matched-hit #Ans` để tránh đọc nhầm cú rơi `31 → 32` trên Dream (`+17.4 pp` Acc vs `+0.06 [-0.01, 0.13]` matched) thành pure diversity collapse.
2. **Đề nghị audit false-negative rate của reference list `G=13–18` trên 20 câu `b=1`** (`tables/items.tex:30-49`, `Acc` nền chỉ `63–65%` so với `94–97%` ở nhóm `b>1`).
3. **Liên kết `Table 8` verifier AUC (`88.3%` Dream vs `76.2%` LLaDA vs `73.5%` LLaDA Base) để giải thích trực tiếp khoảng cách `+16.6` vs `+4.2` vs `+0.1` Acc** + nêu rõ cách xử lý ties khi `s` bị clip ở `±6.9`.
4. **Cảnh báo thứ tự mô hình Base không nhất quán** (`LLaDA Base, Dream Base` trong prose vs `Dream Base, LLaDA Base` trong `Fig. 4`, `Table 3/5/8`).
5. **Nhắc bổ sung thông tin `LLaDA2.0-mini`, `SDAR`, *"an NLI model"*, *"two other embedding models"* trong `Table 16`** ([partner.tex:8-20](../../overleaf_paper/tables/partner.tex#L8-L20)) — không có model ID/citation.

---

## 5. Đối chiếu Điểm Khác biệt & Lọc False Positive / Nuance

| Điểm cần phân xử | Nhận xét của biên | Phán quyết Area Chair (dẫn chứng `.tex`) |
| :--- | :--- | :--- |
| **Tỷ lệ prompt bị "length gate" bỏ qua trên Infinity-Chat** | Neon nói *"12-token routing gate skips verification on 44/50 prompts for LLaDA and 49/50 for Dream"*. | **Partially Valid / Nuanced** — [appendix.tex:127](../../overleaf_paper/sections/appendix.tex#L127): tổng không verify đúng là `44/50` và `49/50`, nhưng tách thành **`38` + `45` do length gate**, và **`6` + `4` do `<2 candidates` fallback**. |
| **`Usable × Distance ≠ SVP` trong `Table 7`** | Carbon nêu tích hai cột lệch `0.003–0.012`. | **Not an error (Presentation Nuance)** — cả Astra và Carbon đều xác nhận đúng về toán (`E[UD] ≠ E[U]E[D]`, cộng với `Distance` loại batch `U=0`). Nên thêm ghi chú 1 dòng ở caption `Table 7`. |
| **`LLaDA Base` `Acc` `+0.1` (`Fig. 4`) vs *"less than 0.1 point"* (`experiments.tex:32`)** | Không phải mâu thuẫn. | **Verified Consistent** — Astra tái tính tọa độ vector: `+0.0658 pp` (đúng cả hai cách diễn đạt làm tròn). |
| **3 entry `year = 2027` trong `refs.bib`** | Kiểm tra rủi ro citation ảo / future year. | **Verified Legitimate** — Hôm nay là `2026-12-28`; Astra xác minh cả 3 đều ghi accepted AAAI/ICLR 2027 trên arXiv. Nên giữ `To appear` + arXiv ID. |
| **Trình độ hoàn thiện `Table 1/3/5/12/14/15/17`** | Kiểm tra sai số tính toán. | **Verified Clean** — toàn bộ sai khác `0.01 pp` / `0.001 SVP` đều giải thích được bởi làm tròn sau phép trừ (và `Table 15` matched dùng identical-seed vs `Table 3` all-pair). |
| **Phản ánh `T1–T7` vs 2 tiêu chí phụ của Dream** | Carbon gọi *"mâu thuẫn tuyên bố"*. | **Nuanced** — [appendix.tex:120](../../overleaf_paper/sections/appendix.tex#L120) nói đúng trong phạm vi 7 tiêu chí `T1–T7` của `Table 13`, nhưng đúng là bài nên nhắc rõ cả 2 tiêu chí phụ trượt (`75% [58,96]` & `84.6%`) ngay gần `Table 13` / Section 6.5. |

---

## 6. Kiểm định Trực quan Cả 6 Hình (First-Hand Visual Check) & Format ACL

Đã trực tiếp mở và kiểm tra cả 6 ảnh PNG 180 DPI + thông số build:
- **Page limit & Format:** ✅ Đạt chuẩn ACL (`A4`, anonymous review, `Conclusion` hết ở dòng 582 Trang 8, `Limitations` bắt đầu Trang 8, `0` lỗi LaTeX). *Lưu ý:* gỡ bỏ các comment nội bộ (`lfcode/night/b200/...`, `experiments/reach_dev/pool/...`, `"The partner's list..."`) trước khi phát hành source bundle.
- **Fig. 1 (`fig_teaser.png`, p.2):** Đẹp, màu thân thiện mù màu; nên tách rạch ròi ví dụ đơn (`8/8 correct`) với trung bình 95 câu (5 seeds), tăng cỡ chữ phụ (`3.7–4.3 pt` rất nhỏ khi in) và nhắc số liệu LLaDA trong caption.
- **Fig. 2 (`fig_first_token.png`, p.4):** *Left:* thiếu colorbar, tô xám giống nhau cho `-0.36`, `0`, `+0.08`, trộn `0` với `+0.03`, làm nổi quá mức hàng `n=2,3`. *Right:* thiếu `Accuracy` / `matched-hit #Ans` / CI bands, marker `28–31` dính sát (nên thêm inset).
- **Fig. 3 (`fig_method.png`, p.6):** Cột trái tổng `89%` (`softmax(z)`, `T=1`) nhưng chân cột ghi `T=0.6`, không in `340:1`/`2.4:1`, cột giữa rút gọn `Eq. (2)`, hàng 8 drafts trên cùng chỉ dùng viền xanh/đỏ (nên thêm `✓/✗`).
- **Fig. 4 (`fig_story.png`, p.8):** Chấm `EGI` và `TLC` dính sát trên `Dream Base`/`LLaDA Base`, 5 baselines không nhãn, thiếu CI, chữ phụ `~5.0–5.3 pt`, đảo thứ tự `Dream Base` trước `LLaDA Base`.
- **Fig. 5 (`fig_predicted.png`, p.20):** Chồng marker ở `62–70%` Acc và `2.25–2.45` `#Ans`; cần tách màu/ký hiệu **prospective (6)** vs **retrospective (15)**, ghi rõ `MAE` và `gold-scored offline estimate`.
- **Fig. 6 (`fig_more_drafts.png`, p.21):** Nên ghi rõ `(log scale)` trên trục hoành, thêm CI bands và cân nhắc đưa lên phần chính (vì trực tiếp chứng minh claim `8 vs 40` của Abstract lẫn sự bám sát của `EGI` tại `K=40`).
- **Layout Appendix:** Bảng `7–8` trôi sang Appendix B, bảng `15` trôi sang Appendix E; thêm `p`-value hiệu chỉnh Holm trong `Table 3` / chú thích `^\circ` rõ ràng trong `Table 1`.

---

## 7. Lộ trình Sửa theo Thứ tự Ưu tiên (Action Plan P0 / P1 / P2)

### P0 — Bắt buộc trước khi submit (Giải quyết Reject-Blockers & Reproducibility)
- [ ] **P0.1 — Tách explicit prefix khỏi natural branch point** ([findings.tex](../../overleaf_paper/sections/findings.tex), [items.tex](../../overleaf_paper/tables/items.tex), [abstract.tex](../../overleaf_paper/sections/abstract.tex)): bổ sung tập chẩn đoán natural shared-prefix không ghi sẵn *"starts with..."* (`n ≥ 25–30` mỗi ô, đủ 5 seeds) *hoặc* thu hẹp rõ claim C1/Abstract về constrained short-answer prompts.
- [ ] **P0.2 — Đánh giá fresh blind held-out set** ([details.tex:22-26](../../overleaf_paper/sections/details.tex#L22-L26), [overlap.tex](../../overleaf_paper/tables/overlap.tex)): chạy khóa cứng trên 1 benchmark đa đáp án mới tách biệt từ vựng đáp án với dev (hoặc công bố tách bạch rõ *"previously observed evaluation set"* + hồi quy kiểm soát `log G_i` và overlap).
- [ ] **P0.3 — Benchmark end-to-end `ListSample` & đo latency thực** ([steps.tex](../../overleaf_paper/tables/steps.tex), [cost.tex](../../overleaf_paper/tables/cost.tex), [experiments.tex:45-47](../../overleaf_paper/sections/experiments.tex#L45-L47)): chạy thực tế `ListSample` (có & không immediate stop, `8` vs `16` candidates) thay vì chỉ ghi kỳ vọng lý thuyết.
- [ ] **P0.4 — Sửa lỗi số liệu & xác minh log gốc**:
  - Kiểm tra và sửa **`-0.31 [-0.98, 1.34]`** ở [appendix.tex:28](../../overleaf_paper/sections/appendix.tex#L28) (nghi gõ nhầm từ `[-1.98, 1.34]`).
  - Giải trình **`SRD` `67.37 → 65.26` (`2/95`)** giữa [criteria.tex:21](../../overleaf_paper/tables/criteria.tex#L21) và [main.tex:12](../../overleaf_paper/tables/main.tex#L12).
  - Công bố **`n_eligible = 94` (hay fallback)** của `Dream Base` trong [list.tex:13](../../overleaf_paper/tables/list.tex#L13).
  - Giải thích **`Det` vs `EGI` chênh 2× latency** (`11.3/12.0s` vs `5.6s`) ở [cost.tex:13-14](../../overleaf_paper/tables/cost.tex#L13-L14).
  - Bổ sung số liệu `M3` (và `LFstart2`) để tái lập `T4`/`T7`, làm rõ `T6` dùng mean hay upper CI ([criteria.tex](../../overleaf_paper/tables/criteria.tex)).
- [ ] **P0.5 — Hoàn thiện `Algorithm 1`, `Eq. (5)` & prompts** ([algorithm.tex](../../overleaf_paper/sections/algorithm.tex), [details.tex:9-15,39-44](../../overleaf_paper/sections/details.tex#L9-L15)): sửa `2N → 2N-1`, ghi rõ tái sử dụng `z` cache & lý do cắt `V: 16 → 8`, viết công thức đóng cho `r_i` và reweighting sàn `0.05 b`, công bố exact CoverageQA format prompt, judge rubric, 24 short requests, checkpoint IDs.
- [ ] **P0.6 — Ablation `Eq. (5)` trên `Infinity-Chat` & báo đủ kết quả Dream 84.6%** ([experiments.tex:73-77](../../overleaf_paper/sections/experiments.tex#L73-L77), [open.tex](../../overleaf_paper/tables/open.tex)): thêm `EGI + Eq. (5)` và `Prefix T=0.6 + Eq. (5)`; nhắc rõ Dream trượt 85% compliance và 80% effective-opening criterion.
- [ ] **P0.7 — Sửa `refs.bib`, `EGI` pointer & `Limitations`** ([refs.bib](../../overleaf_paper/refs.bib), [appendix.tex:42](../../overleaf_paper/sections/appendix.tex#L42), [limitations.tex](../../overleaf_paper/sections/limitations.tex)): cập nhật 9 proceedings công khai, kiểm tra lại `Section 6.2` vs `Algorithm 1` của Jeon et al., bổ sung `Yeom et al.` (ít nhất), đưa adaptive reuse / overlap / compliance / latency vào `Limitations`.
- [ ] **P0.8 — Báo `R@8` trên 88 câu đa đáp án & thống kê `m ≥ 2` của `Eq. (7)`** ([appendix.tex:62-71](../../overleaf_paper/sections/appendix.tex#L62-L71), [main.tex](../../overleaf_paper/tables/main.tex)): kèm paired 95% CI cho `D_8^{OF} − D_{40}^{Det}` và báo số liệu Holm ngay trong `Table 3`.

### P1 — Nâng điểm lên Clear Accept (ACL Main)
- [ ] So sánh công bằng `TLC`/`DAEDAL`/`TCT` có `top-p=0.95` + pre-sample ranking; đường biên Pareto theo **wall-clock giây & token-FLOPs**; thêm baseline có verification (`Prism` hoặc reranked `EGI`) và `AR + OpenFirst opening rule` (`Table 12`).
- [ ] Ablation tách canvas `46` vs `64` trong `Table 2`/`Table 6` và `Position × Verification` factorial.
- [ ] State replay `2×2` cho step `31 vs 32` và mở rộng forced-step sweep sang 2 Base models.
- [ ] Human validation stratified trên đáp án bị scorer từ chối / `b=1` diagnostic lists (`G=13–18`) / verifier false negatives (`Tesla`-like long-tail bias).
- [ ] Nâng `LLaDA Base` (và diagnostic runs chính) lên đủ 5 seeds; thêm `LLaDA2.0-mini` / `SDAR` citations & IDs trong `Table 16`.
- [ ] Chạy thử mở rộng `OpenFirst → OpenBranch` (kích hoạt mở rộng tại vị trí đầu tiên có entropy vượt ngưỡng) và kiểm tra khi **không** strip format instruction khỏi `{q}`.

### P2 — Polish trình bày, hình vẽ & vệ sinh source
- [ ] Chỉnh cả 6 hình theo Mục 6 (`Fig. 1` font, `Fig. 2` diverging cmap + Accuracy + inset + `n≤3`, `Fig. 3` `89%`/logit chain/`✓✗`, `Fig. 4` gỡ đè `EGI`/`TLC` + CI + font, `Fig. 5` prospective vs retrospective + `MAE`, `Fig. 6` log scale + CI).
- [ ] Thống nhất thứ tự `LLaDA` rồi `Dream` ở mọi hình/bảng/text; giải thích protocol difference giữa Section 4.3 và Table 6; làm rõ `^\circ` vs bold trong `Table 1`; đổi nhãn `written → Generated dev`; rút bớt rhetorical questions để chuyển `Algorithm 1` & 3 prompts vào 8 trang chính; xóa comment nội bộ khỏi `.tex`/`.bib` trước khi nộp source.

---

## 8. Tài liệu đính kèm
- Toàn văn Biên 1 — Astra (`gpt-6.3-astra`, `xhigh`): [review_1_astra.md](./reviews/review_1_astra_gpt63.md)
- Toàn văn Biên 2 — Gemini Carbon (`gemini-4-carbon-high`, tới Mục 9.1): [review_2_carbon.md](./reviews/review_2_carbon_gemini4.md)
- Log & lệnh chạy lại Claude Opus 5.5 (`claude-opus-5-5-high` sau `08:41 UTC`): [review_2_claude.md](./reviews/review_2_claude_opus55_status.md)
- Toàn văn Biên 3 — Gemini Neon (`gemini-4-neon-xhigh`): [review_3_gemini.md](./reviews/review_3_neon_gemini4.md)
- PDF đã biên dịch từ Overleaf: [paper.pdf](./snapshot/paper.pdf)
- Báo cáo pre-audit tự động: [pre_audit.md](./audit/pre_audit.md)
