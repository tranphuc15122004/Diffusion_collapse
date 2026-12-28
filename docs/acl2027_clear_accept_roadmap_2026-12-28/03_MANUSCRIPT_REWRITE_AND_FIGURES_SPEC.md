# 03 — Manuscript Rewrite (8 Trang Self-Contained), Figures, Tables & `refs.bib`

> Mục tiêu: Đưa bản thảo từ tình trạng *"phụ thuộc quá nhiều vào Appendix, prompt ẩn, hình chữ nhỏ, số chưa đóng"* lên bản **ACL 2027 Main 8 trang hoàn toàn self-contained** (`Limitations`, `Ethics`, `References`, `Appendix` không giới hạn trang).

---

## 1. Ngân Sách 8 Trang Self-Contained (Mỗi Trang Một Vai Trò Rõ)

| Trang | Nội dung chính | Yếu tố bắt buộc phải nằm trong thân chính (không giấu xuống Appendix) |
| :---: | :--- | :--- |
| **Trang 1** | Title, Abstract (5 câu), Introduction, **4 Contributions**, Mini-anchor số liệu | Nêu rõ định vị Special Theme (*decoding-induced answer homogenization*), kết quả `First-Token Sufficiency`, cảnh báo `adaptive reuse` đã đóng bằng hold-out mới. |
| **Trang 2** | **Fig. 1 (`fig_teaser`)** + Section 2: Problem Setup & Evaluation Metrics | Định nghĩa `CoverageQA` canonical (sau **E-SCORE**), `R_macro,2@8` & `R_micro,2@8` trên `|Q_2|=88`, `Eq. (7)` `U(m)` + `ΔU_{≥2}` + `Ĉ` (kèm cảnh báo Simpson), `SVP` & BGE-M3 `0.85` (`ARI=0.635`). |
| **Trang 3** | Section 3: **Mechanistic Diagnosis** (`Natural-Prefix N90/N120`, `2×2` Replay, `Position×Verify`) + **Fig. 2** | Đẩy **Natural-Prefix** lên main (chuyển explicit `Table 17` cũ xuống Appendix!), kèm `C_2 - C_1` DiD có CI, `Step 31/32` `2×2` replay, và **`Position×Verification`** summary. |
| **Trang 4** | Section 4: **Method — Eq. (5), `∂D_K/∂β`, `Algorithm 1` compact & 3 Verification Prompts nguyên văn** | Dán dạng đóng **`Eq. (5)`** (Mục 2.1 tài liệu `02`), **`Algorithm 1`** compact có nhánh **`OpenFirst-Fast` (`ListSample`)** (Mục 2.2), **`∂D_K/∂β`** (Mục 2.4), và **box chứa 3 verification prompts nguyên văn** (tránh phê bình "thiếu prompt trong thân bài"). |
| **Trang 5** | Section 5.1: **Closed-QA Main Results** (**Table 1 compact** + `ListSample` E2E + Hold-outs) | `Det`, `EGI`, `strongest matched top-p block baseline`, `ListSample` (`OpenFirst-Fast`), `OpenFirst-Full`, `AR+OpenFirst`; rõ mẫu số `95/88`, `newq2rest 63/62/54`, `short_test_30`, `F80`; công bố thẳng `LLaDA R@8 p_Holm=0.71`. |
| **Trang 6** | Section 5.2: **Open-Ended (`Infinity-Chat`), `Eq. (5)` Factorial, Human Audit & Popularity Bias** | Bảng compact `Eq. (5)` 2×2+1 decomposition (SVP, `Distance` kèm mẫu số `/28`, route counts), `blind LLM + 2-annotator human eval` (Cohen's $\kappa$), **Dream `84.6%` compliance guardrail** (mẫu số short prompts), và `popularity-bias retention`. |
| **Trang 7** | Section 5.3: **Fair Compute Pareto (`Fig. 6` thay bằng B200 Pareto) & Generalization** | Latency `p50/p95`, FLOPs, tokens, **3 chunk modes**, `EGI-16`, `EGI+self-check`, `Prism-style` (local adapt), `K=1` (`ListArgmax`), `LLaDA2.0-mini`, **Non-terse probe** & 1 đoạn ngắn `OpenBranch` (nếu có). |
| **Trang 8** | Section 6: **Related Work** (gồm 5 bài mới + Prism/Che/Wu/TAPS/SDAR) + **Conclusion** | Định vị sắc nét trước `Yeom`, `Xu & Bouyarmane`, `DiSE`, `SMC`, `Conf-Remasking`, `Prism`, `Che`, `Wu`; đoạn ngắn *Adaptive-reuse disclosure & research hygiene*; sau ranh giới trang 8 là **Limitations** (tối đa 1 cột) → **Ethics** → **References** → **Appendix**. |

---

## 2. Đặc Tả Thiết Kế Lại `Fig. 1–6`

*Quy chuẩn chung:* Font in thực tế **≥ 7.5–8 pt** (đo ở đúng kích thước cột ACL `3.25 in` / 2 cột `6.75 in`), bảng màu **Okabe-Ito** an toàn cho người mù màu, xuất **vector PDF** (nhúng font, không rasterize text), kiểm tra PyMuPDF montage 180 DPI không đè nhãn trước khi nộp.

| Hình | Vị trí mới | Thay đổi thiết kế bắt buộc |
| :--- | :---: | :--- |
| **`Fig. 1` (`fig_teaser`)** | Trang 2 | Tách bạch *example batch minh họa* (ghi rõ selection rule & `seed 404`) khỏi *summary `95` câu*; hiển thị cả `LLaDA` & `Dream`, `#Ans` và `Acc` kèm 95% CI. |
| **`Fig. 2` (`fig_first_token`)** | Trang 3 | **Trái:** Natural-Prefix primary (`C_2 - C_1` dot+interval từng strata `b`, in `N` ngay trên panel; đẩy explicit cũ xuống Appendix). **Phải:** Timing curve dùng **diverging colormap** quanh 0, chung trục `x` cho `Acc`, raw `#Ans`, và matched effect; inset vùng `28–32`; CI cho `31/32` và cổng `m ≥ 2` + `2×2` replay mini-panel. |
| **`Fig. 3` (`fig_method`)** | Appendix *(1 panel nhỏ ở Trang 4 nếu đủ chỗ)* | Sửa biểu đồ khối lượng từ raw example để **tổng đủ 100%** (hiển thị rõ `other + stop + excluded` theo đúng mẫu số). Tách **`T=1`** (chọn support), **`T=0.6`** (reference), **`T=4`** (trước verify), và **`T=4, β=2.5`** (sau verify); regenerate đúng tỷ lệ (`340:1` / `2.4:1` chỉ ghi nếu raw khớp!). Dùng `✓/✗` và nhãn `Tesla`. |
| **`Fig. 4` (`fig_story`)** | Appendix *(hoặc Trang 8 nếu có đủ 5 seed LLaDA Base)* | Plot mũi tên `Base → Instruct` cho `LLaDA` rồi `Dream` kèm **paired CI**; direct-label `Det`, `EGI`, `TLC`, `List`, `OpenFirst`. Đánh dấu kiểu nét khác nếu `LLaDA Base` mới chỉ có 2 seeds. |
| **`Fig. 5` (`fig_predicted`)** | Appendix | Hai facet tách biệt: **`prospective no-check (6)`** vs **`retrospective (15)`**; plot residual + CI quan sát + slope/intercept; tái tính và in đúng MAE (**vector audit trước đó: `~2.124` vs `~0.804 pp`** — phải regenerate từ raw JSON trước khi xuất!). Ghi nhãn *gold-scored offline expectation*. |
| **`Fig. 6` (`fig_pareto` mới / `fig_more_drafts`)** | **Main Trang 7 = B200 Pareto (`E-PARETO`)** · `K`-scaling curve giữ Appendix | Main: 2 hàng (`closed` / `open`), trục x = **wall-clock p50 (ms/s)** (cùng backend `native_batch8`), nhãn `K=1/8/16`, đường biên Pareto nối `ListArgmax`, `ListSample`, `OpenFirst`, `EGI-8/16`, `Prism-style`. *(Nếu thiếu E-PARETO thì gỡ speed headline và đưa `fig_more_drafts` log-scale `K=8/16/40` lên Trang 7.)* |

---

## 3. Kế Hoạch Cập Nhật `Table 1–17`

| Bảng | Thay đổi cốt lõi | Placement |
| :--- | :--- | :---: |
| **`1 main.tex`** | Rút gọn: `Det`, `EGI`, mạnh nhất matched `top-p` block baseline, `ListSample` (`OpenFirst-Fast`), `OpenFirst-Full`, `AR+OpenFirst`; ghi rõ **`95/88`**, tách panel `open`. In đậm best mean, ký hiệu `†` theo Holm, CI unadjusted ghi chú rõ. Bảng full arms chuyển Supplement. | Main p.5 |
| **`2 steps.tex`** | **Gộp với `Table 6` (`factors.tex`).** Dòng expectation offline tách khỏi `ListSample` chạy thật. In support, canvas, `R`, routing, seed. | Appendix |
| **`3 paired.tex`** | `Δ` kèm CI, `p`, `p_Holm`, matched `N`; thêm `D_8 - D_40`, `|Q_2|=88`, `ΔU_{≥2}`, `Ĉ`. Giữ một thứ tự `Model × Metric` nhất quán toàn bài. | Appendix |
| **`4 grid.tex`** | Đổi `"written"` thành **`"Generated dev"`**; ghi `50/30` & `120`; chú thích overlap `newr_092 ↔ covqa_016` và rule chọn `β=2.5` kèm selection uncertainty. | Appendix |
| **`5 base.tex`** | Đồng bộ thứ tự model & seed; nếu `LLaDA Base` có 3 seed bổ sung không đủ roster, chỉ in contrasts 5-seed tương ứng. | Appendix |
| **`6 factors.tex`** | Gộp với `Table 2`; thêm `prior16`, `release1`, canvas sensitivity, chi phí compute thực của `beta0`. | Appendix |
| **`7 open.tex`** | Thêm route counts, **usable numerator `/28`**, mẫu số `Distance`, `Eq. (5)` factorial, blind judge + human preference. Ghi rõ Dream compliance thuộc bảng câu ngắn. | Compact Main p.6 + Full App |
| **`8 list.tex`** | In `eligible/fallback` (`Dream Base 94/95`), AUC **micro vs macro theo câu**, `ties=0.5`, accuracy theo prior rank, **answer retention**, rounding note (`run_first.py:72`). | Appendix |
| **`9 position.tex`** | Đưa chẩn đoán cũ (`explicit`) xuống Appendix, gắn cờ `explicit`/`natural` & `n≤3`; bảng **Natural-Prefix `N90`/`N120`** lên Main. | App (cũ) / Main p.3 (mới) |
| **`10 roles.tex`** | Thêm cột `official/adapted`, `rank pre/post`, token support, schedule, runtime backend, verification. Rút 1 bản compact cho các arm chính ở Main. | Appendix |
| **`11 cost.tex`** | Thay bằng **`E-PARETO` B200**: `p50/p95` latency, `calls/rows/tokens/FLOPs`, `K` thực, OOM, paired speed ratio, tách riêng provenance profile cũ. | Compact Main p.7 + Full App |
| **`12 left.tex`** | Bổ sung `AR+OpenFirst` (`Qwen2.5-7B-Inst`, `Llama-3.1-8B-Inst`), paired seeds; tách cost `cached` vs `uncached` và format prompt. | Appendix |
| **`13 criteria.tex`** | In numeric margin & comparator cho từng `T1..T7`, **cohort SRD rõ** (legacy vs rerun), **`T6` = mean Rep4 < 0.02** (+ upper CI), giữ riêng `M3` (`T4/T7`) vs `LFstart2` (Holm 10-arm), Dream compliance guardrail ngay dưới. | Appendix |
| **`14 trade.tex`** | Giữ ở Appendix; in mẫu số cho **`15` Dream failed cells**, dòng **ITT**, và tỷ lệ output validity. | Appendix |
| **`15 overlap.tex`** | `Low/high 48/47`, country counts, `95/94/92`, `G` strata, tách **`newq2rest 63/62/54`**; thêm conditional matched counts & exploratory regression (`log G`, overlap, domain). | Appendix |
| **`16 partner.tex`** | Tách block-transfer replication vs pilot `N≤20`; ghim revision **`inclusionAI/LLaDA2.0-mini`**, **`JetLM/SDAR-8B-Chat-b32`**, `bge-m3`, `contriever`, `e5-large-v2`, DeBERTa-NLI đúng manifest. | Appendix |
| **`17 items.tex`** | Giữ 40 câu gốc có cờ `explicit`, alias/tokenizer version, trạng thái human validation; bộ **Natural-Prefix** & **`F80`** đưa artifact + mẫu đại diện ở Appendix. | Appendix |
| **Bảng mới** | `Table A (Legacy vs Canonical CoverageQA)`, `Table B (Natural-Prefix N90/N120)`, `Table C (2×2 Replay + Pos×Verify)`, `Table D (Non-terse + OpenBranch)`, `Table E (Popularity-Bias Retention)`. | Main (compact) / App (full) |

---

## 4. Kiểm Toán `refs.bib` Đầy Đủ (9 Venue Upgrades + 5 Bài Thiếu + Vệ Sinh)

### 4.1. Chín Entries Cần Nâng Cấp Lên Venue Chính Thức (Giữ Nguyên Citation Key Cũ)

| BibTeX Key | Venue Chính Thức | Metadata / Nguồn Đã Xác Minh (Hợp nhất `Astra` + `Sol`) |
| :--- | :--- | :--- |
| `li2026daedal` | **ICLR 2026** | `@inproceedings`, *Beyond Fixed* — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/940380c12da75e64351cceff4c880557-Abstract-Conference.html) |
| `ni2026flexibility` | **ICML 2026** | PMLR **306**, **93000–93015** (program ID `61998`) — [PMLR](https://proceedings.mlr.press/v306/ni26e.html) |
| `kim2025rainbow` | **ICLR 2026** | *Rainbow Padding* — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/203221ce5041eddbe0800cef81bfb987-Abstract-Conference.html) |
| `li2025samplesmart` | **ICLR 2026** | *Sample Smart, Not Hard* — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/da7ce04b3683b173691ecbb801f2690f-Abstract-Conference.html) |
| `xie2023selfevaluation` | **NeurIPS 2023** | *Self-Evaluation Guided Beam Search for Reasoning* — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/81fde95c4dc79188a69ce5b24d63010b-Abstract-Conference.html) |
| `mudgal2024controlled` | **ICML 2024** | PMLR **235**, **36486–36503** — [PMLR](https://proceedings.mlr.press/v235/mudgal24a.html) |
| `wu2026taps` | **NeurIPS 2026** | Program ID `154837`, arXiv `2601.22629` (*chưa tự điền pages/DOI vì chưa xác minh publisher record*) — tách riêng Jingxuan Wu (TAPS) khỏi Sean Wu (workshop)! |
| `lamont2026odd` | **NeurIPS 2026** | Program ID `148432`, arXiv `2603.04893` (*chưa tự điền pages/DOI khi chưa có archival record*) |
| `zhang2025verbalized` | **ICML 2026** | PMLR **306**, **160073–160152** (program ID `60489`) — [PMLR](https://proceedings.mlr.press/v306/zhang26hy.html) |

- **`wu2026coverage`:** Giữ đúng trạng thái **DiffuLM NeurIPS 2026 Workshop** ([DiffuLM workshop](https://7amin.github.io/diffulm-neurips2026/papers.html) / [NeurIPS virtual](https://neurips.cc/virtual/2026/175958)), không nhầm sang main proceedings hay TAPS.
- **`jeon2026lcr`:** Sửa `"Algorithm 1"` → **`Section~6.2 of \citet{jeon2026lcr}`** ([arXiv HTML 2609.34509 S6.SS2](https://arxiv.org/html/2609.34509v1#S6.SS2)) và ghi rõ khác biệt triển khai của local `egi_paper`.
- **3 entry năm 2027 giữ `To appear`:** `fan2026canvas` (AAAI 2027, `2612.16437`), `hashemzadeh2026order` (ICLR 2027, `2612.30508`), `lin2026repair` (ICLR 2027, `2612.28808`). Không tự bịa proceedings metadata.

### 4.2. Năm Bài Mới Bắt Buộc Bổ Sung + Model/Related Citations

| Bài | Liên kết | Đưa vào mục |
| :--- | :--- | :--- |
| **Yeom et al.**, *Answer First, Reason Later* | [`arXiv:2608.05687`](https://arxiv.org/abs/2608.05687) | Intro, Position analysis |
| **Xu & Bouyarmane**, *Reveal Policies* | [`arXiv:2612.37904`](https://arxiv.org/abs/2612.37904) | Related Work, `Eq. (5)` |
| **Zhong et al.**, *DiSE* | [`arXiv:2603.02760`](https://arxiv.org/abs/2603.02760) | Verification section |
| **Ahmadi et al.**, *Keep the Lineages Alive* | [`arXiv:2610.25932`](https://arxiv.org/abs/2610.25932) | Independent vs interacting drafts |
| **Frković et al.**, *Re-evaluating Confidence Remasking* | [`arXiv:2606.12232`](https://arxiv.org/abs/2606.12232) | `Det` definition & ranking controls |

*Bổ sung trực tiếp thêm:* `Prism` (`2602.01842`), `Che et al.` (`2610.24795`), `LLaDA2.0` (`2512.15745`), `SDAR` (`2510.06303`), HF model cards `inclusionAI/LLaDA2.0-mini` & `JetLM/SDAR-8B-Chat-b32`, và exact IDs cho `BAAI/bge-m3`, `facebook/contriever`, `intfloat/e5-large-v2`, DeBERTa-v3-large NLI.

### 4.3. Vệ Sinh Ẩn Danh Bắt Buộc Trong `.tex` & `refs.bib`
Quét sạch **0 kết quả** trong source Overleaf trước khi xuất PDF nộp:
- `gop`, `partner`, `anhha`, `phuctd8`, `tdphuc`, `docs/v3.4.3_`, `lfcode/night/b200/`, `6b289bc01bdca6126f524560`, absolute home paths, internal review notes trong `refs.bib`, author metadata trong `paper.pdf` và figure PDFs.
- Đồng thời đưa **3 verification prompts nguyên văn** (đối chiếu từ `openfirst.py` `ASK` & `LIST`) vào boxed float/table ở **Trang 4** (hoặc prompt table ngắn gọn Trang 4 + verbatim JSON template Appendix).
