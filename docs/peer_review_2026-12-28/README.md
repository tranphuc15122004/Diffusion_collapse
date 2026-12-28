# Gói Phản Biện 3 Biên (Blind A\* Peer Review) — 2026-12-28

- **Bản thảo:** *Where Do the Other Answers Go? Tracing Answer Collapse in Masked Diffusion Language Models*
- **Overleaf Project ID:** `6b289bc01bdca6126f524560` (nguồn đối chiếu: [overleaf_paper](../../overleaf_paper))
- **Bản PDF đã phản biện:** [paper.pdf](./snapshot/paper.pdf) — 23 trang, khổ A4, template `\usepackage[review]{acl}` (8 trang nội dung chính trước `Limitations`, `0` lỗi LaTeX)
- **Kết luận đồng thuận (Area Chair):** **ARR 2.5 / 5 — Weak Reject (ACL Main) / Borderline (ACL Findings) / 4 / 10 (NeurIPS, ICML)**

---

## Cấu trúc thư mục

```text
docs/peer_review_2026-12-28/
├── README.md                              # File này: mục lục & tóm tắt nhanh
├── 00_AREA_CHAIR_META_REVIEW.md           # Báo cáo tổng hợp 3 biên, fact-check source & lộ trình P0/P1/P2
├── reviews/
│   ├── review_1_astra_gpt63.md            # Toàn văn Biên 1 — Astra (gpt-6.3-astra, xhigh, 158 KB)
│   ├── review_2_carbon_gemini4.md         # Toàn văn Biên 2 — Gemini Carbon (gemini-4-carbon-high, 98 KB)
│   ├── review_3_neon_gemini4.md           # Toàn văn Biên 3 — Gemini Neon (gemini-4-neon-xhigh, 48 KB)
│   └── review_2_claude_opus55_status.md   # Log chặn quota 429 của Claude Opus 5.5 + lệnh chạy lại
├── audit/
│   ├── review_prompt.md                   # Prompt phản biện mù chuẩn A* gửi cho các biên
│   ├── pre_audit.md                       # Báo cáo kiểm định tự động LaTeX/BibTeX/page limit
│   ├── pre_audit.py                       # Script sinh pre_audit.md & manuscript_bundle.txt
│   ├── overleaf_build.log                 # Log biên dịch gốc từ Overleaf
│   └── pdfinfo.txt                        # Metadata PDF đã biên dịch
└── snapshot/
    ├── paper.pdf                          # Bản PDF 23 trang tại thời điểm phản biện
    ├── manuscript_bundle.txt              # Bản gộp 30 file .tex active + refs.bib có số dòng
    └── figures_png/                       # 6 hình PNG 180 DPI các reviewer đã trực tiếp soi
```

---

## Bảng điểm & độ phủ từng biên

| Biên | Model & Harness | Trạng thái | Kết luận | Link |
| :--- | :--- | :--- | :--- | :--- |
| **Biên 1** | **Astra** (`gpt-6.3-astra`, `xhigh`, Codex CLI) | Hoàn tất 100% (kiểm định vector PDF, exact bootstrap Table 17, xác thực online `refs.bib`) | ARR **2.5/5** · ACL Main **Weak Reject** · Findings **Borderline** · NeurIPS/ICML **4/10** | [review_1_astra_gpt63.md](./reviews/review_1_astra_gpt63.md) |
| **Biên 2** | **Gemini Carbon** (`gemini-4-carbon-high`, AGY CLI) *(thay tạm Claude bị 429)* | Mục 1–9.1 (timeout 20 phút trước Mục 10; kiểm toán 334 CIs) | **4 Fatal + 6 Major** *(tương đương Weak Reject ACL Main)* | [review_2_carbon_gemini4.md](./reviews/review_2_carbon_gemini4.md) |
| **Biên 3** | **Gemini Neon** (`gemini-4-neon-xhigh`, AGY CLI) | Hoàn tất 100% (tiếng Anh) | **5 Major + 7 Minor** *(tương đương Borderline / Weak Reject)* | [review_3_neon_gemini4.md](./reviews/review_3_neon_gemini4.md) |
| *(Chờ reset)* | **Claude Opus 5.5** (`claude-opus-5-5-high`, AGY CLI) | Chặn quota `429` tới `2026-12-28 08:41 UTC` | Lệnh chạy lại có sẵn | [review_2_claude_opus55_status.md](./reviews/review_2_claude_opus55_status.md) |

---

## Bắt đầu đọc nhanh

1. Đọc [00_AREA_CHAIR_META_REVIEW.md](./00_AREA_CHAIR_META_REVIEW.md) để nắm:
   - Ma trận điểm & đồng thuận 3 biên.
   - 10 lỗ hổng đồng thuận mức chí mạng (đã kiểm chứng trên `.tex`/`.bib` gốc).
   - Các phát hiện độc đáo của riêng từng biên (`-0.31 [-0.98, 1.34]`, `SRD 67.37 → 65.26`, `Dream Base 94/95`, `Det vs EGI latency 2×`, `Algorithm 1` & `Eq. (5)`, `EGI Section 6.2`, 9 venue `@misc` cần nâng cấp).
   - Lộ trình sửa **P0 / P1 / P2** ánh xạ thẳng tới từng file `.tex`.
2. Tra cứu chi tiết từng phản biện gốc trong [`./reviews/`](./reviews/).
3. Đối chiếu build, BibTeX & prompt gốc trong [`./audit/`](./audit/) và bản snapshot PDF/nguồn/hình trong [`./snapshot/`](./snapshot/).

## Top 5 P0 cần xử lý trước tiên

1. **Confound explicit prefix** trong bộ diagnostic 40 câu (`18/19` LLaDA, `18/18` Dream ghi sẵn *"starts with..."*; `b=3,4` chỉ `n=2–3`).
2. **Candidate-list shortcut (`List only`)** đạt `63.80/1.89` (LLaDA) và `67.98/2.25` (Dream) chỉ với `≤67/251` seq evals — cần chạy `ListSample` thực tế & đo latency.
3. **Tái sử dụng test set (`N=95, 50`) & overlap cao** (`47/95` câu gánh `90.7%`/`83.3%` tổng weighted matched gain).
4. **4 bất nhất số liệu cần đối chiếu log gốc:** `-0.31 [-0.98, 1.34]` ([appendix.tex](../../overleaf_paper/sections/appendix.tex#L28)), `SRD 67.37 → 65.26` ([criteria.tex](../../overleaf_paper/tables/criteria.tex#L21) vs [main.tex](../../overleaf_paper/tables/main.tex#L12)), mẫu số `Dream Base 94/95` ([list.tex](../../overleaf_paper/tables/list.tex#L13)), và `Det vs EGI` chênh 2× latency ([cost.tex](../../overleaf_paper/tables/cost.tex#L13-L14)).
5. **Hoàn thiện `Algorithm 1`, `Eq. (5)`, ablation `Infinity-Chat`, sửa `refs.bib` & `Fig. 1–6`**.
