# Phản Biện Mù 3 Biên — Vòng 2 (`SCOUT`, `2026-12-28`)

> **Bản thảo:** *"First Token, Last Choice? Tracing Answer Collapse in Masked Diffusion Language Models"* (`\ours` = `SCOUT`)  
> **Overleaf Project ID:** `6b289bc01bdca6126f524560` (snapshot đóng băng **`2026-12-28 12:05 UTC`**, `25` trang A4, `36` file `.tex` active, `11` hình PDF render PNG 150 DPI, `54` mục `refs.bib`)  
> **Liên kết nhanh:** [Vòng 1 (`OpenFirst`, `2.5/5`)](../peer_review_2026-12-28/README.md) · [Roadmap chi tiết](../acl2027_clear_accept_roadmap_2026-12-28/README.md) · [Kế hoạch Thực thi Cuối cùng (Khóa Cứng)](../acl2027_final_execution_plan_2026-12-28/00_FINAL_STORY_AND_TIERED_EXECUTION_PLAN.md)

---

## 1. Bảng Điểm Đồng Thuận & Biến Động Vòng 1 → Vòng 2

| Tiêu chí | Astra 6.3 (`gpt-6.3-astra`) | Claude Opus 5.5 (`claude-opus-5-5-high`) | Neon (`gemini-4-neon-xhigh`) | **Đồng thuận Vòng 2 (`SCOUT`)** | *So với Vòng 1 (`OpenFirst`)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Soundness (1–5)** | `3.0` | `3.0` | `2.5` | **`2.8 / 5`** | `↑ +0.3` |
| **Excitement / Novelty (1–5)** | `3.5` | `2.5` | `3.0` | **`3.0 / 5`** | `→ ~0.0` |
| **Clarity (1–5)** | `4.0` | `2.0` | `2.5` | **`2.8 / 5`** | `↓ −0.7` |
| **Reproducibility (1–5)** | `2.5` | `3.0` | `2.0` | **`2.5 / 5`** | `→ ~0.0` |
| **Overall ARR (1–5)** | **`2.5 / 5`** | **`2.5 / 5`** | **`2.5 / 5`** | **`2.5 / 5`** | **`→ 0.0` (3/3)** |
| **NeurIPS / ICML (1–10)** | `5.0 / 10` | `4.0 / 10` | `4.5 / 10` | **`4.5 / 10`** | `↑ +0.5` |
| **Confidence (1–5)** | `4.5` | `4.0` | `4.5` | **`4.3 / 5`** | `↑ +0.3` |
| **ACL Main Verdict** | **Weak Reject** | **Weak Reject** | **Weak Reject** | **Weak Reject (3/3)** | Không đổi |
| **ACL Findings Verdict** | **Weak Accept** | **Borderline** | **Borderline / Weak Reject** | **Borderline → Weak Accept** | `↑` nhẹ |

> [!NOTE]
> **Minh bạch nguồn gốc snapshot:** Cả 3 reviewer đều chấm **đủ 100% model thật** (không fallback) ở chế độ blind & read-only trên cùng snapshot đóng băng **`2026-12-28 12:05 UTC`**. Sau `12:05 UTC` (lúc `12:57 UTC`), Overleaf ghi nhận thêm `22` file chỉnh sửa trực tiếp (chủ yếu copyediting/renumbering) chưa gộp vào snapshot này.

---

## 2. Cấu trúc Thư mục

```text
docs/peer_review_round2_2026-12-28/
├── README.md                              ← Tổng quan & bảng điểm Vòng 1 → Vòng 2
├── 00_AREA_CHAIR_META_REVIEW_ROUND2.md    ← Tổng hợp Area Chair, 5 Kill-Shots, P0/P1/P2
├── reviews/
│   ├── review_1_astra_gpt63.md            ← Toàn văn Biên 1 (Astra 6.3, 135 KB, exit 0)
│   ├── review_2_claude_opus55.md          ← Toàn văn Biên 2 (Claude Opus 5.5, 48 KB, exit 0)
│   └── review_3_neon_gemini4.md           ← Toàn văn Biên 3 (Neon, 122 KB, exit 0)
├── audit/
│   ├── pre_audit.md                       ← Báo cáo pre-audit tự động (36 .tex, 11 figs, 54 refs)
│   ├── pre_audit.py                       ← Script pre-audit
│   ├── review_prompt.md                   ← Prompt phản biện mù dùng cho Astra & Neon
│   ├── review_prompt_claude.md            ← Prompt phản biện mù tối ưu số lượt đọc cho Claude
│   ├── overleaf_build.log                 ← Log biên dịch LaTeX (0 lỗi, 1 Underfull vbox)
│   ├── pdfinfo.txt                        ← Metadata PDF 25 trang A4
│   └── round1_to_round2_files.txt         ← Danh sách 47 file đổi/thêm từ Vòng 1 → Vòng 2
└── snapshot/
    ├── paper.pdf                          ← PDF 25 trang đóng băng lúc 12:05 UTC
    ├── manuscript_bundle.txt              ← Toàn bộ 36 file .tex active + refs.bib (1,762 dòng)
    └── figures_png/                       ← 11 hình PNG 150 DPI
```

### Thứ tự đọc khuyến nghị
1. [`00_AREA_CHAIR_META_REVIEW_ROUND2.md`](./00_AREA_CHAIR_META_REVIEW_ROUND2.md)
2. [`reviews/review_1_astra_gpt63.md`](./reviews/review_1_astra_gpt63.md) · [`reviews/review_2_claude_opus55.md`](./reviews/review_2_claude_opus55.md) · [`reviews/review_3_neon_gemini4.md`](./reviews/review_3_neon_gemini4.md)
3. Xem kết quả hội tụ 3 bên và kế hoạch thực thi chốt cứng tại [`../acl2027_final_execution_plan_2026-12-28/00_FINAL_STORY_AND_TIERED_EXECUTION_PLAN.md`](../acl2027_final_execution_plan_2026-12-28/00_FINAL_STORY_AND_TIERED_EXECUTION_PLAN.md).
