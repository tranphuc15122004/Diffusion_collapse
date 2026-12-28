# ACL 2027 — Lưu Trữ Phản Biện & Gói Kế Hoạch Hội Tụ 3 Bên

> [!IMPORTANT]
> **Bộ kế hoạch thực thi `4.5/5` đầy đủ & mới nhất để bắt tay chạy và viết lại bài:** xem **[`../acl_45_upgrade_plan_2026-12-28/README.md`](../acl_45_upgrade_plan_2026-12-28/README.md)**. Thư mục hiện tại lưu giữ đầy đủ hồ sơ tranh biện, biểu quyết gốc (`00–04`) và toàn văn các phiên hội đồng.

> **Ngày khóa:** `2026-12-28` · **Hội đồng:** `Astra 6.3` (`gpt-6.3-astra`) × `Claude Opus 5.5` (`claude-opus-5-5-medium`, fallback công khai `gpt-6.2-sol` ở phiên `04`) × `Neon` (`gemini-4-neon-xhigh`).

---

## 1. Cấu trúc Thư mục

```text
docs/acl2027_final_execution_plan_2026-12-28/
├── README.md                                       ← Mục lục & thứ tự đọc
├── 00_FINAL_STORY_AND_TIERED_EXECUTION_PLAN.md     ← ★ MASTER PLAN hợp nhất: Story, Insight, Thực nghiệm phân tầng, Lịch Path 1 vs Path 2
├── 01_LOCKED_3WAY_CONVERGENCE_CONTRACT.md          ← Hợp đồng 3 bên chốt scope, chống vòng lặp (2 vòng tranh biện chéo)
├── 02_EXTERNAL_35_CRITIQUE_AND_45_BLUEPRINT.md     ← Thẩm định bản review ngoài 3.5/5 & bản đồ nâng cấp 3.5 → 4.0 → 4.5/5
├── 03_NOVELTY_REFT_INFINITY_CHAT_AUDIT.md          ← ★ Phản biện bổ sung: REFT+EGI+FFS, đảo chiều 3–0 & IC-C cho Infinity-Chat
├── 04_ALGO_V2_DATASETS_MODELS_MATRIX.md            ← ★ Thiết kế 2× B200: UPGRADE-PROBE v2, Constrained Path/Graph & Ma trận Model
├── deliberation_3way/                              ← Toàn văn 2 vòng trao đổi 3 bên (chấm dứt vòng lặp)
│   ├── convergence_brief.md
│   ├── round1/{prompt_round1.md, stance_1_astra.md, stance_2_claude.md, stance_3_neon.md}
│   └── round2/{prompt_round2.md, vote_1_astra.md, vote_2_claude.md, vote_3_neon.md}
├── external_35_audit/                              ← Toàn văn thẩm định bản review ngoài 3.5/5
│   ├── dossier_external_review.md
│   ├── prompt_panel_45.md
│   ├── critique_1_astra.md
│   ├── critique_2_claude.md
│   └── critique_3_neon.md
├── novelty_reft_infinity_audit/                    ← Toàn văn phiên phản biện REFT+EGI+FFS & Infinity-Chat (3–0)
│   ├── dossier_novelty_infinity_45.md
│   ├── prompt_novelty_infinity_45.md
│   ├── delib_1_astra.md
│   ├── delib_2_claude.md
│   └── delib_3_neon.md
└── algo_data_models_audit/                         ← Toàn văn phiên chốt 2× B200 (Astra, Sol fallback cho Claude 429, Neon)
    ├── dossier_algo_data_models.md
    ├── prompt_algo_data_models.md
    ├── resp_1_astra.md
    ├── resp_2_sol_gpt62_fallback.md
    └── resp_3_neon.md
```

## 2. Thứ tự Đọc Nhanh
1. **Đọc đầu tiên:** [`00_FINAL_STORY_AND_TIERED_EXECUTION_PLAN.md`](./00_FINAL_STORY_AND_TIERED_EXECUTION_PLAN.md)
2. **Thiết kế `2× B200` (Thuật toán `v2`, Dataset, Model & 3 Batch):** [`04_ALGO_V2_DATASETS_MODELS_MATRIX.md`](./04_ALGO_V2_DATASETS_MODELS_MATRIX.md)
3. **Phản biện `REFT+EGI+FFS` & `Infinity-Chat`:** [`03_NOVELTY_REFT_INFINITY_CHAT_AUDIT.md`](./03_NOVELTY_REFT_INFINITY_CHAT_AUDIT.md)
4. **Chi tiết biểu quyết chống vòng lặp:** [`01_LOCKED_3WAY_CONVERGENCE_CONTRACT.md`](./01_LOCKED_3WAY_CONVERGENCE_CONTRACT.md)
5. **Chi tiết thẩm định bản review ngoài `3.5/5` & `4.5/5` gap:** [`02_EXTERNAL_35_CRITIQUE_AND_45_BLUEPRINT.md`](./02_EXTERNAL_35_CRITIQUE_AND_45_BLUEPRINT.md)

## 3. Liên Kết Toàn Chuỗi Hồ Sơ Phản Biện
- **Vòng 1 (`OpenFirst`, `2.5/5`):** [`../peer_review_2026-12-28/00_AREA_CHAIR_META_REVIEW.md`](../peer_review_2026-12-28/00_AREA_CHAIR_META_REVIEW.md)
- **Roadmap kỹ thuật & LaTeX/BibTeX chi tiết:** [`../acl2027_clear_accept_roadmap_2026-12-28/README.md`](../acl2027_clear_accept_roadmap_2026-12-28/README.md) *(dùng làm tài liệu tra cứu phụ lục bugfix, công thức `Eq. 5`/`Alg. 1`/`refs.bib`)*
- **Vòng 2 (`SCOUT`, `2.5/5` 3/3):** [`../peer_review_round2_2026-12-28/00_AREA_CHAIR_META_REVIEW_ROUND2.md`](../peer_review_round2_2026-12-28/00_AREA_CHAIR_META_REVIEW_ROUND2.md)
