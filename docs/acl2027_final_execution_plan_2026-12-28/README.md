# ACL 2027 — Gói Kế Hoạch Thực Thi Cuối Cùng (Khóa Cứng 3 Bên)

> **Tài liệu nguồn duy nhất có hiệu lực thi hành** (thay thế phạm vi mở rộng cũ tại [`../acl2027_clear_accept_roadmap_2026-12-28/`](../acl2027_clear_accept_roadmap_2026-12-28/README.md)).  
> **Ngày khóa:** `2026-12-28` · **Hội đồng:** `Astra 6.3` (`gpt-6.3-astra`) × `Claude Opus 5.5` (`claude-opus-5-5-medium`) × `Neon` (`gemini-4-neon-xhigh`).

---

## 1. Cấu trúc Thư mục

```text
docs/acl2027_final_execution_plan_2026-12-28/
├── README.md                                       ← Mục lục & thứ tự đọc
├── 00_FINAL_STORY_AND_TIERED_EXECUTION_PLAN.md     ← ★ MASTER PLAN hợp nhất: Story, Insight, Thực nghiệm phân tầng, Lịch Path 1 vs Path 2
├── 01_LOCKED_3WAY_CONVERGENCE_CONTRACT.md          ← Hợp đồng 3 bên chốt scope, chống vòng lặp (2 vòng tranh biện chéo)
├── 02_EXTERNAL_35_CRITIQUE_AND_45_BLUEPRINT.md     ← Thẩm định bản review ngoài 3.5/5 & bản đồ nâng cấp 3.5 → 4.0 → 4.5/5
├── deliberation_3way/                              ← Toàn văn 2 vòng trao đổi 3 bên (chấm dứt vòng lặp)
│   ├── convergence_brief.md
│   ├── round1/{prompt_round1.md, stance_1_astra.md, stance_2_claude.md, stance_3_neon.md}
│   └── round2/{prompt_round2.md, vote_1_astra.md, vote_2_claude.md, vote_3_neon.md}
└── external_35_audit/                              ← Toàn văn thẩm định bản review ngoài 3.5/5
    ├── dossier_external_review.md
    ├── prompt_panel_45.md
    ├── critique_1_astra.md
    ├── critique_2_claude.md
    └── critique_3_neon.md
```

## 2. Thứ tự Đọc Nhanh
1. **Đọc đầu tiên:** [`00_FINAL_STORY_AND_TIERED_EXECUTION_PLAN.md`](./00_FINAL_STORY_AND_TIERED_EXECUTION_PLAN.md)
2. **Chi tiết biểu quyết chống vòng lặp:** [`01_LOCKED_3WAY_CONVERGENCE_CONTRACT.md`](./01_LOCKED_3WAY_CONVERGENCE_CONTRACT.md)
3. **Chi tiết thẩm định bản review ngoài `3.5/5` & `4.5/5` gap:** [`02_EXTERNAL_35_CRITIQUE_AND_45_BLUEPRINT.md`](./02_EXTERNAL_35_CRITIQUE_AND_45_BLUEPRINT.md)

## 3. Liên Kết Toàn Chuỗi Hồ Sơ Phản Biện
- **Vòng 1 (`OpenFirst`, `2.5/5`):** [`../peer_review_2026-12-28/00_AREA_CHAIR_META_REVIEW.md`](../peer_review_2026-12-28/00_AREA_CHAIR_META_REVIEW.md)
- **Roadmap kỹ thuật & LaTeX/BibTeX chi tiết:** [`../acl2027_clear_accept_roadmap_2026-12-28/README.md`](../acl2027_clear_accept_roadmap_2026-12-28/README.md) *(dùng làm tài liệu tra cứu phụ lục bugfix, công thức `Eq. 5`/`Alg. 1`/`refs.bib`)*
- **Vòng 2 (`SCOUT`, `2.5/5` 3/3):** [`../peer_review_round2_2026-12-28/00_AREA_CHAIR_META_REVIEW_ROUND2.md`](../peer_review_round2_2026-12-28/00_AREA_CHAIR_META_REVIEW_ROUND2.md)
