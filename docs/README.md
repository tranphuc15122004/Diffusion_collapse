# Tài liệu nghiên cứu · ACL 2027

**Thí nghiệm bổ sung cho TWIG · 30/12/2026** — Bắt đầu từ [kế hoạch dành cho đồng tác giả](twig_experiments_2026-12-30/README.md). Xem [đặc tả triển khai](twig_experiments_2026-12-30/01_implementation.md), [phân tích và kiểm tra độ vững](twig_experiments_2026-12-30/02_analysis.md), [hướng dẫn chạy](twig_experiments_2026-12-30/03_runbook.md) và [cấu hình thí nghiệm](twig_experiments_2026-12-30/protocol.json). Có thể kiểm tra dữ liệu ngay trên CPU. Cần triển khai chương trình chạy trước khi thực hiện các thí nghiệm mới.

## Kế hoạch ngày 29/12/2026

> [`locked_research_plan_2026-12-29/README.md`](locked_research_plan_2026-12-29/README.md) tổng hợp kết quả thẩm định bản thảo Overleaf 29/12, kế hoạch 28/12 và kiểm toán log Codex CLI 29/12.
> - **Câu chuyện Insight & Khung 8 trang ACL Main:** [`locked_research_plan_2026-12-29/01_CORE_INSIGHT_AND_PAPER_STORY.md`](locked_research_plan_2026-12-29/01_CORE_INSIGHT_AND_PAPER_STORY.md)
> - **Đặc tả Thuật toán `v2` (`OPB-0` / `OPB+Gate` / `Deep-2-Fixed`) & Rung-1 Shoot-out:** [`locked_research_plan_2026-12-29/02_ALGORITHM_V2_AND_SHOOTOUT_SPEC.md`](locked_research_plan_2026-12-29/02_ALGORITHM_V2_AND_SHOOTOUT_SPEC.md)
> - **Vá lỗi nền `#0`, Ma trận Thực nghiệm (`E1–E4`), Cổng `PASS/PIVOT/ABORT` & Runbook `2× B200`:** [`locked_research_plan_2026-12-29/03_FORENSIC_FIXES_EXPERIMENTS_AND_RUNBOOK.md`](locked_research_plan_2026-12-29/03_FORENSIC_FIXES_EXPERIMENTS_AND_RUNBOOK.md)
> - **Gói phản biện & kiểm toán log Codex CLI 29/12:** [`acl2027_theme_review_2026-12-29/REVIEW_VI.md`](acl2027_theme_review_2026-12-29/REVIEW_VI.md) · [`acl2027_theme_review_2026-12-29/METHOD_VI.md`](acl2027_theme_review_2026-12-29/METHOD_VI.md) · [`ACL_BLIND_REVIEW_2026-12-29_VI.md`](ACL_BLIND_REVIEW_2026-12-29_VI.md)
> - **Kế hoạch 28/12 (Superseded by `2026-12-29`):** [`acl_45_upgrade_plan_2026-12-28/README.md`](acl_45_upgrade_plan_2026-12-28/README.md) · [`acl2027_final_execution_plan_2026-12-28/README.md`](acl2027_final_execution_plan_2026-12-28/README.md)
> - **Phản biện mù Vòng 1 / Vòng 2:** [`peer_review_2026-12-28/00_AREA_CHAIR_META_REVIEW.md`](peer_review_2026-12-28/00_AREA_CHAIR_META_REVIEW.md) · [`peer_review_round2_2026-12-28/00_AREA_CHAIR_META_REVIEW_ROUND2.md`](peer_review_round2_2026-12-28/00_AREA_CHAIR_META_REVIEW_ROUND2.md)
> - **Hạ tầng server `2× B200`:** [`B200_SERVER_PATHS.md`](B200_SERVER_PATHS.md) · [`B200_SERVER_RUNBOOK.md`](B200_SERVER_RUNBOOK.md)

---

## Hồ sơ lịch sử · v3.4.3

[Điểm bắt đầu v3.4.3](v3.4.3_sw_vcd_acl2027/README.md) · [Manuscript](v3.4.3_sw_vcd_acl2027/MANUSCRIPT_V3.4.3_DRAFT.md) · [Giao thức F0–F3](v3.4.3_sw_vcd_acl2027/03_EXPERIMENTAL_PROTOCOL.md) · [Lộ trình](MASTER_EXECUTION_ROADMAP.md)

## Hồ sơ lịch sử v3.3

Các trạng thái và chỉ dẫn dưới đây thuộc mốc cũ. Dùng giao thức v3.4.3 cho quyết định hiện tại.

Thư mục này đóng gói bộ tài liệu **đã chốt sạch toàn bộ Phase A (`WS-5 + Phase B0 E1–E8 + E6 V2`, `2026-12-03`)**: toàn bộ `7/7` cổng đóng `P1–P7` đã đạt (`0` rò rỉ `test_unseen 145q`, `28/28` unit test đạt, bảo toàn nguyên `172.18 CU` Colab & `$0.00` Modal billed), sẵn sàng bước vào **Phase B (Method)** với baseline chuẩn đã khóa là **`C10` (`EOSER` đơn lẻ, tắt `TAPS`)**.

## Thứ tự đọc khuyến nghị

1. **[PAPER_MANUSCRIPT_DRAFT_V3.3.md](PAPER_MANUSCRIPT_DRAFT_V3.3.md)** — ***Bản thảo trực quan dạng Bullet List chuẩn Paper ACL 2027 (`TL;DR → Abstract → Introduction → Related Work → Empirical Diagnosis → Method Direction → Limitations & References`):*** Trình bày súc tích từng mục bằng bullet list dễ nắm bắt, lồng đủ **7 hình vẽ `300 DPI`** (bao gồm sơ đồ kiến trúc 2 nút thắt, biểu đồ `E2` & `E6 V2`, và thẻ **ví dụ raw text thật** trích từ output `BF16`).
2. **[PROBLEM_SCOPE_V3.3_FINAL.md](PROBLEM_SCOPE_V3.3_FINAL.md)** — *Bản đặc tả ngắn gọn theo mạch `Claim (C0–C5) → Thực nghiệm (WS-5 + E1–E8 + E6 V2) → Kết quả → Giới hạn`*, khóa `C10` (`EOSER` đơn lẻ) làm baseline Phase B.
3. **[PHASE_A_FINAL_REPORT.md](PHASE_A_FINAL_REPORT.md)** — *Báo cáo tổng hợp đầy đủ Phase A Closure (`30` run `val_unseen`, `24` run `E2/E3/E5+E8`, `16` run `short_suite`, `E6 V2` 4 tầng, `E7` `WS-3 CovQA` + `40/40` incidence).*
4. **[PHASE_B0_SUPPLEMENTARY_EXPERIMENT_PLAN.md](PHASE_B0_SUPPLEMENTARY_EXPERIMENT_PLAN.md)** — *Kế hoạch thực thi `E1–E8` đã hoàn thành.*
5. **[PROBLEM_SCOPE_V3.2.md](PROBLEM_SCOPE_V3.2.md)** — *(Superseded by `PROBLEM_SCOPE_V3.3_FINAL.md`)* Bản nháp hậu-`WS-5` & Astra review.
6. **[PHASE_A5_WS5_REPORT.md](PHASE_A5_WS5_REPORT.md)** — *Báo cáo thực nghiệm `WS-5` (đã hiệu chỉnh kiểm toán):* `2×2` Factorial `EOSER × TAPS` (`fm4_30`), `val_unseen` (`40q`), `short_suite` (`24q`), bảng phân tách `CovQA` yield vs. nhóm phân biệt, và `WS-3 BF16` kèm rollout.
7. **[CODEX_GPT62_ASTRA_REVIEW_V32.md](CODEX_GPT62_ASTRA_REVIEW_V32.md)** — *Biên bản kiểm toán & phản biện 2 vòng với Codex `gpt-6.2-astra (xhigh)`* cùng kiểm chứng độc lập trên ổ đĩa.
8. **[LITERATURE_SURVEY_2025_2026.md](LITERATURE_SURVEY_2025_2026.md)** — *Tổng quan & Định vị 22 paper (chuẩn V3.2):* Đưa cụm ACL Theme (*Homogenization & Accessible Knowledge*) lên đầu, phân biệt rạch ròi bài đã chạy vs. đối chiếu khái niệm, ranh giới với `RPD`, `FFS`, `EOSER`, `TAPS`, `DAEDAL`, `ReMDM`.
9. **[MASTER_EXECUTION_ROADMAP.md](MASTER_EXECUTION_ROADMAP.md)** — *Lộ trình `V3.2` (`Option A` Phase B → Phase C → ACL 2027):* Bắt đầu bằng `Step B0` (`C10` validation) + `2×2` Termination × Order pilot ở `T=L/2`, quy tắc Go/Stop và ưu tiên **`test_unseen` (`145q`) + Human Set-Level Audit**.
10. **[SPLIT_MANIFEST.json](SPLIT_MANIFEST.json)** — *Quản trị tách tập chống rò rỉ (`445q`, `seed=42`):* `dev_touched`, `val_unseen` (`40q`), và **`test_unseen` (`145q`, giữ nguyên cho Phase C)**.
11. **[PHASE_A5_WS5_SPEC.md](PHASE_A5_WS5_SPEC.md)** — *Đặc tả thực thi gốc của `WS-5`* (`maskgit_plus / low_confidence` base, 4 trạng thái quyết định).
12. **[PHASE_A5_PLUS_REPORT.md](PHASE_A5_PLUS_REPORT.md)** — *Báo cáo thực nghiệm `WS-1 → WS-3` (`29` run Modal A100 + `37` run factorial).*
13. **[PHASE_A5_REVALIDATION_REPORT.md](PHASE_A5_REVALIDATION_REPORT.md)** — *Báo cáo nền `35` run `Native BF16` + `24` run tái kiểm định (tách `A0–A3`, `2×2` Factorial, Canvas `(L, T)`, bác bỏ `FM-3`).*

## Tài liệu tham khảo / Lịch sử

- **[PROBLEM_SCOPE_V3.1.md](PROBLEM_SCOPE_V3.1.md)** — *(Superseded by `PROBLEM_SCOPE_V3.2.md`)* Bản Scope V3.1 trước khi chạy `WS-5`.
- **[CODEX_GPT61_REVIEW_V31.md](CODEX_GPT61_REVIEW_V31.md)** — Phản biện vòng trước của `gpt-6.1-sol` đối với `V3.1`.
- **[PROBLEM_SCOPE_V3.md](PROBLEM_SCOPE_V3.md)** — *(Superseded)* Bản nháp V3 ban đầu.
- **[PHASE_A5_REBUTTAL_AND_UPGRADE_PLAN.md](PHASE_A5_REBUTTAL_AND_UPGRADE_PLAN.md)** — Kế hoạch nâng cấp dẫn tới `V3.1`.
- **[PHASE_A5_REVALIDATION_SPEC.md](PHASE_A5_REVALIDATION_SPEC.md)**, **[PHASE_A5_EXPERIMENT_CARDS.md](PHASE_A5_EXPERIMENT_CARDS.md)**, **[PHASE_A5_IMPLEMENTATION_PLAN.md](PHASE_A5_IMPLEMENTATION_PLAN.md)**, **[PHASE_A5_EXECUTION_RUNBOOK.md](PHASE_A5_EXECUTION_RUNBOOK.md)** — Hồ sơ kỹ thuật Stage 0 và Phase A.5.
