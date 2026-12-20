# Tài liệu Nghiên cứu Hiện hành (ACL 2027 — Scope `V3.3 FINAL`, Phase A Đã Đóng → Thực nghiệm Bổ sung Phase B)

Thư mục này đóng gói bộ tài liệu **Phase A (`WS-5 + Phase B0 E1–E8 + E6 V2`, `2026-12-03`)** và **Kế hoạch Thực nghiệm Bổ sung Phase B (`2026-12-07`)**: toàn bộ `7/7` cổng đóng `P1–P7` đã đạt (`0` rò rỉ `test_unseen 145q`), baseline Phase A khóa tại **`C10` (`EOSER` đơn lẻ, tắt `TAPS`)**, và toàn bộ thực nghiệm bổ sung 4 khoảng trống (`Card 1–Card 5`) chạy trên **Colab A100 (`197.17 CU`)**.

## Thứ tự đọc khuyến nghị

0. **[PHASE_B_SUPPLEMENTARY_EXPERIMENT_PLAN.md](PHASE_B_SUPPLEMENTARY_EXPERIMENT_PLAN.md)** — ***Nguồn chuẩn duy nhất (Single Source of Truth, `2026-12-07`) cho toàn bộ thực nghiệm bổ sung (`Card 1–Card 5`, Chặng 1 `val_unseen` → Chặng 2 `test_unseen 145q` + Human Audit):*** Giải quyết triệt để mọi mâu thuẫn về canvas (`L=128`), metric (`Coverage Recall@8` + `Mean Pairwise Cosine`), đối chứng đồng nhiệt độ (`0.6` vs `1.0`), `transformers==4.52.4` cho `SDAR`, cổng quyết định `G1` và quy trình Colab A100 auto-retry.
1. **[PHASE_B_ORDER_CONTROL_RUNBOOK.md](PHASE_B_ORDER_CONTROL_RUNBOOK.md)** — *Runbook chi tiết cho Card 2 (`run_order_control.py`):* Đối chứng thuần thứ tự mở khóa (`TAPS=0`, giữ nguyên `<eos>`) trên 4 checkpoint chính (`Dream-7B-Inst`, `LLaDA-8B-Inst`, `SDAR-8B-Chat-b32`, `LLaDA2.0-mini`).
2. **[PAPER_EXPERIMENT_SCOPE.md](PAPER_EXPERIMENT_SCOPE.md)** — *Đề xuất cấu trúc bảng chính & metric chuẩn hóa cho manuscript V3.3* (SimpleStrat `Coverage Recall@8`, `Mean Pairwise Cosine`, `Clean Response Rate`, `Strict Compliance`).
3. **[PAPER_MANUSCRIPT_DRAFT_V3.3.md](PAPER_MANUSCRIPT_DRAFT_V3.3.md)** — ***Bản thảo trực quan dạng Bullet List chuẩn Paper ACL 2027 (`TL;DR → Abstract → Introduction → Related Work → Empirical Diagnosis → Method Direction → Limitations & References`):*** Trình bày súc tích từng mục bằng bullet list dễ nắm bắt, lồng đủ **7 hình vẽ `300 DPI`** (bao gồm sơ đồ kiến trúc 2 nút thắt, biểu đồ `E2` & `E6 V2`, và thẻ **ví dụ raw text thật** trích từ output `BF16`).
4. **[PROBLEM_SCOPE_V3.3_FINAL.md](PROBLEM_SCOPE_V3.3_FINAL.md)** — *Bản đặc tả ngắn gọn theo mạch `Claim (C0–C5) → Thực nghiệm (WS-5 + E1–E8 + E6 V2) → Kết quả → Giới hạn`*, khóa `C10` (`EOSER` đơn lẻ) làm baseline Phase B.
5. **[PHASE_A_FINAL_REPORT.md](PHASE_A_FINAL_REPORT.md)** — *Báo cáo tổng hợp đầy đủ Phase A Closure (`30` run `val_unseen`, `24` run `E2/E3/E5+E8`, `16` run `short_suite`, `E6 V2` 4 tầng, `E7` `WS-3 CovQA` + `40/40` incidence).*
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

## Phase B

- **[PHASE_B_REPORT.md](PHASE_B_REPORT.md)** — *Báo cáo tổng hợp Phase B:* các phương pháp, bảng kết quả xác nhận (held-out, T=L/2), phân tích và giới hạn.
- **[PHASE_B_THEME_COUNCIL.md](PHASE_B_THEME_COUNCIL.md)** — *Hướng bài hiện tại:* vì sao chưa có method mới đủ vững và kế hoạch bài phân tích cho theme track.
- **[PHASE_B_RESULTS.md](PHASE_B_RESULTS.md)** — *Kết quả chạy mới nhất:* lượt chạy `stop-exact` trên Dream và LLaDA.
- **[PHASE_B_COUNCIL.md](PHASE_B_COUNCIL.md)** — *Đọc trước:* công trình đã có, kết quả phản biện ba mô hình, đề xuất `stop-exact` và thí nghiệm quyết định.
- **[PHASE_B_METHOD.md](PHASE_B_METHOD.md)** — Bộ giải mã `phase_aware` (đã cài đặt, chưa chạy trên mô hình thật): cơ chế, tham số, suite R4 và quy tắc quyết định.

## Tài liệu kỹ thuật Phase A.5 tham khảo thêm

## Tài liệu tham khảo / Lịch sử

- **[PROBLEM_SCOPE_V3.1.md](PROBLEM_SCOPE_V3.1.md)** — *(Superseded by `PROBLEM_SCOPE_V3.2.md`)* Bản Scope V3.1 trước khi chạy `WS-5`.
- **[CODEX_GPT61_REVIEW_V31.md](CODEX_GPT61_REVIEW_V31.md)** — Phản biện vòng trước của `gpt-6.1-sol` đối với `V3.1`.
- **[PROBLEM_SCOPE_V3.md](PROBLEM_SCOPE_V3.md)** — *(Superseded)* Bản nháp V3 ban đầu.
- **[PHASE_A5_REBUTTAL_AND_UPGRADE_PLAN.md](PHASE_A5_REBUTTAL_AND_UPGRADE_PLAN.md)** — Kế hoạch nâng cấp dẫn tới `V3.1`.
- **[PHASE_A5_REVALIDATION_SPEC.md](PHASE_A5_REVALIDATION_SPEC.md)**, **[PHASE_A5_EXPERIMENT_CARDS.md](PHASE_A5_EXPERIMENT_CARDS.md)**, **[PHASE_A5_IMPLEMENTATION_PLAN.md](PHASE_A5_IMPLEMENTATION_PLAN.md)**, **[PHASE_A5_EXECUTION_RUNBOOK.md](PHASE_A5_EXECUTION_RUNBOOK.md)** — Hồ sơ kỹ thuật Stage 0 và Phase A.5.
