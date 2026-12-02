# Tài liệu Nghiên cứu Hiện hành (ACL 2027 — Gate 4B Đã Chốt Scope V3.1)

Thư mục này đóng gói các tài liệu mới nhất đang trực tiếp định hình bài toán, chứng cứ thực nghiệm `Native BF16 + FP32` (`Phase A.5 + A.5+`), và lộ trình triển khai từ **Phase B → Phase C → ACL 2027**. Các tài liệu đời cũ (`PROBLEM_SCOPE_V3.md`, Phase A `fp16`) được giữ lại để đối chiếu lịch sử và **đã bị thay thế bởi `V3.1`**.

## Thứ tự đọc khuyến nghị

1. **[PROBLEM_SCOPE_V3.1.md](PROBLEM_SCOPE_V3.1.md)** — *Đóng băng chính thức tại Gate 4B (Scenario A/B — Strong Conditional GO):* Khung bài toán *Beyond Premature Termination*, đối chiếu 9 paper 2025–2026, phân tách `fm4_30` dev vs held-out `445q`, và 5 tiêu chí định lượng bắt buộc cho **Phase B** ở cả `T=L` lẫn song song `T=L/2`.
2. **[PHASE_A5_PLUS_REPORT.md](PHASE_A5_PLUS_REPORT.md)** — *Báo cáo thực nghiệm nâng cấp (`WS-1 → WS-3`):* Phân tách `H1 vs H2` (`ValidPair Clean`, common-support `ValidVS`, `2×2 I_AB`), đối chứng `TPP`, `EGI`, `DAEDAL` (ICLR'26), `Explicit LTR` ở `T=L` & `T=L/2`, lịch trình nhiễu có kiểm soát $\widetilde{H}_\pi$, vi-can thiệp EOS 3 nhánh, và quyết toán billing Modal (`Billed Cost = $0.00`).
3. **[MASTER_EXECUTION_ROADMAP.md](MASTER_EXECUTION_ROADMAP.md)** — *Lộ trình End-to-End (đã đồng bộ V3.1):* Kế hoạch chi tiết **Phase B** (controller *iso-NFE* trên `T=L` & `T=L/2`), **Phase C** (`Full 445q` tách unseen held-out + Dual-Annotator Response & Set-Level Human Audit), và **Phase D** (dàn ý 6 section bài báo ACL 2027).
4. **[PHASE_A5_REBUTTAL_AND_UPGRADE_PLAN.md](PHASE_A5_REBUTTAL_AND_UPGRADE_PLAN.md)** — Phản biện 2 vòng và kế hoạch kiểm chứng `WS-1 → WS-4` dẫn tới quyết định Gate 4B.
5. **[PHASE_A5_REVALIDATION_REPORT.md](PHASE_A5_REVALIDATION_REPORT.md)** — Báo cáo nền `35` run `Native BF16` + `24` run tái kiểm định `BF16+FP32` (tách `A0–A3`, `2×2` Factorial, Canvas `(L, T)`, bác bỏ `FM-3`).

## Tài liệu tham khảo / Lịch sử

- **[PROBLEM_SCOPE_V3.md](PROBLEM_SCOPE_V3.md)** — *(Superseded by `PROBLEM_SCOPE_V3.1.md`)* Bản nháp Scope V3 trước vòng nâng cấp Phase A.5+.

- **[PHASE_A5_REVALIDATION_SPEC.md](PHASE_A5_REVALIDATION_SPEC.md)** — Đặc tả nguyên nhân lỗi `fp16 NaN`, các lỗi đo lường đã vá và thiết kế đối chứng Phase A.5.
- **[PHASE_A5_IMPLEMENTATION_PLAN.md](PHASE_A5_IMPLEMENTATION_PLAN.md)** — Kế hoạch triển khai Stage 0 (mã nguồn, metric, unit tests, reproducibility).
- **[PHASE_A5_EXECUTION_RUNBOOK.md](PHASE_A5_EXECUTION_RUNBOOK.md)** — Sổ tay phân luồng chạy song song trên `Tesla T4` và 3 tài khoản Modal `A100-40GB`.
