# Tài liệu Nghiên cứu Hiện hành (ACL 2027 — Post-Phase A.5)

Thư mục này đóng gói **7 tài liệu mới nhất** đang trực tiếp định hình bài toán, chứng cứ thực nghiệm `Native BF16 + FP32` và lộ trình triển khai từ **Phase A.5 → Phase B → Phase C → ACL 2027**. Các tài liệu Phase A đời cũ (bị nhiễu `fp16 NaN` hoặc đã bị thay thế) được giữ ở thư mục cha `../` để đối chiếu lịch sử và **không dùng làm định hướng**.

## Thứ tự đọc khuyến nghị

1. **[PROBLEM_SCOPE_V3.md](PROBLEM_SCOPE_V3.md)** — *Điểm chốt Gate 4:* Khẳng định luận điểm trung tâm (*The Diffusion Homogenization Paradox*), 3 cơ chế sụp đổ, các Negative Control (`FM-3` bị bác bỏ, bác bỏ `AR-lock` & `CovQA DiD`), định vị mới so với *LLaDA / ReMDM / Fast-dLLM*, và 5 tiêu chí định lượng bắt buộc cho Phase B.
2. **[PHASE_A5_REVALIDATION_REPORT.md](PHASE_A5_REVALIDATION_REPORT.md)** — *Báo cáo thực nghiệm sạch:* Toàn bộ bảng số liệu `Native BF16 + FP32` (`35` run Phase A `BF16` + `24` run tái kiểm định Phase A.5), tách bạch `A0/A1/A2/A3`, thí nghiệm `2×2` Factorial, Canvas `(L, T)`, và quyết toán chi phí Modal/T4.
3. **[MASTER_EXECUTION_ROADMAP.md](MASTER_EXECUTION_ROADMAP.md)** — *Lộ trình End-to-End:* Kế hoạch chi tiết **Phase B** (thiết kế bộ giải mã *iso-NFE* không cần huấn luyện + ma trận baseline/ablation), **Phase C** (`Full 445q` + Dual-Annotator Human Audit), và **Phase D** (dàn ý 6 section bài báo ACL 2027).
4. **[PHASE_A5_EXPERIMENT_CARDS.md](PHASE_A5_EXPERIMENT_CARDS.md)** — *Thẻ thí nghiệm & Cổng quyết định (Gate 1–4):* Cấu trúc kiểm chứng theo `ml-experiment-design` và tiêu chuẩn thúc đẩy giữa các rung.

## Tài liệu kỹ thuật Phase A.5 tham khảo thêm

- **[PHASE_A5_REVALIDATION_SPEC.md](PHASE_A5_REVALIDATION_SPEC.md)** — Đặc tả nguyên nhân lỗi `fp16 NaN`, các lỗi đo lường đã vá và thiết kế đối chứng Phase A.5.
- **[PHASE_A5_IMPLEMENTATION_PLAN.md](PHASE_A5_IMPLEMENTATION_PLAN.md)** — Kế hoạch triển khai Stage 0 (mã nguồn, metric, unit tests, reproducibility).
- **[PHASE_A5_EXECUTION_RUNBOOK.md](PHASE_A5_EXECUTION_RUNBOOK.md)** — Sổ tay phân luồng chạy song song trên `Tesla T4` và 3 tài khoản Modal `A100-40GB`.
