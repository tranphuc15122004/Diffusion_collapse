# Which Answers Remain Reachable? · v3.4.3

**Bản làm việc 16/12/2026** · [Đọc PDF tiếng Anh](MANUSCRIPT_V3.4.3_DRAFT.pdf) · [Sửa manuscript](MANUSCRIPT_V3.4.3_DRAFT.md) · [Bản điều chỉnh tiếng Việt](../PAPER_REVISION_PLAN_2026-12-16.pdf)

Cùng checkpoint và ngân sách, hai decoder có thể đạt số lượt đúng bằng nhau nhưng tìm được các tập đáp án khác nhau. Paper theo đuổi một câu hỏi về khả năng tiếp cận đáp án, hai cơ chế và ba đóng góp. Quan hệ nhân quả giữa cơ hội ghi nội dung và độ phủ nhóm đúng còn chờ kiểm chứng.

## 1. Nguồn hiện hành

| Tài liệu | Dùng để làm gì |
|---|---|
| [16 · M3 RAC(3,18)](16_M3_RAC_METHOD.md) · [PDF](16_M3_RAC_METHOD.pdf) | Từ bằng chứng đến giả thiết, suy ra luật chọn cặp của M3, phân rã độ phủ qua nhiều bước, ví dụ tính tay và bản Method tiếng Anh. Kèm [mã kiểm tra](m3/verify_math.py) và [số liệu kiểm chứng](m3/eq_verified_numbers.json). |
| [15 · PCD cho reviewer](15_PCD_REVIEWER_BRIEF.md) · [PDF](15_PCD_REVIEWER_BRIEF.pdf) | **Bản đọc nhanh.** Sáu trang trình bày chẩn đoán, ví dụ xuyên suốt, công thức và chứng minh chính. Một trang phụ lục về lấy mẫu và các điều kiện áp dụng. |
| [14 · Precedence-Constrained Decoding](14_PCD_METHOD_SPEC.md) · [PDF](14_PCD_METHOD_SPEC.pdf) | **21/12/2026 · Đề xuất 0.1.** Ba chẩn đoán, giả thiết về độ nhạy có điều kiện, ước lượng từ lịch sử, nghiệm KL, chứng minh và kiểm chứng phản thực. Chưa triển khai hoặc đánh giá PCD. |
| [13 · Tổng hợp thực nghiệm & insight từ nhánh `BienKieu1411` (`LLaDA / CoverageQA DEV`)](13_BIENKIEU_LLADA_DEV_SEARCH_SYNTHESIS.md) | **21/12/2026 · EXPLORATORY / DEV-ONLY.** Tổng hợp toàn bộ 2 commit `ba72c20` + `0b4e5c7` (`412` nhánh, `20.191` ô DEV, `val_unseen` `8/20`q dở dang): bảng `6` seed & `5` seed bỏ `404`, bằng chứng overfitting (`Spearman +0,042 / −0,073 / +0,170`), phản ví dụ `pair-collision` đảo dấu `ΔEH`, trần ghép nhiễu `1-U`, `2` lỗi khớp chuẩn (`covqa_048`, `covqa_096`), `18` nguồn prior-art và điểm chốt hướng paper. |
| [12 · Kiểm toán toán học: Định lý, chứng minh đúng/sai & giả thiết (`v2.0`)](12_MATHEMATICAL_AUDIT_AND_ASSUMPTIONS_POSTMORTEM.md) | **20/12/2026 · KIỂM TOÁN CHÉO `v2.0`.** Sổ cái 4 hạng mọi định lý/mệnh đề, 13 lỗi chứng minh `SW-VCD`, chứng minh bão hòa `85.404224%`, sụp đổ ràng buộc 5 biến `RCD v2` (`KL 49–70%`, `145` sync), vật lý 2 chế độ (EOS sớm vs rẽ nhánh muộn), trôi conditioning `Prop. 3.1`, lực thống kê `A3` (`n≥78/159`), lỗi chimera `'Carl Owens'`, và 4 phương trình Gen 5 (`s_mono`). |
| [11 · Siêu tổng hợp tiến hóa thuật toán & bản thiết kế Gen 5 (`v2.0`)](11_METHOD_EVOLUTION_MEGA_SYNTHESIS.md) | **20/12/2026 · KIỂM TOÁN CHÉO `v2.0`.** Tổng hợp toàn bộ Gen 0 → Gen 4, đã sửa 5 lỗi tinh vi (`k` vs `K`, tách `WS5 NormRecall@8` khỏi `B2 Macro Recall@8`, tách `F3 Q_ctrl` vs `DEV Q_ctrl v2`, F2 đủ cả Dream & LLaDA, độ chính xác F3 5/3 chữ số), bổ sung 6 phát hiện pháp y mới và lộ trình 5 bậc cho Gen 5. |
| [10 · Báo cáo tổng hợp đánh giá RCD v2 (DEV 0.1)](10_RCD_V2_DEV_EVALUATION_REPORT.md) | **20/12/2026 · DIAGNOSTIC_ONLY.** Hoàn tất 88/88 ô chính (20.352 lượt sinh), 0 rò rỉ dữ liệu; trượt A/B/C trên DEV; khuyến nghị giữ M3 RAC(3,18). Thiếu F2 fork (seed 303), 48 ablation và lệch phần cứng L4 trên Q_ctrl s202. |
| [04 · Khóa mục tiêu Phase II sau F3](04_PHASE_II_RESEARCH_LOCK.md) | **17/12/2026 · LOCKED FOR DEVELOPMENT.** Mốc phải vượt, đối chứng, nghĩa vụ chứng minh, cách chọn và xác nhận ứng viên mới. |
| [05 · RCD v2 · Đặc tả ứng viên sau F3](05_RCD_V2_METHOD_SPEC.md) | **Đề xuất DEV 0.1.** Một lần điều chỉnh xác suất chọn vị trí đầu, công thức, chứng minh, bộ giải và đối chứng. Chưa triển khai hoặc đánh giá. M3 vẫn là incumbent. |
| [06 · Kế hoạch triển khai và đánh giá RCD v2](06_RCD_V2_IMPLEMENTATION_AND_EVALUATION_PLAN.md) | Sáu phần bàn giao, kiểm toán, replay, fork CoverageQA, ma trận DEV và cách đọc kết quả. Chưa chạy thực nghiệm v2. |
| [01 · Phạm vi và mạch lập luận](01_PROBLEM_SCOPE_AND_PAPER_STORY.md) | RQ1–RQ3, ba đóng góp, giới hạn về tri thức tiềm ẩn |
| [02 · Bản đồ bằng chứng](02_EVIDENCE_MAP.md) | Sáu đối chiếu B1-A, nguồn hình, kết quả âm, chính và phụ lục |
| [03 · Giao thức và quyết định](03_EXPERIMENTAL_PROTOCOL.md) | Replay, F0–F3, lệnh chạy, chỉ số, tách hai quyết định |
| [RCD · Đặc tả](RCD_METHOD_SPEC.md) | Năm yêu cầu thiết kế, H1/H2a–c/H3, solver và phạm vi định lý |
| [Quyết định II-E](../../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md) | M3 RAC(3,18) là incumbent. Giữ endpoint và test sealed cho tới khi có sửa đổi chính thức. |
| [Thư mục hình](figures/) · [BibTeX](references_v343.bib) | Một sơ đồ và bốn biểu đồ. Hai phần của hình 4 tách thứ tự ghi và can thiệp vị trí đầu. Các tên có v342 là bản cũ. |

## 2. Tái lập và trạng thái

Chạy từ thư mục gốc với Python, PyTorch, Matplotlib, Pandoc và XeLaTeX. Lệnh đầu ghi lại CSV, JSON và hình từ validation. Lệnh thứ hai dựng PDF đọc nội bộ.

```bash
python scripts/build_reachability_evidence.py
bash docs/v3.4.3_sw_vcd_acl2027/build_manuscript.sh
python docs/v3.4.3_sw_vcd_acl2027/check_rcd_audit.py
OMP_NUM_THREADS=1 python -m pytest -q tests/test_rcd_sampler.py tests/test_stage1_premethod_upgrades.py
```

| Hạng mục đã kiểm tra | Kết quả ngày 16/12/2026 |
|---|---|
| B1-A | 6 đối chiếu × 20 prompt, 120 dòng dữ liệu. Bốn biểu đồ kết hợp B1-A với replay và can thiệp EOS. Đây là phân tích lại validation. |
| [Độ nhạy với alias một ký tự](b1a_symbol_audit.json) | Không đổi nhãn trên 1.280 lượt B1-A khi giới hạn alias một ký tự ở đáp án trọn vẹn. |
| Solver RCD | 1.080 cấu hình, 15.060 tập con và 400 trạng thái ngẫu nhiên. Sai số ràng buộc lớn nhất khoảng 3,44 × 10⁻¹⁵. |
| Hai tệp kiểm thử CPU ở trên | 18 kiểm thử đạt, gồm kiểm tra ký hiệu hóa học, nhãn nhóm 0, hỗ trợ chung, độ lặp lại và đối chứng âm. |
| Lệnh F0–F3 | Đã kiểm tra 9 lệnh bằng `--dry-run`. Hai đối chứng bổ sung ở F3 có lệnh riêng để tách chi phí. |

**Cập nhật 17/12/2026.** F3 hoàn tất 88 run primary gồm đối chứng và 32 run low-NFE. RCD-05 trượt kiểm định SVP so với M3 và cận dưới accuracy so với Det trên cả hai model. Giữ M3, Phase C còn đóng. Bản thảo ngày 16/12 vẫn là bản trước F3. Xem [khóa sau F3](04_PHASE_II_RESEARCH_LOCK.md), [runbook RTX 3090](../RTX3090_STAGE2F_RUNBOOK.md), [B200](../B200_SERVER_RUNBOOK.md) và [runner chung](../../scripts/run_stage2f_b200.py).

## 3. Kho lưu trữ thăm dò `SW-VCD` (Đã nghỉ hưu — Giữ để đối chiếu)

> **Lý do chuyển hướng:** Qua 3 vòng phản biện với `gpt-6.3-astra`, `SW-VCD` bị loại bỏ do 3 lỗ hổng cấu trúc: (i) bất đẳng thức Jensen $V_{\mathrm{SW}}(s) \ge V_{\mathrm{ord}}(s)$ của $\mathcal{D}_{\mathrm{vis}}$ gây nghiêng không suy giảm sau EOS, (ii) bước nhảy tổ hợp $b!$ tại ngưỡng `top-p`, và (iii) bẫy suy giảm $m_i^4$ trên câu hỏi đa đáp án.

| Tệp | Vai trò |
| :--- | :--- |
| [`SW_VCD_DRAFT_ARCHIVED.md`](SW_VCD_DRAFT_ARCHIVED.md) | Bản nháp `SW-VCD` cũ (`814` dòng, đổi tên nguyên trạng từ `algorithms_draft.md`). |
| [`SW_VCD_AUDIT.md`](SW_VCD_AUDIT.md) | Báo cáo kiểm toán đối chiếu các công thức và số liệu replay/CovQA cho bản `SW-VCD` `631` dòng. |
| [`check_sw_vcd_audit.py`](check_sw_vcd_audit.py) | Script kiểm chứng tái lập các số liệu Stage I/II và đại số `SW-VCD` (`python3 docs/v3.4.3_sw_vcd_acl2027/check_sw_vcd_audit.py`). |

---


## 4. Bảo toàn lịch sử

- [Snapshot v3.4.2](../v3.4.2_acl2027_synchronized/) và [manuscript cũ](MANUSCRIPT_V3.4.2_DRAFT.md). Tên thư mục hiện hành giữ nguyên để các liên kết cũ tiếp tục hoạt động.
- [Scope cũ](01_PROBLEM_SCOPE_AND_PAPER_STORY_V3.4.2.md), [evidence cũ](02_EMPIRICAL_EVIDENCE_AND_INSIGHTS_V3.4.2.md), [hệ thống cũ](03_EXPERIMENTAL_SYSTEM_MODELS_DATASETS_METRICS_V3.4.2.md), [review Wave 2](08_CODEX_6_3_ASTRA_ACL2027_REVIEW_POST_WAVE2.md) và [biên bản đóng Stage I](09_STAGE1_PREMETHOD_CLOSURE_REPORT.md).
- [Đánh giá RCD](../RCD_SCIENTIFIC_REVIEW_2026-12-16.md), [tái cấu trúc Phase I](../PHASE_I_SCIENTIFIC_STORY.md) và [đề xuất ban đầu](../PAPER_REVISION_PLAN_2026-12-16.md) giải thích vì sao thay đổi. Những ghi chú về lỗi F2 phản ánh code ở 8eeab16. Dùng 03 cho tình trạng triển khai mới.
