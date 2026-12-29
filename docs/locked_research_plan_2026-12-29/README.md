# Bộ Tài Liệu Chốt Nghiên Cứu & Thực Thi — `Lost at the Branch Point` (2026-12-29)

> **Nguồn chân lý duy nhất (Single Source of Truth)** hợp nhất và hiệu đính toàn bộ kết quả từ:
> 1. Bản thảo Overleaf hiện tại ([`overleaf_paper/`](../../overleaf_paper/main.tex), 25 trang, 29/12/2026)
> 2. Kế hoạch nâng cấp 28/12 ([`docs/acl_45_upgrade_plan_2026-12-28/`](../acl_45_upgrade_plan_2026-12-28/README.md))
> 3. Gói phản biện & kiểm toán log Codex CLI 29/12 ([`docs/acl2027_theme_review_2026-12-29/`](../acl2027_theme_review_2026-12-29/REVIEW_VI.md))
> 4. **Phiên thẩm định độc lập song song 2 bên (29/12/2026):** **Gemini Neon (XHigh)** ([`01_NEON_EVALUATION.md`](./deliberation/01_NEON_EVALUATION.md)) × **Astra 6.3 (`gpt-6.3-astra`, effort `high`)** ([`02_ASTRA63_EVALUATION.md`](./deliberation/02_ASTRA63_EVALUATION.md)) trên cùng hồ sơ [`00_UNIFIED_DOSSIER.md`](./deliberation/00_UNIFIED_DOSSIER.md) với kiểm chứng trực tiếp trên mã nguồn và log gốc.

---

## 1. Thẻ Quyết Định Đã Khóa (Đồng Thuận `2–0` Neon × Astra 6.3)

| Trục quyết định | Phán quyết chốt cuối | Trạng thái |
| :--- | :--- | :---: |
| **Điểm hiện tại & Đích đến** | Bản Overleaf 29/12 đang ở mức **`3.0–3.5/5` (Findings / Borderline Main)**. Đích: **Clear `4.0/5` → `4.5/5` ACL Main** (*Theme Track: Homogenization and Knowledge Collapse in LLMs*). | **2–0** ✅ |
| **Bản sắc bài báo & Tiêu đề** | **Mechanistic Analysis-First**, giữ tiêu đề ***Lost at the Branch Point: Tracing and Reducing Answer Collapse in Diffusion Language Models*** (bỏ *"and Reducing"* nếu `v2` trượt cổng). Tách rạch ròi **inference-time answer collapse** khỏi *parametric knowledge collapse*. | **2–0** ✅ |
| **Câu chuyện Insight hợp nhất (`3` mắt xích)** | **① WHERE:** Natural Branch-Point Alignment (`b`) + kiểm soát opportunity/entropy + Single-Root Representation Bottleneck $L(h)$. **② WHEN:** Superadditive *Selection × Visibility* interaction ($I = +0.095/+0.093$) + *Causal Suffix / Backward Suppression* trên phổ 3 tầng (*Full-Canvas → Block-Diffusion intra/cross-block có dịch biên khoảng cách → Causal AR = 0*). **③ HOW:** Direct Collision $\widehat{C}=2-U(2)$, *Verification Accuracy–Homogenization Trade-off* (`+16.2/+18.7 pp` Acc vs `+23.3/+15.6 pp` $C$ trên cùng giao), *Verbose-Wrapper Amplification*, `List-only ≈ Full`, và can thiệp `v2`. | **2–0** ✅ |
| **Bỏ hoàn toàn `UPGRADE-PROBE` pilot-trie** | Bị dữ liệu thật bác bỏ (`18.7%/20.4%` exact ở luật `first_pos`; `24.1%/26.1%` sau khi vá bug stop-ID Dream trong `audit_saved_runs.py:160`), cộng với mâu thuẫn ngân sách $m=8$ khi $K=8$. | **2–0** ✅ |
| **Thuật toán `v2` (phân xử bằng Rung-1 Dev Shoot-out)** | **Không chốt trên giấy.** Đưa **3 ứng viên sạch** đấu trực diện trên `CoverageQA-Dev (50)` + `QAMPARI-Dev (40–60 cặp)` ở cùng ngân sách `≤256` seq evals & `native_batch8` latency: **(1) `OPB-0`** (*Online Prefix-First Branch Exploration*, 0 extra NFE, tail-guard $\rho$), **(2) `OPB + Bounded-Gate`**, **(3) `Deep-2-Fixed` (`A→B→C→D→E`, vá 6 lỗi của `branch_core.py`, cổng chặn `0.1 + 0.9 σ(s)`)**. Ưu tiên `OPB-0` nếu nằm trong `0.03` matched answers & `1–2 pp` Acc của ứng viên có verifier. | **2–0** ✅ |
| **Lỗi nền `#0` bắt buộc trước GPU** | Vá `F0.1` (`knowledge.py`: canonicalize **84 khóa `(question, normalized alias)` trùng nhiều nhóm** trước khi chạy gate `100%` round-trip!), `F0.2` (`rank_chunk_size=1` ở 3 tầng + `run_first.py:107`), sửa bug Dream stops trong `audit_saved_runs.py:160`, vá `R03` Bảng 3, audit `F0.4` (Holm 10-vs-8) & `F0.8` (trích dẫn/ẩn danh), và kiểm kê pool `QAMPARI-S5` độc lập. | **2–0** ✅ |
| **Cắt phình phạm vi (Scope Pruning)** | **CẮT `#5b` Constrained Path/Graph DAG** & mọi benchmark tổng hợp mới; **RÚT `Infinity-Chat`** khỏi Bảng 1 Main thành Boundary Condition (`IC-C`, ≤2 câu Main + 1 bảng Appendix, `0h` GPU mới); **chỉ dựng duy nhất 1 tập xác nhận mới (`QAMPARI-S5`)** hoàn toàn rời khỏi 201 cặp & 95 CoverageQA đã soi log. | **2–0** ✅ |
| **Hệ Model trên `2× B200` (`0` tải thêm)** | **6 Core P0:** `LLaDA-8B-Inst`, `Dream-7B-Inst`, `LLaDA2.0-mini`, `Llama-3.1-8B-Inst`, `Qwen2.5-7B-Inst` (+ `Base` lịch sử). **P1 (`4.5`):** `SDAR-8B-Chat-b32` (time-box 4h debug venv), `LLaDA/Dream Base` subset. **Cắt:** `AR Base`, `LLaDA-1.5`, `MMaDA`, `DiffuCoder`. | **2–0** ✅ |
| **Lịch trình & Cổng dừng** | **Không ép mốc ARR `04/01/2027`** cho gói nâng cấp đầy đủ (`~12–17` ngày kỹ sư + profiling GPU trước khi chốt giờ). Nếu `v2` trượt Rung 1 hoặc Rung 2 → **ABORT claim general decoder**, chốt ngay bài **`4.0/5` *Mechanistic Analysis*** bất khả xâm phạm. | **2–0** ✅ |

---

## 2. Những Phát Hiện Kiểm Toán Mới Chỉ Xuất Hiện Ở Phiên 29/12 Này

Các kiểm tra mã & log trực tiếp bởi **Neon** và **Astra 6.3** đã phát hiện **6 sự thật kỹ thuật mới** làm thay đổi quyết định thiết kế so với cả bản 28/12 lẫn bản Codex CLI 29/12:

1. **Bug trong `audit_saved_runs.py:160–178` (`posthoc.csv`):** hardcode stop IDs `{126081, 126348}` của LLaDA cho cả Dream (Dream dùng `{151643, 151645}`, ảnh hưởng `55.5%` bản nháp `E.lead` của Dream) → phải sửa trước khi trích bất kỳ số `pilot` nào (`27.11% → 26.12%`, `±1` là `41.54% / 37.31%`).
2. **Thủ phạm thật của sụt `-7.0 pp` (partner `b=1`) và `-26.8 pp` (`E.late closed`) trên LLaDA — *Verbose-Wrapper Amplification* (Neon):** trên các lô `closed` của LLaDA QAMPARI, `p^{1/4} · exp(2.5 s)` đẩy các ứng viên đuôi `rank ≥ 5` (câu tóm tắt dài `≥5` từ đúng ngữ nghĩa đoạn dẫn nhưng sai format thực thể) từ **`9.8–11.5%` prior → `40.2–48.5%` posterior**! Kết hợp `35.8% / 33.1%` misrouting sang `open` do 2-pass không dừng trong 12 token.
3. **84 khóa `(question, normalized alias)` trùng nhiều nhóm trong `coverageqa.jsonl` (Astra 6.3):** `F0.1` không thể đóng bằng gate `3,150/3,150` trên group index gốc vì có 84 alias trùng giữa nhiều nhóm → bắt buộc xây **bảng canonicalization / adjudication** trước rồi kiểm `100%` round-trip sau chuẩn hóa.
4. **Cảnh báo công suất thống kê (Power) & Phân cụm template trên QAMPARI (Astra 6.3):** 201 cặp QAMPARI chỉ đến từ **30 templates** (top-3 chiếm `110/201`, bootstrap theo template vẫn dương `[0.168, 0.531] / [0.348, 0.740]`). Quan trọng hơn, độ lệch chuẩn ghép cặp của $\Delta\text{Acc}$ giữa `v1` và `Prefix` là **`29.95 / 33.96 pp`** — nếu `v2` có phương sai tương tự, biên non-inferiority `−3 pp` với lower 95% CI ở power 80% đòi tới **`782 / 1,004` câu**! Phải đo lại phương sai thực của quán quân `v2` trên Dev trước khi chốt cỡ mẫu `S5`.
5. **Đính chính kiểm chứng `F0.8` (Astra 6.3):** `REFT v2` (`arXiv:2605.28295v2`) thực tế giữ tựa *Diversifying RLVR Rollouts via First-Token Exploration* (khớp `refs.bib` hiện tại); `hashemzadeh2026order` (`2612.30508`) và `lin2026repair` (`2612.28808`) có ghi nhận ICLR 2027 trên arXiv (chỉ cần đối chiếu proceedings trước camera-ready, không quy chụp là bịa).
6. **Phụ thuộc dữ liệu nguồn `S5` (Astra 6.3):** Workspace hiện chưa có tệp `train_data.jsonl` đầy đủ của QAMPARI (chỉ có `scout_batch/items.jsonl` của 201 cặp đã chọn) — kiểm kê nguồn tạo `S5` là việc **ngày 1 của Rung 0**.

---

## 3. Cấu Trúc Bộ Tài Liệu & Thứ Tự Thực Thi

```text
docs/locked_research_plan_2026-12-29/
├── README.md                                        ← Mục lục & Thẻ quyết định đã khóa (đang xem)
├── 01_CORE_INSIGHT_AND_PAPER_STORY.md               ← Câu chuyện 3 mắt xích (Where-When-How), estimands, REFT/EGI/FFS, khung 8 trang & fallback 4.0
├── 02_ALGORITHM_V2_AND_SHOOTOUT_SPEC.md             ← Giải phẫu v1 + 6 lỗi branch_core.py, đặc tả OPB-0 / OPB+Gate / Deep-2-Fixed & Rung-1 Shoot-out
├── 03_FORENSIC_FIXES_EXPERIMENTS_AND_RUNBOOK.md     ← Checklist #0 (10 mục P0), 4 họ TN (E1–E4), ma trận Model B200, cổng PASS/PIVOT/ABORT & lịch 15–17 ngày
└── deliberation/                                    ← Hồ sơ thẩm định gốc (read-only audit trail)
    ├── 00_UNIFIED_DOSSIER.md
    ├── PROMPT_DELIBERATION.md
    ├── 01_NEON_EVALUATION.md
    └── 02_ASTRA63_EVALUATION.md
```

**Thứ tự hành động:**
1. Đọc [`01_CORE_INSIGHT_AND_PAPER_STORY.md`](./01_CORE_INSIGHT_AND_PAPER_STORY.md) để thống nhất toàn đội về luận điểm 8 trang và ranh giới tuyên bố.
2. Đọc [`03_FORENSIC_FIXES_EXPERIMENTS_AND_RUNBOOK.md`](./03_FORENSIC_FIXES_EXPERIMENTS_AND_RUNBOOK.md) (Mục 1) để xử lý xong **Rung 0** (vá `#0`, rescore, kiểm kê `S5` — `0h` GPU).
3. Đọc [`02_ALGORITHM_V2_AND_SHOOTOUT_SPEC.md`](./02_ALGORITHM_V2_AND_SHOOTOUT_SPEC.md) để cài đặt adapter và chạy **Rung 1 Dev Shoot-out** trên `2× B200` (hoặc `RTX 3090` smoke trước).
4. Khóa quán quân + cỡ mẫu `S5` → chạy **Rung 2 Locked Confirmation** đúng 1 lượt duy nhất → **Rung 3 Paper Freeze**.
