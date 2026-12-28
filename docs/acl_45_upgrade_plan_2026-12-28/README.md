# Kế Hoạch Nâng Cấp Nghiên Cứu Chuẩn ACL Main `4.5/5` (Strong Accept)

> **Bộ tài liệu thực thi duy nhất & trọn vẹn (End-to-End Execution Blueprint)** — chạy xong đúng danh sách dưới đây là có thể viết lại, kiểm toán và nộp thẳng bài báo *"First Token, Last Choice? Tracing Answer Collapse in Masked Diffusion Language Models"* lên **ACL (Special Theme Track: *Homogenization and Knowledge Collapse in LLMs*)** ở đẳng cấp **`4.5/5`**.
>
> **Ngày đóng gói:** `2026-12-28` · **Hạ tầng:** **`2× B200`** (offline) + `1× RTX 3090 (24 GB)` · **Lịch trình:** **dời khỏi `2027-01-04 AoE`** (`3–0` đồng thuận) để hoàn tất trọn gói `Clear 4.0` → `Strong 4.5`.

> [!NOTE]
> **Minh bạch nguồn hội đồng (`100%` dựa trên dữ liệu đã kiểm định):**
> - Vòng phản biện mù Vòng 1 & Vòng 2 (`2.5/5`), Hội tụ 3 bên, Thẩm định review `3.5/5`, và Phản biện `REFT + EGI + FFS` & `Infinity-Chat`: **`Astra 6.3` × `Claude Opus 5.5` × `Neon`** (`0` fallback).
> - Phiên chốt thiết kế `2× B200` (Thuật toán `v2`, Ma trận Dataset & Hệ Model dLLM): **`Astra 6.3` × `Sol (gpt-6.2-sol)` × `Neon`** — **`Sol` là fallback công khai** do `Claude Opus 5.5` chạm hạn ngạch tuần bên thứ ba AGY (`HTTP 429 RESOURCE_EXHAUSTED`, reset sau `~158h` ~ `2027-01-04`).

---

## 1. Thẻ Tóm Tắt Quyết Định Đã Khóa

| Trục quyết định | Chốt cuối | Tỷ lệ |
| :--- | :--- | :---: |
| **Paper Identity** | **Option A — *Mechanistic Analysis-First*** (giữ tiêu đề *"First Token, Last Choice?"*, biến dấu hỏi thành kiểm định phản chứng thật; tách rạch ròi *inference-time answer collapse* khỏi *parametric knowledge collapse*) | **3–0** ✅ |
| **Core Insight** | **2 trụ chỉ MDLM mới có:** *(1) Latent Branch-Point Alignment (`b`, ước lượng phi-oracle $\hat{b}$)* + *(2) Bidirectional Late-Context Backward Suppression (`(b, t*)` — bất khả thi về cấu trúc trên AR/`REFT`)* | **3–0** ✅ |
| **Novelty vs `REFT`/`EGI`/`FFS`** | Bỏ hẳn `First-Content-Token` làm centerpiece; định vị trực diện trước **`REFT` (`2605.28295`)**, **`EGI` (`2609.34509`)**, **`FFS` (`2610.24795`)**; cập nhật tựa v2 của `kim2026reft` | **3–0** ✅ |
| **`Infinity-Chat` & Generality** | **`IC-C (Hybrid)`:** ≤2 câu *Boundary Condition* ở Main + 1 bảng Appendix minh bạch (`0h` GPU mới), thay slot Main bằng **`#5b Constrained Path/Graph` (Multi-Route Symbolic DAG, `4–8` bước)** | **3–0 / 2–1** ✅ |
| **Thuật toán** | **`UPGRADE-PROBE` (`v2`):** *mechanism-derived intervention* — **2 thành phần lõi** (`b̂` phi-oracle + *branch-before-context* `0` extra NFE; **`2–1` tắt `exp(β s)` & hoãn Bayes gating** sang ablation bậc 3). Giữ `SCOUT v1` + `List-only` làm ablation | **3–0** ✅ |
| **Tập dữ liệu** | **0 benchmark thêm ngoài bảng chốt:** giữ `CoverageQA (95)` (vá `#0`, tách `Clean-48`/`Overlap-47`), `QAMPARI-500` (Appendix), `Claude-63` (minh bạch), `Infinity-Chat` (`IC-C`); **dựng mới đúng 3 tập:** `#3` (`N≥80`), `#4` (`N≥150`), `#5b` (`N=100–200`); **cắt** `popqa_stratified` & 2 short suites | **3–0** ✅ |
| **Hệ model dLLM** | **Phổ 3 tầng kiến trúc (0 tải thêm ngoài server):** Full-Canvas (`LLaDA-8B`, `Dream-7B`) → Block-Diffusion (`LLaDA2.0-mini` `✓ 4.0`, `SDAR-8B-Chat-b32` `★ 4.5`) → Matched AR Twins (`Qwen2.5-7B`, `Llama-3.1-8B`) | **3–0** ✅ |
| **Ngân sách & Lịch trình** | **`Clear 4.0`:** `~20–55h` wall-clock `2× B200` + `4–16h` `3090` (`7–16` ngày công) · **`Strong 4.5`:** `~35–78h` wall-clock `2× B200` + `8–30h` `3090` (`11–24` ngày công) · Chạy đúng **`3 Batch`** | **3–0** ✅ |

---

## 2. Cấu Trúc Bộ Tài Liệu & Thứ Tự Đọc

```text
docs/acl_45_upgrade_plan_2026-12-28/
├── README.md                                        ← Mục lục & thẻ quyết định (đang xem)
├── 01_PAPER_STORY_AND_CORE_INSIGHT.md               ← Story, 2-pillar insight, ma trận REFT/EGI/FFS, Intro 4 câu, estimands, khung 8 trang
├── 02_ALGORITHM_V2_SPEC.md                          ← Đặc tả kỹ thuật v2 (UPGRADE-PROBE), pseudocode, ablation, chống overfit, PASS/ABORT
├── 03_EXPERIMENTS_DATASETS_MODELS_BLUEPRINT.md      ← #0 pháp y (10 lỗi) + spec #1–#6 + Ma trận Dataset + Ma trận 10 Model × Nhóm TN
├── 04_EXECUTION_RUNBOOK_2XB200.md                   ← Pre-flight 3090, lịch chạy 3 Batch song song GPU 0/GPU 1, cổng STOP/GO, Danh sách ĐỎ
└── 05_PAPER_REWRITE_AND_SUBMISSION_GATE.md          ← Blueprint 8 trang ACL, Overleaf patch checklist, Verification Gate 1 lượt, Artifact Release
```

**Thứ tự làm việc thực tế:**
1. **Hiểu toàn bộ câu chuyện & insight:** [`01_PAPER_STORY_AND_CORE_INSIGHT.md`](./01_PAPER_STORY_AND_CORE_INSIGHT.md)
2. **Triển khai code `#0` & `v2` trên `RTX 3090`:** [`02_ALGORITHM_V2_SPEC.md`](./02_ALGORITHM_V2_SPEC.md) + Mục 1 của [`03_EXPERIMENTS_DATASETS_MODELS_BLUEPRINT.md`](./03_EXPERIMENTS_DATASETS_MODELS_BLUEPRINT.md)
3. **Dựng dữ liệu `#3`, `#4`, `#5b` & cấu hình ma trận model:** [`03_EXPERIMENTS_DATASETS_MODELS_BLUEPRINT.md`](./03_EXPERIMENTS_DATASETS_MODELS_BLUEPRINT.md)
4. **Chạy `3 Batch` trên `2× B200`:** [`04_EXECUTION_RUNBOOK_2XB200.md`](./04_EXECUTION_RUNBOOK_2XB200.md)
5. **Viết lại LaTeX, kiểm toán 1 lượt & nộp ACL:** [`05_PAPER_REWRITE_AND_SUBMISSION_GATE.md`](./05_PAPER_REWRITE_AND_SUBMISSION_GATE.md)

---

## 3. Liên Kết Hồ Sơ Gốc & Kiểm Toán
- **Toàn văn các phiên phản biện & biểu quyết 3 bên:** [`../acl2027_final_execution_plan_2026-12-28/README.md`](../acl2027_final_execution_plan_2026-12-28/README.md)
- **Phản biện mù Vòng 2 (`SCOUT`, `2.5/5` 3/3):** [`../peer_review_round2_2026-12-28/00_AREA_CHAIR_META_REVIEW_ROUND2.md`](../peer_review_round2_2026-12-28/00_AREA_CHAIR_META_REVIEW_ROUND2.md)
- **Phản biện mù Vòng 1 (`OpenFirst`, `2.5/5`):** [`../peer_review_2026-12-28/00_AREA_CHAIR_META_REVIEW.md`](../peer_review_2026-12-28/00_AREA_CHAIR_META_REVIEW.md)
- **LaTeX tra cứu `Eq. (5)` / `Algorithm 1` / pháp y chi tiết:** [`../acl2027_clear_accept_roadmap_2026-12-28/02_FORENSIC_AUDIT_AND_MATH_SPEC.md`](../acl2027_clear_accept_roadmap_2026-12-28/02_FORENSIC_AUDIT_AND_MATH_SPEC.md)
- **Hạ tầng & đường dẫn model server B200:** [`../B200_SERVER_PATHS.md`](../B200_SERVER_PATHS.md) · [`../B200_SERVER_RUNBOOK.md`](../B200_SERVER_RUNBOOK.md)
