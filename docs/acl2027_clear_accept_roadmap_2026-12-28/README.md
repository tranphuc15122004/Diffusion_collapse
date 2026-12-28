# ACL 2027 Main Conference — Gói Lộ Trình Clear Accept (`2.5/5 → ≥4.0/5`)

> **Bài báo mục tiêu:** *"Where Do the Other Answers Go? Tracing Answer Collapse in Masked Diffusion Language Models"*  
> **Ngày đóng gói:** `2026-12-28`  
> **Thư mục đối chiếu phản biện trước:** [`../peer_review_2026-12-28/`](../peer_review_2026-12-28/README.md) (`ARR 2.5/5 — Weak Reject ACL Main`, `Borderline Findings`, `4/10 NeurIPS/ICML`)  
> **Overleaf Mirror (read-only, không chỉnh sửa):** `overleaf_paper/` (Project `6b289bc01bdca6126f524560`, 23 trang A4, 8 trang thân chính trước `Limitations`)

> [!NOTE]
> **Cập nhật sau Phản biện Vòng 2 (`SCOUT`) & Hội tụ 3 Bên:** Phạm vi thực thi chính thức đã được thu gọn và khóa cứng tại [`../acl2027_final_execution_plan_2026-12-28/00_FINAL_STORY_AND_TIERED_EXECUTION_PLAN.md`](../acl2027_final_execution_plan_2026-12-28/00_FINAL_STORY_AND_TIERED_EXECUTION_PLAN.md) (xem thêm phản biện Vòng 2 tại [`../peer_review_round2_2026-12-28/README.md`](../peer_review_round2_2026-12-28/README.md)). Thư mục này được giữ làm tài liệu tra cứu chi tiết kỹ thuật (danh sách bug code, LaTeX `Eq. 5`/`Alg. 1`/`refs.bib`).

> [!CAUTION]
> **Cảnh báo hạn nộp thực tế ACL 2027 (đã xác minh trực tuyến bởi Sol & Astra):**
> - **ARR submission closes:** **`2027-01-04 23:59 AoE`** (`2027-01-05 11:59 UTC`) — tức chỉ còn **~7–8 ngày kể từ 28/12/2026**!
> - **ACL 2027 commitment deadline:** **`2027-03-15 AoE`**.
> - Do đó, **D1–D8 (`28/12 – 04/01`)** là sprint sống còn trước giờ đóng cổng ARR; **D9–D14** là giai đoạn sau nộp / chuẩn bị artifact & rebuttal. Không chạy theo giả định "còn thoải mái 10–14 ngày trước submit".

---

## 1. Chỉ số Sẵn sàng Tổng quan (Readiness Scorecard)

| Chiều đánh giá | Phản biện gốc (`28/12`) | Mục tiêu **Plan A (Main Clear Accept)** | Mục tiêu **Plan B (Lean Strong Main / Findings)** |
| :--- | :---: | :---: | :---: |
| **Soundness** | `2.5 / 5` | `4.2 – 4.5 / 5` | `3.5 – 3.8 / 5` |
| **Novelty / Excitement** | `2.5 / 5` | `4.0 – 4.3 / 5` | `3.3 – 3.5 / 5` |
| **Evaluation Rigor** | `2.0 / 5` | `4.2 – 4.5 / 5` | `3.5 – 3.8 / 5` |
| **Reproducibility / Clarity** | `2.5 / 5` | `4.4 – 4.5 / 5` | `4.0 / 5` |
| **Overall ARR Score** | **`2.5 / 5` (Weak Reject)** | **`4.0 – 4.4 / 5` (Clear Accept Main)** | **`3.2 – 3.5 / 5` (Borderline/Accept Findings)** |

*Mục tiêu track:* **ACL 2027 Special Theme Track** (*Homogenization and Knowledge Collapse in LLMs*) — định vị **Analysis-first + Practical Method**, dùng cụm từ vận hành *"decoding-induced answer homogenization"*.

---

## 2. Hội đồng 3 Chuyên gia & Minh bạch Fallback

Quy trình thiết kế lộ trình chạy độc lập song song từ cùng [`audit/repo_forensic_brief.md`](./audit/repo_forensic_brief.md) và [`audit/roadmap_panel_prompt.md`](./audit/roadmap_panel_prompt.md):

| Biên | Model & Harness | Thời gian / Quy mô | Trạng thái | Đầu ra nguyên văn |
| :--- | :--- | :---: | :---: | :--- |
| **Biên 1 (Astra)** | `gpt-6.3-astra` (`--effort xhigh`, Codex CLI) | `25m14s` · `145 KB` (`3,697` dòng) | ✅ Hoàn tất (`exit 0`) | [`reviews/panel_1_astra_gpt63.md`](./reviews/panel_1_astra_gpt63.md) |
| **Biên 2 (Opus → Sol)** | `claude-opus-5-5-high` bị `HTTP 429` sau `6m44s` (reset `12:42 UTC`); thay thế bằng **`gpt-6.2-sol`** (`--effort xhigh`, Codex CLI) | `13m44s` · `97 KB` (`524` dòng) | ⚠️ Opus blocked · ✅ **Sol hoàn tất (`exit 0`)** | [`reviews/panel_2_opus_claude55_status.md`](./reviews/panel_2_opus_claude55_status.md) · [`reviews/panel_2_sol_gpt62.md`](./reviews/panel_2_sol_gpt62.md) |
| **Biên 3 (Neon)** | `gemini-4-neon-xhigh` (AGY CLI) | `11m56s` · `119 KB` (`573` dòng) | ✅ Hoàn tất (`exit 0`) | [`reviews/panel_3_neon_gemini4.md`](./reviews/panel_3_neon_gemini4.md) |

> [!IMPORTANT]
> **Minh bạch nguồn gốc:** `claude-opus-5-5-high` **chưa** tạo được bản lộ trình do chạm trần quota 5h bên thứ ba trên AGY (`2026-12-28 07:46 UTC`, reset `12:42 UTC`). Biên 2 được thay thế hoàn toàn bằng `gpt-6.2-sol` (`xhigh`). Lệnh chạy bổ sung *Blind Audit Addendum* tiết kiệm quota cho Opus sau `12:42 UTC` đã lưu sẵn trong [`reviews/panel_2_opus_claude55_status.md`](./reviews/panel_2_opus_claude55_status.md).

---

## 3. Cấu trúc Gói Tài liệu

```text
docs/acl2027_clear_accept_roadmap_2026-12-28/
├── README.md                                  ← Tổng quan, Scorecard, Deadline alert, mục lục & lệnh Day 1
├── 00_MASTER_CLEAR_ACCEPT_ROADMAP.md          ← Tổng hợp Area Chair: chiến lược, phát hiện pháp y mới, đối chiếu 3 biên, Plan A/B, lịch D1–D8 & D9–D14
├── 01_EXPERIMENTAL_EXECUTION_BLUEPRINT.md     ← Experiment Cards hoàn chỉnh (supplement_3090 + thí nghiệm ACL Main mới), CLI, bug-fixes, ngân sách GPU & Go/Pivot/Stop
├── 02_FORENSIC_AUDIT_AND_MATH_SPEC.md         ← Đóng mọi bất thường số liệu, LaTeX sẵn sàng dán (Eq.5, Alg.1, Eq.7, ∂D_K/∂β), bảng code–prose, Anonymous Artifact Spec
├── 03_MANUSCRIPT_REWRITE_AND_FIGURES_SPEC.md  ← Ngân sách 8 trang self-contained, đặc tả Fig.1–6, Table 1–17, kiểm toán refs.bib (9 venue + 5 bài thiếu), vệ sinh ẩn danh
├── 04_REBUTTAL_AND_PREREG_PLAYBOOK.md         ← Amendment v2.1, checklist 12 mục xin coauthor, 10 rebuttal templates tiếng Anh, Submission Readiness Gate Checklist
├── audit/
│   ├── repo_forensic_brief.md                 ← Sự thật gốc repo xác minh trước khi chạy hội đồng
│   └── roadmap_panel_prompt.md                ← Prompt chuẩn dùng chung cho cả 3 chuyên gia
└── reviews/
    ├── panel_1_astra_gpt63.md                 ← Toàn văn lộ trình Biên 1 (Astra)
    ├── panel_2_opus_claude55_status.md        ← Log lỗi 429 Opus + lệnh chạy lại tiết kiệm quota
    ├── panel_2_sol_gpt62.md                   ← Toàn văn lộ trình Biên 2 (Sol — fallback cho Opus)
    └── panel_3_neon_gemini4.md                ← Toàn văn lộ trình Biên 3 (Neon)
```

### Thứ tự đọc khuyến nghị
1. **Quyết định chiến lược & lịch chạy D1–D8:** [`00_MASTER_CLEAR_ACCEPT_ROADMAP.md`](./00_MASTER_CLEAR_ACCEPT_ROADMAP.md)
2. **Sửa bug & chạy GPU ngay hôm nay:** [`01_EXPERIMENTAL_EXECUTION_BLUEPRINT.md`](./01_EXPERIMENTAL_EXECUTION_BLUEPRINT.md)
3. **Đóng lỗi số liệu (`106/3,150` alias bug!) & dán LaTeX chuẩn:** [`02_FORENSIC_AUDIT_AND_MATH_SPEC.md`](./02_FORENSIC_AUDIT_AND_MATH_SPEC.md)
4. **Cắt/viết lại đúng 8 trang + Figure/Table/`refs.bib`:** [`03_MANUSCRIPT_REWRITE_AND_FIGURES_SPEC.md`](./03_MANUSCRIPT_REWRITE_AND_FIGURES_SPEC.md)
5. **Khóa prereg, xin dữ liệu coauthor & kiểm soát trước nộp:** [`04_REBUTTAL_AND_PREREG_PLAYBOOK.md`](./04_REBUTTAL_AND_PREREG_PLAYBOOK.md)

---

## 4. Ba Phát hiện Pháp y Mới Lớn Nhất (Vượt Khỏi Vòng Phản biện `28/12`)

1. **Bug scorer CoverageQA không bảo toàn alias (`src/metrics/knowledge.py`) — ĐÃ TÁI LẬP ĐỘC LẬP:**  
   Trên `test_unseen` (`95` câu, `1,984` nhóm, `3,150` alias), **`106 / 3,150` alias (`40/95` câu, `55` tên đầu tiên, `54` nhóm không có alias nào tự ánh xạ đúng trên `37` câu, `45` nhóm bị che sau / `84` chuỗi alias trùng trên `32` câu)** ánh xạ nhầm sang nhóm đứng trước (ví dụ `covqa_057`: `Equatorial Guinea` → `Guinea`; `covqa_054`: `Democratic Republic of the Congo` → `Republic of the Congo`). Phải đóng audit canonical scorer **trước** khi chốt `#Ans`, `R@8`, `U(m)`, và `b(q)`!
2. **Ba tầng gây lệch timing `Det` vs `EGI` (không chỉ `b200_arms.py:120-121`):**  
   Ngoài monkey-patch `b200_arms.py:120-121` (vốn hay được nhớ là dòng `118-119`; thực tế dòng `120-121` gán `rank_chunk_size=1`), cả **`src/llada_sampler.py:640`** và **`src/model_loader.py:611`** đều tự ép `rank_chunk_size=1` khi `bsz > 1` và `max_new_tokens >= 64`; đồng thời `openfirst.py:76-80` bucket judge theo độ dài chưa pad, và `EGI` dùng adapter pipeline khác. **Không** được mặc định xóa patch sẽ giảm `Det` từ `11.3/12.0s` xuống `5.6s` — phải đo thực cả 3 chế độ chunking!
3. **`newq2rest63` bị cắt sai nếu lấy 63 dòng cuối vật lý + có 9 ID overlap:**  
   Phải sort theo `sha256(id)` rồi lấy `[120:]` (chỉ trùng `20/63` ID với 63 dòng cuối vật lý!). Trong `contamination_audit.json`, `37` cặp flagged giữa `newq2_rest63` và `newq2_dev120` liên quan **`9` rest IDs** (`newr_001, 002, 006, 010, 011, 015, 023, 047, 082`) → báo đủ `63` (primary locked), `62` (loại `newr_023`), và `54` (loại cả 9, exploratory).

---

## 5. Lệnh Khởi Động Ngày 1 (Read-Only / Dry-Run An Toàn)

```bash
cd /home/tuantb/diffusion_collapse

# 1. Dry-run toàn bộ plan_3090 để chốt baseline thời gian RTX 3090 (0 GPU)
python3 -m experiments.reach_dev.pool.supplement_3090.plan_3090 --dry-run

# 2. Kiểm tra 6 SHA-256 đã khóa & trạng thái git/dữ liệu trước khi sửa bất kỳ script mới nào
python3 -c "import hashlib, pathlib; [print(hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest(), p) for p in ['experiments/reach_dev/pool/lfcode/openfirst.py','experiments/reach_dev/pool/newq2/newq2.jsonl','data/short_test_30.jsonl','data/short_answer_suite.jsonl']]"

# 3. Xin coauthor gửi ngay P0 artifacts: merged/ + newopen.jsonl + 10 mục provenance (xem 04_REBUTTAL_AND_PREREG_PLAYBOOK.md)
```
