# V3.4.3 — ACL 2027 Working Workspace (Phase A Closed + Stage II-F `RCD` Method R&D)

> **Thư mục:** `docs/v3.4.3_sw_vcd_acl2027/`
> **Mục đích:** Tập hợp gọn sạch các tài liệu phục vụ tiến độ nghiên cứu hiện tại: phần **Phase A / Stage I (`§1–§4`) đã đóng**, đặc tả phương pháp hội tụ **Role-Constrained Decoding (`RCD`)** cho Stage II-F, và kho lưu trữ tham chiếu của bản nháp `SW-VCD` cũ. Snapshot lịch sử của mốc đóng Stage I vẫn được giữ nguyên tại [`../v3.4.2_acl2027_synchronized/`](../v3.4.2_acl2027_synchronized/).

---

## 1. Tài liệu Phase A / Stage I (`§1–§4` — Đã chốt)

| Tệp | Vai trò |
| :--- | :--- |
| [`01_PROBLEM_SCOPE_AND_PAPER_STORY_V3.4.2.md`](01_PROBLEM_SCOPE_AND_PAPER_STORY_V3.4.2.md) | Định vị **Mechanism-Centric**, lý thuyết *Confidence-Role Entanglement*, bố cục ACL (`§1–§7`), Claim `C0–C6`. |
| [`02_EMPIRICAL_EVIDENCE_AND_INSIGHTS_V3.4.2.md`](02_EMPIRICAL_EVIDENCE_AND_INSIGHTS_V3.4.2.md) | Toàn bộ bằng chứng thực nghiệm và insight nền Phase A. |
| [`03_EXPERIMENTAL_SYSTEM_MODELS_DATASETS_METRICS_V3.4.2.md`](03_EXPERIMENTAL_SYSTEM_MODELS_DATASETS_METRICS_V3.4.2.md) | Đặc tả 10 generator checkpoints, bộ đánh giá `Option A`, split governance, hệ metric 4 tầng. |
| [`08_CODEX_6_3_ASTRA_ACL2027_REVIEW_POST_WAVE2.md`](08_CODEX_6_3_ASTRA_ACL2027_REVIEW_POST_WAVE2.md) | Phản biện & kiểm toán `gpt-6.3-astra` sau Wave 2. |
| [`09_STAGE1_PREMETHOD_CLOSURE_REPORT.md`](09_STAGE1_PREMETHOD_CLOSURE_REPORT.md) | Báo cáo đóng Giai đoạn I (`§1–§4`): đối chiếu khắc phục 100% lỗi audit, Matched-State Replay, Clean `Strict TPP` factorial, `InfChat No-Pos0 Bridge`, `Option A n=100`. |
| [`MANUSCRIPT_V3.4.2_DRAFT.md`](MANUSCRIPT_V3.4.2_DRAFT.md) | Bản thảo manuscript đồng bộ đến Stage I Closure (`§1–§4` đóng sạch; `§5–§6` chờ kết quả Stage II/Phase C). |
| [`references_v343.bib`](references_v343.bib) & [`figures/`](figures/) | Thư mục trích dẫn và hình minh họa đồng bộ cho manuscript. |

---

## 2. Tài liệu Stage II-F / Method Đã Hội Tụ (`RCD` — Sẵn sàng triển khai)

| Tệp | Vai trò |
| :--- | :--- |
| [`RCD_METHOD_SPEC.md`](RCD_METHOD_SPEC.md) | Đặc tả chuẩn ACL 2027 cho **Role-Constrained Decoding (`RCD`)** (hội tụ 3 vòng cùng `gpt-6.3-astra`): Conditional-Poisson prior, KL thường + sàn bình phương $\eta A_*^2$, 4 giả thiết `A1–A4`, 3 giả thuyết `H1–H3`, 4 định lý chặt chẽ, thuật toán 10 dòng $O(kM + IM)$, phân hoạch 4 tầng `MASK/STOP/FMT/LEX`, và kế hoạch Stage II-F + đối chứng phòng thủ $Q_{\mathrm{ctrl}}$. |
| [`check_rcd_audit.py`](check_rcd_audit.py) | Script kiểm chứng độc lập toàn bộ bộ giải DP $O(kM+IM)$, chặn đối ngẫu $\zeta_{\mathrm{hi}}$, 4 định lý (`1.080` cấu hình lưới DP + `400` trạng thái ngẫu nhiên), ví dụ phản chứng, phân hoạch `FMT`, và lịch ghi thật trên `val_unseen` (`python3 docs/v3.4.3_sw_vcd_acl2027/check_rcd_audit.py`). |

---

## 3. Kho lưu trữ thăm dò `SW-VCD` (Đã nghỉ hưu — Giữ để đối chiếu)

> **Lý do chuyển hướng:** Qua 3 vòng phản biện với `gpt-6.3-astra`, `SW-VCD` bị loại bỏ do 3 lỗ hổng cấu trúc: (i) bất đẳng thức Jensen $V_{\mathrm{SW}}(s) \ge V_{\mathrm{ord}}(s)$ của $\mathcal{D}_{\mathrm{vis}}$ gây nghiêng không suy giảm sau EOS, (ii) bước nhảy tổ hợp $b!$ tại ngưỡng `top-p`, và (iii) bẫy suy giảm $m_i^4$ trên câu hỏi đa đáp án.

| Tệp | Vai trò |
| :--- | :--- |
| [`SW_VCD_DRAFT_ARCHIVED.md`](SW_VCD_DRAFT_ARCHIVED.md) | Bản nháp `SW-VCD` cũ (`814` dòng, đổi tên nguyên trạng từ `algorithms_draft.md`). |
| [`SW_VCD_AUDIT.md`](SW_VCD_AUDIT.md) | Báo cáo kiểm toán đối chiếu các công thức và số liệu replay/CovQA cho bản `SW-VCD` `631` dòng. |
| [`check_sw_vcd_audit.py`](check_sw_vcd_audit.py) | Script kiểm chứng tái lập các số liệu Stage I/II và đại số `SW-VCD` (`python3 docs/v3.4.3_sw_vcd_acl2027/check_sw_vcd_audit.py`). |

---

## 4. Trạng thái hiện tại & Bước tiếp theo

- **Incumbent đã freeze trước đó:** `M3 RAC(3,18)` tại [`../../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md`](../../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md).
- **Kế hoạch kế tiếp:**
  1. Triển khai batched GPU `RCD` trong `src/` (log-space suffix DP + vectorized safeguarded Newton + bảng phân hoạch 4 tầng `MASK/STOP/FMT/LEX` + xác minh masking `MASK` trên Dream/LLaDA) + unit tests kiểm chứng khớp tuyệt đối với `check_rcd_audit.py` và split guard (`0/145 test_unseen`, `0/30 short_test_30`).
  2. Chạy sàng lọc Stage II-F trên server B200 (`II-F0` replay -> `II-F1` 8-arm + $Q_{\mathrm{ctrl}}$ trên `dev_touched`/`val_unseen` -> `II-F2` continuation forks -> `II-F3` fresh-seed + zero-tuning block transfer + low-NFE $k \approx 4,8$) để quyết định có sửa đổi freeze từ `M3 RAC(3,18)` sang `RCD` trước `Phase C` hay không.
  3. Sau khi chốt thực nghiệm, hợp nhất `§5–§6` thành `MANUSCRIPT_V3.4.3_DRAFT.md` trong chính thư mục này.
