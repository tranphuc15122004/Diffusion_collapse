You are acting as a ruthless, deeply technical Senior ACL Area Chair and Research Co-Lead reviewing our entire project state on 2026-12-29 so we can finalize ONE locked research & engineering blueprint to elevate the paper to **ACL Main 4.0–4.5/5 (Theme Track: Homogenization and Knowledge Collapse in LLMs)**.

### Required Reading (verify directly in the workspace — do NOT guess)
1. `/home/tuantb/diffusion_collapse/docs/locked_research_plan_2026-12-29/deliberation/00_UNIFIED_DOSSIER.md`
2. `/home/tuantb/diffusion_collapse/docs/acl2027_theme_review_2026-12-29/METHOD_VI.md`
3. `/home/tuantb/diffusion_collapse/docs/acl2027_theme_review_2026-12-29/branch_core.py`
4. `/home/tuantb/diffusion_collapse/docs/acl2027_theme_review_2026-12-29/REVIEW_VI.md` (skim key sections / P0s)
5. `/home/tuantb/diffusion_collapse/docs/acl_45_upgrade_plan_2026-12-28/01_PAPER_STORY_AND_CORE_INSIGHT.md`
6. `/home/tuantb/diffusion_collapse/docs/acl_45_upgrade_plan_2026-12-28/02_ALGORITHM_V2_SPEC.md`
7. `/home/tuantb/diffusion_collapse/docs/acl_45_upgrade_plan_2026-12-28/03_EXPERIMENTS_DATASETS_MODELS_BLUEPRINT.md`
8. `/home/tuantb/diffusion_collapse/overleaf_paper/sections/tracing.tex` & `overleaf_paper/sections/method.tex` (spot-check current manuscript claims)

### Your Deliverable (Write in clear Vietnamese with exact technical English terms & verified numbers)
Do NOT edit any project files (read-only critique). Produce a concise, razor-sharp, opinionated technical assessment structured into exactly 6 sections:

1. **Chẩn đoán xung đột giữa Bản 28/12 (`acl_45_upgrade_plan`) và Bản Codex CLI 29/12 (`acl2027_theme_review`):**
   - Mỗi bản đúng ở đâu, sai/thiếu/over-engineered ở đâu? Chỉ rõ các lỗi kỹ thuật hoặc giả định có nguy cơ gãy (bao gồm soi kỹ `branch_core.py`, `UPGRADE-PROBE`, `F0.1/F0.2`, và `posthoc.csv`).
2. **Câu chuyện Insight cuối cùng cần chốt (Story Architecture cho 8 trang ACL Main):**
   - Cách hợp nhất tốt nhất giữa: (a) Branch-Point Alignment (`b`), (b) Bidirectional Late-Context Backward Suppression + phổ 3 tầng (*Full-Canvas / Block-Diffusion / AR*) & tương tác siêu cộng *Selection × Visibility* (`I = +0.095/+0.093`), (c) Direct Collision `C` & đánh đổi *Verification Accuracy vs. Homogenization* (`+23.3/+15.6` pp), (d) Representation Bottleneck `L(h)`.
   - Phân định rõ vị thế trước `REFT`, `EGI`, `FFS`. Đề xuất cấu trúc 8 trang sắc gọn nhất.
3. **Phán quyết thiết kế Thuật toán `v2` (so sánh `Deep-2 branch_core.py` vs. `Online Prefix-First Branch Exploration` vs. `UPGRADE-PROBE` vs. Hybrid):**
   - Đánh giá điểm mạnh/điểm chết của `branch_core.py` (đặc biệt: `exp(2.5 s)` chưa chặn, chi phí latency của 3-prompt check, tình huống $b>1$ vs $b=1$, vì sao LLaDA `b=1` QAMPARI vẫn rớt `-7.0` Acc, và câu hỏi `list-only ≈ full`).
   - Đề xuất **1 kiến trúc `v2` chuẩn + ma trận Dev Shoot-out (Rung 1)** tối giản để dữ liệu quyết định dứt điểm (không cãi tay đôi bằng cảm tính).
4. **Danh mục vá lỗi nền `#0` bắt buộc trước khi chạy GPU + Vệ sinh thực nghiệm:**
   - Liệt kê các hạng mục P0 không thể bỏ qua (`F0.1`, `F0.2`, `F0.8`, `R03`, tách tập xác nhận độc lập `S5`, v.v.).
5. **Ma trận Dataset, Model & Thí nghiệm tối giản đủ tầm `4.0–4.5/5` (Chống phình phạm vi!):**
   - Phán quyết dứt khoát về: `Infinity-Chat` (giữ Main hay rút xuống Boundary Condition?), `#5b Constrained Path/Graph DAG` (nên làm hay cắt?), `QAMPARI` held-out mới (tách sạch khỏi 201 cặp đã soi log), và bộ model ưu tiên trên `2× B200` (`LLaDA`, `Dream`, `Base`, `LLaDA2.0-mini`, `SDAR`, `Llama-3.1`, `Qwen2.5`).
6. **Cổng quyết định `PASS / PIVOT / ABORT` & Lộ trình thực thi thực tế:**
   - Đưa ngưỡng định lượng rõ ràng cho từng rung (Rung 0 CPU/Forensic → Rung 1 Dev Shoot-out → Rung 2 B200 Locked Confirmation → Paper Freeze). Nếu `v2` trượt cổng, phương án chốt bài `4.0/5` là gì?

Be brutally honest, concrete, and evidence-grounded. No generic praise or filler.
