Bạn là một **Senior Area Chair / Action Editor của ACL 2027 Main Conference** (chuyên sâu về Masked Diffusion Language Models, decoding/sampling algorithms, homogenization & knowledge collapse, experimental design và statistical rigor).

Nhiệm vụ của bạn là xây dựng một **Tài liệu Lộ trình Toàn diện & Chi tiết để đưa bài báo hiện tại từ mức `2.5 / 5 (Weak Reject ACL Main, Borderline Findings)` lên `≥ 4.0 / 5 (Clear Accept — ACL 2027 Main Conference)`**.

## TÀI LIỆU BẮT BUỘC ĐỌC TRƯỚC KHI VIẾT
1. `/home/tuantb/diffusion_collapse/docs/peer_review_2026-12-28/00_AREA_CHAIR_META_REVIEW.md` (tổng hợp phản biện 3 biên ngày 28/12/2026)
2. `/home/tuantb/diffusion_collapse/docs/acl2027_clear_accept_roadmap_2026-12-28/audit/repo_forensic_brief.md` (sự thật pháp y mã nguồn, dữ liệu, phần cứng, code sẵn có)
3. Chủ động đọc thêm khi cần để xác minh tuyệt đối (KHÔNG đoán mò):
   - `/home/tuantb/diffusion_collapse/docs/peer_review_2026-12-28/reviews/` (các biên gốc nếu cần chi tiết)
   - `/home/tuantb/diffusion_collapse/overleaf_paper/` (`main.tex`, `sections/*.tex`, `tables/*.tex`, `refs.bib`)
   - `/home/tuantb/diffusion_collapse/experiments/reach_dev/pool/supplement_3090/` (`EVALUATION_AND_EXECUTION_PLAN.md`, `PREREG_HOLDOUT.md`, `RESEARCH_LOCK_V2_DRAFT.md`, `supplement_arms.py`...)
   - `/home/tuantb/diffusion_collapse/experiments/reach_dev/pool/lfcode/b200_arms.py`, `openfirst.py`, `src/rcd_sampler.py`, `experiments/reach_dev/pool/m3lf/policy.py`

## RÀNG BUỘC BẮT BUỘC
1. **CHỈ ĐỌC (STRICTLY READ-ONLY):** Tuyệt đối KHÔNG tạo, sửa, xóa bất kỳ file nào. Chỉ xuất ra bản Markdown hoàn chỉnh (tiếng Việt, giữ nguyên thuật ngữ học thuật, công thức toán LaTeX, tên file/biến/script tiếng Anh).
2. **ĐẶC BIỆT CHO OPUS (`claude-opus-5-5-high`):** Ở lượt phản biện trước bạn bị chặn quota 429 nên chưa có tiếng nói độc lập. Hãy đặc biệt sắc bén ở **Mục 1 (Independent Blind Audit Addendum)** — tự soi lại mã nguồn/manuscript để tìm bất kỳ điểm mù, lỗi toán, lỗi code–prose, hoặc rủi ro reject nào mà lượt trước có thể đã bỏ sót!
3. **BÁM SÁT THỰC TẾ REPO:** Mọi lệnh, tên file, tham số, cỡ mẫu, checkpoint, thời lượng GPU phải dựa trên repo thật (`supplement_3090`, `b200_arms.py`, `openfirst.py`, `src/rcd_sampler.py`, `newq2/newq2.jsonl`, `data/short_test_30.jsonl`...). Tuyệt đối không bịa script/dataset không tồn tại mà không ghi rõ `[NEW — cần viết mới]`.
4. **CỤ THỂ, ĐỊNH LƯỢNG, THỰC THI ĐƯỢC NGAY:** Không khuyên chung chung kiểu "nên thêm baseline" hay "nên viết rõ hơn". Mọi hạng mục phải có: **exact hypothesis, control/arm, dataset & N, seeds, metric & statistical test, GPU time estimate, dependency, exact pass/fail Go/No-Go gate, và hướng xử lý nếu kết quả âm/hỗn hợp.**

## CẤU TRÚC BẮT BUỘC (8 MỤC CHI TIẾT)
1. **Đánh giá độc lập & Bổ sung điểm mù (Independent Gap Check / Blind Audit Addendum)**
   - Thách thức thẳng các giả định trong `00_AREA_CHAIR_META_REVIEW.md`: có điểm nào phản biện trước đánh giá sai/quá tay/nhẹ tay?
   - Kiểm tra riêng: `src/rcd_sampler.py` (`floor_mode='squared'` + `a_rows` thực sự truyền vào từ `rcd_sampler.py`/`m3lf`), `b200_arms.py` (`rank_chunk_size=1` và mọi khác biệt giữa pipeline baseline vs `OpenFirst`), `openfirst.py` (rounding, tie-breaking, truncation, `BaseTable`), `overleaf_paper/` (claim–evidence, wording, `refs.bib`, anonymity).
   - Xác định những thứ còn thiếu để đạt **`4.0–4.5/5` Clear Accept tại ACL 2027 Main** (không chỉ dừng ở `3.0–3.5` Findings).
2. **Định vị chiến lược & Kiến trúc câu chuyện (Strategic Positioning & Narrative Architecture)**
   - Nên định vị **Analysis-first + Practical Method** hay **Method-first** hay **Unified Branch-Aware Decoding (`OpenBranch`)**? Giải thích rõ trade-off, khả năng thành công trước hội đồng ACL 2027 Main (đặc biệt **Special Theme Track: *Homogenization and Knowledge Collapse in LLMs***).
   - Chiến lược xử lý trực diện **Nghịch lý `ListSample` shortcut**: biến nó thành điểm mạnh/insight khoa học thay vì điểm chết.
   - Chiến lược xử lý **hai chế độ tác vụ** (*Closed short-answer* vs *Open-ended*) sao cho bài không bị chê "chắp vá 2 thuật toán".
   - Đề xuất tiêu đề, cấu trúc Abstract mới (~170 từ, không overclaim, không mất sức nặng) và 3–4 Contributions chốt hạ.
3. **Ma trận Thực nghiệm Clear Accept (`E1..En`) & Tiêu chí Go/No-Go**
   - Tích hợp chặt chẽ các hạng mục đã code trong `supplement_3090` (`A1–A5`, `B1`, `B2a/b/c`, `B3`, `C1–C3`) với các thí nghiệm **BẮT BUỘC MỚI** cho ACL 2027 Main (Natural-Prefix Diagnostic không *"starts with..."*, End-to-End `ListSample` + latency, Infinity-Chat `Eq. (5)` ablation, Fair Wall-Clock/FLOPs Pareto sau khi sửa `rank_chunk_size=1`, `2×2` Step 31/32 causal replay, `Position × Verification` factorial, `R@8` 88 câu + `m≥2` conditional matched hits, Human Validation Audit, Non-terse/conversational-preamble probe, và `OpenBranch` prototype).
   - Lập bảng **Experiment Card đầy đủ** cho từng thí nghiệm: ID, Nguồn (`EXISTING`/`NEW`), Câu hỏi khoa học, Dataset & `N`, Models & Seeds, Arms/Controls, Metric & Stat Test, Chi phí GPU (B200 vs 3090/A4000), Phụ thuộc (`Ngay`/`Cần merged/`/`Cần newopen.jsonl`), Tiêu chí **Go / Pivot / Stop**.
   - Chỉ rõ **đặc tả xây dựng bộ dữ liệu Natural-Prefix Diagnostic** (số nhóm, số câu mỗi ô, cách kiểm soát `G`, độ dài, domain, alias, validation con người) và cách làm **fresh blind evaluation** mà không vi phạm contamination.
4. **Khắc phục Pháp y Số liệu, Toán học & Tái lập (Forensic Math, Stats & Reproducibility Closure)**
   - Quy trình đóng từng bất thường số liệu: `-0.31 [-0.98, 1.34]`, `SRD 67.37 vs 65.26`, `Dream Base 94/95`, `Det vs EGI 2× latency` (đánh giá chính xác tác động khi chạy lại latency công bằng không `rank_chunk_size=1`), `M3/LFstart2` cho `T4/T7`, `T6` rule.
   - Viết **nguyên văn LaTeX sẵn sàng dán vào bài** cho: `Eq. (5)` đầy đủ từ `src/rcd_sampler.py` + `policy.py`, `Algorithm 1` đã sửa hết 3 lỗ hổng (kèm làm rõ `V: 16→8`, cache `z`, `2N-1`), `Eq. (7)` companion metrics (`m ≥ 2`, `Simpson collision index`, `R@8` trên 88 câu, micro-recall), và đạo hàm độ phủ `∂D_K/∂β`.
   - Danh sách đầy đủ **code–prose discrepancies** phải sửa và cấu trúc **Anonymous Artifact Release Package** chuẩn ACL 2027.
5. **Kế hoạch Viết lại 8 trang Self-Contained, Nâng cấp 6 Hình, Bảng biểu & `refs.bib`**
   - Phân bổ **ngân sách trang/dòng chi tiết từng trang (Trang 1 → Trang 8)** sao cho `Algorithm 1` gọn, 3 verification prompts, `Eq. (7)` và cảnh báo adaptive-reuse đều nằm trọn trong 8 trang tự chứa.
   - Đặc tả thiết kế lại cụ thể cho từng hình **`Fig. 1–6`** (và đề xuất có nên đưa `Fig. 6` lên main / thay bằng Pareto wall-clock không) cùng **`Table 1–17`** (gộp/tách/đổi nhãn/Holm markers).
   - Bảng cập nhật **`refs.bib`** chính xác (9 proceedings cần nâng cấp, sửa `Jeon et al. Section 6.2`, 5 paper còn thiếu, ghi chú `LLaDA2.0-mini`/`SDAR`, vệ sinh comment nội bộ).
6. **Kịch bản Rủi ro, Nhánh Quyết định (Plan A Clear Accept Main vs Plan B Findings) & Dự báo Tăng điểm (`2.5 → 4.0+`)**
   - Bảng **Score-Lift Attribution** ước tính đóng góp tăng điểm `Soundness / Novelty / Clarity / Reproducibility / Overall` của từng nhóm việc (chỉ rõ nhóm nào là bắt buộc để vượt ngưỡng `3.5` và `4.0`).
   - Cây quyết định **nếu thí nghiệm X ra kết quả âm/hỗn hợp** (`Natural-Prefix`, `newq2rest`, `OpenBranch`, `ListSample`, `B1 top-p`, `Infinity-Chat Eq.(5)`, `C1 AR+OpenFirst`): pivot câu chuyện thế nào cho trung thực, vẫn đủ mạnh để nhận Accept.
   - So sánh rành mạch **Plan A (Full Clear Accept Main — cần gì, bao lâu GPU)** vs **Plan B (Lean Strong Main/Findings — tối thiểu gì nếu thiếu GPU/thời gian)**.
7. **Playbook Rebuttal & 8–10 Câu hỏi Sát thủ ACL 2027**
   - Với mỗi câu hỏi tấn công khó nhất của reviewer ACL 2027 (bao gồm cả câu hỏi về `ListSample`, `explicit prefix`, `adaptive reuse`, `LLaDA R@8 p_adj=0.71`, `Dream compliance 84.6%`, `AR+OpenFirst`, `Prism`/`Che`/`Wu`/`Yeom` novelty, `self-verifier popularity bias`, `single-draw K=1 cost`, `Infinity-Chat Eq.(5)`): viết sẵn **luận cứ trả lời súc tích + bảng số/bằng chứng cụ thể phải trích + nhánh dự phòng nếu số không ủng hộ**.
8. **Lịch trình Thực thi Theo Ngày (Song song B200 + RTX 3090/A4000 + Coauthor) & Submission Readiness Gate**
   - Chia lịch trình thực tế (giả sử chạy sprint 7–14 ngày với B200 + 3090/A4000 song song + chờ coauthor gửi `merged/` và `newopen.jsonl`), chỉ rõ **critical path** (việc gì chạy ngay hôm nay mà không cần đợi coauthor!).
   - **Final Submission Gate Checklist** (nhị phân pass/fail trước khi bấm nộp ARR / ACL 2027).

Hãy bắt đầu đọc kỹ các tài liệu và source cần thiết rồi xuất bản Markdown chi tiết, sắc bén, thực dụng nhất có thể.
