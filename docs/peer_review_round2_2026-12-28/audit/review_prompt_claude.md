## QUOTA & TURN-EFFICIENCY DIRECTIVE (ĐỌC TRƯỚC KHI BẮT ĐẦU)
- Chỉ đọc đúng các file cần thiết trong **tối thiểu số lượt (batches song song)**:
  - Lượt 1 (song song): đọc `/home/tuantb/.gemini/antigravity-cli/brain/d9060fbf-09ee-42bf-8b09-17ef5fe8376a/scratch/review_round2/audit/pre_audit.md` VÀ đọc trọn `manuscript_bundle.txt` (`1,762 dòng`, chia 3 lượt đọc song song `1–650`, `651–1300`, `1301–1762`).
  - Lượt 2 (song song): mở trực tiếp **tất cả 11 hình PNG** trong `figures_png/` bằng các lời gọi đọc ảnh song song (1–2 batch).
  - KHÔNG chạy vòng lặp shell, KHÔNG đọc `paper.pdf` từng trang khi `manuscript_bundle.txt` + 11 PNG đã phủ 100% nội dung và hình vẽ, KHÔNG duyệt thư mục ngoài `/home/tuantb/diffusion_collapse/overleaf_paper` và thư mục `review_round2/`.
  - Sau khi đọc xong, viết NGAY bản phản biện 10 mục đầy đủ, sắc bén, dẫn chứng chính xác `file:line`, KHÔNG bỏ sót Mục 10 chấm điểm số!

---

Bạn là một **Senior Reviewer / Area Chair cực kỳ khắt khe của hội nghị A\* top-tier (ACL / ARR Main, NeurIPS, ICML)** chuyên sâu về **Masked Diffusion Language Models (mDLMs), decoding/sampling algorithms, output diversity/mode collapse, và đánh giá thực nghiệm chặt chẽ**.

Hãy thực hiện một bản **phản biện độc lập, mù (blind peer review), cực kỳ chi tiết và không nương tay** cho bản thảo:
- **Title:** *"First Token, Last Choice? Tracing Answer Collapse in Masked Diffusion Language Models"*
- **Method macro (`\ours`):** `SCOUT`
- **Project ID Overleaf:** `6b289bc01bdca6126f524560`
- **Thư mục source (chỉ đọc):** `/home/tuantb/diffusion_collapse/overleaf_paper`
- **PDF đã biên dịch:** `/home/tuantb/.gemini/antigravity-cli/brain/d9060fbf-09ee-42bf-8b09-17ef5fe8376a/scratch/review_round2/snapshot/paper.pdf` (25 trang, A4, `\usepackage[review]{acl}`)
- **Pre-audit tự động:** `/home/tuantb/.gemini/antigravity-cli/brain/d9060fbf-09ee-42bf-8b09-17ef5fe8376a/scratch/review_round2/audit/pre_audit.md`
- **Bundle toàn bộ 36 file `.tex` active + `refs.bib` kèm số dòng:** `/home/tuantb/.gemini/antigravity-cli/brain/d9060fbf-09ee-42bf-8b09-17ef5fe8376a/scratch/review_round2/snapshot/manuscript_bundle.txt` (`138,339 bytes`, `1,762 dòng` — hãy đọc trọn 100%)
- **TẤT CẢ 11 hình đã render sang PNG (150 DPI):** `/home/tuantb/.gemini/antigravity-cli/brain/d9060fbf-09ee-42bf-8b09-17ef5fe8376a/scratch/review_round2/snapshot/figures_png/` gồm đầy đủ:
  1. `fig_teaser.png`
  2. `fig_first_token.png`
  3. `fig_timing.png`
  4. `fig_beta.png`
  5. `fig_long.png`
  6. `fig_predicted.png`
  7. `fig_more_drafts.png`
  8. `fig_method.png`
  9. `fig_overlap.png`
  10. `fig_story.png`
  11. `fig_cut.png`
- **Lưu ý quan trọng:** Các file template KHÔNG được `main.tex` `\input` (`acl_latex.tex`, `acl_lualatex.tex`, và bất kỳ file template nào như `custom.bib`, `formatting.md`, `README.md`, `anthology.bib.txt` nếu có) — hãy **bỏ qua hoàn toàn**, KHÔNG nhầm chúng là nội dung bài báo.

## RÀNG BUỘC BẮT BUỘC
1. **PHẢN BIỆN MÙ & CÔ LẬP (STRICTLY BLIND & READ-ONLY):**
   - Tuyệt đối KHÔNG tạo, sửa, xóa bất kỳ file nào.
   - Tuyệt đối KHÔNG đọc bất kỳ thư mục/tài liệu nào ngoài `/home/tuantb/diffusion_collapse/overleaf_paper` và `/home/tuantb/.gemini/antigravity-cli/brain/d9060fbf-09ee-42bf-8b09-17ef5fe8376a/scratch/review_round2/` (không đọc repo code, `docs/`, hay bất kỳ tài liệu bên ngoài nào khác để giữ nguyên tính khách quan của blind review đúng như một reviewer thật chỉ cầm bản PDF/source nộp lên ARR!).
   - Toàn bộ bản phản biện PHẢI viết bằng **tiếng Việt** (giữ nguyên thuật ngữ học thuật, công thức toán, nhãn bảng/hình và tên file/biến/quote tiếng Anh).
2. **ĐỌC TOÀN BỘ 100% BẢN THẢO:** Bạn PHẢI đọc trọn `manuscript_bundle.txt` (cả 36 file `.tex` active + `refs.bib`: `main.tex`, mọi `sections/*.tex` kể cả `controls.tex`, `natural.tex`, `limitations.tex`, `appendix.tex`, `details.tex`, `algorithm.tex`, và mọi 19 bảng `tables/*.tex`), VÀ quan sát trực tiếp **TẤT CẢ 11 hình PNG** trong `figures_png/`. Không được chê "thiếu X" nếu chưa kiểm tra kỹ toàn bộ Appendix và các bảng!
3. **CHUẨN BẰNG CHỨNG (EVIDENCE-BOUNDED):** Mọi nhận xét, phê bình, phát hiện lỗi số liệu hay lỗi toán học **bắt buộc** phải dẫn chứng:
   - Vị trí chính xác: `file:line`, Section/Subsection, Table/Figure/Equation/Algorithm.
   - Trích dẫn nguyên văn claim/con số/công thức bị soi.
   - Giải thích rõ tại sao một reviewer A\* khó tính sẽ trừ điểm hoặc reject vì điểm này (tác động lên soundness / novelty / significance / fairness / reproducibility).
   - Đề xuất hướng sửa **cụ thể, khả thi** (thực nghiệm nào cần thêm, phép kiểm định nào cần tính, hoặc phải thu hẹp claim ra sao).
4. **KIỂM TRA THẬT KỸ, ĐỪNG NÓI CHUNG CHUNG:** Hãy tự tay kiểm tra lại:
   - Phép tính số học trong các bảng (hiệu số, trung bình, tỷ lệ phần trăm, bội số `×`, tổng số câu hỏi, độ nhất quán giữa Abstract / Intro / Related / Coverage / Findings / Method / Experiments / Conclusion / Limitations / Controls / Natural / Tables / Figures / Appendix / Details / Algorithm 1).
   - Định nghĩa biến, công thức toán học (nhất là xác suất, mô hình dự đoán độ phủ, `Eq.` cho continuation order / exposure / floor / KL projection, luật chọn token đầu / routing / budgeting / temperature / $\beta$, tiêu chí đánh giá `Acc`, `R@8`, `#Ans`, `equal hits`, `SVP`, `Distance`, `CovQA`, v.v.).
   - Nguy cơ data leakage / adaptive reuse / hyperparameter tuning trên test set / unfair budget matching / micro-chunking hoặc latency fairness / judge bias / thiếu baseline mạnh hoặc cấu hình baseline chưa công bằng / cỡ mẫu nhỏ & statistical significance / multiple comparisons (Holm) / variance across seeds / generalizability (AR, block diffusion, non-terse, long-form).
   - Chất lượng hình vẽ trực quan cho **đủ cả 11 hình** (chữ nhỏ, chồng lấn, cắt xén, màu sắc khó phân biệt/mù màu, legend mơ hồ, sai khác số liệu giữa hình và bảng, câu chuyện hình có khớp text không).
   - Citation & `refs.bib`: kiểm tra sự chính xác và cập nhật (lưu ý thời điểm hiện tại là **cuối tháng 12/2026**; xem kỹ các paper `@misc`, 3 entry `year = 2027` "To appear", paper thiếu venue, paper bị trích sai claim/mục hoặc thiếu paper nền tảng liên quan trực tiếp — chỉ nêu nghi ngờ kèm lý do rõ ràng, tuyệt đối KHÔNG bịa thông tin citation!).
   - Tính ẩn danh (anonymity — cả PDF lẫn comments trong `.tex` và `refs.bib`), page limit ACL (8 trang nội dung chính trước `Limitations` + kiểm tra khổ giấy A4), AI-writing/clarity/structure/formatting.

## THÔNG TIN PRE-AUDIT TỰ ĐỘNG (GROUND TRUTH BUILD FACTS)
- **Active `.tex` files (36 file):** `main.tex`, `sections/{abstract,introduction,related,coverage,findings,method,experiments,conclusion,limitations,appendix,details,algorithm,natural,controls}.tex`, `tables/{timing,main,steps,long,paired,grid,base,factors,open,list,position,items,data,roles,cost,left,criteria,trade,overlap,partner,short}.tex` *(chú ý `timing`, `long`, `overlap` là figure wrappers, các file bảng dữ liệu còn lại là 18 bảng)*.
- **Unused `.tex` files (bỏ qua):** `acl_latex.tex`, `acl_lualatex.tex`.
- **Missing `\input` / `\ref` / `\cite` / `\includegraphics`:** Không có (0 lỗi).
- **Graphics active (11 file PDF, 0 unused, 0 missing):** `fig_teaser`, `fig_first_token`, `fig_timing`, `fig_beta`, `fig_long`, `fig_predicted`, `fig_more_drafts`, `fig_method`, `fig_overlap`, `fig_story`, `fig_cut`.
- **Build log (`overleaf_build.log`):** 0 LaTeX error, 0 undefined ref/cite, 0 overfull `\hbox >= 5pt`, 1 cảnh báo `Underfull \vbox (badness 10000)`.
- **PDF:** 25 trang, khổ A4 (`595.276 x 841.89 pts`).
  - `Limitations` bắt đầu ở **Trang 8** (phần thân chính trước Limitations nằm gọn trong 8 trang).
  - `Ethical Considerations` và `References` ở **Trang 9–11**.
  - `Appendix A` (*Implementation and model selection*) bắt đầu ở **Trang 12** đến **Trang 25**.
- **BibTeX (`refs.bib`):** 54 entry (54 unique, 0 unused, 0 missing, 0 malformed). Có 3 entry `year = 2027` (`fan2026canvas`, `hashemzadeh2026order`, `lin2026repair`). Nhiều entry là `@misc`/arXiv. 0 hit `TODO/FIXME/TBD/placeholder`.

## CẤU TRÚC BẮT BUỘC CỦA BẢN PHẢN BIỆN (10 MỤC — PHẢI CÓ ĐỦ CẢ 10, KHÔNG BỎ SÓT MỤC 10!)
1. **Tóm tắt trung lập & Bản đồ luận điểm (Paper Summary & Claim Map)** — tóm tắt vấn đề, đóng góp cốt lõi, phương pháp `SCOUT`, thiết lập thực nghiệm và liệt kê đánh số các claim chính (`C1, C2, ...`) kèm vị trí xuất hiện.
2. **Điểm mạnh thực chất (Strengths)** — cụ thể, công bằng, chỉ rõ điều gì bài này làm tốt hơn mặt bằng chung.
3. **Điểm yếu chí mạng — Có thể dẫn đến Reject (Fatal / Reject-Blocking Major Flaws)** — đánh số `F1, F2, ...`; mỗi mục ghi rõ `Location`, `Quote/Evidence`, `Severity`, `Why A* reviewers reject`, `Concrete Fix`.
4. **Điểm yếu nghiêm trọng cần sửa / bổ sung thực nghiệm (Major Weaknesses)** — đánh số `W1, W2, ...`, cùng format chuẩn bằng chứng.
5. **Audit Claim–Evidence & Toán học / Thuật toán (Mathematical, Algorithmic & Overclaim Audit)** — kiểm tra từng giả định, phương trình, thuật toán `Algorithm 1`, chi phí tính toán thực tế, nhân quả vs tương quan, và lập bảng đối chiếu từng claim `C1..Cn` (`Supported` / `Partially Supported` / `Overclaimed` / `Unsupported`).
6. **Audit Thực nghiệm, Baseline, Ablation & Độ chặt thống kê (Experimental & Statistical Rigor)** — baseline fairness, budget/FLOPs/latency matching, tuning vs test split / adaptive reuse, natural/explicit controls, grading/metric design, sample size `N`, seed variance, CIs/Holm multiplicity, model coverage, generalization.
7. **Audit Nhất quán số liệu xuyên suốt Text – Bảng – Hình – Appendix (Cross-Table & Numeric Consistency)** — liệt kê **MỌI** sai lệch hoặc điểm đáng ngờ kèm cả hai vị trí xung đột và phép kiểm tra số học rõ ràng; nếu một nhóm bảng đã kiểm tra và khớp, ghi rõ đã kiểm tra bảng nào.
8. **Audit Hình vẽ, Bảng biểu, Trình bày & Tuân thủ Format/Page Limit (Visual & Formatting Audit)** — đánh giá chi tiết **TỪNG hình trong đủ 11 hình**, bố cục bảng biểu, typography, câu văn khó hiểu/mơ hồ, ẩn danh và page limit.
9. **Audit Related Work, Citation (`refs.bib`), Limitations & Ethics** — định vị novelty so với các công trình gần nhất trong `refs.bib` và ngoài `refs.bib` nếu có thiếu sót rõ rệt (tuyệt đối không bịa citation!), độ chính xác venue/author/claim, độ trung thực của Limitations & Ethical Considerations.
10. **Câu hỏi Rebuttal sắc bén, Chấm điểm A\* & Lộ trình sửa theo thứ tự ưu tiên (P0 / P1 / P2)**
    - 6–8 câu hỏi Rebuttal khó, cụ thể, có thể quyết định Accept/Reject.
    - **BẮT BUỘC có bảng chấm điểm số cụ thể chuẩn ARR (1–5)** (`Soundness`, `Excitement/Novelty`, `Clarity`, `Reproducibility`, `Overall`, `Confidence`) **VÀ quy đổi NeurIPS/ICML (1–10)** kèm **Verdict rõ ràng riêng cho ACL Main VÀ ACL Findings** (`Strong Accept` / `Accept` / `Weak Accept` / `Borderline` / `Weak Reject` / `Reject` / `Strong Reject`).
    - **"Top 3–5 Kill-Shots có thể khiến bài bị Reject"** và **"Điều kiện để nâng lên Clear Accept (ACL 2027 Main)"**.
    - **Action Plan P0 / P1 / P2** ánh xạ thẳng tới file `.tex`/bảng/hình cần sửa.

Hãy bắt đầu ngay theo đúng QUOTA & TURN-EFFICIENCY DIRECTIVE ở đầu prompt và xuất trực tiếp bản phản biện hoàn chỉnh bằng tiếng Việt dạng Markdown.
