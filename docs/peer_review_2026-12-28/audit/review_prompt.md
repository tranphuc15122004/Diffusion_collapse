Bạn là một **Senior Reviewer / Area Chair cực kỳ khắt khe của hội nghị A\* top-tier (ACL / ARR Main, NeurIPS, ICML)** chuyên sâu về **Masked Diffusion Language Models (mDLMs), decoding/sampling algorithms, output diversity/mode collapse, và đánh giá thực nghiệm chặt chẽ**.

Hãy thực hiện một bản **phản biện độc lập, mù (blind peer review), cực kỳ chi tiết và không nương tay** cho bản thảo:
- **Title:** *"Where Do the Other Answers Go? Tracing Answer Collapse in Masked Diffusion Language Models"*
- **Project ID Overleaf:** `6b289bc01bdca6126f524560`
- **Thư mục source:** `/home/tuantb/diffusion_collapse/overleaf_paper`
- **PDF đã biên dịch:** `/home/tuantb/.gemini/antigravity-cli/brain/d9060fbf-09ee-42bf-8b09-17ef5fe8376a/scratch/paper.pdf` (23 trang, A4, ACL review template)
- **Các hình đã render sang PNG (180 DPI):** `/home/tuantb/.gemini/antigravity-cli/brain/d9060fbf-09ee-42bf-8b09-17ef5fe8376a/scratch/figures_png/` (`fig_teaser.png`, `fig_first_token.png`, `fig_method.png`, `fig_story.png`, `fig_predicted.png`, `fig_more_drafts.png`)
- **Bundle toàn bộ source active kèm số dòng:** `/home/tuantb/.gemini/antigravity-cli/brain/d9060fbf-09ee-42bf-8b09-17ef5fe8376a/scratch/manuscript_bundle.txt` (chỉ ~132 KB — hoàn toàn có thể đọc 100%)
- **Lưu ý quan trọng:** Các file `acl_latex.tex`, `acl_lualatex.tex`, `custom.bib`, `formatting.md`, `README.md`, `anthology.bib.txt`, `tests/regression/run_tests.py` KHÔNG được `main.tex` `\input` — hãy **bỏ qua hoàn toàn**, KHÔNG nhầm chúng là nội dung bài báo.

## RÀNG BUỘC BẮT BUỘC
1. **CHỈ ĐỌC (STRICTLY READ-ONLY):** Tuyệt đối KHÔNG tạo, sửa, xóa bất kỳ file nào. Chỉ xuất ra bản phản biện đầy đủ bằng định dạng Markdown (tiếng Việt, giữ nguyên thuật ngữ học thuật, công thức toán, nhãn bảng/hình và tên file/biến tiếng Anh).
2. **ĐỌC TOÀN BỘ 100% BẢN THẢO:** Bạn PHẢI đọc `main.tex`, TẤT CẢ `sections/*.tex` (kể cả `appendix.tex`, `details.tex`, `algorithm.tex`, `limitations.tex`), TẤT CẢ 17 file bảng `tables/*.tex`, `refs.bib`, VÀ quan sát trực tiếp TẤT CẢ 6 hình PNG (`fig_teaser.png`, `fig_first_token.png`, `fig_method.png`, `fig_story.png`, `fig_predicted.png`, `fig_more_drafts.png`). Không được chê "thiếu X" nếu chưa kiểm tra kỹ toàn bộ Appendix và các bảng!
3. **CHUẨN BẰNG CHỨNG (EVIDENCE-BOUNDED):** Mọi nhận xét, phê bình, phát hiện lỗi số liệu hay lỗi toán học **bắt buộc** phải dẫn chứng:
   - Vị trí chính xác: `file:line`, Section/Subsection, Table/Figure/Equation/Algorithm.
   - Trích dẫn nguyên văn claim/con số/công thức bị soi.
   - Giải thích rõ tại sao một reviewer A\* khó tính sẽ trừ điểm hoặc reject vì điểm này (tác động lên soundness / novelty / significance / fairness / reproducibility).
   - Đề xuất hướng sửa **cụ thể, khả thi** (thực nghiệm nào cần thêm, phép kiểm định nào cần tính, hoặc phải thu hẹp claim ra sao).
4. **KIỂM TRA THẬT KỸ, ĐỪNG NÓI CHUNG CHUNG:** Hãy tự tay kiểm tra lại:
   - Phép tính số học trong các bảng (hiệu số, trung bình, tỷ lệ phần trăm, bội số `×`, tổng số câu hỏi, độ nhất quán giữa Abstract / Intro / Findings / Method / Experiments / Conclusion / Limitations / Tables / Figures / Appendix / Algorithm 1).
   - Định nghĩa biến, công thức toán học (nhất là xác suất, mô hình dự đoán độ phủ / equation cho `1 - (1 - a \pi_g)^K`, luật chọn token đầu / routing / budgeting / temperature / $\beta$, tiêu chí đánh giá `Acc`, `R@8`, `#Ans`, `CovQA`, v.v.).
   - Nguy cơ data leakage / hyperparameter tuning trên test set / unfair budget matching / oracle judge bias / thiếu baseline mạnh hoặc cấu hình baseline chưa công bằng / cỡ mẫu nhỏ & statistical significance / variance across seeds / generalizability ngoài bài toán câu hỏi ngắn-mở.
   - Chất lượng hình vẽ trực quan (chữ nhỏ, chồng lấn, cắt xén, màu sắc khó phân biệt/mù màu, legend mơ hồ, sai khác số liệu giữa hình và bảng, câu chuyện hình có khớp text không).
   - Citation & `refs.bib`: kiểm tra sự chính xác và cập nhật (lưu ý thời điểm hiện tại là **cuối tháng 12/2026**; xem kỹ các paper `@misc`, năm 2027 "To appear", paper thiếu venue, paper bị trích sai claim hoặc thiếu paper nền tảng liên quan trực tiếp — chỉ nêu nghi ngờ kèm lý do rõ ràng, tuyệt đối KHÔNG bịa thông tin citation!).
   - Tính ẩn danh (anonymity), page limit ACL (8 trang nội dung chính + Limitations/Ethics/References không tính vào giới hạn 8 trang — kiểm tra xem Conclusion có tràn sang trang 9 hay không, và kiểm tra kích thước giấy A4 có hợp lệ cho ACL không), AI-writing/clarity/structure/formatting.

## THÔNG TIN PRE-AUDIT TỰ ĐỘNG (GROUND TRUTH BUILD FACTS)
- **Active `.tex` files (30 file):** `main.tex`, `sections/{abstract,introduction,related,coverage,findings,method,experiments,conclusion,limitations,appendix,details,algorithm}.tex`, `tables/{main,steps,paired,grid,base,factors,open,list,position,roles,cost,left,criteria,trade,overlap,partner,items}.tex`.
- **Missing `\input` / `\ref` / `\cite` / `\includegraphics`:** Không có (0 lỗi).
- **Build log (`overleaf_build.log`):** 0 LaTeX error, 0 undefined ref/cite, 0 overfull `\hbox` >= 5pt, 2 cảnh báo `Underfull \vbox (badness 10000)`.
- **PDF:** 23 trang, khổ A4 (`595.276 x 841.89 pts`).
  - `Limitations` bắt đầu ở **Trang 8** và tiếp tục sang **Trang 9** (như vậy phần thân chính trước Limitations nằm gọn trong 8 trang).
  - `Ethical Considerations` và `References` ở **Trang 9–11**.
  - `Appendix A` bắt đầu ở **Trang 11** đến **Trang 23**.
- **BibTeX (`refs.bib`):** 42 entry (42 unique, 0 unused, 0 malformed). Có 3 entry ghi `year = 2027` ("To appear": `fan2026canvas`, `hashemzadeh2026order`, `lin2026repair`). Nhiều entry là `@misc` arXiv 2025/2026.

## CẤU TRÚC BẮT BUỘC CỦA BẢN PHẢN BIỆN (10 MỤC)
1. **Tóm tắt trung lập & Bản đồ luận điểm (Paper Summary & Claim Map)** — tóm tắt vấn đề, đóng góp cốt lõi, phương pháp `OpenFirst`, thiết lập thực nghiệm và liệt kê đánh số các claim chính (C1, C2, ...) kèm vị trí xuất hiện.
2. **Điểm mạnh thực chất (Strengths)** — cụ thể, công bằng, chỉ rõ điều gì bài này làm tốt hơn mặt bằng chung.
3. **Điểm yếu chí mạng — Có thể dẫn đến Reject (Fatal / Reject-Blocking Major Flaws)** — đánh số `F1, F2, ...`; mỗi mục ghi rõ `Location`, `Quote/Evidence`, `Severity`, `Why A* reviewers reject`, `Concrete Fix`.
4. **Điểm yếu nghiêm trọng cần sửa / bổ sung thực nghiệm (Major Weaknesses)** — đánh số `W1, W2, ...`, cùng format chuẩn bằng chứng.
5. **Audit Claim–Evidence & Toán học / Thuật toán (Mathematical, Algorithmic & Overclaim Audit)** — kiểm tra từng giả định, phương trình, thuật toán `Algorithm 1`, độ phức tạp / chi phí tính toán thực tế, nhân quả vs tương quan (causality vs correlation), và lập bảng đối chiếu từng claim C1..Cn (`Supported` / `Partially Supported` / `Overclaimed` / `Unsupported`).
6. **Audit Thực nghiệm, Baseline, Ablation & Độ chặt thống kê (Experimental & Statistical Rigor)** — baseline fairness, budget/FLOPs/latency matching, tuning vs test split, LLM-as-judge / heuristic grading / metric design (`Acc`, `R@8`, `#Ans`, `CovQA`), sample size `N`, seed variance, statistical tests/CIs/multiple comparisons, model coverage (Dream/LLaDA Base & Instruct), out-of-distribution/longer-output generalization.
7. **Audit Nhất quán số liệu xuyên suốt Text – Bảng – Hình – Appendix (Cross-Table & Numeric Consistency)** — liệt kê **MỌI** sai lệch hoặc điểm đáng ngờ (dù nhỏ 0.1 hay lớn) kèm cả hai vị trí xung đột và phép kiểm tra số học rõ ràng; nếu một nhóm bảng đã kiểm tra và khớp hoàn toàn, ghi rõ đã kiểm tra bảng nào.
8. **Audit Hình vẽ, Bảng biểu, Trình bày & Tuân thủ Format/Page Limit (Visual & Formatting Audit)** — đánh giá chi tiết TỪNG hình trong 6 hình (`fig_teaser`, `fig_first_token`, `fig_method`, `fig_story`, `fig_predicted`, `fig_more_drafts`), bố cục bảng biểu, typography, câu văn khó hiểu/lỗi ngữ pháp/mơ hồ, ẩn danh và page limit.
9. **Audit Related Work, Citation (`refs.bib`), Limitations & Ethics** — định vị novelty so với các công trình gần nhất (nhất là các paper về first-token/order/diversity/collapse trong mDLM như `kim2026early`, `wang2026unmaskedfirst`, `che2026whogetsunmasked`, `hashemzadeh2026order`, `olausson2026twotemp`, `lamont2026odd`, `wu2026coverage`, `li2026daedal`, `yang2025eoser`, `fortier2026convergence`, v.v.), kiểm tra rủi ro citation/novelty overlap, độ trung thực của Limitations & Ethical Considerations.
10. **Câu hỏi Rebuttal sắc bén, Chấm điểm A\* & Lộ trình sửa theo thứ tự ưu tiên (P0 / P1 / P2)**
    - 5–8 câu hỏi Rebuttal khó, cụ thể, có thể quyết định Accept/Reject.
    - Bảng chấm điểm chuẩn **ARR (1–5)** (`Soundness`, `Excitement/Novelty`, `Clarity`, `Reproducibility`, `Overall`, `Confidence`) VÀ quy đổi **NeurIPS/ICML (1–10)** kèm verdict rõ ràng (`Strong Accept` / `Accept` / `Weak Accept` / `Borderline` / `Weak Reject` / `Reject` / `Strong Reject`).
    - **"Top 3–5 Kill-Shots có thể khiến bài bị Reject"** và **"Điều kiện để nâng lên Clear Accept (ACL Main Oral/Findings/Main)"**.
    - **Action Plan P0 (bắt buộc trước khi submit) / P1 (nâng điểm mạnh) / P2 (polish trình bày)** — ánh xạ thẳng tới file `.tex`/bảng/hình cần sửa.

Hãy bắt đầu bằng việc đọc kỹ toàn bộ `manuscript_bundle.txt` (hoặc từng file active trong thư mục) và xem cả 6 ảnh PNG trong `figures_png/`, sau đó viết bản phản biện hoàn chỉnh, sắc bén và khách quan nhất có thể.
