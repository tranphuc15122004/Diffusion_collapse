Bạn là một trong 3 Senior Reviewer / Area Chair (**Astra 6.3**, **Claude Opus 5.5**, **Neon**) tham gia **phiên phản biện 3 bên bổ sung** cho bài báo *"First Token, Last Choice? Tracing Answer Collapse in Masked Diffusion Language Models"* (`SCOUT`, nhắm **ACL 2027 Special Theme Track**).

Tác giả vừa nêu **2 thách thức rất sắc bén** đối với kế hoạch đã khóa trước đó:
1. **Nguy cơ Novelty bị kẹp giữa bộ ba `REFT` (`2605.28295`, cùng lab Albert No với `EGI`!) + `EGI` (`2609.34509`) + `FFS` (`2610.24795`)** nếu ta lùi về `First-Content-Token Commitment`.
2. **Câu hỏi về `Infinity-Chat`:** *"Tại sao lại phải bỏ `Infinity-Chat`, khi đây là bằng chứng hiếm hoi về long output diversity của paper?"* — và mục tiêu cứng là **kế hoạch đảm bảo rõ novelty, kết quả tốt, đầy đủ, đạt `Clear 4.0–4.5` trước reviewer ACL kỹ tính**.

## RÀNG BUỘC ĐỌC & PHONG CÁCH
- **CHỈ ĐỌC DUY NHẤT 1 FILE:** [`dossier_novelty_infinity_45.md`](./dossier_novelty_infinity_45.md). KHÔNG duyệt repo, PDF, ảnh PNG hay thư mục khác.
- **STRICTLY READ-ONLY.** Không tạo/sửa/xóa file.
- **Viết bằng tiếng Việt**, giữ nguyên thuật ngữ/nhãn/toán tiếng Anh.
- **Sắc bén, thực chất, không nịnh tác giả (`1.400–2.000` từ tối đa).**

## 5 MỤC BẮT BUỘC

### 1. Thẩm định nguy cơ Novelty trước bộ ba `REFT` + `EGI` + `FFS` (Bỏ phiếu lại)
- **Phán quyết dứt khoát (`CÓ` / `MỘT PHẦN` / `KHÔNG`):** `REFT` (`2605.28295`, Soeun Kim & Albert No — cùng lab với `EGI`!) có **đánh sập** phương án lùi về `First-Content-Token Commitment` (phiếu `2–1` trước) không? Giải thích rõ.
- **Chốt lại Core Insight bất khả xâm phạm** (tách khỏi cả `REFT`, `EGI`, `FFS`) — bắt buộc có **bảng 4 cột (`REFT` vs `EGI` vs `FFS` vs `Bài của ta`)** theo đúng 5 trục:
  1. Vị trí khám phá (*exploration locus*)
  2. Cơ chế thời điểm (*When / timing mechanism*)
  3. Estimand đo lường
  4. Điều kiện đặc thù MDLM vs AR
  5. Dự đoán phản chứng (*falsifiable prediction*)
- Viết **đúng 4 câu tiếng Anh cập nhật cho Introduction** nêu rõ đồng thời **`REFT` (Kim & No)**, **`EGI` (Jeon et al.)**, và **`FFS` (Che et al.)** — tuyệt đối không overclaim *"first work"*.

### 2. Trả lời thẳng về `Infinity-Chat` & Giải bài toán Long-Output Generality (`Clear 4.0–4.5`)
- Giải thích thẳng, ngắn gọn, dẫn số liệu chính xác cho tác giả: **vì sao dữ liệu `Infinity-Chat` *hiện tại* không chứng minh được long-output diversity**, và rủi ro phản tác dụng nếu giữ nguyên trong Main.
- **Bỏ phiếu chọn ĐÚNG 1 trong 3 phương án** cho mục tiêu **`Clear 4.0–4.5`**:
  - **`IC-A`:** Cắt hẳn `Infinity-Chat` khỏi Main (giữ 1–2 câu *Boundary Condition* ở Limitations/App.) và thay thế bằng **1 tác vụ multi-token / phi-factoid có verifier xác định** (vd. short code/SQL hoặc constrained multi-solution reasoning/structured generation).
  - **`IC-B`:** Tái thiết kế `Infinity-Chat` trong Main thành **thí nghiệm đối chiếu cơ chế thuần túy** (*short-QA = single-locus branch collapse* vs *open-ended long text = continuation usability / premature-EOS failure*, bỏ hẳn claim `SCOUT` verification trên tập này).
  - **`IC-C` (Hybrid):** Hạ `Infinity-Chat` hiện tại xuống *Boundary Condition* (tối đa 2 câu Main + bảng Appendix minh bạch `prefix-continuation` vs `self-check off 88%/98%`) **VÀ** bắt buộc bổ sung **1 tác vụ multi-token / phi-factoid có verifier xác định** cho chuẩn `4.0–4.5`.

### 3. Phá thế kẹt Catch-22 để đạt `Clear 4.0–4.5` (Không lan man)
- Đưa ra điều chỉnh **cụ thể, tối thiểu** đối với danh sách thực nghiệm `#0–#6` hiện tại để **đồng thời**: (a) sống sót và thắng rõ ràng trước `REFT + EGI + FFS`, (b) nâng `Generality ≥ 4.0`, (c) không phình phụ lục.
- Bắt buộc nói rõ vai trò bắt buộc/điều kiện dừng của:
  - **Natural Shared-Prefix Crossover** (`b` vs `1` vs `b+1`, không ép prefix),
  - **Late-Context Backward Suppression + trajectory $H_t / N_{\text{eff},t}$ / valid-group mass** (thứ `REFT` trên AR không bao giờ có),
  - **Reference-free `b̂`**,
  - **AR / REFT-style counterfactual**,
  - **Multi-token non-factoid task có verifier xác định**.

### 4. Lộ trình `4.0` (Clear Accept Main) vs `4.5` (Strong Accept) & Cảnh báo trung thực về hạn `04/01`
- **(a)** Sau khi đưa `REFT` lên bàn, bản **`2027-01-04 AoE`** có còn chạm được **`4.0`** không? (Trả lời thẳng: `CÓ / KHÔNG`, trần điểm thực tế ngày `04/01` là bao nhiêu?)
- **(b)** Liệt kê gọn trong **1 bảng duy nhất**: **Gói tối thiểu cho `4.0`** vs **Gói trọn vẹn cho `4.5`** (tên TN | số GPU-giờ B200/3090 | thời gian thực hiện | tiêu chí `PASS / STOP` dạng số).

### 5. Danh sách CẮT / CẤM bổ sung
- Liệt kê **5–7 việc CẤM** riêng cho giai đoạn mới (tránh sa đà làm lại toàn bộ `Infinity-Chat`, chạy thêm 3–4 benchmark chat mở, hay biến bài báo thành `REFT` phiên bản diffusion).
