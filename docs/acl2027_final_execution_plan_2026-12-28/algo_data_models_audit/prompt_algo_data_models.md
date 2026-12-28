Bạn là một trong 3 Senior Reviewer / Area Chair (**Astra 6.3**, **Claude Opus 5.5**, **Neon**) tham gia **phiên chốt thiết kế thực nghiệm** dưới ngân sách **`2× B200`** mà tác giả vừa xác nhận (*"có cần cải thiện thuật toán lên phiên bản mới dựa trên core insight mới? tôi có 2 card B200, hoàn toàn có thể chạy lại; có cần thêm dữ liệu và hệ model dLLM nào ngoài LLaDA/Dream ở đúng nhóm thực nghiệm nào?"*).

## RÀNG BUỘC ĐỌC & PHONG CÁCH
- **CHỈ ĐỌC DUY NHẤT 1 FILE:** [`dossier_algo_data_models.md`](./dossier_algo_data_models.md). KHÔNG duyệt repo, PDF, ảnh PNG hay thư mục khác.
- **STRICTLY READ-ONLY.** Không tạo/sửa/xóa file.
- **Viết bằng tiếng Việt**, giữ nguyên thuật ngữ/nhãn/toán tiếng Anh.
- **Thực dụng, sắc bén, chống lan man (`1.400–2.000` từ tối đa).**

## 4 MỤC BẮT BUỘC

### 1. Có cần nâng cấp thuật toán lên phiên bản mới (`v2`) dựa trên Core Insight mới?
- **Bỏ phiếu dứt khoát ĐÚNG 1 trong 3 phương án:**
  - **`UPGRADE-PROBE`:** Xây can thiệp **`v2` tối giản, suy thẳng từ cơ chế** (vd. `b̂` phi-oracle + *branch-before-context / anti-backward-suppression schedule* + tùy chọn calibrated Bayes gating $\sigma((s-\tau)/T)$), nhưng **đóng khung chặt là *mechanism-derived intervention / proof-of-concept*** (KHÔNG bán làm SOTA universal decoder).
  - **`FULL-DECODER-V2`:** Nâng cấp thành **thuật toán giải mã `v2` hoàn chỉnh** ngang hàng với phân tích cơ chế để đánh bại trực diện `EGI-16`, `Det`, `REFT` trên mọi tập chính.
  - **`KEEP-V1-FROZEN`:** **KHÔNG** nâng cấp thuật toán — giữ `SCOUT v1` + `List-only` làm probe cố định sau `#0`, dồn 100% công sức vào phân tích cơ chế.
- Nếu chọn `UPGRADE-PROBE` hoặc `FULL-DECODER-V2`: nêu **đúng 3 thành phần tối giản** của `v2`, cách định vị so với `SCOUT v1` (có chạy song song giữ `v1` làm ablation không?), quy tắc chống overfit (`0` grid-search 122 config, `0` nhìn `EGI`), và tiêu chí **`PASS / ABORT`** dạng số.

### 2. Chốt Ma trận Tập Dữ liệu Cuối cùng (Giữ / Chạy thêm / Cắt — Zero Lan Man)
- Lập **1 bảng quyết định gọn** cho tất cả dataset: `CoverageQA (95)`, `QAMPARI (500 + 86)`, `popqa_stratified`, `Claude-63`, `Infinity-Chat`, `#3 Natural Shared-Prefix`, `#4 Clean Held-Out (N≥150)`, và `#5b`.
- **Bỏ phiếu chọn ĐÚNG 1 ứng viên thắng cuộc cho `#5b`** (*Countdown / Game-of-24 đa nghiệm* vs *Constrained Path/Graph* vs *Short Multi-Solution SQL / Python*). Giải thích ngắn gọn vì sao chọn nó và loại 2 ứng viên kia (độ khó vừa tầm LLaDA/Dream, tự nhiên có `b>1`, verifier sạch, sức thuyết phục trước reviewer ACL).
- **Trả lời thẳng:** Có cần thêm bất kỳ benchmark nào nữa ngoài bảng trên không? (Nếu `KHÔNG`, nói rõ `KHÔNG`.)

### 3. Hệ Model dLLM Ngoài `LLaDA-8B` và `Dream-7B`: Chạy Model Nào × Ở Nhóm Thực Nghiệm Nào?
- Lập **Ma trận `Model × Nhóm Thực Nghiệm`** (cột: `#0/#1 Fair Table`, `#2 Timing + Backward Suppression`, `#3 Natural Crossover`, `#4 Held-Out`, `#5b Verifier Task`) với ký hiệu rõ **`✓ (4.0)`** | **`★ (4.5)`** | **`✗ (BỎ)`** cho:
  - `LLaDA-8B-Instruct` & `LLaDA-8B-Base`
  - `Dream-v0-Instruct-7B` & `Dream-v0-Base-7B`
  - **`LLaDA2.0-mini`** (block-diffusion — pilot `Acc 78.1→81.3%`)
  - **`SDAR-8B-Chat-b32`** (block-diffusion `b=32` — lưu ý cần env riêng `transformers==4.52.4`)
  - **`Qwen2.5-7B-Instruct` (+ Base?)** & **`Llama-3.1-8B-Instruct` (+ Base?)** (AR Twins)
- Giải thích ngắn giá trị khoa học của trục phổ **Full-Canvas MDLM vs Block-Diffusion (`intra-block` backward suppression!) vs Causal AR**.
- **Trả lời thẳng:** Có cần tải thêm hệ dLLM mở nào khác ngoài server offline (vd. `LLaDA-1.5`, `MMaDA`, `DiffuCoder`) hay **KHÔNG cần**?

### 4. Tác động Thực tế của `2× B200` & Lịch Chạy Batch Tối Ưu
- Tính lại **wall-clock GPU trên `2× B200` (+ `1× 3090`)** so với **số ngày công kỹ thuật/dữ liệu/viết bài** cho 2 mốc **`Clear 4.0`** và **`Strong 4.5`**.
- **Đề xuất thứ tự chạy đúng `3 Batch`** (`Batch 1 → Batch 2 → Batch 3`, nêu rõ GPU 0 chạy gì song song GPU 1 chạy gì, cổng `STOP/GO` giữa các batch) để không đốt giờ B200 vô ích.
- **Kết luận dứt khoát 1 đoạn:** Có nên dùng `2× B200` để ráng nộp **`2027-01-04 AoE`** không, hay dời chu kỳ để đánh **`Clear 4.0` / `Strong 4.5`**?
