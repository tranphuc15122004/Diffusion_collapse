# Convergence Brief — Breaking the Revision Loop (2026-12-28)

Tài liệu duy nhất cho **buổi trao đổi 3 bên (`Astra 6.3` × `Claude Opus 5.5` × `Neon`)** nhằm chốt kỳ vọng, bản sắc bài báo, **danh sách thực nghiệm tối giản bắt buộc (hard cap ≤ 4–5 mục)**, **danh sách CẮT BỎ**, và **cổng dừng để nộp**. Toàn bộ số liệu dưới đây đã được xác minh trực tiếp qua 2 vòng phản biện mù A\* và kiểm toán mã nguồn ngày `2026-12-28`.

---

## 1. Quỹ đạo 2 vòng phản biện vừa qua

| Phiên bản | Quy mô | Thay đổi chính | Kết quả Blind Review (3 biên) |
| :--- | :--- | :--- | :--- |
| **Vòng 1 — `OpenFirst`** | `23` trang, `30` `.tex`, `6` hình, `42` refs | Bản gốc đầu tiên | ARR **`2.5/5`** · Weak Reject Main · Borderline Findings · `4/10` NeurIPS/ICML |
| **Vòng 2 — `SCOUT`** | `25` trang, `36` `.tex`, `11` hình, `54` refs | Đổi tên `OpenFirst→SCOUT`, thêm `natural.tex`, `controls.tex`, QAMPARI-500, PopQA-200, 63 câu generated, Fork-First, Prompt-5, Replay, LLM-judge, `top-p=0.95` (`fig_cut`) | ARR **`2.5/5` (3/3 tuyệt đối đồng thuận: Astra `2.5`, Claude `2.5`, Neon `2.5`)** · Weak Reject Main (3/3) · Borderline→Weak Accept Findings · `4.5/10` (`5.0 / 4.0 / 4.5`) |

*Biến động điểm chi tiết Vòng 1 → Vòng 2:* Soundness `2.5 → 2.8 (+0.3)`, Novelty `3.0–3.5 → 3.0`, Clarity **`3.5 → 2.8 (-0.7)`**, Reproducibility `2.5–3.0 → 2.5`, Confidence `4.0 → 4.3`.

---

## 2. Vì sao thêm 11 file mà điểm vẫn đứng yên ở `2.5/5`?

### Điều thực sự đã tốt hơn
- Nhất quán số học nội bộ rất cao (>100 ô kiểm tra chéo gần như 0 lỗi cộng trừ).
- Tính trung thực hiếm có: tác giả chủ động công khai các kết quả âm, overlap, và prior evaluation.

### 5 nút thắt vẫn chặn ACL Main (3/3 biên đồng thuận)
1. **Adaptive test-set reuse + overlap `91%/83%` + thất bại transfer:**
   - Đã xem kết quả `CoverageQA`/`Infinity-Chat` trước khi chọn `SCOUT` từ `122` cấu hình (`details.tex:22-27`).
   - `47/95` câu high-overlap (`40` câu quốc gia) chiếm **`91%` (LLaDA) và `83%` (Dream)** mức tăng matched `#Ans` trước `Det`. Trên `48` câu còn lại, `EGI` ngang/hơn `SCOUT` trên LLaDA (`1.09` vs `1.03`).
   - **QAMPARI-500 (mở rộng Vòng 2):** gần sàn (`3.4%` Acc LLaDA, `73/102` câu có ≥1 hit); `SCOUT` **thua `TLC` (`1.130`), `DAEDAL` (`1.005`), và `EGI` (`0.849`)** về R@8 trên LLaDA (`0.839`); Dream hạ bound vs `TLC` đổi dấu (`-0.0013`).
   - **63 câu Claude held-out (mở rộng Vòng 2, `controls.tex:73`):** `SCOUT` **thua có ý nghĩa `EGI`** trên LLaDA (`-0.41 [-0.64, -0.18]`), thua trung bình trên Dream (`-0.16 [-0.38, 0.06]`).
   - **Required opening (`One example is`):** `SCOUT` thua `EGI` `-0.42 [0.18, 0.66]` (LLaDA) và `-0.11` (Dream).
2. **Đứt mạch Analysis → Method & nghi vấn "tại sao phải dùng diffusion?":**
   - Phân tích §4.1 nhấn mạnh `branch point b`, nhưng **`SCOUT` không bao giờ tự định vị `b`** — luôn dùng vị trí 1 (`method.tex:4`). Trên QAMPARI tự nhiên (`natural.tex`), `matched Branch − First` ≈ `0` (`-0.002 [-0.020, 0.017]`, `+0.043 [-0.011, 0.110]`).
   - Trên short QA (`CoverageQA`), **`List-only (replay)`** (bỏ toàn bộ bước giải mã khuếch tán tiếp theo) đạt **Acc CAO HƠN** (`64.08` vs `63.50`, `68.61` vs `67.84`), giữ `~99%` `#Ans` (`1.85/1.87`, `2.24/2.27`), và **nhanh hơn `~7×`**. Chưa có đối chứng **`AR + SCOUT-style`**.
   - Trên `Infinity-Chat`, **self-check tắt ở `88%` prompt LLaDA (`6/50`) và `98%` prompt Dream (`1/50`)** (`experiments.tex:50`)! Mức tăng `SVP` chủ yếu do giảm `Broken` nhờ heuristic `Eq. (5)` (khóa tiền tố + phạt `<eos>`), không phải self-check hay semantic distance (`-0.003`, `+0.010`, n.s.).
3. **Bất công bằng & thua `EGI-16` ở cùng wall-clock:**
   - Matched `#Ans` so với `EGI` chứa `0` trên cả 2 mô hình (`+0.02 [-0.11, 0.14]`, `+0.08 [-0.03, 0.19]`); `Fork-First` cũng chứa `0` (`-0.06`, `+0.05`).
   - `LLaDA R@8` Holm-adjusted `p = .709` (vs `EGI`) và `.081` (vs `TLC/DAEDAL/TCT`).
   - `EGI-16` (`~4.6s`) **vượt `SCOUT-8` (`4.0–4.1s`)** thêm **`+0.47` (LLaDA) và `+0.29` (Dream)** đáp án (`appendix.tex:106`).
   - `Table 1` không áp `top-p=0.95` cho 5 baseline; luật chọn `β` tham chiếu thẳng `EGI` (`tables/grid.tex:35`).
4. **Confound nhân quả trong §4 (`findings.tex`):**
   - §4.1: `18/19` (LLaDA) và `18/18` (Dream) câu `b≥2` bắt buộc tiền tố tường minh trong prompt.
   - §4.2: `hidden` đổi cả schedule vị trí khác; `rewritten` **tái sử dụng RNG seed**; cú rơi `Step 31 → 32` lẫn lỗi parallel commit 2–3 token đồng thời (Dream matched drop chỉ `0.06 [-0.01, 0.13]`).
5. **Lỗi vệ sinh tự gây ra khi vá vòng lặp Vòng 2 + lỗi repo đã xác minh:**
   - Vòng 2 thêm 11 file nhưng đẻ thêm lỗi: ghost baselines `M3`/`LFstart2` chưa định nghĩa (quyết định `T4=no` trên Dream Base), mâu thuẫn **3× độ trễ** (`1.37s` `experiments.tex:31` vs `4.1s/4.0s` `tables/cost.tex:11`), `Eq. (3)` nhân log-odds tuyến tính thay vì Bayes `σ(s(v))` (làm `Ford/Chrysler` thành `5.5:1`, đè `Tesla` từ `7.06% → 0.07%`), bỏ sót `EGI 0.849` ở `experiments.tex:24`, `ICLR 2027 To appear` trên 2 arXiv tháng 12/2026 (`hashemzadeh2026order`, `lin2026repair`), rủi ro ẩn danh `momo4382/QAMPARI` (`tables/data.tex:26`).
   - Đã xác minh trực tiếp trong mã nguồn repo (ngoài bản PDF): **`src/metrics/knowledge.py`** có bug alias round-trip trên `CoverageQA test_unseen` (**`106/3,150` alias** ở `40/95` câu, `54` nhóm 0 self-map ánh xạ nhầm sang nhóm đứng trước như `Equatorial Guinea → Guinea`, `DRC → Republic of the Congo`); và **`b200_arms.py:120-121` + `llada_sampler.py:640` + `model_loader.py:611`** tự ép `rank_chunk_size=1` khiến `Det` chậm gấp 2× `EGI` giả tạo (`11.3/12.0s` vs `5.6s`).
   - Chú thích thêm: **`Prompt-5`** (*"ask Det for five distinct answers"*) đạt `2.42/2.36` > `SCOUT` (`1.90/2.26`).

---

## 3. Ràng buộc cứng về Tài nguyên & Thời gian

- **Ngày hiện tại:** **`2026-12-28`**.
- **Hạn nộp ARR tháng 1/2027:** **`2027-01-04 23:59 AoE`** (chỉ còn **~7 ngày**!).
- **ACL 2027 commitment deadline:** `2027-03-15 AoE` *(chu kỳ ARR tiếp theo sau tháng 1 thường mở ~2 tháng sau — nếu dời chu kỳ thì có ~6–8 tuần làm sạch, nhưng không còn kịp commitment ACL 2027 ngày 15/3 nếu ARR không trả review kịp)*.
- **Phần cứng sẵn có:** `1× B200` server + local `1× RTX 3090 (24GB)` + `1× RTX A4000 (16GB)`.
- **Mệnh lệnh của tác giả:** Chấm dứt luẩn quẩn vá víu. **Không lan man chạy các nhóm thực nghiệm phụ ROI thấp.** Phải chốt rõ: (1) kỳ vọng thực tế & bản sắc bài báo, (2) tối đa **4–5 thực nghiệm BẮT BUỘC**, (3) **danh sách CẮT BỎ**, và (4) **cổng dừng để nộp**.
