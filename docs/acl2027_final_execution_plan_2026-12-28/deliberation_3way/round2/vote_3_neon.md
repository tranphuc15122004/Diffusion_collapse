# Vòng 2 — Tranh biện chéo & Phiếu Chốt Cuối (Neon)

## 1. Đồng thuận khóa cứng ngay (Lock Immediately)

Ba biên (`Astra`, `Claude`, `Neon`) thống nhất 3/3, **khóa cứng không bàn lại**:
- **Bản sắc & Lịch nộp:** Chốt **Option A (Mechanistic Analysis-First)**, nộp **ARR `2027-01-04 AoE`**; bác Option B (thực nghiệm phản chứng `SCOUT` superiority) và Option C (mất ACL 2027 `2027-03-15`). Xóa toàn bộ claim SOTA/Pareto-dominant; hạ `SCOUT` thành operational probe.
- **Sửa vệ sinh bắt buộc (0 thí nghiệm mới):** Vá alias `knowledge.py`, bỏ `rank_chunk_size=1`, thống nhất latency một nguồn, xóa `M3`/`LFstart2` và `ICLR 2027 To appear`, ẩn danh `momo4382/QAMPARI`, công khai adaptive reuse (`122` configs) và overlap `91%/83%`.
- **Nhân quả §4.2:** Bắt buộc khóa schedule (`hidden`), dùng fresh RNG (`rewritten`), thêm arm `k=1` tách parallel terminal commit `31→32`.
- **Hard Kill chung:** Cắt `Infinity-Chat`/`SVP`/self-check/LLM-judge, `Eq. (5)`, bộ tự phát hiện `b̂`, `EGI-32/64`, MDLM thứ 3, sweep `β`/top-p thứ 123, `Fork-First`/Replay; ép Main **`≤8` trang, `≤5` hình**.

## 2. Phản biện & Veto trực tiếp 5 bất đồng (`Astra`, `Claude`, `Neon`)

- **(a) Đối chứng `AR` — VETO `Astra`; tinh chỉnh `Claude` & `Neon`:** Cấm AR như `Astra` để hở tử huyệt ở ACL: dù xóa chữ *diffusion-exclusive*, 3/3 reviewer vẫn hỏi *first-token collapse này khác gì AR?* Như `Claude` chỉ ra, dưới Option A không có rủi ro thua AR — chiều nào cũng là phát hiện cơ chế. Chốt chạy **AR tối giản trên máy phụ `3090/A4000` (`3–4h`, `0h` B200)**: **2 model cặp đôi đúng dòng họ (`Qwen2.5-7B-Instruct` ↔ `Dream-7B`, `Llama-3-8B-Instruct` ↔ `LLaDA-8B`)**, chỉ `Det`, sampling, `Prompt-5`, `List-only` (cấm `AR+SCOUT`). Mạnh hơn hẳn 1 model của `Claude` mà không đụng B200.

- **(b) `Eq. (3)` — VETO `Claude`; CHỌN duy nhất `Astra`:** **VETO** đề xuất sửa `Eq. (3)` thành Bayes `σ(s(v))` của `Claude`: sửa code tuần cuối = đẻ `SCOUT v2` (vi phạm Option A); chỉ sửa trên giấy = gian lận code–paper mismatch. Chọn 1 cách duy nhất theo **`Astra`**: **giữ nguyên heuristic đang chạy trong code, cấm đổi thuật toán, xóa tuyệt đối claim Bayes-optimality**, mô tả thẳng 1 dòng là linear log-odds heuristic thực nghiệm.

- **(c) Held-out `150–200` vs `≥40` — VETO `Astra #3`, `Neon E3+E4` và `Claude E3`:** Tự xây & kiểm chứng tay `150–300` câu trong 7 ngày gần như chắc chắn tái sinh bug vệ sinh kiểu `106/3,150` alias. Ngược lại, **VETO `Claude E3` (`≥40` câu từ tập cũ)** vì không gỡ được Kill-Shot #1 (adaptive reuse `122` configs, `91%/83%` country bias) và quá mỏng cho nhánh `b≥2`. **Chốt con số sạch & khả thi nhất:** gộp thành **1 tập duy nhất `N = 80–100` câu** rút từ `PopQA` + `QAMPARI` non-floor gốc (có sẵn gold entities/aliases chuẩn, **cấm sinh câu bằng LLM**), `0%` overlap, phi-địa-lý, không required opening, `≥35` `b=1` & `≥35` `b≥2`, qua round-trip check `100%` + kiểm chứng tay toàn bộ (`~3–4h`).

- **(d) Kết quả âm (`63-Claude`, `QAMPARI-500`, `EGI-16`, `Prompt-5`) — CHỌN `Astra`/`Claude`:** Không đẩy sạch xuống Appendix như `Neon` Vòng 1 để tránh bị nghi che giấu. **`EGI-16`, `Prompt-5`, `List-only` vào thẳng Main Table**; **`63-Claude`, `QAMPARI-500`, và activation `6/50`, `1/50` của `Infinity-Chat` đặt gọn kèm số liệu trong Main Text (§Limitations)**, bảng chi tiết đẩy Appendix.

- **(e) Kỳ vọng `2027-01-04 AoE` — ĐỒNG Ý `Claude`:** Chốt kỳ vọng thực tế **ARR `3.0–3.5` (Findings chắc, Main có cơ hội)**, từ bỏ trần ảo `Clear Accept ≥3.8–4.0` vì chính nó kích hoạt vòng lặp luẩn quẩn.

## 3. Nhượng bộ (Concessions)

Từ lập trường Vòng 1 của `Neon`, tôi nhượng bộ 3 điểm:
1. **Cho `Astra` (`Eq. (3)`):** Bỏ đề xuất xóa hẳn; giữ nguyên heuristic trong code và chỉ xóa claim Bayes để bảo toàn `100%` tái lập khi `SCOUT` còn trong bảng.
2. **Cho `Claude` & `Astra` (kỳ vọng & kết quả âm):** Hạ mục tiêu về **ARR `3.0–3.5`**, và đưa tóm tắt số liệu `63-Claude`/`QAMPARI-500` trở lại Main Text (§Limitations).
3. **Cho `Claude` (quy mô held-out):** Tự cắt kế hoạch quá tải `E3+E4` (`230–300` câu) xuống **1 tập duy nhất `N = 80–100` câu** từ nguồn chuẩn để khóa rủi ro vệ sinh.

## 4. Phiếu Chốt Cuối Cùng (FINAL BINDING VOTE)

- **Bản sắc bài báo (1 câu):** Bài báo phân tích cơ chế (*Mechanistic Analysis-First*) định vị vị trí và thời điểm answer collapse tại token nội dung đầu tiên trong masked diffusion LMs so với AR, đồng thời xác lập ranh giới thực tế của các probe bước đầu (`List-only`/`SCOUT`) trước `EGI-16` và `Prompt-5`.
- **Kỳ vọng & Lịch nộp (`2027-01-04 AoE`):** Nộp **ARR `2027-01-04 AoE`**, kỳ vọng **ARR `3.0–3.5`** (Findings chắc, Main có cửa). Lịch cứng: `28–29/12` sửa bug + chốt `N=80–100`; `30/12–01/01` chạy `#1 → #5`; `01/01` chốt PASS/PIVOT/STOP; `02–03/01` cắt `≤8` trang + Verification Gate; `04/01 AoE` nộp.

**Tiền điều kiện — Sửa Bug & Vệ sinh (`0` thí nghiệm mới | `~2–3h`, xong `29/12`):**
Vá alias `knowledge.py` (`3,150/3,150`), bỏ `rank_chunk_size=1`, thống nhất latency (`≤5%`), xóa `M3`/`LFstart2` và `ICLR 2027 To appear`, ẩn danh `momo4382/QAMPARI`, xóa claim Bayes `Eq. (3)` (giữ nguyên heuristic code). *(STOP sớm: vá alias đảo dấu toàn bộ §4 trên `CoverageQA` → dừng nộp.)*

**Danh sách Thực nghiệm Thật Chốt Cuối (`5/5` HARD CAP | `25–35h` B200 + `3–4h` `3090/A4000`):**
*(Khóa trước `K=8`, paired bootstrap theo question, `95% CI`, Holm correction; cấm đổi ngưỡng sau khi thấy số.)*
- **#1. Controlled First-Token (`CoverageQA` sạch, `b=1`) `[6–8h B200]`:** So `D(1)` vs `D(2)` cùng marginal, khóa schedule & RNG phần còn lại. **PASS:** `D(1)−D(2) ≥ 0.10`, CI `>0` (2 model). **PIVOT:** 1 model → thu hẹp. **STOP:** cả 2 chứa `0` → bỏ claim first-token.
- **#2. Clean Timing (§4.2) `[8–12h B200]`:** Đổi visibility `step 1/16/31`, khóa schedule (`hidden`), fresh RNG ≥3 seeds (`rewritten`), thêm arm `k=1` tách parallel commit `31→32`. **PASS:** `D_early−D_late ≥ 0.10`, CI `>0` (2 model). **PIVOT:** chỉ LLaDA dương → đối chiếu kiến trúc. **STOP:** cả 2 chứa `0` dưới `k=1` → xóa claim timing.
- **#3. Unified Prefix-Free Held-Out (`N=80–100`, `PopQA`/`QAMPARI` non-floor) `[7–10h B200]`:** `0%` overlap, phi-địa-lý, không required opening, `≥35` `b=1` & `≥35` `b≥2`, kiểm chứng tay `100%`, zero tuning; lặp can thiệp `1`/`b`/control + baselines chính. **PASS:** tái lập `#1`, `D(b)−D(1) ≥ 0.10` (`b≥2`, CI `>0`), `List-only ≥90%` `#Ans` probe ở `≥5×`. **PIVOT:** chỉ đạt `b=1` → chốt *first-content-token*, bỏ lý thuyết `b`. **STOP:** không tái lập `b=1` trên 2 model → **DỪNG NỘP**.
- **#4. Fair Baseline Table (`CoverageQA`, tách `47`/`48` overlap) `[4–5h B200]`:** Đồng bộ `top-p=0.95` mọi baseline (`Det`, `EGI-8/16`, `TLC`, `DAEDAL`, `Prompt-5`, `List-only`, probe chọn `β` nội tại không peek `EGI`). **PASS:** bảng công bằng đủ `EGI-16`/`Prompt-5`, text ghi thẳng `SCOUT` không thắng.
- **#5. Paired AR Control (`Qwen2.5-7B-Instruct` & `Llama-3-8B-Instruct`) `[3–4h 3090/A4000]`:** Chạy `Det`, sampling, `Prompt-5`, `List-only` trên `CoverageQA` sạch + tập `#3`. **PASS:** định lượng collapse MDLM vs AR cặp đôi (cả 2 chiều hợp lệ). **FAIL:** không chạy.

**Danh sách ĐỎ — CẮT BỎ & CẤM LÀM THÊM:**
- Xóa claim SOTA/Pareto; cấm đổi `Eq. (3)` sang `σ(s(v))`.
- Cấm chạy thêm `Infinity-Chat`/`SVP`/self-check/LLM-judge, `Eq. (5)`, `AR+SCOUT`, `EGI-32/64`.
- Cấm làm bộ phát hiện `b̂`, thêm MDLM thứ 3, sinh held-out bằng LLM.
- Cấm quét `β`/top-p/temperature thứ 123, `Fork-First`/Replay; xóa `M3`/`LFstart2`.

**Quy tắc Chống Luẩn Quẩn (`Stop-Loop Rule`):**
Hoàn tất `#1 → #5` trước `01/01` (nếu `#1` & `#3` HIT STOP ngày `31/12` → **dừng nộp**, cấm tìm dataset khác cứu). Nếu PASS/PIVOT: chốt văn bản theo đúng nhánh, cắt Main **`≤8` trang / `≤5` hình**, chạy **DUY NHẤT 1 lượt Verification Gate** (`0` lệch số text–table–figure, `0` alias collision, `0` ghost baseline, `0` lỗi citation/ẩn danh, 1 lần tái lập bảng chính từ raw predictions — **CẤM** mở phản biện mở rộng scope hay thêm thí nghiệm thứ 6) rồi **ĐÓNG BĂNG & NỘP NGAY `2027-01-04 AoE`**.
