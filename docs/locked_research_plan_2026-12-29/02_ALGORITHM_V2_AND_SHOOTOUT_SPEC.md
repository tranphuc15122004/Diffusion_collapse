# 02 — Đặc Tả Thuật Toán `v2` & Giao Thức Rung-1 Dev Shoot-Out

> **Nguyên tắc khóa (`2–0` Neon × Astra 6.3):**
> 1. **Loại bỏ `UPGRADE-PROBE` pilot-trie** (bị bác bỏ bởi dữ liệu thật: chỉ đạt `18.66% / 20.40%` exact `b` ở luật `first_pos` và `24.13% / 26.12%` ở luật modal sau sửa stop-ID của Dream, cộng mâu thuẫn ngân sách `m=8` khi `K=8`).
> 2. **Không phong quán quân `v2` trên giấy.** Đưa **3 ứng viên sạch** (`OPB-0`, `OPB + Bounded-Gate`, `Deep-2-Fixed`) vào **Rung-1 Dev Shoot-out** ở cùng ngân sách `≤256` sequence evaluations, cùng seed, cùng đo wall-clock `native_batch8` để dữ liệu quyết định dứt điểm.

---

## 1. Giải Phẫu Nguyên Nhân Thất Bại Thực Sự Của `SCOUT v1` Trên QAMPARI

Trước khi thiết kế `v2`, cần xóa bỏ giả định sai ở `experiments.tex:70` (*"The obstacle is locating the branch from imperfect completions"*). Kiểm toán log `ket_qua_1card.tar.gz` trên 201 cặp QAMPARI (402 lô mỗi vế) chứng minh **4 cơ chế lỗi đồng thời**:

| Nhóm QAMPARI (`ket_qua_1card.tar.gz`) | Route `v1` (số lô / tỷ lệ) | Acc `v1` | Acc `Det` | Acc `Prefix` | `#Ans v1` vs `Prefix` | Điểm gãy chính |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **LLaDA `E.early (b=1)`** | `closed` (`253` / `62.9%`) | **27.22%** | 35.18% | 36.22% | `0.73` vs `0.77` | `rank ≥ 5`: `11.5% → 40.2%`; chuỗi `≥5` từ chiếm `26.7%` |
| **LLaDA `E.early (b=1)`** | `open` (`144` / `35.8%`) | **12.76%** | 18.40% | 16.32% | `0.66` vs `0.47` | **Misrouting `35.8%`** (cao hơn cả shared!) → chạy `T=4, β=0` |
| **LLaDA `E.late (b>1)`** | `closed` (`259` / `64.4%`) | **19.50%** | 33.16% | **46.28%** | **`0.47` vs `1.12`** | `rank ≥ 5`: `9.8% → 48.5%`; chuỗi `≥5` từ chiếm `38.8%` |
| **LLaDA `E.late (b>1)`** | `open` (`133` / `33.1%`) | **19.92%** | 30.55% | 36.75% | **`0.82` vs `0.80`** | Không chấm (`open`) lại thắng nhánh có chấm (`closed`) cả Acc & `#Ans`! |
| **Dream `E.early (b=1)`** | `closed` (`345` / `85.8%`) | 42.32% | 32.28% | 47.50% | `1.13` vs `1.14` | `rank ≥ 5`: `10.5% → 34.4%`; chuỗi `≥5` từ chiếm `18.9%` |
| **Dream `E.late (b>1)`** | `closed` (`324` / `80.6%`) | **34.99%** | 46.57% | **60.69%** | `0.90` vs `1.40` | `rank ≥ 5`: `7.0% → 29.4%`; 2-pass Acc chỉ `23.3%` vs `57.4%` |

1. **Hoàn tất 2-pass gãy trên tên dài (~3.2 từ):** trên các gốc do Prefix chọn, bản hoàn thành 2-pass chỉ đúng `10.5% / 23.3%` ở `E.late` (vs `42.8% / 57.4%` full) và `16.0%` trên `LLaDA b=1` (vs `29.0%` full) → kéo theo `33.1–35.8%` (LLaDA) và `13.4–14.2%` (Dream) bị đẩy nhầm sang nhánh `open` (`T=4, β=0`).
2. **Nút cổ chai biểu diễn $L(1)$:** giữ 1 hoàn thành cho mỗi token đầu làm mất `0.266 / 0.396` đáp án trên `E.late Prefix` (`0.617 / 0.905` dưới `hot_j`), trong khi cho 2 chỗ ở top-2 gốc cắt mất mát trên bảng thật `0.273 → 0.061` / `0.381 → 0.091`.
3. **Verbose-Wrapper Amplification dưới `p^{1/4} · exp(2.5 s)`:** trên prompt có đoạn dẫn (vd. `12600__wikidata_simple__train`, LLaDA `b=1`), thực thể đúng ngắn `'Hajjiabad'` (`p=0.590`) được chấm `s=+0.972`, nhưng câu tóm tắt dài ở đuôi (`p=0.038/0.019/0.016`: `'All mentioned villages are located...'`) lại được chấm `s=+1.715..+1.756` (vì đúng nghĩa đoạn dẫn!). Tỷ lệ nhân $e^{2.5 \times 6.9} / e^{-2.5 \times 6.9} \approx 9.6 \times 10^{14}$ không kìm được lệch calibration → đẩy `'Hajjiabad'` từ `59.0% → 5.8%` (`0/8` đúng)!
4. **Đánh đổi tập trung hóa trên CoverageQA:** nâng $\beta: 0 \to 2.5$ làm tăng xác suất trùng lặp $C$ thêm **`+23.31 / +15.57 pp`** trên giao chung.

---

## 2. Kiểm Toán 6 Lỗi Cần Vá Của `branch_core.py` (`Deep-2`)

Bản nháp [`docs/acl2027_theme_review_2026-12-29/branch_core.py`](../acl2027_theme_review_2026-12-29/branch_core.py) có 3 ý tưởng tốt đáng giữ (*mở sâu top-2 gốc*, *chia xác suất trong gốc trước khi chấm*, *tách `B → C → D` để ablate*), nhưng có **6 lỗi kỹ thuật bắt buộc sửa** trước khi đem chạy GPU:

1. **Thiên lệch `build()` (`L94`) × `ready()` (`L37-42`):** chỉ mở sâu `i < 2`, còn `6/8` gốc (`i=2..7`) giữ nguyên 2-pass lỗi (`len==12`) → vừa làm `ready()` thất bại oan, vừa tạo bias cực lớn khi chấm 2 gốc sạch cạnh 6 gốc nát.
2. **Giữ nguyên `exp(2.5 s)` (`L103, L109`) & 3-prompt `judge()` của `v1`:** kế thừa nguyên vẹn lỗi *Verbose-Wrapper Amplification* và `+23.3 / +15.6 pp` collision.
3. **`merit = reach**2 * 2*a*c` (`L73`) bị suy giảm hàm mũ theo độ sâu:** dễ chọn nhầm nhiễu nhỏ ở `j=2` và bỏ sót ngã rẽ thật ở `j ∈ {4, 5, 6}` (bỏ qua nhánh thứ 3 và tính đúng của cây con).
4. **Tương thích `sole root` bị gãy với `openfirst.py:36-38`:** `openfirst.py` xóa danh sách khi `< 2` gốc, trong khi `Deep-2` cần giữ 1 gốc duy nhất để tiếp tục dò nhánh phía sau.
5. **Wall-clock thực tế tệ hơn `v1`:** `22` lời gọi tuần tự `batch=1` trong `expand()` trên B200 (memory-bandwidth bound ở batch nhỏ) + judge chưa pad sẽ **chậm hơn mức `4.1s/4.0s` của `v1`** dù chỉ đếm `61` sequence evaluations.
6. **Chưa có diffusion continuation scheduler thực thi khóa nhiều token:** `draw()` mới trả tuple tiền tố, chưa xử lý giữ không ghi đè, điều chỉnh số vị trí commit mỗi bước, giữ stop ngay, và dịch logits của Dream.

---

## 3. Ba Ứng Viên `v2` Sạch Đưa Vào Rung-1 Dev Shoot-Out

Mọi ứng viên chia sẻ **1 quy tắc nền thống nhất**: bảo toàn xác suất dừng ngay (*immediate stop*) của host, giữ `T=0.6`, `top-p=0.95` cho phần sinh tiếp, **tổng ngân sách không vượt `B = 256` sequence evaluations** (8 drafts), và đo trực tiếp **wall-clock trên B200 ở `native_batch8`**.

### Ứng viên 1 — `OPB-0` (*Online Prefix-First Branch Exploration*, `0` extra NFE, không verifier)
*Triết lý: hiện thực hóa trực tiếp cả hai trụ Where + When trong một lượt giải mã duy nhất, nhanh ngang `Prefix`/`TLC`, không có bảng tentative nên không vướng nghịch lý `list-only ≈ full` và không giới hạn `h=2` lá.*

1. **Cửa sổ tiền tố chống nén ngược (`j = 1..L_p`, khóa $L_p = 12$):** khi nhánh chưa được kích hoạt, chỉ cho phép commit vị trí tiền tố trái nhất `i` (hạ ưu tiên `-inf` mọi vị trí `j > i` và `<EOS>`). *(Kiểm tra lịch commit thật để bảo đảm không commit song song token hậu cảnh ở cùng bước như `lead` cũ!)*
2. **Kích hoạt nhánh trực tuyến (`Online Branch Trigger`):** tại vị trí `i` (đã điều kiện hóa trên tiền tố thực $x_{<i}$!), tính phân phối $p_i = \text{softmax}(z_i)$ trên token không phải `MASK`/stop (sử dụng đúng stop-ID theo từng model!). Vị trí `i` là điểm phân nhánh trực tuyến $\hat{b}_{\text{online}}$ nếu là vị trí **đầu tiên** có `≥ 2` token non-stop trong nucleus `0.95` và thỏa ngưỡng bất định $H(p_i^{\text{non-stop}}) \ge \tau_H$ (hoặc $p_{\max, i} \le \tau_p$; chỉ `1` tham số khóa trên Dev, tối đa quét tới `i = 6`).
3. **Mở rộng có bảo vệ đuôi (*Tail-Guarded Broadening*):** chỉ tại duy nhất bước $\hat{b}_{\text{online}}$, lấy mẫu với $T_b = 4$ (so với $T_b = 2$ trên Dev) trên tập ứng viên $V_{\text{guard}}$ gồm tối đa $k_b \le 8$ token non-stop trong nucleus `0.95` thỏa **ngưỡng chặn đuôi tương đối** $p_v \ge \rho \cdot p_{\max}$ (khóa $\rho = 0.05$ trên Dev để chặn rác đuôi `p ≈ 0.002–0.02` kiểu `"All"`, `"The"`).
4. **Hoàn tất:** sau khi commit $\hat{b}_{\text{online}}$, giải phóng lịch về confidence-order mặc định của host (`T=0.6`, `top-p=0.95`). *(Nếu quét hết `i=1..6` không vị trí nào vượt ngưỡng → hoàn thành như `Prefix T=0.6` bình thường và log `triggered=False`.)*

### Ứng viên 2 — `OPB + Bounded-Gate` (*Online Branch + Cổng Lọc Có Chặn tại $\hat{b}_{\text{online}}$*)
*Triết lý: giữ nguyên đường tìm $\hat{b}_{\text{online}}$ và chặn nén ngược của `OPB-0`, nhưng khi các bản nháp chia sẻ cùng tiền tố đến $\hat{b}_{\text{online}}$, thay mở rộng mù bằng bước kiểm tra có chặn.*
- Lấy tập ứng viên $V_{\text{guard}}$ tại $\hat{b}_{\text{online}}$ (tối đa 8 token), hoàn tất ngắn **theo batch** (tuần tự tới độ dài `6` rồi 1 pass đuôi đến `16`), chấm log-odds $s_v \in [-6.9, 6.9]$ và tái trọng số bằng **Bounded Gate** (giới hạn tỷ lệ nhân tối đa `10×` thay cho $9.6\times 10^{14}$ của `exp(2.5 s)`):
  $$q_v \;\propto\; p_v^{1/T_b}\cdot \Big[0.1 + 0.9\,\sigma(s_v)\Big]$$
  *(lưu ý: không gọi đây là "calibrated Bayes gate" nếu chưa kiểm định calibration trên Dev; chỉ bổ sung 2 tham số $(\tau, T_{\text{cal}})$ nếu thực sự cần và khớp bằng NLL trên `≤50` câu Dev).*
- Nếu tỷ lệ hoàn thành dừng trong 12 token `< 50%` → **fallback về `Prefix T=0.6`** (KHÔNG fallback về `T=4, β=0` gây rớt Acc như `v1`!).

### Ứng viên 3 — `Deep-2-Fixed` (*Bản vá sạch của `branch_core.py` + Bounded Gate*)
*Triết lý: giải quyết trực tiếp nút cổ chai biểu diễn $L(1)$ mà không cần một vị trí phân nhánh toàn cục duy nhất.*
- **Vá đủ 6 lỗi của `branch_core.py`:**
  1. **Batched expansion:** mở sâu tuần tự theo batch (`2..6` + 1 pass đuôi đến `16`) cho **toàn bộ ứng viên gốc (tối đa 8 gốc, `~6` batched forward calls thay vì `22` serial calls)** để loại bỏ thiên vị `0..1` vs `2..7` và làm sạch kiểm tra `ready()`.
  2. **Mở nhánh trên top-2 gốc (`≤ 10` lá):** chia đều xác suất gốc trước khi chấm (theo `branch_core.py`), so sánh 2 quy tắc chọn điểm rẽ `j` ở nhánh ablation `E`: **(i) `reach^2 · 2ac`** (gốc) vs **(ii) `reach · H_nonstop(j)`** (không bình phương) vs **(iii) vị trí hợp lệ đầu tiên**.
  3. **Bounded Gate thay `exp(2.5 s)`:** áp dụng $q_\ell \propto p(r)^{1/4}\,\rho_{\ell \mid r}\,[0.1 + 0.9\,\sigma(s_\ell)]$.
  4. **Fallback an toàn:** nếu `not ready()`, quay về `Prefix T=0.6` thay vì `T=4, β=0`.
  5. **Sửa `sole root` trong adapter `openfirst.py`:** giữ gốc duy nhất để tiếp tục dò nhánh `2..6`.
  6. **Scheduler khóa tiền tố tới `j`:** đánh dấu cố định toàn bộ `prefix[:len]`, trừ đúng số ô đã cố định khỏi số bước/vị trí cần ghi, xử lý chuẩn dịch logits Dream và không lộ đuôi tạm.

---

## 4. Ma Trận Rung-1 Dev Shoot-Out & Quy Tắc Chọn Quán Quân (Khóa Trước)

**Tập Dev cho Rung 1:** `CoverageQA-Dev (50 câu)` + **`40–60` cặp QAMPARI đã xem** (engineering dev, khóa danh sách trước khi chạy; **tuyệt đối không dùng làm tập xác nhận cuối!**). Chạy đồng thời trên `LLaDA-8B-Instruct` và `Dream-v0-Instruct-7B`, `2` seeds, đồng nhất `top-p=0.95`, `K=8`, ngân sách tối đa `256` seq evals.

| Arm | Thiết kế | Câu hỏi phân xử bắt buộc |
| :--- | :--- | :--- |
| **`Det`, `Prefix (T=0.6)`, `EGI`** | 3 chuẩn nền | Đường cơ sở bắt buộc (đặc biệt `Prefix` trên `E.late` và `EGI` trên `CoverageQA`) |
| **`SCOUT v1` + `List-only`** | Bản 29/12 đóng băng | Mốc hồi quy câu ngắn và kiểm tra tốc độ/chính xác của trả trực tiếp |
| **`A`** (`Deep-2-Fixed` shallow 8 roots) | 8 gốc, 2-pass, Bounded Gate | Giá phải trả khi giảm `16 → 8` gốc và tác động riêng của Bounded Gate |
| **`B`** (`Deep-2-Fixed` deep, 1 leaf) | Mở sâu batched, 1 lá/gốc | **`B − A`:** lỗi hoàn tất 2-pass có phải nút cổ chai chính? |
| **`C`** (`Deep-2-Fixed` deep, 2 leaves, commit pos-1) | Mở sâu, 2 lá top-2, chỉ khóa token 1 | **`C − B`:** giữ 2 nhánh có thật sự tăng số nhóm đúng hợp lệ trong danh sách? |
| **`D`** (`Deep-2-Fixed` deep, 2 leaves, commit tới `j`) | Như `C`, nhưng khóa tiền tố tới `j` | **`D − C`:** cho phần còn lại thấy nhánh đã chọn có tăng độ phủ thực tế? *(+ chạy thêm `β=0`, `β=2.5`, và `direct-return` trên đúng bảng `D`)* |
| **`E`** (`Deep-2-Fixed` đổi quy tắc `j`) | Như `D`, đổi `j` sang `first eligible` & `reach·H` | Quy tắc chọn `j` nào thắng thực tế mà không cần giả định phức tạp? |
| **`O` (`OPB-0`)** | Online Prefix-First, tail-guard $\rho$, `0` verifier | **Phương án nhanh/gọn nhất không verifier có đánh bại `Prefix` và bám sát `D`?** |
| **`O+G` (`OPB + Bounded-Gate`)** | `OPB-0` + Bounded Gate tại $\hat{b}_{\text{online}}$ | Thêm cổng lọc nhẹ tại đúng $\hat{b}_{\text{online}}$ có giữ được cả Acc lẫn `#Ans`? |
| **`Oracle-b`** *(chẩn đoán)* | `Prefix` + mở rộng tại $b$ vàng | Biên trên chẩn đoán (*cấm báo như phương pháp triển khai*) |

### Quy tắc chọn quán quân khóa cứng sau Rung 1 (Cấm mở vòng lặp tune mới!)
1. **Lọc điều kiện sống còn trên cả 2 model:** trên `E.late` Dev so với `Prefix`, phải đạt `ΔU ≥ +0.10`, `ΔAcc ≥ −3.0 pp`, `partner (b=1)` `ΔAcc ≥ −3.0 pp`, `CoverageQA-Dev` không tụt `> 2.0 pp` Acc so với `v1` và giữ `ΔC` giảm mạnh so với `Det`, tổng chi phí `≤ 256` seq evals.
2. **Nguyên tắc Tối giản & Tốc độ (Tie-Breaker `2–0`):**
   - Nếu **`O` (`OPB-0`, 0 verifier)** đạt cổng trên VÀ nằm trong **`0.03` matched answers** và **`1–2 pp` Acc** của `D` / `O+G` → **CHỌN `O` (`OPB-0`)** (vì nhanh hơn `>2×`, khớp tuyệt đối cả 2 trụ cơ chế, không mắc nghịch lý `list-only`).
   - Ngược lại, chọn **đúng 1 quán quân** giữa `O+G` và `D` (hoặc `E`) có hiệu suất cao nhất theo tiêu chí `(ΔU, ΔAcc, latency)`.
3. **Kỷ luật gán công cơ chế:**
   - Nếu `B − A` giải thích hầu hết mức tăng còn `C − B < +0.10` nhóm đúng/bảng hoặc `D − C < +0.05` → **cắt ngay claim branching**, chỉ giữ claim *completion fidelity*.
   - Nếu **không arm nào qua cổng** trên cả 2 model → **ABORT nhánh `v2` ngay sau Rung 1**, tiết kiệm toàn bộ GPU Rung 2 để xác nhận vững chắc bài **Mechanistic Analysis `4.0/5`**!
4. **Hành động với `List-only ≈ Full`:** nếu quán quân là `D`/`O+G` (có bảng ứng viên), đo tường minh tốc độ & chất lượng `direct-return` trên cả CoverageQA và QAMPARI, nâng thành phát hiện chính ở §5 (trả trực tiếp đủ cho câu 1–2 token; full continuation chỉ cần khi thực thể dài hoặc bỏ kiểm tra).
