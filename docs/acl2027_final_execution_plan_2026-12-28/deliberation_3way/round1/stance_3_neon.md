**Lập trường Vòng 1 — Neon** *(dựa duy nhất trên [convergence_brief.md](../convergence_brief.md))*

---

## 1. Chẩn đoán vòng lặp (Anti-Loop Diagnosis)

**Có — quy trình đang rơi vào vòng lặp luẩn quẩn điển hình kiểu "vá triệu chứng bằng cách phình phụ lục" (*patch-by-accretion*).** Vòng 2 thêm 11 file (`30 → 36` `.tex`, `6 → 11` hình), nhưng Soundness chỉ nhích `+0.3` (`2.5 → 2.8`), Clarity tụt mạnh `-0.7` (`3.5 → 2.8`), Reproducibility tụt về `2.5`, còn tổng điểm kẹt cứng `2.5/5` (3/3 đồng thuận).

**3 nguyên nhân gốc:**
1. **Xung đột bản sắc (*Two-Headed Paper*):** Bài báo muốn bán `SCOUT` như một *decoding method*, nhưng **mọi kiểm tra mở rộng ở Vòng 2 lại tự bắn thủng luận điểm method**: `List-only` (bỏ toàn bộ khuếch tán sau bước 1) đạt Acc cao hơn (`64.08` vs `63.50`, `68.61` vs `67.84`) và nhanh hơn `~7×`; `Prompt-5` (`2.42/2.36`) vượt `SCOUT` (`1.90/2.26`); `EGI-16` vượt `SCOUT-8` cùng wall-clock (`+0.47/+0.29`); `SCOUT` thua `EGI` trên `63` câu Claude (`-0.41`) và thua `TLC/DAEDAL/EGI` trên QAMPARI-500; self-check tắt `88%/98%` trên `Infinity-Chat`.
2. **Đắp thêm dữ liệu phụ nhưng né 2 tử huyệt cốt lõi:** Vòng 2 không gỡ confound nhân quả trong §4 (`18/19` & `18/18` câu `b≥2` bị ép tiền tố; `hidden` đổi schedule; `rewritten` tái dùng RNG seed; `Step 31→32` lẫn parallel commit) và bỏ sót 2 bug code đã xác minh (`knowledge.py` lỗi `106/3,150` alias; `rank_chunk_size=1` làm `Det` chậm giả tạo `2×`), cùng bất công bằng `Table 1` (`top-p=0.95`, `β` nhìn vào `EGI`, adaptive reuse từ `122` configs).
3. **Suy thoái vệ sinh do vá gấp:** Nhồi lên `25` trang đẻ thêm lỗi tự sát: ghost baselines `M3`/`LFstart2`, mâu thuẫn `3×` độ trễ (`1.37s` vs `4.0–4.1s`), sai toán `Eq. (3)` (đè `Tesla` `7.06% → 0.07%`), trích sai `ICLR 2027 To appear`, lộ ẩn danh `momo4382/QAMPARI`. Khi Clarity = `2.8` và Reproducibility = `2.5`, chạy thêm benchmark không thể kéo điểm qua `3.0`.

---

## 2. Chốt DUY NHẤT 1 Bản sắc & Mục tiêu Nộp

### **CHỌN DỨT KHOÁT: Option A — Mechanistic Analysis-First Paper (nộp đúng hạn `2027-01-04 AoE`, mục tiêu Clear Accept ACL 2027 Main; Findings là sàn an toàn)**

**Vì sao chọn Option A:**
- **Biến các "kết quả âm" từ tử huyệt thành bằng chứng cơ chế:** Dưới khung *Analysis-First*, việc `List-only` giữ `~99%` `#Ans` với tốc độ `~7×` chứng minh *trực tiếp* rằng answer collapse bị khóa chặt tại branch point và bước khuếch tán sau đó gần như vô ích về đa dạng; còn thất bại của can thiệp `pos=1` trên `One example is` (`-0.42`) xác nhận ranh giới nhân quả của `b`.
- **Khả thi tuyệt đối trong `7 ngày` trên `1× B200 + 3090/A4000`:** Toàn bộ 5 thực nghiệm lõi ở Mục 3 chỉ tốn **`~26–37` GPU-giờ** (~2–2.5 ngày chạy máy song song), để lại **4.5 ngày** để *cắt giảm* bài báo từ `25` trang xuống `8` trang sắc gọn và dọn sạch lỗi vệ sinh.
- **Đường ngắn nhất tới Clear Accept (`≥ 3.5–4.0`):** Một bài phân tích cơ chế sắc bén (gỡ sạch confound §4.1–§4.2 + đối chứng AR cặp đôi `Dream-7B vs Qwen2.5-7B` & `LLaDA-8B vs Llama-3-8B` + tái lập sạch trên held-out không thiên vị quốc gia + bài học thực dụng trung thực về `List-only`/`EGI-16`/`Prompt-5`) hoàn toàn đạt chuẩn ACL Main.

**Vì sao bác 2 phương án còn lại:**
- **Bác Option B (Method-First):** Chết về mặt thực nghiệm. `SCOUT-8` đã bị `EGI-16`, `List-only`, và `Prompt-5` đánh bại ngay trên dữ liệu hiện có. Muốn thắng theo Option B phải *phát minh thuật toán mới* (tự định vị `b` không cần oracle + thắng wall-clock Pareto trước `EGI-16` + thắng `AR+SCOUT` trên held-out độc lập) — bất khả thi trong 7 ngày và đi ngược bằng chứng thực nghiệm.
- **Bác Option C (Narrow Findings / Defer Main):** Hai vế đều tệ. (i) ARR **không có kênh nộp riêng Findings**: nếu giữ tâm thế "nộp tạm Findings" mà không gỡ confound §4 và bug code, bài vẫn nhận `2.5` (nguy cơ trượt cả Findings). (ii) Nếu Defer sang chu kỳ sau: **mất trắng hạn commitment ACL 2027 (`2027-03-15 AoE`)**, đồng thời kéo dài 6–8 tuần rất dễ kích hoạt lại vòng lặp vá víu `SCOUT`.

---

## 3. Danh sách Thực nghiệm BẮT BUỘC TỐI THIỂU (5/5 — HARD CAP)

*Tiêu chuẩn tàn nhẫn: bỏ bất kỳ dòng nào dưới đây = chắc chắn Reject; hoàn tất cả 5 dòng = đóng đủ 5 nút thắt của cả 3 biên.*

| # | Thí nghiệm (thiết kế tối giản) | Đóng Kill-Shot nào | Ước tính GPU | Tiêu chí PASS / PIVOT / STOP |
| :-: | :--- | :--- | :--- | :--- |
| **E1** | **Sửa bug & Tái kiểm toán công bằng:** Vá bug alias `knowledge.py` + vá `rank_chunk_size=1` (`b200_arms.py`, `llada_sampler.py`, `model_loader.py`); chạy lại `CoverageQA` (tách riêng `47` overlap vs `48` non-overlap) áp đồng bộ `top-p=0.95` cho mọi baseline (`Det`, `EGI-8/16`, `TLC`, `DAEDAL`, `Prompt-5`, `List-only`, probe `SCOUT` không peek `EGI` chọn `β`) và đo lại wall-clock chuẩn. | **#5** (bug alias `106/3,150`, `Det` chậm giả `2×`, lệch latency `3×`) + **#3** (`top-p=0.95` & `β` bất công bằng). | `3–5h` B200 | **PASS:** `0/3,150` alias collision; latency khớp text–table `≤5%`; `List-only` giữ `≥95%` `#Ans` và nhanh `≥5×`. **PIVOT:** Non-overlap `48` nhỏ → chốt mọi kết luận khái quát vào E4. **STOP:** `List-only` tụt `<80%` `#Ans` → luận điểm khóa collapse sụp. |
| **E2** | **Can thiệp nhân quả §4.2 sạch confound:** Trên LLaDA & Dream (`CoverageQA`), chạy 3 đối chứng tách bạch tại `b`: (a) `hidden` **khóa cứng schedule** mọi vị trí khác; (b) `rewritten` dùng **RNG seed độc lập mới**; (c) giải mã **`k=1` token/bước** song song với parallel commit để tách *thời điểm commit* khỏi *commit nhiều token đồng thời*. | **#4** (§4.2: schedule shift, RNG seed reuse, `Step 31→32` lẫn parallel commit). | `8–12h` B200 | **PASS:** Hiệu ứng timing matched `#Ans`/entropy có 95% CI `>0` sau khóa schedule + fresh RNG + `k=1` (LLaDA `Δ≥+0.20`). **PIVOT:** LLaDA dương mạnh còn Dream `|Δ|<0.08` (CI chứa `0`) → đổi §4.2 thành *đối chiếu kiến trúc* (LLaDA vs Dream). **STOP:** Cả 2 model CI chứa `0` dưới `k=1` → rút bỏ claim timing collapse. |
| **E3** | **Chẩn đoán `b≥2` tự nhiên không ép tiền tố (§4.1):** Tuyển `N=80–100` câu hỏi thực tế **không có cụm mở đầu bắt buộc trong prompt** mà mô hình *tự sinh* tiền tố chung `≥1` token trước khi rẽ nhánh (từ `PopQA`/`QAMPARI` non-floor). So sánh can thiệp tại `b` thực nghiệm (probe) vs `pos=1` vs `pos>b`. | **#4** (§4.1: `18/19` & `18/18` câu `b≥2` bị ép trong prompt) + **#2** (nối `b` với hành vi probe). | `6–8h` B200 | **PASS:** `Branch(b) − Pos1` matched `#Ans` (hoặc entropy) có 95% CI `>0` (`≥+0.20` hoặc `≥+15%` tương đối) trên cả 2 model. **PIVOT:** Chỉ đạt ở tiền tố thực thể đa token → thu hẹp phạm vi về *lexical branch point*. **STOP:** CI chứa `0` trên cả 2 model → bỏ lý thuyết `b` tổng quát, chốt strictly *pos-1 collapse*. |
| **E4** | **Tái lập trên Held-Out sạch, phi-quốc-gia, ngoài vùng sàn:** Xây `N=150–200` câu hỏi đa đáp án từ Wikidata/`PopQA` trên `≥6` miền phi-địa-lý (tác phẩm, hóa học, sinh học, lịch sử, thể thao, khoa học), chỉ lọc theo `Det` Acc `≥30%` (tránh sàn `3.4%` QAMPARI), `0%` trùng `CoverageQA`, **khóa cứng mọi siêu tham số** (zero tuning). Chạy `Det`, `EGI-8/16`, `Prompt-5`, `List-only`, probe cố định. | **#1** (adaptive reuse `122` configs, `91%/83%` thiên vị quốc gia, thất bại QAMPARI/63-Claude). | `6–8h` B200 | **PASS:** `Det` Acc `≥40%`; MDLM vẫn collapse rõ; `List-only` giữ `≥90%` `#Ans` của probe khuếch tán ở tốc độ `≥5×` trên miền phi-quốc-gia. **PIVOT:** `EGI-16`/`Prompt-5` thắng tuyệt đối về `#Ans` tổng → nhấn mạnh đó là ranh giới *probe vs decoder*. **STOP:** Không thấy collapse hoặc `List-only <75%` `#Ans` → hiện tượng là rác `CoverageQA`, **DỪNG NỘP**. |
| **E5** | **Đối chứng Autoregressive (`AR`) cặp đôi:** Chạy `Det`/sampling, `Prompt-5`, và `List-only` (nhánh token đầu + greedy continuation) trên `Llama-3-8B-Instruct` (cặp với LLaDA-8B) và `Qwen2.5-7B-Instruct` (chính là mô hình cha AR của Dream-7B) trên `CoverageQA` sạch + E4. | **#2** ("Tại sao phải dùng diffusion?", thiếu đối chứng `AR + SCOUT`). | `3–4h` B200 (hoặc `3090`) | **PASS:** Định lượng rạch ròi chênh lệch collapse `Dream vs Qwen2.5` & `LLaDA vs Llama-3` và hành vi đặc thù diffusion (unmasking order / post-branch không cứu được collapse). **PIVOT:** Mức collapse ngang AR (`|Δ|<10%`) → đóng khung *khuếch tán song hướng vẫn không thoát bẫy first-token của AR*. |

*(Tổng tải: `26–37` GPU-giờ trên `1× B200` + `3090` song song → xong trong `~2 ngày`, chốt mốc kiểm tra STOP vào `2026-12-31`.)*

---

## 4. Danh sách CẮT BỎ / CẤM LÀM THÊM (HARD KILL LIST — 8 mục)

1. **CẮT KHỎI MAIN & CẤM CHẠY THÊM `Infinity-Chat` + `Eq. (5)` + LLM-judge:** Self-check tắt `88%/98%`, semantic distance n.s. (`-0.003`, `+0.010`), tăng `SVP` thuần do hack `<eos>`. Giữ lại là điểm trừ ròng (*negative equity*). Tối đa nêu 2 câu ở *Limitations*, không chạy thêm 1 phút GPU.
2. **CẮT BỎ `Eq. (3)` (log-odds tuyến tính sai toán) & CẤM "CỨU" `SCOUT` THÀNH SOTA DECODER:** Bỏ hoàn toàn công thức `Eq. (3)` lỗi (đè `Tesla` `7.06% → 0.07%`); **CẤM** chế thêm bộ tự phát hiện `b̂` hay cố tối ưu để thắng Pareto `EGI-16`.
3. **CẮT KHỎI MAIN `QAMPARI-500` bản sàn (`3.4%` Acc) và `63` câu Claude tự sinh:** Thay sạch bằng E4 (phi-quốc-gia, ngoài vùng sàn, chuẩn hóa). Nếu cần minh bạch lịch sử chỉ nén 1 bảng nhỏ ở Appendix.
4. **XÓA SẠCH ghost baselines `M3`/`LFstart2` & loại bảng `122`-config grid / luật chọn `β` nhìn vào `EGI`:** Loại trừ hoàn toàn vết tích của adaptive test-set reuse và lỗi `T4=no` không nguồn gốc.
5. **CẮT / ĐẨY XUỐNG APPENDIX `Fork-First` và các bảng trùng lặp của `controls.tex`/`natural.tex`:** `Fork-First` có CI chứa `0` (`-0.06`, `+0.05`) và là nguyên nhân trực tiếp làm Clarity rơi `-0.7`. Ép bài chính từ `25` trang / `11` hình về **đúng `8` trang / `≤5` hình**.
6. **CẤM THÊM MODEL MDLM THỨ 3 HOẶC TASK MỚI (code, math, multi-turn):** Cặp `LLaDA-8B` (train từ đầu) + `Dream-7B` (khởi tạo từ Qwen2.5) cùng 2 AR control cặp đôi (E5) đã tối ưu cho phân tích cơ chế; mở rộng thêm sẽ tái diễn thảm họa vệ sinh Vòng 2.
7. **CẤM CHẠY LƯỚI SIÊU THAM SỐ PHỤ:** Không quét thêm lưới `temperature`/`top-p`, số bước `T`, hay thiết kế prompt nâng cao hơn `Prompt-5`.
8. **XÓA SẠCH RÁC VỆ SINH & CLAIM QUÁ TẦM:** Xóa `ICLR 2027 To appear` trên `hashemzadeh2026order` & `lin2026repair`; ẩn danh `momo4382/QAMPARI`; cấm claim tính phổ quát cho §4.2 nếu Dream âm tính; bỏ thương hiệu phóng đại "universal decoder" khỏi tiêu đề/abstract.

---

## 5. Hợp đồng Clear Accept & Cổng DỪNG để NỘP (8 tiêu chí nhị phân)

Đạt **8/8 `PASS`** trước `2027-01-04 12:00 AoE` → **KHÓA BẢN THẢO, DỪNG MỌI PHẢN BIỆN MỞ RỘNG, NỘP NGAY ARR**. *(Nếu tại mốc `2026-12-31` cả `G2` và `G4` đều HIT STOP → ngừng nộp kỳ `2027-01-04`, không vá cưỡng bức.)*

| Cổng | Điều kiện PASS (Nhị phân PASS / FAIL) |
| :-: | :--- |
| **G1** | `knowledge.py` đạt `0/3,150` alias collision; `rank_chunk_size=1` đã sửa ở cả 3 file; latency thống nhất 1 nguồn duy nhất (`sai số ≤5%`). |
| **G2** | E2 hoàn tất 3 đối chứng (`schedule-frozen`, `fresh-RNG`, `k=1`) với 95% CI; kết luận §4.2 khớp chính xác dấu thực đo (không khái quát hóa nếu Dream n.s.). |
| **G3** | E3 xác nhận trên `N≥80` câu không ép tiền tố rằng `Branch(b) − Pos1` CI `>0` (hoặc nếu FAIL → đã thu hẹp toàn bộ claim về *first-content-token*). |
| **G4** | E4 (`N≥150`, phi-quốc-gia, `Det` Acc `≥40%`, zero tuning) tái lập `List-only ≥90%` `#Ans` & `≥5×` tốc độ; E5 hoàn tất đủ 2 cặp AR (`Llama-3-8B`, `Qwen2.5-7B`). |
| **G5** | Bảng chính áp đồng bộ `top-p=0.95` cho mọi baseline, có đủ `EGI-16` và `Prompt-5`, `0` luật chọn `β` nhìn `EGI`, công khai `CoverageQA` là tập khám phá. |
| **G6** | Đã gỡ sạch khỏi Main toàn bộ 8 mục Kill List (`Infinity-Chat`, `Eq.(5)`, `Eq.(3)`, `M3`/`LFstart2`, `122`-grid, `QAMPARI-500` sàn, `63`-Claude, `Fork-First`). |
| **G7** | Độ dài bài chính **`≤8` trang** chuẩn ACL, **`≤5` hình** không chồng chữ, Appendix **`≤8` trang** (khôi phục Clarity `≥3.8`). |
| **G8** | Kiểm toán tự động đạt `0` lệch số học text–table–figure, `0` lỗi `To appear`, `0` rò rỉ ẩn danh (`momo4382`), `0` baseline chưa định nghĩa. |

---

## 6. 2 Điểm dự kiến BẤT ĐỒNG nhất với Astra 6.3 & Claude Opus 5.5

1. **Nộp ngay `2027-01-04` đánh ACL Main bằng Option A vs. Defer Main sang chu kỳ ARR sau (Option C):**
   - *Dự kiến phản bác:* Ít nhất 1 biên sẽ lo `7 ngày` quá gấp để xoay trục bản sắc + chạy 5 thí nghiệm mà không đẻ lỗi mới, nên sẽ đẩy sang **Option C (Defer Main hoặc hạ trần Findings)**.
   - *Tranh biện của Neon:* Tổng tải E1–E5 chỉ `26–37` GPU-giờ trên `1× B200` (~2 ngày), còn xoay sang Option A là **cắt giảm 40% văn bản thừa** chứ không phải viết thêm. Defer đồng nghĩa bỏ ACL 2027 (`2027-03-15`) và tạo mảnh đất màu mỡ cho Vòng 3–4 luẩn quẩn; ta đã có **cầu chì STOP ngày `2026-12-31`**, không cần bỏ cuộc sớm.
2. **Cắt trắng `Infinity-Chat` + `Eq. (3)`/`Eq. (5)` & từ bỏ bộ phát hiện `b̂` vs. Cố "vá nhẹ" để giữ độ rộng:**
   - *Dự kiến phản bác:* Một biên có thể tiếc bài toán open-ended (`Infinity-Chat`) hoặc đề xuất thêm bộ phát hiện `b̂` nhẹ bằng entropy để "nối liền mạch Analysis → Method" nhằm tăng Novelty.
   - *Tranh biện của Neon:* Giữ `Infinity-Chat` (self-check tắt `88%/98%`, semantic distance n.s.) là ôm rác tự sát; còn nhồi bộ phát hiện `b̂` trong 7 ngày là **Option B đội lốt Option A**, lập tức mở lại mặt trận Pareto không thể thắng `EGI-16`. Cắt dứt khoát chính là điều kiện cần để nhảy từ `2.5` lên `3.5–4.0`.
