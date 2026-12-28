# OpenFirst — Ghi chú rà soát, hyperparameters và thiết kế thực nghiệm bổ sung

Ngày tạo: 2026-12-26  
Phạm vi: Tổng hợp từ kiểm toán mã nguồn (`experiments/reach_dev/pool/`), phản biện độc lập Codex (`gpt-6.3-astra`), đối chiếu `docs/v3.4.3_sw_vcd_acl2027/` và `results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md`.  
*Ghi chú: Tệp này chỉ lưu ý thiết kế & kiểm toán; không chỉnh sửa mã nguồn hay tệp đã khoá SHA-256.*

---

## 1. Hyperparameters của OpenFirst (đặc biệt `HEAT = 4.0` / $p^{1/4}$)

Tất cả các hằng số trong `experiments/reach_dev/pool/lfcode/openfirst.py` (chọn trên dev, khoá dùng chung cho LLaDA và Dream):

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `HEAT` (`bare`) | `4.0` | Độ phẳng phân phối ô 0: $p^{1/4} = \exp(\log p / 4)$ (nhiệt độ $T=4$, dùng chung nhánh đóng và mở) |
| `POWER` | `2.5` | Trọng số log-odds tự chấm: $\exp(2.5 \cdot s)$ |
| `CAP` | `6.9` | Ngưỡng cắt log-odds mỗi góc hỏi (tương ứng xác suất $0.999$) |
| `MOST` | `16` | Số token ứng viên tối đa ở ô 0 (nhánh `closed`) |
| `OPEN` | `8` | Số token ứng viên giữ lại ở nhánh `open` (và số token hoàn tất thử trước khi phân nhánh) |
| `LENGTH` | `16` | Chiều dài canvas khi hoàn tất thử `finish()` (2 pass greedy) |
| `SHOWN` | `12` | Ngưỡng độ dài cắt để phân nhánh `closed`/`open` (`len(a) < 12`) và giới hạn phần đưa đi chấm |
| `lead` | `16` | Số ô đầu ưu tiên viết lần lượt từ trái sang (`+32`/`-32` logit bias) trước khi trả về LFstart2 |

**Cơ sở chọn `HEAT = 4.0` (`experiments/reach_dev/pool/lfcode/PREREG_FIRST.md`):**
- Trên 170 câu đóng dev (50 CoverageQA dev + 120 `newq2`), ở cùng Recall@8, các số mũ trong $[0,\; 0.4]$ ($T \ge 2.5$) cho Acc lệch tối đa chỉ **1,1 điểm** so với $1/4$; từ $0.6$ trở lên mới kém đi (tới 3 điểm).
- Trên 30 prompt InfChat dev (seed 101, không tự chấm), $T=4$ cho SVP cao hơn $T=1$ (LLaDA: 0,207 vs 0,162, +0,045 [0,023; 0,072]; Dream: 0,214 vs 0,193, +0,021 [−0,003; 0,043]) và lặp từ thấp (0,004 / 0,006).

**Độ nhạy (sensitivity) đã có vs còn thiếu:**
- **Đã có trong B200** (`experiments/reach_dev/pool/lfcode/b200_arms.py`, nhóm F): `of_h2` ($p^{1/2}$), `of_h8` ($p^{1/8}$), `of_p1` ($\beta=1$), `of_p5` ($\beta=5$).
- **Chưa có sensitivity:** `MOST`, `SHOWN = 12`, `lead = 16`, và hai chế độ `always-open` / `always-check` để kiểm tra độ giòn của heuristic phân nhánh.

---

## 2. Các lỗi kỹ thuật & sai lệch code–prose cần lưu ý trước khi chốt số B200

### Cần vá trước khi tổng hợp bảng B200
1. **`experiments/reach_dev/pool/lfcode/b200_report.py`:**
   - Đang `import diff` từ `final_report.py` (tính Equal-Hit theo **tích Descartes giữa mọi cặp seed**, ví dụ 25 cặp cho 5 seed) thay vì ghép đúng cùng câu và cùng seed rồi mới trung bình qua seed như `paper_tables.py` và quy định trong `PREREG_FIRST.md` / `04_PHASE_II_RESEARCH_LOCK.md`.
   - `OPEN = ('svp', 'distinct', 'rep4')` bỏ qua `both_valid` và `distance` (cần báo rõ đóng góp của yield vs khoảng cách ngữ nghĩa có điều kiện).
   - Cần kiểm tra đủ seed trên từng câu trước khi tính hiệu ghép cặp (tránh so sánh `hot*`/temperature sweep 2 seed với `lead`/OpenFirst nhiều seed hơn).
   - Bổ sung xuất: tổng `cost['tokens']` (hook đã ghi nhưng bảng chưa báo), tỷ lệ kích hoạt `hot0..hot3` phân tầng theo độ dài đáp án (vì `Hot.tokens` tắt ngay sau `STOP`, đáp án 1 token làm `hot1..hot3` không kích hoạt), và tỷ lệ phân nhánh `closed`/`open`/`decided` (đặc biệt trên Base models).
2. **`configs/official_baselines_b200.yaml`:**
   - Các arm `m3_rac318` và `lfstart2` thiếu cờ `--rank-pre-top-p` (nên mặc định về post-top-p), khác cấu hình freeze Stage II-E (`STAGE2_FREEZE_AND_PREREG_AMENDMENT.md`). Cần kiểm tra và đồng bộ lại dù có dùng OpenFirst hay không.

### Sai lệch code–prose & chi tiết kỹ thuật phải ghi đúng khi viết bài
- **`nocheck` không phải "không có bảng":** `run_first.py` vẫn gọi `openfirst.Table(check=False, heat=1.)` — vẫn tốn 1 forward lập bảng, vẫn cắt top-16, nhưng chạy trên canvas 62 ô / 31 bước (trong khi `beta0` chạy canvas 46 ô / 23 bước). Vì vậy `beta0 − nocheck` bị nhiễu bởi canvas, số bước và support.
- **`beta0` vẫn chạy toàn bộ self-check:** `power=0.` nhưng `check=True`, nên `beta0` chỉ cô lập tác dụng của trọng số tự chấm (zero-weight self-verification), không loại bỏ chi phí tự chấm.
- **Lịch bước 1 khác nhau giữa LLaDA và Dream:** `src/model_loader.py` cho Dream chạy lịch `[1, 2, ..., 2, 3]` ô/bước (bước 1 chỉ ghi duy nhất ô 0), trong khi LLaDA ghi 2 ô ngay bước 1. Không được mô tả chung "mỗi bước ghi hai ô" cho cả hai mô hình.
- **`keep` trong `openfirst.py` chỉ loại `MASK` và `STOPS`:** không lọc theo role map lexical như RCD, nên dấu câu/khoảng trắng/từ mở đầu chung vẫn có thể lọt vào bảng (tránh gọi là "content tokens" tuyệt đối).
- **Bảo toàn xác suất STOP:** chỉ bảo toàn xác suất STOP tức thời tại ô 0 *so với sampler trên cùng canvas rút ngắn $L'$*, không đảm bảo giống baseline trên canvas gốc $L$ hay phân phối độ dài cuối cùng.
- **`opendet` và `when*` dùng `m_rows * 1e5` qua solver RCD** (và `opendet` dùng post-top-p), khác `torch.topk` của Det gốc khi có hoà điểm.
- **Rủi ro `BaseTable` (`b200_arms.py`):** chuyển 3 prompt tự chấm sang zero-shot plain text (chưa thử trên dev trước khi khoá) và cắt câu trả lời tại dấu `\n` đầu tiên — trên InfChat few-shot, các câu mở có xuống dòng trong 12 token đầu có nguy cơ bị định tuyến nhầm sang nhánh `closed`, hoặc token chứa `\n` cắt ra rỗng thành `"-"`.
- **Chi phí thực & nhãn `look_rows`:** `look_rows` gồm cả forward nhìn ban đầu + completion + tự chấm (nhánh open dùng ~17 hàng dù không tự chấm). Báo cáo đầy đủ rows, forward calls, total input tokens, latency trên cùng phần cứng và VRAM; chấp nhận mô tả *bounded sequence-row budget*, không tuyên bố *matched NFE/canvas*.

---

## 3. Kế hoạch thiết kế thực nghiệm bổ sung sau B200

### Mức P0 (bắt buộc để bảo vệ tính xác nhận & độ tin cậy số liệu)
1. **Kiểm tra độ nhạy loại câu trùng nội dung (không tốn GPU):**
   - Đã xác nhận `newr_092` (vị trí 55/120 trong tập `newq2` chọn cấu hình OpenFirst) trùng nội dung và **18/18 nhóm đáp án** với `covqa_016` trong `test_unseen`.
   - Tính lại các bảng trên CoverageQA test khi loại `covqa_016` (và kiểm tra cả bộ `NEAR`: `covqa_016`, `covqa_018`, `covqa_019`).
2. **Chạy 1 lượt xác nhận độc lập duy nhất trên tập chưa từng mở:**
   - Dùng 63 câu cuối `newq2/newq2.jsonl` + 60 prompt `newopen` (như ghi trong `experiments/reach_dev/pool/README.md`, sau khi rà soát sạch contamination) để giải quyết vấn đề *adaptive reuse* của `test_unseen` qua nhiều thế hệ (`LFstart2` → `open` → `budget` → `HNR` → `OpenFirst`).
3. **Vá `b200_report.py` & ban hành Research Lock v2** (nếu nâng OpenFirst thành phương pháp chính): nêu rõ thay đổi phạm vi so với Phase II (*order-only*), lịch sử mở test, đủ kết quả `short_answer_suite` (guardrail A4) và phân tách riêng từng model / Base vs Instruct.

### Mức P1 (để đứng vững trước câu hỏi của Reviewer 2)
1. **Đối chứng `table-only`:** rút thẳng câu hoàn tất greedy từ `Table` theo phân phối $q$ (không chạy ~184 chuỗi diffusion continuation) để đo đóng góp thực sự của phần giải mã khuếch tán phía sau (so với dự đoán sát từ bảng trong `PREDICT_ABLATION.md`).
2. **Đưa `prior16` và `release1` lên tập đánh giá:** mã đã viết sẵn trong `experiments/reach_dev/pool/lfcode/openfirst_controls_dev.py`:
   - `beta0` vs `prior16` (cùng canvas 46, cô lập sạch tác dụng làm phẳng $p^{1/4}$).
   - `OpenFirst` vs `release1` (cùng bảng & LFstart2, cô lập sạch tác dụng ép thứ tự 16 ô đầu).
3. **Đối chứng `AR + OpenFirst`** (trên `Qwen2.5-7B-Instruct` hoặc `Llama-3.1-8B-Instruct`): áp dụng cùng chiến lược lookahead + self-check + $q$ lên AR để đo cả Acc/Recall@8 lẫn NFE/latency thực tế, trả lời sòng phẳng *"phần nào đặc thù cho dLLM?"*.
4. **Sensitivity bổ sung & benchmark khó hơn:**
   - Kiểm tra độ nhạy cho `HEAT` ($T \in \{1, 2, 4, 8\}$), `POWER` ($\beta \in \{0, 1, 2.5, 5\}$), `SHOWN = 12`, và so `always-open` / `always-check` trên dev.
   - Đánh giá trên câu hỏi nhiều token / có chung tiền tố (vì trên CoverageQA, ~98% cặp nhóm chuẩn có tập token đầu rời nhau sẵn: 98,47% LLaDA, 98,00% Dream).
5. **Kịch bản Base models:** nếu `Dream Base` / `LLaDA Base` sụt mạnh do zero-shot self-check, không chỉnh sửa hậu nghiệm trên test — báo cáo thẳng như điều kiện biên (*scope condition*) rằng tự chấm đòi hỏi năng lực *instruction-following*.

---

## 4. Định hướng điều chỉnh mạch Insight cho paper (nếu giữ OpenFirst làm method chính)

Giữ trục câu chuyện **4 tầng cơ chế nối tiếp** thay vì gò vào ẩn dụ "3 vai của confidence" (tránh đánh tráo nghĩa chữ *role* trong tiêu đề gốc):

1. **Insight 1 — Lọc cục bộ + khoá muộn ô 0 (đặc thù dLLM, giữ Phase I):** LCR → TPP (3,74× / 7,52× replay) và Det đẩy ô 0 xuống bước 31,6–31,9/32 dù 16 mở đầu trên canvas trống đã chứa 4,4 / 5,6 đáp án đúng khác nhau (cùng kiểm chứng `when1..when32` trên B200).
2. **Insight 2 — Trần của *Order-Only* (nối liền M3, LFstart2 và kết quả âm RCD-05):** Chỉ đổi thứ tự cứu được một phần lớn (Dream Det → LFstart2: Acc 51,3 → 62,2; R@8 5,9 → 10,6), nhưng đụng trần vì trên canvas trống $p_0$ đã quá nhọn (chỉ ~1,43 / 1,27 từ mở đầu đúng kỳ vọng trong 8 bản) và phân biệt đúng–sai yếu (67% / 61%), khiến khám phá mù bị kẹt trên đường đánh đổi hiệp phương sai.
3. **Insight 3 — *Front-loaded predictability* & *Verification–Homogenization Tension*:**
   - Bảng ô 0 dự đoán sát kết quả 8 bản nháp trên câu hỏi đóng (`PREDICT_ABLATION.md`: 12/12 ô trong CI 95%, lệch trung bình 2,1 điểm Acc / 0,08 đáp án; nêu rõ confounder ~98% token đầu rời nhau).
   - Tự chấm cứu Acc mạnh (+16,1 / +18,8 vs `beta0`) **nhưng cũng gây áp lực tái đồng nhất hoá** (−0,49 / −0,39 đáp án đúng vs `beta0`). Mức cân bằng phụ thuộc trực tiếp vào AUC tự chấm (Dream 88% giữ được 2,26 vs `nocheck` 2,06; LLaDA 76% triệt tiêu phần vừa mua, 1,90 vs 1,90).
4. **Insight 4 — Tách bạch hai chế độ tác vụ & lợi thế hai chiều của dLLM:**
   - *Closed QA:* lợi thế từ ghi ô 0 sớm + bảng tự chấm.
   - *Open-Ended (InfChat):* tự chấm tắt ở 88% (LLaDA) / 98% (Dream) prompt; lợi thế SVP chủ yếu nhờ giảm bản nháp hỏng (12–14% → 5–6%), cần nhóm C2 tách riêng `lead=16` và $T=4$.
   - *Lợi thế dLLM:* hoàn tất thử 2 pass song song + chấm đồng loạt `LIST` (xuôi/ngược) qua 2 forward hai chiều, và kiểm chứng trước rollout để giữ $K$ bản nháp độc lập.

**Các claim phải tránh nói quá:**
- Không viết "vượt mọi baseline ở mọi chỉ số" (Dream Acc 66,51 < SRD 67,37; LLaDA R@8 − EGI = +0,27 [−1,53; 2,07]; Equal-Hit vs EGI gần 0).
- Không viết "văn bản mở khác nghĩa nhau hơn mọi baseline" (khoảng cách ngữ nghĩa trên các cặp hợp lệ chỉ ngang EGI: −0,005 và +0,016).
- Không viết "ba vai trò tại mọi bước ghi (*every write*)" (tự chấm chỉ ở ô 0, tắt trên đa số prompt mở) hay "Dream kém hoàn toàn do giải mã, không do kiến thức" (khác checkpoint).
