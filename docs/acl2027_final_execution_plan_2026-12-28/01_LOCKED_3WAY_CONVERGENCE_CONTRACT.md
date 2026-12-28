# Hợp Đồng Khóa Cứng 3 Bên — Chấm Dứt Vòng Lặp Phản Biện (`Astra 6.3` × `Claude Opus 5.5` × `Neon`)

> **Ngày chốt:** `2026-12-28` · **Số vòng trao đổi:** 2 vòng (Lập trường độc lập → Tranh biện chéo & Phiếu chốt cuối) · **Trạng thái:** `6/6` tác vụ `exit 0` (100% model thật: `gpt-6.3-astra`, `claude-opus-5-5-medium`, `gemini-4-neon-xhigh`, không fallback).

---

## 1. Chẩn đoán thẳng thắn: Có đang luẩn quẩn không?

**CÓ — Đồng thuận `3–0`.** Vòng 2 thêm `11` file (`30 → 36` `.tex`, `6 → 11` hình), nhưng:
- **Overall ARR đứng yên `2.5/5`** (`3/3`), **Clarity tụt `−0.7`** (`3.5 → 2.8`), **Reproducibility đứng yên `2.5`**, **Confidence phản đối tăng** (`4.0 → 4.3`).
- **3 nguyên nhân gốc:**
  1. **Bản sắc mâu thuẫn (*Two-Headed Paper*):** Muốn bán `SCOUT` như decoding method, nhưng mọi thí nghiệm mở rộng lại phản chứng `SCOUT` (`List-only` nhanh `~7×` và Acc cao hơn; `Prompt-5` `2.42/2.36 > 1.90/2.26`; `EGI-16 > SCOUT-8` `+0.47/+0.29`; `63-Claude` `-0.41`; `QAMPARI-500` thua `TLC/DAEDAL/EGI`).
  2. **Vá phản biện bằng cách đắp phụ lục (*patch-by-accretion*):** Nhồi thêm control phụ nhưng né 2 bug code (`knowledge.py` `106/3,150` alias, `rank_chunk_size=1`) và confound nhân quả §4 (`18/19` & `18/18` ép prefix, `hidden` đổi schedule, `rewritten` tái dùng RNG, `31→32` lẫn parallel commit).
  3. **Tự tạo thêm lỗi vệ sinh khi vá gấp:** ghost baselines `M3`/`LFstart2`, mâu thuẫn độ trễ `3×` (`1.37s` vs `4.1/4.0s`), claim Bayes sai cho `Eq. (3)`, trích `ICLR 2027 To appear`, nghi vấn ẩn danh `momo4382/QAMPARI`.

---

## 2. Bảng Bỏ Phiếu Chốt 3 Bên (`3–0` Unanimous vs `2–1` Majority)

| Hạng mục quyết định | `Astra 6.3` | `Claude Opus 5.5` | `Neon` | **Kết quả** |
| :--- | :--- | :--- | :--- | :---: |
| **Bản sắc bài báo** | **Option A** (Mechanistic Analysis-First; `SCOUT` = probe) | **Option A** | **Option A** | **3–0** ✅ |
| **Lịch nộp** | **ARR `2027-01-04 AoE`** (chọn Main) | **ARR `2027-01-04 AoE`** (Main, Findings là sàn) | **ARR `2027-01-04 AoE`** | **3–0** ✅ |
| **Kỳ vọng điểm thực tế** | **ARR `3.0–3.5`** *(Findings khả thi, Main có cơ hội; bác `≥3.8–4.0`)* | **ARR `3.0–3.5`** *(Findings chắc, Main có cơ hội)* | **ARR `3.0–3.5`** *(rút `≥3.8–4.0`)* | **3–0** ✅ |
| **Xử lý `Eq. (3)`** | Giữ heuristic đúng code, **xóa claim Bayes** | Giữ heuristic đúng code, **xóa claim Bayes** *(nhượng Astra)* | Giữ heuristic đúng code, **xóa claim Bayes** *(nhượng Astra)* | **3–0** ✅ |
| **Trình bày kết quả âm** | **`EGI-16`/`Prompt-5`/`List-only` Main Table** + `63-Claude`/`QAMPARI-500` **1 dòng số liệu Main Text** | Giống Astra | Giống Astra *(nhượng Astra/Claude)* | **3–0** ✅ |
| **Chạy đối chứng `AR`** | **CHẠY** (`1` model `Qwen2.5-7B-Inst`, `≤4h`, cấm `AR+SCOUT`) *(nhượng Claude)* | **CHẠY** (`1` model `Qwen2.5-7B-Inst`, `≤4h 3090`, cấm `AR+SCOUT`) | **CHẠY** (`2` model `Qwen2.5-7B` + `Llama-3-8B`, `3–4h 3090`, cấm `AR+SCOUT`) | **3–0 chạy** · **2–1: `1` model** |
| **Quy mô tập prefix-free `#3`** | **`40` câu có sẵn** (kiểm tay 100%, không gọi independent held-out) | **`N=80` từ pool có sẵn** (sàn `≥40`/tokenizer, kiểm tay 20) | **`N=80–100` từ `PopQA`/`QAMPARI` non-floor** (kiểm tay 100%, `0` LLM-gen) | **3–0 bác `150–200` mới** · **Chốt `40 → tối đa 80` từ pool có sẵn** |
| **Tuning `β` / `top-p`** | **Cấm tuning `β`**; giữ cố định + `top-p=0.95` đồng loạt | **Cấm tuning `β`** *(nhượng Neon)*; giữ cố định + `top-p=0.95` đồng loạt | Giữ `top-p=0.95` đồng loạt *(nhắc không peek `EGI`)* | **3–0 cấm sweep mới** |
| **Stop-Loop Rule** | Đúng 1 Verification Gate, cấm Vòng 3 mở rộng | Đúng 1 Verification Gate, cấm Vòng 3 mở rộng | Đúng 1 Verification Gate, cấm Vòng 3 mở rộng | **3–0** ✅ |

---

## 3. Bản Sắc Bài Báo & Kỳ Vọng Đã Khóa

> **Bản sắc (1 câu):** *"First Token, Last Choice?"* là bài báo **phân tích cơ chế (*Mechanistic Analysis-First*)** định vị *vị trí* và *thời điểm* token commitment làm thu hẹp tập đáp án đúng trong masked diffusion LMs trên short-QA, đối chiếu với AR (`Qwen2.5-7B`), và dùng `List-only` / `SCOUT` như **operational probe** để đo hệ quả thực dụng trước `EGI-16` và `Prompt-5` (KHÔNG phải universal decoder / SOTA).

- **Kỳ vọng thực tế cho `2027-01-04 AoE`:** **`ARR 3.0–3.5`** — *Findings khả thi cao / chắc tay, Main có cơ hội.* Bỏ áp lực hứa "Clear Accept `≥4.0`" trong 7 ngày vì chính mục tiêu ảo đó kích hoạt vòng lặp phình phụ lục.

---

## 4. Hợp Đồng Tối Giản: Tiền Điều Kiện + `5/5` Thực Nghiệm (HARD CAP)

### Tiền điều kiện `#0` — Sửa Bug & Vệ sinh (`0` thí nghiệm mới | `4–6h B200` rerun | xong `29/12`)
1. Vá alias round-trip `src/metrics/knowledge.py` đạt **`3,150/3,150`**.
2. Gỡ ép `rank_chunk_size=1` ở `b200_arms.py:120-121`, `llada_sampler.py:640`, `model_loader.py:611`; đo lại latency **một nguồn duy nhất** (dứt điểm lệch `1.37s` vs `4.1/4.0s`).
3. Xóa sạch ghost baselines `M3`/`LFstart2`; xóa claim Bayes của `Eq. (3)` (giữ nguyên công thức heuristic khớp code); sửa `ICLR 2027 To appear` → arXiv 2026; kiểm tra/ẩn danh `momo4382/QAMPARI`; bổ sung `EGI 0.849` còn thiếu trong tóm tắt QAMPARI.
4. *(Cầu chì sớm)*: nếu sửa alias làm đảo chiều toàn bộ kết luận §4 trên `CoverageQA` → hạ kỳ vọng về Findings và viết lại đúng dấu thực đo.

### Danh sách `5/5` Thực Nghiệm Chốt Cuối (CẤM THÊM `#6`!)

*Mọi kiểm định khóa trước: `K=8`, paired bootstrap theo question, `95% CI`, Holm correction. Định nghĩa `D(j)`: chênh lệch `#Ans` giữa các trajectory lấy token độc lập vs dùng chung token tại vị trí `j` (cùng marginal).*

| # | Thực nghiệm | GPU dự toán | Tiêu chí PASS / PIVOT / STOP (khóa cứng) |
| :-: | :--- | :---: | :--- |
| **#1** | **Controlled First-Token (`CoverageQA` sạch, `b=1`):** So `D(1) − D(2)` trên LLaDA & Dream, matched schedule + RNG. | `6–10h` B200 | **PASS:** `Δ ≥ 0.10`, CI dưới `>0` (2 model). **PIVOT:** 1 model đạt → thu hẹp về model đó. **STOP:** cả 2 chứa `0` → xóa claim first-token đặc biệt. |
| **#2** | **Clean Timing (§4.2):** Thay đổi visibility tại bước `1/16/31`; `hidden` **khóa schedule**, `rewritten` **fresh RNG `≥3` seeds**, thêm arm **`k=1` token/bước** tách parallel commit `31→32`. | `10–14h` B200 | **PASS:** `D_early − D_late ≥ 0.10`, CI dưới `>0`, cùng dấu 2 model. **PIVOT:** chỉ 1 model đạt (vd LLaDA) → đổi thành đối chiếu kiến trúc. **STOP:** cả 2 chứa `0` dưới `k=1` → xóa timing khỏi đóng góp chính. |
| **#3** | **Prefix-Free Natural Branch (pool có sẵn, `0` LLM-gen):** **`40` câu** khóa & kiểm tay 100% *(chỉ mở lên `80` từ `PopQA`/`QAMPARI` non-floor nếu xong audit trước hết ngày `29/12` — **cấm** gọi independent held-out nếu tái dùng tập cũ; ghi đúng `robustness check`)*. | `3–8h` B200 | **PASS:** tái lập hiệu ứng `b=1` của `#1` và `b≥2` có `D(b) − D(1) > 0` (hoặc `≥70%` first-content-token). **PIVOT:** chỉ giữ claim `pos-1`, bỏ general `b`. **STOP Main:** không tái lập `b=1` trên cả 2 model. |
| **#4** | **AR Contextual Baseline (không gate cứng!):** **`Qwen2.5-7B-Instruct`** *(2–1 đa số; tùy chọn thêm `Llama-3-8B-Instruct` nếu dư giờ trên 3090)* chạy `Det`, sampling, `List-only`-style trên `CoverageQA` sạch + `#3`. **CẤM `AR+SCOUT`.** | `≤4h` **3090/A4000** (`0h` B200) | **PASS:** có số đối chiếu AR vs Dream (chiều nào cũng là finding hợp lệ). **Cắt tự động** nếu `31/12` chưa xong. |
| **#5** | **Fair Comparison Table (gộp chạy lại với `#0`):** `top-p=0.95` đồng bộ cho mọi sampling baseline, **`β` cố định (zero retuning)**, đặt **`EGI-16`, `Prompt-5`, `List-only`, `SCOUT`** vào bảng chính (`CoverageQA` tách `47`/`48` overlap). | `4–6h` B200 | **PASS:** bảng công bằng & text ghi thẳng `SCOUT` không thắng `EGI-16`/`Prompt-5`. **STOP** mọi cố gắng chỉnh tham số đảo hạng. |

**Tổng ngân sách thực tế:** **`23–38h` B200** + **`≤4h` RTX 3090** (chạy song song 2 máy → hoàn tất trước **`2027-01-01`**).

---

## 5. Danh Sách ĐỎ — CẮT BỎ & CẤM LÀM THÊM (Hard Kill List)

- ❌ **Cấm** claim `SCOUT` là *SOTA / universal decoder / Pareto-dominant / diffusion-exclusive*.
- ❌ **Cấm** xây mới `150–200` câu held-out kiểm tay hoặc sinh held-out mới bằng LLM.
- ❌ **Cấm** chạy thêm `Infinity-Chat` / `SVP` / self-check / `LLM-judge` / `Eq. (5)` *(gỡ khỏi Main; chỉ nhắc tối đa 1–2 câu `6/50`, `1/50` ở Limitations)*.
- ❌ **Cấm** phát triển bộ tự phát hiện `b̂`, chạy `AR+SCOUT`, `EGI-32/64`, thêm MDLM thứ 3 hoặc block-diffusion (`SDAR`/`LLaDA2.0`).
- ❌ **Cấm** đổi `Eq. (3)` sang `σ(s(v))`, cấm mọi sweep `β` / `T` / `top-p` / cấu hình thứ `123`.
- ❌ **Cấm** giữ `Fork-First`, `Replay` variants và `122`-config grid trong Main; xóa hẳn `M3`/`LFstart2`.
- ❌ **Cấm** để lộ kết quả âm kiểu che giấu: `63-Claude` và `QAMPARI-500` **bắt buộc** nêu gọn 1 dòng số liệu ở Main (§Limitations), bảng chi tiết để Appendix.
- ❌ **Cấm** vượt **`8` trang Main / `≤5` hình** — cắt giảm chứ không phình!

---

## 6. Lịch Cứng & Quy Tắc Chống Luẩn Quẩn (`Stop-Loop Rule`)

| Ngày | Việc khóa cứng |
| :--- | :--- |
| **`28–29/12`** | Hoàn tất `#0` (bugfix + latency + refs + ẩn danh) & khóa hash danh sách câu `#3`. |
| **`30–31/12`** | Chạy `#1`, `#2`, `#3`, `#5` trên B200 + `#4` trên `3090`. **`31/12 18:00`: Checkpoint STOP.** |
| **`01–02/01`** | Khóa số liệu, viết lại Main **≤8 trang / ≤5 hình** theo đúng nhánh PASS/PIVOT/STOP. **Đóng băng scope!** |
| **`03/01`** | **DUY NHẤT 1 lượt Verification Gate** (xem checklist dưới). Phát hiện lỗi → sửa chữ/số, **CẤM thêm thí nghiệm**. |
| **`04/01 AoE`** | **NỘP ARR** (mục tiêu trước `18:00 AoE`). **Không có Vòng 3!** |

**Checklist 1 lượt Verification Gate (Ngày `03/01`):**
- [ ] `0/3,150` alias collision; `rank_chunk_size=1` đã xử lý; latency thống nhất một nguồn (`≤5%`).
- [ ] `Eq. (3)` khớp đúng code (không còn claim Bayes); `0` ghost baseline (`M3`/`LFstart2`).
- [ ] Kết luận §4.1–§4.2 khớp chính xác dấu CI thực đo của `#1/#2/#3` (không giữ claim đã FAIL).
- [ ] Main Table có `top-p=0.95` đồng bộ + `EGI-16`, `Prompt-5`, `List-only`; `63-Claude` & `QAMPARI-500` nêu rõ trong §Limitations.
- [ ] `0` lệch số học text–table–figure; `0` lỗi `ICLR 2027 To appear`; `0` rò rỉ ẩn danh (`momo4382`).
- [ ] Tái lập bảng chính từ raw predictions thành công; Main `≤8` trang, `≤5` hình, 1 người đọc nguội tóm đúng luận điểm trong `≤2` câu.

---

## 7. Toàn Văn 6 Phiên Trao Đổi (Minh Bạch Đầy Đủ)

- **Vòng 1 (Lập trường độc lập):** [`Astra`](./deliberation_3way/round1/stance_1_astra.md) · [`Claude`](./deliberation_3way/round1/stance_2_claude.md) · [`Neon`](./deliberation_3way/round1/stance_3_neon.md)
- **Vòng 2 (Tranh biện chéo & Phiếu chốt cuối):** [`Astra`](./deliberation_3way/round2/vote_1_astra.md) · [`Claude`](./deliberation_3way/round2/vote_2_claude.md) · [`Neon`](./deliberation_3way/round2/vote_3_neon.md)
- **Hồ sơ đầu vào chung:** [`convergence_brief.md`](./deliberation_3way/convergence_brief.md)
