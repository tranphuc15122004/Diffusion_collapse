# 13 · Tổng hợp thực nghiệm & insight từ nhánh `BienKieu1411` (`LLaDA / CoverageQA DEV`)

> **Ngày tổng hợp:** 21/12/2026 · **Nguồn commit:** [`ba72c20`](../../experiments/reach_dev/README.md) (`260` files, `+15,943` dòng) và [`0b4e5c7`](../../experiments/reach_dev/ALL_RUNS.md) (`172` files, `+29,612 / -2` dòng), đều do `BienKieu1411` thực hiện ngày 20/12/2026.  
> **Trạng thái phạm vi:** **EXPLORATORY / DEV-ONLY (`LLaDA-8B-Instruct` + `CoverageQA`).** Không thay thế [`04_PHASE_II_RESEARCH_LOCK.md`](04_PHASE_II_RESEARCH_LOCK.md) hay trạng thái khóa `M3 RAC(3,18)` / `official_baselines_b200`. Tài liệu bổ trợ trực tiếp cho [`11_METHOD_EVOLUTION_MEGA_SYNTHESIS.md`](11_METHOD_EVOLUTION_MEGA_SYNTHESIS.md) và [`12_MATHEMATICAL_AUDIT_AND_ASSUMPTIONS_POSTMORTEM.md`](12_MATHEMATICAL_AUDIT_AND_ASSUMPTIONS_POSTMORTEM.md).  
> **Quy ước kiểm chứng:** Mọi số liệu, cỡ mẫu, CI và bảng bên dưới được truy xuất trực tiếp từ các bảng CSV và báo cáo trong `../../experiments/reach_dev/`.

---

## 1. Tóm tắt điều hành (Executive Summary)

**Kết luận trung tâm:** Trong toàn bộ nhánh tìm kiếm của `BienKieu1411`, **chưa có phương pháp nào đủ bằng chứng để khẳng định vượt đồng thời cả 3 tiêu chí (`A3`, `Recall@8 > TLC10`, `ΔEH > EGI`) trên dữ liệu chưa dùng để thiết kế.**

- **Quy mô thực nghiệm đã pull về repo:**
  - [`all_arms_dev_touched.csv`](../../experiments/reach_dev/results_tables/all_arms_dev_touched.csv): **412 nhánh sinh thật**, **20.191 ô** (`1` ô = `1` prompt × `1` seed × `8` draws) trên **30 câu `CoverageQA` `dev_touched`**. Phân bố số seed: `286` nhánh `1` seed (chủ yếu `404` sàng lọc), `35` nhánh `2` seed, `72` nhánh `3` seed, `6` nhánh `4` seed, `13` nhánh `6` seed. (Riêng nhánh `probe4` có `1` ô lệch giữa hai lần chạy lại; bảng giữ lần đọc đầu.)
  - **Sàng lọc ngoại tuyến trên ngân hàng nhánh (`branch bank`) seed `404`:** `>100.000` cấu hình (`8.192` DeferredLeft + `192` majority + `39.564` adaptive + `22.777` clock + `41.952` EDC + `21.600` CA-EDC + `6` vòng REDC; nhiều cấu hình trùng quỹ đạo/hành vi).
  - [`all_arms_val_unseen.csv`](../../experiments/reach_dev/results_tables/all_arms_val_unseen.csv): **6 nhánh**, **48 ô** trên **8/20 câu `val_unseen`** (seed `404`, chạy dở và dừng sớm). **`test_unseen` (95 câu) vẫn niêm phong, chưa mở.**
- **Giới hạn phạm vi bắt buộc phải ghi nhớ:**
  - **100%** lượt sinh mới chỉ chạy trên **1 model (`LLaDA-8B-Instruct`, rev `08b83a6`, BF16, Colab A100 40/80GB)** và **1 bộ dữ liệu (`CoverageQA` ngắn, `64` token, `32` NFE, `2` commit/bước, `T=0,6`, `top-p=0,95`, `K=8`)**.
  - **Chưa chạy** `Dream-v0-Instruct-7B`, `Infinity Chat`, hay `Short Suite`.
- **Bộ 3 tiêu chí cổng đánh giá (theo [`04_PHASE_II_RESEARCH_LOCK.md`](04_PHASE_II_RESEARCH_LOCK.md)):**
  1. **A3:** `Recall@8 > Det` và cận dưới CI 95% bootstrap ghép cặp (`5.000` lần theo `30` câu, seed `42`) của `ΔAcc vs Det ≥ −3,0 pp`.
  2. **`ΔEH vs EGI > 0`:** chênh số nhóm đáp án đúng kỳ vọng sau rút không hoàn lại cùng số hit `m = min(h_A, h_B)` trên từng cặp câu × seed.
  3. **`ΔRecall vs TLC10 > 0`:** macro `Recall@8` cao hơn `TLC10`.
- **4 phát hiện lớn nhất có giá trị trực tiếp cho bước tiếp theo:**
  1. **Overfitting nặng khi chọn cấu hình trên 30 câu DEV / 1 seed (`404`):** `16/16` (`clock`), `21/21` (`EDC`), `22/22` (`CA-EDC`) đều đạt đủ `3/3` cổng trên `404`, nhưng khi bỏ `404` chạy `505/606` thì **`0/16`, `0/21`, `0/22` còn thắng `EGI` về `ΔEH`**. Tương quan hạng Spearman giữa `ΔEH(404)` và `ΔEH(505,606)` chỉ đạt **`+0,042`** (EDC, `21` bản), **`−0,073`** (CA-EDC đợt 1, `14` bản), **`+0,170`** (CA-EDC gộp `22` bản).
  2. **So với bản nội bộ (`RCD-05`, `RCD v2`), các bản `leftFloor` / `GuardFloor` thắng khá đều trên `LLaDA DEV` — nhưng chưa vượt đồng thời `A3 + TLC10 + EGI`:** Trên `6` seed, `GuardFloor` đạt `70,42% Acc / 8,370% Recall` (hơn `RCD-05`: `+1,39 pp / +0,36 pp / +0,179 ΔEH`; hơn `RCD v2`: `+2,08 pp / +0,80 pp / +0,266 ΔEH`), song trượt `A3` (`L = −4,17 pp`) và âm cả `ΔRecall vs TLC10` lẫn `ΔEH vs EGI` khi bỏ `404`.
  3. **Bằng chứng toán & chẩn đoán sắc bén cho `Gen 5`:** (i) **`11.520/11.520` token** mở trong `8` bước đầu của `Det` đều là `EOS/STOP`; (ii) **`pair-collision` (`U(2)`) đảo dấu `ΔEH` (`U(m≥3)`)** ngay trên dữ liệu thật (`SpreadFlatDrift`: `+0,120` bị `−0,211` lật thành `−0,091`); (iii) **proxy không nhãn trước khi rút token gần ngẫu nhiên** (`AUC thời điểm = 0,536–0,559`, `oofBrier ≈ nullBrier`); (iv) **trần ghép nhiễu giữ nguyên luật (`min(1, 8·p_g)`)** trên `Det` chỉ đạt `+0,07` nhóm/câu (nhỏ hơn `~5×` đổi luật).
  4. **Xác nhận dở dang `val_unseen` bất lợi:** `fork7strat` (`8/20` câu, seed `404`) đang thấp hơn `Det` (`Acc 48,4% vs 59,4%`, `Recall 4,37% vs 8,80%`). Chưa đủ cỡ mẫu để kết luận nhưng không khả quan.

---

## 2. Bản đồ toàn bộ chuỗi thực nghiệm của `BienKieu1411`

| Giai đoạn | Ngày | Báo cáo gốc | Cơ chế / Ý tưởng chính | Quy mô | Kết quả / Quyết định |
|---|---|---|---|---|---|
| **0. Archive Phase B** | trước 18/12 | [`phase_b_archive/README.md`](../../experiments/phase_b_archive/README.md) | Snapshot báo cáo, verdict, code Phase B từ stash cũ | Archive tĩnh | Không import vào live `src/` |
| **1. PAC & First** | 18/12 | [`LLADA_DEV_2026-12-18.md`](../../experiments/reach_dev/LLADA_DEV_2026-12-18.md) | Điểm độ bền cặp lexical 2 bước (`t=1..7`, 1 lần, `w≤0,25`) | `10` arms, `101/202` (`4.800` lượt) + fork `303` | Lịch sử 2 bước không tạo khác biệt (`PAC` vs `Current` trùng `471/480` nhãn); `First` ở `t=1` trùng `PAC` `239/240` lượt trên fork `303`. |
| **2. Quét 16 biến thể** | 18–19/12 | [`LLADA_SWEEP_16_2026-12-18.md`](../../experiments/reach_dev/LLADA_SWEEP_16_2026-12-18.md) | Thời điểm cố định (`first0..11`), tín hiệu (`survive4`, `burst`, `stable`, `margin`, `nearStop`), sàn trễ (`floorDelay`, `floorBand`, `floorRamp`, `floorFront`) | `16` arms mới (`960` batch), `101/202` | `0/16` đạt `A3`. `floorDelay` tốt nhất (`70,21% / 8,797%`), nhưng thua `RCD-05` về `ΔEH` (`−0,079`) và nhạy với `covqa_134`. |
| **3. Họ `leftFloor` & Loop `1–4`** | 19/12 | [`LLADA_LEFTFLOOR_2026-12-19.md`](../../experiments/reach_dev/LLADA_LEFTFLOOR_2026-12-19.md), [`LEFTFLOOR_LOOP_2026-12-19.md`](../../experiments/reach_dev/LEFTFLOOR_LOOP_2026-12-19.md) | Sàn `0,05·ℓ` chỉ bảo vệ **mask trái nhất trước STOP** (nghiệm đóng KL) + tinh chỉnh điểm bật (`LFearly`, `LFstart1/2`, `LFready`, `LFrise`) | `101/202 → 404/505 → 606/707` (lên tới `6` seed) | `leftFloor` dẫn đầu `4` seed (`71,67% / 9,316%`). Lên `6` seed: `LFstart2` cao nhất Recall (`9,435%`), song cả `4` đều trượt `A3` và âm `ΔEH vs EGI`. |
| **4. `LF Targets 1–4`** | 19/12 | [`LF_TARGETS_2026-12-19.md`](../../experiments/reach_dev/LF_TARGETS_2026-12-19.md) | `32` biến thể quanh `LFstart2`/`LFrise` (`η` đến `0,14–0,35`, ưu tiên `top-2`, cổng bảo vệ `m≥0,35`) | `32` arms, seed `404` (`960` batch) | `19/32` > `TLC10`, `5/32` > `EGI EH`, chỉ `1/32` (`F14protect`, `L=−2,92`) đạt `A3`; **`0/32` đạt đồng thời**. Dừng ở `404`. |
| **5. `Targets 5–12` (`S24wait`, `H90`, bank `404`)** | 19/12 | [`2026-12-19_validation.md`](../../experiments/reach_dev/lf_research/2026-12-19_validation.md), [`record_stopping.md`](../../experiments/reach_dev/lf_research/record_stopping.md) | Giảm sàn theo TV (`S24wait`), đổi 1 vị trí có ngân sách (`H90`), bank `9` nhánh (`t=0..7`) + monotonicity stopping (`RecT7W2K1`) | `219` bản (`5–11`) + `33` bản (`12`) trên `404` | `S24wait`/`H90` vượt `RCD-05`/`v2`, trượt `A3`. `183/183` lần đổi của `H90` có `min Gini < 10⁻⁷`. `RecT7W2K1` đổi dấu `ΔEH` khi tích phân nhiễu vị trí (`+0,034 → −0,015`). |
| **6. `DeferredLeft` & `DeferredLeft-M`** | 19/12 | [`deferred_left.md`](../../experiments/reach_dev/lf_research/deferred_left.md), [`deferred_left_followup.md`](../../experiments/reach_dev/lf_research/deferred_left_followup.md), [`deferred_three_seeds.md`](../../experiments/reach_dev/lf_research/deferred_three_seeds.md) | Đổi sớm `t=1,2` (proxy bậc hai) + chốt hạn `t=7` (`M`: ngưỡng `M7 ≥ 0,50`) | `8.192` + `192` screen `404`; sinh thật `404/505/606` | `404`: cực tốt (`M`: `72,50% / 10,080% / +0,212`). `505/606`: **sụp mạnh** (`−0,236` / `−0,204` vs `EGI`, thua cả `RCD-05`). |
| **7. Adaptive Stopping & Clock Opt (`1–21`)** | 19–20/12 | [`adaptive_stopping.md`](../../experiments/reach_dev/lf_research/adaptive_stopping.md), [`clock_optimization.md`](../../experiments/reach_dev/lf_research/clock_optimization.md) | Chỉ tích đồng hồ `A_t = Σ(1−(1−M_t)^8)` khi **mọi token đã mở đều là EOS** + phân tán thời điểm (`SpreadFlatDrift`) + tối ưu KL/bậc hai | `39.564` + `22.777` screen `404`; `25+16` arms sinh thật `3` seed | **`SpreadFlatDrift`** bền nhất với partner trong nhánh adaptive; nhưng `0/16` vòng clock qua `3` cổng ngoài `404`. Phát hiện **pair-collision đảo dấu `ΔEH`**. |
| **8. EDC (`22–31`)** | 20/12 | [`expected_distinct_coverage.md`](../../experiments/reach_dev/lf_research/expected_distinct_coverage.md) | Tối ưu trực tiếp `F_m(Q) = Σ[1−(1−Q)^m]/m` (MM, chia đôi, nhị thức `ρ`) | `41.952` screen `404`; `21` arms `3` seed (`15.120` lượt) | `21/21` qua `3/3` trên `404`, **`0/21`** > `EGI EH` trên `3` seed hoặc `505/606`. Spearman `ΔEH = +0,042`. |
| **9. Correctness-Aware EDC (`32–41`)** | 20/12 | [`correctness_aware_coverage.md`](../../experiments/reach_dev/lf_research/correctness_aware_coverage.md) | Trọng số đúng `q̂ = p·s^γ`, bảo vệ khối lượng (`GuardFloor`), chuẩn hóa sau gộp (`Cond*`) | `21.600` screen `404`; `22` arms `3` seed → `GuardFloor` **`6` seed** | `GuardFloor` là bản **duy nhất** qua `3/3` ở `3` seed (`+0,006`, `L=−2,92`). Sang `6` seed: trượt `A3` (`L=−4,17`), bỏ `404` âm cả `ΔR` và `ΔEH`. |
| **10. Risk-Constrained EDC (`42–47`)** | 20/12 | [`risk_constrained_coverage.md`](../../experiments/reach_dev/lf_research/risk_constrained_coverage.md), [`redc_summary42.csv`](../../experiments/reach_dev/lf_research/redc_summary42.csv) | Sổ chi phí `Σ x_t c_t ≤ τ` với `6` proxy rủi ro mất hit (`dispersion`, `1−b_t`, v.v.) | `6` vòng, `10` bản chọn (`404`) | Mọi proxy dự báo mất hit đều kém/ngang ngẫu nhiên (`oofBrier ≈ nullBrier`). So với `sameRate`, `ΔEH` **âm ở `8/10` bản**. |
| **11. Phân tầng token đầu + `fork7strat`** | 20/12 | [`SUMMARY_2026-12-20.md`](../../experiments/reach_dev/SUMMARY_2026-12-20.md), [`PREREG_FORK.md`](../../experiments/reach_dev/strat/PREREG_FORK.md), [`Method khả thi cho dLLM.md`](../../experiments/reach_dev/reports/Method%20kh%E1%BA%A3%20thi%20cho%20dLLM.md) | Sửa bug Latin hypercube → `1` số `U` phân tầng mỗi draw + mở pos `0` ở bước `7` | `val_unseen`: `8/20` câu, seed `404` (`48` ô) | Chiều bất lợi (`fork7strat 48,4% / 4,37%` vs `Det 59,4% / 8,80%`). Dừng sớm; `test_unseen` (`95`q) vẫn niêm phong. |

---

## 3. Số liệu kiểm chứng đầy đủ từ CSV gốc

### 3.1. Bảng `6` seed đầy đủ — `CoverageQA DEV` (`30 câu × 6 seed × 8 lượt = 1.440 lượt/arm`)

Seed: `101, 202, 404, 505, 606, 707`. Nguồn: [`ca_six_summary.csv`](../../experiments/reach_dev/lf_research/ca_six_summary.csv), [`ca_six_partners.csv`](../../experiments/reach_dev/lf_research/ca_six_partners.csv), [`ca_six_goals.csv`](../../experiments/reach_dev/lf_research/ca_six_goals.csv) và [`all_arms_dev_touched.csv`](../../experiments/reach_dev/results_tables/all_arms_dev_touched.csv).

| Phương pháp | Acc (%) | Recall@8 (%) | Nhóm đúng | `≥2` nhóm / lặp `1` nhóm / `0` hit (%) | `ΔAcc vs Det` (pp) | `L` vs Det (pp) | `ΔRecall vs TLC10` (pp) | `ΔEH vs EGI` | `ΔEH vs RCD-05` | `ΔEH vs RCD v2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Strict TPP Det** | **70,76** | 5,592 | 1,200 | 31,67 / 41,67 / 25,00 | 0,00 | — | −2,737 | −0,481 | — | — |
| **GuardFloor** | 70,42 | 8,370 | **1,844** | 53,33 / 26,11 / 19,44 | −0,35 | −4,17 | +0,040 | **+0,037** | **+0,179** | **+0,266** |
| **leftFloor** | 70,07 | 9,020 | 1,694 | 53,33 / 26,11 / 16,67 | −0,69 | −4,86 | +0,690 | −0,147 | −0,028 | +0,074 |
| **LFstart1** | 69,44 | 9,069 | — | — | −1,32 | −5,35\* | +0,739 | −0,095 | — | — |
| **LFstart2** | 69,38 | **9,435** | 1,772 | 56,11 / 22,78 / 15,56 | −1,39 | −5,97 | **+1,105** | −0,096 | +0,046 | +0,157 |
| **RCD-05** (`TdPhuc`) | 69,03 | 8,007 | 1,689 | 55,56 / 23,33 / 18,89 | −1,74 | — | −0,322 | −0,104 | 0,000 | — |
| **LFrise** | 68,82 | 8,959 | 1,789 | 56,67 / 21,67 / 19,44 | −1,94 | −5,97 | +0,630 | −0,037 | +0,111 | +0,205 |
| **RCD v2** (`TdPhuc`) | 68,33 | 7,574 | 1,572 | 52,78 / 24,44 / 19,44 | −2,43 | — | −0,755 | −0,205 | — | 0,000 |
| **Risk (`CP15+Risk18`)** | 68,26 | 7,052 | 1,478 | 51,11 / 25,00 / 22,78 | −2,50 | — | −1,278 | −0,250 | — | — |
| **PL15** | 68,13 | 7,500 | 1,494 | 52,78 / 23,89 / 20,00 | −2,64 | — | −0,830 | −0,269 | — | — |
| **M3 RAC(3,18)** (`TdPhuc`) | 67,99 | 7,922 | 1,550 | 54,44 / 22,78 / 18,33 | −2,78 | — | −0,408 | −0,230 | — | — |
| **TLC10** | 66,39 | 8,330 | 1,644 | 55,00 / 23,89 / 18,33 | −4,38 | — | 0,000 | −0,163 | — | — |
| **EGI** | 53,89 | 7,433 | 1,606 | 49,44 / 20,56 / 24,44 | −16,88 | — | −0,897 | 0,000 | — | — |

*\*`L = −5,35` của `LFstart1` trích từ [`older_methods.md`](../../experiments/reach_dev/lf_research/older_methods.md) (bảng `6` seed). Các giá trị `ΔEH vs RCD-05/v2` tính trực tiếp trên từng cặp câu × seed từ `ca_six_partners.csv` — **không** lấy hiệu hai cột `ΔEH vs EGI`.*

### 3.2. Khi bỏ seed sàng lọc `404` (`5` seed: `101, 202, 505, 606, 707`)

Trích từ các dòng `excluding404` trong [`ca_six_summary.csv`](../../experiments/reach_dev/lf_research/ca_six_summary.csv) và [`ca_six_partners.csv`](../../experiments/reach_dev/lf_research/ca_six_partners.csv):

| Phương pháp | Acc (%) | Recall@8 (%) | Nhóm đúng | `L` vs Det (pp) | `ΔRecall vs TLC10` (pp) | `ΔEH vs EGI` | `ΔEH vs RCD-05` | `ΔEH vs RCD v2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Det** | **70,75** | 5,444 | 1,180 | — | −2,930 | — | — | — |
| **GuardFloor** | 70,00 | 8,143 | 1,787 | −4,75 | **−0,232** | **−0,016** | +0,121 | +0,201 |
| **leftFloor** | 69,58 | 9,162 | 1,733 | −5,50 | +0,788 | −0,129 | +0,005 | +0,099 |
| **LFstart2** | 69,08 | **9,584** | 1,807 | −6,67 | **+1,210** | −0,087 | +0,067 | +0,172 |
| **LFrise** | 68,67 | 9,295 | **1,833** | −6,42 | +0,921 | −0,024 | +0,135 | +0,220 |
| **RCD-05** | 68,83 | 8,094 | 1,700 | — | — | — | 0,000 | — |
| **RCD v2** | 68,33 | 7,663 | 1,587 | — | — | — | — | 0,000 |
| **TLC10** | 66,17 | 8,374 | 1,640 | — | 0,000 | — | — | — |
| **EGI** | 53,67 | 7,549 | 1,627 | — | — | 0,000 | — | — |

> **Nhận xét then chốt:** `GuardFloor` sụt dưới *cả* `TLC10` về Recall (`−0,232`) lẫn `EGI` về `ΔEH` (`−0,016`) khi bỏ `404`. Ngược lại, `LFstart2` và `LFrise` vẫn giữ Recall vượt `TLC10` (`+1,210` / `+0,921 pp`) và Acc cao hơn `TLC10` (`+2,5..+2,9 pp`), nhưng vẫn trượt `A3` và âm `ΔEH vs EGI`. Riêng `LFstart2`, sau khi khóa `LFstart1` và chạy `606/707`, Acc giảm mạnh từ `70,42%` (`404/505`) xuống `66,46%` (`606/707`) khi `Det` đạt `71,67%`.

### 3.3. Nhóm ứng viên `3` seed (`404, 505, 606`) — tách riêng tác động chọn lọc ở `404`

| Phương pháp | Đợt | `3` seed Acc / Rec | `L` (`3` seed) | `ΔR TLC10` (`3` seed / `505+606`) | `ΔEH EGI` (`3` seed / `505+606`) | `ΔEH RCD-05` (`3` seed) | `ΔEH v2` (`3` seed) |
|---|---|---:|---:|---:|---:|---:|---:|
| **SpreadFlatDrift** | `adaptive10` | 70,42 / 8,552 | −4,44 | +0,337 / **+0,006** | −0,091 / −0,151 | +0,131 | +0,187 |
| **Mid561** | `clock4` | 71,25 / 8,454 | −3,33 | +0,240 / −0,203 | −0,106 / −0,172 | +0,119 | +0,192 |
| **EOSDriftWide** | `adaptive9` | 71,39 / 7,787 | **−2,08** | −0,427 / −1,215 | −0,214 / −0,345 | −0,042 | +0,010 |
| **Distinct90** | `edc7` | 70,28 / 8,341 | −4,72 | +0,126 / −0,031 | −0,034 / −0,148 | +0,185 | +0,247 |
| **ExactStable8** | `edc8` | 70,14 / 8,346 | −4,44 | +0,132 / −0,432 | **−0,017** / −0,155 | +0,165 | +0,229 |
| **DeferredLeft** | `fused3` | 69,72 / 8,337 | −4,03 | +0,122 / −0,480 | −0,103 / −0,236 | +0,134 | +0,195 |
| **DeferredLeft-M** | `majority3` | 69,03 / 8,365 | −5,83 | +0,151 / −0,760 | −0,066 / −0,204 | +0,119 | +0,180 |
| **GuardFloor** | `ca10` | **71,39 / 8,601** | −2,92 | **+0,386** / −0,121 | **+0,006** / −0,142 | **+0,231** | **+0,288** |

**Bằng chứng định lượng về hiện tượng hồi quy về trung bình (`regression to the mean`) khi chọn trên `404`:**

| Dòng sàng lọc | Đủ `3` cổng trên `404` | Thắng `EGI ΔEH` trên `505+606` | Sụt `ΔEH` (`404 → 505+606`) | Spearman `ΔEH(404)` vs `(505+606)` | Spearman tỉ lệ qua stress `2.048` vs `ΔEH(505+606)` |
|---|---:|---:|---:|---:|---:|
| **`clock` (`16` bản)** | `16/16` | **`0/16`** | — | — | — |
| **[`EDC` (`21` bản)](../../experiments/reach_dev/lf_research/edc_replication.csv)** | `21/21` | **`0/21`** | `+0,189 → −0,188` (`−0,377`) | **`+0,042`** | `+0,172` |
| **[`CA-EDC` đợt 1 (`14` bản)](../../experiments/reach_dev/lf_research/ca_summary10_replication.csv)** | `14/14` | **`0/14`** | `+0,221 → −0,171` (`−0,392`: `−0,226` ứng viên, `−0,167` EGI) | **`−0,073`** | `+0,279` |
| **[`CA-EDC` gộp (`22` bản)](../../experiments/reach_dev/lf_research/ca_summary11_replication.csv)** | `22/22` | **`0/22`** | `+0,218 → −0,187` (`−0,404`: `−0,238` ứng viên, `−0,167` EGI) | **`+0,170`** | `+0,157` |

*(Ghi chú kiểm toán CSV: hai file `ca_summary10_seed_gap.csv` (`15` dòng) và `ca_summary11_seed_gap.csv` (`23` dòng) gồm `14`/`22` bản chính cộng `1` dòng tổng hợp `mean`; giá trị `mean` của `gap / method / egi` khớp chính xác đến 3 chữ số thập phân với báo cáo gốc: `−0,392 = −0,226 − 0,167` và `−0,404 = −0,238 − 0,167`. Trong đó **~41–43% mức sụt `ΔEH`** đến từ chính `EGI` mạnh hơn ở `505/606`!)*

### 3.4. Chạy xác nhận dở dang trên `val_unseen` (`8/20` câu, seed `404`, khóa trước `fork7strat`)

Nguồn: [`all_arms_val_unseen.csv`](../../experiments/reach_dev/results_tables/all_arms_val_unseen.csv), [`SUMMARY_2026-12-20.md`](../../experiments/reach_dev/SUMMARY_2026-12-20.md) Bảng 3, [`PREREG_FORK.md`](../../experiments/reach_dev/strat/PREREG_FORK.md).

| Nhánh | Acc (%) | Recall@8 (%) | `ΔAcc vs Det` (pp) | `ΔRecall vs Det` (pp) | `ΔRecall vs TLC10` (pp) | `ΔEH vs EGI` |
|---|---:|---:|---:|---:|---:|---:|
| **strat** (chỉ phân tầng token đầu) | **64,06** | 5,012 | +4,69 | −3,79 | +0,743 | −0,125 |
| **Det** | 59,38 | **8,800** | 0,00 | 0,00 | +4,531 | −0,125 |
| **fork7** (chỉ mở pos `0` bước `7`) | 53,13 | 4,752 | −6,25 | −4,05 | +0,483 | −0,062 |
| **fork7strat** (phương pháp khóa) | 48,44 | 4,373 | **−10,94** | **−4,43** | +0,104 | 0,000 |
| **TLC10** | 39,06 | 4,269 | −20,31 | −4,53 | 0,000 | 0,000 |
| **EGI** | 26,56 | 4,875 | −32,81 | −3,93 | +0,606 | 0,000 |

- CI 95% của `fork7strat − Det`: `Acc −10,9 [−31,3; +1,6]`, `Recall −4,4 [−13,3; +1,0]`.
- Chạy dừng sớm ở `8/20` câu nên **chưa đủ kết luận**, nhưng hướng hiện tại bất lợi cho cả `fork7` và `fork7strat`. `test_unseen` (`95`q) **chưa mở**.
- Đối chiếu với Bảng 1 của [`SUMMARY_2026-12-20.md`](../../experiments/reach_dev/SUMMARY_2026-12-20.md) (kỳ vọng trên DEV seed `404`), mở pos `0` ở bước `7` đạt `69,17% / 9,92% / ΔEH +0,31`, nhưng **đường theo bước `t` không trơn** (bước `6`: `70,42 / 9,58 / +0,14`; bước `13`: `69,17 / 8,82 / +0,17`; bước `20`: `70,42 / 9,68 / +0,07`) — củng cố nghi ngờ rằng `t=7` là đỉnh chọn hậu nghiệm trên `30` câu DEV.

### 3.5. Kết quả chẩn đoán `REDC` ([`redc_signals.csv`](../../experiments/reach_dev/lf_research/redc_signals.csv), [`redc_42_matched.csv`](../../experiments/reach_dev/lf_research/redc_42_matched.csv), [`redc_42_selected.csv`](../../experiments/reach_dev/lf_research/redc_42_selected.csv))

- **Dự báo mất hit (`loss = Y_0(1−Y_t)`) trên `7.136` nhánh `404` (`415` loss, `316` rescue):**
  - `nullBrier = 0,055214`. Hầu như mọi tín hiệu nhân quả đều có `oofBrier ≥ nullBrier` (tệ nhất: `ambiguity = 0,058235`, `initial = 0,057606`, `static = 0,056829`; tốt nhất chỉ `drift = 0,055161`, thấp hơn null đúng `0,00005`).
  - `within`-step AUC loanh quanh `0,48–0,65`; `direction` (phân biệt `loss` vs `rescue`) quanh `0,30–0,58`.
- **So với đối chứng cùng tỉ lệ can thiệp hằng (`sameRate`):**
  - `SafePeak` (`74,17% / 9,233% / L=−0,83 / ΔEH +0,210` trên `404`) chỉ tăng `ΔAcc` `+0,108 [−0,005; +0,317]` và `ΔEH` **`−0,0009`**.
  - **`8/10`** bản `REDC` được chọn có `ΔEH < 0` so với `sameRate` (`−0,0009` đến `−0,0169`) — xác nhận ràng buộc rủi ro cục bộ hầu như **không thêm đa dạng** so với cắt đều tần suất can thiệp!

---

## 4. Các insight toán học, phản ví dụ & phát hiện cơ chế quan trọng nhất

Mục này tóm tắt **9 phát hiện có giá trị tái sử dụng trực tiếp** cho thiết kế `Gen 5` và phần Analysis của paper:

1. **Nghiệm đóng KL của `leftFloor`:** Khi chỉ đặt sàn `0,05·ℓ` lên mask trái nhất trước STOP (`ℓ > 0`, `p < 1`), bài toán chiếu KL có nghiệm đóng tường minh ([`LLADA_SWEEP_16`](../../experiments/reach_dev/LLADA_SWEEP_16_2026-12-18.md)):
   $$r = \max(p, 0{,}05\ell), \qquad q_j = \pi_j \frac{1-r}{1-p} \quad (j \ne L).$$
2. **Tất cả vị trí mở đầu của `Det` đều là `EOS/STOP`:** Trên `3` seed `LLaDA/CoverageQA`, **`11.520/11.520` token** mở trong `8` bước đầu đều là token kết thúc; vị trí `0` mở ở bước **`29, 31 hoặc 32`** (đếm từ `1`). Do đó `8` lượt của cùng câu dùng chung hoàn toàn ngữ cảnh trong `8` bước đầu ([`adaptive_stopping.md`](../../experiments/reach_dev/lf_research/adaptive_stopping.md)). Điều này khớp hoàn toàn với phát hiện vật lý 2 chế độ trong [`12_MATHEMATICAL_AUDIT_AND_ASSUMPTIONS_POSTMORTEM.md`](12_MATHEMATICAL_AUDIT_AND_ASSUMPTIONS_POSTMORTEM.md).
3. **Ngưỡng loại trừ `V_free` của `RCD v2`:** Với `M` mask, `k` vị trí ghi, pos `0` có `n` token đồng xác suất và phần còn lại chắc chắn `STOP` ([`README.md`](../../experiments/reach_dev/README.md)), giá trị tối ưu tự do $V_{\mathrm{free}} = \frac{1}{\beta}\log(1 + p(e^{\beta g_n}-1)) - p g_n$ bị ép bởi *cả* `p` nhỏ lẫn `g_n` giảm khi `n` hoặc `M` tăng — giải thích thêm cơ chế `RCD v2` bỏ qua nhiều bước.
4. **Phản ví dụ `Pair-Collision` (`U(2)`) ≠ `Equal-Hit` (`U(m≥3)`):**
   - Ví dụ giải tích ([`clock_optimization.md`](../../experiments/reach_dev/lf_research/clock_optimization.md), [`F3_bounds.md`](../../experiments/reach_dev/lf_research/findings/F3_bounds.md)): với `3` hit i.i.d., `(0,50; 0,50; 0)` có collision thấp hơn `(0,68; 0,16; 0,16)` (`0,5000` vs `0,5136`) nhưng **số nhóm kỳ vọng cũng thấp hơn** (`1,7500` vs `1,781824`).
   - Xảy ra ngay trên dữ liệu thật: `SpreadFlatDrift` (`3` seed) có lợi thế đếm cặp trùng **`+0,120`** so với `EGI`, nhưng hiệu chỉnh bậc cao **`−0,211`** đảo dấu thành **`ΔEH = −0,091`**.
   - **Hệ quả cho `Gen 5`:** Không dùng `Gini` / `pair-collision` làm mục tiêu duy nhất khi `m ≥ 3`.
5. **Bất khả thi của proxy token không nhãn đối với `equal-hit` và `A3`:**
   - Trong [`correctness_aware_coverage.md`](../../experiments/reach_dev/lf_research/correctness_aware_coverage.md) (`7.136` nhánh `404`), AUC **sau khi rút token** khá (`0,70–0,75`), nhưng **AUC thời điểm (trước khi rút)** chỉ đạt **`0,536–0,559`**.
   - Dự báo trùng cặp giữa `2` lượt bằng `⟨π̂_i, π̂_j⟩` còn **kém hơn** lexical gốc ở cả 4 tín hiệu (`0,540–0,541` vs `0,5505`, CI hoàn toàn âm; [`ca_collision_summary.csv`](../../experiments/reach_dev/lf_research/ca_collision_summary.csv)).
   - Cận Pinsker cho biên `A3` (`3 pp`) đòi hỏi tổng path KL ≤ **`2·(0,03)² = 0,0018 nats`**, trong khi KL của solver hiện tại là **`1–4 nats`** (lệch `~1.000×`; [`F3_bounds.md`](../../experiments/reach_dev/lf_research/findings/F3_bounds.md)).
6. **Bug Latin hypercube trong `strat/run.py` ban đầu & định lý sửa đúng:** Phân tầng độc lập mọi `(step, pos)` **làm mất bảo đảm `≥ i.i.d.`** (phản ví dụ `K=2`: `0,50` vs `0,75`). Chỉ phân tầng **đúng `1` số `U` mỗi draw** (token đầu hoặc arithmetic coding) mới giữ đúng phân phối biên và đảm bảo `P(∃ draw ∈ A) ≥ 1 − (1−p)^K` nhờ AM-GM ([`Method khả thi cho dLLM.md`](../../experiments/reach_dev/reports/Method%20kh%E1%BA%A3%20thi%20cho%20dLLM.md)).
7. **Ước lượng trần "đa dạng miễn phí" (`min(1, 8·p_g)`) vs "đổi luật":**
   - Trên `CoverageQA DEV` (`30q × 6 seed`), ghép nhiễu giữ nguyên luật trên `Det` chỉ thêm tối đa **`+0,07 [0,02; 0,14]`** nhóm/câu (`TLC10: +0,14`, `EGI: +0,22`), trong khi đổi luật `Det → TLC10` thêm **`+0,36`** nhóm (gấp `~5×` trần ghép `Det`, đổi lại mất accuracy).
   - **Cảnh báo provenance bắt buộc:** Chính co-author ghi nhận các số `TLC10` (`64,0%`) và `EGI` (`51,7%`) trong file cục bộ dùng tính trần thấp hơn `~2 pp` so với `ca_six_summary.csv` (`66,39%`, `53,89%`). **Phải truy nguồn chênh lệch trước khi trích dẫn vào paper.**
8. **Hai bug khớp chuẩn & hai câu đòn bẩy (`leverage prompts`):**
   - Trong `data/frozen/coverageqa.jsonl` và `src/metrics/knowledge.py`: `covqa_048` (`UK` không khớp `United Kingdom`, mất `3` lần ở `GuardFloor` seed `707`) và `covqa_096` (`Michael Johnson` khớp nhầm `Ben Johnson` do trùng họ). Thử hậu kiểm `noSurnameFallback` ([`ca_matcher_results.csv`](../../experiments/reach_dev/lf_research/ca_matcher_results.csv)) đổi `27` nhãn nhưng `GuardFloor` vẫn trượt `A3` (`6` seed: `L = −4,17`, `3` seed: `L` tụt từ `−2,92` xuống `−3,20`).
   - Hai câu **`covqa_015`** và **`covqa_134`** liên tục đảo dấu `ΔRecall` / `ΔEH` ở hàng chục vòng sàng lọc (nhất là tầng `≤5` và `6–15` nhóm chuẩn).
9. **Kiểm toán prior-art (`18` nguồn, [`F1`](../../experiments/reach_dev/lf_research/findings/F1_order.md)–[`F3`](../../experiments/reach_dev/lf_research/findings/F3_bounds.md)):**
   - Ý tưởng *"thêm cổng ổn định theo thời gian vào confidence / `leftFloor`"* **đã trùng prior-art trực tiếp** với **SWD** (inter-step KL), **LESS** (top-1 persistence + JSD), **SAFE** (tần suất đổi token giữa bước), bên cạnh **RPD**, **CORD**, **SAS**, **EGI**, **TLC**.
   - **Khoảng trống còn mở:** (i) đo lường & tối ưu `equal-hit` trên *nhóm đáp án đúng* dưới ràng buộc accuracy; (ii) chuyển ghép nhiễu `1-U` / arithmetic coding từ AR (`Vilnis et al. 2022`, `QuasiMoTTo 2026`) sang dLLM (dù trần miễn phí thấp trên `Det`).

---

## 5. Điểm tích hợp & hành động khuyến nghị cho hai tác giả

### 5.1. Nguyên tắc thiết kế & kiểm định bắt buộc cho `Gen 5` (rút từ cả 2 nhánh)

1. **Chấm dứt grid-search 1 seed trên `30` câu `CoverageQA DEV`:** Mọi ứng viên mới phải báo cáo đồng thời `3–6` seed (loại seed chọn khi kết luận), **không** dùng `404` làm bằng chứng xác nhận, và mở rộng sang **`Dream-v0-Instruct-7B` + `Infinity Chat` + `Short Suite`** trước khi chốt cơ chế.
2. **Bắt buộc kèm 3 đối chứng chẩn đoán:** (i) **`sameRate`** (cùng tỉ lệ can thiệp hằng để tách hiệu ứng tín hiệu khỏi hiệu ứng liều); (ii) **trần `min(1, K·p_g)`** (tách đa dạng miễn phí vs đổi luật); (iii) **phân rã `ΔEH` theo `m`, tầng `G` (`≤5 / 6–15 / >15`), và `leave-one-prompt-out` (`covqa_015`, `covqa_134`)**.
3. **Tôn trọng khoảng cách `token proxy` vs `semantic group`:** Mọi định lý về `U_m(Q)` hoặc KL cục bộ phải phát biểu rõ ràng là *cận trên proxy / bước*, không suy diễn sang `A3` hay `equal-hit` ngữ nghĩa. Dùng trực tiếp phương trình đa bước & `s_mono` từ [`12_MATHEMATICAL_AUDIT_AND_ASSUMPTIONS_POSTMORTEM.md`](12_MATHEMATICAL_AUDIT_AND_ASSUMPTIONS_POSTMORTEM.md) §4 thay vì quay lại tối ưu `Gini` hay cổng ổn định đơn lẻ.

### 5.2. Việc kỹ thuật & quyết định chiến lược cần chốt ngay

- **Truy nguồn chênh lệch `~2 pp` của `TLC10`/`EGI`** trong ước lượng trần của [`Method khả thi cho dLLM.md`](../../experiments/reach_dev/reports/Method%20kh%E1%BA%A3%20thi%20cho%20dLLM.md) so với [`ca_six_summary.csv`](../../experiments/reach_dev/lf_research/ca_six_summary.csv).
- **Chính sách báo cáo cho 2 lỗi khớp chuẩn (`covqa_048`, `covqa_096`):** Giữ nguyên bộ chấm frozen cho bảng chính để bảo toàn so sánh với Phase A/B/C, đồng thời ghi chú rõ và có thể kèm bảng độ nhạy `noSurnameFallback` ở phụ lục.
- **Chốt hướng paper `ACL 2027` (`ARR 4/1/2027`):** Co-author đề xuất chuyển sang **bài phân tích (theme track: *"đa dạng miễn phí vs đổi luật + bài học lặp seed"*)** do rủi ro tiến độ Colab; phía còn lại đã hoàn tất `official_baselines_b200` trên B200. Hai hướng có thể **gộp chung**: chạy ngay official baselines trên B200 (`Dream` + `LLaDA`, đa bộ dữ liệu) để có bộ số chuẩn công bố — vừa làm nền nếu `Gen 5` vượt cổng, vừa làm trụ cột vững chắc nếu xoay sang analysis/theme paper.
- **Bảo toàn niêm phong `test_unseen` (`95`q) và `short_test_30`:** Không mở cho phương pháp đề xuất mới cho tới khi chốt đặc tả và quy tắc khóa trước.

---

## 6. Mục lục tài liệu nguồn chính (`experiments/reach_dev/`)

- Tổng quan & bảng CSV toàn cục: [`SUMMARY_2026-12-20.md`](../../experiments/reach_dev/SUMMARY_2026-12-20.md), [`ALL_RUNS.md`](../../experiments/reach_dev/ALL_RUNS.md), [`all_arms_dev_touched.csv`](../../experiments/reach_dev/results_tables/all_arms_dev_touched.csv), [`all_arms_val_unseen.csv`](../../experiments/reach_dev/results_tables/all_arms_val_unseen.csv)
- Báo cáo vòng thực nghiệm: [`LLADA_DEV_2026-12-18.md`](../../experiments/reach_dev/LLADA_DEV_2026-12-18.md), [`LLADA_SWEEP_16_2026-12-18.md`](../../experiments/reach_dev/LLADA_SWEEP_16_2026-12-18.md), [`LLADA_LEFTFLOOR_2026-12-19.md`](../../experiments/reach_dev/LLADA_LEFTFLOOR_2026-12-19.md), [`LEFTFLOOR_LOOP_2026-12-19.md`](../../experiments/reach_dev/LEFTFLOOR_LOOP_2026-12-19.md), [`LF_TARGETS_2026-12-19.md`](../../experiments/reach_dev/LF_TARGETS_2026-12-19.md)
- Nghiên cứu chuyên sâu `lf_research/`: [`correctness_aware_coverage.md`](../../experiments/reach_dev/lf_research/correctness_aware_coverage.md), [`expected_distinct_coverage.md`](../../experiments/reach_dev/lf_research/expected_distinct_coverage.md), [`clock_optimization.md`](../../experiments/reach_dev/lf_research/clock_optimization.md), [`adaptive_stopping.md`](../../experiments/reach_dev/lf_research/adaptive_stopping.md), [`risk_constrained_coverage.md`](../../experiments/reach_dev/lf_research/risk_constrained_coverage.md), [`deferred_three_seeds.md`](../../experiments/reach_dev/lf_research/deferred_three_seeds.md), [`record_stopping.md`](../../experiments/reach_dev/lf_research/record_stopping.md), [`older_methods.md`](../../experiments/reach_dev/lf_research/older_methods.md)
- Khảo sát prior-art & toán: [`F1_order.md`](../../experiments/reach_dev/lf_research/findings/F1_order.md), [`F2_diversity.md`](../../experiments/reach_dev/lf_research/findings/F2_diversity.md), [`F3_bounds.md`](../../experiments/reach_dev/lf_research/findings/F3_bounds.md), [`sources.csv`](../../experiments/reach_dev/lf_research/sources.csv)
- Chiến lược & pre-registration: [`Method khả thi cho dLLM.md`](../../experiments/reach_dev/reports/Method%20kh%E1%BA%A3%20thi%20cho%20dLLM.md), [`PREREG_FORK.md`](../../experiments/reach_dev/strat/PREREG_FORK.md), [`PREREG.md`](../../experiments/reach_dev/strat/PREREG.md)
