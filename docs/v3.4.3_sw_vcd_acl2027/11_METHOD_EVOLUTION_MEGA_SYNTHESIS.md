# Siêu Tổng Hợp Tiến Hóa Thuật Toán & Bản Thiết Kế Thế Hệ Tiếp Theo (Gen 0 → Gen 4 → Gen 5)

**Phiên bản:** `v2.0 (Audited & Cross-Verified)` · **Ngày kiểm toán:** 20/12/2026 · **Phạm vi:** Toàn bộ các thuật toán giải mã do dự án phát triển, kiểm toán hoặc đánh giá trên `Dream-v0-Instruct-7B` và `LLaDA-8B-Instruct` (cùng transfer sang `LLaDA2.0-mini` và `SDAR-8B-Chat-b32`) · **Trạng thái hiện tại:** `M3 RAC(3,18)` vẫn bị khóa làm incumbent (`LOCKED_FOR_PHASE_C`); Phase C vẫn niêm phong cho các phương pháp đề xuất.

> [!IMPORTANT]
> **Mục tiêu & cam kết độ tin cậy (`v2.0`):** Đây là **nguồn sự thật duy nhất** để bạn và co-author thiết kế thế hệ thuật toán tiếp theo (**Gen 5**) và viết bài báo. Mọi con số đều đã được **kiểm toán chéo trực tiếp từ JSON gốc, `predictions.jsonl` và mã nguồn Python** (xem **§7 — Biên bản Kiểm toán & Hiệu đính `v1.0 → v2.0`**). Tài liệu đồng hành chuyên sâu về định lý, chứng minh đúng/sai và các phương trình Gen 5 nằm tại [12_MATHEMATICAL_AUDIT_AND_ASSUMPTIONS_POSTMORTEM.md](12_MATHEMATICAL_AUDIT_AND_ASSUMPTIONS_POSTMORTEM.md).

---

## 1. Toàn Cảnh Tiến Hóa Thuật Toán (Gen 0 → Gen 4)

```mermaid
flowchart TD
    G0["Gen 0: WS5 (EOSER/TAPS-like, C10/C01/C11, const05, on_on, LTR)"] -->|"Bộc lộ D2: Stopping Trade-off"| G1["Gen 1: Phase B2 & Stage I (Strict TPP, SAS, SNCOE, PL05..PL20)"]
    G1 -->|"Bộc lộ D3: Confidence-Role Entanglement (4.4x–87x tail)"| G2["Gen 2: Stage II-A..E RAC (M1, M2, M2b, A1, A2, U_add, M3 RAC(3,18))"]
    G2 -->|"Khóa 14/12/2026: LOCKED_FOR_PHASE_C"| LOCK["Incumbent hiện tại: M3 RAC(3,18)"]
    G2 -->|"Thử nghiệm lý thuyết (15/12/2026)"| G25["Gen 2.5: SW-VCD (Đã nghỉ hưu trước khi chạy GPU)"]
    G25 -->|"3 lỗ hổng cấu trúc (Jensen, b!, m^4)"| G3["Gen 3: Stage II-F RCD v1 (RCD-02, RCD-05, CP15+Risk18, Q_ctrl)"]
    G3 -->|"F3 val_unseen: KEEP_M3_LOCKED"| G4["Gen 4: DEV 0.1 RCD v2 (hash 94dd95c2fd72df39, early_quarter, g_j)"]
    G4 -->|"DIAGNOSTIC_ONLY: trượt A/B/C"| G5["Gen 5 (Mục tiêu tiếp theo): Đa bước + s_mono + ESS-tau + Chống Chimera"]
```

### Quy ước ký hiệu thống nhất (tránh nhầm lẫn giữa hai biến `k` và `K`)
- **$k$ (chữ thường):** ngân sách **số vị trí mở khóa mỗi bước** (`k_t`, ví dụ `k=2` cho `LLaDA`, lịch `(1, 2, ..., 2, 3)` cho `Dream`, hoặc `k=4, 8` cho `Low-NFE`).
- **$K$ (chữ hoa):** ngân sách **số lượt sinh độc lập cho mỗi prompt** (mặc định `K=8`).

### Bảng phân loại toàn bộ các nhánh thuật toán đã xây dựng

| Thế hệ | Thuật toán tiêu biểu | Cơ chế chính | Mã nguồn | Trạng thái hiện tại | Bài học cốt lõi |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Gen 0** (`Phase A5 / WS5`) | `C10` (EOSER-like), `C01` (TAPS-like), `C11` (Combo), `const05`, `on_on`, `LTR` | Chặn/phạt EOS hoặc nhiễu nhúng ở pha sớm, thử thứ tự trái-sang-phải (`LTR`) | [ws5_samplers.py](../../src/ws5_samplers.py) | Đóng (chẩn đoán lịch sử) | Chặn EOS cứng phá vỡ `Short24` (`0.005–0.865`) và tăng `Rep4` (`2.7–7.0%`, `LTR 5.9–10.7%`) |
| **Gen 1** (`Phase B2 / Stage I`) | `Strict TPP Det`, `SAS`, `SNCOE`, `SAS+SNCOE (Full)`, `PL05 / PL10 / PL15 / PL20` | Tách chọn vị trí khỏi danh tính token vừa lấy (`Strict TPP`); khám phá thứ tự bằng Plackett-Luce | [llada_sampler.py](../../src/llada_sampler.py), [block_order_sampler.py](../../src/block_order_sampler.py) | `Det` & `PL15` giữ làm mốc tham chiếu | `LCR → Strict TPP` tăng `tail_a` `4.40×–19.56×`; thêm `PL20` đạt `34.00×–87.19×`; `SAS` gây `Rep4` cao và giảm `Short32` |
| **Gen 2** (`Stage II-A..E`) | `rac_full_pl05`, `midrank15`, `midrank_stab`, `inclusion_calib`, `M1 RAC(6,6)`, `M2 RAC(3,6)`, `M2b@PL10`, `M2mask`, `A1(U-only)`, `A2(R-only)`, `M3 U_add`, **`M3 RAC(3,18)`** | Tái trọng số chính xác trên cặp $k=2$ (`O(M^2)`) với `U` (Gini hiển thị) trừ `R` (rủi ro biên tích lũy cả token đã ghi) | [rac_sampler.py](../../src/rac_sampler.py) | **`M3 RAC(3,18)` bị khóa (`LOCKED_FOR_PHASE_C`)** | Thắng rõ `Det` trên `InfChat SVP` & `Clean`; loại `pl05`, `midrank15`, `s_stab`; `Joint ≈ U_add` ở `K=8` (nhưng chưa tắt survival ở `R`) |
| **Gen 2.5** (Lý thuyết) | `SW-VCD` | Hàm mục tiêu `D_vis` kết hợp Bellman DP (`Theorem 3–4`) | [SW_VCD_DRAFT_ARCHIVED.md](SW_VCD_DRAFT_ARCHIVED.md) | **Đã nghỉ hưu** (trước GPU) | 3 lỗi cấu trúc: (i) Jensen $V_{\mathrm{SW}}(s) \ge V_{\mathrm{ord}}(s)$ thiên lệch sau EOS, (ii) bước nhảy tổ hợp $b!$ tại `top-p`, (iii) bẫy suy giảm $m_i^4$ trên đa đáp án |
| **Gen 3** (`Stage II-F`) | `RCD-02`, `RCD-05`, `CP15+Risk18 (P)`, `Q_ctrl` (`F3`) | Bỏ Gini, đặt sàn cơ hội lexical $\mathbb{E}_Q[A_1] \ge \eta A_*^2$ trên vị trí trái nhất $A_1(S)$ | [rcd_sampler.py](../../src/rcd_sampler.py) | Trượt F3 (`KEEP_M3_LOCKED`) | Độ dịch chuyển quá nhỏ (`TV 0.00583–0.02475`), mù trước thông tin từ vựng (`"The"` vs 4 thành phố); trượt A2 (`p_holm=1.0`) và A3 |
| **Gen 4** (`DEV 0.1`) | **`RCD v2`** (`hash 94dd95c2fd72df39`), `Q_ctrl v2` | Điểm cạnh tranh hai cặp lặp $g_j = b_j\sqrt{8(C_2^2-C_4)}$, can thiệp 1 lần `early_quarter`, solver đối ngẫu 5 biến | [rcd_v2_sampler.py](../../src/rcd_v2_sampler.py) | `DIAGNOSTIC_ONLY` (trượt A/B/C) | Giải quyết được lực đẩy (`active TV 0.17–0.35`) nhưng **4/5 ràng buộc thừa** (`KL` gánh `49–70%`), dồn 100% KL ở bước `0.00–0.30`, **145 lệnh đồng bộ host-device** gây chậm `+22–23%` |

---

## 2. Bảng Tổng Hợp Kết Quả Định Lượng Theo Từng Giai Đoạn

> [!CAUTION]
> **Quy tắc bất biến về so sánh số liệu:** Năm bảng dưới đây chạy trên các **split, seed, cỡ mẫu và thậm chí định nghĩa Recall khác nhau** (`WS5`: `NormRecall@8`; `Phase B2/II-C/F3/DEV`: `Macro Recall@8`). **Tuyệt đối không gộp hoặc so sánh trực tiếp giá trị tuyệt đối giữa các bảng.** Mọi kết luận phải dựa trên so sánh ghép cặp trong cùng một bảng.

### 2.1A. Gen 0 (`WS5`) — `val_unseen 20q`, `K=8`, `T=0.6` (dLLM) / `T=1.0` (AR), `seed 42`

Nguồn: [WS5_COMPLETE_REPORT.md](../../results/phase_a5_ws5/WS5_COMPLETE_REPORT.md). *(Chú ý: `WS5` dùng **`Inf NFE = 48 (thalf) / 96 (tfull)`**, **`Short24 NFE = 64 (thalf) / 128 (tfull)`**, và **`Cov NormRecall@8 = n_valid / min(K, G_q)`** tại [knowledge.py](../../src/metrics/knowledge.py#L203), KHÔNG phải `Macro Recall@8`!)*

| Cấu hình (`WS5`) | `Inf NFE` | `Inf SVP ↑` | `Inf Clean ↑` | `Rep4% ↓` | **`Cov NormRecall@8 ↑`** | `Short24 Comp ↑` (`NFE`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `c00_thalf` (nền `maskgit_plus`) | `48.0` | `0.082 / 0.062` | `0.806 / 0.787` | `0.7 / 0.1` | `0.167 / 0.158` | `0.917 / 1.000` (`64.0`) |
| `c11_thalf` (`EOSER+TAPS`-like) | `48.0` | `0.139 / 0.096` | `0.787 / 0.838` | `7.0 / 2.7` | `0.123 / 0.117` | `0.604 / 0.865` (`64.0`) |
| `const05_tfull` (chặn EOS) | `96.0` | `0.076 / 0.051` | `0.700 / 0.656` | `7.0 / 5.1` | `0.227 / 0.185` | `0.141 / 0.005` (`128.0`) |
| `on_on_thalf` (chặn EOS) | `48.0` | `0.092 / 0.072` | `0.781 / 0.731` | `5.8 / 4.4` | `0.223 / 0.179` | `0.115 / 0.005` (`64.0`) |
| `ltr_thalf` (trái → phải) | `48.0` | `0.150 / 0.106` | `0.812 / 0.700` | `5.9 / 10.7` | `0.192 / 0.154` | — |
| `AR Llama / Qwen (T=1.0)` | — | `0.178 / 0.149` | `0.981 / 0.988` | `0.5 / 0.2` | `0.279 / 0.210` | `0.865 / 0.995` |

### 2.1B. Gen 1 (`Phase B2`) — `val_unseen 20q`, `K=8`, `T=0.6`, `Inf L=128/T=64`, `Short32 L=64/T=32`, `seed 42`

Nguồn: [PHASE_B2_REPORT.md](../../results/phase_b2/PHASE_B2_REPORT.md). *(Dùng **`Cov Macro Recall@8 = n_valid / G_q`**, chuẩn hóa xuyên suốt từ đây tới Phase C.)*

| Cấu hình (`Phase B2`) | `Inf SVP ↑` | `Inf Clean ↑` | `Rep4% ↓` | `Cov Grps ↑` | **`Cov Macro Recall@8 ↑`** | `Cov Acc ↑` | `Short32 Comp ↑` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `s0_c0_det` (`Strict TPP Det`) | `0.107 / 0.112` | `0.831 / 0.875` | `0.31 / 0.13` | `27 / 23` | `0.083 / 0.084` | `0.606 / 0.631` | `0.948 / 0.979` |
| `s0_c1_sncoe` | `0.118 / 0.141` | `0.750 / 0.856` | `0.13 / 0.25` | `30 / 26` | `0.085 / 0.076` | `0.594 / 0.644` | `0.948 / 0.969` |
| `s1_c0_sas` | `0.094 / 0.102` | `0.744 / 0.794` | `5.04 / 4.20` | `24 / 27` | `0.076 / 0.074` | `0.619 / 0.581` | — |
| `s1_c1_full` (`SAS+SNCOE`) | `0.109 / 0.101` | `0.738 / 0.731` | `5.07 / 4.66` | `28 / 34` | `0.081 / 0.088` | `0.594 / 0.500` | `0.688 / 0.708` |
| `base_pl20` (`Strict TPP + PL20`) | `0.130 / 0.162` | `0.794 / 0.900` | `0.37 / 0.46` | `37 / 29` | `0.098 / 0.080` | `0.625 / 0.600` | `0.922 / 0.969` |
| `AR Llama / Qwen (T=0.6)` | `0.151 / 0.118` | `0.950 / 0.994` | `0.87 / 0.17` | `32 / 22` | `0.084 / 0.069` | `0.575 / 0.662` | `0.859 / 1.000` |

### 2.2. Gen 2 (`Stage II-C & II-D`) — Đa seed `42/101/202` trên `val_unseen 20q`, `K=8` + Transfer

Nguồn: [PHASE2C_REPORT.md](../../results/stage2_phase2c/PHASE2C_REPORT.md), [PHASE2D_REPORT.md](../../results/stage2_phase2d/PHASE2D_REPORT.md) và [STAGE2_FREEZE_AND_PREREG_AMENDMENT.md](../../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md).

| Mô hình | Nhánh | `Inf SVP` (3-seed) | `ΔSVP vs Det / PL15` (`p_holm`) | `ΔClean vs PL15` | `Cov Grps` (`101/202`) | `Cov ΔRec` (`101/202`) | `Cov ΔAcc` (`101/202`) | `Short32` (3-seed) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dream** | `b0_det` | `0.0987` | — | — | `22.5` | — | — | — |
| **Dream** | `pair_pl15` | `0.1369` | `+0.0381` vs Det (`0.0254`) | — | `32.0` | — | — | — |
| **Dream** | **`m3_rac318`** | **`0.1476`** | **`+0.0489`** (`0.0136`) / `+0.0108` (`0.2099`) | **`+5.42 pp`** `[+0.83, +10.63]` | `30.0` | `+0.0144` vs Det (`p=0.067`) | `+2.19 pp` vs Det | **`0.936`** (`0.917/0.958/0.932`) |
| **LLaDA** | `b0_det` | `0.1212` | — | — | `22.0` | — | — | — |
| **LLaDA** | `pair_pl15` | `0.1435` | `+0.0223` vs Det (`0.1935`) | — | `25.0` | — | — | — |
| **LLaDA** | **`m3_rac318`** | **`0.1653`** | **`+0.0441`** (`0.0265`) / **`+0.0219`** (`0.0268`) | **`+5.00 pp`** `[+1.04, +9.17]` | **`28.5`** | `+0.0096` vs Det / **`+0.0064`** vs PL15 (`p=0.031`) | `-1.56 pp` vs Det | **`0.965`** (`0.984/0.953/0.958`) |

- **Ablation `U_add` vs `M3 Joint` (`InfChat s101`):** `|ΔSVP| ≤ 0.0006` (`p=1.0000`), `Clean` giống hệt (`0.881` Dream, `0.931` LLaDA). Lưu ý kiểm toán [SW_VCD_AUDIT.md](SW_VCD_AUDIT.md): ablation này mới tắt survival ở **`U`**, vẫn giữ survival ở **`R`**.
- **Transfer zero-tuning sang Block Diffusion (`block_length=32`, `InfChat s101`):** `SDAR-8B-Chat-b32` đạt `Clean` `0.912 → 0.969` (`+5.63 pp [+0.63, +11.87]`), `SVP` `0.1503 → 0.1684` (`+0.0182`, `p=0.1969`); `LLaDA2.0-mini` giữ `Clean` `0.994 → 0.981` (`-1.25 pp`), `SVP` `0.1592 → 0.1576` (`-0.0017`, `p=0.8266`).

### 2.3. Gen 3 (`Stage II-F3`) — `val_unseen 20q`, `seed 404/505` (Độ chính xác gốc từ `stage2f_summary.json`)

Nguồn: [stage2f_summary.json](../../results/rcd_overnight/validation_0.05/stage2f_summary.json) và [04_PHASE_II_RESEARCH_LOCK.md](04_PHASE_II_RESEARCH_LOCK.md). *(Ghi 5 chữ số thập phân cho `SVP`/`Cond Dissim` và 3 chữ số cho `Recall@8` để khớp nguyên trạng khóa Phase II.)*

| Arm | `Inf SVP ↑` (`D / L`) | `Inf Clean ↑` | `P(both) ↑` | `Cond Dissim ↑` (`D / L`) | `Cov Recall@8 ↑` (`D / L`) | `Cov Acc ↑` (`D / L`) | `Cov Grps ↑` | `Short24 ↑` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b0_det` | `0.10545 / 0.13760` | `0.794 / 0.875` | `0.755 / 0.805` | `0.15095 / 0.17610` | `7.851% / 6.546%` | `59.38% / 64.68%` | `26.0 / 20.5` | `0.9088 / 0.9583` |
| `b1_pl15` | `0.12480 / 0.14940` | `0.791 / 0.872` | `0.671 / 0.772` | `0.18505 / 0.19560` | `8.216% / 7.053%` | `60.31% / 60.31%` | `30.0 / 23.0` | `0.9323 / 0.9636` |
| `b2_m3_rac318` | `0.14690 / 0.15430` | `0.863 / 0.906` | `0.783 / 0.828` | `0.20235 / 0.18695` | `9.236% / 6.635%` | `60.63% / 60.32%` | `34.0 / 21.0` | `0.9193 / 0.9583` |
| `a2_cp15_risk18` | `0.13020 / 0.15370` | `0.825 / 0.897` | `0.713 / 0.808` | `0.19735 / 0.18815` | `8.954% / 7.490%` | `61.25% / 62.81%` | `32.0 / 26.0` | — |
| `q_ctrl` (`F3`)* | `0.14140 / 0.17010` | `0.837 / 0.928` | `0.746 / 0.863` | `0.20910 / 0.19155` | `9.371% / 7.511%` | **`64.06%`** `/ 61.87%` | `34.0 / 25.5` | — |
| `rcd_win` (**RCD-05**) | `0.15100 / 0.15890` | `0.887 / 0.922` | `0.796 / 0.855` | `0.19485 / 0.18315` | `9.338% / 7.750%` | `62.19% / 59.69%` | `33.0 / 27.0` | `0.9037 / 0.9375` |
| `egi` (repo) | **`0.17870 / 0.17380`** | `0.934 / 0.919` | `0.874 / 0.857` | `0.20350 / 0.21360` | `8.148% / 7.325%` | `50.31% / 46.25%` | `28.5 / 25.5` | `0.7995 / 0.8203` |
| `tlc10` (repo) | `0.16135 / 0.17015` | `0.897 / 0.938` | `0.825 / 0.885` | `0.21050 / 0.19165` | **`10.156% / 8.220%`** | `61.88% / 54.69%` | **`35.0 / 29.5`** | `0.8802 / 0.9479` |

- **`*` Tham số thực tế của `q_ctrl` (`F3`, nạp từ `q_ctrl_calibration.json["by_family"]` theo [run_stage2f_b200.py](../../scripts/run_stage2f_b200.py#L311)):**
  - **Dream (`by_family`):** **`τ' = 0.11875` (sắc HƠN `0.15`)**, **`λ' = 13.75` (nhẹ HƠN `18.0`)** → đạt `CovQA Acc = 64.06%` cao nhất toàn bảng F3!
  - **LLaDA (`by_family`):** **`τ' = 0.195` (mềm HƠN `0.15`)**, **`λ' = 28.0` (mạnh HƠN `18.0`)** → đạt `InfChat SVP = 0.17010` (ngang `TLC10 = 0.17015`) đồng thời giữ `CovQA Acc = 61.87%` (`+7.18 pp` so với `TLC10 = 54.69%`)!
- **Phán quyết cổng F3:** **`KEEP_M3_LOCKED`** (`RCD-05 − M3`: `ΔSVP = +0.0041 / +0.0046`, `p_holm = 1.0`; phân rã đối xứng: **yield `+0.01240 / +0.00703`**, **distance `-0.00832 / -0.00244`**; `Cov ΔAcc CI_low vs Det = -5.00 / -14.37 pp`).
- **Low-NFE (`k=4, 8`, `s404`):** Trên `LLaDA CovQA`, `b0_det` sụp đổ xuống `Acc = 41.88%` (`k=4`) và `38.12%` (`k=8`); `rcd_win` giữ **`61.25%`** ở cả hai (`+19.37` đến `+23.13 pp`), `m3` giữ `57.50% / 55.00%` (`Recall@8 = 8.43%` ở `k=8`). Trên `Dream InfChat`, `b0_det_k8` bất ngờ đạt `SVP = 0.1737` (`Clean 0.944`), cao hơn cả `m3_k8 (0.1639)` và `rcd_win_k8 (0.1544)`.

### 2.4. Gen 4 (`RCD v2 DEV 0.1`) — `pilot 30q`, `seed 101/202`, `88/88` runs (`DIAGNOSTIC_ONLY`)

Nguồn: [rcd_v2_dev_summary.json](../../results/rcd_v2_colab/finish/dev/rcd_v2_dev_summary.json) và [10_RCD_V2_DEV_EVALUATION_REPORT.md](10_RCD_V2_DEV_EVALUATION_REPORT.md). *(`q_ctrl_v2*` hiệu chỉnh riêng theo từng `(model, dataset)`: `dream/covqa = 0.1959 / 21.5548`, `dream/infchat = 0.1754 / 24.5400`, `llada/covqa = 0.2593 / 30.6371`, `llada/infchat = 0.1716 / 28.3587`; seed 202 chạy trên GPU L4 `batch_size=2`.)*

| Arm | `Inf SVP` (`D / L`) | `P(both)` (`D / L`) | `Cond Dissim` (`D / L`) | `Cov Recall@8` (`D / L`) | `Cov Acc` (`D / L`) | `Short24` (`D / L`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rcd_v2`** | `0.1512 / 0.1504` | `0.7333 / 0.7935` | `0.2048 / 0.2127` | `7.27% / 7.36%` | `60.62% / 69.38%` | `91.15% / 96.09%` |
| `b2_m3_rac318` | `0.1434 / 0.1515` | `0.6631 / 0.8000` | `0.2173 / 0.2053` | **`8.19%`** `/ 7.30%` | `62.08% / 68.33%` | `93.49% / 95.57%` |
| `b0_det` | `0.1068 / 0.1166` | `0.5917 / 0.7595` | `0.1894 / 0.1556` | `6.24% / 5.36%` | `60.42% / 70.42%` | `91.93% / 96.09%` |
| `a2_cp15_risk18` | `0.1414 / 0.1383` | `0.6327 / 0.7631` | `0.2126 / 0.1879` | `6.79% / 6.97%` | `59.79% / 68.12%` | `91.93% / 96.88%` |
| `q_ctrl_v2*` | `0.1310 / 0.1422` | `0.6244 / 0.7726` | `0.2019 / 0.2098` | `7.92% /` **`8.72%`** | `61.88% / 66.88%` | — |
| `rcd05` | `0.1480 / 0.1468` | `0.7208 / 0.7929` | `0.2113 / 0.1976` | `7.40% / 8.44%` | `61.88% / 70.00%` | — |
| `b1_pl15` | `0.1319 / 0.1468` | `0.5768 / 0.7595` | `0.2107 / 0.2017` | `7.65% / 7.62%` | `62.29% / 68.12%` | — |
| `egi` (repo) | **`0.2025`** `/ 0.1601` | `0.8506 / 0.7875` | `0.2408 / 0.2058` | `7.46% / 6.88%` | `55.00% / 53.54%` | — |
| `tlc10` (repo) | `0.1653 /` **`0.1604`** | `0.7488 / 0.8280` | `0.2215 / 0.1998` | `7.74% / 8.16%` | **`63.12%`** `/ 66.88%` | — |

*(Lưu ý nhỏ: trong bảng `b2_m3_rac318` Dream DEV, `rcd_v2_dev_summary.json` ghi `62.08%`; kiểm toán độc lập từ `predictions.jsonl` với `match_coverageqa_group_strict_symbols` ra `61.88%` — chênh `1/480` lượt do quy tắc xử lý chuỗi biên giữa hai matcher, không ảnh hưởng kết luận.)*

---

## 3. Bằng Chứng Nhân Quả Đầy Đủ Từ F2 Fixed-Pair Forks (`seed 303`, Cả Hai Mô Hình)

Nguồn: [results/rcd_overnight/dev/STAGE2F_REPORT.md](../../results/rcd_overnight/dev/STAGE2F_REPORT.md). **So sánh đối xứng CẢ `Dream` VÀ `LLaDA`** (sửa thiếu sót của bản `v1.0` chỉ báo cáo LLaDA):

| Thiết kế fork (`seed 303`) | Mô hình | `n_forks (q)` | `Δvalid [95% CI]` | `Δgroups [95% CI]` | `Δequal_hit [95% CI]` | **`Δdifferent\|valid [95% CI]`** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`terminal_conditioning`** | Dream | `240 (30)` | `-2.50 pp [-10.00, +3.33]` | `+0.067 [-0.133, +0.267]` | `+0.021 [-0.129, +0.183]` | `+0.86 pp [-7.80, +9.13]` |
| **`terminal_conditioning`** | **LLaDA** | `240 (30)` | `-4.58 pp [-12.92, +3.33]` | **`+0.633 [+0.333, +0.933]`** | **`+0.613 [+0.329, +0.929]`** | **`+25.91 pp [+13.73, +39.34]`** |
| **`opportunity_timing`** | Dream | `240 (30)` | `+2.08 pp [-1.67, +6.25]` | `+0.133 [-0.100, +0.400]` | `+0.035 [-0.165, +0.267]` | `+3.82 pp [-11.43, +20.42]` |
| **`opportunity_timing`** | **LLaDA** | `240 (30)` | `-2.92 pp [-10.42, +4.17]` | **`+0.467 [+0.167, +0.800]`** | **`+0.400 [+0.100, +0.700]`** | **`+16.52 pp [+3.50, +29.48]`** |
| **`neighbor_exposure`** | Dream | `240 (30)` | `0.00 pp [-4.17, +3.75]` | `-0.033 [-0.300, +0.233]` | `+0.074 [-0.110, +0.282]` | `-4.78 pp [-13.81, +3.48]` |
| **`neighbor_exposure`** | **LLaDA** | `184 (23)` | **`+8.15 pp [+0.54, +19.02]`** | `0.000 [-0.174, +0.174]` | `-0.065 [-0.217, +0.087]` | `-1.88 pp [-8.46, +6.77]` |
| `policy05 / first_binding` | Dream | `104 (13)` | `-1.92 pp [-5.77, 0.00]` | `0.000` | `0.000` | `0.00 pp` |
| `policy05 / first_binding` | LLaDA | `232 (29)` | `-0.43 pp [-1.29, 0.00]` | `+0.069 [0.000, +0.172]` | `+0.069 [0.000, +0.172]` | `+3.06 pp [0.00, +6.63]` |

**Giải thích bất đối xứng Dream ↔ LLaDA:** Trên `LLaDA CovQA`, ~98% canvas là `<eos>` bão hòa nên can thiệp đúng vào `terminal_conditioning` / `opportunity_timing` / `neighbor_exposure` giải phóng hiệu ứng nhân quả khổng lồ (`+16.5` đến `+25.9 pp`). Trên `Dream CovQA`, phân phối nội dung mềm hơn (~75% `<eos>`), nên cùng một mức lệch bước đầu mang hiệu ứng yếu hơn nhiều và cần kiểm soát rủi ro/thời điểm theo trạng thái riêng của từng mô hình.

---

## 4. Mười Hai Phát Hiện Pháp Y & Quy Luật Đã Được Xác Minh (`v2.0`)

1. **Đánh đổi dừng (`D2 Stopping Trade-off`):** Chặn/phạt cứng `<eos>` (`C10`, `const05`, `on_on`, `SAS`) làm sụp đổ `Short24/32` (`0.005–0.708`) và tăng `Rep4` (`4–19%`).
2. **Tách `LCR` khỏi khám phá thứ tự (`D3`):** Replay `LCR Det → Strict TPP Det` tăng chấp nhận tail `4.40×–19.56×`; thêm `PL20` đạt `34.00×–87.19×`. Trên Dream CovQA `Stage II-C` (`14/20` prompt đủ điều kiện), `Det → PL15` nâng $\widehat{D}$ từ `19.74% → 35.91%` (`+16.17 pp [+3.74, +30.57]`).
3. **Bẫy `PL05` & `midrank15`:** `PL05` khóa reweighting (`KL ≤ 0.059`); `midrank15` sụp đổ trên LLaDA CovQA (`ESS = 61.6`, `vis_tail = 0.00741`, kém `4×` so với `PL15 = 0.02863`).
4. **Đảo dấu chéo mô hình của mọi proxy bất định cục bộ:** `H_C` (`+0.685` Dream vs `-0.470` LLaDA), `top2_margin` (`-0.753` vs `+0.340`), `mid.mean_stab` (`-0.331` vs `+0.432`). Cấm dùng ngưỡng entropy/margin tĩnh giống nhau cho hai mô hình.
5. **Độ nhạy ánh xạ RNG:** `LLaDA CovQA s42` lệch **7 nhóm** (`30` vs `23`) chỉ giữa `native_pl15` và `pair_pl15`. Mọi ablation phải ghép RNG và chạy đa seed.
6. **Ảo giác `Yield` vs đa dạng thực chất ($\Delta f$ vs $\Delta D$):** Xuyên suốt `M3`, `RCD-05`, `RCD v2`, mức tăng `SVP` chủ yếu từ `P(both valid)` ($\Delta f$), còn $\Delta D \approx 0$ hoặc âm nhẹ.
7. **[MỚI] Sụp đổ dư thừa của hệ đối ngẫu 5 biến trong `RCD v2`:** Trên `f0_replay/*v2_replay.json`, **4/5 ràng buộc gần như không bao giờ kích hoạt** (`R_add = 0.00%` cả 4 ô; `R_exact = 0.00–1.79%`; `A = 0.00–1.79%`; `C = 0.00–20.00%`), trong khi **trần `KL` gánh tới `49.48–70.00%`** các bước kích hoạt! Hơn nữa, [rcd_v2_sampler.py](../../src/rcd_v2_sampler.py) chứa tới **`145` lệnh đồng bộ host-device** (`.item()/.cpu()/.tolist()`), là thủ phạm trực tiếp gây chậm `+22.1–23.1%` end-to-end trên InfChat dù CUDA kernel chỉ tốn `+0.64–0.72 ms/step`.
8. **[MỚI] Vật lý hai chế độ & nghịch đảo pha giữa Biên EOS và Rẽ nhánh từ vựng:** Trong telemetry 2-seed DEV của `RCD v2`, tốc độ xuất hiện `<eos>` biên (`boundary_eos_event_rate`) **cao gấp `3.2×–7.4×` ở pha `early`** (`0.221–0.348` vs `0.047–0.088` ở `mid/late`), trong khi **cơ hội rẽ nhánh từ vựng $q^\top g$ lại ĐẠT ĐỈNH ở pha `late` (`1.48×–3.53×` cao hơn `early`)**: `dream/infchat` `0.03631 → 0.04880 → 0.12818`, `llada/infchat` `0.05016 → 0.06330 → 0.14908`. Vậy mà `RCD v2` đốt sạch 100% ngân sách ở `step 0.00–0.30` (`n_active = 0` suốt `mid/late`)!
9. **[MỚI] Trôi conditioning (Prop. 3.1) lớn gấp `>100×` rủi ro biên 1 bước:** Đo trực tiếp trên DEV (`s101+s202`), `rcd_v2_mean_r_change` là **`-0.2010`/bước** (`dream/covqa`), **`-0.3201`/bước** (`dream/infchat`), **`-0.0356`/bước** (`llada/covqa`), **`-0.2240`/bước** (`llada/infchat`) — lớn hơn `expected_r` 1 bước (`0.0003–0.0014`) hơn **2 bậc độ lớn**. Trên `dream/covqa s101`, `RCD v2` đẩy `committed_content_occluded_tokens` từ **`0`** (`a2_cp15_risk18`, `rcd05`) lên **`55`** (trong đó **`53/55` xảy ra ở pha `late`**!).
10. **[MỚI] Lỗi kép của `Q_ctrl` offline matching (lệch pha + covariate shift):** Dù khớp F0 offline tới `10^-7`, trên quỹ đạo tự sinh (`rollout_qctrl_matching`), KL tổng của `Q_ctrl v2` vẫn lệch **`-18.9%` đến `-48.8%`**, và ở pha `mid/late` tỷ lệ KL `Q_ctrl / RCD v2` vọt lên **`14.4× / 50.2×`** (`dream/covqa`) và **`283× / 879×`** (`llada/covqa`)!
11. **[MỚI] Lực thống kê `A3` & 2 cơ chế sai số thật trên `CovQA`:** Kiểm toán từ `predictions.jsonl` (`n=30` prompt DEV) cho `SD(ΔAcc) = 11.21–16.09 pp` (`tlc10` LLaDA tới `21.00 pp`) → **`SE = 2.05–2.94 pp`**. Để `CI_low ≥ -3.00 pp` khi hiệu ứng thật bằng `0` (với `SD = 13.5 pp`), **trung vị vượt ngưỡng cần `n ≥ 78` prompt** và **power 80% cần `n ≥ 159` prompt**! Do đó **DEV (`n=30`) và F3 (`n=20`) bị thiếu lực thống kê cấu trúc cho `A3`** (0/7 chính sách ngẫu nhiên qua `A3` trên LLaDA DEV, kể cả `rcd05` với `ΔAcc = -0.42 pp` vẫn bị `CI_low = -4.79 pp`). Đồng thời, giải phẫu các câu rơi sâu `-37.5` đến `-50.0 pp` lộ diện 2 lỗi cụ thể: (a) **lai ghép thực thể (`Chimera`)** do giả thiết factorized marginals `A2` (`covqa_096`, LLaDA `rcd_v2`: `'Carl Owens'` trộn `"Carl Lewis"` + `"Jesse Owens"`); (b) **cắt cụt dưới từ (`Sub-word truncation`)** do `<eos>` sớm (`covqa_015`, Dream `rcd_v2`: `'M'`, `'Van'`).
12. **Bộ chuẩn đối chứng chính thức đã sẵn sàng:** 5 repo gốc trong `third_party/` ([MANIFEST.json](../../third_party/MANIFEST.json)) cùng wrapper ([src/official_baselines/](../../src/official_baselines)) và [official_baselines_b200.yaml](../../configs/official_baselines_b200.yaml) đã sẵn sàng để Gen 5 so sánh sòng phẳng với `official_tlc`, `official_tct`, `official_srd`, `official_daedal`, `official_taps`, `official_eoser` và `egi_paper`.

---

## 5. Ma Trận Khoảng Trống Theo Khóa Nghiên Cứu (`04_PHASE_II_RESEARCH_LOCK.md`)

| Ứng viên | `A1` (vs Det) | `A2` (vs M3, Holm) | `A3` (Recall & NI Acc trên `n=20/30`)* | `A4` (Short & Rep4) | `B1` (Equal-hit + Fork) | `B2` ($\Delta D$ hỗ trợ chung) | `C1` (SVP top) | `C2` (Recall top) | Overhead vs M3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b1_pl15` | Đạt | Trượt | Thiếu lực / bất ổn | Đạt | — | Yếu | Thua `EGI/TLC` | Thua `TLC` | Nhanh hơn |
| **`b2_m3_rac318`** | **Đạt** | Mốc (`0`) | Trượt NI `LLaDA` | **Đạt** | — | Mốc (`0`) | Thua `EGI/TLC` | Thua `TLC` (5/6 ô) | Chuẩn (`1.0×`) |
| `a2_cp15_risk18` | Đạt | Trượt | Thiếu lực / bất ổn | Đạt | Đối chứng `P` | Yếu | Thua `EGI/TLC` | Thua `TLC` | Nhanh hơn |
| `q_ctrl` (`F3` / `v2*`) | Đạt | Chưa ổn định | Khá (`F3` D `64.06%`) | Chưa chạy | Đối chứng | Gần `0` | Khá (`LLaDA F3`) | Cao (`DEV LLaDA`) | Tương đương |
| `rcd05` (`F3`) | Đạt | Trượt (`p_holm=1.0`) | Trượt (`-5.0/-14.4 pp`) | Đạt | Trượt (fork yếu) | Âm nhẹ vs M3 | Thua `EGI/TLC` | Thua `TLC` | Chậm nhẹ |
| `rcd_v2` (`DEV`) | Đạt | Trượt (`0.795/0.864`) | Trượt (`-4.58/-6.25 pp`) | Đạt | Thiếu F2 (`s303`) | Gần `0` / âm | Hạng `3/5` | Hạng `6/6` (D), `4/6` (L) | **`+22–23%`** |

*\*Ghi chú quan trọng cho co-author:* Với `SD(ΔAcc) ≈ 13.5 pp`, ngay cả thuật toán có `ΔAcc` thật bằng `0` cũng chỉ có ~`50%` cơ hội qua `CI_low ≥ -3 pp` tại `n=78`; trên DEV (`n=30`) nên tối ưu đồng thời **điểm ước lượng `ΔAcc`** và **giảm `SD(ΔAcc)`** (giảm chimera & cắt cụt), rồi kiểm định `A3` nghiêm túc ở **Phase C (`n=95`)**.

---

## 6. Bản Thiết Kế & Lộ Trình 5 Bậc Cho Thế Hệ Tiếp Theo (Gen 5 Blueprint)

### Bốn trụ cột thiết kế Gen 5 (trích xuất trực tiếp từ bằng chứng §3–§4)
1. **Đa bước theo vật lý hai chế độ (Multi-Step Two-Regime Schedule):** Thay vì đốt sạch 1 phát ở bước `0.00–0.30`, phân bổ ngân sách KL nhẹ liên tục ở **cả 3 pha**:
   - Pha `early`: **ưu tiên bảo vệ biên EOS & chống khóa sớm** (`boundary_eos_event_rate` cao nhất `3.2×–7.4×`), nhắm vào `terminal_conditioning` / `opportunity_timing`.
   - Pha `mid/late`: **khai thác rẽ nhánh từ vựng & chặn cắt cụt muộn** ($q^\top g$ đạt đỉnh `1.48×–3.53×`, `53/55` token bị che trên `dream/covqa` xảy ra ở `late`!).
2. **Tối ưu đơn biến thuần GPU (`1D KL-capped Tilt`, `0` host-device sync):** Bỏ hệ đối ngẫu 5 biến dư thừa (4/5 ràng buộc `0–1.8%` binding) và xóa sạch `145` lệnh `.item()/.cpu()/.tolist()`, đưa `ΔWall` về **`≤ +5%`** so với `M3`.
3. **Điểm rẽ nhánh đơn điệu chống nhiễu đuôi (`s_mono`) + Hiệu chuẩn nhiệt độ tự thích nghi (`ESS-τ_t`):**
   $$s_{\mathrm{mono}}(i) = b_i\,\ell_i^2\left(1 - \frac{x_1}{\ell_i}\right)\frac{2x_2}{x_1 + x_2}$$
   (Khử nhiễu đuôi `0.7 + 30×0.01 → 0.00845` mà **không** phạt $n^{-1/2}$ câu rộng `100×0.01 → 0.990` như `RCD v2 = 0.02814` — chi tiết §4.2 của báo cáo `12`). Kết hợp điều chỉnh `τ_t` theo mật độ slot nội dung / `ESS` (giải thích bất đối xứng Dream `τ'=0.11875` vs LLaDA `τ'=0.195, λ'=28.0` ở F3!).
4. **Chống lai ghép thực thể (`Chimera-Safe Parallel Penalty`):** Khai thác **DP 1-bit `E[j,b,z]` (`O(kM)`)** đã chứng minh khả thi trong [RCD_METHOD_SPEC.md](RCD_METHOD_SPEC.md#L172) để phạt việc mở khóa **đồng thời hai slot từ vựng bất định liền kề** trong cùng một bước $S_t$ — đánh thẳng vào lỗi `'Carl Owens'` (`Theorem 2` Total Correlation) và giảm `SD(ΔAcc)`.

### Quy trình thực thi 5 bậc (Tuân thủ `04_PHASE_II_RESEARCH_LOCK.md`)
1. **Rung 1 — Zero-GPU Forensics hoàn thiện (tuỳ chọn mở rộng):** Audit danh tính token ở các slot $g_j$ / $s_{\mathrm{mono}}$ cao bước 0–10 và đo tỷ lệ chimera/cắt cụt trên toàn bộ `30q` DEV (`M3`, `TLC10`, `Q_ctrl`, `RCD v2`).
2. **Rung 2 — Chứng minh §5 & Unit Test CPU:** Viết phương trình chính xác + chứng minh 7 thuộc tính bắt buộc trong [04_PHASE_II_RESEARCH_LOCK.md](04_PHASE_II_RESEARCH_LOCK.md); kiểm thử DP 1-bit `E[j,b,z]` và 1D KL-cap đối chiếu liệt kê đầy đủ trên canvas nhỏ (`pytest`).
3. **Rung 3 — F0 Replay + Phase-Matched `Q_ctrl` + F2 Forks (`seed 303`):** Bắt buộc **khớp `Q_ctrl` theo từng pha `early/mid/late` (on-policy check)**, kiểm tra giảm chimera và `ΔU(m) > 0` trên cả Dream lẫn LLaDA.
4. **Rung 4 — Sàng lọc DEV (`30q`, `s101/202`, `K=8`):** Đối chiếu với `M3`, `Q_ctrl`, biến thể repo (`TLC10`, `EGI`) **và bộ official baselines** (`official_tlc`, `official_tct`, `official_srd`, `official_daedal`, `official_taps`, `official_eoser`, `egi_paper`).
5. **Rung 5 — Đóng băng 1 ứng viên & Xác nhận độc lập 1 lần:** Chỉ khi thắng rõ trên DEV mới khóa 1 tập prompt độc lập ngoài `F3 (404/505)` và ngoài `Phase C` trước khi bàn mở khóa `Phase C`.

---

## 7. Biên Bản Kiểm Toán & Hiệu Đính (`v1.0 → v2.0`, 20/12/2026)

| Hạng mục sửa / bổ sung | Trong bản `v1.0` | Trong bản **`v2.0` (đã kiểm toán chéo)** | Nguồn đối chiếu gốc |
| :--- | :--- | :--- | :--- |
| 1. Xung đột ký hiệu | Ghi `$K=2$` cho `RAC` (trùng `$K=8$` draws) | Sửa thành **`$k=2$`** (quy ước rõ $k$ vs $K$) | [04_PHASE_II_RESEARCH_LOCK.md](04_PHASE_II_RESEARCH_LOCK.md) |
| 2. Gộp `WS5` & `Phase B2` | Gộp chung 1 bảng `Cov Recall` (lẫn `NormRecall` & `Macro Recall`, lẫn `NFE 48/96` & `64`) | Tách thành **Table 2.1A (`WS5 NormRecall@8`)** và **Table 2.1B (`B2 Macro Recall@8`)** | [WS5_COMPLETE_REPORT.md](../../results/phase_a5_ws5/WS5_COMPLETE_REPORT.md), [knowledge.py](../../src/metrics/knowledge.py#L203) |
| 3. Quy kết sai tham số `Q_ctrl` | Nói chung `τ'=0.17–0.26, λ'=21.6–30.6` cho cả `F3` lẫn `DEV` | Tách rõ **`F3 Q_ctrl` (`by_family`: Dream `0.11875/13.75`, LLaDA `0.195/28.0`)** vs **`DEV Q_ctrl v2`** | [stage2f_summary.json](../../results/rcd_overnight/validation_0.05/stage2f_summary.json), [run_stage2f_b200.py](../../scripts/run_stage2f_b200.py#L311) |
| 4. Báo cáo F2 fork thiếu Dream | Chỉ trích 3 dòng `LLaDA` | Bổ sung **bảng đầy đủ cả `Dream` & `LLaDA` (8 hàng)** kèm `[95% CI]` | [dev/STAGE2F_REPORT.md](../../results/rcd_overnight/dev/STAGE2F_REPORT.md) |
| 5. Làm tròn F3 & thêm 6 phát hiện mới | Làm tròn 4 số thập phân; thiếu kiểm toán ràng buộc, pha, `r_change`, `145` syncs, power `A3`, chimera | Ghi đúng 5/3 số thập phân + **bổ sung đầy đủ 6 phát hiện pháp y mới (§4.7–§4.11)** | [rcd_v2_dev_summary.json](../../results/rcd_v2_colab/finish/dev/rcd_v2_dev_summary.json), `f0_replay/*v2_replay.json`, `predictions.jsonl` |

---

## 8. Phụ Lục — Chỉ Mục Nguồn Dữ Liệu & Mã Nguồn

- **Báo cáo đồng hành toán học:** [12_MATHEMATICAL_AUDIT_AND_ASSUMPTIONS_POSTMORTEM.md](12_MATHEMATICAL_AUDIT_AND_ASSUMPTIONS_POSTMORTEM.md)
- **Thực nghiệm gốc:** [WS5_COMPLETE_REPORT.md](../../results/phase_a5_ws5/WS5_COMPLETE_REPORT.md) · [PHASE_B2_REPORT.md](../../results/phase_b2/PHASE_B2_REPORT.md) · [STAGE1_PREMETHOD_REPORT.md](../../results/stage1_premethod/STAGE1_PREMETHOD_REPORT.md) · [PHASE2A_REPORT.md](../../results/stage2_phase2a/PHASE2A_REPORT.md) · [PHASE2B2_REPORT.md](../../results/stage2_phase2b2/PHASE2B2_REPORT.md) · [PHASE2C_REPORT.md](../../results/stage2_phase2c/PHASE2C_REPORT.md) · [PHASE2D_REPORT.md](../../results/stage2_phase2d/PHASE2D_REPORT.md) · [STAGE2_FREEZE_AND_PREREG_AMENDMENT.md](../../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md) · [dev/STAGE2F_REPORT.md](../../results/rcd_overnight/dev/STAGE2F_REPORT.md) · [validation_0.05/STAGE2F_REPORT.md](../../results/rcd_overnight/validation_0.05/STAGE2F_REPORT.md) · [stage2f_summary.json](../../results/rcd_overnight/validation_0.05/stage2f_summary.json) · [10_RCD_V2_DEV_EVALUATION_REPORT.md](10_RCD_V2_DEV_EVALUATION_REPORT.md) · [rcd_v2_dev_summary.json](../../results/rcd_v2_colab/finish/dev/rcd_v2_dev_summary.json)
- **Kiểm toán & đặc tả:** [SW_VCD_AUDIT.md](SW_VCD_AUDIT.md) · [RCD_SCIENTIFIC_REVIEW_2026-12-16.md](../RCD_SCIENTIFIC_REVIEW_2026-12-16.md) · [RCD_METHOD_SPEC.md](RCD_METHOD_SPEC.md) · [05_RCD_V2_METHOD_SPEC.md](05_RCD_V2_METHOD_SPEC.md) · [04_PHASE_II_RESEARCH_LOCK.md](04_PHASE_II_RESEARCH_LOCK.md)
- **Mã nguồn & Official Baselines:** [ws5_samplers.py](../../src/ws5_samplers.py) · [llada_sampler.py](../../src/llada_sampler.py) · [block_order_sampler.py](../../src/block_order_sampler.py) · [rac_sampler.py](../../src/rac_sampler.py) · [rcd_sampler.py](../../src/rcd_sampler.py) · [rcd_v2_sampler.py](../../src/rcd_v2_sampler.py) · [MANIFEST.json](../../third_party/MANIFEST.json) · [official_baselines_b200.yaml](../../configs/official_baselines_b200.yaml)
