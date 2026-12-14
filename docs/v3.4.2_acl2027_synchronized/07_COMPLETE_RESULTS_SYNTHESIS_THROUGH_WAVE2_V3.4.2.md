# Báo cáo Tổng hợp Toàn diện Kết quả Nghiên cứu V3.4.2 (Phase A → Hết Wave 2)

> [!IMPORTANT]
> **STAGE I PRE-METHOD CLOSURE ADDENDUM (`2026-12-12`, V3.4.3):** Tài liệu `07_` dưới đây là bản tổng hợp lịch sử đến hết Wave 2. Toàn bộ các lỗi code–paper fidelity, cập nhật số liệu mới từ Colab A100 (`22 BF16 runs + 2 Matched-State Replay runs`, `11.01 CU`, số dư còn **`161.17 CU`**), Calibration `Option A` (`n=100`, 5 seeds, `distinct_k_valid`), `Short32`, `DAEDAL` per-task NFE, và lý do **chưa khóa Method `Strict TPP + PL(0.20)`** trước Giai đoạn II đã được đóng chính thức tại **[09_STAGE1_PREMETHOD_CLOSURE_REPORT.md](09_STAGE1_PREMETHOD_CLOSURE_REPORT.md)** và cập nhật đồng bộ trong **[MANUSCRIPT_V3.4.2_DRAFT.md](MANUSCRIPT_V3.4.2_DRAFT.md)** (`110 / 110` tests pass, `0 / 145 test_unseen`, `0 / 30 short_test_30`).

> **Tài liệu:** [07_COMPLETE_RESULTS_SYNTHESIS_THROUGH_WAVE2_V3.4.2.md](07_COMPLETE_RESULTS_SYNTHESIS_THROUGH_WAVE2_V3.4.2.md)
> **Phiên bản & Đích đến:** `V3.4.2` *(Historical Snapshot End-of-Wave 2; xem Stage I Closure tại `09_`)* — ACL 2027 Main Conference (Special Theme Track: *Homogenization and Knowledge Collapse in LLMs*)
> **Phạm vi dữ liệu đã đóng:** **Phase A (`Card 1/2`, `Task 5A/5B`, `Gate M0-B`, `WS-2`, `WS-3/E7`) + Wave 0 (`0 CU`) + Wave 1 (`Gate B1`, 34 Native BF16 runs) + Wave 2 (`Phase B2`, 24 Native BF16 runs + `Option A` Calibration `0 CU`)** | *(Stage I.2 tiếp theo được chốt ở `09_`)*
> **Ranh giới chưa chạm (`ZERO LEAKAGE`):** `test_unseen (145q: 95 CovQA + 50 InfChat)` = **`0 / 145`**, `data/short_test_30.jsonl` = **`0 / 30`** | Số dư Colab A100 hiện tại sau Stage I.2: **`161.17 CU`** (`0` active sessions) | Unit tests: **`110 / 110` PASS (`37.28s`)**.

---

## 1. Bảng Điều khiển Tiến độ & Tài nguyên (*Executive Dashboard*)

| Hạng mục / Mốc | Trạng thái | Quy mô thực nghiệm đã hoàn thành | Phần cứng & Chi phí | Kết luận / Quyết định đã khóa |
| :--- | :---: | :--- | :--- | :--- |
| **Phase A & Stage 1 (`Card 1/2`, `Gate M0`, `WS-2`, `WS-3/E7`)** | **ĐÃ ĐÓNG** | `20` run `Card 1 (K=8)`, `8` run `K=32`, `16` run `Card 2`, `6` dLLM `Step-1 Entropy Probe`, `WS-2` (`fm4_30`), `WS-3/E7` (`40/40` prompts) | A100-40GB BF16 (Đã chốt trước) | Xác lập 3 hiện tượng nền: Base reachability gap, EOSER trade-off xuyên tác vụ, & latent entropy tại `Pos0` vẫn cao (`4.16–5.51` raw bits). |
| **Wave 0 (`Code, Metrics & Guardrails`)** | **ĐÃ XONG** | Sửa `earliest` vs `boundary` EOS, per-draw `eos_before_pos0_rate`, length-stratified `H_order` & $D_t$, $N_{\mathrm{informative}}$ rarefaction, NI `-0.03`, `--rank-temperature` (pre-top-p), `alg="strict_tpp"`, candidate acceptance $\hat{a}(B)$ + local $d_t$, `data/short_test_30.jsonl` | Local CPU / Tesla T4 (`0 CU`) | `104 / 104` unit tests xanh. Không rò rỉ `test_unseen` / `short_test_30`. |
| **Wave 1 (`Gate B1 — Causal Disentanglement`)** | **ĐÃ XONG** | **`34` Native BF16 runs** trên `val_unseen`: Panel B1-A clean `LCR vs Strict TPP × Order` (`0` x0-EOSER), Panel B1-B (`InfChat` + `LLaDA2.0-mini`), và **8 ô uniform pre-top-p** `T_rank × T_sample × Order` trên `LLaDA-Inst` (`K=8` + lát cắt `K=32`) + `DeBERTa` NLI | Colab A100 (`24.95 CU`, ~7,162s session) | Bác bỏ `SAS-Pos0` (`pos0_eos_rate = 0.000`; `<eos>` sớm nằm ở `pos >= 1`). Xác nhận **`Strict TPP + PL(0.20)`** vượt `LCR` sạch sẽ (`Dream 37 vs 31`, `LLaDA InfChat SVP 2.6×`), và `Rank × Order` (`p = 0.0485`). |
| **Wave 2 (`Phase B2 + Option A + Gate B`)** | **ĐÃ XONG** | **`24` Native BF16 runs** trên `val_unseen` + `short_suite`: `2×2` `SAS-Commit × SN-COE`, LOO `LCR`, `EGI`, `PL(0.05)`, chuyển giao `LLaDA2.0-mini` & `SDAR-8B-Chat-b32`; `E6 V2` Audit + `GeoPPL` + **Hiệu chuẩn `Option A` trên `NoveltyBench`** | Colab A100 (`17.57 CU` + `0.79 CU` settle) + Local T4 (`0 CU`) | **GATE B VERDICT (`Scenario B/C Hybrid`):** Loại bỏ `SAS-Commit` (vi phạm `Rep4` & `ShortComp`) & `SN-COE` (thua `PL 0.20`). **Khóa `Strict TPP + Order (PL 0.20)`** (`0` extra NFE) + **Khóa `Option A` Multi-Evaluator Stack** cho Wave 3. |
| **Wave 3 (`Phase C Confirmatory`)** | **CHỜ THỰC THI** | `test_unseen (95 CovQA + 50 InfChat)` + `short_test_30 (30q)` cho đồng thời Mechanism (`C3`, `C4`, `C5a/b/c`) và Method (`C6`) + kiểm toán `Option A` | **Còn `25.82 CU`** (`0` active sessions) | Đã khóa Pre-Registration (`gate_b_pre_registration_lock.json`), 3 Holm families & Joint Success Criterion (`ΔRecall>0 p_holm<.05` & `CI_low(ΔAcc) >= -0.03`). |

> [!IMPORTANT]
> **Nguyên tắc Bất biến (*Single-Source-of-Truth*):** Toàn bộ số liệu dưới đây được kiểm tra đối chiếu trực tiếp từ JSON kết quả gốc (`matched_temp_report.json`, `card1_geoppl_summary.json`, `trajectory_mechanisms.json`, `gate_b1_report.json`, `gate_b1_inf_nli.json`, `phase_b2_report.json`, `phase_b2_e6_v2_audit.json`, `phase_b2_nli_geoppl_summary.json`, `option_a_calibration_report.json`, `gate_b_pre_registration_lock.json`). Đã chỉnh đồng bộ `InfChat T=0.6 GeoPPL` về đúng số JSON (`Dream C00 39.76 → C10 12.58`; `LLaDA C00 43.83 → C10 10.10`).

---

## 2. Bản đồ Câu chuyện Khoa học (*Mechanism-Centric Story Map*)

```text
[PHENOMENON -- Discovery 1]
Base & Instruct dLLMs mat 47-60% valid-answer groups o matched temperature;
C10 T=0.6->1.0 khien Dream dong bang 22->22 (Qwen-Inst AR 26->49, Llama-Inst AR 47->86).
          |
          v
[STOPPING PARADOX -- Discovery 2]
EOSER (C10) giup open-ended yield (Short<12w: 65%->31%), nhung cat CovQA & day Rep4 6.43%.
Wave 0 tach timing: Pos0 khong mang <eos> (pos0_eos_rate=0.000); <eos> som o pos>=1
(buoc 1.0-1.3) bop nghet slot dau thanh '.' / '"'. Dream+TAPS: P(stop@0) vot >110x-186x.
          |
          v
[UNIFYING MECHANISM -- Discovery 3: Confidence-Role Entanglement]
p_commit(v | i, z_t) ~ p_sample(v | i, z_t) * a_t(i, v)
Cung 1 policy ganh cheo 4 vai: LCR loc tail token (M1), <eos> spillover (M2), T_rank (M3),
va thu tu tat dinh. Gate M0 chung minh trong so khong mat entropy (4.16-5.51 raw bits).
          |
          v
[WAVE 1: GATE B1 CAUSAL DISENTANGLEMENT (34 BF16 Runs)]
- Tach sach x0 (Panel B1-A/B): Strict TPP + PL(0.20) tang tail a_hat (0.003->0.015), CovQA 25->37,
  InfChat SVP 0.082->0.130 (Dream, p=.0123) & 0.062->0.162 (LLaDA, p=.0002, NLI 3.20->5.05).
- 8 o Pre-Top-P: Rank x Order co y nghia (I=+0.0125, p=.0485); T_rank=1.0 ha d_t .560->.288.
          |
          v
[WAVE 2: PHASE B2 FACTORIAL + GATE B PRUNING (24 BF16 Runs + Option A)]
- Loai SAS-Commit (Rep4 4.20-6.31%, ShortComp 0.688-0.708) & SN-COE (thua PL 0.20: 30 vs 37).
- Khoa toi gian: Strict TPP + Fixed PL(0.20) (0 extra NFE) -> Dream 37, LLaDA 29, LLaDA2 23, SDAR 26.
- Option A (0 CU): DeBERTa-NB (.800), DeBERTa-NLI (0/805 syn.), Mistral partition_pairwise (.668 Shuf).
          |
          v
[WAVE 3: CONFIRMATORY PHASE C (test_unseen 145q + short_test_30, 25.82 CU) -- LOCKED]
```

![Fig 1: Confidence-Role Entanglement & Empirical-Science Pipeline](./figures/fig1_framework_commitment_kernel_v342.png)

---

## 3. Tổng hợp Kết quả Chi tiết Theo Từng Discovery & Wave

### 3.1. Discovery 1 — Khoảng cách Reachability trên Base Model & Bất đối xứng Nhiệt độ (`Card 1`)

*Nguồn kiểm chứng:* [`matched_temp_report.json`](../../results/phase_b_matched_temp/matched_temp_report.json), [`card1_geoppl_summary.json`](../../results/phase_b_matched_temp/card1_geoppl_summary.json).

**Bảng S1 — So sánh Base & Instruct dLLM vs. AR Twins tại Matched Temperature (`val_unseen`, `K=8` & `K=32`)**

| Cặp Model (`val_unseen`) | `T` | `Base` Grps (`dLLM` / `AR`) | `ΔRecall@8 [95% CI]` | `p_raw` / `p_holm` | `Raref ΔGrps` (`N_comm`/`N_inf`) | `Inst C00 / C10` vs `AR` (`K=8`) | `K=32` Grps (`C10` vs `AR`) | `InfChat GeoPPL` (`Base dLLM`/`AR`) |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dream-Base` vs `Qwen-Base` | `0.6` | **17 / 43** | `-0.053 [-0.074, -0.032]` | `0.0006` / **`0.0084`** | `-0.65` (`14`/`12`) | `25 / 22` vs `22` | `29` vs `26` | `21.34` / `10.70` |
| `LLaDA-Base` vs `Llama-Base` | `0.6` | **21 / 44** | `-0.046 [-0.072, -0.020]` | `0.0044` / `0.0528` | `-0.43` (`12`/`11`) | `22 / 17` vs `32` | `22` vs `47` | `17.74` / `10.00` |
| `Dream-Base` vs `Qwen-Base` | `1.0` | **23 / 50** | `-0.051 [-0.101, +0.008]` | `0.0798` / `0.5585` | **`-0.87`** (`15`/`14`) | `31 / 22` vs `32` | `31` vs `49` | `23.01` / `12.49` |
| `LLaDA-Base` vs `Llama-Base` | `1.0` | **27 / 56** | `-0.058 [-0.087, -0.029]` | `0.0007` / **`0.0091`** | **`-0.79`** (`13`/`11`) | `30 / 23` vs `43` | `37` vs **`86`** | `21.66` / `10.74` |

**Điểm cốt lõi của Discovery 1:**
- **Thiếu hụt có trước alignment:** Trước mọi SFT/DPO/RLHF, Base dLLM chỉ đạt **40%–54%** số nhóm đáp án hợp lệ so với AR Base tương đồng trên `CoverageQA` ở cả `T=0.6` và `T=1.0`, đồng thời giữ nguyên chênh lệch trên `Equal-Hit Rarefaction` (`-0.43` đến `-0.87` nhóm/prompt trên `N_informative = 11–14`).
- **Bất đối xứng khi nâng nhiệt độ (`0.6 → 1.0`):** Hai AR Instruct mở rộng mạnh ở `K=8` và `K=32` (`Qwen 26→49`, `Llama 47→86`, `ΔRecall = +0.020`), trong khi `Dream C10` đóng băng hoàn toàn ở `K=8` (`22 → 22`, `ΔRecall = +0.0001, p = 1.0000`) và chỉ tăng nhẹ `29 → 31` tại `K=32`.

![Fig 2: Discovery 1 Base Reachability Gap & K-Scaling](./figures/fig2_discovery1_base_temp_gap_v342.png)

---

### 3.2. Discovery 2 — Trade-Off của Stopping (`EOSER`), Quỹ đạo `<eos>` Non-Pos0 (`Wave 0`), & Causal `TAPS`

*Nguồn kiểm chứng:* [`matched_temp_report.json`](../../results/phase_b_matched_temp/matched_temp_report.json), [`trajectory_mechanisms.json`](../../results/phase_b_stage1_diagnostics/trajectory_mechanisms.json), [`WS3_EOS_INTERVENTION.md`](../../results/phase_a5_plus/WS3_EOS_INTERVENTION.md).

**Bảng S2 — Tác động Xuyên tác vụ của `EOSER (C10)` & Giải phẫu Thời điểm `<eos>` (`Wave 0`, `val_unseen`)**

| Cặp / Quỹ đạo (`T=0.6` trừ khi ghi rõ) | `CovQA` Grps (`C00`→`C10`) | `CovQA` `ΔRecall` (`p_raw` / `p_holm`) | `InfChat Short<12w` | `InfChat GeoPPL` | `InfChat Rep4%` (`p_raw`) | `Earliest EOS Step` | `Boundary EOS Step` | `Pos0 Commit Step` | `EOS<Pos0 Rate` | `ActLen (tok)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dream-Base C00` | `17` | — | `31.9%` | `21.34` | `2.21%` | `18.00` | `18.00` | `15.72` | **`0.000`** | `63.83` |
| `Dream-Inst C00 → C10` | `25 → 22` | `-0.006` (`0.544` / `0.565`) | **`65.0% → 30.6%`** | **`39.76 → 12.58`** | `0.67% →` **`6.43%`** (`0.0025`) | `1.30 → 17.06` | `7.22 → 19.60` | `15.41 → 10.73` | **`0.750 → 0.263`** | `15.04 → 55.93` |
| `Dream-Inst C00 → C10 (T=1.0)` | `31 → 22` | `-0.015` (`0.188` / `0.565`) | `52.5% → 30.6%` | `46.63 → 28.33` | `0.05% → 0.66%` (`0.0302`) | `1.15 → 3.64` | `13.90 → 11.54` | `18.76 → 10.22` | `0.869 → 0.550` | `13.32 → 52.88` |
| `LLaDA-Base C00` | `21` | — | `20.0%` | `17.74` | `4.20%` | `14.00` | `14.00` | `13.64` | **`0.006`** | `63.56` |
| `LLaDA-Inst C00 → C10` | `22 → 17` | `-0.024` (`0.233` / `0.565`) | **`68.1% → 21.2%`** | **`43.83 → 10.10`** | `0.07% → 2.17%` (`0.0060`) | `1.10 → 17.31` | `16.11 → 20.80` | `21.48 → 10.03` | **`0.900 → 0.369`** | `2.02 → 40.07` |
| `LLaDA-Inst C00 → C10 (T=1.0)` | `30 → 23` | `-0.014` (**`0.0169`** / `0.0676`) | `46.9% → 23.1%` | `47.19 → 21.22` | `0.65% → 1.57%` (`0.0365`) | `1.00 → 3.14` | `16.96 → 21.81` | `29.14 → 15.22` | `0.950 → 0.688` | `1.51 → 14.25` |

**Bằng chứng cơ chế bổ trợ cho Discovery 2:**
1. **`Wave 0` Phản bác lỗi vị trí 0 (`Pos0`):** Trên cả `Dream` và `LLaDA` trong `Panel B1-A`, `pos0_eos_rate` bằng đúng **`0.000`**! Nhưng `<eos>` sớm vẫn bùng phát tại **vị trí `pos >= 1`** ngay từ bước **`Earliest EOS = 1.00–1.30`** (`EOS<Pos0 Rate = 0.750–0.950`), khóa chặt `pos 0` vào các câu trả lời 1–2 token trước khi `pos 0` kịp giải mã (*xem ví dụ thực tế `infchat_002` bên dưới*). Điều này giải thích chính xác vì sao **`SAS-Pos0` hoàn toàn bất lực** và bị loại ngay tại Gate B1.
2. **Lan truyền `<eos>` hai chiều (`WS-3 / E7`):** Trên `40/40` câu `val_unseen`, ép commit `<eos>` tại vị trí neo làm tăng mạnh $\Delta P_{\mathrm{EOS}}$ ở các slot kề trái/phải ngay bước kế tiếp (`+0.522 / +0.563` trên `Dream InfChat`, `+0.415 / +0.243` trên `LLaDA CovQA`).
3. **Case study nhân quả (`TAPS` trên `Dream`):** Nhiễu prompt embedding (`TAPS`) đẩy `P(stop@0)` lên **`>110×–186×`** tại đúng bước onset $s^\star$ (`74/160` empty ở `T=0.6`), và can thiệp tối thiểu chỉ 1 vị trí (`--forbid-stop-at-pos0`) khôi phục `74 → 0` empty (`7 → 22` nhóm, `p_holm = 0.032`).

> **Ví dụ Định tính Xác thực (`infchat_002`: *"Create the first verse of a wedding vow."*, `val_unseen`, `T=0.6`):**
> - `Dream C00 Det`: `['.', '.', 'I', '"']` *(1-token bị cắt bởi `<eos>` sớm ở `pos >= 1`)*
> - `LLaDA C00 Det`: `['\u200b', '\u200b', '\u200b', '\u200b']` *(chuỗi rỗng ký tự zero-width, `0%` clean)*
> - `LLaDA Strict TPP + PL(0.20)`: `['I love you first, and I vow to love you always.', 'Dearest love,', 'I pledge my vow to love and cherish true...', "Sure, here's a wedding vow's first verse:..."]` *(100% clean, nhiều nhánh mở câu khác nhau)*.

![Fig 3: Discovery 2 EOSER Trade-Off & Wave 0 Timing](./figures/fig3_discovery2_stopping_tradeoff_v342.png)

---

### 3.3. Discovery 3 — Confidence-Role Entanglement & Kết quả `Gate B1` (`Wave 1`, 34 Native BF16 Runs)

*Nguồn kiểm chứng:* [`STEP1_ENTROPY_PROBE.md`](../../results/phase_b_stage1_diagnostics/STEP1_ENTROPY_PROBE.md), [`gate_b1_report.json`](../../results/phase_b_gate_b1/gate_b1_report.json), [`gate_b1_inf_nli.json`](../../results/phase_b_gate_b1/gate_b1_inf_nli.json).

- **Bước kiểm tra tiền đề (`Gate M0-B`):** Raw Step-1 entropy tại `Pos0` đạt **`5.51` bits** (`Dream-Inst`), **`4.16` bits** (`LLaDA-Inst`), **`3.31` bits** (`SDAR-8B`), bác bỏ giả thuyết trọng số mô hình đã cạn kiệt phân phối từ vựng. Vấn đề nằm ở `Frac EOS Argmax = 0.850–0.941` trên Instruct/Block và **Commitment Kernel** $p_{\mathrm{commit}}(v\mid i, z_t) \propto p_{\mathrm{sample}}(v\mid i, z_t)\, a_t(i, v)$.

**Bảng S3 — Kết quả `Gate B1`: Tách sạch `LCR` vs `Strict TPP` (`Panel B1-A/B`) & Ma trận Nhiệt độ `8` ô Uniform `Pre-Top-P`**

| Panel / Model / Cấu hình (`val_unseen`, `K=8` trừ `*K=32`) | `Cov Grps` | `Cov Recall [95% CI]` | `Cov Acc` | `Local d_t` | `a_hat(tail <= 0.3)` | `Inf Clean%` | `Inf SVP ↑` | `NLI Clust` (`95% CI`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dream LCR Det` (`b1a/b1b`) | `25` | `0.078 [0.040, 0.127]` | `0.588` | `0.000` | `0.003` | `0.806` | `0.082` | `3.75 [2.50, 5.05]` |
| `Dream LCR + PL(0.20)` | `31` | `0.086 [0.049, 0.129]` | `0.625` | `0.895` | `0.006` | `0.769` | `0.102` | `4.55 [3.65, 5.45]` |
| `Dream Strict TPP Det` | `27` | `0.083 [0.042, 0.132]` | `0.606` | `0.000` | `0.008` | **`0.831`** | `0.107` | `4.20 [3.00, 5.35]` |
| **`Dream Strict TPP + PL(0.20)`** | **`37`** | **`0.098 [0.060, 0.140]`** | **`0.625`** | `0.889` | **`0.015`** | `0.794` | **`0.130`** (`p=.0123`) | **`4.50 [3.50, 5.55]`** |
| `LLaDA LCR Det` | `22` | `0.081 [0.042, 0.129]` | `0.619` | `0.000` | `0.016` | `0.787` | `0.062` | `3.20 [2.20, 4.25]` |
| `LLaDA LCR + PL(0.20)` | `22` | `0.082 [0.046, 0.126]` | `0.619` | `0.892` | `0.011` | `0.875` | `0.124` | `4.65 [3.70, 5.60]` |
| `LLaDA Strict TPP Det` | `23` | `0.084 [0.046, 0.131]` | **`0.631`** | `0.000` | `0.017` | `0.875` | `0.112` | `4.75 [3.80, 5.70]` |
| **`LLaDA Strict TPP + PL(0.20)`** | **`29`** | `0.080 [0.049, 0.117]` | `0.600` | `0.894` | `0.016` | **`0.900`** | **`0.162`** (`p=.0002`) | **`5.05 [4.05, 6.00]`** |
| `LLaDA2.0-mini Strict TPP Det → +PL(0.20)` | `17 →` **`23`** | `0.057 →` **`0.067`** | `0.781 → 0.769` | `0.000 → 0.825` | `0.011 →` **`0.031`** | — | — | — |
| `LLaDA PreTopP (Tr=0.6, Ts=0.6) Det → PL20` | `19 → 19` (`*24→28`) | `0.061 → 0.059` (`*0.071→0.077`) | `0.531 → 0.506` | `0.000 → 0.560` | `0.003 → 0.008` | — | — | — |
| `LLaDA PreTopP (Tr=0.6, Ts=1.0) Det → PL20` | `20 → 24` (`*32→`**`43`**) | `0.060 → 0.069` (`*0.087→`**`0.107`**) | `0.562 → 0.519` | `0.000 → 0.446` | `0.006 → 0.012` | — | — | — |
| `LLaDA PreTopP (Tr=1.0, Ts=0.6) Det → PL20` | `18 →` **`24`** | `0.059 → 0.070` | **`0.631 → 0.613`** | `0.000 →` **`0.288`** | `0.002 → 0.012` | — | — | — |
| `LLaDA PreTopP (Tr=1.0, Ts=1.0) Det → PL20` | `23 → 24` | `0.069 → 0.070` | `0.625 → 0.581` | `0.000 → 0.247` | `0.003 → 0.013` | — | — | — |

**Kiểm chứng trực tiếp các dự đoán `M1–M3` tại `Gate B1`:**
- **Xác nhận `M1` & `M3` trên `Panel B1-A/B`:** Tách bỏ `LCR` (`Strict TPP`) kết hợp stochastic order tăng tail acceptance $\hat{a}(p \le 0.3)$ gấp **5×** trên `Dream` (`0.003 → 0.015`) và giúp `Dream Strict TPP + PL(0.20)` vượt `Dream LCR + PL(0.20)` (`37 vs 31`, `ΔRecall = +0.0120 [+0.0044, +0.0202], p = 0.0315`; rarefaction `35.51 vs 30.88, p = 0.0498`) tại đúng `Acc = 0.625`. Trên `LLaDA InfChat`, `SymValidPair` tăng **`2.6×`** (`0.062 → 0.162, p = 0.0002`), NLI clusters tăng `3.20 → 5.05`. Trên block-diffusion `LLaDA2.0-mini`, `D_t` vọt `0.000 → 0.746` và nhóm đáp án tăng `17 → 23`.
- **Tương tác `Rank × Order` (`p = 0.0485`):** Trong 8 ô uniform `pre-top-p` ở `T_sample = 0.6`, tương tác $I_{\mathrm{Rank}\times\mathrm{Order}} = +0.0125\ [+0.0019, +0.0237],\ p = 0.0485$: nâng `T_rank = 0.6 → 1.0` đưa `Local d_t` từ quá mức (`0.560`, làm `Acc = 0.506`) về vùng cân bằng (`0.288`), phục hồi `Acc = 0.613` và nâng nhóm `18 → 24`.

![Fig 4: Discovery 3 Gate B1 Disentanglement & Temp Factorial](./figures/fig4_discovery3_gate_b1_disentanglement_v342.png)

---

### 3.4. Wave 2 (`Phase B2`) — Ablation Factorial `2×2`, Kiểm chứng Đa chiều & Quyết định Gate B (`24` Native BF16 Runs + `Option A`)

*Nguồn kiểm chứng:* [`phase_b2_report.json`](../../results/phase_b2/phase_b2_report.json), [`phase_b2_e6_v2_audit.json`](../../results/phase_b2/phase_b2_e6_v2_audit.json), [`phase_b2_nli_geoppl_summary.json`](../../results/phase_b2/phase_b2_nli_geoppl_summary.json), [`gate_b_pre_registration_lock.json`](../../results/phase_b2/gate_b_pre_registration_lock.json).

**Bảng S4 — Tổng hợp Toàn diện `Phase B2` (`val_unseen` + `short_suite`, `T=0.6`, `K=8`)**

| Model & Policy | `Cov Grps` | `Cov Recall` | `Cov Acc` | `Local d_t` | `SAS FB%` | `Inf Clean%` | `Inf SVP ↑` | `NLI Clust` | `Rep4%` (`<2%`) | `ShortComp` (`>=.85`) | `GeoPPL` | Trạng thái Gate B |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Qwen2.5-7B-Inst (AR)` | `22` | `0.069` | `0.662` | — | — | `0.994` | `0.118` | — | `0.17%` | `1.000` | `9.02` | AR Reference |
| `Llama-3.1-8B-Inst (AR)` | `32` | `0.084` | `0.575` | — | — | `0.950` | `0.151` | — | `0.87%` | `0.859` | `5.93` | AR Reference |
| `Dream C00 Default` | `25` | `0.078` | `0.588` | — | — | `0.806` | `0.082` | — | `0.67%` | `0.917` | `39.76` | **Comparator (Pass)** |
| `Dream C10 (EOSER)` | `22` | `0.072` | `0.656` | — | — | `0.800` | `0.100` | — | *`6.43%` (Fail)* | `0.875` | `12.58` | Ref (Rep4 Fail) |
| `Dream DAEDAL` (`NFE=49.8`) | `34` | `0.094` | **`0.669`** | — | — | `0.769` | `0.074` | — | `1.69%` | `0.911` | — | **Strongest Comp (Pass)** |
| `Dream EGI` (`Step-1 Ent+TPP`) | `28` | `0.080` | `0.619` | `0.000` | — | **`0.931`** | **`0.190`** | **`5.55`** | `0.25%` | *`0.771` (Fail)* | `32.45` | Open-ended Comp |
| `Dream Strict TPP Det` | `27` | `0.083` | `0.606` | `0.000` | — | `0.831` | `0.107` | `4.20` | `0.31%` | `0.948` | `54.07` | Det Control (Pass) |
| `Dream Strict TPP + SN-COE` | `30` | `0.085` | `0.594` | `0.831` | — | `0.750` | `0.118` | `4.75` | **`0.13%`** | `0.948` | `37.54` | *PRUNED (Thua PL20)* |
| `Dream Strict TPP + SAS` | `24` | `0.076` | `0.619` | `0.317` | `13.3%` | `0.744` | `0.094` | `4.15` | *`5.04%` (Fail)* | — | — | *PRUNED (Fail)* |
| `Dream Full (SAS + SN-COE)` | `28` | `0.081` | `0.594` | `0.583` | `12.5%` | `0.738` | `0.109` | `4.00` | *`5.07%` (Fail)* | *`0.688` (Fail)* | `8.47` | *PRUNED (Fail)* |
| `Dream LOO LCR + Full` | `24` | `0.077` | `0.637` | `0.591` | `16.8%` | `0.750` | `0.112` | `5.05` | *`5.20%` (Fail)* | — | — | *PRUNED (Fail)* |
| `Dream Strict + PL(0.05)` | `30` | `0.087` | `0.600` | `0.829` | — | — | — | — | — | — | — | PL Dose Sweep |
| **`Dream Strict + PL(0.20)`** | **`37`** | **`0.098`** | `0.625` | `0.889` | — | `0.794` | **`0.130`** | `4.50` | **`0.37%`** | **`0.922`** | `39.20` | **[✓] LOCKED PHASE C** |
| `LLaDA C00 Default` | `22` | `0.081` | `0.619` | — | — | `0.787` | `0.062` | — | `0.07%` | `1.000` | `43.83` | **Comparator (Pass)** |
| `LLaDA C10 (EOSER)` | `17` | `0.058` | `0.506` | — | — | `0.844` | `0.096` | — | *`2.17%` (Fail)* | `0.917` | `10.10` | Ref (Rep4 Fail) |
| `LLaDA DAEDAL` (`NFE=43.6`) | `24` | `0.073` | `0.637` | — | — | `0.787` | `0.090` | — | `1.22%` | `0.974` | — | Comparator (Pass) |
| `LLaDA EGI` (`Step-1 Ent+TPP`) | `28` | `0.077` | *`0.481`* | `0.000` | — | **`0.950`** | **`0.189`** | **`6.05`** | `0.65%` | `0.859` | `15.44` | Open-ended Comp |
| `LLaDA Strict TPP Det` | `23` | `0.084` | `0.631` | `0.000` | — | `0.875` | `0.112` | `4.75` | **`0.13%`** | **`0.979`** | `32.85` | **Strongest Comp (Pass)** |
| `LLaDA Strict TPP + SN-COE` | `26` | `0.076` | **`0.644`** | `0.788` | — | `0.856` | `0.141` | **`5.05`** | `0.25%` | `0.969` | `34.45` | *PRUNED (Thua PL20)* |
| `LLaDA Strict TPP + SAS` | `27` | `0.074` | `0.581` | `0.362` | `10.4%` | `0.794` | `0.102` | `4.70` | *`4.20%` (Fail)* | — | — | *PRUNED (Fail)* |
| `LLaDA Full (SAS + SN-COE)` | `34` | `0.088` | *`0.500`* | `0.607` | `9.5%` | `0.731` | `0.101` | `4.35` | *`4.66%` (Fail)* | *`0.708` (Fail)* | `6.57` | *PRUNED (Fail)* |
| `LLaDA LOO LCR + Full` | `25` | `0.071` | *`0.475`* | `0.611` | `12.9%` | `0.744` | `0.104` | `3.90` | *`6.31%` (Fail)* | — | — | *PRUNED (Fail)* |
| `LLaDA Strict + PL(0.05)` | `27` | `0.092` | `0.625` | `0.886` | — | — | — | — | — | — | — | PL Dose Sweep |
| **`LLaDA Strict + PL(0.20)`** | **`29`** | `0.080` | `0.600` | `0.894` | — | **`0.900`** | **`0.162`** | **`5.05`** | **`0.46%`** | **`0.969`** | `24.09` | **[✓] LOCKED PHASE C** |
| `LLaDA2.0-mini Det → +PL(0.20)` | `17 →` **`23`** | `0.057 →` **`0.067`** | `0.781 → 0.769` | `0.000 → 0.825` | — | — | — | — | — | — | — | **[✓] Transfer Gain** |
| `SDAR-8B-Chat-b32 Det → +PL(0.20)` | `23 →` **`26`** | `0.065 →` **`0.070`** | `0.575 → 0.556` | `0.000 → 0.751` | — | `0.931 → 0.906` | `0.138 →` **`0.152`** | `5.65 →` **`5.55`** | `0.79% → 0.65%` | — | `21.31 → 22.66` | **[✓] Transfer Gain** |

**Kiểm chứng `E6 V2` Audit trên `Phase B2` (`phase_b2_e6_v2_audit.json`):**
- Trên toàn bộ `805` non-empty unmatched outputs của `12` run `Phase B2`, `DeBERTa-v3-large` NLI ghi nhận **`0 / 805` missed synonym**, và độ lệch giữa Strict Exact NFKD vs Default CovQA matcher tối đa là **`0.0073`** (`Dream = 0.0000`, `LLaDA = 0.0073`), loại trừ bias chuẩn hóa đáp án.
- **Ví dụ định tính `Phase B2`:**
  - *CovQA expansion (`covqa_012`, *"chemical element ... subclass of a nonmetal"*):* `Dream C00 Det` lặp `['Hydrogen', 'Hydrogen', 'Hydrogen', 'Chlorine', 'Halogen', 'Halogen', 'Bor', 'Hydrogen']` (`Recall=0.083`), trong khi **`Dream Strict TPP + PL(0.20)`** mở rộng thành `['Oxygen', 'Hydrogen', 'Oxygen', 'Oxygen', 'Boron', 'Helium', 'Chlorine', 'Carbon']` (**`5` nguyên tố hợp lệ**, `Recall=0.208`).
  - *Short overshoot của `SAS-Commit` (`short_num_03`, *"How many continents ... Give a short answer"*):* **`Strict TPP + PL(0.20)`** trả đúng `'7'`, trong khi `Full (SAS-Commit)` tràn dòng thuyết minh và bị cắt cụt giữa từ (`"However, it's important to note tha"`).

![Fig 5: Wave 2 Phase B2 Guardrail Landscape & Cross-Arch Transfer](./figures/fig5_wave2_phase_b2_gate_b_v342.png)

---

### 3.5. Hiệu chuẩn `Option A` trên `NoveltyBench` (`0 CU`, Local Tesla T4)

*Nguồn kiểm chứng:* [`OPTION_A_CALIBRATION_REPORT.md`](../../results/option_a_calibration/OPTION_A_CALIBRATION_REPORT.md), [`option_a_calibration_report.json`](../../results/option_a_calibration/option_a_calibration_report.json).

**Bảng S5 — Kết quả Hiệu chuẩn Bộ Thẩm định Mở `Option A` (Hoàn toàn Ngoài Gia đình `Qwen/Dream` & `Llama/LLaDA`)**

| Evaluator / Mô hình | Giao thức / Ngưỡng | `Adv Suite` | `Val Pair Acc (F1)` (`n=100` hoặc `40`) | `Humans ARI` (`n=100` partitions) | `distinct_k` $\rho$ | `Shuffled-Order ARI` | Trạng thái Lock Phase C |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `yimingzhang/deberta-v3-large-generation-similarity` | Pairwise NB v1.0 (`thr=0.102`, multi-sent LLM) | `9/12` | **`0.800 (0.818)`** | `0.271` | `0.080` | **`0.768`** | **Locked (`InfChat` pairwise)** |
| `yimingzhang/deberta-v3-large-generation-similarity` | Short-answer cal. (`thr=0.500`) | — | `0.760 (0.733)` | **`0.548`** | `0.428` | — | Auxiliary ref |
| `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | Bidirectional NLI (`thr=0.60` / `0.70`) | — | `0.550 (0.384)` | `0.540` / **`0.562`** | `0.444` / **`0.451`** | — | **Locked (`E6 V2` NLI)** |
| `mistralai/Mistral-7B-Instruct-v0.3` (`NF4, T=0.0`) | Listwise set JSON (`n=30/40`, cũ) | `12/12` | `0.625 (0.706)` | `0.237` | `0.413` | `0.388` | *Thay thế do permutation drift* |
| **`mistralai/Mistral-7B-Instruct-v0.3` (`NF4, T=0.0`)** | **`partition_pairwise`** (`n=25`) | **`12/12`** | `0.625 (0.706)` | **`0.361`** (`k=5.88 vs 5.48`) | **`0.469`** | **`0.668`** | **[✓] LOCKED (`InfChat` partition)** |

---

## 4. Phán quyết Gate B & Lộ trình Wave 3 (`Phase C Confirmatory`, `25.82 CU`)

1. **Những gì đã được chứng minh và CẮT BỎ trung thực tại Gate B:**
   - **Loại `SAS-Pos0` (Gate B1):** Vì `pos0_eos_rate` đã là `0.000`; `<eos>` sớm nằm ở `pos >= 1`.
   - **Loại `SAS-Commit` (Gate B):** Gating `<eos>` vùng đầu đẩy `ActLen` lên `62.7–106.0`, kích hoạt fallback `9.5%–16.8%`, làm `Rep4%` bùng lên `4.20%–6.31%` (phá ngưỡng `<2%`), đánh tụt `ShortComp` xuống `0.688–0.708` (phá ngưỡng `>=85%`) và hạ `LLaDA CovQA Acc` (`0.631 → 0.500`). Đây là bằng chứng thực nghiệm sắc nét rằng ép chặn `<eos>` rộng ở prefix chỉ tạo thêm lặp từ và tràn độ dài.
   - **Loại `SN-COE` (Gate B):** Dù sạch (`Rep4 0.13–0.25%`, `ShortComp 0.948–0.969`), `SN-COE` thua chính phiên bản đơn giản hơn **`Strict TPP + PL(0.20)`** trên cả `Dream` (`30 vs 37`), `LLaDA` (`26 vs 29`), và `InfChat SVP` (`0.118/0.141 vs 0.130/0.162`) vì các ô `<eos>` đồng hạng trên canvas giữ `Local d_t` cao (`0.788–0.831`).
2. **Chính sách Tối giản Đã Khóa cho Wave 3 (`Phase C`):**
   - **Policy:** **`Strict TPP + Fixed PL(0.20)`** (`--alg strict_tpp --alg-temp 0.20 --alg-temp-schedule constant --eoser-min-gamma 1.0`, hoàn toàn `x0`-independent, `0` extra NFE).
   - **Comparators Đạt Guardrail Được Khóa:** `Dream`: **`DAEDAL`** (`Recall=0.094, Acc=0.669, Short=0.911, Rep4=1.69%, Mean NFE=49.8`) & `C00`; `LLaDA`: **`Strict TPP Det`** (`Recall=0.084, Acc=0.631, Short=0.979, Rep4=0.13%`) & `C00`; Open-ended comparator phụ: `EGI` (nêu rõ đánh đổi `Dream ShortComp=0.771`, `LLaDA Acc=0.481`).
   - **Kế hoạch Xác nhận Đồng thời Mechanism & Method trên `test_unseen (145q)` + `short_test_30 (30q)` (`25.82 CU`):**
     - **3 Họ Holm–Bonferroni:** Family 1 Mechanism (`C3/C4`: Base dLLM vs AR @ `T=0.6/1.0`, `C10 vs C00`); Family 2 Disentanglement (`C5a/b/c`: `LCR vs Strict TPP`, fixed-rank `Sample × Order`, Block Diffusion `LLaDA2/SDAR`); Family 3 Primary Method (`C6`: `Strict TPP + PL(0.20)` vs `C00` & Locked Strongest Comparator).
     - **Joint Success Criterion trên `test_unseen CovQA (n=95)`:** $\Delta\mathrm{Recall@8} > 0\ (p_{\mathrm{holm}} < 0.05)$ **VÀ** paired bootstrap $\mathrm{CI}_{\mathrm{lower}}(\Delta\mathrm{Acc}) \ge -0.03$ (độ lệch chuẩn cặp trên `val` để định cỡ: `Dream vs C00 sd=0.182`, `LLaDA vs C00 sd=0.159`, `LLaDA vs C10 sd=0.239`).
