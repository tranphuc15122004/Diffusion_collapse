# Báo cáo Đóng Giai đoạn I (Stage I Pre-Method Closure Report — V3.4.3)

**Ngày chốt:** 12/12/2026 | **Phạm vi:** Đóng cứng 100% Phần Tiền-Method (`§1–§4`: Problem, Mechanistic Insights, Evaluation & Option A, Code/Split Governance) | **Trạng thái Method (`§5`):** **MỞ** cho R&D Giai đoạn II (KHÔNG khóa `Strict TPP + PL(0.20)` làm thuật toán cuối).

> [!IMPORTANT]
> **Ranh giới Split & Ngân sách Colab (Đã kiểm toán tự động):**
> - **Zero Test Leakage:** `test_unseen (95 CovQA + 50 InfChat)` = **`0/145`**, `short_test_30` = **`0/30`**, `clean_zero_leakage = True` (quét toàn bộ `456 run_meta.json` và `458 predictions.jsonl`).
> - **Colab A100:** Đã hoàn tất 22 BF16 runs + 2 replay runs trên Colab A100 trong 1h16m32s (`11.01 CU`, số dư còn lại **`161.17 CU`**, `Active assignments: 0`).
> - **Local Tesla T4 (0 CU):** Hoàn tất calibration `Option A` (`n=100`, 5 shuffle seeds `[42..46]`) và 12-run `InfChat` audit (`distinct_k_valid`), cùng `pytest -q` (**110 passed in 37.28s**).

---

## 1. Bảng Đối Chiếu Khắc Phục Toàn Bộ Lỗ Hổng từ Audit `gpt-6.3-astra`

| Hạng mục Audit (`08_CODEX_6_3_ASTRA`) | Tình trạng V3.4.2 (Cũ) | Khắc phục đã triển khai & xác minh ở Giai đoạn I | Nguồn kiểm chứng |
| :--- | :--- | :--- | :--- |
| **Fidelity NFE & DAEDAL** | Gộp `CovQA` & `InfChat` (`32.0` vs `48.0`, `49.8`/`43.6`) | Tách `run_meta_by_task` & `per_dataset` NFE; bổ sung `stage1_nfe`, `stage2_nfe`, `final_gen_lengths` và `wall_sec_item` cho từng prompt | [`scripts/run_benchmark.py`](file:///home/tuantb/diffusion_collapse/scripts/run_benchmark.py), [`scripts/analyze_phase_b2.py`](file:///home/tuantb/diffusion_collapse/scripts/analyze_phase_b2.py), [`src/daedal_sampler.py`](file:///home/tuantb/diffusion_collapse/src/daedal_sampler.py) |
| **Split Governance & Resume** | Guard chạy sau khi load toàn file; resume reset counter | Pre-filter `allowed_ids` và chặn `test_unseen` với `PermissionError`; thêm `compute_run_config_hash` và tích lũy NFE/acceptance không mất mát | [`src/data_utils.py`](file:///home/tuantb/diffusion_collapse/src/data_utils.py), [`tests/test_stage1_premethod_upgrades.py`](file:///home/tuantb/diffusion_collapse/tests/test_stage1_premethod_upgrades.py) |
| **Định nghĩa `d_t` bị nhiễu `<eos>`** | Gộp chung `d_t` bị hoán vị `<eos>` đồng hạng chi phối | Tách `d_t = d_t^content + d_t^stop` + `content_cond_displacement_dt` + `sel_stop_budget_share` + chia theo tiến độ (`early`/`mid`/`late`) | [`src/llada_sampler.py`](file:///home/tuantb/diffusion_collapse/src/llada_sampler.py), [`src/block_order_sampler.py`](file:///home/tuantb/diffusion_collapse/src/block_order_sampler.py) |
| **Acceptance chỉ ở mức cross-trajectory** | `4.59×` (Dream) vs `0.98×` (LLaDA) khác hướng giữa 2 run | Bổ sung **Matched-State Mechanism Replay** (`identical z_t`, `K=4, M=8`) xác nhận tăng `a(<=0.3)` `31×–115×` trên cả 2 model & 2 task | [`src/matched_state_replay.py`](file:///home/tuantb/diffusion_collapse/src/matched_state_replay.py), [`results/stage1_premethod/STAGE1_PREMETHOD_REPORT.md`](file:///home/tuantb/diffusion_collapse/results/stage1_premethod/STAGE1_PREMETHOD_REPORT.md) |
| **Factorial trộn `LCR + EOSER`** | Dùng `maskgit_plus` + `EOSER` làm nhiễu `Rank × Order` | Chạy lại Clean `Strict TPP` (`gamma=1.0, preserve_stop=False, pre-top-p, K=8`): 8 ô trên LLaDA + 4 ô trên Dream | [`scripts/run_stage1_premethod_colab.py`](file:///home/tuantb/diffusion_collapse/scripts/run_stage1_premethod_colab.py) |
| **Pos0 Veto trên InfChat** | Chưa tách vai trò Pos0 veto giữa Dream (`16/160`) & LLaDA (`0/160`) | Chạy **4-run InfChat No-Pos0 Bridge**: `Dream Empty%` đổi (`10.0%->0.0%`, `7.5%->0.6%`), nhưng `Clean%`, `SVP`, `valid` clusters giữ **nguyên y hệt** | [`scripts/analyze_stage1_premethod.py`](file:///home/tuantb/diffusion_collapse/scripts/analyze_stage1_premethod.py) |
| **Nhiễu Monte Carlo trong Rarefaction** | Ước lượng ngẫu nhiên (`rng`) | Chuyển sang kỳ vọng hypergeometric chính xác (`math.comb`) | [`src/metrics/stats.py`](file:///home/tuantb/diffusion_collapse/src/metrics/stats.py), [`scripts/analyze_b0_closure.py`](file:///home/tuantb/diffusion_collapse/scripts/analyze_b0_closure.py) |
| **Option A chưa đủ mẫu & thiếu `valid` filter** | Mistral `n=25`; chưa lọc empty/refusal trước gom cụm | Chạy đầy đủ `n=100` humans & val, 5 shuffle seeds `[42..46]`, lưu `raw_partitions.jsonl`; bổ sung `distinct_k_valid` & `cc_distinct_k_valid` | [`scripts/calibrate_noveltybench_option_a.py`](file:///home/tuantb/diffusion_collapse/scripts/calibrate_noveltybench_option_a.py), [`scripts/audit_noveltybench_option_a.py`](file:///home/tuantb/diffusion_collapse/scripts/audit_noveltybench_option_a.py) |
| **Chuẩn hóa `Short` & Lỗi số liệu/trích dẫn** | Thiếu chuẩn `T=32` cho `Short`; sai 4 ô `Short<12w`, `p=.0305`, `short_num_03`, thiếu `2604.09921`, sai tên bài LCR/FFS/EOSER/TAPS | Chạy `Short32 (L=64, steps=32)`; sửa toàn bộ số liệu (`51.8%–60.5%`, `p=0.0315`, `WS-3 n=15/11/8`, `TAPS p_holm=.032/.1918`, `infchat_002` nguyên văn, `short_title_02`) & kiểm chứng 16 mục trích dẫn | [`references_v343.bib`](file:///home/tuantb/diffusion_collapse/docs/v3.4.2_acl2027_synchronized/references_v343.bib), [`MANUSCRIPT_V3.4.2_DRAFT.md`](file:///home/tuantb/diffusion_collapse/docs/v3.4.2_acl2027_synchronized/MANUSCRIPT_V3.4.2_DRAFT.md) |

---

## 2. Kết Quả Thực Nghiệm Mới (Giai đoạn I.2 + Calibration Option A)

### 2.1. Discovery 1 & Discovery 2: Các Hiệu Chỉnh Provenance & InfChat No-Pos0 Bridge

1. **Discovery 1 (`matched_temp_report.json`):** Khoảng thiếu hụt số nhóm đáp án hợp lệ ở mô hình Base là **`51.8%–60.5%`** (với `2/4` phép so sánh đạt ý nghĩa sau hiệu chỉnh Holm):
   - Dream Base vs Qwen Base (`T=0.6`): `17 vs 43` nhóm (**`-60.5%`**, `p_holm = 0.0084`)
   - LLaDA Base vs Llama Base (`T=0.6`): `21 vs 44` nhóm (**`-52.3%`**, `p_holm = 0.0528`)
   - Dream Base vs Qwen Base (`T=1.0`): `23 vs 50` nhóm (`-54.0%`, `p_holm = 0.5585`, Raref `-0.87`)
   - LLaDA Base vs Llama Base (`T=1.0`): `27 vs 56` nhóm (**`-51.8%`**, `p_holm = 0.0091`)
2. **Discovery 2 — Sửa các con số nguồn gốc:**
   - **Tỷ lệ câu ngắn `Short<12w` (`InfChat`, `matched_temp_report.json`):** Dream Base `T=0.6`: **`31.9%`**; Dream Instruct `C00 -> C10` ở `T=0.6`: **`65.0% -> 30.6%`** (ở `T=1.0`: `52.5% -> 41.3%`); LLaDA Base `T=0.6`: **`35.6%`**; LLaDA Instruct `C00 -> C10` ở `T=0.6`: **`68.1% -> 21.2%`** (ở `T=1.0`: `54.4% -> 41.3%`). (`GeoPPL C00 -> C10`: Dream `39.85 -> 12.58`, LLaDA `42.98 -> 9.99`).
   - **Base EOS Timing (`CovQA`):** Số lượng prompt có EOS hợp lệ để tính trung bình thời điểm trên Base CovQA chỉ là **`n=1`** (cảnh báo rõ cỡ mẫu, không khái quát thành quy luật phổ quát).
   - **`WS-3/E7` Causal Spillover:** Chỉ thực hiện trên tập con có sự kiện EOS phân nhánh (`n=15` Prefix, `n=11` Dream Suffix, `n=8` LLaDA Suffix — không phải toàn bộ `40/40`).
   - **`TAPS` Pos0 Veto:** Đạt `p_holm = 0.032` cho **giảm output rỗng** (`74 -> 0`), trong khi mức tăng Recall chỉ đạt `p_raw = 0.0274`, **`p_holm = 0.1918`** (chủ yếu cứu tính khả dụng, chưa cứu được reachability).
3. **InfChat No-Pos0 Bridge (4 BF16 runs mới, `val_unseen`):**
   - `Dream C00` có **`16/160`** lần sinh EOS tại vị trí 0 (ví dụ nguyên văn `infchat_002`: `['']*8`). Khi tắt Pos0 veto (`forbid_stop_at_pos0=False`): `Dream Strict+Det` có `16/160` Pos0 EOS (`Empty 10.0%`, `Clean 0.831`, `SVP 0.107`), `Dream Strict+PL20` có `12/160` (`Empty 7.5%`, `Clean 0.794`, `SVP 0.130`).
   - Khi bật Pos0 veto, `Empty%` giảm mạnh (`10.0% -> 0.0%` Det, `7.5% -> 0.6%` PL20; `infchat_002`: `['.','.','I','"','I','e','.','.']`), **nhưng `Clean%` (`0.831`, `0.794`), `SVP` (`0.107`, `0.130`) và toàn bộ chỉ số `distinct_k_valid` giữ nguyên y hệt**, chứng minh tắt Pos0 veto chỉ chuyển rỗng 0-token thành mẩu rác 1-token do `pos >= 1` vẫn bị `<eos>` đóng sớm.
   - `LLaDA` có **`0/160`** Pos0 EOS ở mọi cấu hình (`infchat_002 C00`: `['\u200b','\u200b','\u200b','\u200b','I vow...',...]` vs `PL20`: 8 khổ thơ hoàn chỉnh, trong đó có `'Dearest love,'` là mẩu 2 từ).
   - Ở `short_full`, `short_num_03` không cắt giữa từ mà sinh đoạn giải thích đầy đủ trên Dream; ví dụ cắt cụt do `max_new_tokens=64` chính xác là `short_title_02`.

### 2.2. Discovery 3: Matched-State Replay & Clean Strict TPP Factorial

**Bảng 1 — Matched-State Mechanism Replay (`identical z_t`, `K=4, M=8` resamples/step):**

| Mô hình & Task | Chính sách | `tail_a (<= 0.3)` | Tỷ lệ tăng so với LCR Det | KL(`p_commit \|\| p_sample`) |
| :--- | :--- | :---: | :---: | :---: |
| **Dream — CovQA** | `lcr_det` | `0.0003` | `1.0×` | `1.4126` |
| Dream — CovQA | `eoser04_det` | `0.0003` | `1.0×` | `1.2296` |
| Dream — CovQA | `stpp_det` | `0.0037` | `12.3×` | — |
| Dream — CovQA | **`stpp_pl20`** | **`0.0207`** | **`69.0×`** | **`0.4405`** |
| **Dream — InfChat** | `lcr_det` | `0.0003` | `1.0×` | `2.1678` |
| Dream — InfChat | `stpp_det` | `0.0023` | `7.7×` | — |
| Dream — InfChat | **`stpp_pl20`** | **`0.0094`** | **`31.3×`** | **`0.5683`** |
| **LLaDA — CovQA** | `lcr_det` | `0.0004` | `1.0×` | `0.9545` |
| LLaDA — CovQA | `stpp_det` | `0.0017` | `4.3×` | — |
| LLaDA — CovQA | **`stpp_pl20`** | **`0.0177`** | **`44.3×`** | **`0.2635`** |
| **LLaDA — InfChat** | `lcr_det` | `0.0001` | `1.0×` | `2.2974` |
| LLaDA — InfChat | `stpp_det` | `0.0026` | `26.0×` | — |
| LLaDA — InfChat | **`stpp_pl20`** | **`0.0115`** | **`115.0×`** | **`0.5535`** |

*Ý nghĩa khoa học:* Dù thống kê gộp xuyên quỹ đạo (cross-trajectory) trước đây cho `Dream 4.59×` vs `LLaDA 0.98×` do trạng thái canvas $z_t$ rẽ nhánh khác nhau, **Matched-State Replay tại cùng $z_t$** giải quyết triệt để mâu thuẫn: chuyển từ `lcr_det` sang `stpp_pl20` tăng xác suất chấp nhận tail-token từ **`31×` đến `115×`** và giảm mạnh méo phân phối `KL` trên **cả Dream lẫn LLaDA ở cả 2 bài toán**. Đồng thời, trên `Dream Gate B1 (B1-A)`, mức tăng `Strict TPP+PL20 (37)` so với `LCR+PL20 (31)` đạt exact **`p = 0.0315`** (đã sửa lỗi gõ `.0305`).

**Clean `Strict TPP` Factorial (`gamma=1.0, preserve_stop=False, pre-top-p, K=8`):**
- Khi tách bỏ hoàn toàn `LCR` và `EOSER`, tương tác giả `Rank × Order` **biến mất hoàn toàn**: LLaDA `p_perm = 0.9094` (`p_holm = 0.9873`), Dream `p_perm = 0.1371`.
- **Phân rã `d_t = d_t^content + d_t^stop`:** Do `<eos>` chiếm **`94%–99%`** các ô (`StopShare = 0.941–0.994` trên LLaDA), hoán đổi giữa các ô `<eos>` đồng hạng tạo nhiễu `d_t^stop = 0.815–0.879` lấn át `d_t^content = 0.015–0.077`. Khi đo đúng `d_t^content`, tăng `T_rank = 0.6 -> 1.0` làm **giảm một nửa** dịch chuyển vị trí content thực (`0.030 -> 0.015` tại `Ts=0.6`, `0.077 -> 0.035` tại `Ts=1.0`), trong khi tăng `T_sample = 0.6 -> 1.0` kéo `Groups` tăng vọt **`24 -> 32` (`Det`)** và **`29 -> 43` (`PL20`)**.

### 2.3. Chuẩn Hóa `Short32 (L=64, steps=32)` & NFE Tách Riêng Theo Task

| Cấu hình | Dream `Short32` Acc | LLaDA `Short32` Acc | Dream `CovQA` NFE | Dream `InfChat` NFE | LLaDA `CovQA` NFE | LLaDA `InfChat` NFE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `C00` (Baseline) | `0.948` | `0.984` | `32.0` | `32.0` | `32.0` | `32.0` |
| `C10` (EOSER 0.4) | **`0.792` (FAIL `<0.85`)** | `0.854` | — | — | — | — |
| `DAEDAL` | `0.870` (`NFE 20.42`) | `0.974` (`NFE 17.79`) | `20.25` (`S1=5.0, S2=15.25`, `52.39s`) | `79.3` (`S1=6.0, S2=73.3`, `223.22s`) | `5.45` (`S1=1.0, S2=4.45`, `14.83s`) | `81.7` (`S1=5.6, S2=76.1`, `245.73s`) |
| `Strict TPP + Det` | `0.948` | `0.979` | — | — | — | — |
| `Strict TPP + PL20` | `0.922` | `0.969` | — | — | — | — |

### 2.4. Option A Calibration (`n=100`, 5 seeds) & InfChat Audit (`distinct_k_valid`)

**Bảng 2 — Kết quả Calibration Option A (`humans=100`, `val=100`, 5 shuffle seeds `[42..46]`):**

| Evaluator | Adv Pass | Val Acc (F1) | Human ARI | Human CC | Spearman `rho` | Pred vs Gold `k` | Order Stability (Shuffle) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DeBERTa-NB (.102)` | `9/12` | `0.800` (`0.818`) | `0.271` | `0.186` | `0.080` | `3.02 vs 5.58` | `0.751` |
| `DeBERTa-NB (.500)` | `6/12` | `0.760` (`0.733`) | `0.548` | `0.548` | `0.428` | `7.61 vs 5.58` | `0.993` |
| `DeBERTa-NLI (.60)` | `9/12` | `0.510` | `0.556` | `0.552` | `0.461` | `7.05 vs 5.58` | `0.949` |
| `DeBERTa-NLI (.70)` | `9/12` | `0.500` | `0.568` | `0.561` | `0.453` | `7.10 vs 5.58` | `0.974` |
| **`Mistral-7B (Pairwise)`** | **`12/12`** | `0.610` (`0.702`) | `0.450` | `0.430` | `0.410` | `6.27 vs 5.58` | `0.828` (vs Listwise `n=30`: `0.291`) |

**Tác động trên `InfChat val_unseen` với `distinct_k_valid` (đã lọc rỗng/refusal trước gom cụm):**
- **Dream (`C00 -> Strict+PL20 No-Pos0`):** `NB.102 valid: 1.40 -> 3.20`, `NB.500 valid: 2.80 -> 4.85`, `NLI.70 valid: 3.95 -> 5.30`, `Mistral valid/CC: 1.55/1.40 -> 2.40/2.00` (trùng khít 100% với bản `pos0`, vượt `Qwen-Inst AR = 2.45 NB.102 / 1.55 Mistral`).
- **LLaDA (`C00 -> Strict+PL20`):** `Valid#: 6.30 -> 7.20`, `NB.102 valid: 1.40 -> 3.40`, `NB.500 valid: 2.45 -> 5.35`, `NLI.70 valid: 3.40 -> 5.75`, `Mistral valid/CC: 1.60/1.50 -> 2.55/2.15` (vượt `Llama-Inst AR = 2.70 NB.102 / 1.95 Mistral`).

### 2.5. Stress-Test Validation (`C6`) & Phân Rã Heterogeneity Theo $G_q$ — Vì Sao Chưa Khóa Method

Trên tập validation nhỏ (`n=20`), **`0/4`** cặp so sánh `Strict TPP + PL(0.20)` đạt đồng thời tiêu chuẩn chứng minh chính (`C6` primary joint criteria):
- `dream_pl20_vs_c00`: `25 -> 37`, `DeltaRec = +0.01959` (`p = 0.0591`, `p_holm = 0.2364`), `NI = +0.037 [-0.044, +0.119]`
- `dream_pl20_vs_daedal`: `34 -> 37`, `DeltaRec = +0.00404` (`p = 0.6233`, `p_holm = 1.0`), `NI = -0.044 [-0.100, +0.006]`
- `llada_pl20_vs_c00`: `22 -> 29`, `DeltaRec = -0.00091` (`p = 0.9766`, `p_holm = 1.0`), `NI = -0.019 [-0.087, +0.050]`
- `llada_pl20_vs_stpp_det`: `23 -> 29`, `DeltaRec = -0.00404` (`p = 0.9170`, `p_holm = 1.0`), `NI = -0.031 [-0.094, +0.031]`

**Phát hiện chẩn đoán quan trọng từ phân tầng theo số lượng đáp án chuẩn $G_q$:**
- `LLaDA PL(0.20)` tăng **`+8`** nhóm ở nhóm câu hỏi rộng `wide_gt15` (`DeltaRec = +0.0225`, `rescued = 3`), **nhưng đánh mất điểm ở câu hẹp `covqa_112` ($G_q=3$: `2/8 -> 0/8`, `DeltaRec = -0.3333`, `DeltaAcc = -0.25`)**, kéo `narrow_le5 mean DeltaRec = -0.1111`.
- Ngược lại, **`LLaDA PL(0.05)`** giữ **`narrow_le5 = 0.000`** (`Groups 22 -> 27`, `Recall 0.0813 -> 0.0920`, `Acc 0.619 -> 0.625`, `rescued = 3, lost = 0`)!

---

## 3. Đặc Tả Thiết Kế Cho Giai Đoạn II (Method R&D)

Với toàn bộ phần Tiền-Method (`§1–§4`) đã đóng sạch sẽ về bằng chứng, code, provenance và calibration, Giai đoạn II có **3 mục tiêu kỹ thuật rõ ràng** cho Decoupled Commitment Policy:

1. **Entropy- / Margin-Adaptive Order Exploration (Sửa nghịch lý $G_q$):** Thay thế hằng số `PL(0.20)` mù ngữ cảnh bằng mức exploration phụ thuộc vào *độ phân tán dự đoán cục bộ* (hoặc phân rã margin giữa top-1 và top-2 content tokens) để giữ exploration cao trên `wide_gt15` nhưng **tự thu hẹp về `0.00–0.05`** khi mô hình tự tin vào một đáp án hẹp ($G_q \le 5$), tránh mất `covqa_112`.
2. **Content-Conditioned / Budgeted Stopping Control:** Khi `Strict TPP` giải phóng `tail_a` lên `31×–115×`, vẫn cần cơ chế chống cắt `<eos>` ở `pos >= 1` trên open-ended (`InfChat`) mà không tạo độ trễ quá ngưỡng hay suy giảm accuracy trên `Short32` như `EOSER C10` (`0.792`).
3. **Budget-Matched Evaluation Trên `val_unseen` Rồi Mới Chạy `test_unseen`:** Chỉ mở khóa `test_unseen (145q)` + `short_test_30 (30q)` và `Phase C` sau khi thuật toán cải tiến vượt qua bài kiểm tra `NI >= -0.03` và giải quyết triệt để đánh đổi `narrow_le5` vs `wide_gt15` trên `val_unseen`.
