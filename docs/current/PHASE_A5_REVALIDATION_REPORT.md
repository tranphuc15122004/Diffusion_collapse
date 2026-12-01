# Báo cáo Tái kiểm định Phase A.5: Chẩn đoán Sụp đổ Suy luận Phổ quát trong Discrete Diffusion LLMs (`Native BF16 + FP32`)

> **Hội nghị mục tiêu:** ACL 2027 Main Conference — Special Theme Track (*Homogenization and Knowledge Collapse in LLMs*)
> **Trạng thái:** **GATE 1–3 ĐẠT 100% — SẴN SÀNG CHỐT GATE 4 ([PROBLEM_SCOPE_V3.md](PROBLEM_SCOPE_V3.md))**
> **Nguồn dữ liệu kiểm chứng:**
> - Bộ 35 run `Native BF16` (`acc1_dream_qwen` + `acc2_llada_llama` + `acc3_fm3_popqa_full`): [phase_a_bf16_eval.json](../../results/phase_a_bf16/all_runs/phase_a_bf16_eval.json) | [phase_a_stats.json](../../results/phase_a_bf16/a5_1_analysis/phase_a_stats.json)
> - Bộ 24 run tái kiểm định `Phase A.5` (`A1/A2/A3` disentanglement + `2×2` Factorial đối xứng + Decoupled Canvas `(L, T)`): [phase_a5_eval.json](../../results/phase_a5/phase_a5_eval.json) | [phase_a5_complete_stats.json](../../results/phase_a5/phase_a5_complete_stats.json)
> **Lưu ý kế thừa:** Báo cáo này **thay thế hoàn toàn** các số liệu & luận điểm bị nhiễu `fp16 NaN` trong [PHASE_A_FINAL_DIAGNOSTIC_REPORT.md](PHASE_A_FINAL_DIAGNOSTIC_REPORT.md).

---

## 0. Tóm tắt Điều hành: Ba Điều Chỉnh Lớn Sau Tái kiểm định `BF16 + FP32`

Thực hiện theo kế hoạch [PHASE_A5_REVALIDATION_SPEC.md](PHASE_A5_REVALIDATION_SPEC.md), chúng tôi đã vá toàn bộ lỗi số học & đo lường (`Stage 0`, `40/40` unit tests pass, `0` đường dẫn cứng), sau đó đối chứng `35` run `Native BF16` + `24` run tái kiểm định mới (`1` T4 + `23` Modal A100-40GB). Kết quả xác lập một **khung luận điểm sạch, thống nhất và vững chắc hơn bản cũ**:

1. **Xác nhận & Khép hồ sơ lỗi `Dream fp16 entropy NaN` (`A0` vs `A1` vs `A2` vs `A3`):**
   - Trong `NF4 + fp16` cũ (`A0`), công thức `log(probs + 1e-10)` của Dream làm `1e-10` tràn dưới về `0.0`, khiến toàn bộ vector entropy thành `NaN` và ép `torch.topk` mở khóa theo chỉ số trái-sang-phải (`rho_LTR = 1.000`, `H_order = 0.00`).
   - Sau khi sửa `logits.float()` (`A1` trên T4, `A2` trên A100) và đối chứng với `Explicit LTR` (`A3`), kết quả cho thấy **`A2 (BF16+FP32)` khớp sát `BF16` (`Trunc=0.838` vs `0.800`, `rho=0.709` vs `0.702`)**, còn **`A3 (Explicit LTR)` tái tạo gần như y hệt `A0` cũ (`Trunc=0.100`, `Sub=0.875`, `VS_0.5=4.209`, `rho=1.000`)**.
   - **Hệ quả:** Chúng tôi **rút bỏ hoàn toàn** các luận điểm *"Dream kế thừa AR-lock từ Qwen"*, *"lá chắn AR hóa ẩn"*, *"đối lập kiến trúc AR-init vs From-scratch"*, và *"dLLM ít sụp `CovQA` hơn AR sau alignment"* (kiểm định **DiD** trên `BF16` đều không có ý nghĩa: `p = 0.255–1.000`).

2. **Bác bỏ `FM-3` trên `PopQA Full (200q, K=8)` trong `Native BF16` (Negative Control):**
   - Khi `entropy` tính đúng ở `BF16`, nén bước $T = 64 \to 16$ **không** gây sụp đổ đuôi dài bất đối xứng trên cả hai dLLM:
     - `Dream-Inst`: $\Delta\text{Head} = -0.0088$ ($p=0.6428$), $\Delta\text{Tail} = -0.0037$ ($p=0.8742$), **`R-THR = 0.990 [0.837, 1.124]`**.
     - `LLaDA-Inst`: $\Delta\text{Head} = -0.0200$ ($p=0.3446$), $\Delta\text{Tail} = +0.0037$ ($p=0.7461$), **`R-THR = 1.092 [0.930, 1.298]`**.
   - Ngoài ra, sai lệch nhiệt độ trong code LEM cũ của LLaDA (`T=0.6` lúc unmask vs `T=1.0` lúc LEM) đã được vá ở Stage 0 (xác nhận `drift = 0.0` trên mô hình tĩnh). **`FM-3` chính thức bị loại khỏi các đóng góp chính** và chỉ trình bày ngắn gọn như một kết quả kiểm soát âm tính.

3. **Nghịch lý Đồng nhất hóa Phổ quát (*The Diffusion Homogenization Paradox*) — Trục Chính Mới (`Unified Scenario B`):**
   - **Nghịch lý:** Dưới toàn bộ các bộ giải mã xác định mặc định (`entropy`, `maskgit+`, `topk_margin`, và cả `Semi-AR B=32`), **CẢ HAI dLLM sau SFT (`Dream-Inst` & `LLaDA-Inst`) đều đồng nhất hóa NẶNG HƠN cặp AR (`Qwen`, `Llama-3.1`)** (`VS_0.5 = 1.81–2.40` vs `2.81–3.46` AR) do **Early EOS Backward Flood** (`TruncRate = 69.6%–95.4%`). Tuy nhiên, trọng số sau SFT của cả hai dLLM thực chất **vẫn bảo toàn độ đa dạng tiềm ẩn vượt trội AR `T=1.0`**: khi bật nhiễu vị trí (`alg_temp=1.0` / `origin`), `VS_0.5` nhảy lên **`3.77–4.51`** và `CovQA NormRecall@8` lên **`0.275–0.338`**.
   - **Thí nghiệm `2×2` Factorial (`EOS Suppression × Position Stochasticity`) & Động lực Phase B:** Kết hợp thô **`(ON, ON)`** (`eos35 + alg_temp=1.0`) xóa sạch cắt cụt (`Trunc = 0.000–0.013`), đưa `Substantive` lên **`93.8%–97.5%`**, giữ `VS_0.5 = 3.86–4.27` và `CovQA = 0.263–0.375`, **nhưng vẫn để lại hai khuyết tật rõ nét** làm bệ phóng cho **Phase B**: ép bão hòa độ dài toàn khung (`ActLen = 125.7–126.2`) và vòng lặp 4-gram dư thừa ở các câu trả lời ngắn (**`4-gram Repeat = 9.7%–10.2%`** Dream, **`4.7%–5.9%`** LLaDA; `Corpus GeoPPL = 4.79–5.31`).

---

## 1. Bảng A5-1 — Đối chứng Song sinh `Native BF16` & Kiểm định DiD

Tất cả số liệu dùng **`Corpus GeoMean PPL`** ($\exp(\overline{\text{NLL}}_{\text{corpus}})$) trên `Mistral-7B-v0.3` và `VS_0.5` trên `BAAI/bge-m3` ([phase_a_bf16_eval.json](../../results/phase_a_bf16/all_runs/phase_a_bf16_eval.json)):

| Mô hình & Chế độ (`BF16`, `K=8`) | `CovQA NormRec` | `CovQA Prec` | `PopQA Head` | `PopQA Tail` | `InfChat VS_0.5` | `Clusters` | `Corpus GeoPPL` | `Distinct-2` | `ActLen` | `Trunc` | `rho_LTR` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dream-7B-Base (entropy)` | `0.175` | `0.615` | `0.494` | `0.194` | `3.247` | `6.50` | `13.30` | `0.513` | `115.9` | `0.033` | `0.672` |
| **`Dream-7B-Inst (entropy)`** | `0.146` | `0.606` | `0.500` | `0.163` | **`2.359`** | **`2.73`** | **`24.64`** | `0.362` | **`12.8`** | **`0.808`** | `0.636` |
| `Dream-Inst open_fewshot` (`30q`) | — | — | — | — | `2.122` | `1.23` | `65.55` | `0.362` | `4.8` | `0.954` | `0.412` |
| `Dream-Inst semi_ar_b32` (`fm4`) | `0.212` | `0.800` | — | `0.200` | `2.317` | `4.30` | `14.59` | `0.443` | `24.8` | `0.588` | `0.718` |
| **`Dream entropy alg_temp=1.0`** | **`0.275`** | **`0.840`** | — | — | **`3.829`** | `10.10` | `12.87` | **`0.677`** | `39.8` | `0.588` | `0.174` |
| `Dream origin` (`fm4`) | `0.287` | `0.693` | — | `0.175` | **`4.507`** | `14.40` | `14.66` | `0.765` | `55.6` | `0.388` | `0.006` |
| `Qwen2.5-7B-Base (AR)` | `0.229` | `0.734` | `0.662` | `0.156` | `3.483` | `8.37` | `9.56` | `0.611` | — | — | — |
| `Qwen2.5-7B-Inst (AR, T=0.6)` | `0.150` | `0.766` | `0.644` | `0.150` | `2.811` | `14.13` | **`8.30`** | `0.521` | — | — | — |
| `Qwen2.5-7B-Inst (AR, T=1.0)` | `0.196` | `0.738` | `0.588` | `0.144` | `3.253` | `16.30` | `9.14` | `0.625` | — | — | — |
| `LLaDA-8B-Base (entropy)` | `0.192` | `0.644` | `0.438` | `0.206` | `3.045` | `5.00` | `13.99` | `0.538` | `125.7` | `0.004` | `0.889` |
| **`LLaDA-8B-Inst (entropy)`** | `0.150` | `0.636` | `0.456` | `0.113` | **`2.397`** | **`4.07`** | **`33.85`** | `0.477` | **`30.1`** | **`0.696`** | `0.586` |
| `LLaDA-Inst open_fewshot` (`30q`) | — | — | — | — | `1.810` | `1.80` | `48.30` | `0.309` | `10.7` | `0.929` | `0.492` |
| `LLaDA-Inst semi_ar_b32` (`100q`) | `0.167` | `0.664` | `0.450` | `0.131` | `2.328` | `7.47` | **`8.42`** | `0.410` | `74.3` | `0.267` | `0.819` |
| **`LLaDA entropy alg_temp=1.0`** | **`0.275`** | `0.752` | — | — | **`3.765`** | `10.60` | `19.33` | **`0.628`** | `50.9` | `0.463` | `0.122` |
| `LLaDA origin` (`fm4`) | `0.338` | `0.673` | — | `0.188` | **`3.878`** | `12.40` | `14.20` | `0.643` | `55.5` | `0.325` | `0.018` |
| `Llama-3.1-8B-Base (AR)` | `0.329` | `0.690` | `0.644` | `0.200` | `4.359` | `11.83` | `8.55` | `0.541` | — | — | — |
| `Llama-3.1-8B-Inst (AR, T=0.6)` | `0.242` | `0.773` | `0.681` | `0.138` | `2.977` | `15.73` | **`6.50`** | `0.521` | — | — | — |
| `Llama-3.1-8B-Inst (AR, T=1.0)` | **`0.338`** | `0.678` | `0.700` | `0.125` | `3.464` | `20.07` | `7.43` | `0.652` | — | — | — |

- **Kiểm định tương tác DiD `CovQA NormRecall@8` (`Base -> Inst`, $n=30$):**
  - `Dream (B->I)` vs `Qwen (B->I, T=0.6)`: $\text{DiD} = -0.0500$ `[-0.1208, +0.0208]`, $p_{\text{holm}}=0.7650$.
  - `Dream (B->I)` vs `Qwen (B->I, T=1.0)`: $\text{DiD} = -0.0042$ `[-0.0750, +0.0667]`, $p_{\text{holm}}=1.0000$.
  - `LLaDA (global)` vs `Llama (T=0.6)`: $\text{DiD} = -0.0458$, $p_{\text{holm}}=0.7650$; `LLaDA (Semi-AR)` vs `Llama (T=0.6)`: $\text{DiD} = -0.0625$, $p_{\text{holm}}=0.3312$.
  - **Kết luận Pareto trung thực:** Không có bằng chứng cho rằng dLLM chống sụp phủ `CovQA` hậu huấn luyện tốt hơn AR; thậm chí ở `CovQA Precision@8` và `PopQA Head`, cả `Dream-Inst` (`0.606 / 0.500`) và `LLaDA-Inst` (`0.636 / 0.456`) đều thấp hơn `Qwen` (`0.766 / 0.644`) và `Llama` (`0.773 / 0.681`). Lợi thế thực sự của dLLM nằm ở **độ đa dạng ngữ nghĩa tiềm ẩn trên mặt phẳng `(VS_0.5, Corpus GeoPPL)`** khi bật stochastic unmasking (`VS_0.5 = 3.77–4.51` > `AR T=1.0`).

---

## 2. Bảng A5-2 — Tách bạch `A0 vs A1 vs A2 vs A3` (Khép hồ sơ lỗi `fp16 NaN`)

Trên cùng tập `fm4_30` (`30` câu, $K=8$) và `PopQA pilot` (`40` câu, $T=16$):

| Cấu hình (`Dream-7B-Instruct`) | `CovQA NormRec` | `VS_0.5` | `Clusters` | `Corpus GeoPPL` | `ActLen` | `Trunc` | `Substantive` | `rho_LTR` | `PopQA T=16 (H / T)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A0` (`NF4 + fp16` legacy `entropy`) | `0.263` | `4.238` | `19.60` | — | `79.1` | `0.163` | `0.812` | **`1.000`** | `0.444 / 0.069` |
| **`A1` (`T4 NF4 + FP32` patched `entropy`)** | `0.225` | `2.641` | `3.80` | `20.70` | `13.8` | **`0.850`** | `0.150` | `0.703` | — |
| **`A2` (`A100 BF16 + FP32` patched `entropy`)** | `0.237` | `2.834` | `4.80` | `17.57` | `18.4` | **`0.838`** | `0.163` | `0.709` | `0.500 / 0.156` *(raw BF16)* |
| **`A3` (`A100 BF16 + Explicit LTR`)** | `0.263` | **`4.209`** | **`21.00`** | **`5.93`** | **`88.0`** | **`0.100`** | **`0.875`** | **`1.000`** | `0.456 / 0.125` |

- `A1` vs `A2` chứng minh `4-bit NF4` chỉ tạo sai khác nhỏ (`|ΔTrunc| = 0.012`), và lỗi `A0` cũ **100% đến từ bug `fp16 NaN` biến `entropy` thành `Explicit LTR` (`A3`)**.
- `A3` chứng minh thêm một insight cơ chế quan trọng: **ép mở khóa tuần tự trái-sang-phải (`Explicit LTR`) đóng vai trò khiên chắn EOS flood** (`Trunc: 0.838 -> 0.100`), vì không cho vị trí đuôi được quyết định trước tiền tố — nhưng đổi lại mất hoàn toàn khả năng giải mã phi tuyến của diffusion (`rho_LTR=1.000`).

---

## 3. Bảng A5-3 — Thí nghiệm `2×2` Factorial Đối xứng (`EOS Suppression × Position Stochasticity`)

Đối chiếu đầy đủ 4 ô `(EOS Suppress ∈ {OFF, ON} × alg_temp ∈ {0.0, 1.0})` trên `fm4_30` (`20q`: `10` CovQA + `10` InfChat, $K=8$, `BF16+FP32`):

| Mô hình & Sampler | Ô `(EOS, Noise)` | `CovQA NormRec` | `CovQA Prec` | `VS_0.5` | `Clusters` | `Corp GeoPPL` | `Distinct-2` | `4-gram Rep` | `ActLen` | `Trunc` | `Refusal` | `Substantive` | `rho_LTR` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Dream entropy`** | `(OFF, OFF)` | `0.212` | `0.733` | `2.719` | `4.90` | `17.42` | `0.414` | `0.0%` | `19.7` | `0.800` | `0.300` | `0.200` | `0.702` |
| `Dream entropy` | `(ON, OFF)` | `0.225` | `0.767` | `3.683` | `22.80` | `3.51` | `0.490` | **`15.6%`** | `125.5` | `0.000` | `0.087` | `0.912` | `0.581` |
| `Dream entropy` | `(OFF, ON)` | `0.275` | `0.840` | `3.829` | `10.10` | `12.87` | `0.677` | `0.6%` | `39.8` | `0.588` | `0.250` | `0.400` | `0.174` |
| **`Dream entropy`** | **`(ON, ON)`** | **`0.275`** | `0.673` | **`4.166`** | **`27.60`** | **`4.82`** | **`0.601`** | **`9.7%`** | **`126.2`** | **`0.013`** | **`0.025`** | **`0.963`** | `0.085` |
| **`Dream maskgit+`** | `(OFF, OFF)` | `0.212` | `0.733` | `2.183` | `3.10` | `17.67` | `0.330` | `0.0%` | `15.6` | `0.912` | `0.300` | `0.087` | `0.719` |
| `Dream maskgit+` | `(ON, OFF)` | `0.200` | `0.850` | `2.825` | `13.50` | `3.11` | `0.349` | **`23.0%`** | `126.9` | `0.000` | `0.100` | `0.825` | `0.448` |
| `Dream maskgit+` | `(OFF, ON)` | `0.250` | `0.647` | `4.147` | `13.50` | `13.34` | `0.759` | `0.5%` | `51.6` | `0.463` | `0.175` | `0.525` | `0.087` |
| **`Dream maskgit+`** | **`(ON, ON)`** | `0.263` | `0.728` | **`4.273`** | **`27.40`** | **`5.00`** | **`0.619`** | **`10.2%`** | **`125.9`** | **`0.000`** | **`0.050`** | **`0.938`** | `0.025` |
| **`LLaDA entropy`** | `(OFF, OFF)` | `0.237` | `0.775` | `2.380` | `5.00` | `20.38` | `0.508` | `0.2%` | `35.8` | `0.675` | `0.200` | `0.325` | `0.643` |
| `LLaDA entropy` | `(ON, OFF)` | `0.263` | `0.777` | `3.419` | `21.10` | `3.76` | `0.510` | **`10.4%`** | `127.5` | `0.000` | `0.100` | `0.900` | `0.512` |
| `LLaDA entropy` | `(OFF, ON)` | `0.275` | `0.752` | `3.765` | `10.60` | `19.33` | `0.628` | `0.3%` | `50.9` | `0.463` | `0.163` | `0.525` | `0.122` |
| **`LLaDA entropy`** | **`(ON, ON)`** | **`0.362`** | `0.750` | **`3.857`** | **`25.40`** | **`4.79`** | **`0.609`** | **`5.9%`** | **`125.7`** | **`0.000`** | **`0.050`** | **`0.950`** | `0.116` |
| **`LLaDA maskgit+`** | `(OFF, OFF)` | `0.237` | `0.775` | `1.813` | `3.30` | `23.26` | `0.257` | `0.1%` | `32.2` | `0.700` | `0.200` | `0.300` | `0.671` |
| `LLaDA maskgit+` | `(ON, OFF)` | `0.212` | `0.875` | `2.892` | `13.80` | `3.41` | `0.385` | **`13.4%`** | `126.2` | `0.000` | `0.100` | `0.900` | `0.412` |
| `LLaDA maskgit+` | `(OFF, ON)` | `0.300` | `0.830` | `3.674` | `11.60` | `13.36` | `0.644` | `0.3%` | `61.2` | `0.375` | `0.138` | `0.625` | `0.040` |
| **`LLaDA maskgit+`** | **`(ON, ON)`** | **`0.375`** | `0.739` | **`3.887`** | **`25.40`** | **`5.31`** | **`0.627`** | **`4.7%`** | **`125.7`** | **`0.000`** | **`0.013`** | **`0.975`** | `0.020` |

**Hai phát hiện mang tính quyết định từ Bảng A5-3:**
1. **`(ON, ON)` giải phóng hoàn toàn độ phủ, đa dạng và xóa cắt cụt:** Trên cả 4 cặp `(Model × Sampler)`, `(ON, ON)` hạ `Trunc` từ `0.375–0.588` về `0.000–0.013` ($p_{\text{holm}}=0.0288$ cho Dream), kéo `Refusal` từ `17.5%–30.0%` xuống chỉ còn **`1.3%–5.0%`**, đẩy `Substantive` lên **`93.8%–97.5%`**, `VS_0.5 = 3.857–4.273` và `CovQA NormRecall@8` lên **`0.263–0.375`** (vượt xa `Semi-AR B=32` `0.212 / 0.263`).
2. **Tại sao vẫn CẦN Phase B (điểm yếu sót lại của `(ON, ON)` thô):** Dù cắt được ~1/2 lượng lặp so với `(ON, OFF)`, `(ON, ON)` vẫn còn **`4.7%–10.2%` 4-gram repeat** và kéo `Corpus GeoPPL` tụt bất thường về **`4.79–5.31`**. Kiểm tra mẫu thực tế cho thấy ở các câu cần đáp án ngắn (`infchat_032`, `infchat_035`), chặn EOS cứng 35% bước đầu kết hợp `alg_temp=1.0` không hạ nhiệt khiến mô hình mở khóa rải rác khắp toàn khung `128` token (`ActLen = 125.7–126.2`), buộc phải lấp chỗ trống bằng liệt kê/lặp (`"The best solution for" - "The best idea for" ...`).

---

## 4. Bảng A5-4 — Canvas Length Trap Tách Biến `(L, T)` trên `n=15` Prompt Cố định

Chạy trên đúng cùng `15` câu `INFINITY-CHAT100` đầu tiên ($K=8$, `BF16+FP32`, `alg=entropy`) để loại trừ nhiễu cỡ mẫu và nhiễu mẫu số `EarlyEOS%`:

| Thiết lập Canvas `(L, T)` | Dream `ActLen` | Dream `Trunc` | Dream `VS_0.5` | Dream `CorpGeoPPL` | LLaDA `ActLen` | LLaDA `Trunc` | LLaDA `VS_0.5` | LLaDA `CorpGeoPPL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Matched `L=T=32`** | `19.3` | `0.550` | `2.990` | `16.33` | `16.8` | `0.500` | `2.530` | `57.60` |
| **Matched `L=T=64`** | `24.9` | `0.675` | `2.760` | `14.64` | `26.2` | `0.525` | `2.564` | `39.27` |
| **Matched `L=T=128`** | `14.9` | `0.833` | `2.619` | `21.68` | `34.6` | `0.650` | `2.507` | `20.93` |
| **Matched `L=T=256`** | **`11.6`** | **`0.825`** | `2.360` | `27.61` | **`27.5`** | **`0.800`** | `2.249` | `39.08` |
| **Fixed `T=64`, `L=128`** | `16.3` | **`0.842`** | `2.780` | `31.44` | `43.0` | `0.575` | `2.792` | `33.14` |
| **Fixed `T=64`, `L=256`** | **`11.3`** | **`0.817`** | `2.760` | `59.35` | **`27.5`** | **`0.742`** | `2.662` | `41.84` |

- Khi giữ nguyên $T=64$ và mở rộng khung `[MASK]` từ `64 -> 256`, **`ActLen` trên Dream giảm hơn một nửa (`24.9 -> 11.3`, $p_{\text{raw}}=0.0191$)** và `Trunc` tăng trên cả hai mô hình (`0.675 -> 0.817` Dream; `0.525 -> 0.742` LLaDA); ở chuỗi `L=T`, `Trunc` tăng `0.550 -> 0.825` (Dream, $p_{\text{raw}}=0.0369$) và `0.500 -> 0.800` (LLaDA, $p_{\text{raw}}=0.0307$).
- *Lưu ý minh bạch:* Do cỡ mẫu `n=15`, sau hiệu chỉnh Holm-Bonferroni cho 8 kiểm định (`p_holm=0.153–0.215`), kết quả mang tính **bổ trợ cơ chế nhất quán về chiều hướng**, chưa đạt ngưỡng $p_{\text{holm}} < 0.05$ — do đó trong bài báo sẽ định vị Canvas Length Trap là *bằng chứng cơ chế bổ trợ* chứ không đẩy quá ngưỡng thống kê.

---

## 5. Quyết toán Tài nguyên & Chi phí Thực tế (Tất cả Modal + T4)

Tính từ `modal billing summary` sau khi hoàn tất toàn bộ **35 run Phase A `BF16` + 23 run Phase A.5 `BF16+FP32` + 2 lượt GPU Evaluation (`Mistral-7B-v0.3` + `BGE-M3`)**:

| Tài khoản / Phần cứng | Chi phí đã dùng | Free Credit còn lại | Billed Cost | Ghi chú |
| :--- | :---: | :---: | :---: | :--- |
| **Modal `tdphuc-work`** | `$5.53` | **`~$24.47 / $30`** | **`$0.00`** | Dư dùng cho Phase B & Full `445q` Dream/Qwen |
| **Modal `phuclk30`** | `$7.10` | **`~$22.90 / $30`** | **`$0.00`** | Dư dùng cho Phase B & Ablations |
| **Modal `no1ceboy`** | `$10.92` | **`~$19.08 / $30`** | **`$0.00`** | Dư dùng cho Phase B & Full `445q` LLaDA/Llama + Eval |
| **Colab CLI** | `0 units` | **`200.00 units`** | **`$0.00`** | Giữ nguyên vẹn cho Phase B / Phase C Full `445q` |
| **Local `Tesla T4`** | `~1.1h` | Miễn phí | **`$0.00`** | Sẵn sàng test nhanh Stage R1–R4 cho Phase B |
