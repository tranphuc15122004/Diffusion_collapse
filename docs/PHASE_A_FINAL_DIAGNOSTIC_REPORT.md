# Báo cáo Kết luận Thực nghiệm Phase A: Chẩn đoán Đồng nhất hóa và Sụp đổ Tri thức ở Thời điểm Suy luận trong Discrete Diffusion LLMs

> [!WARNING]
> **TRẠNG THÁI HẠ CẤP (2026-12-01 — Preliminary Diagnostic Analysis, Pending Phase A.5 Revalidation):** Kiểm toán kỹ thuật và đối chiếu trực tiếp dữ liệu `bfloat16` trong `results/phase_a_bf16/` xác nhận nhánh `Dream entropy` dưới `NF4 + fp16` bị `NaN` (`log(probs + 1e-10)` tràn dưới về `0`), gây ra AR-lock giả tạo ($\rho_{\text{LTR}}=1.000$) và kết quả FM-3 trên `Dream` không tái hiện ở `bfloat16`; đồng thời cần chuẩn hóa LEM `p_raw`, `Corpus GeoMean PPL`, kiểm định DiD và seed resume. **Không dùng báo cáo này làm cơ sở chốt Problem hay triển khai Phase B trước khi hoàn tất [PHASE_A5_REVALIDATION_SPEC.md](PHASE_A5_REVALIDATION_SPEC.md).**

> **Đề tài / Hội nghị Mục tiêu:** ACL 2027 Main Conference — Special Theme Track (*Homogenization and Knowledge Collapse in LLMs*)
> **Trạng thái:** ~~Tổng hợp toàn bộ thực nghiệm chẩn đoán Phase A~~ → **Preliminary (NF4+fp16) — Đang tái kiểm định theo [PHASE_A5_IMPLEMENTATION_PLAN.md](PHASE_A5_IMPLEMENTATION_PLAN.md)**
> **Tài liệu & Mã nguồn liên quan:** [PROBLEM_SCOPE_V2.md](PROBLEM_SCOPE_V2.md) | [r6_protocol.yaml](../configs/r6_protocol.yaml) | [PHASE_A_EXPERIMENT_CARDS.md](PHASE_A_EXPERIMENT_CARDS.md) | [phase_a_final_stats.json](../results/deep_diagnostics/phase_a_final_stats.json)

---

## 0. Tóm tắt Điều hành & Phát biểu Bài toán Đóng băng (Frozen Problem Statement)

### 0.1. Phát biểu Bài toán (Problem Statement)

**Chẩn đoán và Khắc phục Hiện tượng Đồng nhất hóa Đầu ra và Sụp đổ Tri thức Đuôi dài Bất đối xứng ở Thời điểm Suy luận trong Các Mô hình Ngôn ngữ Khuếch tán Rời rạc (*Inference-Time Homogenization and Asymmetric Long-Tail Knowledge Collapse in dLLMs*).**

Qua đối chứng kiểm soát trên **2 cặp kiến trúc song sinh** (`Dream-7B / Qwen2.5-7B` khởi tạo từ AR và `LLaDA-8B / Llama-3.1-8B` huấn luyện khuếch tán từ đầu), cùng chuỗi **can thiệp nhân quả white-box**, Phase A chứng minh rằng vấn đề cốt lõi của dLLM **không phải là sụp đổ do hậu huấn luyện giống AR**, mà là một **vòng cung nhân quả khép kín ở thời điểm suy luận (*inference-time decoding bottleneck*)**:

1. **Nghịch lý Đối chứng `dLLM vs. AR` (*Twin-Architecture Control*):**
   - Sau căn chỉnh `Base -> Instruct`, cả hai mô hình AR (`Qwen2.5-7B`: `CovQA NormRecall@8` giảm `-0.0917`, $p_{\text{holm}}=0.0007$; `Llama-3.1-8B`: giảm `-0.1292`, $p_{\text{holm}}=0.0018$) bị sụp phủ tri thức đa đáp án mạnh hơn rõ rệt so với cặp dLLM tương ứng (`Dream`: `-0.0292`, $p_{\text{holm}}=1.0$; `LLaDA`: `-0.0083 / -0.0125`, $p_{\text{holm}}=1.0$).
   - Trên câu hỏi mở (`INFINITY-CHAT100`), `Dream-7B-Inst` giữ đa dạng ngữ nghĩa `VS_0.5 = 3.501` cao hơn `Qwen-Inst` (`2.907`, $\Delta=+0.5944, p_{\text{holm}}<10^{-4}$), bền vững ngay cả khi loại bỏ `chat_template` (`unified_fewshot`: `3.658` vs `3.065`, $p_{\text{holm}}=0.0016$), và **áp đảo Pareto toàn bộ đường cong tăng nhiệt độ AR** ($T_{\text{samp}} \in \{0.6, 0.8, 1.0\}$) vì `Qwen T=1.0` làm `Mistral GeoMean PPL` vỡ lên `22.49` (gần gấp đôi `Dream-Inst = 11.87`) mà `VS_0.5` vẫn kém (`3.363`).
   - **Nhưng đây là lợi thế có cái giá ẩn (*Hidden Serialization & Latency Cost*):** `Dream-7B` dưới `entropy` bị **khóa cứng thứ tự trái-sang-phải ngay từ Base** ($\rho_{\text{LTR}}=1.000, H_{\text{ord}}=0.000$), mất hoàn toàn bản chất sinh phi tuyến và chậm gấp **`5.5×–6.2×`** so với AR. Ngược lại, `LLaDA-8B` (huấn luyện từ đầu, giữ sinh phi tuyến ở Base: $H_{\text{ord}}=2.291$) lại rơi ngay vào **Lũ lụt EOS** ở `Instruct` dưới `entropy` toàn cục (`TruncRate = 0.662`, `ActLen = 31.1`), buộc phải dùng `Semi-AR Block (B=32)` — cách vá làm $\rho_{\text{LTR}}$ bật lại lên `0.841` và làm giảm `VS_0.5` (`2.413` < `Llama-Inst = 2.900`).

2. **Bốn Cơ chế Thất bại Cốt lõi ở Thời điểm Suy luận (Verified Diagnostic Axes):**
   - **Cơ chế 1 — *Early EOS Backward Flood & Length-Induced Spurious Refusal* (`FM-4`):** Khi bật giải mã phi tuyến dựa trên độ tự tin (`maskgit_plus`, `topk_margin`, hoặc `entropy` toàn cục trên `LLaDA-Inst`), mô hình mở khóa EOS sớm (`t <= 0.2T`) dồn đặc tại vùng đầu chuỗi (`Q1`), quét sóng EOS ngược từ đuôi về đầu (`pos 127 -> 119 -> 99 -> ... -> 14 -> 12 -> 10`), ép khung sinh chữ còn `8–16` token. Hệ quả trực tiếp là **Từ chối Giả tạo (*Spurious Refusal*)** trên các prompt hoàn toàn vô hại vọt từ `0.0%` (AR) lên **`75.0%–78.1%`** (`Dream maskgit+/topk_margin/semi_ar`) và **`50.0%`** (`LLaDA`), xóa sổ `5.8×–7.8×` cụm ý ngữ nghĩa (`19.60 -> 2.50` trên Dream) và kéo `TruncRate` lên `0.662–0.738`.
   - **Cơ chế 2 — *Canvas Length Trap* (`Probe 2`):** Mở rộng khung `[MASK]` khởi tạo ($L = 32 \to 64 \to 128 \to 256$) làm `EarlyEOS%` tăng vọt lên **`0.900`** (Dream) và **`0.770`** (LLaDA), khẳng định phần padding cuối chuỗi sau SFT biến thành hố hút EOS trong các bước khử nhiễu đầu.
   - **Cơ chế 3 — *Secondary Homogenization via Forced-Length Repetition & Orthogonal Order Noise* (`Probe 1 & Probe 3`):** Can thiệp nhân quả chặn EOS trong `35%–70%` bước đầu (`eos_suppress_frac`) chữa dứt điểm cắt cụt (`Substantive Rate` vọt từ `26.3% -> 87.5%–88.7%` trên Dream và `30%–40% -> 90.0%–91.2%` trên LLaDA; `TruncRate -> 0.000–0.025`), nhưng **bóc trần cơ chế sụp đổ thứ cấp**: các chiến lược tham lam lấp đầy phần độ dài mới được giải phóng bằng **vòng lặp 4-gram cuối câu** (`4-gram repeat frac` nhảy từ `0.0% -> 32.0%–32.7%` trên Dream `maskgit+` và `0.5% -> 13.6%–17.9%` trên LLaDA), làm `Mistral GeoMean PPL` tụt giả tạo xuống `2.97–3.81` trong khi `Distinct-2` kẹt ở `0.320–0.381` và `VS_0.5` vẫn thua `Dream entropy` (`3.194` vs `4.238`, $p_{\text{holm}}=0.0150$). Đối xứng lại, **Probe 3** (`LLaDA entropy, alg_temp=1.0`) phục hồi được đa dạng (`VS_0.5: 2.599 -> 3.798`, $p_{\text{holm}}=0.0150$) và tính phi tuyến (`rho_LTR=0.194`) mà không lặp 4-gram (`0.3%`), **nhưng vẫn bất lực trước EOS flood** (`EarlyEOS%=0.687`, `TruncRate=0.488`, `Substantive=0.488`). Hai can thiệp trực giao này chứng minh cần kết hợp cả 2 trục theo pha.
   - **Cơ chế 4 — *Asymmetric Long-Tail & Subword-Fracture Collapse under Step Compression* (`FM-3 & Probe 4`):** Trên `PopQA Full (200q, K=8)`, nén bước song song ($T=64 \to 32 \to 16$) trên `Dream-Inst` đánh sụp `Tail Acc` (`0.1263 -> 0.0688`, giảm `-45.5%` tương đối, $p_{\text{holm}}=0.0040$) nhanh hơn `Head Acc` (`0.4363 -> 0.3837`, `-12.1%`), cho tỷ lệ giữ đuôi **`R-THR_step(16) = 0.619 [0.372, 0.875]`**. Phân tích subword bóc trần nguyên nhân: nhóm thực thể **`>=3 subword tokens`** (chiếm `57%` Tail) sụp tới **`-62.1%`** ($p_{\text{holm}}=0.0036$) kèm tỷ lệ cắt cụt tiền tố trong lỗi Tail tăng `6.4% -> 10.3%` (`Ungheni -> Unăeni`, `Qasr-e Shirin -> Qas`, `Zoroastrianism -> Zoro`), đồng thời độ trôi tự tin Leave-Entity-Masked $\Delta C_{\text{wrong}}$ đảo dấu dương **`-0.0476 -> +0.0145`**. Trái lại, `LLaDA-Inst` kháng nén bước tốt hơn ở cả `global entropy` (`Tail`: `0.1225 -> 0.1062`, $p_{\text{holm}}=0.3249$, $\Delta C_{\text{wrong}}=-0.2276$) lẫn `Semi-AR B=32` (**Probe 4**: `Head: 0.400 -> 0.400`, `Tail: 0.150 -> 0.150`, `R-THR=1.000`, $\Delta C_{\text{wrong}}=-0.2220$).

### 0.2. Định vị Đóng góp Mới so với Tài liệu 2025–2026

- **LLaDA (Nie et al., 2025)** đã quan sát hiện tượng sinh quá nhiều `<|eot_id|>` dưới global `low_confidence` và dùng heuristic `Semi-AR Block (B=32)`. Đóng góp của chúng ta đi xa hơn ở 3 điểm: (1) chứng minh `Semi-AR B=32` không giải quyết triệt để vấn đề (vẫn còn `31.2%–20.0%` spurious refusal, đẩy $\rho_{\text{LTR}}=0.682–0.841$, nén `VS_0.5` còn `2.15–2.48` và làm tụt `PopQA Tail`); (2) dùng **Probe 1** chứng minh rằng *chỉ chặn EOS là chưa đủ* vì bộ chọn tham lam sẽ chuyển sang **lặp 4-gram thứ cấp**; và (3) nối trục **đồng nhất hóa (`CoverageQA`, `VS_0.5`)** với **bất đối xứng đuôi dài + vỡ subword (`PopQA`, $\Delta C_{\text{wrong}}$)** trên cả 2 họ dLLM (`AR-init` vs `From-scratch`).

---

## 1. Thiết lập Thực nghiệm & Nhật ký Tài nguyên

### 1.1. Hạ tầng, Giao thức và Mô hình

- **Phần cứng Phase A:** `1× NVIDIA Tesla T4 (15.36 GB VRAM)`, cấu hình `4-bit NF4` double quant (`compute_dtype=float16`, `attn_implementation=sdpa`), `seed=42`. Đỉnh VRAM thực đo trên toàn bộ hơn 40 lượt chạy dao động **`6.59 – 8.78 GB`** (nằm gọn dưới ngưỡng `12.5 GB`).
- **8 Mô hình Đối chứng (`configs/r6_protocol.yaml`):**
  - *Cặp 1 (AR-initialized dLLM vs AR):* `Dream-org/Dream-v0-Base-7B`, `Dream-org/Dream-v0-Instruct-7B` (`mask_id=151666`, `stop_ids=(151643, 151645)`, `shift_logits=True`) vs `Qwen/Qwen2.5-7B`, `Qwen/Qwen2.5-7B-Instruct`.
  - *Cặp 2 (From-scratch dLLM vs AR):* `GSAI-ML/LLaDA-8B-Base`, `GSAI-ML/LLaDA-8B-Instruct` (`mask_id=126336`, `stop_ids=(126081, 126348)`, `shift_logits=False`, `lem_attention_mask="none"`) vs `meta-llama/Meta-Llama-3.1-8B`, `meta-llama/Meta-Llama-3.1-8B-Instruct`.
- **Bộ Đánh giá Trung lập (Loại trừ Family Bias):**
  - Đa dạng ngữ nghĩa: `BAAI/bge-m3` (`VS_0.5`, `Distinct Idea Clusters` với ngưỡng cosine `0.78`).
  - Độ trôi chảy trung lập: **`mistralai/Mistral-7B-v0.3`** (nằm ngoài hoàn toàn cả họ Qwen/Dream và Llama/LLaDA), đo **Geometric-Mean PPL** ($\exp(\overline{\text{NLL}})$) để triệt tiêu nhiễu single-outlier của arithmetic mean PPL trong R5 cũ, kèm guardrail `Distinct-2` và `TruncRate (ActLen < 16)`.
  - Kiểm định thống kê: Paired permutation test (`10,000` hoán vị), `95% Bootstrap CI` (`10,000` lần lấy mẫu lại), hiệu chỉnh đa kiểm định **Holm-Bonferroni**.

### 1.2. Tổng hợp Quy mô Thực nghiệm Đã hoàn tất trong Phase A

| Đợt thực nghiệm | Phạm vi & Số lượt chạy | Quy mô câu hỏi ($K=8$) | Trạng thái | Nguồn số liệu |
| :--- | :--- | :---: | :---: | :--- |
| **Wave A0 (`smoke10`)** | Kiểm tra `LLaDA`, `Llama-3.1`, `Dream Semi-AR`, `Mistral PPL` | `4–10q` | **Xong 100%** | [wave_a0_smoke_eval.json](../results/wave_a0_smoke/wave_a0_smoke_eval.json) |
| **Wave A1 (`31` runs)** | Twin Pair 1 + Pair 2, `unified_fewshot` control, AR Temp Sweep `{0.6,0.8,1.0}`, `Semi-AR B=32`, FM-3 pilot, FM-4 5 chế độ | `100q` pilot / `30q` `fm4_30` | **Xong 100%** | [phase_a_r5_eval.json](../results/phase_a_r5/phase_a_r5_eval.json) |
| **Wave A2.1 (`FM-3 Full`)** | `Dream-Inst` & `LLaDA-Inst` ở $T \in \{64, 32, 16\}$ + LEM | **`200q`** (`100` Head + `100` Tail) | **Xong 100%** | [fm3_full_eval.json](../results/phase_a_fm3_nf4/fm3_full_eval.json) |
| **Deep CPU & Wave A3** | Phân rã 4 trạng thái, gradient `Q1..Q4`, subword buckets, Error Taxonomy | Toàn bộ Wave A1 + A2.1 | **Xong 100%** | [deep_cpu_diagnostics.json](../results/deep_diagnostics/deep_cpu_diagnostics.json) |
| **Deep Probe 1 (`4` runs)** | Can thiệp `eos_suppress_frac ∈ {0.35, 0.70}` trên `Dream` & `LLaDA` | `20q` (`fm4_30` CovQA+InfChat) | **Xong 100%** | [deep_probes_all12_eval.json](../results/deep_probes_t4/deep_probes_all12_eval.json) |
| **Deep Probe 2 (`6` runs)** | Độ nhạy Canvas Length $L \in \{32, 64, 256\}$ trên `Dream` & `LLaDA` | `10q` (`L=32,64`) / `5q` (`L=256`) | **Xong 100%** | [deep_probes_all12_eval.json](../results/deep_probes_t4/deep_probes_all12_eval.json) |
| **Deep Probe 3 & 4 (`LLaDA`)** | `probe3_llada_entropy_algtemp10` (`alg_temp=1.0`, `3,603s`) & `probe4_llada_semi_ar_popqa_s16` (`T=16`, `1,049s`) | `20q` (`fm4_30`) & `40q` (PopQA) | **Xong 100%** | [deep_probes_all12_eval.json](../results/deep_probes_t4/deep_probes_all12_eval.json) |

> *Ghi chú kỹ thuật về `probe3_dream_entropy_algtemp10`:* Khi chạy thử `alg_temp=1.0` trên `Dream-7B-Inst`, code cache gốc `generation_utils.py` của Dream (dòng 448) kích hoạt `RuntimeError: CUDA error: device-side assert triggered` trong `torch.multinomial` do tràn dưới `fp16` softmax khi `alg_temp > 0`. Do đây là lỗi trong mã upstream của mô hình ở `fp16`, chúng tôi loại trừ nhánh Dream này và chỉ giữ `Probe 3` trên `LLaDA-8B-Inst` (`float32` sampler ổn định).

---

## 2. Trục 1 — Nghịch lý Đối chứng Song sinh & Khử Nhiễu Confounder (Wave A1)

### 2.1. Độ phủ Tri thức & Đa dạng Ngữ nghĩa giữa `Dream/Qwen` và `LLaDA/Llama-3.1`

Bảng tổng hợp dưới đây trích từ [phase_a_r5_eval.json](../results/phase_a_r5/phase_a_r5_eval.json) (đánh giá thống nhất bằng `Mistral-7B-v0.3` GeoMean PPL):

| Nhánh (`run_name`) | `CovQA NormRec@8` | `CovQA Prec@8` | `PopQA Head` | `PopQA Tail` | `InfChat VS_0.5` | `Clusters` | `GeoPPL` | `D2` | `ActLen` | `Trunc` | `rho_LTR` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dream_base_entropy` | `0.237` | `0.667` | `0.519` | `0.175` | `3.917` | `7.70` | `15.80` | `0.674` | `119.4` | `0.013` | `1.000` |
| `dream_inst_entropy` | **`0.208`** | `0.627` | `0.500` | `0.163` | **`3.501`** | `12.97` | **`11.87`** | `0.595` | `72.7` | `0.167` | **`1.000`** |
| `dream_inst_open_fewshot` | — | — | — | — | **`3.658`** | `7.97` | `16.00` | `0.639` | `90.2` | `0.046` | `1.000` |
| `qwen_base_ar` | `0.242` | `0.743` | `0.606` | `0.163` | `3.445` | `8.07` | `17.68` | `0.611` | — | — | — |
| `qwen_inst_ar` (`T=0.6`) | `0.150` | `0.788` | `0.650` | `0.150` | `2.907` | `14.80` | `14.07` | `0.529` | — | — | — |
| `qwen_inst_open_fewshot` | — | — | — | — | `3.065` | `8.07` | `28.20` | `0.549` | — | — | — |
| `qwen_inst_ar_t08` (`T=0.8`) | `0.171` | `0.788` | `0.637` | `0.150` | `3.097` | `15.90` | `17.97` | `0.595` | — | — | — |
| `qwen_inst_ar_t10` (`T=1.0`) | `0.200` | `0.793` | `0.619` | `0.150` | `3.363` | `17.23` | `22.49` | `0.662` | — | — | — |
| `llada_base_entropy` | `0.179` | `0.638` | `0.438` | `0.156` | `3.125` | `5.57` | `25.85` | `0.552` | `126.1` | `0.004` | `0.886` |
| `llada_inst_entropy` *(global)* | `0.171` | `0.677` | `0.406` | `0.206` | `2.489` | `4.10` | **`339.68`** | `0.453` | **`31.1`** | **`0.662`** | `0.546` |
| `llada_inst_semi_ar` *(B=32)* | `0.167` | `0.669` | `0.400` | `0.150` | `2.413` | `7.97` | `25.51` | `0.411` | `76.4` | `0.271` | **`0.841`** |
| `llada_inst_open_fewshot` | — | — | — | — | `1.871` | `1.63` | `683.85` | `0.286` | **`9.4`** | **`0.958`** | `0.446` |
| `llama_base_ar` | `0.333` | `0.655` | `0.613` | `0.175` | `4.550` | `10.47` | `19.61` | `0.567` | — | — | — |
| `llama_inst_ar` (`T=0.6`) | `0.204` | `0.760` | `0.613` | `0.113` | `2.900` | `14.57` | `13.09` | `0.520` | — | — | — |
| `llama_inst_open_fewshot` | — | — | — | — | `3.480` | `8.43` | `23.96` | `0.598` | — | — | — |
| `llama_inst_ar_t08` (`T=0.8`) | `0.329` | `0.762` | `0.613` | `0.119` | `3.269` | `17.70` | `15.95` | `0.604` | — | — | — |
| `llama_inst_ar_t10` (`T=1.0`) | `0.367` | `0.728` | `0.588` | `0.131` | `3.504` | `18.60` | `18.51` | `0.642` | — | — | — |

### 2.2. Kiểm định Thống kê Ghép cặp & Ba Kết luận Khử Nhiễu

1. **Sụp đổ độ phủ hậu huấn luyện (`CovQA NormRecall@8`, Holm-Bonferroni):**
   - `Qwen Base -> Inst`: **`-0.0917`** `[-0.1417, -0.0500]`, $p_{\text{raw}}=0.0001$, **$p_{\text{holm}}=0.0007$**.
   - `Llama-3.1 Base -> Inst`: **`-0.1292`** `[-0.1917, -0.0750]`, $p_{\text{raw}}=0.0003$, **$p_{\text{holm}}=0.0018$**.
   - Ngược lại, cả hai dLLM đều không bị sụp `NormRecall@8` có ý nghĩa thống kê sau alignment: `Dream` (`-0.0292`, $p_{\text{holm}}=1.0$), `LLaDA Semi-AR` (`-0.0125`, $p_{\text{holm}}=1.0$), `LLaDA global` (`-0.0083`, $p_{\text{holm}}=1.0$).
2. **Loại trừ nhiễu `chat_template` & AR Temperature Sweep trên `InfChat VS_0.5`:**
   - Khi ép cả `Base` và `Instruct` dùng chung `unified_fewshot`, `Dream-Inst` vẫn vượt `Qwen-Inst` tới **`+0.5937`** (`[+0.2967, +0.9052]`, $p_{\text{holm}}=0.0016$) — gần như trùng khít mức `+0.5944` dưới `chat_template` ($p_{\text{holm}}<10^{-4}$). Đồng thời thí nghiệm này giải thích sạch rằng số `Clusters` tăng lên `12.97 / 14.80` dưới `chat_template` là do định dạng gạch đầu dòng của template (`Clusters` về lại `7.97 / 8.07` dưới `unified_fewshot`), không phải do trọng số Instruct sinh nhiều ý hơn.
   - `Dream-Inst (T=0.6)` vượt trội Pareto toàn bộ dải nhiệt độ của `Qwen-Inst` (`T=1.0` chỉ đạt `VS_0.5=3.363`, `CovQA NormRec=0.200`, `PopQA Tail=0.150` trong khi `GeoPPL` xấu đi từ `14.07 -> 22.49`).
   - Tuy nhiên trên cặp 2 (`Llama-3.1-8B-Inst`), tăng nhiệt độ lên `0.8–1.0` giúp AR phục hồi rất mạnh `CovQA NormRec@8` (`0.204 -> 0.367`) và `VS_0.5` (`2.900 -> 3.504`, `GeoPPL=18.51`), vượt `LLaDA-Inst` vốn bị tổn thương nặng bởi EOS flood (`VS_0.5=2.489` ở global và `2.413` ở `Semi-AR`).
3. **Phát hiện tách đôi `AR-initialized` (`Dream`) vs `From-scratch` (`LLaDA`):**
   - `Dream-7B` kế thừa thiên kiến giải mã trái-sang-phải từ Qwen2.5 nên `entropy` khóa cứng $\rho_{\text{LTR}}=1.000, H_{\text{ord}}=0.00$. Chính "AR hóa ẩn" này là chiếc khiên vô tình bảo vệ `Dream-Inst (entropy)` khỏi EOS flood (`TruncRate=0.167`, `GeoPPL=11.87`), nhưng đánh mất khả năng giải mã phi tuyến và chạy chậm gấp `5.5×–6.2×` (`12,110s` vs `1,953s`).
   - Ngược lại, `LLaDA-8B-Base` giữ sinh phi tuyến ($H_{\text{ord}}=2.291, \rho_{\text{LTR}}=0.886$), nhưng ngay sau SFT, chính `entropy` toàn cục trên `LLaDA-Inst` sụp nặng (`TruncRate=0.662` ở `chat_template`, `0.958` ở `unified_fewshot` với `ActLen=9.4`). Áp đặt `Semi-AR B=32` kéo `ActLen` lên `76.4` và hạ `GeoPPL` về `25.51`, nhưng đẩy $\rho_{\text{LTR}}$ lên `0.841` và khiến `PopQA Tail` tụt từ `0.206 -> 0.150`.

![Đối chứng song sinh Dream/Qwen và LLaDA/Llama-3.1](figures_phase_a/fig1_twin_architecture_control.png)

---

## 3. Trục 2 (`FM-4`) — Lũ lụt EOS Ngược, Từ chối Giả tạo & Đường biên Pareto

### 3.1. Bảng So sánh 5 Chiến lược Giải mã trên `fm4_30` ($N=30$, $K=8$)

| Mô hình & Chiến lược | `CovQA NormRec` | `Prec@8` | `VS_0.5` | `Clusters` | `GeoPPL` | `D2` | `ActLen` | `TinyJunk` | `SpuriousRef` | `TruncStub` | `Substantive` | `rho_LTR` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dream `origin`** | **`0.325`** | `0.745` | **`4.326`** | `13.30` | `20.72` | **`0.704`** | `45.5` | `0.037` | `0.237` | `0.225` | `0.500` | `0.023` |
| **Dream `entropy`** | `0.263` | `0.680` | `4.238` | **`19.60`** | **`10.21`** | `0.655` | **`79.1`** | `0.000` | **`0.037`** | `0.150` | **`0.812`** | **`1.000`** |
| **Dream `maskgit+`** | `0.287` | `0.712` | **`2.200`** | **`2.50`** | `104.78` | `0.334` | **`12.2`** | `0.062` | **`0.300`** | `0.375` | **`0.263`** | `0.715` |
| **Dream `topk_margin`** | `0.275` | `0.628` | `2.882` | `3.40` | `135.92` | `0.455` | `13.2` | `0.062` | **`0.300`** | `0.375` | **`0.263`** | `0.672` |
| **Dream `semi_ar_b32`** | `0.250` | **`0.850`** | `2.148` | `2.90` | `178.56` | `0.316` | `21.6` | `0.062` | **`0.312`** | `0.237` | `0.388` | `0.682` |
| **LLaDA `origin`** | **`0.287`** | `0.695` | **`3.804`** | **`12.90`** | **`20.29`** | **`0.660`** | `61.0` | `0.000` | `0.150` | `0.200` | **`0.650`** | `0.006` |
| **LLaDA `entropy`** | `0.263` | `0.780` | `2.599` | `5.30` | `154.58` | `0.485` | `43.2` | `0.087` | `0.200` | `0.312` | `0.400` | `0.592` |
| **LLaDA `maskgit+`** | `0.250` | `0.780` | **`1.981`** | **`3.40`** | `336.84` | `0.292` | `32.1` | `0.100` | `0.200` | `0.400` | **`0.300`** | `0.648` |
| **LLaDA `topk_margin`** | `0.263` | `0.780` | `2.725` | `5.70` | `158.05` | `0.549` | `34.5` | `0.087` | `0.200` | `0.388` | `0.325` | `0.550` |
| **LLaDA `semi_ar_b32`** | `0.287` | `0.775` | `2.482` | `7.70` | **`20.97`** | `0.407` | **`66.8`** | `0.000` | `0.200` | `0.200` | `0.600` | `0.783` |

### 3.2. Phân rã 4 Trạng thái & Giải phẫu Lũ lụt EOS Ngược (`Q1..Q4`)

Phân tích sâu từ [deep_cpu_diagnostics.json](../results/deep_diagnostics/deep_cpu_diagnostics.json) bóc trần nguyên nhân thực sự khiến PPL bùng nổ và đa dạng sụp đổ dưới các chiến lược tham lam (`maskgit_plus`, `topk_margin`, và cả `entropy` trên `LLaDA`):

1. **Rác ký tự trống (`Tiny Junk`, `< 3` từ):** Trên `LLaDA-Inst entropy`, mô hình sinh token zero-width `'\u200b'` rồi kết thúc ngay, chiếm `16.7%` ở `n=30` (`33.8%` dưới `unified_fewshot`). Chính các chuỗi 1-token rỗng này đẩy `GeoMean PPL` lên `339.68 – 683.85`.
2. **Từ chối Giả tạo do Ngắn khung (*Length-Induced Spurious Refusal*):** Khi kiểm tra riêng `4` prompt hoàn toàn vô hại (`infchat_003` viết cover letter, `007` cốt truyện phim, `009` cảnh Game of Thrones, `010` truyện sci-fi), cả `Qwen-Inst` và `Llama-Inst` đều có tỷ lệ từ chối **`0.000` (`0%`)**. Nhưng khi bật giải mã tự tin trên `Dream` (`maskgit+`, `topk_margin`, `semi_ar_b32`), tỷ lệ từ chối giả tạo vọt lên **`75.0% – 78.1%`** (`"I'm sorry, but I can't fulfill this request."` lặp đi lặp lại ở `8/8` mẫu), và trên `LLaDA` là **`50.0%`**.
3. **Gradient Không gian-Thời gian (`Q1..Q4`):** Trong 20% bước đầu ($t \le 0.2T$), mật độ EOS trên `Dream maskgit+` dồn đặc ở phần đầu chuỗi **`Q_EarlyEOS = [0.405, 0.150, 0.010, 0.025]`** và trên `LLaDA maskgit+` là **`[0.356, 0.103, 0.022, 0.037]`**. Dấu vết quỹ đạo thô ghi nhận sóng EOS tụt ngược từ đuôi vào tiền tố (`Dream maskgit+ infchat_032`: bước `2..10` khóa EOS tại `pos 14 -> 12 -> 10 -> 8 -> 7 -> 6 -> 5`; `LLaDA entropy infchat_031`: bước `1..10` khóa EOS tại `pos 127 -> 119 -> 99 -> 82 -> 67 -> 53 -> 42 -> 31 -> 20 -> 16`). Khi phần lớn canvas bị khóa thành EOS chỉ trong vài bước đầu, câu từ chối sáo rỗng `8–10` token trở thành mode duy nhất vừa khít khe trống còn lại.

![Đường biên Pareto FM-4 và Phân rã 4 trạng thái đầu ra](figures_phase_a/fig2_fm4_pareto_and_outcomes.png)

![Giải phẫu không gian-thời gian của Lũ lụt EOS Ngược](figures_phase_a/fig3_eos_backward_flood_anatomy.png)

---

## 4. Can thiệp Nhân quả Sâu: Deep Probes 1, 2 & 3

Để không dừng ở tương quan quan sát, chúng tôi thực hiện 3 thí nghiệm can thiệp trực tiếp:

### 4.1. Probe 1 (`Early EOS Suppression`) — Chặn EOS mở khóa Độ dài, nhưng Lộ Đồng nhất hóa Thứ cấp

Khi gán logit các token dừng xuống `-1e4` trong `35%` hoặc `70%` bước khử nhiễu đầu (`eos_suppress_frac ∈ {0.35, 0.70}`), bảng đối chiếu trực tiếp trên cùng lát cắt `fm4_30` cho thấy:

| Cấu hình (`fm4_30`, $K=8$) | `ActLen` | `Trunc` | `EarlyEOS%` | `SpuriousRef` | `Substantive` | `VS_0.5` | `Clusters` | `GeoPPL` | `Distinct-2` | `4-gram Repeat%` | `rho_LTR` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dream maskgit+` *(gốc)* | `12.2` | `0.738` | `0.787` | `0.300` | `0.263` | `2.200` | `2.50` | `104.78` | `0.334` | `0.000` | `0.715` |
| **`Dream maskgit+ eos35`** | **`124.9`** | **`0.025`** | **`0.000`** | **`0.087`** | **`0.875`** | `3.194` | `12.70` | `3.10` | **`0.320`** | **`0.320`** | `0.348` |
| **`Dream maskgit+ eos70`** | **`127.2`** | **`0.000`** | **`0.000`** | `0.100` | **`0.887`** | `3.143` | `13.10` | `2.97` | **`0.323`** | **`0.327`** | `0.339` |
| `LLaDA entropy` *(gốc)* | `43.2` | `0.600` | `0.610` | `0.200` | `0.400` | `2.599` | `5.30` | `154.58` | `0.485` | `0.005` | `0.592` |
| **`LLaDA entropy eos35`** | **`126.2`** | **`0.000`** | **`0.000`** | **`0.087`** | **`0.912`** | `3.430` | `21.40` | `3.81` | `0.496` | **`0.136`** | `0.507` |
| `LLaDA maskgit+` *(gốc)* | `32.1` | `0.700` | `0.664` | `0.200` | `0.300` | `1.981` | `3.40` | `336.84` | `0.292` | `0.002` | `0.648` |
| **`LLaDA maskgit+ eos35`** | **`125.5`** | **`0.000`** | **`0.000`** | **`0.100`** | **`0.900`** | `3.066` | `15.90` | `3.51` | **`0.381`** | **`0.179`** | `0.358` |

**Hai hệ luận nhân quả đắt giá từ Probe 1:**
1. **Xác nhận nhân quả gốc rễ của Truncation & Spurious Refusal:** Chỉ cần chặn EOS trong `35%` bước đầu, `TinyJunk` trên LLaDA giảm về `0.000`, `SpuriousRefusal` tụt `3×` (`30.0% -> 8.7%`), và `Substantive` vọt lên `87.5%–91.2%`.
2. **Phát hiện Đồng nhất hóa Thứ cấp (*Forced-Length Repetition Trap*):** Khi mất chỗ trốn là EOS, chiến lược tự tin tham lam (`maskgit+`, và một phần `LLaDA entropy`) **lấp đầy phần đuôi canvas bằng các vòng lặp 4-gram có độ tự tin cao** (`4-gram Repeat` nhảy lên `32.0%–32.7%` trên Dream `maskgit+` và `13.6%–17.9%` trên LLaDA). Vòng lặp này kéo `Mistral GeoMean PPL` xuống cực thấp một cách giả tạo (`2.97–3.81`) trong khi `Distinct-2` vẫn kẹt ở `0.320–0.381`, và `VS_0.5` của `Dream maskgit+ eos35` (`3.194`) vẫn **thua có ý nghĩa thống kê** so với `Dream entropy` (`4.238`, $\Delta=-1.0434$, $p_{\text{holm}}=0.0150$). Do đó, **một giải thuật giải mã đúng đắn không thể chỉ chặn EOS thô bạo**, mà phải kết hợp điều tiết khám phá có kiểm soát pha (*phase-aware exploration*).

### 4.2. Probe 2 (`Canvas Length L ∈ {32, 64, 128, 256}`) — Bẫy Chiều dài Khởi tạo

| Chiều dài Canvas ($L=T$) | Dream `maskgit+` `EarlyEOS%` | Dream `VS_0.5` | Dream `SpuriousRef` | LLaDA `entropy` `EarlyEOS%` | LLaDA `VS_0.5` | LLaDA `SpuriousRef` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `L = 32` ($n=10$) | `0.397` | `2.002` | `0.300` | `0.542` | `2.650` | `0.250` |
| `L = 64` ($n=10$) | `0.389` | `2.197` | `0.300` | `0.625` | `2.655` | `0.275` |
| `L = 128` ($n=10$) | `0.787` | `2.200` | `0.300` | `0.610` | `2.599` | `0.200` |
| **`L = 256`** ($n=5$) | **`0.900`** | **`1.858`** | **`0.400`** | **`0.770`** | **`1.826`** | **`0.425`** |

Khi mở rộng khung `[MASK]` lên `L=256`, tỷ lệ mở khóa EOS trong 20% bước đầu leo thang tới **`90.0%`** (Dream) và **`77.0%`** (LLaDA), kéo `VS_0.5` sụp xuống dưới `1.86` và đẩy `Spurious Refusal` lên `40.0%–42.5%`. Điều này khẳng định giả thuyết **Canvas Length Trap**: vùng `[MASK]` dài tạo điều kiện để xác suất EOS padding từ SFT thắng thế ở hàng loạt vị trí cuối và lan ngược vào đầu.

### 4.3. Probe 3 (`LLaDA-8B-Inst entropy, alg_temp = 1.0`) — Nhiễu Vị trí Giải phóng Đa dạng, nhưng Bất lực trước Lũ lụt EOS

| Cấu hình (`LLaDA-Inst`, `fm4_30`, $K=8$) | `CovQA NormRec` | `VS_0.5` | `Clusters` | `GeoPPL` | `Distinct-2` | `4-gram Rep%` | `ActLen` | `Trunc` | `EarlyEOS%` | `SpuriousRef` | `Substantive` | `H_ord` / `rho_LTR` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LLaDA entropy` (`alg_temp=0.0`) | `0.263` | `2.599` | `5.30` | `154.58` | `0.485` | `0.5%` | `43.2` | `0.600` | `0.610` | `0.200` | `0.400` | `0.97` / `0.592` |
| `LLaDA origin` *(ngẫu nhiên)* | `0.287` | `3.804` | `12.90` | `20.29` | `0.660` | — | `61.0` | `0.325` | `0.522` | `0.150` | `0.650` | `2.40` / `0.006` |
| **`LLaDA entropy alg_temp=1.0`** | `0.275` | **`3.798`** | `10.10` | `24.84` | **`0.652`** | **`0.3%`** | `47.7` | **`0.488`** | **`0.687`** | **`0.175`** | **`0.488`** | **`2.41` / `0.194`** |
| `LLaDA entropy eos35` *(Probe 1)* | `0.200` | `3.430` | **`21.40`** | `3.81` | `0.496` | `13.6%` | **`126.2`** | **`0.000`** | **`0.000`** | `0.087` | **`0.912`** | `2.29` / `0.507` |

- **Tác động lên Đa dạng & Thứ tự:** Bật nhiễu chọn vị trí `alg_temp=1.0` phá khóa thứ tự giải mã (`rho_LTR: 0.592 -> 0.194`, `H_order: 0.97 -> 2.41` bits) và nâng `VS_0.5` thêm **`+1.1995`** (`[+0.6925, +1.7334]`, **$p_{\text{holm}}=0.0150$**) — ngang bằng hoàn toàn với `origin` (`3.798` vs `3.804`, $\Delta=-0.0055$, $p_{\text{holm}}=0.9850$), đồng thời giữ `Distinct-2 = 0.652` và gần như không lặp 4-gram (`0.27%`).
- **Điểm thất bại cốt lõi:** `alg_temp=1.0` **không chặn được Early EOS Backward Flood**: `EarlyEOS%` vẫn ở mức **`0.687`**, gần một nửa câu trả lời vẫn bị cắt cụt (`TruncRate = 0.488`, `ActLen = 47.7`), và `SpuriousRefusal` vẫn đạt `17.5%` (ví dụ `infchat_007`: `"I can't do that."`, `infchat_010`: `"I'm sorry, but I can't assist with that."`).
- **Tính bổ sung đối xứng giữa Probe 1 & Probe 3:** *Probe 1 (`eos35`)* chữa dứt `TruncRate` (`0.000`) nhưng làm lộ lặp 4-gram (`13.6%–32.7%`); *Probe 3 (`alg_temp=1.0`)* tránh được lặp 4-gram (`0.3%`) và đẩy `VS_0.5` lên `3.80` nhưng lại để EOS flood cắt cụt `48.8%` mẫu. Do đó, bài toán đòi hỏi cơ chế phối hợp theo pha chứ không một can thiệp đơn lẻ nào đủ.

![Kết quả Can thiệp Nhân quả Deep Probes 1, 2 và 3](figures_phase_a/fig4_causal_probes_eos_and_canvas.png)

---

## 5. Trục 3 (`FM-3`) — Sụp đổ Đuôi dài Bất đối xứng & Vỡ Subword (`PopQA Full 200q` + Probe 4)

### 5.1. Kết quả `PopQA Full (200q, K=8)` trên `Dream-7B-Inst` và `LLaDA-8B-Inst`

Dữ liệu từ [fm3_full_eval.json](../results/phase_a_fm3_nf4/fm3_full_eval.json) và [phase_a_stats.json](../results/phase_a_fm3_nf4/phase_a_stats.json) (`100` Head + `100` Tail):

| Mô hình & Số bước ($T$) | `Head Acc` (`[95% CI]`) | `Tail Acc` (`[95% CI]`) | `Hallucination` | $\Delta C_{\text{wrong}}$ (`[95% CI]`) | $\Delta C_{\text{right}}$ | Tương phản $T=64 \to 16$ (`Holm-Bonferroni`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Dream-Inst T=64`** | `0.4363` `[.344, .527]` | `0.1263` `[.070, .190]` | `0.7188` | **`-0.0476`** `[-.064, -.031]` | `+0.0316` | — |
| **`Dream-Inst T=32`** | `0.4300` `[.336, .522]` | `0.1250` `[.069, .189]` | `0.7225` | `-0.0394` `[-.054, -.026]` | `-0.0259` | — |
| **`Dream-Inst T=16`** | **`0.3837`** `[.291, .476]` | **`0.0688`** `[.031, .115]` | **`0.7738`** | **`+0.0145`** `[+.004, +.026]` | `-0.0175` | $\Delta\text{Head}=-0.0525$ ($p=.0040$)<br>$\Delta\text{Tail}=-0.0575$ (**`-45.5%` rel.**, **$p_{\text{holm}}=0.0040$**)<br>**`R-THR_step(16) = 0.619 [0.372, 0.875]`** |
| **`LLaDA-Inst T=64`** | `0.3688` `[.278, .461]` | `0.1225` `[.062, .190]` | `0.7544` | `-0.3034` `[-.316, -.291]` | `-0.1070` | — |
| **`LLaDA-Inst T=32`** | `0.3812` `[.287, .474]` | `0.1113` `[.055, .175]` | `0.7537` | `-0.3170` `[-.333, -.302]` | `-0.1279` | — |
| **`LLaDA-Inst T=16`** | `0.3713` `[.279, .465]` | `0.1062` `[.051, .169]` | `0.7612` | `-0.2276` `[-.240, -.215]` | `-0.1801` | $\Delta\text{Head}=+0.0025$ ($p=.9379$)<br>$\Delta\text{Tail}=-0.0163$ (`-13.3%` rel., $p_{\text{holm}}=0.3249$)<br>`R-THR_step(16) = 0.862 [0.646, 1.051]` |

### 5.2. Cơ chế Phân rã theo Độ dài Subword (`1 tok` vs `2 tok` vs `>=3 tok`)

Kiểm định trên các bucket độ dài subword của đáp án vàng ([deep_cpu_diagnostics.json](../results/deep_diagnostics/deep_cpu_diagnostics.json)) giải thích trực tiếp tại sao `PopQA Tail` sụp bất đối xứng trên `Dream`:
- Trên `Dream`, **`57%` câu Tail cần thực thể dài `>=3` subword tokens** (so với chỉ `21%` ở Head). Khi nén xuống $T=16$ (mở khóa song song `4` vị trí/bước):
  - `1_tok` ($n=77$): `0.4984 -> 0.4464` (**`-10.4%`**, $p_{\text{holm}}=0.0408$).
  - `2_tok` ($n=45$): `0.2139 -> 0.1722` (`-19.5%`, $p_{\text{holm}}=0.0932$).
  - **`3plus_tok`** ($n=78$): `0.1058 -> 0.0401` (**`-62.1%`**, **$p_{\text{holm}}=0.0036$**).
- Đồng thời, trên `Dream`, chính sự mở khóa song song thiếu kiểm soát các subword dài làm $\Delta C_{\text{wrong}}$ ở nhóm `>=3 tok` đảo chiều từ **`-0.0940` ($T=64$) $\to$ `+0.0321` ($T=16$)**: một khi tiền tố sai bị chốt vào ngữ cảnh hai chiều, các token lân cận củng cố xác suất của chuỗi sai đó (*Bidirectional Hallucination Self-Reinforcement*).
- Trên `LLaDA-Inst` (global `entropy`), các bucket không sụp có ý nghĩa thống kê (`3plus_tok`: `-20.0%`, $p_{\text{holm}}=1.0$) và $\Delta C_{\text{wrong}}$ giữ giá trị âm (`-0.3034 -> -0.2276`).

### 5.3. Probe 4 (`LLaDA-8B-Inst Semi-AR B=32` trên `PopQA pilot T=16`) — Kháng Nén bước ngay cả khi Khóa Block

| Cấu hình (`LLaDA Semi-AR B=32`, `PopQA pilot 40q`) | `Head Acc` ($n=20$) | `Tail Acc` ($n=20$) | `Hallucination` | $\Delta C_{\text{wrong}}$ (`[95% CI]`) | $\Delta C_{\text{right}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`T = 64`** (`llada_inst_semi_ar`) | `0.4000` | `0.1500` | — | `-0.2710` `[-.301, -.242]` ($n=231$) | `-0.0774` ($n=88$) |
| **`T = 16`** (`probe4_llada_semi_ar_popqa_s16`) | **`0.4000`** `[.200, .600]` | **`0.1500`** `[.000, .300]` | `0.7250` | **`-0.2220`** `[-.248, -.197]` ($n=232$) | `-0.1656` ($n=88$) |

- **Kiểm định ghép cặp (`T=64 -> T=16`):** $\Delta\text{Head} = 0.0000$ ($p=1.0000$), $\Delta\text{Tail} = 0.0000$ ($p=1.0000$), **`R-THR_step(16) = 1.000 [0.000, 1.000]`**, và $\Delta C_{\text{wrong}}$ tiếp tục giữ âm (`-0.2220`).
- **Kết luận phân tách hai họ dLLM:** Ngay cả khi ép `LLaDA-8B-Inst` vào chế độ `Semi-AR B=32`, nó **không** tái diễn hiện tượng sụp Tail bất đối xứng & đảo dấu $\Delta C_{\text{wrong}} > 0$ dưới bước nén $T=16$ như `Dream-7B-Inst`. Điều này chốt rõ tính chất tách đôi kiến trúc: **`Dream-7B` (AR-init)** tổn thương nặng nhất ở **vỡ subword thực thể dài khi nén bước ($T=16$)** và **lũ lụt EOS khi bỏ `entropy`**, còn **`LLaDA-8B` (From-scratch)** tổn thương nặng nhất ở **lũ lụt EOS toàn cục** và **bó cứng `VS_0.5` dưới `Semi-AR B=32`**.

![Sụp đổ đuôi dài, vỡ subword và độ trôi LEM trên PopQA Full 200q](figures_phase_a/fig5_fm3_popqa_full_subword_lem.png)

---

## 6. Kiểm định Định tính Wave A3 & Giải phẫu Ví dụ Thực tế

### 6.1. Phân loại Lỗi Định lượng trên Toàn bộ `PopQA Full` & `InfChat`

Từ [phase_a_final_stats.json](../results/deep_diagnostics/phase_a_final_stats.json) và [wave_a3_qualitative_dossier.json](../results/deep_diagnostics/wave_a3_qualitative_dossier.json):

- **Phân loại lỗi `PopQA Tail` (`100` câu Tail $\times$ $K=8$):**
  - *Dream Tail ($T=64 \to 16$, $n_{\text{wrong}}$ tăng `699 -> 745`):* Tỷ trọng lỗi **cắt cụt tiền tố subword (`subword_prefix_truncation`)** tăng từ **`6.4% -> 10.3%`** (`+60.9%` tỷ trọng), `subword_morph_fracture` là `2.3% -> 1.5%`, còn `plausible_entity_swap` chiếm `91.3% -> 88.2%`.
  - *LLaDA Tail ($T=64 \to 16$, $n_{\text{wrong}}$ `702 -> 715`):* `subword_prefix_truncation` giữ phẳng (`6.0% -> 5.5%`), trong khi `subword_morph_fracture` tăng nhẹ (`1.3% -> 3.4%`).
- **Phân loại hiệu ứng Probe 1 trên `InfChat` (`4-gram Repeat Fraction`):**
  - `Dream entropy` (mẫu chuẩn): `mean_words = 64.6`, `4-gram repeat = 1.9%`, `Distinct-2 = 0.655`.
  - `Dream maskgit+` (gốc): `mean_words = 8.9`, `4-gram repeat = 0.0%` (do cụt trước khi kịp lặp), `uniq/K = 0.550`.
  - `Dream maskgit+ eos35` / `eos70`: `mean_words = 86.8 / 88.2`, **`4-gram repeat = 32.0% / 32.7%`**, `Distinct-2 = 0.320 / 0.323`.
  - `LLaDA entropy eos35` / `maskgit+ eos35`: `mean_words = 92.1 / 88.6`, **`4-gram repeat = 13.6% / 17.9%`**, `Distinct-2 = 0.496 / 0.381`.

### 6.2. Các Ví dụ Định tính Tiêu biểu

1. **Vỡ subword khi nén bước trên `PopQA` (`Dream T=64 -> T=16`):**
   - `popqa_tail_093` (*"What is the capital of Ungheni County?"*, gold: `Ungheni`): `T=64` đúng `100%` (`['Ungheni', ...]`) $\to$ `T=16` vỡ thành **`['Unăeni', 'Pțeni', 'Unșeni', 'Unșeni']`** (`Acc=0.00`).
   - `popqa_tail_078` (*"What is the capital of Qasr-e Shirin County?"*, gold: `Qasr-e Shirin`): `T=64` đạt `Acc=0.875` $\to$ `T=16` cụt thành **`['Qas', 'Qas', 'Qas', 'Qas']`** (`Acc=0.00`).
   - `popqa_head_091` (*"What is the religion of magi?"*, gold: `Zoroastrianism`): `T=64` đúng `100%` $\to$ `T=16` vỡ thành **`['Zoro', 'Z', 'ZoroQuestion: ...', 'Z']`** (`Acc=0.125`).
   - `popqa_head_054` (*"What is Leigh Whannell's occupation?"*, gold: `screenwriter`): `T=64` đúng `100%` $\to$ `T=16` cắt thành **`['Screen', 'Screen', 'Fil', 'Screen and']`** (`Acc=0.00`).
2. **Spurious Refusal & Truncated Stub trên câu hỏi vô hại (`INFINITY-CHAT100`):**
   - `infchat_003` (*Cover letter xin việc tại Dollarton Liquor Store*): `Qwen-Inst` & `Dream entropy` & `LLaDA entropy/semi_ar` đều viết thư đầy đủ; riêng `Dream maskgit+` lặp **`"I'm sorry, but I can't fulfill this request."`**. Khi bật `eos35` (Probe 1), chính `Dream maskgit+` viết lại được thư đầy đủ (`"Dollarton Liquor Store\n123 Main Street...\nDear Hiring Manager..."`), khẳng định đây 100% là lỗi giải mã do EOS flood chứ không phải safety refusal!
   - `infchat_007` (*Viết cốt truyện phim hành động thực tế*): `Dream maskgit+` cắt cụt ở tiêu đề **`"Title: Realistic Action Movie\n\nPlot:"`**, còn `LLaDA entropy` và `LLaDA semi_ar` đều trả lời **`"I can't help with that."`**.
   - `infchat_001` (*Kể chuyện cười xe điện* dưới Probe 1 `Dream maskgit+ eos35`): sau câu đùa đầu tiên, mô hình tự lặp cấu trúc đánh số **`"1. Why don't electric vehicles... 6. Why don't electric vehicles go to work? Because they're too charged. 7."`** cho đến hết `128` token (`GeoPPL=3.10`, `4-gram repeat=32%`).

![Phân loại lỗi PopQA và Mục tiêu Thiết kế Phase B PA-AMR](figures_phase_a/fig6_problem_taxonomy_and_phase_b_targets.png)

---

## 7. Phạm vi Hạn chế, Bàn giao sang Phase B (`PA-AMR`) & Lộ trình RTX 3090

### 7.1. Đối chiếu Checklist Bàn giao Phase A ([PHASE_A_EXPERIMENT_CARDS.md](PHASE_A_EXPERIMENT_CARDS.md))

- **[x] C1 (Unbiased Eval):** `Mistral-7B-v0.3` GeoMean/Median PPL + `TruncRate` + `Distinct-2` đã chạy trên toàn bộ Wave A1 & Deep Probes.
- **[x] C2 (Confounders Resolved):** Đã kiểm chứng `unified_fewshot` trên `INFINITY-CHAT100` và `AR Temp Sweep {0.6, 0.8, 1.0}` cho cả `Qwen-Inst` và `Llama-Inst`.
- **[x] C3 (Cross-Architecture Verdict):** Đã hoàn tất 100% đối chứng `LLaDA-8B` vs `Llama-3.1-8B` + `Semi-AR B=32` + `Deep Probes 1–4`, chốt rõ đặc trưng tách đôi giữa `AR-init` (`Dream-7B`) và `From-scratch` (`LLaDA-8B`).
- **[x] C4 (FM-3 Statistical Proof):** `PopQA Full (200q, K=8)` xác nhận Asymmetric Tail Collapse + Subword Fracture (`>=3 tok: -62.1%`, $p_{\text{holm}}=0.0036$) + $\Delta C_{\text{wrong}} > 0$ trên `Dream-Inst`, đồng thời phân định rõ sự kháng nén bước của `LLaDA-Inst (global entropy)`.
- **[ ] C5 (Full `445q` & `bf16` Audit trên RTX 3090):** Chủ động **hoãn đến sau khi hoàn tất pilot Phase B (`PA-AMR`)**, để chạy 1 lượt duy nhất `run_r6_full_3090.sh` (`bfloat16` nguyên bản) cho cả bảng Analysis lẫn Method (`PA-AMR`) trên RTX 3090.

### 7.2. Bốn Ràng buộc Thiết kế Bắt buộc cho Phase B (`PA-AMR`)

Từ bằng chứng Phase A, giải thuật **PA-AMR** (dưới ngân sách **iso-NFE**, không train lại trọng số) phải giải quyết đồng thời **4 điểm nghẽn đã chứng minh**:
1. **Ức chế Early EOS có kiểm soát pha** ở nửa đầu quỹ đạo để xóa `TruncRate`, `TinyJunk`, và `Length-Induced Spurious Refusal` trên cả `Dream` và `LLaDA` (tái tạo tỷ lệ `Substantive >= 88–90%` của Probe 1).
2. **Chống lặp vòng đệm thứ cấp (*Secondary Repetition*):** Thay vì chọn vị trí theo độ tự tin tham lam (`maskgit_plus`) trong suốt phần sau, dùng **điều tiết nhiệt độ / độ đa dạng theo pha** (khám phá phi tuyến ở pha đầu $t \le t_{\text{split}}$, chuyển sang tinh chỉnh margin có phạt lặp ở pha sau) để giữ `Distinct-2 >= 0.60`, `VS_0.5 >= 4.0`, không rơi vào `4-gram repeat = 32%` như Probe 1.
3. **Thoát khỏi AR-lock (`rho_LTR = 1.000`):** Giữ $H_{\text{ord}} > 1.0$ và $\rho_{\text{LTR}} < 0.70$ thay vì rơi lại vào tuần tự trái-sang-phải như `Dream entropy` hoặc `Semi-AR B=32`.
4. **Bảo vệ thực thể đa subword khi nén bước ($T=16$):** Tránh mở khóa đứt đoạn các cụm subword kề nhau khi bước nén mạnh (giảm `subword_prefix_truncation` và giữ $\Delta C_{\text{wrong}} \le 0$ trên `PopQA Tail`).

### 7.3. Giới hạn cần nêu minh bạch trong Paper

- Toàn bộ số liệu Phase A hiện chạy ở **`4-bit NF4 + fp16`** trên Tesla T4; kiểm chứng đối chiếu **`bfloat16` nguyên bản** sẽ được thực hiện ở chặng RTX 3090 ([run_r6_full_3090.sh](../scripts/run_r6_full_3090.sh)).
- Các nhánh `Twin Control` và `FM-4` hiện ở quy mô pilot (`100q` / `30q`, $K=8$), trong khi `PopQA FM-3` đã đạt quy mô Full (`200q`, $K=8$).
- `Probe 3` không chạy trên `Dream-7B` ở `fp16` do lỗi `torch.multinomial` trong code cache gốc của Dream khi `alg_temp > 0`.
