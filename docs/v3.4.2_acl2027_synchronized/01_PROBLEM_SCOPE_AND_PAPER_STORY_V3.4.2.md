# 01. Problem Formulation, Theoretical Story & Locked ACL Outline (`V3.4.2`)

> **Mục tiêu tài liệu:** Khóa **câu chuyện khoa học Mechanism-Centric**, nguyên lý thống nhất ***Confidence-Role Entanglement in Masked Diffusion Decoding***, **bố cục chuẩn ACL truyền thống (`§1–§8`, `Related Work` tại `§2`)**, **bản đồ Claim `C0–C6`**, và **8 ranh giới khẳng định** cho ACL 2027 Special Theme Track (*Homogenization and Knowledge Collapse in LLMs*).

---

## 1. Tiêu đề Định hướng & Phát biểu Bài toán (*Problem Formulation*)

- **Tiêu đề định hướng (`V3.4.2`, Mechanism-Centric, bỏ hoàn toàn cụm *"Step-1 Entropy Collapse"* theo Gate M0-B):**
  > *Which Answers Remain Reachable? Disentangling Confidence-Role Entanglement in Diffusion Language Model Decoding*
  *(Phụ đề/phiên bản chi tiết hơn cho `§1`: "...Disentangling `<eos>` Commitment, Confidence Filtering, and Order Lock-In in Diffusion Language Models".)*
- **Câu hỏi nghiên cứu trung tâm (*Core Research Question*):**
  > Khi truy vấn độc lập nhiều lần ($K = 8 \to 32$, `i.i.d.`) một mô hình ngôn ngữ khuếch tán rời rạc (dLLM) dưới **trọng số cố định**, vì sao xác suất bất định nội tại tại các vị trí `[MASK]` không chuyển hóa được thành độ phủ các đáp án đúng và ý tưởng hợp lệ (*reachability*) — và các vai trò bị trói buộc vào một đại lượng confidence duy nhất trong bộ giải mã đã gây ra nút thắt nhân quả nào trên cả **full-canvas dLLM** lẫn **block diffusion**?
- **Định nghĩa tường minh của *Reachability* trong paper:**
  - *Reachability* là **phần phân phối tri thức và ý tưởng hợp lệ thực sự chạm tới được** dưới cặp `(trọng số cố định, bộ giải mã cố định)` với ngân sách lấy mẫu hữu hạn $K$ (`K = 8` bảng chính, `K = 32` kiểm tra bão hòa) và ngân sách suy luận khớp (`NFE`).
  - Phân tách rõ **2 trục suy giảm độc lập**:
    1. **Suy giảm tỷ lệ dùng được (*Usable-Answer Yield Loss*):** Đầu ra rỗng (`pos-0 <eos>`), cụt sớm (`<12w`), từ chối giả, lặp 4-gram (`Rep4`), hoặc vượt độ dài quy định (`Short-Answer Overshoot`).
    2. **Co cụm trong các phản hồi hợp lệ (*Within-Valid Mode Concentration*):** Đầu ra vẫn đúng ngữ pháp/hợp lệ (`0` rỗng, accuracy giữ vững), nhưng hội tụ lặp lại vào 1–2 nhóm đáp án hoặc cùng một ý tưởng dù trọng số vẫn chứa tri thức rộng hơn (kiểm chứng bằng `Equal-Hit Rarefaction` và `SymValidPair` / `NoveltyBench`).

---

## 2. Nguyên lý Thống nhất Cốt lõi: *Confidence-Role Entanglement*

> [!IMPORTANT]
> **Nâng cấp lý thuyết quan trọng nhất của `V3.4.2` (trả lời thẳng phản biện ACL §5–§7):**
> Thay vì đóng khung theo kiểu "phương pháp ghép hai heuristic `SAS` + `SN-COE`", toàn bộ `§1–§6` của paper xoay quanh một phát hiện cơ chế thống nhất kiểm chứng được trực tiếp từ mã nguồn dLLM (`maskgit_plus` / `low_confidence`): **Confidence-Role Entanglement**.

### 2.1 Một đại lượng confidence $c_i$ đang bị ép gánh 4 vai trò xung đột

Trong các bộ giải mã mặc định của `Dream-7B`, `LLaDA-8B`, `LLaDA2.0-mini`, và `SDAR-8B-Chat-b32` ([src/llada_sampler.py](../../src/llada_sampler.py#L129-L143), [src/model_loader.py](../../src/model_loader.py#L288-L320), [src/block_order_sampler.py](../../src/block_order_sampler.py#L75)), ở mỗi bước khử nhiễu $t$, decoder sinh ứng viên $\hat{y}_i \sim p_T(\cdot \mid x_t, i)$ rồi tính điểm xếp hạng vị trí $c_i = p_T(\hat{y}_i)$ để chọn top-$k$ ô commit. Cách dùng **một điểm số đơn lẻ $c_i$** này trói buộc 4 quyết định khác bản chất:

1. **Vai trò 1 — Dừng sinh (`<eos>` vs Content Commitment):** Các vị trí đệm dự đoán `<eos>` thường đạt $c_i \approx 0.99$, cạnh tranh thắng trực diện với các vị trí nội dung chưa chắc chắn. Hệ quả: ở `C00`, **`First EOS Step` xảy ra TRƯỚC CẢ `Pos0 Step`** (`Dream: 7.22 < 15.41`, `LLaDA: 16.11 < 21.48`), chốt ranh giới kết thúc trước khi mở token nội dung đầu tiên; còn `EOSER` hạ $c_i$ của `<eos>` theo thời gian toàn cục lại ép `Pos0` commit sớm (`21.48 → 10.03`) vào mode có xác suất cao nhất, gây `Rep4%` tăng và khóa nhiệt độ `Dream` (`22 → 22`).
2. **Vai trò 2 — Lọc token sau khi lấy mẫu (*LCR Token Filtering* vs *TPP Select-then-Sample*):** Vì $c_i = p_T(\hat{y}_i)$ dùng xác suất của token *đã sample*, các token đuôi hợp lệ dù được sample vẫn bị loại khỏi top-$k$ nếu ở bước đó có vị trí khác đạt confidence cao hơn — làm lệch phân phối có điều kiện $P(\hat{y}_i \mid \text{committed}) \ne p_T(\hat{y}_i)$. Tuy nhiên, khác với toy model độc lập, trên dLLM Instruct nút thắt áp đảo vẫn là `<eos>` cạnh tranh thắng nội dung (nên `TPP` đơn lẻ trong `WS-2` vẫn cắt cụt `68.8%–87.5%` và `TPP+eos35` nổ `Rep4 = 10.2%–20.6%`). **Gate B1** sẽ tách sạch đóng góp của `LCR` vs `TPP`.
3. **Vai trò 3 — Ghép cặp nhiệt độ (*Temperature Coupling* `T_rank = T_sample`):** Cùng phân phối $p_T = \text{TopP}(\text{softmax}(z / T))$ dùng cho cả sample token lẫn xếp hạng vị trí. Tăng $T$ vừa làm phẳng phân phối từ vựng, vừa làm phẳng biên độ điểm giữa các vị trí. **Gate B1** chạy đối chứng tách `T_rank = 0.6` cố định, `T_sample = 1.0` để đo độc lập từng kênh.
4. **Vai trò 4 — Thang đo xếp hạng vị trí không bất biến kiến trúc (*Scale-Sensitive Order Lock-In*):** Biên độ chênh lệch của $c_i$ khác nhau rất mạnh giữa các mô hình: cùng một `alg_temp = 0.20` (tương đương nhiễu Plackett–Luce trong `OSE`), `Dream` đảo tới `92.9%` vị trí (kéo `ΔFirst EOS = +7.33`, tụt `Acc -3.75%`), `LLaDA` đảo `65.3%`, `LLaDA2` đảo `23.0%`, còn `SDAR` chỉ đảo `9.6%` (`Cov Groups 28 → 28`).

### 2.2 Sơ đồ Cơ chế 3 Tầng → Gỡ rối Tối giản (`Decoupling`)

```mermaid
flowchart TD
    M["Fixed-Weight dLLM (Full-Canvas: Dream-7B, LLaDA-8B | Block-32: SDAR-8B, LLaDA2.0-mini)"] --> E["Confidence-Role Entanglement: c_i = p_T(y_hat_i) gánh 4 vai trò"]
    E --> L1["Tầng 1: Matched-T & Temperature Asymmetry (Card 1)\nBase dLLM ~50% AR Base @ T=0.6 & T=1.0; Dream C10 bị khóa 22->22"]
    E --> L2["Tầng 2: Stopping Policy Trade-off (E1-E3, WS-3, Card 1)\nTAPS sụp Pos0 (>110x); C00 chốt First EOS < Pos0; EOSER C10 ép Pos0 sớm & tăng Rep4"]
    E --> L3["Tầng 3: Order Lock-In x LCR Filtering x T_rank/T_sample (Card 2, Gate M0-B, Gate B1)\nH_order thấp (0.070-0.855); Gate M0 Pos0 không sụp (1.46 bits); Task 5A T=1.0xOrder -> 48 (+>2x)"]
    L1 --> D["Phép Gỡ rối Tối giản (Decoupling — Phase B)"]
    L2 --> D
    L3 --> D
    D --> D1["1. SAS (State-Aware Stopping): tách bảo vệ Pos-0/prefix rỗng khỏi ép Pos-0 sớm"]
    D --> D2["2. LCR vs TPP Audit (Gate B1): tách lọc token khỏi chọn vị trí"]
    D --> D3["3. SN-COE + T phù hợp: chuẩn hóa thang điểm vị trí, giải phóng T_sample"]
```

---

## 3. Bố cục Chuẩn ACL Truyền thống (`§1 → §8`, *Classic Zero-Risk Structure*)

Đã khóa theo quyết định đồng bộ với session song song ([04_GATE_G1_...md](../v3.4_phase_a_complete/04_GATE_G1_VERDICT_AND_PHASE_BC_ROADMAP_V3.4.md#L103-L113)): đặt `Related Work` tại **`§2`** truyền thống, nhưng đưa **Teaser 3 tầng + tóm tắt 3 insight cốt lõi** lên cuối `§1` để reviewer nắm ngay đóng góp từ Trang 1–2:

| Mục | Tên mục & Độ dài dự kiến (~8 trang Main) | Nội dung & Hình/Bảng bắt buộc |
| :---: | :--- | :--- |
| **`§1`** | **Introduction** *(~1.2 trang)* | Bài toán *Reachability* dưới trọng số cố định; **Teaser Figure 1** minh họa *Confidence-Role Entanglement*; 3 insight cốt lõi (`Matched-T Base Gap`, `EOSER Two-Way Trade-off`, `Lock-In × First EOS < Pos0 × T×Order`); 3 đóng góp (Analysis, Minimal Decoupling, Confirmatory Study). |
| **`§2`** | **Related Work** *(~0.8–1.0 trang)* | 3 cụm súc tích + **Bảng 1 (Positioning Matrix)** theo trục `Fixed-Weight / Training-Free / i.i.d. / Matched-NFE / Block-Diff` (chi tiết bên dưới). |
| **`§3`** | **Background & Symmetric Evaluation Protocol (`C0`)** *(~1.0 trang)* | Formalize reverse masked diffusion, 4 vai trò của $c_i$, danh mục **10 model** (4 Full-Canvas Base/Inst + 2 Block-32 + 4 AR Twin), **3 benchmark** (`CoverageQA`, `INFINITY-CHAT100`, `Short-Answer Suite`), kiểm định công bằng `E6 V2` + giao thức `Option A` (Multi-Embedder + NLI + 2 Strong `NoveltyBench v1.1` Judges). |
| **`§4`** | **Disentangling Decoding-Time Homogenization (`C1–C5`)** *(~2.0 trang)* | **Trái tim phân tích:** `§4.1` Tầng 1 Matched-T (`T=0.6, 1.0`, Base vs Inst); `§4.2` Tầng 2 Stopping Trade-off (`TAPS` pos-0 collapse, `WS-3` `<eos>` spillover, `EOSER C10−C00` `First EOS` vs `Pos0 Step`); `§4.3` Tầng 3 Order Lock-In (`H_order`, `Gate M0-B`, `T × Order` 2×2 `22→48`), tách `LCR vs TPP` & `T_rank vs T_sample` (`Gate B1`). |
| **`§5`** | **Decoupling via SAS & SN-COE (`C6`)** *(~0.8 trang)* | Công thức hóa gọn **State-Aware Stopping (`SAS`)** + **Scale-Normalized Non-Stop Order Exploration (`SN-COE`)** (kèm lựa chọn nền `LCR`/`TPP` từ `Gate B1`), matched-NFE, `i.i.d.` single-sample, không cần tuning theo từng kiến trúc. |
| **`§6`** | **Main Confirmatory Results & Ablations (`Card 3–4`)** *(~1.5 trang)* | Bảng chính **3 khối tách `\midrule`** trên `test_unseen (145q) + short_test (30q)` (Tầng 1 `i.i.d.` vs Tầng 2 `Non-i.i.d. SR / Method+SR / AR Twins`), Ablation `2×2` (`SAS`, `SN-COE`), Non-Inferiority check trên Accuracy ($\delta_{\text{NI}} = -0.03$), chuyển giao Block Diffusion (`LLaDA2.0-mini`, `SDAR`), và đường cong `K=8→32` + Equal-Hit Rarefaction. |
| **`§7`** | **Automated Multi-Judge Audit & Qualitative Trajectory Analysis (`Card 5 Option A`)** *(~0.7 trang)* | Kết quả **2 Strong `NoveltyBench v1.1` Judges** (`distinct_k`, `utility_k`, `12/12` gate, cross-judge ARI), đối chứng 3 embedders + `DeBERTa` NLI-Ideas, và **bộ ví dụ quỹ đạo định tính** chỉ rõ valid mode nào bị default decoder bỏ lỡ và được mở lại nhờ gỡ rối bước nào. |
| **`§8`** | **Conclusion, Limitations & Ethics Statement** *(~0.5 trang + Checklist)* | Tổng kết nguyên lý khoa học; nêu trung thực giới hạn (Zero Human Table / phụ thuộc automated multi-judge nhưng 100% JSONL công khai; không khái quát hóa ngoài i.i.d. fixed-weight); ACL Responsible NLP Checklist. |

### 3.1 Ma trận Định vị `§2 Related Work` (Chống đè Novelty 2025–2026)

| Nhóm công trình | Đại diện tiêu biểu | Đóng góp đã xác nhận | Khoảng trống & Điểm phân biệt của Paper này (`V3.4.2`) |
| :--- | :--- | :--- | :--- |
| **1. LLM Homogenization & Knowledge Collapse** | *Artificial Hivemind* (NeurIPS'25), *NoveltyBench* (2025–26), *Verbalized Sampling* (2025–26), *Where Does Diversity Collapse?* (`2604.16027`), *What & Whose Knowledge?* (EMNLP'26) | Đo hội tụ open-ended & epistemic diversity; quy nguyên nhân chính cho SFT/RLHF/typicality bias trong AR. | Ta chuyển câu hỏi `Yield` vs `Within-Valid Concentration` sang **decoding-time dLLM dưới trọng số cố định** (thấy gap ~2× ngay ở **Base model** trước RLHF); *Verbalized Sampling* không vừa $K=8$ đáp án dài vào canvas cố định `L=64/128`. |
| **2. dLLM Stopping, Padding & Length Control** | *Rainbow Padding* (ICLR'26), *VoidPadding* (`2606.17999`), *EOSER* (`2509.23924`), *DAEDAL* (ICLR'26), *Survival-Guided* (EMNLP'26) | Phát hiện `<eos>` overflow (`Rainbow`), chỉnh `<eos>` khi train hoặc thời gian giải mã (`EOSER`, `DAEDAL`). | `Rainbow`/`VoidPadding` cần **train lại**; `EOSER` chưa được đo cái giá 2 chiều (`Pos0` sớm, `Rep4%` tăng, khóa `Dream T=1.0`); `DAEDAL` giữ 31–40% `<12w` ở `InfChat` và tụt `CovQA` trên `LLaDA`. Ta chứng minh `First EOS < Pos0` và thay `EOSER` bằng `SAS`. |
| **3. dLLM Unmasking Order, Filtering & Exploration** | *TAPS* (NeurIPS'26), *Who Gets Unmasked? (`FFS`)* (`2610.24795`), *RPD* (`2609.36452`), *LCR Traps Flexibility (`TPP/EGI`)* (`2609.34509`), *Sample the Order (`OSE`)* (ICLR'27 sub), *Flexibility Trap* (ICML'26), *Answer First Reason Later* (`2608.05687`), *ReMDM* (`2503.00307`), *Self-Repulsive (`SR`)* (`2609.39560`) | `FFS` chỉ ra sampler bias về stereotype trên Dream/LLaDA; `RPD` trì hoãn bằng prefix stability; `TPP/EGI` tách LCR filtering; `OSE` đề xuất Plackett–Luce order sampling không đổi token temp; `Answer First` nghiên cứu CoT math accuracy; `ReMDM` remask hậu kiểm; `SR` đẩy nhau theo lô. | **(1) Khác `Answer First`:** bài đó đo reasoning accuracy trên GSM8K/MATH, không nghiên cứu `<eos>`/homogenization. **(2) Bác bỏ luận điểm cực đoan của `OSE`:** ta chứng minh pure Plackett–Luce order sampling bị `EOS` & độ sắc `NonEOS` khóa trên `LLaDA T=0.6` (chỉ bật **`22→48`** khi mở **`T=1.0 × Order`**) và lệch thang 9.6% vs 92.9% giữa `SDAR` và `Dream`. **(3) Tách `LCR` vs `TPP` (`Gate B1`)** + đối chứng trực diện **`ReMDM-cap`**, **`EGI`**, và **`SR`** (ở tầng Non-`i.i.d.`). |

---

## 4. Bản đồ Claim Đã Khóa (`C0–C6`, Phiên bản `V3.4.2`)

| ID | Nội dung Claim (Hiệu chỉnh `V3.4.2`) | Bằng chứng trực tiếp | Trạng thái | Ranh giới & Lưu ý Trung thực |
| :---: | :--- | :--- | :---: | :--- |
| **C0** | Bộ đo đối xứng text-only (`CovQA` + `InfChat` clean cosine + `short_suite`) không thiên vị AR vs dLLM và được kiểm chứng khách quan. | `src/metrics/` + **`E6 V2`** (4-matcher max gap `0.53%`, alias-free count, `DeBERTa` NLI `0/76` missed, 3 embedder $\rho = 0.919\text{--}0.981$) + **`Card 5 Option A`**. | **`CONFIRMED (E6 V2); AUDIT OPTION A LOCKED`** | `Mistral-7B` (`9/12`) chỉ giữ vai trò tham khảo cũ; ở Phase C thay hoàn toàn bằng **2 Strong LLM Judges (`NoveltyBench v1.1`) đều vượt `12/12` gate** + công khai 100% JSONL. |
| **C1** | Nhiễu prompt (`TAPS`) gây sập rỗng `pos-0 <eos>` ngay tại bước kích hoạt $s^\star$ trên `Dream` (độc lập với `EOSER`, không xảy ra trên `LLaDA`). | **`E1`**, **`E2`**, **`E3`** (bước $s^\star$: `>110×–186×` `P(stop@0)` & veto `--forbid-stop-at-pos0` `74→0`, `p_holm = 0.032`), **`E8`**. | **`CONFIRMED (Multi-Tier)`** | Ghi nhận đây là **causal case study** đặc thù của `TAPS` trong điều kiện thử nghiệm trên `Dream`, không quy kết cho toàn bộ ứng dụng `TAPS` trên mọi backbone. |
| **C2** | Cam kết `<eos>` sớm lan truyền hai chiều sang các ô `[MASK]` lân cận (`100%` xuất hiện ở `40/40` prompt), nhưng chặn cứng `<eos>` đơn thuần không khôi phục độ phủ mà gây lặp/overshoot. | **`WS-3 BF16`** (`15 InfChat`) + **`E7`** (`15 CovQA`, `40/40`, `n=60` rollouts) + **`WS-5`** (`const05`/`ON+ON`). | **`CONFIRMED (Multi-Tier)`** | Lan truyền cục bộ `1–4` token (`95% CI > 0`); Branch C kéo `ActLen 6.3→27.9` nhưng nhóm đáp án hầu như đứng yên (`16→18`). |
| **C3** | Khoảng cách dLLM vs AR là có thật ở **cùng nhiệt độ (`T = 0.6` & `T = 1.0`)**, đặc biệt trên `Base` (~1/2 số nhóm; `Dream-Base T=0.6 p_holm=0.0084`, `LLaDA-Base T=1.0 p_holm=0.0091`) và nới rộng khi tăng `T=0.6→1.0`. | **`Card 1`** (`20` run `val_unseen`, `6` run `K=32`, `14` paired contrasts + rarefaction). | **`HYPOTHESIS-LOCKED ON VAL (n=20)`** | Không kết luận "kiến trúc diffusion bẩm sinh gây collapse", chỉ kết luận **reachability gap đã hiện diện ngay tại Base dLLM trước RLHF** và không biến mất khi khớp nhiệt độ; xác nhận thống kê trên `test_unseen (145q)`. |
| **C4** | **`EOSER (C10)` là đánh đổi 2 chiều có cơ chế rõ:** cải thiện yield trên `InfChat` `T=0.6` (`Short<12w 65–68% → 21–31%`, `GeoPPL 40–43 → 10–13`), nhưng kéo `Pos0 Step` sớm trên cả 20 câu (`21.48→10.03`), tăng `Rep4%` ở cả 4 cặp (`p_raw=0.0025–0.0365`), làm tụt `Cov Groups` so với `C00`, và khóa `Dream` ở `T=1.0` (`22→22`). | **`Card 1`** (`4` `eoser_cost_*` contrasts) + **`TRAJECTORY_MECHANISMS.md`** (`Pos0 Step`, `First EOS < Pos0`) + **`PHASE_A_FINAL_REPORT.md`** (`InfChat`). | **`HYPOTHESIS-LOCKED ON VAL (n=20)`** | Chuỗi nhân quả đầy đủ giữa `C10` và `C00` (tách riêng ảnh hưởng lên `<eos>` vs content competition) tiếp tục được kiểm chứng cùng `SAS` ở Phase B/C. |
| **C5** | Khóa quỹ đạo (`H_order = 0.070–0.855` bits; `LockIn Act@4 = 0.748–0.847` trên run dài) + chốt `<eos>` trước `Pos0` ở `C00` (`First EOS < Pos0`) + độ sắc `NonEOS` hạn chế khám phá trên cả Full-Canvas và Block Diffusion; nhiễu thứ tự thuần (`OSE`-style) mở rộng `Dream`/`LLaDA2` nhưng chỉ tạo siêu cộng tính trên `LLaDA-Inst` khi **kết hợp `T = 1.0 × Order`** (`K=32: 22→48`, `ΔEOS = -0.44`), không phải do "Step-1 Pos0 Entropy Collapse". | **`Card 2`** (`4` model) + **`Gate M0-B`** + **`Task 5A/5B`** + **`Gate B1`** (`LCR vs TPP` & `T_rank vs T_sample`). | **`HYPOTHESIS-LOCKED ON VAL (n=20)`** | Không trích `LockIn Act@4` cho run ngắn `ActLen <= 4` (`llada_c00`, `sdar`); tách rõ đóng góp `LCR` vs `TPP` và `T_rank` vs `T_sample` tại `Gate B1` trước khi chốt công thức Phase B. |
| **C6** | Gỡ rối *Confidence-Role Entanglement* bằng **`SAS` + `SN-COE`** (trên nền `LCR`/`TPP` tối ưu từ `Gate B1` và `T` phù hợp) vượt cả `C00`, `C10`, và fixed-noise `OSE`-style trên `CoverageQA`, `INFINITY-CHAT100` và `Block Diffusion`, đồng thời giữ Accuracy trong biên **Non-Inferiority $\delta_{\text{NI}} = -0.03$**, `Rep4 < 2.0%`, `ShortComp >= 85%`, và trực giao cộng dồn với `Self-Repulsive (SR)`. | **`Phase B (Gate B1 → B2 / Card 3)`** + **`Phase C (Card 4 + Card 5 Option A)`**. | **`TARGET FOR PHASE B–C`** | Chỉ mở `test_unseen (145q)` đúng 1 lần sau khi pass `Gate B`; đánh giá trên `test_unseen` gồm cả 2 Strong `NoveltyBench v1.1` Judges + công khai 100% JSONL. |

---

## 5. Ranh giới Khẳng định Nghiêm ngặt (*8 Explicit Scope & Non-Claims*)

1. **Giữ nguyên chế độ `i.i.d.` single-sample ở Tầng 1:** Không gộp chung với phương pháp huấn luyện lại (`Rainbow Padding`, `VoidPadding`), lấy mẫu tương tác theo lô (`Self-Repulsive`, `SAKE`), hoặc nhiều vòng MCMC (`IMH`). Các đối thủ ngoài phạm vi `i.i.d.` như **`Self-Repulsive (SR)`** đặt ở **Tầng 2 tách `\midrule` riêng**.
2. **Đối chứng nhân quả chính trên cùng bộ trọng số:** Mọi kết luận về vai trò của bộ giải mã đều dựa trên phép so cùng checkpoint (`C00`, `origin`, `C10`, `TPP`, `EGI`, `Order-Only`, `DAEDAL`, `ReMDM-cap`, `SAS + SN-COE`). `AR Twins` và `Base` đóng vai trò **mốc tham chiếu đa chiều**, không quy kết tuyệt đối rằng kiến trúc diffusion tự thân gây collapse.
3. **Không đánh đồng `const05` với "thuần thứ tự":** `const05` chặn `<eos>` + `alg_temp = 0.50` ở `NFE = 64` chỉ là bằng chứng tồn tại tri thức tiềm ẩn (`28/45` nhóm).
4. **Bảo vệ tuyệt đối `test_unseen (145q)` & `short_test (30q)`:** Đến `2026-12-11`, `0/145` câu của `test_unseen` bị chạm. Toàn bộ `Gate B1` và `Card 3` chỉ chạy trên `val_unseen (40q)` và `short_suite (24q)`.
5. **Trung thực cỡ mẫu `val_unseen (n = 20)`:** Mọi kết quả `n = 20` trên `val_unseen` chỉ là tín hiệu định hướng/giả thuyết đã khóa; sức mạnh thống kê xác nhận (`p_holm`, CI 95%) chỉ tuyên bố sau `Phase C (95 CovQA + 50 InfChat)`.
6. **Non-Inferiority cho chất lượng & an toàn:** Không tuyên bố "bảo toàn Accuracy" chỉ vì $p > 0.05$; mọi tuyên bố bảo toàn Accuracy phải đạt biên **Non-Inferiority $\delta_{\text{NI}} = -0.03$** trên CI 95% ghép cặp (`ci_low >= -0.03`).
7. **Chuẩn prompt thống nhất từ Phase B:** Khóa **`open_prompt_mode = chat_template`** cho mọi Instruct/Chat model (`Dream`, `LLaDA`, `LLaDA2.0-mini`, `SDAR-8B-Chat-b32`) trên `INFINITY-CHAT100` & `short_suite`; không so chéo số thô với bảng `Task 5B` dùng `unified_fewshot`.
8. **Minh bạch tuyệt đối cho `Card 5 Option A` (Zero Human Table):** Nói rõ trong `§7` và `§8` rằng nghiên cứu không đưa bảng Human Eval thuê ngoài nhằm tránh rủi ro annotator spam/tự gán nhãn, thay bằng **hệ thống kiểm toán tái lập 100% bằng code** (`3` embedders + `DeBERTa` NLI + `2` Strong `NoveltyBench v1.1` Judges vượt `12/12` gate + công khai 100% file JSONL `test_unseen` để cộng đồng kiểm chứng trực tiếp).
