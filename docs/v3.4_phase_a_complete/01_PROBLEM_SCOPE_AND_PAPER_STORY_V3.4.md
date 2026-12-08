# 01. Problem Formulation, Paper Story & Locked Claims (`V3.4.1`)

> **Mục tiêu tài liệu:** Khóa chặt **bài toán (Problem)**, **câu chuyện khoa học 3 tầng (Story)**, **bản đồ Claim (`C0–C6`)**, và **ranh giới khẳng định (Claim Boundaries)** cho phần `§1–§3` của paper ACL 2027 Special Theme (*Homogenization and Knowledge Collapse in LLMs*) sau **Gate M0 (`Outcome M0-B`)** và Wave 1–2 hardening.

---

## 1. Tiêu đề Định hướng & Phát biểu Bài toán (Problem Formulation)

- **Tiêu đề định hướng (`V3.4.1`, đã loại bỏ thuật ngữ sai "Step-1 Entropy Collapse" theo Gate M0-B):**
  > *Which Answers Remain Reachable? Disentangling `<eos>` Canvas Dominance, Order Lock-In, and Temperature Sensitivity in Diffusion Language Models*
- **Câu hỏi nghiên cứu trung tâm (Core RQ):**
  > Khi truy vấn độc lập nhiều lần ($K = 8 \to 32$, `i.i.d.`) một mô hình ngôn ngữ khuếch tán rời rạc (dLLM) dưới **trọng số cố định**, bao nhiêu đáp án đúng và ý tưởng hợp lệ vẫn **với tới được (*reachable*)** — và những quyết định giải mã nào (sự thống trị của `<eos>` trên canvas từ bước đầu, quy tắc dừng `EOSER/TAPS`, thứ tự mở khóa token, và nhiệt độ token) kiểm soát sự đồng nhất hóa này trên cả **full-canvas dLLM** lẫn **block diffusion**?
- **Định nghĩa tường minh của *Reachability* trong paper:**
  - *Reachability* chỉ **độ phủ các đáp án đúng / ý tưởng hợp lệ phân biệt thực sự quan sát được** dưới một cặp `(checkpoint cố định, decoder cố định)` với ngân sách lấy mẫu hữu hạn $K$ (`K = 8` chính, `K = 32` kiểm tra đường cong bão hòa) và ngân sách suy luận khớp (`NFE`).
  - Bài toán tách bạch rõ **2 dạng suy giảm**:
    1. **Suy giảm tỷ lệ dùng được (*Usable-Answer Yield Loss*):** Đầu ra bị rỗng (`pos-0 <eos>`), cụt sớm (`<12w`), từ chối giả, lặp 4-gram (`Rep4`), hoặc vượt quá độ dài yêu cầu (`Short-Answer Overshoot`).
    2. **Co cụm trong các phản hồi hợp lệ (*Within-Valid Mode Concentration*):** Mô hình vẫn sinh ra nhiều câu trả lời hợp lệ (`0` rỗng, accuracy ổn định), nhưng lặp đi lặp lại quanh 1–2 nhóm đáp án hoặc cùng một ý tưởng dù trọng số vẫn còn nhiều tri thức tiềm ẩn.

---

## 2. Câu chuyện Khoa học Nâng cấp (`V3.4`: Kiến trúc 3 Tầng Cơ chế)

So với bản V3.3 (mô tả 2 nút thắt rời nhau giữa `<eos>` và thứ tự), bằng chứng Stage 1 cho thấy **đồng nhất hóa tại thời điểm giải mã trong dLLM là sự tương tác của 3 tầng cơ chế nối tiếp nhau**, tồn tại xuyên suốt từ `Base` đến `Instruct`, từ `T = 0.6` đến `T = 1.0`, và từ `Full-Canvas` sang `Block Diffusion`:

```mermaid
flowchart TD
    Q["Fixed-Weight dLLM (Full-Canvas: Dream-7B, LLaDA-8B | Block-32: SDAR-8B, LLaDA2.0-mini)"] --> L1["Layer 1: Baseline Architectural & Temperature Scaling Gap"]
    L1 -- "Matched T=0.6 & T=1.0 (Base)" --> E1["Base dLLMs reach ~50% of AR Base groups (17-23 vs 43-50 Dream/Qwen; 21-27 vs 44-56 LLaDA/Llama)"]
    L1 -- "T=0.6 -> T=1.0 Scaling" --> E2["AR unlocks strongly (+10..11 grps @K=8; +23..39 @K=32); dLLM scales sluggishly"]
    Q --> L2["Layer 2: Stopping Policy Trade-off (When to Commit <eos>)"]
    L2 -- "TAPS Prompt Noise (Dream)" --> S1["Immediate Pos-0 <eos> Collapse (>110x P(stop@0) at onset s*; 74-96/160 empty; Veto -> 0/160)"]
    L2 -- "Blind Hard <eos> Block (const05/ON+ON)" --> S2["Short-Answer Overshoot (0.005-0.141) & 4-Gram Loops (Rep4 4.4%-7.0%)"]
    L2 -- "Time-Scheduled EOSER (C10)" --> S3["0 Empty & ShortComp >= 0.875, BUT shifts Pos-0 commit early (step 32 -> 2): drops Cov Groups vs C00 (31->22, 30->23 @T=1.0) & locks Dream temperature scaling (22->22)"]
    Q --> L3["Layer 3: Trajectory Order Lock-In x Early <eos> Canvas Dominance & Token Temperature"]
    L3 -- "Deterministic Confidence Order" --> O1["Severe LockIn Act@4 across ALL 4 models (Dream 0.748, LLaDA 0.847, SDAR 0.936, LLaDA2 1.000 frozen 17->17 @K=8..32)"]
    L3 -- "Gate M0 Unified Probe (Pos0 vs Canvas)" --> O2["Pos0 NOT collapsed (LLaDA-Inst 1.46 bits @T=0.6 vs Dream-Inst 1.19, SDAR 1.47); old 0.09 was 94.1% Frac EOS Argmax"]
    L3 -- "Pure Order (0.20) x T=1.0 Synergy" --> O3["Dream/LLaDA2 gain on CovQA & InfChat (SVP +0.052/+0.043); LLaDA T=1.0 + Order jumps K=32: 22->48 (>2x, dEOS=-0.44)"]
```

### Tóm lược 3 luận điểm xương sống cho `§1 Introduction`
1. **Tầng 1 — Không phải lỗi chọn nhiệt độ hay lỗi riêng của RLHF:** Dưới cùng nhiệt độ (`T = 0.6` lẫn `T = 1.0`), dLLM **Base** đã mất gần một nửa độ phủ kiến thức so với AR **Base** cùng backbone (và thua trên `InfChat SymValidPair` ở mọi cặp). Khi nâng nhiệt độ `T = 0.6 → 1.0`, AR Instruct bứt phá rất mạnh (`Qwen-Inst 22→32`, `K=32: 26→49`; `Llama-Inst 32→43`, `K=32: 47→86`), còn dLLM mở rộng chậm hơn nhiều.
2. **Tầng 2 — Tam giác đánh đổi của Quy tắc Dừng (`<eos>`):**
   - Nhiễu prompt embedding (`TAPS`) đánh sập yield trên `Dream` bằng cú nhảy `>110×` xác suất `<eos>` tại vị trí `0` đúng bước kích hoạt $s^\star$ (`74–96/160` rỗng; veto `pos-0` sửa dứt điểm `74 → 0`).
   - Chặn cứng `<eos>` (`const05` / `ON+ON`) phá nát tuân thủ câu ngắn (`0.005–0.141`) và gây lặp `Rep4`.
   - `EOSER (C10)` giữ `0/160` rỗng và `ShortComp >= 0.875`, nhưng **ẩn giấu cái giá đồng nhất hóa**: đẩy cam kết `pos-0` từ cuối quỹ đạo lên các bước đầu, làm **tụt `Cov Groups` so với chính `C00` ở cả `T=0.6` lẫn `T=1.0`** (`Dream T=1.0: 31 → 22`, `LLaDA T=1.0: 30 → 23`) và khiến `Dream C10` **trơ hoàn toàn với tăng nhiệt độ (`22 → 22`, `p = 1.000`)**.
3. **Tầng 3 — Tương tác giữa Khóa Quỹ đạo (*Order Lock-In*), Thống trị `<eos>` Bước 1 (*Early `<eos>` Canvas Dominance*) và Nhiệt độ Token:**
   - Khóa quỹ đạo (`LockIn Act@4 = 0.748–1.000`) là hiện tượng phổ quát từ full-canvas (`Dream`, `LLaDA`) sang block diffusion (`SDAR-8B-Chat-b32`, `LLaDA2.0-mini` đóng băng `17→17` qua `K=8..32`).
   - **Gate M0 (`Outcome M0-B`)** bác bỏ nhận định cũ cho rằng `LLaDA-Inst` bị sụp đổ entropy tại vị trí khởi đầu (`T=0.6 Pos0 = 1.46 bits`, ngang `SDAR 1.47` và `Dream-Base 1.48`, cao hơn `Dream-Inst 1.19`). Nguyên nhân thực sự gồm **hai yếu tố ghép cặp**: (a) **66%–94% ô canvas của cả 4 model Instruct dự đoán `<eos>` ngay Step 1 (`Frac EOS Argmax`: `LLaDA 0.941`, `Dream 0.869`, `SDAR 0.850`, `LLaDA2 0.661` vs `Base 0.000`)**, và (b) trên các ô còn lại (`NonEOS`), `LLaDA-Inst` ở `T=0.6` vẫn là mô hình có phân phối sắc nhất (`1.04 bits` vs `Dream-Inst 1.68`, `LLaDA2 1.74`, `SDAR 1.41`, `LLaDA-Base 3.29`), nhưng bật lên **`2.56 bits` (`2.46×`)** khi nâng `T = 1.0`.
   - Tách sạch **thuần thứ tự** (`TAPS = 0`, giữ `<eos>`, `alg_temp = 0.20`) mở rộng cả `CovQA` lẫn `InfChat` cho `Dream` (`SymValidPair 0.113→0.166`) và `LLaDA2.0-mini` (`CovQA K=32: 17→24, Acc 0.781→0.812`; `InfChat SymValidPair 0.132→0.175, p_raw=0.0176`). Trên `LLaDA-Inst`, kết hợp `T = 1.0` (`NonEOS: 1.04→2.56 bits`) với `Order-Only` (`Task 5A`, `ΔFirst EOS = -0.44`) tạo cộng hưởng siêu cộng tính: **`K=32: 22 → 48` (>2× baseline)**!

---

## 3. Bản đồ Claim Đã Khóa (`C0–C6`)

| ID | Nội dung Claim (Phiên bản V3.4 đã hiệu chỉnh) | Bằng chứng trực tiếp | Trạng thái | Ranh giới / Lưu ý trung thực (*Honest Caveat*) |
| :---: | :--- | :--- | :---: | :--- |
| **C0** | Bộ đo đối xứng text-only (`CovQA` matcher + `InfChat` clean cosine + `short_suite`) không thiên vị giữa AR và dLLM. | `src/metrics/` + **`E6 V2`** (4-matcher max gap `0.53%`, alias-free count, `DeBERTa-v3-large` NLI `0/76` missed `LLaDA`, 3 embedder $\rho = 0.919\text{--}0.981$). | **`CONFIRMED (Multi-Tier)`** | `Mistral-7B` judge đạt `75%` (`9/12`) trên adversarial gate nên chỉ báo phụ trợ; kiểm toán con người mù 2 người chấm khóa ở Phase C (`Card 5`). |
| **C1** | Nhiễu prompt embedding (`TAPS`) gây sập rỗng `pos-0 <eos>` ngay tại bước kích hoạt $s^\star$ trên `Dream` (không phải do `EOSER`, không xảy ra trên `LLaDA`). | **`E1`**, **`E2`**, **`E3`** (exact step-$s^\star$ logit flip `>110×` & `--forbid-stop-at-pos0` veto `74→0`, `p_holm = 0.032`), **`E8`**. | **`CONFIRMED (Multi-Tier)`** | Đặc thù của `TAPS` trên `Dream` ở mọi $\sigma \in \{0.05..0.30\}$; `C10` đơn lẻ có `0/160` rỗng trên cả `Dream` và `LLaDA`. |
| **C2** | Cam kết sớm một token `<eos>` lan truyền hai chiều sang các vị trí `[MASK]` lân cận (`100%` xuất hiện ở `40/40` prompt `entropy`), nhưng chặn `<eos>` đơn thuần không khôi phục được độ phủ mà gây lặp/overshoot. | **`WS-3 BF16`** (`15 InfChat`) + **`E7`** (`15 CovQA` + `40/40` incidence + `n=60` rollouts) + **`WS-5`** (`const05`/`ON+ON`). | **`CONFIRMED (Multi-Tier)`** | Xác nhận lan truyền cục bộ (`1–4` token, `95% CI > 0`) trên `InfChat` cả 2 model và `LLaDA CovQA`; `Dream CovQA` `i* = 63` (gần biên cuối). |
| **C3** | Khoảng cách dLLM vs AR là thật ở **cùng nhiệt độ (`T = 0.6` và `T = 1.0`)**, đặc biệt trên `Base` (~1/2 số nhóm; `Dream-Base T=0.6 p_holm=0.0084`, `LLaDA-Base T=1.0 p_holm=0.0091`) và nới rộng khi tăng `T=0.6→1.0`. | **`Card 1`** (`20` run `val_unseen`, `6` run `K=32`, `14` paired contrasts + rarefaction). | **`HYPOTHESIS-LOCKED ON VAL (n=20)`** | Trên Instruct `n=20`, `LLaDA C10` thua `Llama-AR` ở `p_raw=0.0463/0.0179` (`p_holm=0.3704/0.1611`) và `Qwen-Inst` hòa `Dream C10` ở `T=0.6` (`22 vs 22`); kiểm chứng độ mạnh thống kê trên `test_unseen (145q)`. |
| **C4** | **`EOSER (C10)` là đánh đổi 2 chiều có cái giá định lượng:** Giữ `0` rỗng và `ShortComp >= 0.875` (cải thiện nhẹ `InfChat SVP` ở `T=0.6`), nhưng kéo `Pos0 Step` lên sớm trên cả 20 câu (`LLaDA 21.48→10.03`, `Dream 15.41→10.73`), tăng `Rep4%` ở cả 4 cặp (`p_raw=0.0025–0.0365`), giảm `Cov Groups` so với `C00`, và khóa `Dream` ở `T=1.0` (`22→22`). | **`Card 1`** (4 paired `eoser_cost_*` contrasts) + **`TRAJECTORY_MECHANISMS.md`** (`Pos0 Step`). | **`HYPOTHESIS-LOCKED ON VAL (n=20)`** | `eoser_cost_llada_t10` đạt `ΔCovRecall=-0.014` (`p_raw=0.0169, p_holm=0.0676`, `Rarefaction=-0.24`); khung trình bày cân bằng hai mặt của `EOSER`. |
| **C5** | Khóa quỹ đạo (`LockIn Act@4 = 0.75–1.00`) + thống trị `<eos>` bước 1 (`Frac EOS Argmax = 66%–94%` vs `0%` Base) tồn tại xuyên suốt Full-Canvas & Block Diffusion; nhiễu thứ tự thuần (`alg_temp=0.20`) mở rộng độ phủ cả `CovQA` lẫn `InfChat` cho `Dream` và `LLaDA2.0-mini`, và **cộng hưởng siêu cộng tính với `T=1.0` trên `LLaDA-Inst` (`K=32: 22→48`)** — không phải do "Step-1 Pos0 Entropy Collapse". | **`Card 2`** (`4` model × `K=8..32`) + **`Gate M0`** + **`Task 5A`** (`LLaDA T=1.0`) + **`Task 5B`** (`InfChat + short`). | **`HYPOTHESIS-LOCKED ON VAL (n=20)`** | Toàn bộ `0/4` `Card 2` `CovQA` `p_holm < 0.05` trên `n=20` (`Dream p_raref=0.0332`, `LLaDA2 InfChat SVP p_raw=0.0176`); `Dream` `Card 2` có `ΔEOS=+7.33` & `ΔAcc=-3.75%` (đã phân tầng). Kiểm chứng dứt điểm trên `test_unseen (145q)`. |
| **C6** | Khôi phục độ phủ bền vững trên trọng số cố định (đánh bại cả `C00` lẫn `C10`) đòi hỏi ghép **2 thành phần tinh gọn đã hiệu chỉnh theo Gate M0-B**: (1) dừng nhận biết trạng thái (`SAS`, thay `EOSER` toàn cục) + (2) nhiễu thứ tự thích nghi thang điểm (`SN-COE`) kết hợp nhiệt độ token phù hợp (không dùng `ETER` giả tạo). | Tổng hợp trực tiếp từ `C1–C5` + Gate M0-B để khóa thiết kế Phase B. | **`TARGET FOR PHASE B`** | Kiểm chứng tiền đăng ký trên `val_unseen` (`Gate B`) trước khi mở `test_unseen (145q)` + `short_test (30q)` + Human Audit (`Card 4–5`). |

---

## 4. Ranh giới Khẳng định Nghiêm ngặt (*Explicit Scope & Non-Claims*)

Để bảo vệ paper trước hội đồng phản biện ACL, mọi câu chữ trong manuscript phải giữ đúng 5 ranh giới sau:
1. **Giữ nguyên chế độ `i.i.d.` single-sample dưới trọng số cố định:** Không đánh đồng với các phương pháp huấn luyện lại (`Rainbow Padding`, `VoidPadding`), lấy mẫu đẩy nhau theo lô (`Self-Repulsive`, `SAKE`), hay tái lập nhiều vòng MCMC (`IMH`).
2. **So sánh nhân quả chính diễn ra trên cùng checkpoint:** Đối chứng mạnh nhất cho vai trò của decoder là so giữa các decoder trên **chính cùng một bộ trọng số** (`C00`, `C10`, `Order-Only`, `DAEDAL`, Phase B method). So sánh với `AR` đồng nhiệt độ (`Qwen2.5-7B`, `Llama-3.1-8B`) và `Base` đóng vai trò **mốc tham chiếu đa chiều (*three-way anchoring*)**, không quy mọi chênh lệch kiến trúc cho riêng một nguyên nhân huấn luyện.
3. **Không đánh đồng `const05` với "thuần thứ tự":** Vì `const05` vừa chặn `<eos>` vừa dùng `alg_temp = 0.50` ở `NFE = 64`, nó chỉ là **chứng cứ tồn tại tri thức tiềm ẩn trong trọng số cố định** (`28 / 45` nhóm), còn hiệu ứng tách biệt của thứ tự mở khóa chỉ được kết luận từ **Card 2 (`TAPS = 0`, giữ nguyên `<eos>`, cùng `NFE = 32`)**.
4. **Không trộn split:** Toàn bộ bằng chứng V3.4 hiện tại nằm trên `val_unseen (40q)` và `short_suite (24q)`. **`test_unseen (145q)` có `0` câu bị chạm** và được giữ nguyên vẹn cho lần mở duy nhất ở Phase C (`Card 4`).
5. **Báo cáo trung thực kích thước mẫu hiện tại (`n = 20` prompt/tác vụ trên `val_unseen`):** Các `p_raw` biên (`0.04–0.12`) trên `n = 20` được đọc như **tín hiệu chẩn đoán nhất quán với CI ghép cặp và cơ chế quỹ đạo**, và sẽ được kiểm chứng độ mạnh thống kê (*confirmatory power*) trên `test_unseen (95 CovQA + 50 InfChat)` ở Phase C.
6. **Đồng nhất chuẩn prompt giữa các bảng:** Phép so cặp trong `Task 5B` (`InfChat + short_suite`) đều dùng `unified_fewshot` cho cả `Control` và `Order-Only` nên hoàn toàn hợp lệ nội bộ, nhưng **không so chéo số thô** với `Card 1` (`chat_template`); từ Phase B & Phase C trở đi, mọi Instruct/Chat model (gồm `SDAR` và `LLaDA2`) đều khóa chuẩn **`chat_template`** cho tác vụ mở và `short_suite`.
