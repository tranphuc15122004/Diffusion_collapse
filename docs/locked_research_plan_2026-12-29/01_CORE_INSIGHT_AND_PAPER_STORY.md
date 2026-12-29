# 01 — Câu Chuyện Insight Hợp Nhất & Kiến Trúc 8 Trang ACL Main (`4.0–4.5/5`)

> **Bản sắc đã khóa (`2–0` Neon × Astra 6.3):** *Mechanistic Analysis-First* cho **ACL 2027 Theme Track (*Homogenization and Knowledge Collapse in LLMs*)**.
> **Tiêu đề giữ nguyên:** ***Lost at the Branch Point: Tracing and Reducing Answer Collapse in Diffusion Language Models*** *(nếu `v2` trượt cổng xác nhận, đổi thành `Tracing Answer Collapse in Diffusion Language Models` và chốt vững mức `4.0/5`).*

---

## 1. Luận Điểm Trung Tâm & Ranh Giới Tuyên Bố (Scope Guardrails)

**Câu luận điểm 1 câu xuyên suốt bài báo:**
> *Inference-time answer collapse depends on **where** valid answers diverge, **when** that choice is resolved and revealed to the remaining tokens, and **how** a decoder redistributes probability among the alternatives it can represent.*

**Ba ranh giới bắt buộc nêu ngay từ Introduction (chống phản biện Theme Track):**
1. **Inference-time answer collapse $\neq$ Parametric knowledge collapse:** Mọi thí nghiệm giữ cố định trọng số và prompt để đo tỷ lệ đáp án hợp lệ bị mất *trong quá trình giải mã*. Bài **không** đo suy giảm kiến thức trong trọng số qua nhiều vòng huấn luyện lặp, và **không** đo hội tụ liên mô hình (trừ khi thêm kiểm tra phụ lục tùy chọn).
2. **QAMPARI có 5 proof passages $\neq$ đo tri thức tham số:** Phép thử 201 cặp QAMPARI và tập xác nhận `S5` kiểm tra khả năng **truy cập và phân bổ các đáp án hợp lệ đã được cung cấp trong ngữ cảnh**, tách biệt hoàn toàn với tình trạng thiếu tri thức nền (`QAMPARI-500` không passage).
3. **Enumeration top-16 $\neq$ tổng tri thức mô hình:** Danh sách 16 token mở đầu trong Hình 1b phải được gắn nhãn rõ là **enumeration probe** (thăm dò khả năng sinh tối đa từ 16 token đầu, ghi rõ mẫu số từng model: `95`, Dream Base `94`, LLaDA2.0-mini `88`).

---

## 2. Bộ Thước Đo Chính Thức (Estimands Đã Khóa)

Để đo chính xác **sự đồng nhất giữa các đáp án đúng** mà không bị trộn với độ chính xác (`Acc`), bài khóa 4 estimand chính (mọi cặp số trích dẫn dưới đây theo thứ tự **LLaDA / Dream**, nguồn kiểm chứng `posthoc.csv` trước rescore `F0.1`, sẽ được cập nhật từ canonical scorer ở Rung 0):

1. **Direct Pairwise Collision Probability ($\widehat{C}$ — Metric trung tâm cho Theme Track):**
   Với $n \ge 2$ lượt đúng trong một lô và số lần xuất hiện $n_g$ của mỗi nhóm đáp án chuẩn hóa $g$, xác suất hai lượt đúng rút không hoàn lại cho **cùng một đáp án** là:
   $$\widehat{C} = 2 - U(2) = \frac{\sum_g n_g(n_g - 1)}{n(n - 1)}.$$
   - **Quy tắc báo cáo:** tính trên **giao chung các cặp `(question, seed)` mà mọi phương pháp trong phép so sánh đều có $n \ge 2$**, trung bình theo seed trong câu rồi paired bootstrap `20,000` lần theo câu (luôn ghi kèm số câu/lô đủ điều kiện, `Acc` trên đúng giao đó, và **tuyệt đối không gán $\widehat{C}=0$ khi $n < 2$**).
   - Đặt $\widehat{C}$ làm **primary endpoint** cho kiểm định backward suppression (còn $N_{\mathrm{eff},t} = \exp(H_t)$ là *secondary diagnostic* để tránh chọn metric hậu nghiệm).
2. **Matched-Count Coverage via Rarefaction ($U(m)$):**
   So sánh số đáp án khác nhau ở cùng số lượt đúng $m = \min(n_A, n_B)$ (Eq. 8). Dùng **cùng seed (`same-seed`)** làm primary cho so sánh chính và **common-$m$ across all 4 cells** cho tương tác giai thừa replay (giữ 25 cross-seed pairings cũ làm sensitivity ở Appendix).
3. **Valid-Group Trajectory Metrics tại các mốc thời gian $t$:**
   Ghi riêng **valid-group mass** $M_t = \sum_{g \in \mathcal{V}} p_{g,t}$, tỷ lệ trạng thái **$M_t = 0$**, và phân phối điều kiện $\pi_{g,t} = p_{g,t}/M_t$ (khi $M_t > 0$) để tính $C_t = \sum_g \pi_{g,t}^2$ và $N_{\mathrm{eff},t} = \exp(-\sum_g \pi_{g,t}\log \pi_{g,t})$. *(Lưu ý: `scout_batch/timing.py` hiện mới đo valid first-token mass, ở `E3` cần rollout cấp đáp án tại một số mốc thời gian khóa sẵn.)*
4. **Representation Capacity Loss ($L(h)$ — Diagnostic):**
   Với một lô đầu ra đã quan sát và giới hạn mỗi token đầu đại diện tối đa $h$ đáp án khác nhau, $L(h)$ là số nhóm đáp án đúng quan sát được trừ đi số ghép tối đa trên đồ thị hai phía *(chẩn đoán năng lực biểu diễn của danh sách hữu hạn — không diễn giải thành chặn trên của decoder sinh tiếp ngẫu nhiên)*.

---

## 3. Ba Mắt Xích Cơ Chế Của Câu Chuyện (`Where → When → How`)

### Mắt xích ① — WHERE: Latent Branch-Point Alignment (`b`) & Representation Bottleneck `L(h)`
- **Phát hiện đã có (sẽ xác nhận độc lập trên `S5`):**
  - Trên CoverageQA, `98.3% / 98.1%` cặp đáp án rẽ ngay token `1` (`87/88` câu nhiều đáp án). Khi giữ nguyên 95 câu và ép mở đầu *"One example is"*, mở rộng token `1` không đổi bất kỳ bản nháp nào, còn mở rộng token đầu tiên của đáp án khôi phục `+0.83 / +0.94` đáp án.
  - Trên **201 cặp QAMPARI tự nhiên có đoạn dẫn** (`2 ≤ b ≤ 6` ghép cặp cùng template với `b = 1`), tổng hiệu ứng đảo chiều (*matched crossover*) là **`+0.338 [0.239, 0.442]` / `+0.530 [0.424, 0.639]`** đáp án/cặp (vẫn dương mạnh dưới **template-clustered bootstrap** trên 30 template: **`[0.168, 0.531]` / `[0.348, 0.740]`**!).
  - Trên vế tiền tố chung, mở rộng tại $b$ vượt cả token `1` lẫn token liền kề **$b+1$** (`+0.31 / +0.49` matched answers).
  - **Kiểm soát cơ hội (Opportunity-controlled check):** ngay cả khi lọc giữ các lô mà **cả token `1` lẫn $b$** đều có $\ge 2$ lựa chọn non-stop trong cả 8 lượt (`94/96` câu), $b$ vẫn thắng token `1` **`+0.292 [0.190, 0.399]` / `+0.385 [0.272, 0.502]`**.
- **Khoảng trống cần đóng ở `E2`:** kiểm soát chặt *trước lấy mẫu* (entropy, số ứng viên, TV displacement giữa $T=0.6$ và $T=4$ tại cùng tiền tố) và so $b$ với **vị trí chọn theo entropy tuần tự**, phân biệt $b_{\text{all}}$ (toàn bộ đáp án tham chiếu) với $b_{\text{proof5}}$ (5 đáp án trong đoạn dẫn).
- **Cầu nối sang lỗi biểu diễn (`L(h)`):** Trên `Prefix`, mất mát khi chỉ giữ $h=1$ đại diện mỗi gốc nhảy từ **`0.004 / 0.008`** (CoverageQA) và **`0.040 / 0.097`** (QAMPARI `b=1`) lên **`0.266 / 0.396`** (QAMPARI `b>1`), và lên tới **`0.617 / 0.905`** khi mở rộng tại $b$. Đây là lý do cấu trúc khiến mọi can thiệp "1 tên đại diện / 1 token đầu" sụp đổ khi $b > 1$.

### Mắt xích ② — WHEN: Superadditive *Selection × Visibility* & *Causal Suffix Backward Suppression* trên Phổ 3 Tầng
- **Phát hiện tương tác siêu cộng đã có từ 4 ô replay (`T.matched4.interaction`, 95 câu CoverageQA, 2 seed):**
  Đặt $I = (U_{\text{EV}} - U_{\text{LV}}) - (U_{\text{EH}} - U_{\text{LH}})$ với $m = \min(n_{\text{EV}}, n_{\text{LV}}, n_{\text{EH}}, n_{\text{LH}})$ chung cả 4 ô:
  - **$I$ trên $U(m)$:** **`+0.095 [0.034, 0.163]`** (LLaDA) và **`+0.093 [0.034, 0.157]`** (Dream) (`+0.176 / +0.107` khi thấy ngay vs. chỉ `+0.081 / +0.015` khi ẩn!).
  - **$I$ trên `#Ans` thô:** `+0.253 / +0.311`; trên **Acc:** `+0.46 [-5.07, 6.25]` / **`+6.78 [2.30, 11.18]` pp**.
  - **Ý nghĩa:** Lựa chọn mở đầu sớm và khả năng quan sát lựa chọn đó tác động **siêu cộng** — không được cộng gộp 2 chi phí đơn lẻ; lợi ích của việc rút mẫu từ phân phối sớm chỉ phát huy tối đa khi các token còn lại được điều kiện hóa lên nó.
- **Phép thử nhân quả quyết định ở `E3` (*Late-Context Backward Suppression* trên Phổ 3 Tầng):**
  Từ cùng trạng thái $b$ còn masked, cùng tiền tố và cùng RNG, thay đổi 3 điều kiện hậu cảnh trước khi mở $b$: **(i) `masked suffix`**, **(ii) `informative suffix / <EOS>`**, **(iii) `matched placebo suffix`** (khớp số token và vị trí commit). Dự đoán khóa trước theo 3 tầng kiến trúc:
  1. **Full-Canvas MDLM (`LLaDA-8B`, `Dream-7B`):** hậu cảnh có thông tin nén ngược phân phối $p(x_b)$ mạnh hơn placebo (`C_informative − C_placebo ≥ +0.04`, lower 95% CI `> 0`).
  2. **Block-Diffusion (`LLaDA2.0-mini`, `SDAR-8B-Chat-b32`, `block=32`):** xuất hiện nén ngược **bên trong active block**, nhưng **bất biến khi vượt ranh giới causal sang future block** — **bắt buộc dùng bố cục dịch biên (*boundary-shifted diagnostic layout*)** kiểm soát cùng khoảng cách token giữa intra-block và cross-block!
  3. **Causal AR Twins (`Llama-3.1-8B`, `Qwen2.5-7B`):** bất biến tuyệt đối (`≈ 0`) với mọi hậu cảnh tương lai theo cấu trúc *(đóng vai trò đối chứng nhân quả, không bán thành "phát hiện" riêng)*.

### Mắt xích ③ — HOW: Đánh Đổi *Verification Accuracy vs. Homogenization*, Giải Phẫu Thất Bại `v1`, và Can Thiệp `v2`
- **Định lượng đồng nhất trực tiếp trên giao chung CoverageQA (sẽ cập nhật sau `F0.1`):**
  - `SCOUT v1 vs. Det`: giảm xác suất trùng cặp đúng **`-31.92 / -33.50 pp`** (60/59 câu), và **giữ vững `-30.03 / -34.98 pp`** (matched $\Delta U = +0.174 / +0.262$) sau khi **loại sạch 48 câu về quốc gia** (còn 47 câu)!
  - `SCOUT v1 vs. EGI`: chênh lệch trùng lặp $\Delta C = -0.90 / -2.32\text{ pp}$ (CI chứa `0`, chưa xác lập giảm lặp); lợi ích được chứng minh rõ là **độ chính xác `+9.58 / +20.95 pp`** (và `+17.61 / +26.86 pp` ngoài chủ đề quốc gia).
  - **`SCOUT v1 (β=2.5)` vs. `β=0` trên cùng giao 4 phương pháp (59/59 câu):** xác minh nâng `Acc` **`+16.15 [10.01, 22.45]` / `+18.66 [14.36, 23.38]` pp** nhưng **đồng thời đẩy xác suất trùng lặp $C$ tăng vọt `+23.31 [17.82, 29.24]` / `+15.57 [9.07, 22.09]` pp**! Đây là minh chứng thực nghiệm trực diện cho **đánh đổi cơ bản giữa Độ chính xác và Đồng nhất hóa (Accuracy–Homogenization Trade-off)** đúng chủ đề ACL Theme Track.
- **Nâng `List-only ≈ Full` lên thành phát hiện ở Main:** trên CoverageQA, trả trực tiếp bản hoàn thành tạm đạt `64.08% / 1.85` và `68.61% / 2.24` (nhanh gấp `6.6–7.2×` so với full `63.50% / 1.87` và `67.84% / 2.27`), chứng minh danh tính câu trả lời ngắn bị khóa gần như hoàn toàn tại token 1 — nhưng đồng thời đặt rõ giới hạn tại sao không thể dùng 2-pass đại diện cho tên dài.
- **Giải phẫu 3 nguyên nhân thất bại của `v1` trên QAMPARI** (sửa câu kết luận đơn nguyên nhân ở `experiments.tex:70`): *(a)* hoàn thành 2-pass kém (`10.5% / 23.3%` trên shared, `16.0%` trên partner LLaDA) kéo theo `33.1% / 13.4%` (shared) và `35.8%` (partner LLaDA) misrouting sang `open`; *(b)* nút cổ chai biểu diễn $L(1)$; *(c)* **Verbose-Wrapper Amplification** dưới `p^{1/4} · exp(2.5 s)` đẩy các câu tường thuật dài ở đuôi (`rank ≥ 5`) từ `10% → 40–49%` posterior.
- **Can thiệp `v2` (xem [`02_ALGORITHM_V2_AND_SHOOTOUT_SPEC.md`](./02_ALGORITHM_V2_AND_SHOOTOUT_SPEC.md)):** kiểm chứng quán quân giữa **`OPB` (*Online Prefix-First*)** và **`Deep-2-Fixed` (Bounded Gate)** trên tập `QAMPARI-S5` độc lập.

---

## 4. Định Vị Novelty Trước `REFT`, `EGI` và `FFS`

*(Ghi chú kiểm chứng arXiv: `REFT v2` [`arXiv:2605.28295v2`] giữ tựa "Diversifying RLVR Rollouts via First-Token Exploration" khớp `refs.bib`; `FFS` là đối thủ gần nhất về mặt cơ chế nên **tuyệt đối không** đóng gói "resolve the fork early" làm đóng góp độc lập.)*

| Trục | `REFT` (`2605.28295`) | `EGI` (`2609.34509`) | `FFS` (`2610.24795`) | **Bài của ta** |
| :--- | :--- | :--- | :--- | :--- |
| **Locus khám phá** | Cố định **token 1** sau `<think>`. | **$\arg\max_i H_i$ toàn cục** ở bước 1 trên canvas trống. | **Semantic fork định trước** (thuộc tính/định kiến). | **Latent multi-answer branch $b$** dịch chuyển theo tập đáp án ($b>1$ tự nhiên), kiểm định xem $b$ có vượt entropy tuần tự & kiểm soát cơ hội. |
| **Thời điểm & Kiến trúc** | Thuần AR (không tồn tại backward conditioning). | Bước 1 để vượt thiên lệch LCR peeking. | Chốt fork trước ngữ cảnh khác trong MDLM. | **Selection × Visibility superadditivity ($I$)** + **Causal Suffix Backward Suppression** phân tách **Full-Canvas → Block-Diff (intra/cross-block) → AR (= 0)**. |
| **Đại lượng Theme Track** | `Pass@k` / rollout diversity RLVR. | `Pass@k` / reasoning rollouts. | Thiên lệch ưu tiên đa số (majority bias). | **Conditional answer collision $\widehat{C}=2-U(2)$**, rarefaction $U(m)$, **Verification Accuracy–Homogenization Trade-off**, và **Representation Bottleneck $L(h)$**. |

---

## 5. Khung 8 Trang ACL Main & Phương Án Fallback `4.0/5`

| Trang | Mục | Trọng tâm nội dung & Hình/Bảng |
| :---: | :--- | :--- |
| **1** | **Title, Abstract, §1 Intro** | Hook cặp câu thật (1 token rẽ vs tiền tố chung); ranh giới *inference-time vs parametric*; đoạn 4 câu đối chiếu `REFT`/`EGI`/`FFS`; **Fig. 1** (teaser + sơ đồ 3 tầng kiến trúc). |
| **2** | **§2 Related Work & Metrics** | Tách rõ `REFT`/`EGI`/`FFS`/`SimpleStrat`/`Artificial Hivemind`; định nghĩa $b$, $U(m)$, $\widehat{C}=2-U(2)$, $(M_t, N_{\mathrm{eff},t}, C_t)$, $L(h)$; thiết lập công bằng (`F0.1`-clean, `top-p=0.95`, `native_batch8`). |
| **3–4** | **§3 Where & When (Mechanisms)** | **§3.1 Where:** Natural crossover (201 cặp + `S5`), đối chứng `b+1`, kiểm soát opportunity/entropy, $b_{\text{all}}$ vs $b_{\text{proof5}}$, $L(h)$. **§3.2 When:** 4-cell replay interaction $I=+0.095/+0.093$ (**Fig. 2**). |
| **5** | **§3.3 Backward Suppression & 3-Tier Boundary** | Can thiệp *informative suffix / placebo / masked* trên Full-Canvas MDLM vs Block-Diffusion (boundary-shifted intra/cross-block) vs Causal AR invariance (**Fig. 3**). |
| **6** | **§4 Failure Analysis & Intervention `v2`** | Giải phẫu 3 nguyên nhân sụp đổ của `v1` (2-pass + misrouting, $L(1)$, Verbose-Wrapper Amplification) + mô tả ngắn gọn quán quân `v2` (từ Rung-1 Shoot-out) và mục tiêu kiểm định. |
| **7** | **§5 Experiments** | **Table 1:** CoverageQA `F0.1`-clean (`Acc`, `#Ans`, `ΔU`, `C`, gồm lát 47 non-country, tách rõ Det vs EGI vs `β=0`). **Table 2:** Locked `QAMPARI-S5` (`v2` vs `Prefix`/`Det`/`EGI`/`v1`/`Oracle-b` + decisive ablations) & **Fig. 4** (Accuracy–Collision frontier). |
| **8** | **§5.3 Cost/Scope & §6 Conclusion** | `List-only ≈ Full` (`6.6–7.2×`), latency `native_batch8` (tách seq evals / calls / wall-clock), **≤2 câu Boundary Condition `IC-C` (`Infinity-Chat`)**, kết quả âm (`Claude-63`, `Prompt-5`, `EGI-16`, `QAMPARI-500`), và Kết luận. *(Limitations, Ethics, References, Appendix A–E ở trang 9+.)* |

### Phương án Fallback `4.0/5` (nếu `v2` trượt cổng Rung 1 hoặc Rung 2)
Bỏ *"and Reducing"* khỏi tiêu đề, giữ nguyên **Trang 1–5 & 8** và chuyển **Trang 6–7** thành **chẩn đoán định lượng 3 rào cản khiến giải mã phân nhánh phi-oracle còn mở** ($L(1)$, hoàn tất 2-pass + misrouting, Verbose-Wrapper Amplification + đánh đổi Accuracy–Collision `+23.3 / +15.6 pp`), đặt `SCOUT v1`, `List-only`, và `Oracle-b` vào đúng vai trò các mốc biên thực nghiệm. Không cố bán một decoder yếu để kéo tụt toàn bài.
