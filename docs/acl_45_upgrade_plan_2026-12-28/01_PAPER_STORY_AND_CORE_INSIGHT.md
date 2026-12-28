# 01 — Paper Story, Core Insight & Định Vị Novelty (`ACL Main 4.5/5`)

> **Mục tiêu:** Cố định bản sắc bài báo, câu chuyện **`Where – When – How`**, hai trụ cơ chế tách hẳn khỏi **`REFT` + `EGI` + `FFS`**, các estimands chính thức và phạm vi ranh giới trung thực.

---

## 1. Bản Sắc Bài Báo & Tiêu Đề (`3–0` Đồng Thuận)

- **Bản sắc (Option A — *Mechanistic Analysis-First*):**
  > *"First Token, Last Choice?"* là bài báo **phân tích cơ chế & chẩn đoán nhân quả** về hiện tượng **inference-time answer collapse** trong masked diffusion language models (MDLMs), chứng minh khi nào và do ngữ cảnh nào các đáp án hợp lệ bị nén mất trong quá trình unmask hai chiều, kèm một can thiệp tối giản suy thẳng từ cơ chế (`v2` — *mechanism-derived proof-of-concept*) và các đối chứng rành mạch với Block-Diffusion và Causal AR.
- **Giữ nguyên tiêu đề:** ***First Token, Last Choice? Tracing Answer Collapse in Masked Diffusion Language Models*** — nhưng **biến dấu hỏi thành phép kiểm định phản chứng thật** (liệu điểm quyết định có thật sự ở token 1 hay dịch theo *latent branch point* $b$ và bị nén ngược bởi ngữ cảnh muộn $t^*$?).
- **Phù hợp ACL Special Theme Track (*Homogenization and Knowledge Collapse in LLMs* — Fit `5/5`):**
  - Bắt buộc tách rạch ròi ngay trong Introduction:
    - **`Parametric knowledge collapse`** (mất kiến thức trong trọng số mô hình) → **bài KHÔNG chứng minh**.
    - **`Inference-time answer collapse`** (mô hình *có* chứa nhiều đáp án hợp lệ nhưng cơ chế decoding khiến người dùng không tiếp cận được) → **trọng tâm bài**.
- **Câu hỏi nghiên cứu lõi:**
  > *A language model can know multiple valid answers while its decoding process systematically prevents users from encountering them. Does answer collapse track the first position, or does it arise from the interaction between where valid answers diverge ($b$) and when downstream context commits ($t^*$) along the unmasking trajectory?*

---

## 2. Core Insight 2 Trụ (Không Thể Bị Đánh Sập Bởi `REFT`!)

> **Cảnh báo đã khóa (`3–0`):** Tuyệt đối **KHÔNG** lùi về `First-Content-Token Commitment` làm thông điệp trung tâm — `REFT` (`arXiv:2605.28295`) + `EGI` (`arXiv:2609.34509`) + `FFS` (`arXiv:2610.24795`) sẽ ép novelty xuống ~`2.5/5`.

1. **Trụ 1 — *Latent Branch-Point Alignment (`b`)*:**
   - Điểm sụp đổ **không** cố định ở token `1` — nó bám theo **vị trí phân kỳ tự nhiên $b$** giữa các đáp án hợp lệ (chỉ trùng token `1` khi không có tiền tố chung, như `87/88` câu `CoverageQA`; dịch sang $b>1$ khi có natural shared prefix hoặc cấu trúc nhiều bước trong `Constrained Path/Graph`).
   - Vị trí $b$ khác với $\arg\max_i H_i$ toàn cục của `EGI` và khác với slot thuộc tính định trước của `FFS`; trong inference, $b$ được ước lượng **phi-oracle** qua $\hat{b}$.
2. **Trụ 2 — *Bidirectional Late-Context Backward Suppression (`(b, t*)`)*:**
   - Khác hoàn toàn AR nhân quả (`REFT`) vốn luôn commit trái-sang-phải (`vị trí 1 = bước 1`), cơ chế *confidence-ordered unmasking* của MDLM cho phép các token **hậu cảnh** (suffix, template, dấu câu, `<EOS>`, padding, hoặc đỉnh đích `G` trong bài toán đường đi) commit **sớm hơn về thời gian** khi $b$ còn masked.
   - Các commit phía sau đó **nén ngược** phân phối có điều kiện $p(x_b \mid x_{\text{unmasked}})$: làm sụt **valid-group mass $M_t$**, sụt **$N_{\mathrm{eff},t}$**, và đẩy vọt **conditional collision $C_t = \sum_g \pi_{g,t}^2$**.
   - **Dự đoán cấu trúc theo phổ 3 tầng kiến trúc** (chìa khóa `4.5/5`!):
     - *Full-Canvas MDLM* (`LLaDA-8B`, `Dream-7B`) → **global backward suppression** (từ cả hậu cảnh xa / `<EOS>`).
     - *Block-Diffusion* (`LLaDA2.0-mini`, `SDAR-8B-Chat-b32`) → **intra-block backward suppression** (tắt hẳn khi vượt ranh giới causal block!).
     - *Causal AR Twins* (`Qwen2.5-7B`, `Llama-3.1-8B`) → **zero backward suppression** theo định nghĩa.

---

## 3. Phân Biệt Trực Diện `REFT` + `EGI` + `FFS` + `Bài Của Ta`

> **Lưu ý trích dẫn quan trọng:** `kim2026reft` **đã có trong `refs.bib:295-301`** dưới tựa v1 *"Diversifying RLVR Rollouts via First-Token Exploration"* (`arXiv:2605.28295`, Soeun Kim & **Albert No** — Yonsei Univ.). **Bắt buộc cập nhật tựa v2** (*"Where Rollouts Begin: Low-Load, High-Leverage First-Token Diversification for RLVR"*). Lưu ý **Albert No cũng là tác giả senior của `EGI` (`jeon2026lcr`)**, và **`FFS` (`che2026whogetsunmasked`)** là đối thủ gần nhất về cơ chế *context-induced bias*.

| Trục so sánh | `REFT` (`2605.28295`) | `EGI` (`2609.34509`) | `FFS` (`2610.24795`) | **Bài của ta** |
| :--- | :--- | :--- | :--- | :--- |
| **1. Vị trí khám phá (*locus*)** | Cố định **token 1 sau `<think>`**. | Masked position có **$\arg\max_i H_i$** ở step 1, rồi TPP. | **Semantic fork định trước** (vd. giới tính nhân vật). | **Latent answer-branch point $b$** biến thiên theo prompt ($b>1$ tự nhiên); ước lượng phi-oracle $\hat{b}$. |
| **2. Cơ chế thời điểm (*When*)** | Left-to-right bắt buộc (vị trí 1 = bước 1). | Can thiệp ở **step 1** để vượt lọc LCR. | Quyết định fork trước khi commit context khác. | **Phase transition $t^*$** & **downstream-before-branch backward suppression** đo liên tục trên quỹ đạo $t=1..T$. |
| **3. Estimand đo lường** | `Pass@1/8/64`, rollout diversity (RLVR). | `Pass@k`, rollout diversity (reasoning/RL). | Sampler-induced bias (định kiến/quan điểm). | **Answer-level homogenization**: $M_t$, $H_t$, $N_{\mathrm{eff},t}=\exp(H_t)$, **conditional collision $C_t=\sum_g \pi_{g,t}^2$**, rarefaction matched-count (tách khỏi accuracy & lỗi định dạng). |
| **4. MDLM vs AR** | Thuần **AR** — backward conditioning *bất khả thi về cấu trúc*. | **MDLM** (LCR & arbitrary-order TPP). | **MDLM** (confidence peeking tạo context thiên lệch). | **Phổ 3 tầng nhân quả:** Full-Canvas MDLM vs Block-Diffusion (*intra-block* vs *cross-block*) vs Matched-Scale AR (`REFT`-style). |
| **5. Dự đoán phản chứng** | Đa dạng hóa token 1 tăng `Pass@k`. | Step-1 $\arg\max H$ thắng LCR. | Fork-first giảm bias. | **(i)** Khi $b>1$ tự nhiên, explore tại $b/\hat{b}$ thắng cả `1` (`REFT`), `b+1`, `EGI`; **(ii)** Chặn commit hậu cảnh/EOS trước $b$ giảm excess suppression & $C_t$ trên Full-Canvas, chỉ *intra-block* trên Block-Diff, **`= 0` trên AR**. |

### Đoạn 4 câu tiếng Anh sẵn sàng dán vào Introduction *(thay cho câu đơn ở `related.tex:10`)*
> Kim and No (REFT) show that diversifying the first token after `<think>` is a low-load, high-leverage way to broaden autoregressive RLVR rollouts, while Jeon et al. (EGI) show that low-confidence remasking traps flexibility in masked diffusion language models (MDLMs) and introduce step-1 maximum-entropy exploration. Che et al. (FFS) further demonstrate that confidence-ordered peeking biases predefined semantic forks through prematurely committed context. These works fix the decisive site at the first position, the first denoising step, or a predefined attribute slot, leaving open whether answer-level homogenization tracks where distinct valid answers naturally diverge—and whether later-position tokens committed earlier in denoising compress valid alternatives backward before that branch is resolved. We test this hypothesis via naturally shared answer prefixes, reference-free branch-point probes, schedule-frozen backward-suppression interventions with valid-group trajectories ($M_t, H_t, N_{\mathrm{eff},t}, C_t$), and matched-scale block-diffusion and autoregressive counterfactuals, explicitly separating inference-time answer collapse from parametric knowledge collapse.

---

## 4. Estimands Chính Thức & Các Phát Hiện Phụ Đắt Giá

### 4.1. Bộ metric chính thức (tách Correctness khỏi Concentration)
Tại mỗi bước denoising $t$ (dùng independent continuation rollouts từ cùng trạng thái masked để ước lượng xác suất các nhóm đáp án hợp lệ $p_{g,t}$):
- **Valid-group probability mass:** $M_t = \sum_{g \in \mathcal{V}} p_{g,t}$ *(báo cáo riêng tỷ lệ trạng thái $M_t = 0$ để không trộn mất hết đáp án đúng với tái phân bổ giữa các đáp án còn lại)*.
- **Phân phối có điều kiện trên tập đáp án đúng:** $\pi_{g,t} = p_{g,t} / M_t$ (khi $M_t > 0$).
- **Effective number of valid answers:** $H_t = -\sum_g \pi_{g,t} \log \pi_{g,t}$, $\quad N_{\mathrm{eff},t} = \exp(H_t)$.
- **Conditional collision concentration (chỉ số homogenization trực tiếp):**
  $$C_t = \sum_{g \in \mathcal{V}} \pi_{g,t}^2, \qquad \mathbb{E}[D_2 \mid \text{both correct}] = 2 - C$$
  Estimator không chệch từ $n$ draws đúng ($n_g$ cho nhóm $g$, $n \ge 2$):
  $$\widehat{C} = \frac{\sum_g n_g (n_g - 1)}{n(n - 1)}$$
- **Rarefaction matched-count coverage** (bổ trợ $C$, so `#Ans` tại cùng số lượng draw đúng $m$ giữa hai decoder) + **paired prompt-level bootstrap `20,000` resamples** (95% CI, Holm correction cho nhiều phép so sánh).

### 4.2. Phát hiện thực nghiệm phụ cần nâng thành luận điểm khoa học
1. **`List-only ≈ Full` (`64.08/1.85` vs `63.50/1.87`, nhanh `6.6–7.2×`):** Không phải điểm yếu cần che giấu — đây là **bằng chứng trực tiếp rằng danh tính đáp án ngắn bị khóa trước khi hầu hết các bước denoising diễn ra**.
2. **`Infinity-Chat` (`IC-C Hybrid` — *Boundary Condition*):** Tối đa **2 câu ở Main + 1 bảng minh bạch ở Appendix** (`0h` GPU mới): *"Usability ≠ Semantic Homogenization"* — trên prompt mở, median chỉ `24/21` từ, `Distance` (`SCOUT − EGI`) là `−0.003/+0.010` n.s., `self-check` tắt **`88%/98%`**, và riêng prefix preference đã tạo `+11.96/+12.07 pp` usable pairs (trong khi full `SCOUT` giảm `3.14/3.39 pp` so với ordinary prefix sampling).
3. **Minh bạch toàn bộ kết quả âm:** `Claude-63` (`-0.41` vs `EGI` trên LLaDA), `Prompt-5` (`2.42/2.36`), `EGI-16 > SCOUT-8`, `QAMPARI-500` (`EGI 0.849 > SCOUT 0.839` trên LLaDA) và tỷ trọng `91%/83%` overlap cao trên `CoverageQA`.

---

## 5. Khung Kể Chuyện `Where – When – How` (Dẫn Thẳng Vào 8 Trang Main)

1. **Introduction:** *Knowledge availability ≠ answer availability* · tách *inference-time* vs *parametric* · đoạn 4 câu đối chiếu `REFT/EGI/FFS` · tóm tắt 2 trụ & phổ 3 tầng kiến trúc.
2. **Measuring Answer Collapse:** Rarefaction + $M_t, H_t, N_{\mathrm{eff},t}, C_t$ + `List-only` diagnostic insight + thiết kế kiểm soát công bằng (`#0/#1`).
3. **Where (`#3` + `#5`):** *Natural Shared-Prefix Crossover* (`1` [`REFT`] vs `b` vs `b+1` vs `EGI` + `b̂` phi-oracle) — chứng minh locus bám theo $b$ chứ không cố định token `1`.
4. **When (`#2` + Block-Diffusion + AR):** *Late-Context Backward Suppression* — trajectory $M_t, H_t, N_{\mathrm{eff},t}, C_t$, *informative downstream vs placebo*, và đường ranh giới **Full-Canvas → Block-Diffusion (intra-block vs cross-block) → AR (`= 0`)**.
5. **How (`v2` Probe + `#4` + `#5b`):** Can thiệp tối giản `v2` (`UPGRADE-PROBE`: $\hat{b}$ + *branch-before-context*) trên `#4` Clean Held-Out (`0%` overlap) và `#5b` **Constrained Path/Graph DAG** (`4–8` bước, verifier xác định) + ablation đối chiếu `SCOUT v1`, `List-only`, `oracle b`, và (tùy chọn) *bounded calibrated Bayes gate*.
6. **Scope & Boundary Conditions:** `IC-C` (`Infinity-Chat`), `QAMPARI` low-floor, `Claude-63` historical negative control, `Prompt-5` multi-answer elicitation, chi phí compute & giới hạn.
