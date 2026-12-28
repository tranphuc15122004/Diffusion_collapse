Căn cứ duy nhất vào hồ sơ thẩm định [dossier_novelty_infinity_45.md](./dossier_novelty_infinity_45.md), dưới đây là phán quyết bổ sung và lộ trình điều chỉnh hướng tới **`Clear 4.0–4.5`** tại **ACL 2027 Special Theme Track**.

---

### 1. Thẩm định nguy cơ Novelty trước bộ ba `REFT` + `EGI` + `FFS` (Bỏ phiếu lại)

**Phán quyết dứt khoát: `CÓ` — `REFT` (`arXiv:2605.28295`) đánh sập phương án lùi về `First-Content-Token Commitment` (phiếu `2–1` trước).**

Nếu lấy `First-Content-Token Commitment` làm luận điểm trung tâm, bài báo rơi thẳng vào gọng kìm tử thần:
1. **`REFT` (Soeun Kim & Albert No)** đã sở hữu trọn vẹn phát hiện *first-token concentration* mang tính *low-load, high-leverage, weakly coupled to downstream correctness* cùng can thiệp đa dạng hóa trực tiếp ở token đầu.
2. **`EGI` (Jeon et al. — cùng lab và cùng tác giả senior Albert No với `REFT`!)** đã chiếm vị trí *step-1 MDLM high-entropy exploration* để giải phóng tính linh hoạt khỏi Low-Confidence Remasking (LCR).
3. **`FFS` (Che et al.)** đã chứng minh cơ chế *confidence-based peeking* trên MDLM áp đặt ngữ cảnh thiên lệch lên *semantic fork*.

Đặt cả ba cạnh nhau, một reviewer ACL (đặc biệt nếu xuất thân từ trường phái diffusion/sampling hoặc nhóm Yonsei) sẽ dễ dàng đóng hồ sơ với nhận xét: *"Chỉ là áp dụng first-token diversification của `REFT` + step-1 exploration của `EGI` lên short factoid QA, kèm bộ lọc `SCOUT` chưa hiệu chuẩn và thua trên held-out"*. Hơn nữa, việc `refs.bib:295-301` mới giữ tựa v1 và `related.tex:10` chỉ nhắc `kim2026reft` đúng 1 câu sẽ bị nhìn nhận là né tránh đối chiếu trực diện.

**Chốt lại Core Insight bất khả xâm phạm — *Bidirectional Branch-Point Collapse in Multi-Valid-Answer MDLMs*:**
Để tách hẳn khỏi cả ba công trình trên, luận điểm trung tâm **không được** là *"token đầu quan trọng"*, mà phải là **sự cộng hưởng hai cơ chế đặc thù của MDLM trong sinh đa đáp án đúng (knowledge homogenization)**:
- **Trụ 1 (*Latent Branch-Point Phase Transition*):** Điểm sụp đổ bám theo **vị trí phân nhánh đáp án tiềm ẩn $b$** (chỉ trùng token `1` khi không có shared prefix; dịch chuyển sang $b>1$ dưới natural shared prefix/scaffold) và khác với vị trí $\arg\max H$ toàn cục của `EGI`.
- **Trụ 2 (*Bidirectional Late-Context Backward Suppression*):** Khác hoàn toàn với AR (`REFT`) vốn có mặt nạ nhân quả trái-sang-phải, cơ chế *confidence-ordered unmasking* của MDLM cho phép các token hậu cảnh (suffix, template, dấu câu, EOS/padding) commit *trước* $b$, từ đó **nén ngược** phân phối có điều kiện $p(x_b \mid x_{\text{unmasked}})$ và đẩy vọt xác suất đụng độ giữa các đáp án hợp lệ ($C_t = \sum_g \pi_{g,t}^2$) ngay trên quỹ đạo khử nhiễu.

| Trục so sánh | `REFT` (`2605.28295`) | `EGI` (`2609.34509`) | `FFS` (`2610.24795`) | **Bài của ta (Định vị mới)** |
| :--- | :--- | :--- | :--- | :--- |
| **1. Vị trí khám phá (*exploration locus*)** | Cố định **token 1 sau `<think>`**. | Vị trí mask có **entropy lớn nhất ($\arg\max_i H_i$)** ở step 1, sau đó TPP. | **Semantic fork định trước** (vd. slot giới tính/thuộc tính xã hội). | **Latent answer-branch point $b$** (vị trí sớm nhất tách các đáp án hợp lệ; $b>1$ khi có shared prefix; ước lượng phi-oracle $\hat{b}$). |
| **2. Cơ chế thời điểm (*When / timing*)** | Luôn ở bước đầu theo thứ tự trái-sang-phải bắt buộc; không có đảo thứ tự unmask. | Can thiệp ở **step 1** để vượt ngưỡng lọc LCR, rồi giữ TPP các bước sau. | Giải quyết **semantic fork trước** khi confidence peeking mở các token ngữ cảnh khác. | **Phase transition theo bước $t$**: can thiệp chỉ có tác dụng trước khi $b$ commit *và* trước khi hậu cảnh/EOS commit sớm gây **backward suppression** lên $b$. |
| **3. Estimand đo lường** | `Pass@1/8/64` & rollout diversity cho **RLVR** (math/code; cần $\ge 1$ lời giải đúng). | `Pass@k` & trajectory diversity trên **reasoning/RL**. | **Sampler-induced bias** (độ lệch phân phối định kiến/quan điểm). | **Knowledge homogenization**: conditional answer collision $C=\sum_g \pi_g^2$, valid-group mass, coverage / $N_{\mathrm{eff},t}$ (tách riêng đa dạng *trong tập đáp án đúng*). |
| **4. Điều kiện đặc thù MDLM vs AR** | Thuần **AR** (causal left-to-right); backward conditioning **bất khả thi về cấu trúc**. | **MDLM** (tập trung tác động lọc của LCR và arbitrary-order TPP). | **MDLM** (confidence peeking tạo ngữ cảnh thiên lệch vào slot fork). | **Đối chiếu nhân quả MDLM vs matched-scale AR**: tách phần sụp đỉnh cục bộ dùng chung AR/MDLM khỏi **backward suppression đặc thù MDLM**. |
| **5. Dự đoán phản chứng (*falsifiable prediction*)** | Không dự đoán dịch chuyển locus tối ưu $1 \to b>1$ hay sụp ngược từ hậu cảnh/EOS. | Dự đoán $\arg\max_i H_i$ ở step 1 là tối ưu; không giải thích suy giảm khi $\arg\max H \neq b$. | Cần biết trước semantic fork cụ thể; không dự đoán crossover $1$ vs $b$ vs $b+1$ trên không gian đáp án mở hay sụp do EOS. | (i) Dưới natural shared prefix ($b>1$), khám phá tại $b$/$\hat{b}$ vượt cả token `1` (`REFT`), `b+1`, và `EGI`; (ii) Chặn commit sớm hậu cảnh/EOS giảm $C_t$ trên MDLM nhưng bằng `0` trên AR. |

**Đúng 4 câu tiếng Anh cập nhật cho Introduction:**
> Recent studies have shown that early decoding decisions strongly shape generation diversity: REFT (Kim & No, 2026) demonstrates low-load, high-leverage first-token concentration in autoregressive RLVR, EGI (Jeon et al., 2026) attributes rollout rigidity in masked diffusion language models (MDLMs) to low-confidence remasking and applies step-1 maximum-entropy exploration, and FFS (Che et al., 2026) shows that confidence-ordered peeking induces social bias on predefined semantic forks. However, in multi-valid-answer generation—where the objective is preserving distinct valid answers rather than maximizing single-solution Pass@k or balancing a known attribute slot—it remains unclear whether knowledge homogenization arises solely from token-1 sharpness or from an MDLM-specific interaction between latent branch timing and bidirectional context. Building on these findings, we show that answer collapse in MDLMs is governed by two coupled mechanisms absent from fixed first-token or autoregressive views: a sharp commitment phase transition at the latent answer-distinguishing branch point $b$ (which shifts beyond token 1 under natural shared prefixes) and bidirectional backward suppression, whereby prematurely unmasked downstream tokens collapse secondary valid answers before $b$ is resolved. We substantiate this account through trajectory-level collision diagnostics ($C_t = \sum_g \pi_{g,t}^2$), schedule-frozen timing and matched-scale autoregressive counterfactuals, and reference-free branch-point probes that disentangle answer-set homogenization from accuracy and generation failure.

---

### 2. Trả lời thẳng về `Infinity-Chat` & Giải bài toán Long-Output Generality (`Clear 4.0–4.5`)

**Vì sao dữ liệu `Infinity-Chat` *hiện tại* KHÔNG chứng minh được long-output diversity (và gây phản tác dụng nếu giữ nguyên ở Main):**
1. **Không phải đầu ra dài:** Độ dài trung vị của `SCOUT` chỉ là **`24` từ (LLaDA) / `21` từ (Dream)** (so với `EGI` `30 / 21.5` từ, `Det` `10 / 9` từ) dù canvas dài `128` token. Gọi văn bản 21–24 từ là *"long-output diversity"* sẽ bị bác bỏ ngay ở vòng đọc lướt.
2. **Không tăng đa dạng ngữ nghĩa so với `EGI`:** Trên các cặp *usable*, chênh lệch mean cosine `Distance` (`SCOUT − EGI`) là **`−0.003` (LLaDA)** và **`+0.010` (Dream)** — **cả hai CI đều chứa `0`**. Mức tăng `SVP` (`+0.022` / `+0.024`) thực chất là hệ quả của việc `SVP` gán `0` cho bản nháp hỏng, trong khi `Usable pairs` tăng `+9.2` / `+7.6 pp` (`Broken` giảm `10.3% → 4.5%` và `11.7% → 6.3%`).
3. **Cơ chế lõi (`self-check`) hầu như không chạy:** Quy tắc tắt lọc khi `<50%` hoàn tất trong `12` token khiến self-check bị vô hiệu hóa ở **`88%` prompt LLaDA (`6/50`)** và **`98%` prompt Dream (`1/50`)**. Không thể dùng một thí nghiệm mà thành phần cốt lõi tắt 88–98% thời gian để chứng minh tính tổng quát của phương pháp.
4. **Nhiễu nguyên nhân do thứ tự continuation & làm hỏng format:** `controls.tex:70` chứng minh chỉ cần thêm *prefix preference* vào `LFstart2` đã tăng **`+11.96` / `+12.07 pp`** usable pairs, còn full `SCOUT` thực tế **giảm `3.14` / `3.39 pp`** usable pairs so với ordinary prefix sampling (đổi continuation sang confidence order làm lỗi nhảy vọt `5.1% → 11.3%` và `6.4% → 17.1%`). Đồng thời, strict format compliance tụt xuống **`84.6%`** trên Dream (`< 85%`), không có ground-truth branch point, và `fig_long.png` thiếu CI.

Giữ nguyên `Infinity-Chat` trong Main sẽ trở thành lỗ hổng chí mạng về *Soundness/Clarity*: reviewer sẽ lập tức chỉ ra mâu thuẫn giữa claim *"long-output diversity"* với thực tế *"đoạn 21 từ, Distance = −0.003/+0.010, self-check tắt 98%"*.

**Bỏ phiếu chọn: `IC-C` (Hybrid).**
- **Lý do chọn `IC-C` thay vì `IC-B`:** `IC-B` chỉ chứng minh một *giới hạn âm* trên chat mở 21 từ — không chứng minh được cơ chế branch-point collapse tồn tại ngoài factoid ngắn, khiến `Generality` vẫn mắc kẹt ở `3.0–3.5`, đồng thời lãng phí diện tích quý giá của 8 trang Main.
- **Lý do chọn `IC-C` thay vì `IC-A`:** `IC-C` đạt trọn vẹn sức mạnh của `IC-A` (dọn sạch phần yếu khỏi Main, thay bằng **1 tác vụ multi-token phi-factoid có verifier xác định** để kéo `Generality ≥ 4.0`), đồng thời giữ **tối đa 2 câu *Boundary Condition* ở Discussion/Limitations + 1 bảng Appendix minh bạch** (`prefix-continuation` `+12 pp`, `self-check off 88%/98%`, `Distance −0.003/+0.010`). Cách làm này tốn **`0` GPU-giờ** cho `Infinity-Chat`, biến điểm yếu thành bằng chứng trung thực khoa học về ranh giới giữa *branch collapse* và *continuation usability/premature-EOS*, và khóa chặt khả năng bị bắt bẻ là "giấu kết quả âm trên open-ended prompts".

---

### 3. Phá thế kẹt Catch-22 để đạt `Clear 4.0–4.5`

Để đồng thời thắng bộ ba `REFT + EGI + FFS`, nâng `Generality ≥ 4.0`, và **giữ Appendix gọn ($\le 5$ mục)**, cần tái cấu trúc tối thiểu `#0–#6` xoay quanh **5 trụ cột bắt buộc kèm điều kiện dừng cứng**:

1. **Natural Shared-Prefix Crossover (`#3` — nâng từ tùy chọn lên BẮT BUỘC cho cả `4.0` và `4.5`):**
   - *Thiết kế tối thiểu:* Tuyển `N ≥ 60–80` câu natural shared-prefix (`0` ép prefix, `0` sinh bởi LLM; vd. cụm thực thể đa từ trong `QAMPARI`/Wikidata như *"United ..."*, *"Republic of ..."*, *"New ..."* có $\ge 2$ đáp án đúng phân nhánh tự nhiên tại $b > 1$). Chạy so sánh 4 nhánh đồng ngân sách & lịch trình: token `1` (kiểu `REFT`), **`b`**, **`b+1`**, và **`EGI` ($\arg\max H$ ở step 1)**.
   - *Vai trò & STOP:* Là phép thử trực diện hạ gục giải thích thuần `REFT`/`EGI`. **PASS:** `b` thắng đồng thời cả `1` và `b+1` về giảm collision $\Delta C < 0$ & tăng unique valid answers (95% CI không chứa `0`, $\ge 40$ cặp hợp lệ trên cả LLaDA và Dream). **STOP:** Nếu `b` không vượt `1` (CI chứa `0` trên cả 2 model), **dừng ngay claim locus `b > 1`**, tuyệt đối không quay lại ép prefix, và chuyển toàn bộ trọng tâm về Trụ 2 (Backward Suppression) với trần điểm thực tế `3.5–4.0`.

2. **Late-Context Backward Suppression + Trajectory $H_t / N_{\mathrm{eff},t}$ / valid-group mass / $C_t$ (nâng cấp `#2` — lá chắn độc quyền MDLM trước `REFT`):**
   - *Thiết kế tối thiểu:* Trên thiết lập timing sạch (`schedule-frozen`, `fresh RNG ≥ 3 seeds`, `k=1` tách parallel commit `31→32`), bổ sung **can thiệp nhân quả đối chứng hướng ngược**: so sánh (i) *confidence-ordered chuẩn*, (ii) *ép unmask sớm suffix/template/EOS trước $b$*, và (iii) *khóa không cho token phải-của-$b$ / EOS commit trước $t_b$*. Đo toàn bộ quỹ đạo $t = 1 \dots T$ của $H_t$, $N_{\mathrm{eff},t}=\exp(H_t)$, **valid-group mass $\sum_{g\in\mathcal{V}} p_t(g)$**, và **$C_t = \sum_{g\in\mathcal{V}} \pi_{g,t}^2$**.
   - *Vai trò & STOP:* Đây là hiện tượng **bất khả thi trên AR (`REFT`)** và không được `EGI`/`FFS` phân tích trên collision $C_t$. **PASS:** Khóa hậu cảnh/EOS giảm rõ rệt $C_t$ ($\Delta C_t \le -0.04$, 95% CI không chứa `0`) và nâng valid-group mass của đáp án thứ cấp *ngay trước bước $b$ commit* trên cả 2 model. **STOP:** Nếu $|\Delta C_t| < 0.02$ hoặc CI chứa `0` trên cả 2 model, loại bỏ claim backward suppression; đánh giá lại tính khả thi của toàn bài trước khi đốt thêm compute.

3. **Reference-free $\hat{b}$ (kéo sớm từ `#6` vào ngay `#3` và `#5b`):**
   - *Thiết kế tối thiểu:* Dùng ước lượng phi-huấn-luyện đơn giản: từ $m$ rollout thăm dò (hoặc biên độ step-1/2), định nghĩa $\hat{b}$ là **vị trí nội dung sớm nhất** có phân kỳ/entropy vượt ngưỡng $\tau_H$ sau tiền tố đồng thuận $\ge \rho$ — đối lập tường minh với **`EGI` ($\arg\max H$ toàn cục)** và **`REFT` (cố định vị trí `1`)**.
   - *Vai trò & STOP:* Gỡ hoàn toàn điểm trừ "dùng oracle $b$". **PASS:** `Acc(b̂ == b) ≥ 75%` (hoặc `|b̂ − b| ≤ 1 ≥ 85%`) trên `#3`, và `explore(b̂)` giữ được `≥ 80%` mức giảm collision của oracle `b` đồng thời vượt token `1` & `EGI` (CI không chứa `0`). **STOP:** Nếu $\hat{b}$ sai lệch $> 40\%$, không thiết kế router/mô hình phụ phức tạp — giữ `b` làm *oracle diagnostic upper bound* và khai báo thẳng giới hạn.

4. **Matched-Scale AR / `REFT`-style Counterfactual (`#5` — đưa lên Main):**
   - *Thiết kế tối thiểu:* Chạy `Qwen2.5-7B-Inst` (gói `4.0`; thêm `Llama-3.1-8B-Inst` cho `4.5`) trên đúng tập `#1` và `#3` với 3 arm sạch: AR sampling chuẩn (`top-p=0.95`), **`REFT` fixed token-1**, và **AR branch-point `b`**. Cấm `AR+SCOUT`.
   - *Vai trò & STOP:* Chứng minh trực quan sự tách biệt giữa *sụp đỉnh cục bộ có ở cả AR & MDLM* với *phần sụp cộng thêm do backward suppression chỉ có ở MDLM*. **STOP:** Chốt ngân sách tối đa `4h` 3090 (1 model) / `12h` 3090 (2 model), không dò siêu tham số AR vô hạn.

5. **1 tác vụ Multi-Token phi-factoid có Verifier xác định (`#5b` — tách khỏi `#6`, BẮT BUỘC thay `Infinity-Chat` ở Main):**
   - *Thiết kế tối thiểu:* Chọn **đúng 1 tác vụ** (`N = 100–150`, đầu ra `15–60` token, có shared structural prefix tự nhiên $b>1$ và verifier/canonicalizer Python tất định 100%, `0` LLM-judge): ưu tiên **Short Multi-Solution SQL / Python** (nhiều cách viết truy vấn/thuật toán hợp lệ, kiểm thử bằng SQLite/unit-test + chuẩn hóa AST tính collision $C$) hoặc **Constrained Multi-Solution Symbolic/Countdown Synthesis**.
   - *Vai trò & STOP (2 tầng):* Nâng `Generality` từ `3.0 → ≥ 4.0`. **Pilot Gate (`≤ 1h` B200, 20 bài):** Nếu tỷ lệ lời giải đúng trên `Det` `< 25%` ở cả 2 model → **STOP**, đổi sang độ khó/schema gọn hơn ngay. **Full Gate:** Tỷ lệ đúng `≥ 35%`, tự nhiên có $b>1$ ở `≥ 50%` bài, và can thiệp tại $b$/$\hat{b}$ + kiểm soát backward suppression giảm $C$ có ý nghĩa thống kê ($\Delta C < 0$, 95% CI loại `0`) so với `Det`, `REFT` token-1 và `EGI` mà không tụt validity `> 5 pp`.

*Kiểm soát độ phình phụ lục:* Xóa sạch ghost arms (`M3`, `LFstart2`), xóa bảng grid `β` nhìn `EGI`, và giữ gói `#4` (Clean `0%`-overlap held-out `N≥150` + Bayes gating $\sigma((s-\tau)/T)$ thay linear `Eq.(3)`) gọn trong 1 bảng phụ trợ; chỉ mở `#6` (cross-family MDLM) cho mục tiêu `4.5`.

---

### 4. Lộ trình `4.0` vs `4.5` & Cảnh báo trung thực về hạn `04/01`

**(a) Bản `2027-01-04 AoE` có còn chạm được `Clear 4.0` không?**
- **Trả lời thẳng: `KHÔNG`.**
- Tính từ `2026-12-28` chỉ còn **~7 ngày** (vướng dịp nghỉ Tết Dương lịch). Riêng `#0` (vá 10 lỗi pháp y + rescore) cộng `#1` + `#2` (có backward suppression) và thiết kế sạch `#3` + `#5b` + `#4` + viết lại toàn bộ khung bài (tách `REFT/EGI/FFS`, thay `Infinity-Chat` bằng `#5b` + `IC-C`, vẽ lại 3 hình) cần tối thiểu **`14–18 ngày`** do nút thắt nằm ở thiết kế dữ liệu sạch, verifier và kiểm duyệt viết bài, không chỉ GPU.
- **Trần điểm thực tế ngày `04/01`:** **`3.0 – 3.5 / 5`** (*Borderline Main / Findings*; rủi ro trượt về `2.5–3.0` nếu nộp bản vá vội thiếu `#5b` hoặc `#4` và gặp reviewer bám sát `REFT+EGI`). **Khuyến nghị AC:** Đừng đốt cơ hội nộp sớm lấy một kết quả `3.0`; hãy dời sang chu kỳ ARR tiếp theo để hoàn tất trọn gói `4.0` hoặc `4.5`.

**(b) Bảng lộ trình duy nhất: Gói tối thiểu `Clear 4.0` vs Gói trọn vẹn `Strong 4.5`**

| Tầng | Thí nghiệm (ID & nội dung) | GPU-giờ (B200 / 3090) | Thời gian lịch | Tiêu chí `PASS / STOP` (dạng số) |
| :--- | :--- | :--- | :--- | :--- |
| **`4.0`** | **`#0` Pháp y + `IC-C` Audit:** Vá đủ 10 lỗi (alias `106/3,150`, chunking, latency, ghost arms, `top-p=0.95`, trích dẫn/ẩn danh, 3 hình) + bảng phụ lục `Infinity-Chat`. | `0.5–4h` B200 / `0h` | `2` ngày | **PASS:** `0/10` lỗi tồn đọng; sai lệch latency `< 5%`; alias collision `0/3,150`. **STOP:** Quá `30/12` chưa sạch lỗi → dừng mọi kế hoạch `04/01`. |
| **`4.0`** | **`#1` Fair Table + `List-only` + $C$:** Chạy lại bảng chính công bằng, không nhìn `EGI`, báo cáo $C=\sum_g \pi_g^2$ & kết quả âm (`Prompt-5`, `QAMPARI`). | `4–8h` B200 / `0h` | `1` ngày | **PASS:** `List-only` nhanh `≥ 5×`, giữ `≥ 95%` coverage của Full, giảm $C$ có CI `95%` loại `0` so với `Det`. **STOP:** Nếu `List-only` tụt validity `> 5 pp` → điều tra bug decoding. |
| **`4.0`** | **`#2` Clean Timing + Backward Suppression:** `schedule-frozen`, `≥3 seeds`, `k=1`, can thiệp chặn hậu cảnh/EOS sớm + quỹ đạo $H_t, N_{\mathrm{eff},t}, C_t$, valid mass. | `8–14h` B200 / `0h` | `2` ngày | **PASS:** Chặn commit sớm hậu cảnh/EOS đạt $\Delta C_t \le -0.04$ (CI `95%` loại `0`) và tăng valid mass đáp án thứ cấp trên cả 2 model. **STOP:** $|\Delta C_t| < 0.02$ cả 2 model → hủy claim backward suppression. |
| **`4.0`** | **`#3` Natural Shared-Prefix (`N≥60`) + $\hat{b}$:** So sánh `1` vs `b` vs `b+1` vs `EGI` + đánh giá $\hat{b}$ phi-oracle (`0` ép prefix). | `8–14h` B200 / `0h` | `2–3` ngày | **PASS:** `b` thắng cả `1` & `b+1` (CI loại `0`, `≥40` cặp hợp lệ); `Acc(b̂==b) ≥ 75%` và `b̂` giữ `≥80%` gain của `b`. **STOP:** `b` thua/hòa `1` trên cả 2 model → rút claim locus `b>1`. |
| **`4.0`** | **`#4` Clean Held-Out (`N≥150`, `0%` overlap) + Bayes Gating:** Kiểm thử khóa cấu hình + thay `Eq.(3)` bằng $\sigma((s-\tau)/T)$. | `16–18h` B200 / `0h` | `2` ngày | **PASS:** Bayes gating xóa hiệu ứng đè đáp án thứ cấp (`Tesla`-type drop `< 20%` tương đối), không âm nghiêm trọng như `-0.41` cũ trên held-out sạch. **STOP:** Held-out vẫn âm `< -0.15` vs `EGI` → bỏ hẳn claim gating, giữ `List-only` thuần chẩn đoán. |
| **`4.0`** | **`#5` AR + `REFT` Counterfactual (1 họ):** `Qwen2.5-7B-Inst` (`AR-std`, `REFT` token-1, `AR-b`) trên `#1` & `#3`. | `0h` / `3–4h` 3090 | `1` ngày *(song song)* | **PASS:** Phân tách định tính rõ rệt: AR có hiệu ứng backward suppression `= 0` và MDLM-Conf sụp mạnh hơn MDLM-chặn-hậu-cảnh/AR. **STOP:** Không quá `4h` GPU. |
| **`4.0`** | **`#5b` 1 tác vụ Multi-token có Verifier (`N=100–150`):** Short SQL/Python hoặc Symbolic Synthesis thay `Infinity-Chat` ở Main. | `6–10h` B200 / `0h` | `2–3` ngày | **PASS:** Pilot valid `≥ 25%`; full valid `≥ 35%`, `≥ 50%` có $b>1$, $\Delta C < 0$ (CI loại `0`) vượt `Det`, `REFT` token-1, `EGI`, mất validity `≤ 5 pp`. **STOP:** Pilot `< 25%` → đổi tác vụ gọn hơn ngay. |
| **Tổng `4.0`** | **Trọn gói `Clear 4.0` (kèm `3–4` ngày viết lại & QA toàn bài)** | **`42.5–68h` B200 + `3–4h` 3090** | **`14–18` ngày** | **Đạt chuẩn Clear Accept Main ACL 2027 (nhắm chu kỳ ARR kế tiếp, KHÔNG nộp `04/01`).** |
| **`+4.5`** | **`#6a` Cross-Family MDLM:** Chạy `#1+#2+#3+#5b` trên họ MDLM thế hệ mới (`LLaDA2.0-mini` / `SDAR`). | `+20–35h` B200 / `0h` | `+1.5–2` tuần | **PASS:** Tái lập cả 2 trụ (crossover $b>1$ & backward suppression $\Delta C_t \le -0.04$, CI loại `0`) trên họ MDLM thứ 3. **STOP:** Không tái lập → báo cáo thành kiến trúc đặc thù LLaDA/Dream. |
| **`+4.5`** | **`#5-full` + `#6b` AR họ 2 (`Llama-3.1-8B-Inst`) & Causal Rescue ($\hat{b}$ + chặn hậu cảnh theo $T\in\{16,32,64\}$):** | `+10–20h` B200 / `+6–8h` 3090 | `+1–1.5` tuần | **PASS:** Hiệu ứng nhất quán trên `2` họ AR đối chứng và `≥ 2/3` mức step budget $T$; $\hat{b}$ + chặn hậu cảnh thắng `EGI` đồng thời trên QA & `#5b`. **STOP:** Cắt ngay nếu bước $T$ nhạy bất thường ở `T=16` và ghi rõ chế độ hoạt động. |
| **Tổng `4.5`** | **Trọn gói `Strong 4.5` (cộng dồn từ `4.0`)** | **`72.5–123h` B200 + `9–12h` 3090** | **`5–6` tuần** | **Đạt chuẩn Strong Accept / Oral tiềm năng ở Special Theme Track.** |

---

### 5. Danh sách CẮT / CẤM bổ sung cho giai đoạn mới

1. **CẤM hồi sinh hoặc "cứu" `Infinity-Chat` thành thí nghiệm Main:** Không chạy thêm prompt/seed, không tinh chỉnh ngưỡng `12` token để ép `self-check` bật, và không dùng LLM-judge chấm lại để tìm cách kéo `Distance` lên. Đóng băng đúng theo phương án `IC-C`.
2. **CẤM mở rộng sang `3–4` benchmark open-ended chat / creative writing** (AlpacaEval, WildChat, MT-Bench, v.v.) dùng LLM-judge nhằm chứng minh generality: mọi tập mở không có định nghĩa equivalence class tất định đều sẽ lặp lại bẫy `Distance ≈ 0` và làm loãng cấu trúc 8 trang. Chỉ dùng **đúng 1 tác vụ `#5b` có verifier xác định**.
3. **CẤM biến bài báo thành "`REFT` phiên bản diffusion" hoặc nhảy sang RLVR / Math `Pass@k` (`MATH`, `GSM8K`, `AIME`):** Đánh vào `Pass@k` là bước thẳng vào sân nhà của `REFT` và `EGI` (cùng lab Albert No), đánh mất hoàn toàn lợi thế *knowledge homogenization* của ACL Special Theme Track.
4. **CẤM chế tạo hệ thống giải mã phức tạp hoặc ghép `AR+SCOUT`:** Không huấn luyện bộ định tuyến $\hat{b}$, không fine-tune verifier, không grid-search `β` nhìn vào `EGI`, và tuyệt đối không chạy `AR+SCOUT`. Mọi can thiệp phải giữ đúng vai trò *mechanistic diagnostic probes*.
5. **CẤM dùng ép prefix nhân tạo (forced prefix) hay bộ câu hỏi do LLM sinh làm chứng cứ chính cho `Branch-Point Alignment`:** Mọi kết luận Main về $b > 1$ phải đến từ natural shared-prefix (`#3`) và cấu trúc tự nhiên của `#5b`.
6. **CẤM trích dẫn sơ sài `REFT`/`EGI`/`FFS` hoặc overclaim *"first work"*:** Phải dẫn đúng tựa v2 của `REFT`, đặt cả ba bài cạnh nhau ngay trong Introduction để khẳng định rõ ranh giới đóng góp, đồng thời xử lý dứt điểm lỗi trích dẫn (`ICLR 2027 To appear`) và ẩn danh (`momo4382/QAMPARI`) trước khi chạy bất kỳ thí nghiệm mới nào.
7. **CẤM nộp vội bản `2027-01-04 AoE` dưới danh nghĩa mục tiêu `Clear 4.0`:** Nếu cầu chì `#0` vượt `30/12` hoặc thiếu bộ đôi chứng cứ sống còn (`#3` + `#5b` + `#2` backward suppression), dừng hẳn mục tiêu `04/01` thay vì nộp bản chắp vá đầy rủi ro `2.5–3.5`.
