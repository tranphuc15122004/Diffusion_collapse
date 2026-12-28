# Dossier Thẩm Định Lại: Nguy Cơ Novelty (`REFT + EGI + FFS`) & Bài Toán `Infinity-Chat` / Long-Output Generality (`Clear 4.0–4.5`)

> **Tài liệu nguồn duy nhất cho hội đồng 3 bên (`Astra 6.3` × `Claude Opus 5.5` × `Neon`).** Mọi số liệu bên dưới trích trực tiếp từ `manuscript_bundle.txt` (snapshot Overleaf `2026-12-28 12:05 UTC`), hồ sơ pháp y Vòng 2 và `00_FINAL_STORY_AND_TIERED_EXECUTION_PLAN.md`.

---

## Phần A — Bản Kế Hoạch Hiện Đang Khóa (Trước Khi Đưa `REFT` Ra Cân Nhắc Trọng Tâm)

- **Bài báo:** *"First Token, Last Choice? Tracing Answer Collapse in Masked Diffusion Language Models"* (`SCOUT`, nhắm **ACL 2027 Special Theme Track** — *Homogenization and Knowledge Collapse in LLMs*; hạn ARR: `2027-01-04 23:59 AoE`).
- **Điểm phản biện mù Vòng 1 & Vòng 2:** `ARR 2.5/5` đồng thuận `3/3` (`Weak Reject Main`, `Borderline Findings`, `Clarity` tụt `3.5 → 2.8`, `Reproducibility 2.5`, `Confidence 4.3/5`).
- **Các phiếu đã khóa trước đó:**
  - `3–0` chọn **Option A (*Mechanistic Analysis-First*)**: `SCOUT` & `SCOUT-List` chỉ là *operational diagnostic probes*, xóa claim SOTA / universal decoder / Pareto-dominant.
  - `3–0` **CẮT `Infinity-Chat` khỏi Main** (chỉ giữ `1–2` câu *Boundary Condition* ở Limitations/Appendix).
  - `2–1` (`Astra + Claude` vs `Neon`): rút trọng tâm bản `04/01` về **`First-Content-Token Commitment`** (`f`, reference-free), chỉ thăng **`Branch-Point Alignment`** (`b`) lên Main *nếu* natural shared-prefix crossover (`#3`) PASS. (`Neon` thiểu số giữ `Branch-Point Alignment` cho mục tiêu `4.5/5`.)
- **Tiền điều kiện `#0` (10 lỗi pháp y đã xác minh trực tiếp trong repo & PDF — chưa sửa):**
  1. Bug alias round-trip `src/metrics/knowledge.py:128-155`: **`106/3,150` alias (`40/95` câu `test_unseen`)** ánh xạ nhầm nhóm (vd. `Equatorial Guinea → Guinea`, `DRC → Republic of the Congo`).
  2. Bug micro-chunking 3 tầng (`b200_arms.py:120-121`, `llada_sampler.py:640`, `model_loader.py:611`): ép `rank_chunk_size=1` khiến `Det` chậm giả `~2×`.
  3. Mâu thuẫn latency `3×`: `1.37s` (`experiments.tex:31`) vs **`4.1s / 4.0s`** (`tables/cost.tex:11`) trên cùng "12 dev questions".
  4. Ghost baselines **`M3` & `LFstart2`** không được định nghĩa nhưng nằm trong Holm 10-arm, LLM-judge, và gây `T4=no` trên Dream Base.
  5. Table 1: 5 baseline thiếu `top-p=0.95`; luật chọn `β` nhìn thẳng `EGI` (`tables/grid.tex:35`).
  6. Kết quả âm bị chôn/thiếu: `63` câu Claude held-out (`controls.tex:73`: **`-0.41 [-0.64, -0.18]`** vs `EGI` trên LLaDA, `-0.16` Dream); `Prompt-5` (`2.42/2.36 > SCOUT 1.90/2.26`); `experiments.tex:24` bỏ sót `EGI 0.849 > SCOUT 0.839` trên QAMPARI LLaDA; `91%/83%` matched gain đến từ `47` câu overlap cao.
  7. `Eq. (3)` dùng linear log-odds `exp(β s)` (không phải Bayes calibration), đè đáp án đúng thứ cấp (`Tesla 7.06% → 0.07%`).
  8. `Infinity-Chat`: self-check tắt **`88%` LLaDA (`6/50`) và `98%` Dream (`1/50`)**.
  9. Citations/ẩn danh/hình: `hashemzadeh2026order` & `lin2026repair` (Dec 2026 arXiv) ghi `ICLR 2027 To appear`; `momo4382/QAMPARI` rủi ro ẩn danh; 3 lỗi hình (`fig_timing.png`, `fig_beta.png`, `fig_long.png`).
  10. `supplement_3090/` có lỗi phụ (`NEAR_IDS`, `use_cache=False`, `saved_rows=0`, v.v.).
- **Danh sách thực nghiệm phân tầng hiện tại (`#0` + `#1–#6`):**
  - `#0` Vá lỗi pháp y & rescore (`0.5–4h` B200 + CPU; cầu chì `30/12`).
  - `#1` Fair Table + `List-only` Replay (`64.08/1.85` vs Full `63.50/1.87`, nhanh `6.6–7.2×`) + conditional collision $C=\sum_g \pi_g^2$ (`4–8h` B200).
  - `#2` Clean Timing (`schedule-frozen`, `fresh RNG ≥3 seeds`, `k=1` tách parallel commit `31→32`) + trajectory $H_t, N_{\mathrm{eff},t}$, valid-group mass, $C_t$ (`6–14h` B200).
  - `#3` Natural Shared-Prefix Crossover (`N≥40–80`, `0` ép prefix, `0` LLM-gen): explore `f` vs `b` vs `b+1` (`6–12h` B200; bản `04/01` đang coi là sát hạn/tùy chọn).
  - `#4` Clean Locked-Config Held-Out (`N≥150`, `0%` overlap dev) + Bayes Calibrated Gating `σ((s−τ)/T)` (`16–18h` B200, sau `04/01`).
  - `#5` Matched-Scale AR Counterfactual (`Qwen2.5-7B-Inst`, tùy chọn `+ Llama-3.1-8B-Inst`, cấm `AR+SCOUT`, `≤4h` 3090 gọn / `10–12h` đầy đủ).
  - `#6` Cross-Family MDLM (`LLaDA2.0-mini`/`SDAR`) + tác vụ phi-factoid có verifier xác định + causal rescue với `b̂` phi-oracle (`30–60h` B200, `+4–8` tuần).

---

## Phần B — Nguy Cơ Novelty Mới Nổi: Bộ Ba `REFT` + `EGI` + `FFS`

> **Lưu ý nguồn trích dẫn:** `kim2026reft` **đã có trong `refs.bib:295-301`** dưới tựa v1 *"Diversifying RLVR Rollouts via First-Token Exploration"* (`arXiv:2605.28295`), và chỉ được nhắc đúng **1 câu** ở `related.tex:10`: *"\citet{kim2026reft} diversify reasoning paths by varying the first token."* Tuy nhiên, trong phiên bỏ phiếu `2–1` trước đó (`First-Content-Token Commitment`), hội đồng **chưa cân nhắc đủ sức ép tổng hợp của cả bộ ba** (`REFT` + `EGI` + `FFS`) và **chưa cập nhật tựa v2 của `REFT`**.

1. **REFT (`arXiv:2605.28295`, Soeun Kim & Albert No — Yonsei Univ.):**
   - Tựa cập nhật: *"Where Rollouts Begin: Low-Load, High-Leverage First-Token Diversification for RLVR"*.
   - Cơ chế: xác định **first token cố định sau `<think>`**; lấy top-$N$ candidate tokens từ phân phối model; phân bổ đều rollout budget cho các first token; giữ nguyên continuation tiêu chuẩn.
   - Phát hiện lõi: phân phối first token bị sụp đỉnh (*sharply concentrated*), *low-load* (không chứa logic chi tiết), *high-leverage* (bẻ lái toàn bộ quỹ đạo phía sau), và *weakly coupled to downstream correctness* (token xác suất thấp vẫn dẫn tới đáp án đúng).
   - Phạm vi: **autoregressive (AR) LLMs & RLVR** (math/code, `Pass@1/8/64`).
   - **Điểm chí mạng về lineage:** **Albert No** cũng chính là tác giả senior của **EGI (`jeon2026lcr`)**! Reviewer từ trường phái này hoặc chuyên diffusion/sampling sẽ lập tức nhìn ra mối liên hệ trực tiếp.

2. **EGI (`arXiv:2609.34509`, Moongyu Jeon, Dongjae Jeon, Bumjun Kim, Mingyu Kim & Albert No):**
   - Tựa: *"Low-Confidence Remasking Traps Flexibility: Realizing Arbitrary-Order Potential for Diverse Rollouts in Diffusion LLMs"*.
   - Cơ chế: trong **MDLM**, chứng minh Low-Confidence Remasking (LCR) lọc mất token xác suất thấp; bước 1 chọn **vị trí mask có entropy cao nhất**, sample & commit token đó, rồi dùng **TPP** (chọn vị trí trước khi sample) cho các bước sau.
   - Phạm vi: MDLM, rollout diversity / `Pass@k` (reasoning/RL).

3. **FFS (`arXiv:2610.24795`, Xujun Che, Farsheed Haque, Depeng Xu, Xi Niu & Haopeng Zhang):**
   - Tựa: *"Who Gets Unmasked? Sampler-Induced Bias in Diffusion Language Models"*.
   - Cơ chế: trong **MDLM**, chứng minh confidence-based peeking commit các vị trí xác suất cao trước, tạo ngữ cảnh thiên lệch áp đặt lên **semantic fork định trước** (vd. giới tính nhân vật); đề xuất **Fork-First Sampling** quyết định semantic fork trước khi viết các token khác.
   - Phạm vi: MDLM, bias/opinion/stereotype diversity.

**Thế kẹt Catch-22 hiện tại:**
- Nếu giữ phiếu `2–1` cũ (**lùi về `First-Content-Token Commitment`** làm centerpiece): `REFT` đã sở hữu *first-token diversification*, `EGI` đã sở hữu *MDLM step-1 high-entropy exploration*, `FFS` đã sở hữu *MDLM early semantic fork* → nguy cơ reviewer kết luận *"novelty = ~0, chỉ là tổ hợp REFT/EGI/FFS trên factual QA"*.
- Nếu đẩy **`Branch-Point Alignment`** lên làm centerpiece ngay với dữ liệu hiện tại: `CoverageQA` có `87/88` câu nhánh tại token 1, `19/20` câu diagnostic later-branch là ép prefix, `b` dùng oracle reference, và `QAMPARI` natural shared-opening chỉ có matched gain **`−0.002` (LLaDA) / `+0.043` (Dream)** — **cả 2 CI đều chứa 0** (chỉ `14/166` và `30/166` cặp đủ hits).

---

## Phần C — Bằng Chứng Nguyên Văn Về `Infinity-Chat` & Bài Toán Generality

Trích trực tiếp từ `sections/experiments.tex:47-60`, `tables/open.tex`, `controls.tex:70`, `limitations.tex:10`:

- **Thiết lập:** `50` prompt đánh giá `Infinity-Chat100`, `8` draws/prompt, `5` seeds, canvas `128` token, `64` steps.
- **Độ dài đầu ra trung vị:** `Det` `10` (LLaDA) / `9` (Dream) từ → `SCOUT` **`24` / `21` từ** vs `EGI` **`30` / `21.5` từ**.
- **Bảng `tables/open.tex` (`SCOUT` vs `EGI` vs `Det`):**
  - **LLaDA:** `Det` SVP `0.085` | Ideas `1.91` | Usable `72.4%` | Distance `0.121` | Broken `24.2%`. `EGI` SVP `0.141` | Ideas `3.25` | Usable `83.4%` | Distance **`0.184`** | Broken `10.3%`. `SCOUT` SVP `0.163` | Ideas `3.49` | Usable `92.6%` | Distance **`0.181`** | Broken `4.5%`.
  - **Dream:** `Det` SVP `0.089` | Ideas `1.97` | Usable `64.2%` | Distance `0.152` | Broken `32.8%`. `EGI` SVP `0.157` | Ideas `3.70` | Usable `81.0%` | Distance **`0.198`** | Broken `11.7%`. `SCOUT` SVP `0.181` | Ideas `4.15` | Usable `88.6%` | Distance **`0.208`** | Broken `6.3%`.
- **So sánh cặp `SCOUT − EGI` (`experiments.tex:55`):**
  - `SVP`: `+0.022 [0.007, 0.038]` (LLaDA), `+0.024 [0.008, 0.041]` (Dream).
  - `Usable pairs`: `+9.2 [4.5, 14.5] pp` (LLaDA), `+7.6 [2.6, 12.6] pp` (Dream).
  - **Mean cosine `Distance` trong các cặp usable:** **`−0.003` (LLaDA)** và **`+0.010` (Dream)** — **cả 2 CI đều chứa 0**! (`SVP` gán `0` cho cặp có draft broken, nên tăng chủ yếu do giảm broken/refusal/ngắn `<3` từ/lặp 4-gram, không tăng khoảng cách ngữ nghĩa.)
- **Self-check gần như KHÔNG bật (`experiments.tex:50`, `method.tex:21`):** Quy tắc *"giữ lại nếu `<50%` completion kết thúc trong `12` token, đặt `s(v)=0`"* làm self-check chỉ chạy ở **`6/50` prompt LLaDA (`12%`) và `1/50` prompt Dream (`2%`)** — tức tắt ở **`88%` và `98%`**.
- **Ablation `controls.tex:70`:** thêm prefix preference vào `LFstart2` (ở $T=0.6$) đã tăng **`+11.96 [6.21, 18.57]` / `+12.07 [5.68, 19.07] pp`** usable pairs; đổi lại, so với ordinary prefix sampling, **full `SCOUT` giảm `3.14 / 3.39 pp` usable pairs** (dù SVP `+0.020 / +0.025`). Chuyển continuation từ prefix order sang confidence order làm tỷ lệ lỗi tăng `5.1% → 11.3%` và `6.4% → 17.1%` (2 seeds), nhưng SVP interval chứa 0.
- **Format & hạn chế:** Trên 24 yêu cầu strict format, compliance giảm `100% → 94.5%` (LLaDA) và `95.6% → 84.6%` (Dream, dưới ngưỡng `85%`). Không có ground-truth branch point. `fig_long.png` thiếu CI.
- **Mối lo chính đáng của tác giả:** Nếu cắt hoàn toàn `Infinity-Chat`, toàn bộ paper còn 100% short-answer factoid QA (`CoverageQA`/`QAMPARI`, đáp án vài token), khiến **`Generality` bị khóa ở `3.0/5`** và reviewer chất vấn *"vậy cơ chế này có ý nghĩa gì ngoài sinh danh sách thực thể ngắn?"*.
