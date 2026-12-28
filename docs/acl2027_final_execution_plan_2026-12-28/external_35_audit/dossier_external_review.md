# Dossier: External `3.5/5` Review vs. Verified Forensic Ground Truth

---

## PHẦN A — Bản Review Bên Ngoài Do Tác Giả Cung Cấp (`3.5/5`, ACL 2027 Theme Track)

# Review Paper – ACL 2027 Theme Track
## First Token, Last Choice? Tracing Answer Collapse in Masked Diffusion Language Models

*(Đánh giá theo tiêu chuẩn ACL Main Conference, có tính đến định hướng Theme Track 2027: Homogenization and Knowledge Collapse in LLMs.)*

### 1. Đánh giá tổng quan
- **Overall Assessment:** **3.5/5 — Borderline Conference**
- Theme Track Relevance: `5.0/5` | Originality: `3.5/5` | Technical Soundness: `3.5/5` | Empirical Evidence: `3.5/5` | Significance: `4.0/5` | Writing and Presentation: `4.0/5` | Generality: `3.0/5`
- Recommendation: Nghiêng nhẹ về Main Conference, Findings là phương án hợp lý nếu reviewer chưa bị thuyết phục về tính tổng quát.
- Điểm mạnh nhất không phải kết quả SCOUT vượt baseline, mà là việc sử dụng đặc tính arbitrary-order của diffusion language models để phân tích nguồn gốc của sự đồng nhất đầu ra ngay tại quá trình decoding.
- Điểm yếu lớn nhất là khoảng cách giữa một kết luận khoa học tương đối rộng về answer collapse và bằng chứng thực nghiệm mạnh nhất hiện vẫn tập trung vào short-answer factual QA.

### 2. Mức độ phù hợp với ACL 2027 Theme Track (`5/5`)
- CFP chính thức ACL 2027 (`https://2027.aclweb.org/calls/main/`): **Homogenization and Knowledge Collapse in LLMs** (quan tâm cơ chế giảm diversity, decoding/sampling, khám phá không gian câu trả lời, trade-off diversity–quality).
- Ánh xạ: Cơ chế gây homogenization → Branch-point alignment & late commitment; Search space exploration → đáp án bị confidence-order bỏ qua; Đo knowledge coverage → CoverageQA & matched-count; Mitigation → SCOUT; Accuracy–diversity trade-off → Proposition Eq. (4); Open-ended homogenization → Infinity-Chat.
- Lưu ý: cần phân biệt rõ *knowledge collapse trong tham số mô hình* với *answer collapse tại inference time*. Bài có bằng chứng tốt cho hiện tượng thứ hai, chưa chứng minh hiện tượng thứ nhất.

### 3. Điểm mạnh (S1–S5)
- **S1:** Research question tốt (*"Does answer collapse arise from what the model knows, or from how the decoder decides what to generate?"*).
- **S2:** Branch-point alignment (§4.1, Fig. 2) là đóng góp mới đáng giá nhất — nên là *intellectual centerpiece*:
  - Explore token 1 khi branch tại token 1 vs tb token 2–4: `+0.53` (LLaDA), `+0.41` (Dream).
  - Explore đúng branch point thay vì token 1 khi branch tại token 2–4: `+1.45` (LLaDA), `+1.58` (Dream).
  - Matched-count interaction giữa branch 1 và branch 2: `+1.04` (LLaDA), `+1.23` (Dream).
  - Explore branch point thay vì token ngay sau nó, matched count: `+1.02` (LLaDA), `+1.49` (Dream).
  - Thí nghiệm *One example is* giúp dịch chuyển branch point giữ nguyên tập đáp án.
- **S3:** Rarefaction phân biệt diversity và accuracy; Base models: Acc gần không đổi so với Det nhưng matched coverage tăng `+0.94` và `+0.63`.
- **S4:** CoverageQA 8 draws: LLaDA `Det 1.06 / TLC 1.25 / EGI 1.80 / SCOUT 1.87`; Dream `Det 0.99 / TLC 1.56 / EGI 1.84 / SCOUT 2.27`. Accuracy gain vs EGI: `+9.58 pp` (LLaDA), `+20.95 pp` (Dream). 8 SCOUT draws > 40 Det draws.
- **S5:** Trung thực về negative results (QAMPARI LLaDA yếu, Infinity-Chat semantic distance n.s., required prefix failure, verification loại đáp án hiếm, LLaDA recall vs EGI n.s., latency gap).

### 4. Major Weaknesses (W1–W7)
- **W1 (Rủi ro cao) — Novelty so với Jeon et al. (2609.34509), Che et al. (2610.24795), Banayeeanzade et al. (2605.11128) chưa đủ sắc nét.** Đề xuất định vị điểm mới: (1) phân biệt vị trí first token vs semantic choice; (2) late commitment giảm diversity ngay cả khi regenerate; (3) đo concentration trên đáp án đúng thay vì rollout diversity/Pass@k; (4) định lượng accuracy–coverage trade-off của verification.
- **W2 (Rủi ro cao) — Branch point phụ thuộc oracle references; 19/20 câu later-branch yêu cầu prefix (*"starts with the word New"*).** QAMPARI branch vs first: Raw `+0.145 / +0.199`, Matched `−0.002 / +0.043` (CI chứa 0); vs prefix chỉ 14 & 30/166 pairs đủ hits. Đề xuất: thêm tập naturally shared-opening có knowledge floor cao hơn, không dùng instruction bắt buộc prefix.
- **W3 (Rủi ro TB–cao) — Timing experiments chưa hoàn toàn isolate 2 causal mechanisms** (`hidden`: `0.15/0.18`, đổi lịch fill; `rewritten`: `0.17/0.18`, 2× cost & tái dùng seed). Đề xuất theo dõi opening distribution qua từng denoising step: $H_t = -\sum_v p_t(v)\log p_t(v)$ và $N_{\mathrm{eff},t} = \exp(H_t)$, tốt hơn nữa là mass/concentration trên valid answer groups (mở rộng kết quả preliminary `51%` và `75%` ở Appendix C lên main text).
- **W4 (Rủi ro cao) — Generalization của SCOUT yếu:** `87/88` multi-answer CoverageQA có branch tại token 1; `91%` (LLaDA) và `83%` (Dream) matched coverage gain đến từ nhóm overlap cao với dev; QAMPARI LLaDA không thắng nhất quán; đã xem eval splits & thử 122 configs trên dev. Đề xuất: test set hoàn toàn mới, khóa cấu hình trước, domain/answer groups khác dev.
- **W5 (Rủi ro TB–cao) — SCOUT gần như chỉ là verified candidate-list sampling trên short answers** (Table 2: Full `63.50/1.87`, `67.84/2.27`; List-only replay `64.08/1.85`, `68.61/2.24`, nhanh `7.2×` và `6.6×`). Đề xuất biến thành scientific finding (*"answer identity largely determined before most denoising steps occur"*) và đánh giá `SCOUT-List` độc lập.
- **W6 — Fairness về compute budget:** B200 latency 8 short drafts: `TLC 1.8/1.7s`, `EGI 2.3/2.4s`, `Det 3.5/3.9s`, `SCOUT 4.1/4.0s`; `EGI-16` > `SCOUT-8` về `#Ans`. Đề xuất vẽ Pareto frontier `EGI K=8/16/32`, `SCOUT K=8/16`, `SCOUT-List`, `Prefix`, `β=0,1,2.5,5`.
- **W7 — Infinity-Chat chưa chứng minh giảm semantic homogenization:** usable pairs `+9.2 pp (83.4→92.6%)` và `+7.6 pp (81.0→88.6%)`, distance `−0.003` và `+0.010` n.s. Đề xuất biến thành finding cho Theme Track: *"Improving generation usability should not be mistaken for mitigating semantic homogenization."*

### 5. Theoretical Contribution & Gợi ý nâng cấp
- Eq. (1) $D_K = \sum_g [1 - (1-a\pi_g)^K]$ và Eq. (4) $p'_g = \mathrm{Cov}_q(s, c_g)$, $D'_K = K\sum_g (1-p_g)^{K-1} p'_g$ đúng nhưng là occupancy expectation + exponential tilting differentiation (không phải breakthrough lý thuyết).
- Gợi ý nâng cấp: dùng trực tiếp conditional answer concentration $C = \sum_g \pi_g^2$ làm secondary metric và phân tích theo $\beta$.

### 6. Narrative đề xuất (`Where – When – How`) & Checklist
- Giữ title *"First Token, Last Choice?..."*; thông điệp *"A language model can contain multiple valid answers while its decoding process systematically prevents users from encountering them."*
- Cấu trúc 7 phần: Intro (`Knowledge availability ≠ answer availability`) → Measuring collapse → Where (`Branch point, not first token`) → When (`Late context suppresses alternatives`) → Verification trade-off → SCOUT → Scope & boundary conditions.
- Checklist: P0 (`clean held-out`, `novelty vs Jeon & Che`, `opening-distribution trajectory`), P1 (`SCOUT-List`, `Pareto frontier`, `conditional collision C`), P2 (`LLaDA2.0-mini / SDAR`, `repro supplement`).
- Mock ARR Scores: `Soundness 3.5`, `Excitement 4.0`, `Reproducibility 3.5`, `Overall 3.5/5`, `Confidence 4/5`.
- Xác suất chủ quan: **`45%` ACL Main Theme Track / `40%` Findings / `15%` Reject**.
- **Scope disclaimer của chính bản review ngoài:** *"Chưa chạy lại source code, kiểm chứng raw generations hay xác minh toàn bộ bibliography."*

---

## PHẦN B — Bằng Chứng Pháp Y Thực Tế Đã Xác Minh (`Round 2 Blind Audit` + `Repo Audit`)

Dùng làm **mốc sự thật cứng** để đối chiếu độ tin cậy của bản review `3.5/5` ở Phần A:

1. **Kết quả phản biện mù Vòng 2 (`3/3` biên độc lập: Astra 6.3, Claude Opus 5.5, Neon trên bản PDF 25 trang `SCOUT`):**
   - **Đồng thuận `3/3`:** Overall ARR = **`2.5 / 5`** (`Weak Reject ACL Main`, `Borderline → Weak Accept Findings`, `4.5/10` NeurIPS/ICML), Confidence `4.3/5`.
   - Chi tiết trung bình: `Soundness 2.8`, `Novelty 3.0`, `Clarity 2.8`, `Reproducibility 2.5`.
2. **Các lỗi CODE & PDF nghiêm trọng mà bản review `3.5/5` ở Phần A ĐÃ BỎ SÓT HOÀN TOÀN:**
   - **Bug code `src/metrics/knowledge.py`:** Trên `CoverageQA test_unseen` (`95` câu, `1,984` nhóm, `3,150` alias), **`106 / 3,150` alias (`40/95` câu, `55` tên đầu tiên, `54` nhóm 0 self-map trên `37` câu, `45` nhóm bị che sau / `84` chuỗi alias trùng trên `32` câu)** ánh xạ nhầm sang nhóm đứng trước (vd. `Equatorial Guinea → Guinea`, `DRC → Republic of the Congo`).
   - **Bug micro-chunking 3 tầng:** `b200_arms.py:120-121`, `llada_sampler.py:640`, `model_loader.py:611` tự ép `rank_chunk_size=1` khi `bsz>1 && L>=64` → làm `Det` chậm giả tạo `2×` `EGI` (`11.3/12.0s` vs `5.6s`).
   - **Ghost baselines `M3` & `LFstart2`:** không hề được định nghĩa trong 25 trang PDF nhưng nằm trong Holm 10-arm (`appendix.tex:56`), LLM-judge (`appendix.tex:115`), và quyết định **`T4 = no` trên Dream Base** (`tables/criteria.tex:13,20`).
   - **Mâu thuẫn `3×` độ trễ:** `1.37s` (`experiments.tex:31`) vs **`4.1s / 4.0s`** (`tables/cost.tex:11`) trên cùng "12 dev questions".
   - **Kết quả âm bị chôn ở dòng cuối trang 25 (`controls.tex:73`):** `63` câu Claude held-out: `SCOUT` **thua có ý nghĩa `EGI`** trên LLaDA (**`-0.41 [-0.64, -0.18]`**) và thua trung bình trên Dream (`-0.16 [-0.38, 0.06]`).
   - **Đối chứng `Prompt-5`:** *"ask Det for five distinct answers"* đạt `2.42 / 2.36` > `SCOUT` (`1.90 / 2.26`).
   - **Bất công bằng `Table 1` & `β`:** 5 baseline trong Table 1 không có `top-p=0.95`; luật chọn `β` tham chiếu thẳng **`EGI`** (`tables/grid.tex:35`).
   - **Bỏ sót `EGI` ở QAMPARI (`experiments.tex:24`):** text chỉ nêu `TLC` & `DAEDAL` vượt `SCOUT` trên LLaDA, bỏ qua **`EGI (0.849) > SCOUT (0.839)`**.
   - **Lỗi toán thiết kế `Eq. (3)`:** nhân log-odds tuyến tính `exp(β s(v))` thay vì Bayes `σ(s(v))`, khuếch đại chênh lệch 2 đáp án *đều đúng* (`Ford/Chrysler = 5.5:1`, đè `Tesla 7.06% → 0.07%`).
   - **Thiếu đối chứng `AR + SCOUT-style` & `self-check` tắt ở `88%/98%` prompt `Infinity-Chat` (`6/50` LLaDA, `1/50` Dream).**
   - **Lỗi citation & ẩn danh:** `hashemzadeh2026order` & `lin2026repair` (arXiv `12/2026`) ghi `ICLR 2027 To appear`; rủi ro ẩn danh `momo4382/QAMPARI` (`tables/data.tex:26`); lỗi đồ họa `fig_timing.png` (lưới `x=0.3` đậm), `fig_beta.png` (đường cong `0..1` không có điểm lưới), `fig_long.png` (thiếu CI).
3. **Ràng buộc thực tế:**
   - Hôm nay: **`2026-12-28`**. **ARR đóng cổng `2027-01-04 23:59 AoE` (~7 ngày!)**; ACL 2027 commitment `2027-03-15 AoE`.
   - Phần cứng: `1× B200` + `1× RTX 3090 (24GB)` + `1× RTX A4000 (16GB)`.
   - Hợp đồng 3 bên trước đó vừa khóa: **3–0 chọn Option A (*Mechanistic Analysis-First*, `SCOUT` = operational probe, kỳ vọng thực tế `ARR 3.0–3.5` cho `04/01`, cắt `Infinity-Chat` khỏi Main, hard cap `≤5` thực nghiệm).**
