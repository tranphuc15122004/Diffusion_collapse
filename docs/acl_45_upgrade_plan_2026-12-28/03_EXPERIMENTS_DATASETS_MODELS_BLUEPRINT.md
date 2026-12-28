# 03 — Đặc Tả Thực Nghiệm (`#0` + `#1–#6`), Ma Trận Dataset & Ma Trận 10 Model

> **Nguyên tắc bất di bất dịch (`3–0`):**
> - Không chạy bất kỳ thí nghiệm mới nào trước khi đóng xong **`#0` (10 lỗi pháp y)**.
> - **`0` benchmark thêm** ngoài Bảng Mục 3.
> - **`0` tải thêm model dLLM** ngoài danh mục server offline ([`../B200_SERVER_PATHS.md`](../B200_SERVER_PATHS.md)).

---

## 1. Tiền Điều Kiện `#0` — Sửa Đứt Điểm 10 Lỗi Pháp Y (`0` Thí Nghiệm Mới)

| ID | Vị trí trong repo / Overleaf | Vấn đề đã xác minh | Hành động đóng & Kiểm định PASS |
| :-: | :--- | :--- | :--- |
| **`F0.1`** | [`src/metrics/knowledge.py`](../../src/metrics/knowledge.py#L128-L155), [`data/frozen/coverageqa.jsonl`](../../data/frozen/coverageqa.jsonl), [`configs/split_manifest.json`](../../configs/split_manifest.json) | **`106/3,150` alias (`40/95` câu `test_unseen`)** ánh xạ nhầm nhóm (`Equatorial Guinea → Guinea`, `DRC → Republic of the Congo`, `54` nhóm 0 self-map, `45` nhóm bị che). | Viết canonical exact/longest-match + bảng adjudication CSV cho nhóm trùng; unit test bắt buộc **`3,150/3,150` (`100%`) round-trip**. Rescore mọi cache `CoverageQA` và đăng cả *Legacy* vs *Canonical* ở Appendix. |
| **`F0.2`** | [`experiments/reach_dev/pool/lfcode/b200_arms.py`](../../experiments/reach_dev/pool/lfcode/b200_arms.py#L120-L121), [`src/llada_sampler.py`](../../src/llada_sampler.py#L640), [`src/model_loader.py`](../../src/model_loader.py#L611), [`experiments/reach_dev/pool/lfcode/openfirst.py`](../../experiments/reach_dev/pool/lfcode/openfirst.py#L76-L80) | 3 tầng ép **`rank_chunk_size=1`** khi `bsz>1 && L>=64` làm `Det` chậm giả `~2×`; `openfirst.py` bucket judge chưa pad. | Thêm cờ `--rank-chunk-mode {legacy_chunk1, auto_chunk_off, native_batch8}` (bảo toàn tái lập legacy, đo latency công bằng ở `native_batch8`). |
| **`F0.3`** | `experiments.tex:31` vs `tables/cost.tex:11` | Lệch **`3×` latency** trên cùng "12 dev questions": `1.37s` vs **`4.1s / 4.0s`**. | Đo lại **1 nguồn duy nhất** (warm-up + CUDA sync + 3 repeats) cho mọi arm; lệch text–table **`≤5%`**. |
| **`F0.4`** | `appendix.tex:56,115`, `tables/criteria.tex:13,20` | Ghost baselines **`M3` & `LFstart2`** không định nghĩa nhưng nằm trong Holm 10-arm, LLM-judge & `T4=no`. | Xóa hoặc định nghĩa tường minh (`policy.py:48-61`), chạy lại Holm cho đúng tập baselines công bố. |
| **`F0.5`** | `tables/main.tex`, `tables/grid.tex:35` | 5 baseline thiếu `top-p=0.95`; luật chọn `β` nhìn thẳng **`EGI`**. | Áp `top-p=0.95` đồng bộ mọi sampling baseline; bỏ luật `β` nhìn `EGI` (tắt `exp(β s)` ở `v2`). |
| **`F0.6`** | `controls.tex:73`, `experiments.tex:24` | Chôn/bỏ sót kết quả âm: **`Claude-63` `-0.41 [-0.64, -0.18]`**, **`Prompt-5` `2.42/2.36`**, **`QAMPARI` LLaDA `EGI 0.849 > SCOUT 0.839`**. | Đưa thẳng lên bảng chính / §Limitations & Main text; `0` giấu số âm. |
| **`F0.7`** | `sections/method.tex` (`Eq. 3`) | Claim Bayes sai cho `exp(β s)` (đè `Tesla 7.06% → 0.07%`). | Ghi đúng là heuristic exponential tilting cho `SCOUT v1`; dùng `UPGRADE-PROBE v2` tắt `exp(β s)`. |
| **`F0.8`** | `sections/related.tex:10`, `refs.bib:295-301` | `kim2026reft` còn tựa v1 & chỉ 1 câu; `hashemzadeh2026order` & `lin2026repair` ghi khống `ICLR 2027 To appear`; `tables/data.tex:26` rò rỉ `momo4382/QAMPARI`. | Cập nhật tựa v2 `REFT` + dán đoạn 4 câu từ [`01_PAPER_STORY_AND_CORE_INSIGHT.md`](./01_PAPER_STORY_AND_CORE_INSIGHT.md); đổi `ICLR 2027` → arXiv `2026` (trừ khi xác minh được acceptance công khai); ẩn danh link/username `momo4382`. |
| **`F0.9`** | `fig_timing.pdf`, `fig_beta.pdf`, `fig_long.pdf` | Thick gridline `x=0.3`, đỉnh `fig_beta` không giải thích giữa `0..1`, `fig_long` thiếu CI. | Tái xuất toàn bộ hình từ script duy nhất có CI bars (dùng dữ liệu sau `#0`). |
| **`F0.10`** | `supplement_3090/` *(nếu chạy local)* | `audit_group_a.py:34` sai `NEAR_IDS`, `496-501` fallback `qrows[0]`, `supplement_arms.py:362` `use_cache=False`, `598` `saved_rows=0`, `report_supplement.py:109` Cartesian fallback, `blind_judge_prep.py:112`, `runner_3090.py:237-259`, `run_first.py:72` rounding. | Vá trước khi chạy bất kỳ job local nào; lưu full float64 precision. |

*Tham chiếu chi tiết thêm (F1–F14, `Eq. (5)`, `Algorithm 1` của `v1`):* [`../acl2027_clear_accept_roadmap_2026-12-28/02_FORENSIC_AUDIT_AND_MATH_SPEC.md`](../acl2027_clear_accept_roadmap_2026-12-28/02_FORENSIC_AUDIT_AND_MATH_SPEC.md).

---

## 2. Đặc Tả Chi Tiết 7 Nhóm Thực Nghiệm (`#1` → `#6`)

*Thống kê chuẩn cho mọi nhóm: **paired prompt-level bootstrap `20,000` resamples** (95% CI), Holm correction cho multi-arm contrasts, seed `≥3` fresh seeds cho timing/trajectory, lưu raw outputs + full logits float32/64 cho mọi primary claim.*

| Nhóm | Mục tiêu khoa học | Thiết kế tối giản & Controls bắt buộc | Ngưỡng `PASS / PIVOT / STOP` |
| :--- | :--- | :--- | :--- |
| **`#1` Fair Table + `List-only` + $C$** | Tái lập công bằng bảng chính sau `#0`; nâng `List-only ≈ Full` thành finding; công bố `C` & kết quả âm | `CoverageQA-95` (tách **`Clean-48`** vs **`Overlap-47`**) + `Claude-63` (chỉ báo cáo, cấm tune). Arms: `Det`, `EOSER`, `SRD`, `TAPS`, `TCT`, `DAEDAL`, `TLC`, `EGI-8/16`, `REFT` pos-1, `SCOUT v1`, `List-only`, `v2` (`UPGRADE-PROBE`), **`Prompt-5`** *(riêng nhóm elicitation)*. Đồng bộ `top-p=0.95`, `native_batch8` timing, báo `Acc`, `R@8`, `#Ans` rarefied, $\widehat{C}$, NFE, wall-clock. | **PASS:** `0` tham số tune trên test; `List-only` giữ `≥95%` `#Ans` & chênh `≤1.5 pp` Acc so `v1 Full`, nhanh `≥5×`; công khai `100%` kết quả âm. |
| **`#2` Timing + *Late-Context Backward Suppression* + Block Boundary** | **Lá chắn độc quyền MDLM trước `REFT`** + kiểm định phổ 3 tầng (*Full-Canvas vs Block-Diff vs Causal AR*) | `schedule-frozen` (`hidden`), `fresh RNG ≥3 seeds` (`rewritten`), **`k=1` token/bước** (tách parallel commit `31→32`). **3 arm từ cùng trạng thái `b` còn masked:** *(i) commit `b` trước*, *(ii) commit hậu cảnh phân biệt / `<EOS>` / đích `G` trước `b`*, *(iii) matched placebo context* ít thông tin (khớp số commit). Ghi trajectory $t=1..T$: $M_t$, $H_t$, $N_{\mathrm{eff},t}$, $C_t$, báo riêng $M_t=0$. **Block-Diffusion (`LLaDA2.0-mini`, `SDAR`):** kiểm chứng attention mask thực tế, so suffix *intra-block* vs *cross-block* (kiểm soát khoảng cách!). **AR Twins:** teacher-forced prefix giữ nguyên + thay đổi 2 suffix tương lai (kiểm tra bất biến logit tại `b`). | **PASS:** Full-Canvas có *excess suppression* giảm $N_{\mathrm{eff},t}$ **`≥10%`** hoặc `ΔC_t ≤ −0.04` (95% CI loại `0`, cả `LLaDA` & `Dream`); AR bất biến trong sai số số học (`≈0`); Block-Diff hiện rõ ranh giới intra- vs cross-block. **STOP:** CI chứa `0` cả 2 Full-Canvas → hủy claim backward suppression. |
| **`#3` Natural Shared-Prefix Crossover + $\hat{b}$** | **Hạ gục nghi ngờ `19/20` forced-prefix & oracle `b`**; tách thẳng `REFT`/`EGI`/`FFS` | Dựng **`N≥80` câu $b>1$** + `40` matched control $b=1$ (`0` ép prefix, `0` LLM-gen; lọc entity popularity độc lập đạt pilot floor `≥40%` ≥1 hit@16 trên mỗi MDLM — **cấm** lọc theo gain của `v2`!). Gán $b$ riêng theo tokenizer từng model; phân biệt nhánh *khác entity* vs *alias cùng entity*. Arms: `pos-1` (`REFT`), **`b` (oracle diagnostic)**, **`b+1`**, **`EGI`**, **`b̂` (`v2`)**, `random-pos`. Kiểm định **interaction** `(b=1 vs b>1) × (pos-1 vs b)`. | **PASS (`4.0`):** `b` thắng cả `1` & `b+1` (pooled 95% CI loại `0`, cùng dấu 2 MDLM; **`4.5`**: CI riêng từng model loại `0`); `b̂` activation `≥50%`, khớp `b̂=b` (hoặc `±1`) `≥60%`, giữ `≥70%` oracle gain. **STOP:** `b` thua/hòa `1` → hạ claim `b>1`, lùi về claim *thời điểm $t^*$* (cấm lùi về `First-Content-Token`!). |
| **`#4` Clean Locked-Config Held-Out** | Xóa vĩnh viễn vết sẹo `Claude-63` (`-0.41`) & `122`-config dev overfit | Dựng mới **`N=150–200` câu**, **`0%` overlap thực thể/relation/template** với dev, `CoverageQA`, `#3` & `Claude-63`; cân bằng `~50% b=1 / ~50% b>1`; gold set đa đáp án đã audit tay. **Freeze & chạy 1 lần duy nhất** theo `config_lock.json`. Báo tách lát $b=1$ vs $b>1$. | **PASS:** giữ `≥60–70%` effect cơ chế từ dev (95% CI loại `0`); `v2` mất Acc `≤1.5–2.0 pp` (cận dưới CI vs `List-only` `≥−2 pp`). **STOP:** đảo dấu hoặc vẫn âm `<−0.15` vs `EGI` → bỏ hẳn claim method/generalization trên factoid QA. |
| **`#5` Matched-Scale AR / `REFT`-Style Counterfactual** | Tách phần chung AR/MDLM khỏi **backward suppression đặc thù MDLM** | **`Qwen2.5-7B-Inst`** & **`Llama-3.1-8B-Inst`** (`4.0`; thêm `Base` ở `4.5`). Arms trên `#2`, `#3` (+ `#5b` cho `4.5`): `AR-std` (`top-p=0.95`), **`REFT` uniform top-$N$ pos-1**, `AR-b` (branch-position allocation dưới prefix tự nhiên), và negative control suffix invariance tại `#2`. **CẤM `AR+SCOUT`.** | **PASS:** định lượng rạch ròi `backward suppression = 0` trên AR & `b`-alloc chỉ trùng `REFT` khi `b=1`. *(Nếu crossover cũng xuất hiện trên AR → công khai đó là hiện tượng chung; điểm độc quyền MDLM nằm ở `#2`.)* |
| **`#5b` `Constrained Path/Graph` *(2–1 thắng cuộc)*** | **Nâng `Generality 3.0 → ≥4.0`** (đa token, phi-factoid, verifier 100% tất định, thay `Infinity-Chat` ở Main) | **Multi-Route Symbolic DAG:** đồ thị có hướng `8–12` đỉnh tường minh (danh sách kề rõ ràng), **`2–4` (tối đa `6`) đường ngắn nhất hợp lệ**, độ dài **`4–8` bước (`~12–24` token)** từ `S → G`, chia sẻ tự nhiên `1–3` bước trước ngã rẽ $b \in \{1,2,3,4\}$. Verifier Python **10 dòng** kiểm tra cạnh & đích (`0%` nhiễu tương đương/giao hoán/alias). Pilot **`30` bài**, mở rộng **`150–200` bài** nếu pass. *(Dự phòng duy nhất: `Countdown/Game-of-24` chỉ khi DAG thất bại pilot sau 1 lần giảm độ sâu.)* | **Pilot Gate:** `valid@16 ≥ 40%` trên cả `LLaDA` & `Dream`, `≥20%` bài có `≥2` nghiệm hợp lệ phân biệt. **Full PASS:** `v2` (`b̂` + chặn commit `G`/`<EOS>` sớm) tăng unique verified solutions **`≥+10%`** (CI `> 0`) vượt `Det`/`REFT`/`EGI`, validity@1 tụt `≤2.0 pp`. |
| **`#6` Cross-Family Block-Diffusion & Causal Rescue (`4.5`)** | Phá trần `Generality` → **Strong Accept / Oral-level** | **`LLaDA2.0-mini`** (chạy `#2/#3` ở `4.0`, thêm `#0/#1/#4/#5b` & `QAMPARI-500` ở `4.5`), **`SDAR-8B-Chat-b32`** (`#2/#3` ở `4.5`, venv riêng `transformers==4.52.4`), cặp `Base` của AR/MDLM để khóa ma trận $2\times 2$ `{MDLM, AR} × {Base, Instruct}`, và **causal rescue across step budgets $T \in \{16, 32, 64\}$**. | **PASS:** tái lập cả 2 trụ (`crossover` & `intra-block suppression`, CI loại `0`) trên họ Block-Diffusion (đặc biệt `LLaDA2.0-mini` floor cao `78.1→81.3%`) và `≥2/3` mức $T$; rescue `≥50%` support mất. **STOP `SDAR`:** cắt ngay nếu debug venv `>4h`. |

---

## 3. Ma Trận Tập Dữ Liệu Cuối Cùng (`3–0` — `0` Benchmark Thêm)

| Dataset | Quyết định | Cỡ mẫu & Vai trò |
| :--- | :--- | :--- |
| **`CoverageQA (95)`** | **GIỮ + rerun sau `#0`** | `95` test + `50` dev (`87/88` multi-answer có `b=1`). Historical baseline; tách **`Clean-48`** vs **`Overlap-47`**. |
| **`QAMPARI (500 + 86)`** | **GIỮ `500` (Appendix) · BỎ `86` khỏi Main** | `500` simple = stress-test *low knowledge floor* (bổ sung `LLaDA2.0-mini` ở `4.5`). `86` shared-opening (`14/166`, `30/166` pairs, CI chứa `0`) chỉ nhắc 1 dòng lý do dựng `#3`. |
| **`Claude-63`** | **GIỮ (Minh bạch)** | Historical external negative control (`v1` thua `EGI` `-0.41 / -0.16`); cấm giấu, cấm tune; tùy chọn chấm lại `v2`. |
| **`Infinity-Chat100`** | **GIỮ `IC-C (Hybrid)`** | `≤2` câu *Boundary Condition* Main + `1` bảng Appendix minh bạch (`0h` GPU mới). |
| **`#3` Natural Shared-Prefix** | **DỰNG MỚI — P0** | `N ≥ 80` câu $b>1$ + `40` matched $b=1$ (`0` ép prefix, `0` LLM-gen). |
| **`#4` Clean Held-Out** | **DỰNG MỚI — P0** | `N = 150–200`, `0%` overlap thực thể/relation/template với dev & `Claude-63`. |
| **`#5b` `Constrained Path/Graph`** | **DỰNG MỚI — P1 *(2–1 thắng cuộc)*** | `30` pilot → `150–200` Symbolic DAG (`8–12` đỉnh, `4–8` bước, `2–6` đường ngắn nhất). |
| `popqa_stratified`, `short_answer_suite`, `short_test_30` | **CẮT (`3–0`)** | Không phục vụ $b>1$ hay backward suppression. |

---

## 4. Ma Trận `10 Model × Nhóm Thực Nghiệm` (`3–0` — `0` Tải Thêm)

> **Lưu ý kiểm chứng ổ đĩa offline:** Xác nhận sự hiện diện trọng số của `LLaDA2.0-mini` và `SDAR-8B-Chat-b32` trên node offline trước Batch 2/3 ([`../B200_SERVER_PATHS.md`](../B200_SERVER_PATHS.md) ghi mục tùy chọn dù cả hai đã chạy pilot `20` câu trong `tables/partner.tex`).

`✓ (4.0)` = bắt buộc cho **Clear 4.0** · `★ (4.5)` = nâng lên **Strong 4.5** · `✗` = bỏ.

| Model *(Tầng kiến trúc)* | `#0/#1` Fair Table | `#2` Timing + Back. Supp. | `#3` Natural Crossover | `#4` Held-Out | `#5b` Path/Graph |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`LLaDA-8B-Instruct`** *(Full-Canvas MDLM)* | **`✓ (4.0)`** | **`✓ (4.0)`** | **`✓ (4.0)`** | **`✓ (4.0)`** | **`✓ (4.0)`** |
| **`LLaDA-8B-Base`** *(Full-Canvas MDLM)* | `✗` | **`✓ (4.0)`** *(2–1)* | **`★ (4.5)`** | `✗` | `✗` |
| **`Dream-v0-Instruct-7B`** *(Full-Canvas MDLM)* | **`✓ (4.0)`** | **`✓ (4.0)`** | **`✓ (4.0)`** | **`✓ (4.0)`** | **`✓ (4.0)`** |
| **`Dream-v0-Base-7B`** *(Full-Canvas MDLM)* | `✗` | **`✓ (4.0)`** *(2–1)* | **`★ (4.5)`** | `✗` | `✗` |
| **`LLaDA2.0-mini`** *(Block-Diff, floor `78.1→81.3%`)* | **`★ (4.5)`** | **`✓ (4.0)`** | **`✓/★`** *(Neon `✓`)* | **`★ (4.5)`** | **`★ (4.5)`** |
| **`SDAR-8B-Chat-b32`** *(Block-Diff `b=32`, venv riêng)* | `✗` | **`★ (4.5)`** | **`★ (4.5)`** | `✗` | `✗` |
| **`Qwen2.5-7B-Instruct`** *(AR Twin — Dream)* | `✗` | **`✓ (4.0)`** | **`✓ (4.0)`** *(2–1)* | **`★ (4.5)`** | **`★ (4.5)`** *(Neon `✓`)* |
| **`Qwen2.5-7B-Base`** *(AR Twin Base)* | `✗` | **`★ (4.5)`** | `✗` | `✗` | `✗` |
| **`Llama-3.1-8B-Instruct`** *(AR Twin — LLaDA)* | `✗` | **`✓ (4.0)`** | **`✓ (4.0)`** *(2–1)* | **`★ (4.5)`** | **`★ (4.5)`** *(Neon `✓`)* |
| **`Llama-3.1-8B-Base`** *(AR Twin Base)* | `✗` | **`★ (4.5)`** | `✗` | `✗` | `✗` |

*(Cắt/bỏ hẳn `LLaDA-1.5`, `MMaDA`, `DiffuCoder` — `3–0`: không mở thêm trục kiến trúc mới.)*
