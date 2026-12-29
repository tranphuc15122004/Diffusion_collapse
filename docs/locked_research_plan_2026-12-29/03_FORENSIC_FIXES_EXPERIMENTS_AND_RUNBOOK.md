# 03 — Danh Mục Vá Lỗi Nền `#0`, Ma Trận Thực Nghiệm & Lộ Trình `2× B200`

> **Quy tắc sắt (`2–0` Neon × Astra 6.3):**
> - **0 giờ GPU mới** trước khi đóng xong **Rung 0** (vá lỗi nền `#0` + kiểm kê nguồn `QAMPARI-S5` độc lập).
> - **Đầu tư GPU theo thứ tự ưu tiên:** xác nhận **Cơ chế (`E2` + `E3`)** trước → xác nhận **Thuật toán `v2` (`E4`)** chỉ khi qua cổng Rung 1.
> - **Cắt hoàn toàn** `#5b` Constrained Path/Graph DAG, các benchmark tổng hợp mới, `AR Base`, và mở rộng `Infinity-Chat`.

---

## 1. Danh Mục Vá Lỗi Nền `#0` Bắt Buộc (Rung 0 — CPU / Forensic, `0h` GPU)

| Mã P0 | Vị trí đã xác minh trên đĩa | Vấn đề thực tế | Hành động đóng & Tiêu chí PASS |
| :-: | :--- | :--- | :--- |
| **`F0.1`** | [`src/metrics/knowledge.py:128-155`](../../src/metrics/knowledge.py#L128), [`data/frozen/coverageqa.jsonl`](../../data/frozen/coverageqa.jsonl) | `149/4,908` alias (`106/3,150` trên `40/95` test) map sai nhóm; **84 khóa `(question, normalized alias)` thuộc nhiều nhóm** nên gate `3,150/3,150` trên group index gốc là bất khả thi toán học. | Tạo bảng **canonical entity IDs / adjudication CSV** giải quyết dứt điểm 84 khóa trùng; viết scorer `exact-first → longest unambiguous word-boundary`; unit test **100% canonical round-trip** (`0` unresolved collisions). Rescore toàn bộ cache `CoverageQA` (cập nhật cả mẫu số Recall & `b`), báo song song *Canonical* (chính) và *Legacy* (Appendix). |
| **`F0.2`** | [`experiments/reach_dev/pool/lfcode/b200_arms.py:121`](../../experiments/reach_dev/pool/lfcode/b200_arms.py#L121), [`src/llada_sampler.py:640`](../../src/llada_sampler.py#L640), [`src/model_loader.py:611`](../../src/model_loader.py#L611), `run_first.py:107` | Ép `rank_chunk_size=1` ở 3 tầng (và `run_first.py` cắt batch thành cặp); `Det` chậm bất thường (`3.5/3.9s` closed, `11.3/12.0s` open vs EGI `2.3/2.4s`, `5.6s`). | Tách cờ `--rank-chunk-mode {legacy_chunk1, native_batch8}`. Kiểm tra distribution/RNG parity & peak VRAM. Đo lại **1 harness timing duy nhất** (warm-up, `torch.cuda.synchronize()`, ≥3 repeats, median + p90, tách riêng *sequence evals / model calls / processed tokens / wall-clock*). |
| **`Bug-Audit`** | [`docs/acl2027_theme_review_2026-12-29/audit_saved_runs.py:160-178`](../acl2027_theme_review_2026-12-29/audit_saved_runs.py#L160) | Hardcode stop IDs `{126081, 126348}` của LLaDA cho cả Dream (Dream dùng `{151643, 151645}` theo `run_open_dream.py:10`, ảnh hưởng `55.5%` draft `E.lead` Dream, đổi 22 dự đoán). | Truyền stop IDs theo từng model + unit test riêng cho LLaDA & Dream; tái xuất toàn bộ `posthoc.csv` sau khi rescore `F0.1`. |
| **`F0.4`** | [`overleaf_paper/sections/app_details.tex:25`](../../overleaf_paper/sections/app_details.tex#L25), [`tables/paired.tex`](../../overleaf_paper/tables/paired.tex) | Ghi *"ten-test planned family"* cho 8 baseline hiển thị (dư âm của `M3`/`LFstart2`). | Công bố đủ họ giả thuyết Holm (hoặc tính lại đúng cho các họ đã khóa riêng biệt), giữ nguyên ghi nhận lịch sử `T4=no` trên LLaDA. |
| **`F0.5–0.7`** | [`overleaf_paper/tables/main.tex`](../../overleaf_paper/tables/main.tex), [`tables/grid.tex`](../../overleaf_paper/tables/grid.tex) | Chưa đồng bộ hoàn toàn `top-p=0.95` trong bảng chính; `v1` chọn `β=2.5` nhìn `EGI` + 120 câu LLM sinh; cần minh bạch kết quả âm. | Đóng băng `v1` như historical control; mọi so sánh mới đồng bộ `top-p=0.95`; **cấm `v2` nhìn `EGI`/test**; đưa `Claude-63 (−0.41)`, `Prompt-5 (2.42/2.36)`, `EGI-16 > SCOUT-8` và `QAMPARI-500` ra rõ ràng. |
| **`F0.8`** | [`overleaf_paper/tables/data.tex:30`](../../overleaf_paper/tables/data.tex#L30), [`overleaf_paper/refs.bib`](../../overleaf_paper/refs.bib) | Link public mirror `momo4382/QAMPARI`; 5 mục `To appear` *(đã kiểm chứng: `REFT v2` giữ đúng tựa hiện tại; `hashemzadeh2026order` & `lin2026repair` có ghi ICLR 2027 trên arXiv)*. | Kiểm tra proceedings chính thức trước camera-ready (giữ `@misc` arXiv nếu chưa có link proceedings), giữ provenance revision rõ ràng và kiểm tra ẩn danh toàn bộ PDF/artifact. |
| **`R03`** | [`overleaf_paper/tables/steps.tex:15-16`](../../overleaf_paper/tables/steps.tex#L15) | Trộn hàng visible 5-seed (`62.71/66.50`) với hidden 2-seed (`48.68/35.92`) làm lệch hiệu `14.03/30.58` vs `14.74/29.80` trong text. | Thêm hàng visible 2-seed (`63.42 / 1.87` và `65.72 / 2.21`), ghi rõ số seed ở mọi hàng của Bảng 3. |
| **`S5-Pool`** | Workspace `scout_batch/items.jsonl` *(chưa có raw `train_data.jsonl` QAMPARI đầy đủ)* | 95 câu CoverageQA và 201 cặp QAMPARI đã bị soi log → **không được dùng để xác nhận `v2`**! | **Việc ngày 1:** tải/nạp nguồn QAMPARI đầy đủ, kiểm kê số cặp hợp lệ còn lại sau khi loại sạch 402 IDs cũ, 40 pilot pairs, 552 câu `pool/qampari`, 145 câu `CoverageQA`, duplicate entities và near-duplicate questions. |

---

## 2. Ma Trận Dataset & Cảnh Báo Công Suất Thống Kê (Power Analysis)

| Dataset | Vai trò đã khóa | Ghi chú triển khai |
| :--- | :--- | :--- |
| **`CoverageQA-Dev (50)`** | Engineering / Dev Shoot-out | Dùng chung với `40–60` cặp QAMPARI cũ ở Rung 1. |
| **`CoverageQA-95`** | Historical Replication + `E1` | Rescore canonical `F0.1`; luôn báo song song toàn tập & **47 câu ngoài chủ đề quốc gia** (`ΔU`, `ΔC`, `Acc`). |
| **`QAMPARI 201 cặp`** *(có passages)* | Discovery & Rung-1 Dev Shoot-out | Báo kèm **template-clustered bootstrap** (30 template) và `E2` pre-sampling opportunity/entropy diagnostics. |
| **`QAMPARI-S5` (MỚI — P0 duy nhất)** | **Locked Confirmation (`E2`, `E3`, `E4`)** | 2 strata: `b = 1` và `2 ≤ b ≤ 6`; cùng template trong cặp, tỷ lệ kích thước đáp án `0.8–1.25`, `≥5` nhóm, 5 proof passages cắt 96 token; tách riêng `b_all` vs `b_proof5` theo tokenizer; cố gắng giữ lát *unseen-template* nếu nguồn đủ; **cấm lọc theo gain/Acc của model**. |
| **`Infinity-Chat (50)`** | **Boundary Condition (`IC-C`, `0h` GPU)** | Tối đa 2 câu Main + 1 bảng Appendix minh bạch (`SVP`, `Usable`, `Distance` CI, `self-check 12%/2%`). |
| **`QAMPARI-500`, `PopQA-200`, `NoveltyBench-60`, `Claude-63`** | Appendix (`0h` GPU) | Boundary conditions & negative controls minh bạch. |
| **`#5b` Symbolic DAG, `Countdown`, benchmark mới** | **CẮT (`2–0`)** | Không phân bổ giờ GPU hay ngày công trong chu kỳ này. |

> **Cảnh báo công suất thống kê (Power Warning — bắt buộc kiểm tra sau Rung 1):**
> Trên 201 cặp hiện tại, độ lệch chuẩn ghép cặp của $\Delta\text{Acc}$ giữa `v1` và `Prefix` trên shared openings là **`29.95 / 33.96 pp`** (sau trung bình 2 seed). Nếu `v2` có độ phân tán tương tự và hiệu thực $\Delta\text{Acc} = 0$, đạt non-inferiority `−3 pp` với lower two-sided 95% CI ở power 80% cần tới $N_{80\%} \approx (2.8\,\sigma/3)^2 \approx \mathbf{782 / 1,004}$ câu!
> **Hành động:** dùng `200–300` cặp làm mục tiêu sơ bộ cho cơ chế (`E2/E3`), và **tính lại power bằng đúng phương sai ghép cặp của quán quân `v2` trên Rung-1 Dev** trước khi khóa cỡ mẫu `S5` (nếu pool không đủ power cho `−3 pp` non-inferiority, ghi rõ giới hạn công suất trước khi mở `S5`, **cấm nới margin sau khi xem test**).

---

## 3. Ma Trận 4 Họ Thí Nghiệm (`E1–E4`) × Hệ Model Trên `2× B200`

*(Toàn bộ model đã có sẵn trọng số offline theo [`docs/B200_SERVER_PATHS.md`](../B200_SERVER_PATHS.md); `SDAR-8B-Chat-b32` & `LLaDA2.0-mini` đã có wrapper runtime cô lập [`scripts/run_block_scout_b200.sh`](../../scripts/run_block_scout_b200.sh).)*

| Model *(Tầng kiến trúc)* | Ưu tiên | `E1` Measurement | `E2` Where (Crossover + Controls) | `E3` When (Suppression 3-Tier) | `E4` Locked `v2` (`S5` + CovQA) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`LLaDA-8B-Instruct`** *(Full-Canvas)* | **P0 (GPU 0)** | Full | Full | Full | Full |
| **`Dream-v0-Instruct-7B`** *(Full-Canvas)* | **P0 (GPU 1)** | Full | Full | Full | Full |
| **`LLaDA2.0-mini`** *(Block-Diff `b=32`)* | **P0** | Rescore | Subset | **Intra vs Cross-block** *(shifted)* | Tùy chọn |
| **`Llama-3.1-8B-Instruct`** *(AR Twin)* | **P0** | — | Subset | **AR Invariance (`=0`)** | — |
| **`Qwen2.5-7B-Instruct`** *(AR Twin)* | **P0** | — | Subset | **AR Invariance (`=0`)** | — |
| **`LLaDA-8B-Base` + `Dream-v0-Base-7B`** | **P1 (`4.5`)** | Rescore | Subset | Subset *(tách IT vs Base)* | — |
| **`SDAR-8B-Chat-b32`** *(Block-Diff `b=32`)* | **P1 (`4.5`, time-box 4h)** | — | Subset | **Independent Block Replication** | — |
| `AR Base`, `LLaDA-1.5`, `MMaDA`, `DiffuCoder` | **Cắt** | ✗ | ✗ | ✗ | ✗ |

### Đặc tả 4 họ thí nghiệm gọn nhẹ
1. **`E1` — Measurement & Forensic Reset (CPU + timing B200):** Canonical rescore `F0.1`, xuất bảng $\widehat{C}=2-U(2)$ trên giao chung (3-way & 4-way), tách 47 non-country, đối chiếu `Acc` + `C` trên cùng mẫu số, `List-only ≈ Full`, và bảng latency `native_batch8` sạch.
2. **`E2` — Where (Controlled Branch Alignment):** Trên `S5` (và kiểm tra lại 201 cặp), ghi **phân phối trước lấy mẫu** tại `1`, `b`, `b+1` (số ứng viên non-stop, entropy, TV displacement), so `b` với **vị trí entropy tuần tự** và **random-position**, kiểm tra $b_{\text{all}}$ vs $b_{\text{proof5}}$, bootstrap cả theo cặp lẫn theo cụm template.
3. **`E3` — When (Selection × Visibility + Causal Suffix Backward Suppression):**
   - Khóa 4-cell factorial replay (common-$m$) + kiểm tra tương tác trên $b>1$ nếu đủ budget.
   - **Can thiệp hậu cảnh nhân quả (`k=1` token/bước, `≥3` fresh seeds):** từ cùng trạng thái $b$ còn masked, cùng tiền tố & RNG, so **informative suffix / `<EOS>`** vs **matched placebo suffix** vs **masked suffix**; đo rollout cấp đáp án tại một số mốc thời gian khóa sẵn (tách rõ $M_t=0$, đặt $C$ là primary endpoint, $N_{\mathrm{eff}}$ là secondary).
   - **Bắt buộc cho Block-Diffusion (`LLaDA2.0-mini`, `SDAR`):** vì cả hai căn biên `block=32` ngay đầu prompt mà $b \le 6$, **phải tạo bố cục dịch biên (*boundary-shifted diagnostic layouts*)** đặt hậu cảnh intra-block và cross-block ở **cùng khoảng cách token** tới $b$, đồng thời kiểm chứng attention mask & position IDs thực tế.
4. **`E4` — Locked Intervention Confirmation:** Chạy đúng **1 lượt duy nhất** theo `config_lock.json` (SHA-256) gồm: `Prefix`, `Det`, `EGI`, `SCOUT v1` (frozen), quán quân `v2`, và tối đa `2` decisive ablations (thêm `EGI-16` chỉ để đo trực tiếp bảng latency-matching nếu cần).

---

## 4. Cổng Quyết Định `PASS / PIVOT / ABORT` & Lộ Trình Thực Thi (`15–17` Ngày)

*Quy tắc thống kê chung: paired bootstrap `20,000` lần (gộp seed trong câu/cặp trước khi resample), primary $U(m)$ ghép cùng seed, áp dụng Holm riêng cho từng họ giả thuyết đã khóa trước, lưu full float32/64 cho xác suất can thiệp, token IDs, stops, route, candidate list, lịch thực tế và RNG.*

| Rung | Ngưỡng **`PASS`** | Hành động **`PIVOT / ABORT`** |
| :--- | :--- | :--- |
| **Rung 0 — Forensic & `S5`** *(Ngày 1–3 · `0h` GPU)* | `100%` canonical round-trip (`0` unresolved collisions trên 84 khóa), tái tạo 316 dòng legacy + sửa Dream stop-IDs, `0` trùng ID/cluster ở `S5`, synthetic tests `OPB` & `Deep-2-Fixed` PASS (cả `sole root` & budget `≤256`). | Thiếu nguồn `S5` hoặc scorer chưa sạch → **chặn mở GPU confirmation**. |
| **Rung 1A — Candidate Audit** *(Ngày 4–5)* | Trên `E.late` Dev: `B − A` tăng tentative Acc `≥ +5 pp`; `C − B` tăng `≥ +0.10` distinct valid groups/table trên cả 2 model. | `B` không cải thiện → bỏ Deep completion. `C` không tăng support → bỏ fork. |
| **Rung 1B — Dev Shoot-out** *(Ngày 5–6)* | Quán quân vượt `Prefix` trên `E.late` Dev: `ΔU ≥ +0.10`, `ΔAcc ≥ −3.0 pp`, partner `≥ −3.0 pp`, `CoverageQA-Dev` giữ sàn Acc (`≥ −2.0 pp` vs `v1`), budget `≤ 256` seq evals. | `O` (`OPB-0`) gần bằng `D`/`O+G` (trong `0.03` `#Ans`, `1–2 pp` Acc) → **chọn `O`**. `D` không vượt `B`/`C` `≥ 0.05` → cắt claim tương ứng. Không arm nào đạt → **ABORT `v2`**, chuyển nhánh `4.0/5` Analysis. |
| **Rung 2A — Locked `E2` (Where)** *(Ngày 10–12)* | Trên `S5`: crossover `≥ +0.15` với lower 95% CI `> 0` ở **từng model**; `b` thắng matched-opportunity / entropy control (pooled CI `> 0`, cùng dấu 2 model). | Không vượt kiểm soát bất định → thu hẹp tuyên bố *branch-specific leverage*. |
| **Rung 2B — Locked `E3` (When)** *(Ngày 10–13)* | $C_{\text{informative}} - C_{\text{placebo}} \ge +0.04$ (lower 95% CI `> 0`) trên cả 2 Full-Canvas; Block-Diff cùng chiều intra-block và đạt tolerance bất biến cross-block & AR. | Chỉ replay interaction PASS → giữ *Selection × Visibility* (`I=+0.095/+0.093`), bỏ claim causal suffix / 3-tier spectrum. |
| **Rung 2C — Locked `E4` (`v2`)** *(Ngày 12–14)* | Trên `S5` shared openings so với `Prefix`: lower 95% CI `ΔU > 0` **và** lower 95% CI `ΔAcc > −3.0 pp` trên **cả 2 model** (bảo vệ partner cùng margin). | CI quá rộng → ghi *inconclusive*. Thất bại rõ → bỏ claim general-purpose decoder, chốt bài **`4.0/5` Mechanistic Analysis**. |
| **Rung 3 — Paper Freeze** *(Ngày 15–17)* | 100% số liệu truy vết từ raw outputs bằng 1 script, đồng tác giả tái dựng độc lập ≥1 bảng chính + 1 ô replay, 8 trang đúng khuôn, `0` rò ẩn danh. | Cấm thêm dataset, ngưỡng, model hay tuning sau khi đã mở `S5`. |

### Lịch trình thực thi điều kiện (`15–17` ngày công · **không ép mốc `04/01/2027`**)

| Giai đoạn | Công việc chính |
| :--- | :--- |
| **Ngày 1–3 (Rung 0 — CPU/3090)** | Vá `F0.1` (adjudication 84 khóa + rescore), `F0.2` (flag `native_batch8`), sửa `audit_saved_runs.py` Dream stops, `R03`, kiểm kê nguồn raw QAMPARI & kiểm tra khả thi `S5`, viết unit tests. |
| **Ngày 4–6 (Rung 1 — Dev)** | Viết adapter `OPB-0`, `OPB+Gate`, `Deep-2-Fixed` (khóa tiền tố tới `j`, dịch logits Dream), **profiling thực tế latency/lô trên B200**, chạy Rung-1 Dev Shoot-out (`CoverageQA-50` + `40–60` cặp Dev). |
| **Ngày 7–9 (Lock & Power)** | Chốt duy nhất 1 quán quân `v2` (hoặc ABORT `v2`), tính lại power bằng paired variance thật trên Dev, đóng băng manifest `S5` + `config_lock.json` (SHA-256) + danh sách giả thuyết Holm. |
| **Ngày 10–14 (Rung 2 — `2× B200`)** | Chạy đối xứng GPU 0 (`LLaDA` + `LLaDA2.0-mini` + `Llama-3.1`) / GPU 1 (`Dream` + `Qwen2.5` + `SDAR` [time-box 4h] + `Base` P1) cho `E2`, `E3`, `E4`. *(Lưu ý ước tính thận trọng: log QAMPARI cũ cho `Prefix ~10s/lô`; với 250 cặp × 3 seed × 8 arm = 12.000 lô/model ≈ ~33h/model nếu chưa tối ưu batch — luôn đo profiling trước ở Ngày 4–6!)* |
| **Ngày 15–17 (Rung 3 — Freeze)** | Chạy 1 lượt thống kê + tái xuất toàn bộ hình PDF vector, viết lại 8 trang theo [`01_CORE_INSIGHT_AND_PAPER_STORY.md`](./01_CORE_INSIGHT_AND_PAPER_STORY.md), kiểm toán độc lập & đóng gói Anonymous Artifact. |
