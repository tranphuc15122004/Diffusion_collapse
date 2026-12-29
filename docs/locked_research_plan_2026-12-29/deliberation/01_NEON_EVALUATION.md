# ĐÁNH GIÁ KỸ THUẬT & PHÁN QUYẾT KHOA HỌC — GEMINI NEON (XHIGH)
**Trạng thái kiểm chứng trực tiếp trên đĩa (`/home/tuantb/diffusion_collapse`, 29/12/2026) · Vai trò: Senior ACL Area Chair & Research Co-Lead**

---

## 1. Chẩn đoán xung đột giữa Bản 28/12 (`acl_45_upgrade_plan`) và Bản Codex CLI 29/12 (`acl2027_theme_review`)

Cả hai bản đều có đóng góp cốt lõi mạnh nhưng **đều chứa sai lầm kỹ thuật hoặc độ lệch so với thực tế mã nguồn/dữ liệu trên đĩa**:

### A. Bản 28/12 (`docs/acl_45_upgrade_plan_2026-12-28/`)
- **Đúng ở đâu:**
  1. **Định vị chiến lược sắc bén trước `REFT` (`arXiv:2605.28295`, Kim & No), `EGI` (`arXiv:2609.34509`, Jeon & No), và `FFS` (`arXiv:2610.24795`, Che et al.):** nhận diện đúng rủi ro "Albert No overlap" và xác định **phổ 3 tầng kiến trúc** (*Full-Canvas MDLM → Block-Diffusion intra-block vs. cross-block → Causal AR = 0*) cho cơ chế **Bidirectional Late-Context Backward Suppression** là lá chắn độc quyền MDLM mạnh nhất để đẩy bài từ `3.5` lên `4.5/5`.
  2. **Bắt đúng các lỗi pháp y cốt tử (`F0.1`, `F0.2`, `F0.8`)** mà Codex CLI 29/12 chưa audit:
     - **`F0.1` xác minh khớp tuyệt đối trên đĩa:** chạy `src/metrics/knowledge.py:128-155` trên `data/frozen/coverageqa.jsonl` cho **`149/4,908` alias ánh xạ sai trên `58/145` câu**, riêng tập `test_unseen` (`configs/split_manifest.json`) là **`106/3,150` alias trên `40/95` câu**.
     - **`F0.2` xác minh khớp ở 3 tầng mã nguồn VÀ lộ rõ trong PDF hiện tại:** `rank_chunk_size=1` bị ép ở `experiments/reach_dev/pool/lfcode/b200_arms.py:120-121`, `src/llada_sampler.py:640`, `src/model_loader.py:611`. Hệ quả in thẳng ở `overleaf_paper/tables/cost.tex:11-19`: cùng `256`/`512` sequence evaluations, `Det` chậm **`3.5s / 3.9s`** (closed) và **`11.3s / 12.0s`** (open), gấp **`2.0–2.9×`** `TLC` (`1.8s / 1.7s` và `4.1s / 4.1s`) và chậm hơn hẳn `EGI` (`2.3s / 2.4s` và `5.6s / 5.6s`).
     - **`F0.8` còn sót trong Overleaf 29/12:** `overleaf_paper/tables/data.tex:30` có link `huggingface.co/datasets/momo4382/QAMPARI`; `overleaf_paper/refs.bib` có 5 mục `To appear`; `sections/related.tex:10` mới dành 1 cụm từ cho `REFT`.
- **Sai / Lạc hậu / Over-engineered ở đâu:**
  1. **Lạc hậu so với bản Overleaf 29/12 (`overleaf_paper/`):** Bản 28/12 vẫn nhắc tiêu đề cũ, tập `86` câu QAMPARI, lỗi `1.37s` và ghost baselines `M3`/`LFstart2` vốn đã được chỉnh/rút tên khỏi Overleaf 29/12 (chỉ còn sót "ten-test planned family" ở `sections/app_details.tex:25`). Thực tế Overleaf 29/12 đã có 201 cặp QAMPARI có đoạn dẫn, 4-cell common-schedule replay, 5 diffusion checkpoints + 2 AR twins.
  2. **Giả định cốt lõi của `UPGRADE-PROBE` (`pilot_trie` đạt `≥60%` khớp `b`) bị dữ liệu thật đánh gãy:** Kiểm định trực tiếp trên `ket_qua_1card.tar.gz` (`E.late`, 201 cặp):
     - `first_pos` (đúng luật trie của `UPGRADE-PROBE`): exact `b` chỉ đạt **`18.66%` (LLaDA) / `20.40%` (Dream)**, `|b̂−b| ≤ 1` chỉ đạt **`35.07%` / `32.59%`** (abstain `10.70% / 12.94%`).
     - Lấy vị trí modal như `audit_saved_runs.py` cũng chỉ đạt **`24.13%` / `26.12%`** exact (`41.54% / 37.31%` `±1`).
     - Ngoài ra `Prefix T=0.6` (`lead`) trên CoverageQA chỉ đạt `1.44 / 1.61` `#Ans` — thua xa `EGI` (`1.80 / 1.84`) và `SCOUT v1` (`1.87 / 2.27`).
  3. **Phình phạm vi (Scope Bloat):** đòi dựng cùng lúc 3 tập dữ liệu mới (`#3`, `#4`, `#5b` DAG chưa có 1 dòng mã) trên ma trận 10 model.

### B. Bản Codex CLI 29/12 (`docs/acl2027_theme_review_2026-12-29/`)
- **Đúng ở đâu:**
  1. **Chất lượng kiểm toán thống kê và phân tích hậu nghiệm xuất sắc (`posthoc.csv`, `REVIEW_VI.md`):**
     - **Tương tác siêu cộng Selection × Visibility (`T.matched4.interaction`):** `I = +0.0949 [0.0343, 0.1630]` (LLaDA) và `+0.0927 [0.0338, 0.1568]` (Dream) trên `U(m)`; `+0.253 / +0.311` raw `#Ans`; `+6.78 [2.30, 11.18] pp` Acc Dream.
     - **Direct Collision `C = 2 - U(2)` trên giao đủ điều kiện (`n ≥ 2`):** `SCOUT vs Det` giảm trùng **`-31.92 [-39.65, -24.10] pp` / `-33.50 [-40.10, -27.08] pp`** (60/59 câu), vẫn giữ **`-30.03 / -34.98 pp`** khi bỏ 48 câu quốc gia (47 câu còn lại); `SCOUT vs β=0` tăng trùng **`+23.31 [17.82, 29.24] pp` / `+15.57 [9.07, 22.09] pp`** để đổi lấy `+14.82 / +18.29 pp` Acc.
     - **Representation Bottleneck `L(h)`:** `L(1)` từ `0.004 / 0.008` (CoverageQA) và `0.040 / 0.097` (`E.early`) vọt lên **`0.266 / 0.396`** (`E.late` Prefix) và **`0.617 / 0.905`** (`hot_j`).
     - **Opportunity-controlled QAMPARI (`94/96` câu):** `b` vẫn thắng token `1` **`+0.292 / +0.385`**.
  2. Chỉ ra chính xác `R03` ở `tables/steps.tex` và chứng minh qua `allocation_probe.csv` rằng tối ưu lại phân bổ trên bảng 1-per-root gần đụng trần (`+0.043 / +0.149` `#Ans`, mất `-1.07 / -0.39 pp` Acc).
- **Sai / Thiếu / Điểm mù ở đâu:**
  1. **Bỏ qua lỗi pháp y nền (`F0.1`, `F0.2`, `F0.8`):** `COV.*` trong `posthoc.csv` đọc nhóm đã chấm nhiễm `F0.1`.
  2. **Lỗi trong `audit_saved_runs.py:160`:** `pilot_position()` hardcode `stops = {126081, 126348}` của LLaDA cho cả Dream (Dream dùng `{151643, 151645}`, xuất hiện trong 6 token đầu của `3,569/6,432 = 55.5%` draft `E.lead` Dream; sửa xong giảm Dream `pilot_exact` `27.11% → 26.12%`, `pm1` `41.04% → 37.31%`, `abstain` `10.20% → 12.94%`).
  3. **Thiếu chiều sâu kiến trúc 3 tầng** (*Full-Canvas / Block-Diffusion / AR*) cho *Backward Suppression*.
  4. **`branch_core.py` (`Deep-2`) có 6 điểm chết thiết kế** và chưa chẩn đoán nguyên nhân *Verbose-Wrapper Amplification* của `LLaDA v1`.

---

## 2. Câu chuyện Insight cuối cùng cần chốt (Story Architecture cho 8 trang ACL Main)

Chốt một câu chuyện thống nhất cho Theme Track (*Homogenization and Knowledge Collapse in LLMs*), giữ tựa ***Lost at the Branch Point: Tracing and Reducing Answer Collapse in Diffusion Language Models***, tách rạch ròi **inference-time answer collapse** khỏi *parametric knowledge collapse*:
- **Trụ A — *Where*:** Latent Branch-Point Alignment (`b`) + kiểm soát opportunity/entropy + Representation Bottleneck `L(h)`.
- **Trụ B — *When*:** Tương tác siêu cộng Selection × Visibility (`I = +0.095 / +0.093`) + **Bidirectional Late-Context Backward Suppression** trên **phổ 3 tầng kiến trúc** (*Full-Canvas MDLM → Block-Diffusion intra vs cross-block → Causal AR = 0*).
- **Trụ C — *Selection vs. Homogenization*:** Direct Collision `C = 2 - U(2)`, đánh đổi *Verification Accuracy vs. Homogenization* (`+23.31 / +15.57 pp` trùng lặp), `List-only ≈ Full`, và *Verbose-Wrapper Amplification*.
- **Định vị trước `REFT`, `EGI`, `FFS`:** tách rõ vị trí phân kỳ tự nhiên biến thiên + nén ngược 2 chiều đặc thù MDLM.

---

## 3. Phán quyết thiết kế Thuật toán `v2`

### Phát hiện gốc từ dữ liệu thật (`ket_qua_1card.tar.gz`) — *Verbose-Wrapper Amplification*
| Nhóm QAMPARI | `kind` (số lô / tỷ lệ) | SCOUT `Acc` | Det `Acc` | Prefix `Acc` | SCOUT `#Ans` vs Prefix | Phân bố hậu nghiệm `closed` (`prior → post_w`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **LLaDA `E.early (b=1)`** | `closed` (`253` / `62.9%`) | **27.22%** | 35.18% | 36.22% | `0.73` vs `0.77` | `top-1: 56.0% → 26.3%`; **`rank≥5: 11.5% → 40.2%`**; **`≥5 từ: 26.7%`** |
| **LLaDA `E.early (b=1)`** | `open` (`144` / `35.8%`) | **12.76%** | 18.40% | 16.32% | `0.66` vs `0.47` | Bỏ chấm (`T=4, β=0`) do 2-pass không dừng trong 12 token |
| **LLaDA `E.late (b>1)`** | `closed` (`259` / `64.4%`) | **19.50%** | 33.16% | **46.28%** | **`0.47` vs `1.12`** | `top-1: 60.5% → 18.7%`; **`rank≥5: 9.8% → 48.5%`**; **`≥5 từ: 38.8%`** |
| **LLaDA `E.late (b>1)`** | `open` (`133` / `33.1%`) | **19.92%** | 30.55% | 36.75% | **`0.82` vs `0.80`** | Không chấm cao hơn cả `Acc` lẫn gần gấp đôi `#Ans` so với `closed`! |
| **Dream `E.early (b=1)`** | `closed` (`345` / `85.8%`) | 42.32% | 32.28% | 47.50% | `1.13` vs `1.14` | `top-1: 53.0% → 28.6%`; `rank≥5: 10.5% → 34.4%`; `≥5 từ: 18.9%` |
| **Dream `E.late (b>1)`** | `closed` (`324` / `80.6%`) | **34.99%** | 46.57% | **60.69%** | `0.90` vs `1.40` | `top-1: 63.7% → 29.8%`; `rank≥5: 7.0% → 29.4%`; `≥5 từ: 11.1%` |

Mẫu kiểm chứng thật (`12600__wikidata_simple__train`, LLaDA `b=1`, `closed`): ứng viên đúng `'Hajjiabad'` (`p=0.590`) nhận `odds = +0.972`, nhưng câu tóm tắt dài ở đuôi (`p=0.038/0.019/0.016`: `'All mentioned villages are located in Mir Shams ol Din Rural'`) nhận `odds = +1.715/+1.643/+1.756` → `p^{1/4}·exp(2.5 s)` đè `'Hajjiabad'` từ `59.0%` xuống `5.8%` → **`0/8` đúng**!

### 6 điểm chết của `branch_core.py`
1. `build()` chỉ expand `i < 2` trong khi `6/8` gốc còn lại dùng 2-pass lỗi (`len==12`), làm sai lệch `ready()` và tạo bias cực nặng khi chấm.
2. Giữ `exp(2.5 s)` không chặn (`+23.3/+15.6 pp` collision & verbose-wrapper amplification).
3. `merit = reach**2 * 2*a*c` suy giảm hàm mũ theo độ sâu, bỏ sót $b \in \{4,5,6\}$.
4. Cắt cứng `h=2` lá vẫn mất `0.229 / 0.348` (`cap2_loss`) trên `E.late.hot_j`.
5. `22` serial forward calls `batch=1` chậm thực tế hơn cả `v1` (`4.1s/4.0s`) trên B200.
6. `route()` trả thẳng về `v1` trên CoverageQA, không giải quyết nghịch lý `list-only ≈ full`.

### Kiến trúc `v2` đề xuất thi đấu ở Rung 1 Dev Shoot-out
- **Ứng viên #1: `OPB` (*Online Prefix-First Branch Exploration*, `0` extra NFE)** — giải mã trái-sang-phải trong cửa sổ tiền tố (chặn `j > i` và `<EOS>`), phát hiện nhánh trực tuyến tại vị trí đầu tiên có `≥2` non-stop tokens trong nucleus 0.95 & $H \ge \tau_H$, áp **Tail-Guarded Broadening** ($p_v \ge \rho \cdot p_{\max}$, $\rho=0.05$, $k_b \le 8$) đúng 1 lần tại $\hat{b}_{\text{online}}$, rồi trả về confidence order.
- **Ứng viên #2: `OPB + Bounded-Gate`** — thêm cổng có chặn $\epsilon + (1-\epsilon)\sigma((s_v-\tau)/T_{\text{cal}})$ ($\epsilon=0.10$) chỉ khi `OPB-0` tụt Acc trên CoverageQA-Dev.
- **Ứng viên #3: `Deep-2-Fixed` (`B/C/D`)** — vá `branch_core.py` (expand theo batch cho cả 8 gốc, đổi `merit = reach * H`, thay `exp(2.5 s)` bằng Bounded Gate, giữ thang ablation `B → C → D`).

---

## 4–6. Tóm tắt `#0`, Phạm vi tối giản & Cổng quyết định
- **8 mục `#0` bắt buộc:** `F0.1` (`knowledge.py` + rescore), `F0.2` (`rank_chunk_size` + `native_batch8`), sửa `audit_saved_runs.py:160` stop IDs của Dream, `F0.8` vệ sinh trích dẫn/ẩn danh, `F0.4` dọn Holm 10-vs-8, `R03` bảng 3, `F0.5/F0.6` đồng bộ `top-p=0.95` + minh bạch số âm, `S5` tách tập xác nhận độc lập khỏi `201` cặp & `95` CoverageQA.
- **Phạm vi tối giản:** Rút `Infinity-Chat` thành Boundary Condition (`IC-C`, `0h` GPU); **cắt `#5b` Symbolic DAG** khỏi lộ trình 4.0; chỉ dựng thêm **`QAMPARI-Dev` (60 cặp) + `QAMPARI-Confirm` (150 cặp)**; chạy 6 model Core P0 (`LLaDA`, `Dream`, `LLaDA2.0-mini`, `Llama-3.1`, `Qwen2.5` + `Base` lịch sử) + `SDAR` P1 (time-box 4h).
- **Lịch trình:** khuyến nghị rời khỏi mốc `04/01/2027` sang chu kỳ kế tiếp (9–12 ngày công, `~35–50h` `2× B200`) để chạy sạch Rung 0 → Rung 3; nếu `v2` trượt cổng Rung 1/2, kích hoạt ngay phương án **Chốt bài `4.0/5` *Mechanistic & Diagnostic Analysis*** với 4 đóng góp bất khả xâm phạm (Crossover có kiểm soát, 3-tier Backward Suppression + Selection × Visibility, Direct Collision & Trade-off, và giải phẫu 3 rào cản `L(1)` / 2-pass / Verbose-Wrapper).
