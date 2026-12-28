# Repo Forensic Brief (Ground Truth Verified 2026-12-28)

Tài liệu này tóm tắt sự thật mã nguồn, dữ liệu, phần cứng và nguyên nhân gốc (root cause) của các bất thường từ báo cáo phản biện [00_AREA_CHAIR_META_REVIEW.md](../../peer_review_2026-12-28/00_AREA_CHAIR_META_REVIEW.md) để cả 3 chuyên gia (Astra, Opus, Neon) thiết kế lộ trình **ACL 2027 Main Clear Accept** chính xác tuyệt đối, không suy diễn ngoài repo.

---

## 1. Mục tiêu & Điểm xuất phát
- **Bản thảo hiện tại:** *"Where Do the Other Answers Go? Tracing Answer Collapse in Masked Diffusion Language Models"* (Overleaf `6b289bc01bdca6126f524560`, kéo về `overleaf_paper/`, PDF 23 trang A4, 8 trang thân chính trước `Limitations`, `0` lỗi LaTeX).
- **Trạng thái phản biện hiện tại (`docs/peer_review_2026-12-28/`):**
  - Đồng thuận: **ARR 2.5 / 5 — Weak Reject (ACL Main), Borderline (ACL Findings), 4/10 (NeurIPS/ICML)**.
  - **Lưu ý quan trọng:** Ở lượt trước ngày 28/12/2026 lúc 03:42 UTC, Claude Opus 5.5 bị chặn quota 429 nên Biên 2 được thay bằng Gemini Carbon. **Lúc này (07:36 UTC) quota Claude & GPT trên AGY đã về 100%**, vì vậy lần chạy này có đủ cả **Astra (`gpt-6.3-astra`) + Opus (`claude-opus-5-5-high`) + Neon (`gemini-4-neon-xhigh`)**.
- **Venue mục tiêu:** **ACL 2027 Main Conference** (đặc biệt phù hợp Special Theme Track: *Homogenization and Knowledge Collapse in LLMs* hoặc Main Generation/Decoding Track; giới hạn **8 trang** nội dung chính + không giới hạn Limitations/Ethics/References/Appendix).

---

## 2. Nguyên nhân gốc (Forensic Root Causes) ĐÃ XÁC MINH TRONG CODE

1. **`Det` vs `EGI` chênh 2× latency (`11.3/12.0s` vs `5.6s`) dù cùng 512 seq evals (`tables/cost.tex:13-14`):**
   - `experiments/reach_dev/pool/lfcode/b200_arms.py:118-119`:
     ```python
     for m in (llada, ml):
         m.sample_candidates_and_rank_stats = lambda logits, full=run_first.lean, **kw: full(logits, **{**kw, 'rank_chunk_size': 1})
     ```
     Đây là bản vá tiết kiệm VRAM của card A30 (`split(2)` + `rank_chunk_size=1`), áp dụng cho `Det`, `OpenFirst` và mọi arm qua `llada_sampler`/`model_loader`. Ngược lại, `EGI` chạy qua `adapters.generate_official_baseline_batch` full batch 8 mà **không** bị micro-chunking kiểu này → tạo chênh lệch latency 2× giả tạo không phản ánh chi phí thuật toán thực trên B200.

2. **Mẫu số `Dream Base` = `94/95` trong `tables/list.tex:13`:**
   - `experiments/reach_dev/pool/lfcode/openfirst.py:32-34`:
     ```python
     if len(keep) < 2:
         self.tokens, self.kind = [], 'decided'
         return
     ```
     Khi dưới 2 non-stop token nằm trong nucleus `0.95`, `Table` kết thúc sớm với `kind='decided'` (không lập danh sách ứng viên) → giải thích vì sao `Dream Base` có `94` câu hỏi đủ điều kiện (`63/94=67.02%`, `84/94=89.36%`, khớp tuyệt đối CI `[57.4, 76.6]` và `[83.0, 94.7]`).

3. **`SRD` tất định đổi `67.37%` (`64/95`) → `65.26%` (`62/95`) (`tables/criteria.tex:21` vs `tables/main.tex:12`):**
   - `experiments/reach_dev/pool/BANG_CUOI_2026-12-26.md:95,384` xác nhận: `67.37` đến từ lượt chạy Phase C cũ của coauthor, còn `65.26` đến từ lượt chạy lại trên B200 qua `b200_arms.py` (`official_srd`). Cần đối chiếu commit/hardware/precision/prompt hash giữa 2 lượt và xác nhận mọi con số Table 1 chạy trên 1 pipeline duy nhất.

4. **Công thức toán học đóng của `Eq. (5)` (`sections/details.tex:39-44`):**
   - Đã xác minh trực tiếp trong `src/rcd_sampler.py:303-351` (`compute_rcd_exposure`), `src/rcd_sampler.py:525-595` (`_solve_uniform_k_batch`), và `experiments/reach_dev/pool/m3lf/policy.py:53-59` (`lfstart2`):
     - `B_t`: chỉ số committed stop đầu tiên (hoặc `L` nếu chưa có stop).
     - `tilde_ell_j`: `1.0` nếu vị trí `j < B_t` đã commit token thuộc `ROLE_LEX`, bằng `ell_j` (xác suất token content/lexical) nếu đang mask.
     - `D_l = max(1.0, sum_{j < B_t} tilde_ell_j)`.
     - `right_lex_i = sum_{j > i, j < B_t} tilde_ell_j` (lưu ý strict `j > i`).
     - `r_i = e_i * right_lex_i / D_l` với `i < B_t`, `0` nếu `i >= B_t`.
     - Sàn xác suất cho vị trí mở trái nhất (`a[:, 0] = c_0` hoặc `a_0`, `a[:, 1:] = 0`, `floor_mode='squared'`, `eta=0.05` từ bước `start=2`): **exact KL-projected exponential tilt** trên tập con `S` kích thước `k` giải bằng Newton–bisection trên biến đối ngẫu `zeta* >= 0`: `lw_q = d_lead + zeta* * (x - b')`, đảm bảo `P(min S = i_0) >= eta * A_star` (nơi `target = eta * A_star^2` trong `_solve_uniform_k_batch` vì `x = a_lead / A_star` và `b' = target / A_star = eta * A_star` → tức `E_q[a_lead] >= eta * A_star^2`, và vì `a_lead` chỉ dương ở vị trí trái nhất với giá trị `A_star` nên tương đương `P(i_0 in S) >= eta * A_star = 0.05 * c_0`!). **Lưu ý quan trọng:** trong `policy.py:57`, `floor_mode='squared'` nên đúng là `0.05 * c_0` (cần kiểm chứng cả `a_rows` được truyền vào `_solve_uniform_k_batch` có phải `c_0` hay `w_0`!).

5. **Lỗi CI nghi gõ nhầm `-0.31 [-0.98, 1.34]` tại `overleaf_paper/sections/appendix.tex:28`:**
   - Không tìm thấy file text chứa `0.98` hay `1.34` trong `experiments/reach_dev/pool/` (nằm ở dữ liệu per-question `merged/` bên ngoài repo công khai). Phải yêu cầu kiểm tra raw bootstrap output từ coauthor trước khi sửa.

---

## 3. Tài sản Thực nghiệm & Code Sẵn Có Trong Repo (`experiments/reach_dev/pool/`)

### Đã hoàn tất
- **`A4` (Hiệu chỉnh BGE-M3 ngưỡng `0.85` trên NoveltyBench):** `supplement_3090/outputs/noveltybench_bgem3_ari.md` (`ARI = 0.635` vs `deberta_nli_070 = 0.568`, `deberta_nb_0500 = 0.548`).
- **`A2` phần 1 (Contamination audit):** `supplement_3090/outputs/contamination_audit.md` (`newr_092 ↔ covqa_016` trùng 18/18 nhóm; `newq2_rest63` 0 trùng nguyên văn, 1 cặp mạnh `newr_023 ↔ covqa_058/069` → báo cả 63q & 62q; `shared_prefix_40` 0 trùng với `covtest`/`dev50`).
- **`B4` (`shared_prefix_40.jsonl`):** 20 câu explicit-prefix/shared-prefix + 20 câu đa từ (đã xuất hiện thành `Table 17` trong Overleaf PDF hiện tại — và bị cả 3 biên chỉ ra confound 18/19 LLaDA, 18/18 Dream là explicit prefix `"starts with..."`!).
- **Tất cả runs B200 gốc (5 seeds Instruct + Dream Base, 2 seeds LLaDA Base):** đã gộp trong `BANG_CUOI_2026-12-26.md`.

### Đã viết code, sẵn sàng chạy (`experiments/reach_dev/pool/supplement_3090/` & `lfcode/`)
| Mã | Nội dung | Trạng thái / Phụ thuộc | Ước tính RTX 3090 |
| :--- | :--- | :--- | :---: |
| **`A1`** | `table-only` offline từ danh sách ứng viên đã lưu | Code sẵn (`audit_group_a.py`) · **Cần `merged/`** | 0 GPU (CPU) |
| **`A2`** | Seed-matched `equal-hit` + loại `covqa_016` (`NEAR`) | Code sẵn (`audit_group_a.py`) · **Cần `merged/`** | 0 GPU (CPU) |
| **`A3`** | Phân tích `hot1..4`, routing `kind`, `cost['tokens']`, FN errors | Code sẵn (`audit_group_a.py`) · **Cần `merged/`** | 0 GPU (CPU) |
| **`A5`** | Blind multi-judge + 50 cặp human eval CSV | Code sẵn (`blind_judge_prep.py`, `run_llm_judge.py`) · **Cần `merged/`** | 0 GPU (API + người) |
| **`B1`** | `daedal_topp, tct_topp, tlc_topp` (+ `eoser_topp, taps_topp`) với `enforce_top_p=True` | Code sẵn (`supplement_arms.py`, `runner_3090.py`) · **Chạy được ngay** | ~2.1h (+1.5h ext) |
| **`B2a`** | **Hold-out chưa mở:** `newq2rest` (63q cuối của `newq2/newq2.jsonl`, tổng 183 dòng, seeds `909, 1010`, chạy 1 lần!) | File sẵn (`newq2/newq2.jsonl`) · **Chạy được ngay** | ~2.2h |
| **`B2b`** | **Hold-out chưa mở:** `data/short_test_30.jsonl` (30q niêm phong, seeds `909, 1010`) | File sẵn · **Chạy được ngay** | ~1.0h |
| **`B2c`** | **Hold-out chưa mở:** `newopen` (60p mở, seeds `909, 1010`; lưu ý 41p từng chạy LLaDA 1 seed chưa chấm) | **Cần `newopen.jsonl` từ coauthor** | ~6.4h |
| **`B3`** | `prior16` (`covtest`, canvas 46) & `release1` (`covtest + inftest`) — cũng có trong `lfcode/openfirst_controls_dev.py` | Code sẵn · **Chạy được ngay** | ~2.8h |
| **`C1`** | `ar_openfirst` trên `Qwen2.5-7B-Inst` (+ `Llama-3.1-8B-Inst` trên B200) | Code sẵn · **Chạy được ngay** | ~1.5h |
| **`C2a`** | `LLaDA-8B-Base` ablations (`beta0, nocheck, lead, opendet`) + tùy chọn 3 seed `606,707,808` | Code sẵn · **Chạy được ngay** | ~1.5h (+6.9h seeds) |
| **`C2b`** | `LLaDA2.0-mini` (`b=32`) transfer check | Code sẵn (3090+A4000 `device_map=auto`) | ~2.9h |
| **`C3`** | Sensitivity `always_check`, `always_open`, `shown8`, `shown16`, `most8` trên `dev50 + infdev` | Code sẵn · **Chạy được ngay** | ~3.0h |

### Những điểm CHƯA CÓ code trong `supplement_3090` (từ phản biện 28/12)
1. **Natural-Prefix Diagnostic** (không dùng mệnh đề `"starts with..."` trong prompt, cân bằng `G`, `n ≥ 25–30` mỗi nhóm, đủ 5 seeds) — *để giải quyết F1/F2 số 1*.
2. **End-to-End `ListSample` + `ListSample + stop` + `ListArgmax` + `ListSample-8`** kèm đo wall-clock latency thực trên B200/3090 (thay vì chỉ tính kỳ vọng lý thuyết `List only`).
3. **Infinity-Chat `Eq. (5)` ablation:** `EGI + Eq. (5)`, `Prefix T=0.6 + Eq. (5)`, `OpenFirst (verify forced on/off)`.
4. **Fair Wall-Clock & Token-FLOPs Pareto** sau khi gỡ `rank_chunk_size=1` micro-chunking (chạy cùng batch 8 trên B200) + so `OpenFirst 8 drafts` vs `EGI 16 drafts` / `EGI + self-check` / `Prism`-style verifier.
5. **`2×2` Step 31 vs 32 Causal Replay** (tách distribution shift ở token 1 khỏi khả năng continuation adapt).
6. **`Position × Verification` Factorial** (First vs Highest-Entropy vs Random-Eligible vs Oracle Branch × No-check vs Check).
7. **`OpenBranch` prototype** (tự động chọn vị trí mở rộng đầu tiên có entropy vượt ngưỡng khi viết trái-sang-phải, kiểm tra khả năng vượt qua ràng buộc token 1 trên natural-prefix & prompt không ép bỏ lời dẫn).
8. **Human Validation Audit** (stratified trên `b=1` diagnostic lists `G=13–18`, default accept vs exact reject, verifier false negatives kiểu `Tesla`, và subset blind judge Infinity-Chat).
9. **Recompute `R@8` trên đúng 88 câu đa đáp án (`|G| ≥ 2`) + micro-recall + `m ≥ 2` conditional matched hits + Simpson collision index** (để đóng W1/W2).
10. **Non-terse / conversational-preamble probe** (bỏ hậu tố *"Only provide [X] without explanation or punctuation"* để kiểm tra tính thực tế).

---

## 4. Phần cứng & Tài nguyên Sẵn Có
- **Server B200** (offline, xem `docs/B200_SERVER_PATHS.md`): đã có đủ **8 checkpoints** (`Dream-v0-Instruct-7B`, `Dream-v0-Base-7B`, `LLaDA-8B-Instruct`, `LLaDA-8B-Base`, `Qwen2.5-7B-Instruct`, `Qwen2.5-7B`, `Llama-3.1-8B-Instruct`, `Llama-3.1-8B`, `bge-m3`). Tốc độ nhanh hơn RTX 3090 rất nhiều (cả suite 5 seed ~37h trên 1 B200).
- **Local:** `1× RTX 3090 (24 GB)` + `1× RTX A4000 (16 GB)` (offline-friendly cho các job Qwen/Dream/LLaDA `bf16` + BGE-M3).
- **Tệp ngoài repo cần xin coauthor:** `merged/` (`cells_slim.jsonl.gz`, `sims.json`, `bang_gop.json`) và `newopen.jsonl`.
