# 01 — Experimental Execution Blueprint (Engineer-Ready Cards)

> Tài liệu này hợp nhất toàn bộ suite đã có mã trong `experiments/reach_dev/pool/supplement_3090/` (`A1–A5`, `B1–B4`, `C1–C3`) với **toàn bộ thí nghiệm mới bắt buộc** để đạt **ACL 2027 Main Clear Accept**.  
> **Quy ước provenance:**  
> - `[READY]` = script/dữ liệu đã có trong repo.  
> - `[FIX FIRST]` = script đã có nhưng **chứa bug đã xác minh** — cấm chạy trước khi sửa.  
> - `[NEW — cần viết mới]` = chưa có mã trong repo, phải cài đặt mới theo đúng spec bên dưới.

---

## 0. Danh sách Sửa Bug Bắt Buộc Trước Khi Chạy (`[FIX FIRST]`)

| # | Tệp & Dòng | Bug Đã Xác Minh | Cách Sửa Tối Thiểu & Kiểm Tra |
| :---: | :--- | :--- | :--- |
| **B-1** | [`audit_group_a.py:34`](../../experiments/reach_dev/pool/supplement_3090/audit_group_a.py#L34) | `NEAR_IDS = {"covqa_016", "covqa_018", "covqa_019"}` — sai hoàn toàn | Đổi thành `NEAR_IDS = {"covqa_016", "covqa_057", "covqa_128"}` theo đúng `contamination_audit.md`. |
| **B-2** | [`audit_group_a.py:496-501`](../../experiments/reach_dev/pool/supplement_3090/audit_group_a.py#L496-L501) | Fallback `row0 = qrows[0]` (chỉ kiểm tra seed đầu để xem `decided` rồi thay `tbl` bằng trung bình `qrows`) | Xử lý **từng `(qid, seed)` độc lập**, sau đó mới gộp trung bình theo câu hỏi; in rõ tỷ lệ decided theo seed. |
| **B-3** | [`supplement_arms.py:362`](../../experiments/reach_dev/pool/supplement_3090/supplement_arms.py#L362) | `ar_openfirst` gọi single-row loop với `use_cache=False` (thổi phồng latency AR giả tạo) | Tách **timing mode** bật KV-cache + batching hợp lý (hoặc đo và báo riêng `cached` vs `uncached`). |
| **B-4** | [`supplement_arms.py:598`](../../experiments/reach_dev/pool/supplement_3090/supplement_arms.py#L598) | `llada2_openfirst` ghi cứng `saved_rows=0` | Ghi đúng `saved_rows` thực tính từ số bước tiết kiệm `8 * less` (hoặc đánh dấu `N/A` nếu không áp dụng). |
| **B-5** | [`report_supplement.py:109`](../../experiments/reach_dev/pool/supplement_3090/report_supplement.py#L109) | Silent Cartesian fallback khi tập `common` seeds rỗng | Raises lỗi rõ ràng hoặc ghi `NA (no common seeds)` + log warning thay vì silently đổi sang Cartesian diff! |
| **B-6** | [`runner_3090.py:237-259`](../../experiments/reach_dev/pool/supplement_3090/runner_3090.py#L237-L259) | Tự động `skip_missing=True` và bỏ qua model thiếu checkpoint mà vẫn kết thúc `exit 0` | Thêm cờ `--strict` trả exit code khác 0 khi thiếu model/cell bắt buộc; luôn kiểm đếm `completed/expected` sau mỗi stage. |
| **B-7** | [`blind_judge_prep.py:112`](../../experiments/reach_dev/pool/supplement_3090/blind_judge_prep.py#L112) | Gán `blind_id = f"b_{len(key_map):04d}"` theo vòng lặp `(model, prompt, arm)` (dù có shuffle `llm_tasks` trước khi ghi JSONL, ID vẫn mã hóa thứ tự tạo) | Sinh `blind_id` bằng `uuid` hoặc hash salted/random permutation **sau khi** shuffle toàn danh sách. |
| **B-8** | [`b200_arms.py:120-121`](../../experiments/reach_dev/pool/lfcode/b200_arms.py#L120-L121), [`llada_sampler.py:640`](../../src/llada_sampler.py#L640), [`model_loader.py:611`](../../src/model_loader.py#L611) | Ba tầng tự ép `rank_chunk_size=1` (+ `split(2)`) khi `bsz>1 && max_new_tokens>=64` | **Giữ nguyên bản gốc để đối chứng legacy**, và thêm cờ cấu hình tường minh `--rank-chunk-mode {legacy_chunk1, auto_chunk_off, native_batch8}` cho benchmark Pareto (E-NEW-4). Không vá đè làm mất tính tái lập số cũ! |

---

## 1. Suite Có Sẵn Trong Repo (`supplement_3090` — `A1–A5`, `B1–B3`, `C1–C3`)

*Ước tính RTX 3090 dưới đây đối chiếu từ `plan_3090 --dry-run` (`26.54h` chưa gồm `newopen`) + `6.40h` `B2c` ≈ `32.94h` tổng trên 1× RTX 3090.*

| Card | Trạng thái | Dữ liệu / Arms / Seeds | Lệnh Thực Thi (Chuẩn) | Chi phí 3090 | Phụ thuộc | Go / Pivot / Stop |
| :--- | :---: | :--- | :--- | :---: | :--- | :--- |
| **`A1–A3`** | `[FIX FIRST]` (B-1, B-2) | Offline audit trên `merged/`: `table-only`, seed-matched `equal-hit`, loại `covqa_016/NEAR`, `hot1..4`, `cost['tokens']`, FN | `python3 -m experiments.reach_dev.pool.supplement_3090.audit_group_a merged_audit --merged "$MERGED_DIR" --out "$OUT_DIR"` | `0 GPU` (CPU) | **Chờ `merged/` từ coauthor** | **Go:** 100% số khớp bảng cũ hoặc tìm ra sai lệch rõ để báo. |
| **`A4`** | ✅ DONE | BGE-M3 `0.85` trên NoveltyBench (`ARI=0.635` > DeBERTa `0.568 / 0.548`) | Đã lưu `supplement_3090/outputs/noveltybench_bgem3_ari.md` | `0 GPU` | Không | Đưa thẳng vào Methods/Appendix; ghim revision `5617a9f6...`. |
| **`A5`** | `[FIX FIRST]` (B-7) | Blind LLM multi-judge + `50` cặp người chấm trên `Infinity-Chat` | `python3 -m experiments.reach_dev.pool.supplement_3090.blind_judge_prep prepare --merged "$MERGED_DIR" --out "$OUT_DIR/blind_eval" --seed 42 --n-human 50` | `0 GPU` (API + người) | **Chờ `merged/`** | **Go:** ≥2 LLM judges + ≥2 người chấm tính Cohen's $\kappa$. |
| **`B1`** | `[READY]` | `daedal_topp, tct_topp, tlc_topp` (+ ext: `eoser_topp, taps_topp`) với `enforce_top_p=True` | `bash experiments/reach_dev/pool/supplement_3090/run_3090.sh b1` *(xác nhận flags với `plan_3090 --dry-run`)* | `~2.1h` (`+1.5h` ext) | Không | **Go:** báo đủ bảng matched `top-p` cạnh bản gốc. |
| **`B2a`** | `[READY]` *(cẩn trọng split!)* | **`newq2rest63`**, sort **`sha256(id)[120:]`** (KHÔNG lấy 63 dòng cuối vật lý!), seeds `909, 1010` — **chạy đúng 1 lần!** | `python3 -m experiments.reach_dev.pool.supplement_3090.runner_3090 --stages b2a --strict` | `~2.2h` | **Khóa manifest & canonical scorer trước!** | **Go/Report:** báo cả `63` (primary), `62` (bỏ `newr_023`), `54` (bỏ cả 9 ID overlap). |
| **`B2b`** | `[READY]` | **`data/short_test_30.jsonl`** (`30` câu niêm phong), seeds `909, 1010` — **chạy đúng 1 lần!** | `... --stages b2b --strict` | `~1.0h` | Khóa manifest | Guardrail Dream compliance & short QA. |
| **`B2c`** | `[READY]` *(chờ file)* | `newopen` (`60` prompt mở, seeds `909, 1010`). **Cảnh báo:** `pool/README.md` nêu `41/60` từng chạy 1 seed LLaDA → **kiểm tra provenance trước khi gắn nhãn "untouched"!** | `... --stages b2c --strict` *(set path `NEWOPEN_FILE`)* | `~6.4h` | **Chờ `newopen.jsonl` + log 41 prompt** | Nếu thiếu log: tách báo `19` sạch và `41` có lịch sử. |
| **`B3`** | `[READY]` | `prior16` (`covtest`, canvas 46) & `release1` (`covtest + inftest`) | `... --stages b3 --strict` | `~2.8h` | Không | Cô lập vai trò `prior16` vs `release1` trong `OpenFirst`. |
| **`C1`** | `[FIX FIRST]` (B-3) | `ar_openfirst` trên `Qwen2.5-7B-Inst` (+ `Llama-3.1-8B-Inst` trên B200) | `... --stages c1 --strict` | `~1.5h` | Fix KV-cache timing | Đo cả `Acc/#Ans/R@8` lẫn cost **có cache**. |
| **`C2a`** | `[READY]` | `LLaDA-8B-Base` ablations (`beta0, nocheck, lead, opendet`) (+ tùy chọn +3 seeds `606,707,808`) | `... --stages c2a --strict` | `~1.5h` (`+6.9h` seeds) | Không | Ưu tiên ablation trước; 3 seeds dời D9–D14 nếu chật. |
| **`C2b`** | `[FIX FIRST]` (B-4) | `inclusionAI/LLaDA2.0-mini` (`b=32` block diffusion transfer), 2 GPU gộp `0,1` (`40 GB`) | `... --stages c2b --gen-gpu 0 --embed-gpu 1 --strict` | `~2.9h` | Fix `saved_rows` | Xác nhận chuyển giao trên kiến trúc block diffusion. |
| **`C3`** | `[READY]` | Sensitivity `always_check, always_open, shown8, shown16, most8` trên `dev50 + infdev` | `... --stages c3 --strict` | `~3.0h` | Không | Chạy sau khi hoàn tất P0 (D5 / Plan A). |

> [!WARNING]
> **Nguyên tắc Hold-out:** `B2a`, `B2b`, `B2c` và `F80` chỉ được **chạy và mở điểm đúng 1 lần** sau khi [`04_REBUTTAL_AND_PREREG_PLAYBOOK.md`](./04_REBUTTAL_AND_PREREG_PLAYBOOK.md) (Amendment v2.1) đã khóa SHA-256. Không dùng kết quả hold-out để chỉnh `T=4`, `β=2.5`, hay `shown=16`.

---

## 2. Experiment Cards Mới Bắt Buộc Cho ACL 2027 Main (`[NEW — cần viết mới]`)

*Ước tính giờ B200 dưới đây là khoảng dự báo (`Astra/Sol`: tổng Plan A `45–85h` B200). **Bắt buộc** chạy Card **E-PILOT** trước ở D1 để đo throughput thực tế trên B200 rồi mới khóa số lượng câu/seed.*

### **E-PILOT** — B200 Throughput Calibration (`[NEW — cần viết mới]`, **P0**, D1)
- **Mục đích:** Đo giây/cell thực tế cho `Dream-7B`, `LLaDA-8B`, `Llama-3.1-8B-Inst` ở 3 chế độ `legacy_chunk1`, `auto_chunk_off`, `native_batch8` trên `CD50` (`L=64`) + `ID30` (`L=128`).
- **Ngân sách:** `~0.5–1.0h` B200.
- **Gate:** Chốt xem D2–D5 đủ giờ cho `N120` hay `N90` hay fallback `N60`.

### **E-SCORE** — Canonical CoverageQA Scorer & Alias Adjudication (`[NEW — cần viết mới]`, **P0**, D1)
- **Mục đích:** Đóng lỗi **F-N1** (`106/3,150` alias không tự ánh xạ đúng, `54` nhóm 0 self-map, `45` nhóm bị che sau / `84` alias trùng trên `32` câu).
- **Thiết kế:**
  1. Xuất bảng CSV toàn bộ `106` alias lỗi + các cặp nhóm trùng (`covqa_003`, `018`, `054`, `057`, `128`, ...).
  2. **2 người độc lập** phân xử: gộp nhóm đồng nghĩa thật vs giữ riêng & đặt longest-match / disambiguation rule (không đè substring ngắn kiểu `Guinea` lên `Equatorial Guinea`).
  3. Viết `match_coverageqa_group_canonical()` với **unit test bắt buộc: 100% alias của 100% nhóm phải tự round-trip về đúng nhóm gốc** (hoặc nhóm canonical duy nhất sau gộp).
  4. Recompute toàn bộ `#Ans`, `R_macro@8`, `R_macro,2@8`, `R_micro,2@8`, `U(m)`, `ΔU_{≥2}`, `Ĉ`, và `b(q)` trên `test_unseen` + `newq2rest63/62/54`.
- **Chi phí:** `0 GPU` (CPU + 2–3h người phân xử).
- **Go/Pivot:** In bảng so sánh **Legacy vs Canonical** trong Appendix; **nếu chênh lệch lớn làm đảo chiều bất kỳ p_Holm chính nào**, phải cập nhật headline theo số Canonical.

### **E-LIST** — End-to-End `ListSample` (`OpenFirst-Fast`) & `K`-Scaling (`[NEW — cần viết mới]`, **P0**, D2)
- **Mục đích:** Chuyển phản chứng `ListSample` thành bằng chứng chính **First-Token Sufficiency** với wall-clock đo thật (không dùng expectation offline `Table-only`).
- **Biến thể:**
  1. `ListSample` (`K=8`, `T=4, β=2.5`, không chạy decode canvas 2N — chỉ hoàn thành danh sách 2-pass + verify).
  2. `ListSample + stop` (chỉ thêm điều kiện immediate-stop từ 1 forward pass).
  3. `ListArgmax` (lấy top-1 sau verify — dùng cho bài toán **`K=1`**!).
  4. `ListSample-16` (`K=16`, kiểm tra scaling lợi ích gần như miễn phí!).
  5. So với `OpenFirst-Full` (`K=8`), `Det-8`, `EGI-8`, `EGI-16`.
- **Dữ liệu:** `covtest` (`95`), `newq2rest63` (`63/62/54`), `short_test_30` (`30`), 5 seeds (hoặc 2 seeds cho hold-out theo `PREREG_HOLDOUT`).
- **Metrics:** `Acc`, `#Ans`, `R_macro,2@8`, `R_micro,2@8`, `ΔU_{≥2}`, wall-clock p50/p95, `forward_rows`, `tokens`.
- **Chi phí:** `~4–6h` B200.
- **Go/Pivot:** Nếu `ListSample` giữ ≥95% `#Ans` & `Acc` của `OpenFirst-Full` với latency thấp hơn đáng kể → đẩy **`OpenFirst-Fast`** làm closed-QA decoder chính!

### **E-PARETO** — Fair B200 Wall-Clock, FLOPs & `EGI-16` / `Prism-style` (`[NEW — cần viết mới]`, **P0**, D2)
- **Mục đích:** Chấm dứt bất công latency `11.3/12.0s` vs `5.6s` (F-N2).
- **Thiết kế:**
  - Chạy trên **1 card B200 cô lập**, `bf16`, warm-up bỏ qua, báo `p50/p95` latency + paired speed ratio + `seq_evals` + `input/output tokens` + estimated FLOPs + peak VRAM / OOM.
  - **3 chế độ chunking đo tách biệt:** `legacy_chunk1` (tái lập bảng cũ), `auto_chunk_off` (tắt auto `rank_chunk_size=1` ở `llada_sampler`/`model_loader`), và `native_batch8` (gỡ luôn `b200_arms.py:120-121` cho full batch 8).
  - **Baselines đối chứng ngang ngân sách (compute-matched):**
    - `EGI-8`, `EGI-16` (16 drafts EGI — kiểm tra xem cùng thời gian `OpenFirst` có thắng không!).
    - `EGI + self-check` (dùng đúng 3 verification prompt của `OpenFirst` để rerank/weight EGI — **cô lập giá trị của verifier**!).
    - `Prism`-style / self-verification baseline (ghi rõ là *local adaptation*, KHÔNG gọi là official nếu không chạy đúng repo gốc).
  - **2 hàng dữ liệu:** closed (`covtest` / `dev50`, `L=64`) & open (`inftest` / `infdev`, `L=128`).
- **Chi phí:** `~6–10h` B200.
- **Go/Pivot:** Nếu `OpenFirst` chậm hơn `EGI-8` thực chất → **gỡ bỏ mọi speed headline**, chuyển trọng tâm sang Pareto frontier (`OpenFirst-Fast` trên closed-QA vs `EGI-16` / `OpenFirst` trên open-ended).

### **E-NAT** — Natural-Prefix Diagnostic (`N90`/`N120`, fallback `N60`) (`[NEW — cần viết mới]`, **P0**, D3)
- **Mục đích:** Triệt tiêu hoàn toàn confound *"starts with..."* (`Table 17` cũ: 18/19 LLaDA, 18/18 Dream là explicit prefix) và lỗi `TAIL` mismatch (`verdict.py:11`).
- **Thiết kế bộ dữ liệu chuẩn (khóa SHA-256 TRƯỚC khi sinh):**
  - **Cấu trúc mục tiêu:** **`N90`** (`b=1`: 30, `b=2`: 30, `b=3–4`: 30) — mở rộng lên **`N120`** (`b=1,2,3,4` × 30) nếu **E-PILOT** cho thấy dư giờ B200; **fallback tối thiểu `N60`** (`b=1`: 30, `b=2`: 30).
  - **Quy tắc xây dựng cứng:**
    1. **0 câu** chứa wording kiểu `"starts with"`, `"begins with"`, `"letter"`, `"prefix"`, hay ràng buộc ký tự đầu nhân tạo.
    2. **Strip & thống nhất `TAIL`** bằng regex duy nhất (không để 19/20 câu `b=1` lệch đuôi với `b≥2`).
    3. **Cân bằng tầng (stratification / matched triplets):** mỗi strata `b` được ghép cân bằng theo `G` (số nhóm đáp án hợp lệ), độ dài token câu trả lời (`subword length` trên cả Dream & LLaDA tokenizer!), và domain (địa lý, lịch sử, khoa học, danh mục).
    4. **Audit trùng lặp** với `covtest`, `dev50`, `newq2_dev120` (Jaccard câu hỏi + alias = 0 overlap cao).
    5. **Độ lớn mẫu / power:** với `n=30/strata` và chênh lệch `Δ#Ans ≈ 0.35–0.50`, cặp đối chiếu `C_2 - C_1` có power `>80%` ở $\alpha=0.05$ hai phía (kiểm chứng SD trên `dev` sau khi thiết kế; nếu SD cao, ghi rõ giới hạn power).
- **Contrasts:** `Det` vs `OpenFirst` vs `LFstart2` (order-only) vs `EGI` → **`C_2 - C_1` Difference-in-Differences (DiD)** giữa `b=1` và `b≥2`, báo kèm adjusted regression kiểm soát `log G`, `tokenizer len`, `domain`.
- **Models & Seeds:** `LLaDA-8B-Instruct` & `Dream-7B-Instruct`, `5` seeds (`42..`).
- **Chi phí:** `~8–14h` B200 (tùy `N60/N90/N120`).
- **Go/Pivot:** Nếu `C_2 - C_1` âm có ý nghĩa thống kê trên `N90`/`N120` (sau canonical scorer) → **Chìa khóa vàng Clear Accept!** Nếu `≈ 0` → kích hoạt Pivot ở `00_MASTER §5` (rút lại claim natural branch-point).

### **E-REPLAY** — `2×2` Step 31 vs 32 Causal Replay (`[NEW — cần viết mới]`, **P0**, D3)
- **Mục đích:** Tách biệt hai nguyên nhân gây cú nhảy Step 31/32 trên `Dream`/`LLaDA`: *(i)* distribution shift ở token 1 vs *(ii)* khả năng continuation thích ứng theo token 1.
- **Thiết kế `2×2`:**  
  `{Token 1 từ Step 31, Token 1 từ Step 32}` × `{Continuation schedule Step 31, Continuation schedule Step 32}`.
  *(Kèm kiểm tra mã nguồn `when28..31` từ coauthor nếu có để đảm bảo khôi phục đúng protocol cũ!)*
- **Models:** `LLaDA-8B-Instruct` + `Dream-7B-Instruct` trên subset chuẩn của `covtest` (5 seeds) + `N90`.
- **Chi phí:** `~4–6h` B200.

### **E-INF** — `Infinity-Chat` `Eq. (5)` Factorial & SVP Decomposition (`[NEW — cần viết mới]`, **P0**, D4)
- **Mục đích:** Cô lập phần gain trên văn bản mở đến từ `Eq. (5)` (tránh sụp `<eos>`) vs từ `OpenFirst` (`T=4` + `β=2.5` verify).
- **Thiết kế `2×2+1`:**
  1. `EGI` (baseline gốc)
  2. `EGI + Eq. (5)`
  3. `Prefix T=0.6 + Eq. (5)` (chỉ order + soften không verify)
  4. `OpenFirst (verify forced OFF)` vs `OpenFirst (verify forced ON)`
  5. `OpenFirst` mặc định (`routing` theo `len < 12`)
- **Dữ liệu:** `inftest` (`50` prompts, 5 seeds) → tính **SVP**, `Distance` (in rõ mẫu số usable/28!), `route counts`, `Rep4`, `short-cutoff`, `blind LLM judge` + `human pairs`.
- **Chi phí:** `~6–10h` B200 (+ embedding BGE-M3 trên A4000).
- **Go/Pivot:** Báo rõ phần trăm gain thuộc `Eq. (5)` vs `OpenFirst`; không gộp công khi `Eq. (5)` gánh phần lớn.

### **E-POS** — `Position × Verification` Factorial (`[NEW — cần viết mới]`, **P1**, D4)
- **Mục đích:** Chứng minh **vị trí mở** (`Pos0`) vs **tự kiểm chứng** (`β=2.5`) không thể thay thế lẫn nhau.
- **Lưới `4×2`:** `{Pos0 First, Highest-Entropy Position, Random-Eligible Position, Oracle Branch Position}` × `{No-Check (β=0), Self-Check (β=2.5)}` trên `dev50` + subset `N90` (`b≥2`).
- **Chi phí:** `~5–8h` B200.

### **E-HUM** — Human Validation & Popularity-Bias Audit (`[NEW — cần viết mới]`, **P0**, D4)
- **Thiết kế 3 mảnh (chạy song song trên CPU/người):**
  1. **Closed-QA `b=1` diagnostic lists & Verifier FN audit:** lấy mẫu phân tầng `60–80` câu từ `options` (gồm trường hợp *default accept vs exact reject*, trường hợp `Tesla`-type FN, và toàn bộ `106` alias lỗi ở **E-SCORE**).
  2. **Open-ended blind pairwise (`50` cặp `Infinity-Chat`):** 2 người chấm độc lập trên output của **B-7** (`blind_judge_prep.py` đã sửa ID), tính tỷ lệ thắng + Cohen's $\kappa$.
  3. **Popularity / Model-Prior Bias Audit (0 GPU trên raw `options`):** chia đáp án hợp lệ theo *prior rank* (`p(v)` top-1..3 vs rank `4–16`, và theo tần suất Wikidata/PopQA nếu có) → đo **answer retention rate** trước và sau `β=2.5` (chứng minh self-verification không nuốt sạch đáp án hiếm đúng!).
- **Chi phí:** `0 GPU`, ~4–6h công người (2 annotators).

### **E-NONTERSE** — Non-Terse / Conversational-Preamble Probe (`[NEW — cần viết mới]`, **P1**, D5)
- **Mục đích:** Kiểm tra tính thực tế khi bỏ hậu tố ép ngắn *"Only provide the answer without explanation or punctuation."*
- **Thiết kế:** `40–60` câu từ `covtest`/`N90` bỏ `TAIL` (hoặc hỏi tự nhiên), so `Det`, `EGI`, `OpenFirst`, `OpenFirst-Fast`, `OpenBranch` (nếu có); đo **tần suất câu mở đầu kiểu `"Sure, ..."`, `"One example is ..."`** và tỷ lệ `OpenFirst` bị khóa vào preamble!
- **Chi phí:** `~2–4h` B200/3090.

### **E-OPENBR** — `OpenBranch` Prototype (`[NEW — cần viết mới]`, **P2 — Conditional / Extension**, D5)
- **Mục đích:** Thử nghiệm nguyên mẫu tối giản cho bài toán vượt qua token 1: sinh trái-sang-phải greedy/low-temp đến **vị trí đầu tiên có entropy vượt ngưỡng `τ_H`**, rồi mới mở rộng/verify tại đó.
- **Quy tắc nghiêm ngặt:** **Chỉ chạy nếu P0 hoàn tất trước D5.** Đặt trong mục *Exploratory Extension / Limitations*, **không** phụ thuộc thành bại cho Clear Accept Main.
- **Chi phí:** `~3–5h` B200.

### **E-F80** — Fresh Blind External Set `F80` (`[NEW — cần viết mới]`, **P1**, D5 — Plan A)
- **Mục đích:** Đóng hoàn toàn chỉ trích adaptive reuse bằng **80 câu mới tinh** do coauthor độc lập biên soạn từ nguồn kiểm chứng được (Wikipedia/Wikidata snapshots), **0 overlap** với mọi tập cũ (`covtest`, `dev50`, `newq2`, `shared_prefix_40`), khóa SHA-256 **trước khi model chạm vào lần đầu**.
- **Chi phí:** `~3–4h` B200 (chạy 1 lần, 2–5 seeds).

---

## 3. Tổng hợp Ngân sách GPU Thực Tế (Không Đếm Đôi)

| Kịch bản | Server B200 (`1×` GPU) | Local (`1× 3090` + `1× A4000`) | Ghi chú quan trọng |
| :--- | :---: | :---: | :--- |
| **Plan A (Clear Accept Main)** | **`45 – 85h`** *(đo chính xác ở E-PILOT D1)* | **`~30 – 40h`** *(sàn `plan_3090 --dry-run`: `26.54h` + `6.40h` B2c)* | D1–D5 (`120h` lịch) chạy song song 2 máy → **khả thi nhưng sít sao**, bắt buộc ưu tiên P0 trước! |
| **Plan B (Lean Strong Main / Findings)** | **`~15 – 25h`** | **`~15 – 20h`** | Bỏ `E-OPENBR`, `E-F80`, `C2b`, `C3`, thu hẹp `E-NAT` về `N60` và `E-INF` về 3 arms. |
