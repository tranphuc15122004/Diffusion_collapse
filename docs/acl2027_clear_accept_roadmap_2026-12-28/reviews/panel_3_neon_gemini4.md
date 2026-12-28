# Lộ trình Toàn diện Nâng cấp Bài báo lên Clear Accept — ACL 2027 Main Conference (`2.5/5 → ≥ 4.0/5`)

- **Bản thảo gốc:** *Where Do the Other Answers Go? Tracing Answer Collapse in Masked Diffusion Language Models* (`overleaf_paper/`, 23 trang A4, 8 trang nội dung chính)
- **Mục tiêu:** **Clear Accept (`≥ 4.0 / 5`) — ACL 2027 Main Conference** (định hướng **Special Theme Track: *Homogenization and Knowledge Collapse in LLMs*** hoặc Main Generation & Decoding Track)
- **Cơ sở thẩm định:** Đối chiếu trực tiếp trên `00_AREA_CHAIR_META_REVIEW.md`, `repo_forensic_brief.md`, toàn bộ `overleaf_paper/{main.tex,sections/*.tex,tables/*.tex,refs.bib}`, `src/{rcd_sampler.py,llada_sampler.py,data_utils.py,official_baselines/egi_paper.py}`, `experiments/reach_dev/pool/{lfcode/,m3lf/,m3plus/,supplement_3090/,BANG_CUOI_2026-12-26.md}` và `configs/r6_protocol.yaml`.

---

## 1. Đánh giá Độc lập & Bổ sung Điểm mù (Independent Gap Check / Blind Audit Addendum)

### 1.1. Thách thức các Nhận định trong `00_AREA_CHAIR_META_REVIEW.md`

Hội đồng phản biện ngày 28/12/2026 đã bắt trúng 10 lỗ hổng lõi (`C-1` đến `C-10`), nhưng khi đối chiếu trực tiếp với mã nguồn thực thi, có **1 điểm phản biện hiểu ngược code**, **2 điểm đánh giá quá tay hoặc lệch trọng tâm**, và **7 điểm mù kỹ thuật nghiêm trọng chưa biên nào phát hiện**.

| Nhận định trong Meta-Review | Thực tế pháp y trong mã nguồn | Phán quyết Senior AC |
| :--- | :--- | :--- |
| **Biên 2 (Carbon) về `Algorithm 1` dòng 20:** *"dễ hiểu nhầm gọi thêm 1 forward pass thay vì tái sử dụng `z` đã cache"* | **Ngược sự thật code.** Trong `openfirst.py:29` + `run_first.py:66-70`, `Table.__init__` tính `z` trên canvas gốc `n = 64` (`1` seq), sau đó `run_open.plain` chạy **1 forward pass Step 1 hoàn toàn mới (8 seqs)** trên canvas rút gọn `n - 2*less = 46`. Do đó `251 = 67 + 23 × 8` (`1` look + `32` finish + `32` ASK + `2` LIST + `184` decode). `OpenFirst.tokens` (`openfirst.py:110-112`) lấy biến `stop` từ pass `46`-mask nhưng thay token không-stop bằng mẫu từ bảng `64`-mask! | **Phản biện hiểu nhầm cơ chế cache, nhưng vô tình chạm vào lỗi lệch canvas thật:** `Algorithm 1` phải viết tường minh rằng `z` đánh giá trên canvas $L$ (tính vào $R$), còn bước giải mã đầu chạy trên canvas $L - 2\lceil R/K\rceil$. Nếu muốn tối ưu, có thể chọn tái sử dụng `z` cho vị trí 0, nhưng không được mô tả sai code đã chạy. |
| **`C-8` (LLaDA `R@8` `p_adj = 0.71` vs `EGI`, `p_adj = 0.08` vs `TLC/TCT/DAEDAL`):** coi đây là điểm yếu lớn về độ phủ trên LLaDA | Trong `tables/main.tex:10-19`, `EGI` phải **hy sinh `-9.58 pp` Accuracy (`53.92%` vs `63.50%`)** mới đạt `R@8 = 11.72` (còn `OpenFirst` là `12.08`). Ở độ chính xác ngang nhau, không có baseline nào lại gần `OpenFirst` (`TLC 61.45% / 9.29`, `DAEDAL 61.34% / 8.95`). Lỗi thực chất là **tự đặt tiêu chí `T4` quá thô** (đòi `R@8(OF) > R@8(EGI)` không điều kiện hóa theo Accuracy), biến lợi thế Pareto thành chữ **"no"** nổi bật ở `Table 13`. | **Đánh giá hơi quá tay về bản chất hiệu năng, đúng về lỗi thiết kế tiêu chí.** Cần chuyển khung đánh giá chính sang **Pareto frontier (Accuracy × Coverage)** và **equal-hit coverage**, đồng thời giữ minh bạch `T4` như tiêu chí cũ. |
| **`C-6` (`SRD` `67.37%` vs `65.26%`):** nêu mâu thuẫn 2/95 câu | `BANG_CUOI_2026-12-26.md:95,384` đã ghi nhận `67.37%` đến từ lượt chạy cũ của coauthor và `65.26%` từ `b200_arms.py`, nhưng **chưa có biên nào chỉ ra rủi ro sâu hơn**: nếu một bộ giải mã hoàn toàn tất định đổi `2/95` câu giữa hai lượt chạy trên cùng tập dữ liệu, có nghĩa hai pipeline khác nhau ở **precision / kernel / prompt / `strip_generation_text` / adapter version**, đe dọa tính tương thích của mọi số liệu chéo pipeline (như `Table 16` hoặc `Table 13` 2-seed). | **Cần xử lý triệt để hơn Meta-Review:** không chỉ chú thích miệng mà phải diff 2 câu lệch đó, khóa toàn bộ `Table 1` & `Table 13` về **1 commit + 1 pipeline B200 duy nhất**. |

---

### 1.2. Các Điểm mù Chí mạng Mới Phát hiện từ Đọc Thẳng Mã nguồn

#### Điểm mù M-1 (CHÍ MẠNG): Rò rỉ format instruction bất đối xứng trên 19/20 câu `b = 1` của `Table 17` (`m3plus/verdict.py:11` + `openfirst.py:28`)
Trong `m3plus/verdict.py:11`, chuỗi cắt bỏ hướng dẫn định dạng được hard-code cố định:
```python
TAIL = ' Only provide the answer without explanation or punctuation.'
```
và `openfirst.py:28` dùng đúng phép thay chuỗi nguyên văn:
```python
self.q = question.replace(TAIL, '').strip().rstrip('.') + '.'
```
Tuy nhiên, kiểm tra `overleaf_paper/tables/items.tex:9-52` cho thấy:
- Toàn bộ **20/20 câu nhóm `End = A`** (tức 19 câu `b > 1` + 1 câu `North or South`) kết thúc bằng `Only provide the answer without explanation or punctuation.` → **được strip sạch** khi vào 3 prompt kiểm chứng `ASK`/`LIST`.
- **19/20 câu còn lại** (nhóm `End ∈ {I, F, N}`, gần như toàn bộ nhóm `b = 1` đa từ!) kết thúc bằng *"Only provide **the idiom / its full name / the name** without explanation or punctuation."* → `question.replace(TAIL, '')` **không khớp**, làm rò nguyên câu lệnh định dạng vào giữa prompt kiểm chứng (`Question: Give a common English idiom... Only provide the idiom without explanation or punctuation. / Proposed answer: ... / Answer Yes or No.`)!
- **Hậu quả khoa học:** Trên `Table 17` (`tables/position.tex:15`), so sánh `OpenFirst` giữa hai nhóm `b = 1` và `b > 1` bị nhiễm thêm **confound prompt verifier** (và giải thích một phần vì sao `OpenFirst` trên nhóm `b = 1` LLaDA chỉ tăng `+0.10 [-0.23, 0.43]` và giảm `Acc` `65.0 → 62.8`!). Phải sửa bằng regex `re.sub(r'\s*Only provide [^.]+\.?\s*$', '', question)` cho mọi tập diagnostic mới và đo ablation ảnh hưởng của lỗi này trên `shared_prefix_40`.

#### Điểm mù M-2 (CHÍ MẠNG — Toán học & Reproducibility): 4 sai lệch code–prose trong `Eq. (5)` (`src/rcd_sampler.py:282-351, 525-595, 725-728` + `m3lf/policy.py:48-59` + `m3lf/run.py:32` + `first.py:34-46`)
Đoạn `Order of the later tokens` (`overleaf_paper/sections/details.tex:39-44`) viết quá lược và chứa **4 sai lệch trực tiếp** so với mã nguồn chạy thật:
1. **Lệch định nghĩa pre-nucleus vs post-nucleus:** Trong `m3lf/run.py:32`, `OpenFirst`/`LFstart2` chạy với `rank_apply_top_p=False`, nên $c_i$ (`max_prob`) đúng là lấy ở $T=0.6$ **trước** top-$p$, nhưng $e_i$ và $\ell_i$ trong `compute_rcd_role_signals(sample_probs, role_table)` (`src/rcd_sampler.py:282-299`) được tính trên **`sample_probs` (SAU cắt top-$p = 0.95$ và chuẩn hóa lại)**! Trong khi đó, `Det`, `When` (`b200_arms.py:149`) và `opendet` (`run_first.py:67`) lại đặt `rank_apply_top_p=True`.
2. **Sàn $0.05\,b$ thực chất là `ROLE_LEX` (không phải $1 - e$) và tắt về 0 khi $i_0 \ge B_t$:** Tại `src/rcd_sampler.py:726`,
   `a_g = torch.where(mask_pos < b_g.unsqueeze(1), ell_g, torch.zeros_like(ell_g))`.
   Vì `RoleLookupTable` phân hoạch từ vựng thành 4 lớp rời nhau (`ROLE_MASK`, `ROLE_STOP`, `ROLE_FMT` gồm khoảng trắng/control/special/unmapped, và `ROLE_LEX`), đại lượng $b$ thực chất là xác suất **token từ vựng/nội dung** $\ell_{i_0} = \sum_{v \in \mathcal{V}_{\text{LEX}}} p_{i_0}^{\text{nuc}}(v)$ (KHÔNG bao gồm `ROLE_FMT`, khác với $1 - e_{i_0}$). Và khi `lfstart2` (`policy.py:57`) truyền `a[:, 1:] = 0`, `eta = 0.05`, `floor_mode = 'squared'` vào `_solve_uniform_k_batch`, ràng buộc thực thi là $\mathbb{E}_q[a_{\text{lead}}] \ge \eta A_*^2 = 0.05\,\ell_{i_0}^2 \iff P_q(i_0 \in S) \ge 0.05\,\ell_{i_0}$ **chỉ khi $i_0 < B_t$** (nếu đã có stop token ở bên trái $i_0$, sàn bằng `0`).
3. **Cơ chế xếp chồng `opening.py:94-95` + `first.py:34-46` (`+32 / -32`):** `Lead-16` trong `OpenFirst` không phải ràng buộc cứng tuyệt đối mà là **dịch chuyển mềm** $u_{k,0} \leftarrow u_{k,0} + 32$ và $u_{k,1:m_{<16}} \leftarrow u_{k,1:m_{<16}} - 32$ khi chưa có stop ở bên trái ô mở đầu tiên và ô đó $< 16$. Đồng thời, do `lfstart2()` bọc ngoài `self.order()` (`opening.py:94-95`), sàn `0.05 \ell_{i_0}` bật từ `len(calls) >= 2` (bước 3), nhưng trong 16 bước đầu `+32` đã đẩy $P(i_0 \in S) \approx 1$, nên sàn `0.05 \ell_{i_0}` chỉ thực sự có tác dụng ràng buộc từ **bước $\ge 17$ trở đi** trên các prompt dài chưa gặp stop (chủ yếu trên Infinity-Chat!).
4. **Hàm chuẩn hóa $D_l = \max(1.0, \sum_{j < B_t}\tilde\ell_j)$ và tổng chặt $j > i$:** Trong `src/rcd_sampler.py:338-341`, mẫu số $D_l$ bị chặn dưới bởi `1.0` (chứ không phải tổng thô $\sum \tilde\ell_j$) và `right_lex_i` chỉ tính **chặt** các vị trí $i < j < B_t$.

#### Điểm mù M-3 (QUAN TRỌNG — `openfirst.py` & `b200_arms.py`): 4 chi tiết hành vi tiềm ẩn ảnh hưởng đến tái lập & latency
1. **Bất đối xứng clipping ở `Eq. (2)` (`openfirst.py:66-80`):** Hai kiểm tra đơn `ASK` clip từng điểm vào $[-6.9, 6.9]$ **trước** khi cộng, còn kiểm tra danh sách `LIST` trung bình log-odds xuôi–ngược **chưa clip** (`v_fwd/2 + v_rev/2`) rồi mới clip một lần (`cut(both[t])`). `Eq. (2)` trong `method.tex:31-35` chưa định nghĩa $\ell_3(v) = \tfrac{1}{2}(\ell_3^{\to}(v) + \ell_3^{\leftarrow}(v))$, khiến bất kỳ ai cài đặt lại theo `Eq. (2)` thuần túy sẽ cho ra phân phối $q(v)$ khác khi `LIST` có bất đối xứng vị trí mạnh.
2. **Ngưỡng phân nhánh `< 12` vs "within 12 positions" (`openfirst.py:42,57`):** `finish()` cắt tối đa `SHOWN = 12` token, sau đó điều kiện mở rộng kiểm tra `2 * sum(len(a) < 12) < len(answers)`. Một câu kết thúc ở đúng vị trí 12 (tức có 12 token trước stop) có `len(a) == 12` nên bị tính là **chưa kết thúc**! Vậy điều kiện đúng là **tối đa 11 token trước stop** (`len < 12`, nghiêm ngặt `< 50%`, ví dụ `≤ 3/8`).
3. **Lỗ hổng `'\n'` trong `BaseTable` (`b200_arms.py:92-99` + `openfirst.py:31`):** Trên Base models, `BaseTable.finish` cắt thêm tại token chứa `'\n'`, nhưng `Table.__init__` chỉ loại `opening.STOPS` (EOS) mà **không loại token xuống dòng** khỏi tập ứng viên `V`. Nếu một token `'\n'` lọt vào top-16 của `z`, `BaseTable.finish` trả về danh sách rỗng `[]` và `openfirst.py:45` chuyển thành chuỗi giả `'-'` đưa vào verifier!
4. **Nguyên nhân kép làm `OpenFirst` chậm trên B200 (`b200_arms.py:118-119` + `openfirst.py:66-70`):** Không chỉ có bản vá A30 `run_first.lean` (`split(2)`) + `rank_chunk_size=1` (ép 8 micro-chunk tuần tự mỗi bước cho `Det`/`OpenFirst` trong khi `EGI`/`TLC`/`TCT`/`DAEDAL` chạy full batch 8), mà `Table.judge` (`openfirst.py:66-70`) còn **nhóm 16 ứng viên theo đúng độ dài token nguyên văn không padding** (`same.setdefault(len(r), []).append(i)`), khiến 32 câu kiểm tra `ASK` bị xé lẻ thành `~12–16` lần gọi model batch `1–3`! Đây là lý do `OpenFirst` tốn `38.3–39.7` forward calls dù chỉ cần ~6 batched calls cho toàn bộ `Table`.

#### Điểm mù M-4 (BẮT BUỘC VÁ TRƯỚC KHI CHẠY): 3 lỗi trực tiếp trong bộ code bổ sung `supplement_3090/`
Trước khi chạy bất kỳ thí nghiệm bổ sung nào từ `supplement_3090/`, **bắt buộc sửa ngay 3 lỗi thực thi sau**:
1. **`supplement_3090/audit_group_a.py:37` — Sai tập `NEAR_IDS`:** Hiện đang khai báo `NEAR_IDS = {"covqa_016", "covqa_018", "covqa_019"}`, nhưng theo chính `outputs/contamination_audit.md:10-12` và `overleaf_paper/sections/details.tex:25`, 3 ID trùng/giao thoa thật là **`{"covqa_016", "covqa_057", "covqa_128"}`**! Nếu chạy nguyên trạng sẽ loại nhầm 2 câu.
2. **`supplement_3090/supplement_arms.py:338-355` (`ar_openfirst`, C1) — Tắt `use_cache=False` và chạy `batch=1`:** Trong `ASK` và `LIST`, hàm `ar_openfirst` lặp từng ứng viên với `batch=1, use_cache=False` (32 lần full prefill không dùng KV-cache cho `LIST`!). Nếu đưa số liệu latency/FLOPs này vào bài, bất kỳ reviewer nào chuyên hệ thống/decoding cũng sẽ bác bỏ ngay vì **"cố tình làm chậm AR bằng cách tắt KV-cache"**. Phải dùng `use_cache=True` + batched prefill để phép so sánh AR vs dLLM trung thực tuyệt đối.
3. **`supplement_3090/supplement_arms.py:482-521` (`llada2_openfirst`, C2b) — Không trừ ngân sách & lệch quy tắc xếp hạng:** `llada2_openfirst` đặt `saved_rows = 0` (tiêu thêm ~67 seqs so với `llada2_det`/`llada2_ord20`!) và dùng `max_p` (pre-sample) trong khi `llada2_det` gọi `generate_block_order_batch(..., alg="maskgit_plus")` (post-sample confidence). Cần trừ bước hoặc hạ block-steps tương ứng để đồng ngân sách và chạy thêm đối chứng pre-sample `Det` cho `LLaDA2.0-mini`.

#### Điểm mù M-5 (Cơ chế lỗi `Dream 84.6%` trên 24 câu ngắn): Single-answer arithmetic fragility (`BANG_CUOI_2026-12-26.md:98`)
Trong `data/short_answer_suite.jsonl:19` (`short_num_04`: *"What is 15 multiplied by 8?"*), Dream trượt ngưỡng `0.85` (`0.846 = 325/384`, chỉ thiếu đúng **2/384 bản nháp**!) vì self-verifier bác sai token đầu đúng (`120`) ở **cả 16/16 bản nháp**. Điều này phơi bày một **điều kiện biên quan trọng chưa phân tích trong bài**: trên câu hỏi đơn đáp án hoặc suy luận/số học, xác suất sai lầm đồng loạt của 1 lần kiểm chứng (correlated verification error) phá hủy cả batch $K=8$ — hoàn toàn có thể biến thành một phát hiện trung thực + quy tắc guardrail rõ ràng (ví dụ kiểm tra thêm độ nhạy theo $|G|=1$ và $p_{\max}$).

#### Điểm mù M-6 (Vệ sinh ẩn danh & Source Hygiene)
Quét toàn bộ `overleaf_paper/` phát hiện các vết nội bộ phải dọn sạch trước khi nộp bản source/artifact ẩn danh:
- Comment đường dẫn cục bộ & tên biến tiếng Việt: `sections/details.tex:25` (`lfcode/night/b200/gop/cells_slim.jsonl.gz` — chữ **`gop`** lộ ngôn ngữ tác giả!), `sections/details.tex:56`, `sections/appendix.tex:46,47,57,138`, `sections/algorithm.tex:1`, tất cả dòng 1 của `tables/*.tex`.
- Nhãn/comment nội bộ: `\label{tab:partner}` (`tables/partner.tex:24`), `"The partner's list..."` (`refs.bib:92,110`), `"docs/v3.4.3_sw_vcd_acl2027/references_v343.bib"` (`refs.bib:2`).

---

### 1.3. Khoảng cách từ `3.0–3.5` (Borderline/Accept Findings) lên `4.0–4.5` (Clear Accept ACL 2027 Main)

Để chỉ đạt **`3.0–3.5` (Findings)**, tác giả chỉ cần vá các lỗi số liệu, sửa `Eq. (5)`/`Algorithm 1`, thu hẹp tuyên bố và báo cáo `B1/B2/A1`. Nhưng để đạt **`≥ 4.0/5` (Clear Accept ACL 2027 Main)** — nơi tỷ lệ nhận chỉ ~18–22% và reviewer rất nhạy với *analysis-vs-method mismatch* — bài báo bắt buộc phải đạt đủ **5 chuẩn mực nâng hạng**:
1. **Unconfounded Causal Mechanism:** Bằng chứng vị trí rẽ nhánh (`Section 4.1`) phải tách rời hoàn toàn khỏi ràng buộc tiền tố tường minh (*"starts with..."*) bằng tập **Natural-Prefix Diagnostic** ($n \ge 25\text{–}30$/nhóm, cân bằng $|G|$, 5 seeds) và tách bạch nhân quả Step 31 vs 32 bằng **`2×2` State Replay**.
2. **Untouched External Validity:** Một lượt đánh giá **fresh blind preregistered hold-out** (`newq2rest` 63q + `short_test_30` + `newopen` 60p) chưa từng mở, khóa SHA-256 trước khi chạy, xóa bỏ hoàn toàn nghi ngờ *adaptive reuse* trên tập test cũ `N=95/50`.
3. **Honest Compute-Matched Pareto + Giải oan `ListSample`:** Sửa lỗi đo latency giả (`rank_chunk_size=1`), đánh giá công bằng `top-p=0.95`, thêm baseline có self-verification (`Checked-EGI` công bằng / `Prism`-style), và **biến `ListSample` (`OpenFirst-Fast`) thành vũ khí tốc độ–chất lượng** (nhanh hơn cả `EGI` trên closed QA thay vì chậm nhất!).
4. **Cohesive Unified Narrative (Không chắp vá 2 thuật toán):** Chứng minh bằng ablation `Eq. (5)` trên `Infinity-Chat` + prototype **`OpenBranch`** (mở rộng tự động tại vị trí entropy vượt ngưỡng thay vì cứng vị trí 1) rằng toàn bộ bài tuân theo **một nguyên lý duy nhất: *Branch-Point Exploration with Verifiability-Gated Checking***.
5. **Zero Forensic & Reproducibility Gaps:** Đóng 100% bất thường (`-0.31 [-0.98, 1.34]`, `SRD 67.37 vs 65.26`, `Dream Base 94/95`, `M3/LFstart2` cho `T4/T7`, 88-item `R@8` + `m ≥ 2` conditional matched hits), tự chứa trong đúng 8 trang, kèm Anonymous Artifact Package tái lập đầy đủ.

---

## 2. Định vị Chiến lược & Kiến trúc Câu chuyện (Strategic Positioning & Narrative Architecture)

### 2.1. Lựa chọn Định vị: So sánh 3 Phương án

| Tiêu chí | PA 1: Method-First (`OpenFirst` là SOTA decoder) | PA 2: Pure `OpenBranch` Flagship (viết lại thuật toán mới hoàn toàn) | **PA 3 (KHUYẾN NGHỊ): Analysis-First + Principled Practical Decoding (`OpenFirst` / `OpenFirst-Fast` + `OpenBranch` Extension)** |
| :--- | :--- | :--- | :--- |
| **Độ khớp ACL 2027 Special Theme Track (*Homogenization & Knowledge Collapse*)** | Trung bình (dễ bị so thuần engineering với mọi dLLM sampler mới). | Cao nếu thành công, nhưng rủi ro kỹ thuật cực lớn. | **Rất cao (9.5/10):** Special Theme ACL 2027 ưu tiên mạnh các nghiên cứu *giải phẫu cơ chế homogenization* + *can thiệp gọn, có tiên đoán lý thuyết & điều kiện biên rõ ràng*. |
| **Chịu đựng rủi ro `ListSample`, `LLaDA R@8 p_adj=0.71`, `InfChat` tắt check** | **Chết ngay ở ACL Main:** reviewer hỏi *"sao cần diffusion sau list?"*, *"sao chậm hơn EGI?"*, *"sao InfChat tắt check 98%?"*. | Cao (nếu `OpenBranch` thắng vượt trội ở mọi tập). | **Kháng phản biện tối đa:** các hiện tượng đó không còn là "lỗi của thuật toán" mà trở thành **dự đoán thực nghiệm được xác nhận từ lý thuyết phân tích**! |
| **Chi phí GPU & Rủi ro thời gian** | Thấp nhưng trần điểm chỉ `3.0–3.5` (Findings). | Rất cao (cần tune lại toàn bộ, mở rủi ro *adaptive reuse* mới). | **Tối ưu:** tận dụng 100% kết quả 5-seed B200 đã có, bổ sung đúng các thí nghiệm nhân quả + hold-out + prototype `OpenBranch` không cần retune toàn bộ. |
| **Trần điểm ARR dự kiến** | `3.0 – 3.5 / 5` (Borderline Main / Findings) | `2.5` (nếu trượt) hoặc `4.5` (nếu thắng lớn) | **`4.0 – 4.5 / 5` (Clear Accept ACL 2027 Main)** |

**Kết luận chiến lược:** Chốt **Phương án 3 — *Analysis-First + Regime-Aware Branch Decoding*** nộp vào **ACL 2027 Special Theme Track: *Homogenization and Knowledge Collapse in LLMs***. Trọng tâm khoa học của bài là **lý thuyết nhân quả giải thích *vì sao* dLLM bị Answer Collapse** (tách 3 trục độc lập: *Where* = branch point, *When* = tránh last-step lock-in, *Trust* = bất đối xứng tạo-sinh vs kiểm-chứng trên completion), còn `OpenFirst` là **hiện thân thực dụng kiểm chứng trực tiếp 3 phát hiện đó**, đi kèm biến thể nhanh **`OpenFirst-Fast` (`ListSample`)** và mở rộng chứng minh nguyên lý **`OpenBranch`** cho câu trả lời rẽ nhánh muộn / có lời dẫn tự nhiên.

---

### 2.2. Biến Nghịch lý `ListSample` Shortcut thành Insight Khoa học Đắt giá

Thay vì giấu `List only` ở cuối `Table 2` rồi bị reviewer kết án *"73% ngân sách giải mã phía sau là vô ích"*, hãy **đảo ngược khung lập luận** thành một kết quả định lượng trung tâm (Section 4.3 & Section 5.3):

1. **Khái niệm *First-Token Sufficiency* (Độ quyết định của điểm rẽ nhánh):** Chứng minh định lượng rằng khi câu hỏi rẽ nhánh tại vị trí 1 ($b=1$) và đáp án ngắn (CoverageQA), **một completion tham lam 2 bước đã định danh đúng đáp án cuối trong `91.2% / 90.4%` bản nháp** (và dự đoán trước `Acc` lệch chỉ `1.2 pp`, `#Ans` lệch `0.05` trên 21 cấu hình).
2. **Hệ quả thực dụng — `OpenFirst-Fast` (`ListSample`):** Trên bài toán short-answer $b=1$, chính phát hiện *First-Token Sufficiency* cho phép cắt bỏ toàn bộ phần diffusion phía sau: chỉ cần xây bảng 16 ứng viên (67 seqs ≈ **26% ngân sách**) rồi rút mẫu độc lập từ $q(v)$ (`ListSample`) để đạt **tương đương `OpenFirst-Full` về cả `Acc` và `#Ans`, nhưng nhanh hơn cả `EGI` và `Det` (kỳ vọng ~1.1–1.5s vs 2.3s trên B200!)**.
3. **Khi nào Diffusion Continuation (`OpenFirst-Full`) thực sự cần thiết (Biên giới rõ ràng):**
   - **Base models:** Trên `LLaDA Base`, `OpenFirst-Full` vượt `ListSample` có ý nghĩa thống kê (`+0.14 [0.03, 0.25]` `#Ans`, `+1.29 pp` `Acc`) vì 2-pass greedy trên base model không hội tụ sạch bằng multi-step diffusion.
   - **Late-branch & Multi-word ($b > 1$):** Khi câu trả lời chỉ rẽ nhánh ở token $\ge 2$ hoặc cần viết đầy đủ nhiều từ, 2-pass greedy 16-mask không thể đại diện cho toàn bộ phân phối continuation.
   - **Open-ended generation (`Infinity-Chat`):** Completion 16-mask bị cắt cụt giữa chừng; lúc này toàn bộ 64 bước diffusion trái-sang-phải (`Lead-16` + `Eq. (5)`) mới là cơ chế giữ cho văn bản không bị `<eos>` phá hỏng (`broken` giảm từ `24.2/32.8%` xuống `4.5/6.3%`).

Nhờ cấu trúc 3 tầng này, `ListSample` không còn giết chết bài báo mà **giải quyết đồng thời 2 điểm yếu chết người**: (i) lý giải vai trò thật sự của diffusion continuation, và (ii) xóa bỏ nhược điểm wall-clock latency trên closed QA!

---

### 2.3. Hợp nhất Hai Chế độ Tác vụ (*Closed* vs *Open*) trong Một Nguyên lý Duy nhất

Reviewer sẽ không còn chê bài *"chắp vá 2 thuật toán rời rạc bằng heuristic `len < 12`"* nếu ta viết lại Section 5 theo **1 khung quyết định duy nhất — *Verifiability-Gated Branch Decoding***:

1. **Tầng 1 — Thứ tự giải mã thống nhất (Order Policy — dùng chung 100% cho cả Closed & Open):** Mọi bài toán đều chịu nút thắt nén `<eos>` từ phía sau canvas (đẩy ô đầu tới bước 31–32 ở closed QA và cắt cụt 24–33% bản nháp ở open-ended). Do đó, bộ giải mã **luôn** dùng chung quy tắc mở đầu trái-sang-phải (`Lead-16` kết hợp chống cắt sớm `Eq. (5)` cho phần còn lại).
2. **Tầng 2 — Mở rộng có điều kiện tại điểm rẽ nhánh (Exploration & Verifiability Gate):** Làm phẳng phân phối điểm mở đầu ($T=4$) luôn mở rộng không gian ý tưởng, nhưng **tự kiểm chứng (`β > 0`) chỉ có cơ sở toán học khi tồn tại một ứng viên hoàn chỉnh để đánh giá đúng–sai** (tức $\ge 50\%$ các completion 2-pass kết thúc tự nhiên trong $<12$ token). Khi đa số completion chưa kết thúc (open-ended), đánh giá `Yes/No` trên một đoạn văn bị cắt cụt chỉ tạo nhiễu phản tác dụng (được chứng minh định lượng bằng ablation `of_always_check` ở `C3`!), nên bộ giải mã tự động đặt $\beta = 0$ (giữ mở rộng phân nhánh mà không tự chấm mù).
3. **Minh bạch nguồn lợi ích trên Open-Ended:** Tuyên bố thẳng ngay Section 6.5 (không giấu ở Appendix) rằng trên `Infinity-Chat`, kiểm chứng hầu như không kích hoạt (`6/50` LLaDA, `1/50` Dream) và lợi ích `SVP` so với `EGI` đến từ **tăng cặp bản nháp hợp lệ (`+9.2 / +7.6 pp`) nhờ tầng thứ tự `Lead-16 + Eq. (5)`**, trong khi khoảng cách ngữ nghĩa nội bộ cặp hợp lệ gần như tương đương (`-0.003 / +0.010`). Sự trung thực sắc nét này kết hợp với ablation `Eq. (5)` (`E7`) sẽ biến điểm yếu `C-4` thành điểm cộng lớn về tính chặt chẽ khoa học (*Soundness*).

---

### 2.4. Đề xuất Tiêu đề, Abstract Mới & 4 Contributions Chốt hạ

**Tiêu đề đề xuất (chọn 1 trong 2, khuyến nghị Tiêu đề A):**
- **Tiêu đề A (Analysis-First, sắc nét cho ACL 2027 Special Theme):**  
  *Where Do the Other Answers Go? Branch-Point Localization and Verification-Guided Decoding for Answer Collapse in Masked Diffusion Language Models*
- **Tiêu đề B (Ngắn gọn, giữ thương hiệu bản gốc):**  
  *Where Do the Other Answers Go? Tracing and Mitigating Answer Collapse in Masked Diffusion Language Models*

**Abstract mới (~172 từ — chính xác, không overclaim, bao trọn cơ chế, `OpenFirst-Fast`, hold-out & `OpenBranch`):**

> Masked diffusion language models (dLLMs) frequently exhibit *answer collapse*: repeated independent draws from a fixed prompt return the same valid answer while omitting other correct alternatives the model already represents. Studying LLaDA-8B and Dream-7B across multi-answer QA and open-ended generation, we decompose this collapse along three causal axes: *where* exploration occurs, *when* the opening is committed, and *how* rare candidates are verified. Using natural shared-prefix diagnostics free of explicit prefix prompts, we show that broadening sampling improves coverage—even at matched numbers of correct draws—specifically at the **branch point** where valid answers diverge, not merely at token one. Under confidence-based decoding, however, early end-of-text commitments delay the first token until the final step; moving that single decision one step earlier recovers 61–75% of the timing loss via a combination of context preservation and continuation adaptation. Because broader exploration increases errors yet both models verify completed candidates far better than raw first-token logits (AUC 76–88% vs.\ 61–67%), we introduce **OpenFirst**, a training-free, independent-draw decoder that pairs verifiability-gated candidate checking with premature-stop-resistant prefix ordering. Across CoverageQA and an untouched preregistered hold-out set, OpenFirst improves the accuracy–coverage Pareto frontier over eight published decoders, while its lightweight variant (**OpenFirst-Fast**) matches closed-QA coverage at 26% of the sequence budget and lower wall-clock latency than EGI. Extending candidate checking to entropy-detected branch points (**OpenBranch**) further recovers coverage on late-branching and conversational prompts.

**4 Contributions chốt hạ (cho cuối Section 1):**
1. **Causal Decomposition of dLLM Answer Collapse (*Where × When*):** Chứng minh bằng thí nghiệm can thiệp **Natural-Prefix** không confound và **`2×2` Step 31/32 State Replay** rằng (a) lợi ích mở rộng bám theo **branch point** thực sự ngay cả khi khớp số lượt đúng (`m ≥ 2` conditional matched hits), và (b) cú rơi ở bước cuối `31 → 32` là tổng hợp có thể tách rời của *context narrowing* và *mất khả năng điều chỉnh continuation*.
2. **Generation–Verification Asymmetry & First-Token Sufficiency:** Định lượng rằng dLLM có thể hoàn tất ứng viên song song chỉ trong 2 bước và phân biệt đúng–sai tốt hơn nhiều so với xác suất sinh gốc (`+9.1` đến `+27.7 pp` pairwise AUC), đồng thời chứng minh **khả năng tiên đoán trước** (`MAE = 1.2 pp Acc, 0.05 #Ans`) và giới hạn hiệu quả tối ưu **`OpenFirst-Fast` (`ListSample`)** ở 26% ngân sách chuỗi.
3. **Verifiability-Gated Branch Decoding (`OpenFirst` & `OpenBranch`):** Thiết kế phương pháp không huấn luyện, giữ độc lập giữa $K=8$ bản nháp, hợp nhất quy tắc thứ tự chống cắt sớm (`Lead-16` + `Eq. (5)` dạng đóng) với kiểm chứng có cổng điều kiện hoàn tất, cùng mở rộng **`OpenBranch`** cho ngữ cảnh rẽ nhánh muộn / có lời dẫn tự nhiên.
4. **Rigorous, Uncontaminated Multi-Axis Evaluation:** Đánh giá đồng ngân sách, chuẩn hóa `top-p=0.95`, đo công bằng wall-clock/FLOPs trên B200 (sửa micro-chunking), đối chứng AR (`Qwen2.5`, `Llama-3.1` có KV-cache), Block-Diffusion (`LLaDA2.0-mini`), đánh giá mù nhiều giám khảo + kiểm toán con người, và xác nhận 1 lần duy nhất trên **3 tập hold-out chưa từng mở** (`newq2rest`, `short_test_30`, `newopen`).

---

## 3. Ma trận Thực nghiệm Clear Accept (`E1..E13`) & Tiêu chí Go/No-Go

### 3.1. Ma trận Experiment Cards Đầy đủ (`E1..E13`)

> **Quy ước ký hiệu:** `[EXISTING]` = code sẵn trong `supplement_3090/` hoặc `lfcode/`; `[EXISTING + FIX]` = code sẵn nhưng bắt buộc vá bug đã phát hiện ở Mục 1.2 trước khi chạy; `[NEW — cần viết mới]` = cần viết script/dataset mới. Ước tính thời gian B200 ≈ **0.18–0.25×** thời gian RTX 3090 (sau khi gỡ `rank_chunk_size=1` ở batch 8!).

| ID & Nguồn | Câu hỏi khoa học & Giả thuyết | Dataset & `N` | Models & Seeds | Arms / Controls | Metric & Stat Test | GPU Time (B200 / 3090) | Phụ thuộc | Tiêu chí **Go / Pivot / Stop** |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **`E1`** `[EXISTING + FIX]` (`audit_group_a.py`) | **Forensic Closure & Companion Metrics:** Đóng `A1/A2/A3` (sửa `NEAR_IDS`), tính `R@8` trên 88q ($|G|\ge 2$), micro-recall, `m≥2` conditional matched hits, Simpson collision $\sum \pi_g^2$, paired CI $D_8^{\text{OF}}-D_{40}^{\text{Det}}$. | `covtest` (95q, 88q, 92q), `inftest` (50p) | 4 models (5 seeds; LLaDA Base 2→5) | Toàn bộ arms trong `merged/` + `table-only` offline | `Acc`, `R@8_88`, `micro-R@8`, `Δ#Ans(m≥2)`, `P(m≥2)`, `Col`, 20k paired bootstrap + Holm | **0h GPU** (CPU ~10m) | **Cần `merged/`** từ coauthor | **Go:** `Δ#Ans(m≥2) > 0` (CI>0) vs Det/TLC/DAEDAL/TCT; `R@8_88` & `92q` giữ nguyên thứ hạng. **Pivot:** Nếu `P(m≥2)` thấp ở lower-overlap → báo rõ điều kiện biên. |
| **`E2`** `[NEW — cần viết mới]` (`natprefix_60.jsonl`, `run_natprefix.py`) | **Unconfounded Branch-Point Diagnostic (SỐNG CÒN cho C-1):** Khi **KHÔNG** ghi *"starts with..."* trong prompt và cân bằng $|G|$, lợi ích mở rộng $T=4$ có vẫn dịch theo branch point $b$ (ngay cả khi khớp lượt đúng)? | **`natprefix_60.jsonl`** (60–75q: 25–30 `b=1`, 25–30 `b=2` natural, 10–15 `b=3–4` natural; xem Mục 3.2) | `LLaDA-Inst`, `Dream-Inst` · **5 seeds** (`909..1313`) | `lead` ($T=0.6$), `hot0..hot3` ($T=4$ ở vị trí 1..4), `Det`, `EGI`, `OpenFirst` (đã sửa regex `TAIL`), `OpenBranch` | Planned contrasts `C1 − mean(C2..4)` ($b=1$) và `Cb − C1` ($b\in\{2..4\}$), tương tác chéo `pos2−pos1` (raw & matched `m≥2`), 20k paired bootstrap + exact sign-flip | **~1.5h B200** / ~6.5h 3090 | **Chạy ngay** sau khi tạo & human-check dataset (Ngày 1–2) | **Go:** Cả 2 contrast & tương tác chéo dương (CI 95% > 0) trên cả 2 model ở raw & matched. **Pivot:** Nếu hiệu ứng nhỏ hơn explicit-prefix nhưng vẫn dương có ý nghĩa → làm nổi bật *cả hai* hiệu ứng (branch-point thuần + constraint violation ở explicit-prefix). **Stop (thu hẹp C1):** Nếu CI chứa 0 ở cả raw & matched. |
| **`E3`** `[NEW — cần viết mới]` (`run_listsample.py`) | **End-to-End `ListSample` (`OpenFirst-Fast`) & Latency:** Chạy thực tế `ListSample` (có/không immediate stop, 8 vs 16 ứng viên, `ListArgmax`) và đo wall-clock thực trên B200. | `covtest` (95q), `newq2rest` (63q), `natprefix_60` | `LLaDA-Inst`, `Dream-Inst`, `LLaDA-Base`, `Dream-Base` · **5 seeds** | `ListSample-16`, `ListSample-16+stop`, `ListSample-8`, `ListArgmax`, `OpenFirst-Full` | `Acc`, `R@8`, `#Ans`, `calls`, `seqs`, `tokens`, **median wall-clock (s)** trên B200 | **~0.8h B200** / ~3.0h 3090 | **Chạy ngay** | **Go:** `ListSample-16+stop` đạt `Acc/#Ans` trong `±0.5 pp / ±0.05` so với `OpenFirst-Full` trên Instruct nhưng **nhanh hơn `EGI` (< 1.8s vs 2.3s)**; đồng thời kém `OpenFirst-Full` trên `LLaDA Base` & `natprefix b≥2` → khẳng định hoàn hảo phân vai Fast vs Full! |
| **`E4`** `[NEW — cần viết mới]` (`bench_fair_pareto.py`) | **Fair Wall-Clock/FLOPs Pareto & Verifier Baselines (SỐNG CÒN cho C-3):** Gỡ `rank_chunk_size=1` + `split(2)` trên B200; đo latency thực batch 8 cho mọi arm; bổ sung `batched-padded Table.judge`, `EGI-16 drafts`, `EGI + OpenFirst-check`, và `Prism-style` intermediate self-verification. | `covtest` (95q, 5 seeds cho accuracy/coverage; 20q closed + 10p open warm-up benchmark cho timing B200) | `LLaDA-Inst`, `Dream-Inst` · **5 seeds** | `Det`, `EGI (K=8, K=16)`, `TLC`, `TCT`, `DAEDAL`, `OpenFirst-Full` (unpadded & padded-judge), `OpenFirst-Fast`, `Checked-EGI`, `Prism-Light` (top-k intermediate rerank ở cùng 256 seqs) | **Wall-clock (s)**, **TFLOPs / total tokens**, `Acc`, `#Ans`, `R@8`, Pareto frontier dominance | **~2.5h B200** (chỉ timing B200 cho chuẩn!) | **Chạy ngay** trên B200 | **Go:** `Det` & `EGI` về đúng cùng latency (~2.3s closed / ~5.6s open) chứng minh lỗi 2× là do `rank_chunk_size=1`; `OpenFirst-Fast` & padded `OpenFirst-Full` thống trị biên Pareto (s, Acc, #Ans) trước cả `EGI-16` và `Prism-Light`. **Pivot:** Nếu `Checked-EGI` ngang `OpenFirst` ở closed QA → nhấn mạnh *verification tại branch point* là cơ chế chung, `OpenFirst` vượt trội ở open-ended & prefix stability. |
| **`E5`** `[EXISTING]` (`B1 + B1_ext` + `[NEW]` `tlc_prerank`) | **Fair `top-p = 0.95` & Pre-Sample Ranking Control:** Loại bỏ bất đối xứng truncation của 5 published block decoders (`DAEDAL, TCT, TLC, EOSER, TAPS`) và tách ảnh hưởng pre-sample vs post-sample ranking trên `TLC`. | `covtest` (95q) | `LLaDA-Inst`, `Dream-Inst` · **5 seeds** (B200) hoặc **3 seeds** (`404–606`, 3090) | `daedal_topp`, `tct_topp`, `tlc_topp`, `eoser_topp`, `taps_topp`, `tlc_topp_prerank` (`[NEW]`) | `Acc`, `R@8`, `#Ans`, paired CI `OpenFirst − arm` & `arm_topp − arm_raw` | **~1.2h B200** / ~4.0h 3090 | **Chạy ngay** | **Go:** Không arm `*_topp` nào đồng thời đạt `Acc` & `R@8` $\ge$ `OpenFirst`. **Pivot:** Nếu `tlc_topp_prerank` tăng mạnh → báo công khai rằng `top-p` + pre-sample ranking giải thích X% khoảng cách baseline, còn lại đến từ branch exploration + self-check. |
| **`E6`** `[EXISTING]` (`B2a, B2b, B2c`) | **Preregistered Fresh Blind Hold-Out (SỐNG CÒN cho C-5):** Xác nhận 1 lần duy nhất (0 chỉnh tham số, khóa SHA-256 `PREREG_HOLDOUT.md`) trên 3 tập hoàn toàn chưa mở. | `newq2rest` (63q & 62q bỏ `newr_023`), `short_test_30` (30q), `newopen` (60p) | `LLaDA-Inst`, `Dream-Inst` · **5 seeds** (`909..1313` trên B200; tối thiểu `909, 1010` trên 3090) | `openfirst`, `openfirst_fast`, `det_post`, `egi_paper`, `daedal_topp`, `tlc_topp` | Theo đúng `PREREG_HOLDOUT.md`: `H-B2a-1/2/3`, `Compliance ≥ 0.85`, `Rep4 < 0.02`, `SVP` (tách `both_valid` vs `distance`), paired bootstrap 20k | **~2.5h B200** / ~9.6h 3090 | `B2a/B2b` **chạy ngay**; `B2c` **cần `newopen.jsonl`** | **Go:** Đạt `H-B2a-1/2/3` trên cả 2 model, `Compliance ≥ 0.85` trên `short_test_30`, `SVP(OF) > SVP(Det, TLC)` trên `newopen`. **Pivot:** Không bao giờ chạy lại để tune! Nếu 1 tiêu chí trượt (ví dụ Dream compliance 83–84% do câu số học) → phân tích thẳng nguyên nhân correlated error ở `|G|=1` như finding trung thực. |
| **`E7`** `[EXISTING]` (`B3`) + `[NEW]` (`infchat_eq5_ablation.py`) | **Infinity-Chat `Eq. (5)` & `Lead-16` Mechanism Ablation (SỐNG CÒN cho C-4):** Cô lập chính xác phần đóng góp của `Eq. (5)` (`LFstart2`), `Lead-16`, `T=4` trên canvas 46 (`prior16`), và chứng minh tại sao verification phải tắt trên open-ended. | `covtest` (95q) + `inftest` (50p) | `LLaDA-Inst`, `Dream-Inst` · **5 seeds** (hoặc 2 seeds `404, 505` cho nhanh) | `prior16`, `release1`, `Det`, `EGI`, **`EGI + Eq.(5)`**, **`Prefix T=0.6 + Eq.(5)`**, **`Prefix T=0.6 (no Eq.5)`**, `OpenFirst (always_check)` | `SVP`, `Usable%`, `Distance`, `Broken%` (tách empty/refusal/rep), `Acc`, `#Ans`, paired bootstrap 20k | **~1.5h B200** / ~5.5h 3090 | **Chạy ngay** | **Go:** `EGI + Eq.(5)` và `Prefix + Eq.(5)` xác định rạch ròi bao nhiêu % giảm broken đến từ `Lead-16` vs `Eq. (5)`; `beta0 − prior16` trên cùng canvas 46 cô lập sạch `T=4`; `always_check` chứng minh giảm SVP/tăng lỗi trên `inftest`. |
| **`E8`** `[NEW — cần viết mới]` (`replay_step31_32.py`) | **`2×2` Step 31 vs 32 Causal Replay + Base Timing Sweep:** Tách nguyên nhân cú rơi `31 → 32` (`+17.4 pp` Acc trên Dream): do **context shift tại ô 0** hay do **continuation adaptation ở bước 32**? Kiểm tra thêm đường cong `when1..32` trên 2 Base models. | `covtest` (95q) | `LLaDA-Inst`, `Dream-Inst` (`2×2` replay, 2–5 seeds) + `LLaDA-Base`, `Dream-Base` (`when` sweep, 2 seeds) | `2×2` factor: `(Pos1 draw from S_31 vs S_32)` × `(Step 32 continuation frozen vs allowed to adapt pos 2..63)`; + `when1,8,16,24,31,32` trên Base | `Acc`, `#Ans`, `Δ#Ans` matched (`m≥2`), % drafts thay đổi ô 2 sau khi chốt ô 1 ở bước 31 | **~1.2h B200** / ~4.5h 3090 | **Chạy ngay** | **Go:** Tách chính xác tỷ trọng `% context shift` vs `% continuation adaptation` (ví dụ Dream `+17.4 pp` Acc phần lớn từ adaptation khi ô 2 còn trống `72.6%`, còn LLaDA từ cả hai). Biến suy đoán ở Sec. 4.2 thành kết quả nhân quả cứng! |
| **`E9`** `[NEW — cần viết mới]` (`factorial_pos_verify.py`) | **`Position × Verification` (`4 × 2`) Controlled Factorial:** Cô lập hoàn toàn tác dụng của **vị trí đặt bảng** khỏi **tác dụng của tự chấm** trên cùng canvas 46, $T=4$, top-16 và cùng continuation order (`LFstart2` / `Det`). | `covtest` (95q) + `natprefix_60` (60q) | `LLaDA-Inst`, `Dream-Inst` · **3–5 seeds** | `{Pos-1, Max-Entropy (EGI), Random-Eligible, Oracle-Branch}` × `{β=0, β=2.5}` (cố định `T=4, V≤16, canvas=46`) | `Acc`, `#Ans`, `R@8`, 2-way ANOVA / paired interaction bootstrap | **~2.0h B200** / ~8.0h 3090 | **Chạy ngay** (sau `E2` cho `natprefix_60`) | **Go:** `Verification` tạo lợi ích `Acc` đồng nhất ở mọi vị trí có branch; trên `covtest` `Pos-1 ≈ Oracle`, còn trên `natprefix_60` ($b>1$) `Oracle` & `Max-Entropy` vượt `Pos-1` → chứng minh nguyên lý tổng quát, không phải "phép màu token 1". |
| **`E10`** `[NEW — cần viết mới]` (`openbranch.py`, `non_terse_30.jsonl`) | **Non-Terse Preamble Probe & `OpenBranch` Prototype:** Khi bỏ hậu tố *"Only provide... without explanation"* (mô hình sinh `"Sure! One example is ..."`), `OpenFirst` tụt thế nào và **`OpenBranch`** (chạy trái-sang-phải, kích hoạt bảng + check tại **vị trí đầu tiên $i^*$ có $H(p_{i^*}) > \tau_H$**, cố định 1 ngưỡng $\tau_H$ chọn trên 15 câu dev) có khôi phục được không? | `non_terse_30` (30q từ `covtest` bỏ hậu tố format) + `natprefix_60` (từ `E2`) | `LLaDA-Inst`, `Dream-Inst` · **3–5 seeds** | `Det`, `EGI`, `Prefix T=0.6`, `OpenFirst`, **`OpenBranch`** ($\tau_H$ cố định trên dev, ví dụ $\tau_H = 0.8$ nats hoặc top-1 prob $< 0.85$) | `Acc`, `#Ans`, `R@8`, vị trí trung bình $\mathbb{E}[i^*]$ vs branch point chuẩn $b$, tỷ lệ trúng $i^* = b$ | **~1.2h B200** / ~4.5h 3090 | **Chạy ngay** (viết `openbranch.py` ~120 dòng) | **Go:** Trên `natprefix_60` ($b \ge 2$) và `non_terse_30`, `OpenBranch` tự định vị đúng $i^* \approx b$ ($\ge 65\%$ chính xác), vượt `OpenFirst` và `Prefix T=0.6` cả `#Ans` (CI>0) lẫn giữ `Acc` cao hơn `EGI`. **Pivot:** Nếu `OpenBranch` cải thiện `#Ans` nhưng giảm nhẹ `Acc` trên `non_terse` → báo trung thực như bước đầu mở rộng ở Section 6.6 / Limitations. |
| **`E11`** `[EXISTING + FIX]` (`C1`: `ar_openfirst` đã bật KV-cache & batching) | **AR + OpenFirst Counterpart & Parallelism Advantage:** Đo công bằng `AR + OpenFirst` trên `Qwen2.5-7B-Inst` và `Llama-3.1-8B-Inst` (với **KV-cache + batched prefill**) để kiểm chứng ưu thế song song của dLLM (2-pass completion & 2-pass bidirectional `LIST`). | `covtest` (95q) | `Qwen2.5-7B-Inst`, `Llama-3.1-8B-Inst` · **5 seeds** (B200) | `ar06`, `ar10`, `ar_openfirst` (KV-cached), `ar_listsample` | `Acc`, `R@8`, `#Ans`, equal-hit vs dLLM, **wall-clock (s)**, **forward calls**, **total tokens** | **~0.8h B200** / ~1.5h 3090 (Qwen) | **Chạy ngay** sau khi vá KV-cache ở `supplement_arms.py` | **Go:** `ar_openfirst` cũng tăng `#Ans` trên AR (chứng minh nguyên lý branch+verify tổng quát), NHƯNG phân tích rõ chi phí tuần tự của `LIST` & completion trên AR so với 2-pass song song của dLLM (trung thực kể cả nếu AR có KV-cache nhanh hơn về giây!). |
| **`E12`** `[EXISTING + FIX]` (`C2a, C2b, C3`) | **Base Parity (5 Seeds), Tier-3 Block-Diffusion Transfer & Gate Sensitivity:** Đưa `LLaDA Base` lên đủ 5 seeds + ablations; chạy `LLaDA2.0-mini` đồng ngân sách; đo độ nhạy `always_check/open`, `shown8/16`, `most8`. | `covtest` (95q), `inftest` (50p), `dev50`, `infdev` | `LLaDA-Base` (5 seeds), `LLaDA2.0-mini` (2–3 seeds), `LLaDA/Dream-Inst` (`C3`) | `C2a_abl`, `C2a_seeds`, `llada2_det`, `llada2_det_prerank`, `llada2_ord20`, `llada2_openfirst` (budget-matched), 5 arms `C3` | `Acc`, `R@8`, `#Ans`, `SVP`, `Broken%`, routing agreement | **~3.0h B200** / ~11.3h 3090 (+A4000 cho `C2b`) | **Chạy ngay** (trên 3090 song song B200!) | **Go:** Cả 4 model lõi đủ 5 seeds đồng nhất; `C3` chứng minh `always_check` làm hại `infdev` (bảo vệ verifiability gate) và kết quả ổn định trên `shown ∈ {8,12,16}`; `C2b` cho thấy transfer sang block-diffusion `b=32`. |
| **`E13`** `[EXISTING]` (`A5`) + `[NEW]` (`human_audit_prep.py`) | **Human Validation & Multi-Judge Audit:** (1) 50 cặp blind human eval trên `Infinity-Chat` + 2 API judges mới (`A5`); (2) Stratified human audit `n = 120` mẫu trên `CoverageQA` (default accept vs exact reject), `natprefix_60` & `b=1` diagnostic lists (`G=13–18`), và verifier FN (`Tesla`/`15×8`). | `inftest` (50 cặp), `covtest` (60 mẫu phân tầng), `items.tex`/`natprefix_60` (60 mẫu) | 2 annotators (tác giả + độc lập / mù) + 2 external API judges | `OpenFirst` vs `EGI` (InfChat); scorer accept/reject; verifier FN | Cohen's $\kappa$ / QWK, precision/recall của scorer, FN rate của reference list & verifier, tỷ lệ popularity bias | **0h GPU** (~4–6 giờ người + API) | `A5` cần `merged/`; audit `covtest`/`natprefix` làm **ngay** | **Go:** Human agreement với blind judges $\kappa \ge 0.70$; `OpenFirst ≥ EGI` ở human preference; reference list FN rate `< 5%` trên `natprefix_60` (sửa bổ sung alias thiếu trước khi đóng băng!); định lượng trung thực verifier popularity bias. |

---

### 3.2. Đặc tả Xây dựng Bộ dữ liệu `Natural-Prefix Diagnostic` (`natprefix_60.jsonl`) & Quy trình Fresh Blind Evaluation

Để dập tắt hoàn toàn reject-blocker số 1 (`C-1`), không được tạo bộ câu hỏi tùy hứng. Cần tuân thủ thiết kế chặt chẽ sau (`[NEW — cần viết mới]`: `experiments/reach_dev/pool/supplement_3090/data/natprefix_60.jsonl`):

1. **Nguyên tắc vàng (Zero Explicit-Prefix Leakage):**
   - **CẤM TUYỆT ĐỐI** mọi mệnh đề gợi ý chữ mở đầu trong prompt (*"starts with"*, *"begins with"*, *"using the word..."*, *"starting with..."*).
   - Thay vào đó, tiền tố chung phải xuất phát **tự nhiên từ cấu trúc định danh thực tế** của thực thể (natural naming convention).
2. **Thiết kế 3 ô cân bằng (`N = 72` câu, 24 câu/nhóm hoặc tối thiểu `N = 60` câu, 20–30 câu/nhóm):**
   - **Nhóm 1 — Natural `b = 1` (`n = 30`):** Câu hỏi yêu cầu danh từ đa từ tự nhiên phân nhánh ngay token 1 (ví dụ: *US national parks*, *classic algorithms*, *classical physics laws*, *Italian dishes*, *cognitive biases*, *Olympic sports*, *musical genres* — loại bỏ lỗi reference list thiếu bằng cách chỉ chọn các tập đóng hoặc bán-đóng đã chuẩn hóa alias đầy đủ!).
   - **Nhóm 2 — Natural `b = 2` (`n = 30`):** Câu hỏi **không nêu tiền tố** nhưng mọi đáp án chuẩn tự nhiên đều mở đầu bằng cùng 1 token trên **cả 2 tokenizer LLaDA và Dream** (kiểm tra tự động trước khi freeze!). Ví dụ thực tế sạch:
     - *"Name a famous historical peace treaty."* → `Treaty of ...` (hoặc `Peace of ...` — lưu ý kiểm tra tokenizer: `"Treaty"` = 1 token, `" of"` = 1 token → nhánh tại token 3; để có đúng `b = 2`, dùng các mẫu 1-token prefix như: *"Name a numbered US Constitutional Amendment written as 'First Amendment', 'Second Amendment'..."* — KHÔNG, tránh gợi format! Dùng các mẫu thật sự tự nhiên: *"Name one of the five Great Lakes of North America."* → `Lake Superior / Lake Michigan / Lake Huron / Lake Erie / Lake Ontario` — **KHÔNG cần ghi "starting with the word Lake"**; *"Name a well-known Pope of the Catholic Church."* → `Pope Francis / Pope Benedict / Pope John...`; *"Name a famous King of England or Britain."* → `King Henry / King George / King Edward...`; *"Name a major war named after a geographic region or century using 'Battle of...' / 'War of...'"* → tránh gợi ý; tốt hơn: *"Name a famous historical battle in Europe."* → kiểm tra thực tế có bắt đầu bằng `Battle of` không, hoặc *"Name a moon of Jupiter named after a mythological figure"* không chung prefix, còn *"Name a famous mountain peak in the Himalayas or Alps"* → `Mount Everest / Mount Blanc / Mount Kilimanjaro` (nhiều đỉnh bắt đầu `Mount`, nhưng có `K2`/`Matterhorn`); chuẩn xác nhất là các tập **100% đáp án tự nhiên chia chung tiền tố**:
       - *Các đại học bang California (`University of California, ...`)*: *"Name a campus of the University of California system."* (`UC Berkeley / UCLA` hoặc `University of California, ...`)
       - *Các chức vụ Nội các Hoa Kỳ:* *"Name a cabinet-level department of the United States federal government."* → `Department of State / Treasury / Defense / Justice / Energy / Education...` (`b = 3` vì `Department` + ` of`)!
       - *Các vị Giáo hoàng:* *"Name a Pope of the Roman Catholic Church."* → `Pope ...` (`b = 2`)!
       - *Các Ngũ Đại Hồ:* *"Name one of the five Great Lakes of North America."* → `Lake ...` (`b = 2`)!
       - *Các đường phố / quảng trường / cây cầu / công viên có quy ước tên cố định*, *các định luật Newton (`Newton's first/second/third law`)*, *các vitamin tan trong nước/dầu (`Vitamin A/B1/B2/B6/B12/C/D/E/K` → `b = 2`!)*, *các nguyên tố khí hiếm? không*, *các thế hệ máy chơi game PlayStation / iPhone / Windows / Apollo missions (`Apollo 11 / 12 / 14 / 15 / 16 / 17` → `b = 2`!)*, *các sứ mệnh Voyager/Gemini/STS*, *các hiệp ước lịch sử (`Treaty of ...`)*, *các eo biển / vịnh lớn (`Strait of ...`, `Gulf of ...`)*, *các vị thần Hy Lạp? không*, *các cuốn sách trong loạt The Lord of the Rings / Chronicles of Narnia*, *các giải Nobel (`Nobel Prize in ...` → `b = 3/4`)*, *các căn bệnh đặt tên kiểu `Type 1/2`*, *các đơn vị đo SI dùng tiền tố?*, *các đội bóng NBA/NFL ở New York?*, *các công viên Disney*, *các bang của Ấn Độ?*, *các hành tinh vòng ngoài?*, *các phần phim Star Wars / Toy Story / Harry Potter* (*"Name one of the seven main Harry Potter novels."* → **không ghi "starting with..."** mà tự nhiên là `Harry Potter and the ...`!), *các bản giao hưởng của Beethoven (`Symphony No. 3/5/6/7/9` → `b = 3/4`!)*, *các quyển Kinh Thánh / các sách Phúc Âm (`Gospel of Matthew/Mark/Luke/John` → `b = 3`!)*, *các kỳ Thế vận hội gần đây*, *các định lý / phân phối xác suất?*, *các hòn đảo thuộc quần đảo Hawaii?*, *các tuyến tàu điện London*, *các nguyên tố chuyển tiếp?*, *các giống chó?*, *các tiểu thuyết Sherlock Holmes*, *các vở kịch lịch sử Henry của Shakespeare*, *các đạo luật Dân quyền / Hiến pháp*, *các loại nhóm máu (`Type A / B / AB / O`)*, *các kiểu tiểu đường / viêm gan (`Hepatitis A/B/C/D/E` → `b = 2`!)*, *các cơn bão?*, *các kỷ địa chất?*, *các giai đoạn nguyên phân?*, *các đường kinh tuyến/vĩ tuyến*, *các phiên bản Python / HTTP status code (`400/401/403/404`)*, *các chòm sao Hoàng đạo?*, *các khu vực múi giờ Mỹ (`Eastern/Central/Mountain/Pacific Time`)*.
   - **Nhóm 3 — Natural `b ∈ {3, 4}` (`n = 15–20`):** Tách riêng đủ mẫu thống kê (`n ≥ 15`, khắc phục lỗi `n = 2–3` của `Table 17`!), gồm: *US Cabinet departments* (`Department of ...`), *Nobel Prize categories* (`Nobel Prize in ...`), *historical peace treaties* (`Treaty of ...`), *Beethoven symphonies* (`Symphony No. ...`), *Canonical Gospels* (`Gospel of ...`), *United Nations principal organs / agencies*, *Harry Potter novels* (nếu bỏ `"Harry Potter"` kiểm tra `b`), *States of matter?*, *Parts of speech?*, *Amendments to the US Constitution*, *Articles of ...*, *Seven Wonders of the Ancient World* (`Great Pyramid of Giza`, `Hanging Gardens of Babylon` -> `b=1`), *World Wars / Battles*, *Wars of ...*, *Books of the Pentateuch*, *Museums of the Smithsonian* (`National Museum of ...`), *Federal Reserve Banks* (`Federal Reserve Bank of ...`), *University of California campuses* (`University of California, ...`).
3. **Kiểm soát đồng biến (Covariate Balance):**
   - Khớp phân bố kích thước tập đáp án $|G|$ giữa nhóm `b = 1` và nhóm `b ≥ 2` (**median $|G| \in [6, 12]$** cho cả hai nhóm, dùng Kolmogorov–Smirnov test kiểm tra $p > 0.20$ để loại bỏ confound $|G| = 13\text{–}18$ vs $|G| = 3\text{–}8$ ở `Table 17`!).
   - Khớp số từ trung vị của đáp án chuẩn (`2–4` từ cho cả hai nhóm) và hậu tố format **đồng nhất 100%** (và dùng regex strip đã sửa!).
   - **Human Validation trước khi chạy model:** 2 người kiểm tra độc lập 100% câu hỏi + toàn bộ danh sách alias, xác minh (a) không có gợi ý tiền tố trong prompt, (b) danh sách đáp án đầy đủ (tập đóng tự nhiên như `Hepatitis A–E`, `Apollo 7–17`, `Great Lakes`, `US Cabinet Departments`, `Vitamin A–K`, `Gospels`, `Beethoven Symphonies` giảm gần như về `0%` lỗi false-negative của scorer!).
4. **Quy trình Fresh Blind Evaluation không contamination (`E2` & `E6`):**
   - Khóa `sha256sum` của `natprefix_60.jsonl`, `newq2rest` (63q), `short_test_30.jsonl`, `newopen.jsonl`, `openfirst.py`, `openbranch.py` trong `PREREG_MAIN_V3.md` **trước khi sinh bất kỳ token nào**.
   - Chạy `contamination_audit` kiểm tra `alias_jaccard < 0.40` và `q_jaccard < 0.65` với toàn bộ `dev50`, `covtest`, `newq2_dev120`.
   - Với `OpenBranch`, mọi hằng số (duy nhất 1 ngưỡng entropy $\tau_H$) chỉ được chọn trên `dev50` + 15 câu natural-prefix dev tách biệt, tuyệt đối không nhìn `natprefix_60` hay `newq2rest`.
   - Chạy **1 lần duy nhất** (5 seeds `909, 1010, 1111, 1212, 1313` trên B200), công bố nguyên trạng kể cả kết quả âm.

---

## 4. Khắc phục Pháp y Số liệu, Toán học & Tái lập (Forensic Math, Stats & Reproducibility Closure)

### 4.1. Quy trình Đóng 6 Bất thường Số liệu (Forensic Closure Protocol)

| # | Bất thường | Vị trí | Quy trình điều tra & đóng dứt điểm |
| :-: | :--- | :--- | :--- |
| **F-1** | **`-0.31 [-0.98, 1.34]`** (tâm CI `+0.18` trái dấu điểm ước lượng `-0.31`) | `appendix.tex:28` | 1. Xin coauthor chạy trích xuất trực tiếp bootstrap array từ `merged/` cho cặp `checked EGI − opendet` trên Dream `R@8` (câu hỏi `covtest`, 5 seeds).<br>2. Xác nhận xem cận dưới thật là `-1.98` (lỗi gõ mất số `1`) hay lỗi chỉ số.<br>3. Thêm assertion vào `overleaf_paper/tests/regression/`: kiểm tra mọi 334+ CIs trong bảng/text đều thỏa `lo <= est <= hi` và cảnh báo tự động nếu `|0.5*(lo+hi) - est| / (hi - lo) > 0.30`. |
| **F-2** | **`SRD` `67.37%` (`64/95`) vs `65.26%` (`62/95`)** | `criteria.tex:21` vs `main.tex:12` | 1. Diff từng câu (`95` dòng) giữa log Phase C cũ (`64/95`) và `b200_arms.py` (`62/95`) để ghi đúng nguyên nhân gốc của 2 câu lệch (khác `precision`/kernel/prompt/normalization).<br>2. Chốt **1 pipeline B200 duy nhất** cho toàn bộ `Table 1` và `Table 13`; nếu giữ cột 2-seed lịch sử ở `Table 13`, ghi rõ nguyên nhân kỹ thuật của chênh lệch 2/95 thay vì chỉ ghi *"first run"*. |
| **F-3** | **`Dream Base` mẫu số `94/95`** trong `Table 8` | `list.tex:13` | 1. Đã xác minh gốc rễ tại `openfirst.py:32-34`: đúng 1/95 câu có `len(keep) < 2` (`kind = 'decided'`) nên không tạo bảng.<br>2. Trích xuất ID câu đó từ `merged/` (`cells_slim.jsonl.gz`), thêm cột `$n_{\text{list}}$` (`95, 95, 94, 95`) vào `Table 8` và giải thích rõ trong caption: *"One Dream Base question had $<2$ non-stop tokens in the $0.95$ nucleus and kept the reference draw."* |
| **F-4** | **`Det` vs `EGI` chênh 2× latency** (`11.3/12.0s` vs `5.6s` ở 512 seqs) | `cost.tex:13-14` | 1. Đã xác minh gốc rễ tại `b200_arms.py:118-119`: bản vá A30 `run_first.lean` (`split(2)`) + `rank_chunk_size=1` ép 8 micro-chunks/step cho `Det`/`OpenFirst` trong khi `EGI` chạy full batch 8.<br>2. Trên B200 (192 GB VRAM), **gỡ hoàn toàn dòng 118–119** khi chạy benchmark timing `E4`, đồng thời báo thêm bản **padded-batch `Table.judge`** và **`OpenFirst-Fast` (`ListSample`)** trong `Table 9` mới. Giữ 1 chú thích minh bạch rằng các run A30/3090 dùng micro-chunking cho kết quả toán học giống hệt nhau (bit-equivalent distribution). |
| **F-5** | **Thiếu số `M3` / `LFstart2` cho `T4/T7` & mơ hồ `T6`** | `criteria.tex:13-21` | 1. Thêm 2 hàng phụ ở cuối `Table 13` (hoặc bảng phụ Appendix) báo đầy đủ `Acc`, `R@8`, `#Ans`, `SVP`, `Rep4` và paired 95% CI của `OpenFirst − M3` và `OpenFirst − LFstart2` để độc giả kiểm chứng trực tiếp `T4` và `T7`.<br>2. Ghi tường minh quy tắc `T6`: *"mean repeated 4-gram fraction $< 0.02$ (and verify whether the upper 95% CI bound is also $< 0.02$)"*.<br>3. Sửa câu `appendix.tex:120` (*"Dream meets all seven prespecified criteria"*) thành *"Dream meets all seven Table~\ref{tab:criteria} criteria, while missing two auxiliary thresholds: open-position entropy ratio (`75% [58,96]` vs.\ `<80%`) and 24-prompt short-request compliance (`84.6%` vs.\ `≥85%`)."* |
| **F-6** | **Bất đồng bộ Section 4.3 (`+0.82/+0.86`) vs Table 2/6 (`+0.96/+1.12`)** | `findings.tex:51` vs `factors.tex:11,16` | Thêm chú thích chéo 1 câu ở Section 4.3 và caption `Table 6`: Section 4.3 là thí nghiệm can thiệp `hot0` (top-8, canvas 64, 2 seeds, đối chiếu `lead` 5 seeds), còn `Table 2/6` là `beta0` (top-16, canvas 46, 5 seeds); và dùng `prior16` (`E7`) để báo hiệu sạch `beta0 − prior16` trên đúng cùng canvas 46. |

---

### 4.2. LaTeX Sẵn sàng Dán vào Bài (Verified Directly from Source Code)

#### (A) Công thức đóng cho `Eq. (5)` (`src/rcd_sampler.py:282-351, 525-595, 725-728` + `m3lf/policy.py:48-59` + `first.py:34-46`)

```latex
\paragraph{Closed-form order policy (Eq.~\ref{eq:order}).}
We partition the vocabulary into four disjoint role sets: mask ($\mathcal{V}_{\mathrm{MASK}}$), stop ($\mathcal{V}_{\mathrm{STOP}}$), formatting/whitespace/special ($\mathcal{V}_{\mathrm{FMT}}$), and lexical content ($\mathcal{V}_{\mathrm{LEX}}$).
At decoding step $t$ with current canvas $x^{(t)} \in \mathcal{V}^{L'}$ and open mask set $\mathcal{M}_t = \{i : x^{(t)}_i = \textsc{mask}\}$, let $B_t = \min(\{j \notin \mathcal{M}_t : x^{(t)}_j \in \mathcal{V}_{\mathrm{STOP}}\} \cup \{L'\})$ be the index of the earliest committed stop token.
From the current logits at temperature $0.6$, let $c_i = \max_v p_i^{\mathrm{raw}}(v)$ be the \emph{pre-nucleus} maximum token probability, and let $e_i = \sum_{v \in \mathcal{V}_{\mathrm{STOP}}} p_i^{\mathrm{nuc}}(v)$ and $\ell_i = \sum_{v \in \mathcal{V}_{\mathrm{LEX}}} p_i^{\mathrm{nuc}}(v)$ be the \emph{post-nucleus} (top-$p = 0.95$) stop and lexical probabilities.
Define effective pre-boundary lexical mass $\tilde{\ell}_j = \ell_j$ if $j \in \mathcal{M}_t$ and $\tilde{\ell}_j = \mathbb{I}[x^{(t)}_j \in \mathcal{V}_{\mathrm{LEX}}]$ otherwise, for $j < B_t$ (and $0$ for $j \ge B_t$).
The normalized stop-exposure penalty for $i \in \mathcal{M}_t$ is
\begin{equation}
  r_i = \mathbb{I}[i < B_t]\,\frac{e_i \sum_{j = i+1}^{B_t - 1} \tilde{\ell}_j}{D_t},
  \qquad
  D_t = \max\!\Bigl(1,\; \sum_{j = 0}^{B_t - 1} \tilde{\ell}_j\Bigr).
  \label{eq:exposure}
\end{equation}
Let $i_0 = \min \mathcal{M}_t$ be the leftmost masked position.
The base position score is $u_i = c_i / 0.15 - 18\,r_i$.
While $i_0 < 16$ and no stop token is committed before $i_0$ (i.e., $i_0 < B_t$), we enforce left-to-right prefix completion by shifting $\tilde{u}_{i_0} = u_{i_0} + 32$ and $\tilde{u}_j = u_j - 32$ for all other $j \in \mathcal{M}_t$ with $j < 16$ (leaving $\tilde{u}_j = u_j$ for $j \ge 16$).
Given $k_t$ positions to unmask, the base subset distribution over $S \subseteq \mathcal{M}_t$ with $|S|=k_t$ is
\begin{equation}
  q_0(S) = \frac{\exp\!\bigl(\sum_{i \in S} \tilde{u}_i\bigr)}{\sum_{|S'|=k_t}\exp\!\bigl(\sum_{i \in S'} \tilde{u}_i\bigr)}.
  \label{eq:order}
\end{equation}
From step $t \ge 3$ onward, we enforce a leftmost-progress floor via KL projection:
\begin{equation}
  q_t = \arg\min_{q}\,\mathrm{KL}(q \,\|\, q_0)
  \quad\text{s.t.}\quad
  \mathbb{E}_q\!\bigl[\ell_{i_0}\mathbb{I}[i_0 \in S]\bigr] \ge \eta\,\ell_{i_0}^2\,\mathbb{I}[i_0 < B_t],
  \label{eq:floor}
\end{equation}
with $\eta = 0.05$. Because $\ell_{i_0}$ is constant on $\{S : i_0 \in S\}$, when $\ell_{i_0} > 0$ and $i_0 < B_t$ this constraint simplifies to $q_t(i_0 \in S) \ge \tau_t \triangleq 0.05\,\ell_{i_0}$ (smoothly vanishing as $\ell_{i_0} \to 0$).
Let $p_0 = q_0(i_0 \in S)$. Whenever $p_0 < \tau_t$, the exact KL projection rescales the two events without distorting conditional probabilities:
\begin{equation}
  q_t(S) =
  \begin{cases}
    q_0(S)\,\dfrac{\tau_t}{p_0}, & i_0 \in S, \\[6pt]
    q_0(S)\,\dfrac{1-\tau_t}{1-p_0}, & i_0 \notin S,
  \end{cases}
\end{equation}
and $q_t = q_0$ otherwise. Both $q_0$ and exact conditional sampling of $S \sim q_t$ run in $O(k_t |\mathcal{M}_t|)$ time via suffix dynamic programming in log-space.
```

#### (B) `Algorithm 1` Đã Sửa Hết Lỗ hổng (gọn 1 cột, sẵn sàng đưa vào Trang 5 của thân chính)

```latex
\begin{algorithm}[t]
\caption{\ours{} (and \ours{}-Fast).}
\label{alg:openfirst}
\begin{algorithmic}[1]
\Require prompt $x_{\mathrm{in}}$, drafts $K{=}8$, $T{=}4$, $\beta{=}2.5$, reference length $L$ and sequence budget $B$ ($256$ closed / $512$ open)
\State Run $1$ forward pass on $[x_{\mathrm{in}}, \textsc{mask}^L]$ to obtain position-0 logits $z$ ($R \gets 1$)
\State $V \gets$ up to $16$ non-stop tokens among top-$512$ of $\operatorname{softmax}(z)$ with cumulative mass $<0.95$
\If{$|V| \ge 2$}
  \State Complete $V_{1:\min(8,|V|)}$ via 2 greedy passes on $16$ masks (pos.\ 1, then parallel fill); truncate at first stop or $12$ tokens; update $R$
  \If{fewer than half stop in strictly $<12$ tokens}
    \State $V \gets V_{1:\min(8,|V|)}$, \quad $s(v) \gets 0\;\;\forall v \in V$ \hfill $\triangleright$ \emph{open-ended regime}
  \Else
    \State Complete remaining $V_{9:|V|}$ identically; update $R$
    \State Compute $\ell_1,\ell_2$ (single-item checks) and $\ell_3 = \tfrac{1}{2}(\ell_3^{\to}+\ell_3^{\leftarrow})$ (deduplicated forward/reverse list check); update $R$
    \State $s(v) \gets \tfrac{1}{3}\sum_{j=1}^3 \operatorname{clip}(\ell_j(v), -6.9, 6.9)$ \hfill $\triangleright$ \emph{Eq.~\eqref{eq:check}}
  \EndIf
  \State $q(v) \propto \exp(z(v)/T + \beta s(v))$ over $v \in V$ \hfill $\triangleright$ \emph{Eq.~\eqref{eq:open}}
\EndIf
\If{\textbf{\ours{}-Fast} \textbf{and} closed regime \textbf{and} $|V|\ge 2$}
  \State \Return $K$ independent draws from the stored greedy completions with probability $q(v)$ \hfill $\triangleright$ \emph{stops at $R$ seqs}
\EndIf
\State $N \gets \lfloor (B - R) / K \rfloor$; \quad $L' \gets L - 2\lceil R/K\rceil$
\State Initialize $K$ masked canvases of length $L'$ and decode for $N$ steps ($2$ tokens/step, $T{=}0.6$, top-$p{=}0.95$):
\State \quad \textbf{Step $1$:} Run reference pass on $L'$ masks; for each draft $k$, keep an immediate stop if drawn, else replace token $0$ by an independent draw from $q$ (if $|V|\ge 2$), and commit position $0$ together with one position $\ge 16$ via Eq.~\eqref{eq:order}.
\State \quad \textbf{Steps $2\ldots N$:} Fill the remaining $L'-k_1$ masks using Eq.~\eqref{eq:order}--\eqref{eq:floor} (left-to-right prefix up to $16$ tokens, then stop-penalized confidence order).
\end{algorithmic}
\end{algorithm}
```

#### (C) Companion Metrics cho `Eq. (7)` (Conditional `m ≥ 2`, Collision Index, 88-item `R@8` & Micro-Recall)

```latex
\paragraph{Decomposing equal-hit coverage and multi-answer recall.}
Because $U(0)=0$ and $U(1)\equiv 1$ in Eq.~\eqref{eq:equal}, any question--seed pair with $m=\min(h_1,h_2) \le 1$ contributes identically zero, mechanically shrinking unconditional equal-hit differences toward zero on harder questions.
We therefore report three companions alongside unconditional $\Delta_{\mathrm{eq}}$:
(i) the eligible-pair rate $\rho_{\ge 2} = \mathbb{P}(m \ge 2)$ and the \emph{conditional} equal-hit difference
\begin{equation}
  \Delta_{\mathrm{eq}\mid m\ge 2}
  = \mathbb{E}\!\bigl[U_1(m) - U_2(m) \mid m \ge 2\bigr],
\end{equation}
(ii) the unbiased within-question \emph{collision index} (conditional repeat probability among two distinct correct draws, defined when $h \ge 2$):
\begin{equation}
  \widehat{\mathrm{Col}} = \frac{\sum_g n_g(n_g - 1)}{h(h-1)},
  \qquad
  \widehat{N}_{\mathrm{eff}} = \widehat{\mathrm{Col}}^{-1},
\end{equation}
and (iii) both \emph{multi-answer macro-recall} $\mathrm{R@8}_{|G|\ge 2}$ restricted to the $88$ multi-answer CoverageQA questions (excluding the $7$ single-answer questions where $\mathrm{R@8}$ collapses to $\mathrm{Pass@8}$) and \emph{micro-recall} $\mathrm{R@8}_{\mathrm{micro}} = \sum_i |\widehat{G}_i| / \sum_i |G_i|$.
```

#### (D) Đạo hàm Độ phủ theo $\beta$ ($\partial D_K / \partial \beta$) — Sẵn sàng thêm vào `Objective and sensitivity` (`details.tex:30-37`)

```latex
\paragraph{Coverage derivative with respect to $\beta$.}
Conditioning on sampling the opening from $q(v) \propto p_T(v)\exp(\beta s(v))$ (with non-stop probability $\alpha = 1 - p_{\mathrm{stop}}$ independent of $\beta$), let $c_g(v)$ be the conditional probability that a continuation starting with token $v$ yields accepted answer group $g$, so $a\pi_g = \alpha \sum_{v \in V} q(v) c_g(v)$ and expected accuracy is $a = \sum_g a\pi_g$.
Differentiating Eq.~\eqref{eq:coverage} via $\partial q(v)/\partial\beta = q(v)\bigl(s(v) - \mathbb{E}_q[s]\bigr)$ gives
\begin{equation}
  \frac{\partial D_K}{\partial \beta}
  = \alpha K \sum_g \bigl(1 - a\pi_g\bigr)^{K-1}\,\operatorname{Cov}_q(s, c_g).
  \label{eq:dk_dbeta}
\end{equation}
Eq.~\eqref{eq:dk_dbeta} explains the empirical accuracy--coverage trade-off (Table~\ref{tab:steps}): accuracy rises whenever $\operatorname{Cov}_q(s, \sum_g c_g) > 0$, but coverage $D_K$ weights each answer group $g$ by its \emph{unsampled probability} $(1 - a\pi_g)^{K-1}$.
If the verifier favors already-common answers (small $(1 - a\pi_g)^{K-1}$) while assigning lower scores $s(v)$ to rare tail answers such as \emph{Tesla} (large $(1 - a\pi_g)^{K-1}$), then $\partial D_K/\partial\beta$ turns negative even while accuracy continues to improve.
```

---

### 4.3. Danh sách Toàn bộ Code–Prose Discrepancies Phải Sửa & Cấu trúc Anonymous Artifact Release Package

| Vị trí | Sai lệch hiện tại | Cách sửa chuẩn xác |
| :--- | :--- | :--- |
| `m3plus/verdict.py:11` / `openfirst.py:28` | `TAIL` cố định chỉ strip `"Only provide the answer..."`, bỏ sót `End ∈ {I, F, N}` trên 19/20 câu `b=1` ở `Table 17`. | Dùng regex strip mọi đuôi `Only provide ... without explanation or punctuation.` + ghi chú rõ cho bản chạy cũ & sửa sạch trên `natprefix_60`. |
| `details.tex:39-44` | Thiếu định nghĩa đóng cho $r_i$, $D_t$, 4-tier role (`ROLE_LEX` vs `1-e`), pre- vs post-nucleus, tắt floor khi $i_0 \ge B_t$, cơ chế `+32/-32` của `Lead-16`. | Thay bằng đoạn LaTeX Mục 4.2(A). |
| `method.tex:31-35` | `Eq. (2)` không ghi rõ $\ell_3$ trung bình forward/reverse **trước** khi clip. | Sửa `Eq. (2)` kèm 1 dòng định nghĩa $\ell_3(v) = \tfrac{1}{2}(\ell_3^\to + \ell_3^\leftarrow)$. |
| `algorithm.tex:1-25` | Lỗ hổng `V: 16→8`, cache `z` vs pass mới trên canvas $L'$, `2N` vs `2N-1`, `len < 12` vs "within 12". | Thay bằng `Algorithm 1` Mục 4.2(B). |
| `b200_arms.py:92-99` | `BaseTable.finish` cắt thêm `\n` nhưng `Table.__init__` không lọc `\n` khỏi `V`. | Lọc token decode ra toàn whitespace/newline khi `mode == PLAIN` hoặc ghi rõ vào Appendix & kiểm tra số lần xuất hiện `'-'` trên Base. |
| `b200_arms.py:118-119` | `rank_chunk_size=1` + `split(2)` bóp latency `Det`/`OpenFirst` trên B200. | Bật điều kiện `if vram_gb < 32:` (như `m3lf/run.py:95`!) để B200 chạy full batch 8 công bằng. |
| `supplement_3090/audit_group_a.py:37` | `NEAR_IDS = {"covqa_016", "covqa_018", "covqa_019"}`. | Sửa thành `{"covqa_016", "covqa_057", "covqa_128"}`. |
| `supplement_3090/supplement_arms.py:338-355` | `ar_openfirst` tắt `use_cache=False` và chạy `batch=1`. | Bật `use_cache=True` + batched prefill cho `ASK` & `LIST` (`E11`). |
| `supplement_3090/supplement_arms.py:482-521` | `llada2_openfirst` không trừ `look_rows` (`saved_rows=0`) và lệch pre/post-sample rank. | Trừ ngân sách tương ứng và thêm control `llada2_det_prerank` (`E12`). |
| `appendix.tex:42` | *"Algorithm 1 of Jeon et al."* | Mở PDF gốc `arXiv:2609.34509` xác minh `Section 6.2` (theo kiểm tra Astra) và cập nhật đúng section pointer. |
| `overleaf_paper/` comments | Chứa `gop`, `partner`, `lfcode/night/b200/`, `docs/v3.4.3_...` | Xóa sạch mọi comment nội bộ bằng script vệ sinh trước khi build gói nộp ẩn danh. |

**Cấu trúc Anonymous Artifact Release Package (`acl2027_artifact/`, nộp ẩn danh qua Anonymous GitHub / ARR supplementary `.zip`):**
```text
acl2027_artifact/
├── README.md                      # Môi trường, checkpoints (exact HF commit hashes), lệnh tái lập từng Table/Fig
├── PREREG_LOCKS.json              # SHA-256 của openfirst.py, openbranch.py, tất cả splits (covtest, newq2rest, natprefix_60, short_test_30, newopen)
├── configs/
│   ├── protocol_acl2027.yaml      # Exact prompt templates, few-shot examples, judge rubrics (3 LLM + human)
│   └── split_manifest.json        # IDs chuẩn cho dev/val/test/holdout + overlap audit flags
├── data/
│   ├── natprefix_60.jsonl         # Bộ Natural-Prefix Diagnostic mới + human validation metadata
│   ├── non_terse_30.jsonl         # Bộ conversational-preamble probe
│   ├── short_answer_24.jsonl & short_test_30.jsonl
│   └── newq2_dev120_and_rest63.jsonl (kèm audit manifest)
├── src/
│   ├── decoders/{openfirst.py, openbranch.py, listsample.py, rcd_order.py, ar_openfirst.py, baselines_wrapper.py}
│   └── eval/{metrics_coverage.py, metrics_open.py, stats_bootstrap.py, regression_check_tables.py}
└── outputs_summary/               # Per-question JSONL gọn (không cần weights) + script regenerate Fig 1–6 & Table 1–17
```

---

## 5. Kế hoạch Viết lại 8 Trang Self-Contained, Nâng cấp 6 Hình, Bảng biểu & `refs.bib`

### 5.1. Ngân sách Trang & Dòng Chi tiết (Đúng 8.0 Trang Tự Chứa Trước `Limitations`)

Chuẩn ACL 11pt 2 cột (`acl.sty`, A4): **~132 dòng văn bản tương đương / trang** (mỗi cột ~66 dòng). Để đưa `Algorithm 1`, 3 verification prompts, `Eq. (5)` đóng, `Eq. (7)` + `m≥2`, và kết quả `Natural-Prefix` + `Hold-out` + `ListSample` + `OpenBranch` vào **đúng 8 trang**, cần cắt các câu hỏi tu từ dàn trải và nén bảng biểu thông minh:

| Trang | Cột / Phân bổ không gian | Nội dung bắt buộc & Chuyển từ Appendix lên Main |
| :---: | :--- | :--- |
| **Trang 1** | Tiêu đề + Abstract (~28d) + **Sec. 1 Introduction** (~78d) + **Box 4 Contributions** (~22d) | Mở đầu bằng ví dụ *iron* (LLaDA + Dream); định nghĩa *Answer Collapse* & nối trực tiếp vào **Homogenization / Knowledge Collapse**; tóm tắt 3 trục nhân quả (*Where / When / Trust*), `OpenFirst` / `OpenFirst-Fast`, và 4 Contributions sắc gọn. *(Đẩy `Fig. 1` lên đầu Trang 2 như hiện tại.)* |
| **Trang 2** | **`Fig. 1`** (2 cột, cao ~28% trang) + **Sec. 2 Related Work** (~45d) + **Sec. 3 Problem Setup & Metrics** (~50d) | `Related Work` cô đọng 4 đoạn ngắn (bổ sung `Yeom et al.`, `Che et al.`, `Prism`, `Wu et al.`, làm rõ khác biệt ngay tại đây). `Sec. 3` gồm `Eq. (1)` ($D_K$), định nghĩa **`Eq. (7)` (equal-hit)** + **`m ≥ 2` conditional matched hits** + **88-item `R@8`** + `SVP` (ngắn gọn), đưa thẳng lên Main thay vì giấu trong Appendix! |
| **Trang 3** | **`Fig. 2`** (2 cột, cao ~34% trang — **nâng cấp thành 3 panel**: Natural-Prefix Heatmap + Timing Curve có Accuracy & Inset + `2×2` Step 31/32 Decomposition) + **Sec. 4.1 Where to Explore** (~55d) | Trình bày kết quả chính trên **`natprefix_60`** (không explicit prefix, cân bằng $|G|$, 5 seeds) trước, rồi mới nêu đối chiếu với explicit-prefix (`shared_prefix_40` ở Appendix) để chứng minh hiệu ứng không do vi phạm ràng buộc! |
| **Trang 4** | **Sec. 4.2 When to Commit** (~45d) + **Sec. 4.3 Generation–Verification Asymmetry & First-Token Sufficiency** (~55d) + **Table 1 gọn (Diagnostic Summary)** hoặc mini-table `Table 8` (~28d) | Trình bày đường cong `when1..32` + kết quả **`2×2` Step 31/32 Causal Replay** (`E8`) + phân tích *Generation–Verification Asymmetry* (`AUC 76.2/88.3% vs 67.1/60.6%`, **First-Token Sufficiency `91.2/90.4%`** và tiên đoán trước `MAE 1.2 pp / 0.05 #Ans`). |
| **Trang 5** | **Sec. 5 Method: Verifiability-Gated Branch Decoding (`OpenFirst`, `OpenFirst-Fast`, `OpenBranch`)** (~72d) + **`Algorithm 1`** (1 cột gọn, ~28d) + **Verification Prompts Box** (1 cột gọn, ~16d) + **`Eq. (2), (3), (5)` đóng** (~20d) | **Điểm ăn điểm Clarity & Reproducibility lớn nhất:** Độc giả đọc hết Trang 5 là **cài đặt lại được 100% `OpenFirst`, `OpenFirst-Fast` và `Eq. (5)`** mà không cần lật Appendix! Trình bày hợp nhất 2 chế độ qua *Verifiability Gate*, công thức đóng `Eq. (5)` (Mục 4.2A), 3 prompts nguyên văn trong 1 hộp nhỏ, và đoạn ngắn về `OpenBranch` (entropy trigger $\tau_H$). |
| **Trang 6** | **`Table 1` (Main Results — CoverageQA + InfChat, 5 seeds, chuẩn hóa `top-p` & Holm markers)** (2 cột, ~32% trang) + **Sec. 6.1 Setup, Fair Baselines & Hold-Out Protocol** (~35d) + **Sec. 6.2 Main Results & Fresh Hold-Out (`E6`)** (~55d) | Công khai minh bạch *adaptive reuse* trên `covtest`/`inftest` ngay ở Sec. 6.1 và trình bày song song kết quả **Fresh Blind Hold-Out (`newq2rest` 63q/62q, `short_test_30`, `newopen` 60p)** + đối chứng `top-p=0.95` (`E5`) + Base models (đủ 5 seeds) + `AR + OpenFirst` (`E11`). |
| **Trang 7** | **`Fig. 3`** (2 cột, cao ~32% trang — **gộp 2 panel đắt giá**: *(Left)* Wall-Clock Pareto Frontier B200 sau khi sửa `rank_chunk_size=1`, nổi bật `OpenFirst-Fast` vượt `EGI` về tốc độ lẫn `Acc`; *(Right)* `K`-scaling `1..40` có CI bands) + **Sec. 6.3 Ablations, `OpenFirst-Fast` vs Full & `Position × Verification`** (~60d) + **`Table 2` (Ablation + `ListSample` + `Checked-EGI`)** (1 cột, ~28d) | Chốt hạ trọn vẹn câu chuyện `ListSample` (`OpenFirst-Fast` thắng tốc độ ở closed QA $b=1$; Full thắng ở Base & $b>1$), `beta0 − prior16` trên cùng canvas 46, và `Position × Verification` (`E9`). *(Đẩy ví dụ *Toyota/Chrysler* `fig_method` xuống làm hình minh họa gọn 1 cột hoặc Trang 5 nếu đủ chỗ, hoặc ghép thành panel phụ; xem Mục 5.2.)* |
| **Trang 8** | **Sec. 6.4 Open-Ended Generation (`Eq. 5` Ablation + Blind/Human Judges)** (~42d) + **Sec. 6.5 Generalization: `OpenBranch` on Late-Branch & Conversational Prompts + Block-Diffusion (`LLaDA2.0-mini`)** (~45d) + **Sec. 7 Conclusion** (~25d) + bắt đầu **`Limitations`** (~20d, tràn sang Trang 9 tự do) | Trình bày sòng phẳng kết quả `E7` (nguồn gốc `+9.2/+7.6 pp` usable pairs trên InfChat), `A5/E13` human audit, Dream `84.6%` trên 24 câu ngắn + kết quả `short_test_30`, kết quả **`OpenBranch`** trên `natprefix_60` & `non_terse_30` (`E10`), và kết thúc gọn ở dòng ~580–610 của Trang 8! |

---

### 5.2. Đặc tả Thiết kế Lại 6 Hình (`Fig. 1–6`) & Tái cấu trúc Bảng biểu (`Table 1–17`)

#### Nâng cấp Hình vẽ (Tất cả: font in thực $\ge 8\text{ pt}$, palette Okabe-Ito thân thiện mù màu, xuất vector PDF chuẩn)
1. **`Fig. 1` (`fig_teaser.pdf`, Trang 2):**
   - Tách rạch ròi khung trái (*Single question example, Dream seed 404: 8/8 iron vs 5 metals*) và khung phải (*Mean over 95 CoverageQA questions × 5 seeds, **cả LLaDA lẫn Dream*** — hiện tại caption bỏ quên số LLaDA!).
   - Tăng cỡ chữ phụ từ `3.7–4.3 pt` lên **`≥ 8.0 pt`**; dùng ký hiệu `✓`/`✗` song song màu sắc.
2. **`Fig. 2` (`fig_first_token.pdf`, Trang 3 — NÂNG CẤP 3 PANEL):**
   - **Panel A (Left):** Heatmap trên **`natprefix_60`** (không explicit prefix, $n=25\text{–}30$ cho $b=1, 2$ và $n\ge 15$ cho $b\in\{3,4\}$, in rõ `(n=...)` ở mỗi hàng). Dùng **diverging colormap đối xứng quanh 0** (`RdBu_r` hoặc `PuOr_r`, có colorbar rõ ràng), chấm dứt lỗi tô cùng màu xám cho `-0.36`, `0`, `+0.08`.
   - **Panel B (Middle):** Đường cong `when1..32` trên `covtest` kèm **95% CI bands**, vẽ thêm đường phụ **Accuracy** (trục phải nét đứt) và **matched-hit `#Ans`**, kèm **inset zoom bước `28–32`** để tách các điểm đang dính nhau.
   - **Panel C (Right — MỚI):** Biểu đồ cột xếp chồng kết quả **`2×2` Step 31/32 Causal Replay (`E8`)** tách % đóng góp của *Context Preservation* vs *Continuation Adaptation* trên LLaDA & Dream.
3. **`Fig. 3` (`fig_method.pdf`, Trang 5 — hoặc rút gọn thành 1 hình 2-cột siêu sắc nét):**
   - **Sửa lỗi tổng `89%`:** Ghi tường minh thanh cuối `+11% (other tokens in top-512 / outside top-16)` để cột trái cộng đúng **`100%`** như cột phải.
   - **Sửa lỗi trộn nhiệt độ:** Tách nhãn cột 1 thành *Raw model prior ($T=1.0$)*, cột 2 thành *Flattened ($T=4.0$)* với chú thích trực tiếp tỷ số **`340:1 (T=0.6) → 2.4:1 (T=4.0)`**, cột 3 là *3-prompt mean clipped score $s(v)$ (`Eq. 2`)*, cột 4 là *OpenFirst $q(v)$*.
   - Thêm biểu tượng `✓`/`✗` cạnh mỗi tên hãng xe (và đóng khung nét đứt cho *Tesla* để minh họa trực quan verifier false negative!).
4. **`Fig. 4` (`fig_pareto_scaling.pdf`, Trang 7 — THAY THẾ & HỢP NHẤT `Fig. 4` cũ + `Fig. 6` cũ):**
   - **Panel A (Left — Fair Wall-Clock Pareto B200, `E4`):** Trục hoành = **Median wall-clock latency (s) trên B200 (batch 8 sạch, không `rank_chunk_size=1`)**, trục tung = `#Ans` (kích thước/màu điểm mã hóa `Acc` hoặc vẽ 2 subplot `Acc` & `#Ans` theo thời gian), gắn nhãn trực tiếp cho mọi decoder (`Det`, `TLC`, `TCT`, `DAEDAL`, `EGI (K=8,16)`, `Prism-Light`, `OpenFirst-Full`, **`OpenFirst-Fast`**) không chồng nhãn + thanh CI 95%.
   - **Panel B (Right — `Fig. 6` đưa lên Main!):** Đường cong `#Ans` theo $K \in \{1, 2, 4, 8, 16, 40\}$ với trục hoành ghi rõ **`Draws K (log scale)`**, kèm **95% CI bands** và đường gióng ngang chứng minh claim `8 draws OpenFirst > 40 draws Det` đồng thời minh bạch điểm `EGI` bắt kịp ở $K=40$.
   - *(Hình mũi tên Instruct vs Base `fig_story.pdf` cũ: sửa thứ tự **LLaDA → Dream → LLaDA Base → Dream Base**, gỡ chồng `EGI`/`TLC`, thêm CI, tăng font $\ge 8\text{ pt}$, đưa sang Appendix hoặc gộp vào `Fig. 1` nếu cần giữ tổng 4–5 hình ở Main cho thoáng!)*
5. **`Fig. 5` (`fig_predicted.pdf`, Appendix):**
   - Tách hình dạng & màu rõ ràng: **6 điểm prospective (no-check)** dùng hình thoi rỗng (ghi rõ `Prospective MAE = 2.12 pp`) vs **15 điểm retrospective** dùng hình tròn đặc (`Retrospective MAE = 0.80 pp`; tổng `1.18 pp / 0.055`), dùng `adjustText` hoặc jitter nhãn ở cụm `62–70%`, ghi rõ chú thích *"gold-scored offline expectation from stored candidate lists"*.

#### Tái cấu trúc Bảng biểu (`Table 1–17` → gọn, chuẩn hóa `LLaDA → Dream` mọi nơi)
- **`Table 1` (Main, Trang 6):** Giữ nguyên cấu trúc gọn nhưng **bổ sung 3 hàng quan trọng**: `TLC (top-p=0.95)`, `DAEDAL (top-p=0.95)` (hoặc cập nhật toàn bộ 5 block baselines sang bản `top-p` công bằng và đẩy bản raw sang Appendix!), và **`OpenFirst-Fast (ListSample)`**. Làm rõ quy ước ký hiệu: **chỉ in đậm khi dẫn đầu**, dùng `^\circ` trên **tất cả** cột có CI chứa 0 so với `OpenFirst` (tránh mơ hồ chỉ gắn `^\circ` ở 3 cột nhưng in đậm 6 cột), thêm cột `R@8_88` trong chú thích hoặc thay trực tiếp `R@8` bằng `R@8 (88 multi-answer)` + giữ 95q ở Appendix.
- **`Table 2` (Main, Trang 7 — Ablation + Position × Verification):** Gộp `Table 2` (`steps.tex`) và `Table 6` (`factors.tex`) thành 1 bảng duy nhất có **CI 95% ngay trong cột $\Delta$**, bổ sung dòng **`Prior16 (T=1, canvas 46)`**, **`Release1`**, **`ListSample (measured end-to-end)`**, và **`Checked-EGI (same canvas 46)`**.
- **`Table 3` (Appendix — Paired Differences):** Thêm **cột $p_{\text{adj}}$ (Holm)** ngay cạnh `R@8` và `SVP`; thêm **2 cột companion cho `Eq. (7)`**: `P(m≥2)` và `Δ#Ans | m≥2`; đảo lại thứ tự Base thành **`LLaDA Base` rồi `Dream Base`** cho khớp toàn bài!
- **`Table 4` (Main/Appendix — Fresh Blind Hold-Out `E6` + `OpenBranch` `E10` — BẢNG MỚI):** Tách gọn bảng kết quả **Preregistered Hold-Out** (`newq2rest` 63q/62q, `short_test_30`, `newopen` 60p) + `OpenBranch` trên `natprefix_60` & `non_terse_30`.
- **`Table 5` (`grid.tex`):** Đổi nhãn cột `written` → **`Synth-Dev (120q)`**, giữ nguyên ghi chú nguồn gốc.
- **`Table 7` (`open.tex`):** Bổ sung các hàng **`EGI + Eq.(5)`**, **`Prefix T=0.6 + Eq.(5)`**, **`OpenFirst (release1)`** (`E7`), thêm chú thích 1 dòng: *"`SVP` averages the per-batch product `Usable × Distance` (counting `U=0` batches as 0), which differs slightly from the product of marginal means."*
- **`Table 8` (`list.tex`):** Thêm cột `$n_{\text{list}}$` (`95, 95, 95, 94`), đổi thứ tự `LLaDA Base` trước `Dream Base`, ghi chú câu fallback của Dream Base.
- **`Table 9` (`cost.tex`):** Thay toàn bộ số liệu timing bằng **B200 fair batch-8 latency** (`E4`), bổ sung cột `Calls`, `Tokens/q`, hàng `OpenFirst-Fast`, `OpenFirst (padded judge)`, và `AR-OpenFirst (KV-cached)`.
- **`Table 12` (`left.tex`):** Bổ sung **`Qwen2.5-7B-Inst + OpenFirst`** và **`Llama-3.1-8B-Inst + OpenFirst`** (`E11`).
- **`Table 13` (`criteria.tex`):** Bổ sung số liệu `M3` & `LFstart2`, làm rõ `T6`, và ghi trực tiếp 2 tiêu chí phụ của Dream bị trượt.
- **`Table 16` (`partner.tex`):** Đổi `\label{tab:partner}` → `\label{tab:pilot_checks}`, bổ sung **đầy đủ model IDs & citations**: `inclusionAI/LLaDA2.0-mini`, `JetLM/SDAR-8B-Chat-b32`, `DeBERTa-v3-large` NLI (`0/76, 0/63`), `intfloat/e5-large-v2` ($\rho = 0.981$), `facebook/contriever` ($\rho = 0.919$).

---

### 5.3. Bảng Cập nhật `refs.bib` Chính xác

| Hạng mục | Citation keys / Bài báo | Hành động cụ thể |
| :--- | :--- | :--- |
| **1. Nâng cấp 9 `@misc` → `@inproceedings`** (đã có proceedings công khai) | `li2026daedal` (ICLR 2026), `ni2026flexibility` (ICML 2026), `kim2025rainbow` (ICLR 2026), `li2025samplesmart` (ICLR 2026), `xie2023selfevaluation` (NeurIPS 2023), `mudgal2024controlled` (ICML 2024), `wu2026taps` (NeurIPS 2026), `lamont2026odd` (NeurIPS 2026), `zhang2025verbalized` (ICML 2026) | Kiểm tra DOI/pages trên OpenReview/PMLR/NeurIPS Proceedings và nâng từ `@misc` sang `@inproceedings` đầy đủ. |
| **2. Sửa pointer sai tới `EGI`** | `jeon2026lcr` (`arXiv:2609.34509`) tại `appendix.tex:42` | Mở PDF gốc `arXiv:2609.34509` xác minh mục **Section 6.2** (thay vì *"Algorithm 1"*) và sửa nguyên văn ở `appendix.tex:42` + docstring `src/official_baselines/egi_paper.py:4`. |
| **3. Bổ sung 5 bài liên quan trực tiếp còn thiếu** | (1) **Yeom et al.** (*Answer First, Reason Later* — first-token/answer-first in dLLMs); (2) **Xu & Bouyarmane** (*Reveal Policies* — formal analysis of unmasking schedules); (3) **DiSE** (diffusion self-exploration/search); (4) **Diversity-Preserving SMC** for discrete diffusion; (5) **Re-evaluating Confidence Remasking** | Kiểm chứng chính xác arXiv ID, tác giả, venue (không bịa metadata!) trước khi thêm vào `refs.bib` và trích 1–2 câu định vị khác biệt trong Section 2. |
| **4. Thêm citations cho models ở `Table 16` & evaluators** | `LLaDA2.0-mini` (`inclusionAI/LLaDA2.0-mini`), `SDAR` (`JetLM/SDAR-8B-Chat-b32`), `e5-large-v2` (Wang et al.), `Contriever` (Izacard et al.), `DeBERTa-v3` (He et al.) | Bổ sung vào `refs.bib` và dẫn thẳng trong `Table 16` + Appendix. |
| **5. Giữ & kiểm tra `year = 2027`** | `fan2026canvas` (AAAI 2027), `hashemzadeh2026order` (ICLR 2027), `lin2026repair` (ICLR 2027) | Giữ `note = {To appear}` + `eprint` arXiv (đã xác minh là bài chấp nhận thật). |
| **6. Vệ sinh comment nội bộ** | `refs.bib:1-3, 92, 110, 146, 218, 249` | Xóa toàn bộ dòng có `The partner's list`, `docs/v3.4.3_...`, `Check before submission`. |

---

## 6. Kịch bản Rủi ro, Nhánh Quyết định (Plan A vs Plan B) & Dự báo Tăng điểm (`2.5 → 4.0+`)

### 6.1. Bảng Score-Lift Attribution (`2.5 / 5 → 4.0–4.5 / 5`)

| Gói công việc | Soundness (`2.5→`) | Novelty (`3.2→`) | Clarity (`3.5→`) | Repro (`2.7→`) | **ARR Overall Lift** | Vai trò vượt ngưỡng |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Điểm xuất phát (28/12/2026)** | **2.5** | **3.2** | **3.5** | **2.7** | **2.5 / 5** | Weak Reject Main / Borderline Findings |
| **Gói 1 — Forensic & Repro Closure (`E1`, Mục 4, `Algorithm 1`, `Eq. 5`, 8-page rewrite, `Fig. 1–6`, `refs.bib`)** | +0.35 | +0.05 | +0.65 | +1.30 | **+0.45 → 2.95** | Bắt buộc loại desk-level & reproducibility penalties |
| **Gói 2 — Unconfounded Causal Core (`E2` Natural-Prefix + `E8` `2×2` Step 31/32 Replay + `E9` `Pos × Verify`)** | +0.60 | +0.35 | +0.15 | +0.10 | **+0.45 → 3.40** | **Ngưỡng vượt `3.5` (Safe Findings / Borderline Main)** |
| **Gói 3 — Fresh Blind Hold-Out (`E6`: `B2a/b/c`) + Fair `top-p` (`E5`) + Human Audit (`E13`)** | +0.50 | +0.10 | +0.05 | +0.25 | **+0.35 → 3.75** | Xóa bỏ nghi ngờ *adaptive reuse* & baseline bias |
| **Gói 4 — `ListSample` (`OpenFirst-Fast`) + Fair B200 Wall-Clock Pareto (`E3, E4`) + `InfChat Eq. (5)` Ablation (`E7`)** | +0.35 | +0.25 | +0.10 | +0.10 | **+0.30 → 4.05** | **Ngưỡng vượt `4.0` (Clear Accept ACL 2027 Main)** |
| **Gói 5 — Generalization (`E10` `OpenBranch` + `non_terse_30`, `E11` `AR+OpenFirst` KV-cached, `E12` 5-seed Base + `LLaDA2.0-mini`)** | +0.20 | +0.35 | +0.05 | +0.05 | **+0.25 → 4.30** | Đẩy lên **Strong Clear Accept (`4.2–4.5`) / Oral candidate** |
| **Tổng dự kiến (Plan A hoàn tất)** | **4.5** | **4.3** | **4.5** | **4.5** | **4.2 – 4.4 / 5** | **Clear Accept — ACL 2027 Main** |

---

### 6.2. Cây Quyết định Khi Thí nghiệm Ra Kết quả Âm / Hỗn hợp (Pivot Playbook)

| Thí nghiệm | Kịch bản kết quả Âm / Hỗn hợp | Hành động Pivot trung thực mà vẫn giữ sức nặng ACL Main |
| :--- | :--- | :--- |
| **`E2` (`natprefix_60`)** | (a) Hiệu ứng đảo chiều yếu hơn explicit-prefix nhưng vẫn dương (CI>0 trên 1 model, borderline trên model kia); HOẶC (b) Không đảo chiều ở $b=3,4$ vì model không sinh tiền tố cố định. | **Với (a):** Kiểm tra ngay phân bố tiền tố mô hình *thực sự sinh ra* (model-induced empirical branch point $\hat{b}$ thay vì chỉ gold-list $b$!); báo song song gold-$b$ và empirical-$\hat{b}$. **Với (b):** Nếu $b=2$ đảo chiều mạnh còn $b\ge 3$ nhiễu, khoanh gọn claim thành *"early-divergence vs second-token natural prefixes"* và phân tích rõ sự khác biệt giữa gold branch point và model-internal prefix entropy. |
| **`E6` (`newq2rest` 63q / `short_test_30`)** | (a) `newq2rest`: `OpenFirst` vẫn thắng `Det/TLC/DAEDAL` mạnh, nhưng trên LLaDA `R@8` ngang `EGI` (như `covtest`); HOẶC (b) `short_test_30`: Dream vẫn quanh `83–84%` do 1–2 câu đơn đáp án/số học. | **Với (a):** Hoàn toàn bình thường & nhất quán! Nhấn mạnh **Pareto dominance** (`Acc +8–15 pp` vs `EGI` ở cùng/hơn `R@8`). **Với (b):** Không retune! Ghi nguyên số `83–84%`, trích lỗi cụ thể kiểu `15 × 8` để minh họa **correlated single-answer verification failure** (tăng giá trị trung thực + phân tích *failure mode*), và chỉ đề xuất (chứ không tune trên hold-out) một điều kiện *high-confidence bypass* ($p_{\max} > 0.95$) cho Future Work. |
| **`E10` (`OpenBranch`)** | `OpenBranch` định vị lệch $i^* \neq b$ trên >40% câu `non_terse_30` (ví dụ vấp vào từ phụ có entropy cao như `"Sure"` vs `"Certainly"` trước khi vào đáp án!). | **Đây là một phát hiện khoa học CỰC HAY cho ACL!** Biến nó thành **Section 6.5 Insight ("Syntactic vs Semantic Branch Points")**: entropy bề mặt nhầm lẫn giữa *stylistic preamble branching* (`Sure / Here / One`) và *semantic answer branching* — giải thích chính xác vì sao `EGI` (chọn max-entropy) tụt Accuracy thảm hại và tại sao cần định vị *semantic branch point* trong tương lai! |
| **`E3` (`ListSample`)** | `ListSample` **vượt nhẹ** `OpenFirst-Full` trên cả `covtest` lẫn `newq2rest` (Instruct), nhanh gấp 3×! | **Không phải kết quả âm — đây là VŨ KHÍ TỐI THƯỢNG!** Định vị **`OpenFirst-Fast` (`ListSample`)** là bộ giải mã khuyên dùng cho short-answer QA ($b=1$, nhanh hơn cả `EGI`), còn **`OpenFirst-Full`** là bộ giải mã tổng quát cho Base models, $b>1$, và open-ended (`Infinity-Chat`). |
| **`E5` (`B1` `top-p=0.95`)** | Bật `top-p=0.95` làm `TLC`/`DAEDAL` tăng `+0.15–0.25` `#Ans` hoặc `+1–2 pp` `Acc`, thu hẹp khoảng cách với `OpenFirst`. | Cập nhật thẳng `Table 1` sang bản `top-p` công bằng (thậm chí mạnh hơn vì công bằng 100%). Ngay cả khi `TLC_topp` lên `~1.45 / 1.70`, `OpenFirst` (`1.87 / 2.27`) vẫn giữ khoảng cách lớn về `#Ans` và `equal-hit` — đồng thời ta có thêm insight kỹ thuật hữu ích cho cộng đồng dLLM về tác hại của việc tắt truncation trong code phát hành. |
| **`E7` (`InfChat Eq. 5`)** | `EGI + Eq. (5)` đạt `SVP` & `Usable%` ngang `OpenFirst` trên `Infinity-Chat`! | **Quá tốt cho câu chuyện Analysis-First!** Điều đó chứng minh 100% giả thuyết cơ chế: trên open-ended, **cơ chế giải cứu không phải phép màu riêng của `OpenFirst` mà là nguyên lý `Eq. (5)` + tránh cắt sớm**, vốn tương thích cắm-là-chạy (*plug-and-play*) với cả `EGI` lẫn `OpenFirst`! |
| **`E11` (`C1` `AR+OpenFirst`)** | `Qwen2.5-7B-Inst + OpenFirst` (có KV-cache) đạt `Acc/#Ans` cao hơn cả `Dream + OpenFirst` và nhanh hơn về wall-clock giây! | **Tuyệt đối không giấu hoặc nói quá ưu thế tốc độ dLLM!** Trình bày trung thực: (1) nguyên lý *branch-point exploration + completion verification* tổng quát sang cả AR; (2) dLLM chỉ có lợi thế *số bước tuần tự* (2-pass completion & 2-pass `LIST` thay vì $O(L)$ bước tuần tự của AR), còn về wall-clock hiện tại AR vẫn hưởng lợi lớn từ KV-cache trưởng thành (trùng khớp với thực tế cộng đồng NLP 2026–2027, khiến reviewer đánh giá cực cao độ khách quan!). |

---

### 6.3. So sánh Plan A (Clear Accept Main) vs Plan B (Lean Strong Main / Safe Findings)

| Khía cạnh | **Plan A — Full Clear Accept (ACL 2027 Main)** | **Plan B — Lean Strong Main / Safe Findings** |
| :--- | :--- | :--- |
| **Phạm vi thí nghiệm** | **Đủ `E1–E13`** (toàn bộ `Natural-Prefix` 5 seeds, `ListSample`, Fair B200 Pareto + `Prism-Light`, `B1`, `B2a/b/c` 5 seeds, `InfChat Eq. 5`, `2×2` Step 31/32 Replay, `Pos×Verify`, `OpenBranch`, `AR+OpenFirst` KV-cached, 5-seed Base + `LLaDA2.0-mini`, Human Audit). | **Cốt lõi `E1, E2` (3 seeds), `E3, E4` (timing + `Checked-EGI`), `E5` (`B1` 3 seeds), `E6` (`B2a/b` 2–3 seeds + `B2c` nếu có), `E7` (`B3` + `EGI+Eq.5`), `E8` (`2×2` replay 2 seeds), `E13` (human audit gọn 50+50 mẫu).** Bỏ `E9` full factorial, `E10` (`OpenBranch`), `E12` (`C2b` `LLaDA2.0-mini`). |
| **Tổng thời lượng GPU** | **~16–18h trên 1× B200** + ~12h song song trên local `3090 + A4000` (hoàn thành gọn trong **5–7 ngày**). | **~8–10h trên 1× B200** (hoặc ~28h trên `3090` nếu không có B200) — hoàn thành trong **3–4 ngày**. |
| **Thời gian viết lại & kiểm định** | 4–5 ngày (8 trang self-contained, vẽ lại 5–6 hình, human audit 2 người). | 3 ngày (8 trang self-contained, sửa lỗi hình & bảng trọng yếu). |
| **Dự báo điểm ARR** | **`4.0 – 4.5 / 5`** (Clear Accept Main, xác suất đậu Main ~75–85%). | **`3.5 – 4.0 / 5`** (Borderline–Weak Accept Main / Strong Accept Findings, xác suất đậu Main ~45–55%, Findings ~90%). |
| **Điều kiện kích hoạt chuyển từ Plan A → Plan B** | Mặc định chạy Plan A nếu còn **$\ge 10$ ngày** và có quyền chạy B200 ($\ge 20\text{h}$). | Chuyển sang Plan B nếu mất quyền B200 (chỉ còn 3090), hoặc còn **$< 7$ ngày** trước deadline, hoặc coauthor giao `merged/`/`newopen.jsonl` trễ hơn Ngày 5. |

---

## 7. Playbook Rebuttal & 10 Câu hỏi Sát thủ ACL 2027

### Q1. *`ListSample` shortcut: "Nếu 91% bản nháp trùng greedy completion và `List only` đạt y hệt kết quả chính ở 26% ngân sách, tại sao không bỏ luôn 184 chuỗi diffusion phía sau?"*
- **Luận cứ trả lời:** Chúng tôi coi đây là một **phát hiện định lượng quan trọng** chứ không phải khuyết điểm: trên câu hỏi ngắn $b=1$ (CoverageQA), tính *First-Token Sufficiency* cho thấy completion 2 bước đã xác định đáp án ở `90.4–91.2%` trường hợp, nên biến thể **`OpenFirst-Fast` (`ListSample`)** là điểm vận hành tối ưu về tốc độ–chất lượng (đạt cùng `Acc/#Ans` nhưng chỉ dùng `~67` seqs và nhanh hơn cả `EGI` trên B200). Tuy nhiên, `OpenFirst-Full` (diffusion continuation) là **bắt buộc** trong 3 chế độ mà `ListSample` thất bại: (i) **Base models** (`LLaDA Base` tăng `+0.14 [0.03, 0.25]` `#Ans` nhờ diffusion hoàn thiện tốt hơn 2-pass greedy), (ii) **câu rẽ nhánh muộn $b>1$** (`natprefix_60`), và (iii) **văn bản mở (`Infinity-Chat`)**, nơi completion 16 token bị cắt cụt và chuỗi diffusion `Lead-16 + Eq. (5)` là cơ chế duy nhất giảm bản hỏng từ `24–33%` xuống `4.5–6.3%`.
- **Bằng chứng phải trích:** `Table 2` (dòng `OpenFirst-Fast` đo end-to-end), `Fig. 4 Left` (Pareto latency B200), `Table 1/Appendix` (`LLaDA Base` `+0.14`), và `Table 7` (`Infinity-Chat` broken rate).
- **Nhánh dự phòng:** Nếu trên `natprefix_60` $b>1$, `OpenFirst-Full` cũng chỉ ngang `ListSample` (vì token 1 không phải branch point) → nhấn mạnh sự phân vai theo `OpenBranch` (nơi diffusion chạy tới $i^*$ rồi mới lập bảng) và `Infinity-Chat` + `Base`.

### Q2. *Explicit-prefix confound: "Thí nghiệm branch point (`Table 17`) có 18/19 (LLaDA) và 18/18 (Dream) câu `b > 1` ghi sẵn `'starts with...'` — các bạn chỉ đang đo việc mô hình vi phạm ràng buộc đề bài?"*
- **Luận cứ trả lời:** Phản biện hoàn toàn chính xác đối với bộ chẩn đoán 40 câu ban đầu; chúng tôi đã bổ sung tập **`natprefix_60`** (không chứa bất kỳ mệnh đề `"starts with..."` nào, cân bằng phân bố $|G|$ giữa các nhóm, 5 seeds, kiểm định nhân sự 100%, sửa regex strip `TAIL`). Trên `natprefix_60`, hiệu ứng đảo chiều vẫn tái lập vững chắc cả ở raw `#Ans` lẫn **matched-hit (`m ≥ 2`)**, tách biệt hoàn toàn ảnh hưởng của branch point tự nhiên khỏi lỗi vi phạm ràng buộc tiền tố tường minh (vốn được giữ lại ở Appendix như một đối chứng giải thích phần sụt `Acc` mạnh hơn khi có constraint).
- **Bằng chứng phải trích:** `Fig. 2 Left` (`natprefix_60` heatmap + planned contrasts + cross-position interaction CI), human-audit FN rate của `natprefix_60`.
- **Nhánh dự phòng:** Nếu trên `natprefix_60`, mức chênh `b ≥ 2` nhỏ hơn nhưng vẫn dương (CI>0 ở `b=2`) → ghi nhận trung thực rằng hiệu ứng trên `shared_prefix_40` là tổng của *(i) branch-point alignment* (xác nhận trên `natprefix_60`) cộng *(ii) explicit-constraint penalty*.

### Q3. *Adaptive reuse & 47/95 overlap: "Các bạn đã chạy nhiều đời thuật toán trên chính 95 câu test CoverageQA (và 47/95 là câu trùng alias nước với dev). Làm sao tin không bị overfit?"*
- **Luận cứ trả lời:** Chúng tôi thừa nhận đầy đủ lịch sử *adaptive reuse* ở Section 6.1 & Limitations, và đóng hoàn toàn lỗ hổng này bằng **3 lớp bằng chứng độc lập**: (1) **Fresh Blind Preregistered Hold-Out (`E6`)** khóa SHA-256 trước khi mở trên `newq2rest` (63q, 0 trùng nguyên văn; báo cả 62q loại `newr_023`), `short_test_30` (30q niêm phong), và `newopen` (60p) — chạy đúng 1 lần, 0 chỉnh tham số; (2) **Phân tầng loại contamination (`92q`)** trên `covtest` thay đổi độ phủ $< 0.02$ đáp án; và (3) **Hồi quy kiểm soát `log |G_i|` và overlap** trên 95 câu cho thấy lợi ích matched-hit của `OpenFirst` vẫn dương có ý nghĩa thống kê trên nhóm `lower-overlap` (`+0.11 [0.02, 0.21]` LLaDA, `+0.26 [0.12, 0.43]` Dream) dù nhóm này có trung vị chỉ 8 đáp án (so với 26).
- **Bằng chứng phải trích:** `Table 4` (Hold-out `E6`), `Table 15` (`overlap.tex`), `contamination_audit.md`, `PREREG_HOLDOUT.md` SHA-256.
- **Nhánh dự phòng:** Nếu một nhánh trên `newq2rest` có biên hẹp hơn `covtest` → báo thẳng mức suy giảm thực nghiệm (*generalization gap*) để khẳng định hiệu ứng vẫn tồn tại và có ý nghĩa ngoài tập cũ.

### Q4. *LLaDA `R@8` `p_adj = 0.71` vs `EGI` & `EGI` bắt kịp ở `K = 40`: "Trên LLaDA, `OpenFirst` không vượt `EGI` có ý nghĩa thống kê về `R@8`, và tại `K=40` còn thấp hơn (`3.14` vs `3.24`)?"*
- **Luận cứ trả lời:** So sánh `R@8` tách rời khỏi `Accuracy` là phiến diện: trên LLaDA, `EGI` đạt `R@8 = 11.72` bằng cách **phá hủy `-9.58 pp` Accuracy (`53.92%` vs `63.50%`)**, còn trên Dream là **`-20.95 pp` (`46.89%` vs `67.84%`)** — tức gần một nửa số câu trả lời của `EGI` bị sai! Ở mọi điểm ngân sách thực tế ($K=8$), `OpenFirst` thống trị biên Pareto (vượt mạnh `Acc` lẫn `R@8` trước mọi baseline chính xác như `TLC/TCT/DAEDAL/SRD`, và vượt `+9.6/+21.0 pp Acc` trước `EGI`). Tại $K=40$, `EGI` bắt kịp `#Ans` chính xác như **Eq. (1)** và **`Eq. (dk_dbeta)`** dự đoán: khi $K$ đủ lớn, tập hỗ trợ rộng hơn (không bị verifier lọc mạnh như *Tesla*) sẽ từ từ lộ diện, đánh đổi bằng hàng loạt bản nháp sai ở mỗi lượt rút. Hơn nữa, trên `R@8` 88 câu đa đáp án và ở `K=8` tìm đáp án ngoài pool `Det`, `OpenFirst` vẫn vượt `EGI` `+0.21 [0.07, 0.34]` (matched `+0.15 [0.03, 0.27]`) trên LLaDA.
- **Bằng chứng phải trích:** `Table 1`, `Table 3` (Holm + `R@8_88`), `Fig. 4` (Pareto + `K=1..40`), `Eq. (dk_dbeta)`.
- **Nhánh dự phòng:** Nếu reviewer nhấn mạnh trường hợp ứng dụng *chỉ cần recall ở $K$ rất lớn* → đồng ý thẳng thắn và chỉ ra từ `Table 14` (`trade.tex`) rằng chỉ cần giảm $\beta = 2.5 \to 1.0$, `OpenFirst` ngay lập tức vượt `EGI` về cả `R@8` (`13.53` vs `11.72`) lẫn `Acc` (`58.36` vs `53.92`)!

### Q5. *Dream compliance `84.6% < 85%` & failure `15 × 8`: "Các bạn trượt ngay ngưỡng tiên định `85%` trên 24 câu ngắn và tự chấm bác sạch đáp án đúng của `15 × 8`?"*
- **Luận cứ trả lời:** Đúng — chúng tôi báo cáo minh bạch kết quả `84.6%` (thiếu đúng `2/384` bản nháp so với `85%`, trong khi các published baselines khác dao động `79.2–93.5%` với `EGI` chỉ `81.0%` và `SRD` `79.2%`) và đã xác định chính xác gốc rễ: trên câu hỏi số học đơn đáp án `"15 × 8"`, lỗi của self-verifier bác sai token đầu đúng trên cả 16 bản nháp. Chúng tôi kiểm định thêm trên bộ **`short_test_30` niêm phong (`E6`)** chưa từng mở để đánh giá độc lập. Quan trọng hơn, hiện tượng này làm rõ **ranh giới ứng dụng**: khi câu hỏi có đáp án duy nhất có tính suy luận/số học (hoặc xác suất top-1 gốc đã gần 1), việc làm phẳng $T=4$ + self-check tạo rủi ro sai đồng loạt (*correlated verification error*), là bài học thiết kế có giá trị trực tiếp cho người triển khai.
- **Bằng chứng phải trích:** `Table 4` (`short_test_30` hold-out `E6`), `BANG_CUOI` breakdown 24 câu ngắn (`short_num_04`), so sánh trực tiếp với `EGI (81.0%)` & `SRD (79.2%)`.
- **Nhánh dự phòng:** Nếu `short_test_30` Dream cũng ở `82–84%` → nhấn mạnh tính lặp lại của failure mode trên câu toán học đơn đáp án và trình bày bảng phân tầng compliance theo 5 loại tác vụ (`one_line_title`, `one_sentence`, `single_entity`, `numeric_qa`, `three_item_list`).

### Q6. *`AR + OpenFirst` & tính đặc thù của dLLM: "Cơ chế kiểm chứng token đầu này có cần dLLM không, hay ghép lên AR (`Qwen`/`Llama`) còn tốt hơn?"*
- **Luận cứ trả lời:** Chúng tôi đã cài đặt và đánh giá công bằng **`ar_openfirst` (có đầy đủ KV-cache + batching, `E11`)** trên `Qwen2.5-7B-Inst` và `Llama-3.1-8B-Inst`. Kết quả khẳng định hai điều tách bạch: (1) **Về mặt nguyên lý**, làm phẳng và tự kiểm chứng tại điểm rẽ nhánh tổng quát sang cả AR (vốn cũng bị answer collapse ở $T=0.6$ như `Table 12` cho thấy); (2) **Về mặt cơ chế đặc thù dLLM**, bài toán *vì sao* dLLM sụp đổ nặng hơn ở `Det` (`LLaDA Det 1.06 vs Llama 1.82`) bắt nguồn từ **thứ tự unmasking hai chiều bị `<eos>` đẩy lùi ô đầu tới bước 32** — một cơ chế không tồn tại trong AR. Đồng thời, kiến trúc hai chiều của dLLM cho phép hoàn tất ứng viên chỉ trong **2 bước song song** và chấm toàn bộ danh sách `LIST` xuôi–ngược trong **2 forward pass** (thay vì giải mã tuần tự theo độ dài trên AR), dù về wall-clock hiện tại AR hưởng lợi từ KV-cache trưởng thành.
- **Bằng chứng phải trích:** `Table 12` (đã bổ sung `ar_openfirst`), bảng so sánh `calls / sequential steps / latency` của `E11`.
- **Nhánh dự phòng:** Nếu `AR + OpenFirst` mạnh hơn dLLM cả `Acc` lẫn `latency` → trình bày thẳng như *positive generalization finding* rằng bài báo vừa giải phẫu nút thắt riêng của dLLM, vừa rút ra được 1 nguyên lý mở rộng độ phủ có giá trị cho cả AR.

### Q7. *Novelty so với `Prism` / `Che et al.` / `Wu et al.` / `Jeon et al.` / `Yeom et al.`: "Thuật toán chỉ là ghép first-token exploration + self-verification có sẵn?"*
- **Luận cứ trả lời:** Đóng góp cốt lõi của bài báo nằm ở **tam giác nhân quả giải thích Answer Collapse** chứ không phải một thủ thuật heuristic đơn lẻ:
  - So với `Jeon et al.` (`EGI`) & `Wu et al.`: họ tối ưu Pass@$k$ / khởi tạo bằng entropy, chưa tách *branch point* khỏi *token 1* và đánh đổi nặng `Accuracy` (`-9.6 / -21.0 pp`); thí nghiệm `Position × Verification` (`E9`) và `2×2` Step 31/32 (`E8`) giải thích chính xác khi nào và vì sao thứ tự unmasking đánh mất độ phủ.
  - So với `Che et al.` (*Who Gets Unmasked*): họ chỉ định sẵn một slot lựa chọn cố định để nghiên cứu thiên lệch ưu tiên đa số; chúng tôi định vị branch point từ tập đáp án chuẩn & natural prefixes, tách `accuracy` khỏi `equal-hit repetition`, và đo ảnh hưởng của delay trên toàn quỹ đạo 32 bước.
  - So với `Prism` (`Bai et al.`): `Prism` làm tìm kiếm phân tầng (tree search / beam reranking) có tương tác phụ thuộc giữa các nhánh để tối ưu **1 câu trả lời tốt nhất**; ngược lại, `OpenFirst` giữ **các bản nháp hoàn toàn độc lập** ($K$ independent draws), phân bổ lại phân phối mở đầu qua `KL-regularized tilting` (`Eq. 3–4`) để tối đa **số đáp án đúng khác nhau** (với đạo hàm đóng `Eq. (dk_dbeta)`), và hoạt động ở chi phí thấp hơn nhờ amortize 1 lần/câu.
- **Bằng chứng phải trích:** Bảng so sánh đối chiếu ngắn gọn trong `Related Work`, kết quả `E4` (`Prism-Light`), `E8`, `E9`.
- **Nhánh dự phòng:** Không bao giờ tranh cãi về "tính phức tạp của công thức"; nhấn mạnh giá trị của **độ đơn giản có cơ sở lý thuyết + khả năng tiên đoán trước (`MAE 1.2 pp`)**.

### Q8. *Self-verifier popularity / familiarity bias: "Tự kiểm chứng sẽ trừng phạt các đáp án ít phổ biến (như *Tesla* ở `Fig. 3`), từ đó lại làm trầm trọng homogenization?"*
- **Luận cứ trả lời:** Đây chính là điều chúng tôi phân tích lý thuyết bằng **đạo hàm độ phủ `Eq. (dk_dbeta)`** và minh họa công khai ngay ở `Fig. 3` (*Tesla*) cùng `Ethical Considerations`: bất kỳ verifier nào thiên vị thực thể phổ biến đều làm $\partial D_K/\partial\beta < 0$ khi $\beta$ quá lớn. Tuy nhiên, thực nghiệm chứng minh **vùng cân bằng ($\beta = 2.5$)** vẫn **giảm mạnh homogenization** so với mọi baseline: trên `covtest`, `OpenFirst` phát hiện thêm **`+0.69 / +0.87` đáp án hoàn toàn mới ngoài pool 32 bản nháp `Det`** (ở cùng số lượt đúng!), và kết quả human audit (`E13`) định lượng trực tiếp tỷ lệ verifier false-negative trên các đáp án đuôi dài (*tail answers*).
- **Bằng chứng phải trích:** `Eq. (dk_dbeta)`, số liệu previously unseen answers (`+0.69/+0.87` vs Det; `+0.15/+0.05` vs EGI), và kết quả tail-entity FN audit từ `E13`.
- **Nhánh dự phòng:** Nếu `E13` cho thấy FN rate trên tail entities cao hơn head entities rõ rệt (ví dụ `25%` vs `8%`) → đưa trực tiếp bảng số này vào `Limitations & Ethics` như bằng chứng định lượng đầu tiên về *verifier-induced tail suppression* trong dLLMs (cực kỳ ăn khớp với chủ đề Special Theme *Knowledge Collapse*!).

### Q9. *Single-draw `K = 1` cost & Wall-clock latency: "Trong ứng dụng thực tế người dùng chỉ sinh `K = 1` câu trả lời, `OpenFirst` phải trả 67 seqs overhead?"*
- **Luận cứ trả lời:** Chi phí lập bảng (`R ≈ 67` seqs) được **phân bổ cố định 1 lần cho mỗi câu hỏi** (*amortized per prompt*), bất kể sinh $K = 8, 16$ hay $40$ bản nháp — phù hợp tự nhiên với các bối cảnh nghiên cứu homogenization & test-time diversity ($K \ge 4$ rollouts, brainstorming, đa phương án cho người dùng, hoặc sinh dữ liệu tổng hợp). Với `K = 1` đơn lẻ, chúng tôi nêu rõ `OpenFirst` **không được thiết kế để thay thế single-draw decoding**; ngược lại, khi cần đa dạng ở $K = 8$, sửa lỗi micro-chunking `rank_chunk_size=1` và dùng **`OpenFirst-Fast`** giúp latency thực trên B200 **thấp hơn cả `Det` và `EGI`** (`Table 9`, `Fig. 4`), còn `OpenFirst-Full` (với padded batch judge) ngang ngửa `Det`/`EGI` ở cùng tổng ngân sách `≤ 256` seqs.
- **Bằng chứng phải trích:** `Table 9` (B200 fair timing `E4`), `Fig. 4 Left` (Wall-clock Pareto), phân tích amortized cost $R/K$ theo $K$.
- **Nhánh dự phòng:** Nếu `OpenFirst-Full` (kể cả đã padding judge) vẫn chậm hơn `EGI` khoảng `1.2–1.3×` trên closed QA → nhấn mạnh người dùng nhạy độ trễ dùng `OpenFirst-Fast` (nhanh hơn `EGI`), người dùng cần văn bản mở dùng `OpenFirst-Full` (nơi `R ≈ 15–17` seqs, overhead không đáng kể so với `512` seqs).

### Q10. *Infinity-Chat `Eq. (5)` & hai chế độ tác vụ: "Trên văn bản mở, tự chấm tắt ở 88%/98% prompt và khoảng cách ngữ nghĩa `Distance` không đổi — vậy có phải bài báo ghép 2 thuật toán rời rạc?"*
- **Luận cứ trả lời:** Không — cả hai chế độ vận hành dưới **một kiến trúc thống nhất (*Verifiability-Gated Branch Decoding*)**: (1) tầng thứ tự `Lead-16 + Eq. (5)` chạy đồng nhất trên mọi tác vụ để ngăn `<eos>` khóa sớm canvas; (2) tầng kiểm chứng chỉ bật khi completion kết thúc nguyên tử trong `< 12` token. Ablation **`of_always_check` (`E12/C3`)** chứng minh ép kiểm chứng trên văn bản mở làm giảm chất lượng & SVP (vì chấm đoạn bị cắt cụt là nhiễu), xác thực tính cần thiết của cổng kiểm chứng. Ablation **`E7` (`EGI + Eq. (5)`, `Prefix + Eq. (5)`, `release1`)** bóc tách rạch ròi vai trò của `Eq. (5)` và `Lead-16` trong việc tăng `+9.2 / +7.6 pp` cặp hợp lệ, còn **đánh giá mù đa giám khảo + 50 cặp human eval (`E13`)** xác nhận chất lượng bản nháp của `OpenFirst` cao hơn `EGI` (không chỉ bớt bản rỗng mà viết mạch lạc hơn).
- **Bằng chứng phải trích:** `Table 7` (đã thêm `E7` ablations), `C3` (`of_always_check` vs `OpenFirst`), `E13` (3 LLM judges + human eval), và `newopen` (`E6` hold-out).
- **Nhánh dự phòng:** Nếu `release1` cho kết quả ngang `Lead-16` trên `Infinity-Chat` → càng tuyệt vời: ta rút gọn được cả thành phần `Lead-16` và chứng minh `Step-1 opening + Eq. (5)` đã đủ!

---

## 8. Lịch trình Thực thi Theo Ngày (Sprint 10 Ngày Song Song) & Submission Readiness Gate

### 8.1. Phân tích Đường găng (Critical Path) — Chạy NGAY Không Cần Đợi Coauthor

- **Không phụ thuộc coauthor (chiếm ~85% khối lượng GPU):** `E2` (`natprefix_60`), `E3` (`ListSample`), `E4` (Fair B200 Pareto + `Prism-Light`), `E5` (`B1` `top-p`), `E6` phần `B2a` (`newq2rest` đã có sẵn ở `newq2/newq2.jsonl`!) & `B2b` (`short_test_30` đã có sẵn ở `data/short_test_30.jsonl`!), `E7` (`B3` + `InfChat Eq. 5`), `E8` (`2×2` Step 31/32 Replay), `E9` (`Pos × Verify`), `E10` (`OpenBranch` + `non_terse_30`), `E11` (`C1` `AR+OpenFirst`), `E12` (`C2a/C2b/C3`), và nửa đầu `E13` (human audit `natprefix_60` & `covtest`).
- **Chỉ có 3 mục phụ thuộc coauthor (nhắn xin ngay Ngày 1, hạn chốt Ngày 4):**
  1. `merged/` (`cells_slim.jsonl.gz`, `sims.json`, `bang_gop.json`) → dùng cho `E1` (`A1/A2/A3`), `E13` (`A5` blind pairs), và truy xuất raw bootstrap của `-0.31 [-0.98, 1.34]`, `SRD 67.37`, `M3/LFstart2`, ID câu fallback `Dream Base 94/95`.
  2. `newopen.jsonl` (60 prompt mở chưa mở) → dùng cho `E6` phần `B2c`.
  3. Phê duyệt ký nháy `RESEARCH_LOCK_V2_DRAFT.md` → nâng lên `PREREG_MAIN_V3.md` (khóa thêm `natprefix_60` & `openbranch.py`).

---

### 8.2. Lịch trình Thực thi 10 Ngày Song Song (4 Lanes)

| Ngày | Lane 1: Server **B200** (Offline, 192 GB) | Lane 2: Local **RTX 3090 + A4000** | Lane 3: **Coauthor / Human Audit** | Lane 4: **Code Fixes / Writing / Figs** |
| :---: | :--- | :--- | :--- | :--- |
| **Ngày 1** | **Sửa `b200_arms.py:118-119`** (bỏ `rank_chunk_size=1` trên B200) → chạy **`E4` phần 1** (re-benchmark fair latency batch 8 cho 9 arms + `padded judge`, ~1h) & **`E5`** (`B1 + B1_ext + tlc_prerank` 5 seeds, ~1.5h). | Vá 3 bug `supplement_3090/` (`NEAR_IDS`, `ar_openfirst` KV-cache, `llada2` budget); chạy **`E12` (`C3`** routing sensitivity, ~3h) + **`C2a_abl`** (~1.5h). | **Gửi yêu cầu coauthor ngay sáng Ngày 1:** xin `merged/`, `newopen.jsonl`, raw log `-0.31 [-0.98, 1.34]` & `SRD 67.37`. | Soạn thảo `natprefix_60.jsonl` (`72q` ứng viên, không explicit prefix), viết script kiểm tra tokenizer LLaDA+Dream & cân bằng $\|G\|$. |
| **Ngày 2** | Chạy **`E3`** (end-to-end `ListSample` family 4 models × 5 seeds + B200 timing, ~1h) + **`E7`** (`prior16`, `release1`, `EGI+Eq.5`, `Prefix+Eq.5` trên `covtest+inftest`, ~2h) + **`E8`** (`2×2` Step 31/32 Replay + Base timing sweep, ~1.5h). | Chạy **`E11`** (`C1`: `Qwen2.5-7B-Inst` `ar_openfirst` đã bật KV-cache, ~1.5h) + **`E12` (`C2a_seeds`**: `LLaDA Base` 3 seeds `606–808`, ~7h qua đêm). | **2 annotators kiểm định 100% `natprefix_60.jsonl`** (độ chính xác alias, không rò tiền tố, kiểm định `b`). Chốt & khóa SHA-256 trong `PREREG_MAIN_V3.md`! | Viết `openbranch.py` (chọn duy nhất 1 ngưỡng $\tau_H$ trên `dev50` + 15 câu dev tách biệt) + `non_terse_30.jsonl` + `factorial_pos_verify.py` (`E9`) + `Prism-Light` (`E4`). |
| **Ngày 3** | Chạy **`E2`** (`natprefix_60`, 5 seeds, ~1.5h) + **`E10`** (`OpenBranch` trên `natprefix_60` & `non_terse_30`, ~1.2h) + **`E4` phần 2** (`EGI-16`, `Checked-EGI`, `Prism-Light`, ~1.5h) + **`E11`** (`Llama-3.1-8B-Inst` `ar_openfirst`, ~0.5h). | Chạy **`E12` (`C2b`**: `LLaDA2.0-mini` budget-matched trên 3090+A4000, ~3h) + tính `BGE-M3` `sims.json` trên A4000 cho `E7` (`inftest`). | Kiểm tra nhận `merged/` & `newopen.jsonl` từ coauthor. Bắt đầu human audit `60` mẫu `covtest` (scorer accept vs reject & verifier FN `Tesla`-style). | Chạy kiểm tra nội bộ `E2`, `E3`, `E4`, `E7`, `E8`: đối chiếu cổng **Go/Pivot/Stop**; cập nhật `refs.bib` (9 proceedings + 5 bài thiếu + `Jeon et al. Sec. 6.2`). |
| **Ngày 4** | Chạy **`E9`** (`Position × Verification` `4×2` factorial trên `covtest` + `natprefix_60`, ~2.0h) + **CHẠY HOLD-OUT 1 LẦN DUY NHẤT `E6`**: `B2a` (`newq2rest` 63q, 5 seeds) & `B2b` (`short_test_30`, 5 seeds) (~1.5h). | Nếu đã nhận `merged/`: chạy **`E1`** (`audit_group_a.py` đã sửa `NEAR_IDS` + `R@8_88`, `m≥2`, `Col`, ~15m CPU) + chuẩn bị `A5` blind pairs & chạy 2 external API judges. | **Deadline mềm nhận `newopen.jsonl` & `merged/`**. Chấm mù 50 cặp human eval `A5` (`Infinity-Chat`) giữa 2 người độc lập. | Đóng toàn bộ 6 forensic items Mục 4.1 (`-0.31`, `SRD`, `Dream Base 94`, `M3/LFstart2`, `T6`, `Sec 4.3 vs Table 6`). |
| **Ngày 5** | Nếu đã có `newopen.jsonl`: chạy **`E6` phần `B2c`** (`newopen` 60p, 5 seeds, ~1.5h). Chạy lại mọi cell thiếu/lỗi (nếu có) và trích xuất toàn bộ số liệu tập trung 1 nguồn. | Tính `BGE-M3` `sims.json` & `SVP` cho `B2c` (`newopen`) trên A4000; chạy `regression_check_tables.py` kiểm tra toàn bộ CIs & số học tự động. | Hoàn tất `E13` (tính Cohen's $\kappa$, scorer precision/recall, verifier tail FN rate, blind judge QWK). | **Điểm chốt Go/No-Go Plan A vs Plan B.** Khóa toàn bộ bảng dữ liệu gốc (không chạy thêm thí nghiệm mới từ cuối Ngày 5). |
| **Ngày 6–7** | *(Trống / Dự phòng)* | *(Trống / Dự phòng)* | Duyệt nội dung `Limitations`, `Ethics`, kết quả hold-out & các điểm pivot (nếu có). | **Viết lại toàn bộ 8 trang tự chứa** theo ngân sách Mục 5.1 (đưa `Algorithm 1`, 3 prompts, `Eq. 5`, `Eq. 7 + m≥2`, `Eq. dk_dbeta`, kết quả `E1–E13` vào thân chính & Appendix). |
| **Ngày 8** | — | — | Phản biện nội bộ chéo toàn văn bản thảo mới. | **Vẽ lại toàn bộ `Fig. 1–5/6`** chuẩn vector PDF ($\ge 8\text{ pt}$, colorblind-safe, không chồng nhãn, thêm CI/inset/colorbar) + rebuild toàn bộ `tables/*.tex` từ 1 nguồn JSON duy nhất. |
| **Ngày 9** | — | — | Kiểm tra thực tế bằng mắt từng trang PDF (Visual QA) & kiểm tra ẩn danh. | Chạy script vệ sinh toàn bộ comment nội bộ (`gop`, `partner`, đường dẫn cục bộ), đóng gói `acl2027_artifact/`, chạy **1 lượt phản biện mù mô phỏng (Mock ARR Review)** để kiểm tra đã chạm `≥ 4.0/5` chưa. |
| **Ngày 10** | — | — | Ký xác nhận Final Submission Gate Checklist (Mục 8.3). | Tinh chỉnh cuối cùng từ Mock Review, kiểm tra `0` lỗi/cảnh báo LaTeX, kiểm tra đúng `≤ 8.0` trang trước `Limitations`, **nộp bài ARR / ACL 2027**. |

---

### 8.3. Final Submission Readiness Gate Checklist (Nhị phân `PASS / FAIL`)

Chỉ bấm nộp ACL 2027 Main khi **16/16 cổng sau đều `PASS`**:

- [ ] **G1 — Unconfounded Branch-Point Evidence:** `natprefix_60` (`E2`) đã chạy đủ 5 seeds, không có mệnh đề `"starts with..."`, cân bằng $|G|$, kiểm định 2 người, và sửa regex strip `TAIL`.
- [ ] **G2 — Fresh Blind Hold-Out Locked:** `B2a` (`newq2rest` 63q & 62q) + `B2b` (`short_test_30`) + `B2c` (`newopen`, hoặc ghi rõ phạm vi nếu thiếu) chạy **đúng 1 lần** sau khi khóa SHA-256, không retune tham số.
- [ ] **G3 — `ListSample` (`OpenFirst-Fast`) Integrated:** Có số liệu chạy end-to-end (không chỉ kỳ vọng lý thuyết) + đo wall-clock thực trên B200 + phân vai rõ ràng với `OpenFirst-Full`.
- [ ] **G4 — Fair Baselines & Fair Latency:** Đã gỡ `rank_chunk_size=1` + `split(2)` trên B200 cho `Table 9` & `Fig. 4`; có đối chứng `top-p=0.95` cho 5 block baselines (`E5`), có baseline tự kiểm chứng (`Checked-EGI` / `Prism-Light`), và `ar_openfirst` (`E11`) chạy với KV-cache công bằng.
- [ ] **G5 — Infinity-Chat Mechanism Closed:** Có ablation `E7` (`EGI + Eq. (5)`, `Prefix + Eq. (5)`, `release1`, `of_always_check`), tuyên bố thẳng `Usable%` vs `Distance`, và kèm đánh giá mù đa giám khảo + human eval (`E13`).
- [ ] **G6 — Step 31/32 Causal Split Closed:** Có kết quả `2×2` state replay (`E8`) tách rõ *context preservation* khỏi *continuation adaptation*.
- [ ] **G7 — Zero Forensic Anomalies:** Đã đóng hoàn toàn `-0.31 [-0.98, 1.34]`, `SRD 67.37 vs 65.26`, `Dream Base 94/95` (`n_list`), `M3/LFstart2` cho `T4/T7`, quy tắc `T6`, và cả 2 tiêu chí phụ bị trượt của Dream được nêu trung thực.
- [ ] **G8 — Companion Metrics Complete:** Có `R@8` trên 88 câu đa đáp án ($|G|\ge 2$), micro-recall, `P(m≥2)` + `Δ#Ans | m≥2`, Simpson collision index, và paired 95% CI cho `D_8^{OF} - D_{40}^{Det}` + Holm $p_{\text{adj}}$ trong `Table 3`.
- [ ] **G9 — Mathematical & Algorithmic Self-Containment:** `Algorithm 1` (đã sửa đủ 3 lỗ hổng + `OpenFirst-Fast`), 3 verification prompts, `Eq. (2)` (rõ thứ tự clip `LIST`), `Eq. (5)` đóng đầy đủ, và `Eq. (dk_dbeta)` đều nằm trọn trong bài và khớp 100% mã nguồn.
- [ ] **G10 — Strict 8-Page Main Limit:** `Conclusion` kết thúc trong Trang 8 (tự chứa hoàn toàn, không buộc đọc Appendix để hiểu thuật toán hay cơ chế chính); `Limitations` + `Ethical Considerations` đầy đủ ngay sau đó (không tính vào giới hạn 8 trang).
- [ ] **G11 — Visual QA of All Figures:** Đã mở ảnh raster 180+ DPI kiểm tra từng hình `Fig. 1–5/6`: cỡ chữ thực $\ge 8\text{ pt}$, `Fig. 3` cộng đúng `100%` và tách rõ `T=1/4/0.6`, `Fig. 2` dùng diverging colormap + colorbar + inset, `0` nhãn chồng nhau, `0` điểm bị che khuất, thân thiện mù màu.
- [ ] **G12 — Cross-Table & Ordering Consistency:** Thứ tự `LLaDA → Dream` (và `LLaDA Base → Dream Base`) thống nhất 100% trên mọi hình, bảng, và văn bản; chạy tự động `regression_check_tables.py` với `0` lỗi CI / làm tròn / bất nhất.
- [ ] **G13 — `refs.bib` Verified & Clean:** 9 proceedings đã nâng từ `@misc` lên `@inproceedings`, `Jeon et al.` sửa đúng section pointer, bổ sung 5 bài còn thiếu + citations `LLaDA2.0-mini`/`SDAR`/`e5`/`contriever`/`DeBERTa`, `0` undefined citations.
- [ ] **G14 — Complete Anonymity & Source Hygiene:** Đã xóa 100% comment nội bộ (`gop`, `partner`, đường dẫn cục bộ, `docs/v3.4.3_...`, `tools/...`), kiểm tra `pdfinfo` không lộ tên tác giả/tổ chức, không link tới repo cá nhân.
- [ ] **G15 — Anonymous Artifact Verified:** Đóng gói sạch `acl2027_artifact/`, chạy kiểm thử tái lập bảng & hình từ `outputs_summary/` thành công trên môi trường sạch.
- [ ] **G16 — Clean LaTeX Build:** `pdflatex` + `bibtex` hoàn tất với **`0` errors, `0` undefined refs/cites, `0` overfull `\hbox ≥ 5pt`, `0` Underfull `\vbox (badness 10000)`**.
