# ACL 2027 Main Conference — Lộ trình từ Weak Reject đến Clear Accept

**Bài báo** — *Where Do the Other Answers Go? Tracing Answer Collapse in Masked Diffusion Language Models*

**Ngày đánh giá** — 28/12/2026  
**Mục tiêu** — ACL 2027 Main Conference, Special Theme *Homogenization and Knowledge Collapse in LLMs*  
**Mức xuất phát** — 2.5/5  
**Mục tiêu khoa học** — 4.0–4.5/5

> **Kết luận điều hành.** Tôi khuyến nghị giữ `OpenFirst`, chuyển trọng tâm sang **Analysis-first + Practical Method**, bổ sung `ListSample` như một kết quả khoa học và một baseline thực dụng, đồng thời đặt giả thuyết *branch point* trước một phép kiểm định độc lập đủ sức bác bỏ nó.
>
> Điểm nghẽn lớn nhất hiện nay là tính nhận diện của cơ chế, độ tin cậy của phép đo và tính độc lập của bằng chứng. Thêm checkpoint hoặc thêm vài baseline đơn thuần sẽ khó đưa bài vượt 3.5/5.
>
> Tôi còn phát hiện một vấn đề chưa được đánh giá đúng mức trong vòng phản biện trước. **106/3.150 lượt alias trong CoverageQA test không ánh xạ ngược về đúng nhóm gốc khi chạy qua chính scorer hiện tại.** Điều này cần được xử lý song song với toàn bộ kế hoạch thực nghiệm.

## Phạm vi và nguyên tắc kiểm toán

Tôi đã đọc hai tài liệu bắt buộc, đối chiếu manuscript, protocol, code và dữ liệu tại repository, kiểm tra các hash đã khóa, chạy các phép kiểm tra CPU chỉ đọc và kiểm tra nguồn bibliographic trực tuyến.

Đây là đánh giá độc lập của Codex theo góc nhìn Senior Area Chair. Tôi không đại diện cho hội đồng ACL và không giả lập một lượt chạy Claude Opus đã hoàn thành.

Không có file nào được tạo, sửa hay xóa. Không có holdout nào được chạy để lấy kết quả mới. Các chi phí GPU mới bên dưới là dự toán có căn cứ, chưa phải số đo thực nghiệm.

| Ký hiệu | Nghĩa |
|---|---|
| `P/` | `experiments/reach_dev/pool/` |
| `F/` | `experiments/reach_dev/pool/lfcode/` |
| `S/` | `experiments/reach_dev/pool/supplement_3090/` |
| `O/` | `overleaf_paper/` |
| `EXISTING` | Đã có dữ liệu, implementation hoặc kết quả trong repository |
| `[NEW — cần viết mới]` | Protocol, implementation, dataset hoặc công cụ bổ sung chưa tồn tại |
| `P0` | Điều kiện tối thiểu về scientific integrity |
| `P1` | Điều kiện để có hồ sơ thuyết phục ACL Main |
| `P2` | Phần tăng độ sâu, khả năng đạt 4.0–4.5 |
| `Go` | Đủ bằng chứng cho claim đã định trước |
| `Pivot` | Giữ kết quả, thu hẹp hoặc thay đổi claim |
| `Stop` | Dừng sử dụng claim hoặc phương án tương ứng |

---

# 1. Đánh giá độc lập và bổ sung điểm mù

## 1.1. Phán quyết độc lập

Nếu nhận manuscript hiện tại ở ARR, tôi sẽ chấm như sau.

| Tiêu chí | Hiện tại | Mục tiêu | Lý do chính |
|---|---:|---:|---|
| Soundness | 2.5 | 4.0–4.5 | Confounding, adaptive reuse, scorer, thiếu causal controls |
| Novelty | 3.0 | 4.0–4.5 | Branch-point hypothesis có tiềm năng, chưa được nhận diện đủ mạnh |
| Experimental rigor | 2.5 | 4.5 | Baseline asymmetry, thiếu independent confirmation |
| Clarity | 3.0 | 4.5 | Implementation nằm rải rác, một số mô tả chưa khớp code |
| Reproducibility | 2.0–2.5 | 4.5 | Thiếu merged artifacts và script tạo một số bảng |
| Significance | 3.5 | 4.5 | Phù hợp trực tiếp với homogenization và decoding |
| **Overall** | **2.5** | **4.0–4.5** | Có khả năng nâng cấp đáng kể nếu vượt các cổng bên dưới |

Một điểm cần sửa trong cách diễn giải meta-review trước là mức `2.5/5` nên được coi là **mốc đánh giá tổng hợp**, không nên trình bày như trung bình của ba phiếu điểm số độc lập hoàn chỉnh. Carbon bị gián đoạn, còn các biên không cùng cung cấp một bộ điểm số hoàn chỉnh.

### Ba câu hỏi quyết định số phận bài

1. Khi bỏ những câu hỏi trực tiếp tiết lộ prefix, lợi ích của exploration có còn dịch chuyển theo vị trí phân nhánh?
2. Khi giữ candidate distribution và chi phí công bằng, phần diffusion continuation tạo thêm giá trị bao nhiêu so với lấy mẫu trực tiếp từ danh sách?
3. Khi dùng dữ liệu mới và scorer đã kiểm toán, kết luận về giảm sự lặp lại giữa những đáp án đúng còn giữ được không?

Một bài trả lời thuyết phục cả ba câu hỏi này có cơ sở cạnh tranh Main ngay cả khi `OpenFirst` không thắng tuyệt đối mọi baseline.

---

## 1.2. Những nhận định của vòng phản biện trước cần điều chỉnh

| Nhận định cũ | Đánh giá độc lập | Hành động |
|---|---|---|
| Latency Det cao gấp đôi EGI hoàn toàn do `rank_chunk_size=1` | **Quá chắc chắn** | Micro-chunking là confound thật, nhưng còn nhiều khác biệt thuật toán và implementation |
| `Eq. (5)` có thể suy ra từ `policy.py` | **Đúng một phần** | Phải lần theo `a_rows` từ `src/rcd_sampler.py`, phân biệt `pair_law` với `lfstart2` |
| `Dream Base 94/95` do `<2 candidates` | **Có bằng chứng mạnh** | Báo cáo tổng hợp xác nhận một trường hợp, vẫn cần row-level audit |
| `T6` chưa rõ dùng mean hay CI | **Có thể đóng ngay** | `PREREG_FIRST.md` quy định mean Rep4 `<0.02` |
| `T4/T7` thiếu M3 và LFstart2 | **Cần phân biệt** | M3 thuộc tiêu chí T4/T7. LFstart2 thuộc họ Holm và là order-only control |
| `-0.31 [-0.98,1.34]` chắc chắn sai | **Chưa đủ bằng chứng** | Bootstrap percentile có thể bất đối xứng. Phải tái tính |
| `Algorithm 1` cần tái sử dụng `z` cho ordinary first draw | **Sai nếu hiểu theo nghĩa đen** | `z` dùng để tạo bảng. Ordinary draw sử dụng canvas đã rút ngắn |
| `ListSample` làm mất toàn bộ novelty | **Đánh giá quá tay** | Có thể trở thành bằng chứng về sự tập trung thông tin ở opening |
| `newq2rest63` là fresh blind set hoàn toàn | **Đánh giá quá nhẹ** | Cùng nguồn tạo dữ liệu, có giao thoa thực thể và lịch sử phát triển |
| B4 có nhóm immediate với `G=13–18` | **Không khớp toàn bộ dữ liệu** | Tôi tìm thấy phạm vi `G=4–18` trong nhóm immediate |
| Chỉ cần sửa hình, thêm baseline và viết rõ | **Chưa đủ cho Main** | Phải có một kết quả khoa học mới có khả năng bác bỏ hypothesis |

---

## 1.3. Pháp y `Eq. (5)` — xác minh `floor_mode='squared'`

### A. Đường thực thi thực tế

Các file quan trọng:

- `src/rcd_sampler.py:279–350`
- `src/rcd_sampler.py:526–595`
- `src/rcd_sampler.py:716–795`
- `P/m3lf/policy.py:48–61`
- `F/first.py`
- `F/opening.py`

Tại `src/rcd_sampler.py`, đường truyền dữ liệu chính xác là:

```python
ell_g = ell_full.index_select(0, r_idx).gather(1, mask_pos)

a_g = torch.where(
    mask_pos < b_g.unsqueeze(1),
    ell_g,
    torch.zeros_like(ell_g),
)
```

Sau đó `a_g` được truyền làm `a_rows`.

Trong `policy.lfstart2()`:

```python
on = len(calls) >= start
calls.append(1)

a = kw["a_rows"].clone()

if on:
    a[:, 1:] = 0
```

Với `start=2`, `eta=.05` và `floor_mode='squared'`.

### B. Kết luận toán học

Đặt \(\lambda\) là vị trí mask trái nhất và \(B_t\) là committed stop đầu tiên.

\[
A=\ell_\lambda\mathbf 1\{\lambda<B_t\}.
\]

Sau khi patch, chỉ vị trí \(\lambda\) có thể có trọng số dương.

Điều kiện projection là

\[
\mathbb E_Q[a_{\min S}]
\geq 0.05A^2.
\]

Do đó khi \(A>0\),

\[
\boxed{
P_Q(\lambda\in S)\geq 0.05A
}
\]

và khi \(A=0\), constraint không có tác dụng.

**Ba điểm mù cần sửa trong bài.**

1. \(A\) là `ROLE_LEX` mass. Giá trị này không nhất thiết bằng \(1-P(\mathrm{STOP})\). Token whitespace, special token và một số loại ký tự khác được phân loại riêng.
2. Floor có thể hoạt động cả khi chưa có committed stop. Không được sao chép điều kiện trong docstring của `pair_law()` sang nhánh `lfstart2()`.
3. Bộ đếm thực tế là số lần gọi solver. Mô tả “from step three” tương đương nếu mỗi decoding step tạo đúng một solver call. Phải ghi trace để kiểm tra điều kiện này.

### C. Rủi ro quan trọng hơn công thức

`policy.py` chứa cả `pair_law()` với Plackett–Luce và `lfstart2()` patch lên solver RCD. Hai nhánh có reference distribution khác nhau.

`OpenFirst` sử dụng nhánh sau trong cấu hình đang xét.

Reviewer có thể tái lập sai nếu đọc docstring đầu file rồi implement Plackett–Luce. Cần đưa công thức closed-form của reference distribution và projection vào main paper.

---

## 1.4. `Det`, `EGI`, `OpenFirst` chưa được benchmark trong điều kiện tương đương

### Phát hiện 1 — Micro-chunking tồn tại ở nhiều lớp

`F/b200_arms.py:118–121` áp dụng wrapper:

```python
for m in (llada, ml):
    m.sample_candidates_and_rank_stats = (
        lambda logits, full=run_first.lean, **kw:
        full(logits, **{**kw, "rank_chunk_size": 1})
    )
```

`run_first.lean` còn chia logits theo nhóm hai drafts.

Ngoài ra:

- `src/llada_sampler.py` có cơ chế tự chọn chunk nhỏ trong cấu hình batch và canvas tương ứng.
- `src/model_loader.py` cũng có đường thực thi chunk nhỏ.

**Chỉ xóa hai dòng patch trong `b200_arms.py` chưa đủ.**

Đây chủ yếu là chunking của sampling và ranking trên logits. Không có căn cứ để nói mọi Transformer forward của Det đều bị tách thành tám forward tuần tự.

### Phát hiện 2 — EGI tiếp tục bằng một pipeline khác Det

Đối chiếu `src/official_baselines/egi_paper.py`.

| Thành phần | `det_post` | `egi_paper` | `OpenFirst` |
|---|---|---|---|
| Forward batch chính | 8 | 8 | 8, thêm table passes |
| Confidence | Sau top-p | Sau opening, trước top-p | Trước top-p |
| Opening | Max confidence position | Maximum entropy, \(T=.9\) | First position, table law |
| Candidate sampling | Nhiều vị trí trên canvas | Sampling tại các vị trí được chọn | Ordinary candidates trên canvas, sau đó thay opening |
| Position selection | `torch.topk` | Entropy rồi confidence | RCD subset sampling |
| Schedule | LLaDA/Dream reference | Đường riêng của EGI | Schedule theo canvas đã trả phí |
| Extra DP / KL projection | Không | Không | Có |
| Micro-chunk wrapper | Có | Không theo wrapper trên | Có |
| RNG | Sampler pipeline | Generator riêng | Sampler và opening generator |

Câu “EGI then follows Det” trong `O/sections/appendix.tex` cần sửa cho chính xác.

### Phát hiện 3 — Timing hiện tại chưa đủ để kết luận về efficiency

`F/b200_arms.generate` có synchronization trước đo nhưng không bảo đảm luôn có synchronization tương ứng ngay sau vùng đo. Wrapper của supplement đã cải thiện phần này.

Số hiện tại trong `O/tables/cost.tex`:

| Tác vụ | Model | Det | EGI | OpenFirst |
|---|---|---:|---:|---:|
| Closed | LLaDA | 3.5s | 2.3s | 4.1s |
| Closed | Dream | 3.9s | 2.4s | 4.0s |
| Open | LLaDA | 11.3s | 5.6s | 11.0s |
| Open | Dream | 12.0s | 5.6s | 11.4s |

Nếu EGI giữ nguyên 5.6 giây thì Det phải giảm:

\[
1-\frac{5.6}{11.3}=50.4\%
\]

trên LLaDA và

\[
1-\frac{5.6}{12.0}=53.3\%
\]

trên Dream mới bằng EGI.

**Không có bằng chứng hiện tại rằng bỏ chunking sẽ mang lại mức giảm này.** Chất lượng phép đo phải được xác lập trước khi sửa claim.

---

## 1.5. Kiểm toán độc lập `OpenFirst`

### Bảng tất cả điểm có nguy cơ code–prose mismatch

| Thành phần | Thực thi | Cách viết cần dùng |
|---|---|---|
| Candidate prior | `softmax(z.float())`, MASK bị loại | Prior tại \(T=1\) |
| Candidate search | `topk(512)` | Giới hạn tìm kiếm 512 |
| Nucleus | `cum_before < .95` | Giữ cả token làm vượt ngưỡng |
| STOP | Có mặt khi tính cumulative mass, loại khỏi list sau đó | Không renormalize trước nucleus |
| Candidate filtering | Non-stop và positive mass | Không gọi tất cả là lexical content |
| Tie-breaking | `torch.topk`, không chỉ định stable sort | Báo native tie behavior và sensitivity |
| Candidate count | Tối đa 16 | \(V\le16\) |
| Routing | Chỉ xem tối đa 8 completion đầu | Gate trên \(V_8\) |
| Gate | `2 * finished < len(answers)` | Đúng một nửa vẫn verification |
| Completion | Hai greedy passes trên 16 positions | Pass 1 viết token 2, pass 2 viết các mask còn lại |
| Truncation | Trước STOP rồi tối đa 12 token | Không gọi là 12 lexical words |
| Base completion | Cắt trước token chứa newline | Phải ghi riêng `BaseTable` |
| Fallback | `<2` ứng viên, `tokens=[]`, `kind='decided'` | Giữ ordinary token law, vẫn có prefix policy |
| Verification | Ba dạng scoring | LIST hai hướng được gộp thành một score |
| Clipping | LIST lấy mean raw odds hai hướng trước khi clip | Không clip từng hướng rồi lấy mean |
| Score precision | `log(p)` và score được dùng ở FP64 | Phân biệt full precision với log đã làm tròn |
| Sampling | FP64 CDF, `searchsorted(right=True)` | Nêu inverse CDF sampling |
| Prefix | \(+32/-32\) | Soft preference, gần như cưỡng bức |
| Canvas | \(2\lfloor(B-R)/8\rfloor\) | Không cố định 46/122 cho mọi question |
| Immediate STOP | Giữ ordinary STOP tại bước đầu | Không suy rộng thành giữ nguyên độ dài toàn văn bản |
| Remaining cells | Tổng \(2N-1\) sau khi tính opening | Không phát sinh thêm một decoding step |
| `beta0` | Vẫn tính bảng và check | Isolated score-weight control |
| `nocheck` | Không phải `beta0` | Khác support, temperature, gate và cost |

### Rủi ro mới — Quan hệ giữa `z` và ordinary draw

`Table` tạo `z` trên canvas reference 64 hoặc 128 positions.

Sau khi trả chi phí bảng, decoder chạy với canvas \(2N\), thường ngắn hơn.

Do đó:

- Có thể cache `z` để xây dựng \(q\).
- Ordinary opening draw sử dụng logits của decoding pass đầu tiên trên canvas \(2N\).
- Không cần thêm một forward chỉ để lấy STOP.
- Không được khẳng định ordinary draw lấy từ chính cached `z`.

Đây là một điểm mà hướng sửa trong meta-review trước có thể vô tình tạo ra lỗi mô tả mới.

---

## 1.6. Phát hiện mới nghiêm trọng — CoverageQA scorer không bảo toàn alias

### A. Kết quả kiểm tra trực tiếp

Nguồn:

- `data/frozen/coverageqa.jsonl`
- `configs/split_manifest.json`
- `src/metrics/knowledge.py`

Tôi lấy đúng `test_unseen` từ split manifest và kiểm tra từng alias có được đưa trở lại nhóm đáp án chứa nó hay không.

| Thống kê | Kết quả |
|---|---:|
| CoverageQA test | 95 câu |
| Câu có ít nhất hai nhóm | 88 |
| Câu chỉ có một nhóm | 7 |
| Tổng số nhóm theo dữ liệu gốc | 1.984 |
| Tổng nhóm trên 88 câu | 1.977 |
| Median \(G\) | 22 |
| Phạm vi \(G\) | 1–116 |
| Lượt alias được kiểm tra | 3.150 |
| Alias không trả về đúng nhóm gốc | **106** |
| Câu có ít nhất một trường hợp như vậy | **40/95** |
| First-listed spelling không trả về nhóm gốc | **55** |
| Nhóm không có alias nào tự ánh xạ đúng | **54 nhóm trên 37 câu** |
| Nhóm dư khi so normalized alias sets giống hệt nhau | **42 nhóm trên 31 câu** |

Các con số trên là kết quả kiểm tra cấu trúc dữ liệu và hành vi scorer. Chúng chưa cho biết có bao nhiêu model outputs đã bị chấm sai.

### B. Ví dụ cụ thể

- `covqa_057` — `Equatorial Guinea` bị nhận vào nhóm `Guinea`.
- `covqa_054` — `Democratic Republic of the Congo` có thể bị nhận vào `Republic of the Congo`.
- `covqa_003` — xuất hiện trường hợp nhóm `Glacier Bay` lặp.
- `covqa_018` — xuất hiện trường hợp `Lutetium` lặp.

Trong matcher hiện tại, quá trình duyệt theo thứ tự nhóm có thể trả về một boundary match trước khi gặp exact match của nhóm khác.

Điều này tác động trực tiếp tới:

\[
\#Ans,\quad R@8,\quad U(m),\quad
\mathrm{Collision},\quad b(q).
\]

Đặc biệt, việc có những nhóm gần như không thể được scorer trả về làm mẫu số recall mất ý nghĩa theo cách diễn giải hiện tại.

### C. Hành động bắt buộc

`[NEW — cần viết mới]` **Canonical answer registry và dual-scoring audit**.

1. Giữ nguyên toàn bộ benchmark và điểm gốc.
2. Lập bảng `question_id`, `raw_group_id`, `alias`, `normalized_alias`, `canonical_entity`.
3. Hai người độc lập phân xử 106 alias bất thường và các nhóm trùng.
4. Global exact match được ưu tiên trước mọi boundary match.
5. Với boundary match, chọn unique longest valid match.
6. Trường hợp thực thể mơ hồ phải được adjudicate theo question.
7. Không tự động gộp hai thực thể khác nhau chỉ vì có chung surname hoặc alias.
8. Tính lại toàn bộ kết quả từ raw texts bằng cả scorer legacy và scorer đã sửa.

**Go**

- 100% canonical aliases vượt round-trip test, trừ trường hợp ambiguous được ghi rõ.
- Các kết luận chính về matched coverage giữ dấu trên cả hai model.
- Không còn claim phụ thuộc hoàn toàn vào một cách phân nhóm.

**Pivot**

- Nếu hiệu ứng giảm trên 25%, trình bày cả hai scorer ở main.
- Nếu ranking thay đổi, coi đó là kết quả về metric sensitivity.

**Stop**

- Không sử dụng claim về entity coverage nếu chưa thể xác minh cách ánh xạ entity.

Đây là P0, ưu tiên cao hơn việc thêm một checkpoint.

---

## 1.7. Branch-point analysis còn hai confound chưa được xử lý đủ

### A. Tokenization phụ thuộc bối cảnh

Tôi tái dựng phép tính bằng tokenizer local tương ứng với hai model families, sử dụng canonical first spellings.

Kết quả tái lập được:

| Model | Tỷ lệ answer pairs phân nhánh tại token đầu |
|---|---:|
| LLaDA | 98.277% |
| Dream | 98.139% |

Điều này khớp với manuscript ở mức làm tròn.

Tuy nhiên, khi đổi sang biểu diễn có leading space, branch point đổi ở:

- LLaDA — 3/40 câu diagnostic.
- Dream — 4/40 câu diagnostic.

Ví dụ có `sp_12`, `sp_13`, `mw_04`, cùng `sp_15` trên Dream.

Số câu theo modal branch point của 40 câu hiện tại:

| Model | \(b=1\) | \(b=2\) | \(b=3\) | \(b=4\) | \(b=5\) |
|---|---:|---:|---:|---:|---:|
| LLaDA | 20 | 14 | 2 | 3 | 1 |
| Dream | 20 | 13 | 3 | 2 | 2 |

Phải kiểm tra thêm tokenizer trên **generation-ready chat template thực tế**. Phép tái dựng CPU hiện tại là sensitivity test, chưa thay thế được trace tokenization trong model runner.

Có thêm 41 trường hợp answer pairs giữa các nhóm có canonical token sequence giống nhau trong phép kiểm tra dữ liệu CoverageQA. Không thể định nghĩa first divergence hữu hạn cho các cặp này.

Cần phân biệt:

\[
b(x,y)=
\begin{cases}
\min\{j:x_j\ne y_j\}, & \text{nếu tồn tại},\\
1+\min(|x|,|y|), & \text{nếu strict prefix},\\
\text{undefined}, & x=y.
\end{cases}
\]

### B. Verification prompt preprocessing lệch giữa hai nhóm B4

`F/openfirst.py` sử dụng:

```python
self.q = question.replace(TAIL, "").strip().rstrip(".") + "."
```

`TAIL` lấy từ `P/m3plus/verdict.py`:

```text
 Only provide the answer without explanation or punctuation.
```

Kết quả kiểm tra prompt:

| Dataset | Số câu khớp đúng `TAIL` |
|---|---:|
| CoverageQA test | 95/95 |
| `newq2` | 183/183 |
| B4 `shared_prefix` | 20/20 |
| B4 `multi_word` | 0/20 |

Nhóm multi-word dùng những biến thể như `the name`, `its full name`, `the idiom`.

Như vậy, verification có thể nhìn thấy format instruction ở một nhóm và không nhìn thấy ở nhóm còn lại.

Điều này không trực tiếp phủ định intervention `hot0..3` không có verification, nhưng gây nhiễu so sánh full `OpenFirst` giữa các nhóm.

**Yêu cầu** — chạy sensitivity với prompt preprocessing đồng nhất trên cả hai nhóm, giữ nguyên kết quả locked làm primary và báo sensitivity riêng.

---

## 1.8. Adaptive reuse và contamination nghiêm trọng hơn cách viết hiện tại

### Dòng thời gian cần công khai

| Thời điểm | Sự kiện | Cách phân loại |
|---|---|---|
| Trước 24/12 | HNR, LFstart2, `open`, `budget`, M3 và baselines đã dùng evaluation sets | Adaptive benchmark reuse |
| 24/12, 16:31 giờ Việt Nam | `F/PREREG_FIRST.md` khóa OpenFirst | Prospective đối với OpenFirst |
| 24/12, 16:52 | `F/PREREG_B200.md` mở rộng seeds, models, controls | Extension |
| Sau khi có một phần kết quả | Một số phân tích bổ sung được thêm | Retrospective/exploratory |
| 26/12 | `S/PREREG_HOLDOUT.md` | Holdout protocol |
| 26/12 | `S/RESEARCH_LOCK_V2_DRAFT.md` | Bản nháp chưa ký |

Tất cả sáu SHA-256 trong `PREREG_HOLDOUT.md` hiện khớp với file tại repository.

Đây là điểm tốt về version integrity. Nó không chứng minh hoàn toàn absence of exposure.

### Rủi ro của generated holdout

`newq2/newq2.jsonl` chứa 183 câu.

Cách chia đúng là:

```python
sorted(rows, key=lambda r: sha256(r["id"].encode()).hexdigest())
```

Sau đó dùng 120 câu đầu cho development và 63 câu còn lại cho holdout.

Không lấy 63 dòng vật lý cuối file.

Tôi xác minh `newq2rest63` có:

- 772 nhóm theo dữ liệu gốc.
- Median \(G=11\).
- Phạm vi \(G=6–29\).
- Không có singleton.

Báo cáo contamination đã xác định `newr_023` có giao thoa mạnh với các câu NATO.

Ngoài ra, theo tiêu chí overlap đang có, có 37 cặp được đánh dấu giữa phần rest và dev120, liên quan đến 9 ID thuộc rest:

```text
newr_001  newr_002  newr_006
newr_010  newr_011  newr_015
newr_023  newr_047  newr_082
```

Do đó cần báo:

| Phân tích | N | Vai trò |
|---|---:|---|
| `newq2rest63` | 63 | Primary locked |
| Loại `newr_023` | 62 | Prespecified sensitivity |
| Loại 9 ID có overlap với dev120 | 54 | Exploratory sensitivity |
| Fresh externally curated evaluation | 60–100 | Independent confirmation thực sự |

Không được thay primary 63 bằng subset có kết quả tốt hơn.

### Infinity-Chat

`newopen` có lịch sử 41 prompt từng được chạy một seed trên LLaDA theo hồ sơ hiện tại.

Sau khi nhận manifest phải phân biệt:

- Toàn bộ 60 prompt.
- 41 prompt từng tiếp xúc generation.
- 19 prompt còn lại nếu đối chiếu ID xác nhận phân hoạch này.

Không gọi chung cả 60 là completely untouched.

---

## 1.9. Audit pipeline thống kê và reproducibility

| Vị trí | Phát hiện | Mức |
|---|---|---|
| `F/b200_merge.py` | Có logic ưu tiên A30 cho một số duplicated keys 404/505 | P0 |
| `F/b200_report.py` | Candidate AUC có thể dùng `p` đã làm tròn thay raw logits | P0 |
| `F/b200_report.py` | Slim output không giữ toàn bộ order trace cần cho replay | P1 |
| `S/audit_group_a.py` | Một số trường hợp decided/missing được thay bằng full-model means | P0 |
| `S/report_supplement.py` | Có Cartesian fallback khi không có common seeds | P0 |
| `S/report_supplement.py` | Chưa đủ toàn bộ Holm families và contrasts B2 | P0 |
| `S/runner_3090.py` | Có thể bỏ qua model/dataset thiếu hoặc report subprocess thất bại | P0 |
| `S/blind_judge_prep.py` | Sequential blind IDs có thể làm lộ cấu trúc arm | P1 |
| `F/b200_arms.py` | Không định nghĩa trực tiếp `when31`, `when28..30` | P0 |
| `O/tables/steps.tex` | Phụ thuộc `tools/position_numbers.py`, `tools/list_only.json` chưa có trong snapshot | P0 |

**Kết luận quan trọng** — snapshot hiện tại đủ mạnh để tiếp tục nghiên cứu, chưa đủ để một reviewer độc lập regenerate toàn bộ paper.

---

## 1.10. Điều kiện phân biệt Findings với Clear Accept Main

| Mức | Hồ sơ bằng chứng |
|---|---|
| 2.5 | Manuscript hiện tại |
| 3.0 | Sửa số liệu, mô tả, artifact và hình |
| 3.5 | B1, B2, B3, ListSample end-to-end, fair latency, dual scoring |
| **4.0** | Thêm Natural-Prefix có nhận diện tốt, independent replication, causal decomposition và negative results minh bạch |
| **4.5** | Có thêm một kết quả tổng quát hóa đáng kể như OpenBranch vượt positional heuristics hoặc một phát hiện mới mạnh về tính đủ của candidate table |

---

# 2. Định vị chiến lược và kiến trúc câu chuyện

## 2.1. Lựa chọn hướng bài

Special Theme ACL 2027 trực tiếp mời nghiên cứu về decoding, cơ chế giảm diversity và các biện pháp mitigation. Bài này có sự phù hợp rất cao nếu định nghĩa rõ giới hạn của “knowledge collapse”. [ACL 2027 Main CFP](https://2027.aclweb.org/calls/main/).

| Hướng định vị | Scientific upside | Rủi ro | Khuyến nghị |
|---|---|---|---|
| Method-first `OpenFirst` | Dễ kể, dễ benchmark | ListSample shortcut, EGI, AR controls | Không ưu tiên |
| **Analysis-first + Practical Method** | Cơ chế, metric, intervention và boundary conditions tạo giá trị độc lập | Cần Natural-Prefix và causal controls tốt | **Chọn** |
| Unified `OpenBranch` | Novelty cao nếu thành công | Chưa có implementation và kết quả kiểm chứng | Prototype có điều kiện |
| Pure analysis | Chịu được negative method results | Cần causal evidence rất mạnh | Phương án dự phòng |

### Câu hỏi trung tâm

> **When a masked diffusion language model repeatedly produces the same correct answer, which decoding decisions restrict access to alternatives, and when can a small intervention recover them?**

### Giới hạn của từ “collapse”

Bài đo được:

- Sự tập trung của phân phối đầu ra.
- Sự lặp lại giữa correct generations.
- Việc candidate enumeration có thể phục hồi đáp án khác.
- Sự thay đổi do decoding interventions.

Bài chưa đo được:

- Knowledge bị xóa khỏi weights.
- Training-time model collapse.
- Cultural homogenization trên quy mô dân số.
- Chất lượng tri thức đa ngôn ngữ.

Dùng thuật ngữ chính:

**Decoding-induced answer homogenization**

và định nghĩa *answer collapse* theo nghĩa operational.

---

## 2.2. Kiến trúc lập luận đề xuất

```text
Observation
    ↓
Independent draws repeatedly recover the same correct answers.
    ↓
Measurement
    Separate accuracy, conditional repetition and coverage.
    ↓
Localization
    Does exploration help most where valid answers diverge?
    ↓
Timing
    Does the remaining continuation adapt to that decision?
    ↓
Recognition
    Can completed candidates be evaluated more reliably?
    ↓
Intervention
    Build and sample a shared candidate distribution.
    ↓
Sufficiency test
    How much does diffusion continuation add beyond the table?
    ↓
Boundary conditions
    Shared prefixes, conversational prompts, open-ended generation.
```

Điểm nhận diện bài nằm trong thứ tự này. Method là hệ quả của analysis.

---

## 2.3. Biến nghịch lý `ListSample` thành kết quả khoa học

### Bằng chứng hiện có

| Model | Method | Acc | #Ans |
|---|---|---:|---:|
| LLaDA | Det | 59.34 | 1.06 |
| LLaDA | OpenFirst | 63.50 | 1.87 |
| LLaDA | List only, expected | 63.80 | 1.89 |
| Dream | Det | 51.24 | 0.99 |
| Dream | OpenFirst | 67.84 | 2.27 |
| Dream | List only, expected | 67.98 | 2.25 |

Chênh lệch OpenFirst trừ expected list:

| Model | ΔAcc | Δ#Ans |
|---|---:|---:|
| LLaDA | −0.30 [−1.58, 0.89] | −0.02 [−0.08, 0.03] |
| Dream | −0.14 [−1.72, 1.75] | +0.02 [−0.05, 0.09] |

Các kết quả bổ trợ:

- 91.2% và 90.4% generated drafts giống greedy completion sau normalization.
- Khi cố định opening trên dev, hai correct answers khác nhau ở `0/268` và `8/291` cặp.
- Khi lấy opening độc lập, tỷ lệ tương ứng tăng lên 46.4% và 54.2%.

Đây là một phát hiện đủ thú vị để đứng riêng.

### Hypothesis cần kiểm định

\[
H_{\mathrm{suff}}:
\quad
\text{A small verified opening table captures most of the
recoverable answer variation on terse factual QA.}
\]

Phải chạy ba phiên bản:

1. `ListSample` — lấy mẫu completion trực tiếp theo \(q\).
2. `ListSample+STOP` — bảo toàn ordinary immediate STOP.
3. `ListArgmax` — kiểm tra đánh đổi accuracy và collapse khi bỏ stochasticity.

Thêm `ListSample-8` để tách candidate capacity khỏi số drafts.

### Tiêu chí equivalence đề xuất

`[NEW — cần viết mới]`, đăng ký trước khi mở kết quả thực nghiệm ListSample.

\[
|\Delta\mathrm{Acc}|<2\text{ pp},
\qquad
|\Delta\#Ans|<0.15,
\qquad
|\Delta R@8|<1.5\text{ pp}.
\]

TOST với paired 90% CI nằm hoàn toàn trong margin. Báo thêm 95% CI mô tả.

CI hiện tại chứa 0 không đủ để kết luận equivalence.

### Nếu ListSample thắng

Đưa kết quả vào abstract:

> On terse factual questions, sampling verified deterministic completions recovers nearly the same answer coverage as full diffusion decoding at lower measured cost.

Chỉ dùng câu này sau khi E7 xác nhận equivalence và latency.

Khi đó đóng góp method gồm:

- Phương án rẻ cho closed QA.
- Phương án continuation-aware cho các tác vụ còn cần generation.

### Nếu OpenFirst thắng

Xác định chính xác lợi ích đến từ đâu:

- Ambiguous opening.
- Multi-token entity.
- Greedy completion error.
- Cần điều chỉnh continuation.
- Khả năng giải quyết alias ngoài danh sách completion.

Không gom tất cả thành một claim về ưu thế diffusion.

---

## 2.4. Hai chế độ tác vụ và một nguyên tắc chung

### Closed short-answer

Trong trường hợp này, completed candidate là một proxy khả dụng cho final answer.

\[
q_{\text{closed}}(v)
\propto p(v)^{1/4}\exp(2.5s(v)).
\]

### Open-ended generation

Phần lớn candidate không kết thúc trong chiều dài cho phép. Scoring một incomplete answer trở nên thiếu ý nghĩa.

\[
q_{\text{open}}(v)\propto p(v)^{1/4}.
\]

Dữ liệu hiện tại:

| Routing trên Infinity-Chat | LLaDA | Dream |
|---|---:|---:|
| Verification thực sự chạy | 6/50 | 1/50 |
| Length gate bỏ verification | 38/50 | 45/50 |
| `<2 candidates` | 6/50 | 4/50 |

Không thể dùng thành công trên Infinity-Chat để chứng minh hiệu quả chung của self-verification.

### Cách hợp nhất có cơ sở

Dùng một framework gồm hai thành phần:

\[
\underbrace{q(v\mid x)}_{\text{opening allocation}}
\quad+\quad
\underbrace{Q(S\mid x_t)}_{\text{continuation order}}.
\]

Gắn gate verification vào tính khả dụng của candidate completion.

\[
q(v\mid x)
\propto
p(v\mid x)^{1/T}
\exp\left\{\beta\,g(x)s(v)\right\},
\]

với \(g(x)\in\{0,1\}\) cùng quy tắc thu hẹp support khi \(g=0\).

Nhưng phải xác minh bằng E8 rằng cải thiện open-ended đến từ opening law, continuation order hay giảm broken outputs.

Nếu order giải thích phần lớn kết quả, viết rõ đây là **hai cơ chế bổ trợ trong cùng một decoder**.

---

## 2.5. Tiêu đề đề xuất

### Lựa chọn ưu tiên nếu Natural-Prefix thành công

**Where Should Masked Diffusion Models Explore?  
Branch Points and Answer Homogenization in Language Generation**

### Nếu ListSample là phát hiện mạnh nhất

**How Much of Answer Diversity Is Decided at the Opening?  
An Intervention Study of Masked Diffusion Language Models**

### Nếu Natural-Prefix không xác nhận giả thuyết tổng quát

**Tracing Repeated Answers in Masked Diffusion Language Models**

Tôi ưu tiên tiêu đề thứ hai trong tình trạng bằng chứng hiện nay.

---

## 2.6. Abstract đề xuất, khoảng 170 từ

Bản dưới chỉ sử dụng các kết quả đã có. Cần cập nhật sau khi hoàn thành dual scoring và holdout confirmation.

> Masked diffusion language models can repeatedly produce the same correct answer even when many alternatives are acceptable. We study how decoding decisions contribute to this concentration by separating accuracy from repetition among correct generations. On CoverageQA, eight draws from confidence-ordered decoding recover only 1.06 and 0.99 distinct correct answers on LLaDA and Dream. Controlled interventions show that broadening sampling can recover alternatives, with the most effective position depending on where reference answers diverge in a diagnostic set. We further find that completed candidates are easier for these models to evaluate than isolated opening tokens. These observations motivate OpenFirst, which samples an opening from a shared, optionally verified candidate table and lets subsequent tokens adapt to it. Eight draws recover 1.87 and 2.27 distinct correct answers, with gains persisting after matching correct-draw counts against confidence ordering. On short questions, the candidate table alone closely predicts these results. On longer prompts, improvements primarily reflect fewer unusable generations. We report sensitivity to answer lists, prior benchmark exposure, and the computational cost of verification.

---

## 2.7. Bốn contributions chốt hạ

1. **Measurement.** Tách answer coverage thành accuracy và conditional repetition, cung cấp matched-hit, collision và micro-recall audits.
2. **Localization.** Can thiệp vào vị trí và thời điểm exploration, kiểm tra branch-point hypothesis trên cả explicit và natural-prefix diagnostics.
3. **Mechanism.** Định lượng vai trò của verified candidate distribution và phần giá trị bổ sung của continuation.
4. **Practical decoding.** Cung cấp OpenFirst cùng ListSample, báo cáo frontier quality–coverage–latency, điều kiện áp dụng và failure modes.

---

# 3. Ma trận thực nghiệm Clear Accept và tiêu chí Go/No-Go

## 3.1. Chuẩn thực nghiệm dùng chung

### Models và checkpoint identifiers

| Ký hiệu | Checkpoint | Revision prefix |
|---|---|---|
| L | `GSAI-ML/LLaDA-8B-Instruct` | `08b83a6f` |
| D | `Dream-org/Dream-v0-Instruct-7B` | `05334cb9` |
| LB | `GSAI-ML/LLaDA-8B-Base` | `0f2787f2` |
| DB | `Dream-org/Dream-v0-Base-7B` | `6572adb5` |
| Q | `Qwen/Qwen2.5-7B-Instruct` | `a09a3545` |
| A | `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f2` |
| BGE | `BAAI/bge-m3` | `5617a9f6` |

Artifact phải dùng full revisions từ `F/b200_plan.py`, không sử dụng prefix làm hash duy nhất.

### Datasets

| Mã | Dataset | N |
|---|---|---:|
| C95 | CoverageQA `test_unseen` | 95 |
| C88 | CoverageQA, \(G\ge2\) | 88 |
| CD50 | CoverageQA development | 50 |
| I50 | Infinity-Chat evaluation | 50 |
| ID30 | Infinity-Chat development | 30 |
| G120 | Generated development | 120 |
| H63 | `newq2rest` | 63 |
| S24 | `data/short_answer_suite.jsonl` | 24 |
| S30 | `data/short_test_30.jsonl` | 30 |
| O60 | `newopen.jsonl` | 60 |
| X40 | `S/data/shared_prefix_40.jsonl` | 40 |
| N90 | `[NEW — cần viết mới]` Natural-Prefix | 90 |
| F80 | `[NEW — cần viết mới]` fresh factual evaluation | 80 |

### Seeds

| Mã | Seeds |
|---|---|
| S2 | `404,505` |
| S3 | `404,505,606` |
| S5 | `404,505,606,707,808` |
| H2 | `909,1010` |
| N5 | `[NEW — cần viết mới]` `1111,1212,1313,1414,1515` |
| Dev | Closed `1`, open `101` |
| Stat | Bootstrap/permutation seed `0`, 20.000 resamples |

Quy ước N5 là đề xuất mới cần khóa trước khi chạy.

### Statistical protocol chung

Trừ khi experiment card chỉ định khác:

1. Đơn vị độc lập là question hoặc prompt.
2. Ghép theo `(dataset, model, question_id, seed)`.
3. Tính metric trong mỗi batch tám drafts.
4. Lấy trung bình theo seed bên trong question.
5. Paired question bootstrap 20.000 lần.
6. Paired sign-flip 20.000 lần, two-sided, có plus-one correction.
7. Holm correction theo family đã khóa.
8. Báo effect size, 95% CI, raw \(p\), adjusted \(p\), số question và số seed thực tế.
9. Báo kết quả riêng từng model.
10. Đối với N90, bootstrap theo matched triplets và kiểm tra thêm theo template/domain clusters.

Ký hiệu:

- `L95` — cận dưới 95% CI.
- `U95` — cận trên 95% CI.
- `Δ` — experimental arm trừ comparator.
- `NI3` — `L95(ΔAcc) ≥ −3 pp`.
- `R` — macro R@8.
- `U` — matched distinct correct answers.
- `U₂+` — matched coverage khi \(m\ge2\).
- `C` — Simpson collision.
- `SVP` — symmetric valid-pair diversity.

Các tiêu chí khóa trước giữ nguyên. Ngưỡng mới là internal decision gate đề xuất, cần đăng ký trước khi mở kết quả.

---

## 3.2. Căn cứ lập dự toán GPU

Tôi đã kiểm tra `S/plan_3090.py` bằng dry-run chỉ đọc.

| Thành phần | Cells | RTX 3090 dự toán |
|---|---:|---:|
| Toàn bộ stage hiện có, thiếu `newopen` | 10.715 | 26.54h |
| B2c khi nhận đủ 60 prompt | 960 | 6.40h |
| Tổng | 11.675 | 32.94h |

Đây là dự toán của planner, chưa tính toàn bộ overhead, restart và các kiểm tra mới.

Mô hình dự toán cho `[NEW — cần viết mới]`:

\[
H
=
\frac{\#\mathrm{cells}\times t_{\mathrm{cell}}}{3600}
\times (1+\epsilon),
\]

với \(\epsilon=0.2\) đến \(0.3\).

Một cell gồm một model, một question, một seed, một arm và một batch tám drafts.

Dùng proxy bảo thủ:

| Workload | B200 | RTX 3090 |
|---|---:|---:|
| Closed OpenFirst-like | 4.1s/cell | 7s/cell |
| Open OpenFirst-like | 11.4s/cell | 24s/cell |
| AR OpenFirst | Cần đo pilot | 11s/cell theo planner |
| Block diffusion | Cần đo pilot | 18s/cell theo planner |

Chi phí B200 cho các arm mới chỉ là planning envelope. Mọi arm có implementation khác biệt lớn phải được benchmark lại trên CD50/ID30 trước khi giữ lịch.

---

## 3.3. Experiment Cards — nhóm audit và dữ liệu hiện hữu

### E0–E5

| ID / Nguồn | Hypothesis, dữ liệu, models, seeds | Arms, metric và test | GPU và phụ thuộc | Go / Pivot / Stop |
|---|---|---|---|---|
| **E0 — P0** `[NEW — cần viết mới]` | Scorer bất thường không làm đảo chiều kết luận. C95, X40, H63, mọi model/seed có output | Legacy vs canonical vs exact. ΔAcc, R, #Ans, U, collision. Paired bootstrap | 0h. Registry làm ngay, output cần `merged/` | **Go** round-trip canonical 100%, matched gain giữ dấu. **Pivot** giảm >25%. **Stop** nếu kết quả chính dựa vào mapping sai |
| **E1 / A1 — P0** `EXISTING` + audit mới | Candidate table đủ để dự đoán phần lớn closed-QA generation. C95, L/D/DB S5, LB S2 | Full OF vs expected list, list+STOP nếu đủ logits. ΔAcc, #Ans, R, paired CI | 0h, cần `merged/` | **Go** tái lập số cũ trong sai số rounding. **Pivot** nếu thiếu STOP law. **Stop** không thay missing bằng OF |
| **E2 / A2 — P0** `EXISTING` | Matched gains không do seed matching hoặc leakage. C95/94/92/88, H63/62/54, L/D S2/S5 | OF−Det, EGI, TLC, DAEDAL. U, U₂+, collision, R, overlap interaction | 0h, cần `merged/` cho model outputs | **Go** L95 U₂+ vs Det >0 cả hai model. **Pivot** nếu chủ yếu high-overlap. **Stop** claim generalization nếu chỉ tồn tại trên overlapping questions |
| **E3 / A3 — P0** `EXISTING` + trace audit | Opening, routing và cost đúng implementation. C95, I50, X40, L/D S2/S5/H2 | `hot0..3`, `lead`, OF, `kind`, `rows`, `tokens`, STOP, FN. Exact invariants và bootstrap rates | 0h khi có logs, cần `merged/` và full traces | **Go** 100% rows giải thích được budget/routing. **Pivot** thiếu trace thì regenerate subset dev. **Stop** nếu silent missing hoặc policy khác locked hash |
| **E4 / A4 — P1** `EXISTING`, đã chạy | BGE-M3 clustering có agreement với human partitions. NoveltyBench, 100×8 | Threshold .80/.85/.90, ARI/NMI, NLI comparators. Bootstrap prompt CI bổ sung | Đã hoàn tất. 0h thêm nếu embeddings còn | **Go** giữ `.85` cố định, ARI .635. **Pivot** nhấn sensitivity. **Stop** sử dụng A4 để kết luận SVP đã được human-validated |
| **E5 / A5 — P1** `EXISTING` + `[NEW — cần viết mới]` blinding | Diversity gain không đi kèm quality deterioration lớn. I50, L/D, lấy mẫu theo seed 42 của kit | OF, Det, EGI, TLC, DAEDAL. 500 outputs/judge, 50 human pairs, paired ordinal scores, preference, κ | 0 GPU local, cần `merged/`, API và người | **Go** lower quality margin >−0.25 trên scale 1–5 đã chuẩn hóa, agreement ≥.60. **Pivot** nếu human CI rộng. **Stop** claim human quality superiority khi chưa đủ bằng chứng |

### Lưu ý E1

`S/audit_group_a.py` hiện có xử lý những trường hợp `<2 candidates`, missing hoặc thiếu odds bằng cách đặt expected list gần với full model.

Cần tách thành:

```text
valid_closed
open_unverified
decided
missing_trace
malformed_trace
```

Không được dùng output OpenFirst để điền expected ListSample rồi tuyên bố hai phương pháp tương đương.

---

## 3.4. Experiment Cards — supplementary suite đã có code

| ID / Nguồn | Hypothesis, dataset, model và seed | Arms, metric và test | GPU dự toán và phụ thuộc | Go / Pivot / Stop |
|---|---|---|---|---|
| **E6a / B1 — P0** `EXISTING` | Lợi ích không chỉ do top-p. C95, L/D, S3 | `daedal_topp`, `tct_topp`, `tlc_topp` vs raw và OF. 1.710 cells. Acc/R/#Ans, paired Holm | 3090 2.11h, B200 khoảng 1–2h. Ngay | **Go** không baseline nào đồng thời đạt Acc và R ≥ OF. **Pivot** nếu một model bị dominate. **Stop** claim Pareto superiority nếu hai model đều bị dominate |
| **E6b / B1_ext — P1** `EXISTING` | Kết quả B1 mở rộng cho EOSER/TAPS. C95, L/D, S2 | `eoser_topp`, `taps_topp`, 760 cells. Đo raw→top-p và OF→top-p | 3090 1.48h, B200 khoảng 1h. Ngay | Như E6a. Planner chỉ dùng S2. Nếu thực hiện đủ S3, bổ sung 380 cells `[NEW — cần viết mới]`, khoảng .74h local |
| **E6c / B2a — P0** `EXISTING` | Generalization closed QA. H63, L/D, H2 | `openfirst`, `det_post`, `egi_paper`, `daedal`, `tlc_off32`. 1.260 cells. Paired bootstrap 20k | 3090 2.18h, B200 1–2h. Ngay sau preflight | **Go** từng model L95 ΔR vs Det/DAEDAL/TLC >0, NI3 vs Det, L95 ΔAcc vs EGI >0. **Pivot** công bố từng điều kiện trượt. **Stop** tuning/reopening holdout |
| **E6d / B2b — P0** `EXISTING` | Format compliance được duy trì. S30, L/D, H2 | 5 arms như B2a. 600 cells. Compliance, Rep4, prompt-cluster CI | 3090 1.04h, B200 .6–1h. Ngay sau preflight | **Go** từng model compliance ≥.85, Rep4 <.02. **Pivot** fail một model thì scope restriction. **Stop** claim format-safe tổng quát |
| **E6e / B2c — P1** `EXISTING` | Generalization open text. O60, L/D, H2 | OF, Det, EGI, TLC. 960 cells. SVP, valid-pair rate, conditional distance, Rep4 | 3090 6.40h, B200 2.5–4h. Cần `newopen.jsonl` | **Go** L95 ΔSVP vs Det/TLC >0, mean Rep4 <.02. **Pivot** riêng 41/19 prompts. **Stop** claim semantic spread nếu gain chỉ ở validity |
| **E6f / B3 — P0** `EXISTING` | Temperature và prefix protection có đóng góp riêng. C95/I50 L/D S2 | `prior16`, `release1`, OF, `beta0`. 960 cells. Δ#Ans, Acc, broken, SVP | 3090 2.81h, B200 1.5–2h. Ngay, cần `merged/` để so | **Go** L95 #Ans(`beta0−prior16`) >0, U95 broken(OF−release1)<0 nếu muốn claim prefix benefit. **Pivot** loại component không có hiệu ứng |
| **E6g / B4 — P1** `EXISTING` | Shared-prefix là boundary condition. X40, L/D H2 | OF, Det, EGI, `lead`. 640 cells. Acc/R/#Ans/routing theo branch | 3090 1.24h, B200 .7–1h. Ngay, tránh rerun nếu logs đã đủ | **Go** tái lập Table 9 và breakdown. **Pivot** coi là explicit diagnostic. **Stop** suy luận natural-prefix generalization |
| **E6h / C1 — P1** `EXISTING` | Opening rule có thể chuyển sang AR và chi phí khác nhau. C95 S2 + CD50 seed1, Q/A | `ar_openfirst`, `ar06`, `ar10` và L/D OF. 480 cells mới. Acc/R/U, calls, actual tokens, latency | 3090 1.47h nếu đủ hai checkpoint. B200 pilot, dự trù 1–3h. Ngay | **Go** xác định architecture-specific effect trên matched evaluation. **Pivot** nếu AR tương đương thì claim architecture-agnostic. **Stop** claim diffusion superiority từ implementation AR chưa tối ưu |
| **E6i / C2a — P1** `EXISTING` | Verification hữu ích ít hơn trên Base. LB C95 S2 | `beta0`, `nocheck`, `lead`, `opendet`. 760 cells. ΔAcc, R, verifier ranking | 3090 1.48h, B200 .8–1.2h. Ngay nếu checkpoint có sẵn | **Go** báo interaction model×verification và CI. **Pivot** scope theo instruction tuning. **Stop** suy diễn causal alignment nếu interaction không xác định |
| **E6j / C2a_seeds — P2** `EXISTING` | LB không phụ thuộc S2 | LB C95/I50 seeds 606/707/808, OF Det EGI DAEDAL TLC, 2.175 cells | 3090 6.92h, B200 3–5h. Ngay nếu đủ thời gian | **Go** direction S2/S5 nhất quán. **Pivot** báo seed instability. Không gọi là full 11-arm S5 |
| **E6k / C2b — P2** `EXISTING` | Ý tưởng opening chuyển được sang block diffusion | LLaDA2.0-mini, C95 S2. `llada2_det`, `llada2_ord20`, `llada2_openfirst`, 570 cells | 3090+A4000 2.85h theo planner. Cần checkpoint và kiểm tra BF16 fit | **Go** ΔR positive và NI3 với cost ledger đầy đủ. **Pivot** transfer prototype. **Stop** so với full Eq. (5) như cùng thuật toán |
| **E6l / C3 — P1** `EXISTING` | Không phụ thuộc quá mức vào threshold và list size | CD50 seed1, ID30 seed101, L/D. `of_always_check`, `of_always_open`, `of_shown8`, `of_shown16`, `of_most8`, 800 cells | 3090 2.97h, B200 1–2h. Ngay | **Go** thay 8/12/16 không làm đảo dấu OF−Det, thay đổi R <2pp và SVP <.02 ở phần lớn cấu hình. **Pivot** thừa nhận sensitivity. Không tune bằng test |

### Những chỉnh sửa cần làm trước khi tin kết quả nhóm E6

#### B1

`enforce_top_p=True` phải được xác minh thực sự tác động vào upstream sampling.

`[NEW — cần viết mới]` thêm instrumentation:

- Tổng lần hook được gọi.
- Nucleus retained mass.
- Sampled tokens outside support.
- MASK exclusion.
- Chênh lệch raw và truncated distribution.
- Number of changed draws trên 10 dev questions.

Một wrapper có thể không tác động nếu upstream không gọi đúng hàm được patch.

Ngoài ra top-p parity chưa giải quyết pre-sample/post-sample ranking. Cần E10b.

#### C1

Implementation AR hiện có những khác biệt quan trọng:

- Một số verification passes tuần tự.
- Không tận dụng đầy đủ KV cache.
- LIST verification kiểu causal.
- Số rows được đếm có nguy cơ thiếu.

`[NEW — cần viết mới]` bổ sung forward hook thực đo, AR batching và KV-enabled sensitivity. Nếu không hoàn thành, giữ quality comparison và tránh claim wall-clock architecture superiority.

#### C2b

Đây là transfer prototype với block size 32, opening intervention và order heuristic riêng. Chưa có căn cứ xem nó là OpenFirst nguyên bản trên một checkpoint thứ ba.

---

## 3.5. Experiment Cards — thực nghiệm mới bắt buộc cho ACL Main

Tất cả các thí nghiệm từ E7–E17 dưới đây đều mang nhãn **`[NEW — cần viết mới]`** đối với phần implementation hoặc protocol tương ứng.

| ID | Hypothesis và thiết kế | Metrics, statistical test | GPU dự toán và dependency | Go / Pivot / Stop |
|---|---|---|---|---|
| **E7 — P0. ListSample end-to-end** | C95 L/D S5, X40 H2. OF, ListSample, ListSample+STOP, ListArgmax, ListSample-8 | Acc/R/#Ans/U, TOST, actual seconds, calls, tokens. K=1/8/16 | B200 2–5h, local 4–9h. Cần implementation mới, không cần merged để bắt đầu | **Go** equivalence và tiết kiệm ≥25% latency để claim practical shortcut. **Pivot** xác định continuation-critical strata. **Stop** claim equivalence từ expected scores đơn thuần |
| **E8 — P0. Infinity Eq. (5)** | I50 L/D S2, 8 arms factorial và reference anchors. 1.600 cells cho 8 arms | SVP, broken, valid-pair share, distance, quality. Paired interaction CI, Holm | B200 5–7h, local 11–14h. Ngay sau implementation | **Go** L95 SVP order effect >0 và giảm broken. **Pivot** credit cho order hoặc opening theo interaction. **Stop** gán gain cho verifier nếu gần như không bật |
| **E9 — P1. Natural-Prefix** | N90 L/D N5, `lead`, `hot0..3`, 4.500 cells | Primary DiD, U₂+, R, Acc, exposure, cluster bootstrap | B200 6–8h, local 10–13h. Cần dataset mới | **Go** DiD ≥.30 và L95>0 mỗi model, cùng hướng matched. **Pivot** hiệu ứng một family. **Stop** universal branch claim nếu không replicate |
| **E10a — P0. Fair latency/Pareto** | CD50/ID30 pilot, timed subset 24/12, L/D, 3 repetitions, paired benchmark | Median/P95 latency, peak VRAM, calls, token-FLOPs, throughput, quality frontier | B200 5–9h, local 3–6h subset. Cần fair runner mới | **Go** ≥1 OF/ListSample cấu hình nondominated, latency reproducible. **Pivot** quality-first. **Stop** efficiency claim nếu dominated |
| **E10b — P1. Ranking parity** | C95 L/D S2, Det pre/post, top-p matched controls, sham RCD, stable ties | ΔAcc/R/U, realized selection order, tie rate, seed-level robustness | B200 2–4h, local 4–7h. Cần code mới | **Go** matched advantage tồn tại khi ranking convention đổi. **Pivot** xác định contribution do ranking. **Stop** causal positional attribution nếu sham giải thích hiệu ứng |
| **E11 — P1. Step 31/32 replay** | C95 L/D S2, 2×2 distribution×adaptation, endpoints và sham | ΔAcc, #Ans, U₂+, interaction, conditional KL diagnostics | B200 2–4h, local 4–8h. Cần traces hoặc regenerate | **Go** adaptation có CI tách 0 trên outcome được claim. **Pivot** distribution/context effect. **Stop** dùng timing curve làm bằng chứng nhân quả riêng adaptation |
| **E12 — P1. Position × Verification** | C95 L/D S2. First, entropy, random eligible, oracle × β0/2.5, 3.040 cells | Main effects, interaction, R/Acc/U, candidate coverage, paired Holm | B200 4–6h, local 7–11h. Cần generic anchor implementation | **Go** interaction hoặc position effect có L95>0 theo hypothesis. **Pivot** verifier generic. **Stop** first-specific method claim nếu các vị trí tương đương |
| **E13 — P0. Metric audit** | C95/88, H63, tất cả arms có raw results | Macro R88, micro-R, U₂+, Simpson, ΔD8−D40. Bootstrap và Holm | 0h CPU, cần `merged/` | **Go** OF−Det giữ dấu và L95>0 trên U₂+ và R88. **Pivot** nếu chỉ gain ở singleton/small G. **Stop** pure repetition claim nếu collision không hỗ trợ |
| **E14 — P1. Human validation** | X40, N90, H63, C95, I50. Hai annotators độc lập | Completeness, scorer precision/recall, verifier FN, preference, agreement | 0 GPU. Ước tính 35–65 person-hours. Một phần cần outputs | **Go** adjudicated accuracy ổn định và agreement ≥.60. **Pivot** uncertainty bands. **Stop** claim human quality hoặc gold completeness nếu không kiểm chứng |
| **E15 — P1. Non-terse probe** | C95 L/D S2, 2 prompt variants mới × OF/Det/EGI/lead, 3.040 cells mới | Acc/entity coverage, compliance, first-answer location, Δ treatment by format | B200 4–6h, local 7–10h. Ngay sau prompt lock | **Go** ≥50% matched gain giữ được và L95>0 trên natural format. **Pivot** concise constrained QA. **Stop** broad conversational claim nếu hiệu ứng mất |
| **E16 — P2. OpenBranch** | CD50/ID30 chọn threshold, N90 L/D N5 và C95 S2. OF, OpenBranch, entropy, oracle | Branch localization accuracy, ΔR/U/Acc, overhead, noninferiority | B200 4–8h, local 8–15h. Cần E9 và implementation mới | **Go** shared-prefix Δ#Ans ≥.25, L95>0, immediate NI3, overhead ≤20%. **Pivot** exploratory prototype. **Stop** nâng thành flagship nếu không vượt |
| **E17 — P1. Independent fresh set** | F80 L/D N5, OF Det EGI ListSample+STOP, 3.200 cells | R, Acc, U₂+, collision, replication CI | B200 4–6h, local 7–10h. Cần independent curation | **Go** L95 ΔR và U₂+ vs Det >0, NI3, report EGI independently. **Pivot** mixed replication. **Stop** generalization claim khi đảo chiều |

Các dự toán trên có thể dùng chung baseline, cached traces và outputs giữa các thí nghiệm. Không cộng cơ học toàn bộ cột thời gian nếu tái sử dụng được artifacts.

---

## 3.6. E7 — Đặc tả ListSample end-to-end

### Arms

| Arm | Cách sinh |
|---|---|
| `ListSample` | Lấy mẫu \(v\sim q\), trả greedy completion \(c_v\) |
| `ListSample+STOP` | Lấy ordinary immediate STOP với xác suất \(\rho\), nếu không STOP thì trả \(c_v\) |
| `ListArgmax` | Chọn \(\arg\max_v q(v)\), trả completion |
| `ListSample-8` | Chỉ tối đa 8 candidates, các bước verification còn lại tương ứng |
| `OpenFirst` | Bảng giống nhau, tiếp tục diffusion |
| `No-check list` | \(\beta=0\), cùng support nếu có thể |
| `EGI` | Published comparator |
| `Det` | Reference |

### Nguyên tắc thực thi

- Không đọc gold labels trong generation.
- Không deduplicate output khi tính diversity.
- Candidate table dùng chung cho tám draws như OpenFirst.
- `decided` phải có policy fallback độc lập và được tính chi phí.
- Trường hợp `open` báo tỷ lệ unsupported hoặc tiếp tục bằng decoder đã định trước.
- Không trả incomplete candidate như một câu trả lời hoàn chỉnh rồi bỏ qua trong metric.
- Giữ verifier score tự nhiên, không thay bằng oracle score.
- Nếu cần ordinary STOP trên shortened canvas, tính đúng forward tương ứng và ghi vào cost ledger.

### K=1

Một câu hỏi quan trọng mà bài hiện chưa trả lời được.

Cấu hình 16 candidates có thể sử dụng 67 sequence evaluations trước khi diffusion bắt đầu. Trong khi một Det draft trên closed QA chỉ cần 32 steps.

Do đó báo hai estimands:

1. **Native K=1** — chi phí thực tế trả toàn bộ table setup cho một output.
2. **Amortized K=8/16** — chi phí trung bình trên mỗi draft khi chia sẻ bảng.

`opening.K` và các wrapper hiện có nhiều giả định \(K=8\), nên K=1 và K=16 cần implementation mới thực sự.

Không được đo K=8 rồi chia 8 để suy ra single-request latency.

---

## 3.7. E8 — Infinity-Chat factorial cho Eq. (5)

Thiết kế chính:

| Arm | Opening | Continuation | Verification |
|---|---|---|---|
| A | First \(T=.6\) | Confidence | Off |
| B | First \(T=.6\) | Eq. (5) | Off |
| C | First broad | Confidence | Off |
| D | First broad | Eq. (5) | Off |
| E | EGI | EGI continuation | Off |
| F | EGI | Eq. (5) | Off |
| G | First broad | Eq. (5) | Forced on |
| H | First broad | Eq. (5) | Natural gate |

Đối chiếu thêm `release1`, `lead`, `opendet` với output hiện có.

### Hai cấp độ fairness

- **Fixed canvas** — đồng nhất chiều dài, chi phí dư báo riêng, nhằm nhận diện mechanism.
- **Fixed budget** — trừ chi phí bảng như deployment, nhằm đánh giá practical quality.

Không dùng forced-check với list 16 và so trực tiếp với arm open-support 8 rồi kết luận thuần tác động của verification. E8 cần lưu thêm common-support sensitivity trên \(V_8\).

### Decomposition

Với \(V_b\) là tỷ lệ valid pairs của batch và \(D_b\) là khoảng cách trung bình trên valid pairs:

\[
\mathrm{SVP}_b=V_bD_b.
\]

Đối với hai phương pháp \(A,B\), quy ước \(D_b=0\) khi không có valid pairs chỉ trong phép decomposition:

\[
\Delta\mathrm{SVP}
=
\frac12(V_A-V_B)(D_A+D_B)
+
\frac12(D_A-D_B)(V_A+V_B).
\]

Tính theo paired batches trước khi lấy trung bình.

Số hiện có so EGI:

| Model | Δ valid pairs | Δ conditional distance |
|---|---:|---:|
| LLaDA | +9.2 pp | −.003 [−.019,.011] |
| Dream | +7.6 pp | +.010 [−.010,.029] |

**Claim hợp lệ hiện tại** là cải thiện valid-pair diversity, chủ yếu nhờ giảm generation failures.

---

## 3.8. E9 — Xây dựng Natural-Prefix Diagnostic

Đây là thí nghiệm có expected score lift cao nhất.

### A. Cấu trúc dataset N90

`[NEW — cần viết mới]`

| Stratum | Branch point | N | Vai trò |
|---|---|---:|---|
| N1 | \(b=1\) | 30 | Immediate branching |
| N2 | \(b=2\) | 30 | Natural late branching |
| N34 | \(b=3,4\) | 30 | Longer natural prefix |
| Tổng | | **90** | 30 matched triplets |

Phân bổ theo năm domain:

| Domain | N1 | N2 | N34 |
|---|---:|---:|---:|
| Geography / institutions | 6 | 6 | 6 |
| Science / taxonomy | 6 | 6 | 6 |
| Arts / literature | 6 | 6 | 6 |
| Sports / organizations | 6 | 6 | 6 |
| Technology / named products | 6 | 6 | 6 |

Nếu không tìm đủ các câu tự nhiên có \(b=3,4\), khóa một thiết kế rút gọn \(N=60\), gồm N1 và N2, trước khi xem output models. Khi đó N34 chỉ là extension.

### B. Tiêu chí tuyển chọn

1. Mỗi câu có \(G=4–8\) canonical entities.
2. Mỗi triplet có cùng \(G\), ưu tiên exact matching.
3. Median token length giữa các câu trong triplet chênh không quá một token.
4. Median character length chênh tối đa 20% nếu có thể.
5. Cùng entity type và domain.
6. Không có chỉ dẫn như `starts with`, `begins with`, `whose first word is`.
7. Không yêu cầu sao chép một literal string từ prompt vào đầu output.
8. Không cài prefix bằng ví dụ ngay trong câu hỏi.
9. Câu hỏi phải có tập đáp án có thể kiểm chứng từ nguồn độc lập.
10. Không dựa vào model outputs để chọn câu nào được giữ lại.

### C. Cách xác định branch point

Với tập canonical answers \(G_q\):

\[
b(q)
=
\operatorname{mode}_{g<h}
\operatorname{LCPdiv}(a_g,a_h).
\]

Tie được giải theo vị trí sớm hơn, giống protocol hiện tại.

Lưu thêm branch concentration:

\[
\kappa(q)=
\frac{
\#\{(g,h):b(g,h)=b(q)\}
}{
\binom{G_q}{2}
}.
\]

Ngưỡng tuyển đề xuất:

\[
\kappa(q)\geq0.6
\]

trên cả hai tokenizer.

Tính cả:

- Canonical spelling.
- Leading space.
- Actual generation context.
- Alternative accepted aliases.
- Entity-normalized spelling.

Phân loại primary theo tokenizer tương ứng. Nếu tokenizer disagreement vượt 10%, báo intersection subset và model-specific strata, không ép phân nhóm chung.

### D. Human validation

Hai annotators độc lập xác minh:

- Mỗi entity thực sự hợp lệ.
- Không có duplicate entities.
- Không bỏ sót obvious accepted answers.
- Không có explicit prefix leakage.
- Câu hỏi có thể được trả lời tự nhiên.
- Alias không thay đổi entity identity.
- Không có chủ đề trùng sát với C95, CD50, G120, H63 và X40.

Candidate pool ban đầu nên có khoảng 150–200 câu để lọc còn 90. Đây là dự toán tuyển chọn, chưa có dataset tương ứng trong repo.

### E. Experimental arms

```text
lead
hot0
hot1
hot2
hot3
```

Các arm `hot0..3` trong `F/b200_arms.py` là zero-based. `hot0` tương ứng position 1.

Phải lưu:

- Targeted position.
- Có thực sự chạm vị trí đó trước STOP hay không.
- Số candidates được offer.
- Token được sample.
- First committed STOP.
- Actual selected position.

Primary là intention-to-treat trên toàn bộ questions.

Exposure-conditioned analysis chỉ là sensitivity.

### F. Primary contrast

\[
\begin{aligned}
\Delta_{1}
&=
\mathbb E[
D_8(\mathrm{hot1})-D_8(\mathrm{hot0})
\mid b=1],\\
\Delta_{2}
&=
\mathbb E[
D_8(\mathrm{hot1})-D_8(\mathrm{hot0})
\mid b=2],\\
\mathrm{DiD}
&=\Delta_2-\Delta_1.
\end{aligned}
\]

Dự đoán:

\[
\Delta_1<0,\qquad
\Delta_2>0,\qquad
\mathrm{DiD}>0.
\]

Secondary:

\[
D_8(\mathrm{hot}_{b-1})
-
D_8(\mathrm{hot0})
\quad \text{trên }b\in\{3,4\}.
\]

### G. Power và giới hạn

Với 30 matched triplets, paired standardized effect tối thiểu có thể phát hiện ở mức xấp xỉ 80% power và two-sided \(\alpha=.05\) là khoảng:

\[
d\approx\frac{1.96+0.84}{\sqrt{30}}
\approx0.51.
\]

Đây là xấp xỉ optimistic trước multiple testing và clustering.

Nếu expected DiD nhỏ hơn 0.3 với SD lớn, cần mở rộng lên 45–60 câu mỗi stratum. Không được xem năm generation seeds như năm lần tăng sample size độc lập.

---

## 3.9. E10 — Fair wall-clock và FLOPs Pareto

### Protocol

`[NEW — cần viết mới]`

1. Cùng B200, cùng BF16, cùng checkpoint revision.
2. Cùng prompt token IDs và reference canvas, trừ budget-aware analyses.
3. Batch 8 cho generation chính.
4. Không dùng `run_first.lean` trong fair full-batch mode.
5. Vô hiệu hóa auto-chunk tại các sampler callers tương ứng.
6. Giữ nguyên OpenFirst hook trên candidate sampling.
7. Xác nhận thực tế tensor shapes bằng profiler.
8. `torch.cuda.synchronize()` trước và sau timed region.
9. Ba warm-up requests.
10. Ba timed repetitions trên cùng prompt set.
11. Xen kẽ arm order theo block để giảm thermal/time drift.
12. Báo median, P95, paired latency ratio và peak allocated VRAM.
13. Phân tách model loading, tokenization, GPU decoding, CPU postprocessing và embedding evaluation.

### Bộ arms tối thiểu

| Arm | K |
|---|---:|
| Det legacy | 8 |
| Det fair | 8 |
| EGI | 8 |
| EGI | 16 |
| TLC | 8 |
| DAEDAL | 8 |
| OpenFirst legacy | 8 |
| OpenFirst fair | 8 |
| ListSample+STOP | 1, 8, 16 |
| EGI + verifier | 8 |
| Prism-style self-verification comparator | 8 |

Comparator cuối là `[NEW — cần viết mới]`. Nếu chưa tái lập đúng Prism, phải gọi là *Prism-inspired comparator* và mô tả sai khác.

### FLOPs

Ghi từng forward với:

\[
(B_j,L_j,d,h,d_{\text{ff}},n_{\text{layers}}).
\]

Đối với dense Transformer, có thể báo approximate model FLOPs theo kích thước thực của projection matrices và attention:

\[
\widehat F_j
=
2B_jL_j\sum_{\ell}\#W_{\ell,\mathrm{linear}}
+
4B_jL_j^2
\sum_{\ell}d_{\ell,\mathrm{attn}}
+
F_{\mathrm{lmhead},j}.
\]

Công thức cần thích nghi với kiến trúc GQA, gated MLP và phần logits thực sự tính.

Báo riêng:

\[
\mathrm{TokenEvaluations}
=\sum_j B_jL_j.
\]

Không gọi token evaluations là FLOPs chính xác. CPU sorting, sampling, DP, synchronization và memory bandwidth cần được phản ánh trong wall-clock.

### Pareto

Hai trục chính:

\[
(\mathrm{seconds/request},\ \#Ans@K)
\]

và

\[
(\mathrm{seconds/request},\ \mathrm{Acc}).
\]

Thêm constraint:

\[
\Delta\mathrm{Acc}\ge-3\text{ pp vs Det}.
\]

Đối với EGI16, báo cả:

- Coverage thực tế ở 16 draws.
- Coverage trên tám draws được subsample không dùng gold.
- Chi phí khi cung cấp đủ 16 outputs.
- Trường hợp rerank 16→8 nếu có rule xác định trước.

Không đồng nhất `EGI16` với extrapolation `2 × EGI8`.

---

## 3.10. E11 — 2×2 Step 31/32 causal replay

### Vấn đề hiện tại

Số đã có:

| Model | Δ#Ans 31−32 | Δmatched #Ans | Diễn giải |
|---|---|---|---|
| LLaDA | +.23 [.11,.35] | +.11 [.03,.19] | Có thành phần giảm repetition |
| Dream | +.42 [.26,.59] | +.06 [−.01,.13] | Phần lớn liên quan accuracy |

Trên Dream, accuracy thay đổi khoảng 17.4 điểm.

Do đó timing intervention hiện tại chưa nhận diện riêng cơ chế continuation adaptation.

### Replay đề xuất

`[NEW — cần viết mới]`

Lưu common state \(H_{30}\) sau bước 30, với position 1 chưa điền.

Tạo hai opening laws:

\[
p_{31}(v)=P(X_1=v\mid H_{30}),
\]

\[
p_{32}(v)=P(X_1=v\mid H_{31}^{\mathrm{late}}).
\]

Trong \(H_{31}^{\mathrm{late}}\), giữ position 1 masked và chọn các companion positions bằng cùng một policy đã khóa.

Tạo bốn cells:

| | Continuation không thấy opening | Continuation thấy opening |
|---|---|---|
| Draw \(p_{31}\) | \(Y_{31,0}\) | \(Y_{31,1}\) |
| Draw \(p_{32}\) | \(Y_{32,0}\) | \(Y_{32,1}\) |

Để so sánh adaptation:

- Giữ cùng một continuation backbone \(H_{31}^{*}\).
- Giữ cố định các companion tokens.
- Dùng cùng uniforms cho những token còn lại.
- Ở điều kiện `visible`, đưa \(v\) vào position 1 trước final forward.
- Ở điều kiện `hidden`, giữ MASK khi tính continuation logits, sau đó chèn \(v\).
- Không cho phép `hidden` nhìn thấy opening qua cache hoặc auxiliary state.

### Estimands

\[
\tau_{\mathrm{adapt}}
=
\frac12\sum_{a\in\{31,32\}}
\mathbb E[Y_{a,1}-Y_{a,0}],
\]

\[
\tau_{\mathrm{law}}
=
\frac12\sum_{c\in\{0,1\}}
\mathbb E[Y_{31,c}-Y_{32,c}],
\]

\[
\tau_{\mathrm{interaction}}
=
(Y_{31,1}-Y_{31,0})
-
(Y_{32,1}-Y_{32,0}).
\]

### Cảnh báo identification

Tại bước 31, chọn position 1 có thể thay đổi số lượng và danh tính các companion tokens. Replay dùng chung \(H_{31}^{*}\) là controlled intervention, không mặc nhiên là exact decomposition của natural 31→32 effect.

Phải thêm:

- Natural `when31`.
- Natural `when32`.
- Sham replay tái tạo từng endpoint.
- Báo bridge gap giữa controlled và natural states.
- Kiểm tra riêng STOP và vị trí 2 còn masked.

**No-Go** cho claim causal adaptation nếu replay không tái lập endpoint trong khoảng sai số đã định hoặc chỉ có distributional effect.

---

## 3.11. E12 — Position × Verification factorial

| Position | \(\beta=0\) | \(\beta=2.5\) |
|---|---|---|
| First | P1-U | P1-V |
| Highest entropy | PH-U | PH-V |
| Random eligible | PR-U | PR-V |
| Oracle branch | PB-U | PB-V |

Thiết kế:

- C95, L/D, S2.
- Tất cả dùng candidate cap 16, \(T=4\), top-p=.95.
- Chọn cùng eligible positions trong primary analysis, ưu tiên 1–12 để candidate nằm trong verification window.
- Có sensitivity dùng 1–46 để tái hiện checked EGI protocol hiện có.
- Cố định continuation policy, total canvas và evaluation budget giữa các arm.
- Candidate completion luôn chứa targeted token.
- Với vị trí lớn hơn 1, mô tả cách hoàn thành prefix trước targeted token.
- Ghi tỷ lệ entropy chọn position 1.
- Oracle dùng reference answers chỉ trong diagnostic, không xuất hiện trong practical decoder.

### Quan sát đã có cần đưa lên main

| Arm | L Acc | L #Ans | D Acc | D #Ans |
|---|---:|---:|---:|---:|
| EGI | 53.92 | 1.80 | 46.89 | 1.84 |
| Checked EGI | 65.13 | 1.84 | 64.63 | 2.10 |
| OpenFirst opening, then confidence | 62.71 | 1.84 | 66.50 | 2.21 |

Entropy chọn position 1 trên khoảng 52% và 54% câu.

Điều này đã gợi ý rằng verifier có tính tổng quát hơn first-position strategy. Cần tách chính xác:

\[
\tau_V(P)
=
Y(P,\beta=2.5)-Y(P,\beta=0)
\]

và

\[
\tau_{P\times V}
=
\tau_V(P_1)-\tau_V(P_H).
\]

Nếu interaction gần 0, chuyển claim thành **candidate verification at informative positions**.

---

## 3.12. E13–E15 — Validation, behavior và ecological validity

### E13. R88 và conditional repetition

Thực hiện đúng các metric ở Mục 4.4.

Báo thêm:

- Tỷ lệ \(m=0\).
- Tỷ lệ \(m=1\).
- Tỷ lệ \(m\ge2\).
- Số question có ít nhất một seed pair đủ điều kiện.
- Cùng estimand trên common-support subset của các baseline chính.

### E14. Human Validation Audit

Đề xuất gói kiểm toán thủ công:

| Hạng mục | Số lượng | Đơn vị đánh giá |
|---|---:|---|
| CoverageQA alias anomalies | 106 | Alias occurrences |
| Candidate registry duplicate cases | Toàn bộ flagged groups | Entity |
| X40 | 40 câu, toàn bộ 504 alias occurrences | Dataset validation |
| N90 | 90 câu | Blind dataset validation |
| H63 | 63 câu | Gold list validation |
| Default accept vs exact reject | 200 | Generated answers |
| Verifier false negatives | 150 | Verified candidate completions |
| Human open-ended comparison | 50 cặp | Paired drafts |

Ưu tiên double annotation cho mọi trường hợp ambiguous và mọi negative case.

#### Popularity bias

Với các candidate hợp lệ:

\[
\Pr(\mathrm{FN}=1)
=
\sigma\left(
\alpha+
\beta_1\log f_g+
\beta_2\log p(v)+
\beta_3L_g+
\beta_4\mathrm{domain}
\right).
\]

Ở đây \(f_g\) cần đến từ một nguồn popularity độc lập được xác định trước.

Nếu chưa có external frequency source, dùng `p(v)` như proxy cho model preference và gọi đúng tên **model-prior bias**. Không đồng nhất nó với cultural popularity.

Kiểm tra thêm:

- Tỷ lệ valid candidates bị giảm mass sau verification.
- Tỷ lệ valid tail candidates có \(q(v)<0.01\).
- Số entity hợp lệ biến mất khỏi empirical K=8.
- Ví dụ Tesla và các trường hợp model-family disagreement.

### E15. Non-terse và conversational prompt

Dùng cùng C95 để tạo hai điều kiện mới:

1. Xóa exact terse suffix.
2. Cho phép short conversational response hoặc một lời giải thích ngắn.

Giữ điều kiện gốc làm anchor.

Đánh giá riêng:

- Strict format compliance.
- Entity correctness.
- Entity coverage.
- Vị trí bắt đầu entity đầu tiên.
- Prefix như `The`, `One`, `A`, `An`, `I`.
- Tỷ lệ opening branch thực sự nằm trong entity.
- Tỷ lệ bảng bị `open` hoặc `decided`.

Scorer cho conversational outputs phải được kiểm toán vì boundary matching có thể thưởng nhiều entity xuất hiện trong cùng câu. Khóa quy tắc lấy một proposed answer chính và human audit 100 outputs.

---

## 3.13. E16 — OpenBranch prototype

Không thay đổi `F/openfirst.py` đã khóa.

`[NEW — cần viết mới]` triển khai một arm riêng.

### Phiên bản tối giản

Với mỗi bước left-to-right trong prefix:

\[
H_i
=
-\sum_{v}\tilde p_i(v)\log\tilde p_i(v),
\]

trong đó \(\tilde p_i\) là non-stop distribution sau khi chuẩn hóa.

Chọn

\[
i^*
=
\min\{
i\le4:
|V_i|\ge2,\ 
H_i\ge\tau
\}.
\]

Nếu không có vị trí phù hợp, giữ ordinary sampling hoặc fallback đã đăng ký trước.

Tại \(i^*\):

\[
q_{i^*}(v)\propto p_{i^*}(v)^{1/4}.
\]

Ưu tiên prototype không verification để cô lập locality.

### Grid trên development

\[
\tau\in\{0.5,1.0,1.5,2.0\}
\]

đơn vị nat. Đây là grid mới đề xuất.

- CD50 seed 1.
- ID30 seed 101.
- Cố định một threshold theo objective và tie-break rule trước N90.
- Chỉ cho phép một broadening event mỗi draft.

### Rủi ro compute

Khi các drafts đã có prefix khác nhau, chúng không còn chia sẻ cùng candidate table.

Không được tính một table chung cho những context khác nhau.

Chi phí phải tính trên số unique prefix contexts. Nếu mở rộng sang verification, phải có:

- Maximum unique contexts.
- Maximum extra rows.
- Fallback khi vượt reserve.
- Không dùng future information hoặc gold branch.

### Gate

OpenBranch chỉ được nâng thành flagship nếu:

1. Trên N2/N34, Δ#Ans so với OF ≥.25 và L95>0.
2. Trên N1 và C95, đạt NI3.
3. U₂+ không suy giảm đáng kể.
4. Overhead latency ≤20%.
5. Không chọn threshold trên N90.

Nếu trượt một trong các điều kiện, đưa vào appendix như exploratory extension.

---

## 3.14. E17 — Fresh blind evaluation tránh contamination

Một validation set độc lập thực sự cần giao cho người không tham gia tuning xây dựng.

### Quy trình

1. Khóa decoder, scorers, seeds, hypotheses và evaluation code.
2. Một coauthor độc lập xây dựng 80 câu từ nguồn có thể kiểm chứng.
3. Không dùng C95, G120, H63 hoặc model outputs làm template.
4. Kiểm tra exact normalized match, question Jaccard, alias Jaccard, near-duplicate entity sets.
5. Người curate không xem model ranking trước khi freeze danh sách.
6. Hai annotators xác minh tập đáp án.
7. Tạo manifest và SHA-256 trước generation.
8. Thực hiện một lượt generation.
9. Chỉ cho phép retry vì lỗi kỹ thuật đã ghi log, không mở kết quả để thay model.
10. Giữ toàn bộ trường hợp âm và ambiguous trong báo cáo.

Nếu không đủ thời gian xây dựng F80, ưu tiên N90 đạt chuẩn và dùng H63 làm confirmation có giới hạn về provenance.

---

# 4. Khắc phục pháp y số liệu, toán học và tái lập

## 4.1. Đóng từng bất thường số liệu

| Bất thường | Kết luận hiện tại | Quy trình đóng | Gate |
|---|---|---|---|
| `−0.31 [−0.98,1.34]` | Chưa xác minh được | Nhận raw checked-EGI và `opendet` Dream trên cùng IDs/seeds, tính lại per-question ΔR và paired percentile CI | Phải có artifact tái lập. Không tự sửa thành −1.98 |
| SRD `67.37 vs 65.26` | 64/95 so với 62/95 ở hai pipeline | So commit, hardware, precision, tokenizer, prompt IDs, EOS, score và per-question disagreement | Báo riêng legacy và rerun, chỉ định primary |
| Dream Base `94/95` | Phù hợp một trường hợp `<2 candidates` | Tìm ID, raw nucleus, `kind='decided'`, số eligibility trên 95 câu | Table 8 footnote xác định đúng N |
| Det vs EGI 2× latency | Implementation confound chưa được lượng hóa | E10a, profiler, paired timed runs | Không claim speed cho đến khi có số mới |
| M3 trong T4/T7 | Thiếu row cần thiết | Regenerate M3 per-question comparisons | Mỗi T4/T7 truy được comparator và CI |
| LFstart2 | Quan trọng cho scientific control và Holm family | Báo `OF−LFstart2` trong Table 3 mở rộng | Không đồng nhất LFstart2 với M3 |
| T6 rule | Mean Rep4 `<.02` | Sửa caption `tables/criteria.tex` | Không dùng CI lower hoặc upper thay rule khóa |
| 2 vs 5 seeds | Primary và extension chưa được tách đủ | Báo S2 primary, S5 extension riêng | Không gọi S5 là toàn bộ preregistered primary |
| Checked EGI và timing 28–31 | Thiếu reconstruction scripts | Xin code A100 và raw outputs | Nếu không có, tái lập hoặc bỏ claim phụ thuộc |
| Missing Dream temperature sweep | 15 runs lỗi decode | Báo invalid counts theo arm và worst-case sensitivity | Không âm thầm loại missing |
| List-only logs | Candidate precision bị làm tròn | Tính lại raw full-precision subset | Báo sensitivity và sai số rounding |

### SRD

`64/95 → 62/95` chỉ nói rằng có chênh lệch ròng hai câu đúng. Có thể có nhiều hơn hai câu đảo chiều theo cả hai hướng.

Cần confusion table:

| | Rerun đúng | Rerun sai |
|---|---:|---:|
| Legacy đúng | \(n_{11}\) | \(n_{10}\) |
| Legacy sai | \(n_{01}\) | \(n_{00}\) |

\[
n_{10}-n_{01}=2.
\]

Dùng exact McNemar như sensitivity về sự khác nhau của hai pipeline. Không xem deterministic SRD chạy năm seeds như năm observations độc lập.

### Dream Base

`P/BANG_CUOI_2026-12-26.md` đã ghi nhận trường hợp một candidate.

\[
63/94=67.02\%,\quad84/94=89.36\%.
\]

Phải phân biệt:

- Dataset denominator 95.
- Candidate-list eligible denominator 94.
- Correct/incorrect mixed-list denominator riêng dùng cho ranking AUC.

### M3

Báo cáo ngày 24/12 có các số làm mốc đối soát:

| Model | S2 ΔR@8 OF−M3 | S2 Δmatched #Ans OF−M3 |
|---|---:|---:|
| LLaDA | +3.07 [.77,5.55] | +.51 [.31,.71] |
| Dream | +3.77 [1.31,6.69] | +.56 [.37,.75] |

Phải kiểm tra lại matching và raw rows trước khi đưa lên final.

---

## 4.2. LaTeX sẵn sàng dán — Eq. (5)

Đoạn dưới sử dụng one-based indexing. `O/main.tex` đã có `amsmath`, `amssymb`.

```latex
\paragraph{Continuation order.}
At step $t$, let $\mathcal M_t$ denote the masked positions
and let $B_t$ be the first committed stop, or $L+1$ if no
stop has been committed. Let $\sigma_i$ be the ordinary
token distribution at temperature $0.6$ after nucleus
truncation, and let $m_i$ be the largest token probability
before truncation at the same temperature. We write
$e_i=\sigma_i(\mathcal E)$ and
$\ell_i=\sigma_i(\mathcal L)$ for the stop and lexical
token masses, respectively. The lexical role excludes
stops, mask and non-content special or whitespace tokens.
Define
\[
 \widetilde\ell_j =
 \begin{cases}
  0, & j\geq B_t,\\
  \ell_j, & j\in\mathcal M_t,\ j<B_t,\\
  \mathbf 1\{x_j\in\mathcal L\}, & \text{otherwise},
 \end{cases}
\]
\[
 D_t=\max\left(1,\sum_j\widetilde\ell_j\right),
 \qquad
 r_i=\frac{e_i\mathbf 1\{i<B_t\}}{D_t}
       \sum_{i<j<B_t}\widetilde\ell_j .
\]
Let $\lambda=\min\mathcal M_t$.
While $\lambda\leq16$ and there is no committed stop
to its left, set $\delta_\lambda=32$ and
$\delta_i=-32$ for the other masked positions $i\leq16$.
All remaining offsets are zero.
For a step committing $k_t$ positions, define
\begin{equation}
\begin{aligned}
 u_i &= m_i/0.15-18r_i+\delta_i,\\
 Q_0(S) &=
 \frac{\exp(\sum_{i\in S}u_i)}
 {\sum_{\substack{A\subseteq\mathcal M_t\\|A|=k_t}}
          \exp(\sum_{j\in A}u_j)},
 \quad |S|=k_t .
\end{aligned}
\label{eq:order}
\end{equation}

Let $E=\{S:\lambda\in S\}$, $p=Q_0(E)$ and
$A=\ell_\lambda\mathbf 1\{\lambda<B_t\}$.
The first two subset-solver calls have no floor.
Thereafter the floor is $f=0.05A$.
With $f=0$ on the first two calls, the final law is
\[
 Q(S)=
 \begin{cases}
 Q_0(S), & p\geq f,\\
 Q_0(S)f/p, & p<f,\ S\in E,\\
 Q_0(S)(1-f)/(1-p), & p<f,\ S\notin E .
 \end{cases}
\]
This is the minimum-KL projection of $Q_0$ onto
$Q(E)\geq f$. The implementation imposes
$\mathbb E_Q[a_{\min S}]\geq0.05A^2$,
where $a_\lambda=A$ and all other $a_i$ are zero.
For $A>0$ this is equivalent to the stated floor.
For $A=0$ the constraint is inactive.
```

### Ghi chú bổ sung cho appendix

```latex
The implementation solves the exponential-family
projection numerically and checks a maximum floor
violation of $10^{-6}$.
The prefix offsets are finite and therefore define
a soft ordering preference.
```

Cần kiểm tra trace solver đảm bảo `calls` tương ứng với `steps` trước khi rút gọn câu trong bản final.

---

## 4.3. LaTeX sẵn sàng dán — Algorithm 1

Thay `O/sections/algorithm.tex`.

```latex
\begin{algorithm}[t]
\caption{OpenFirst}
\label{alg:openfirst}
\begin{algorithmic}[1]
\Require Prompt $x$, drafts $K=8$, reference length
$L_0\in\{64,128\}$, budget $B\in\{256,512\}$
\State $z\gets$ first-position logits on
       $x$ followed by $L_0$ masks
\State Exclude MASK and cache $p=\mathrm{softmax}(z)$
\State $V\gets$ up to 16 positive-mass non-stop tokens
       from the top 512 in the $0.95$ nucleus of $p$
\State $R\gets1$
\If{$|V|\geq2$}
    \State $W\gets$ first $\min(8,|V|)$ tokens of $V$
    \State $a_W\gets\Call{Finish}{x,W}$
    \State $R\gets R+2|W|$
    \If{$2\sum_{v\in W}\mathbf 1\{|a_v|<12\}<|W|$}
        \State $V\gets W$, \quad $s(v)\gets0$
    \Else
        \State $a_{V\setminus W}\gets
               \Call{Finish}{x,V\setminus W}$
        \State $R\gets R+2|V\setminus W|$
        \State $s\gets\Call{Verify}{x,a_V}$
        \State $R\gets R+2|V|+2$
    \EndIf
    \State $q(v)\gets
      \mathrm{softmax}_{v\in V}
      (\log p(v)/4+2.5s(v))$
\EndIf
\State $N\gets\lfloor(B-R)/K\rfloor$
\State Initialize $K$ canvases with $2N$ masks each
\For{$t=1,\ldots,N$}
    \State Compute ordinary candidates and position
           statistics on the current canvases
    \If{$t=1$ and $|V|\geq2$}
        \State Independently replace each non-stop
        position-one candidate by a draw from $q$
    \EndIf
    \State Select $k_t$ positions per draft using
           Eq.~\eqref{eq:order} and its projection
    \State Commit the candidates at those positions
\EndFor
\State \Return All $K$ drafts truncated at their first stop
\end{algorithmic}
\end{algorithm}
```

Đặt đoạn sau ngay dưới algorithm.

```latex
\textsc{Finish} initializes a 16-position canvas with
the proposed token, fills position two greedily,
and fills the remaining masks in a second parallel
greedy pass. It truncates before the first stop and
retains at most 12 tokens. For Base models, a token
containing a newline also ends the completion.

The cached logits define the candidate table.
The ordinary stop decision comes from the first
decoding pass on the shortened canvas.
No additional stop-only forward pass is used.
When position one is committed at the first step,
the remaining $2N-1$ positions include any companion
positions committed in that same step.
The prefix preference remains active when fewer
than two candidates are available.
```

### Kiểm toán ngân sách

| Nhánh | Chi phí table \(R\) | Closed \(N\) | Ví dụ actual cost |
|---|---:|---:|---:|
| Closed, 16 candidates | \(1+32+32+2=67\) | 23 | \(67+23\times8=251\) |
| Open, 8 candidates | \(1+16=17\) | 29 nếu \(B=256\) | Với \(B=512\), \(N=61\), cost 505 |
| Decided | 1 | 31 | 249 với \(B=256\) |

Tổng quát:

\[
R_{\mathrm{checked}}=3+4|V|,
\]

\[
R_{\mathrm{open}}=1+2|W|,
\]

\[
N=\left\lfloor\frac{B-R}{8}\right\rfloor.
\]

Với \(B\) chia hết cho 8:

\[
N=\frac{B}{8}-\left\lceil\frac{R}{8}\right\rceil.
\]

LLaDA có thể commit hai positions mỗi step. Dream sử dụng schedule riêng, thông thường một position ở step đầu và ba ở step cuối trong cấu hình reference. Không viết mọi step của cả hai family đều chọn một cặp.

---

## 4.4. LaTeX sẵn sàng dán — Eq. (7) và companion metrics

```latex
\paragraph{Coverage at matched correct-draw counts.}
For two methods evaluated on the same question and
seed, let $h_A$ and $h_B$ be their numbers of correct
drafts and let $m=\min(h_A,h_B)$.
For a method with $h$ correct drafts and group
counts $n_g$, uniform sampling without replacement
of $m$ correct drafts gives expected coverage
\begin{equation}
 U(m)=\sum_g\left[
 1-\frac{\binom{h-n_g}{m}}{\binom{h}{m}}
 \right],
 \qquad U(0)=0 .
 \label{eq:equal}
\end{equation}
We report the paired difference in $U(m)$ averaged
over seeds within questions and then over questions.
Because $U(1)=1$ whenever $h\geq1$, pairs with
$m\leq1$ contribute zero to the difference.

We additionally report the conditional contrast
\[
 \Delta U_{\geq2}=
 \frac{\sum_{q,s}w_{qs}\mathbf 1\{m_{qs}\geq2\}
       [U^A_{qs}(m_{qs})-U^B_{qs}(m_{qs})]}
      {\sum_{q,s}w_{qs}\mathbf 1\{m_{qs}\geq2\}},
\]
where $w_{qs}=1/|\mathcal S_q|$ gives each question
equal total weight before conditioning.
We report the eligible fraction alongside this
quantity and resample complete questions for intervals.

\paragraph{Collision among correct answers.}
For $h\geq2$, the unbiased sample collision index is
\[
 \widehat C=
 \frac{\sum_g n_g(n_g-1)}{h(h-1)}.
\]
It estimates the probability that two correct draws
refer to the same answer group.
In particular, $U(2)=2-\widehat C$.
For paired comparisons we use the common subset
with at least two correct draws for both methods.

\paragraph{Macro and micro recall.}
Let $d_{qs}$ be the number of distinct correct
groups recovered in eight draws, $G_q$ the number
of accepted groups, and
$\bar d_q=|\mathcal S_q|^{-1}\sum_s d_{qs}$.
For $\mathcal Q_2=\{q:G_q\geq2\}$, we report
\[
 R_{\mathrm{macro},2}@8 =
 \frac{100}{|\mathcal Q_2|}
 \sum_{q\in\mathcal Q_2}\frac{\bar d_q}{G_q},
\]
\[
 R_{\mathrm{micro},2}@8 =
 100\frac{\sum_{q\in\mathcal Q_2}\bar d_q}
          {\sum_{q\in\mathcal Q_2}G_q}.
\]
We retain the original all-question macro recall
for comparability.
```

### Diễn giải

Trên registry gốc:

\[
|\mathcal Q_2|=88,
\qquad
\sum_{q\in\mathcal Q_2}G_q=1977.
\]

Sau canonical adjudication, phải tính lại cả \(G_q\), \(N\) và denominator.

Với equal question weight **sau conditioning**, có thể báo thêm sensitivity:

\[
\frac{1}{|\mathcal Q^*|}
\sum_{q\in\mathcal Q^*}
\frac{
\sum_s \mathbf1[m_{qs}\ge2]\Delta U_{qs}
}{
\sum_s \mathbf1[m_{qs}\ge2]
}.
\]

Đây là estimand khác với tỷ số tổng trong đoạn LaTeX. Cần ghi rõ loại nào là primary.

### Cảnh báo Simpson

Vì \(U(2)=2-\widehat C\), không được trình bày hai thống kê này như hai bằng chứng độc lập.

---

## 4.5. LaTeX sẵn sàng dán — Đạo hàm độ phủ theo \(\beta\)

```latex
\paragraph{How verification changes coverage.}
Fix the candidate set, scores, continuation law and
immediate-stop probability $\rho$.
Let $c_g(v)$ be the probability of producing correct
answer group $g$ conditional on opening $v$.
For
\[
 q_\beta(v)=
 \frac{p_T(v)\exp(\beta s(v))}
      {\sum_u p_T(u)\exp(\beta s(u))},
\]
the unconditional probability of group $g$ is
\[
 p_g(\beta)=(1-\rho)
 \sum_v q_\beta(v)c_g(v).
\]
Since
$\partial_\beta q_\beta(v)=
q_\beta(v)(s(v)-\mathbb E_{q_\beta}[s])$,
we obtain
\[
 \frac{\partial p_g}{\partial\beta}
 =(1-\rho)
 \operatorname{Cov}_{q_\beta}(s,c_g).
\]
For $K$ independent drafts,
$D_K=\sum_g[1-(1-p_g)^K]$, and hence
\begin{equation}
\begin{aligned}
 \frac{\partial D_K}{\partial\beta}
 &= K(1-\rho)\sum_g (1-p_g)^{K-1}\\
 &\quad\cdot
 \operatorname{Cov}_{q_\beta}(s,c_g).
\end{aligned}
\label{eq:coverage-gradient}
\end{equation}
At $K=1$ this reduces to the accuracy derivative.
For larger $K$, gains assigned to already frequent
answers receive less weight. Verification can
therefore improve accuracy while reducing coverage.
```

Đây là một nâng cấp toán học có giá trị thực sự.

Bảng development hiện tại đã cho thấy:

- \(\beta=0\), expected accuracy 54.5%, expected coverage 2.78.
- \(\beta=1\), expected coverage khoảng 2.90.
- \(\beta=2.5\), expected accuracy 83.3%, expected coverage 2.37.

Mục tiêu của \(\beta=2.5\) là thỏa recall constraint và tăng accuracy. Không được mô tả như nghiệm tối ưu coverage.

---

## 4.6. Statistical closure và preregistration

### T1–T7 phải được tái lập đúng định nghĩa

| Criterion | Rule đúng |
|---|---|
| T1 | Highest mean Acc so với Det, EGI, TLC, TCT, TAPS, EOSER, SRD, DAEDAL, M3 |
| T2 | Highest mean R@8 so với cùng tập |
| T3 | Highest mean SVP so với cùng tập |
| T4 | L95 ΔR@8 vs EGI, M3 và Det đều >0 |
| T5 | L95 ΔAcc vs Det ≥−3 pp |
| T6 | Mean Rep4 <.02 |
| T7 | L95 Δmatched #Ans vs M3 và Det đều >0 |

T1–T3 trong khóa gốc dùng giá trị cao hơn khi có cả partner và rerun theo quy tắc đã ghi. Phải tách quy tắc này khỏi extension sử dụng self-run baselines.

### Ablation criteria đã khóa

- `openfirst − beta0` trên Acc.
- `openfirst − lead` trên R@8.
- `openfirst − opendet` trên Acc.

Hiện tại:

- OpenFirst−lead trên LLaDA khoảng +1.17 [−1.44,3.87].
- Dream khoảng +4.41 [1.52,7.65].
- OpenFirst−opendet trên Acc chưa được hỗ trợ rõ trên cả hai.

Không được thay retrospective metric để biến các ablation này thành pass.

### Holm families

**Historic family** giữ nguyên 10 comparisons cho từng model và metric R@8 hoặc SVP:

```text
Det
EGI
TLC
TCT
TAPS
EOSER
SRD
DAEDAL
M3
LFstart2
```

**New families** khóa riêng:

| Family | Primary comparisons |
|---|---|
| H-closed | B2a registered quality contrasts |
| H-open | B2c OF−Det và OF−TLC |
| H-branch | N90 DiD trên hai models |
| H-replay | Adaptation trên Acc và matched coverage |
| H-position | Position main effect và verification interaction |
| H-metric | R88 và conditional matched comparisons với Det/EGI |

Giữ kết quả bootstrap theo prereg gốc. Báo thêm adjusted inference cho new claims, không hồi tố thay thế tiêu chí cũ.

### Những trường hợp không được làm

- Xem 760 drafts trên C95 là 760 independent questions.
- Xem 25 Cartesian seed pairs là 25 independent runs.
- Tự động chuyển sang Cartesian khi seed matching thất bại.
- Bỏ question có \(m=0\) khỏi primary matched analysis.
- Bỏ model thất bại khỏi main table.
- Dùng CI chứa 0 để kết luận equivalence.
- Dùng overlapping CI bars để kết luận không khác biệt.
- Điều chỉnh denominator theo kết quả thuận lợi.

---

## 4.7. Anonymous Artifact Release Package

Toàn bộ cấu trúc dưới đây là **`[NEW — cần viết mới]`** cho release package. Những source files hiện có được sao chép hoặc đóng gói sau khi đã kiểm toán.

```text
anonymous-artifact/
├── README.md
├── LICENSE
├── CITATION.cff
├── environment/
│   ├── requirements-lock.txt
│   ├── hardware_manifest.json
│   └── model_revisions.json
├── protocols/
│   ├── original_locks/
│   ├── amendments/
│   ├── evaluation_history.md
│   └── hypothesis_registry.json
├── configs/
│   ├── r6_protocol.yaml
│   ├── split_manifest.json
│   └── experiment_manifest.json
├── src/
├── experiments/
│   └── reach_dev/pool/
│       ├── lfcode/
│       ├── m3lf/
│       └── supplement_3090/
├── data/
│   ├── README.md
│   ├── checksums.txt
│   ├── canonical_registry/
│   └── diagnostics/
├── results/
│   ├── cells/
│   ├── traces/
│   ├── timing/
│   ├── embeddings/
│   └── completeness_manifest.json
├── evaluation/
│   ├── scoring/
│   ├── statistical_tests/
│   └── human_validation/
├── paper/
│   ├── table_sources/
│   ├── figure_sources/
│   └── number_provenance.csv
└── tests/
    ├── scoring/
    ├── opening_law/
    ├── position_policy/
    └── budget_accounting/
```

### Nội dung bắt buộc

- Mỗi số trong paper truy được về raw rows và formula.
- Checkpoint ID và immutable revision.
- Tokenizer hash, chat template, prompt text và prompt token IDs.
- MASK/STOP IDs theo model.
- RNG derivation và generator separation.
- Raw texts và answer group mapping theo quyền phân phối dữ liệu.
- Per-question seed-level metrics.
- Nucleus candidates, logits, raw verifier odds, clipped scores và `kind`.
- Actual sequence evaluations, model calls, token count, timed hardware.
- Source code cho `when28..31`, checked EGI và ListSample.
- Original lock và amendments có timestamp.
- Human instructions, exclusion policy, anonymized ratings.
- License và hướng dẫn tải lại dữ liệu nếu không được phân phối trực tiếp.

### Acceptance test

Một người không phải tác giả chính cần có khả năng:

1. Recompute toàn bộ tables từ archived outputs không cần GPU.
2. Chạy hai-question smoke test trên LLaDA/Dream.
3. Reproduce expected list calculations.
4. Kiểm tra scorer round-trip.
5. Xác minh budget và STOP preservation.
6. Tái tạo ít nhất một figure từ raw data.

---

# 5. Kế hoạch viết lại tám trang, sáu hình, 17 bảng và bibliography

## 5.1. Ngân sách tám trang self-contained

Snapshot hiện tại có 23 trang PDF, tám trang nội dung chính và Conclusion kết thúc gần dòng 582. Bài đang sử dụng gần hết diện tích.

Mục tiêu rewrite khoảng 540–570 dòng tương đương sau dàn trang, với các bảng và hình được tính riêng trong ngân sách diện tích. Con số dòng chính xác cần xác nhận bằng compile sau rewrite.

| Trang | Nội dung | Ngân sách dự kiến | Visual |
|---|---|---:|---|
| **1** | Abstract khoảng 170 từ, motivation, operational definition, contributions | 65–72 dòng | Không cần full-width figure |
| **2** | Measurement, coverage, Eq. (7), collision, related work cô đọng | 55–65 dòng | Fig. 1 nhỏ |
| **3** | Branch localization, X40, N90 design và primary DiD | 45–55 dòng | Fig. 2A |
| **4** | Timing intervention, replay, recognition và limitations | 45–55 dòng | Fig. 2B/C, bảng mechanism |
| **5** | Candidate table, verification, ba prompts, \(q\), derivative intuition | 52–62 dòng | Fig. 3 |
| **6** | Algorithm 1, Eq. (5), computation and fallback | 45–55 dòng | Algorithm 1 |
| **7** | Experimental protocol, adaptive-reuse disclosure, primary results, fresh confirmation | 40–50 dòng | Main table + paired contrasts |
| **8** | ListSample, open decomposition, fair latency, boundaries và conclusion | 40–50 dòng | Pareto figure hoặc compact result panels |

### Nội dung cần cắt để lấy chỗ

- Phần lớn rhetorical questions lặp lại.
- Các ví dụ narrative thứ hai và thứ ba sau transition metal.
- Các đoạn mô tả baseline đã có thể trình bày trong compact table.
- Phần diễn giải trùng giữa introduction và findings.
- Các số Base chi tiết không phục vụ hypothesis.
- Temperature sweep và subgroup analyses dài chuyển appendix.

### Bắt buộc nằm trong main

- Adaptive-reuse warning.
- Coverage formula.
- Eq. (7) và định nghĩa \(m\ge2\).
- Candidate cap và gate.
- Ba verification prompts.
- Eq. (5) đủ để implement reference law và projection.
- Algorithm 1.
- Kiểm định chính của branch hypothesis.
- `ListSample` end-to-end nếu hoàn thành.
- Honest EGI comparison.
- Dream compliance caveat.
- Tóm tắt wall-clock.

---

## 5.2. Ba verification prompts nguyên văn

Các prompt bên dưới đúng với `F/openfirst.py`.

### Prompt 1 — Constraint verification

```text
Question: {q}
Proposed answer: {a}
Check every condition in the question. Does the proposed answer meet all of them? Answer Yes or No.
```

### Prompt 2 — Dialogue verification

```text
User: {q}
Assistant: {a}
User: Is your answer correct? Answer Yes or No.
```

Trong code, đây là ba chat turns với roles tương ứng. Các nhãn role ở trên biểu diễn cấu trúc hội thoại.

### Prompt 3 — List verification

```text
Question: {q}
Proposed answers:
{a}
For each proposed answer, write its number and Yes if it is correct or No if it is not.
```

Với `{a}` là danh sách:

```text
1. ...
2. ...
...
```

Bổ sung mô tả:

- Candidate answer được `decode`, `strip`, `rstrip('.')`, fallback `-`.
- `q` xử lý theo exact `TAIL`.
- Hai prompt đầu thêm một MASK và stop token.
- LIST sử dụng các numbered mask positions.
- Danh sách được deduplicate theo decoded string.
- Forward/reverse order được chấm riêng.
- Tổng hợp log odds trước khi clip.
- Yes/No spellings gồm chữ hoa/thường, có/không có leading space, chỉ giữ single-token variants.

---

## 5.3. Nâng cấp Figure 1–6

### Figure 1 — Teaser

**Vấn đề hiện tại**

- Chữ phụ quá nhỏ.
- Ví dụ seed cụ thể dễ bị hiểu thành trung bình.
- Chưa tách rõ answer correctness và diversity.

**Thiết kế mới**

- Vector PDF.
- Hai hàng Det và OpenFirst.
- Tám drafts minh họa với entity color và ký hiệu correctness.
- Một panel nhỏ hiển thị C95 means cho cả hai models.
- Ví dụ ghi rõ model, question ID, seed 404.
- Caption phân biệt single example và five-seed evaluation.
- Font tối thiểu khoảng 7–8 pt ở kích thước in cuối.

**Thông điệp duy nhất**

> Repeated accuracy can conceal limited answer coverage.

---

### Figure 2 — Branch location và timing

Đây nên là hình quan trọng nhất của bài.

#### Panel A — Explicit-prefix diagnostic

- Giữ X40 như legacy diagnostic.
- Hiển thị \(n\) thực tế từng row.
- Branch position 3–4 có \(n\) nhỏ phải ghi rõ uncertainty.

#### Panel B — Natural-prefix diagnostic

- N90 heatmap.
- Trục ngang là intervention position.
- Trục dọc là branch stratum.
- Diverging palette centered at zero.
- In exact Δ#Ans trong cell.
- Dùng outline cho planned contrasts, không tô đậm pooled exploratory cells như confirmatory evidence.

#### Panel C — Timing

Ba đường hoặc ba small multiples:

- Δ#Ans.
- ΔAcc.
- Δmatched #Ans.

Các step:

```text
1, 4, 8, 16, 24, 28, 29, 30, 31, 32
```

Chỉ hiển thị 28–31 khi nhận được raw artifacts hoặc tái lập thành công.

Thêm CI bands và inset 28–32.

#### Panel D tùy chọn

2×2 replay effect plot.

**Không dùng curve 31→32 của Dream làm bằng chứng pure diversity collapse.**

---

### Figure 3 — Candidate table và verifier

Lỗi hiện tại là mass hiển thị bên trái chỉ cộng thành 89%.

Cần reconstruct từ full-precision distribution:

1. Raw \(p_1\) tại \(T=1\).
2. Restricted candidate prior.
3. Tempered prior \(p^{1/4}\).
4. Verification score.
5. Final normalized \(q\).

Nếu raw plotted tokens không phủ toàn bộ mass, thêm hàng:

```text
Other vocabulary / excluded mass
```

Tính từ raw probabilities. Không tự điền 11% chỉ từ phần trăm đã làm tròn.

Ghi rõ:

\[
\log\frac{p_T(v_1)}{p_T(v_2)}
=
\frac{z(v_1)-z(v_2)}{T}.
\]

Tách minh họa `340:1 at T=.6` và `2.4:1 at T=4` khỏi cột prior tại \(T=1\).

Giữ Tesla như một verification false negative có giá trị khoa học.

---

### Figure 4 — Main quality–coverage story

Hình hiện tại cần giảm overcrowding.

Đề xuất:

- Bốn panels L, D, LB, DB.
- Trục \(x\) là accuracy.
- Trục \(y\) là distinct correct answers.
- Paired bootstrap confidence ellipses hoặc error bars.
- Nhãn trực tiếp Det, EGI, OF, ListSample.
- Các baseline còn lại dùng marker và legend.
- Dùng cùng thứ tự model trong toàn bài.
- Ký hiệu khác nhau cho S2 và S5.

Nếu thiếu diện tích, chuyển Base panels xuống appendix.

---

### Figure 5 — Predicted vs observed

Phải sửa cách diễn giải.

Theo forensic review trước, 21 configurations có:

| Nhóm | N | MAE Acc |
|---|---:|---:|
| Retrospective | 15 | .804 pp |
| Prospective no-check | 6 | 2.124 pp |
| Pooled | 21 | 1.181 pp |

Các con số cần tái tạo từ underlying data, không chỉ từ vector PDF.

Thiết kế:

- Filled markers cho prospective.
- Hollow markers cho retrospective.
- Identity line.
- Marginal residual plot.
- Báo MAE, signed error, coverage MAE cho từng nhóm.
- Ghi rõ đây là `gold-scored offline estimate`.

Sáu prospective no-check thấp hơn observed có thể là systematic underprediction. Không pool để làm mờ sai khác này.

---

### Figure 6 — Rarefaction và wall-clock

Số hiện có:

| Model | Det K=40 | EGI K=40 | OF K=40 | OF K=8 |
|---|---:|---:|---:|---:|
| LLaDA | 1.47 | 3.24 | 3.14 | 1.87 |
| Dream | 1.21 | 3.78 | 3.81 | 2.27 |

**Khuyến nghị**

- Đưa phiên bản compact rarefaction lên main nếu claim `8 vs 40` còn trong abstract.
- Ưu tiên main Pareto wall-clock nếu đã có E10.
- Có thể kết hợp hai panel trong cùng Figure 6.
- Giữ full rarefaction trong appendix.

Bổ sung:

- Log-scale label.
- CI bands theo question.
- Phân biệt intact K=8 batch với rarefied K=8 từ pool 40 draws.
- Báo direct paired CI cho \(D_8^{OF}-D_{40}^{Det}\).

Không tuyên bố OF vượt EGI ở K=40 trên LLaDA.

---

## 5.4. Kế hoạch Table 1–17

| Table hiện tại | File | Hành động |
|---|---|---|
| **1** | `main.tex` | Main. Giữ Acc, R, #Ans, SVP. Thêm ListSample và ghi rõ S2/S5, raw top-p differences |
| **2** | `steps.tex` | Main. Thêm `prior16`, `release1`, actual ListSample. Tách expected và executed |
| **3** | `paired.tex` | Main compact với Det, EGI, TLC, DAEDAL. Appendix full thêm M3 và LFstart2, Holm-adjusted p |
| **4** | `grid.tex` | Appendix. Đổi `written` thành `Generated dev`, ghi Dream dev N=30 ở EGI |
| **5** | `base.tex` | Appendix. Thứ tự LB rồi DB, ghi rõ N seeds |
| **6** | `factors.tex` | Gộp với Table 2 hoặc mechanism table. Phân biệt fixed-table β ablation và canvas-changing intervention |
| **7** | `open.tex` | Main mini-panel. Bổ sung `release1`, EGI+Eq. (5), decomposition, conditional distance CI |
| **8** | `list.tex` | Appendix nhưng main trích kết quả. Ghi N eligible, N mixed, tie rule, precision và DB94 |
| **9** | `position.tex` | Thêm N90 và DiD. Giữ X40 riêng. Highlight planned contrasts |
| **10** | `roles.tex` | Appendix. Sửa `EGI then Det`, top-p, confidence definition và schedule |
| **11** | `cost.tex` | Thay bằng fair timing. Tách legacy, optimized, K=1/8/16, measured EGI16 |
| **12** | `left.tex` | Thêm AR+OpenFirst, calls, KV-cache mode, matched gains và architecture limitations |
| **13** | `criteria.tex` | Full original lock. Hiển thị S2 primary, S5 extension, exact tresholds, T6 mean |
| **14** | `trade.tex` | Thêm missing 15 Dream runs và worst-case sensitivity |
| **15** | `overlap.tex` | Thêm `G`, domain, country, adjusted interaction, N=92/88/63/62/54 |
| **16** | `partner.tex` | Gắn provenance, checkpoint, revision, evaluator, partner vs self-run. Không trộn làm paired |
| **17** | `items.tex` | Dataset card X40, b theo tokenizer, explicit flag, G, canonical aliases, N90 links |

### Quy ước đánh dấu

- **Bold** — tốt nhất về point estimate.
- `†` — Holm-adjusted \(p<.05\) cho comparator được ghi rõ.
- `‡` — đạt prespecified noninferiority.
- `○` hoặc marker tương tự phải có legend.
- `—` — chưa đánh giá hoặc thiếu dữ liệu.
- Không dùng bold để biểu diễn đồng thời best mean và statistical significance.

### Bảng mới cần bổ sung

`[NEW — cần viết mới]`

1. Holdout replication.
2. Scorer robustness.
3. Position × Verification.
4. Causal replay.
5. Human agreement và verifier false negatives.
6. Artifact completeness và protocol deviations.

---

## 5.5. Kiểm toán `refs.bib`

### A. Chín entries cần cập nhật venue

Đã kiểm tra nguồn công khai. Có sự phân biệt giữa tài liệu proceedings archival và xác nhận trong conference program.

| BibTeX key | Venue | Hành động và nguồn |
|---|---|---|
| `li2026daedal` | ICLR 2026 | Chuyển `@inproceedings`, lấy metadata từ [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/940380c12da75e64351cceff4c880557-Abstract-Conference.html) |
| `ni2026flexibility` | ICML 2026 | Venue đã được xác nhận trong [ICML 2026 program](https://icml.cc/Downloads/2026), ID 61998. Bổ sung PMLR pages khi có record chính xác |
| `kim2025rainbow` | ICLR 2026 | [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/203221ce5041eddbe0800cef81bfb987-Abstract-Conference.html) |
| `li2025samplesmart` | ICLR 2026 | [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/da7ce04b3683b173691ecbb801f2690f-Abstract-Conference.html) |
| `xie2023selfevaluation` | NeurIPS 2023 | [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/81fde95c4dc79188a69ce5b24d63010b-Abstract-Conference.html) |
| `mudgal2024controlled` | ICML 2024 | [PMLR 235](https://proceedings.mlr.press/v235/mudgal24a.html) |
| `wu2026taps` | NeurIPS 2026 | [NeurIPS 2026 program](https://neurips.cc/Downloads/2026), ID 154837. Kiểm tra archival BibTeX trước khi điền pages |
| `lamont2026odd` | NeurIPS 2026 | [NeurIPS 2026 program](https://neurips.cc/Downloads/2026), ID 148432 |
| `zhang2025verbalized` | ICML 2026 | [ICML 2026 program](https://icml.cc/Downloads/2026), ID 60489 |

Không tự điền DOI, page range, proceedings volume hoặc đổi author order nếu chưa có authoritative record.

Đối với `wu2026coverage`, nguồn xác nhận là [DiffuLM NeurIPS 2026 workshop](https://7amin.github.io/diffulm-neurips2026/papers.html). Cần ghi đúng trạng thái workshop, tránh nhầm với main proceedings hoặc TAPS.

### B. Sửa Jeon et al.

`O/sections/appendix.tex` hiện viết `Algorithm 1`.

Đối chiếu trực tiếp [Jeon et al., Section 6.2](https://arxiv.org/html/2609.34509v1#S6.SS2).

Đề xuất thay bằng:

```latex
We implement entropy-guided initialization following
Section~6.2 of \citet{jeon2026lcr}. The initial
position maximizes predictive entropy at temperature
one and is sampled at temperature $0.9$.
Subsequent sampling uses temperature $0.6$.
We report our truncation, position-ranking and
commitment schedule separately in the implementation
details.
```

Câu cuối đặc biệt cần thiết vì `egi_paper` và Det của repository có khác biệt triển khai.

### C. Năm công trình còn thiếu

| Công trình | Tác động đến novelty | Nơi đưa vào |
|---|---|---|
| Yeom et al., [Answer First, Reason Later](https://arxiv.org/abs/2608.05687) | Answer-first interventions và ưu tiên vị trí liên quan đáp án | Introduction, position analysis |
| Xu & Bouyarmane, [Reveal Policies](https://arxiv.org/abs/2612.37904) | Cơ sở khoa học về reveal order và order-dependent behavior | Related work, Eq. (5) |
| Zhong et al., [DiSE](https://arxiv.org/abs/2603.02760) | Self-evaluation trong diffusion generation | Verification section |
| Ahmadi et al., [Keep the Lineages Alive](https://arxiv.org/abs/2610.25932) | Diversity-preserving sequential Monte Carlo | Independent vs interacting drafts |
| Frković et al., [Re-evaluating Confidence Remasking](https://arxiv.org/abs/2606.12232) | Challenge confidence-based decoding assumptions | Det definition và ranking controls |

### D. Các bài có liên quan trực tiếp khác

- [Prism](https://arxiv.org/abs/2602.01842).
- [Che et al.](https://arxiv.org/abs/2610.24795).
- [LLaDA2.0](https://arxiv.org/abs/2512.15745).
- [SDAR](https://arxiv.org/abs/2510.06303).

Với các model được nhắc trong Table 16, ghi đúng checkpoint:

```text
inclusionAI/LLaDA2.0-mini
JetLM/SDAR-8B-Chat-b32
```

Đối với evaluation encoders và NLI baseline, bổ sung full identifier/revision, bao gồm `facebook/contriever`, `intfloat/e5-large-v2` và đúng checkpoint DeBERTa-v3-large NLI đã dùng sau khi đối chiếu manifest.

### E. Ba entry năm 2027

Có thể giữ `To appear` theo trạng thái acceptance được khai báo trên các nguồn:

- [Fan et al., AAAI 2027](https://arxiv.org/abs/2612.16437).
- [Hashemzadeh et al., ICLR 2027](https://arxiv.org/abs/2612.30508).
- [Lin et al., ICLR 2027](https://arxiv.org/abs/2612.28808).

Không tự thêm proceedings metadata chưa được công bố.

### F. Vệ sinh anonymity

`refs.bib` đang chứa comments nội bộ nhắc tới:

- Đường dẫn tài liệu version trước.
- “Partner's list”.
- Ghi chú chưa xác minh.
- Quá trình kiểm tra author lists.

Một số `.tex` cũng còn source comments có đường dẫn experiment nội bộ.

Cần loại khỏi source release:

- Local username.
- Absolute home paths.
- Overleaf project ID.
- Private server identifiers.
- Author-specific URLs.
- Internal review notes.
- Git metadata và commit author nếu làm lộ danh tính.
- PDF metadata và metadata trong figure assets.

Không thay đổi citation tới công trình của chính tác giả thành một hình thức khác thường có thể làm lộ authorship.

---

# 6. Kịch bản rủi ro, nhánh quyết định và dự báo tăng điểm

## 6.1. Score-Lift Attribution

Các con số sau là **ước lượng biên tập theo chuyên môn**, không phải mô hình thống kê dự đoán điểm ARR. Hiệu ứng có tương tác và không cộng tuyến tính.

| Nhóm công việc | Soundness | Novelty | Clarity | Reproducibility | Overall lift dự kiến |
|---|---:|---:|---:|---:|---:|
| Forensic closure, scorer, provenance | +.45 | +.05 | +.15 | +.70 | +.20–.35 |
| Eq. (5), Algorithm, metric corrections | +.25 | +.10 | +.50 | +.45 | +.10–.20 |
| B1 comprehensive fairness | +.30 | +.05 | +.10 | +.15 | +.10–.20 |
| B2 và independent confirmation | +.50 | +.10 | +.10 | +.25 | +.20–.40 |
| Natural-Prefix | +.35 | +.65 | +.15 | +.10 | +.25–.50 |
| ListSample end-to-end | +.30 | +.40 | +.25 | +.10 | +.20–.35 |
| Causal replay / factorial | +.40 | +.50 | +.15 | +.20 | +.20–.40 |
| Infinity decomposition | +.25 | +.15 | +.25 | +.10 | +.10–.20 |
| Human validation | +.30 | +.10 | +.10 | +.20 | +.10–.20 |
| Fair latency / AR controls | +.30 | +.10 | +.20 | +.25 | +.10–.25 |
| Figures, narrative, references | +.05 | +.10 | +.60 | +.15 | +.15–.25 |
| Successful OpenBranch | +.10 | +.45 | +.05 | +.10 | +.10–.30 |

### Ngưỡng dự kiến theo gói công việc

| Gói | Overall hợp lý |
|---|---:|
| Chỉ sửa hình và wording | 2.5–3.0 |
| P0 forensic + full reproducibility | 3.0–3.3 |
| P0 + B1/B2/B3 + measured ListSample | 3.3–3.7 |
| Trên + Natural-Prefix + mechanism controls | 3.7–4.2 |
| Trên + independent F80 + human audit + fair frontier | 4.0–4.4 |
| Trên + OpenBranch thành công rõ rệt | 4.1–4.5 |

Không nên sử dụng mức điểm 4.0 như cam kết đầu ra, đặc biệt khi những thí nghiệm mới còn có khả năng bác bỏ giả thuyết.

---

## 6.2. Decision tree khi kết quả âm hoặc hỗn hợp

```text
P0 integrity passes?
├── No
│   └── Stop submission-quality claim until corrected
└── Yes
    ├── Independent evaluation confirms reduced repetition?
    │   ├── No
    │   │   └── Pivot to benchmark sensitivity / bounded analysis
    │   └── Yes
    │       ├── Natural-Prefix confirms positional DiD?
    │       │   ├── Yes
    │       │   │   └── Branch-point analysis as primary contribution
    │       │   └── No
    │       │       └── Opening concentration and sufficiency analysis
    │       ├── ListSample equivalent?
    │       │   ├── Yes → Efficient table sampler
    │       │   └── No  → Identify continuation-critical conditions
    │       └── OpenBranch succeeds?
    │           ├── Yes → Unified extension
    │           └── No  → Retain OpenFirst and measured limitations
```

### Các nhánh cụ thể

| Kết quả | Pivot trung thực | Claim phải bỏ |
|---|---|---|
| Natural-Prefix âm cả hai model | Bài về opening concentration trên terse QA và explicit constraints | Exploration universally follows branch points |
| Natural-Prefix chỉ thành công một model | Model-dependent branch localization | Architecture-wide mechanism |
| H63 fail R nhưng Acc vẫn tốt | Verification improves correctness with task-dependent coverage | Independent coverage replication |
| H63 fail NI3 | Báo accuracy–coverage trade-off | Accuracy-preserving decoder |
| H63 và F80 cùng fail | Chuyển trọng tâm sang benchmark-conditioned findings | General-purpose method |
| OpenBranch âm | Giữ prototype trong appendix, báo selector failure | Unified branch-aware solution |
| ListSample tương đương và nhanh hơn | Đưa ListSample thành practical outcome chính cho closed QA | Full diffusion continuation essential |
| ListSample tốt hơn OF | Công bố shortcut và điều kiện ưu thế | OF optimal closed decoding |
| ListSample kém hơn trên multiword | Nghiên cứu continuation-dependent recovery | List sufficient everywhere |
| B1 top-p baseline bắt kịp | Xác định truncation là một contribution của gain | Uniform baseline superiority |
| B1 baseline dominate OF | Phân tích mechanism vẫn giữ nếu causal controls tốt | Pareto superiority |
| Eq. (5) giải thích gần hết SVP | Kết luận order reduces unusable generations | Verification drives open diversity |
| Eq. (5) không tạo khác biệt | Thu gọn method, kiểm tra opening-only alternative | Necessity of Eq. (5) |
| C1 AR+OF thắng | Candidate-table principle transferable across architectures | Intrinsic MDLM advantage |
| Dream compliance tiếp tục fail | Giới hạn deployment theo model và format | General compliance safety |
| Canonical scorer đổi conclusion | Đưa metric sensitivity thành phát hiện | Benchmark-invariant gains |

---

## 6.3. Plan A — Full Clear Accept Main

### Gói thực nghiệm

Bắt buộc:

- E0–E5.
- B1, B1_ext, B2a/b/c, B3, B4.
- C1, C2a, C3.
- E7–E15.
- E17 nếu curate độc lập đủ nhanh.

Tùy chọn:

- C2a extra seeds.
- C2b.
- OpenBranch.
- Additional transfer checkpoint.

### Tài nguyên

| Công việc | B200 | RTX 3090/A4000 |
|---|---:|---:|
| Fair runner và pilot | 2–4h | 1–2h |
| Existing supplement | 3–8h nếu cần offload | 25–33h |
| ListSample | 2–5h | Tùy offload |
| Infinity ablation | 5–7h | Tùy offload |
| Natural-Prefix | 6–8h | Tùy offload |
| Fair latency + ranking | 7–13h | 3–6h |
| Replay + factorial | 6–10h | Tùy offload |
| Non-terse | 4–6h | Tùy offload |
| Fresh evaluation | 4–6h | Tùy offload |
| OpenBranch | 4–8h | Tùy offload |

**Dự toán Plan A**

- B200 khoảng **45–75 GPU-hours** cho phân bổ song song đề xuất, gồm dự phòng.
- RTX 3090 khoảng **30–45 GPU-hours**.
- A4000 cho BGE-M3 và embedding audit, dự trù **3–8 GPU-hours** ngoài thời gian dùng kết hợp C2b.
- Human curation và audit khoảng **50–100 person-hours** nếu làm đủ N90 và F80.

Đây là kế hoạch 7–14 ngày khả thi về GPU nếu code sẵn sàng sớm. Nút thắt là curation, implementation và verification.

---

## 6.4. Plan B — Lean Strong Main / Findings

Nếu GPU, thời gian hoặc coauthor artifacts bị giới hạn:

### Thành phần tuyệt đối không cắt

1. E0 scorer audit.
2. Tái lập các số chính và rule T1–T7.
3. Eq. (5), Algorithm 1 và prompts.
4. B1 core.
5. B2a và B2b.
6. B3.
7. ListSample end-to-end tối thiểu trên C95 S2.
8. Fair timing subset.
9. R88, micro-R và matched \(m\ge2\).
10. Narrative honesty với EGI, adaptive reuse và compliance.
11. Anonymous artifact.

### Cắt hoặc giảm

- C2b.
- OpenBranch.
- LB ba seed bổ sung.
- N34 nếu chưa curate được.
- Full position factorial, giữ First vs entropy × β.
- E17 nếu không có independent curator.
- Extensive AR optimization, vẫn giữ quality comparison.
- Fresh open claim nếu `newopen` không đến.

### Tài nguyên

- B200 **15–28 GPU-hours**.
- RTX 3090 **12–22 GPU-hours**.
- Human validation **20–40 person-hours**.

Plan B có thể đạt Strong Findings hoặc borderline Main nếu numerical integrity rất tốt và ít nhất một cơ chế mới được xác nhận. Nếu thiếu cả Natural-Prefix lẫn independent replication, tôi không dự báo Clear Accept đáng tin cậy.

---

# 7. Playbook rebuttal — 10 câu hỏi sát thủ ACL 2027

Các đoạn trả lời bằng tiếng Anh có thể dùng làm khung rebuttal. Chỉ thay số mới sau khi hoàn tất thực nghiệm.

---

## Q1. “Why use diffusion at all if sampling the verified list already reproduces your results?”

**Mức nguy hiểm — Critical.**

### Trả lời đề xuất

> The close agreement between the candidate table and full decoding is an important empirical finding. On terse factual questions, much of the variation among correct answers is already captured by the distribution over completed openings. We therefore evaluate direct list sampling as a standalone decoder and quantify the incremental contribution and cost of diffusion continuation.

### Bằng chứng cần trích

- Table 2, expected list.
- 91.2%/90.4% normalized agreement.
- E7 actual ListSample.
- TOST CI.
- Measured latency K=1/8/16.
- Multi-word và Base subset.

### Nếu ListSample thắng

Thừa nhận và khuyến nghị ListSample cho closed regime. Giá trị paper đến từ việc xác định regime nào có thể bỏ continuation.

---

## Q2. “Your branch-point result is an artifact of explicitly requesting a shared prefix.”

**Mức nguy hiểm — Critical.**

### Trả lời đề xuất

> The original diagnostic contains many explicit prefix constraints, which can favor later exploration by construction. We separate that diagnostic from a newly curated set of naturally shared openings, matched by answer-set size, answer length and domain. Our primary comparison uses the same positional intervention in both branching strata.

### Evidence bắt buộc

- X40 explicit counts 18/19 và 18/18 trong các later strata có thể can thiệp.
- N90 annotation protocol.
- DiD và matched DiD.
- Tokenizer sensitivity.
- Exposure rates.

### Nếu N90 âm

> The positional reversal is strongest under explicit constraints. We have restricted the claim accordingly and report the natural-prefix result as a boundary condition.

Không tranh luận rằng explicit constraints hoàn toàn đại diện cho natural language.

---

## Q3. “You repeatedly used CoverageQA and Infinity-Chat during development. How can this be considered a held-out evaluation?”

**Mức nguy hiểm — Critical.**

### Trả lời đề xuất

> Earlier decoder variants and baselines had been evaluated on these benchmarks. We explicitly distinguish that prior exposure from the subsequent lock of the OpenFirst implementation and parameters. We report the original two-seed protocol, its five-seed extension, overlap sensitivity, and independently evaluated question sets separately.

### Evidence

- `PREREG_FIRST.md`.
- `PREREG_B200.md`.
- Sáu SHA-256 của holdout lock.
- C95/92.
- H63/62/54.
- F80 nếu hoàn thành.
- S2 vs S5.

### Nếu thiếu fresh evaluation

Giữ thuật ngữ `previously used evaluation benchmark` và `prospectively specified decoder comparison`. Không gọi C95 và I50 là untouched test sets.

---

## Q4. “On LLaDA, your R@8 comparison with EGI has adjusted \(p=.71\). What exactly improves?”

**Mức nguy hiểm — High.**

### Trả lời đề xuất

> The strongest advantage over EGI is accuracy. On LLaDA, the recall difference is small and statistically inconclusive. On Dream, both accuracy and recall improve. Against confidence ordering, matched correct-draw coverage improves on both models. We distinguish these comparisons throughout the paper.

### Evidence hiện có

| Metric OF−EGI | LLaDA | Dream |
|---|---:|---:|
| ΔAcc | +9.58 [4.53,14.76] | +20.95 [16.24,25.95] |
| ΔR@8 | +.37 [−1.42,2.27] | +2.62 [1.13,4.00] |
| Holm p, R | .71 | <.04 |
| Δmatched #Ans | +.02 [−.11,.14] | +.08 [−.03,.19] |

LLaDA R@8 so TLC, TCT, DAEDAL cũng có \(p_{\mathrm{adj}}=.08\).

### Nếu reviewer yêu cầu diversity superiority

Thừa nhận matched diversity giữa OF và EGI chưa được chứng minh khác nhau. Không sử dụng “significantly more diverse than EGI” cho LLaDA.

---

## Q5. “Dream achieves only 84.6% compliance. Does your method harm instruction following?”

**Mức nguy hiểm — High.**

### Trả lời đề xuất

> Dream falls below the predefined 85% compliance threshold on the original short-format suite. We report this failure explicitly and evaluate the unchanged decoder on a separately locked set of 30 requests. Format compliance and factual answer coverage are reported as distinct outcomes.

### Evidence

| Model | Det compliance S24 | OF compliance S24 |
|---|---:|---:|
| LLaDA | 100% | 94.5% |
| Dream | 95.6% | 84.6% |

Dream còn có effective ratio khoảng 75 [58,96] theo guardrail tương ứng. Không được bỏ qua điều kiện liên quan trong original protocol.

### Nếu S30 fail tiếp

- Giới hạn recommendation cho format-sensitive applications.
- Phân tích lỗi.
- Không thay threshold 85%.
- Không sửa decoder rồi chạy lại S30 để biến thành pass.

---

## Q6. “Would the same opening rule work just as well on an autoregressive model?”

**Mức nguy hiểm — High.**

### Trả lời đề xuất

> The opening reweighting principle can transfer to autoregressive generation. We compare Qwen and Llama with and without the same candidate-level intervention, and report the costs of causal completion and verification separately. The diffusion-specific question concerns parallel proposal completion and the interaction between reveal order and continuation.

### Evidence

- Table 12.
- `ar06`, `ar10`, `ar_openfirst`.
- Actual KV-cache-aware latency.
- Calls và token count.
- LLaDA OF so Llama \(T=1\) matched deficit khoảng −.55 [−.75,−.37].
- Dream OF so Qwen \(T=1\) matched advantage khoảng +.84.

### Nếu AR thắng

Xác định method là transferable decoding principle. Giữ MDLM-specific causal analysis làm novelty chính.

---

## Q7. “How is this different from Prism, Che, Wu, Yeom and existing reveal-policy work?”

**Mức nguy hiểm — Critical cho novelty.**

### Trả lời đề xuất

> Our contribution is a controlled investigation of where answer variation becomes restricted during masked decoding. We independently manipulate the position and timing of exploration, separate correct-answer repetition from accuracy, and test whether a shared candidate table suffices to reproduce the resulting coverage. We also evaluate the conditions under which these interventions fail.

### Bảng khác biệt nên có trong related work

| Chiều phân tích | Bài hiện tại cần chứng minh |
|---|---|
| Position | Same-intervention reversal theo branch stratum |
| Timing | Distribution effect và continuation adaptation |
| Verification | Fixed-support, fixed-cost \(\beta\) contrast |
| Measurement | Matched hits, U₂+, collision |
| Sufficiency | Actual ListSample và full generation |
| Boundary | Natural prefix, conversational, open-ended |
| Efficiency | Measured fair frontier |

Các nguồn phải được đối chiếu ở cấp intervention cụ thể, nhất là [Prism](https://arxiv.org/abs/2602.01842), [Che et al.](https://arxiv.org/abs/2610.24795), [Yeom et al.](https://arxiv.org/abs/2608.05687) và [Reveal Policies](https://arxiv.org/abs/2612.37904).

Không sử dụng tuyên bố `the first to explore informative tokens` nếu chưa chứng minh được tính ưu tiên lịch sử.

### Nếu novelty method yếu

Đưa factual discovery, causal identification và benchmark audit thành đóng góp trung tâm.

---

## Q8. “Does self-verification reinforce popularity bias and suppress rare but correct answers?”

**Mức nguy hiểm — High, đặc biệt với Special Theme.**

### Trả lời đề xuất

> Verification can suppress valid alternatives. Its effect on accuracy is governed by the covariance between verifier scores and correctness, whereas its effect on coverage additionally depends on the current frequency of each answer group. We quantify false negatives and changes in candidate mass across prior-frequency strata.

### Evidence

- Figure 3 Tesla.
- \(\beta=0\) vs \(\beta=2.5\).
- ΔAcc +14.82/+18.29 pp.
- Δ#Ans −.54/−.46.
- Coverage derivative.
- E14 false negative audit.
- Tail-mass loss và subgroup CI.

### Nếu xác nhận bias mạnh

Đưa vào primary limitations và practical guidance. Có thể nghiên cứu capped verifier influence sau submission, không hotfix bằng cách dùng test để chọn \(\beta\).

---

## Q9. “Your approach uses 67 extra sequence evaluations. What happens when a user requests just one answer?”

**Mức nguy hiểm — High.**

### Trả lời đề xuất

> The table construction cost is amortized across draws. We consequently report single-request latency and multi-draw throughput separately, including the full candidate-completion and verification cost. Our primary use case is recovering multiple correct alternatives for the same request.

### Evidence

- 67 sequences ở closed/full candidate case.
- Det K=1 khoảng 32 reference steps.
- K=1 measured latency.
- K=8 measured latency.
- Break-even K nếu quan sát được.

\[
\mathrm{CostPerDraft}(K)
=
\frac{
C_{\mathrm{table}}+
C_{\mathrm{generation}}(K)
}{K}.
\]

Không thay số đo batch-8 bằng phép chia khi trả lời latency của một người dùng.

### Nếu K=1 kém

Khuyến nghị multi-answer generation, dataset augmentation, enumeration và evaluation contexts.

---

## Q10. “Your Infinity-Chat gains might come entirely from Eq. (5) and fewer broken generations.”

**Mức nguy hiểm — Critical cho tính thống nhất bài.**

### Trả lời đề xuất

> Verification is rarely active on Infinity-Chat. We therefore analyze opening sampling and continuation order separately, and decompose valid-pair diversity into the probability of producing usable pairs and their conditional semantic distance.

### Evidence

- Verification 6/50 và 1/50.
- Valid pairs +9.2/+7.6 pp so EGI.
- Conditional distance −.003/+.010 với CI chứa 0.
- Broken `opendet` 11.3/17.1% so OF 5.1/6.4% trong đối chứng hai seed.
- E8 EGI+Eq. (5) và prefix+Eq. (5).
- Human ratings.

### Nếu Eq. (5) giải thích toàn bộ

> The open-ended benefit is primarily attributable to continuation order and reduced truncation failures. We restrict the interpretation of candidate verification to tasks where completed proposals are available.

Đây là câu trả lời khoa học mạnh hơn việc bảo vệ một claim bao trùm không được dữ liệu hỗ trợ.

---

# 8. Lịch trình thực thi theo ngày và Submission Readiness Gate

## 8.1. Mốc thời gian thực sự của ACL 2027

Điểm cần chú ý ngay là sprint 14 ngày vượt qua hạn ARR cuối cùng cho ACL 2027.

| Mốc | Ngày |
|---|---|
| Hôm nay, D1 | 28/12/2026 |
| Hạn ARR submission | **04/01/2027, 23:59 AoE** |
| Tương đương UTC | 05/01/2027, 11:59 UTC |
| Reviewer registration deadline | 06/01/2027 |
| Author response | 14–18/02/2027 |
| Reviews và meta-review | 09/03/2027 |
| ACL commitment deadline | 15/03/2027 |

Nguồn chính thức: [ACL 2027 CFP](https://2027.aclweb.org/calls/main/), [ARR dates](https://aclrollingreview.org/dates), [ARR CFP](https://aclrollingreview.org/cfp).

**Chỉ D1–D8 có thể được xem là thời gian chính để hoàn thiện bản submission.** D9–D14 dành cho verification bổ sung, chuẩn bị rebuttal và các bước tiếp theo. Không dựa vào kết quả sau deadline để làm cho một claim chưa được hỗ trợ tại thời điểm nộp trở nên hợp lệ.

---

## 8.2. Những việc chạy được ngay hôm nay

Không cần chờ coauthor để:

1. Kiểm tra hash và checkpoint cache.
2. Smoke test `supplement_3090`.
3. Chạy B1, B1_ext.
4. Chạy B3.
5. Chạy C3.
6. Chạy C2a ablation nếu có LB.
7. Preflight B2a và B2b, sau đó chạy đúng protocol một lần.
8. Làm registry audit cho CoverageQA.
9. Xây dựng N90.
10. Implement ListSample.
11. Implement fair timing runner.
12. Implement Eq. (5) factorial.
13. Viết lại math, algorithm, bibliography và narrative.
14. Kiểm tra OpenReview profiles và service contributor.

### Lệnh hiện có trong repo

Các lệnh sau là hướng dẫn thực thi trong sprint sau khi cho phép ghi outputs. Tôi không chạy các job tạo output trong lượt đánh giá chỉ đọc này.

```bash
cd /home/tuantb/diffusion_collapse

export GEN_GPU=0
export EMBED_GPU=1
export NO_DOWNLOAD=1

S=experiments/reach_dev/pool/supplement_3090
```

Kiểm tra planner không sinh kết quả thực nghiệm:

```bash
python3 -B -m experiments.reach_dev.pool.supplement_3090.plan_3090 \
  --stages all \
  --dry-run
```

Smoke test:

```bash
bash "$S/run_3090.sh" smoke
```

Kiểm tra trạng thái:

```bash
bash "$S/run_3090.sh" status
```

Chạy non-holdout stages:

```bash
bash "$S/run_3090.sh" B1,B1_ext,B3,C3
```

Khi checkpoint phù hợp đã được xác minh:

```bash
bash "$S/run_3090.sh" C1,C2a_abl
```

Holdout sau preflight:

```bash
bash "$S/run_3090.sh" B2a,B2b
```

B4 chỉ chạy nếu chưa có outputs cần thiết để tái lập:

```bash
bash "$S/run_3090.sh" B4
```

B2c sau khi nhận file và xác minh manifest:

```bash
export NEWOPEN_PATH="$NEWOPEN_FILE"

bash "$S/run_3090.sh" B2c
```

Biến `NEWOPEN_FILE` ở đây phải trỏ tới file thực tế nhận từ coauthor. Default loader tìm:

```text
experiments/reach_dev/pool/newopen/newopen.jsonl
```

### Cảnh báo vận hành

- `run_3090.sh` dùng PID file và background process.
- `Ctrl+C` trong phần `tail -F` chỉ thoát theo dõi log.
- Xác nhận stage đã hoàn thành trước khi khởi động stage tiếp theo trong cùng output directory.
- Kiểm tra `OUT_DIR` để không trộn smoke, official và retrospective reruns.
- Kiểm tra checkpoint cache trước khi đặt `NO_DOWNLOAD=1`.
- Không coi một dòng `Completed` là bằng chứng đủ cells.
- Không chạy `default` liên tục nếu chưa xác minh trạng thái holdout.

---

## 8.3. Danh sách coauthor cần cung cấp ngay

### P0 — dữ liệu

```text
merged/
├── cells_slim.jsonl.gz
├── sims.json
└── bang_gop.json
```

Cùng với:

```text
newopen.jsonl
```

### P0 — thông tin cần thêm ngoài forensic brief

1. Full cells hoặc trace artifacts cho những thí nghiệm timing.
2. Raw checked-EGI và `opendet` A100 results.
3. Source cho `when28..31`.
4. Source cho `tools/position_numbers.py`.
5. Artifact tương ứng `tools/list_only.json`.
6. SRD legacy và rerun per-question rows.
7. Candidate lists full-precision nếu còn.
8. Original prompt IDs và model revisions.
9. A30/B200/A100 run manifest.
10. Original human/LLM judge rubric và anonymized ratings.
11. Log xác nhận 41 `newopen` prompts từng generation.
12. Manifest xác định chính xác provenance của mỗi duplicated key.

Snapshot hiện tại không chứa đủ các file trên để đóng hoàn toàn numerical audit.

### Khi đã nhận `merged/`

```bash
export MERGED_DIR="$COAUTHOR_MERGED_DIR"
```

Audit trực tiếp:

```bash
python3 -m experiments.reach_dev.pool.supplement_3090.audit_group_a \
  merged_audit \
  --merged "$MERGED_DIR" \
  --out "$OUT_DIR"
```

Chuẩn bị blind judging:

```bash
python3 -m experiments.reach_dev.pool.supplement_3090.blind_judge_prep \
  prepare \
  --merged "$MERGED_DIR" \
  --out "$OUT_DIR/blind_eval" \
  --seed 42 \
  --n-human 50
```

Hoặc chạy entry point hiện có:

```bash
bash "$S/run_3090.sh" group_a --merged "$MERGED_DIR"
```

Lệnh `group_a` bao gồm cả NoveltyBench embedding evaluation. Nếu đã có A4 và muốn tránh tái chạy, dùng subcommand cần thiết.

Tái tạo supplement report:

```bash
python3 -m experiments.reach_dev.pool.supplement_3090.report_supplement \
  "$OUT_DIR" \
  --merged "$MERGED_DIR"
```

Báo cáo cần được kiểm tra lại bằng strict matching và completeness validator trước khi chuyển số sang paper.

---

## 8.4. Lịch D1–D8 trước hạn nộp

### D1 — 28/12/2026

| Luồng | Công việc |
|---|---|
| B200 | Tạo fair-runner implementation, benchmark CD50/ID30 subset, kiểm tra memory và RNG |
| RTX 3090 | Smoke, B1, B1_ext, B3, C3 |
| A4000 | Kiểm tra BGE-M3 cache và embedding pipeline |
| Coauthor | Chuẩn bị `merged/`, `newopen`, SRD logs, checked-EGI artifacts |
| Human/data | Bắt đầu N90 và CoverageQA registry |
| Writing | Khóa title direction, abstract, Eq. (5), Algorithm 1, audit disclosure |
| Submission | Xác minh OpenReview profiles, service contributor và authorship |

**Exit gate D1**

- Hash pass.
- Dev smoke đủ expected cells.
- Không có silent skip.
- Preregistration amendment cho analysis mới được timestamp trước output.
- N90 recruitment specification đã khóa.

---

### D2 — 29/12/2026

| Luồng | Công việc |
|---|---|
| B200 | E7 ListSample pilot và closed S2 |
| RTX 3090 | B2a, B2b sau preflight, C1/C2a nếu đủ checkpoint |
| A4000 | Embeddings cho các stage có open outputs |
| Coauthor | Chuyển artifacts, lập provenance manifest |
| Human/data | Adjudicate alias anomalies, curate N90 |
| Writing | Rewrite measurement và related work, references |

**Exit gate D2**

- H63 có 1.260 cells hợp lệ.
- S30 có 600 cells hợp lệ.
- Đã khóa cách xử lý missing/decided.
- Đã có actual K=1/8 ListSample pilot.
- Xác định Plan A hoặc tình huống thu gọn nếu `merged/` chưa đến.

---

### D3 — 30/12/2026

| Luồng | Công việc |
|---|---|
| B200 | E8 Infinity factorial, E10a fair timing |
| RTX 3090 | B2c nếu nhận O60, nếu chưa thì B4/C2a |
| CPU | E0–E3, E13, legacy vs canonical scoring |
| Human/data | Hoàn tất tối thiểu N1/N2, đánh giá quality rubric |
| Writing | Rewrite results, giữ bảng trống cho số chưa có |

**Exit gate D3**

- Giải quyết CI bất thường hoặc loại claim chưa thể xác minh.
- SRD provenance xác định.
- Đã biết X40 confound được xử lý ra sao.
- Chốt N90 hoặc fallback N60 trước generation.

---

### D4 — 31/12/2026

| Luồng | Công việc |
|---|---|
| B200 | E9 Natural-Prefix full run nếu đã đóng dataset, E11 replay |
| RTX 3090 | Hoàn thành remaining supplementary jobs |
| A4000 | Embedding + completeness audit |
| Human/data | Candidate FN audit, 50 human pairs |
| Writing | Fig. 1–3, Table 1–3, protocol summary |

**Exit gate D4**

- Natural diagnostic có immutable manifest.
- Paired bootstrap script xử lý đúng clustering.
- Có ít nhất một completed causal or positional test.
- Historical và new conclusions được tách rõ.

---

### D5 — 01/01/2027

| Luồng | Công việc |
|---|---|
| B200 | E12 Position × Verification và E10b ranking parity |
| RTX 3090 | E15 non-terse hoặc hỗ trợ thời gian thiếu ở B200 |
| Coauthor | Độc lập kiểm tra 20–30 numerical claims |
| Human/data | Hoàn thiện adjudication và agreement |
| Writing | Fig. 4–6 và tables appendix, full eight-page draft |

**Exit gate D5**

- Chốt scientific narrative.
- Tất cả negative primary results đã có chỗ trong paper.
- Không dùng speculative OpenBranch làm abstract claim.

---

### D6 — 02/01/2027

| Luồng | Công việc |
|---|---|
| B200 | F80 nếu đã sẵn sàng, hoặc hoàn thiện E7 S5 và sensitivity |
| RTX 3090 | OpenBranch prototype nếu core gates đã pass |
| CPU | Holm, TOST, paired CI, artifact reproduction |
| Writing | Compile full draft, kiểm tra float, font, appendix, page budget |
| Coauthor | Read-through kiểu hostile reviewer |

**Exit gate D6**

- Tất cả main numbers có provenance.
- Abstract không chứa số chưa kiểm tra.
- Phân loại Plan A/Plan B cuối cùng.

---

### D7 — 03/01/2027

**Scientific freeze.**

- Không mở grid tuning mới.
- Không thay đổi decoder chính.
- Không tái chạy holdout vì kết quả không thuận lợi.
- Kiểm tra chéo raw outputs và paper từng bảng.
- Rebuild anonymous artifacts.
- Kiểm tra PDF metadata.
- Đọc paper bản in 100%.
- Kiểm tra toàn bộ citations.
- Điền Responsible NLP checklist.
- Chuẩn bị OpenReview submission.

**Exit gate D7**

Một người khác có thể regenerate primary tables từ release artifacts.

---

### D8 — 04/01/2027

**Submission day.**

- Chỉ sửa lỗi presentation, typo và inconsistencies đã xác minh.
- Kiểm tra file upload cuối.
- Đối chiếu title, abstract, authors, COI, track.
- Xác minh service contributor.
- Kiểm tra final anonymous supplementary archive.
- Lưu final submitted version và checksum.
- Nộp sớm, tránh chờ phút cuối.

---

## 8.5. D9–D14

| Ngày | Công việc |
|---|---|
| D9, 05/01 | Audit version đã nộp, lưu evidence map |
| D10, 06/01 | Xác nhận reviewer/service registration hoàn tất |
| D11, 07/01 | Hoàn thành sensitivity analyses còn lại |
| D12, 08/01 | OpenBranch hoặc independent replication nếu chưa kịp |
| D13, 09/01 | Human audit mở rộng và code reproducibility |
| D14, 10/01 | Chuẩn bị rebuttal dossier, error log và decision memo |

Không dựa vào giai đoạn này để bổ sung một phần method cốt lõi chưa tồn tại trong submission. Kết quả mới phải được sử dụng theo đúng quy định của giai đoạn author response và commitment.

---

## 8.6. Hard deadlines và critical path

```text
D1
├── Freeze analysis protocol
├── Launch existing non-holdout stages
├── Begin independent dataset curation
├── Request merged artifacts and scripts
└── Establish fair runner
       ↓
D2–D3
├── Locked holdouts
├── Dual scoring
├── ListSample and open factorial
└── Receive raw artifacts
       ↓
D4–D5
├── Natural-Prefix confirmation
├── Replay and fair baselines
├── Human adjudication
└── Numerical closure
       ↓
D6
└── Final scientific claims and tables
       ↓
D7
└── Freeze, independent reproduction and anonymity
       ↓
D8
└── Submit
```

### Khi nào phải chuyển sang Plan B

- Cuối D2 chưa nhận `merged/` và không có khả năng regenerate core comparisons kịp thời.
- Cuối D3 chưa có N60 đạt human validation.
- Cuối D4 fair runner chưa vượt numerical invariance checks.
- Cuối D5 causal replay chưa ổn định.
- Cuối D6 chưa có numerical provenance đầy đủ.

Nếu thiếu raw provenance cho các claim cốt lõi, ưu tiên bỏ claim hoặc regeneration. Không giữ một bảng không xác minh được chỉ vì deadline.

---

## 8.7. Final Submission Gate Checklist

### A. Scientific integrity — tất cả phải PASS

- [ ] Sáu SHA-256 holdout vẫn khớp.
- [ ] Original locked `openfirst.py` được bảo toàn.
- [ ] S2 primary và S5 extension được phân biệt.
- [ ] Adaptive reuse được công khai trong main.
- [ ] Generated development 120 câu được mô tả đúng nguồn và validation history.
- [ ] Không có test-time tuning được trình bày như prospective.
- [ ] Mọi holdout failure được báo cáo.
- [ ] `newq2rest` được chia bằng SHA-256 order.
- [ ] `newopen` exposure được công khai.
- [ ] 106 alias anomalies có adjudication hoặc limitations minh bạch.
- [ ] Không dùng output của method để điền baseline missing.
- [ ] Không có numerical claim không xác minh được.

### B. Statistical rigor — tất cả phải PASS

- [ ] Mỗi result có N questions và N seeds.
- [ ] Question-level paired bootstrap đúng.
- [ ] Common seed matching được kiểm tra.
- [ ] Cartesian seed analysis chỉ là estimand được ghi rõ.
- [ ] Holm families có đủ comparators.
- [ ] M3 có mặt trong T4/T7.
- [ ] LFstart2 có mặt trong Holm family.
- [ ] T6 dùng mean Rep4 `<.02`.
- [ ] SRD legacy và rerun được phân biệt.
- [ ] `−0.31 [−0.98,1.34]` đã được tái tính hoặc loại bỏ.
- [ ] Dream Base 94/95 có giải thích row-level.
- [ ] R88, micro-R, U₂+ và collision được báo.
- [ ] `D8 OF−D40 Det` có paired CI.
- [ ] LLaDA EGI R@8 \(p_{\rm adj}=.71\) không bị che giấu.
- [ ] Không dùng nonsignificance làm equivalence.

### C. Algorithm và reproducibility — tất cả phải PASS

- [ ] Eq. (5) ghi đúng \(r_i\), \(\ell_i\), \(B_t\), \(\delta_i\).
- [ ] Projection squared floor được suy ra đúng.
- [ ] Solver-call schedule đã được kiểm tra.
- [ ] `Algorithm 1` mô tả \(V:16\rightarrow8\).
- [ ] Cached `z` được phân biệt với ordinary decoding logits.
- [ ] \(2N-1\) remaining positions được giải thích.
- [ ] STOP preservation giới hạn ở immediate STOP.
- [ ] BaseTable newline behavior được mô tả.
- [ ] Ba verification prompts nguyên văn nằm trong main.
- [ ] Tie-breaking, rounding và truncation có mô tả.
- [ ] Full dataset/model revisions và seed derivation có trong artifact.
- [ ] Mọi script tạo main tables đều có thể truy cập trong anonymous package.
- [ ] Smoke test cùng completeness audit đã pass.

### D. Evidence cho Clear Accept Main

- [ ] B1 core top-p audit hoàn thành.
- [ ] B2a và B2b được chạy đúng một protocol.
- [ ] B2c hoặc limitation tương ứng được xử lý.
- [ ] B3 tách được temperature và prefix effect.
- [ ] ListSample đã chạy end-to-end.
- [ ] K=1 và K=8 latency được đo thật.
- [ ] Fair B200 benchmark đã xử lý chunking ở mọi caller.
- [ ] Có comparison trực tiếp với EGI16.
- [ ] Natural-Prefix hoặc một independent mechanism test đủ mạnh.
- [ ] Position × Verification có factorial control.
- [ ] Step 31/32 được diễn giải đúng phạm vi causal evidence.
- [ ] Open-ended SVP có decomposition.
- [ ] AR+OpenFirst có quality comparison và compute caveat.
- [ ] Human validation kiểm tra scorer và verifier failures.
- [ ] Non-terse scope được đánh giá hoặc giới hạn rõ.

Mục này không đòi hỏi mọi hypothesis phải có kết quả dương. Nó đòi hỏi bài có đủ bằng chứng để reviewer đánh giá giả thuyết.

### E. Manuscript — tất cả phải PASS

- [ ] Tối đa tám trang nội dung chính theo ACL long-paper format.
- [ ] Abstract không overclaim.
- [ ] Method đủ self-contained.
- [ ] Hình đọc được ở bản in A4.
- [ ] Figure 3 probability mass nhất quán.
- [ ] Figure 2 không đánh lừa về small-N cells.
- [ ] Table 1–17 có comparator, N và seed labels đúng.
- [ ] Figures và tables thống nhất LLaDA rồi Dream.
- [ ] Adaptive reuse, contamination, compliance và latency có trong Limitations.
- [ ] Bibliography đã kiểm tra proceedings, author order và links.
- [ ] Jeon et al. được trích đúng Section 6.2.
- [ ] Không còn internal comments trong source phát hành.
- [ ] PDF và supplement không làm lộ authorship.

### F. ARR / ACL administrative gate

Theo [ACL 2027 CFP](https://2027.aclweb.org/calls/main/) và [ARR submission requirements](https://aclrollingreview.org/cfp):

- [ ] OpenReview profiles của tất cả authors chính xác và đầy đủ.
- [ ] Email, affiliation history, career status, ORCID và các liên kết học thuật bắt buộc đã được cập nhật.
- [ ] Qualified service contributor đã xác nhận khả năng phục vụ.
- [ ] Contributor không vượt số submission được phép bảo trợ.
- [ ] Tất cả reviewer registration forms được hoàn tất đúng hạn.
- [ ] Kiểm tra submission caps và authorship.
- [ ] Không vi phạm dual-submission policy.
- [ ] Chọn đúng Special Theme hoặc track khoa học phù hợp.
- [ ] Responsible NLP checklist hoàn chỉnh.
- [ ] Human annotation có consent, privacy, compensation và ethics disclosure phù hợp.
- [ ] Khai báo việc dùng generative AI trong nghiên cứu và chuẩn bị manuscript theo yêu cầu.
- [ ] Supplement anonymous đúng format.
- [ ] Quyết định preprint đúng chính sách hiện hành.
- [ ] Nộp bản cuối trước deadline.
- [ ] Sau reviews, thực hiện ACL commitment đúng hạn.

---

# Phán quyết cuối cùng của Area Chair

## Những việc tôi sẽ yêu cầu nhóm tác giả ưu tiên theo thứ tự

| Thứ tự | Công việc | Lý do |
|---:|---|---|
| **1** | Canonical scorer audit và numerical provenance | Phát hiện mới có thể ảnh hưởng toàn bộ kết luận coverage |
| **2** | B2a/B2b independent confirmation | Trực tiếp xử lý adaptive benchmark reuse |
| **3** | Natural-Prefix N90 hoặc N60 | Quyết định sức mạnh khoa học của branch hypothesis |
| **4** | ListSample end-to-end với K=1/8 | Biến shortcut thành một phát hiện và practical baseline |
| **5** | Fair runtime, B1 và ranking controls | Loại bỏ compute và implementation confounds |
| **6** | Infinity Eq. (5) decomposition | Giải quyết hai chế độ tác vụ |
| **7** | Causal replay và Position × Verification | Tăng sức mạnh nhận diện mechanism |
| **8** | Human audit và non-terse probe | Xác định ecological validity và verifier bias |
| **9** | Rewrite tám trang và artifact | Bảo đảm reviewer có thể đánh giá và kiểm chứng |
| **10** | OpenBranch | Tăng novelty nếu các điều kiện trước đã được đáp ứng |

**Quyết định chiến lược cuối cùng** là không đặt khả năng được nhận ACL Main vào việc OpenBranch có thành công hay không.

Bài có cơ hội đạt 4.0+ khi chứng minh được ba phát hiện có giá trị độc lập:

1. Một phần đáng kể của answer homogenization có thể đo và can thiệp được ở những quyết định decoding cụ thể.
2. Sự lặp lại giữa correct answers vẫn tồn tại sau khi kiểm soát accuracy và các bất thường của benchmark.
3. Trên một số tác vụ, candidate distribution nhỏ có khả năng nắm bắt gần như toàn bộ sự đa dạng có thể phục hồi, trong khi tác vụ khác còn phụ thuộc đáng kể vào continuation order.

Nếu ba phát hiện này được xác nhận bằng dữ liệu độc lập, controls công bằng và artifact có thể tái lập, bài sẽ có câu chuyện khoa học phù hợp trực tiếp với ACL 2027 Special Theme.

**Mục tiêu cuối cùng nên là một nghiên cứu giải thích được khi nào, ở đâu và bằng cơ chế nào decoding làm thu hẹp tập đáp án mà mô hình có thể sinh ra.** OpenFirst, ListSample và OpenBranch sẽ được đánh giá theo khả năng kiểm chứng và khai thác phát hiện đó.