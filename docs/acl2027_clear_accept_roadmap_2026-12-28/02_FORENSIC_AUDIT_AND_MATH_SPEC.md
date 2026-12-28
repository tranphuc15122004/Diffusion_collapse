# 02 — Forensic Audit, Ready-to-Paste Math Spec & Anonymous Artifact Package

> Tài liệu này đóng **toàn bộ bất thường số liệu** phát hiện qua vòng phản biện `28/12` và đợt kiểm toán mã nguồn trực tiếp, cung cấp **LaTeX chuẩn sẵn sàng dán** vào `overleaf_paper/`, liệt kê bảng lệch code–prose đầy đủ, và đặc tả **Anonymous Artifact Release Package**.

---

## 1. Bảng Đóng Toàn Bộ Bất Thường Số Liệu & Pháp Y

| # | Bất thường | Vị trí gốc | Sự thật ĐÃ XÁC MINH trong repo | Hành động đóng bắt buộc |
| :---: | :--- | :--- | :--- | :--- |
| **F1** | **CoverageQA scorer không bảo toàn alias (`106/3,150`)** | [`src/metrics/knowledge.py:128-155`](../../src/metrics/knowledge.py#L128-L155), `data/frozen/coverageqa.jsonl`, `configs/split_manifest.json` | Đã tái lập trực tiếp trên `test_unseen` (`95` câu, `1,984` nhóm, `3,150` alias): **`106/3,150` alias** (`40/95` câu, **`55` first-listed spellings**, **`54` nhóm 0 self-map trên `37` câu**, **`45` nhóm bị che sau / `84` chuỗi alias trùng trên `32` câu**; Astra đếm **`42` nhóm trên `31` câu** khi so trùng *toàn bộ tập normalized alias*). Ví dụ: `covqa_057` (`Equatorial Guinea`→`Guinea`), `covqa_054` (`DRC`→`Republic of the Congo`, `China` ở nhóm `1/15/80`), `covqa_003` (`Glacier Bay`), `covqa_018` (`Lutetium`). | 2 người phân xử `106` alias + các nhóm trùng; viết `match_coverageqa_group_canonical()` với unit test **100% round-trip**; recompute toàn bộ bảng `CoverageQA` và đăng cả Legacy vs Canonical ở Appendix. |
| **F2** | **CI bất đối xứng nghi gõ nhầm `-0.31 [-0.98, 1.34]`** | `overleaf_paper/sections/appendix.tex:28` | Không tìm thấy text chứa `0.98`/`1.34` trong repo (nằm ở `merged/` bên ngoài). **Lưu ý `Astra & Sol`:** percentile bootstrap CI *có thể* bất đối xứng — **tuyệt đối không tự sửa thành `-1.98`**. | Recompute trực tiếp từ raw `merged/`; in kèm `mean`, `median`, `2.5%`, `97.5%`, và `bootstrap seed`. |
| **F3** | **`SRD` đổi `67.37%` (`64/95`) → `65.26%` (`62/95`)** | `tables/criteria.tex:21` vs `tables/main.tex:12` | `BANG_CUOI_2026-12-26.md:95,384`: `67.37` là lượt Phase C cũ của coauthor; `65.26` là lượt B200 qua `b200_arms.py` (`official_srd`). | Đối chiếu commit/precision/prompt hash giữa 2 lượt; **một Table 1 duy nhất** phải lấy từ đúng một pipeline đồng nhất. |
| **F4** | **`Dream Base` mẫu số `94/95`** | `tables/list.tex:13` | [`openfirst.py:32-34`](../../experiments/reach_dev/pool/lfcode/openfirst.py#L32-L34): nếu `len(keep) < 2` thì `kind='decided'` (không lập bảng). `63/94=67.02%`, `84/94=89.36%`. | Ghi rõ `(n=94 eligible; 1 decided)` ngay trong caption và thêm dòng `All 95 (ITT)` nếu cần. |
| **F5** | **`Det` vs `EGI` chênh 2× latency (`11.3/12.0s` vs `5.6s`)** | `tables/cost.tex:13-14` | Ba tầng micro-chunking: [`b200_arms.py:120-121`](../../experiments/reach_dev/pool/lfcode/b200_arms.py#L120-L121), [`llada_sampler.py:640`](../../src/llada_sampler.py#L640), [`model_loader.py:611`](../../src/model_loader.py#L611) (`rank_chunk_size=1` khi `bsz>1 && L>=64`); thêm [`openfirst.py:76-80`](../../experiments/reach_dev/pool/lfcode/openfirst.py#L76-L80) bucket judge chưa pad, và `EGI` dùng adapter khác. | Chạy **E-PARETO** đủ 3 chế độ chunking trên B200; không suy đoán trước rằng bỏ `b200_arms.py:120-121` tự động giảm 2×. |
| **F6** | **`M3` vs `LFstart2` trong cổng `T4/T7`** | `PREREG_FIRST.md`, `policy.py:48-61` | `M3` bắt buộc cho cổng `T4/T7`; `LFstart2` là order-only trong họ **10-comparator Holm**. `policy.py:48-61` cho thấy `lfstart2` kích hoạt từ `len(calls) >= 2` (`floor_mode='squared'`, `eta=0.05`) và **KHÔNG có** điều kiện dừng theo committed stop dù docstring đầu file lỗi thời! | Tách bạch vai trò `M3` vs `LFstart2` trong Table 13; xóa docstring sai và đồng bộ văn bản `Eq. (5)`. |
| **F7** | **Quy tắc `T6` (Rep4)** | [`PREREG_FIRST.md:71`](../../experiments/reach_dev/pool/lfcode/PREREG_FIRST.md#L71) | Nguyên văn: **`T6 | Không lặp | Rep4 trung bình < 0,02`**. | Chấm đúng `mean Rep4 < 0.02`; báo kèm `upper 95% CI` như thống kê mô tả. |
| **F8** | **`BaseTable` cắt `\n`** | [`b200_arms.py:91-98`](../../experiments/reach_dev/pool/lfcode/b200_arms.py#L91-L98) | Với model Base, `finish()` cắt thêm tại ký tự `\n` để khớp few-shot scoring của partner. | Khai báo tường minh dưới `Algorithm 1` và kiểm tra tác động trên Base models. |
| **F9** | **`TAIL` mismatch trên `b=1`** | [`verdict.py:11`](../../experiments/reach_dev/pool/m3plus/verdict.py#L11) | `TAIL = ' Only provide the answer without explanation or punctuation.'` xuất hiện lệch giữa `b=1` và `b≥2`. | Strip/thống nhất `TAIL` bằng regex trong **E-NAT** (`N90`/`N120`) và **E-NONTERSE**. |
| **F10** | **`newq2rest63` split & 9 ID overlap** | `experiments/reach_dev/pool/newq2/newq2.jsonl`, `contamination_audit.json` | Sort `sha256(id)[120:]` (`772` nhóm) chỉ trùng **`20/63`** ID với 63 dòng cuối vật lý! Có `37` cặp flagged vs `newq2_dev120` chạm **`9` rest IDs** (`newr_001, 002, 006, 010, 011, 015, 023, 047, 082`). | Khóa manifest bằng `sha256(id)` trước khi chạy `B2a`; báo cả **`63` (primary)**, **`62` (bỏ `newr_023`)**, và **`54` (bỏ cả 9, exploratory)**. |
| **F11** | **`newopen` provenance (`41/19`)** | `pool/README.md` vs `PREREG_HOLDOUT.md` | `pool/README.md` nêu `41/60` prompt từng chạy 1 seed trên LLaDA (còn `19` untouched). | Xin log coauthor xác nhận model/arm/seed của `41` prompt; báo tách `19` sạch vs `41` có lịch sử nếu thiếu log. |
| **F12** | **Làm tròn `p`/`odds`/`w` ảnh hưởng AUC ties** | [`run_first.py:72`](../../experiments/reach_dev/pool/lfcode/run_first.py#L72), [`b200_report.py:279`](../../experiments/reach_dev/pool/lfcode/b200_report.py#L279) | `p` làm tròn 5 chữ số, `odds` 3 chữ số, `w` 5 chữ số; AUC tính `+ 0.5 * (==)`. | Ghi chú quy tắc tie & rounding trong Table 8; lưu full float64 precision ở các run mới. |
| **F13** | **`short_num_04` & `15` Dream failed cells** | [`data/short_answer_suite.jsonl:19`](../../data/short_answer_suite.jsonl#L19), `tables/trade.tex` | `short_num_04` là *"What is 15 multiplied by 8? Reply concisely with the result."* (expected `"120"`). `15` ô Dream hỏng/thiếu cần báo mẫu số + dòng ITT. | Gắn footnote rõ trong Table 14 (ITT + output validity) và kiểm tra rule chấm số `120`. |
| **F14** | **`Sec 4.3` vs `Table 6` & cached `z` (`Alg. 1`)** | [`run_first.py:66-70`](../../experiments/reach_dev/pool/lfcode/run_first.py#L66-L70) | Cả 3 chuyên gia xác nhận: `z` cache trên canvas `L=64/128` (`1` seq) chỉ dùng tính `q(v)`; Step 1 chạy pass MỚI trên `L'=2N` (`46`/`122`, `8` seqs) và tự lo immediate-stop. Đồng bộ wording giữa `Sec 4.3` và `Table 6` sau khi recompute từ `merged/`. | Ghi rõ câu giải thích cached `z` ngay dưới `Algorithm 1` (Mục 2.2 dưới đây). |

---

## 2. LaTeX Sẵn Sàng Dán (Đã Đối Chiếu Mã Nguồn)

### 2.1. Dạng đóng chính xác của `Eq. (5)` (Thay `sections/details.tex:39-44`)

> Đã xác minh trực tiếp trong [`src/rcd_sampler.py:303-351, 525-595`](../../src/rcd_sampler.py#L303-L351) và [`experiments/reach_dev/pool/m3lf/policy.py:48-61`](../../experiments/reach_dev/pool/m3lf/policy.py#L48-L61). Dùng 1-based indexing (`amsmath`, `amssymb`).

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

*Ghi chú Appendix:* Implementation giải bài toán đối ngẫu exponential-family bằng Newton–bisection với sai số tối đa `10^{-6}`. Phân biệt rõ `pair_law` (không `lfstart2` floor) và `lfstart2` (kích hoạt từ lần gọi solver thứ 3, `floor_mode='squared'`, `eta=0.05`). *Lưu ý trước khi dán:* đối chiếu `a_rows` truyền vào `_solve_uniform_k_batch` trong mọi call site để xác nhận `a_λ = A` (`ell_λ`) chứ không phải `c_0`.

---

### 2.2. `Algorithm 1` Chính Xác (Thay `sections/algorithm.tex`)

```latex
\begin{algorithm}[t]
\caption{OpenFirst (with OpenFirst-Fast / ListSample marked)}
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
\State \textbf{OpenFirst-Fast (ListSample):} sample $K$
       candidates from $q$ and return their finished entries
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

*Đoạn thuyết minh bắt buộc đặt ngay dưới Algorithm 1:*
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

| Nhánh | Chi phí table `R` | Closed `N` (`B=256`) | Tổng eval thực tế |
| :--- | :---: | :---: | :---: |
| Closed, `\|V\|=16` | `1 + 32 + 32 + 2 = 67` | `23` | `67 + 23×8 = 251` |
| Open, `\|W\|=8` | `1 + 16 = 17` | `29` (`61` khi `B=512`) | `249` (`505` khi `B=512`) |
| Decided (`\|V\|<2`) | `1` | `31` | `249` |

*Công thức tổng quát:* `R_checked = 3 + 4|V|`, `R_open = 1 + 2|W|`, `N = floor((B-R)/8)`. Lưu ý `LLaDA` có thể commit 2 vị trí/step còn `Dream` dùng lịch riêng (không viết cả hai luôn chọn 1 cặp mỗi bước!).

---

### 2.3. `Eq. (7)` & Các Thước Đo Companion (`ΔU_{≥2}`, `Ĉ`, `R_macro,2@8`, `R_micro,2@8`)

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
 \qquad
 R_{\mathrm{micro},2}@8 =
 100\frac{\sum_{q\in\mathcal Q_2}\bar d_q}
          {\sum_{q\in\mathcal Q_2}G_q}.
\]
We retain the original all-question macro recall
for comparability.
```

*Trên registry gốc:* `|Q_2| = 88`, `Σ G_q = 1,977` (phải tính lại sau **E-SCORE**!). **Cảnh báo Simpson:** vì `U(2) = 2 − Ĉ`, không trình bày `U(2)` và `Ĉ` như hai bằng chứng độc lập.

---

### 2.4. Đạo hàm Độ phủ Theo `β` (`∂D_K/∂β`)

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
 p_g(\beta)=(1-\rho)\sum_v q_\beta(v)c_g(v).
\]
Since $\partial_\beta q_\beta(v)=
q_\beta(v)(s(v)-\mathbb E_{q_\beta}[s])$,
we obtain
$\partial_\beta p_g=(1-\rho)\operatorname{Cov}_{q_\beta}(s,c_g)$.
For $K$ independent drafts,
$D_K=\sum_g[1-(1-p_g)^K]$, and hence
\begin{equation}
 \frac{\partial D_K}{\partial\beta}
 = K(1-\rho)\sum_g (1-p_g)^{K-1}
   \operatorname{Cov}_{q_\beta}(s,c_g).
 \label{eq:coverage-gradient}
\end{equation}
At $K=1$ this reduces to the accuracy derivative.
For larger $K$, gains assigned to already frequent
answers receive less weight. Verification can
therefore improve accuracy while reducing coverage.
```

*Đối chiếu dev hiện có:* `β=0` (`Acc 54.5%`, `D_8 2.78`), `β=1` (`D_8 ~2.90`), `β=2.5` (`Acc 83.3%`, `D_8 2.37`) → phải mô tả `β=2.5` là **điểm cân bằng thỏa ràng buộc recall và tăng accuracy**, KHÔNG phải cực đại coverage.

---

## 3. Bảng Lệch Code–Prose Đã Phát Hiện Cần Đồng Bộ

| Thành phần | Bản thảo cũ (`overleaf_paper/`) | Sự thật mã nguồn | Sửa |
| :--- | :--- | :--- | :--- |
| `Eq. (5)` `a_g` / stop | Viết mơ hồ `1 - e` & có mô tả stop cũ | [`rcd_sampler.py:303-351`](../../src/rcd_sampler.py#L303-L351): `a_g = where(mask_pos < b_g, ell_g, 0)` (ROLE_LEX); [`policy.py:48-61`](../../experiments/reach_dev/pool/m3lf/policy.py#L48-L61): `lfstart2` không có stop guard | Dán Mục 2.1 |
| `Algorithm 1` | Thiếu `V: 16→8`, thiếu `2N-1`, `len<12`, nhầm `z` cache | [`openfirst.py:32-92`](../../experiments/reach_dev/pool/lfcode/openfirst.py#L32-L92), [`run_first.py:66-70`](../../experiments/reach_dev/pool/lfcode/run_first.py#L66-L70) | Dán Mục 2.2 |
| `Jeon et al.` | Ghi `"Algorithm 1"` | [`Jeon et al. (2609.34509)`](https://arxiv.org/html/2609.34509v1#S6.SS2) **Section 6.2** | Sửa prose & tách adaptation notes |
| `b200_arms.py` chunking | Không công bố | `b200_arms.py:120-121`, `llada_sampler.py:640`, `model_loader.py:611` | Báo minh bạch + chạy **E-PARETO** |
| `newq2rest63` split | Nguy cơ lấy 63 dòng cuối | Sort `sha256(id)[120:]` (trùng `20/63` dòng cuối!) | Sửa script & lock SHA-256 |
| `NEAR_IDS` | `audit_group_a.py:34` `{016,018,019}` | `contamination_audit.md`: `{016,057,128}` | Fix **B-1** |
| `T6` rule | Mơ hồ mean vs CI | `PREREG_FIRST.md:71`: `mean Rep4 < 0.02` | Ghi rõ + in upper CI mô tả |

---

## 4. Đặc tả Anonymous Artifact Release Package

```text
openfirst_acl2027_artifact/
├── README.md                  ← Lệnh tái lập từng bảng/hình + hardware requirements + SHA-256 verify
├── MANIFEST.sha256            ← Hash của mọi dataset, split, config, code, raw result file
├── ENV_LOCK.txt               ← Python, torch, transformers, CUDA, model HF revisions (ghim commit)
├── configs/                   ← split_manifest.json (sha256 sorted), canonical_scorer_rules.json, prereg_v2_1.md
├── data/                      ← coverageqa_canonical.jsonl, natural_prefix_N90.jsonl, short_test_30.jsonl, F80.jsonl, shared_prefix_40.jsonl (flagged explicit)
├── src/                       ← Mã sạch đã bỏ đường dẫn nội bộ / usernames / legacy dead code
├── scripts/                   ← reproduce_tables.py, verify_alias_roundtrip.py, plot_fig1_to_fig6.py
└── results_anonymized/        ← cells_slim.jsonl.gz, sims.json, options_full_precision.jsonl.gz, human_ratings_anon.csv, timing_b200_3modes.jsonl
```

**Checklist vệ sinh trước khi nén tarball ẩn danh:**
- [ ] Xóa `.git/`, `overleaf_paper/`, `__pycache__/`, API keys, `.env`, Overleaf project ID `6b289bc01bdca6126f524560`.
- [ ] Grep kiểm tra `0` kết quả cho: `/home/`, `/workspace/`, username local, hostname B200, `tdphuc`, `phuctd8`, `partner`, `gop`, `anhha`, `docs/v3.4.3`.
- [ ] Tar bằng `--owner=0 --group=0 --numeric-owner` để không lộ UID/username.
- [ ] Kiểm tra PDF figures + `paper.pdf` bằng `pdfinfo` / `exiftool` xóa Author/Creator metadata.
- [ ] Chạy `verify_alias_roundtrip.py` và `reproduce_tables.py` trong **thư mục tạm sạch** xác nhận `exit 0`.
