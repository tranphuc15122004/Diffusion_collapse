# Báo Cáo Kiểm Toán Toán Học & Hậu Kiểm Giả Thiết (Gen 1 → Gen 4 → Gen 5)

**Phiên bản:** `v2.0 (Audited & Cross-Verified)` · **Ngày kiểm toán:** 20/12/2026 · **Phạm vi:** Toàn bộ các định lý, mệnh đề, bất đẳng thức, chứng minh, phản ví dụ, bằng chứng pháp y từ dữ liệu gốc và phương trình mở cho thế hệ **Gen 5**.  
**Điểm cốt lõi cần nắm ngay:** **Hầu hết đại số tối ưu một bước và DP của chúng ta đều ĐÚNG tới sai số máy ($\sim 10^{-14}$ đến $10^{-16}$)**; thứ thực sự **sai hoặc đứt gãy** nằm ở (i) **13 lỗi phát biểu/chứng minh** trong bản nháp `SW-VCD` (đã bắt sống trước khi chạy GPU), (ii) **đứt gãy giả thiết cầu nối** giữa proxy 1 bước với phân phối đáp án cuối quỹ đạo, (iii) **lựa chọn cơ chế lệch pha** (`RCD v2` dồn 100% KL vào bước `0.00–0.30` trong khi cơ hội rẽ nhánh đạt đỉnh ở `late`, `4/5` ràng buộc gần như thừa, và `145` lệnh sync gây chậm `+22–23%`), và (iv) **thiếu lực thống kê cấu trúc của `A3`** ở cỡ mẫu `n=20/30`. Tài liệu tổng hợp thực nghiệm đồng hành nằm tại [11_METHOD_EVOLUTION_MEGA_SYNTHESIS.md](11_METHOD_EVOLUTION_MEGA_SYNTHESIS.md).

---

## 1. Bản Đồ Kiểm Toán Toàn Bộ Định Lý & Mệnh Đề (Master Proof Audit Ledger)

| Hạng | Thế hệ | Định lý / Công thức | Trạng thái toán học | Kiểm toán số học (20/12/2026) | Trạng thái giả thiết trên dữ liệu thật |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Hạng 1** | Gen 1 | Bão hòa sau `top-p`: $19^{0.6}/(1+19^{0.6}) = 0.85404224$ | **Đúng hoàn toàn** (chứng minh §2.1) | Khớp giải tích | Điều kiện thực tế cần kiểm là support sau `top-p` |
| **Hạng 1** | Gen 1 | **Theorem 1** (`Identity-Blind Unbiasedness & Commitment Distortion`) | **Đúng hoàn toàn** (phạm vi $\pi_i > 0$) | Khớp replay (`check_sw_vcd_audit.py`) | **Xác nhận mạnh** (`LCR → Strict TPP` tăng tail `4.40×–19.56×`) |
| **Hạng 1** | Gen 1 | **Theorem 2** (`Pathwise KL Decomposition`) | **Đúng có điều kiện** (bao hàm support `top-p`) | Lý thuyết chuẩn | Hữu ích; giải thích lỗi *Chimera* `'Carl Owens'` (§3.5) |
| **Hạng 1** | Gen 2.5 | **Theorem 3** (`SW-VCD`: tổn thất $L$ & trôi thế năng $J_\psi$ với $0\le\psi(x)\le-\log x$) | **Đúng hoàn toàn** | `792` cấu hình: sai số `1.07e-14` (Shannon) / `1.95e-14` (Gini) | **Đúng** cho cả Shannon & Gini; chỉ xét 1 bước |
| **Hạng 1** | Gen 2.5 | **Proposition 3.1** (phân rã biến thiên $\mathbb{E}[D_{t+1}-D_t \mid H_t, S]$) | **Đúng hoàn toàn** | Đẳng thức xác suất toàn phần | Vạch trần trôi conditioning `-0.036` đến `-0.320`/bước (§3.3) |
| **Hạng 1** | Gen 3 | **`CP`–`PL` $k=2$ TV bound** $\frac{1-\sqrt{1-x_{\max}}}{1+\sqrt{1-x_{\max}}}$ | **Đúng hoàn toàn** (cận chặt) | `400` trạng thái: `0` vi phạm | Đáng tái sử dụng để xấp xỉ `PL` bằng `CP` |
| **Hạng 1** | Gen 3 | **`RCD v1` Theorems 1–4** (exact DP $O(kM+IM)$ & bracket $\zeta_{\mathrm{hi}}$) | **Đúng hoàn toàn** | `1,080` cấu hình, `15,060` tập con, `bracket_viol = 0`, `3.44e-15` | Bộ giải rất sạch; nhưng mục tiêu `A_1` quá yếu |
| **Hạng 1** | Gen 4 | **`RCD v2` Props. 1–3**, cận nhiễu $g_j^2\le 16\ell^2(\ell-x_1)x_2$, **Thms. 1–3**, **Prop. 5** | **Đúng hoàn toàn** | `33` DP / `456` tập con (`3.55e-15`); `40/40` SLSQP (`max_gap=5.18e-9`); `prop5_viol=0` | Solver chuẩn; **nhưng** `4/5` ràng buộc thừa & $g_j$ phạt $n^{-1/2}$ |
| **Hạng 2** | Gen 3 | **`RCD v1` Theorem 3** (sàn $A_1$, cận $\Pr(T_{\mathrm{first}}\le n)\ge 1-(1-\eta)^n$) | Đúng đại số 1 bước | `BinKL = 1.35e-15`, `Vanish = 0` | **Đứt cầu nối:** mù thông tin từ vựng (`"The"` vs 4 thành phố); TV thật `0.00583–0.02475` |
| **Hạng 2** | Gen 4 | **`RCD v2` Theorem 4** (đồng nhất thức quỹ đạo 1 lần can thiệp) | Đúng đại số | Cây nhỏ: `kl_err=4.44e-16`, `outcome_err=8.33e-17` | **Đứt cầu nối:** không chứng minh được $K_y^+ > K_y^-$ hay $\Delta D > 0$ |
| **Hạng 2** | Gen 2.5 | **`SW-VCD` Cor. 4.2** (cận dưới $H(X\mid q)\ge \mathbb{E}[P_T^\psi]$) | Đúng sau khi sửa dòng 539/542 | Khớp giả định | Tăng cận dưới **không** bảo đảm tăng entropy thật hay `Recall@8` |
| **Hạng 3** | Gen 2 | **`RAC / M3`** (bỏ $-E_{\mathrm{Gini}}$; giá $\lambda_t^{\mathrm{M3}}=18/(D_t+10^{-6})$) | Mất đẳng thức thế năng; biến dạng giá `18×` theo $D_t$ | Đối chiếu [rac_sampler.py](../../src/rac_sampler.py#L599) | Vẫn mạnh nhờ khám phá đa bước & bảo vệ biên |
| **Hạng 3** | Gen 2.5 | **`SW-VCD` bản nháp `631` dòng** | **Có 13 lỗi phát biểu / chứng minh** (chi tiết §2.3C) | Bắt lỗi qua [SW_VCD_AUDIT.md](SW_VCD_AUDIT.md) | Đã sửa trong bản lưu `814` dòng trước khi nghỉ hưu |
| **Hạng 3** | Gen 3 | **`RCD v1`** (rủi ro cộng $\bar{R}$ so với $R$ chính xác) | **Có phản ví dụ đảo thứ tự** (`2/3 < 1` vs `4/3 > 1`) | Kiểm chứng trong `check_rcd_audit.py` | Đã thay bằng DP $F^R$ chính xác ở `RCD v2` |
| **Hạng 3** | Gen 3 | **Lỗi code / F2 (commit `8eeab16`)** (`answer_groups` vs `answers`; shared left slot) | **Lỗi triển khai & thiết kế fork** | Phát hiện tại [RCD_SCIENTIFIC_REVIEW_2026-12-16.md](../RCD_SCIENTIFIC_REVIEW_2026-12-16.md) | Đã sửa trước các lượt F2 mới |
| **Hạng 4** | Gen 2.5 | **`SW-VCD` 3 lỗi cấu trúc** (Jensen, $b!$ `top-p` cliff, $m_i^4$ collapse) | **Lỗi cấu trúc chí mạng** | `13.19 pp` cliff; `1.8–2.4%` / `0.12–0.22%` | **Đã nghỉ hưu** (`SW_VCD_DRAFT_ARCHIVED.md`) |
| **Hạng 4** | Gen 2 | **Routing tĩnh `A2` theo entropy/margin cục bộ** | Không bất biến họ mô hình | Đảo dấu Dream ↔ LLaDA ([PHASE2A_REPORT.md](../../results/stage2_phase2a/PHASE2A_REPORT.md#L152)) | **Bị bác bỏ hoàn toàn** |
| **Hạng 4** | Gen 4 | **Can thiệp 1 phát bước đầu (`early_quarter`, `1-shot`)** | Đúng nếu chỉ đổi 1 bước, **sai mô hình tối ưu** | `82.3–100%` bắn ở bước `0.00–0.30`; `n_active=0` suốt `mid/late` | **Bị bác bỏ thực nghiệm** (nghịch đảo pha §3.2) |

---

## 2. Giải Phẫu Toán Học Chi Tiết Từng Thế Hệ

### 2.1. Gen 1 — `LCR` vs `Strict TPP`, Chứng Minh Bão Hòa & `Theorem 1–2`

**Công thức gốc (Bayes selection bias):** Với xác suất chấp nhận phụ thuộc token $a_i(v) \triangleq \Pr(i \in S_t \mid Y_{t,i}=v, H_t)$ và biên $\pi_i \triangleq \sum_v p_i(v) a_i(v) > 0$:
$$p_{\mathrm{commit}}(v \mid i, H_t) = p_i(v)\frac{a_i(v)}{\pi_i}, \qquad D_{\mathrm{KL}}(p_{\mathrm{commit}} \Vert p_i) > 0 \iff a_i(\cdot) \text{ không hằng trên } \operatorname{supp}(p_i).$$

**Chứng minh đầy đủ điều kiện đủ bão hòa sau `top-p = 0.95` ($T = 0.6$):**  
Gọi $p_{\mathrm{pre}}$ là xác suất top-1 trước nhiệt độ ($T=1$). Dưới $T=0.6$, tỷ trọng tối thiểu của token đứng đầu xảy ra khi toàn bộ phần khối lượng còn lại $1 - p_{\mathrm{pre}}$ dồn vào **đúng 1 token** đối thủ (vì hàm $x^{1/T}$ lồi nghiêm ngặt với $1/T = 5/3 > 1$, nên phân tán ra nhiều token chỉ làm giảm $\sum_{v\ne 1} p_v^{1/T}$!). Khi đó:
$$p_{\mathrm{top1}}^{(T=0.6)} \ge \frac{p_{\mathrm{pre}}^{1/0.6}}{p_{\mathrm{pre}}^{1/0.6} + (1 - p_{\mathrm{pre}})^{1/0.6}} \ge 0.95 \iff \left(\frac{p_{\mathrm{pre}}}{1 - p_{\mathrm{pre}}}\right)^{1/0.6} \ge \frac{0.95}{0.05} = 19 \iff p_{\mathrm{pre}} \ge \frac{19^{0.6}}{1 + 19^{0.6}} \approx \mathbf{0.85404224}.$$
Với quy tắc cắt nghiêm ngặt `top-p = 0.95`, mọi slot có $p_{\mathrm{pre}} \ge 0.85404224$ đều bị rút gọn còn **1 token duy nhất** (mất hoàn toàn khả năng lấy mẫu token khác).

**Những phản ví dụ & lỗi phát biểu đã kiểm toán ở Gen 1:**
- **Biên đúng KHÔNG suy ra `identity-blind` (`SW_VCD_AUDIT.md` dòng 173):** Ba bit độc lập cân bằng, $k=2$: chọn $\{1,2\}$ nếu $Y_1=Y_2$, ngược lại $\{1,3\}$. Biên chọn slot là $(1, 1/2, 1/2)$ giống `identity-blind`, nhưng tổng thể $\Pr(Y_1=Y_2) = \frac{1}{2} + \frac{1}{2}\cdot\frac{1}{2} = \frac{3}{4}$ (và điều kiện $S=\{1,2\}$ là $1$). *(Bản nháp cũ từng viết nhầm cách suy ra xác suất này.)*
- **Lỗi phát biểu factorization của Oracle (`SW_VCD_AUDIT.md` dòng 179, 196):** Nếu lấy mẫu từ *joint oracle* thì bảo toàn $P$ không đòi factorization. Điều kiện `iff` chỉ áp cho việc *kernel tích các marginal oracle* trùng với joint tại mọi lịch sử/hành động có xác suất dương. Phản ví dụ: $X_1 = X_2 \perp X_3$: chọn $\{1,2\}$ trước chịu $\mathrm{KL} = \log 2$, chọn $\{1,3\}$ trước đạt $\mathrm{KL} = 0$ (bản cũ viết nhầm *"identical"* thay vì *"different"*).
- **Điều kiện bao hàm support của `Theorem 2`:** Nếu `top-p` loại bỏ token mà oracle hỗ trợ, $\mathrm{KL}$ phân rã theo quỹ đạo có thể bằng **$+\infty$**.
- **Tách `ranking` và `order` trong Table 4b (kiểm toán trực tiếp từ `check_sw_vcd_audit.py` ngày 20/12/2026):**

| Mô hình & tập | Mẫu số ($p \le 0.3$) | `(A, B, C, D)` | `D/A` (đổi cả 2) | `C/A` (`Det`, LCR→TPP) | `D/B` (`PL20`, LCR→TPP) |
| :--- | ---: | :--- | ---: | ---: | ---: |
| Dream CovQA | `143,028` | `(46, 791, 524, 2958)` | `64.30×` | `11.39×` | `3.74×` |
| Dream InfChat | `818,429` | `(227, 2906, 1863, 7717)` | `34.00×` | `8.21×` | `2.66×` |
| LLaDA CovQA | `13,127` | `(5, 31, 22, 233)` | `46.60×` | `4.40×` | `7.52×` |
| LLaDA InfChat | `1,116,196` | `(147, 5746, 2876, 12817)` | `87.19×` | `19.56×` | `2.23×` |

> *Cảnh báo:* Ngay cả `C/A` và `D/B` vẫn đổi đồng thời từ `post-nucleus LCR` sang `pre-nucleus TPP` ([matched_state_replay.py](../../src/matched_state_replay.py#L115)); tỷ số gộp khác hiệu trung bình theo prompt (`PL20`: `+1.682, +0.618, +1.713, +0.619 pp`); không dùng `KL` histogram 3-bin thay cho `KL` tại slot (vốn $=0$ chính xác dưới `identity-blind`).

---

### 2.2. Gen 2 — `RAC / M3 RAC(3,18)` ([rac_sampler.py](../../src/rac_sampler.py))

**Công thức triển khai thực tế (`k = 2`):** Đối chiếu [rac_sampler.py](../../src/rac_sampler.py#L599):
$$Q_{\mathrm{M3}}(\{i,j\}) \propto Q_{\mathrm{PL15}}(\{i,j\}) \exp\!\left[\frac{3}{2} G_{\mathrm{Gini}}(\{i,j\}) - \lambda_t^{\mathrm{M3}} L(\{i,j\})\right], \qquad i < j < B,$$
với $L(\{i,j\}) = e_i \Lambda_i + c_i e_j \Lambda_j$, $G_{\mathrm{Gini}} = 2 U_{\mathrm{joint}}$ (nên $\alpha=3.0$ trên $U_{\mathrm{joint}}$ thành $3/2$), và:
$$\lambda_t^{\mathrm{M3}} = \begin{cases} 18 / (D_t + 10^{-6}), & D_t > 10^{-8}, \\ 0, & \text{ngược lại}. \end{cases}$$

**6 hạn chế toán học của `M3`:**
1. **Thiếu số hạng trục xuất token cũ ($-E_{\mathrm{Gini}}$):** Khi đã có token cũ trước biên, `M3` phá vỡ đẳng thức trôi thế năng (*potential telescoping*).
2. **Biến dạng hệ số phạt `18×` theo $D_t$:** Ở `CovQA` ($D_t = 2$), $\lambda_t^{\mathrm{M3}} = \mathbf{9.0}$; ở `InfChat` ($D_t = 36$), tụt xuống **$\mathbf{0.5}$**. Thay bằng hằng số `2.0` (như `SW-VCD` cũ) làm lệch ngược cả hai task!
3. **Bất khả tách tích theo slot:** Với $1<2<3<4$ và $a_i = e_i\Lambda_i$, sai phân chéo $L(\{1,3\})+L(\{2,4\})-L(\{1,4\})-L(\{2,3\}) = (c_1-c_2)(a_3-a_4) \ne 0$. Tilt rủi ro chính xác không thể phân rã thành tích trọng số từng vị trí.
4. **Đóng cứng $k=2$:** Không khớp tự nhiên với lịch `(1, 2, ..., 2, 3)` của Dream hoặc `Low-NFE` (`k=4, 8`).
5. **Ablation `U_add` chưa tắt survival ở `R`:** Dòng [rac_sampler.py](../../src/rac_sampler.py#L593) chỉ tắt survival trong `U`, vẫn giữ survival trong `R`, nên `|ΔSVP| ≤ 0.0006` (1 seed `s101`) chưa đủ chứng minh survival dư thừa ở cả hai vế.
6. **Hai bẫy prior & đảo dấu chéo mô hình ([PHASE2A_REPORT.md](../../results/stage2_phase2a/PHASE2A_REPORT.md)):** `PL05` đông cứng (`KL ≤ 0.059`); `midrank15` sập trên LLaDA CovQA (`ESS = 61.6`, `vis_tail = 0.00741` vs `PL15 = 0.02863`); mọi proxy bất định đều đổi dấu giữa Dream và LLaDA (`H_C`: `+0.685` vs `-0.470`; `top2_margin`: `-0.753` vs `+0.340`; `mid.mean_stab`: `-0.331` vs `+0.432`).

---

### 2.3. Gen 2.5 — `SW-VCD` (Đã Nghỉ Hưu): Cái Đúng, 3 Lỗi Chí Mạng & 13 Lỗi Chứng Minh

#### A. Phần TOÁN HỌC ĐÚNG & GIỮ LẠI ĐƯỢC
- **Theorem 3 (tổn thất 1 bước & thế năng):** Với mọi mark thỏa $0 \le \psi(x) \le -\log x$, $h_i^\psi = c_i \sum_v p_i^C(v)\psi(p_i^C(v))$, $W_i^\psi = \sum_{j\in\mathcal{O}_t, j>i} d_j^\psi$, thì $J_\psi = \sum_{i\in S, i<B} s_i(S)(h_i^\psi - e_i W_i^\psi)$ bảo toàn $H(X\mid q) \ge \mathbb{E}[P_T^\psi]$ (khi $\psi(x)=1-x$, $h_i^\psi = w_i$ trùng Gini của `M3`!). Sai số kiểm toán: **`1.066e-14`** (396 Shannon) / **`1.954e-14`** (396 Gini).
- **Proposition 3.1 (đẳng thức biến thiên khối lượng non-stop):**
  $$\mathbb{E}[D_{t+1} - D_t \mid H_t, S] = -L(S) + \mathbb{E}\!\left[\sum_{j \in \mathcal{M}_t \setminus S,\ j < B_{t+1}} (c_{t+1,j} - c_{t,j}) \;\middle|\; H_t, S\right].$$
  Chứng minh trực diện rằng **mọi bộ chọn 1 bước đều mù trước số hạng conditioning thứ hai** (đã đo thực tế ở §3.3).
- **Bellman DP & công tắc $c_i = 0$ trong `S_lex` (Appendix B):** Khi $c_i = 0$ (stop chắc chắn), chuyển sang $C_{j+1,b-1}$ không ràng buộc thay vì $F^*_{j+1,b-1}$ là hoàn toàn chính xác.

#### B. Ba lỗi cấu trúc chí mạng ([RCD_METHOD_SPEC.md](RCD_METHOD_SPEC.md#L272))
1. **Bệnh lý Jensen (`survival-weighted KL`):** $V_{\mathrm{SW}}(s) = s \log \mathbb{E}_R[e^g] \ge \log \mathbb{E}_R[e^{sg}] = V_{\mathrm{ord}}(s)$ gây nghiêng không suy giảm sau stop gần chắc chắn ($s \to 0$), tệ hơn chặt ordinary KL tại `(4, 0.5, 2)`.
2. **Bước nhảy tổ hợp $b!$ tại `top-p`:** Gom `U_b` thiếu hệ số $1/b!$ gây gián đoạn **`13.19 pp`** khi $c_{\mathrm{eos}}: 10^{-6} \to 0$.
3. **Bẫy sụp đổ lũy thừa $m_i^4$:** Ép xác suất chọn nội dung trên 4 đáp án xuống **`1.8%–2.4%`**, 8 đáp án xuống **`0.12%–0.22%`**; `Certified SW-VCD` giới hạn sửa che khuất ở **`≤ 0.095%`**.

#### C. Bảng 13 lỗi chứng minh / phát biểu đã bắt sống trong [SW_VCD_AUDIT.md](SW_VCD_AUDIT.md)

| Vị trí (bản 631 dòng) | Lỗi toán học trong chứng minh / phát biểu | Phản ví dụ / Phép sửa chính xác |
| :--- | :--- | :--- |
| Dòng 173 | Lập luận xác suất 2 bit bằng nhau chưa tách điều kiện | Tổng thể $\Pr(Y_1=Y_2)=3/4$; điều kiện $S=\{1,2\}$ là $1$ |
| Dòng 179, 196 | Viết joint oracle đòi factorization; nhầm *"identical"* | Chỉ kernel tích marginal mới đòi `iff`; phản ví dụ $X_1=X_2 \perp X_3$ ($\log 2$ vs $0$) |
| Dòng 226–230 | Cận 2 slot dùng $\Lambda_{\max}$ lỏng | Đúng là $e_1 e_2 \Lambda_2$: với $e_1=e_2=1/2$, 1 token cũ cho gap `0.25` vs cận `0.375` |
| Dòng 255, 265–279 | Suy $L=0 \Rightarrow$ `Short32` pass | 2 mask `A` & `EOS`: cả hai $L=J=0$, ghi `EOS` trước làm `A→EOS` → rỗng vs `A` |
| Dòng 316, 563 | Khẳng định $\beta\to\infty$ luôn duy nhất | Với $\alpha=\lambda=0$, 2 slot đồng hạng, $k=1$ vẫn chia $(1/2, 1/2)$ mọi $\beta$ |
| Dòng 333 | Suy mất 80% do modal $\Delta_F$ sang mọi chứng nhận TV | Với TV, trọng số chỉ bị chặn bởi $\epsilon / (1 - p_0)$ |
| Dòng 390–398 | Thiếu gán xác suất 0 ở nhánh bất khả thi ($b=0$) | Gán `0` tường minh; lọc mark theo $B_{t+1}$ sau khi rút token |
| Dòng 418, 436 | Thiếu chi phí đỉnh & điều kiện bước rỗng | Tổng $O(L + T + \sum_t k_t M_t)$ ($k=2$ full canvas là $L^2/2 + L$) |
| Dòng 451 | Khẳng định thứ tự phổ quát $H - H_\infty$ giữa hai luật không đều | Chỉ đúng khi so *không đều với đều*; bỏ kết luận heavy-tail phổ quát |
| Dòng 497, 505 | Chia trực tiếp cho $\gamma_t^C$ | Chỉ chia khi $\gamma_t^C > 0$; khi $=0$ dùng TV |
| Dòng 542 | Viết chỉ báo $\ge a$ theo từng mẫu trong `Cor. 4.2` | Phải viết $\#\mathrm{groups} \ge \mathbf{1}\{\mathrm{draw\ 1\ valid}\}$ rồi lấy kỳ vọng |
| **Dòng 548–555 (Prop. 5)** | **Đặt $W=0$ cho mọi block** | **SAI khi block chạy nhiều vòng!** Ghi token cũ ở $o+2$, vòng sau ghi `EOS` ở $o+1$ ($B_t > o+2$) → $W_{o+1}=d$. Sửa: $W_i^{(b)} = \sum_{j\in\mathcal{O}_t,\, i<j<\min(B_t,o+b)} d_j$ |
| Dòng 579–593 | Slater đảm bảo nhân tử đối ngẫu hữu hạn & strict convexity | Cost `0, 1`, budget `0`, $R>0$: nhân tử $\to +\infty$; 2 cost trùng thì Hessian suy biến |

---

### 2.4. Gen 3 — `RCD v1` (`RCD-02` / `RCD-05`, [RCD_METHOD_SPEC.md](RCD_METHOD_SPEC.md))

$$Q^*(S) \propto \exp\!\left[\sum_{i\in S}\left(\frac{m_i}{\tau} - \lambda r_i\right) + \nu A_1(S)\right], \qquad \mathbb{E}_Q[A_1(S)] \ge \eta A_*^2.$$

- **Điểm xuất sắc cần giữ:** (i) Sàn bình phương $\eta A_*^2$ khử điểm kỳ dị của $\eta A_*$ tại $\ell=0.02, e=0.98$: **`q = 0.0500 (KL = 0.2967)`** → **`q = 0.0010 (KL = 0.002046)`**; (ii) Exact DP `O(kM + IM)` + dual bracket $\zeta_{\mathrm{hi}} = -\log p_* / (1 - \eta A_*)$ (`0` vi phạm trên `1,080` cấu hình); (iii) Cận `TV(Q_R, Q_Rbar)` (Theorem 2).
- **4 phản ví dụ / lỗi khiến `RCD-05` trượt F3 (`KEEP_M3_LOCKED`):**
  1. **Đảo thứ tự $\bar{R}$ vs $R$:** $\ell = (0, 0.5, 0, 0, 1, 0), e = 1-\ell, k=2, \lambda=18$ cho $R(\{2,3\})=2/3 < 1 = R(\{0,5\})$ nhưng $\bar{R}(\{2,3\})=4/3 > 1 = \bar{R}(\{0,5\})$.
  2. **Mù ngữ nghĩa (`"The"` vs 4 thành phố):** Cả hai có $\ell = 1$ ($A_1 = A_* = 1 \implies \nu = 0$), prior giữ **`99.33%`** vào `"The"` ($H=0$).
  3. **Sàn quá lỏng (`slack-floor starvation`):** $A_*=0.9, \mathbb{E}_{P_\lambda}[A_1]=0.10 \implies D_t = 0.80$, nhưng $\eta A_*^2 = 0.0162 / 0.0405 \implies b_t = 0$. Trên F0 DEV thực tế, `TV` chỉ `0.00583–0.02475` (`RCD-05`).
  4. **Lỗi triển khai / thiết kế fork cũ (`commit 8eeab16`):** F2 đọc `answer_groups` thay vì `answers`; thêm vị trí chung sau khi chọn cặp (`{2,10}` vs `{2,30}` đều có $\min S = 2 \implies \Delta A_1 = 0$).

---

### 2.5. Gen 4 — `RCD v2` (`hash 94dd95c2fd72df39`, [05_RCD_V2_METHOD_SPEC.md](05_RCD_V2_METHOD_SPEC.md))

$$g_j = b_j\sqrt{8\big(C_2(i)^2 - C_4(i)\big)}, \qquad Q_q(S) = P(S)\frac{q_j}{\pi_j}\ (J=i_j), \qquad \Psi(u,v) = v\kappa + (\alpha + v)\log Z(u,v).$$

- **Thành công kỹ thuật:** Khử nhiễu đuôi `0.7 + 30×0.01`: `0.59988 → 0.15359` ($g_j^2 \le 16\ell^2(\ell-x_1)x_2$); theo dõi đồng thời cả $R$ (qua DP $F^R$ nhân $1 - e_{i_j}$) và $\bar{R}$; giải đúng `"The" + 4 cities` ($\pi_1 = 0.006693 \to q_1 = 0.206693, \mathrm{KL}=0.530638, V=0.056145$); `0` bước `uncertified` trên `88/88` ô DEV (`max dual gap ≤ 9.41e-9`).
- **5 lỗ hổng toán học / mô hình hóa chí mạng (chi tiết dữ liệu thật ở §3):**
  1. **Phạt nội tại $n^{-1/2}$ trên tập rộng:** $g = \ell^2\sqrt{8(n-1)/n^3} \sim \sqrt{8}\ell^2/\sqrt{n} \to 0$ → **`100` đáp án đúng ngang nhau chỉ được `0.02814`** (thấp hơn cả ví dụ nhiễu `0.15359`!). Vẫn mù trước alias, 2 token sai ngang nhau, và từ khung sáo rỗng.
  2. **Bẫy `1-shot greedy` ở bước 0 (hệ quả phụ của Theorem 4):** Để giữ đồng nhất thức 1 bước, ép chỉ can thiệp `≤ 1` lần với $V \ge 0.005$ → `82.3–100%` đốt hết ngân sách ngay ở `step 0.00–0.30`!
  3. **Sụp đổ dư thừa ràng buộc (`4/5` thừa) + `145` lệnh sync:** Xem §3.1 — chỉ trần `KL` thực sự hoạt động (`49.5–70.0%`).
  4. **Họ `fixed-suffix` & ma sát $\epsilon_C$:** Bỏ sót slot cạnh tranh ở vị trí `2..k`; $\epsilon_C = 0.15$ cản trở thoát khỏi `STOP` tự tin cao (`C` binding `20.0%` trên `llada/infchat`!).
  5. **Cầu nối chưa đóng ở Theorem 4:** Chỉ là đồng nhất thức $q_y - p_y = \mathbb{E}[\mathbf{1}\{\sigma<\infty\} d(H)(K_y^+-K_y^-)]$, không đảm bảo $K_y^+ > K_y^-$.

---

## 3. Sáu Phát Hiện Pháp Y Toán Học Mới Từ Dữ Liệu Gốc (20/12/2026)

### 3.1. Sụp đổ dư thừa của hệ đối ngẫu 5 biến (`f0_replay/*v2_replay.json`) & `145` lệnh sync

| Ô F0 (`det_pl15`, `s101`) | `A` bind | `C` bind | `R_add` bind | `R_exact` bind | **`KL` bind** | `Δa` TB | `Δrbar` TB | `Δrexact` TB |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `dream/coverageqa` | `1.79%` | `6.25%` | **`0.00%`** | `1.79%` | **`69.64%`** | `+0.25925` | `-0.00287` | `-0.00286` |
| `dream/infinity_chat100` | **`0.00%`** | **`0.00%`** | **`0.00%`** | **`0.00%`** | **`67.80%`** | `+0.20649` | `-0.00230` | `-0.00230` |
| `llada/coverageqa` | **`0.00%`** | **`0.00%`** | **`0.00%`** | **`0.00%`** | **`49.48%`** | `+0.16818` | `0.00000` | `0.00000` |
| `llada/infinity_chat100` | **`0.00%`** | `20.00%` | **`0.00%`** | **`0.00%`** | **`70.00%`** | `+0.23747` | `-0.00194` | `-0.00106` |

- **Hệ quả toán học:** Việc dịch sang lead lexical có độ rẽ nhánh cao *tự nhiên* làm **tăng** cơ hội lexical ($\Delta a = +0.168$ đến $+0.259$) và **giảm** rủi ro biên ($\Delta \bar{R} \le 0, \Delta R \le 0$). Ba trong năm biến đối ngẫu (`A`, `R_add`, `R_exact`) gần như luôn bằng **`0`**!
- **Hệ quả hệ thống:** Kiểm tra trực tiếp [rcd_v2_sampler.py](../../src/rcd_v2_sampler.py) phát hiện **`145` lệnh đồng bộ host-device** (`.item()/.cpu()/.tolist()`) phục vụ solver 5 biến và logging — thủ phạm trực tiếp gây chậm `+22.1–23.1%` end-to-end trên InfChat dù compute CUDA chỉ `+0.64–0.72 ms/step`. **Gen 5 có thể thay bằng 1D scalar KL-capped tilt thuần GPU (`O(M)` vector hóa, `0` sync).**

### 3.2. Vật lý hai chế độ & Nghịch đảo pha giữa Biên EOS và Rẽ nhánh từ vựng

Telemetry `RCD v2` trung bình 2 seed (`s101 + s202`) trên DEV:

| Ô DEV (`RCD v2`, 2-seed) | `act_rate` (`first_step`) | `bnd_eos_rate` (`early / mid / late`) | **`q^T g` (`early / mid / late`)** | Tỷ lệ `late / early` của `q^T g` | `n_active` ở `mid/late` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dream/covqa` | `92.50%` (`0.142`) | **`0.3475`** / `0.0701` / `0.0471` | `0.04193` / `0.02205` / **`0.06195`** | **`1.48×`** | **`0`** |
| `dream/infchat` | `96.88%` (`0.187`) | **`0.2434`** / `0.0741` / `0.0714` | `0.03631` / `0.04880` / **`0.12818`** | **`3.53×`** | **`0`** |
| `llada/covqa` | `82.29%` (`0.301`) | **`0.3026`** / `0.0883` / `0.0802` | `0.01011` / `0.00360` / **`0.02630`** | **`2.60×`** | **`0`** |
| `llada/infchat` | `100.0%` (`0.000`) | **`0.2211`** / `0.0685` / `0.0612` | `0.05016` / `0.06330` / **`0.14908`** | **`2.97×`** | **`0`** |

> [!IMPORTANT]
> **Hai chế độ tách biệt rõ rệt theo thời gian:** Biên `<eos>` hình thành mạnh nhất ở **`early` (`3.2×–7.4×`)**, còn cạnh tranh từ vựng $q^\top g$ lại đạt đỉnh ở **`late` (`1.48×–3.53×`)**. Bất kỳ thuật toán `1-shot` nào dồn vào bước `0` đều đánh mất hoàn toàn pha có nhiều nhánh ngữ nghĩa nhất.

### 3.3. Định lượng trực tiếp trôi conditioning (`Prop. 3.1`) & đột biến che token pha muộn

- Đo trực tiếp trên DEV (`s101 + s202`), **`rcd_v2_mean_r_change`** (số hạng thứ hai trong **Proposition 3.1**, $\mathbb{E}[\sum(c_{t+1,j}-c_{t,j})]$):
  - `dream/covqa`: **`-0.2010`/step** · `dream/infchat`: **`-0.3201`/step** · `llada/covqa`: **`-0.0356`/step** · `llada/infchat`: **`-0.2240`/step**.
  - Giá trị này **lớn hơn `>100×`** so với `expected_r` 1 bước (`0.0003–0.0014`), chứng minh giả thiết cận thị 1 bước là sai về mặt bậc độ lớn!
- Trên **`dream/covqa s101`**, `committed_content_occluded_tokens` nhảy vọt từ **`0`** (`a2_cp15_risk18`, `rcd05`) lên **`55`** (`RCD v2`), trong đó **`53/55` (96.4%) xảy ra ở pha `late`** (khi `RCD v2` đã tắt cờ can thiệp!).

### 3.4. Lỗi kép của `Q_ctrl` Offline Matching (`rollout_qctrl_matching` trong `rcd_v2_dev_summary.json`)

| Ô DEV (`RCD v2` vs `Q_ctrl v2`) | Tổng KL on-policy (`v2` vs `qctrl`, lệch %) | `early` (`v2` vs `qctrl`) | `mid` (`v2` vs `qctrl`, tỷ số) | `late` (`v2` vs `qctrl`, tỷ số) |
| :--- | :---: | :---: | :---: | :---: |
| `dream/coverageqa` | `0.06668` vs `0.05262` (**`-21.1%`**) | `0.19290` vs `0.13007` | `0.00087` vs `0.01252` (**`14.4×`**) | `0.00023` vs `0.01154` (**`50.2×`**) |
| `dream/infinity_chat100` | `0.01676` vs `0.01359` (**`-18.9%`**) | `0.03982` vs `0.02110` | `0.00126` vs `0.00912` (**`7.2×`**) | `0.00809` vs `0.01022` (**`1.3×`**) |
| `llada/coverageqa` | `0.01372` vs `0.00702` (**`-48.8%`**) | `0.03987` vs `0.00677` | `0.00002` vs `0.00566` (**`283×`**) | `0.00001` vs `0.00879` (**`879×`**) |
| `llada/infinity_chat100` | `0.01233` vs `0.00959` (**`-22.2%`**) | `0.03509` vs `0.01245` | `0.00044` vs `0.00818` (**`18.6×`**) | `0.00036` vs `0.00801` (**`22.2×`**) |

**Kết luận:** Khớp offline F0 đạt sai số `10^-7`, nhưng on-policy lệch đồng thời cả **biên độ tổng** (`-18.9%` đến `-48.8%` do *covariate shift*) lẫn **phân bổ pha** (`14×` đến `879×` ở `mid/late`). Mọi đối chứng `Q_ctrl` của Gen 5 bắt buộc phải khớp theo **từng pha** và báo cáo lại on-policy!

### 3.5. Lực thống kê `A3` & Hai cơ chế sai số thật trên `DEV 0.1` (`n=30`, `predictions.jsonl`)

Kiểm toán ghép cặp trực tiếp từ `predictions.jsonl` với `match_coverageqa_group_strict_symbols` (`5,000` bootstrap, `seed 42`):

| Chính sách vs `b0_det` | Dream `ΔAcc` / `SD` / `SE` / `CI95` | LLaDA `ΔAcc` / `SD` / `SE` / `CI95` | Prompt rơi mạnh nhất (`LLaDA` / `Dream`, `G_q`) |
| :--- | :---: | :---: | :--- |
| `b2_m3_rac318` | `+1.46` / `14.28` / `2.61` / `[-3.96, +6.25]` | `-2.08` / `13.06` / `2.38` / `[-6.88, +2.50]` | `covqa_099` (`-31.25`, `13`) / `covqa_015` (`-37.5`, `12`) |
| `rcd05` | `+1.46` / `14.83` / `2.71` / `[-3.54, +6.67]` | `-0.42` / `12.92` / `2.36` / `[-4.79, +4.17]` | `covqa_004` (`-18.75`, `8`) / `covqa_096` (`-37.5`, `22`) |
| `rcd_v2` | `+0.21` / `13.68` / `2.50` / `[-4.58, +4.79]` | `-1.04` / `14.50` / `2.65` / `[-6.25, +3.96]` | **`covqa_096` (`-50.0`, `22`)** / **`covqa_015` (`-37.5`, `12`)** |
| `q_ctrl_v2` | `+1.46` / `11.21` / `2.05` / `[-2.71, +5.42]` | `-3.54` / `15.01` / `2.74` / `[-8.54, +2.08]` | — |
| `tlc10` | `+2.71` / `14.92` / `2.72` / `[-2.50, +7.92]` | `-3.54` / **`21.00`** / `3.83` / `[-11.04, +3.54]` | `covqa_109` (`-56.25`, `41`) / `covqa_091` (`-31.25`, `19`) |
| `b1_pl15` | `+1.88` / `16.09` / `2.94` / `[-3.75, +7.71]` | `-2.29` / `13.28` / `2.42` / `[-6.88, +2.50]` | — |
| `a2_cp15_risk18` | `-0.62` / `15.60` / `2.85` / `[-6.46, +4.58]` | `-2.29` / `12.23` / `2.23` / `[-7.08, +1.67]` | — |

- **Phương trình lực thống kê `A3` ($\delta = 3.0\text{ pp}$, $\sigma = 13.5\text{ pp}$, hiệu ứng thật $\Delta\mathrm{Acc}=0$):**
  - Trung vị vượt ngưỡng (`50%` power): $n \ge (1.96 \times 13.5 / 3.0)^2 \approx \mathbf{78}$ prompt.
  - Chuẩn `80%` power: $n \ge ((1.96 + 0.8416) \times 13.5 / 3.0)^2 \approx \mathbf{159}$ prompt.
  - **Ý nghĩa:** `DEV (n=30)` và `F3 (n=20)` bị thiếu lực cấu trúc (`0/7` chính sách qua `A3` trên LLaDA DEV). Ngược lại, **Phase C (`n=95`)** đã qua ngưỡng trung vị `78`.
- **Hai cơ chế lỗi thật phía sau các cú rơi `-37.5` đến `-50.0 pp`:**
  1. **Lai ghép thực thể (`Entity Chimera` — đúng dự đoán `Theorem 2` Total Correlation dưới giả thiết `A2`):** Trên `covqa_096` (`G_q=22`), `LLaDA Det` đúng `8/8`; `LLaDA rcd_v2` rơi xuống `3/8` (`-50.0 pp`) và sinh **`'Carl Owens'`** (trộn mảnh của `"Carl Lewis"` + `"Jesse Owens"`) khi mở khóa đồng thời các slot thực thể phụ thuộc lẫn nhau!
  2. **Cắt cụt dưới từ (`Premature Sub-word Truncation` — `Prop. 3.1` + che muộn):** Trên `covqa_015` (`G_q=12`), `Dream Det` đúng `8/8`; `Dream rcd_v2` rơi xuống `4/8` (`-37.5 pp`) với các mẫu sai **`'M'`** và **`'Van'`** (`"Manganese"`, `"Vanadium"` bị `<eos>` cắt giữa chừng).

---

## 4. Phán Quyết 7 Giả Thiết & 4 Phương Trình Khởi Đầu Cho Gen 5

### Bảng phán quyết tổng hợp 7 giả thiết toán học cốt lõi

| # | Giả thiết toán học | Phán quyết | Căn cứ cốt lõi |
| :-: | :--- | :---: | :--- |
| **1** | `Identity-blindness` (`Strict TPP`) khử méo phân phối token cục bộ | **Xác nhận mạnh** | Replay `4.40×–19.56×`; Dream CovQA $\widehat{D}$ `+16.17 pp` |
| **2** | Bảo vệ biên `R_t^all` (kể cả token đã ghi) giữ yield sạch & `Short24/32` | **Xác nhận** | `M3`, `RCD-05`, `RCD v2` đều đạt `Short ≥ 90%`, `Rep4 < 1%` |
| **3** | Proxy bất định cục bộ 1 bước tự đảm bảo $\Delta D > 0$ | **Bị bác bỏ** | Đổi dấu chéo mô hình; `RCD-05`/`v2` tăng yield, $\Delta D \approx 0$; `g_j` phạt $n^{-1/2}$ |
| **4** | Can thiệp 1 phát bước đầu (`early_quarter`, `1-shot`) đủ thay đa bước | **Bị bác bỏ** | Nghịch đảo pha (§3.2): EOS sớm (`3–7×`), rẽ nhánh muộn (`1.5–3.5×`), `53/55` che ở `late` |
| **5** | Bỏ qua phản ứng mask còn lại (`Prop. 3.1`) không ảnh hưởng đáng kể | **Bị bác bỏ** | `r_change = -0.036` đến `-0.320`/bước (`>100×` `expected_r`); F2 LLaDA `+25.91 pp` |
| **6** | Rủi ro cộng $\bar{R}$ xấp xỉ đủ tốt cho rủi ro chính xác $R$ | **Cảnh báo có điều kiện** | Có phản ví dụ đảo thứ tự; nên giữ `F^R` DP chính xác (`O(kM)`) |
| **7** | Khớp `Q_ctrl` offline theo trung bình toàn quỹ đạo cô lập được vai trò | **Bị bác bỏ** | Lệch kép on-policy: tổng `-18.9%` đến `-48.8%`, `mid/late` lệch `14×–879×` |

### Bốn phương trình mở & ứng viên toán học khởi đầu cho Gen 5

1. **Tổng quát hóa đa bước của `Theorem 4` (`Multi-Step Telescoping Identity`):**
   $$q_y - p_y = \sum_{t=0}^{T-1}\mathbb{E}_{\mathbb{Q}}\!\Big[d_t(H_t)\big(K_y^{+,P}(H_t) - K_y^{-,P}(H_t)\big)\Big], \qquad D_{\mathrm{KL}}(\mathbb{Q}\Vert\mathbb{P}) = \sum_{t=0}^{T-1}\mathbb{E}_{\mathbb{Q}}\!\big[D_{\mathrm{KL}}(Q_t(\cdot\mid H_t)\Vert P_t(\cdot\mid H_t))\big].$$
   Đặt trần KL **theo từng pha** (`early`, `mid`, `late`) và đối chứng `Q_ctrl` cũng phải khớp theo từng pha trên quỹ đạo tự sinh.

2. **Tín hiệu rẽ nhánh đơn điệu chống nhiễu đuôi (`s_mono`) — khắc phục phạt $n^{-1/2}$ của $g_j$:**
   $$s_{\mathrm{mono}}(i) = b_i\,\ell_i^2\left(1 - \frac{x_1}{\ell_i}\right)\frac{2 x_2}{x_1 + x_2}, \qquad x_1 \ge x_2 \text{ là hai xác suất LEX lớn nhất}.$$
   Bảng đối chiếu giải tích đã kiểm chứng bằng Python (20/12/2026):

| Phân phối LEX trước biên | $\ell_i$ | `Gini` (`M3`) | `g` (`RCD v2`) | **`s_mono` (đề xuất)** | Đánh giá |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Chỉ có `"The"` (`1.0`) | `1.00` | `0.0000` | `0.00000` | **`0.00000`** | Im lặng tuyệt đối khi không có nhánh thứ 2 |
| 2 LEX (`0.5, 0.5`) | `1.00` | `0.5000` | `1.00000` | **`0.50000`** | Cân bằng tốt |
| 4 thành phố (`0.25 × 4`) | `1.00` | `0.7500` | `0.61237` | **`0.75000`** | **Tăng** khi mở rộng từ 2 → 4 nhánh |
| 100 LEX đồng xác suất (`0.01 × 100`) | `1.00` | `0.9900` | `0.02814` (sập!) | **`0.99000`** | **Không bị phạt $n^{-1/2}$!** |
| Nhiễu đuôi (`0.7 + 30×0.01`) | `1.00` | `0.5070` (bị lừa!) | `0.15359` | **`0.00845`** | **Dập nhiễu đuôi mạnh gấp `18×` so với `g`!** |
| 2 LEX `0.1` + `STOP 0.8` | `0.20` | `0.1000` | `0.04000` | **`0.02000`** | Tự suy giảm theo $\ell_i^2$ trước STOP |
| 1 chính + 1 phụ mạnh (`0.7, 0.3`) | `1.00` | `0.4200` | `0.84000` | **`0.18000`** | Phạt nhẹ phương án phụ lệch `7:3` |

   *Giới hạn trung thực:* Như mọi hàm chỉ nhìn phân phối đơn slot, `s_mono` **vẫn không phân biệt được** hai alias đồng nghĩa, hai token sai ngang nhau, hay phân phối đồng đều trên toàn từ vựng rác. Cần kiểm chứng riêng trên F2 fork và sàng lọc slot khung mở đầu.

3. **Nhiệt độ bất biến quy mô (`Scale-Free / ESS-Calibrated τ_t`):** Trên `F3`, `Q_ctrl` (`by_family`) tối ưu khác hẳn giữa hai mô hình — **Dream (`~25%` content) chọn `τ' = 0.11875, λ' = 13.75`**, trong khi **LLaDA (`~2%` content) chọn `τ' = 0.195, λ' = 28.0`**! Một hằng số `τ = 0.15` cố định do đó quá nóng trên Dream và quá lạnh trên LLaDA. Gen 5 nên giải `τ_t` tự động theo `ESS` mục tiêu (thuần GPU 1D bisection, `O(M)` không sync) kết hợp rủi ro biên $\lambda$ độc lập với $D_t$.

4. **Cam kết song song chống Chimera (`1-bit Adjacency DP E[j,b,z]`):** Đánh thẳng vào lỗi `'Carl Owens'` (`Theorem 2` Total Correlation) bằng cách phạt việc chọn đồng thời 2 slot từ vựng bất định liền kề trong cùng bước $S_t$, sử dụng trạng thái nhớ 1-bit `z ∈ {0, 1}` chính xác trong **`O(kM)`** (đã xác nhận khả thi trong [RCD_METHOD_SPEC.md](RCD_METHOD_SPEC.md#L172)).

---

## 5. Phụ Lục — Kết Quả Chạy Trực Tiếp 3 Bộ Kiểm Toán & Biên Bản Hiệu Đính (`v2.0`)

### A. Kết quả chạy lại 3 script kiểm toán toán học (20/12/2026, `exit code = 0`)
1. **[check_sw_vcd_audit.py](check_sw_vcd_audit.py):** Replay `64.30×/11.39×/3.74×`, `34.00×/8.21×/2.66×`, `46.60×/4.40×/7.52×`, `87.19×/19.56×/2.23×`; Bellman `Shannon 396 max err = 1.066e-14`, `Gini 396 max err = 1.954e-14`; CovQA Stage II-C (`1,120` cặp): Dream `M3−Det = +8.13 pp`, `M3−PL15 = -0.36 pp`; LLaDA `M3−Det = +4.20 pp`, `M3−PL15 = +1.96 pp`.
2. **[check_rcd_audit.py](check_rcd_audit.py):** `1,080` DP configs, `15,060` subsets, `144` binding: `max_prob_err = 3.220e-15`, `max_constr_viol = 3.442e-15`, `bracket_viol = 0`; `400` states (`9` Schur): `0` bound violations, `SchurDeriv = 1.627e-11`; singularity `prop q=0.0500 (KL=0.2967)` vs `sq q=0.0010 (KL=0.002046)`.
3. **[check_rcd_v2_audit.py](check_rcd_v2_audit.py):** Signals `table_err = 7.216e-16`, `prop3_viol = 0`, `noise_viol = 8.674e-19`, `three_draw_tail = 0.59988`; DP `33` configs / `456` subsets (`dp_err = 3.553e-15`); `"The" + 4 cities` (`pi1=0.006693 → q1=0.206693, KL=0.530638, V=0.056145, gap=2.391e-13`); SLSQP `40/40` (`max_gap = 5.180e-09, primal_viol = 3.331e-16, cuda_diff = 3.331e-16`); `8/8` edge cases; Theorem 4 & Prop. 5 tree (`kl_err = 4.441e-16, outcome_err = 8.327e-17, prop5_viol = 0`).

### B. Biên bản kiểm toán & nâng cấp (`v1.0 → v2.0`)
- Bổ sung **chứng minh đầy đủ** ngưỡng bão hòa `85.404224%` ($T=0.6$, `top-p=0.95`).
- Bổ sung **bảng `active_binding_rates` 4 ô F0**, phát hiện **`145` lệnh đồng bộ host-device** trong `src/rcd_v2_sampler.py`, **vật lý hai chế độ / nghịch đảo pha**, định lượng **trôi conditioning `Prop. 3.1`**, **đột biến che `53/55` token pha `late`**, và **lỗi kép on-policy `Q_ctrl` (`14×–879×`)**.
- Bổ sung **phân tích lực thống kê `A3` (`n ≥ 78 / 159`)** và **2 cơ chế lỗi thật** (`'Carl Owens'` chimera & `'M'/'Van'` sub-word truncation) từ `predictions.jsonl`.
- Bổ sung **4 phương trình mở cho Gen 5**, bao gồm kiểm chứng số học của **`s_mono`** (`100×0.01 → 0.990`, `0.7+30×0.01 → 0.00845`).
- Khắc phục hoàn toàn việc thiếu Dream trong trích dẫn F2 fork (đồng bộ với Báo cáo `11` §3).
