# Rà soát SW-VCD theo bằng chứng Phase II

Bản đọc ngày 15/12/2026 của [algorithms_draft.md](algorithms_draft.md). Các số dòng bên dưới trỏ tới bản 631 dòng, SHA-256 bắt đầu bằng 4b6aa172c180.

**Kết luận.** Giữ Theorem 3 và Bellman DP của Theorem 4. Sửa các phát biểu và chứng minh trước khi đưa vào paper. Chưa đủ cơ sở chọn bộ giá (4, 0.5, 2) hay thay M3. Câu hỏi chính còn mở là liệu thay đổi cách chọn vị trí có tăng số câu trả lời đúng khác nhau ở cùng ngân sách hay chỉ làm tăng lượng token hiển thị. [II-E](../../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md) vẫn khóa M3. Báo cáo này không thay đổi đăng ký thực nghiệm.

## 1. Đối chiếu với dữ liệu

### 1.1. Tính lại Table 4b và A1

Dòng 106 kế thừa tỷ số từ [Table 4b](MANUSCRIPT_V3.4.2_DRAFT.md#L149) sau khi làm tròn tỷ lệ đến 4 chữ số thập phân. Từ số đếm [Dream](../../results/stage1_premethod/matched_state_replay/matched_state_replay_dream.json) và [LLaDA](../../results/stage1_premethod/matched_state_replay/matched_state_replay_llada.json), mỗi hàng có chung mẫu số là số ứng viên content có xác suất không quá 0.3. A/B/C/D lần lượt là số được chọn theo LCR Det, LCR PL20, Strict Det, Strict PL20.

| Mô hình và tập | Mẫu số | A/B/C/D | D/A | C/A | D/B |
|---|---:|---:|---:|---:|---:|
| Dream CovQA | 143028 | 46 / 791 / 524 / 2958 | 64.30× | 11.39× | 3.74× |
| Dream InfChat | 818429 | 227 / 2906 / 1863 / 7717 | 34.00× | 8.21× | 2.66× |
| LLaDA CovQA | 13127 | 5 / 31 / 22 / 233 | 46.60× | 4.40× | 7.52× |
| LLaDA InfChat | 1116196 | 147 / 5746 / 2876 / 12817 | 87.19× | 19.56× | 2.23× |

D/A đổi đồng thời ranking và order. A1 yêu cầu cùng order, nên báo C/A và D/B riêng. Ngay cả hai cột này vẫn đổi ranking từ post-nucleus sang pre-nucleus trong [replay](../../src/matched_state_replay.py#L115). Để tách tác dụng của việc đọc token vừa lấy mẫu, thêm đối chứng cùng phân phối ranking. Các tỷ số trên là số gộp, khác với hiệu trung bình theo prompt trong A1. Với PL20, hiệu trung bình theo prompt lần lượt là +1.682, +0.618, +1.713, +0.619 điểm phần trăm. Không dùng KL histogram ba bin thay cho KL tại từng slot. Với identity-blind, KL tại slot được chọn có xác suất dương bằng 0 theo định lý, dù KL gộp có thể dương. CI chứa 0 là chưa đủ bằng chứng cho chiều dương.

### 1.2. Những gì Phase II thực sự giúp quyết định

| Quan sát | Quyết định cho SW-VCD |
|---|---|
| [II-A](../../results/stage2_phase2a/PHASE2A_REPORT.md#L174) chỉ thu được một fork rủi ro thấp, không có fork LLaDA. Tương quan của entropy content với ΔAcc đảo dấu giữa Dream và LLaDA (+0.685 và −0.470) | Lấy fork từ bước 0, không ép B=L. Chưa xác nhận A2. Dùng entropy làm utility cần kiểm tra riêng, không suy ra entropy là proxy tốt cho độ rộng đáp án. |
| [II-B2](../../results/stage2_phase2b2/PHASE2B2_REPORT.md#L27) cho LLaDA 30 nhóm với native PL15 và 23 với pair PL15 ở cùng seed | Cố định cách ánh xạ RNG sang hành động trong từng cặp ablation. Dùng nhiều seed, tách RNG position/token và ghép theo vị trí tuyệt đối. |
| [II-C](../../results/stage2_phase2c/PHASE2C_REPORT.md#L7) trên seed 101 và 202 cho M3 so với pair PL15 đạt ΔClean +0.0625 và +0.0406. ΔSVP +0.0122 và +0.0146 đều có CI chứa 0 | Tách xác suất có cặp hợp lệ khỏi độ khác nhau khi hợp lệ. Theo [cách tính](../../scripts/analyze_stage1_premethod.py#L100), cần tính tích ở từng prompt rồi trung bình. Không nhân hai trung bình trong bảng. |
| [II-C](../../results/stage2_phase2c/PHASE2C_REPORT.md#L49) cho Joint so với U_add có cùng Clean và chênh SVP tuyệt đối ≤0.0006 ở seed 101 | Ablation chỉ tắt survival của U, vẫn giữ survival của risk theo [mã](../../src/rac_sampler.py#L593). Một seed không đủ kết luận tương đương hay suy ra phần risk không cần survival. |
| M3 so với Det trên CovQA có cận dưới CI ΔAcc −0.0563 và −0.0906 ở hai seed này | Chưa chứng minh không thua kém với margin −0.03. Điểm ước lượng vượt ngưỡng không đủ. Mỗi nhóm narrow và mid chỉ có 3 prompt, 72 lượt lấy mẫu không phải 72 câu độc lập. |
| [II-D](../../results/stage2_phase2d/PHASE2D_REPORT.md) cho EGI SVP cao nhưng mất accuracy, block transfer khác nhau giữa SDAR và LLaDA2.0-mini | Giữ guardrail và kiểm riêng từng kiến trúc. Phân biệt newline, U+200B và lexical. Không suy từ OcclRaw sang chất lượng. |

### 1.3. Phân tích bổ sung trên CovQA

Với mỗi prompt, đặt $a=\sum_g p_g$, $C_2=\sum_g p_g^2$. Xác suất hai draw độc lập đều đúng và rơi vào hai nhóm khác nhau là $a^2-C_2$. Ước lượng không chệch bằng $(n^2-\sum_g n_g^2)/(K(K-1))$, với $n_g$ là số hit nhóm g và $n=\sum_g n_g$. Chỉ dùng các cặp trong cùng prompt và seed. Tính lại bằng matcher của [II-C](../../scripts/analyze_b0_closure.py#L35), 20 prompt val_unseen × 2 seed (101, 202) × 28 cặp.

| Mô hình | Det | pair PL15 | M3 | M3 − pair PL15, điểm % [CI 95%] |
|---|---:|---:|---:|---:|
| Dream | 118/1120 | 213/1120 | 209/1120 | −0.36 [−4.11, +2.95] |
| LLaDA | 128/1120 | 153/1120 | 175/1120 | +1.96 [−0.18, +4.46] |

Ước lượng thăm dò sau khi xem dữ liệu, bootstrap percentile ghép cặp 10.000 lần trên 20 prompt sau khi gộp hai seed trong từng prompt, chưa hiệu chỉnh đa kiểm định. Không coi 1120 cặp là độc lập. LLaDA có 643 → 628 cặp cùng đúng, nhưng 490 → 453 cặp trùng nhóm. Mức tăng cặp đúng khác nhóm đi kèm giảm số cặp cùng đúng. Cần báo cả hai thành phần, Recall@8 và accuracy. Không dùng chẩn đoán mới để thay endpoint đã đăng ký.

## 2. Kiểm toán toán học

### Các công thức giữ được

* Dòng 78–82. Điều kiện đủ bão hòa $19^{0.6}/(1+19^{0.6})=0.85404224$ đúng cho quy tắc cắt nghiêm ngặt đã nêu. Điều kiện cần kiểm tra thực tế là support sau top-p.
* Theorem 1. Bayes và KL đúng trên $\pi_i>0$. Dòng 88 về việc chỉ lấy mẫu trên S sau khi chọn chỉ áp dụng trực tiếp khi identity-blind. LCR phải xét ứng viên trước.
* Theorem 2. Phân rã KL đúng với cùng kernel hành động trên cùng lịch sử, kể cả cách ghi marks. Nếu top-p bỏ token được oracle hỗ trợ, KL có thể vô hạn. Cần nêu điều kiện bao hàm support nếu muốn cận hữu hạn.
* Theorem 3. Luật biên, $L$, tiêu chuẩn zero-loss, chặn union và drift $J$ đúng cho các draw độc lập có điều kiện. $\tilde c_j$ ở mask chưa chọn là dự báo hiện tại. Nó không quan sát nội dung sẽ sinh ở bước sau.
* Theorem 4. Với $i=I[j]$, dùng $f_a=a g_i+c_i^a V_{j+1,b-a}$ với hệ số 1 khi bỏ qua. Từ $\pi_a\propto r_a e^{f_a}$ suy ra $\langle u,f\rangle-KL(u\|r)=V-KL(u\|\pi)$. Nhân với survival rồi cộng triệt tiêu V con. Đúng cho cả đối thủ phụ thuộc lịch sử. Ở nhánh survival bằng 0 có nhiều cách hoàn thành tối ưu. Phép chiếu đúng trên đoạn mixture quy định, không phải tối ưu trên mọi Q.
* Prop. 4.1 cho $\kappa=0.364771$ ở ví dụ đã nêu. Prop. 4.2 đúng với trạng thái, reference và các giá khác cố định. Không có kết luận đơn điệu về chất lượng rollout. Appendix B xử lý đúng nhánh $c_i=0$.
* Cor. 4.1 đúng cho TV trên đường đi khi MASK không bao giờ được sinh lại, lịch cố định, và hai policy dùng cùng luật token. Cận tích với $\epsilon_t$ cần ngân sách tất định áp dụng ở mọi lịch sử. Cận advantage cần giả thiết trên mọi trạng thái và hành động được Q ghé với $a_t,b_t\ge0$. Một số fork hữu hạn không cấp chứng nhận này.
* Cor. 4.2. Chứng minh entropy đúng với prefix token bao gồm độ dài. Viết tổng theo thứ tự r từ 1 đến $k_t$, lấy chỉ số slot thứ r từ S đã điều kiện hóa, tránh để tập ngẫu nhiên bên ngoài kỳ vọng ở dòng 539. Trên sự kiện còn hiển thị, posterior là điểm và đóng góp KL bằng $-\log p_i(X_i)\ge d_i$. Đây là cận dưới, không có bảo đảm rằng tăng cận làm tăng entropy thực hay Recall@8.

### Lỗi cần sửa trong bản thảo

| Dòng | Lỗi và phép sửa |
|---|---|
| 173 | Khi chọn {1,2} nếu hai bit đầu bằng nhau, ngược lại {1,3}, xác suất hai bit được chọn bằng nhau là $1/2+(1/2)(1/2)=3/4$. Với điều kiện S={1,2}, xác suất là 1. Cả hai cách đều đủ bác bỏ bảo toàn joint. |
| 179, 196 | Nếu lấy mẫu joint oracle thì bảo toàn P không đòi factorization. Điều kiện iff áp dụng cho việc kernel tích các marginal oracle trùng joint tại từng history/action có xác suất dương. Với $X_1=X_2$ và $X_3$ độc lập, lịch {1,2} trước có KL oracle→decoder $\log 2$, lịch {1,3} trước có KL 0 do sau đó lấy $X_2\mid X_1$. Thay “identical” bằng “different”. |
| 226–230 | Hai slot cho gap chính xác $e_1 e_2\Lambda_2$. Cận cuối dùng $\Lambda_{\max}$ có thể lỏng. Nếu $e_1=e_2=1/2$ và có một token cũ phía sau thì gap 0.25, cận cuối 0.375. |
| 255, 265–279 | $L=0$ không suy ra Short32 pass. Các filler tương đương về J,L tức thời, chưa tương đương về logits tương lai. Gọi đây là giới hạn tập hành động một bước. |
| 316, 563 | Với $\alpha=\lambda=0$, khi $\beta\to\infty$ các nghiệm đồng hạng F vẫn chia xác suất theo tích hệ số $c_i+e_i/E$. Hai slot content giống nhau, k=1, cho (1/2,1/2) ở mọi β. Cần chạy Det riêng hoặc giả thiết nghiệm tối ưu duy nhất. |
| 333 | Ví dụ $x=0.2$ do ràng buộc modal $\Delta_F$. Với TV, trọng số bị chặn bởi $\epsilon/(1-p_0)$. Không suy mức mất 80% cho mọi chứng nhận TV. |
| 390–398 | Khi nhánh không khả thi phải gán xác suất 0 rõ ràng, nhất là b=0. Tính biên mới từ các token vừa lấy mẫu trước khi lọc mark theo $B_{t+1}$. |
| 418, 436 | $O(k_t M_t)$ cho bước có $k_t\ge1$ sau xử lý logits. Tổng thời gian selector $O(L+T+\sum_t k_t M_t)$ nếu bỏ qua bước rỗng. Với k=2 và full canvas, tổng $L^2/2+L$. Bộ nhớ đỉnh $O(L+\max_t k_t M_t)$. Duy trì gap không xóa chi phí DP lặp. |
| 451 | $H-H_\infty>0$ cho mọi luật không đều. Không có thứ tự phổ quát giữa hai luật không đều. Có thể nói ưu tiên một luật không đều hơn luật đều và nêu ví dụ đảo thứ tự, bỏ kết luận phổ quát về heavy tail. |
| 497, 505 | Chỉ chia cho $\gamma_t^C$ khi dương. Khi bằng 0, dùng TV. Phân biệt ký hiệu $d_t$ xác suất đổi cả tập với displacement chuẩn hóa của Phase I. |
| 542 | Bất đẳng thức chỉ báo ≥ a sai theo từng lần lấy mẫu. Dùng $\#\mathrm{groups}\ge\mathbf1\{\mathrm{draw\ 1\ valid}\}$ rồi lấy kỳ vọng. Cận cuối vẫn đúng. |
| 548–555 | Sai giả thiết mọi token cũ nằm trước active block. Xem mục 3. |
| 579–593 | Khả thi không đảm bảo nghiệm đối ngẫu hữu hạn. Với hai hành động, cost 0 và 1, budget 0, R dương, nghiệm đặt toàn bộ khối lượng tại 0 cần multiplier tiến tới vô hạn. Slater không suy ra strict convexity khi hai cost trùng nhau. Công thức đạo hàm theo budget cần tập ràng buộc active ổn định và covariance khả nghịch trên tập đó. DP $O(kM)$ còn đòi cấu trúc phân rã của R và miền khả thi. Cross-difference chỉ bác bỏ tích trọng số theo slot nói chung với λ dương, không chứng minh cận dưới cho mọi thuật toán. |

## 3. Sửa Proposition 5

[Sampler block](../../src/block_order_sampler.py#L117) chạy nhiều vòng trên cùng block và [ghi kết quả](../../src/block_order_sampler.py#L348) sau mỗi vòng. Ví dụ ở bước trước đã ghi token tại $o+2$ có mark $d>0$. Ở bước hiện tại ghi EOS chắc chắn tại $o+1$ khi $B_t>o+2$. Nếu đây là token cũ duy nhất bên phải, $W_{o+1}=d$, $L_{\rm old}=1$. Công thức đặt W bằng 0 bỏ mất toàn bộ phần eviction đó.

Đặt $b_*=\min(B_t,o+b)$. Khi $B_t>o$ và $o\le i<b_*$, dùng

$$
W_i^{(b)}=\sum_{j\in\mathcal O_t,\ i<j<b_*}d_j,\qquad
\Lambda_i^{(b)}=\sum_{i<j<b_*}\tilde c_j.
$$

Chỉ các block trước o mới miễn nhiễm. Với cùng S trong block, J cục bộ bằng J toàn cục vì không có token cũ trong block tương lai. Nếu giả định có dự báo cho các block tương lai thì chênh lệch L đúng bằng $C_{\rm future}(1-\prod_{i\in S,\ i<B_t}c_i)$. Nhưng khi $C_{\rm future}>0$, một slot bão hòa cuối block có thể chuyển từ filler thành active. Khi đó $\Omega$, reference và KL đều có thể đổi. Phát biểu đúng là DP giải chính xác bài toán đã clip, trong đó cả reference và tập hành động được xây lại cục bộ. Không bảo đảm policy giống bản toàn cục. Zero extra NFE và i.i.d. giữ được dưới các giả thiết đã nêu.

## 4. Hướng cải thiện ưu tiên

### 4.1. Tách hiệu ứng của từng thay đổi so với M3

Với $k_t=2$, [M3](../../src/rac_sampler.py#L591) đã dùng đúng tử số $L(S)=e_i\Lambda_i+c_i e_j\Lambda_j$ với $i<j<B$. Đặt $D_t=\sum_{j<B}\tilde c_j$. Hệ số hiệu dụng của M3 là $18/(10^{-6}+D_t)$ khi $D_t>10^{-8}$ và risk bằng 0 ở nhánh còn lại. Thay hệ số này bằng 2 làm mức phạt **nhẹ hơn** khi $D_t$ dưới khoảng 9 và **mạnh hơn** ở phía trên. Ví dụ $D_t=2$ cho 9 → 2, còn $D_t=36$ cho 0.5 → 2. Đây là một thay đổi lớn ở chính chế độ ít nội dung của CovQA. Cần log chênh lệch risk giữa các hành động khả thi vì tăng giá không giúp khi mọi lựa chọn đều có loss như nhau.

Chọn mark ghi một lần $d_j^\psi=\psi(p^C_{t(j),j}(Y_j))$, $0\le\psi(x)\le-\log x$ trên support. Thay đồng bộ

$$
h_i^\psi=c_i\sum_v p_i^C(v)\psi(p_i^C(v)),\qquad
W_i^\psi=\sum_{j\in\mathcal O_t,\ j>i}d_j^\psi,\qquad
J_\psi=\sum_{i\in S,\ i<B}s_i(S)(h_i^\psi-e_i W_i^\psi).
$$

Quy ước h bằng 0 khi $c_i=0$. Chứng minh drift dùng kỳ vọng có điều kiện, vẫn đúng cho mọi mark này. Theo từng quỹ đạo $P_T^\psi\le P_T$, nên $H(X\mid q)\ge E[P_T^\psi]$. DP giữ nguyên cấu trúc.

**Ưu tiên thử $\psi(x)=1-x$.** Từ $\log x\le x-1$, mark này thỏa điều kiện và bị chặn bởi 1. Khi đó $h_i^\psi=c_i(1-\sum_v p_i^C(v)^2)$ đúng bằng [w của M3](../../src/rac_sampler.py#L74). Phần gain trước eviction bằng $k_t U_{\rm joint}$, do M3 lấy trung bình. Hệ số khớp là $3/k_t=1.5$ khi k=2. Bỏ eviction chỉ để tái tạo đối chứng M3, khi đó không còn đẳng thức drift của potential được giữ lại. Gini giới hạn ảnh hưởng của một token hiếm bị ghi sai, nhưng cũng giảm độ nhạy với đuôi phân phối. Cần so với Shannon. Nếu dùng Shannon, đầu ra content_entropy_bits trong code cần nhân $c_i\ln 2$.

Với k=2, dùng cùng phân phối trên các cặp để làm thí nghiệm đối chứng

$$
Q_{\rm pair}(S)\propto Q_{\rm PL15}(S)
\exp\!\left[\tfrac32 J_{\rm Gini}(S)-18 L(S)/(10^{-6}+D_t)\right].
$$

Ở nhánh D rất nhỏ áp dụng cùng quy ước của M3. Đây là M3 cộng eviction, vẫn dùng KL thường, giá và prior cũ. Chi phí liệt kê $O(M^2)$ chấp nhận được để làm đối chứng với lịch hiện tại. Dùng đối chứng này để đo tác dụng của W trước khi chuyển qua reference mới. Không gán mọi cải thiện cho Bellman, vì Bellman là cách giải chính xác một mục tiêu đã thay đổi.

### 4.2. Đo tác động lên mask còn lại

Phản ví dụ với hai mask ở vị trí 0 và 1, k=1. Vị trí 0 chắc chắn sinh token A, vị trí 1 chắc chắn sinh EOS ở bước đầu. Cả hai hành động có $L=J=0$. Giả sử ghi EOS trước khiến vị trí 0 chuyển thành EOS ở bước sau, còn ghi A trước vẫn cho EOS ở 1. Hai đầu ra là rỗng và A. Mô hình có điều kiện không nhất quán như vậy hợp lệ trong lớp decoder đang xét. Dù F cũng ngang nhau, objective một bước không nhận diện được hiệu ứng này. Đây là lý do không thể kết luận từ thứ tự ghi trong bốn mẫu “Serena” rằng đã chứng minh quan hệ nhân quả.

Trên full canvas, có thể tách chính xác biến thiên khối lượng non-stop thành hai phần. Đặt $D_t=|\mathcal O_t|+\sum_{j\in\mathcal M_t,j<B_t}c_{t,j}$ và $D_T=B_T$. Khi giữ nguyên dự báo cũ cho mask còn lại, kỳ vọng phần đóng góp của mỗi vị trí $j<B_t$ sau khi ghi là $s_j(S)\tilde c_j$, kể cả vị trí vừa chọn. Cập nhật dự báo cho mask còn lại cho đẳng thức

$$
E[D_{t+1}-D_t\mid H_t,S]=-L(S)+
E\left[\sum_{j\in\mathcal M_t\setminus S,\ j<B_{t+1}}
(c_{t+1,j}-c_{t,j})\mid H_t,S\right].
$$

Vế thứ hai có cả thay đổi do lịch và do conditioning. Có thể log nó ở forward kế tiếp để chẩn đoán, không dùng logits tương lai khi chọn S. Tách theo khoảng cách tới EOS và trạng thái bão hòa. Đo cả hai hướng ở fork ghép cặp, gồm cả trường hợp $L$ gần bằng nhau. Giảm L không loại trừ số hạng thứ hai âm lớn. Đây là đẳng thức cho khối lượng token, không phải thước đo correctness. Không áp dụng xuyên block khi miền mask thay đổi mà không hiệu chỉnh.

### 4.3. Thiết kế kiểm chứng có thể bác bỏ

1. Trên replay, tái tạo M3 chính xác, thêm eviction Gini, so Gini với Shannon ở cùng prior và mức dịch chuyển policy tương đương. Tách phép đổi chuẩn hóa của L. Đo xác suất chọn ít nhất một slot content, độ dịch chuyển content, gap giữa các L khả thi, chi phí thời gian và tỷ lệ trạng thái không có lựa chọn khác.
2. Tách reference thành các đối chứng trên cùng support khi so KL. Với k=2 có thể liệt kê các cặp để so KL thường và KL survival cùng $R_\beta,J,L,\Omega$. Tắt riêng hệ số near-stop và phép gộp filler. Kiểm thử jitter/tie vì thứ tự filler có thể ảnh hưởng logits sau. Tránh quy kết thay đổi cho một thành phần khi đổi cả prior, support và regularizer.
3. Từ bước 0, ghép cặp hành động có k, F và $L_{\rm old}$ tương đương, báo cả độ lệch J, vị trí, hazard và tỷ lệ có overlap. Cùng continuation và RNG theo (prompt, seed, draw, step, slot). Thử cả hai nhánh trên cùng lịch sử bao gồm W. Kết quả cho biết tác động của đổi hành động. Để gọi là mediation qua L cần thêm giả định loại trừ các đường tác động khác.
4. Chỉ chọn số ít ứng viên sau replay. Giữ Det, pair PL15 và M3 trong rollout. Chốt trước tiêu chí cải thiện so với M3 trên endpoint chính, cùng guardrail cũ. Phân biệt sàng lọc trên prompt đã xem với xác nhận trên prompt mới. Seed 101 và 202 đã tham gia thiết kế SW-VCD qua phân tích hậu nghiệm. Không gọi lại chúng là xác nhận độc lập cho SW-VCD. Không mở test để chọn ứng viên.
5. Báo đồng thời Clean, P(both valid), dissimilarity có điều kiện, SVP, distinct_k_valid, macro Recall@8, accuracy, rarefaction, Short32 và Rep4. Cố định mẫu số, quy tắc khi không có cặp, tiêu chí đánh giá mù và họ kiểm định. Đối chiếu tiêu chí mới trên cả bốn model với phạm vi hai model của guardrail II-E trước khi đăng ký thay đổi.

## 5. Tái lập và giới hạn

Chạy từ thư mục gốc với Python 3 và PyYAML bằng lệnh sau.

~~~sh
python3 docs/v3.4.3_sw_vcd_acl2027/check_sw_vcd_audit.py
~~~

[Mã kiểm tra](check_sw_vcd_audit.py) tính lại số đếm replay và các cặp CovQA trên val_unseen. Phần tổng hợp dùng seed 20261215, M từ 2 đến 7, mọi k từ 0 tới M, 12 cấu hình mỗi cặp M,k cho mỗi loại mark. Liệt kê tập canonical và outcome stop/hai token content ở các vị trí active đã chọn, tính trực tiếp J, L, log partition, tổng xác suất và đẳng thức gap cho nghiệm Bellman và một law ngẫu nhiên. Sai số tuyệt đối lớn nhất là $1.07\times10^{-14}$ với 396 cấu hình Shannon và $1.95\times10^{-14}$ với 396 cấu hình Gini. Đây là bộ kiểm tra đại số độc lập với các tín hiệu đầu vào tổng hợp, không tái hiện nguyên bộ Appendix C. Chưa chạy SW-VCD trên model, chưa kiểm toán toàn bộ prediction, chưa xác minh tính mới so với tài liệu bên ngoài hay chứng nhận ARA. Không dùng dữ liệu test.
