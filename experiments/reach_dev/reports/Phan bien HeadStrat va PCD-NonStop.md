# Từ HeadStrat đến PCD-NonStop

## Phản biện phương pháp giữa Codex và Claude Sonnet

Trao đổi bằng Claude CLI, Sonnet mức Trung bình, có một lượt dùng ngữ cảnh phiên Research trong Diffusion_collapse. Những lượt khác dùng tóm tắt để giảm chi phí ngữ cảnh. Claude chỉ tham gia phản biện bằng văn bản. Các con số ở phần này được chấm lại trên Modal CPU từ dữ liệu lưu sẵn. Không dùng chúng để chỉnh sáu biến thể đã khóa.

### Những lập luận cần loại bỏ

1. **Gini cao và confidence gần Det.** Thay vị trí có confidence thấp hơn trong hai vị trí của Det bằng vị trí có nhiều nhánh là đề xuất ban đầu. Cận mất confidence của vị trí đó không cho cận accuracy của đáp án cuối. Khi hai vị trí của Det gần như chắc chắn là STOP, ngưỡng tương đối theo confidence còn có thể loại gần hết nội dung cần khám phá.
2. **Giới hạn xác suất thay đổi quỹ đạo ở 3%.** Nếu trước lần phân kỳ đầu có một ngân sách khối lượng $x_t$ trên đường Det với $C_t=\sum_{s<t} x_s$ và $C_t+x_t\le\tau$, dùng xác suất có điều kiện $x_t/(1-C_t)$ rồi dừng sau lần thay đầu. Theo quy nạp, xác suất còn khớp với đường Det đến trước bước $t$ bằng $1-C_t$ khi cố định nhiễu token gốc và dùng đồng xu riêng. Xác suất phân kỳ không quá $\tau$, nên $|\Delta\mathbb E[\mathrm{Acc}]|\le\tau$. Không đảm bảo CI thực nghiệm. Với hazard $h_t$ thay cho khối lượng, dùng đồng xu độc lập ở từng bước hoặc một số đều so với CDF $1-\prod_{s\le t}(1-h_s)$. So cùng một số đều trực tiếp với từng $h_t$ sẽ cho luật khác.
3. **Cái giá của giới hạn trên.** Giữ đối thủ EGI cố định, thay một lượt trong 8 lượt ứng viên làm chênh equal-hit thay đổi tối đa 1. Nếu số hit giữ nguyên thì ghép cùng tập con. Nếu một hit được thêm hoặc mất mà $m$ không đổi, ghép bằng hoán vị đều của hit rồi xóa hit mới để thu luật cũ. Nếu $m$ đổi, ứng viên dùng toàn bộ hit còn kỳ vọng của đối thủ đổi từ 0 đến 1 nhóm theo cùng chiều. Bởi bất đẳng thức tam giác, cải thiện kỳ vọng so với Det không quá $K\tau=0,24$ nhóm/câu khi $\tau=0,03$. Seed 404 từng ghi nhận Det kém EGI 0,381. Cận kỳ vọng không phủ định mọi kết quả của một seed, nhưng ngân sách này quá hẹp nếu khoảng cách thật tương tự.
4. **Giữ các lượt độc lập.** Với luật biên của toàn đáp án cố định, $K$ lượt iid cho kỳ vọng số nhóm đúng $\sum_g[1-(1-p_g)^K]$. Phân tầng thay đổi luật chung giữa các lượt. Muốn thay đổi kỳ vọng khi giữ iid, phải thay đổi xác suất của ít nhất một nhóm đúng. Điều này có thể xảy ra khi tăng tổng xác suất đúng, giảm tập trung ở tổng xác suất cố định, hoặc cả hai. Không thể suy từ Gini token sang phân phối nhóm đúng nếu thiếu giả định nối chúng.

### Một cơ chế có thể kiểm tra trên các đường đã sinh

Gọi $m_v$ là khối lượng LEX, $M=\sum_v m_v\le1$. Gộp phần còn lại vào trạng thái rỗng. Đặt

$$
F(m)=\sum_v[1-(1-m_v)^8]-[1-(1-M)^8].
$$

Với $D$ là số loại LEX khác nhau trong tám lần rút iid từ luật trên, $F=\mathbb E[(D-1)_+]$ vì $\Pr(D\ge1)=1-(1-M)^8$. Đạo hàm theo từng tọa độ là $8[(1-m_v)^7-(1-M)^7]\ge0$. Do đó $F$ trên phần giao $m_v=\min(p_t(v),p_{t-1}(v))$ là cận dưới cho cả hai điểm riêng. Tất cả kết quả này chỉ dành cho loại token trong phân phối đóng băng.

[Script sàng lọc](../../../scripts/screen_durable_head.py) · [Kết quả](../../../results/headstrat_audit/support.json). Dùng top 32 token LEX của đường Det cùng các lần ép mở đã lưu ở DEV seed 404. Xét vị trí đầu L = 0 khi chưa ghi nội dung, L và R = 1 đều còn MASK và cả hai đều ngoài tập Det. Xét $t=1,\ldots,30$ tính từ 0. Có 7.112 cơ hội trên 240 lượt. Thay vị trí thứ hai bằng L một lần với hazard $F/7$. Sau lần này dùng lịch Det. Không dùng STOP của slot thứ hai hay logits sau lần mở vì kho không lưu đủ các đại lượng đó.

Tích phân theo thời điểm mở đầu tiên, không chọn kết quả tốt nhất theo nhãn. Với mỗi lượt, gán trọng số $h_t\prod_{s<t}(1-h_s)$ cho đáp án của nhánh ép mở ở bước $t$, phần chưa mở cho đường Det. Với mỗi nhóm $g$, quy hoạch động theo tổng hit $H$ và số hit của nhóm $n_g$ qua 8 lượt độc lập. Tích phân $1-\binom{H-n_g}m/\binom Hm$ với $m=\min(H,H_{\rm EGI})$. Cũng tích phân điểm EGI theo cùng $m$. Đây là kỳ vọng chính xác theo đồng xu mở **trên nhiễu token và các quỹ đạo đã lưu**, không phải kết quả chạy GPU mới.

| Luật sàng lọc | Lượt mở kỳ vọng / 240 | t trung bình | Acc (%) | Recall (%) | ΔEH với EGI | ΔRecall với TLC10 (điểm %) |
|---|---:|---:|---:|---:|---:|---:|
| Det | 0 | — | 70,833 | 6,335 | −0,3810 | −1,772 |
| Giao hai bước | 221,62 | 4,55 | 67,805 | 8,576 | +0,0804 | +0,469 |
| Phân phối hiện tại | 222,87 | 4,36 | 67,834 | 8,612 | +0,0840 | +0,505 |
| Hazard hằng khớp số lần mở của bản giao | 221,62 | 9,58 | 68,758 | 8,431 | +0,0364 | +0,324 |
| Chỉ dùng thời điểm, khớp bản giao | 222,46 | 4,64 | 68,183 | 8,510 | +0,0685 | +0,403 |
| Chỉ dùng thời điểm, khớp bản hiện tại | 223,76 | 4,46 | 68,176 | 8,529 | +0,0721 | +0,422 |

**Tách thời điểm và nội dung.** Khi đánh giá câu $i$, ước lượng hazard riêng cho từng $t$ bằng $\sum S_t h_t / \sum S_t$ từ những lượt hợp lệ ở 29 câu còn lại với $S_t$ là xác suất chưa mở. Nếu không có hỗ trợ, đặt 0. Câu đang chấm không đóng góp cho đường hazard đối chứng. Đối chứng chỉ đọc bước và tính hợp lệ của hành động, không dùng nhãn hay thời điểm tương lai của chính câu. Đường thời điểm khớp gần đúng vì tập cơ hội thay đổi giữa các câu.

- Dùng phần giao hai bước so với phân phối hiện tại giảm 0,036 điểm Recall và 0,0037 nhóm/câu về ΔEH với EGI. Chưa thấy lợi ích riêng của độ bền.
- So với đối chứng khớp theo thời điểm, bản hiện tại thêm 0,083 điểm Recall [−0,208, +0,466], mất 0,343 điểm Acc [−1,104, +0,361]. Chênh hai ΔEH với EGI là +0,0119 [−0,0140, +0,0408]. Đây là hiệu số hai phép so với EGI, không phải EH trực tiếp giữa hai luật. CI mô tả bootstrap theo câu, không huấn luyện lại đường hazard mỗi lần. Chưa đủ bằng chứng rằng chọn theo nội dung hơn chọn theo thời điểm.
- Cận dưới ΔAcc với Det là −7,571 điểm ở bản giao và −7,467 điểm ở bản hiện tại. Cả hai trượt A3 dù vượt hai mốc còn lại theo điểm. Không có lý do nới ngưỡng sau khi xem kết quả.

### Có thể chỉ sửa phần sau tên không?

Ở bản hiện tại, số hit cứu/mất kỳ vọng là 9,20/16,40. Trong 16,40 hit mất, chỉ 0,30 giữ nguyên token đầu như đáp án đúng của Det. Có 15,79 lượt mất hit còn cơ hội tác động lên R trong bước tiếp, nhưng chỉ 0,19 có token đầu từng xuất hiện trong một đáp án đúng của cùng câu trong kho đã xét. Nếu sửa được mọi lượt sai đủ điều kiện có token đầu từng trúng, không gây lỗi mới, cận dưới ΔAcc vẫn là −7,187 điểm. Nhãn ở phép thử này chỉ dùng hậu nghiệm.

Đây là kiểm tra độ nhạy giới hạn ở hỗ trợ quan sát được. Tên chưa gặp, bí danh và luật chấm khớp chuỗi con có thể thay đổi kết quả. Một token đầu chưa từng trúng trong kho không đồng nghĩa không thể hoàn thành đúng. Hai ví dụ cắt tên của NonStop ở seed 101 không thể giải thích phần lớn lỗi mở đầu trong kho 404.

### Luật đề xuất sau phản biện và kết quả kiểm tra

Chốt một luật mở token đầu dựa trên **hai cặp trùng token nhưng khác nhau giữa hai cặp**. Giữ Det làm lịch tham chiếu. Ở những bước có cơ hội như trên, dùng phân phối LEX hiện tại tại L chưa chuẩn hóa lại. Tính

$$
B(p)=\sum_{v\ne w}p_v^2p_w^2
=\left(\sum_v p_v^2\right)^2-\sum_v p_v^4.
$$

Đây là xác suất bốn mẫu giả định độc lập có dạng $v,v,w,w$ với hai token LEX khác nhau. Tính trực tiếp từ một phân phối của lượt hiện tại, không lấy bốn mẫu thật. Dùng $B$ làm hazard bằng đồng xu riêng ở mỗi bước đủ điều kiện, thay vị trí thứ hai của Det bằng L nhiều nhất một lần và giữ nguyên luật token. Mọi lượt dùng cùng chính sách. Không dùng đề xuất ưu tiên riêng một trong tám lượt, vì cách đó làm các lượt khác luật và nhầm số lượt với hai vị trí ghi trong một bước.

**Cận sắc.** Gọi $M$ là tổng khối lượng LEX đang xét. Nếu có ít nhất ba khối lượng dương, gộp hai khối nhỏ nhất $a,b$ làm $B$ tăng một lượng $2ab(2\sum_{\text{còn lại}}p_v^2-ab)>0$ vì còn ít nhất một khối lớn bằng hoặc hơn cả hai. Với hai khối, $B=2a^2b^2\le M^4/8$. Vậy $B\le1/8$, đạt khi toàn bộ khối lượng nằm đều ở hai token. Trên phân phối đều $n$ token, $B=(n-1)/n^3$. Điểm này thấp khi chỉ có một đỉnh hoặc khi khối lượng dàn quá mỏng. Hai token sai chia xác suất 50/50 cũng tối đa hóa điểm. Không có định lý nào ở đây cho accuracy.

[Thử cố định trên kho seed 404](../../../results/headstrat_audit/pairs.json), dùng cùng điều kiện cơ hội và top 32 như trên. Bỏ token ngoài top 32 chỉ làm giảm $B$. Dùng đối chứng chỉ theo thời điểm học từ 29 câu còn lại. Hoán vị hazard giữa các bước trong cùng lượt có thể làm đổi xác suất sống tới từng bước và vi phạm tính nhân quả, nên không dùng cách hoán vị trực tiếp.

| Luật | Lượt mở / 240 | t trung bình | Acc (%) | Recall (%) | ΔEH với EGI | ΔRecall với TLC10 (điểm %) |
|---|---:|---:|---:|---:|---:|---:|
| Hai cặp | 141,50 | 12,21 | 70,188 | 8,056 | −0,0522 | −0,051 |
| Chỉ dùng thời điểm | 141,92 | 12,26 | 69,716 | 8,090 | −0,0691 | −0,016 |

Cận dưới ΔAcc của luật hai cặp là −3,164 điểm, trượt 0,164 điểm so với khóa. So với lịch đối chứng, ΔAcc +0,472 điểm [−0,227, +1,274], ΔRecall −0,035 điểm [−0,363, +0,264], hiệu số ΔEH với EGI +0,0168 [−0,0355, +0,0701]. Cả ba CI chứa 0. Cận 1/8 ở mỗi bước vẫn cho phép xác suất mở tích lũy lớn, thực tế khoảng 59% lượt.

**Quyết định.** Chưa mở GPU riêng cho luật này. Hai cách điều khiển thời điểm đều có phần lớn lợi ích có thể tái hiện bằng đối chứng chỉ dùng bước. Muốn giữ tín hiệu theo nội dung trong phương pháp chính, cần chứng minh lợi ích gia tăng so với lịch được khớp trên dữ liệu khác. Tránh suy rộng từ seed 404 đã dùng nhiều lần. Sáu nhánh PCD-NonStop được đánh giá riêng theo [kế hoạch ban đầu](<PCD-NonStop - rui ro nhieu buoc va trung token.md>).

