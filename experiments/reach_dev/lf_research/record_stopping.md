# Vòng 12 · Chỉ tăng xác suất can thiệp khi bằng chứng mạnh lên

[Giả thuyết và cấu hình](../leftloop/targets12_design.json) · [Quy tắc trực tuyến](../leftloop/record_action.py) · [Bộ tính xác suất](../leftloop/record.py) · [Kiểm tra](../leftloop/record_check.py) · [Kỳ vọng có điều kiện](../leftloop/position_expectation.py)

## Động cơ và thí nghiệm bác bỏ

Trong tám nhánh ép đổi trên seed 404, t=6 và 7 có ít lượt đúng bị mất nhất. Các phép ép đổi vẫn làm giảm accuracy. Một vấn đề với sàn cố định là một phân phối gần như đứng yên vẫn tạo thêm xác suất đổi ở từng bước. Nếu mỗi bước áp xác suất q, sau n lần có thể đổi, xác suất đổi ít nhất một lần là 1−(1−q)^n trước khi áp ngân sách. Điều này gộp thời gian chờ với độ mạnh của tín hiệu.

Vòng 12 dùng xác suất tích lũy chỉ tăng khi tín hiệu vượt mức tốt nhất trước đó. Với cùng chỉ số số lần thử ảo r=2, so trực tiếp với đối chứng áp lại xác suất từng bước có cùng ngân sách. Tách ba cách đo bằng chứng qua 1, 2 và 4 dự báo liên tiếp. Mốc bắt đầu 3, 6, 7 đánh số từ 0, ngừng sau bước 7. Ở mốc 7 chỉ có một cơ hội nên hai quy tắc đồng nhất. Dùng r=1,2,4 và ngân sách B=0,90. 27 bản chính, 6 đối chứng. K sinh vẫn bằng 8. Các phép thử dùng chung 30 câu DEV đã xem. Không coi thứ tự tốt nhất trong bảng là kiểm định xác nhận.

## Cận dưới cho khối lượng chung

Chỉ áp dụng khi vị trí 0 còn trống, chưa thuộc cặp Det, chưa đổi lần nào. Vị trí 0 khi ấy chưa bao giờ được ghi vì decoder chỉ bỏ mask. Gọi p_i là phân phối token sau nucleus ở vị trí này, S_t là 31 token sau khi bỏ token lexical cao nhất trong 32 token lexical đứng đầu tại t. Các mục ngoài lexical có xác suất đánh dấu bằng 0. Với w dự báo, lượng tín hiệu muốn đo là

$$M_t=\sum_{v\in S_t}\min_{i=t-w+1}^t p_i(v).$$

Với w=1, lấy đúng khối lượng hiện tại. Với w≥2, từ dữ liệu lưu được có thể dùng

$$a_t=\left[\sum_{v\in S_t}\min(p_t(v),p_{t-1}(v))-
\sum_{i=t-w+2}^{t-1}\operatorname{TV}(p_i,p_{i-1})\right]_+\le M_t.$$

Thêm dự báo cũ p_{i−1} vào phép lấy min làm giảm từng thành phần nhiều nhất bằng phần dương của p_i(v)−p_{i−1}(v). Tổng phần dương trên toàn từ vựng bằng TV. Cộng dồn cho ra cận, không cần giả định các dự báo độc lập. Nếu cận bằng 0 thì có thể vẫn còn khối lượng chung. Cận chỉ nói về cùng token tại cùng vị trí. Sai lệch mô hình, nhóm trả lời, alias và tính đúng của phần tiếp diễn chưa được khống chế.

## Xác suất dừng

Đặt q_t=B[1−(1−a_t)^r] khi đủ điều kiện và bằng 0 ở các bước khác. Biểu thức trong ngoặc bằng cơ hội có ít nhất một lần đánh dấu trong r lần thử Bernoulli độc lập với xác suất a_t, không cần lấy thêm mẫu từ LLaDA. Đặt C_{−1}=0, C_t=max(C_{t−1},q_t). Xác suất đổi tại bước t khi chưa đổi là

$$z_t=\frac{C_t-C_{t-1}}{1-C_{t-1}}.$$

Trên một đường Det đã cố định nhiễu token, tích các xác suất sống sót đến hết t rút gọn thành 1−C_t. Khối xác suất đổi lần đầu tại t chính xác là C_t−C_{t−1}. Tín hiệu không tăng thì không có thêm xác suất đổi. Chặn trên B đúng theo từng đường. Trong các dãy không giảm bao phủ mọi q_i đến t, C_t nhỏ nhất theo từng thành phần. Đây là tính tối thiểu của một hàm phân phối tích lũy thỏa ràng buộc đã chọn. Nó không hàm ý tối ưu accuracy hay Recall. Khi đổi, giữ vị trí chắc nhất của Det, đổi vị trí thứ hai thành vị trí 0 rồi tiếp tục theo Det. Không thay đổi luật token, số NFE, số lượt hay chia sẻ thông tin giữa lượt.

## Tích phân chính xác theo ngẫu nhiên chọn vị trí

Phép tính chỉ chạy sau sinh. Giữ cố định tám luồng nhiễu token và kết quả của đối chứng EGI, TLC10. Mỗi lượt j có phân phối trên chín nhánh gồm không đổi và tám lần đổi có thể. Cộng xác suất các nhánh có cùng nhóm g để được p_{jg}, đặt h_j bằng tổng xác suất có hit. Khi ngẫu nhiên chọn vị trí độc lập giữa các lượt,

$$E[Acc]=\frac{1}{8}\sum_j h_j,\qquad
E[G]=\sum_g\left(1-\prod_j(1-p_{jg})\right).$$

Recall theo câu bằng G chia số nhóm chuẩn. Equal-hit cần xét số hit H ngẫu nhiên. Với từng nhóm g, dùng đa thức

$$P_g(x,y)=\prod_{j=1}^{8}\left[(1-h_j)+h_j x+(h_j-p_{jg})xy\right].$$

Hệ số x^k y^m là kỳ vọng của số tập con m hit tránh g nhân chỉ báo H=k. Ba trường hợp lần lượt là trượt, hit không được chọn, hit được chọn và khác g. Hệ số x^k y^0 bằng Pr(H=k). Khi EGI có h_E hit, m=min(k,h_E), kỳ vọng chênh lệch equal-hit là

$$\sum_{k=0}^{8}\left[\Pr(H=k)(|\mathcal G|-U_E(m))-\sum_{g\in\mathcal G}
\frac{[x^k y^m]P_g}{\binom{k}{m}}\right].$$

Ở đây tập G gồm các nhóm có thể xuất hiện ở phía ứng viên, U_E là rarefaction của EGI. Khi m=0, đóng góp bằng 0. Dùng quy hoạch động nhân từng nhân tử và kiểm tra bằng liệt kê hết các nhánh trên các bài toán nhỏ, sau đó đặt trọng số một điểm cho nhánh thật để so với chỉ số đã chấm. Phép tính loại bỏ phương sai do chọn vị trí của ứng viên khi cố định các biến còn lại. Nhiễu token, nhiễu đối chứng và lựa chọn prompt vẫn còn. Không thay đổi điều kiện A3 và không cộng thêm seed từ các nhánh.

## Kết quả sàng lọc 404

[33 cấu hình](../colab_runs/leftruns/analysis/targets12/review.csv) · [Đối chứng](../colab_runs/leftruns/analysis/targets12/partners.csv) · [Kỳ vọng](../colab_runs/leftruns/analysis/targets12/conditional.csv) · [Kiểm tra cận](record_checks.json) · [Kiểm tra đa thức](../colab_runs/leftruns/analysis/targets12/conditional.json)

Có 6 bản cao hơn cả hai bản partner về cả ba trung bình, 2 đạt A3 và 1 đạt cả ba tiêu chí. RecT7W2K1 can thiệp 90/240 lượt. Accuracy 70,833%, Recall 8,633%, L −2,917 điểm, ΔEH EGI +0,034 và ΔR TLC10 +0,526 điểm. So RCD-05 tăng 0,833 điểm accuracy, 1,062 điểm Recall và 0,177 nhóm EH. So v2 tăng 2,50 điểm, 1,502 điểm và 0,333 nhóm. Tuy nhiên chỉ có một thời điểm đủ điều kiện nên đây không phải bằng chứng ủng hộ tính năng ghi nhận cực đại qua thời gian. Khi bỏ từng câu, ΔEH thấp nhất −0,042. Khi tích phân theo ngẫu nhiên vị trí, accuracy còn 70,464%, ΔR +0,174 và ΔEH đổi dấu thành −0,015. Giữ bản này làm đối chứng đơn ở vòng xác nhận theo cổng đã khóa.

73.728 trường hợp kiểm tra bất đẳng thức, 7.920 quyết định đối chiếu bằng cách tính vô hướng. Sai số CDF lớn nhất 5,55×10⁻¹⁷. So sánh kỳ vọng với 72 bài toán liệt kê và đối chiếu kết quả đã chấm trên 990 cặp cấu hình × câu, sai số tổng hợp tối đa 1,42×10⁻¹⁴. Trong 33 bản, 10 có cả EH và Recall dương theo lần rút đã lưu, 15 có cả hai kỳ vọng dương, chỉ 9 thuộc cả hai tập.
