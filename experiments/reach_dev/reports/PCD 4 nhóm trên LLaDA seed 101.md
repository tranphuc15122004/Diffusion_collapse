# PCD bốn nhóm trên LLaDA, seed 101

**Vòng hai · seed 101.** Cả ba job L4 đã hoàn tất. PCD-Wait giữ 164 hit như partner, PCD-NonStop có 163. Cả hai đạt Recall@8 8,661%, tăng 0,389 điểm phần trăm so với partner nhưng còn thiếu 0,019 điểm so với TLC10. [Mục 5](#5-vòng-tiếp-theo-trên-cùng-seed-101) trình bày công thức. [Mục 6](#6-kết-quả-vòng-hai) trình bày kết quả và quyết định về ngân sách.

**Vòng một · kết quả lịch sử ở mục 1–4.** Cả hai bản PCD cho cùng 240 chuỗi token. Thêm nhánh 01 → 00 đã chuyển xác suất theo đúng thiết kế nhưng chưa tạo thêm đáp án. PCD bốn nhóm chưa đạt A3, chưa vượt EGI về equal-hit và chưa vượt TLC10 về Recall@8. Chưa đủ bằng chứng để kết luận hiệu ứng tổng thể bằng 0.

## Dữ liệu và cách chấm

Ba job Modal hoàn tất, mỗi job 30 câu CoverageQA DEV × 8 lượt × 32 bước. LLaDA-8B-Instruct revision `08b83a6feb34df1a6011b80c3c00c7563e963b07`, 64 vị trí, 2 vị trí mỗi bước, BF16, nhiệt độ 0,6, nucleus 0,95, xếp hạng trước nucleus. Hai job sinh dùng cùng model, NVIDIA L4, Torch 2.6.0+cu124, seed theo câu, prompt và tham số. Bản partner dùng `conditional_qz` theo commit `d04754c`, bản bốn nhóm dùng `four_group` trên cùng mã tích hợp. Cả hai dùng β = 4, δ = 0,02, sàn η = 0,05 từ bước t = 2, cửa sổ 5–8 bước. Job replay ép token và lịch LFstart2 gốc rồi tính lại logits trên L4.

- [Partner](https://modal.com/apps/modal-account-1/main/ap-418ZlFWAvS8kzQiB5LGZOb) · [Bốn nhóm](https://modal.com/apps/modal-account-3/main/ap-c8y7sW14tJ5k2MQc3EsdO0) · [Replay](https://modal.com/apps/modal-account-2/main/ap-3ABGuQ45HZPG5FJ4sAhdGq)
- [Dữ liệu đã tải](../../../results/modal_pcd101/) · [Mã sinh](../../../scripts/modal_pcd_dev.py) · [Mã kiểm tra CPU](../../../scripts/audit_modal_pcd101.py) · [Kết quả chi tiết](../../../results/modal_pcd101/paired_audit.json)
- [Bảng so sánh](../../../results/modal_pcd101/comparison.csv) · [Từng câu](../../../results/modal_pcd101/prompt_pairs.csv) · [Mọi bước có w dương](../../../results/modal_pcd101/positive_events.csv) · [Replay theo lượt](../../../results/modal_pcd101/replay/draws.csv)

Chấm lại cả 12 phương án từ văn bản bằng cùng hàm match_coverageqa_group. Đã đối chiếu ID DEV, item_seed, revision, số nhóm chuẩn, lịch ghi và kết quả nhóm lưu sẵn. Mỗi trace sinh có 7.680 hàng với đủ cặp lượt–bước, không có bước lỗi số học. Với bốn nhóm, kiểm tra TV bằng d₀ + d₁, d₀ tắt khi còn dưới 6 MASK, và rủi ro STOP kỳ vọng sau delay không tăng so với sau sàn.

**Giới hạn đối chứng.** Chỉ hai bản PCD là cặp sinh mới cùng L4. [Các baseline lưu sẵn](../colab_runs/20261218_151417/results/cells/) và [LFstart2](../colab_runs/leftruns/lf19/refine/cells/) dùng Colab A100. Log của cụm baseline ghi Torch 2.14.1+cu130. Cùng seed không đảm bảo cùng mẫu ngẫu nhiên khi khác backend hoặc cách rút vị trí. Mọi chênh lệch với bộ cũ dùng để sàng lọc. Đặc biệt, chênh lệch giữa PCD và LFstart2 không đo riêng tác dụng của delay.

## 1. So sánh kết quả

Macro Recall@8 lấy trung bình theo câu của số nhóm đúng khác nhau chia số nhóm chuẩn. Cột nhóm cộng số nhóm đúng khác nhau của từng câu. Với mỗi đối thủ, ghép theo câu, lấy m là số hit ít hơn rồi tính kỳ vọng số nhóm khi rút m hit không hoàn lại bằng [hàm hypergeometric](../../../src/metrics/stats.py#L288). ΔEH là PCD bốn nhóm trừ đối thủ, đơn vị nhóm/câu. Giữ cả câu m bằng 0 hoặc 1. CI 95% dùng bootstrap ghép theo 30 câu, seed thống kê 42. **Đính chính** — vòng một gọi `bootstrap_ci` với mặc định 1.000 lần. Vòng hai chỉ định 5.000 lần theo giao thức. Chưa hiệu chỉnh đa kiểm định cho các so sánh thăm dò.

| Phương án | Hit / 240 | Acc (%) | Recall@8 (%) | Nhóm | ΔEH | CI 95% ΔEH | Câu m ≥ 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PCD bốn nhóm | 163 | 67,92 | 7,890 | 51 | — | — | — |
| PCD partner | 163 | 67,92 | 7,890 | 51 | 0 | [0, 0] | 23 |
| LFstart2 | 167 | 69,58 | 9,775 | 55 | −0,0964 | [−0,453, 0,242] | 23 |
| Det | 167 | 69,58 | 5,325 | 34 | +0,4540 | [0,195, 0,714] | 22 |
| EGI | 134 | 55,83 | 7,237 | 47 | −0,0270 | [−0,279, 0,184] | 21 |
| TLC10 | 162 | 67,50 | 8,680 | 51 | −0,0276 | [−0,246, 0,184] | 23 |
| PL15 | 161 | 67,08 | 7,760 | 45 | +0,2081 | [−0,023, 0,447] | 23 |
| M3 | 163 | 67,92 | 7,673 | 46 | +0,1980 | [−0,025, 0,403] | 23 |
| RCD-05 | 165 | 68,75 | 8,044 | 50 | +0,0520 | [−0,229, 0,328] | 23 |
| Risk-only, CP15 + Risk18 qua RCD v2 tắt can thiệp | 158 | 65,83 | 6,473 | 40 | +0,3022 | [0,067, 0,576] | 22 |
| RCD v2 | 161 | 67,08 | 6,628 | 42 | +0,2877 | [0,074, 0,522] | 23 |
| PAC | 157 | 65,42 | 6,894 | 46 | +0,1022 | [−0,089, 0,311] | 22 |

### Theo tiêu chí đã khóa

- **A3 trượt.** So với Det, Recall@8 tăng 2,566 điểm phần trăm, CI [0,682, 4,655]. ΔAccuracy là −1,667 điểm, CI [−6,250, +2,917]. Cận dưới thấp hơn ngưỡng −3 tới 3,25 điểm. Bốn câu tăng hit, bảy câu giảm. Trong đó covqa_096 mất 3 hit, covqa_048 và covqa_091 mỗi câu mất 2.
- **Mục tiêu equal-hit với EGI trượt theo điểm.** 1,4851 so với 1,5121. PCD nhiều hơn 29 hit, nhưng 7 câu thắng và 7 câu thua sau khi cân bằng hit. covqa_001 có 8 hit cả hai bên, PCD chỉ phủ 3 nhóm còn EGI phủ 5. Một câu này đóng góp −0,0667 vào trung bình. Không đủ bằng chứng rằng EGI tốt hơn trong quần thể.
- **C2 trượt.** So với TLC10, thiếu 0,790 điểm Recall@8, CI [−2,859, +0,777]. Cũng thấp hơn RCD-05 0,153 điểm. Hai phương án PCD và TLC10 cùng 51 nhóm. Riêng covqa_134 có 4 nhóm chuẩn, TLC10 tìm thêm một nhóm, tương ứng −0,833 điểm trung bình cho PCD. Trong 21 câu có trên 15 nhóm chuẩn, PCD tìm 44 nhóm so với 42 của TLC10. Trong 9 câu còn lại, PCD tìm 7 so với 9. Macro Recall coi mỗi câu có trọng số bằng nhau.
- **B1 chưa đầy đủ.** So với risk-only lưu sẵn, ΔEH +0,3022, ΔAccuracy +2,083 điểm, CI [−2,500, +6,667]. Chưa có Q_ctrl hiệu chỉnh riêng, fork và kiểm định đủ họ theo [khóa Phase II](../../../docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md#L28). Chưa thể kết luận phục hồi mode.

## 2. Tín hiệu và rủi ro STOP

Bit đầu cho biết có chọn L, bit sau cho biết có chọn R. Nhánh d₀ chuyển 01 → 00, d₁ chuyển 11 → 10. R phải là MASK ngay bên phải L trước biên STOP đã ghi. Cơ hội cấu trúc dưới đây yêu cầu ít nhất 5 bước lịch sử có thể có, còn bước sau và đối với d₀ còn ít nhất 6 MASK. Một lịch sử có thể tham gia cả hai nhánh.

| Đường đi | Nhánh | Cơ hội | w > 0 | STOP chặn | d > 0 | Tổng d | d trung bình khi d > 0 |
|---|---|---:|---:|---:|---:|---:|---:|
| Partner | d₁ | 3.556 | 64 | 6/64 | 58 | 0,004328 | 0,00007462 |
| Bốn nhóm | d₁ | 3.564 | 64 | 6/64 | 58 | 0,004328 | 0,00007462 |
| Bốn nhóm | d₀ | 3.554 | 64 | 6/64 | 58 | 0,168021 | 0,00289692 |
| Replay LFstart2 | d₁ | 3.590 | 73 | 3/73 | 70 | 0,008614 | 0,00012305 |
| Replay LFstart2 | d₀ | 3.579 | 73 | 3/73 | 70 | 0,330366 | 0,00471951 |

**Sinh thật.** Nhánh mới có w dương ở 1,80% cơ hội. Trung vị w dương 0,03188, trung bình 0,06598, p95 0,21730. Có 33/240 lượt từng thấy w dương, 29/240 lượt thực sự đổi phân phối, trên 14/30 câu. Cả hai nhánh bị chặn ở cùng 6 lịch sử (9,375%), không có trường hợp dấu mơ hồ. Số lần chặn tập trung ở covqa_103 (5) và covqa_004 (1). Với d₀, tổng trước kiểm tra 0,178289, sau kiểm tra 0,168021, mất 5,76%. Có 54/58 lần qua kiểm tra với cả hai chi phí bằng 0 ở từng nhánh.

**Quy mô thay đổi.** Tổng d₀ gấp khoảng 38,8 lần d₁. Tuy vậy, cộng cả hai rồi chia 240 lượt chỉ được 0,000718 tổng TV trung bình mỗi lượt. Đây là tổng khoảng cách phân phối từng bước trên đường đã quan sát, không phải xác suất đổi đáp án hoặc số lượt thực sự đổi. Tổng KL delay 0,04248 nat so với 275,66 nat của sàn. Phần delay rất nhỏ trong tổng thay đổi so với prior. Không thể từ đây quy toàn bộ chất lượng cho sàn.

**Replay.** w dương ở 2,04% cơ hội d₀. Trung vị khi dương 0,05143, trung bình 0,07899. STOP chặn 4,11% số đề xuất và chỉ 0,47% khối lượng d₀. Có 38/240 lượt, 16/30 câu từng đổi phân phối. Trên 960 bước theo batch, 19 bước lệch số lượt chạm sàn, sai lệch TV trung bình 0,000150, sai lệch xác suất chọn vị trí 0 lớn nhất 0,005011. Không có token nào trong 15.360 lần ghi nằm ngoài nucleus dựng lại. Có sai khác số học giữa replay và bản gốc, nên diễn giải theo logits tái dựng trên L4.

## 3. Vì sao tăng xác suất can thiệp mà kết quả vẫn trùng?

**Tín hiệu và hành động nguồn ít trùng nhau.** Trên LFstart2, có 143 lần chọn 01 ở 139 lượt và 7 lần chọn 11 ở 7 lượt. Trong 143 lần 01, có 83 lần thiếu hai token LEX ở L, 36 lần dưới bán kính nhiễu, 12 lần phần dư quá lớn, 11 lần γ quá nhỏ. Còn đúng một lần w dương. Không lần nào trong 7 lần 11 có w dương. 107/143 lần 01 thật sự ghi STOP ở R. Đó là loại token đã lấy mẫu, khác với tỷ lệ STOP guard từ chối. Tính riêng dấu rủi ro kể cả khi w = 0, 142/143 nguồn 01 có cả hai chi phí bằng 0, chỉ một trường hợp bất lợi. Việc gỡ guard không giải quyết được tình trạng thiếu tín hiệu.

Trường hợp duy nhất có thể tách trên phép ghép cực đại của replay là **covqa_138, draw 3, t = 23** (đếm từ 0), một lượt đã đúng. w = 0,002621, ρ₀ = 0,079785, d₀ = 0,000728. Xác suất tách có điều kiện d₀ / [(1−p)ρ₀] = 0,9604% ở lượt này. Không có lượt sai nào trong bản ghi LFstart2 có xác suất tách dương theo phép ghép đó. Tăng β giữ nguyên những trường hợp w = 0 trên các tiền tố này. Kết luận này chỉ áp dụng cho các hành động đã lưu và luật tham chiếu dựng lại.

**So sánh sinh thật.** Trong 7.680 hàng ghép theo câu, lượt và bước, w và d₁ lưu trong trace trùng nhau. Có 16/240 lượt đổi lịch, nhưng 0/240 đổi chuỗi 64 token, văn bản hay nhãn nhóm. Chỉ hai lượt khác lần đầu tại bước d₀ dương. Bước t đếm từ 0, thứ tự ghi trong bảng đếm từ 1.

| Câu và draw | t | Vị trí (L,R) | Thứ tự partner → bốn nhóm | d₀ | Đáp án cùng sai |
|---|---:|---|---|---:|---|
| covqa_077, 6 | 25 | (0,1) | (28,26) → (32,32) | 0,000682 | India |
| covqa_134, 2 | 19 | (2,3) | (32,20) → (28,24) | 0,005109 | Leon Cooper |

Ở câu đầu, R là STOP đầu tiên của đáp án cuối. Hoãn R xong, mô hình ghi L và R cùng bước cuối. Ở câu thứ hai, cả L lẫn R đều là STOP ở đầu ra cuối, R vẫn được ghi trước L. Cả hai lần chuyển 01 → 00 đều không tạo được thứ tự L trước R ở cặp đang xét.

14 lượt khác tập trung trên chính hai câu này. Tại lần lệch đầu, d₀ của từng lượt bằng 0 và số lần rút ngẫu nhiên chọn nhóm tích lũy trong batch lệch đúng một. [Sampler](../../../src/pcd_sampler.py#L1200) bỏ lượt rút nhóm khi không còn L trước biên. Vì thế, chung generator trong batch có thể dịch dãy số của các lượt khác. Khi d₀ dương, [cách rút 01 và 00](../../../src/pcd_sampler.py#L1489) cũng khác cách lấy trực tiếp từ nhóm không chọn L của partner. Đây là lý do không đếm 16 lần đổi lịch như 16 lần can thiệp độc lập. Luật biên vẫn có thể đúng khi cách ghép ngẫu nhiên khác.

**Kiểm tra vị trí hậu nghiệm.** Với bốn nhóm, 33/58 lịch sử có d₀ dương đặt R trước STOP đầu tiên của chuỗi cuối, mang 0,10774 trong tổng 0,16802 khối lượng. 24 lịch sử đặt R tại STOP, một lịch sử sau STOP. Trên replay, 34/70 đặt R trước STOP, mang 0,11521 trong tổng 0,33037. Vẫn có khối lượng hướng vào nội dung. Hai thay đổi 01 → 00 quan sát được khi sinh đều không tận dụng được phần này. Không dùng vị trí STOP tương lai làm đặc trưng giải mã.

**Thử giới hạn trên hai lượt thay đổi trực tiếp.** Giả sử sửa được cả hai lỗi, giữ mọi kết quả khác. Cận dưới ΔAccuracy so với Det vẫn là −5,833 điểm. Chọn nhãn tốt nhất cho từng mục tiêu trên hai lượt đó vẫn không làm ΔEH với EGI cao hơn −0,02698. Cả hai câu ban đầu có 0 hit ở PCD, thêm một hit mỗi câu vẫn cho m ≤ 1. Đây là kiểm tra độ nhạy trên tập cố định, không phải trần cho mọi seed hay mọi phương pháp.

## 4. Thử gì tiếp theo?

1. **Đo trên cùng hành động tham chiếu.** Tách luồng số ngẫu nhiên theo câu, lượt, bước và mục đích. Rút một tập từ luật tham chiếu. Chỉ khi gặp i1 mới chuyển sang i0 với xác suất dᵢ / (πᵢρᵢ), sau đó rút lại theo luật có điều kiện ở nhóm đích. Điều này giữ đúng phân phối đích và giúp đếm thay đổi trực tiếp mà không làm lệch lượt khác.
2. **Kiểm tra tín hiệu dành riêng cho 01.** Ưu tiên đo khối lượng nguồn (1−p)ρ₀ và bất định của R ngay trên prefix còn mở. Có thể tách bất định về STOP và bất định giữa các token nội dung, rồi đánh giá từng thành phần trên lịch đã lưu. Dùng rủi ro kỳ vọng và xác suất bước sau chọn riêng L để kiểm tra giá trị thực sự của việc chờ. Đó là giả thuyết cần kiểm chứng, chưa có bằng chứng tăng equal-hit.
3. **Chưa chạy ba seed.** Chỉ cân nhắc mở rộng khi một cấu hình làm thay đổi đáp án, vượt EGI về equal-hit, đạt A3 và vượt TLC10 về Recall@8 ở pilot. Khi có tín hiệu đáng tin, chạy lại baseline trên cùng phần cứng và phiên bản Torch trước khi kết luận. Giao thức DEV chính dùng 101/202, seed 303 dành cho fork. Thêm seed trên cùng 30 câu vẫn là thăm dò.

## 5. Vòng tiếp theo trên cùng seed 101

**Giả thuyết.** Chi phí của việc ghi R khi chưa ghi L phụ thuộc vào cơ hội ghi riêng L trong phần lịch còn lại. Estimator lịch sử cần hai token LEX và một hồi quy đủ ổn định. Các điều kiện này vẫn có ý nghĩa khi đánh giá ghi chung 11. Trên nhánh 01, chúng loại phần lớn cơ hội trước khi xét STOP. Vòng này giữ nguyên nhánh 11 → 10 của partner, sàn, β, lịch ghi và luật token. Chỉ thay điểm của 01 → 00. Không dùng đáp án chuẩn, token tương lai hay seed làm đặc trưng.

### 5.1. Xác suất trái đi trước trong mô hình xấp xỉ

Gọi p là xác suất chọn L sau sàn, ρᵢ là xác suất chọn R khi chỉ báo chọn L bằng i. Sau hành động 00, còn H = M/2 − 2 lần thử có thể ghi riêng L, vì bước cuối bắt buộc ghi cả hai nếu cặp vẫn mở. Đóng băng tạm thời xác suất nhóm tại trạng thái hiện tại. Một lần thử thành công với a = p(1−ρ₁), tiếp tục với b = (1−p)(1−ρ₀), và thất bại nếu ghi R. Từ g₀ = 0 và gₕ = a + b gₕ₋₁ suy ra

$$
g_H = p(1-\rho_1)\frac{1-[(1-p)(1-\rho_0)]^H}{p+(1-p)\rho_0}.
$$

Đặt g bằng 0 khi H ≤ 0 hoặc mẫu số bằng 0. Đây là xác suất chính xác trong chuỗi đóng băng trên. Trong dLLM thật, logits đổi sau mỗi lần ghi. g là điểm xấp xỉ, không có bảo đảm về độ đúng hay độ phủ. Xác suất nhóm nguồn (1−p)ρ₀ đã có trong d₀, nên không nhân nó thêm lần nữa vào điểm.

| Job | Điểm w₀ cho 01 → 00 | Vai trò |
|---|---|---|
| [reference](https://modal.com/apps/modal-account-1/main/ap-DjpmYDB6mpGDPvaDArJH0B) | 0 | Luật partner, chạy lại với cùng cách ghép ngẫu nhiên |
| [wait](https://modal.com/apps/modal-account-3/main/ap-PkW2rKOxlOwFGFaLlkgVnE) | ½ ℓ_L g_H | Ưu tiên chờ khi L có thể ghi token LEX trước R |
| [nonstop](https://modal.com/apps/modal-account-2/main/ap-jBHzDR8VsChdRR4jJcmACl) | ½ ℓ_L g_H (1−e_R) | Giảm cường độ nếu R có xác suất STOP cao |

Hệ số ½ giữ miền điểm [0, 0,5] như estimator cũ. ℓ_L và e_R lấy sau nucleus. Cả hai biến thể dùng θ₀ = 4w₀, z₀ = sigmoid(logit ρ₀ − θ₀) khi D₀₀ ≤ D₀₁ và dấu đủ tin cậy. Nếu bị chặn thì z₀ = ρ₀. Bài toán KL từng tầng giữ nguyên vì θ₀ cố định khi tối ưu ở một lịch sử. Nhánh mới không cần chờ đủ năm bước lịch sử. [Công thức trong mã](../../../src/pcd_wait.py) và [bộ chọn](../../../src/pcd_sampler.py).

### 5.2. Sửa cách ghép ngẫu nhiên

Ở mỗi bước, cấp trước một khối số ngẫu nhiên cố định cho từng draw, gồm chọn nhóm, đồng xu chuyển nhánh, lấy tập gốc và lấy tập thay thế. Dù hàng trước đã STOP hoặc đổi nhóm, hàng sau vẫn dùng đúng khối của nó với cùng kích thước batch. Token dùng luồng riêng như trước.

Rút tập theo luật sau sàn. Với nhóm nguồn i1, chuyển sang i0 với xác suất uᵢ = dᵢ/(πᵢρᵢ), bằng 0 nếu không có khối lượng nguồn. Khi chuyển, dùng bộ số riêng lấy mẫu đúng luật điều kiện ở đích. Cách này lấy đi đúng dᵢ từ nguồn và thêm đúng dᵢ vào đích. Các nhóm rời nhau nên xác suất cần đổi tập tại cùng tiền tố đúng bằng d₀+d₁. Trace ghi riêng source01, source11, moved0, moved1, w0, w, θ₀, d₀ và d₁. Không dùng chênh lệch lịch giữa hai lượt đã phân kỳ làm số lần can thiệp.

### 5.3. Sàng lọc trên trace LFstart2 trước khi chạy GPU

[Script CPU](../../../scripts/screen_pcd_wait.py) · [Số liệu](../../../results/modal_pcd101_v2/screen.json). Có 4.530 trạng thái cấu trúc và 152 hành động 01 khi tính cả bốn bước đầu. Trong mục 3 có 143 hành động vì estimator cũ chỉ có thể dương từ t = 4. Điểm cũ được tính lại trên cùng 152 hành động và vẫn chỉ có một nguồn qua lọc.

| Điểm | Đề xuất d₀ | Bị STOP chặn | Tổng d₀ | Nguồn 01 có u₀ > 0 | Số lượt kỳ vọng tách do d₀ | Trong đó lượt gốc sai |
|---|---:|---:|---:|---:|---:|---:|
| Lịch sử cũ | 73 | 3 | 0,3304 | 1/152 | 0,0096 | 0 |
| nonstop | 2.964 | 345 | 20,3490 | 44/152 | 20,70 | 5,31 |
| wait | 4.026 | 345 | 54,3430 | 110/152 | 51,41 | 13,89 |

Số lượt kỳ vọng tính bằng tổng trên các lượt của 1 − ∏(1−u₀) tại các hành động 01 đã lưu. Đây là phép ghép riêng nhánh 0 trên đường tham chiếu cố định. Hai cột cuối không dự đoán số hit cứu được. Với wait, xấp xỉ 37,52 lượt gốc đúng cũng có thể đổi. Đây là rủi ro chính cần kiểm tra khi sinh thật.

### 5.4. Tiêu chí đọc vòng mới

Chạy song song đúng một seed, mỗi nhánh 30 câu × 8 lượt. Đánh giá với đối chứng ghép mới trước, sau đó so với baseline lưu sẵn. Đếm riêng lượt đổi thứ tự, đổi văn bản, cứu hit, mất hit, đổi nhóm đúng và kiểm tra lần phân kỳ đầu có đi qua moved0 hay không. Chỉ xem xét tăng ngân sách khi cận dưới ΔAccuracy với Det đạt −3 điểm phần trăm, Recall@8 tăng so với Det và cao hơn TLC10, đồng thời ΔEH với EGI dương. Cần kiểm tra lại trên cùng backend trước kết luận nghiên cứu.

[Kết quả và nhật ký vòng hai](../../../results/modal_pcd101_v2/) được lưu riêng. [Bước tổng hợp](../../../scripts/finish_modal_pcd_wait.sh) đợi đủ ba bản tải rồi gọi [bộ chấm trên CPU Modal](../../../scripts/audit_modal_pcd_wait.py).

## 6. Kết quả vòng hai

Mỗi nhánh sinh trên NVIDIA L4 với LLaDA-8B-Instruct BF16, Torch 2.6.0+cu124, cùng 30 câu DEV × 8 lượt × 32 bước. Đối chứng trực tiếp là **partner chạy lại** (`reference`, `paired_partner`) với cùng cách cấp số ngẫu nhiên ở mục 5.2. Dùng 164 hit của đối chứng này để quy thay đổi cho nhánh 01 → 00. Mốc 163 hit ở vòng một dùng cách rút số khác. Các baseline lưu trên A100 chỉ ghép theo câu, không diễn giải từng lượt như một cặp can thiệp.

[Phụ lục CI 95%](../../../results/modal_pcd101_v2/report.md) · [So sánh theo cặp](../../../results/modal_pcd101_v2/comparison.csv) · [Từng câu](../../../results/modal_pcd101_v2/prompt_pairs.csv) · [Lần phân kỳ đầu theo lượt](../../../results/modal_pcd101_v2/first_differences.csv) · [Chi tiết chấm lại](../../../results/modal_pcd101_v2/details.json)

**Quyết định — dừng cả hai ở một seed.** Wait có thêm một hit so với NonStop. Hai bản phủ đúng cùng tập nhóm ở cả 30 câu và hòa khi cân bằng hit trực tiếp. So với partner, cả hai tìm được nhóm đầu tiên trên một câu nhưng mất hai nhóm ít gặp trên hai câu khác. Tăng Recall@8 ở đây chưa cho thấy giảm collapse.

Đã kiểm tra 90 tệp kết quả và 90 trace, tương ứng 720 lượt và 23.040 hàng lượt–bước. Bộ chấm đối chiếu 30 ID, revision, seed theo câu, số nhóm, lịch ghi và tính lại nhãn từ văn bản cho cả 13 phương án. Không gặp giá trị không hữu hạn trong các trường kiểm tra. Mọi hàng thỏa TV delay = d₀ + d₁ với sai số tuyệt đối tối đa cho phép 10⁻¹⁰ và rủi ro STOP kỳ vọng sau delay không cao hơn sau sàn quá 10⁻⁶. Đây là kiểm tra cục bộ tại bước đang xét.

### 6.1. So với partner và baseline

Hai cột cuối lấy ứng viên trừ phương án trên từng hàng, đơn vị nhóm/câu. Mỗi cặp dùng m riêng. Vì vậy không cộng hoặc trừ hai cột này để suy ra chênh lệch với một đối thủ thứ ba. CI trong mục 6 ghép theo 30 câu, 5.000 lần, seed thống kê 42.

| Phương án | Hit / 240 | Acc (%) | Recall@8 (%) | Nhóm | ΔEH Wait | ΔEH NonStop |
|---|---:|---:|---:|---:|---:|---:|
| PCD-Wait | 164 | 68,33 | 8,661 | 51 | — | 0 |
| PCD-NonStop | 163 | 67,92 | 8,661 | 51 | 0 | — |
| Partner cùng L4 | 164 | 68,33 | 8,272 | 52 | −0,0619 | −0,0619 |
| Det | 167 | 69,58 | 5,325 | 34 | +0,4619 | +0,4619 |
| EGI | 134 | 55,83 | 7,237 | 47 | −0,0731 | −0,0731 |
| TLC10 | 162 | 67,50 | 8,680 | 51 | −0,0083 | −0,0042 |
| PL15 | 161 | 67,08 | 7,760 | 45 | +0,2077 | +0,2119 |
| M3 | 163 | 67,92 | 7,673 | 46 | +0,1929 | +0,1970 |
| RCD-05 | 165 | 68,75 | 8,044 | 50 | +0,0212 | +0,0254 |
| Risk-only CP15 + Risk18 | 158 | 65,83 | 6,473 | 40 | +0,2825 | +0,2867 |
| RCD v2 | 161 | 67,08 | 6,628 | 42 | +0,2548 | +0,2548 |
| LFstart2 | 167 | 69,58 | 9,775 | 55 | −0,1234 | −0,1192 |
| PAC | 157 | 65,42 | 6,894 | 46 | +0,0923 | +0,0964 |

**A3 trượt vì chưa chứng minh được bảo toàn accuracy.** Cả hai tăng 3,337 điểm phần trăm Recall@8 so với Det, CI [1,237, 5,864]. Wait có ΔAccuracy −1,250 điểm, CI [−6,250, +3,333]. NonStop có −1,667 điểm, CI [−6,667, +2,917]. Cả hai ước lượng điểm đều nằm trong biên −3 nhưng hai cận dưới đều vượt quá mức mất cho phép. Partner cũng trượt với cận dưới −5,833. Riêng covqa_096, cả ba đều chỉ có 4/8 hit so với 8/8 ở Det. Hai biến thể còn mất 2 hit ở covqa_100 so với Det.

**Equal-hit với EGI trượt theo điểm.** Wait nhiều hơn EGI 30 hit và NonStop hơn 29. Sau cân bằng, cả hai đạt 1,4484 so với 1,5214 nhóm/câu, ΔEH −0,0731, CI [−0,3402, +0,1736]. Có 21 câu với m ≥ 2, thắng 6, thua 7. Trên covqa_001, hai bên cùng đúng 8 lượt nhưng ứng viên phủ 3 nhóm so với 5. Trên covqa_062, với m = 7, ứng viên phủ 2 so với 4. Covqa_049 bù lại 2 nhóm. Lần lượt bỏ một câu cho ΔEH từ −0,1445 đến −0,0066. Dấu âm không phụ thuộc một câu duy nhất, song CI vẫn chứa 0. Partner có ΔEH −0,0389 với EGI.

Trên 21 câu này, xác suất hai hit rút không hoàn lại thuộc hai nhóm khác nhau gần bằng nhau, 38,70% so với 38,65% của EGI. Chỉ số hai hit chưa phản ánh đủ khác biệt khi cần phủ thêm nhóm ở m lớn. Không thể dùng nó thay cho tiêu chí equal-hit đã khóa.

**C2 trượt.** Cả hai hơn EGI, PL15, M3 và RCD-05 về Recall@8, nhưng kém TLC10 0,019 điểm, CI [−1,005, +0,981]. So với TLC10, ứng viên thắng 4 câu, thua 5 và hòa 21 về Recall. Mỗi bên có 51 nhóm, trong đó mỗi bên có 12 nhóm đối phương không tìm được khi ghép theo câu. Khoảng cách nhỏ và chưa phân biệt được bằng thống kê. Cả hai cũng chưa đạt A3. So với LFstart2 lưu sẵn, hai bản còn thiếu 4 nhóm và 1,113 điểm Recall.

**B1 chưa đủ dữ liệu.** Với risk-only lưu sẵn, ΔEH của Wait là +0,2825 [0,0500, 0,5123] và NonStop +0,2867 [0,0556, 0,5145]. Cận dưới ΔAccuracy tương ứng −0,833 và −1,250 điểm. Xác suất hai hit khác nhóm trên 22 câu chung là 39,32% so với 28,40%. Đây là tín hiệu thăm dò. Còn thiếu đối chứng cùng prior đã xác minh trên cùng backend, Q_ctrl hiệu chỉnh riêng, thử nghiệm fork và kiểm định theo họ của [khóa Phase II](../../../docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md). Chưa thể tuyên bố phục hồi mode.

### 6.2. Vì sao Recall tăng trong khi mất nhóm?

So với partner, cả hai chỉ thay đổi tập nhóm trên đúng ba câu. Bảng ghi đóng góp vào ΔRecall toàn tập theo điểm phần trăm, bằng 100 × Δnhóm / (30 × số nhóm chuẩn).

| Câu | Nhóm chuẩn | Nhóm partner → mới | Thay đổi quan sát | Đóng góp |
|---|---:|---:|---|---:|
| covqa_134 | 4 | 0 → 1 | Richard Feynman → Lawrence. | +0,833 |
| covqa_015 | 12 | 3 → 2 | Selenium → Chromium đã có | −0,278 |
| covqa_062 | 20 | 3 → 2 | Saudi Arabia → Egypt đã có | −0,167 |
| Tổng theo giá trị chưa làm tròn | | 52 → 51 | Thêm 1 nhóm, mất 2 nhóm | +0,389 |

“Lawrence” là bí danh được bộ đáp án chấp nhận sau chuẩn hóa. Đó là hit đầu tiên ở covqa_134, từ 0 lên 1 nên m = 0 với cả partner và EGI. Nó tăng Recall nhưng không đóng góp cho ΔEH ở hai cặp này. Bỏ riêng câu đó, ΔRecall với partner đảo từ +0,389 xuống −0,460 điểm. CI trên đủ 30 câu là [−1,000, +2,500]. Bỏ câu chỉ là kiểm tra độ nhạy, mọi quyết định dùng trọn tập.

| Số nhóm chuẩn | Số câu | Partner, nhóm / Recall (%) | Wait và NonStop, nhóm / Recall (%) | TLC10, nhóm / Recall (%) |
|---|---:|---:|---:|---:|
| ≤ 5 | 2 | 0 / 0,000 | 1 / 12,500 | 1 / 12,500 |
| 6–15 | 7 | 9 / 12,408 | 8 / 11,218 | 8 / 11,218 |
| > 15 | 21 | 43 / 7,681 | 42 / 7,443 | 42 / 7,471 |

Hai câu mất nhóm đều có đủ 8 hit ở cả hai bên. Mỗi câu đóng góp −1 vào tổng chênh lệch equal-hit trước khi lấy trung bình. Covqa_100 bù +1/7 vì mất một hit lặp khiến m giảm xuống 6 và giữ nguyên hai nhóm. Vậy ΔEH với partner bằng (−1 − 1 + 1/7)/30 = −0,0619, CI [−0,1667, +0,0095]. Trên 23 câu có m ≥ 2, xác suất hai hit khác nhóm giảm từ 39,11% xuống 37,61%. Ở covqa_050, tần suất United States / Canada đổi từ 4/4 thành 2/6 dù vẫn phủ hai nhóm. Cần theo dõi cả mức tập trung lẫn tổng số nhóm.

### 6.3. Từ tín hiệu đến thay đổi thực tế

Mỗi nhánh có 7.680 hàng. Trong bảng, trung vị w chỉ dùng hàng có w dương. Tỷ lệ chặn lấy mẫu số là số đề xuất trên chính nhánh đó. Số chuyển đếm trực tiếp hành động đã rút, kể cả nhiều lần trên một lượt.

| Bản | Nhánh | w > 0 | Trung vị w | STOP chặn | d > 0 | Σd trước → sau chặn | Số chuyển |
|---|---|---:|---:|---:|---:|---:|---:|
| Partner | d₀ | 0 | — | — | 0 | 0 → 0 | 0 |
| Wait | d₀ | 4.255 | 0,24018 | 272/4.255 (6,39%) | 3.983 | 66,31074 → 65,41840 | 70 |
| NonStop | d₀ | 3.113 | 0,21842 | 272/3.113 (8,74%) | 2.841 | 30,38785 → 29,49552 | 31 |
| Partner | d₁ | 47 | 0,02847 | 3/47 (6,38%) | 44 | 0,002679 → 0,002516 | 0 |
| Wait | d₁ | 55 | 0,02847 | 3/55 (5,45%) | 52 | 0,004223 → 0,004060 | 0 |
| NonStop | d₁ | 50 | 0,02847 | 3/50 (6,00%) | 47 | 0,003068 → 0,002905 | 0 |

Không có trường hợp dấu rủi ro mơ hồ. STOP chặn 0,89233 khối lượng d₀ ở mỗi bản, tương ứng 1,35% của Wait và 2,94% của NonStop. Phần lớn khác biệt đến từ hệ số (1−e_R) và các lịch sử sau khi phân kỳ. Ở nhánh d₁, không lần nào hành động gốc 11 trùng với trạng thái có d₁ dương. Không quan sát được lần chuyển 11 → 10 nào, kể cả ở partner. Do đó trên mẫu này chưa đo được lợi ích của nhánh d₁ bằng thay đổi đầu ra.

| So với partner | Wait | NonStop |
|---|---:|---:|
| Hành động 01 trùng d₀ > 0 / mọi 01 đã rút | 131/176 | 59/155 |
| Số lần chuyển 01 → 00 | 70 | 31 |
| Lượt đổi lịch / câu bị tác động | 59 / 25 | 26 / 13 |
| Sau lần đổi đầu, L trước / cùng bước / R trước | 37 / 6 / 16 | 21 / 2 / 3 |
| Lượt đổi token ID / đổi văn bản / đổi nhãn nhóm | 14 / 13 / 8 | 12 / 11 / 7 |
| Sai → đúng / đúng → sai / đúng → nhóm đúng khác | 2 / 2 / 4 | 1 / 2 / 4 |
| KL delay cộng trên mọi bước (nat) | 23,53 | 10,95 |

Mọi lần lệch lịch đầu tiên đều khớp với 01 ở đối chứng và chuyển 01 → 00 ở ứng viên. Không có lệch token khi lịch giống nhau. Màn sàng lọc trên LFstart2 ước tính 51,41 và 20,70 lượt tách. Sinh thật cho 59 và 26 lượt trên đường partner ghép mới. Hai con số này xác nhận quy mô can thiệp. Chúng không đo trực tiếp hiệu quả vì lịch gốc, backend và luồng rút số khác nhau.

**NonStop lọc đúng nhiều thay đổi không tạo thêm nhóm.** So trực tiếp Wait với NonStop có 33 lượt khác lịch trên 18 câu. 32 lần R trùng STOP đầu tiên trong chuỗi cuối của NonStop, một lần R đứng sau STOP. Chỉ hai văn bản khác nhau. Ở covqa_114, Horn và Piano đều trượt. Ở covqa_044, Wait biến chuỗi rỗng thành Germany, đã có trong bảy lượt đúng còn lại. Đó là toàn bộ chênh lệch một hit. Cả 33 lần khác biệt đầu đều đúng chiều của hệ số (1−e_R). Vị trí STOP cuối chỉ dùng để phân tích hậu nghiệm. Giảm KL delay không đồng nghĩa giảm số lần gọi mô hình, cả hai vẫn dùng 32 bước.

**Ghi L trước chưa bảo vệ được tên nhiều token.** Trong 26 lượt NonStop làm đổi lịch, R đều nằm trước STOP cuối của partner. Có 21 lượt L đi trước R nhưng chỉ 8 trong số này đổi văn bản. Hai lượt mất hit ở cả hai bản đều có e_R = 0 lúc can thiệp, sau đó L thực sự được ghi trước R.

- Covqa_091, lượt 6 tính từ 0, Serena Williams → Serena. STOP đầu tiên dịch từ vị trí 2 về 1.
- Covqa_100, lượt 7, Usain Bolt → Usain. STOP dịch từ vị trí 3 về 2. R ở vị trí 1, còn phần bị mất nằm ở vị trí 2.

Ràng buộc rủi ro tại một bước vẫn đúng trong cả hai ca. Xác suất STOP thấp ở R hiện tại chưa đảm bảo đủ token ở các bước kế tiếp. Cũng không thể suy ra mỗi lần L đi trước đều gây ra mất tên từ hai ví dụ này.

### 6.4. Quyết định cho vòng sau

Giữ **Wait** làm mốc accuracy giữa hai bản và **NonStop** làm mốc để nghiên cứu lịch ghi vì nó giữ nguyên tập nhóm với ít thay đổi hơn. Cả hai đều trượt ba điều kiện ở mục 5.4. **Không khởi chạy thêm hai seed, không nới STOP hoặc tăng β chỉ để có thêm lần chuyển.**

Nếu tiếp tục phát triển, nên kiểm tra một giả thuyết cụ thể trên trace trước khi thuê GPU. Tại cùng tiền tố, ước lượng riêng khả năng mất phần còn lại của tên sau khi chờ R và khả năng lặp lại nhóm đang chiếm ưu thế. Dùng xác suất token và mức trùng giữa các lượt đang mở làm tín hiệu tại thời điểm quyết định. Chỉ dùng nhãn chuẩn và STOP cuối để đánh giá hậu nghiệm. Cần kiểm tra riêng khả năng giữ nhóm ít gặp trên câu nhiều hit và bảo toàn hit nhiều token. Dữ liệu hiện có cho thấy hai kiểu thất bại này nhưng chưa chứng minh một điểm dự báo nào sẽ sửa được chúng.
