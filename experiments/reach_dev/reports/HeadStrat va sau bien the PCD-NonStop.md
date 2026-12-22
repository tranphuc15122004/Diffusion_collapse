# HeadStrat và sáu biến thể PCD-NonStop trên LLaDA-8B-Instruct

**Kết luận sau bốn seed HeadStrat và một seed PCD.** Chưa có bản đạt đồng thời A3, ΔEH dương với EGI và Recall cao hơn TLC10. Frontier là bản duy nhất trong sáu biến thể vượt EGI theo ước lượng điểm trên L4. Lợi thế nhỏ và nhạy với ba câu. HeadStrat cải thiện so với LFstart2 iid, nhưng thua EGI trên val ở cả bốn seed. Giữ Frontier làm hướng nghiên cứu sàn ghi, chưa mở rộng seed theo tiêu chí đã khóa.

Ngày 22/12/2026. [Đăng ký trước HeadStrat](../headstrat/PREREG.md) · [Phản biện cùng Claude Sonnet](<Phan bien HeadStrat va PCD-NonStop.md>) · [Cơ sở và tiêu chí PCD](<PCD-NonStop - rui ro nhieu buoc va trung token.md>).

## 1. Cách đọc

Mỗi câu có tám lượt sinh BF16, 64 vị trí, 32 bước. Accuracy là tỷ lệ lượt trả lời đúng. Recall@8 là số nhóm đúng khác nhau chia cho số nhóm vàng của câu rồi lấy trung bình theo câu. Một nhóm bổ sung ở câu có 4 đáp án vàng tăng recall gấp 5 lần một nhóm ở câu có 20 đáp án. Bởi vậy tổng số nhóm và recall có thể đổi ngược chiều.

Với hai phương pháp trên cùng câu và seed, lấy $m$ bằng số hit nhỏ hơn. Nếu có $h$ hit, nhóm $g$ xuất hiện $n_g$ lần thì số nhóm kỳ vọng sau khi lấy đều $m$ hit không hoàn lại bằng

$$
E_m=\sum_{g:n_g>0}\left[1-\frac{\binom{h-n_g}{m}}{\binom{h}{m}}\right].
$$

Khi $m<2$ hai bên có cùng điểm. ΔEH là chênh lệch $E_m$ theo cặp, đơn vị nhóm/câu. Không thể lấy hiệu hai ΔEH với các đối thủ khác nhau để suy ra kết quả đối đầu trực tiếp. Mọi ΔAccuracy và ΔRecall trong báo cáo tính bằng điểm phần trăm. Bootstrap ghép 5.000 lần theo câu sau khi lấy trung bình seed trong câu. A3 yêu cầu ΔRecall dương và cận dưới CI 95% cho ΔAccuracy so với Det ít nhất −3 điểm. Hai mục tiêu còn lại dùng dấu của ΔEH với EGI và ΔRecall với TLC10 để sàng lọc. Chỉ dấu dương chưa đủ chứng minh ưu thế.

## 2. HeadStrat

### 2.1. Bốn job đầu

Đã ghép 276 tệp có sẵn với 224 tệp còn thiếu của bốn job L4. [Bộ chấm](../../../scripts/audit_headstrat_modal.py) kiểm tra 500 tổ hợp câu, seed và phương pháp, tương ứng 4.000 lượt. Hai seed 808 và 909. [Bảng đầy đủ](../../../results/headstrat_audit/full.txt) · [Số liệu theo seed và cơ chế](../../../results/headstrat_audit/full.json). Không dùng test. Tên val_unseen là tên split trong manifest, tập này đã được xem trong quá trình nghiên cứu.

| Phương pháp | DEV Acc / Recall (%) | Val Acc / Recall (%) | Gộp Acc / Recall (%) | Hit / 800 | Tổng nhóm đúng |
|---|---:|---:|---:|---:|---:|
| Det | 69,58 / 5,67 | 66,88 / 7,31 | 68,50 / 6,323 | 548 | 116 |
| TLC10 | 66,25 / 8,87 | 57,19 / 9,10 | 62,63 / 8,963 | 501 | 163 |
| EGI | 56,25 / 7,26 | 46,56 / 7,58 | 52,38 / 7,389 | 419 | 150 |
| LFstart2 iid | 69,17 / 8,45 | 59,06 / 7,18 | 65,13 / 7,946 | 521 | 148 |
| HeadStrat | 69,79 / 9,21 | 59,69 / 8,92 | 65,75 / 9,094 | 526 | 166 |

| HeadStrat | ΔAcc với Det [CI] | ΔRecall với TLC10 [CI] | ΔEH với EGI [CI] | ΔEH với iid [CI] |
|---|---:|---:|---:|---:|
| DEV, 30 câu | +0,21 [−6,25, +7,29] | +0,343 [−0,877, +1,692] | +0,109 [−0,048, +0,270] | +0,185 [+0,027, +0,354] |
| Val, 20 câu | −7,19 [−16,56, +0,32] | −0,186 [−1,050, +0,588] | −0,087 [−0,348, +0,143] | +0,180 [+0,025, +0,375] |
| Gộp, 50 câu | −2,75 [−8,00, +2,63] | +0,131 [−0,683, +0,981] | +0,031 [−0,113, +0,165] | +0,183 [+0,068, +0,306] |

**Kết luận cơ chế.** So với LFstart2 iid, phân tầng số ngẫu nhiên ở vị trí 0 giữ nguyên thời điểm mở của cả 800 lượt. Có 279 lượt đổi token đầu, 32 lượt từ sai thành đúng, 27 từ đúng thành sai và 126 đổi giữa hai nhóm đúng. Có thêm 32 nhóm và mất 14 nhóm theo từng cặp câu và seed. Trong 29 cặp có thêm token đầu khác nhau, chỉ 17 cặp có thêm nhóm đúng, 12 cặp giữ nguyên. ΔRecall gộp +1,147 [+0,424, +2,142], ΔAcc +0,625 [−0,625, +2,125]. Cùng chi phí 32 NFE, thời gian tổng 2.072 so với 2.070 giây cho iid.

Gọi $p_j$ là xác suất đầu ra cuối thuộc nhóm $g$ khi số ngẫu nhiên ở vị trí 0 nằm trong khoảng thứ $j$. Với một mẫu ở mỗi khoảng và phần ngẫu nhiên còn lại độc lập, xác suất bỏ sót là $\prod_j(1-p_j)\le(1-\bar p)^8$ theo AM–GM. Cộng theo nhóm cho bảo đảm về kỳ vọng số nhóm và recall so với iid cùng luật biên. Hoán vị ngẫu nhiên giữ luật biên của từng lượt nên giữ accuracy kỳ vọng. Bảo đảm này không bao hàm equal-hit hoặc A3 so với Det. Hoán vị chung cũng làm tám lượt phụ thuộc, trái điều kiện độc lập của [Phase II](../../../docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md). Chỉ dùng HeadStrat làm thí nghiệm cơ chế.

**Vì sao điểm gộp dễ gây nhầm.** Trên val, ΔEH với EGI âm ở cả hai seed (−0,0672 và −0,1063), trong khi DEV dương cả hai (+0,0939 và +0,1240). ΔRecall val với TLC10 đổi từ +0,886 sang −1,258. Ở covqa_022 seed 808, HeadStrat đúng 8/8 nhưng chỉ có hai nhóm Pháp và Đức, còn EGI có năm nhóm trong sáu hit. Ngược lại ở covqa_038 cùng seed, phân tầng thêm Ý và Pháp vào hai nhóm Đức và Hy Lạp của iid. Đa dạng token đầu có thể giúp, nhưng tác dụng phụ thuộc vào việc các token đó dẫn đến nhóm đúng nào. A3 trượt ở cả ba bảng.

### 2.2. Bốn job bổ sung và tổng hợp bốn seed

Hai seed 1212 và 1313 được bổ sung theo bản cập nhật đăng ký trước sau khi biết kết quả 808 và 909. Chấm [hai seed mới](../../../results/headstrat_audit/new.txt) riêng rồi [gộp bốn seed](../../../results/headstrat_audit/all.txt), 1.000 tệp, 8.000 lượt. Cùng câu với đợt đầu, chỉ đổi seed. [Chi tiết bootstrap và hiệu ứng theo từng câu](../../../results/headstrat_audit/all.json).

| Phạm vi HeadStrat | Acc / Recall (%) | ΔAcc với Det [CI] | ΔRecall với TLC10 [CI] | ΔEH với EGI [CI] |
|---|---:|---:|---:|---:|
| Hai seed mới, DEV | 66,04 / 8,70 | −3,96 [−10,00, +1,25] | +1,165 [−0,296, +3,236] | −0,178 [−0,431, +0,042] |
| Hai seed mới, val | 58,75 / 7,76 | −8,13 [−17,81, −0,94] | −0,692 [−1,830, +0,521] | −0,175 [−0,381, +0,025] |
| Hai seed mới, gộp | 63,13 / 8,32 | −5,63 [−10,63, −1,13] | +0,422 [−0,645, +1,833] | −0,177 [−0,341, −0,027] |
| Bốn seed, DEV | 67,92 / 8,96 | −1,88 [−7,60, +3,96] | +0,754 [−0,357, +2,296] | −0,035 [−0,209, +0,127] |
| Bốn seed, val | 59,22 / 8,34 | −7,66 [−16,72, −0,78] | −0,439 [−1,179, +0,287] | −0,131 [−0,328, +0,055] |
| Bốn seed, gộp | 64,44 / 8,71 | −4,19 [−9,13, +0,44] | +0,277 [−0,479, +1,285] | −0,073 [−0,207, +0,048] |

**Điều giữ được.** Trên 1.600 lượt mỗi phương pháp, HeadStrat đạt 1.031 hit và 322 nhóm, LFstart2 iid đạt 1.029 hit và 292 nhóm. So với iid, ΔAcc +0,125 [−1,438, +1,562], ΔRecall +0,745 [+0,264, +1,329], ΔEH +0,145 [+0,068, +0,234]. Không lần nào đổi thời điểm ghi vị trí 0. Có thêm 64 nhóm, mất 34 nhóm, cứu 62 hit và mất 60 hit. Trên 59 cặp câu và seed có thêm token đầu, 32 có thêm nhóm đúng, 26 giữ nguyên và một cặp giảm. Trên riêng hai seed mới, lợi ích so với iid nhỏ hơn và CI của ΔRecall, ΔEH gộp đều chứa 0.

**Điều không giữ được.** ΔEH với EGI trên DEV lần lượt là +0,094, +0,124, −0,213 và −0,144. Trên val lần lượt là −0,067, −0,106, −0,152 và −0,199. Đợt mới bác bỏ kỳ vọng rằng dấu dương gộp của hai seed đầu ổn định. Trên bốn seed, TLC10 có 320 nhóm, EGI 300 và Det 236. HeadStrat có nhiều nhóm thô hơn EGI nhưng có thêm 223 hit. Khi cân bằng số hit, lợi thế không còn.

## 3. PCD-NonStop, seed 101

Mỗi nhánh ở đây có 30 câu DEV, 240 lượt, 7.680 quyết định theo bước và lượt. Không ghép các con số này với seed 808/909 của HeadStrat. Bản partner dùng cho đối chiếu là **paired_partner** chạy lại với cùng cách sử dụng số ngẫu nhiên trên L4. [Pilot trước](<PCD 4 nhóm trên LLaDA seed 101.md>) còn có bản chạy theo đường code gốc, đạt 163 hit. Không dùng 163 làm mốc cho phép so sánh ghép này.

### Đối chứng

| Phương pháp | GPU | Hit | Acc (%) | Recall (%) | Tổng nhóm | ΔEH với EGI | Cận dưới ΔAcc với Det |
|---|---|---:|---:|---:|---:|---:|---:|
| Det | A100 | 167 | 69,58 | 5,325 | 34 | −0,4746 | 0 |
| EGI | A100 | 134 | 55,83 | 7,237 | 47 | 0 | −25,83 |
| TLC10 | A100 | 162 | 67,50 | 8,680 | 51 | −0,0448 | −10,42 |
| PL15 | A100 | 161 | 67,08 | 7,760 | 45 | −0,2462 | −9,17 |
| M3 | A100 | 163 | 67,92 | 7,673 | 46 | −0,1932 | −7,50 |
| RCD-05 | A100 | 165 | 68,75 | 8,044 | 50 | +0,0070 | −5,83 |
| Risk-only | A100 | 158 | 65,83 | 6,473 | 40 | −0,3199 | −9,17 |
| RCD v2 | A100 | 161 | 67,08 | 6,628 | 42 | −0,2717 | −8,33 |
| LFstart2 | A100 | 167 | 69,58 | 9,775 | 55 | −0,0030 | −7,92 |
| Partner | L4 | 164 | 68,33 | 8,272 | 52 | −0,0389 | −5,83 |
| Wait | L4 | 164 | 68,33 | 8,661 | 51 | −0,0731 | −6,25 |
| NonStop | L4 | 163 | 67,92 | 8,661 | 51 | −0,0731 | −6,67 |

Mốc A100 lưu sẵn chỉ dùng để sàng lọc, có thể khác kernel và thư viện. C2 trong tài liệu yêu cầu Recall cao hơn cả năm baseline EGI, TLC10, PL15, M3, RCD-05 đồng thời đạt A3. Ở seed này TLC10 cao nhất trong năm. Vượt EGI về EH là yêu cầu nghiên cứu bổ sung. Chưa đo đủ B1 vì thiếu Q_ctrl và fork cùng lịch sử. Không dùng một seed để kết luận trên toàn bộ giao thức.

### Vòng đầu trên L4

| Biến thể | Hit | Acc (%) | Recall (%) | Nhóm | ΔEH với EGI | Cận dưới ΔAcc | ΔRecall với TLC10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [safe](../../../results/modal_pcd_v3/audits/101_safe.json) | 163 | 67,92 | 8,272 | 52 | −0,0389 | −6,25 | −0,408 |
| [collision](../../../results/modal_pcd_v3/audits/101_collision.json) | 164 | 68,33 | 8,272 | 52 | −0,0389 | −5,83 | −0,408 |
| [joint](../../../results/modal_pcd_v3/audits/101_joint.json) | 164 | 68,33 | 8,272 | 52 | −0,0389 | −5,83 | −0,408 |

Ba nhánh đều trượt A3, ΔEH với EGI và ΔRecall với TLC10. CI cho ΔEH là [−0,2798, +0,1992] với 21/30 câu có ít nhất hai hit mỗi bên. CI cho ΔRecall với TLC10 là [−2,583, +1,135]. Các khoảng này chưa xác định được chiều khác biệt trên quần thể. Với partner, ba nhánh giữ nguyên tập nhóm đúng của cả 30 câu.

| Nhánh | Điểm NonStop dương | Trung bình $w_0$ trên các bước này | STOP chặn / đề xuất 0 | $\sum d_0$ | $\sum d_1$ | Chuyển 0 / lượt đổi lịch so với partner | KL delay / sàn | Giây |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| safe | 2.962 | 0,041746 | 267 / 2.501 (10,68%) | 15,7333 | 0,002721 | 16 / 14 | 4,818 / 262,117 | 649 |
| collision | 2.902 | 0,022304 | 266 / 2.359 (11,28%) | 1,9077 | 0,002516 | 2 / 2 | 0,163 / 263,080 | 654 |
| joint | 2.868 | 0,001866 | 262 / 1.931 (13,57%) | 0,4838 | 0,002516 | 0 / 0 | 0,017 / 260,113 | 643 |

Cả ba có 240 lịch sử chỉ có một quan sát trong tập điểm NonStop dương. Tín hiệu $w$ gốc dương 48, 47, 47 lần, STOP chặn ba đề xuất nhánh 1 ở mỗi bản, không có lần chuyển 1 nào. Peak allocated đồng loạt 19.532.499.968 byte, khoảng 18,19 GiB. Thời gian là tổng thời gian sinh, không tính nạp model.

**Điểm nghẽn nằm trước phép kiểm STOP.** Với joint, trung bình điểm NonStop 0,19523 giảm còn 0,00187, giữ khoảng 0,96%. Độ mới L trung bình 0,134, độ lặp R 0,916, điểm mất phần đuôi 0,753. Không thể nhân ba trung bình để suy ra trung bình của tích. $d_0$ trước chặn chỉ 0,5138 và sau chặn 0,4838. STOP loại 13,57% số đề xuất nhưng chỉ khoảng 5,85% khối lượng. Có 1.931 điểm dương mà không lần nào đổi lịch. Collision chỉ đổi lịch hai lượt, cả hai giữ nguyên văn bản.

**Điểm rủi ro chưa bảo vệ được tên riêng.** Safe đổi lịch 14 lượt trên 9 câu và chỉ đổi bốn văn bản. Hai lần United States thành Canada ở covqa_050 không thêm nhóm. Tại covqa_091 bước 14, proxy rủi ro chỉ 0,082 nhưng Serena Williams thành Serena, STOP từ vị trí 2 về 1 tính từ 0. Tại covqa_134, Sheldon Glashow thành Sheldon Glash, cả hai không được tính điểm. Một lần mất hit đúng lặp lại không làm giảm recall. Ràng buộc kỳ vọng STOP tại bước hiện tại không bảo đảm tên nhiều token được hoàn tất.

**Quyết định sau vòng đầu.** Không mở 202/404. Cận hợp ở bound còn bảo thủ hơn tích nên được giữ để kiểm tra cơ chế. Boost tăng hệ số của joint lên 7. Frontier thay đổi cả sàn L, tức có thể tác động ngay cả khi nhánh 0 hiếm khi chuyển. Đây là ba phép thử đã khóa trước khi xem điểm.

### Vòng hai và vai trò của sàn ghi L

| Biến thể L4 | Hit | Acc (%) | Recall (%) | Nhóm | ΔEH với EGI | Cận dưới ΔAcc | ΔRecall với TLC10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [bound](../../../results/modal_pcd_v3/audits/101_bound.json) | 164 | 68,33 | 8,272 | 52 | −0,0389 | −5,83 | −0,408 |
| [boost](../../../results/modal_pcd_v3/audits/101_boost.json) | 164 | 68,33 | 8,272 | 52 | −0,0389 | −5,83 | −0,408 |
| [frontier](../../../results/modal_pcd_v3/audits/101_frontier.json) | 162 | 67,50 | 8,415 | 54 | +0,0151 | −6,67 | −0,265 |

Bound còn 253 đề xuất 0, STOP chặn 128 (50,59%). Khối lượng $\sum d_0$ chỉ giảm từ 0,2008 xuống 0,1799, $\sum d_1=0,002516$. Không có chuyển nào. KL delay 0,0099, KL sàn 260,11, thời gian 661 giây. Cả lịch và văn bản trùng partner trên seed này. Trung bình $w_0$ trên các bước có điểm NonStop dương là 0,000442. Chặn hơn nửa số đề xuất không giải thích được việc thiếu tác động vì khối lượng trước chặn vốn quá nhỏ.

Boost tăng hệ số lên 7, $\sum d_0$ tăng từ 0,484 ở joint lên 3,124. Trên 2.882 bước có điểm NonStop dương, trung bình $w_0=0,001919$. STOP chặn 262/1.945 (13,47%), $\sum d_1=0,002516$. Chỉ chuyển một lần, đổi một lịch nhưng không đổi văn bản. KL delay 0,586, KL sàn 261,37, thời gian 656 giây. Modal thu hồi một container trong quá trình chạy. Job đọc lại các câu đã lưu, bộ chấm xác nhận đủ 30 câu duy nhất. Cấu hình L4 giữ nguyên batch, giải phóng tensor logits đầu vào sớm sau khi sao chép logits phần sinh.

Frontier có 2.070 đề xuất 0, STOP chặn 287 (13,86%), $\sum d_0=0,3928$, $\sum d_1=0,001808$, trung bình $w_0=0,001458$ trên 3.035 bước có điểm NonStop dương. Không lần nào chuyển 0 hoặc 1. KL delay 0,0106, KL sàn 156,62, thời gian 645 giây. So với partner có 48 lượt đổi lịch, 20 đổi văn bản, 1 cứu hit, 3 mất hit và 12 đổi nhóm giữa hai đáp án đúng. Thêm ba nhóm ở covqa_001, 015, 062 và mất một ở covqa_004. Mất một trong tám nhóm vàng của câu 004 gần như triệt tiêu lợi ích thêm nhóm ở các câu có 29, 12 và 20 nhóm vàng. ΔRecall với partner +0,143 [−0,968, +1,143], ΔEH đối đầu +0,0619 [−0,0667, +0,1952].

**Độ nhạy của dấu vượt EGI.** ΔEH +0,0151 [−0,1871, +0,2468]. Bảy câu thắng, sáu thua, 17 hòa. Lần lượt bỏ riêng câu 015, 033 hoặc 049 thì ΔEH còn −0,0324, −0,0074 hoặc −0,0534. Đây là phân tích độ nhạy, giữ cả 30 câu trong điểm chính. ΔRecall với TLC10 có CI [−2,657, +1,679]. So với Det giảm 5 hit, trong đó riêng covqa_096 mất 4. A3 trượt dù ước lượng điểm ΔAccuracy chỉ −2,083.

**Điều cần phân biệt ở thí nghiệm kế tiếp.** [Kiểm tra riêng trên trace](../../../results/modal_pcd_v3/audits/frontier_mechanism.json) cho thấy sàn mới thấp hơn 0,05 ở 5.647/5.659 bước bật sàn và ở 2.997/3.009 bước sàn thực sự nâng xác suất. Cả 48 điểm phân kỳ đầu tiên đều có sàn thấp hơn, 47 tại vị trí 0 và 47 lần L được ghi muộn hơn. Trung bình vị trí 0 được ghi muộn 2,30 bước trên 240 lượt. Do đó dữ liệu hỗ trợ giả thuyết giảm ép ghi token đầu. Chưa chứng minh rằng điểm độ mới chọn đúng thời điểm hơn một hằng số nhỏ hơn.

### Đối chứng A30 cùng seed 101

[Runner A30](../../../scripts/pcd_a30.py) · [Kết quả kiểm tra](../../../results/a30_pcd/audits/101_boost.json) · [Tải và chấm](../../../scripts/fetch_pcd_a30.sh). A30 dùng PyTorch 2.9.1+cu128 và Transformers 4.57.3, L4 dùng 2.6.0+cu124 và 4.57.6. Cùng revision LLaDA, BF16, 32 NFE, 8 lượt. Do GPU dùng chung, A30 chia phần tính phân phối theo hai hàng, sau đó rút token một lần trên batch 8. [Kiểm thử](../../../tests/test_llada_rank_chunks.py) đối chiếu cả tensor xác suất, token và RNG sau lấy mẫu. Đã qua 36 kiểm thử CPU trên máy chủ. Đây không phải kiểm định tương đương số học giữa hai GPU.

| A30 | Hit | Acc (%) | Recall (%) | Nhóm | ΔEH với EGI lưu sẵn | Cận dưới ΔAcc |
|---|---:|---:|---:|---:|---:|---:|
| NonStop | 162 | 67,50 | 8,496 | 53 | −0,0387 | −7,92 |
| Boost | 164 | 68,33 | 8,774 | 54 | −0,0351 | −6,67 |

Trên A30, Boost có 1.961 đề xuất 0, STOP chặn 260 (13,26%), $w_0$ trung bình 0,001868 khi NonStop dương, $\sum d_0=3,117$ và $\sum d_1=0,002058$. Chỉ chuyển một lần. Thời gian 420 giây, peak allocated 16,64 GiB. So với NonStop cùng máy, 23 lịch khác nhau, 7 văn bản đổi, 2 hit được cứu và 4 lần đổi giữa các nhóm đúng. ΔAccuracy +0,833 [0, +2,083], ΔRecall +0,278 [0, +0,833], ΔEH +0,0333 [0, +0,1000]. Toàn bộ một nhóm tăng thêm đến từ covqa_015. Hai hit cứu được ở covqa_091 và covqa_100 đều thuộc nhóm đã có. Không diễn giải đây là hiệu quả của việc tăng hệ số từ 1 lên 7 vì đối chứng A30 là NonStop, phép so sánh hệ số trực tiếp dùng joint và boost trên L4.

**Vì sao tách máy.** NonStop cùng seed trên hai môi trường khác 99/240 dãy token, 24 lịch ghi, 97 văn bản và 72 nhãn nhóm gồm cả nhãn sai. Sai khác do toàn bộ môi trường có thể lớn hơn chênh lệch giữa phương pháp. Không quy riêng cho kiến trúc GPU. Boost trên A30 cao hơn TLC10 lưu sẵn 0,093 điểm recall nhưng trượt A3 và EH, dấu vượt TLC10 không giữ trên L4. Không gộp A30 vào seed thứ hai.

## 4. Quyết định về phương pháp

**Không mở seed 202/404 cho sáu biến thể.** Frontier là ứng viên để nghiên cứu tiếp về thời điểm ghi. Hiện chưa có phương pháp đủ ba mục tiêu. Ở seed này LFstart2 lưu sẵn cho recall tốt hơn mọi bản PCD được thử, song cận dưới ΔAcc vẫn −7,92 và ΔEH với EGI vẫn âm. HeadStrat cho bằng chứng mạnh hơn về cơ chế giảm trùng khi được phép liên kết các lượt, điều nằm ngoài ràng buộc iid.

**Thử nghiệm phân biệt hai giả thuyết.** Trên các lịch sử cố định của partner, đặt $p_i^0$ là xác suất L trước sàn, $\ell_i$ là khối lượng LEX, $\eta_i$ là sàn thích nghi. Tìm một sàn hằng $c$ ghép theo cùng tổng xác suất tăng thêm

$$
\sum_i [c\ell_i-p_i^0]_+ = \sum_i [\eta_i\ell_i-p_i^0]_+ .
$$

Chỉ xét các bước được phép dùng sàn. Vế trái liên tục, không giảm, bằng 0 tại 0 và ít nhất bằng vế phải tại 1. Có nghiệm, chọn nghiệm nhỏ nhất bằng chia đôi. Ước lượng trên dữ liệu phát triển, khóa trước khi dùng seed mới. So sánh sàn hằng và Frontier với nhánh delay tắt ở cả hai, sau đó thêm delay vào đúng một phép đối chiếu riêng. Báo cáo lại khối lượng thực tế sau khi lịch sử phân kỳ. Phép ghép này chỉ kiểm soát tổng khối lượng trên lịch sử tham chiếu, không làm cho hai phân phối thời điểm giống nhau. Nếu sàn hằng tái hiện mức tăng, chưa có căn cứ gán lợi ích cho tín hiệu novelty. Không dùng nhãn để chọn động giữa các luật.

## 5. Kiểm tra chi phí và hiện trạng

Lúc 03:06 ngày 22/12/2026 (UTC+7), không còn app Modal đang chạy trên ba tài khoản. Theo báo cáo theo giờ, sáu app PCD v3 khoảng 0,953 USD, các app mang tên HeadStrat khoảng 4,670 USD. Tính cả bước chấm, tải bổ sung và kiểm tra gắn với hai nhóm job, tổng tạm tính khoảng 5,62 USD. Con số HeadStrat gộp cả các lần thử và các seed bổ sung nên vượt mức 4 USD ghi trong kế hoạch ban đầu của riêng HeadStrat. Giá trị theo giờ có thể cập nhật muộn.

| Tài khoản | Compute tháng này (USD) | Tổng đo trước miễn giảm (USD) | Phải trả sau điều chỉnh (USD) |
|---|---:|---:|---:|
| modal-account-3 | 29,69 | 33,33 | 0 |
| modal-account-1 | 5,23 | 8,30 | 0 |
| modal-account-2 | 5,11 | 9,77 | 0 |

Mốc 30 USD được theo dõi theo chi phí vòng thí nghiệm và compute từng tài khoản. Tổng compute tháng của ba tài khoản đã vượt 30 USD từ trước vòng này. Tổng đo trước miễn giảm ở tài khoản chính bao gồm lưu trữ và lưu lượng mạng. Không nên mở thêm GPU trên tài khoản này trước khi hạn mức được làm mới.
