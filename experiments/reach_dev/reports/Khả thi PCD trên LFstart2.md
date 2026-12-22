# PCD có đủ cơ hội can thiệp trên LFstart2?

**Kết luận trên 1.440 lượt đã lưu.** Với phép ghép giữ nguyên quỹ đạo LFstart2 đến lần đổi hành động đầu tiên, nhánh mặc định `pcd` của commit `d04754c` chỉ có 44 lượt có thể thay đổi. Dù cứu được cả 15 lượt sai và giữ nguyên mọi lượt đúng, cận dưới ΔAccuracy so với Det chỉ đạt −5,000 điểm. **Loại phương án chỉ chuyển 11→10 khỏi ưu tiên chạy diện rộng cho mục tiêu này.**

[Đề xuất bốn nhóm PCD 0.2](<Hoàn thiện phương pháp PCD.md>) có 834 lượt có thể đổi, trong đó 249 lượt sai. Có cách gán lại nhãn qua đồng thời A3, equal-hit với EGI và recall với TLC10. Tuy nhiên, cách gán dựa vào nhãn thật, tập trung vào vài câu và giả định không mất hit. **Nên kiểm tra tín hiệu và rủi ro trên những trạng thái đã lưu trước khi chạy sinh đầy đủ.**

Đây là phân tích điều kiện trên mẫu DEV của LLaDA. Không có kết quả sinh PCD trong báo cáo. Không dùng gọi mô hình, không đổi bộ chấm, không mở tập test. Các trần dưới đây không giới hạn mọi mẫu mới từ một lần chạy độc lập.

## 1. Hai luật khác nhau dù tên phiên bản dễ nhầm

Trong [sampler của partner](../../../src/pcd_sampler.py#L1288), `PCD_VERSION="0.3"`, cấu hình chính [dùng conditional_qz](../../../scripts/run_pcd_b200.py#L148). Tên 0.2 ở đầu tệp không xác định hành động. Đặt L là MASK trái nhất trước STOP đầu, R là vị trí kế bên còn MASK trước cùng biên. Hai chữ số chỉ báo có chọn L và R ở bước này hay không.

| Luật | Hành động được đổi trên đường gốc | Đặc điểm |
|---|---|---|
| 0.3 mặc định của partner | 11→10 | Giảm ghi chung, giữ nguyên luật của nhóm không chọn L. [Ba nhóm trong mã](../../../src/pcd_sampler.py#L1288) là 11, 10 và toàn bộ 01∪00 |
| 0.2 bốn nhóm đề xuất | 11→10 và 01→00 | Thêm khả năng hoãn riêng R khi L chưa được chọn. Nhánh mới cần ít nhất 6 MASK để còn cơ hội ghi trái trước ở bước tiếp theo |
| [0.3 wide_simplex](../../../src/pcd_sampler.py#L929) | Có thể phân phối lại bên trong hai lớp có và không chọn L | Nếu hệ số phạt rủi ro bằng 0 thì chỉ đổi 11→10. Nếu dương, cả phân phối vị trí đồng hành có thể đổi. Đây là một ablation riêng |

LFstart2 và bản chỉ giữ sàn trùng về công thức khi cùng cấu hình. [LFstart2](../leftloop/policy.py#L9) lấy trọng số ở MASK trái nhất, dùng sàn bình phương với η = 0,05 từ t = 2, CP15 + Risk18. Điều này cho p(L) = max(p₀, 0,05ℓ_L) sau hai bước đầu theo [solver cũ](../../../src/rcd_sampler.py#L526) và [solver mới](../../../src/pcd_sampler.py#L770). Lịch LLaDA ghi hai vị trí mỗi bước, 64 vị trí, 32 bước. Hai bộ lấy mẫu có thể tiêu thụ số ngẫu nhiên theo thứ tự khác. Cùng seed không bảo đảm khớp từng vị trí. Không áp trần cho bản đổi sàn, đổi prior, Dream hoặc bộ prompt khác.

## 2. Đối chiếu dữ liệu gốc

Đọc 720 bản ghi của LFstart2, Det, EGI và TLC10. Mỗi nhánh có 30 câu × 6 seed × 8 lượt. Đối chiếu revision `08b83a6`, mã câu, seed từng câu, số nhóm chuẩn, số lượt và NFE. Kiểm tra LFstart2 thực sự ghi hai vị trí mỗi bước, không còn MASK. 28 ô LFstart2 có mã phiên bản cũ trong phần đầu seed 101 và 152 ô thuộc phiên bản sau, phù hợp với hai đoạn lưu ở đợt refine. Phân tích giữ cả hai theo bộ số dự án.

Dùng [đúng cách chấm ghép cặp](../leftloop/audit.py#L93) và bootstrap 5.000 lần theo 30 câu, seed thống kê 42, lấy trung bình seed trong từng câu trước khi bootstrap. Cả giá trị trung bình và hai đầu CI của bốn đại lượng dưới đây khớp [bảng gốc](../lf_research/ca_six_pairs.csv) tới năm chữ số thập phân.

| Chỉ số LFstart2 | Trung bình | CI 95% |
|---|---:|---:|
| ΔAccuracy với Det, điểm % | −1,38889 | [−5,97222, +3,19618] |
| ΔRecall với Det, điểm % | +3,84286 | [+1,94035, +6,25985] |
| ΔEqual-hit với EGI, nhóm | −0,09576 | [−0,25095, +0,05656] |
| ΔRecall với TLC10, điểm % | +1,10547 | [−0,04247, +2,56086] |

LFstart2 có 999 hit, Det có 1.019. A3 cần **cận dưới** ΔAccuracy ≥ −3 điểm và Recall@8 tăng so với Det. Chênh lệch trung bình đã nằm trong 3 điểm. Vấn đề là chênh lệch theo câu. Không thể lấy 2,972 điểm thiếu ở cận dưới nhân với 1.440 rồi coi đó là số hit cần cứu.

## 3. Đếm đúng các lượt có thể thay đổi

Trước bước t đánh từ 0, vị trí còn che khi `order > t`. Chỉ lấy STOP từ ID 126081 và 126348 đã ghi ở `order ≤ t`. Hành động hiện tại có `order = t+1`. Quét độc lập theo thời gian và theo tọa độ cho cùng danh sách sự kiện. Vì không tái che, một cặp hiện còn mở trước biên cũng còn mở ở các bước trước. Có tối thiểu năm hàng từ t = 4. Xét 11 ở t = 4…30 và 01 ở t = 4…29.

| Nguồn thay đổi | Số sự kiện | Lượt riêng biệt | Lượt sai | Lượt đúng trùng nhóm | Lượt trong ô EGI ≥ 2 hit | Lượt sai trong các ô đó |
|---|---:|---:|---:|---:|---:|---:|
| 11 | 44 | 44 | 15 | 27 | 28 | 5 |
| 01 | 818 | 797 | 234 | 504 | 555 | 61 |
| Hợp hai nguồn | 862 | **834** | **249** | **525** | **578** | **66** |

Có 7 lượt thuộc cả hai nguồn. 834 là trần 57,92% lượt, chưa xét top-2 LEX, độ biến thiên, kiểm tra phần dư, điều kiện STOP và xác suất thật sự chuyển hành động. Trong 525 lượt đúng trùng nhóm, 461 nằm ở ô EGI có ít nhất hai hit. 257 trong số này có một nhóm khác từng thấy trong bốn phương pháp tại chính ô đó nhưng chưa có trong tám lượt LFstart2.

**Vì sao chỉ đếm nguồn?** Tại lịch sử còn trùng, lấy tập theo luật sau sàn P. Nếu rơi vào nhóm nguồn i1 thì chuyển với xác suất uᵢ = 1 − zᵢ/ρᵢ, lấy lại tập theo luật nhóm i0. Dùng chung ngẫu nhiên token trước khi hai đường tách. Phép ghép này cho đúng luật mới. Khi chưa gặp nguồn, hai đường còn trùng. Sau lần đổi đầu, cho phép mọi kết quả còn lại. Cách ghép này khác việc chạy hai chương trình với cùng số seed.

## 4. Trần của A3 và equal-hit

Với một tập lượt có thể thay đổi, cứu mọi lượt sai và giữ mọi hit cũ cho cận trên của từng mẫu bootstrap ΔAccuracy, vì mỗi câu có trọng số không âm. Suy ra cận trên cho phân vị 2,5%. Để tối đa hóa equal-hit, giữ nguyên nhãn ngoài tập, thử mọi số hit thay thế, luôn thêm hit vào nhóm có tần số thấp nhất. Tại cùng tổng hit h và m = min(h, h_EGI), lợi ích biên của nhóm đang có c hit là C(h−c−1,m−1)/C(h,m), giảm theo c. Tính lại cả hai vế khi m thay đổi. Xét cả ô LFstart2 dưới hai hit. Ô EGI dưới hai hit luôn cho hiệu bằng 0.

| Trên sáu seed | Cận dưới ΔAcc tốt nhất | ΔEH tối đa | ΔEH tối đa nếu giữ số hit từng ô |
|---|---:|---:|---:|
| 11 duy nhất, mặc định partner | **−5,000** | +0,01124 | −0,00057 |
| 01 duy nhất trên nền LFstart2 | +5,484 | +1,93587 | +1,78905 |
| Cả hai | +6,250 | +2,01408 | +1,86053 |

Hai dòng cuối cho phép gán bất kỳ nhóm chuẩn nào và cứu mọi lỗi. Chỉ dùng để kiểm tra khả năng về mặt cấu trúc. Lợi ích riêng của 0.2 so với phiên bản chạy thật của partner phải đo trên quỹ đạo xuất phát từ chính bản partner.

**Trần chặt hơn cho 0.3.** Với cấu hình chính, θ = 4w ≤ 2, nên uᵢ ≤ 1 − exp(−2) ≈ 86,47%. Khi đó, kể cả bỏ các điều kiện chặn và tối ưu nhãn sau khi biết tập lượt được đổi, trần của **kỳ vọng** ΔEH trên mẫu ghép chỉ là **−0,00317**. Nếu chỉ cho phép các nhóm đã xuất hiện trong bốn phương pháp trên cùng câu và seed, ngay cả đổi 100% nguồn 11 thì ΔEH tối đa là −0,02281. Bỏ hẳn yêu cầu năm bước cho các biến thể tín hiệu trực tiếp `ler/cab/const` chỉ thêm 4 lượt, nâng số lỗi có thể cứu lên 17 và cận A3 tốt nhất lên −4,792. Chỉnh β đơn thuần không giải được điểm nghẽn này.

**Riêng wide_simplex**, 1.406 lượt từng có cặp mở đủ lịch sử, kể cả các bước không chọn R. Đây là trần rất lỏng. Nhật ký cũ không cho biết lúc nào hệ số phạt khác 0 hay bao nhiêu xác suất thực sự bị chuyển. Không kết luận bản này đạt A3.

| Tập seed | ΔEH gốc | Cận ΔAcc gốc | Lượt 11 / hợp hai nguồn | Cận ΔAcc tốt nhất chỉ 11 |
|---|---:|---:|---:|---:|
| 101, 202 theo DEV | +0,02528 | −5,000 | 17 / 288 | −3,333 |
| 404, 505, 606 | −0,19163 | −6,111 | 22 / 421 | −5,417 |
| Năm seed bỏ 404 | −0,08713 | −6,667 | 34 / 693 | −5,669 |
| Cả sáu | −0,09576 | −5,972 | 44 / 834 | −5,000 |

[Chi tiết theo seed](../lf_research/pcd_opportunity_cohorts.csv) · [Các điều kiện hạn chế](../lf_research/pcd_opportunity_restrictions.csv)

## 5. Bốn nhóm cần đổi đúng loại lượt

**Khả năng cứu hit phân bố rất lệch.** Ở ba câu covqa_017, covqa_077, covqa_080, cả bốn phương pháp đều không có hit nào trên sáu seed. Ba câu này chiếm 90/249 lượt sai có thể đổi. Chỉ 45 trong 249 lượt sai có thể đổi nằm ở các câu LFstart2 có tổng hit thấp hơn Det. Có 585 lượt vốn đúng trong vùng can thiệp. Nếu tỷ lệ cứu trên 249 lượt sai là s và tỷ lệ làm hỏng trên 585 lượt đúng là l thì thay đổi số hit bằng 249s − 585l. Cần s > 2,35l để tăng tổng số hit. Cải thiện cận A3 còn phụ thuộc câu nào thay đổi.

| Câu | Hit LFstart2 / Det trên 48 | Lượt sai có thể cứu | Trong đó có sự kiện R ghi STOP | Trong đó có sự kiện R ghi token khác |
|---|---:|---:|---:|---:|
| covqa_109 | 32 / 48 | 10 | 1 | 10 |
| covqa_096 | 34 / 47 | 9 | 7 | 3 |
| covqa_100 | 39 / 47 | 2 | 2 | 0 |
| covqa_091 | 42 / 48 | 1 | 1 | 0 |

Một lượt có thể có nhiều sự kiện. Trong 818 lần 01, có 597 lần R ghi STOP. Đây là token đã rút của LFstart2, không cho biết e_R hay dấu kiểm tra rủi ro tại lúc chọn. Riêng covqa_109, cả 10 lỗi đều có sự kiện 01 ghi token khác STOP. Nếu tại các trạng thái ấy e_R thực sự bằng 0 và chi phí các vị trí thay thế khác nhau, điều kiện rủi ro của bản bốn nhóm chặn nhánh mới theo [mục 3 của đề xuất](<Hoàn thiện phương pháp PCD.md>). Ưu tiên kiểm tra dữ liệu này. Không đưa danh tính câu hay token sắp rút vào decoder.

**Hai mục tiêu cần hai loại thay đổi.** Nếu chỉ thay lượt sai bằng nhóm đã từng thấy ở chính ô câu–seed của bốn phương pháp, ngay cả phương án tối ưu cũng chỉ đạt ΔEH −0,02089. Nếu chỉ phân tán nhóm trong lượt đúng, cận A3 giữ nguyên −5,972. Bản bốn nhóm cần cứu hit và chuyển các hit lặp sang nhóm khác, hoặc tìm được nhóm chưa từng thấy ở ô đó.

**Một ví dụ chứng minh khả năng đồng thời.** Chỉ dùng những nhóm đã thấy trong bốn phương pháp tại cùng câu và seed. Ưu tiên cứu lượt sai ở câu có số hit chênh với Det âm nhất hiện tại, phá hòa bằng lợi ích EH. Sau khi đạt A3, chọn các hit lặp có thể thay bằng nhóm còn thiếu, tối đa một lần mỗi câu, theo lợi ích EH. Giữ nguyên EGI, Det và TLC10.

| Trạng thái gán nhãn giả định | Cận dưới ΔAccuracy | ΔEH | ΔRecall với TLC10 |
|---|---:|---:|---:|
| LFstart2 gốc | −5,972 | −0,09576 | +1,105 |
| Cứu 25 lượt, không mất hit | −2,917 | −0,05308 | +1,384 |
| Cứu 25 lượt và đổi nhóm 10 hit lặp trên 10 câu | **−2,917** | **+0,00247** | **+1,584** |

Đây là một ví dụ đủ, không phải số thay đổi tối thiểu hay kết quả của decoder. Có 19/25 lượt cứu nằm ở covqa_096 và covqa_109. Nếu khóa toàn bộ kết quả ở covqa_048 và covqa_096 vì [vấn đề chấm đã biết](../lf_research/correctness_aware_coverage.md), cùng thuật toán tìm được một ví dụ khác với 32 lượt cứu và 13 lượt đổi nhóm, cận −2,918, ΔEH +0,00127. Cả hai ví dụ đều rất sát 0, không hỗ trợ kết luận thắng thống kê.

## 6. Kiểm tra độ nhạy với tỷ lệ chuyển hành động

Giả sử tại mỗi sự kiện nguồn trên đường LFstart2, được phép đổi với xác suất r độc lập, gồm cả các bước có thể bị kiểm tra thật chặn. Lượt có n sự kiện được đổi với xác suất 1 − (1−r)ⁿ. Tính chính xác kỳ vọng tối đa của EH bằng cách liệt kê các tập lượt có thể đổi trong từng ô, tổng cộng 6.780 tập. Với A3, rút 5.000 bộ cơ hội cho mỗi mức r, seed mô phỏng 76021, cứu toàn bộ lỗi được phép cứu, không làm mất hit, kiểm tra lại phân vị trên đúng 5.000 mẫu bootstrap cố định. Hai kịch bản gồm tự do chọn nhóm chuẩn và chỉ cho phép nhóm đã thấy ở cùng ô. Trong kịch bản sau, ô chưa từng có hit nào ở bốn phương pháp không được tạo thêm hit.

| r giả định | Lượt được phép đổi kỳ vọng | Trần ΔEH kỳ vọng tự do / đã thấy | Số bộ có thể qua cận A3 trên 5.000, tự do / đã thấy |
|---|---:|---:|---:|
| 5% | 43,0 | +0,026 / −0,026 | 0 / 0 |
| 10% | 85,9 | +0,146 / +0,037 | 0 / 0 |
| 15% | 128,7 | +0,264 / +0,094 | 93 / 0 |
| 20% | 171,2 | +0,381 / +0,146 | 2.050 / 0 |
| 25% | 213,7 | +0,496 / +0,193 | 4.645 / 27 |
| 30% | 256,0 | +0,610 / +0,236 | 4.992 / 287 |
| 40% | 340,2 | +0,832 / +0,311 | 5.000 / 3.325 |

Các cột là trần riêng, có thể dùng cách gán khác nhau. Với r đồng nhất, trần ΔEH kỳ vọng đổi dấu ở khoảng 3,94% nếu tự do chọn nhóm và 7,03% khi giới hạn nhóm trong ô. Kết quả 0/5.000 chỉ là không thấy lần đạt trong mô phỏng. **Không diễn giải các tỷ lệ này thành xác suất PCD thắng, hoặc ngưỡng tối thiểu của trung bình r.** Luật thật ưu tiên đúng lỗi có thể cần ít chuyển hơn, ưu tiên sai có thể làm mất hit. Nếu r là cận trên cho từng xác suất chuyển, có thể ghép bằng cùng đồng xu để tập thực tế là tập con của tập mô phỏng. [Toàn bộ bảng độ nhạy](../lf_research/pcd_opportunity_stress.csv).

## 7. Quyết định trước khi dùng GPU

1. **Giữ 0.3 mặc định làm đối chứng.** Tránh dành ngân sách cho quét β hoặc hạ ngưỡng lịch sử khi phần duy nhất thay đổi vẫn là 11→10. Với mục tiêu hiện tại trên chính các lịch LFstart2, điểm nghẽn nằm ở tập hành động.
2. **Với bốn nhóm, đo trước các xác suất chuyển thật.** Nhật ký `ids`, `order`, `groups` và `lf_trace` thiếu phân phối theo vị trí. Khi có tài nguyên, phát lại các tiền tố LFstart2 đã lưu, cố định hành động và token, lưu theo lượt và bước số hàng, γ, phần dư, w, ρᵢ, zᵢ, Dᵢ₀, Dᵢ₁ và lý do tắt. Kiểm tra hai luật trùng ở β = 0. Bắt đầu seed 101 để phát hiện lỗi, kiểm tra lại 202 theo giao thức. Không dùng kết quả 404 để chọn ngưỡng.
3. **Tính lại trần sau lọc** bằng cách loại các sự kiện có uᵢ bằng 0 rồi thay r giả định bằng uᵢ thật. Nếu cứu hết những lỗi còn có thể đổi vẫn không qua cận A3, hoặc tối ưu nhãn trên tập còn lại vẫn không vượt EGI, dừng cấu hình cho tập lịch đó. Nếu qua, làm fork riêng 00 so với 01, và 10 so với 11. Đo hit cứu, hit mất và nhóm khác biệt ở cùng số hit. Một thay đổi thứ tự thành công chưa cho biết hướng đổi đáp án.
4. **Xác nhận bằng sinh thật** sau khi có dấu hiệu tích cực. Giữ [A3, B1 và C2 của Phase II](../../../docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md), tập prompt độc lập và đối chứng khớp KL, exposure. Không coi việc thêm seed trên 30 câu DEV là xác nhận độc lập.

### Tái lập

[Mã kiểm tra](../leftloop/pcd_opportunity.mjs) dùng JavaScript, không cần thư viện ngoài. Trên môi trường phân tích có bản sao thư mục dữ liệu, lệnh `node experiments/reach_dev/leftloop/pcd_opportunity.mjs /path/to/colab_runs > opportunity.json` xuất kết quả, gồm danh sách các thay đổi giả định tại `notes.target.moves`. Mã kiểm tra hai cách dựng lịch, tái tạo PCG64 của NumPy, đối chiếu cận và trung bình gốc, kiểm tra tính đơn điệu khi bổ sung quyền đổi. Lượt phân tích này thực hiện trong V8 của công cụ, dùng bản ghi đã lưu. Không chạy thí nghiệm trên máy Mac hay Colab. [Chi tiết từng câu](../lf_research/pcd_opportunity_prompts.csv) nằm trong workspace và theo quy ước dự án không được Git theo dõi.
