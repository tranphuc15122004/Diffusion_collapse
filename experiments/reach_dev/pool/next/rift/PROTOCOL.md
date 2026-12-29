# RIFT v1 | Kế hoạch phân tích trước lần chạy B200

Bản khóa dùng gói b200_rift.tar.gz, SHA-256 7770443a9f459fd45b7da1abe14db983e678f5057a88a52a061471811d092dcc. Dấu manifest là 9d980e72c64e528852fe1eda7951906827a885a8525912f5c02a0c3fbc52cae0. Tên RIFT là tên chạy thử.

## Đơn vị và tập dữ liệu

Một ô là một cặp model và prompt, gồm tất cả phương pháp cho prompt đó. Luôn lấy 8 mẫu mỗi seed. LLaDA-8B-Instruct và Dream-v0-Instruct-7B dùng adapter và phiên bản của gop3. Chỉ ID và nội dung prompt vào worker. Câu hỏi QAMPARI thêm yêu cầu lấy một đáp án như đợt trước. ID làm seed, không dùng nhãn trong giải mã.

| Mã | Số prompt mỗi model | Seed | Vai trò |
|---|---:|---|---|
| A | 301 | 1402 | QAMPARI dev cũ để giải thích cơ chế. Không dùng B lần nữa. |
| open | 30 | 1402 | Infinity-Chat dev, kiểm tra định tuyến và tốc độ. |
| Q | 496 | 909, 1010 | Đánh giá chính trên phần còn lại của QAMPARI test. |
| covtest | 95 | 404, 505, 606, 707, 808 | CoverageQA, so sánh với các bản cũ. |
| inftest | 50 | 404, 505, 606, 707, 808 | Infinity-Chat, kiểm tra tác động lên đầu ra dài. |

Q loại các ID và câu hỏi chuẩn hóa trùng với danh sách QAMPARI cũ hay hai phần A, B. Q gồm 200 câu wikidata_comp, 199 wikidata_intersection và 97 wikitables_composition. Điều này thay đổi độ khó và cấu trúc, không so mức tuyệt đối với 500 câu simple như thể cùng phân phối. Không khẳng định chưa từng thấy bất kỳ thực thể hoặc bí danh nào. Hai bộ covtest và inftest từng dùng để đánh giá các phiên bản trước. Nhãn chỉ được dùng trên Mac khi chấm. Fast lấy 32 ID đầu của A và 3 ID đầu của open sau sắp xếp SHA-256. Không dùng điểm fast để chỉnh thuật toán rồi tính chung các ô từ nhiều phiên bản.

## Thiết kế và đối chứng

- scout, x16, light, fast dùng mã khóa. Tên fast của decoder và chế độ fast của lịch chạy độc lập với nhau.
- prefix96 dùng cây 96 hàng mới, tối đa 24 ứng viên, chấm Conditions theo batch trước khi giữ 16, chấm theo bốn thứ tự danh sách. prefix77 dùng tối đa 77 hàng và cùng hai bước cuối với rift.
- Các nhánh hai chiều bắt đầu bằng tối đa 48 hàng mới, giữ tối đa 16 đáp án. Giữ tối đa hai token đầu nếu phần lớn ứng viên chia sẻ tiền tố ứng viên đứng đầu. Sau tiền tố, giữ một ô trống bên trái. Với cùng chiều dài canvas, một hàng đối chứng và 12 hàng can thiệp thử bốn token ở mỗi trong ba vị trí bên phải. Chọn một vị trí. Ghép bốn token ở đó với hai token khả dĩ cho mỗi ô trống, rồi dùng hai lượt tám hàng để hoàn thiện. Tổng tối đa 77 hàng tìm kiếm mới. Khi gộp hai đường đề xuất, chuẩn hóa điểm mỗi đường riêng và dùng trọng số 0,75 và 0,25. Điểm này là heuristic. Không diễn giải như xác suất chung của dLLM.
- random chọn vị trí bằng hash ID. entropy chọn entropy cao nhất. ig chọn mức giảm entropy trung bình của ô trống. kl chọn độ lệch KL trung bình ở ô đó. unfiltered tối đa hóa số token khác nhau kỳ vọng mà không trừ những token đã có. recover trừ tập token của cây. Mỗi đối chứng dùng cùng các probe. Các nhánh này giữ cùng bước tự chấm như prefix96. left chọn như recover nhưng dùng phân phối ô trống khi che anchor. delete thực hiện phép xóa tương tự với toàn bộ các bước của rift. Thông tin bên phải chỉ bị xóa ở thao tác đọc ô trống, không bị xóa khi hoàn tất đáp án.
- mask bổ sung vào recover một lượt mask tại vị trí rẽ đầu tiên khả dụng trên từng đáp án nhiều token, tối đa 16 hàng. Cộng 0,25 lần log xác suất tái dựng bị chặn dưới ở -6,9 vào điểm kiểm tra. Đáp án một token giữ điểm cũ. rift bổ sung phân bổ xác suất với r là sigmoid của điểm kiểm tra, chặn đầu vào trong [-12,12]. Tối đa hóa tổng r_i nhân [1-(1-q_i)^8] trong khi tổng r_i q_i không thấp hơn phân phối của chính nhánh mask trên cùng danh sách. Dùng tìm kiếm nhị phân hai lớp, quay về phân phối cũ nếu vi phạm điều kiện số học. Đây là giới hạn trên điểm đại diện chưa hiệu chỉnh, không chứng minh Acc hay R@8 thực tăng và không phải cam kết giữ Acc của X16.
- Khi định tuyến dài hoặc thiếu hai ứng viên, phương pháp quay về SCOUT. Thời gian seed đầu tính cả chi phí định tuyến và fallback. Các seed sau chỉ tái dùng mẫu của SCOUT khi cùng decoder, không có hàng bù và seed đầu khớp. Báo cáo riêng tỷ lệ dùng cây. Các nhánh open và inftest chỉ có scout, x16, prefix96, rift.
- Thứ tự chạy các phương pháp được xáo theo hash của ID và tên phương pháp. Mỗi phép đo thời gian seed đầu thực hiện riêng, đồng bộ CUDA, bao gồm cả dựng bảng và 8 mẫu. Ghi số forward, hàng và token thực bằng hook. Hạn mức tìm kiếm bằng nhau không có nghĩa là thời gian, số token hay tổng chi phí bằng nhau. Nếu chạy nhiều worker, giữ nguyên số worker và ghi GPU, MPS, phiên bản thư viện. Đo riêng một worker trước khi đưa ra claim độ trễ tuyệt đối.

## Quyết định trước khi đọc kết quả

1. Điểm chính cho cơ chế trên Q là net ở pool của recover trừ left trên cả hai model. Net tính bằng 100 lần trung bình theo câu của số nhóm đúng lấy thêm trừ số nhóm đúng mất đi, chia số nhóm tham chiếu. Báo cáo phần thêm, phần mất và khoảng 95% riêng. Nếu khoảng chứa 0, không kết luận hiệu ứng được xác nhận trên model đó.
2. Để quy lợi ích cho việc loại phần đã có trong cây, xem recover so với unfiltered. Kiểm tra thêm entropy, ig, kl, random và prefix96. So sánh rift với delete và prefix77 để xác định hiệu ứng còn tồn tại sau tự chấm và sampling hay không. Tất cả đều báo cáo, không lấy phương pháp tốt nhất trên Q thay cho rift.
3. Đánh giá phương pháp bằng Acc, R@8, số nhóm đúng và tỷ lệ câu có lượt đúng trên toàn bộ câu. Mục tiêu là Acc và R@8 đều tăng so với SCOUT trên cả hai model, không giảm so với X16 và đạt tốc độ trung vị ít nhất 4 lần SCOUT trên QA. Chỉ mô tả cải thiện đáng tin cậy cho chênh lệch có khoảng ghép cặp nằm trên 0. Báo cáo riêng CoverageQA. Nếu lợi ích chỉ có ở pool thì chỉ kết luận về khả năng tìm ứng viên.
4. Trên Infinity-Chat báo cáo SVP, số cụm hợp lệ, phần cặp hợp lệ, lặp 4-gram, độ dài và chi phí. Không suy ra lợi ích đầu ra dài từ QA. Nếu hầu hết đi theo SCOUT thì nêu rõ phạm vi.
5. Dùng scorer chuẩn hóa theo nhóm của repo. Trung bình các seed trong mỗi câu trước, bootstrap 10.000 lần theo câu. Các khoảng là khoảng biên riêng, không hiệu chỉnh cho việc xét nhiều nhánh. Phân tích khám phá ngoài tương phản chính phải được gọi đúng như vậy.

## Chấm trên Mac

Chạy từ thư mục gốc Diffusion_collapse với môi trường bienkieu_env sau khi tải tệp về.

    PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore -m experiments.reach_dev.pool.next.rift.report ~/Downloads/ket_qua_rift.tar.gz

Mã kiểm manifest, ID, seed, độ đầy đủ, kích thước nhóm, chi phí và ma trận cosine. File kết quả được ghi cạnh tệp nguồn, trong thư mục theo chế độ và hash. summary.csv chứa các trung bình cùng trung vị thời gian. paired.csv chứa chênh lệch và khoảng ghép cặp. discovery.csv tách phần thêm và phần mất trước và sau chấm. Nếu chỉ chạy fast, điểm open là số chuỗi khác nhau, chưa phải SVP. Chỉ full sinh ma trận BGE-M3 trên inftest.
