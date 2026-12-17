# 01. Đáp án nào còn tiếp cận được khi đổi decoder?

**Phạm vi hiện hành · v3.4.3 · 16/12/2026**

**Từ 17/12/2026.** [Khóa phát triển Phase II](04_PHASE_II_RESEARCH_LOCK.md) cố định tiêu chí thành công của ứng viên tiếp theo. Giữ nguyên RQ1–RQ3 và ba đóng góp dưới đây.

Giữ checkpoint, câu hỏi và ngân sách lấy mẫu cố định. Đo tập nhóm đáp án đúng mà decoder thực sự đưa tới người dùng. Sự khác nhau giữa hai tập là quan sát về hành vi ở ngân sách hữu hạn. Một đáp án vắng mặt chưa chứng minh mô hình không biết đáp án đó hay xác suất sinh bằng 0.

## Mạch lập luận trong 30 giây

Với cùng 100 lượt đúng trên Dream, hai decoder đạt 31 và 37 nhóm. Một lý do khiến phương án ít gặp khó xuất hiện là bộ chọn vị trí ưu tiên token có xác suất cao vừa được lấy mẫu. Bỏ thiên lệch này bảo toàn phân phối token tại vị trí được chọn. Thứ tự ghi vẫn ảnh hưởng đến ngữ cảnh và phần nội dung người dùng nhìn thấy. RCD kiểm tra xem tăng cơ hội ghi nội dung khi có cạnh tranh với token kết thúc có giúp tiếp cận thêm đáp án đúng hay không.

## Từ câu hỏi đến bằng chứng

| Câu hỏi | Phép đối chiếu chính | Kết luận tối đa ở mốc này |
|---|---|---|
| RQ1. Cùng mô hình, đổi decoder có đổi độ phủ? | B1-A, số lượt đúng, số nhóm, macro Recall@8, equal-hit | Có ví dụ khác biệt ở cùng tổng số hit. Kết quả phụ thuộc cách cân trọng số câu hỏi. |
| RQ2. Token nào được ghi? | Kernel, replay chung canvas và ứng viên, đối chiếu trong từng chế độ Det hoặc PL20 | Luật chọn độc lập bảo toàn phân phối cục bộ khi xác suất chọn dương. Replay lịch sử còn khác quy ước top-p. |
| RQ3a. Bỏ lọc theo token đã đủ chưa? | Strict TPP Det so với Strict TPP PL20, bổ trợ bằng PL15 riêng ở II-C | Tín hiệu về thứ tự, chưa đủ để quy nguyên nhân cho EOS. |
| RQ3b. Khi nào cạnh tranh với token kết thúc làm mất đáp án? | Cấm EOS đầu, displacement, fork cùng lịch sử và hai đối chứng RCD | Các chẩn đoán giải thích động cơ. Kết luận về nhóm đúng chờ F2/F3. |

RQ3a và RQ3b thuộc cùng một câu hỏi. Hai cơ chế có thể hoạt động trong cùng bước. Một token nội dung được ghi sớm cũng có thể khóa hướng trả lời dù không có EOS.

## Ba đóng góp

- **C1. Hiện tượng.** Tách tỷ lệ trả lời đúng khỏi mức tập trung trong câu trả lời đúng. D1 bổ trợ bằng so sánh trước alignment. Khác checkpoint không cho phép quy trọn khoảng cách cho decoder.
- **C2. Cơ chế.** D3 giải thích lọc token. D2 cùng phân rã content/stop trong D3 dẫn tới giả thuyết cạnh tranh vai trò. Ghi rõ phần nào là đồng nhất thức toán học, quan sát hoặc can thiệp.
- **C3. Phương pháp.** Một policy RCD với năm yêu cầu thiết kế trong [đặc tả](RCD_METHOD_SPEC.md). Bốn định lý hỗ trợ cùng đóng góp. Chỉ bổ sung kết luận phục hồi nếu nhóm đáp án thực tế và đối chứng ủng hộ.

## Khoảng trống nghiên cứu và bố cục

[Jeon et al.](https://arxiv.org/abs/2609.34509) nghiên cứu LCR/TPP, [Olausson et al.](https://arxiv.org/abs/2604.09921) nghiên cứu nhiệt độ thứ tự, [Che et al.](https://arxiv.org/abs/2610.24795) tách belief và sampler, [Fan et al.](https://arxiv.org/abs/2612.16437) phân tích suy giảm theo chiều dài. Cần xác định điều kiện việc kiểm soát biên cải thiện độ phủ đúng sau khi bỏ lọc theo token. Chưa khẳng định tính đầu tiên trong literature.

[Bản thảo](MANUSCRIPT_V3.4.3_DRAFT.md) đi từ mở bài → công trình liên quan → đại lượng cần đo → RQ1–RQ3 → RCD → kiểm chứng → giới hạn. Hình 1 trình bày hai cơ chế, hình 2 so sánh độ phủ, hình 3 phân tích replay, hình 4a–b tách thứ tự và cấm EOS đầu. Bảng 1 ghi sáu đối chiếu. Bảng 2 ghi giới hạn suy luận ở Phase II. Chỉ dựng hình 5 khi có số liệu RCD, kể cả kết quả âm. Ưu tiên đơn vị rõ ràng, bất định ghép cặp và trường hợp bất lợi.

[Đối chiếu bằng chứng](02_EVIDENCE_MAP.md) · [Giao thức và quy tắc quyết định](03_EXPERIMENTAL_PROTOCOL.md) · [Hồ sơ scope cũ](01_PROBLEM_SCOPE_AND_PAPER_STORY_V3.4.2.md)
