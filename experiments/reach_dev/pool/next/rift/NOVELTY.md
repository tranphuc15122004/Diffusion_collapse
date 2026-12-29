# RIFT v1 | Đối chiếu literature và quyết định thử nghiệm

## Kết luận

**Đáng chạy thí nghiệm sau khi thu hẹp đóng góp.** Ý tưởng ban đầu rằng dLLM có thể mở token ở bên phải, tìm kiếm theo nhiều thứ tự và kiểm tra lại bằng mask trùng đáng kể với các công trình có trước. Tên RIFT chỉ dùng để quản lý lần chạy. Câu hỏi có giá trị hơn là liệu mô hình có thể dùng một token bên phải để tìm lại những nhóm đáp án đúng cụ thể mà tìm kiếm bằng tiền tố bỏ sót, trong cùng hạn mức tìm kiếm hay không.

Phần khác biệt đề xuất nằm ở điều kiện chọn vị trí. Sau một lượt tìm kiếm tiền tố, ta đã biết những lựa chọn nào được đại diện. Với cùng câu hỏi, cùng token bên phải và cùng số ứng viên, việc thay đổi tập đã tìm được có thể thay đổi vị trí đáng mở nhất. Một tín hiệu chỉ đo entropy hay mức thay đổi phân phối không phân biệt được việc dồn xác suất về phương án đã có với việc mở ra lựa chọn mới. Đây là giả thuyết cần bác bỏ bằng dữ liệu. Chưa có cơ sở tuyên bố ưu tiên tuyệt đối hoặc dự đoán xác suất được nhận ở ACL.

## Các công trình có nguy cơ trùng cao

| Công trình | Đóng góp đã có | Hàm ý với bài này |
|---|---|---|
| [Order-Token Search, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.24/) | Tìm kiếm đồng thời thứ tự sinh và giá trị token. Ước lượng likelihood của hành động để cắt nhánh. | Tránh claim tìm kiếm đồng thời là mới. Cần cho thấy tiêu chí bổ sung phần còn thiếu cải thiện độ phủ đáp án hợp lệ. |
| [TReASURe](https://arxiv.org/abs/2509.23146) | Phân nhánh theo cả nội dung lẫn thứ tự mở mask, chấm trạng thái chưa hoàn chỉnh qua dự đoán thay thế. | Đây là đối thủ trực tiếp về phân nhánh. Cần đối chiếu cách chọn vị trí, ngân sách và mục tiêu cuối. |
| [Prism](https://arxiv.org/abs/2602.01842) | Tìm kiếm phân cấp, remask cục bộ, phân bổ lại tài nguyên và tự chấm các trajectory. | Không dựa vào tổ hợp search, prune và verify làm claim trung tâm. |
| [MEDAL, Findings EACL 2026](https://aclanthology.org/2026.findings-eacl.180/) và [UnMaskFork](https://arxiv.org/abs/2602.04344) | Tìm kiếm cây ở khởi tạo hoặc trên các hành động mở mask. UnMaskFork còn khai thác nhiều mô hình. | Lợi ích của search nói chung phải được tách khỏi lợi ích của can thiệp phải sang trái. |
| [Info-Gain Sampler](https://arxiv.org/html/2602.18176v1) | Cân bằng độ bất định trước mắt với mức giảm entropy của các vị trí còn lại. | Đây là lý do không dùng KL hay ảnh hưởng đơn thuần làm novelty. Trong gói có đối chứng đo mức giảm entropy tại đúng ô trống cần khôi phục. |
| [DEMASK](https://arxiv.org/abs/2604.02560) và [PUNT](https://arxiv.org/abs/2510.21961) | Đo phụ thuộc giữa vị trí để quyết định các token nào nên mở song song. | Ảnh hưởng có điều kiện đã có tiền lệ. Cần kiểm tra phần đóng góp riêng của việc trừ những lựa chọn đã xuất hiện. |
| [Reveal Policies](https://arxiv.org/abs/2612.37904) | Phân tích phân phối đáp án đạt được theo chính sách mở mask và giá trị của tín hiệu ngoài phân phối biên trong điều kiện ngân sách. | Không tuyên bố phát hiện chung về tác động của thứ tự lên phân phối đáp án. Phương pháp ở đây là một quy tắc xấp xỉ có thể đo. |

## Những cách giải thích cạnh tranh

- [The Flexibility Trap, ICML 2026](https://proceedings.mlr.press/v306/ni26e.html) đặt vấn đề giới hạn khám phá trong suy luận. [EGI](https://arxiv.org/abs/2609.34509) tách tác động của việc chọn vị trí khỏi thiên lệch do chọn token theo confidence. [Fork-dLLM](https://arxiv.org/abs/2609.39859) chuyển về thứ tự trái sang phải ở các bước chưa chắc chắn. Vì vậy cần giữ cả đối chứng prefix và entropy. Đặc biệt, nếu chỉ cải thiện khi so với vị trí ngẫu nhiên, bằng chứng cho cơ chế mới còn yếu.
- [A Tale of Two Temperatures](https://arxiv.org/abs/2604.09921) làm mềm chính sách remask và phân tích fork tokens. [Order-Space Exploration](https://arxiv.org/abs/2612.30508) thay đổi thứ tự rồi tổng hợp qua voting. [TAPS](https://arxiv.org/abs/2601.22629) can thiệp sớm trong denoising. Chỉ tăng đa dạng đường đi hoặc đếm số chuỗi khác nhau không trả lời được có thêm bao nhiêu đáp án đúng.
- [BMC](https://arxiv.org/abs/2604.16565) đánh giá tính nhất quán qua mask và tái dựng. [PDC](https://arxiv.org/abs/2608.25311) xem độ ổn định khi sinh lại từ prefix. Ở đây tái dựng một vị trí là thành phần phụ. Một cụm thông dụng có thể dễ tái dựng nhưng sai sự thật. Phải báo cáo riêng kết quả nhánh mask và recover.
- [Locally Confident, Globally Stuck](https://arxiv.org/abs/2604.00375) phân tích chất lượng và khám phá. [The Speed–Accuracy–Diversity Trilemma](https://arxiv.org/abs/2612.41707) nghiên cứu phối hợp token và khả năng bao phủ lời giải. Cần báo cáo đồng thời Acc, R@8, chi phí và phần đóng góp ở từng khâu. Cả tiêu chí tối ưu hóa lẫn trade-off tổng quát đều không đủ làm luận điểm mới.
- [Suffix Anchoring](https://arxiv.org/abs/2605.28181) cho thấy vị trí gần anchor có thể trở nên quá tự tin. Vì thế phép xóa thông tin bên phải chỉ thay đổi khả năng nhìn anchor khi đọc ô bên trái. Vị trí đã chọn và các anchor vẫn được giữ cho bước hoàn thiện sau đó.
- [SimpleStrat](https://arxiv.org/abs/2410.09038) đã dùng phân tầng cho các câu trả lời hợp lệ trên CoverageQA. [QAMPARI](https://aclanthology.org/2023.gem-1.9/) nhắm tới các câu hỏi có nhiều đáp án. Cách dùng ở đây yêu cầu một đáp án mỗi lượt, không truy hồi, tám lượt độc lập cho mỗi seed. Không so trực tiếp với điểm của hệ thống truy hồi và sinh cả danh sách.

## Cơ chế có thể kiểm chứng

Gọi S là các token tại ô trống đầu tiên sau tiền tố đang xét, lấy từ các ứng viên đã tìm được có cùng tiền tố. Với mỗi vị trí j bên phải, thử bốn token khả dĩ v, giữ các vị trí giữa chúng ở trạng thái mask. Đọc phân phối p(u | j,v) của ô trống bên trái. Điểm chọn j là

    R(j) = sum over u outside S and special stops of [1 - product over v (1 - p(u | j,v))].

Nếu rút một token độc lập cho mỗi anchor, hạng trong ngoặc là xác suất xuất hiện token u ít nhất một lần. Cộng các biến chỉ báo cho ta kỳ vọng số token khác nhau chưa có. Cách triển khai dùng hai token có xác suất cao nhất mỗi anchor để tạo đề xuất, nên đây là tín hiệu chọn vị trí gần đúng. Công thức không bảo đảm thu hồi đáp án đúng, cũng không đo trực tiếp số nhóm nghĩa. Hai đường sinh có thể gộp về cùng một đáp án và các câu sai có thể chiếm nhiều token mới.

Bài có thể dành một nửa nội dung cho việc định vị nơi mất đáp án qua các bước tìm kiếm, chọn danh sách và lấy mẫu. Nửa còn lại mô tả cách dùng thông tin phải sang trái để bù phần bị thiếu. Phép kiểm tra quan trọng là phần đáp án được thêm vào sau khi trừ các đáp án bị mất, so với cả prefix và can thiệp xóa. Dùng cùng chỉ số ở danh sách trước chấm, sau chấm và đầu ra thực. Nếu chỉ thấy tăng ở bước đầu, claim nên giới hạn ở khám phá ứng viên. Nếu thay đổi biến mất khi bỏ tối ưu sampling, chưa đủ bằng chứng quy cho đặc tính hai chiều.

## Phạm vi rà soát

Tra cứu theo tiêu đề, tóm tắt và tìm kiếm nội dung trên arXiv, ACL Anthology và PMLR. Các cụm tìm kiếm kết hợp masked diffusion, reveal policy, joint order-token search, branch, diversity, influence, information gain, suffix anchor, remasking, reconstruction, answer coverage và multi-answer QA. Đối chiếu thêm phần phương pháp trong tài liệu toàn văn của Info-Gain, TReASURe, Prism, EGI, BMC và Order-Space Exploration. Đây là rà soát có mục tiêu. Các nguồn arXiv có thể thay đổi. Chưa thấy cách chọn theo phần token còn thiếu kèm phép can thiệp này trong các nguồn đã kiểm tra. Kết luận đó không loại trừ một bài khác hoặc một phiên bản mới.

Các đối chứng entropy, IG và KL trong gói cô lập từng tín hiệu trong cùng một bộ giải mã. Chúng không tái hiện nguyên thuật toán EGI, Info-Gain, OTS hay TReASURe. Trước khi tuyên bố vượt các công trình đó cần đối chiếu implementation gốc, cùng nhiệm vụ và cách đếm chi phí. Tiêu chí đánh giá được ghi trong PROTOCOL.md.
