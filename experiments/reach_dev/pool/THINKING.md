# Phân tích từ gốc (2026-12-23)

## Mục tiêu thật
Có một kết quả về dLLM đủ chắc để viết bài: nhiều câu trả lời đúng khác nhau hơn mà không đổi bằng độ chính xác, và giải thích được vì sao.

## Niềm tin
- FACT: một stop cách token đầu 1–2 ô làm mất khoảng nửa entropy của nó (can thiệp trực tiếp, 50 câu).
- FACT: đẩy stop ra xa bằng thứ tự (51% → 3%) không làm điểm tốt lên (800 ô).
- FACT: xác suất của LLaDA không phân biệt được đáp án phụ đúng hay sai (AUC 0,50); câu hỏi Có/Không thì được (0,74).
- FACT: thêm phán quyết vào lúc sinh trả lại 2,00 điểm Acc [0,75, 3,38] ở cùng số nhóm (600 ô).
- ASSUMPTION: gỡ tường stop là đủ để hơn M3 → sai.
- ASSUMPTION: chỉ dLLM mới chấm được câu chưa viết xong → đúng một nửa: LLaDA cần ô che; chưa thử trên autoregressive.
- INHERITED RULE: M3 giữ luật token và không thêm forward → giữ cho M3; V1 phải là một method riêng, nếu không sẽ mất câu chuyện "chỉ đổi thứ tự".
- INHERITED RULE: không chỉnh gì trên test_unseen → giữ.
- TO VERIFY: lợi ích còn lại trên câu mới, prompt chat và Dream.

## Nguyên nhân gốc
Các lượt giống nhau vì token đầu bị chốt vào mode. Mở nó ra thì thêm cả đáp án đúng lẫn sai, vì luật giải mã không biết cái nào đúng. Thiếu thông tin đúng/sai, mọi núm chỉnh chỉ đổi độ chính xác lấy độ phủ.

## Phương án dựng lại từ dữ kiện
1. V1: thứ tự mở token đầu, phán quyết của chính model chọn, các lượt độc lập.
2. Thân chung + phân bổ: chấm mọi ứng viên một lần rồi chia lượt; mạnh hơn nhưng ghép các lượt.
3. Bài phân tích: tường stop và giới hạn của việc chỉ đổi thứ tự; không cần method thắng.

## Làm mạnh lên
Phương án tốt nhất: 1. Giá trị 2/3 · Độ phủ 1/3 · Độ bền 1/3 · Tự chủ 3/3 → yếu nhất: độ phủ và độ bền, vì mới có một model, một prompt, 50 câu cũ.
Việc nên làm: bộ câu hỏi nhiều đáp án mới (độ bền); Dream và prompt chat (độ phủ); đối chứng prompt "hãy liệt kê" (chặn phản biện dễ nhất).

## Niềm tin rủi ro nhất → phép thử rẻ
Phán quyết vẫn có ích trên câu chưa từng thấy. Thử: khoảng 200 câu mới × 2–4 seed, chỉ ba nhánh m3, m3b_s, m3b_v. Đi tiếp nếu m3b_v − m3b_s có CI Acc > 0. Dừng nếu ước lượng dưới 0,5 điểm.

## Nói đơn giản
Model hay lặp lại một câu trả lời quen. Ta cho nó mở rộng lựa chọn ngay từ chữ đầu tiên, rồi hỏi chính nó xem lựa chọn đó có đúng không. Cách này giúp thật trên các câu cũ, và cần thử trên câu mới.

## Việc tiếp theo
- Quyết định trước 2026-12-29 (đề xuất, vì hạn ARR là 2027-01-04).
- Nếu được: 1) Dream và chat, 2) prompt liệt kê và OSE làm đối chứng, 3) viết bài theo trật tự nguyên nhân → giới hạn → lối ra.
- Nếu không: viết phương án 3.
- Ngừng: sửa thứ tự M3 trên câu trả lời ngắn; chỉnh thêm HNR.
- **Bước đầu tiên (≤ 30 phút):** chốt với partner việc V1 đổi luật của một token và thêm khoảng 10 hàng ngắn mỗi câu.

— Powerful Thinking · @patricklee90
