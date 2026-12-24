# Thẻ method trong pool

Mỗi thẻ: cơ chế, vì sao khớp insight, bài gần nhất, phép thử rẻ nhất, ngưỡng dừng. Trạng thái và thứ hạng nằm ở [README.md](README.md).
"Đầu" = token đầu của câu trả lời. "Tường stop" = token stop đã ghi gần đầu nhất. Bài gần nhất lấy từ vài lượt tìm, chưa phải kiểm tra tính mới đầy đủ.

## 0. Hướng dẫn đầu sau hai kết quả ngày 2026-12-23

**V1. M3 mở, phán quyết chọn (`m3b_v`)**
- Cơ chế: thứ tự của M3 (bản hai phía + sàn) để token đầu được ghi sớm, khi luật của nó còn đủ rộng. Mỗi lượt lấy token đầu theo q^0,5 × P(yes), trong đó P(yes) là câu trả lời của chính model khi mới thấy token đầu, phần sau còn che.
- Giữ: 8 lượt độc lập, thứ tự của M3, luật token ở mọi vị trí khác. Đổi: luật của **một** token (token đầu).
- Vì sao khớp insight: đổi thứ tự có tác động thật nhưng không biết đáp án nào đúng, nên chỉ trượt trên đường đánh đổi; phán quyết là thông tin mới (AUC 0,74 so với 0,50 của xác suất).
- Dùng tính chất của dLLM: chấm một câu trả lời chưa viết xong, phần sau để ô che. Đã kiểm trên LLaDA: bỏ ô che thì AUC tụt từ 0,73 xuống 0,53–0,58 với câu trả lời dài hơn một token. Chưa kiểm trên model autoregressive.
- Gần nhất: PRISM (2602.01842) tự chấm Yes/No trên LLaDA/Dream nhưng điền đủ câu trước rồi mới chấm, dùng để tỉa còn một đáp án; DiVR (2611.17320) chấm trạng thái còn che nhưng phải huấn luyện bộ chấm, cũng một đáp án; Prism-1 (2610.22066) là autoregressive và phải huấn luyện. Chưa thấy bài nào dùng để phủ nhiều đáp án đúng; mới tìm vài lượt, cần kiểm kỹ trước khi viết.
- Kết quả 2026-12-23 (LLaDA, few-shot, 50 câu cũ, 2 seed mới): nhóm +0,29 [0,11, 0,48] so với M3, Acc −1,00 [−3,75, 1,75]. Phần nhóm tăng đến từ q^0,5; phán quyết trả lại 2,00 điểm Acc [0,75, 3,38]. HNR vẫn phủ nhiều nhóm hơn (0,45), đổi lại các lượt bị ghép.
- Phải nói rõ khi viết: phá hai cam kết của bản M3 gốc, là giữ luật token và không thêm forward (thêm khoảng 8 hàng ngắn mỗi câu, so với 256 hàng).
- Hồ sơ: [m3plus/PREREG_VERDICT.md](m3plus/PREREG_VERDICT.md).

## A. Cải tiến M3: chỉ đổi thứ tự ghi, giữ luật token, 8 lượt độc lập, không thêm pass

**A1. M3 hai phía (`m3_left`)**
- Cơ chế: M3 chỉ phạt token stop vì che nội dung bên phải. Thêm phần ép các ô còn trống bên trái: Σ_h c_h·[1/(j−h) − 1/(B−h)], cùng trọng số 18.
- Khớp insight: một token stop cách đầu 2 ô làm entropy của đầu mất khoảng một nửa; M3 ghi đầu khi tường ở cách 1–2 ô trong 48% lượt.
- Gần nhất: SRD (2612.16437) né stop nhưng greedy, không đo đa dạng; `neighbor_bit` của RCD chỉ xét ô kề bên.
- **Kết quả 2026-12-23: không đạt.** Tường ≤ 2 giảm từ 51% xuống 3% nhưng Acc −3,5 [−7,75, 0,38], nhóm +0,02.

**A2. M3 + sàn cho ô trống trái nhất (`m3_floor`)**
- Cơ chế: xác suất ghi ô trống trái nhất ≥ 0,05 × khối lượng nội dung của nó, chiếu KL dạng đóng.
- Khớp insight: 6 seed cũ, LFstart1 hơn M3 cả Acc (+1,5) lẫn Recall (+1,15); 30% lượt M3 ghi nội dung khác trước đầu và chỉ đúng 56%.
- Gần nhất: LFstart2 của nhóm. **Kết quả: không đạt** (Acc −1,5, nhóm +0,03, đều không rõ).

**A3. M3 hai phía + sàn (`m3_both`)**: gộp A1 và A2. **Kết quả: không đạt ngưỡng** (nhóm +0,13 [−0,02, 0,28], equal-hit +0,16 [0,03, 0,29], Acc −1,5); giữ làm nền thứ tự cho V1.

**A4. M3 + dải bảo vệ hẹp (`m3_guard`)**
- Cơ chế: 3 ô sau ô trống trái nhất đợi đến khi ô đó được ghi. Bản cứng của A1.
- Khớp insight: cặp stop cuối cùng cạnh đầu gây 64% số nhóm bị mất nhưng chỉ đem lại 0,6/4,8 điểm Acc (Det, log cũ).
- Gần nhất: prefix17. **Kết quả: không đạt** (Acc −0,75, nhóm +0,05, đều không rõ).

**A5. Thân chung chính xác (shared trunk)**
- Cơ chế: khi thứ tự tất định và các token ghi ra đều là stop chắc chắn, 8 lượt có canvas giống hệt nhau; tính phần đó một lần rồi mới tách.
- Khớp insight: ở Det, câu trung vị có canvas trùng nhau suốt 32 pass. Ước tính 8 lượt tốn khoảng 54 pass thay vì 256 (chưa chạy).
- Cần thêm: đuôi của M3 phải tất định (đi cùng A7). Gần nhất: ForkGRPO (2610.19408), chỉ cho huấn luyện RL.
- Dừng nếu: trên Dream hoặc prompt chat, các lượt tách nhau trước nửa số pass.

**A6. Rủi ro không phụ thuộc thang D_t**
- Cơ chế: thay λ_t = 18/D_t bằng thang cố định theo ESS hoặc trần KL, để câu ngắn (D≈2) và chat dài (D≈36) chịu cùng mức nghiêng.
- Khớp insight: λ_t lệch 18 lần giữa CoverageQA và InfiniteChats. Dừng nếu: không giữ được SVP của M3 trên InfiniteChats.

**A7. Chỉ ngẫu nhiên ở chỗ thứ tự có tác dụng**
- Cơ chế: cố định thứ tự trong đuôi stop, chỉ ngẫu nhiên thời điểm các ô gần đầu chen vào.
- Khớp insight: 94–98% nhiễu thứ tự đều chỉ hoán vị các token stop. Gần nhất: OSE (2612.30508) dùng nhiễu toàn cục.
- Dừng nếu: dưới 80% nhiễu của PL15 rơi vào stop.

**A8. Đuôi xa nhanh, vùng gần chậm**
- Cơ chế: ghi nhiều stop xa mỗi pass ở đầu lịch, dồn pass tiết kiệm được cho đầu và các ô kề, mỗi pass một ô.
- Khớp insight: tường ở xa hơn 8 ô chỉ đổi entropy khoảng 8–13%. Gần nhất: DADR (2612.18366) đi ngược hướng.
- Dừng nếu: luật token đầu sau 24 pass và sau 4 pass lệch nhau hơn 0,1 (total variation).

**A9. Quyết độ dài trước**
- Cơ chế: ghi trước ô phân vân nhất giữa stop và nội dung, theo đúng luật của ô đó; rồi đến đầu; rồi phần còn lại.
- Khớp insight: tường stop chính là lựa chọn độ dài bị chốt ngầm. Gần nhất: EGI bắt đầu ở entropy token cao nhất nên trôi sang câu dài.
- Dừng nếu: hồ sơ stop/nội dung trên canvas trống không đoán được độ dài đúng.

**A10. M3 tổng quát cho k bất kỳ (ít pass)**
- Cơ chế: quy hoạch động trên trạng thái biên để chọn k ô thay vì liệt kê cặp; dùng cho k = 4, 8 và lịch của Dream.
- Khớp insight: khi k = 4/8, Det sụp còn Acc 41,9/38,1 trong khi M3 giữ 57,5/55,0. Dừng nếu: không hơn RCD-05 ở k = 4.

**A11. Thứ tự theo entropy của đường đi**: ưu tiên ghi trước phần bất định chung cho mọi câu trả lời. Lý thuyết mạnh nhất, rủi ro cao nhất. Dừng nếu entropy đường đi không tách được lượt sai trong cùng câu hỏi (AUC < 0,6).

**A12. Mở đầu mỗi câu trước (văn bản dài)**: ghi token đầu của mỗi câu trước phần nối tiếp. Đưa insight sang chat mở. Dừng nếu các lượt cùng token đầu câu không gần nghĩa hơn các lượt cùng một token ngẫu nhiên.

**A13. Thay Gini bằng s_mono, thêm phần thu hồi (eviction)**: hai lỗi tác giả M3 tự nêu. Dừng nếu không hơn M3 trên InfiniteChats.

## B. Phân bổ và kiểm chứng: cần thêm thông tin về đúng/sai

Mốc chung: bộ kiểm phải đạt AUC trong cùng câu hỏi ≥ 0,70 trên các đầu không phải mode. 18 tín hiệu đọc lại logit vị trí 0 chỉ đạt 0,45–0,61.

**B1. Ô phán quyết**: xếp 12–16 đầu ứng viên vào các ô cách ly trên một canvas, mỗi ô kèm "Correct? [MASK]", đọc hết trong một pass rồi chia lượt cho các đầu hợp lệ. Gần nhất: Prism-1 (2610.22066), autoregressive và phải huấn luyện. **Kết quả: AUC 0,736 [0,677, 0,795] khi mới thấy token đầu, đạt mốc.** Dùng trong V1.
**B2. Kiểm ngược câu hỏi**: giữ câu trả lời, che ràng buộc trong câu hỏi, xem model có điền lại được không. Gần nhất: Chain-of-Verification, Directional Verification. **Kết quả: AUC 0,653, chỉ làm thành phần.**
**B3. Đồng thuận giữa nhiều cách hỏi**: đọc luật token đầu dưới 4 cách diễn đạt, chỉ nhận đầu còn trụ ở phần lớn cách. **Kết quả: AUC 0,517, loại** (trùng xác suất gốc, tương quan 0,98).
**B4. Đúng trừ sai**: so luật đầu dưới "a correct answer is" và "a wrong answer is". Gần nhất: FLORA (EMNLP 2026), dùng để huấn luyện. **Kết quả: AUC 0,562, loại.**
**B5. Thân chung, kiểm, phân bổ**: A5 + một trong B1–B4 + quy tắc "mỗi đầu đạt ngưỡng một lượt, lượt dư cho mode". Bản đầy đủ mạnh nhất nếu có bộ kiểm.
**B6. Viết rồi kiểm**: dùng pass dư để viết xong ứng viên, chấm, giữ hoặc hủy. Dừng nếu AUC sau khi viết, tính trong cùng câu hỏi, < 0,65.
**B7. Ràng buộc yếu nhất**: loại đầu bỏ qua một ràng buộc của câu hỏi. Dừng nếu không bắt được các câu lật mode đã biết.
**B8. Yes/No trên câu trả lời đầy đủ**: **AUC 0,749 [0,672, 0,821], đạt mốc**, tốt hơn mọi tín hiệu khác.
**B9. Đọc lại đầu từ đuôi; B10. Lệch giữa hai thứ tự; B11. Ngưỡng theo mồi; B12. Bước Metropolis trên đầu**: thành phần hoặc ablation, không đứng riêng.

## C. Nhiều câu trả lời trên một canvas

**C1. Canvas danh sách, mỗi bước một đầu, phần thân song song**: khoảng 24 pass cho 8 câu trả lời. Phải hơn prompt danh sách thường. Dừng nếu độ chính xác sụp sau ô 3–4.
**C2. Sổ các câu đã có**: chèn câu trả lời của lượt khác vào ngữ cảnh lượt đang chạy. Dừng nếu đầu kế tiếp không đúng hơn việc chỉ cấm trùng.
**C3. Ô thứ k cho lượt k; C4. Ô loại ở bên phải; C5. Ô nhìn thấy muộn; C6. Danh sách xoay vòng và bỏ phiếu**: mỗi thẻ một pass thử trên DEV.
**C7. Độ dài canvas phân tầng**: mỗi lượt đặt tường stop ở khoảng cách khác nhau (2, 3, 4, 5, 6, 8, 16, không). Đo trên phép thử: Acc +2,6 [0,6, 4,8], nhóm +0,07 [−0,03, 0,17] so với không tường. Đổi luật của ô stop, chỉ hợp câu trả lời ngắn.
**C8. Prompt danh sách**: baseline phản biện chắc chắn sẽ hỏi; cần chạy sớm.

## D. Can thiệp bên trong model

**D1. Đầu không nhìn thấy stop đã ghi**: che attention từ ô đầu sang các token stop. Kiểm trực tiếp cơ chế tường stop mà không đổi thứ tự. Hợp làm phần phân tích của bài A1.
**D2. Lớp của bản base cho đến khi ghi đầu**: cần tải thêm checkpoint base. Gần nhất: SLR (2602.06665), chỉ autoregressive.
**D3. Nhiệt độ attention riêng từng lượt; D4. Hậu tố mềm ngẫu nhiên; D5. Quỹ đạo theo lớp**: yếu, chỉ nên làm đối chứng.

## E. Ghép các lượt (đổi luật token hoặc tính độc lập): vai trò phụ

**E1. Nhận chỗ hoặc về mode**: mỗi đầu mới một lượt, lượt dư về mode. Replay so với HNR trên LLaDA: Acc +2,1 [0,2, 4,3], nhóm +0,10; Dream không thấy lợi.
**E2. HNR**: đối chứng mạnh về Recall, không phải method chính.
**E3. Chuỗi trong cùng bước cho EGI; E4. Lấy mẫu hệ thống gộp; E5. Hai đợt; E6. Mode lấy từ canvas muộn**: đối chứng hoặc phần nhỏ.

## F. Lý thuyết và phân tích có thể thành mục riêng trong bài

**F1. Tường stop**: một token stop gần đầu đổi luật của đầu; đo nhân quả, theo khoảng cách, không theo thời gian.
**F2. Giá trao đổi**: method không có tín hiệu đúng/sai bị kẹt trên một đường, độ dốc c/(q₁ − c); số của nhóm dự đoán 0,13–0,19 nhóm mỗi điểm Acc, đo được 0,13–0,15. Suy dẫn chưa được kiểm độc lập.
**F3. Luật phản lực**: thay đổi Acc = −Cov(độ đúng, lực đẩy).
**F4. Xác suất không nhất quán**: trung bình luật token đầu theo ô 2 lệch luật trực tiếp 0,24 (few-shot) và 0,35 (chat), nên thứ tự đổi được cả luật trung bình.
**F5. Đồng hồ ngẫu nhiên**: trộn thời điểm ghi cho lợi do tính lõm; đúng nhưng chỉ +0,02–0,03 nhóm. Trộn khoảng cách tường cho +0,09.
