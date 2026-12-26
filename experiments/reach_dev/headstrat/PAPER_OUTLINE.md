# Dàn ý bài (bản nháp 1, 2026-12-22, phiên tự động)

> **Bản ngày 22/12, giữ để tra cứu.** Dàn ý này viết cho HNR, trong đó các bản nháp nhìn nhau. Method chính bây giờ là OpenFirst với tám bản nháp độc lập: [STORY_OPENFIRST.md](../pool/STORY_OPENFIRST.md).

Nháp để bạn sửa, chưa phải quyết định. Mọi số lấy từ các file `*_RESULTS.md`. Cập nhật 23:21: đã điền mục 5.4.

## Luận điểm (những gì số liệu chống đỡ được)
1. Khi lấy mẫu nhiều lượt từ dLLM, sự đa dạng của câu trả lời ngắn được quyết định phần lớn ở token đầu, và phụ thuộc vào BƯỚC mà token đó được chốt.
2. Chỉ đẩy nhau ở token đầu, trong nucleus của chính lượt đó (HNR), tăng số đáp án đúng khác nhau so với TLC10 và EGI, lặp lại trên hai mô hình, không chỉnh hằng số khi chuyển mô hình.
3. Điều kiện áp dụng: các lượt phải chốt token đầu LỆCH bước nhau (giúp LFstart2 và TLC10, không giúp EGI).

KHÔNG viết: "vượt mọi baseline"; "giữ nguyên accuracy" (LLaDA mất ~5–6 điểm so với Det); "hơn Self-Repulsion 12–20 điểm accuracy" (phép so trên nền Det bất lợi cho nó).

## Bố cục
1. **Mở đầu**: bài toán, ví dụ một câu nhiều đáp án, ba luận điểm trên.
2. **Bối cảnh**: lịch giải mã của dLLM; TLC, EGI, Self-Repulsion; thước đo Recall@8 và equal-hit.
3. **Phân tích**: Det chốt token đầu ở bước ~32, TLC10 ~20, LFstart2 ~17 (cột open0 trong các bảng); số token đầu khác nhau so với số nhóm đúng.
4. **Method**: luật q'_k(v) ∝ q_k(v)·exp(−g·c_k(v)/T) trong nucleus; vì sao không đụng tới đuôi và không ra ngoài nucleus. Phân tầng token đầu là bản giữ nguyên luật biên (+0,75 Recall, Acc không đổi).
5. **Thí nghiệm**
   - 5.1 LLaDA, 6 seed gộp: Recall − TLC10 +3,63 [+2,47; +4,86]; ΔEH − EGI +0,50 [+0,31; +0,70]; Acc − Det −5,50 [−10,63; −0,50].
   - 5.2 Dream-7B, hai lượt: Recall − TLC10 +3,84 và +4,15; Acc − Det +1,63 và 0,00 (CI rộng, chưa kết luận được).
   - 5.3 Nền khác: TLC10 + HNR Recall +3,09 [+1,94; +4,49]; EGI + HNR +0,21 [−0,32; +0,75].
   - 5.4 Self-Repulsion trên cùng nền: (`FAIR_RESULTS.md`) không cấu hình nào vượt HNR ở cả Acc lẫn Recall (ước lượng điểm).
     So với λ = 64 gốc: Acc +13,50 [+8,13; +18,94], Recall −2,47 [−3,74; −1,26]. So với λ = 16 không phạt token kết thúc: ngang tầm, Acc +2,63 [−0,88; +6,06],
     Recall −0,71 [−1,80; +0,48], ΔEH −0,17 [−0,36; −0,01]. Viết là "nằm trên đường đánh đổi", không viết là "vượt Self-Repulsion".
   - 5.5 PopQA, một đáp án đúng: Acc −1,62 [−3,25; −0,12] so với nền.
   - 5.6 Những thứ không hiệu quả: phạt mềm, cổng rho, đuôi lạnh (`SOFT_RESULTS.md`, `ACC_RESULTS.md`).
6. **Giới hạn**: xem dưới.

## Lỗ hổng mà người phản biện sẽ hỏi
| Lỗ hổng | Trạng thái |
|---|---|
| 50 câu đánh giá cũng là câu dùng khi phát triển | Chỉ sửa được bằng câu mới (test_unseen 95 câu, hoặc bộ dữ liệu khác) |
| Phép so công bằng với Self-Repulsion | Xong (mục 5.4): không bị vượt, nhưng cũng không vượt λ ≥ 16 |
| EGI và TLC là bản nội bộ (EGI dùng T = 0,6) | Mở: theo nhật ký 23:18, `egi_paper` (T đầu 0,9) mạnh hơn. Luận điểm 2 về EGI phải chờ lượt `off` |
| Chỉ câu trả lời ngắn, token đầu mang nhiều nghĩa | Chưa thử câu trả lời dài hay bài toán khác |
| A3 trên LLaDA | Trượt ở mọi lượt; thêm câu sẽ không cứu được vì ước lượng điểm đã khoảng −5,5 |
| A3 trên Dream | Cần thêm câu, xem ước lượng dưới |

**Ước lượng cỡ mẫu cho A3 trên Dream** (tính nhẩm từ CI gộp 6 seed, nửa rộng ~5,6 với 50 câu, giả định câu mới có cùng độ biến thiên): 95 câu cho nửa rộng ~4,0,
tức là chỉ đạt nếu ước lượng điểm ≥ khoảng +1,0. Nếu hiệu thật bằng 0 thì cần ~175 câu để có 50 % khả năng đạt, ~350 câu cho 80 %.
Vậy nên mở test_unseen để xác nhận H1 và H2, không phải để cứu A3.
