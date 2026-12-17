# 02. Bản đồ bằng chứng và giới hạn diễn giải

**v3.4.3 · 16/12/2026.** Nguồn chính cho [manuscript](MANUSCRIPT_V3.4.3_DRAFT.md). Các bảng dưới đây dùng development và validation. Không có số liệu Phase C.

## RQ1 và RQ3a · Độ phủ ở cùng trọng số

[Gate B1-A](../../results/phase_b_gate_b1/GATE_B1_REPORT.md) · K=8 · 20 prompt CoverageQA mỗi model · seed 42. TPP là Strict TPP. PL20 là thứ tự Plackett–Luce ở nhiệt độ 0,20. Det là tất định. Bảng lấy sáu cặp từ tám run. Các cặp có chung run không phải những lần tái lập độc lập.

| Model và thay đổi | Đúng / 160 | Nhóm | Recall@8 (%) | Equal-hit | n ≥ 2 | p thô equal-hit |
|---|---:|---:|---:|---:|---:|---:|
| Dream, LCR → TPP, Det | 94 → 97 | 25 → 27 | 7,84 → 8,25 | 25,00 → 26,79 | 13 | 0,500 |
| Dream, LCR → TPP, PL20 | 100 → 100 | 31 → 37 | 8,60 → 9,80 | 30,88 → 35,48 | 15 | 0,046875 |
| Dream, Det → PL20, TPP | 97 → 100 | 27 → 37 | 8,25 → 9,80 | 26,88 → 33,78 | 13 | 0,15625 |
| LLaDA, LCR → TPP, Det | 99 → 101 | 22 → 23 | 8,13 → 8,44 | 22,00 → 22,00 | 14 | 1,000 |
| LLaDA, LCR → TPP, PL20 | 99 → 96 | 22 → 29 | 8,19 → 8,04 | 21,00 → 27,00 | 13 | 0,125 |
| LLaDA, Det → PL20, TPP | 101 → 96 | 23 → 29 | 8,44 → 8,04 | 21,75 → 26,00 | 13 | 0,375 |

Equal-hit cộng kỳ vọng siêu bội theo prompt, dùng số hit nhỏ hơn ở từng cặp. Cột n đếm prompt có ít nhất hai hit ở cả hai nhánh. Không so sánh tổng equal-hit giữa các dòng. Kiểm định đổi dấu hai phía liệt kê toàn bộ dấu trên chênh lệch khác 0 giữa các prompt. Đây là phân tích lại thăm dò, chưa hiệu chỉnh nhiều phép thử. Phép tính chính xác thay số Monte Carlo 35,51 và p=0,0498 trong bản thảo cũ. p thô cho Groups và Recall trên Dream PL20 đều là 0,03125, tính riêng. [Quyết định C6](09_STAGE1_PREMETHOD_CLOSURE_REPORT.md#L101) vẫn là 0/4.

Trên LLaDA PL20, thêm 8 nhóm ở câu rộng, mất 1 nhóm ở câu có 3 đáp án chuẩn. Mất nhóm đó kéo macro Recall giảm 1,67 điểm phần trăm. Giữ câu này và cả hai model trong bài. [II-C](../../results/stage2_phase2c/PHASE2C_REPORT.md) dùng PL15 ở seed 101/202. Không gộp với PL20. RAC so với PL15 có equal-hit 28,58 so với 30,92 trên Dream và 27,56 so với 25,00 trên LLaDA.

### Kiểm tra độ nhạy của nhãn

Trên câu `covqa_012` thuộc validation, “Oxygen” khớp nhóm 4, “Unknown” không khớp. Câu thử “I have no idea” lại khớp nhóm 17 vì `I` là ký hiệu iodine. Đây là ví dụ tự tạo để kiểm tra bộ chấm. Khi yêu cầu alias một ký tự chiếm toàn bộ đáp án đã chuẩn hóa, [không lượt nào trong 1.280 lượt B1-A đổi nhóm](b1a_symbol_audit.json). Tám run chỉ có 64 lượt thuộc câu hỏi có alias một ký tự. Kết quả này chỉ kiểm tra loại lỗi nêu trên. Giữ nguyên quy tắc chấm chính và báo cáo riêng các lượt nhạy với quy tắc mới.

## RQ2 · Replay không đồng nhất với rollout

| Dữ liệu | Cùng PL20, LCR → TPP | Mẫu số chung | Tỷ số |
|---|---:|---:|---:|
| Dream CoverageQA | 791 → 2.958 | 143.028 | 3,74 |
| Dream InfChat | 2.906 → 7.717 | 818.429 | 2,66 |
| LLaDA CoverageQA | 31 → 233 | 13.127 | 7,52 |
| LLaDA InfChat | 5.746 → 12.817 | 1.116.196 | 2,23 |

Nguồn [Dream](../../results/stage1_premethod/matched_state_replay/matched_state_replay_dream.json) và [LLaDA](../../results/stage1_premethod/matched_state_replay/matched_state_replay_llada.json), bucket token không phải stop có xác suất ≤0,3. Mẫu số là đề xuất token lặp theo trạng thái, không phải số quan sát độc lập. B1-A dùng xếp hạng sau top-p. Replay cũ dùng LCR sau top-p và TPP trước top-p. Bỏ tỷ số 31–115× khỏi headline vì đổi cả kiểu chọn lẫn thứ tự và chia các số đã làm tròn. [Kiểm tra cùng quy ước](03_EXPERIMENTAL_PROTOCOL.md) chưa có kết quả model thật.

## RQ3b · Vai trò của bằng chứng còn lại

| Vị trí | Bằng chứng | Giới hạn |
|---|---|---|
| Main | [No-Pos0 trên Dream](../../results/stage1_premethod/STAGE1_PREMETHOD_REPORT.md#L5) giảm rỗng từ 10% xuống 0 ở Strict Det | Clean và SVP giữ nguyên ở độ chính xác báo cáo. |
| Main ngắn | [Factorial](../../results/stage1_premethod/STAGE1_PREMETHOD_REPORT.md#L22) LLaDA 0,899 = 0,030 content + 0,869 stop. EOSER trên Dream giảm tuân thủ câu ngắn 0,948 → 0,792. | Displacement lớn có thể do đổi vị trí stop. Không gọi p lớn là chứng minh không có tương tác. |
| Main ngắn | [Base, nhiệt độ và recall](../../results/phase_b_matched_temp/MATCHED_TEMP_REPORT.md), [WS-3](09_STAGE1_PREMETHOD_CLOSURE_REPORT.md#L41) | So sánh Base khác checkpoint. Spillover chỉ trên tập có phân nhánh. |
| Main, kết quả âm | [II-A3](../../results/stage2_phase2a/PHASE2A_REPORT.md#L174) không thu được fork CoverageQA, một prompt Dream InfChat | Thiếu lịch sử đủ điều kiện, chưa bác bỏ giả thuyết. |
| Main, cập nhật 17/12 | [F3 và đối chứng](04_PHASE_II_RESEARCH_LOCK.md), accuracy theo nhóm hẹp/vừa/rộng, RAC và baseline ngoài | RCD-05 trượt gate A trên Dream và LLaDA. Giữ số liệu âm. Không suy từ thay đổi hành động F2 sang phục hồi semantic modes. |
| Appendix | TAPS, K, nhiệt độ, entropy, LockIn, Option A, SAS-Commit, SN-COE, DAEDAL, chi phí, [block transfer](../../results/stage2_phase2d/PHASE2D_REPORT.md) và chứng minh | Giữ kết quả âm, phiên bản evaluator và lựa chọn cấu hình có ảnh hưởng đến kết luận. |
| Kho nội bộ | [SW-VCD](SW_VCD_DRAFT_ARCHIVED.md), thứ tự phát triển và log debug | Không lấy lịch sử phát triển làm bố cục paper. |

## Tái lập

Từ gốc repo, chạy `python scripts/build_reachability_evidence.py` để tái tạo [CSV](../PHASE_I_B1A_CONTRASTS.csv), [JSON kiểm định](b1a_summary.json) và hình 1–4. Hình 1 là sơ đồ giả thuyết. Hình 2, 3, 4a, 4b lấy số từ dự đoán validation cùng các summary Stage I. Lệnh chỉ đọc dữ liệu theo danh sách ID validation và ghi đè các sản phẩm dẫn xuất. [Hồ sơ Phase I đầy đủ](02_EMPIRICAL_EVIDENCE_AND_INSIGHTS_V3.4.2.md) bảo toàn dữ liệu và phân tích trước đợt chỉnh sửa.
