# 03. Giao thức thực nghiệm và cách ra quyết định

**Sau F3 · 17/12/2026.** [Tài liệu 04](04_PHASE_II_RESEARCH_LOCK.md) giữ nguyên gate A ở §6, cụ thể hóa quyết định B và thêm mục tiêu cạnh tranh cho vòng phát triển mới. Các lệnh F3 và seed 404/505 bên dưới mô tả vòng đã kết thúc.

**v3.4.3 · 16/12/2026.** Phân biệt phân tích đã có, mã đã kiểm thử CPU và thực nghiệm cần chạy. [Freeze II-E](../../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md) giữ M3 RAC(3,18). Giao thức này không mở test. [Danh sách checkpoint và evaluator](03_EXPERIMENTAL_SYSTEM_MODELS_DATASETS_METRICS_V3.4.2.md) và [split manifest](../../configs/split_manifest.json) là hồ sơ tham chiếu.

## 1. Đơn vị đo và phạm vi

- **Scientific outcomes.** Mỗi prompt có K=8 lượt độc lập trong rollout. CoverageQA dùng accuracy, số nhóm, macro Recall@8, equal-hit và xác suất hai lượt đúng khác nhóm. InfChat dùng SVP, xác suất cặp hợp lệ và độ khác biệt có điều kiện. Tính theo prompt rồi trung bình. Tránh nhân hai trung bình toàn tập.
- **Mechanism diagnostics.** Tỷ lệ ghi token đuôi, displacement nội dung/stop, exposure, thời điểm kích hoạt sàn, thay đổi kỳ vọng A₁ và TV giữa các policy. Một vị trí có thể nhận token lexical nhưng chưa chắc quyết định đáp án.
- **Guardrails.** Clean, Rep4, Short32, evaluator, GeoPPL, NFE và thời gian thực. Vai trò trình bày không sửa thứ tự endpoint Phase C.

Prompt là đơn vị suy luận. Với các seed mới, lấy trung bình từng prompt qua seed trước khi bootstrap ghép cặp. Tách seed chọn cấu hình khỏi seed đánh giá. Không coi các fork, bước, lần lấy lại token hay các cặp trong cùng prompt là quan sát độc lập.

## 2. Rà soát Phase I, không chạy lại toàn bộ

[Runner replay](../../scripts/run_matched_state_replay.py) hỗ trợ `--rank-mode post` cho cả hai policy sau top-p, khớp quy ước B1-A. Dùng `pre` để kiểm tra độ nhạy, `legacy` để tái lập quy ước hỗn hợp ban đầu. Giữ checkpoint, seed, state, proposal, thứ tự PL20 và lịch ghi cố định giữa các nhánh. Ghi ra tệp riêng, không ghi đè replay lịch sử. Ví dụ cho môi trường đã có model:

```bash
python scripts/run_matched_state_replay.py --arch dream \
  --model Dream-org/Dream-v0-Instruct-7B --revision 05334cb9faaf763692dcf9d8737c642be2b2a6ae \
  --datasets coverageqa --split val_unseen --rank-mode post --k 4 --n-resamples 8 \
  --out-json results/phase1_recheck/dream_post.json
```

Tham số `--rank-mode` chỉ đổi cách chấm ứng viên ở trạng thái được phát lại. Quỹ đạo tham chiếu lịch sử vẫn lấy token từ softmax đầy đủ và xếp hạng trước top-p. Vì vậy đây là kiểm tra cục bộ, chưa tái tạo toàn bộ rollout B1-A. Chạy tương tự cho LLaDA theo [registry](../../scripts/run_stage2f_b200.py). Đối chiếu hai rule trong Det và trong PL20 riêng. Chưa có replay đồng nhất trên model thật tại mốc này.

## 3. F0 và F1 · Chọn cấu hình trên dev

Dùng pilot 30 câu mỗi task. Dream và LLaDA, BF16, nhiệt độ rank/sample 0,6, top-p 0,95, xếp hạng pre-top-p. Giữ cùng batch size giữa các arm trong từng task. CoverageQA L=64/T=32, InfChat L=128/T=64. F0 đo mức thiếu so với tối đa, thiếu so với sàn, tần suất binding theo bước và thay đổi policy. F2 bổ sung lần kích hoạt đầu trên quỹ đạo Strict Det. Không dùng tỷ lệ theo bước thay tỷ lệ quỹ đạo.

F1a so Det, M3 RAC, CP15 + Risk, RCD-02, RCD-05. F1b tách PL15, PL15 + risk và CP15. F1c kiểm tra câu ngắn. Hiệu chỉnh đối chứng trên F0 pilot đầy đủ theo model, cân hai task để khớp KL so với CP15 và exposure. Dùng F1d cho đối chứng của cấu hình đã chọn. Ghi rõ tham số, sai lệch đạt được và tiêu chí chọn trước khi xem seed F3. Thiếu dữ liệu hoặc sàn hiếm hoạt động cần được ghi riêng.

## 4. F2 · Hai phép thử bổ sung cho nhau

**Fixed pair.** Một cặp cố định cho mỗi prompt và loại fork ở bước 0. Với opportunity timing, lọc lexical mass >0,25 và <0,10, chênh lệch risk slot ≤0,15. Thêm cùng vị trí phụ theo confidence. Loại và đếm cặp có ΔA₁ bằng 0 hoặc âm. Ghi vị trí, tổng confidence, A₁ và exposure cộng của cả subset. Vị trí và confidence chưa được ghép chính xác. Báo cáo mất cân bằng trước khi quy hiệu ứng cho A₁. Neighbor và terminal chỉ là chẩn đoán.

**Policy fork.** Dùng `--policy-forks`. Theo một quỹ đạo Strict Det cho mỗi prompt, xét bước có 0 < k < số mask. Lấy trạng thái kích hoạt đầu và trạng thái không kích hoạt đầu nếu có. Ở mỗi lượt lặp, lấy một hành động RCD (A) và một hành động CP15 + Risk (B) với cùng nguồn ngẫu nhiên, sau đó tiếp diễn bằng Strict Det. Khác với fixed pair, hành động được lấy lại mỗi lần để ước lượng hiệu ứng của policy. Đối chứng âm cần khớp khi sàn không kích hoạt. Lưu lịch sử trước can thiệp và chỉ số bước 0-based trong `step`. Trường kế thừa có hậu tố `step0` tính tại bước can thiệp.

**Tham chiếu và outcome.** Với policy fork, mỗi lịch sử có thêm K lượt tham chiếu độc lập, một bước risk-only và cùng policy tiếp diễn. Đặt G₀ là tập nhóm đúng của các lượt đó. Đo P(đúng và ngoài G₀), P(ngoài G₀ | đúng) và yield. Nếu G₀ rỗng, xác suất đầu tiên bằng yield. Đánh dấu riêng các lịch sử này. Nhóm mới chỉ có ý nghĩa tương đối với G₀. Không dùng nhãn trong decoder.

[Scorer](../../scripts/run_stage2f_b200.py) đọc `answers`, giữ group 0, báo lỗi khi thiếu nhãn. `group_outcomes` lưu theo prompt và loại fork, gồm số nhóm, equal-hit, xác suất khác nhóm giữa hai lượt đúng và novelty. Chỉ tính chênh lệch A−B trên hỗ trợ chung cho từng chỉ số. Với ít nhất hai prompt ghép được, scorer F2 trả thêm khoảng bootstrap 95% mô tả (5.000 mẫu theo prompt, seed 42). Khoảng này chỉ phản ánh biến thiên giữa prompt trong từng tệp. Dưới hai lượt đúng thì xác suất khác nhóm là null. Không có lượt đúng thì novelty có điều kiện là null. Fixed pair không có bank độc lập nên hai chỉ số novelty là null. Báo cáo số prompt được xét, đủ điều kiện, đủ hit và số cặp bị loại. Tệp F2 cũ chưa chấm lại phải coi là chưa xác minh.

**Kiểm tra ký hiệu.** F2 ghi thêm `strict_symbol_group` theo quy tắc [khớp toàn đáp án cho alias một ký tự](02_EVIDENCE_MAP.md), cờ `symbol_sensitive` trong mỗi nhánh và số `symbol_disagreements` gồm cả tham chiếu. Khi có bất đồng, kiểm tra văn bản và báo cáo độ nhạy riêng. Chỉ số chính vẫn dùng `matched_group` của bộ chấm gốc.

## 5. Chạy kiểm tra và bổ sung đối chứng

Lệnh sau chỉ lập kế hoạch. Thay 0.02 bằng ứng viên đã chọn nếu khác. Dùng một thư mục gốc riêng cho từng chuỗi thực nghiệm. Runner chỉ lấy seed đầu cho mỗi lần chạy F0/F2. Chạy từng seed riêng. Dùng `--max-items` ở thư mục riêng cho smoke.

```bash
runner=scripts/run_stage2f_b200.py
out=results/stage2_phase2f_v343
python "$runner" --stage f0 --out-root "$out" --dry-run
python "$runner" --stage f1a --out-root "$out" --dry-run
python "$runner" --stage f1b --out-root "$out" --dry-run
python "$runner" --stage f1c --out-root "$out" --dry-run
python "$runner" --stage f1d --rcd-eta 0.02 --out-root "$out" --dry-run
python "$runner" --stage f2 --datasets coverageqa --k-draws 8 --out-root "$out" --dry-run
python "$runner" --stage f2 --datasets coverageqa --k-draws 8 --policy-forks --rcd-eta 0.02 --out-root "$out" --dry-run
python "$runner" --stage f3_primary --rcd-eta 0.02 --out-root "$out" --dry-run
python "$runner" --stage f3_primary --rcd-eta 0.02 --arms a2_cp15_risk18,q_ctrl \
  --datasets coverageqa,infinity_chat100 --out-root "$out" --dry-run
```

Trong môi trường GPU đã cấu hình, bỏ `--dry-run` theo từng bước. Hoàn thành F1a–c trước khi chọn ứng viên cho F1d. Dùng cùng `--rcd-eta` đã chọn cho F1d, policy fork và cả hai lệnh F3. F1d và F3 đọc hiệu chỉnh từ `$out/f0_replay/q_ctrl_calibration.json`. Giữ chung thư mục gốc cho một chuỗi F0–F3, dùng thư mục gốc mới khi đổi ứng viên để tránh trùng tên `rcd_win` hoặc `q_ctrl`. F3 mặc định giữ 72 tác vụ. Lệnh cuối bổ sung 16 tác vụ cho hai model, hai task và seed 404/505. Không dùng tham số dự phòng của dry-run thay hiệu chỉnh F0 thật. Chấm bằng `python scripts/analyze_stage2f.py --results-root "$out"`. Có thể thêm `--no-bge` để xem riêng F0/F2. Xem [RTX 3090 F1a](../RTX3090_STAGE2F_RUNBOOK.md) khi cần giảm batch size.

## 6. Hai quyết định độc lập

**A — Có đề nghị thay RAC?** Giữ [gate F3](../../scripts/analyze_stage2f.py#L474). Cả Dream lẫn LLaDA phải có SVP và số cụm hợp lệ tăng so với Det, SVP tăng so với M3 qua kiểm định ghép cặp + Holm 0,05, Recall@8 tăng so với Det, cận dưới 95% chênh lệch accuracy ≥ −0,03, Short32 ≥0,85 và Rep4 <2% trên InfChat và bộ ngắn. Báo cáo ≤5, 6–15, >15 đáp án. Thiếu dữ liệu là INCOMPLETE. Đạt gate chỉ cho phép đề nghị sửa freeze.

**B — Có được quy kết quả cho cơ chế?** Đánh giá khoa học riêng, không tự động suy từ A. Báo cáo mức can thiệp, chênh lệch nhóm đúng ở F2 và kết quả RCD so với risk-only và đối chứng khớp ở F3. JSON đã hỗ trợ đối chiếu theo seed. Chốt trước họ kiểm định, hiệu ứng thực tiễn, độ lệch matching, ngân sách và xử lý thiếu hit. Nếu chưa chốt thì phân tích là thăm dò. Phải công bố khoảng bất định theo prompt trước khi kết luận. Không dùng p lớn làm bằng chứng tương đương.

| Quan sát | Quyết định |
|---|---|
| Đủ bằng chứng phục hồi và đạt A | Đề nghị sửa freeze, giới hạn claim theo task và model. |
| Đạt A nhưng chỉ tăng yield | Chỉ kết luận về tính sử dụng được. |
| Có hiệu ứng cục bộ, trượt A | Giữ RAC, trình bày RCD như phép thử. |
| Sàn hiếm tác động hoặc thiếu lịch sử | Chưa kết luận được cơ chế. |
| Can thiệp đủ mạnh nhưng conditional diversity giảm | Báo cáo đánh đổi và xem lại thời điểm ghi. |

**Phase C.** Giữ [phương pháp và endpoint đã khóa](../../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md). InfChat 50 prompt chính, CoverageQA 95 prompt thứ cấp, 30 câu ngắn sealed. Tái sử dụng 20 prompt validation mỗi task với seed mới không thay thế test. Không mở test khi đang chỉnh thiết kế.
