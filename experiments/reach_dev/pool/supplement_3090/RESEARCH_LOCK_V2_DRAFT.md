# Research Lock v2 (Bản nháp trình Coauthor duyệt)

**Phiên bản 2.0-draft · 2026-12-26**  
**Thay thế phạm vi phương pháp của:** `docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md` (v1.0, 2026-12-17)  
**Trạng thái:** Chờ cả 2 tác giả ký duyệt trước khi khóa bản thảo ACL 2027.

---

## 1. Lý do nâng cấp từ *Order-Only / RCD* (v1.0) sang *OpenFirst* (v2.0)

1. **Bằng chứng chạm trần của *Order-Only* (đã xác nhận ở Phase A + test 5-seed):**
   - `RCD-05` trượt cổng F3 (`ΔSVP vs M3 = +0.0041/+0.0046, p_holm = 1.0`, cận dưới `ΔAcc = −5.00/−14.37`).
   - Trên `CoverageQA test` (5 seed), chỉ đổi thứ tự (`lead` / `LFstart2`) lấy lại ~40–50% độ phủ so với `Det` (`1.06 → 1.44` LLaDA; `0.99 → 1.61` Dream) nhưng vẫn thấp hơn `EGI` (`1.80 / 1.84`) và bị chặn bởi phân phối `Pos0` quá nhọn (`T=0.6`) cùng khả năng phân biệt đúng–sai yếu của xác suất gốc (`67.1% / 60.6%`).
2. **OpenFirst giữ nguyên trọn bộ phát hiện Phase A và mở khóa trần đó trong 1 công thức duy nhất:**
   $$q(v) \propto \exp\bigl(z(v)/T + \beta s(v)\bigr), \quad T=4,\ \beta=2.5.$$
   - Không huấn luyện lại, không nhãn ngoài, không model phụ trợ.
   - Giữ **8 bản nháp độc lập** và **không post-hoc reranking**.
   - Khai thác trực tiếp ưu thế hai chiều song song của dLLM (2-pass completion + 2-forward bidirectional `LIST`).

---

## 2. Khai báo minh bạch 4 điểm lệch so với Lock v1.0

| # | Quy định trong Lock v1.0 | OpenFirst (Lock v2.0) | Lý do & Bằng chứng tách riêng |
|---|---|---|---|
| 1 | Giữ nguyên luật lấy mẫu token gốc (`T=0.6, top_p=0.95`) tại mọi vị trí | Riêng **token đầu** rút từ $\operatorname{softmax}(z/4 + 2.5 s)$ (mọi token sau giữ nguyên `T=0.6, top_p=0.95`; giữ nguyên xác suất STOP tức thời ô 0) | *Order-Only* (`lead`) đã chạm trần; bỏ tự chấm mất `14.8–18.3` điểm `Acc` (Bảng 4b); `beta0 − prior16` (B3) tách sạch tác dụng làm phẳng `T=4` trên cùng canvas 46. |
| 2 | Thứ tự ưu tiên vị trí mềm (`soft prior`) | Ép viết **16 ô đầu từ trái sang phải** khi chưa gặp STOP, sau đó về `LFstart2` | Với văn bản mở, bỏ ép 16 ô (`opendet`) làm bản hỏng tăng hơn gấp đôi (`5.1% → 11.3%`, `6.4% → 17.1%`). B3 (`release1`) kiểm chứng thêm liệu chỉ ép ô 0 + `LFstart2` đã đủ chưa. |
| 3 | Không thêm forward ngoài vòng giải mã | Thêm lượt chạy lập bảng + tự chấm **1 lần/câu trước khi sinh** (câu ngắn: `58/67` chuỗi; văn bản mở: `17/15` chuỗi) | Được trừ thẳng vào ngân sách chuỗi (`251–252 ≤ 256`, `505–506 ≤ 512`). Số forward call (`38–40` vs `32`) và latency thực tế được báo công khai (Bảng 9, 28). |
| 4 | Canvas cố định `L=64 / 128` | Rút canvas tương ứng số chuỗi còn lại (`L=46` câu ngắn, `L=122` văn bản mở) | Vẫn dư nhiều so với độ dài trung vị câu trả lời ngắn (1 từ, 99% ≤ 5 từ). |

*Lưu ý bản đúng Lock v1.0:* `LFstart2` vẫn được giữ trong paper như đối chứng **Order-Only** sạch.

---

## 3. Khung kể chuyện 4 tầng thống nhất cho Paper (tránh nói quá)

1. **Tầng 1 — Hiện tượng & Cơ chế Phase A:** Tách `Accuracy` vs `Coverage`; `<eos>` chiếm `87–94%` canvas đẩy `Pos0` xuống bước cuối dù `Pos0` vẫn còn `1.46/1.19 bits` (`Gate M0`).
2. **Tầng 2 — Failure Transmutation & Trần của *Order-Only*:** `0/16` cấu hình sửa decoder cũ qua đủ 3 trục; `Order-Only` bảo toàn guardrail nhưng đụng trần độ phủ vì token đầu vẫn nhọn và chưa được kiểm chứng đúng–sai.
3. **Tầng 3 — OpenFirst & Khả năng dự đoán trước:** Bảng token đầu đoán trước kết quả 8 bản nháp (sai số trung bình `1.2` điểm Acc / `0.05` đáp án trên 21 lượt chạy); tách 3 quyết định (`when` / `which` / `trust`) tại ô đầu.
4. **Tầng 4 — Hai chế độ tác vụ & Điều kiện biên (*Scope Conditions*):**
   - *Closed QA:* Lợi thế chính đến từ tự chấm 2-pass (`+14.8 / +18.3` Acc vs `beta0`), đối chứng `table-only` (A1) làm rõ đóng góp của diffusion phía sau.
   - *Open-Ended:* Tự chấm tắt ở `88% / 98%` prompt; lợi thế SVP so với EGI đến từ giảm bản hỏng (`+9.2 / +7.6` điểm % cặp hợp lệ), không tuyên bố *"các cặp hợp lệ khác nghĩa nhau hơn EGI"*.
   - *Điều kiện biên:* Instruct vs Base (`LLaDA Base` Acc đi ngang vì AUC tự chấm zero-shot thấp hơn); đáp án ngắn rời tiền tố vs câu chung tiền tố/đa từ (B4); so sánh công bằng `top-p=0.95` (B1); xác nhận độc lập chưa từng mở (B2).

---

## 4. English Summary (for paper Appendix / Reproducibility Statement)

> **Phase II Research Lock Amendment (v2.0).** Following the negative F3 validation of our order-only candidate `RCD-05` and the empirical ceiling observed for `LFstart2` (recovering ~40–50% of the coverage gap while remaining below `EGI`), we amended Phase II to adopt `OpenFirst` as our primary method. All four deviations from the original order-only lock—(i) modifying the first-token sampling distribution, (ii) left-to-right ordering of the first 16 positions, (iii) pre-decoding lookahead and self-check passes counted within the same sequence-row budget, and (iv) correspondingly shortened canvases (46/122)—are explicitly disclosed and individually ablated. `LFstart2` is retained as the strict order-only control. Because both test sets (`CoverageQA test`, `Infinity-Chat test`) had been opened during earlier iterations, we additionally report a single preregistered confirmation run on previously unopened splits (`newq2rest` 63q, `short_test_30`, and `newopen` 60p) together with contamination audits and `top-p`-matched baseline controls.
