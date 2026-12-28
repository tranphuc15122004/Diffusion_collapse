# Thẩm định của Area Chair (Claude Opus 5.5) — `SCOUT`, review ngoài `3.5/5` → mục tiêu `4.5/5`

> **Tóm tắt:** Bản review `3.5/5` có **ý tưởng hay nhưng con số chấm quá cao**. Reviewer tự thừa nhận *"chưa chạy lại source code"*. Thực tế: lỗi `knowledge.py` ảnh hưởng thẳng tới con số coverage ở S4, và kết quả âm trên held-out `-0.41` phủ định câu chuyện "SCOUT là mitigation". Bài **không thể đạt `4.5` vào `04/01`**. Trần thực tế là **`3.0–3.5`**.

---

## 1. Thẩm định bản review `3.5/5`

| Nhóm | Nhận định ở Phần A | Phán quyết của AC |
|---|---|---|
| **(i) ĐÚNG & NÊN TIẾP THU** | **Theme Fit `5/5`** | Đúng về chủ đề. Nhưng phải tự giới hạn: bài nói về *answer collapse lúc inference*, **không** nói về knowledge collapse trong tham số. Reviewer cũng đã nhắc điểm này. |
| | **`Knowledge availability ≠ answer availability`** | Là luận điểm trung tâm tốt nhất. Đưa vào câu 1 của Abstract. |
| | **`List-only` replay ≈ Full (`64.08/1.85` vs `63.50/1.87`; nhanh `7.2×`)** | Đây là phát hiện khoa học quan trọng nhất bài, không phải điểm yếu: *danh tính đáp án gần như đã chốt trước phần lớn các bước denoising*. |
| | **$H_t$, $N_{\text{eff},t}=\exp(H_t)$, mass trên valid groups** | Đúng thứ cần để tách hai cơ chế trong W3. Đưa từ Appendix C (`51%`/`75%`) lên Main. |
| | **$C=\sum_g\pi_g^2$** | Metric về độ tập trung đơn giản, khớp với theme, dễ hiểu hơn $D_K$. Dùng làm metric phụ. |
| | **S5: trung thực về kết quả âm** | Giữ lại. Nhưng nó mâu thuẫn với việc chôn `controls.tex:73` (xem nhóm iii). |
| | Framing `Where–When–How` | Hữu ích làm khung trình bày. Nhưng "Where" hiện chưa đứng vững (xem Mục 2). |
| **(ii) ĐÚNG NHƯNG NÔNG** | **W1 Novelty** | Chỉ ra đúng chỗ đau. Bốn điểm khác biệt đề xuất vẫn mô tả *cách đo* chứ chưa nêu *phát hiện*. Cần một câu định vị dựa trên phát hiện (Mục 2). |
| | **W2 Oracle + `19/20` prefix** | Chưa đủ nặng. Matched QAMPARI có CI chứa 0, nên **toàn bộ "Where" hiện chỉ có bằng chứng trên prompt bị ép**. Đây là rủi ro bị reject, không phải "rủi ro cao" chung chung. |
| | **W3 Timing** | Đề xuất đúng ($H_t$) nhưng không nêu tiêu chí PASS/FAIL. |
| | **W4 Generalization** | Bỏ sót điều quan trọng nhất: đã có held-out 63 câu và **SCOUT thua EGI**. Reviewer xin một test mới trong khi test cũ đã âm. |
| | **W5 SCOUT ≈ list sampling** | Đúng, nhưng chưa rút ra hệ quả: nếu `List-only` ≈ Full và `Prompt-5` > SCOUT thì **SCOUT không còn là đóng góp về phương pháp**. |
| | **W6 Compute** | Dùng số latency bị bug micro-chunking (`Det 3.5s`). Pareto vẽ từ số sai sẽ sai theo. |
| | **W7 Infinity-Chat** | Framing hay. Nhưng reviewer không biết self-check chỉ bật ở `6/50` (LLaDA) và `1/50` (Dream) prompt, nên phần "usability" cũng không quy được cho cơ chế của SCOUT. |
| | Eq. (1)/(4) | Đánh giá đúng là "không phải đột phá". Nhưng bỏ sót **lỗi thiết kế Eq. (3)**. |
| **(iii) MÙ KỸ THUẬT / QUÁ LẠC QUAN** | **Bug `knowledge.py`**: `106/3,150` alias trên `40/95` câu map nhầm sang nhóm khác | Ảnh hưởng thẳng tới **mọi số `#Ans`/matched coverage ở S3–S4** mà reviewer dùng làm điểm mạnh. Các con số `1.87/2.27` chưa được kiểm chứng. |
| | **Held-out `controls.tex:73`**: SCOUT **`-0.41 [-0.64,-0.18]`** so với EGI trên LLaDA | Phủ định S4. Việc đặt ở dòng cuối trang 25 bị hiểu là che giấu, trái với hình ảnh "trung thực" ở S5. |
| | **`Prompt-5` (`2.42/2.36`) > SCOUT (`1.90/2.26`)** | Một baseline prompting đơn giản thắng. Câu chuyện "SCOUT giảm homogenization" sụp. |
| | **Ghost baselines `M3`, `LFstart2`** | Nằm trong Holm 10-arm và quyết định `T4 = no`, nhưng không được định nghĩa ở đâu. Reviewer nào phát hiện sẽ hạ Soundness ngay. |
| | **Micro-chunking** (`rank_chunk_size=1`) | `Det` chậm giả tạo `2×`. Mọi kết luận về chi phí sai. |
| | **Latency `1.37s` vs `4.1s`** trên cùng 12 câu | Mâu thuẫn nội bộ. |
| | **Bất công bằng**: Table 1 thiếu `top-p=0.95`; luật chọn `β` tham chiếu EGI | Tối ưu theo chính đối thủ, cộng 122 configs trên dev. Đây là leakage. |
| | **QAMPARI bỏ qua `EGI 0.849 > SCOUT 0.839`** | Báo cáo chọn lọc. |
| | **Eq. (3)** dùng `exp(βs)` thay vì `σ(s)` | Đè đáp án đúng hiếm (`Tesla 7.06%→0.07%`). **Ngược với mục tiêu chống homogenization.** |
| | Citation ghi "ICLR 2027 To appear" cho preprint 12/2026; `momo4382/QAMPARI` lộ danh tính | Rủi ro desk-reject vì ẩn danh. |

**Phản biện xác suất `45/40/15`:** Không giữ được. Ba reviewer độc lập (vòng mù 2) **đồng thuận `2.5/5`** với Confidence `4.3`, trong khi reviewer ngoài có Confidence `4` nhưng không đọc code. Với bản PDF hiện tại, ước lượng của tôi là **Main ~10% / Findings ~35% / Reject ~55%**. Nếu sửa xong #0 và Tầng 1 PASS: **Main ~20–25% / Findings ~45–50% / Reject ~25–30%**. Khi có lỗi chưa sửa, chỉ cần một reviewer chạy lại code và tìm ra bug alias là đủ để bài bị reject.

---

## 2. Câu chuyện và insight cốt lõi: ba quyết định

### Xung đột 1: `Infinity-Chat` → **CẮT khỏi Main** (giữ hợp đồng 3 bên)
- **Chỉ giữ 1 câu** trong Limitations: *"On open-ended prompts, improved usability did not translate into reduced semantic homogenization (App. X)."*
- **Lý do:** Framing "Usability ≠ Semantic Homogenization" thật sự hợp theme, nhưng bằng chứng không đỡ nổi:
  - distance thay đổi không có ý nghĩa (n.s.);
  - self-check gần như không bật (`88%/98%` prompt);
  - không có đối chứng AR.
- **Rủi ro nếu giữ:** Reviewer theme track sẽ tập trung đánh vào đây vì đây là phần gần theme nhất. Một tiểu mục yếu kéo cả bài xuống.
- **Lợi ích khi cắt:** Thêm ~0.5 trang cho trajectory $H_t$.

### Xung đột 2: **Chọn `First-Content-Token Commitment` làm insight trung tâm**
- `Branch-Point Alignment` chỉ là **phần mở rộng có điều kiện**.
- Lý do: `List-only ≈ Full` cùng với trajectory $H_t$ đứng được mà không cần oracle. Ngược lại, "Where" hiện dựa trên `19/20` prompt bị ép prefix và CI matched chứa 0.
- **Điều kiện tối thiểu để Branch-Point lên Main** (thực nghiệm #3), phải thỏa cả bốn:
  1. **≥40 prompt** có shared opening *tự nhiên*, không có chỉ dẫn bắt buộc prefix;
  2. branch point xác định từ phân phối sample của chính mô hình (≥16 draws), không chỉ từ references;
  3. matched-count gain ≥ **+0.30**, với cận dưới 95% bootstrap CI **> 0 trên cả LLaDA và Dream**;
  4. ≥60% số prompt có hits đủ để ghép cặp.
- Nếu không đạt: Branch-Point xuống Appendix, kèm caveat *"observed under instructed prefixes"*.

### Xung đột 3: Định vị novelty (dán thẳng vào Introduction)

> *Concurrent work on masked diffusion LMs exploits early or forked decoding to raise rollout diversity and Pass@k (Jeon et al., 2026; Che et al., 2026); these methods treat the first decoded position as the lever and measure success by whether any rollout is correct. We ask a different, diagnostic question: at which point along the unmasking trajectory does the identity of the final answer become fixed, and how much probability mass over distinct valid answers survives up to that point? We find that answer identity is largely committed by the first content token—replaying only the candidate list recovers the full pipeline's accuracy and coverage at a fraction of the cost—so collapse arises from the decoder's commitment schedule rather than from missing knowledge. We use SCOUT and SCOUT-List strictly as probes of this commitment, not as a proposed state-of-the-art sampler.*

- **`b̂` không dùng oracle:** **KHÔNG làm cho `04/01`.**
  - Khi SCOUT chỉ là probe, oracle là hợp lệ, miễn là nói rõ.
  - `b̂` chỉ cần ở Tầng 3, khi muốn claim lại vai trò mitigation.

---

## 3. Chuẩn `4.5/5` nhìn thẳng

| Tiêu chí | `3.5` Borderline Main | `4.0` Clear Accept | `4.5` Strong / Oral |
|---|---|---|---|
| **Tính đúng** | Không có bug ảnh hưởng tới số liệu; kết quả âm nằm trong Main | Thêm: so sánh cùng compute, cấu hình khóa trước | Thêm: preregistered fresh test, code có thể chạy lại |
| **Insight** | Một hiện tượng rõ (commitment), có trajectory $H_t$ | Cơ chế được tách nhân quả (when vs where), kiểm trên prompt tự nhiên | Cơ chế tổng quát: đúng trên ≥3 MDLM và *có/không* trên AR, có giải thích vì sao |
| **Tổng quát** | 2 mô hình, 2 dataset, nêu rõ phạm vi | Thêm prompt tự nhiên + đối chứng AR | ≥3 MDLM (LLaDA2.0/SDAR), ≥3 loại tác vụ |
| **Hệ quả thực dụng** | Probe chẩn đoán | Nguyên tắc thiết kế decoder rút từ phân tích | Phương pháp không cần oracle (`b̂`) thắng `Prompt-5` và `EGI-16` cùng compute trên test mới |
| **Phản ứng reviewer** | "Thú vị nhưng hẹp" | "Phân tích chắc, đáng đọc" | "Thay đổi cách nhìn về decoding order" |

**Trả lời thẳng:**
- **Không thể đạt `4.5` trước `04/01`.**
- **Trần thực tế ngày `04/01`:** **`3.0–3.5`**. Trung vị `3.0`. Lên `3.5` nếu #0 không làm đảo kết quả cốt lõi và #2 cùng #3 PASS.
- **Để chạm `4.5`:** cần **thêm 8–10 tuần** và ba đột phá:
  1. Commitment tái lập trên ≥3 MDLM, **cùng với** đối chứng AR cho thấy hiện tượng đặc thù (hoặc phổ quát) có giải thích;
  2. Branch-point tự nhiên PASS;
  3. Một decoder có `b̂` không dùng oracle, **thắng cả `Prompt-5` và `EGI-16`** cùng compute trên test preregistered.
- Lưu ý: ARR không cho thêm thực nghiệm giữa review và commitment (`03/15`). Vì vậy **`4.5` không khả thi trong chu kỳ ACL 2027**, bất kể chọn đường nào.

---

## 4. Bản đồ thực nghiệm phân tầng

| Tầng | # | Thực nghiệm (thiết kế tối giản) | Đóng lỗ hổng | GPU-giờ | Kịp 04/01? | PASS / PIVOT / STOP |
|---|---|---|---|---|---|---|
| **Bắt buộc** | **#0** | **Sửa lỗi, không thêm thí nghiệm mới:** sửa alias `knowledge.py`; tắt ép `rank_chunk_size=1`; định nghĩa hoặc xóa `M3`/`LFstart2`; thống nhất latency; đưa held-out `-0.41` lên Main; thêm `top-p=0.95` cho Table 1; bỏ luật `β` tham chiếu EGI; ghi EGI QAMPARI; sửa citation, ẩn danh, figure | Bug code/PDF (nhóm iii) | ~3 B200 (re-time) + CPU rescoring | **Có, hạn 30/12** | **STOP→Con đường 2** nếu sau rescoring, lợi thế coverage của SCOUT trên EGI ở CoverageQA giảm >50% **và** List-only ≈ Full không còn đúng (chênh >1.5 pp Acc) |
| 1 → 3.5 | #1 | Rescore toàn bộ với metric đã sửa, cộng **`Prompt-5`, `EGI-16`, `SCOUT-List`** cùng compute; vẽ Pareto `#Ans` theo wall-clock và báo cáo $C=\sum\pi_g^2$ | W4, W5, W6, Prompt-5 | ~5 B200 | **Có** | **PASS:** `List-only` cách Full ≤1.5 pp Acc và ≤0.1 `#Ans`. **PIVOT:** nếu `Prompt-5` vẫn > SCOUT thì claim chỉ còn là chẩn đoán (đã đúng hướng Option A) |
| 1 → 3.5 | #2 | Trajectory $H_t$, $N_{\text{eff},t}$, mass valid-group theo từng bước denoising (Det vs SCOUT, 95+63 câu) | W3, insight trung tâm | ~6 B200 | **Có** | **PASS:** ≥70% mass valid-group đã khóa trước 25% số bước, trên cả hai mô hình. **PIVOT:** 40–70% thì đổi claim thành "progressive commitment". **STOP claim** nếu <40% |
| 2 → 4.0 | #3 | ≥40 prompt có shared opening tự nhiên, không ép prefix; branch xác định từ ≥16 sample | W2 | ~8 B200 + 1 ngày curate | **Kịp sát hạn (31/12–02/01)** | **PASS:** gain ≥+0.30, cận dưới CI >0 trên cả hai mô hình. **Thất bại** thì Branch-Point xuống Appendix |
| 2 → 4.0 | #4 | Đối chứng AR (Llama/Qwen ~8B) với list-sampling cùng kiểu SCOUT, trên cùng 95 câu | Thiếu AR control; câu hỏi có đặc thù MDLM không | ~10 RTX 3090 | Không (vượt cap ≤5) | **PASS:** khoảng cách `List vs Det` của AR khác MDLM ≥0.3 `#Ans`. Nếu bằng nhau thì đổi framing thành "decoding-general" |
| 3 → 4.5 | #5 | MDLM thứ ba (LLaDA2.0-mini / SDAR): lặp lại #1, #2 | Generality `3.0` | ~25 B200 + 1 tuần kỹ thuật | Không | **PASS:** tiêu chí #2 đạt trên mô hình thứ ba |
| 3 → 4.5 | #6 | `b̂` không dùng oracle (entropy/margin tại token nội dung đầu) + test preregistered mới, cấu hình khóa trước, domain khác dev | W4, mất vai trò mitigation | ~30 B200 + 2 tuần | Không | **PASS:** `#Ans` > `Prompt-5` **và** `EGI-16` với cận dưới CI >0 cùng compute. **Thất bại** thì giữ bài ở dạng analysis-only |

Cho `04/01`: **#0 + #1 + #2 + #3** (4 thực nghiệm, trong hard cap ≤5).

---

## 5. Danh sách CẮT / CẤM (kể cả khi nhắm `4.5`)

1. **Cấm tune `β` thêm** hoặc mở lại grid 122 configs. Khóa cấu hình, báo cáo một cấu hình duy nhất.
2. **Cấm claim "SCOUT is SOTA mitigation"** khi held-out âm và `Prompt-5` còn thắng.
3. **Cắt Infinity-Chat khỏi Main.** Chỉ giữ 1 câu và Appendix.
4. **Cấm claim knowledge collapse ở mức tham số.** Chỉ nói *inference-time answer collapse*.
5. **Cắt Holm 10-arm và LLM-judge** nếu còn phụ thuộc ghost baselines. Không thêm baseline mới (DAEDAL…) trước `04/01`.
6. **Cấm mở rộng lý thuyết.** Eq. (1)/(4) chỉ là occupancy + tilting, không viết thêm Proposition. Eq. (3): ghi lỗi thành limitation hoặc thay bằng `σ(s)` trong #1. **Không** làm ablation riêng.
7. **Cắt `fig_long`** và mọi kết quả long-form không có CI.
8. **Trần Appendix ≤12 trang.** Không thêm thực nghiệm nào ngoài bảng ở Mục 4. Mọi ý tưởng mới ghi vào "Future work".

---

## 6. Khuyến nghị cuối cùng

**Tôi khuyến nghị Con đường 1: nộp `2027-01-04 AoE`, kèm một điểm cắt cứng ngày `30/12`.**

- **Lý do nộp:**
  - Theme "Homogenization and Knowledge Collapse" chỉ có ở ACL 2027 và đây là lợi thế khó lặp lại.
  - Jeon và Che đã có preprint từ 09–10/2026. Mỗi chu kỳ chậm thêm thì phần novelty còn lại càng mỏng.
  - Gói #0 + #1 + #2 + #3 đưa bài từ `2.5` lên **`3.0–3.5`**. Mức đó đủ cho Findings chắc chắn và có cửa Main nhỏ.
  - Review ARR sẽ là đầu vào miễn phí cho Tầng 3.
- **Điều kiện bắt buộc:** nộp theo **Option A**: phân tích trước, `First-Content-Token Commitment` là trung tâm, SCOUT chỉ là probe, kết quả âm nằm trong Main.
- **Điểm cắt:** nếu ngày `30/12` rescoring sau sửa alias làm sụp `List-only ≈ Full` hoặc xóa >50% lợi thế coverage, thì **dừng ngay và chuyển sang Con đường 2**. Nộp một bản có số liệu sai còn tệ hơn bỏ lỡ hạn.
- **Còn mục tiêu `4.5`:** đó là việc của **8–10 tuần tiếp theo** (#4–#6), cho một bản resubmit trong chu kỳ sau. Không cần đánh đổi `04/01` để đạt nó, vì Con đường 2 cũng không giúp `4.5` đến sớm hơn.
