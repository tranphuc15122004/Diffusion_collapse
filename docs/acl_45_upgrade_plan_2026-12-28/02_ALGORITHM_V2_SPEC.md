# 02 — Đặc Tả Thuật Toán `v2` (`UPGRADE-PROBE`)

> **Phán quyết `3–0` (`Astra 6.3` × `Sol gpt-6.2-sol` [fallback công khai cho Claude 429] × `Neon`):**
> Xây dựng **`v2` (`Branch-First Probe`)** như một **can thiệp nhân quả tối giản suy thẳng từ cơ chế (*mechanism-derived intervention / proof-of-concept*)** — **KHÔNG** bán làm SOTA universal decoder, và **giữ nguyên `SCOUT v1` + `List-only`** sau `#0` làm đối chứng *position-1 / historical ablations*.

---

## 1. Vì Sao Phải Nâng Cấp Khỏi `SCOUT v1` (Nhưng Không Được Over-Engineer)?

| Điểm yếu đã chứng minh của `SCOUT v1` | `v2` (`UPGRADE-PROBE`) xử lý thế nào |
| :--- | :--- |
| Cố định **vị trí 1** (sụp khi có required prefix / $b>1$, trùng giả định `REFT`) | Ước lượng **$\hat{b}$ phi-oracle** từ pilot draws hoặc entropy sớm |
| Không xử lý **Late-Context Backward Suppression** | **Branch-Before-Context schedule** (`0` extra NFE): chặn commit hậu cảnh/$<EOS>$/template trước khi $\hat{b}$ commit |
| `Eq. (3)` `exp(β s)` không chặn, đè đáp án đúng thứ cấp (`Tesla 7.06% → 0.07%`) | **Mặc định TẮT `exp(β s)`** (`2–1`), giữ posterior gốc; chỉ mở *bounded calibrated Bayes gate* làm ablation bậc 3 nếu `(1)+(2)` PASS |
| Luật chọn `β` nhìn thẳng `EGI` + grid `122` config | **`0` grid-search, `0` nhìn `EGI`/test**; khóa duy nhất `config_lock.json` trên dev trước `#3/#4/#5b` |

---

## 2. Đúng 2 Thành Phần Lõi (`+ 1` Ablation Bậc 3 Tùy Chọn)

### Thành phần ① — Non-Oracle Branch-Point Estimator ($\hat{b}$)
*Không đọc gold answers, verifier hay evaluation draws. Mọi chi phí pilot tính đủ vào tổng ngân sách NFE/draws end-to-end.*

Hai ứng viên cài đặt tối giản *(chọn **ĐÚNG 1** trên `CoverageQA-dev` ≤50 câu ở Batch 1 rồi khóa cứng `config_lock.json`)*:
- **Biến thể A — Pilot Token-Trie (`Astra` & `Sol` ưu tiên):** Chạy `m ∈ {4, 8}` pilot draws từ decoder gốc (ngân sách cố định), chuẩn hóa answer span (bỏ EOS/padding/token format), dựng token trie. Chọn $\hat{b}$ là **vị trí content token đầu tiên** nơi xuất hiện $\ge 2$ continuation khác nhau tại cùng common prefix (ngưỡng hard gate: vd. `≥3` pilot draws hợp lệ format và `≥2` nhánh mỗi nhánh có hỗ trợ `≥1–2` draws). Nếu pilot đã collapse không thấy nhánh → **abstain**, fallback decoder gốc và **báo cáo rõ tỷ lệ abstention**.
- **Biến thể B — Early Step-1/2 Entropy Divergence (`Neon`):** $\hat{b} = \min\{j \ge 1 : H(p_j^{(t)}) \ge \tau_H,\; j \notin \text{EOS/pad/template}\}$ (không tốn pilot draws, chỉ dùng `1` ngưỡng vật lý $\tau_H$ cố định trên dev).

*Khuyến nghị thực thi:* Pilot-test cả A và B trên `CoverageQA-dev` (và `dev` của `#5b` DAG) ở Batch 1; chọn biến thể đạt `exact/±1 localization accuracy` cao hơn (tính abstention là miss) mà chi phí end-to-end thấp hơn, sau đó **khóa vĩnh viễn**.

### Thành phần ② — Branch-Before-Context / Anti-Backward-Suppression Schedule (`0` extra NFE)
- Khi $\hat{b}$ **chưa** được unmask ($t < t_{\hat{b}}$):
  - **Cấm / hạ vô cực ưu tiên commit** cho mọi vị trí hậu cảnh $j > \hat{b}$, `<EOS>`, padding, và token template/suffix có thể gây nén ngược.
  - Ưu tiên unmask các token prefix $j < \hat{b}$ (nếu còn masked) rồi **commit $\hat{b}$** tại bước kế tiếp.
- Sau khi $\hat{b}$ đã commit ($t \ge t_{\hat{b}}$): **trả lại nguyên vẹn lịch unmask mặc định** của decoder gốc (confidence-order / TPP).
- **Trên Block-Diffusion (`LLaDA2.0-mini`, `SDAR-8B-Chat-b32`):** ràng buộc trên **chỉ áp dụng bên trong active block** chứa $\hat{b}$ (giữ nguyên causal masking giữa các block).
- **Không** nhân $\exp(\beta s)$ và **không** thêm forward pass.

### Thành phần ③ — *(Mặc định TẮT `2–1`; chỉ chạy như Ablation Bậc 3 sau khi `①+②` PASS)*
- **Bounded Calibrated Bayes Gating (`Neon`):** nếu muốn kiểm tra việc khôi phục sàn Accuracy mà không đè đáp án đúng thứ cấp (`Tesla`-type), thêm:
  $$\tilde{p}_v \propto p_v \cdot \Big[\epsilon + (1-\epsilon)\,\sigma\!\Big(\frac{s_v - \tau}{T}\Big)\Big]$$
  trong đó $\tau, T$ hiệu chuẩn **1 lần duy nhất** bằng NLL/ECE trên `≤50` câu dev sạch ($\epsilon > 0$ cố định, vd. `0.05–0.10`, chặn dưới bảo toàn đuôi đáp án đúng).

---

## 3. Mã Giả Chuẩn (`Algorithm 1: Branch-First v2 Probe`)

```text
Input: prompt x, base decoder D (LLaDA / Dream / Block-Diff), budget K draws,
       locked config (mode ∈ {pilot_trie, early_entropy}, τ_H, m_pilot, optional gate)

1. [Localize b̂ — zero gold/verifier]
   if mode == pilot_trie:
       P ← m_pilot draws from D(x)                 # counted in total K / NFE budget!
       b̂, active ← first_divergent_content_pos(trie(strip_format_eos(P)))
   else:
       logits ← step-1 forward on (x, masked canvas)
       b̂, active ← min { j : j ∉ EOS/pad/template and H(p_j) ≥ τ_H }

2. [Abstention Fallback]
   if not active:
       return standard D(x) draws (log abstention=True)

3. [Branch-Before-Context Unmasking — 0 extra NFE]
   for each draft d = 1 .. K_rem:
       initialize masked canvas (active block on block-diffusion)
       for step t = 1 .. T:
           if b̂ is still masked:
               mask_priority[j] ← -inf  for all j > b̂ and EOS/pad/template
               prioritize prefix j < b̂ then b̂ (keep base commits-per-step k_t)
               at step committing b̂:
                   p_b̂ ← base posterior(x, canvas)[b̂]   # top-p=0.95, T=0.6 (or locked T_b)
                   if optional_bayes_gate_enabled:
                       p_b̂ ← p_b̂ · (ε + (1 - ε) · σ((s - τ)/T_cal))
                   sample x_b̂ ~ p_b̂
           else:
               apply original decoder schedule D on remaining masks
   return all drafts + logs (b̂, active, NFE_total, latency, token trajectory)
```

---

## 4. Ma Trận Ablation Bắt Buộc & Quy Tắc Chống Overfit

**Mọi so sánh đều chạy cùng `top-p=0.95`, cùng số draws $K$ (tính cả `m_pilot`!), báo cáo đầy đủ NFE end-to-end & wall-clock latency:**

| Arm | Mục đích đối chứng |
| :--- | :--- |
| **`v2` (`①+②`, primary)** | Kiểm chứng cơ chế lõi: `b̂` phi-oracle + *branch-before-context* (`0` `exp(β s)`) |
| **`v2 + ③` (optional rung)** | Cô lập tác dụng phụ/lợi ích của *bounded calibrated Bayes gate* |
| **`v2` with `pos-1`** | Tách giá trị *dịch chuyển locus $\hat{b}$* khỏi *branch-first schedule* (so trực tiếp với `REFT`/`v1`) |
| **`v2` with `random-pos`** | Phản chứng placebo (bác bỏ giải thích "chỉ cần thay đổi thứ tự bất kỳ") |
| **`v2` with `no-schedule-change`** | Tách riêng đóng góp của `②` (*anti-backward-suppression*) |
| **`oracle-b` + `②`** | **Diagnostic upper bound** (chỉ để đo khoảng cách $\hat{b}$ vs $b$ — cấm báo như phương pháp triển khai!) |
| **`SCOUT v1` & `List-only`** | Frozen historical controls sau `#0` |
| **`Det`, `EGI-8/16`, `REFT`, `Prompt-5`** | Baselines chuẩn (`Prompt-5` tách riêng nhóm *multi-answer elicitation*) |

**Quy tắc chống overfit cứng:**
1. **`0` grid-search `122` configs**, tối đa `≤3` tham số vật lý (`τ_H` hoặc ngưỡng trie; cặp `τ, T_cal` chỉ khi bật `③`).
2. **`0` nhìn `EGI` hay test set** để chọn bất kỳ tham số/thành phần nào (xóa hẳn kiểu `tables/grid.tex:35`).
3. **Băm SHA-256 & khóa `config_lock.json`** trước khi mở `#3`, `#4`, `#5b`.
4. Bootstrap **theo câu hỏi/instance** (không theo draws).

---

## 5. Cổng Quyết Định `PASS / ABORT` (Dạng Số, Khóa Trước)

| Kiểm định | `PASS` | `ABORT` / Hành động khi trượt |
| :--- | :--- | :--- |
| **Localization (`#3`, nhóm $b>1$)** | Activation `≥50%`; khớp `b̂=b` `≥60%` *(hoặc `|b̂−b| ≤ 1` `≥60%` trên toàn tập tính cả abstention là miss)* | Nếu trượt: không huấn luyện router phức tạp; giữ `b` làm oracle diagnostic upper bound & ghi rõ giới hạn |
| **Mechanism rescue (`#2`)** | $N_{\mathrm{eff},t}$ tăng **`≥10%`** (geometric mean) so với matched context-first / default control, paired 95% CI **`> 0`** trên cả 2 full-canvas Instruct | Nếu CI chứa `0` cả 2 model: **ABORT claim mechanism rescue của `v2`** |
| **Behavioral rescue (`#3` / `#4`)** | Unique correct answers tăng **`≥+0.15..+0.20`** (hoặc `≥+15%` tương đối) so với `pos-1`, paired 95% CI **`> 0`**; Accuracy/validity giảm **`≤1.5–2.0 pp`** (so `List-only` trên `#4`: cận dưới CI `≥−2 pp`); NFE end-to-end `≤1.05×` schedule control | Nếu CI cắt `0` trên cả `#3` & `#4` (LLaDA & Dream): **ABORT nhánh thuật toán `v2`**, đóng bài ở dạng *pure mechanistic & diagnostic analysis* |
| **Optional Bayes gate (`③`)** | Vượt `①+②` **`>+0.05`** đáp án hoặc phục hồi Accuracy `>+2 pp` mà không đè đáp án thứ cấp (`Tesla`-type giữ `≥0.5×` pre-gate) | Nếu `≤+0.05` hoặc tụt Acc `>2 pp`: **ABORT `③` ngay**, giữ `①+②` không tham số |
| **Multi-token (`#5b`)** | Unique verified solutions@K tăng **`≥+10%`** tương đối (95% CI `> 0`), validity@1 tụt **`≤2.0 pp`** | Báo trung thực kết quả âm; không tune lại trên test |
