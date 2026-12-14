# Tổng hợp Kết quả Thuật toán Đề xuất `RAC` & Biểu đồ Chuẩn Paper (Hết Phase II)

> **Trạng thái đóng băng phương pháp (Freeze Status):** `LOCKED_FOR_PHASE_C` (`2026-12-14`)
> **Kiểm toán rò rỉ dữ liệu Test (`Zero Test Leakage`):** `clean_zero_leakage = True` — **`0 / 145`** câu `test_unseen` và **`0 / 30`** câu `short_test_30` bị chạm tới (quét trên `551` file `run_meta.json` và `553` file `predictions.jsonl`). Toàn bộ kết quả trong tài liệu này chạy trên tập **Validation (`val_unseen`)**; tập **Test cuối cùng (`Phase C`)** vẫn được khóa kín.
> **Ngân sách Colab còn lại cho Phase C:** **`104.02 CU`** (`0` phiên GPU đang chạy).
> **Nguồn số liệu gốc (Verified JSONs):** [phase2b1_gate1_summary.json](../../results/stage2_phase2b1/phase2b1_gate1_summary.json) | [phase2c_summary.json](../../results/stage2_phase2c/phase2c_summary.json) | [phase2d_summary.json](../../results/stage2_phase2d/phase2d_summary.json) | [STAGE2_FREEZE_AND_PREREG_AMENDMENT.md](../../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md)
> **Script vẽ hình tự động (`uv run`):** [generate_phase2_figures.py](../../scripts/generate_phase2_figures.py)

---

## Tóm tắt nhanh & Quy ước đọc bảng

### 1. Thuật toán đề xuất: `RAC` (*Reachability-Aware Commitment*)

* **Vấn đề gốc của Diffusion LLM:** Ở mỗi bước giải mã, cơ chế mặc định (`Det`) luôn chọn mở các ô có độ tự tin cao nhất. Tuy nhiên, ký tự dễ tự tin nhất lại thường là dấu kết thúc câu `<eos>`, dẫn đến hai lỗi chí mạng: (1) chèn `<eos>` ngay ở đầu câu gây **câu trả lời rỗng/cụt** (đặc biệt trên `Dream-7B`), và (2) chèn `<eos>` vào bên trái phần chữ đã sinh ở bên phải khiến **nội dung đã viết bị cắt cụt bỏ đi (`OcclTok`)** (đặc biệt trên `LLaDA-8B`). Ngoài ra, chọn cứng nhắc lặp lại cùng vị trí khiến 8 lần sinh bị **trùng ý (mất đa dạng)**.
* **Giải pháp của `RAC`:** Giữ nguyên **100% trọng số mô hình**, **không cần huấn luyện lại**, **không tốn thêm bước tính toán (matched NFE)**, và **không bóp méo phân phối từ vựng (`Strict-TPP`)** — chỉ thay đổi *cách chọn tập $k_t$ ô được mở ở mỗi bước* bằng phân phối tập con:
  $$
  Q_{\text{RAC}}(S) \propto Q_0(S)\,\exp\!\Big(\alpha\,U_t(S) - \gamma\,R_t^{\text{all}}(S)\Big), \qquad (\alpha = 3.0,\ \gamma = 18.0,\ Q_0 = \text{PL15})
  $$

  * $U_t(S)$ ưu tiên mở ô giàu đa dạng nội dung ở vùng vẫn còn đang hiển thị trước điểm dừng $B_t$.
  * $R_t^{\text{all}}(S)$ phạt nặng ô có nguy cơ rơi vào `<eos>` rồi che khuất toàn bộ phần nội dung (đã commit và đang mask) nằm bên phải nó trước $B_t$.
  * Một **cấu hình duy nhất** dùng chung cho cả **4 mô hình** (`Dream-7B`, `LLaDA-8B`, `SDAR-8B-Chat-b32`, `LLaDA2.0-mini`) và **3 bộ dữ liệu**.

### 2. Ý nghĩa các bộ dữ liệu & đối thủ so sánh

* **`Infinity-Chat` (Viết mở — `20q, K=8, L=128, T=64`):** Đo **% Câu sạch (`Clean`)**, **% Cặp câu sạch hợp lệ `P(both)`**, và **Đa dạng có ích (`SVP`)** (vừa sạch vừa khác biệt ý nghĩa giữa 8 lần sinh).
* **`CoverageQA` (Hỏi đáp kiến thức nhiều đáp án — `20q, K=8, L=64, T=32`):** Đo **% Đáp án đúng (`Accuracy`)** để chống nói bừa, và **Số nhóm đáp án đúng khác nhau (`Groups`)** / **`Recall@8`**.
* **`Short32` (Kiểm tra độ ngắn — `24q, K=8, L=64, T=32`):** Đảm bảo tỷ lệ tuân thủ câu trả lời ngắn đạt ngưỡng an toàn **$\ge 85.0\%$**.
* **Các Baseline đối chứng:** `Det` (Mặc định của mô hình), `PL15` (bản bóc tách của chính `RAC`: chỉ lấy phần chọn ngẫu nhiên cơ sở, **tắt** $U_t$ và $R_t^{\text{all}}$), `TLC` (Two-Temperature), `EGI` (Entropy-Guided), và `DAEDAL` (Dynamic NFE, chạy thêm bước tính toán).

### 3. Quy ước ký hiệu trong toàn bộ các bảng

* **In đậm (`**x**`)**: Giá trị **tốt nhất (Hạng 1)** trong nhóm so sánh cùng ngân sách bước giải mã (NFE cố định).
* <u>Gạch chân ()</u>: Giá trị **tốt nhì (Hạng 2)** trong nhóm so sánh cùng ngân sách NFE cố định.
* **`(↑)`**: Càng cao càng tốt; **`(↓)`**: Càng thấp càng tốt; dấu **`*`**: có ý nghĩa thống kê ($p < 0.05$ hoặc khoảng tin cậy 95% không chứa $0$).

---

## Cơ chế `RAC` & Ablation tương tác (`U_add` vs `Joint`)

![Cơ chế thuật toán RAC và Ablation U_add vs Joint](figures/fig5_rac_method_overview_and_ablation.png)
*Hình 5 ([PDF](figures/fig5_rac_method_overview_and_ablation.pdf)): (a) Cơ chế `Det` gây dừng sớm ở Pos 0 và cắt cụt token bên phải `<eos>`, trong khi `RAC` phạt rủi ro che khuất $R_t^{\text{all}}$ và thưởng nội dung còn hiển thị $U_t$ với `0` extra NFE; (b) Bóc tách `U_add` vs `Joint` trên `Infinity-Chat Seed 101`.*

### Bảng 6B: Bóc tách thành phần tương tác bậc hai (`Infinity-Chat, Seed 101`)

| Mô hình          | Biến thể                                            | % Câu sạch `(↑)` | Đa dạng `SVP` `(↑)` | `Pos0 EOS` `(↓)` | `OcclTok` `(↓)` | Kết luận báo cáo trung thực                                      |
| :----------------- | :---------------------------------------------------- | :-------------------: | :------------------------: | :-------------------: | :------------------: | :-------------------------------------------------------------------- |
| **Dream-7B** | `PL15` (tắt RAC)                                   |         80.0%         |           0.1345           |        14/160        |     **0**     | Nền đối chứng chỉ có prior                                      |
| **Dream-7B** | `RAC (U_add)` (bỏ tương tác bậc 2 trong `U`) |    **88.1%**    |       <u>0.1378</u>       |    **7/160**    |     **0**     | Gần như đồng nhất `Joint` (`ΔSVP = +0.0003`, `p=1.00`)    |
| **Dream-7B** | **`RAC (Joint)` (Bản đóng băng)**         |    **88.1%**    |      **0.1380**      |    **7/160**    |     **0**     | Động lực chính đến từ `PL15 + U + R_all` (`+8.1 pp` Sạch) |
| **LLaDA-8B** | `PL15` (tắt RAC)                                   |         88.8%         |           0.1484           |         2/160         |     **0**     | Nền đối chứng chỉ có prior                                      |
| **LLaDA-8B** | `RAC (U_add)` (bỏ tương tác bậc 2 trong `U`) |    **93.1%**    |      **0.1618**      |    **1/160**    |       <u>1</u>       | Gần như đồng nhất `Joint` (`ΔSVP = -0.0006`, `p=1.00`)    |
| **LLaDA-8B** | **`RAC (Joint)` (Bản đóng băng)**         |    **93.1%**    |       <u>0.1612</u>       |    **1/160**    |       <u>1</u>       | Báo cáo thẳng thắn kèm cấu trúc lý thuyết Prop. 3            |

---

## Mục 1: So sánh toàn diện với các External Baselines (`Seed 101`)

![Pareto Frontier: Đa dạng viết mở vs Độ chính xác kiến thức](figures/fig1_pareto_external_baselines.png)
*Hình 1 ([PDF](figures/fig1_pareto_external_baselines.pdf)): Biên đánh đổi Pareto giữa **Đa dạng viết mở (`InfChat SVP`, trục hoành)** và **Độ chính xác kiến thức (`CoverageQA Accuracy %`, trục tung)** trên `Seed 101` (kèm mốc `DAEDAL s42` NFE động). Kích thước điểm tỷ lệ theo `% Câu sạch`. Vùng xanh là miền an toàn bảo toàn kiến thức (`≥ Det − 3 pp`).*

### Bảng 1A: So sánh đầy đủ trên bộ Viết mở `Infinity-Chat` (`20q, K=8, L=128, T=64, Seed 101`)

| Mô hình          | Phương pháp                              | Số bước (NFE) | % Câu sạch `(↑)` | `P(both)` `(↑)` | Đa dạng `SVP` `(↑)` | `Pos0 EOS` `(↓)` | `OcclTok` `(↓)` | **Cải thiện của `RAC` so với dòng này (`Δ Sạch` / `Δ SVP`)**      |
| :----------------- | :------------------------------------------ | :--------------: | :-------------------: | :------------------: | :------------------------: | :-------------------: | :------------------: | :------------------------------------------------------------------------------------- |
| **Dream-7B** | Mặc định (`Det`)                       |       64.0       |         77.5%         |        75.5%        |           0.0964           |        16/160        |     **0**     | **`+10.6 pp`** / **`+0.0417*`** (`+43.3%`, `p=0.022`)              |
| **Dream-7B** | Ngẫu nhiên cơ sở (`PL15`)             |       64.0       |         80.0%         |        69.3%        |           0.1345           |        14/160        |     **0**     | **`+8.1 pp*`** / **`+0.0036`** (giảm 50% rỗng đầu câu)            |
| **Dream-7B** | Đối thủ `TLC` ($T_{\text{pos}}=1.0$) |       64.0       |         86.9%         |        77.7%        |       <u>0.1470</u>       |     <u>3/160</u>     |     **0**     | **`+1.2 pp`** / `-0.0090`                                                    |
| **Dream-7B** | Đối thủ `EGI`                          |       64.0       |    **94.4%**    |   **90.2%**   |      **0.1803**      |    **0/160**    |     **0**     | `-6.3 pp` / `-0.0422` *(nhưng `EGI` sập kiến thức ở Bảng 1B)*            |
| **Dream-7B** | **`RAC` (Của chúng ta)**          |       64.0       |     <u>88.1%</u>     |     <u>79.8%</u>     |           0.1380           |         7/160         |     **0**     | *— (Phương pháp đề xuất, NFE cố định 64)*                                  |
| *Dream-7B*       | *`DAEDAL` (NFE động, ref s42)*        |     *79.3*     |       *76.9%*       |      *69.5%*      |         *0.0742*         |      *20/160*      |        *—*        | **`+11.2 pp`** / **`+0.0638`** *(tiết kiệm **15.3 bước**)* |
|                    |                                             |                  |                      |                      |                            |                      |                      |                                                                                        |
| **LLaDA-8B** | Mặc định (`Det`)                       |       64.0       |         86.9%         |        80.4%        |           0.1285           |    **0/160**    |          23          | **`+6.2 pp`** / **`+0.0327`** (`+25.4%`, `OcclTok 23→1`)          |
| **LLaDA-8B** | Ngẫu nhiên cơ sở (`PL15`)             |       64.0       |         88.8%         |        80.2%        |           0.1484           |         2/160         |     **0**     | **`+4.4 pp`** / **`+0.0128`** (`+8.6%`)                              |
| **LLaDA-8B** | Đối thủ `TLC` ($T_{\text{pos}}=1.0$) |       64.0       |     <u>89.4%</u>     |     <u>81.4%</u>     |       <u>0.1631</u>       |     <u>1/160</u>     |       <u>1</u>       | **`+3.8 pp*`** / `-0.0019` *(xấp xỉ ngang SVP, sạch hơn hẳn)*         |
| **LLaDA-8B** | Đối thủ `EGI`                          |       64.0       |         88.8%         |        81.2%        |      **0.1730**      |    **0/160**    |          12          | **`+4.4 pp`** / `-0.0118` *(và `EGI` sập `-16.9 pp*` ở Bảng 1B)*   |
| **LLaDA-8B** | **`RAC` (Của chúng ta)**          |       64.0       |    **93.1%**    |   **88.4%**   |           0.1612           |     <u>1/160</u>     |       <u>1</u>       | *— (Phương pháp đề xuất, Hạng 1 Độ sạch & `P(both)`)*                   |
| *LLaDA-8B*       | *`DAEDAL` (NFE động, ref s42)*        |     *81.7*     |       *78.8%*       |      *72.9%*      |         *0.0904*         |       *0/160*       |        *—*        | **`+14.4 pp`** / **`+0.0708`** *(tiết kiệm **17.7 bước**)* |

### Bảng 1B: So sánh đầy đủ trên bộ Hỏi đáp Kiến thức `CoverageQA` (`20q, K=8, L=64, T=32, Seed 101`)

| Mô hình          | Phương pháp                              | Số bước (NFE) | `Hits` `(↑)` | Số nhóm đúng `Groups` `(↑)` | `Recall@8` `(↑)` | % Đáp án đúng `Accuracy` `(↑)` | **Cải thiện của `RAC` so với dòng này (`Δ Acc` / `Δ Groups`)** |
| :----------------- | :------------------------------------------ | :--------------: | :---------------: | :----------------------------------: | :-------------------: | :--------------------------------------: | :--------------------------------------------------------------------------------- |
| **Dream-7B** | Mặc định (`Det`)                       |       32.0       |        90        |                  23                  |        0.0722        |                  56.3%                  | **`+4.4 pp`** / **`+6 nhóm`** (`+26.1%`)                        |
| **Dream-7B** | Ngẫu nhiên cơ sở (`PL15`)             |       32.0       |   **100**   |             **37**             |   **0.1160**   |             **62.5%**             | `-1.9 pp` / `-8 nhóm` *(xem Bảng 3: TB 3 seeds gần hòa)*                 |
| **Dream-7B** | Đối thủ `TLC` ($T_{\text{pos}}=1.0$) |       32.0       |        95        |              <u>36</u>              |     <u>0.0914</u>     |                  59.4%                  | **`+1.2 pp`** / `-7 nhóm`                                               |
| **Dream-7B** | Đối thủ `EGI`                          |       32.0       |        87        |                  28                  |        0.0849        |                  54.4%                  | **`+6.2 pp`** / **`+1 nhóm`**                                     |
| **Dream-7B** | **`RAC` (Của chúng ta)**          |       32.0       |     <u>97</u>     |                  29                  |        0.0840        |               <u>60.6%</u>               | *— (Hạng 2 Accuracy & Hits; vượt xa Mặc định)*                            |
| *Dream-7B*       | *`DAEDAL` (NFE động, ref s42)*        |     *20.2*     |      *107*      |                *34*                |      *0.0939*      |                *66.9%*                | *(khác seed & NFE động; `DAEDAL` yếu nhất ở Bảng 1A)*                   |
|                    |                                             |                  |                  |                                      |                      |                                          |                                                                                    |
| **LLaDA-8B** | Mặc định (`Det`)                       |       32.0       |   **104**   |                  22                  |        0.0709        |             **65.0%**             | `-2.5 pp` *(đạt ngưỡng NI)* / **`+10 nhóm`** (`+45.5%`)         |
| **LLaDA-8B** | Ngẫu nhiên cơ sở (`PL15`)             |       32.0       |    <u>102</u>    |                  26                  |        0.0747        |               <u>63.7%</u>               | `-1.3 pp` / **`+6 nhóm`** (`+23.1%`)                                  |
| **LLaDA-8B** | Đối thủ `TLC` ($T_{\text{pos}}=1.0$) |       32.0       |        92        |              <u>27</u>              |   **0.0906**   |                  57.5%                  | **`+5.0 pp*`** (`[+1.2,+8.7]`) / **`+5 nhóm`**                  |
| **LLaDA-8B** | Đối thủ `EGI`                          |       32.0       |        73        |                  24                  |        0.0700        |                  45.6%                  | **`+16.9 pp*`** (`[+4.4,+30.0]`) / **`+8 nhóm`**                |
| **LLaDA-8B** | **`RAC` (Của chúng ta)**          |       32.0       |        100        |             **32**             |     <u>0.0851</u>     |                  62.5%                  | *— (Hạng 1 Số nhóm đúng, Hạng 2 Recall, bảo toàn Accuracy)*             |
| *LLaDA-8B*       | *`DAEDAL` (NFE động, ref s42)*        |     *5.5*     |      *102*      |                *24*                |      *0.0733*      |                *63.7%*                | *(`RAC` tìm được nhiều hơn `+8 nhóm`)*                                |

---

## Mục 2: Tái lập Đa-Seed trên `Infinity-Chat` & Bằng chứng Cơ chế (`Seeds 42, 101, 202`)

![Tái lập đa-seed Infinity-Chat và giảm lỗi cơ chế](figures/fig2_multiseed_infchat_and_mechanism.png)
*Hình 2 ([PDF](figures/fig2_multiseed_infchat_and_mechanism.pdf)): (a) `SVP` trung bình 3 seeds cùng giá trị từng seed (`42, 101, 202`); (b) `% Câu sạch` (thanh đứng + điểm từng seed) và `P(both valid)` (hình thoi vàng); (c) Tổng lỗi dừng sớm Pos0 `<eos>` trên Dream (`43 → 19`, `-56%`) và token bị che khuất trên LLaDA (`116 → 2`, `-98.3%`).*

### Bảng 2: Trung bình đa-seed trên `Infinity-Chat` (`20q, K=8, 64 bước`)

| Mô hình          | Tập Seed                                | Phương pháp                     | % Câu sạch `(↑)` | `P(both)` `(↑)` | `SVP` `(↑)` | Tổng `Pos0 EOS` `(↓)` | Tổng `OcclTok` `(↓)` | **Cải thiện của `RAC` so với dòng này**                                                                |
| :----------------- | :--------------------------------------- | :--------------------------------- | :-------------------: | :------------------: | :--------------: | :-------------------------: | :------------------------: | :------------------------------------------------------------------------------------------------------------------- |
| **Dream-7B** | **2 Fresh Seeds** (`101, 202`)   | Mặc định (`Det`)              |         78.8%         |     <u>76.0%</u>     |      0.0976      |           30/320           |        **0**        | Sạch **`+9.4 pp`**, `SVP` **`+0.0477*`** (`p_holm=0.0036`)                                      |
| **Dream-7B** | **2 Fresh Seeds** (`101, 202`)   | Ngẫu nhiên cơ sở (`PL15`)    |     <u>81.9%</u>     |        71.4%        |  <u>0.1331</u>  |        <u>25/320</u>        |          <u>1</u>          | Sạch **`+6.3 pp*`**, `P(both)` **`+8.6 pp`**, `SVP` **`+0.0122`**                       |
| **Dream-7B** | **2 Fresh Seeds** (`101, 202`)   | **`RAC` (Của chúng ta)** |    **88.1%**    |   **80.0%**   | **0.1454** |      **14/320**      |        **0**        | *— (Hạng 1 toàn diện mọi chỉ số)*                                                                           |
| **Dream-7B** | **Cả 3 Seeds** (`42, 101, 202`) | Mặc định (`Det`)              |         79.2%         |     <u>76.3%</u>     |      0.0987      |           43/480           |        **0**        | Sạch **`+8.8 pp`**, `SVP` **`+0.0489*`** (`p_holm=0.0136`)                                      |
| **Dream-7B** | **Cả 3 Seeds** (`42, 101, 202`) | Ngẫu nhiên cơ sở (`PL15`)    |     <u>82.5%</u>     |        72.3%        |  <u>0.1369</u>  |        <u>35/480</u>        |          <u>1</u>          | Sạch **`+5.4 pp*`**, `P(both)` **`+7.4 pp*`**, `SVP` **`+0.0108`**                      |
| **Dream-7B** | **Cả 3 Seeds** (`42, 101, 202`) | **`RAC` (Của chúng ta)** |    **87.9%**    |   **79.6%**   | **0.1476** |      **19/480**      |        **0**        | *— (Hạng 1 toàn diện mọi chỉ số)*                                                                           |
|                    |                                          |                                    |                      |                      |                  |                            |                            |                                                                                                                      |
| **LLaDA-8B** | **2 Fresh Seeds** (`101, 202`)   | Mặc định (`Det`)              |         85.6%         |        79.7%        |      0.1232      |       **0/320**       |             85             | Sạch **`+6.9 pp`**, `SVP` **`+0.0408*`** (`p_holm=0.0282`), `Occl 85→1`                      |
| **LLaDA-8B** | **2 Fresh Seeds** (`101, 202`)   | Ngẫu nhiên cơ sở (`PL15`)    |     <u>88.4%</u>     |     <u>80.0%</u>     |  <u>0.1494</u>  |            2/320            |        **0**        | Sạch **`+4.1 pp*`**, `P(both)` **`+7.1 pp*`**, `SVP` **`+0.0146`**                      |
| **LLaDA-8B** | **2 Fresh Seeds** (`101, 202`)   | **`RAC` (Của chúng ta)** |    **92.5%**    |   **87.1%**   | **0.1641** |        <u>1/320</u>        |          <u>1</u>          | *— (Hạng 1 Sạch, `P(both)`, `SVP`)*                                                                         |
| **LLaDA-8B** | **Cả 3 Seeds** (`42, 101, 202`) | Mặc định (`Det`)              |         85.4%         |        78.8%        |      0.1212      |       **0/480**       |            116            | Sạch **`+7.5 pp`**, `SVP` **`+0.0441*`** (`p_holm=0.0265`), `Occl 116→2`                     |
| **LLaDA-8B** | **Cả 3 Seeds** (`42, 101, 202`) | Ngẫu nhiên cơ sở (`PL15`)    |     <u>87.9%</u>     |     <u>79.2%</u>     |  <u>0.1435</u>  |            2/480            |        **0**        | Sạch **`+5.0 pp*`**, `P(both)` **`+8.5 pp*`**, `SVP` **`+0.0219*`** (`p_holm=0.0268`) |
| **LLaDA-8B** | **Cả 3 Seeds** (`42, 101, 202`) | **`RAC` (Của chúng ta)** |    **92.9%**    |   **87.7%**   | **0.1653** |        <u>1/480</u>        |          <u>2</u>          | *— (Hạng 1 Sạch, `P(both)`, `SVP`)*                                                                         |

---

## Mục 3: Tái lập Đa-Seed `CoverageQA` & Đường cong mở rộng `K = 2 → 16`

![CoverageQA đa-seed, so sánh baseline và đường cong K=2..16](figures/fig3_covqa_multiseed_and_scaling.png)
*Hình 3 ([PDF](figures/fig3_covqa_multiseed_and_scaling.pdf)): (a) Số nhóm đáp án đúng và Accuracy trên nhiều seeds; (b) Độ chính xác `CoverageQA` so với `TLC` & `EGI` (chỉ ra cú sập `-16.9 pp*` của `EGI` trên LLaDA); (c) Đường cong mở rộng `InfChat SVP` theo $K \in \{2,4,8,16\}$; (d) Đường cong mở rộng `CoverageQA Groups` theo $K \in \{2,4,8,16\}$.*

### Bảng 3: Tái lập đa-seed trên `CoverageQA` (`20q, K=8, 32 bước`)

| Mô hình          | Tập Seed                                | Phương pháp                     | TB `Hits` `(↑)` | TB `Groups` `(↑)` | `Recall@8` `(↑)` | `Accuracy` `(↑)` | **Cải thiện của `RAC` so với dòng này**                                            |
| :----------------- | :--------------------------------------- | :--------------------------------- | :------------------: | :--------------------: | :-------------------: | :-------------------: | :----------------------------------------------------------------------------------------------- |
| **Dream-7B** | **2 Fresh Seeds** (`101, 202`)   | Mặc định (`Det`)              |         92.5         |          22.5          |        0.0713        |         57.8%         | **`+7.5 nhóm`**, Recall **`+0.0144`** (`p=0.067`), Acc **`+2.2 pp`**  |
| **Dream-7B** | **2 Fresh Seeds** (`101, 202`)   | Ngẫu nhiên cơ sở (`PL15`)    |    **97.5**    |     **32.0**     |   **0.0965**   |    **60.9%**    | `-2.0 nhóm`, Recall `-0.0108` (`p=0.261`), Acc `-0.9 pp`                                |
| **Dream-7B** | **2 Fresh Seeds** (`101, 202`)   | **`RAC` (Của chúng ta)** |     <u>96.0</u>     |      <u>30.0</u>      |     <u>0.0857</u>     |     <u>60.0%</u>     | *— (Hạng 2, vượt mạnh Mặc định)*                                                       |
| **Dream-7B** | **Cả 3 Seeds** (`42, 101, 202`) | Mặc định (`Det`)              |         92.3         |          23.0          |        0.0717        |         57.7%         | **`+8.0 nhóm`**, Recall **`+0.0169*`** (`p=0.015`), Acc **`+3.1 pp`** |
| **Dream-7B** | **Cả 3 Seeds** (`42, 101, 202`) | Ngẫu nhiên cơ sở (`PL15`)    |     <u>96.7</u>     |     **32.0**     |   **0.0953**   |     <u>60.4%</u>     | `-1.0 nhóm`, Recall `-0.0066` (`p=0.386`), Acc **`+0.4 pp`**                      |
| **Dream-7B** | **Cả 3 Seeds** (`42, 101, 202`) | **`RAC` (Của chúng ta)** |    **97.3**    |      <u>31.0</u>      |     <u>0.0887</u>     |    **60.8%**    | *— (Hạng 1 `Hits` & `Accuracy`, vượt mạnh Mặc định)*                               |
|                    |                                          |                                    |                      |                        |                      |                      |                                                                                                  |
| **LLaDA-8B** | **2 Fresh Seeds** (`101, 202`)   | Mặc định (`Det`)              |   **103.0**   |          22.0          |        0.0688        |    **64.4%**    | **`+6.5 nhóm`**, Recall **`+0.0096`**, Acc `-1.6 pp` *(đạt NI)*           |
| **LLaDA-8B** | **2 Fresh Seeds** (`101, 202`)   | Ngẫu nhiên cơ sở (`PL15`)    |     <u>101.5</u>     |      <u>25.0</u>      |     <u>0.0720</u>     |     <u>63.4%</u>     | **`+3.5 nhóm`**, Recall **`+0.0064*`** (`p=0.031`), Acc `-0.6 pp`           |
| **LLaDA-8B** | **2 Fresh Seeds** (`101, 202`)   | **`RAC` (Của chúng ta)** |        100.5        |     **28.5**     |   **0.0784**   |         62.8%         | *— (Hạng 1 `Groups` & `Recall` trên 2 fresh seeds)*                                     |
| **LLaDA-8B** | **Cả 3 Seeds** (`42, 101, 202`) | Mặc định (`Det`)              |   **103.3**   |          22.7          |   **0.0745**   |    **64.6%**    | **`+3.3 nhóm`**, Recall `-0.0009` *(do s42)*, Acc `-2.5 pp` *(đạt NI)*        |
| **LLaDA-8B** | **Cả 3 Seeds** (`42, 101, 202`) | Ngẫu nhiên cơ sở (`PL15`)    |     <u>100.3</u>     |      <u>24.3</u>      |        0.0711        |     <u>62.7%</u>     | **`+1.7 nhóm`**, Recall **`+0.0025`**, Acc `-0.6 pp`                          |
| **LLaDA-8B** | **Cả 3 Seeds** (`42, 101, 202`) | **`RAC` (Của chúng ta)** |         99.3         |     **26.0**     |     <u>0.0736</u>     |         62.1%         | *— (Hạng 1 `Groups`, giữ `Acc` trong vùng an toàn `≥ −3 pp`)*                     |

### Bảng 6A: Đường cong mở rộng theo số lần sinh $K \in \{2, 4, 8, 16\}$ *(gộp 2 fresh seeds `101 + 202`)*

| Mô hình          | Bộ dữ liệu & Chỉ số              | Phương pháp                     |    `K = 2`    |    `K = 4`    |    `K = 8`    |    `K = 16`    | **Cải thiện của `RAC` tại `K = 16`** |
| :----------------- | :------------------------------------ | :--------------------------------- | :--------------: | :--------------: | :--------------: | :--------------: | :------------------------------------------------- |
| **Dream-7B** | `Infinity-Chat` — `SVP` `(↑)` | Mặc định (`Det`)              |      0.1122      |      0.0993      |      0.0964      |      0.0983      | **`+0.0489`** (`+49.7%`)                 |
| **Dream-7B** | `Infinity-Chat` — `SVP` `(↑)` | Ngẫu nhiên cơ sở (`PL15`)    |  <u>0.1355</u>  |  <u>0.1222</u>  |  <u>0.1345</u>  |  <u>0.1353</u>  | **`+0.0119`** (`+8.8%`)                  |
| **Dream-7B** | `Infinity-Chat` — `SVP` `(↑)` | **`RAC` (Của chúng ta)** | **0.1377** | **0.1341** | **0.1380** | **0.1472** | *— (Hạng 1 ở mọi mức $K$)*                |
| **LLaDA-8B** | `Infinity-Chat` — `SVP` `(↑)` | Mặc định (`Det`)              |      0.1474      |      0.1139      |      0.1285      |      0.1255      | **`+0.0378`** (`+30.1%`)                 |
| **LLaDA-8B** | `Infinity-Chat` — `SVP` `(↑)` | Ngẫu nhiên cơ sở (`PL15`)    | **0.1777** |  <u>0.1523</u>  |  <u>0.1484</u>  |  <u>0.1487</u>  | **`+0.0146`** (`+9.8%`)                  |
| **LLaDA-8B** | `Infinity-Chat` — `SVP` `(↑)` | **`RAC` (Của chúng ta)** |  <u>0.1638</u>  | **0.1538** | **0.1612** | **0.1633** | *— (Hạng 1 từ $K = 4$ đến $K = 16$)*    |
|                    |                                       |                                    |                  |                  |                  |                  |                                                    |
| **Dream-7B** | `CoverageQA` — `Groups` `(↑)` | Mặc định (`Det`)              |    <u>15</u>    |        20        |        23        |        26        | **`+10 nhóm`** (`+38.5%`)               |
| **Dream-7B** | `CoverageQA` — `Groups` `(↑)` | Ngẫu nhiên cơ sở (`PL15`)    |   **17**   |   **26**   |   **37**   |   **42**   | `-6 nhóm`                                       |
| **Dream-7B** | `CoverageQA` — `Groups` `(↑)` | **`RAC` (Của chúng ta)** |    <u>15</u>    |    <u>21</u>    |    <u>29</u>    |    <u>36</u>    | *— (Hạng 2, vượt mạnh Mặc định)*         |
| **LLaDA-8B** | `CoverageQA` — `Groups` `(↑)` | Mặc định (`Det`)              |        14        |        21        |        22        |        27        | **`+9 nhóm`** (`+33.3%`)                |
| **LLaDA-8B** | `CoverageQA` — `Groups` `(↑)` | Ngẫu nhiên cơ sở (`PL15`)    |   **18**   |    <u>22</u>    |    <u>26</u>    |    <u>30</u>    | **`+6 nhóm`** (`+20.0%`)                |
| **LLaDA-8B** | `CoverageQA` — `Groups` `(↑)` | **`RAC` (Của chúng ta)** |   **18**   |   **23**   |   **32**   |   **36**   | *— (Hạng 1 ở mọi mức $K$)*                |

---

## Mục 4: Chuyển giao Zero-Tuning sang Block Diffusion & Guardrail `Short32`

![Chuyển giao Block Diffusion và Kiểm tra Short32](figures/fig4_block_transfer_and_short32.png)
*Hình 4 ([PDF](figures/fig4_block_transfer_and_short32.pdf)): (a–b) Áp nguyên cấu hình `RAC` đã đóng băng (không tinh chỉnh lại tham số) lên `SDAR-8B-Chat-b32` và `LLaDA2.0-mini` (`block_length = 32`); (c) Kiểm tra tuân thủ câu trả lời ngắn `Short32` (ngưỡng đạt `≥ 85.0%`), `RAC` đạt `6/6` seeds.*

### Bảng 4: Chuyển giao Zero-Tuning sang Block Diffusion (`Infinity-Chat, block_length = 32, Seed 101`)

| Mô hình Block Diffusion  | Phương pháp                     | % Câu sạch `(↑)` | `P(both)` `(↑)` | `SVP` `(↑)` | Lặp 4-gram `Rep4` `(↓)` | `OcclTok` `(↓)` | **Cải thiện của `RAC` so với `PL15`**                                                                                                     |
| :------------------------- | :--------------------------------- | :-------------------: | :------------------: | :--------------: | :---------------------------: | :------------------: | :------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **SDAR-8B-Chat-b32** | Ngẫu nhiên cơ sở (`PL15`)    |     <u>91.3%</u>     |     <u>84.8%</u>     |  <u>0.1503</u>  |         <u>0.0068</u>         |     **74**     | —                                                                                                                                                      |
| **SDAR-8B-Chat-b32** | **`RAC` (Của chúng ta)** |    **96.9%**    |   **93.8%**   | **0.1684** |       **0.0031**       |      <u>95</u>      | Sạch **`+5.6 pp*`** (`[+0.6,+11.9]`), `P(both)` **`+8.9 pp`**, `SVP` **`+0.0182`** (`+12.1%`), `Rep4` giảm `-54%` |
|                            |                                    |                      |                      |                  |                              |                      |                                                                                                                                                         |
| **LLaDA 2.0-mini**   | Ngẫu nhiên cơ sở (`PL15`)    |    **99.4%**    |   **98.8%**   | **0.1592** |         <u>0.0025</u>         |       <u>1</u>       | —                                                                                                                                                      |
| **LLaDA 2.0-mini**   | **`RAC` (Của chúng ta)** |     <u>98.1%</u>     |     <u>96.3%</u>     |  <u>0.1576</u>  |       **0.0020**       |     **0**     | Bảo toàn sát trần: `ΔSVP = -0.0017` (`p=0.827`), `OcclTok 1→0`                                                                              |

### Bảng 5: Kiểm tra an toàn câu trả lời ngắn `Short32` (`24q, K=8, 32 bước`, Ngưỡng đạt `≥ 85.0%`)

| Mô hình          | Phương pháp                         | `Seed 42` `(↑)` | `Seed 101` `(↑)` | `Seed 202` `(↑)` | TB 3 Seeds `(↑)` |   Đạt `≥ 85%`?   | **So sánh `RAC` vs Baseline**                                            |
| :----------------- | :------------------------------------- | :------------------: | :-------------------: | :-------------------: | :-----------------: | :-------------------: | :-------------------------------------------------------------------------------- |
| **Dream-7B** | Mặc định (`Det`)                  |        91.1%        |          —          |          —          |         —         |         Đạt         | `RAC` (s42): **`+0.6 pp`**; `RAC` (TB 3 seeds): **`+2.5 pp`** |
| **Dream-7B** | Ngẫu nhiên cơ sở (`PL15`)        |   **94.8%**   |          —          |          —          |         —         |         Đạt         | `RAC` (s42): `-3.1 pp`; `RAC` (TB 3 seeds): `-1.2 pp`                     |
| **Dream-7B** | Đối thủ `DAEDAL` *(NFE động)* |        87.0%        |          —          |          —          |         —         |         Đạt         | `RAC` (s42): **`+4.7 pp`**; `RAC` (TB 3 seeds): **`+6.6 pp`** |
| **Dream-7B** | **`RAC` (Của chúng ta)**     |     <u>91.7%</u>     |    **95.8%**    |    **93.2%**    |   **93.6%**   | **Đạt (3/3)** | *Vượt ngưỡng an toàn `+8.6 pp`*                                          |
|                    |                                        |                      |                      |                      |                    |                      |                                                                                   |
| **LLaDA-8B** | Mặc định (`Det`)                  |        95.3%        |          —          |          —          |         —         |         Đạt         | `RAC` (s42): **`+3.1 pp`**; `RAC` (TB 3 seeds): **`+1.2 pp`** |
| **LLaDA-8B** | Ngẫu nhiên cơ sở (`PL15`)        |     <u>97.4%</u>     |          —          |          —          |         —         |         Đạt         | `RAC` (s42): **`+1.0 pp`**; `RAC` (TB 3 seeds): `-0.9 pp`           |
| **LLaDA-8B** | Đối thủ `DAEDAL` *(NFE động)* |     <u>97.4%</u>     |          —          |          —          |         —         |         Đạt         | `RAC` (s42): **`+1.0 pp`**; `RAC` (TB 3 seeds): `-0.9 pp`           |
| **LLaDA-8B** | **`RAC` (Của chúng ta)**     |   **98.4%**   |    **95.3%**    |    **95.8%**    |   **96.5%**   | **Đạt (3/3)** | *Vượt ngưỡng an toàn `+11.5 pp`*                                         |

---

## Mục 5: Những giới hạn ghi nhận trung thực & Kế hoạch tiếp theo (Phase C)

1. **Giới hạn kích thước mẫu của tập Validation (`20q`):** Dù `RAC` vượt `PL15` rõ rệt và có ý nghĩa thống kê về `% Câu sạch` trên cả Dream và LLaDA, chênh lệch `ΔSVP` giữa `RAC` và `PL15` trên 2 fresh seeds (`+0.0122` Dream, `+0.0146` LLaDA) chưa đủ lực mẫu để dưới $0.05$ khi chỉ có $N=20$ câu (nhưng đạt ý nghĩa trên 3 seeds của LLaDA: `p_holm = 0.0268`).
2. **Hiệu ứng trần `<eos>` trên `LLaDA CoverageQA` (`97.56%`):** Với câu trả lời thực thể rất ngắn trên LLaDA, xác suất dừng $e_i$ chi phối khiến độ dịch chuyển $KL(Q_{\text{RAC}}\|Q_0) \le 0.0022$. `RAC` vẫn vượt `PL15` trên 2 fresh seeds (`28.5` vs `25.0` nhóm, `p = 0.031`), nhưng cần giữ kết quả trũng ở riêng `seed 42` (`21` nhóm) khi báo cáo.
3. **Tương đương bậc nhất của `U_add` vs `Joint` ở $K=8$:** Được minh bạch trong **Hình 5b** và **Bảng 6B**.
4. **Bước tiếp theo (`Phase C` — Chạy xác nhận trên tập `Test` đang niêm phong):**
   * Toàn bộ bộ siêu tham số `M3 RAC(3,18)` đã khóa cứng (`0` tinh chỉnh thêm).
   * Tập sealed `Test` gồm **`50` câu `Infinity-Chat` + `95` câu `CoverageQA` + `30` câu `Short32`** (gấp `2.5x–4.75x` kích thước `val_unseen`) sẽ được chạy trong ngân sách **`104.02 CU`** hiện có để chốt số liệu thống kê dứt khoát đưa vào bài nộp ACL 2027.
