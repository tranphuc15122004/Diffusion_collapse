# 05 — Blueprint Viết Lại 8 Trang ACL, Overleaf Patch & Cổng Kiểm Toán Nộp Bài

> **Mục tiêu:** Chạy xong 3 Batch của [`04_EXECUTION_RUNBOOK_2XB200.md`](./04_EXECUTION_RUNBOOK_2XB200.md) là mở file này, vá đúng checklist LaTeX, qua **DUY NHẤT 1 lượt Verification Gate (`Stop-Loop Rule`)** và nộp thẳng ACL Main.

---

## 1. Blueprint 8 Trang Main (`≤5` Hình Chính · `≤12` Trang Appendix)

| Mục | Trang mục tiêu | Nội dung chính | Bảng / Hình nguồn |
| :--- | :---: | :--- | :--- |
| **Title + Abstract** | `0.4` | Giữ *"First Token, Last Choice?..."*; nêu rõ *inference-time answer collapse*, 2 trụ `(b, t*)`, phổ 3 tầng kiến trúc, kết quả `v2` & `#5b`, và ranh giới `IC-C` (`≤180` từ). | — |
| **§1 Introduction** | `1.1` | *Knowledge availability ≠ answer availability*; tách *parametric* vs *inference-time*; **dán đoạn 4 câu đối chiếu `REFT/EGI/FFS`**; tóm tắt 3 đóng góp cơ chế. | **Fig. 1:** Concept Teaser *(Where `b` vs When `t*` + 3-tier spectrum: Full-Canvas / Block-Diff / AR)* |
| **§2 Measuring Answer Collapse** | `0.8` | Định nghĩa $M_t$, $\pi_{g,t}$, $H_t$, $N_{\mathrm{eff},t}$, **conditional collision $C_t=\sum_g \pi_{g,t}^2$** ($\mathbb{E}[D_2]=2-C$, $\widehat{C}$), rarefaction matched-count, và protocol `top-p=0.95` công bằng. | **Eq. (1–3)** gọn + *small summary box* |
| **§3 Where: Branch-Point Alignment (`#3`, `#5`)** | `1.3` | **Natural Shared-Prefix Crossover (`N≥80` $b>1$ + `40` $b=1$):** `pos-1` (`REFT`) vs `b` vs `b+1` vs `EGI` vs `b̂` (`v2`); interaction test `(b=1 vs b>1)`. | **Fig. 2:** Crossover curves + `b̂` localization accuracy |
| **§4 When: Late-Context Backward Suppression (`#2`, `#6`)** | `1.5` | Trajectory $M_t, H_t, N_{\mathrm{eff},t}, C_t$ (`k=1`, `≥3` fresh seeds, tách $M_t=0$); 3-arm (*branch-first* vs *downstream/EOS-first* vs *placebo*); **phổ 3 tầng: Full-Canvas (`LLaDA`/`Dream`, Base+Inst) vs Block-Diffusion (`LLaDA2.0-mini`/`SDAR`, intra-block vs cross-block!) vs Causal AR (`Qwen2.5`/`Llama-3.1` `=0`)**. | **Fig. 3:** Trajectory + 3-tier backward suppression bar/boundary plot |
| **§5 How: Mechanism-Derived Probe `v2` & `#5b`** | `1.8` | `Algorithm 1` (`v2` `UPGRADE-PROBE`: $\hat{b}$ + *branch-before-context*, mặc định tắt `exp(β s)`); bảng công bằng **`#1` + `#4` Clean Held-Out** (`v2`, `SCOUT v1`, `List-only`, `Det`, `EGI-8/16`, `REFT`, `Prompt-5` tách riêng); nhấn mạnh **`List-only ≈ Full` (`6.6–7.2×`)** là finding! Kết quả **`#5b` Constrained Path/Graph DAG** (`4–8` bước, verifier xác định) + ablation bậc 3 Bayes gate (nếu bật). | **Table 1:** Main Fair Comparison (`#4` + `#5b`, `CoverageQA-95` rút gọn) · **Fig. 4:** `v2` ablation & DAG scaling *(hoặc $T\in\{16,32,64\}$ rescue)* · **Table 2:** Ablation `①+②` vs `pos-1` vs `random` vs `oracle-b` vs `v1`/`List-only` |
| **§6 Related Work** | `0.5` | Gom sắc nét 4 cụm: *Answer/Knowledge Homogenization*, *First-Token & Fork Exploration (`REFT`, `EGI`, `FFS`)*, *Diffusion Ordering & Remasking*, *Verification & Reweighting* — có bảng mini hoặc câu phân tách rõ theo [`01_PAPER_STORY_AND_CORE_INSIGHT.md`](./01_PAPER_STORY_AND_CORE_INSIGHT.md). | — |
| **§7 Conclusion, Scope & Limitations** | `0.6` | Chốt thông điệp `Where–When–How`; **≤2 câu `IC-C` (`Infinity-Chat`)**; **1 dòng số liệu minh bạch** `Claude-63` (`-0.41`), `QAMPARI-500` (`EGI 0.849`), `Overlap-47` (`91%/83%`); giới hạn `oracle-b` vs `b̂`, latency/compute, không claim *parametric collapse*. | **Fig. 5 (tùy chọn):** Pareto frontier latency vs coverage (`native_batch8` sạch!) |
| **Total Main** | **`8.0` trang** | *References & Ethics ở trang 9+.* | **`≤5` hình, `≤2–3` bảng chính** |

**Cấu trúc Appendix gọn (`≤12` trang, xóa bảng rác):**
- **App. A:** Forensic Reconciliation (`Legacy vs Canonical` alias `106/3,150`, `rank_chunk_mode` latency table, `M3`/`LFstart2` removal note, `Eq. (5)` của `SCOUT v1` từ [`../acl2027_clear_accept_roadmap_2026-12-28/02_FORENSIC_AUDIT_AND_MATH_SPEC.md`](../acl2027_clear_accept_roadmap_2026-12-28/02_FORENSIC_AUDIT_AND_MATH_SPEC.md)).
- **App. B:** Chi tiết xây dựng & audit dữ liệu (`#3` Natural Shared-Prefix, `#4` `0%` overlap manifest, `#5b` DAG generator + verifier code, `CoverageQA` `Clean-48`/`Overlap-47`).
- **App. C:** Bảng đầy đủ kết quả lịch sử & âm (`CoverageQA-95` full table, `QAMPARI-500` + `86` note, `Claude-63`, **`Infinity-Chat` `IC-C` transparent table**: `SVP`, `Distance` CI, `Usable`/`Broken`, `self-check 12%/2%`, `prefix +11.96/+12.07 pp` vs full `−3.14/−3.39 pp`, format `94.5%/84.6%`).
- **App. D:** Ablations bổ sung (`#2` full per-step tables, `SDAR` block-boundary checks, `T∈{16,32,64}`, `Base vs Instruct`, `v2` abstention & failure cases).
- **App. E:** Prompts, `config_lock.json` SHA-256, compute log (`2× B200` + `3090`), statistical details (`20,000` paired bootstrap, Holm).

---

## 2. Checklist Vá Overleaf (`sections/*.tex`, `tables/*.tex`, `refs.bib`, `figures/*.pdf`)

- [ ] **`sections/introduction.tex` & `related.tex`:** Thay câu đơn `kim2026reft` bằng đoạn 4 câu đối chiếu `REFT + EGI + FFS`; thêm câu ranh giới *parametric vs inference-time collapse*; xóa mọi câu claim *SOTA / universal decoder / first work*.
- [ ] **`refs.bib`:**
  - Cập nhật `kim2026reft` (`arXiv:2605.28295`) sang tựa v2 *"Where Rollouts Begin: Low-Load, High-Leverage First-Token Diversification for RLVR"*.
  - Sửa `hashemzadeh2026order` & `lin2026repair` (và kiểm tra `fan2026canvas`): bỏ `ICLR 2027 To appear` nếu chưa có xác nhận acceptance chính thức → `@misc` arXiv `2026`.
- [ ] **`tables/data.tex`:** Ẩn danh hóa đường dẫn/username `momo4382/QAMPARI`.
- [ ] **`sections/appendix.tex`, `tables/criteria.tex`:** Xóa/xử lý dứt điểm ghost baselines `M3` & `LFstart2`; sửa `Eq. (5)` & `Algorithm 1` (`v1`) khớp code thực.
- [ ] **`sections/experiments.tex`, `tables/main.tex`, `tables/cost.tex`:** Đồng bộ `top-p=0.95` & `native_batch8` latency `1` nguồn duy nhất (xóa mâu thuẫn `1.37s` vs `4.1/4.0s`); cập nhật toàn bộ số `CoverageQA` từ Canonical scorer sau `#0`; đưa `Claude-63`, `Prompt-5`, `EGI-16`, `QAMPARI EGI 0.849` ra đúng vị trí minh bạch.
- [ ] **`sections/method.tex`:** Cập nhật `v2` (`UPGRADE-PROBE`: $\hat{b}$ + *branch-before-context*); xóa claim Bayes của `Eq. (3)` trên `SCOUT v1`.
- [ ] **`tables/long.tex`, `sections/experiments.tex` (§Infinity-Chat):** Rút `Infinity-Chat` khỏi Main còn ≤2 câu *Boundary Condition*, chuyển bảng đầy đủ (có CI + `self-check 12%/2%` + `prefix` ablation) vào Appendix C.
- [ ] **`figures/*.pdf`:** Tái xuất toàn bộ từ raw logs bằng script duy nhất — xóa thick gridline `x=0.3` (`fig_timing`), giải thích/vẽ lại đúng trục (`fig_beta`), thêm CI bars (`fig_long` nếu giữ ở App. C).

---

## 3. Cổng Verification Gate 1 Lượt (`Stop-Loop Rule`) & Anonymous Artifact Package

**Chạy DUY NHẤT 1 lượt kiểm toán cuối trước khi nộp — phát hiện lỗi chỉ sửa chữ/số, CẤM sinh thêm thí nghiệm mới!**

### Verification Gate Checklist
- [ ] `src/metrics/knowledge.py`: unit test **`3,150/3,150`** (`100%`) alias round-trip pass; bảng `CoverageQA` khớp raw JSONL sau `#0`.
- [ ] Latency & chunking: `native_batch8` từ `1` nguồn duy nhất, sai lệch text–table–figure **`≤5%`**.
- [ ] `0` ghost baselines (`M3`/`LFstart2`); `0` lỗi `ICLR 2027 To appear`; `0` rò rỉ ẩn danh (`momo4382`, đường dẫn `/workspace/...`, `/home/...`, email cá nhân trong PDF/code/metadata).
- [ ] `kim2026reft` tựa v2, `jeon2026lcr`, `che2026whogetsunmasked` đều đối chiếu chính xác với ma trận 4 chiều.
- [ ] Mọi kết luận §3–§5 khớp **chính xác dấu và CI** của kết quả thực đo (rút thẳng claim nào FAIL cổng `#2/#3/#4/#5b`).
- [ ] Toàn bộ con số bảng chính tái lập `100%` bằng 1 script từ raw predictions; Main **`≤8.0` trang**, **`≤5` hình**, build `pdflatex` **`0` errors, `0` undefined refs**.
- [ ] **Cold-read test:** 1 người đọc chưa từng tham gia tóm đúng luận điểm 2 trụ + `IC-C` boundary condition trong **`≤2` câu**.

### Anonymous Artifact Package (kèm Supplementary Material)
```text
anon_artifact/
├── README.md                  # Lệnh tái lập 1 dòng cho mọi bảng & hình (không username/host path)
├── configs/config_lock.json   # SHA-256 frozen hyperparameters & seeds
├── data/                      # Manifest & splits (#3, #4, #5b DAG generator, CoverageQA canonical adj. CSV)
├── src/                       # knowledge.py (patched), rank-chunk flag, v2 probe, DAG 10-line verifier
├── scripts/reproduce_all.py   # Raw JSONL → Tables 1–2, Appendix C–D, Figures 1–5
└── raw_outputs/               # Compressed JSONL generations & trajectories (scrubbed metadata)
```
