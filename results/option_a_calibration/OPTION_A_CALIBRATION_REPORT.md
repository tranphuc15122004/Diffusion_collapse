# Card 5 Option A: Reproducible NoveltyBench Calibration Report (`0 CU`)

## 1. Provenance Verification
- `humans.jsonl` (`n=100` prompts, `8` human responses each, mean gold `distinct_k = 5.58`): **Complete ground-truth partitions** + `distinct` + `utility`.
- `val.jsonl` (`n=100` model-generation pairs): **Pairwise equivalence labels** (`similar ∈ {0,1}`).
- Permutation invariance evaluated across 5 fixed seeds `[42, 43, 44, 45, 46]`; raw per-prompt partitions saved to `raw_partitions.jsonl`.

## 2. Calibrated Open-Weight Evaluator Stack (Strictly Outside Qwen/Dream & Llama/LLaDA)

| Evaluator | Protocol / Threshold | `Adv` | `Val Acc (F1)` [n] | `Human ARI` [n] | `CC-ARI` | `distinct_k rho` | `Pred vs Gold k` | `Shuf ARI` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yimingzhang/deberta-v3-large-generation-similarity` | Pairwise classifier (thr=0.102) | 9/12 | 0.800 (0.818) [100] | **0.271** [100] | 0.186 | 0.080 | 3.02 vs 5.58 | 0.751 |
| `yimingzhang/deberta-v3-large-generation-similarity` | Pairwise classifier (thr=0.500) | 6/12 | 0.760 (0.733) [100] | **0.548** [100] | 0.548 | 0.428 | 7.61 vs 5.58 | 0.993 |
| `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | Bidirectional NLI (thr=0.60) | 9/12 | 0.510 (0.246) [100] | **0.556** [100] | 0.552 | 0.461 | 7.05 vs 5.58 | 0.949 |
| `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | Bidirectional NLI (thr=0.70) | 9/12 | 0.500 (0.194) [100] | **0.568** [100] | 0.561 | 0.453 | 7.10 vs 5.58 | 0.974 |
| `mistralai/Mistral-7B-Instruct-v0.3` | Pairwise clustering (partition_pairwise, n=100) | 12/12 | 0.610 (0.702) [100] | **0.450** [100] | 0.430 | 0.410 | 6.27 vs 5.58 | 0.828 |
| `mistralai/Mistral-7B-Instruct-v0.3` | Listwise set-level JSON (n=30) | 12/12 | 0.610 (0.702) [100] | **0.237** [30] | — | 0.413 | 6.40 vs 5.50 | 0.291 |
