# Source 12 · Reliable parallel decoding

- **Exact title:** [Reliable Parallel Decoding in Masked Diffusion Language Models](https://arxiv.org/abs/2609.36452)
- **Authors / date:** Zhenghao He, Bohan Liu, Guangzhi Xiong, Aidong Zhang; arXiv v1 submitted 29 Sep 2026.
- **Type:** Primary diagnostic, method, and empirical preprint; the authors provide a [project page](https://dlm-rpd.github.io/) and a [public code repository](https://github.com/Zhenghao-He/RPD).
- **Credibility:** 4/5 for its diagnostics and evaluated accuracy/throughput results: it reports matched baselines, model-specific results, ablations, and the method. Its reliability claims are not independently replicated in the sources checked.
- **Recency:** 5/5.
- **Bias:** 3/5. The authors introduce RPD; results emphasize parallel decoding throughput and task correctness rather than multi-sample semantic coverage.

## Direct relevance

RPD argues that confidence alone can commit a formatted answer before its supporting computation is visible. It combines prediction persistence across late transformer layers with final-layer confidence, then places a cumulative entropy budget on the masked upstream positions before committing a candidate. Thus it already joins a stability signal and confidence with a dependency-aware position-order rule.

RPD's “stability” is cross-layer agreement within one forward pass, while SWD and LESS compare predictions across denoising steps. These signals differ, but the broader proposal “combine stability and confidence to choose safe positions” is also covered.

## Limits for the current project

RPD evaluates pass@1/accuracy, number of forward evaluations, and throughput on LLaDA and Dream math/code tasks. It does not measure equal-hit over answer groups or recall across those groups. Its upstream-entropy budget is motivated by computational dependencies; it does not certify semantic correctness or diversity. No result gives a guarantee on the sign of an equal-hit change.

The repository is explicitly a partial release: the suffix-progress layerwise readout is included, while the cumulative-entropy gate and decoding loop are interfaces pending re-verification of the evaluation pipeline. It is therefore not currently a drop-in end-to-end baseline.

## Short verified quote (9 words)

> “confidence alone does not determine a reliable commitment order”
