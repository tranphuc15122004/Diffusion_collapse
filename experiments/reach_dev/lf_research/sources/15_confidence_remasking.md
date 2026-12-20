# Source 15 · Re-evaluation of confidence-based correction

- **Exact title:** [Re-evaluating Confidence Remasking in Masked Diffusion Language Models](https://arxiv.org/abs/2606.12232)
- **Authors / date:** Stipe Frković, Metod Jazbec, Dan Zhang, Christian A. Naesseth, Ilija Bogunovic, Eric Nalisnick; arXiv v2 last revised 26 Oct 2026. The arXiv comments and accessible paper copies give inconsistent venue labels, so this note does not rely on its publication status.
- **Type:** Primary empirical re-evaluation with public [code](https://github.com/stipefrkovic/remasking-dllm).
- **Credibility:** 4/5 for the matched comparisons it performs: it tests two backbones, several tasks, multiple block lengths, sampling regimes, and latency/accuracy frontiers. It is a targeted study of post-hoc remasking, not a general evaluation of every order rule.
- **Recency:** 5/5.
- **Bias:** 3/5. The authors argue that confidence remasking has setting-dependent benefits; the scope centers on WINO with selected comparisons, though the paper also evaluates Saber and COVER.

## Counterevidence and implication

At the common short block length, the study finds that WINO, Saber, and COVER are generally close to confidence-only Fast-dLLM under greedy decoding. WINO's average best-accuracy gain is about 0.4 points on LLaDA and 0.5 on Dream, small relative to the paper's reported binomial standard errors. Under stochastic decoding at temperature 0.8, WINO raises average pass@1 by about 2.6 points, but its gain falls to about 0.7 at pass@64 and mean token entropy declines. The authors also find many remasked positions returning to their original token, suggesting that identifying a low-confidence token does not ensure the model can generate a better alternative.

This is a counterargument to assuming that another confidence-derived intervention will automatically improve quality or diversity. Pass@k asks whether a set contains at least one correct answer; it does not count how many distinct correct answer groups appear. The reported gap therefore motivates measuring equal-hit directly, along with matched-compute accuracy and recall.

## Limits for the current project

The paper studies revision of already committed tokens, not the project's lexical-floor position selection. Its results do not directly refute leftFloor or an equal-hit objective. It evaluates accuracy and diversity under math/code tasks, not answer-group equal-hit on CoverageQA.

## Short verified quote (8 words)

> “all three perform on par with Fast-dLLM”
