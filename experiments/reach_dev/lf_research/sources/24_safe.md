# Source 24 · Frequency-aware remasking and SAFE

- Title: [Test-Time Scaling for Diffusion Language Models with Frequency-Aware Remasking](https://arxiv.org/abs/2611.10486)
- Authors: Bowen Zuo, Yue Yu, Dongruo Zhou, Yinglun Zhu.
- Date/version: 7 Nov 2026, arXiv preprint.
- Type: Primary theoretical/empirical preprint.
- Credibility: 4/5 for the described algorithms and experimental comparisons. It specifies the statistic, SAFE rule, tasks, and an open implementation.
- Recency: 5/5.
- Bias: 3/5. Authors develop frequency-aware remasking and test it. Some experiments are conditioned on a selected hard subset, which must not be generalized to all prompts.

## Direct overlap with a stability proposal

The paper identifies “false confidence” as a pattern where local confidence steers repeated rollouts to the same incorrect solution. Its signal tracks how often a masked position's proposed token changes over denoising steps. It commits frequently changing positions first, so samples branch where the model's prediction is still moving.

SAFE chooses a candidate high-frequency set by the largest gap between distinct observed change frequencies, subject to a set-size constraint. It commits the candidate only if the set is consistent with the previous step; otherwise it falls back to the warm-up sampler. This is very close prior art for temporal consistency / change-based scheduling. Merely adding a stability threshold to LFstart2 would not be novel.

The two-stage system uses an external correctness oracle to stop allocating more responses to a question once one correct solution is found. The per-position remasking rule itself does not use a gold answer label. Its method is tested on math and code benchmarks, with accuracy, coverage, and test-time scaling.

## Scope limits

The evidence is centered on solution-level accuracy/coverage for math and code, including a diagnostic subset selected from previous failures. That supports the repeated-wrong-solution motivation but is not a direct measure of factual answer modes on CoverageQA. It does not report equal-hit between semantic answer groups conditional on equal numbers of correct samples.

Its trajectory signal is discrete proposal-change frequency, whereas SWD uses KL between full predictive distributions. Both overlap with a proposed inter-step stability gate, through different statistics.

## Short verified quote

> “tracks how often each position’s proposal changes across denoising steps”
