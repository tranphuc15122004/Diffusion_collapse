# Source 32 · Chao and Jost (2012), sample completeness

- **Title** Coverage-based rarefaction and extrapolation: standardizing samples by completeness rather than size.
- **Authors / venue** Anne Chao and Lou Jost. *Ecology* 93(12), 2533–2547, 2012.
- **Primary link** [Publisher article and DOI](https://doi.org/10.1890/11-1952.1)
- **Type** Peer-reviewed primary statistical methodology paper.
- **Credibility** High for its derivations and examples about comparing observed richness under sampling. Published in *Ecology* with publisher-hosted full text.
- **Recency** 2012. It remains a widely used sampling framework, but its empirical examples are biological communities.
- **Potential bias / scope** The paper advocates coverage-based comparisons for ecological populations. In this project each paired output set is finite, known, and rarefied to a common observed hit count. That exact comparison differs from estimating richness in unobserved populations.
- **Verified short quote** “compare samples of equal completeness, not equal size” (8 words).

## Relevant result

The paper explains why the richness ranking of two communities can depend on the subsample size. It distinguishes fixed-count rarefaction from equal-coverage comparison and provides methods for estimating unseen population richness. It states that richness is particularly sensitive to rare, hard-to-detect categories.

## Application boundary

For the project's Equal-Hit metric, the finite observed hit list is known and m=min(h_A,h_B) gives both methods the same number of correct outputs to subsample. This avoids a richness comparison confounded by unequal observed hit counts. It does not imply that Equal-Hit identifies the true distribution of answer categories, estimates unseen responses, or is unbiased for a larger response population. Sampling prompts and model seeds remain the relevant units for uncertainty.
