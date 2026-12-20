# Source 31 · Hurlbert (1971), rarefaction and collision probability

- **Title** The Nonconcept of Species Diversity: A Critique and Alternative Parameters.
- **Authors / venue** Stuart H. Hurlbert. *Ecology* 52(4), 577–586, 1971.
- **Primary links** [Publisher DOI](https://doi.org/10.2307/1934145) · [Full text PDF](https://ricottalab.com/wp-content/uploads/2015/10/hurlbert-1971.pdf)
- **Type** Peer-reviewed primary mathematical and ecological paper.
- **Credibility** High for the stated finite-sampling identities. Published in *Ecology*, with publisher metadata and an accessible paper.
- **Recency** Foundational 1971 result. The theorem is timeless, although the application domain is ecology.
- **Potential bias / scope** Hurlbert argues against treating all “diversity” indices as interchangeable. His ecological interpretation does not establish relevance to language generation. Transfer the sampling identity only.
- **Verified short quote** “expected number of species in a sample of n individuals selected at random” (13 words).

## Relevant result

For a finite population of h items partitioned into correct categories with counts n_g, the expected number of represented categories in a uniform size-m subsample without replacement is

$$
U(m)=\sum_g\left[1-\frac{\binom{h-n_g}{m}}{\binom{h}{m}}\right].
$$

Each summand is the inclusion probability of category g. Linearity of expectation gives the formula without assuming independence among category-presence indicators. This is exactly the project's equal-hit calculation when applied to the finite list of correct generated answers, with m the smaller number of hits in the paired arms.

For m=2, define the same-category collision probability for two distinct correct draws as

$$
C_2=\sum_g\frac{n_g(n_g-1)}{h(h-1)}.
$$

Then U(2)=2−C₂. For m=3, inclusion–exclusion gives

$$
U(3)=3-3C_2+C_3,\qquad
C_3=\sum_g\frac{n_g(n_g-1)(n_g-2)}{h(h-1)(h-2)}.
$$

Thus a pair-collision metric alone identifies U(2), but does not identify U(m) for m≥3.

## Boundary for this project

Rarefaction controls the number of correct draws while comparing category coverage. It deliberately excludes any difference in the number of valid hits beyond the common m. Report accuracy, hit yield, Recall@8, and Equal-Hit separately. It is a conditional descriptive endpoint on the observed outputs, not a prediction about new prompts.
