# Venue and evaluation standard for an LLM / diffusion-LM homogenization paper at ACL 2027 (as of 2026-12-20)

## Q1. ACL 2027 call: theme track, dates, submission rules

### Takeaway
ACL 2027 has a theme track that matches this topic ("Homogenization and knowledge collapse in LLMs") and lists negative findings among accepted contribution types. The last ARR deadline that feeds ACL 2027 is January 4, 2027, 15 days after these notes were written.

### Cited Findings
- Theme track title: "Homogenization and knowledge collapse in LLMs". Listed topics: metrics for measuring homogenization; mechanisms and mitigations; exploration vs. convergence in generative models; human vs. model diversity; cross-linguistic homogenization; LLMs and ideological polarization. It welcomes "empirical and theoretical work as well as surveys and position papers", long or short. There is a Thematic Paper Award — [ACL 2027 main CFP](https://2027.aclweb.org/calls/main/)
- General contribution types include "negative findings", surveys, new resources, position papers, reproductions and linguistic insights — [ACL 2027 main CFP](https://2027.aclweb.org/calls/main/)
- ARR submission deadline January 4, 2027; reviewer registration January 6; author response February 14–18; reviews and meta-reviews March 9; commitment March 15; notification May 7; camera-ready May 21. Main conference August 20–22, 2027, Kyoto. Deadlines are 23:59 UTC-12 — [ACL 2027 home](https://2027.aclweb.org/)
- Earlier cycles were October 12, 2026 and before; January 2027 is the final cycle for ACL 2027 — [ARR dates](https://aclrollingreview.org/dates)
- Long paper 8 pages, short 4 pages (one extra page at camera-ready). Dual submission is forbidden — [ACL 2027 main CFP](https://2027.aclweb.org/calls/main/)
- ARR requires a "Limitations" section (missing it means desk reject) and a Responsible NLP checklist; AI writing or coding assistance must be disclosed. Submissions are two-way anonymous; non-anonymous preprints are allowed. "Hallucitations" and prompt injections are desk-reject triggers — [ARR CFP](https://aclrollingreview.org/cfp)
- From October 2026 each submission must name a qualified service contributor who registers within 48 hours after the deadline (at most 2 submissions per contributor); all authors need complete OpenReview profiles within one week of the deadline — [ARR CFP](https://aclrollingreview.org/cfp)
- A meta-review score of 1.5 blocks resubmission in the next cycle; a score of 1 blocks it permanently — [ARR CFP](https://aclrollingreview.org/cfp)

### Inferences
- Submitting to the theme track is the natural fit for either paper type. A method paper fits under "mitigations", an evaluation/analysis paper under "metrics" or "mechanisms".
- With the March 9 reviews arriving after the last cycle, there is no ARR revise-and-resubmit round that still reaches ACL 2027.

### Gaps
- How theme-track papers are selected inside the ARR form (flag or area choice) and any acceptance rate for the theme track: not seen on the pages read.

## Q2. Evaluation standard in recent diversity/homogenization work

### Takeaway
The common recipe is: open-ended prompts (NoveltyBench, Infinity-Chat), 5–50 samples per prompt, a semantic diversity metric plus a separate quality metric, and baselines of temperature/top-p/min-p/prompting. Formal significance tests and multiple seeds are often missing, so doing them is an easy way to exceed the typical standard.

### Cited Findings
Datasets and sample sizes:
- NoveltyBench (COLM 2025): 100 curated + 1,000 WildChat prompts; 10 samples per prompt at temperature 1.0 (8 for prompting and human comparisons); metrics distinct_k (functional-equivalence classes) and utility_k (quality of novel outputs only, scored by Skywork-Reward-Gemma-2-27B); 20 models, 95% CIs — [arXiv 2504.05228](https://arxiv.org/html/2504.05228); venue confirmed via search result for [arXiv 2504.05228v4](https://arxiv.org/html/2504.05228v4)
- The NoveltyBench equivalence classifier is DeBERTa-v3-large with F1 0.811; the paper reports 79% accuracy in the main text and 71.0% in an appendix (inconsistent) — [arXiv 2504.05228](https://arxiv.org/html/2504.05228)
- Artificial Hivemind / Infinity-Chat (NeurIPS 2025 D&B oral): 26,070 queries; generation experiments use only 100 queries (Infinity-Chat100) with 50 responses per query per model; average pairwise similarity of text-embedding-3-small embeddings; top-p 0.9 / T 1.0, plus min-p 0.1 at T 2.0 as the diversity-oriented setting — [arXiv abs](https://arxiv.org/abs/2510.22954), [HTML](https://arxiv.org/html/2510.22954)
- CoverageQA comes from SimpleStrat (Wong et al.): underspecified questions with many valid answers (28.7 on average), 100 resamples per question; KL divergence (open models) or coverage of ground-truth answers — [arXiv 2410.09038](https://arxiv.org/html/2410.09038); a NeurIPS 2025 poster page exists — [NeurIPS](https://neurips.cc/virtual/2025/loc/san-diego/poster/117546) (figures here are from a search summary, not a page fetch)

Method papers:
- G2 (EMNLP 2025 main): NoveltyBench, AlpacaEval 2.0, MT-Bench, WMT14 (3,003), XLSum (1,000), GSM8K; 10 samples (NoveltyBench) or 5 (others); Div-BLEU, n-gram diversity, Sentence-BERT diversity, Distinct; reward-model / GPT-4o judge quality; baselines temperature, top-p, top-k, min-p, diverse prompt, entropy dynamic temperature; main backbone Llama-3-8B-Instruct, Qwen2.5-7B second; no p-values or seeds reported; θ tuned on 100 WMT14 Fr-En items — [ACL Anthology](https://aclanthology.org/2025.emnlp-main.713/), [arXiv 2511.00432](https://arxiv.org/html/2511.00432)
- Prefix-Conditioned SFT (ACL 2026 long): training-time fix evaluated on creativity and reasoning; claims +198.3% diversity and +5.3% performance on large reasoning models — [ACL Anthology](https://aclanthology.org/2026.acl-long.9/)
- Verbalized Sampling (ICML 2026 poster per search result): creative writing with 100 prompts per task and 30 samples per prompt; embedding diversity, ROUGE-L, LLM-judge quality, 90-annotator human study, one-tailed t-tests; downstream math tasks — [arXiv 2510.01171](https://arxiv.org/html/2510.01171), [ICML poster](https://icml.cc/virtual/2026/poster/60489)

Diffusion LMs specifically:
- TAPS, "Denoising Time Matters" (arXiv, venue not stated): training-free early-step perturbation for diffusion LMs; claims more semantic and lexical diversity while preserving quality and reasoning — [arXiv 2601.22629](https://arxiv.org/abs/2601.22629)
- SAKE diversity guidance on LLaDA-8B (arXiv): arithmetic series, story, brainstorm, HumanEval, MBPP, GSM8K; baselines unguided, temperature, D-CFG; grid search for baselines and method; no significance tests or seeds in the portion read — [arXiv 2608.00024](https://arxiv.org/html/2608.00024)
- Sampler-centric evaluation of discrete diffusion LMs (arXiv): LLaDA unconditional samples grow more template-driven as diffusion steps increase; 512 sequences per setting, length 1024, 8–1024 steps — [arXiv 2602.19619](https://arxiv.org/html/2602.19619)

### Inferences
- A dLLM method paper must now compare against or clearly separate itself from TAPS and SAKE, in addition to temperature, top-p, min-p and a prompting baseline (diverse prompt / verbalized sampling).
- A reasonable target design: at least two prompt sets (NoveltyBench curated+WildChat, Infinity-Chat100 or larger, plus CoverageQA or a verifiable task), at least 10 samples per prompt, at least two models, quality-controlled diversity curves at matched quality, paired bootstrap over prompts. This is a synthesis, not a stated venue requirement.

### Gaps
- No standard, widely adopted diffusion-LM diversity benchmark was found.
- Prompt counts for several G2 and SAKE datasets are not in the text read.

## Q3. Accepted analysis / negative-result work and why it was publishable

### Takeaway
ARR guidelines explicitly protect negative results, analyses and simple methods. Accepted examples in this area are broad, controlled analyses; I found no ACL-venue paper whose headline is "a simple baseline matches complex diversity decoding".

### Cited Findings
- ARR reviewer guidelines: negative results are valuable ("The bias towards publishing only positive results is a known problem"); unsurprising results are not grounds for rejection; non-novelty claims need a specific reference; simplicity is not a weakness; SOTA is neither necessary nor sufficient; reviewers should check for cherry-picking, poorly tuned baselines, over-broad claims and missing significance information — [ARR reviewer guidelines](https://aclrollingreview.org/reviewerguidelines)
- "A Thorough Examination of Decoding Methods in the Era of LLMs" (EMNLP 2024 main): large comparison across tasks, models and deployment settings; rankings depend on task, alignment, size and quantization; the best methods need heavy tuning — [ACL Anthology](https://aclanthology.org/2024.emnlp-main.489/)
- "The Price of Format: Diversity Collapse in LLMs" (Findings EMNLP 2025): analysis of one mechanism (structural template tokens), persisting at high temperature, tested with controlled fine-tuning — [ACL Anthology](https://aclanthology.org/2025.findings-emnlp.836/)
- "Evaluating the Evaluation of Diversity in NLG" (EACL 2021 main): a framework that validates diversity metrics against known diversity parameters and human judgments; finds decoding parameters mainly change surface form — [ACL Anthology](https://aclanthology.org/2021.eacl-main.25)
- "Min-p, Max Exaggeration": reanalysis concluding min-p does not beat baselines once the number of hyperparameters tried is controlled, with problems in the original human evaluation and statistics; the original was an ICLR 2025 oral. No accepting venue is listed for the critique — [arXiv 2506.13681](https://arxiv.org/abs/2506.13681). A related OpenReview entry uses the case to argue for more rigor (venue status not verified) — [OpenReview](https://openreview.net/forum?id=c2ozZYoZFd)

### Inferences
What made or would make such a paper publishable (my reading of the examples and guidelines, not stated by any source):
1. A claim that generalizes: several complex methods, several models, several datasets.
2. Fairness that is explicit: equal tuning budget per method, dev/test split, matched quality and matched compute (NFE/wall-clock).
3. An explanation of why the simple baseline matches (a mechanism), not only a table of ties.
4. A reusable protocol or diagnostic that changes how others should evaluate.
5. Equivalence shown with confidence intervals and a power argument; "not significantly different" alone is weak.

Acceptance bar by paper type (inference):
- New method: beats tuned baselines on the diversity–quality frontier (not at one setting), on at least two models and two or more task families, with cost reported and ablations showing the named component causes the gain.
- Analysis / negative / evaluation: broad scope, controlled comparisons, a mechanism or protocol; fits the theme track and the "negative findings" contribution type. A single negative result on one model and one dataset is at high risk (claim scoping is a soundness criterion).

### Gaps
- No ACL/EMNLP/NAACL paper found that exactly shows simple baselines matching complex diversity-decoding methods. Absence in a handful of searches does not show none exists.
- Acceptance rates or reviewer scores for negative-result papers: not found.

## Q4. Known evaluation pitfalls for diversity claims

### Takeaway
The main traps are: diversity that is really lower accuracy or quality, sample-size-dependent metrics, unequal hyperparameter tuning, under-powered prompt sets, and seed noise.

### Cited Findings
- Diversity vs. capability: in an audit of LLM ensembles, strict diversity correlates with (1 − mean accuracy) at Spearman 0.967–0.991; partialling out member accuracy shrinks associations. Setting is majority-vote ensembles, not sampling from one model — [arXiv 2607.20768](https://arxiv.org/html/2607.20768) (preprint)
- Quality gating: NoveltyBench's utility metric counts only novel generations and weights them by quality, and counts distinct functional classes, not surface variation — [arXiv 2504.05228](https://arxiv.org/html/2504.05228)
- Surface vs. semantic diversity: decoding-parameter changes mainly alter form, and humans outperform automatic metrics at judging content diversity — [Tevet & Berant, EACL 2021](https://aclanthology.org/2021.eacl-main.25)
- Sample size: Vendi score keeps rising with n (studied up to 20,000, mostly generative-image style settings); recommended to report averages over random subsets at a fixed size or use a truncated variant — [arXiv 2602.14682](https://arxiv.org/html/2602.14682), [arXiv 2410.21719](https://arxiv.org/html/2410.21719v1)
- Hyperparameter-count confound: apparent sampler superiority disappeared once the number of configurations per method was controlled — [arXiv 2506.13681](https://arxiv.org/abs/2506.13681)
- Statistical power: underpowered experiments are common in NLP; power analysis is recommended — [Card et al., EMNLP 2020](https://aclanthology.org/2020.emnlp-main.745/)
- Test-set reuse: a preprint finds the practical inflation from tuning on test with random search is small but measurable, and can accumulate across groups — [arXiv 2610.05902](https://arxiv.org/html/2610.05902v1) (from search summary only)
- Sampler settings matter for diffusion LMs: diversity and NLL move with step count and remasking schedule, so these must be fixed or swept equally across methods — [arXiv 2602.19619](https://arxiv.org/html/2602.19619)

### Inferences
- Checklist: fix samples-per-prompt k across methods and report it; show distinct-count vs. k (accumulation/rarefaction curve); report diversity conditional on correct or acceptable outputs, alongside accuracy/invalid rate; report semantic and lexical metrics separately; validate any classifier or embedding metric on a labeled subset; bootstrap over prompts (the unit of analysis), with paired tests and several seeds; tune on dev prompts and touch test once; match NFE/compute.
- For CoverageQA-style or enumerable-answer tasks, coverage and KL to a target distribution depend on k, so compare only at equal k.

### Gaps
- No source found that specifically applies rarefaction / species-richness corrections to LLM generation diversity.
- No LLM-generation-specific study found on reuse of seeds or public diversity benchmarks (NoveltyBench, Infinity-Chat) for method tuning.
