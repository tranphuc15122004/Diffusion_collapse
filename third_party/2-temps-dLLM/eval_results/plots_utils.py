"""Utility functions for the pass@k plots.

Trimmed from the ``local-plot`` branch of RL-dLLM-snellius, keeping only the
``pass_at_k`` estimator used by ``plots.ipynb``.
"""


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021) for a single problem.

    pass@k = 1 - C(n-c, k) / C(n, k), computed as the product
    prod_{i=0}^{k-1} (n-c-i)/(n-i) to avoid large factorials.

    :param n: total number of samples drawn for the problem
    :param c: number of correct samples for this problem
    :param k: number of attempts allowed
    :return: pass@k probability for this problem
    """
    if c > n:
        raise ValueError(f"c ({c}) cannot be greater than n ({n})")
    if k > n:
        raise ValueError(f"k ({k}) cannot be greater than n ({n})")
    if c == n:
        return 1.0
    if c == 0:
        return 0.0

    # Compute product: prod_{i=0}^{k-1} (n-c-i) / (n-i)
    result = 1.0
    for i in range(k):
        result *= (n - c - i) / (n - i)
    return 1.0 - result
