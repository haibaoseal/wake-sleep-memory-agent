"""Paired statistical tests for ShadowPromoter (paired bootstrap CI & exact McNemar)."""

from __future__ import annotations

import math
import random

from pydantic import BaseModel


class PairedBootstrapResult(BaseModel):
    """Paired bootstrap summary for `diff = post - pre` on identical items."""

    n: int
    n_resamples: int
    pre_mean: float
    post_mean: float
    diff_mean: float
    ci_95_low: float
    ci_95_high: float
    one_sided_lower_95: float  # 5th percentile of (post - pre)
    one_sided_upper_95: float  # 95th percentile of (post - pre)
    drop_upper_95: float  # 95th percentile of (pre - post) = -one_sided_lower_95
    mcnemar_p: float
    discordant_improved: int  # pre=0, post=1
    discordant_regressed: int  # pre=1, post=0


def mcnemar_exact_p(pre_scores: list[int], post_scores: list[int]) -> float:
    """Exact two-sided McNemar test via binomial distribution on discordant pairs."""
    if len(pre_scores) != len(post_scores):
        raise ValueError("pre_scores and post_scores must have equal length")
    n01 = sum(1 for a, b in zip(pre_scores, post_scores) if a == 0 and b == 1)
    n10 = sum(1 for a, b in zip(pre_scores, post_scores) if a == 1 and b == 0)
    total = n01 + n10
    if total == 0:
        return 1.0
    k = min(n01, n10)
    # Exact two-sided binomial p-value: 2 * sum_{i=0..k} C(total, i) * 0.5^total
    prob = sum(math.comb(total, i) for i in range(k + 1)) * (0.5**total)
    return min(1.0, round(2.0 * prob, 6))


def paired_bootstrap_ci(
    pre_scores: list[int],
    post_scores: list[int],
    n_resamples: int = 2000,
    seed: int = 42,
) -> PairedBootstrapResult:
    """Run paired bootstrap resampling (>=1000 iterations) on binary item scores."""
    n = len(pre_scores)
    if n != len(post_scores):
        raise ValueError("pre_scores and post_scores must have equal length")
    if n == 0:
        return PairedBootstrapResult(
            n=0,
            n_resamples=n_resamples,
            pre_mean=0.0,
            post_mean=0.0,
            diff_mean=0.0,
            ci_95_low=0.0,
            ci_95_high=0.0,
            one_sided_lower_95=0.0,
            one_sided_upper_95=0.0,
            drop_upper_95=0.0,
            mcnemar_p=1.0,
            discordant_improved=0,
            discordant_regressed=0,
        )

    resamples = max(1000, n_resamples)
    diffs = [post - pre for pre, post in zip(pre_scores, post_scores)]
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(resamples):
        total = 0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        boot_means.append(total / n)
    boot_means.sort()

    def _pct(p: float) -> float:
        idx = min(resamples - 1, max(0, int(round(p * (resamples - 1)))))
        return round(boot_means[idx], 4)

    pre_mean = round(sum(pre_scores) / n, 4)
    post_mean = round(sum(post_scores) / n, 4)
    diff_mean = round(post_mean - pre_mean, 4)
    lower_95 = _pct(0.05)
    upper_95 = _pct(0.95)
    drop_upper_95 = round(max(0.0, -lower_95), 4)

    n01 = sum(1 for a, b in zip(pre_scores, post_scores) if a == 0 and b == 1)
    n10 = sum(1 for a, b in zip(pre_scores, post_scores) if a == 1 and b == 0)

    return PairedBootstrapResult(
        n=n,
        n_resamples=resamples,
        pre_mean=pre_mean,
        post_mean=post_mean,
        diff_mean=diff_mean,
        ci_95_low=_pct(0.025),
        ci_95_high=_pct(0.975),
        one_sided_lower_95=lower_95,
        one_sided_upper_95=upper_95,
        drop_upper_95=drop_upper_95,
        mcnemar_p=mcnemar_exact_p(pre_scores, post_scores),
        discordant_improved=n01,
        discordant_regressed=n10,
    )
