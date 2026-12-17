"""Likelihood ratio tests comparing two groups (clients or servers).

Both tests treat a nuisance parameter as known: the Gamma shape k for
throughput and the Normal variance sigma2 for RTT. Since the two groups are
assumed to share it, it is estimated by maximum likelihood on both samples
together while letting each group keep its own rate or mean, i.e. under the
alternative hypothesis. That keeps a difference between the group means
from inflating the variance or distorting the shape.
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .mle import gamma_shape_statistic, solve_gamma_shape


@dataclass(frozen=True)
class LikelihoodRatioTest:
    """Outcome of a test whose statistic is chi-square(1) under H0."""

    statistic: float
    alpha: float
    nuisance: float
    n_a: int
    n_b: int
    mean_a: float
    mean_b: float
    pooled_mean: float

    @property
    def critical_value(self) -> float:
        return float(stats.chi2.ppf(1 - self.alpha, df=1))

    @property
    def p_value(self) -> float:
        return float(stats.chi2.sf(self.statistic, df=1))

    @property
    def rejects_null(self) -> bool:
        return self.statistic > self.critical_value


def common_gamma_shape(sample_a: np.ndarray, sample_b: np.ndarray) -> float:
    """MLE of a shape k shared by two Gamma samples with different rates.

    Profiling each rate out (beta_g = k / mean_g) leaves the score equation
    log(k) - digamma(k) = sum_g n_g [log(mean_g) - mean(log y_g)] / n,
    the single-sample equation with a group-weighted statistic.
    """
    samples = (sample_a, sample_b)
    weighted_statistic = sum(len(sample) * gamma_shape_statistic(sample) for sample in samples) / sum(
        len(sample) for sample in samples
    )
    return solve_gamma_shape(weighted_statistic)


def common_normal_variance(sample_a: np.ndarray, sample_b: np.ndarray) -> float:
    """MLE of a variance shared by two Normal samples with different means."""
    squared_deviations = np.concatenate([(sample - np.mean(sample)) ** 2 for sample in (sample_a, sample_b)])
    return float(np.mean(squared_deviations))


def gamma_rate_test(
    sample_a: np.ndarray, sample_b: np.ndarray, shape: float, alpha: float
) -> LikelihoodRatioTest:
    """H0: beta_A = beta_B against H1: beta_A != beta_B, with known shape.

    -2 log(Lambda) = 2k [n_A log(Y / Y_A) + n_B log(Y / Y_B)].
    """
    n_a, n_b = len(sample_a), len(sample_b)
    mean_a, mean_b = float(np.mean(sample_a)), float(np.mean(sample_b))
    pooled_mean = (n_a * mean_a + n_b * mean_b) / (n_a + n_b)
    statistic = 2 * shape * (n_a * np.log(pooled_mean / mean_a) + n_b * np.log(pooled_mean / mean_b))
    return LikelihoodRatioTest(
        statistic=float(statistic),
        alpha=alpha,
        nuisance=shape,
        n_a=n_a,
        n_b=n_b,
        mean_a=mean_a,
        mean_b=mean_b,
        pooled_mean=pooled_mean,
    )


def normal_mean_test(
    sample_a: np.ndarray, sample_b: np.ndarray, variance: float, alpha: float
) -> LikelihoodRatioTest:
    """H0: mu_A = mu_B against H1: mu_A != mu_B, with known variance.

    -2 log(Lambda) = (1 / sigma2) * n_A n_B / (n_A + n_B) * (Y_A - Y_B)^2.
    """
    n_a, n_b = len(sample_a), len(sample_b)
    mean_a, mean_b = float(np.mean(sample_a)), float(np.mean(sample_b))
    statistic = (n_a * n_b / (n_a + n_b)) * (mean_a - mean_b) ** 2 / variance
    return LikelihoodRatioTest(
        statistic=float(statistic),
        alpha=alpha,
        nuisance=variance,
        n_a=n_a,
        n_b=n_b,
        mean_a=mean_a,
        mean_b=mean_b,
        pooled_mean=(n_a * mean_a + n_b * mean_b) / (n_a + n_b),
    )
