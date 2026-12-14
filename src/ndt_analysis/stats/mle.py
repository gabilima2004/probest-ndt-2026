"""Maximum likelihood estimators for the Normal, Gamma and Binomial models.

The estimators are written from their closed forms (or, for the Gamma
shape, from the score equation) instead of calling a generic optimiser, so
the code mirrors the derivations in the report.
"""

from dataclasses import dataclass

import numpy as np
from scipy import optimize, special, stats


@dataclass(frozen=True)
class NormalFit:
    """N(mu, sigma2) fitted by maximum likelihood."""

    mean: float
    variance: float

    @property
    def distribution(self) -> stats.rv_continuous:
        return stats.norm(loc=self.mean, scale=np.sqrt(self.variance))


@dataclass(frozen=True)
class GammaFit:
    """Gamma(shape k, rate beta) fitted by maximum likelihood."""

    shape: float
    rate: float

    @property
    def distribution(self) -> stats.rv_continuous:
        return stats.gamma(a=self.shape, scale=1 / self.rate)


@dataclass(frozen=True)
class BinomialFit:
    """Binomial(trials, p) with `trials` fixed and p fitted by maximum likelihood."""

    trials: int
    probability: float

    @property
    def distribution(self) -> stats.rv_discrete:
        return stats.binom(n=self.trials, p=self.probability)


def fit_normal(sample: np.ndarray) -> NormalFit:
    """mu_hat is the sample mean; sigma2_hat divides by n, not n - 1."""
    return NormalFit(mean=float(np.mean(sample)), variance=float(np.var(sample, ddof=0)))


def gamma_shape_statistic(sample: np.ndarray) -> float:
    """log(mean) - mean(log): the only data summary the Gamma shape MLE needs.

    It is non-negative by Jensen's inequality and zero only for a constant
    sample.
    """
    return float(np.log(np.mean(sample)) - np.mean(np.log(sample)))


def solve_gamma_shape(statistic: float) -> float:
    """Solve the Gamma score equation log(k) - digamma(k) = statistic for k.

    The left-hand side decreases monotonically from +inf to 0 as k goes from
    0 to +inf, so the root is unique and a bracketing method always finds it.
    """
    if statistic <= 0:
        raise ValueError("The Gamma shape MLE does not exist for a constant sample.")

    def score(log_k: float) -> float:
        k = np.exp(log_k)
        return np.log(k) - special.digamma(k) - statistic

    log_k = optimize.brentq(score, np.log(1e-8), np.log(1e12), xtol=1e-12)
    return float(np.exp(log_k))


def fit_gamma(sample: np.ndarray) -> GammaFit:
    """k_hat solves the score equation; then beta_hat = k_hat / sample mean."""
    shape = solve_gamma_shape(gamma_shape_statistic(sample))
    return GammaFit(shape=shape, rate=shape / float(np.mean(sample)))


def fit_binomial(counts: np.ndarray, trials: int) -> BinomialFit:
    """p_hat is the total number of successes over the total number of trials."""
    return BinomialFit(trials=trials, probability=float(np.sum(counts) / (trials * len(counts))))
