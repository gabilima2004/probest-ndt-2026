"""Conjugate Bayesian models: Normal-Normal, Beta-Binomial and Gamma-Gamma.

Each model is split in two objects. The *prior* object holds the
hyperparameters and knows how to absorb data (`update`); the *posterior*
object it returns exposes the posterior parameters and the posterior
predictive distribution. Moments are computed from the closed-form
expressions of the project statement; the scipy distributions are used for
densities and quantiles only.
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats

# --------------------------------------------------------------------------
# Normal likelihood with known variance, Normal prior on the mean (RTT).
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class NormalMeanPosterior:
    """mu | r ~ N(mean, variance); new observations add `noise_variance`."""

    mean: float
    variance: float
    noise_variance: float

    @property
    def predictive_mean(self) -> float:
        return self.mean

    @property
    def predictive_variance(self) -> float:
        return self.noise_variance + self.variance

    @property
    def predictive(self) -> stats.rv_continuous:
        return stats.norm(loc=self.predictive_mean, scale=np.sqrt(self.predictive_variance))


@dataclass(frozen=True)
class NormalMeanPrior:
    """mu ~ N(mean, variance), with likelihood r_i | mu ~ N(mu, noise_variance)."""

    mean: float
    variance: float
    noise_variance: float

    def update(self, sample: np.ndarray) -> NormalMeanPosterior:
        """Precisions add up; the posterior mean is a precision-weighted average."""
        n = len(sample)
        posterior_variance = 1 / (1 / self.variance + n / self.noise_variance)
        posterior_mean = posterior_variance * (
            self.mean / self.variance + n * np.mean(sample) / self.noise_variance
        )
        return NormalMeanPosterior(
            mean=float(posterior_mean),
            variance=float(posterior_variance),
            noise_variance=self.noise_variance,
        )


# --------------------------------------------------------------------------
# Binomial likelihood, Beta prior on the loss probability (packet loss).
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LossProbabilityPosterior:
    """p | D ~ Beta(a, b)."""

    a: float
    b: float

    @property
    def mean(self) -> float:
        return self.a / (self.a + self.b)

    @property
    def variance(self) -> float:
        total = self.a + self.b
        return self.a * self.b / (total**2 * (total + 1))

    def predictive_mean(self, trials: int) -> float:
        """Expected lost packets out of `trials` in a new test."""
        return trials * self.mean

    def predictive_variance(self, trials: int) -> float:
        """Beta-Binomial variance of the lost-packet count."""
        total = self.a + self.b
        return trials * self.a * self.b * (total + trials) / (total**2 * (total + 1))

    def predictive(self, trials: int) -> stats.rv_discrete:
        return stats.betabinom(n=trials, a=self.a, b=self.b)


@dataclass(frozen=True)
class LossProbabilityPrior:
    """p ~ Beta(a, b), with likelihood X_t | p ~ Binomial(trials_per_test, p)."""

    a: float
    b: float
    trials_per_test: int

    def update(self, counts: np.ndarray) -> LossProbabilityPosterior:
        """a gains the lost packets, b gains the delivered ones."""
        total_lost = float(np.sum(counts))
        total_sent = float(self.trials_per_test * len(counts))
        return LossProbabilityPosterior(a=self.a + total_lost, b=self.b + total_sent - total_lost)


# --------------------------------------------------------------------------
# Gamma likelihood with known shape, Gamma prior on the rate (throughput).
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GammaRatePosterior:
    """beta | y ~ Gamma(a, b) (shape-rate); observations have Gamma shape `likelihood_shape`."""

    a: float
    b: float
    likelihood_shape: float

    @property
    def mean(self) -> float:
        return self.a / self.b

    @property
    def variance(self) -> float:
        return self.a / self.b**2

    @property
    def predictive_mean(self) -> float:
        if self.a <= 1:
            raise ValueError("The predictive mean only exists for a > 1.")
        return self.likelihood_shape * self.b / (self.a - 1)

    @property
    def predictive_variance(self) -> float:
        if self.a <= 2:
            raise ValueError("The predictive variance only exists for a > 2.")
        k, a = self.likelihood_shape, self.a
        return k * (k + a - 1) * self.b**2 / ((a - 1) ** 2 * (a - 2))

    @property
    def predictive(self) -> stats.rv_continuous:
        """Beta prime(k, a) scaled by b."""
        return stats.betaprime(self.likelihood_shape, self.a, scale=self.b)


@dataclass(frozen=True)
class GammaRatePrior:
    """beta ~ Gamma(a, b), with likelihood y_i | beta ~ Gamma(likelihood_shape, beta)."""

    a: float
    b: float
    likelihood_shape: float

    def update(self, sample: np.ndarray) -> GammaRatePosterior:
        """Each observation adds k to the shape and its own value to the rate."""
        return GammaRatePosterior(
            a=self.a + len(sample) * self.likelihood_shape,
            b=self.b + float(np.sum(sample)),
            likelihood_shape=self.likelihood_shape,
        )
