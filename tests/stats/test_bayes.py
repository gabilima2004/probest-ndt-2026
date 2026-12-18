"""Conjugate posteriors and posterior predictive moments."""

import numpy as np
import pytest

from ndt_analysis.stats.bayes import GammaRatePrior, LossProbabilityPrior, NormalMeanPrior


def test_normal_posterior_predictive_moments(rng):
    sample = rng.normal(40, 5, size=30)
    posterior = NormalMeanPrior(mean=0, variance=100, noise_variance=25).update(sample)
    precision = 1 / 100 + 30 / 25
    assert posterior.variance == pytest.approx(1 / precision)
    assert posterior.mean == pytest.approx((30 * sample.mean() / 25) / precision)
    assert posterior.predictive.var() == pytest.approx(posterior.predictive_variance)


def test_beta_binomial_predictive_moments():
    posterior = LossProbabilityPrior(a=1, b=1, trials_per_test=1000).update(np.array([5, 7, 0]))
    assert (posterior.a, posterior.b) == (13, 1 + 3000 - 12)
    assert posterior.predictive(1000).mean() == pytest.approx(posterior.predictive_mean(1000))
    assert posterior.predictive(1000).var() == pytest.approx(posterior.predictive_variance(1000))


def test_gamma_gamma_predictive_moments(rng):
    sample = rng.gamma(shape=4, scale=1 / 0.01, size=100)
    posterior = GammaRatePrior(a=2, b=100, likelihood_shape=4).update(sample)
    assert posterior.a == 2 + 100 * 4
    assert posterior.predictive.mean() == pytest.approx(posterior.predictive_mean)
    assert posterior.predictive.var() == pytest.approx(posterior.predictive_variance, rel=1e-6)
