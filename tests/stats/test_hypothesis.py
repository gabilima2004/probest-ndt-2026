"""Likelihood ratio statistics against -2 log Λ computed from scipy log-likelihoods."""

import numpy as np
import pytest
from scipy import stats

from ndt_analysis.stats.hypothesis import (
    common_gamma_shape,
    common_normal_variance,
    gamma_rate_test,
    normal_mean_test,
)


def _gamma_log_likelihood(sample, shape, rate):
    return np.sum(stats.gamma.logpdf(sample, a=shape, scale=1 / rate))


def test_gamma_lrt_equals_minus_two_log_lambda(rng):
    sample_a = rng.gamma(shape=5, scale=1 / 0.010, size=80)
    sample_b = rng.gamma(shape=5, scale=1 / 0.012, size=120)
    shape = common_gamma_shape(sample_a, sample_b)
    pooled = np.concatenate([sample_a, sample_b])

    null = _gamma_log_likelihood(pooled, shape, shape / pooled.mean())
    alternative = _gamma_log_likelihood(sample_a, shape, shape / sample_a.mean()) + _gamma_log_likelihood(
        sample_b, shape, shape / sample_b.mean()
    )
    result = gamma_rate_test(sample_a, sample_b, shape, alpha=0.05)
    assert result.statistic == pytest.approx(-2 * (null - alternative))


def test_normal_lrt_equals_minus_two_log_lambda(rng):
    sample_a = rng.normal(20, 4, size=60)
    sample_b = rng.normal(22, 4, size=90)
    variance = common_normal_variance(sample_a, sample_b)
    pooled = np.concatenate([sample_a, sample_b])
    scale = np.sqrt(variance)

    null = np.sum(stats.norm.logpdf(pooled, pooled.mean(), scale))
    alternative = np.sum(stats.norm.logpdf(sample_a, sample_a.mean(), scale)) + np.sum(
        stats.norm.logpdf(sample_b, sample_b.mean(), scale)
    )
    result = normal_mean_test(sample_a, sample_b, variance, alpha=0.05)
    assert result.statistic == pytest.approx(-2 * (null - alternative))


def test_common_gamma_shape_maximises_profile_likelihood(rng):
    sample_a = rng.gamma(shape=3, scale=10, size=300)
    sample_b = rng.gamma(shape=3, scale=40, size=300)
    shape = common_gamma_shape(sample_a, sample_b)

    def profile(k):
        return _gamma_log_likelihood(sample_a, k, k / sample_a.mean()) + _gamma_log_likelihood(
            sample_b, k, k / sample_b.mean()
        )

    assert profile(shape) > profile(shape * 1.01)
    assert profile(shape) > profile(shape * 0.99)
