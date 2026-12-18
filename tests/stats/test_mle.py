"""Maximum likelihood estimators against scipy and their closed forms."""

import numpy as np
import pytest
from scipy import stats

from ndt_analysis.stats.mle import fit_binomial, fit_gamma, fit_normal


def test_gamma_mle_matches_scipy(rng):
    sample = rng.gamma(shape=3.5, scale=1 / 0.02, size=2_000)
    fit = fit_gamma(sample)
    shape, _, scale = stats.gamma.fit(sample, floc=0)
    assert fit.shape == pytest.approx(shape, rel=1e-4)
    assert fit.rate == pytest.approx(1 / scale, rel=1e-4)


def test_normal_mle_uses_biased_variance(rng):
    sample = rng.normal(10, 2, size=50)
    fit = fit_normal(sample)
    assert fit.variance == pytest.approx(np.sum((sample - sample.mean()) ** 2) / len(sample))


def test_binomial_mle_is_pooled_proportion():
    fit = fit_binomial(np.array([10, 0, 20]), trials=1000)
    assert fit.probability == pytest.approx(30 / 3000)
