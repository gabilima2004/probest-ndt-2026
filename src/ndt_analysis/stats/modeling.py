"""Glue between a `Variable` and its parametric model.

The steps of the analysis only ask "fit this variable" or "give me the
prior for this variable"; the model-specific details stay here.
"""

import numpy as np

from ..core.config import PACKETS_PER_TEST, Model, Variable
from ..core.data import loss_percent_to_counts
from .bayes import GammaRatePrior, LossProbabilityPrior, NormalMeanPrior
from .mle import BinomialFit, GammaFit, NormalFit, fit_binomial, fit_gamma, fit_normal

Fit = NormalFit | GammaFit | BinomialFit
Prior = NormalMeanPrior | GammaRatePrior | LossProbabilityPrior

MODEL_NAMES = {Model.NORMAL: "Normal", Model.GAMMA: "Gamma", Model.BINOMIAL: "Binomial"}


def modelled_sample(variable: Variable, values: np.ndarray) -> np.ndarray:
    """Values on the scale the model describes: loss becomes packet counts."""
    if variable.model is Model.BINOMIAL:
        return loss_percent_to_counts(values, PACKETS_PER_TEST)
    return values


def fit_by_maximum_likelihood(variable: Variable, sample: np.ndarray) -> Fit:
    """Maximum likelihood fit of the variable's model to a modelled sample."""
    if variable.model is Model.NORMAL:
        return fit_normal(sample)
    if variable.model is Model.GAMMA:
        return fit_gamma(sample)
    return fit_binomial(sample, PACKETS_PER_TEST)


def pseudo_observation_prior(variable: Variable, fit: Fit, pseudo_observations: float) -> Prior:
    """Conjugate prior equivalent to `pseudo_observations` tests averaging `variable.prior_guess`.

    `fit` supplies the parameter the likelihood treats as known (sigma2 or
    k). In all three models the posterior mean of the variable's expected
    value then becomes (n0 * guess + n * sample mean) / (n0 + n).
    """
    n0, guess = pseudo_observations, variable.prior_guess
    if isinstance(fit, NormalFit):
        return NormalMeanPrior(mean=guess, variance=fit.variance / n0, noise_variance=fit.variance)
    if isinstance(fit, GammaFit):
        return GammaRatePrior(a=n0 * fit.shape, b=n0 * guess, likelihood_shape=fit.shape)
    lost_packets = n0 * PACKETS_PER_TEST * guess / 100
    return LossProbabilityPrior(
        a=lost_packets, b=n0 * PACKETS_PER_TEST - lost_packets, trials_per_test=PACKETS_PER_TEST
    )
