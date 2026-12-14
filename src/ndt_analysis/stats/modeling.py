"""Glue between a `Variable` and its parametric model.

The steps of the analysis only ask "fit this variable" or "give me the
prior for this variable"; the model-specific details stay here.
"""

import numpy as np

from ..core.config import PACKETS_PER_TEST, Model, Variable
from ..core.data import loss_percent_to_counts
from .mle import BinomialFit, GammaFit, NormalFit, fit_binomial, fit_gamma, fit_normal

Fit = NormalFit | GammaFit | BinomialFit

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
