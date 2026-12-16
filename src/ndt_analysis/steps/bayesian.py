"""Section 3.3: conjugate Bayesian inference and posterior predictive checks.

For each selected client and variable, the chronologically first 70% of the
tests form the training set. The parameter that the likelihood treats as
known (sigma2 or k) and the MLE used for comparison are both estimated on
that training set only, so the test set never influences the prediction.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..core.config import (
    PACKETS_PER_TEST,
    PRIOR_PSEUDO_OBSERVATIONS,
    PRIOR_SENSITIVITY_PSEUDO_OBSERVATIONS,
    SELECTED_CLIENTS,
    VARIABLES,
    Model,
    Variable,
)
from ..core.data import chronological_split, observations
from ..output import plotting
from ..output.figures import save_figure
from ..output.latex import escape, num, write_tabular
from ..stats.bayes import (
    GammaRatePosterior,
    GammaRatePrior,
    LossProbabilityPosterior,
    NormalMeanPosterior,
    NormalMeanPrior,
)
from ..stats.mle import GammaFit, NormalFit
from ..stats.modeling import Fit, Prior, fit_by_maximum_likelihood, modelled_sample, pseudo_observation_prior

Posterior = NormalMeanPosterior | GammaRatePosterior | LossProbabilityPosterior


@dataclass(frozen=True)
class BayesianAnalysis:
    """Everything computed for one (client, variable) pair."""

    variable: Variable
    train: np.ndarray
    test: np.ndarray
    train_fit: Fit
    prior: Prior
    posterior: Posterior

    @property
    def predictive(self) -> plotting.Distribution:
        if isinstance(self.posterior, LossProbabilityPosterior):
            return self.posterior.predictive(PACKETS_PER_TEST)
        return self.posterior.predictive

    @property
    def predictive_mean(self) -> float:
        if isinstance(self.posterior, LossProbabilityPosterior):
            return self.posterior.predictive_mean(PACKETS_PER_TEST)
        return self.posterior.predictive_mean

    @property
    def predictive_variance(self) -> float:
        if isinstance(self.posterior, LossProbabilityPosterior):
            return self.posterior.predictive_variance(PACKETS_PER_TEST)
        return self.posterior.predictive_variance

    @property
    def mle_parameter(self) -> float:
        """MLE of the parameter that the prior is placed on (mu, beta or p)."""
        if isinstance(self.train_fit, NormalFit):
            return self.train_fit.mean
        if isinstance(self.train_fit, GammaFit):
            return self.train_fit.rate
        return self.train_fit.probability

    @property
    def difference_from_mle_percent(self) -> float:
        """How far, in percent, the posterior mean of the parameter is from its MLE."""
        return 100 * (self.posterior.mean - self.mle_parameter) / self.mle_parameter

    @property
    def train_mean_in_unit(self) -> float:
        """Training-set mean in the variable's own unit (loss back in percent)."""
        if self.variable.model is Model.BINOMIAL:
            return 100 * float(np.mean(self.train)) / PACKETS_PER_TEST
        return float(np.mean(self.train))

    @property
    def posterior_mean_in_unit(self) -> float:
        """Posterior estimate of the variable's mean, in the variable's own unit.

        mu_n for RTT, k / E[beta | y] for throughput and 100 E[p | D] for loss:
        the quantity that the pseudo-observation prior pulls towards its guess.
        """
        posterior = self.posterior
        if isinstance(posterior, NormalMeanPosterior):
            return posterior.mean
        if isinstance(posterior, GammaRatePosterior):
            return posterior.likelihood_shape / posterior.mean
        return 100 * posterior.mean


def analyse(variable: Variable, values: np.ndarray, pseudo_observations: float) -> BayesianAnalysis:
    train_values, test_values = chronological_split(values)
    train, test = modelled_sample(variable, train_values), modelled_sample(variable, test_values)
    train_fit = fit_by_maximum_likelihood(variable, train)
    prior = pseudo_observation_prior(variable, train_fit, pseudo_observations)
    return BayesianAnalysis(variable, train, test, train_fit, prior, prior.update(train))


# --------------------------------------------------------------------------
# LaTeX tables
# --------------------------------------------------------------------------

PARAMETER_SYMBOLS = {Model.NORMAL: r"$\mu$", Model.GAMMA: r"$\beta$", Model.BINOMIAL: "$p$"}


def _known_parameter_cell(fit: Fit) -> str:
    if isinstance(fit, NormalFit):
        return rf"$\sigma^2 = {num(fit.variance)}$"
    if isinstance(fit, GammaFit):
        return rf"$k = {num(fit.shape)}$"
    return rf"$n_t = {fit.trials}$"


def _distribution_cell(distribution: Prior | Posterior) -> str:
    if isinstance(distribution, (NormalMeanPrior, NormalMeanPosterior)):
        return rf"$\mathcal{{N}}({num(distribution.mean)},\ {num(distribution.variance)})$"
    name = "Gamma" if isinstance(distribution, (GammaRatePrior, GammaRatePosterior)) else "Beta"
    return rf"$\mathrm{{{name}}}({num(distribution.a)},\ {num(distribution.b)})$"


def _variable_cell(variable: Variable) -> str:
    if variable.model is Model.BINOMIAL:
        return "Perda (pacotes/1000)"
    return escape(variable.short_axis_label)


def _write_tables(
    analyses: dict[tuple[str, Variable], BayesianAnalysis],
    sensitivity: dict[tuple[str, Variable], list[float]],
) -> None:
    """One block of rows per client, variables in the order of `VARIABLES`."""
    keys = sorted(analyses, key=lambda key: (key[0], VARIABLES.index(key[1])))
    ordered = [(client, variable, analyses[client, variable]) for client, variable in keys]

    def write(name: str, header: list[str], rows: list[list[str]], column_format: str) -> None:
        write_tabular(name, header, rows, column_format, group_size=len(VARIABLES))

    write(
        "bayes_posteriors",
        ["Cliente", "Variável", r"$n_{\mathrm{treino}}$", "Parâmetro fixo", "Prior", "Posterior"],
        [
            [
                client,
                escape(variable.short_label),
                str(len(analysis.train)),
                _known_parameter_cell(analysis.train_fit),
                _distribution_cell(analysis.prior),
                _distribution_cell(analysis.posterior),
            ]
            for client, variable, analysis in ordered
        ],
        column_format="llrlll",
    )
    write(
        "bayes_predictive",
        [
            "Cliente",
            "Variável",
            "Média prevista",
            "Média do teste",
            "Variância prevista",
            "Variância do teste",
        ],
        [
            [
                client,
                _variable_cell(variable),
                num(analysis.predictive_mean),
                num(np.mean(analysis.test)),
                num(analysis.predictive_variance),
                num(np.var(analysis.test, ddof=1)),
            ]
            for client, variable, analysis in ordered
        ],
        column_format="llrrrr",
    )
    write(
        "bayes_vs_mle",
        [
            "Cliente",
            "Variável",
            r"$\theta$",
            r"$\hat\theta_{\mathrm{MLE}}$",
            r"$\mathbb{E}[\theta \mid \mathrm{treino}]$",
            r"Diferença (\%)",
        ],
        [
            [
                client,
                escape(variable.short_label),
                PARAMETER_SYMBOLS[variable.model],
                num(analysis.mle_parameter, 6),
                num(analysis.posterior.mean, 6),
                num(analysis.difference_from_mle_percent, 2),
            ]
            for client, variable, analysis in ordered
        ],
        column_format="llcrrr",
    )
    write(
        "bayes_sensitivity",
        ["Cliente", "Variável", "Palpite $m_0$", "Média treino"]
        + [rf"$n_0 = {n0:g}$" for n0 in PRIOR_SENSITIVITY_PSEUDO_OBSERVATIONS],
        [
            [
                client,
                escape(variable.short_axis_label),
                num(variable.prior_guess),
                num(analysis.train_mean_in_unit),
            ]
            + [num(value) for value in sensitivity[client, variable]]
            for client, variable, analysis in ordered
        ],
        column_format="llrr" + "r" * len(PRIOR_SENSITIVITY_PSEUDO_OBSERVATIONS),
    )


def run(measurements: pd.DataFrame) -> dict:
    analyses: dict[tuple[str, Variable], BayesianAnalysis] = {}
    sensitivity: dict[tuple[str, Variable], list[float]] = {}
    for client in SELECTED_CLIENTS:
        for variable in VARIABLES:
            values = observations(measurements, variable, client=client)
            analyses[client, variable] = analyse(variable, values, PRIOR_PSEUDO_OBSERVATIONS)
            sensitivity[client, variable] = [
                analyse(variable, values, n0).posterior_mean_in_unit
                for n0 in PRIOR_SENSITIVITY_PSEUDO_OBSERVATIONS
            ]

    _write_tables(analyses, sensitivity)
    figure = plotting.predictive_grid(
        VARIABLES,
        SELECTED_CLIENTS,
        {key: analysis.test for key, analysis in analyses.items()},
        {key: analysis.predictive for key, analysis in analyses.items()},
    )
    save_figure(figure, "bayes_predictive")

    return {
        f"{client}/{variable.key}": {
            "n_train": len(analysis.train),
            "n_test": len(analysis.test),
            "prior": vars(analysis.prior),
            "posterior": vars(analysis.posterior),
            "predictive_mean": analysis.predictive_mean,
            "predictive_variance": analysis.predictive_variance,
            "test_mean": float(np.mean(analysis.test)),
            "test_variance": float(np.var(analysis.test, ddof=1)),
            "train_mean": float(np.mean(analysis.train)),
            "train_mean_in_unit": analysis.train_mean_in_unit,
            "mle_parameter": analysis.mle_parameter,
            "posterior_parameter_mean": analysis.posterior.mean,
            "sensitivity": dict(
                zip(
                    map(str, PRIOR_SENSITIVITY_PSEUDO_OBSERVATIONS),
                    sensitivity[client, variable],
                    strict=True,
                )
            ),
        }
        for (client, variable), analysis in analyses.items()
    }
