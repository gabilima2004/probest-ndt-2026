"""Section 3.2: maximum likelihood fits and their diagnostic plots."""

import pandas as pd

from ..core.config import SELECTED_CLIENTS, VARIABLES
from ..core.data import observations
from ..output import plotting
from ..output.figures import save_figure
from ..output.latex import escape, num, write_tabular
from ..stats.mle import GammaFit, NormalFit
from ..stats.modeling import MODEL_NAMES, Fit, fit_by_maximum_likelihood, modelled_sample


def describe_estimates(fit: Fit) -> str:
    """The estimates of `fit` as a LaTeX cell."""
    if isinstance(fit, NormalFit):
        return rf"$\hat\mu = {num(fit.mean)}$, $\hat\sigma^2 = {num(fit.variance)}$"
    if isinstance(fit, GammaFit):
        return rf"$\hat k = {num(fit.shape)}$, $\hat\beta = {num(fit.rate)}$"
    return rf"$\hat p = {num(fit.probability)}$ ($n_t = {fit.trials}$)"


def fit_summary(fit: Fit) -> dict[str, float]:
    if isinstance(fit, NormalFit):
        return {"mean": fit.mean, "variance": fit.variance}
    if isinstance(fit, GammaFit):
        return {"shape": fit.shape, "rate": fit.rate, "implied_mean": fit.shape / fit.rate}
    return {"probability": fit.probability, "trials": fit.trials}


def run(measurements: pd.DataFrame) -> dict:
    rows, results = [], {}
    for variable in VARIABLES:
        samples, models = {}, {}
        for client in SELECTED_CLIENTS:
            sample = modelled_sample(variable, observations(measurements, variable, client=client))
            fit = fit_by_maximum_likelihood(variable, sample)
            samples[client], models[client] = sample, fit.distribution
            results.setdefault(client, {})[variable.key] = fit_summary(fit)
            rows.append(
                [
                    client,
                    escape(variable.short_axis_label),
                    MODEL_NAMES[variable.model],
                    str(len(sample)),
                    describe_estimates(fit),
                ]
            )

        figure = plotting.fit_diagnostics(variable, samples, models, MODEL_NAMES[variable.model])
        save_figure(figure, f"mle_{variable.key}")

    rows.sort(key=lambda row: row[0])
    write_tabular(
        "mle_estimates",
        ["Cliente", "Variável", "Modelo", "$n$", r"$\hat\theta_{\mathrm{MLE}}$"],
        rows,
        column_format="lllrl",
        group_size=len(VARIABLES),
    )
    return results
