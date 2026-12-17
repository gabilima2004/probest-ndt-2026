"""Part 2: likelihood ratio tests between two clients and between two servers."""

import pandas as pd

from ..core.config import (
    HYPOTHESIS_PAIRS,
    HYPOTHESIS_VARIABLES,
    SIGNIFICANCE_LEVEL,
    Model,
    Variable,
)
from ..core.data import observations
from ..output.latex import escape, num, write_tabular
from ..stats.hypothesis import (
    LikelihoodRatioTest,
    common_gamma_shape,
    common_normal_variance,
    gamma_rate_test,
    normal_mean_test,
)


def _run_test(sample_a, sample_b, model: Model) -> LikelihoodRatioTest:
    if model is Model.GAMMA:
        shape = common_gamma_shape(sample_a, sample_b)
        return gamma_rate_test(sample_a, sample_b, shape, SIGNIFICANCE_LEVEL)
    variance = common_normal_variance(sample_a, sample_b)
    return normal_mean_test(sample_a, sample_b, variance, SIGNIFICANCE_LEVEL)


def _nuisance_cell(test: LikelihoodRatioTest, model: Model) -> str:
    symbol = "k" if model is Model.GAMMA else r"\sigma^2"
    return rf"$\hat {symbol} = {num(test.nuisance)}$"


def _write_table(tests: dict[tuple[str, Variable], LikelihoodRatioTest]) -> None:
    """One column per test, grouped under the pair of clients or servers it compares."""
    columns = list(tests)
    pair_header = " & ".join(
        rf"\multicolumn{{{len(HYPOTHESIS_VARIABLES)}}}{{c}}{{{group_a} $\times$ {group_b}}}"
        for group_a, group_b in HYPOTHESIS_PAIRS.values()
    )
    rules = " ".join(
        rf"\cmidrule(lr){{{2 + i * len(HYPOTHESIS_VARIABLES)}-{1 + (i + 1) * len(HYPOTHESIS_VARIABLES)}}}"
        for i in range(len(HYPOTHESIS_PAIRS))
    )

    def row(label: str, cell) -> list[str]:
        return [label] + [cell(tests[column], column[1]) for column in columns]

    write_tabular(
        "hypothesis_tests",
        [""] + [escape(variable.short_axis_label) for _, variable in columns],
        [
            row("$n_A$ / $n_B$", lambda t, v: f"{t.n_a} / {t.n_b}"),
            row(r"$\bar Y_A$", lambda t, v: num(t.mean_a)),
            row(r"$\bar Y_B$", lambda t, v: num(t.mean_b)),
            row(r"$\bar Y$", lambda t, v: num(t.pooled_mean)),
            row("Parâmetro comum", lambda t, v: _nuisance_cell(t, v.model)),
            row(r"$W_{\mathrm{obs}}$", lambda t, v: num(t.statistic)),
            row("Valor-p", lambda t, v: num(t.p_value, 3)),
            row("Decisão", lambda t, v: "Rejeita $H_0$" if t.rejects_null else "Não rejeita $H_0$"),
        ],
        column_format="l" + "r" * len(columns),
        header_above=f" & {pair_header} \\\\ {rules}",
    )


def run(measurements: pd.DataFrame) -> dict:
    tests: dict[tuple[str, Variable], LikelihoodRatioTest] = {}
    for group_column, (group_a, group_b) in HYPOTHESIS_PAIRS.items():
        for variable in HYPOTHESIS_VARIABLES:
            sample_a = observations(measurements, variable, **{group_column: group_a})
            sample_b = observations(measurements, variable, **{group_column: group_b})
            tests[f"{group_a}_vs_{group_b}", variable] = _run_test(sample_a, sample_b, variable.model)

    _write_table(tests)
    return {
        f"{pair}/{variable.key}": {
            "n_a": test.n_a,
            "n_b": test.n_b,
            "mean_a": test.mean_a,
            "mean_b": test.mean_b,
            "pooled_mean": test.pooled_mean,
            "nuisance": test.nuisance,
            "statistic": test.statistic,
            "critical_value": test.critical_value,
            "p_value": test.p_value,
            "rejects_null": test.rejects_null,
        }
        for (pair, variable), test in tests.items()
    }
