"""Section 3.1: descriptive statistics and exploratory plots."""

import pandas as pd

from ..core.config import DOWNLOAD, RTT_DOWNLOAD, SELECTED_CLIENTS, VARIABLES, GroupColumn, Variable
from ..core.data import count_invalid_readings, observations
from ..output import plotting
from ..output.figures import save_figure
from ..output.latex import num, write_tabular
from ..stats.descriptive import median_matrix, summary_table

GROUP_LABELS: dict[GroupColumn, str] = {"client": "Cliente", "server": "Servidor"}


def _quantile_header(q: float) -> str:
    return rf"$q_{{{q:g}}}$".replace(".", "{,}")


def _write_summary_table(table: pd.DataFrame, variable: Variable, group_column: GroupColumn) -> None:
    header = [GROUP_LABELS[group_column], "$n$", "Média", "Mediana", "Variância", "Desvio padrão"]
    header += [_quantile_header(q) for q in variable.tail_quantiles]
    rows = [
        [group.replace("client", "").replace("server", ""), f"{int(stats['n'])}"]
        + [num(stats[column]) for column in table.columns if column != "n"]
        for group, stats in table.iterrows()
    ]
    write_tabular(
        f"eda_{variable.key}_{group_column}",
        header,
        rows,
        column_format="l" + "r" * (len(header) - 1),
    )


def run(measurements: pd.DataFrame) -> dict:
    for variable in VARIABLES:
        for group_column in GROUP_LABELS:
            _write_summary_table(summary_table(measurements, variable, group_column), variable, group_column)

    medians = {variable: median_matrix(measurements, variable) for variable in (RTT_DOWNLOAD, DOWNLOAD)}
    save_figure(plotting.median_heatmaps(medians), "eda_median_heatmaps")

    samples = {
        client: {variable: observations(measurements, variable, client=client) for variable in VARIABLES}
        for client in SELECTED_CLIENTS
    }
    save_figure(plotting.histogram_grid(samples), "eda_histograms")
    save_figure(plotting.boxplot_row(samples), "eda_boxplots")
    save_figure(
        plotting.scatter_by_server_distance(measurements, SELECTED_CLIENTS, x=RTT_DOWNLOAD, y=DOWNLOAD),
        "eda_scatter_rtt_throughput",
    )

    return {
        "n_tests": len(measurements),
        "n_clients": measurements["client"].nunique(),
        "n_servers": measurements["server"].nunique(),
        "first_test": str(measurements["timestamp"].min()),
        "last_test": str(measurements["timestamp"].max()),
        "invalid_readings": count_invalid_readings(),
        "tests_per_client": measurements["client"].value_counts().sort_index().to_dict(),
        "tests_per_server": measurements["server"].value_counts().sort_index().to_dict(),
    }
