"""Loading and preprocessing of the M-Lab NDT measurements."""

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_PATH, PACKETS_PER_TEST, TRAIN_FRACTION, VARIABLES, Variable


def load_measurements(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the CSV, convert units and mark invalid readings as missing.

    The raw file uses negative values (-1 for throughput and loss, -0.001 s
    for RTT) to flag a direction of the test that did not complete. Those
    cells become NaN, but the rest of the row is kept: a failed upload does
    not invalidate the download measured in the same test.

    The result is sorted by time, which the chronological train/test split
    relies on.
    """
    raw = pd.read_csv(path)

    measurements = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(raw["timestamp"], utc=True),
            "client": raw["client"],
            "server": raw["server"],
        }
    )
    for variable in VARIABLES:
        values = raw[variable.raw_column] * variable.scale
        measurements[variable.key] = values.where(values >= 0)

    return measurements.sort_values("timestamp", ignore_index=True)


def count_invalid_readings(path: Path = DATA_PATH) -> dict[str, int]:
    """Number of sentinel (negative) values per raw column."""
    raw = pd.read_csv(path)
    return {variable.raw_column: int((raw[variable.raw_column] < 0).sum()) for variable in VARIABLES}


def observations(
    measurements: pd.DataFrame,
    variable: Variable,
    *,
    client: str | None = None,
    server: str | None = None,
) -> np.ndarray:
    """Valid values of `variable`, in chronological order.

    `client` and `server` restrict the sample to one client and/or one server
    (e.g. `client="client10"`); left as None, that column is not filtered.
    """
    selected = measurements
    if client is not None:
        selected = selected[selected["client"] == client]
    if server is not None:
        selected = selected[selected["server"] == server]
    return selected[variable.key].dropna().to_numpy()


def chronological_split(
    values: np.ndarray, train_fraction: float = TRAIN_FRACTION
) -> tuple[np.ndarray, np.ndarray]:
    """Split a time-ordered sample into its first `train_fraction` and the rest.

    Splitting by time instead of at random mimics the forecasting setting:
    the posterior is learned from the past and judged on what came after.
    """
    cut = int(round(train_fraction * len(values)))
    return values[:cut], values[cut:]


def loss_percent_to_counts(loss_percent: np.ndarray, packets: int = PACKETS_PER_TEST) -> np.ndarray:
    """Turn loss percentages into lost-packet counts out of `packets` sent."""
    return np.rint(loss_percent / 100 * packets).astype(int)
