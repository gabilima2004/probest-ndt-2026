"""Project-wide constants: paths, analysed variables and modelling choices.

Every decision that the report discusses (which clients are compared, the
train/test proportion, the number of packets assumed per test...) lives here,
so the rest of the code never hard-codes them.
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Literal

# Columns that identify where a test ran; analyses group and filter by them.
GroupColumn = Literal["client", "server"]

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "data" / "ndt_tests_corrigido.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
FIGURE_FORMATS = ("pdf", "png")  # one subfolder of FIGURES_DIR per format
FIGURE_PNG_DPI = 200
TABLES_DIR = OUTPUT_DIR / "tables"
RESULTS_PATH = OUTPUT_DIR / "results.json"


class Model(Enum):
    """Parametric family adopted for a variable."""

    NORMAL = "normal"
    GAMMA = "gamma"
    BINOMIAL = "binomial"


@dataclass(frozen=True)
class Variable:
    """A measured quantity, already converted to the unit used in the report.

    `label` and `unit` are shown in figures and tables.
    """

    key: str
    raw_column: str
    scale: float
    label: str
    short_label: str  # for narrow table columns
    unit: str
    model: Model
    tail_quantiles: tuple[float, float]
    prior_guess: float  # generic value for the variable, not taken from the dataset

    @property
    def axis_label(self) -> str:
        return f"{self.label} ({self.unit})"

    @property
    def short_axis_label(self) -> str:
        return f"{self.short_label} ({self.unit})"


# Throughput is "bad" in its left tail (slow tests), while RTT and loss are bad
# in the right tail, so each variable reports the quantiles of its own bad tail.
LOW_TAIL = (0.01, 0.10)
HIGH_TAIL = (0.90, 0.99)

DOWNLOAD = Variable(
    key="download_mbps",
    raw_column="download_throughput_bps",
    scale=1e-6,
    label="Throughput de download",
    short_label="Download",
    unit="Mbps",
    model=Model.GAMMA,
    tail_quantiles=LOW_TAIL,
    prior_guess=100.0,
)
UPLOAD = Variable(
    key="upload_mbps",
    raw_column="upload_throughput_bps",
    scale=1e-6,
    label="Throughput de upload",
    short_label="Upload",
    unit="Mbps",
    model=Model.GAMMA,
    tail_quantiles=LOW_TAIL,
    prior_guess=100.0,
)
RTT_DOWNLOAD = Variable(
    key="rtt_download_ms",
    raw_column="rtt_download_sec",
    scale=1e3,
    label="RTT de download",
    short_label="RTT download",
    unit="ms",
    model=Model.NORMAL,
    tail_quantiles=HIGH_TAIL,
    prior_guess=50.0,
)
RTT_UPLOAD = Variable(
    key="rtt_upload_ms",
    raw_column="rtt_upload_sec",
    scale=1e3,
    label="RTT de upload",
    short_label="RTT upload",
    unit="ms",
    model=Model.NORMAL,
    tail_quantiles=HIGH_TAIL,
    prior_guess=50.0,
)
PACKET_LOSS = Variable(
    key="loss_percent",
    raw_column="packet_loss_percent",
    scale=1.0,
    label="Perda de pacotes",
    short_label="Perda",
    unit="%",
    model=Model.BINOMIAL,
    tail_quantiles=HIGH_TAIL,
    prior_guess=1.0,
)

VARIABLES: tuple[Variable, ...] = (DOWNLOAD, UPLOAD, RTT_DOWNLOAD, RTT_UPLOAD, PACKET_LOSS)

# Clients picked from the exploratory analysis: client13 is close to every
# server and remarkably stable, client10 sees two very different networks
# (nearby servers at ~14 ms and distant ones at ~225 ms).
SELECTED_CLIENTS: tuple[str, str] = ("client10", "client13")

# Hypothesis tests. The main pair reuses the clients above; the control pair
# holds two servers that the exploratory analysis found indistinguishable.
HYPOTHESIS_PAIRS: dict[GroupColumn, tuple[str, str]] = {
    "client": SELECTED_CLIENTS,
    "server": ("server01", "server02"),
}
HYPOTHESIS_VARIABLES: tuple[Variable, ...] = (DOWNLOAD, RTT_DOWNLOAD)
SIGNIFICANCE_LEVEL = 0.05

# Servers whose median RTT is far above the others for most clients.
DISTANT_SERVERS = frozenset({"server04", "server05", "server06"})

TRAIN_FRACTION = 0.70
PACKETS_PER_TEST = 1000

# Every prior is written as `PRIOR_PSEUDO_OBSERVATIONS` imaginary tests whose
# mean is the variable's `prior_guess`. One pseudo-observation against
# hundreds of real ones makes the priors weakly informative.
PRIOR_PSEUDO_OBSERVATIONS = 1.0
PRIOR_SENSITIVITY_PSEUDO_OBSERVATIONS = (1.0, 10.0, 100.0, 1000.0)
