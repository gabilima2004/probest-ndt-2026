"""Writing figures to disk."""

from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from ..core.config import FIGURE_FORMATS, FIGURE_PNG_DPI, FIGURES_DIR


def save_figure(fig: Figure, name: str) -> None:
    """Save the figure once per format, each in its own subfolder, and close it.

    The PDF (vector) goes into the report; the PNG is for quick viewing and slides.
    """
    for extension in FIGURE_FORMATS:
        folder = FIGURES_DIR / extension
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / f"{name}.{extension}", dpi=FIGURE_PNG_DPI)
    plt.close(fig)
