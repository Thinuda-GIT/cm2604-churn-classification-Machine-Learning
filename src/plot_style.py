"""One consistent, colour-blind-safe look for every figure in the report."""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from src.config import FIG_DIR

# Two-class colours: blue = retained customer, orange = churned customer.
# Blue/orange stays distinguishable for the common types of colour blindness.
NO_COLOUR = "#2a78d6"
YES_COLOUR = "#eb6834"
CHURN_PALETTE = {"No": NO_COLOUR, "Yes": YES_COLOUR}
INK = "#0b0b0b"
MUTED_INK = "#52514e"
GRID = "#e4e3df"

# Diverging map for correlations: blue (negative) -> light grey (0) -> orange (positive)
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_grey_orange", ["#184f95", "#86b6ef", "#f0efec", "#f2a27f", "#c14716"]
)


def apply_style():
    """Thin, quiet axes and grid so the data stands out."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": MUTED_INK,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.labelcolor": INK,
        "xtick.color": MUTED_INK,
        "ytick.color": MUTED_INK,
        "legend.frameon": False,
        "font.size": 10,
    })


def save_fig(fig, name):
    """Save a figure as PNG in /figures (used directly in the report)."""
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    return path
