"""Shared matplotlib style: half-page-width figures, Okabe-Ito colour-blind-safe palette, PNG + PDF output."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import FIGURES  # noqa: E402

OKABE_ITO = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
             "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "black": "#000000", "grey": "#999999"}
HALF_WIDTH = (3.4, 2.6)  # inches, ~half of an A4 text width

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        # no timestamps in the files, so reruns give identical figures
        meta = {"CreationDate": None} if ext == "pdf" else {"Software": None}
        fig.savefig(FIGURES / f"{name}.{ext}", metadata=meta)
    plt.close(fig)
