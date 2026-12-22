"""Shared matplotlib style: half-page-width figures, Okabe-Ito colour-blind-safe palette, PNG output (300 dpi)."""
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


# The figures of the report; every other figure goes to figures/additional/
REPORT_FIGURES = {"ratio_vs_german_curve", "robust_fit", "shap_residual", "v3_triangulation_report", "v3_size_by_label",
                  "v7_paris_by_label_years"}


def save(fig, name: str) -> None:
    folder = FIGURES if name in REPORT_FIGURES else FIGURES / "additional"
    folder.mkdir(parents=True, exist_ok=True)
    # PNG only (300 dpi); no software tag in the metadata, so reruns give identical files
    fig.savefig(folder / f"{name}.png", metadata={"Software": None})
    plt.close(fig)
