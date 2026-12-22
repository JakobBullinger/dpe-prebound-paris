"""Map helpers: Paris arrondissement boundaries (opendata.paris.fr) and small-multiple choropleths.

The maps themselves are drawn by the step that owns the result (e.g. src/explain/mixture.py), so main() has nothing to do.
"""
import geopandas as gpd
import pandas as pd

from src.config import RAW
from src.plotstyle import OKABE_ITO, plt

L93 = "EPSG:2154"


def load_arrondissements() -> gpd.GeoDataFrame:
    g = gpd.read_file(RAW / "arrondissements.geojson").to_crs(L93)
    g["arrondissement"] = g.c_ar.astype(int)
    return g[["arrondissement", "geometry"]]


def choropleths(values: pd.DataFrame, titles: list[str], cbar_label: str, cmap: str = "Blues", vmin=None,
                vmax=None, figsize=(6.8, 1.75)):
    """One panel per column of `values` (index = arrondissement), shared colour scale."""
    arr = load_arrondissements().merge(values, left_on="arrondissement", right_index=True, how="left")
    vmin = values.min().min() if vmin is None else vmin
    vmax = values.max().max() if vmax is None else vmax
    fig, axes = plt.subplots(1, len(values.columns), figsize=figsize)
    for ax, col, title in zip(axes, values.columns, titles):
        arr.plot(column=col, cmap=cmap, vmin=vmin, vmax=vmax, edgecolor="white", linewidth=0.4, ax=ax,
                 missing_kwds={"color": OKABE_ITO["grey"]})
        ax.set_title(title)
        ax.set_axis_off()
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=vmin, vmax=vmax))
    cb = fig.colorbar(sm, ax=list(axes), shrink=0.9, pad=0.01, aspect=15)
    cb.set_label(cbar_label)
    return fig


def main() -> None:
    pass


if __name__ == "__main__":
    main()
