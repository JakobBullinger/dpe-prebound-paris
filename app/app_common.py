"""Shared constants, styling, data loading and formatting for the app (app/streamlit_app.py and its pages).

Reads only data/processed/app_buildings.parquet (written by src/v3/app_data.py), results/app_peer_groups.csv,
results/results.json and, for the France page, results/france_*.csv and results/france_departments.geojson. No modelling happens in the app: every number is precomputed by the pipeline.
"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "app_buildings.parquet"
GROUPS = ROOT / "results" / "app_peer_groups.csv"
RESULTS = ROOT / "results" / "results.json"
FRANCE_GEO = ROOT / "results" / "france_departments.geojson"  # simplified outlines (src/v3/france_outlines.py)
REPO = "https://github.com/JakobBullinger/dpe-prebound-paris"

PRED, MEAS = "#E69F00", "#0072B2"  # Okabe-Ito orange (DPE prediction) and blue (metered)
PRED_NAME, MEAS_NAME = "DPE prediction", "Metered (Enedis 2024)"
RATIO_BINS = [(0.5, "less than half", [0, 114, 178]), (0.8, "0.5–0.8", [86, 180, 233]),
              (1.25, "about as predicted (0.8–1.25)", [170, 170, 170]), (2.0, "1.25–2", [230, 159, 0]),
              (float("inf"), "more than double", [213, 94, 0])]
LABEL_ORDER = ["A–B", "C", "D", "E", "F", "G"]
SIZE_BANDS = ["under 22 m²", "22–27 m²", "27–34 m²", "34–45 m²", "45 m² and more"]  # as in src/v3/app_data.py
PERIODS = ["before 1948", "1948–1974", "1975–1988", "1989–2005", "2006 and later"]
# official DPE scale colours; the letter is always printed too, so colour is never the only cue
DPE_COLOURS = {"A": ("#009C6D", "#fff"), "B": ("#52B153", "#fff"), "C": ("#78BD76", "#111"), "D": ("#F4E70F", "#111"),
               "E": ("#F0B50F", "#111"), "F": ("#EB8235", "#111"), "G": ("#D7221F", "#fff")}

YEARS = list(range(2018, 2026))


CSS = """
<style>
.block-container {max-width: 1180px; padding-top: 2.2rem;}
h1 {font-size: 2.1rem !important; margin-bottom: 0 !important;}
.lede {color: #555; font-size: 1.02rem; margin: 0.2rem 0 1.2rem 0;}
.bhead {display: flex; align-items: center; gap: 1rem; margin: 0.4rem 0 0.6rem 0;}
.dpe {display: inline-flex; align-items: center; justify-content: center; min-width: 3.1rem; height: 3.1rem;
      padding: 0 0.4rem; border-radius: 8px; font-weight: 800; font-size: 1.9rem; line-height: 1;}
.dpe.small {min-width: 1.6rem; height: 1.6rem; font-size: 1rem; border-radius: 5px; vertical-align: middle;}
.baddr {font-size: 1.6rem; font-weight: 700; line-height: 1.2;}
.chip {display: inline-block; padding: 1px 10px; margin: 6px 6px 0 0; border-radius: 999px; background: #EEF2F6;
       font-size: 0.82rem; color: #333;}
.verdict {font-size: 1.08rem; line-height: 1.7; margin: 0.3rem 0 0.8rem 0;}
.verdict b {color: #111;}
.legend {font-size: 0.82rem; color: #444; margin-top: 0.3rem;}
.sw {display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin: 0 4px 0 14px; vertical-align: -1px;}
.sw:first-child {margin-left: 0;}
.muted {color: #666; font-size: 0.88rem;}
[data-testid="stMetricValue"] {font-size: clamp(1.35rem, 2.1vw, 2.1rem);}
[data-testid="stMetricValue"] > div {overflow: visible; text-overflow: clip;}
[data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] div {white-space: normal !important; overflow: visible;
  text-overflow: clip;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------------------------- data
@st.cache_data
def load():
    b = pd.read_parquet(DATA)
    g = pd.read_csv(GROUPS)
    r = json.loads(RESULTS.read_text())
    b["name"] = b.adresse.map(nice_address) + ", " + b.arrondissement.map(postcode)
    sc, ar = r["size_check"], r["avg_robust"]
    about = {
        "gamma": sc["heat_surface_both_error"]["surface"], "by_label": sc["by_label"],
        "intensity_given_size": sc["intensity_model_corrected"]["intensity_realisation"],
        "heat_share": ar["surface_route"]["all"], "dpe_heat_share": r["thermo"]["dpe_heating_share_of_5_uses_median"],
        "enedis_share": ar["enedis_share_heating_only_pre_crisis_range"],
        "mae_gain": r["boosting"]["mae_reduction_b_vs_dpe_calibrated"],
        "mae": {k: v["mae_kwh_mean"] for k, v in r["boosting"]["cv_summary"].items()},
        "hetero": r["hetero"]["target"], "hetero_r2": r["hetero"]["cv"]["building + location"]["r2_oof"],
        "hetero_corr_2020": r["hetero"]["checks"]["without_2020"]["corr_gamma_with_main"],
        "n_buildings": r["app"]["n_buildings"], "n_panel": r["panel"]["n_buildings_panel"],
        "n_building_years": r["panel"]["n_building_years_panel"],
    }
    return b, g, {"app": r["app"], "dju": r["avg_robust"]["dju"], "about": about}


@st.cache_data
def examples(b: pd.DataFrame) -> dict[str, str]:
    """One typical building per label for the start page: good DPE coverage, all panel years, full peer group,
    metered/predicted closest to its peer group's median (ties broken by key, so the choice is fixed)."""
    yrs = [f"kwh_{y}" for y in range(2018, 2026)]
    ok = b[b.coverage_ok & b.in_panel & (b.peer_level == "label × period × size") & (b.n_dpe_elec >= 8)
           & b[yrs].notna().all(axis=1)]
    out = {}
    for lab in ["C", "E", "G"]:
        c = ok[ok.label == lab].assign(d=lambda x: (x.ratio - x.peer_ratio_median).abs()).sort_values(["d", "key"])
        if len(c):
            out[lab] = c.key.iloc[0]
    return out


@st.cache_data
def load_france() -> dict:
    """Everything the France page shows: V7 tables (src/v3/france_model.py), post-hoc checks and the outlines."""
    res = ROOT / "results"
    r = json.loads(RESULTS.read_text())
    return {"france": r["france"], "checks": r["france_checks"]["rows"], "paris_years": r["paris_year_check"]["rows"],
            "deps": pd.read_csv(res / "france_departments.csv", dtype={"dep": str}),
            "zones": pd.read_csv(res / "france_zone_table.csv"),
            "by_label": pd.read_csv(res / "france_by_label.csv"),
            "geo": json.loads(FRANCE_GEO.read_text(encoding="utf-8"))}


def reset_map(name: str) -> None:
    """A new widget key makes Streamlit rebuild the map, so pan and zoom go back to the initial view."""
    st.session_state[f"reset_{name}"] = st.session_state.get(f"reset_{name}", 0) + 1


# ----------------------------------------------------------------------------------------------- formatting
SMALL_WORDS = {"De", "Du", "Des", "La", "Le", "Les", "Et", "Aux", "Au", "Sur", "En"}


def nice_address(a: str) -> str:
    """'103 RUE DE L AVRE' -> '103 Rue de l'Avre' (Enedis addresses are upper case, without apostrophes)."""
    out, elide = [], ""
    for i, x in enumerate(a.title().split(" ")):
        if i > 1 and x in ("L", "D"):  # elided article/preposition: L AVRE -> l'Avre
            elide = x.lower() + "'"
            continue
        out.append(elide + (x.lower() if i > 1 and x in SMALL_WORDS else x))
        elide = ""
    return " ".join(out).replace("D'", "d'")


def postcode(arr: int) -> str:
    return f"750{int(arr):02d}"


def kwh(x: float) -> str:
    return "–" if pd.isna(x) else f"{x:,.0f} kWh"


def pct(x: float) -> str:
    return "–" if pd.isna(x) else f"{100 * x:.0f}%"


def share(x: float) -> str:
    """Realised share of predicted heating: '22%' up to 100%, '1.9×' above (low predicted heating)."""
    return "–" if pd.isna(x) else (f"{100 * x:.0f}%" if x <= 1 else f"{x:.1f}×")


def dpe_badge(label: str, small: bool = False) -> str:
    bg, fg = DPE_COLOURS.get(label[0], ("#999", "#fff"))
    return f"<span class='dpe{' small' if small else ''}' style='background:{bg};color:{fg}'>{label}</span>"


def vs_dpe(ratio: float) -> str:
    """0.58 -> '42% less'; 1.2 -> '20% more'."""
    d = ratio - 1
    return "about as much" if abs(d) < 0.05 else f"{abs(100 * d):.0f}% {'less' if d < 0 else 'more'}"


def style(ch: alt.TopLevelMixin) -> alt.TopLevelMixin:
    return (ch.configure_view(strokeWidth=0)
            .configure_axis(labelColor="#444", titleColor="#444", gridColor="#EDEDED", domainColor="#CCC",
                            tickColor="#CCC", labelFontSize=12, titleFontSize=12, titleFontWeight="normal")
            .configure_legend(labelFontSize=12, symbolType="square", orient="bottom", title=None, labelLimit=0))




def peer_mask(b: pd.DataFrame, level: str, lab: str, per: str, size: str) -> pd.Series:
    """Members of a peer group (same definition as src/v3/app_data.py)."""
    m = b.label_group == lab
    if level != "label":
        m &= b.size_band == size
    if level == "label × period × size":
        m &= b.period_group == per
    return m
