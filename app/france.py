"""Page "Beyond Paris": the Paris model repeated in 87 French departments (V7), with its caveats.

Numbers come only from results/france_departments.csv, france_zone_table.csv, france_by_label.csv and results.json
(sections france, france_checks, paris_year_check); outlines from results/france_departments.geojson. Paris stays the
headline: this page is a check on it, not a second result.
"""
import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

from app_common import MEAS, load_france, reset_map, style

# weather response per m² (kWh per m² per normal winter): orange below 0, a blue ramp above (orange-blue is safe for
# the common colour-vision deficiencies); greys for departments without an estimate of their own
RESPONSE_BINS = [(0, "below 0", [213, 94, 0]), (15, "0–15", [198, 219, 239]), (30, "15–30", [107, 174, 214]),
                 (45, "30–45", [33, 113, 181]), (float("inf"), "45 and more", [8, 48, 107])]
FEW, OUT = [210, 210, 210], [255, 255, 255]
H1_COLOUR = "#009E73"  # Okabe-Ito bluish green, next to the app's blue for Paris
ZONE_NAMES = {"Paris": "Paris", "H1 outside Paris": "North outside Paris (H1)", "H2": "West and south-west (H2)",
              "H3": "Mediterranean (H3)", "France outside Paris": "France outside Paris"}
VERDICT = {"holds": "no", "weakly informative": "a little", "does not generalise": "yes"}


def num(x: float, d: int = 0) -> str:
    """Rounded, with a real minus sign and without '-0'."""
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "−")


def ci(lo: float, hi: float, d: int = 0) -> str:
    return f"{num(lo, d)} to {num(hi, d)}"


def response_colour(x: float) -> list[int]:
    return next(c for hi, _, c in RESPONSE_BINS if x < hi)


# ----------------------------------------------------------------------------------------------- map
def department_map(geo: dict, deps: pd.DataFrame, name: str = "map_france", height: int = 520) -> None:
    d = deps.set_index("dep")
    feats, rings = [], []
    for f in geo["features"]:
        p = dict(f["properties"])
        if p["code"] in d.index:
            row = d.loc[p["code"]]
            zone = "Paris" if p["code"] == "75" else row.zone
            if row.on_map:
                p["fill"] = response_colour(row.response) + [235]
                p["line1"] = f"{num(row.response)} kWh/m² (95% CI {ci(row.ci_lo, row.ci_hi)})"
                if row.ci_lo <= 0 <= row.ci_hi:
                    p["line1"] += ", interval includes 0"
                    rings.append({"lon": p["lon"], "lat": p["lat"]})
            else:
                p["fill"] = FEW + [235]
                p["line1"] = "fewer than 100 buildings: no estimate of its own"
            p["line2"] = f"{zone} · {int(row.n_panel):,} buildings"
        else:
            p["fill"] = OUT + [235]
            p["line1"], p["line2"] = "not in the study (too few metered addresses matched a DPE)", ""
        feats.append({**f, "properties": p})
    layers = [pdk.Layer("GeoJsonLayer", {"type": "FeatureCollection", "features": feats}, id="departments",
                        get_fill_color="properties.fill", get_line_color=[150, 150, 150], line_width_min_pixels=0.6,
                        stroked=True, filled=True, pickable=True),
              pdk.Layer("ScatterplotLayer", pd.DataFrame(rings), id="uncertain", get_position=["lon", "lat"],
                        get_radius=9000, radius_min_pixels=4, radius_max_pixels=7, filled=False, stroked=True,
                        get_line_color=[17, 17, 17], line_width_min_pixels=1.6)]
    view = pdk.ViewState(longitude=2.45, latitude=46.6, zoom=4.75)
    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view, map_style="light",
                             tooltip={"html": "<b>{nom} ({code})</b><br/>{line1}<br/>{line2}",
                                      "style": {"fontSize": "12px"}}),
                    height=height, key=f"{name}_{st.session_state.get(f'reset_{name}', 0)}")
    sw = "".join(f"<span class='sw' style='background:rgb({c[0]},{c[1]},{c[2]})'></span>{t}"
                 for _, t, c in RESPONSE_BINS)
    grey = (f"<span class='sw' style='background:rgb({FEW[0]},{FEW[1]},{FEW[2]})'></span>fewer than 100 buildings"
            f"<span class='sw' style='background:#fff;border:1px solid #999'></span>not in the study"
            f"<span class='sw' style='background:none;border:1.6px solid #111'></span>95% interval includes 0")
    legend, reset = st.columns([6, 1], vertical_alignment="center")
    legend.markdown(f"<div class='legend'><b>Real heating per m² in each department, kWh per normal winter</b><br/>"
                    f"{sw}<br/>{grey}</div>", unsafe_allow_html=True)
    reset.button("Reset view", icon=":material/zoom_out_map:", key=f"reset_btn_{name}", width="stretch",
                 on_click=reset_map, args=(name,), help="Back to the map's starting position and zoom.")


# ----------------------------------------------------------------------------------------------- chart
def label_chart(by_label: pd.DataFrame) -> alt.Chart:
    d = by_label[by_label.group.isin(["Paris", "H1 outside Paris"])].copy()
    d["where"] = d.group.map({"Paris": "Paris", "H1 outside Paris": "North outside Paris"})
    domain = ["Paris", "North outside Paris"]
    colour = alt.Color("where:N", scale=alt.Scale(domain=domain, range=[MEAS, H1_COLOUR]), title=None)
    shape = alt.Shape("where:N", scale=alt.Scale(domain=domain, range=["circle", "square"]), title=None)
    x = alt.X("label:N", title="DPE label", axis=alt.Axis(labelAngle=0, ticks=False))
    off = alt.XOffset("where:N", scale=alt.Scale(domain=domain, paddingOuter=0.6))
    y = alt.Y("coef:Q", title="Real heating (kWh/m²)", scale=alt.Scale(zero=True))
    err = alt.Chart(d).mark_rule(strokeWidth=2).encode(x=x, xOffset=off, y="ci_lo:Q", y2="ci_hi:Q", color=colour)
    pts = alt.Chart(d).mark_point(filled=True, size=90, opacity=1).encode(
        x=x, xOffset=off, y=y, color=colour, shape=shape,
        tooltip=[alt.Tooltip("where:N", title="Where"), alt.Tooltip("label:N", title="Label"),
                 alt.Tooltip("coef:Q", title="kWh/m²", format=".0f"),
                 alt.Tooltip("ci_lo:Q", title="95% CI from", format=".0f"),
                 alt.Tooltip("ci_hi:Q", title="95% CI to", format=".0f"),
                 alt.Tooltip("n_buildings:Q", title="Buildings", format=",")])
    return style((err + pts).properties(height=300))


# ----------------------------------------------------------------------------------------------- table
def zone_table(zones: pd.DataFrame, verdicts: dict) -> pd.DataFrame:
    rows = []
    for z in zones.itertuples():
        v = verdicts[z.group].split(" (")[0]
        rows.append({"Zone": ZONE_NAMES[z.group], "Departments": z.n_departments,
                     "Buildings": f"{z.n_buildings_panel:,}", "Degree days": f"{z.dju_normal:,.0f}",
                     "Real heating (kWh/m²)": f"{num(z.response_per_m2)} ({ci(z.response_ci_lo, z.response_ci_hi)})",
                     "Label adds information?":
                         f"{VERDICT[v]}: {num(z.intensity_realisation, 2)} "
                         f"({ci(z.intensity_ci_lo, z.intensity_ci_hi, 2)})"})
    return pd.DataFrame(rows)


def main() -> None:
    f = load_france()
    fr, chk, py = f["france"], f["checks"], f["paris_years"]
    zt = f["zones"].set_index("group")
    par, h1, h2, h3 = (zt.loc[k] for k in ["Paris", "H1 outside Paris", "H2", "H3"])
    bl = f["by_label"].set_index(["group", "label"])
    h1_pred = bl.loc["H1 outside Paris", "pred_heat_intensity_median"]

    st.title("Beyond Paris")
    st.markdown(
        f"<div class='lede'>Paris is the main result of this study. As a check, I repeated the same model in the "
        f"{fr['n_departments_kept']} departments of mainland France with enough data "
        f"({fr['n_panel_kept']:,} apartment buildings followed from 2018 to 2025), each with its own weather "
        f"station. Outside Paris, Enedis lists only addresses with at least ten homes, so the sample is the large "
        f"electrically heated blocks of each city.</div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("##### In the north, real heating does not follow the label either")
        st.altair_chart(label_chart(f["by_label"]), width="stretch")
        st.markdown(
            f"<div class='muted'>From C to G, the DPE predicts {num(h1_pred.loc['C'])} to "
            f"{num(h1_pred.loc['G'])} kWh/m² of heating in the north outside Paris. Metered heating stays around "
            f"{num(h1.response_per_m2)} kWh/m² in every label, as in Paris ({num(par.response_per_m2)}). Points "
            f"are the part of metered use that rises in cold years, scaled to a normal winter, with 95% "
            f"intervals. Few buildings have labels F and G, hence the wide intervals.</div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("##### Department by department")
        department_map(f["geo"], f["deps"])
        st.markdown(
            f"<div class='muted'>Each department is estimated on its own, so the numbers are noisier than the zone "
            f"averages below. I show an estimate where at least {fr['rule']['min_panel_map']} buildings are "
            f"followed ({fr['n_departments_on_map']} departments). Corsica has no Enedis data.</div>",
            unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("##### By climate zone")
        st.dataframe(zone_table(f["zones"], fr["test2"]), hide_index=True, width="stretch")
        st.markdown(
            "<div class='muted'>Climate zones of the French building code (RE2020); Paris is shown on its own. "
            "Brackets are 95% intervals. The last column asks whether the label adds information once flat size is "
            "known. The number is the share of the DPE's predicted heating intensity "
            "that shows up in the meters given size: 0 means the label adds nothing, as in Paris. "
            "Degree days: heating degree days in a normal year (average 1991–2020).</div>", unsafe_allow_html=True)

    without = {k: chk[k] for k in ["Paris", "H1 outside Paris"]}
    with st.container(border=True):
        st.markdown("##### What to keep in mind")
        st.markdown(
            f"- **Paris is the headline.** The France results support it in the north and are inconclusive "
            f"elsewhere.\n"
            f"- **The west and south-west (H2) are unexplained.** They are colder than the Mediterranean, yet show "
            f"the weakest response ({num(h2.response_per_m2)} kWh/m², against {num(h3.response_per_m2)}), and "
            f"there the label does carry some information ({num(h2.intensity_realisation, 2)}). Cooling, building "
            f"age, heat pumps and a size trend do not account for it.\n"
            f"- **The level depends on the years used.** Most of the weather contrast comes from two years, the "
            f"mild 2020 and the cold 2021. Without 2020 the Paris estimate is "
            f"{num(without['Paris']['without 2020']['response_per_m2'])} kWh/m², without 2021 it is "
            f"{num(without['Paris']['without 2021']['response_per_m2'])} (north outside Paris: "
            f"{num(without['H1 outside Paris']['without 2020']['response_per_m2'])} and "
            f"{num(without['H1 outside Paris']['without 2021']['response_per_m2'])}). In Paris, label C moves "
            f"from {num(py['all years']['C'])} to {num(py['without 2020']['C'])} or "
            f"{num(py['without 2021']['C'])}, but the labels stay level with each other whichever single year I "
            f"leave out. So compare labels, not zones, and do not read too much into the exact kWh.\n"
            f"- **Eight yearly readings are not enough to rank climate zones.** The checks after the main model "
            f"were not planned in advance, and I report them as such.")


main()
