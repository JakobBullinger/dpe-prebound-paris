"""Check a building: does the DPE's prediction match what Paris electrically heated buildings actually use?

Run from the repository root:  streamlit run app/streamlit_app.py
Reads only data/processed/app_buildings.parquet (written by src/v3/app_data.py), results/app_peer_groups.csv and
results/results.json. No modelling happens here: every per-building number is precomputed by the pipeline.
"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "app_buildings.parquet"
GROUPS = ROOT / "results" / "app_peer_groups.csv"
RESULTS = ROOT / "results" / "results.json"
REPO = "https://github.com/JakobBullinger/dpe-prebound-paris"

PRED, MEAS = "#E69F00", "#0072B2"  # Okabe-Ito orange (DPE prediction) and blue (metered)
RATIO_BINS = [(0.5, "less than half", [0, 114, 178]), (0.8, "0.5–0.8", [86, 180, 233]),
              (1.25, "0.8–1.25 (about as predicted)", [170, 170, 170]), (2.0, "1.25–2", [230, 159, 0]),
              (float("inf"), "more than double", [213, 94, 0])]
LABEL_ORDER = ["A–B", "C", "D", "E", "F", "G"]
SIZE_BANDS = ["under 22 m²", "22–27 m²", "27–34 m²", "34–45 m²", "45 m² and more"]  # as in src/v3/app_data.py

st.set_page_config(page_title="Check a building: DPE vs metered use (Paris)", layout="wide")


@st.cache_data
def load():
    b = pd.read_parquet(DATA)
    g = pd.read_csv(GROUPS)
    r = json.loads(RESULTS.read_text())
    return b, g, {"app": r["app"], "dju": r["avg_robust"]["dju"], "boosting": r.get("boosting", {})}


def kwh(x: float) -> str:
    return "–" if pd.isna(x) else f"{x:,.0f} kWh"


def pct(x: float) -> str:
    return "–" if pd.isna(x) else f"{100 * x:.0f}%"


SMALL_WORDS = {"De", "Du", "Des", "La", "Le", "Les", "Et", "Aux", "Au", "Sur", "En"}


def nice_address(a: str) -> str:
    """'103 RUE DE LA ROQUETTE' -> '103 Rue de la Roquette' (Enedis addresses are upper case)."""
    w = a.title().split(" ")
    return " ".join(x.lower() if i > 1 and x in SMALL_WORDS else x for i, x in enumerate(w)).replace("D'", "d'")


def postcode(arr: int) -> str:
    return f"750{int(arr):02d}"


def ratio_colour(x: float) -> list[int]:
    for hi, _, c in RATIO_BINS:
        if x < hi:
            return c
    return RATIO_BINS[-1][2]


def paris_map(points: pd.DataFrame, focus: pd.DataFrame | None = None, zoom: float = 11.3):
    pts = points[["lon", "lat", "adresse", "arrondissement", "label", "ratio"]].copy()
    pts["colour"] = pts.ratio.map(ratio_colour)
    pts["ratio_txt"] = pts.ratio.map(lambda x: f"{x:.2f}")
    layers = [pdk.Layer("ScatterplotLayer", pts, get_position=["lon", "lat"], get_fill_color="colour",
                        get_radius=22, radius_min_pixels=2, opacity=0.75, pickable=True)]
    if focus is not None:
        layers.append(pdk.Layer("ScatterplotLayer", focus[["lon", "lat"]], get_position=["lon", "lat"],
                                get_fill_color=[0, 0, 0, 0], get_line_color=[0, 0, 0], stroked=True,
                                line_width_min_pixels=3, get_radius=60, radius_min_pixels=9))
        view = pdk.ViewState(longitude=float(focus.lon.iloc[0]), latitude=float(focus.lat.iloc[0]), zoom=14.5)
    else:
        view = pdk.ViewState(longitude=float(pts.lon.median()), latitude=float(pts.lat.median()), zoom=zoom)
    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view, map_style="light",
                             tooltip={"text": "{adresse} ({arrondissement}e)\nlabel {label}\n"
                                              "metered / predicted {ratio_txt}"}), height=430)
    st.caption("Colour: metered ÷ DPE-predicted electricity per home (2024). "
               + " · ".join(f"{name}" for _, name, _ in RATIO_BINS) + " (dark blue → vermillion).")


def use_chart(rows: pd.DataFrame) -> alt.Chart:
    """rows: row (axis label), what (DPE prediction / metered), value, lo, hi (middle 50%, optional)."""
    y = alt.Y("row:N", title=None, sort=list(rows.row), axis=alt.Axis(labelLimit=320))
    bars = alt.Chart(rows).mark_bar(size=20).encode(
        y=y, x=alt.X("value:Q", title="Electricity per home and year (kWh)"),
        color=alt.Color("what:N", title=None, scale=alt.Scale(domain=["DPE prediction", "Metered (Enedis 2024)"],
                                                              range=[PRED, MEAS]), legend=alt.Legend(orient="bottom")),
        tooltip=["row", alt.Tooltip("value:Q", format=",.0f")])
    err = alt.Chart(rows.dropna(subset=["lo"])).mark_rule(color="black", strokeWidth=2).encode(y=y, x="lo:Q", x2="hi:Q")
    return (bars + err).properties(height=36 * len(rows))


def heating_chart(pred: float, pred_lo: float, pred_hi: float, g: float, g_lo: float, g_hi: float) -> alt.Chart:
    d = pd.DataFrame({"what": ["DPE prediction", "Estimated real heating"], "value": [pred, g],
                      "lo": [pred_lo, g_lo], "hi": [pred_hi, g_hi], "colour": [PRED, MEAS]})
    y = alt.Y("what:N", title=None, sort=list(d.what), axis=alt.Axis(labelLimit=320))
    bars = alt.Chart(d).mark_bar(size=24).encode(
        y=y, x=alt.X("value:Q", title="Heating per m² and year (kWh/m², normal winter)"),
        color=alt.Color("colour:N", scale=None), tooltip=["what", alt.Tooltip("value:Q", format=".0f")])
    err = alt.Chart(d).mark_rule(color="black", strokeWidth=2).encode(y=y, x="lo:Q", x2="hi:Q")
    return (bars + err).properties(height=90)


def label_chart(groups: pd.DataFrame, size_band: str, highlight: str | None) -> alt.Chart:
    d = groups[(groups.level == "label × size") & (groups.size_band == size_band)].copy()
    d = d.melt(id_vars=["label_group", "n", "meas_q25", "meas_q75"], value_vars=["pred_median", "meas_median"],
               var_name="what", value_name="value")
    d["what"] = d.what.map({"pred_median": "DPE prediction", "meas_median": "Metered (Enedis 2024)"})
    d.loc[d.what == "DPE prediction", ["meas_q25", "meas_q75"]] = None
    d["this"] = d.label_group == highlight
    x = alt.X("label_group:N", title="DPE label", sort=LABEL_ORDER, axis=alt.Axis(labelAngle=0))
    colour = alt.Color("what:N", title=None, scale=alt.Scale(domain=["DPE prediction", "Metered (Enedis 2024)"],
                                                             range=[PRED, MEAS]), legend=alt.Legend(orient="bottom"))
    pts = alt.Chart(d).mark_point(filled=True).encode(
        x=x, y=alt.Y("value:Q", title="kWh per home and year"), color=colour,
        size=alt.condition("datum.this", alt.value(160), alt.value(60)),
        tooltip=["label_group", "what", alt.Tooltip("value:Q", format=",.0f"), "n"])
    iqr = alt.Chart(d.dropna(subset=["meas_q25"])).mark_rule(color=MEAS).encode(x=x, y="meas_q25:Q", y2="meas_q75:Q")
    line = alt.Chart(d).mark_line(strokeWidth=1).encode(x=x, y="value:Q", color=colour)
    return (line + iqr + pts).properties(height=260)


def years_chart(row: pd.Series, dju: dict) -> alt.Chart | None:
    d = pd.DataFrame({"year": list(range(2018, 2026)),
                      "kwh": [row.get(f"kwh_{y}") for y in range(2018, 2026)],
                      "dju": [dju.get(str(y)) for y in range(2018, 2026)]}).dropna(subset=["kwh"])
    if len(d) < 2:
        return None
    base = alt.Chart(d).encode(x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0)))
    return (base.mark_line(color=MEAS) + base.mark_point(color=MEAS, filled=True).encode(
        tooltip=["year", alt.Tooltip("kwh:Q", title="kWh/home", format=",.0f"),
                 alt.Tooltip("dju:Q", title="heating degree days", format=",.0f")])).encode(
        y=alt.Y("kwh:Q", title="Metered kWh per home", scale=alt.Scale(zero=False))).properties(height=200)


def building_view(row: pd.Series, groups: pd.DataFrame, info: dict) -> None:
    app = info["app"]
    g, (g_lo, g_hi), sd = app["gamma_kwh_m2"], app["gamma_ci"], app["hetero_signal_sd"]
    st.subheader(f"{nice_address(row.adresse)}, {postcode(row.arrondissement)} Paris")
    st.caption(f"IRIS {row.nom_iris} · built {row.period_group} · {row.n_homes} homes, {row.n_dpe_elec} flat DPEs "
               f"({pct(row.coverage)} of homes)")

    c = st.columns(4)
    c[0].metric("DPE label (median of the flats)", row.label)
    c[1].metric("Median flat surface", f"{row.surface_m2:.0f} m²")
    c[2].metric("DPE-predicted electricity / home", kwh(row.pred_kwh))
    c[3].metric("Metered electricity / home (2024)", kwh(row.meas_kwh),
                delta=f"{100 * (row.ratio - 1):+.0f}% vs DPE", delta_color="off")

    st.markdown("#### 1 · Predicted vs measured use")
    peers = f"Similar buildings (n = {int(row.peer_n)})"
    rows = pd.DataFrame([
        ("This building: DPE prediction", "DPE prediction", row.pred_kwh, None, None),
        ("This building: metered", "Metered (Enedis 2024)", row.meas_kwh, None, None),
        (f"{peers}: DPE prediction", "DPE prediction", row.peer_pred_median, None, None),
        (f"{peers}: metered", "Metered (Enedis 2024)", row.peer_meas_median, row.peer_meas_q25, row.peer_meas_q75)],
        columns=["row", "what", "value", "lo", "hi"])
    st.altair_chart(use_chart(rows), width="stretch", height=230)
    st.caption(f"Similar buildings = same {row.peer_level} ({row.peer_group}), all of Paris, this building included; "
               f"bars are medians, the black line is the middle 50% of metered use "
               f"({kwh(row.peer_meas_q25)} to {kwh(row.peer_meas_q75)}). Typical metered ÷ predicted in this group: "
               f"{row.peer_ratio_median:.2f}. Enedis meters all electricity of the address (heating, hot water, "
               f"appliances, cooking); the DPE predicts heating, hot water, lighting, auxiliaries and cooling.")

    st.markdown("#### 2 · How much of the DPE's predicted heating happens?")
    left, right = st.columns([3, 2])
    i, se = row.heat_int, row.heat_int_se
    with left:
        if pd.notna(i):
            st.altair_chart(heating_chart(i, i - 1.96 * se, i + 1.96 * se, g, g_lo, g_hi), width="stretch",
                            height=150)
    with right:
        if pd.notna(row.realisation):
            st.metric("Estimated realisation of predicted heating", pct(row.realisation),
                      help="Estimated real heating per m² ÷ the DPE's predicted heating per m².")
            st.markdown(f"95% interval **{pct(row.realisation_lo)} – {pct(row.realisation_hi)}** · "
                        f"DPE: {i:.0f} kWh/m² ({kwh(row.pred_heat_home)} per home) · "
                        f"estimate: {g:.0f} kWh/m² ({kwh(row.real_heat_home)} per home)")
    st.caption(f"Across Paris, metered use responds to cold winters by about {g:.0f} kWh/m² per normal winter "
               f"[{g_lo:.0f}, {g_hi:.0f}] **in every label**, whatever heating the DPE predicts (R1b). The estimate "
               f"applies that to this building; the interval combines the uncertainty of that average with the "
               f"sampling error of the building's {int(row.n_flats)} flat DPEs. It is the expectation for a "
               f"*typical* building like this one: real buildings scatter around it (SD ≈ {sd:.0f} kWh/m²), and "
               f"nothing we observe, including the DPE, predicts which way (H).")

    st.markdown("#### 3 · Flats of this size across labels")
    left, right = st.columns([3, 2])
    with left:
        st.altair_chart(label_chart(groups, row.size_band, row.label_group), width="stretch")
    with right:
        st.markdown(f"Buildings with a median flat of **{row.size_band}**, all of Paris. The DPE prediction rises "
                    f"steeply from C to G; metered use barely moves. Larger dot: this building's label. "
                    f"Vertical line: middle 50% of metered use.")
        yc = years_chart(row, info["dju"])
        if yc is not None:
            st.markdown("**This building, 2018–2025**")
            st.altair_chart(yc, width="stretch")
            st.caption("2022–25 lower in most buildings (energy crisis; cause not identified, see the v2 snapshot).")


def group_view(sel: pd.DataFrame, grp: pd.Series, info: dict) -> None:
    g_lo, g_hi = info["app"]["gamma_ci"]
    st.subheader(f"{grp.group_id.replace(' | ', ' · ')}")
    st.caption(f"{int(grp.n)} buildings in Paris at level {grp.level}; {len(sel)} in the selection shown on the map.")
    c = st.columns(4)
    c[0].metric("DPE-predicted / home (median)", kwh(grp.pred_median))
    c[1].metric("Metered / home 2024 (median)", kwh(grp.meas_median))
    c[2].metric("Metered ÷ predicted (median)", f"{grp.ratio_median:.2f}")
    c[3].metric("Estimated realisation of heating", pct(grp.realisation),
                help=f"Real heating (~{info['app']['gamma_kwh_m2']:.0f} kWh/m²) ÷ the group's median "
                     f"DPE heating per m² ({grp.heat_int_median:.0f} kWh/m²).")
    st.caption(f"Metered middle 50%: {kwh(grp.meas_q25)} to {kwh(grp.meas_q75)}. Realisation 95% interval "
               f"{pct(grp.realisation_lo)} – {pct(grp.realisation_hi)} (uncertainty of the {g_lo:.0f}–{g_hi:.0f} "
               f"kWh/m² average only; single buildings vary much more).")


def main() -> None:
    if not DATA.exists():
        st.error("data/processed/app_buildings.parquet is missing. Run the pipeline (`python -m src.run_all`) or "
                 "just `python -m src.v3.app_data` after it.")
        st.stop()
    b, groups, info = load()
    b["name"] = b.adresse.map(nice_address) + ", " + b.arrondissement.map(postcode)

    st.title("Check a building")
    st.markdown("Electrically heated Paris apartment buildings: the official energy label (**DPE**) next to "
                "**metered** electricity (Enedis). From the AML project "
                f"[*Do French energy labels predict real consumption?*]({REPO}).")

    with st.sidebar:
        mode = st.radio("Look up", ["An address", "Arrondissement + building type"])
        arrs = sorted(b.arrondissement.unique())
        if mode == "An address":
            q = st.query_params.get("b")
            default = int(b.index[b.key == q][0]) if q in set(b.key) else None
            arr = st.selectbox("Arrondissement", ["All"] + arrs,
                               index=0 if default is None else 1 + arrs.index(b.arrondissement[default]),
                               format_func=lambda a: a if a == "All" else f"{a}e ({postcode(a)})")
            pool = b if arr == "All" else b[b.arrondissement == arr]
            pool = pool.sort_values("name")
            opts = list(pool.index)
            pick = st.selectbox("Address (type to search)", opts, format_func=lambda i: b.name[i],
                                index=opts.index(default) if default in opts else None,
                                placeholder="e.g. 103 Rue Saint Denis")
            if pick is not None:
                st.query_params["b"] = b.key[pick]
        else:
            arr = st.selectbox("Arrondissement", ["All"] + arrs,
                               format_func=lambda a: a if a == "All" else f"{a}e ({postcode(a)})")
            lab = st.selectbox("DPE label", LABEL_ORDER, index=2)
            per = st.selectbox("Construction period", ["before 1948", "1948–1974", "1975–1988", "1989–2005",
                                                       "2006 and later"])
            size = st.selectbox("Median flat size", SIZE_BANDS, index=2)
        st.divider()
        st.caption(f"{len(b):,} buildings, 2024. Sources: ADEME DPE (since July 2021), Enedis annual consumption "
                   "per address, Météo-France. Not an official assessment of any building.")

    if mode == "An address":
        if pick is None:
            st.info("Pick an address in the sidebar (only the ~10,600 buildings in the study sample: electrically "
                    "heated, at least 3 flat DPEs).")
            paris_map(b if arr == "All" else b[b.arrondissement == arr], zoom=11.3 if arr == "All" else 13)
            return
        row = b.loc[pick]
        building_view(row, groups, info)
        st.markdown("#### 4 · Map")
        paris_map(b[b.arrondissement == row.arrondissement], focus=b.loc[[pick]])
    else:
        lg, pg, sb = lab, per, size
        cand = [("label × period × size", f"{lg} | {pg} | {sb}"), ("label × size", f"{lg} | {sb}"),
                ("label", lg)]
        gi = groups.set_index("group_id")
        level, gid = next((lv, k) for lv, k in cand if k in gi.index and (gi.n[k] >= info["app"]["min_peers"]
                                                                          or lv == "label"))
        if level != "label × period × size":
            st.warning(f"Fewer than {info['app']['min_peers']} buildings for {lg} · {pg} · {sb}; "
                       f"showing the wider group {gid.replace(' | ', ' · ')}.")
        grp = gi.loc[gid].copy()
        grp["group_id"] = gid
        mask = b.label_group == lg
        if level != "label":
            mask &= b.size_band == sb
        if level == "label × period × size":
            mask &= b.period_group == pg
        if arr != "All":
            mask &= b.arrondissement == arr
        sel = b[mask]
        group_view(sel, grp, info)
        st.markdown("#### Flats of this size across labels")
        st.altair_chart(label_chart(groups, sb, lg), width="stretch")
        st.markdown("#### Map")
        if len(sel):
            paris_map(sel, zoom=11.3 if arr == "All" else 13.5)
            st.dataframe(sel[["name", "label", "period", "surface_m2", "n_homes", "pred_kwh", "meas_kwh", "ratio"]]
                         .rename(columns={"name": "address", "surface_m2": "median flat m²",
                                          "pred_kwh": "DPE kWh/home", "meas_kwh": "metered kWh/home"})
                         .sort_values("address"), hide_index=True, width="stretch")
        else:
            st.info("No building of this type in the selected arrondissement.")

    st.divider()
    st.caption("Method and all numbers: docs/snapshots/v3_paris.md in the repository. Every number shown is "
               "precomputed by src/v3/app_data.py from the pipeline outputs.")


main()
