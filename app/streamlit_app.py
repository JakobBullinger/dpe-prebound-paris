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

st.set_page_config(page_title="Check a building: DPE vs metered use (Paris)", page_icon="🏢", layout="wide")
st.markdown("""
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
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------------------------- data
@st.cache_data
def load():
    b = pd.read_parquet(DATA)
    g = pd.read_csv(GROUPS)
    r = json.loads(RESULTS.read_text())
    b["name"] = b.adresse.map(nice_address) + ", " + b.arrondissement.map(postcode)
    return b, g, {"app": r["app"], "dju": r["avg_robust"]["dju"]}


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
            .configure_legend(labelFontSize=12, symbolType="square", orient="bottom", title=None))


# ----------------------------------------------------------------------------------------------- charts
def ratio_colour(x: float) -> list[int]:
    for hi, _, c in RATIO_BINS:
        if x < hi:
            return c
    return RATIO_BINS[-1][2]


# ----------------------------------------------------------------------------------------------- navigation
def go(**nav) -> None:
    """Request a jump (b=<key>, home=True or group=(label, period, size)); applied by apply_nav() before any widget
    is drawn on the next run. Widget values can only be changed before the widget exists, hence the indirection."""
    st.session_state["nav"] = nav


def go_now(**nav) -> None:
    """Same as go(), from the middle of a run (map or table click): rerun at once."""
    go(**nav)
    st.rerun()


def apply_nav() -> None:
    st.session_state.setdefault("mode", "Address")
    for k, v in {"g_arr": "All", "g_lab": "C", "g_per": PERIODS[0], "g_size": SIZE_BANDS[2], "nav_n": 0}.items():
        st.session_state.setdefault(k, v)
    nav = st.session_state.pop("nav", None)
    if not nav:
        return
    st.session_state["nav_n"] += 1  # new keys for the clickable map/table, so an old selection cannot fire again
    st.session_state["scroll_top"] = True
    if "b" in nav:
        st.query_params["b"] = nav["b"]
        st.session_state["mode"] = "Address"
        return
    if "b" in st.query_params:
        del st.query_params["b"]
    if "group" in nav:
        lab, per, size = nav["group"]
        st.session_state.update(mode="Building type", g_arr="All", g_lab=lab, g_per=per, g_size=size)
    else:
        st.session_state["mode"] = "Address"


def paris_map(points: pd.DataFrame, focus: pd.DataFrame | None = None, zoom: float = 11.3, height: int = 440,
              name: str = "map", current: str | None = None):
    """Clickable map: clicking a dot opens that building."""
    pts = points[["key", "lon", "lat", "name", "label", "ratio"]].copy()
    pts["colour"] = pts.ratio.map(ratio_colour)
    pts["ratio_txt"] = pts.ratio.map(lambda x: f"{x:.2f}")
    layers = [pdk.Layer("ScatterplotLayer", pts, id="buildings", get_position=["lon", "lat"], get_fill_color="colour",
                        get_radius=20, radius_min_pixels=2.5, radius_max_pixels=9, opacity=0.8, pickable=True,
                        stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=0.5)]
    if focus is not None:
        layers.append(pdk.Layer("ScatterplotLayer", focus[["lon", "lat"]], id="focus", get_position=["lon", "lat"],
                                get_fill_color=[0, 0, 0, 0], get_line_color=[17, 17, 17], stroked=True,
                                line_width_min_pixels=3, get_radius=45, radius_min_pixels=11))
        view = pdk.ViewState(longitude=float(focus.lon.iloc[0]), latitude=float(focus.lat.iloc[0]), zoom=15)
    else:
        view = pdk.ViewState(longitude=float(pts.lon.median()), latitude=float(pts.lat.median()), zoom=zoom)
    ev = st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view, map_style="light",
                                  tooltip={"html": "<b>{name}</b><br/>label {label} · metered ÷ predicted {ratio_txt}"
                                                   "<br/><i>click to open</i>", "style": {"fontSize": "12px"}}),
                         height=height, on_select="rerun", selection_mode="single-object",
                         key=f"{name}_{st.session_state['nav_n']}")
    picked = ((ev.selection or {}).get("objects") or {}).get("buildings") or []
    if picked and picked[0].get("key") != current:
        go_now(b=picked[0]["key"])
    sw = "".join(f"<span class='sw' style='background:rgb({c[0]},{c[1]},{c[2]})'></span>{name}"
                 for _, name, c in RATIO_BINS)
    st.markdown(f"<div class='legend'><b>Metered ÷ DPE-predicted electricity per home, 2024</b> · click a dot to open the building<br/>{sw}</div>",
                unsafe_allow_html=True)


def use_chart(rows: pd.DataFrame) -> alt.Chart:
    """rows: row (axis label), what (DPE prediction / metered), value, lo, hi (middle 50%, optional)."""
    rows = rows.assign(text_x=rows[["value", "hi"]].max(axis=1))
    y = alt.Y("row:N", title=None, sort=list(rows.row), axis=alt.Axis(labelLimit=320, ticks=False, domain=False))
    bars = alt.Chart(rows).mark_bar(size=22, cornerRadiusEnd=3).encode(
        y=y, x=alt.X("value:Q", title="Electricity per home and year (kWh)"),
        color=alt.Color("what:N", scale=alt.Scale(domain=[PRED_NAME, MEAS_NAME], range=[PRED, MEAS])),
        tooltip=["row", alt.Tooltip("value:Q", format=",.0f")])
    err = alt.Chart(rows.dropna(subset=["lo"])).mark_rule(color="#222", strokeWidth=2).encode(y=y, x="lo:Q", x2="hi:Q")
    txt = alt.Chart(rows).mark_text(align="left", dx=6, fontSize=12, color="#333").encode(
        y=y, x="text_x:Q", text=alt.Text("value:Q", format=",.0f"))
    return style((bars + err + txt).properties(height=38 * len(rows)))


def heating_chart(pred: float, pred_lo: float, pred_hi: float, g: float, g_lo: float, g_hi: float) -> alt.Chart:
    d = pd.DataFrame({"what": ["DPE prediction", "Estimated real heating"], "value": [pred, g],
                      "lo": [pred_lo, g_lo], "hi": [pred_hi, g_hi], "colour": [PRED, MEAS]})
    y = alt.Y("what:N", title=None, sort=list(d.what), axis=alt.Axis(labelLimit=320, ticks=False, domain=False))
    bars = alt.Chart(d).mark_bar(size=26, cornerRadiusEnd=3).encode(
        y=y, x=alt.X("value:Q", title="Heating, kWh per m² and year (normal winter)"),
        color=alt.Color("colour:N", scale=None), tooltip=["what", alt.Tooltip("value:Q", format=".0f")])
    err = alt.Chart(d).mark_rule(color="#222", strokeWidth=2).encode(y=y, x="lo:Q", x2="hi:Q")
    txt = alt.Chart(d).mark_text(align="left", dx=6, fontSize=12, color="#333").encode(
        y=y, x="hi:Q", text=alt.Text("value:Q", format=".0f"))
    return style((bars + err + txt).properties(height=100))


def label_chart(groups: pd.DataFrame, size_band: str, highlight: str | None) -> alt.Chart:
    d = groups[(groups.level == "label × size") & (groups.size_band == size_band)].copy()
    d = d.melt(id_vars=["label_group", "n", "meas_q25", "meas_q75"], value_vars=["pred_median", "meas_median"],
               var_name="what", value_name="value")
    d["what"] = d.what.map({"pred_median": PRED_NAME, "meas_median": MEAS_NAME})
    d.loc[d.what == PRED_NAME, ["meas_q25", "meas_q75"]] = None
    d["this"] = d.label_group == highlight
    x = alt.X("label_group:N", title="DPE label", sort=LABEL_ORDER, axis=alt.Axis(labelAngle=0, ticks=False))
    colour = alt.Color("what:N", scale=alt.Scale(domain=[PRED_NAME, MEAS_NAME], range=[PRED, MEAS]))
    pts = alt.Chart(d).mark_point(filled=True, opacity=1).encode(
        x=x, y=alt.Y("value:Q", title="kWh per home and year"), color=colour,
        size=alt.condition("datum.this", alt.value(220), alt.value(70)),
        stroke=alt.condition("datum.this", alt.value("#111"), alt.value(None)),
        tooltip=[alt.Tooltip("label_group", title="label"), "what", alt.Tooltip("value:Q", format=",.0f"),
                 alt.Tooltip("n", title="buildings")])
    iqr = alt.Chart(d.dropna(subset=["meas_q25"])).mark_rule(color=MEAS, strokeWidth=2, opacity=0.5).encode(
        x=x, y="meas_q25:Q", y2="meas_q75:Q")
    line = alt.Chart(d).mark_line(strokeWidth=1.5).encode(x=x, y="value:Q", color=colour)
    return style((line + iqr + pts).properties(height=270))


def years_chart(row: pd.Series, dju: dict) -> alt.Chart | None:
    d = pd.DataFrame({"year": list(range(2018, 2026)),
                      "kwh": [row.get(f"kwh_{y}") for y in range(2018, 2026)],
                      "dju": [dju.get(str(y)) for y in range(2018, 2026)]}).dropna(subset=["kwh"])
    if len(d) < 2:
        return None
    base = alt.Chart(d).encode(x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0, ticks=False)))
    y = alt.Y("kwh:Q", title="Metered kWh per home", scale=alt.Scale(zero=False))
    return style((base.mark_line(color=MEAS, strokeWidth=2).encode(y=y)
                  + base.mark_point(color=MEAS, filled=True, size=50, opacity=1).encode(
                      y=y, tooltip=["year", alt.Tooltip("kwh:Q", title="kWh/home", format=",.0f"),
                                    alt.Tooltip("dju:Q", title="heating degree days", format=",.0f")]))
                 .properties(height=270))


# ----------------------------------------------------------------------------------------------- views
def building_view(row: pd.Series, groups: pd.DataFrame, info: dict) -> None:
    app = info["app"]
    g, (g_lo, g_hi), sd = app["gamma_kwh_m2"], app["gamma_ci"], app["hetero_signal_sd"]

    nav = st.columns([1, 1.6, 4])
    nav[0].button("← Back to the map", type="tertiary", on_click=go, kwargs={"home": True})
    nav[1].button(f"All similar buildings ({int(row.peer_n)}) →", type="tertiary", on_click=go,
                  kwargs={"group": (row.label_group, row.period_group, row.size_band)},
                  help="Open the building-type view for this label, construction period and flat size.")

    chips = [f"{int(row.arrondissement)}e arrondissement", f"IRIS {row.nom_iris}", f"built {row.period_group}",
             f"{row.n_homes} homes", f"{row.n_dpe_elec} flat DPEs ({pct(row.coverage)} of homes)"]
    st.markdown(f"<div class='bhead'>{dpe_badge(row.label)}<div><div class='baddr'>{nice_address(row.adresse)}, "
                f"{postcode(row.arrondissement)} Paris</div>"
                + "".join(f"<span class='chip'>{c}</span>" for c in chips) + "</div></div>", unsafe_allow_html=True)

    gap = abs(row.ratio - row.peer_ratio_median)
    peer_txt = ("typical for similar buildings" if gap < 0.1 else
                "less than most similar buildings" if row.ratio < row.peer_ratio_median else
                "more than most similar buildings")
    heat_txt = (f"Of the heating its DPE predicts ({row.heat_int:.0f} kWh/m²), an estimated "
                f"<b>{pct(row.realisation)}</b> actually happens (95% interval {pct(row.realisation_lo)}–"
                f"{pct(row.realisation_hi)})." if pd.notna(row.realisation) else "")
    st.markdown(f"<div class='verdict'>Its homes use <b>{vs_dpe(row.ratio)}</b> electricity than the DPE predicts, "
                f"{peer_txt} (they use {vs_dpe(row.peer_ratio_median)}). {heat_txt}</div>", unsafe_allow_html=True)

    c = st.columns(4)
    c[0].metric("Median flat surface", f"{row.surface_m2:.0f} m²", border=True)
    c[1].metric("DPE-predicted electricity / home", kwh(row.pred_kwh), border=True)
    c[2].metric("Metered electricity / home, 2024", kwh(row.meas_kwh), border=True,
                delta=f"{100 * (row.ratio - 1):+.0f}% vs DPE", delta_color="off")
    c[3].metric("Similar buildings, metered", kwh(row.peer_meas_median), border=True,
                delta=f"{100 * (row.peer_ratio_median - 1):+.0f}% vs DPE", delta_color="off",
                help="Median of the similar buildings (see below).")

    with st.container(border=True):
        st.markdown("##### Predicted vs measured use")
        peers = f"Similar buildings (n = {int(row.peer_n)})"
        rows = pd.DataFrame([
            ("This building: DPE prediction", PRED_NAME, row.pred_kwh, None, None),
            ("This building: metered", MEAS_NAME, row.meas_kwh, None, None),
            (f"{peers}: DPE prediction", PRED_NAME, row.peer_pred_median, None, None),
            (f"{peers}: metered", MEAS_NAME, row.peer_meas_median, row.peer_meas_q25, row.peer_meas_q75)],
            columns=["row", "what", "value", "lo", "hi"])
        st.altair_chart(use_chart(rows), width="stretch", height=240)
        with st.expander("What are “similar buildings”?"):
            st.markdown(f"Same **{row.peer_level}** ({row.peer_group.replace(' | ', ' · ')}), all of Paris, this "
                        f"building included. Bars are medians; the black line is the middle 50% of metered use "
                        f"({kwh(row.peer_meas_q25)} to {kwh(row.peer_meas_q75)}). Enedis meters all electricity "
                        f"of the address (heating, hot water, appliances, cooking); the DPE predicts heating, hot "
                        f"water, lighting, auxiliaries and cooling.")

    with st.container(border=True):
        st.markdown("##### How much of the DPE's predicted heating happens?")
        left, right = st.columns([3, 1.3], vertical_alignment="center")
        i, se = row.heat_int, row.heat_int_se
        with left:
            if pd.notna(i):
                st.altair_chart(heating_chart(i, i - 1.96 * se, i + 1.96 * se, g, g_lo, g_hi), width="stretch",
                                height=160)
        with right:
            if pd.notna(row.realisation):
                st.metric("Estimated realisation", pct(row.realisation),
                          help="Estimated real heating per m² ÷ the DPE's predicted heating per m².")
                st.markdown(f"<div class='muted'>95% interval {pct(row.realisation_lo)}–{pct(row.realisation_hi)}"
                            f"<br/>≈ {kwh(row.real_heat_home)} of {kwh(row.pred_heat_home)} per home</div>",
                            unsafe_allow_html=True)
        with st.expander("How is this computed?"):
            st.markdown(f"Across Paris, metered use responds to cold winters by about **{g:.0f} kWh/m²** per "
                        f"normal winter [{g_lo:.0f}, {g_hi:.0f}] **in every label**, whatever heating the DPE "
                        f"predicts. The estimate applies that to this building and divides by its DPE-predicted "
                        f"heating per m². The interval combines the uncertainty of that average with the sampling "
                        f"error of the building's {int(row.n_flats)} flat DPEs. It is the expectation for a "
                        f"*typical* building like this one: real buildings scatter around it (SD ≈ {sd:.0f} kWh/m²), "
                        f"and nothing we observe, including the DPE, predicts which way.")

    left, right = st.columns(2)
    with left, st.container(border=True, height="stretch"):
        st.markdown(f"##### Flats of {row.size_band} across labels")
        st.altair_chart(label_chart(groups, row.size_band, row.label_group), width="stretch")
        st.markdown("<div class='muted'>The DPE prediction rises steeply from C to G; metered use barely moves. "
                    "Outlined dot: this building's label. Vertical line: middle 50% of metered use.</div>",
                    unsafe_allow_html=True)
    with right, st.container(border=True, height="stretch"):
        st.markdown("##### This building, 2018–2025")
        yc = years_chart(row, info["dju"])
        if yc is not None:
            st.altair_chart(yc, width="stretch")
            st.markdown("<div class='muted'>Use fell in 2022–25 in most buildings (energy crisis; cause not "
                        "identified). Hover a point for the year's heating degree days.</div>",
                        unsafe_allow_html=True)
        else:
            st.markdown("<div class='muted'>Too few valid years in the Enedis series.</div>", unsafe_allow_html=True)


def group_view(sel: pd.DataFrame, grp: pd.Series, info: dict) -> None:
    g_lo, g_hi = info["app"]["gamma_ci"]
    lab = grp.group_id.split(" | ")[0]
    parts = grp.group_id.split(" | ")[1:]
    st.markdown(f"<div class='bhead'>{dpe_badge(lab)}<div><div class='baddr'>Label {lab}"
                + (f" · {' · '.join(parts)}" if parts else "") + "</div>"
                f"<span class='chip'>{int(grp.n)} buildings in Paris</span>"
                f"<span class='chip'>{len(sel)} in this selection</span></div></div>", unsafe_allow_html=True)
    st.markdown(f"<div class='verdict'>Buildings like these use <b>{vs_dpe(grp.ratio_median)}</b> electricity than "
                f"their DPE predicts (median). Of the predicted heating, an estimated <b>{pct(grp.realisation)}</b> "
                f"happens ({pct(grp.realisation_lo)}–{pct(grp.realisation_hi)}).</div>", unsafe_allow_html=True)
    c = st.columns(4)
    c[0].metric("DPE-predicted / home (median)", kwh(grp.pred_median), border=True)
    c[1].metric("Metered / home 2024 (median)", kwh(grp.meas_median), border=True)
    c[2].metric("Metered ÷ predicted (median)", f"{grp.ratio_median:.2f}", border=True)
    c[3].metric("Heating realised (est.)", pct(grp.realisation), border=True,
                help=f"Real heating (~{info['app']['gamma_kwh_m2']:.0f} kWh/m²) ÷ the group's median "
                     f"DPE heating per m² ({grp.heat_int_median:.0f} kWh/m²). The interval reflects the uncertainty "
                     f"of the {g_lo:.0f}–{g_hi:.0f} kWh/m² average only; single buildings vary much more.")
    st.markdown(f"<div class='muted'>Metered middle 50%: {kwh(grp.meas_q25)} to {kwh(grp.meas_q75)} per home."
                f"</div>", unsafe_allow_html=True)


def start_page(b: pd.DataFrame, arr) -> None:
    ex = examples(b)
    with st.container(border=True):
        st.markdown("##### Pick an address in the sidebar, or try a typical building:")
        cols = st.columns(len(ex))
        for col, (lab, key) in zip(cols, ex.items()):
            name = nice_address(b.adresse[b.key == key].iloc[0])
            col.button(f"{lab} · {name}", key=f"ex_{lab}", width="stretch",
                       on_click=go, kwargs={"b": key})
        st.markdown("<div class='muted'>The sample covers ~10,600 electrically heated apartment buildings with at "
                    "least 3 flat DPEs. Each dot on the map is one building.</div>", unsafe_allow_html=True)
    paris_map(b if arr == "All" else b[b.arrondissement == arr], zoom=11.4 if arr == "All" else 13.2, height=520,
              name=f"map_start_{arr}")


def main() -> None:
    if not DATA.exists():
        st.error("data/processed/app_buildings.parquet is missing. Run the pipeline (`python -m src.run_all`) or "
                 "just `python -m src.v3.app_data` after it.")
        st.stop()
    b, groups, info = load()
    apply_nav()
    if st.session_state.pop("scroll_top", False):  # after a jump, start at the top of the new page
        st.html("<script>document.querySelectorAll('[data-testid=\"stMain\"], [data-testid=\"stAppViewContainer\"]')"
                ".forEach(e => e.scrollTo({top: 0})); window.scrollTo({top: 0});</script>",
                unsafe_allow_javascript=True)

    st.title("Check a building")
    st.markdown("<div class='lede'>Electrically heated Paris apartment buildings: the official energy label "
                "(<b>DPE</b>) next to <b>metered</b> electricity (Enedis). In the data, real heating follows floor "
                "area, not the label.</div>", unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### Look up")
        mode = st.segmented_control("Look up", ["Address", "Building type"], key="mode",
                                    label_visibility="collapsed") or "Address"
        arrs = sorted(b.arrondissement.unique())
        fmt = lambda a: "All of Paris" if a == "All" else f"{a}e ({postcode(a)})"  # noqa: E731
        if mode == "Address":
            q = st.query_params.get("b")
            default = int(b.index[b.key == q][0]) if q in set(b.key) else None
            arr = st.selectbox("Arrondissement", ["All"] + arrs, format_func=fmt,
                               index=0 if default is None else 1 + arrs.index(b.arrondissement[default]))
            pool = (b if arr == "All" else b[b.arrondissement == arr]).sort_values("name")
            opts = list(pool.index)
            pick = st.selectbox("Address", opts, format_func=lambda i: b.name[i],
                                index=opts.index(default) if default in opts else None,
                                placeholder="Type a street name…")
            if pick is not None:
                st.query_params["b"] = b.key[pick]
            elif "b" in st.query_params:
                del st.query_params["b"]
        else:
            arr = st.selectbox("Arrondissement", ["All"] + arrs, format_func=fmt, key="g_arr")
            lab = st.selectbox("DPE label", LABEL_ORDER, key="g_lab")
            per = st.selectbox("Construction period", PERIODS, key="g_per")
            size = st.selectbox("Median flat size", SIZE_BANDS, key="g_size")
        st.divider()
        st.markdown(f"<div class='muted'>{len(b):,} buildings, Enedis 2024. Sources: ADEME DPE (since July 2021), "
                    f"Enedis annual consumption per address, Météo-France. From the AML project "
                    f"<a href='{REPO}'>Do French energy labels predict real consumption?</a> "
                    f"Not an official assessment of any building.</div>", unsafe_allow_html=True)

    if mode == "Address":
        if pick is None:
            start_page(b, arr)
            return
        row = b.loc[pick]
        building_view(row, groups, info)
        with st.container(border=True):
            st.markdown(f"##### Map: buildings in the {int(row.arrondissement)}e")
            paris_map(b[b.arrondissement == row.arrondissement], focus=b.loc[[pick]], name=f"map_b_{row.key}",
                      current=row.key)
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
        with st.container(border=True):
            st.markdown(f"##### Flats of {sb} across labels")
            st.altair_chart(label_chart(groups, sb, lg), width="stretch")
        with st.container(border=True):
            st.markdown("##### Buildings of this type" + ("" if arr == "All" else f" in the {arr}e"))
            if len(sel):
                paris_map(sel, zoom=11.4 if arr == "All" else 13.5, name=f"map_g_{gid}_{arr}")
                st.markdown("<div class='muted'>Click a row to open the building.</div>", unsafe_allow_html=True)
                tbl = sel[["key", "name", "label", "period_group", "surface_m2", "n_homes", "pred_kwh", "meas_kwh",
                           "ratio"]].sort_values("name")
                tbl = tbl.assign(pred_kwh=tbl.pred_kwh.round(), meas_kwh=tbl.meas_kwh.round())
                ev = st.dataframe(tbl, hide_index=True, width="stretch", on_select="rerun",
                                  selection_mode="single-row", key=f"tbl_{gid}_{arr}_{st.session_state['nav_n']}",
                             column_config={
                                 "key": None, "name": "Address", "label": "Label", "period_group": "Built",
                                 "surface_m2": st.column_config.NumberColumn("Median flat", format="%.0f m²"),
                                 "n_homes": "Homes",
                                 "pred_kwh": st.column_config.NumberColumn("DPE kWh/home", format="localized"),
                                 "meas_kwh": st.column_config.NumberColumn("Metered kWh/home", format="localized"),
                                 "ratio": st.column_config.NumberColumn("Metered ÷ DPE", format="%.2f")})
                if ev.selection.rows:
                    go_now(b=tbl.key.iloc[ev.selection.rows[0]])
            else:
                st.info("No building of this type in the selected arrondissement.")

    st.markdown(f"<div class='muted' style='margin-top:1.5rem'>Method and all numbers: "
                f"<a href='{REPO}/blob/main/docs/snapshots/v3_paris.md'>docs/snapshots/v3_paris.md</a>. Every "
                f"number shown is precomputed by src/v3/app_data.py from the pipeline outputs.</div>",
                unsafe_allow_html=True)


main()
