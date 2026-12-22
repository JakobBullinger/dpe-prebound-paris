"""Page "Check a building": look up an address (or a building type) and compare the DPE with metered use."""
import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

from app_common import (DATA, LABEL_ORDER, MEAS, MEAS_NAME, PERIODS, PRED, PRED_NAME, RATIO_BINS, REPO, SIZE_BANDS,
                        YEARS, dpe_badge, examples, kwh, load, nice_address, pct, peer_mask, postcode, share, style,
                        vs_dpe)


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
    d = pd.DataFrame({"what": ["DPE prediction (this building)", "Real heating, city-wide rate"], "value": [pred, g],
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


def ratio_hist(ratios: pd.Series, this: float) -> alt.Chart:
    """Distribution of metered/predicted in the peer group (capped at 2 for display), with this building marked."""
    d = pd.DataFrame({"ratio": ratios.clip(upper=2.0)})
    bars = alt.Chart(d).mark_bar(color="#C9D6E3", cornerRadiusEnd=2).encode(
        x=alt.X("ratio:Q", bin=alt.Bin(extent=[0, 2.05], step=0.1),
                title="Metered ÷ DPE-predicted (similar buildings; 2 = 2 or more)"),
        y=alt.Y("count():Q", title="Buildings"), tooltip=[alt.Tooltip("count():Q", title="buildings")])
    marks = pd.DataFrame({"x": [1.0, min(this, 2.0)], "what": ["as predicted", "this building"]})
    rules = alt.Chart(marks).mark_rule(strokeWidth=2).encode(
        x="x:Q", color=alt.Color("what:N", scale=alt.Scale(domain=["this building", "as predicted"],
                                                           range=["#111111", "#999999"]), legend=None),
        strokeDash=alt.condition("datum.what == 'as predicted'", alt.value([4, 3]), alt.value([1, 0])))
    return style((bars + rules).properties(height=170))


def years_chart(row: pd.Series, dju: dict, peer_years: pd.Series | None) -> alt.Chart | None:
    this, peers = "This building", "Similar buildings (median)"
    d = pd.DataFrame({"year": YEARS, "kwh": [row.get(f"kwh_{y}") for y in YEARS], "who": this,
                      "dju": [dju.get(str(y)) for y in YEARS]})
    if d.kwh.notna().sum() < 2:
        return None
    if peer_years is not None:
        d = pd.concat([d, pd.DataFrame({"year": YEARS, "kwh": [peer_years.get(f"kwh_{y}") for y in YEARS],
                                        "who": peers, "dju": [dju.get(str(y)) for y in YEARS]})])
    d = d.dropna(subset=["kwh"])
    colour = alt.Color("who:N", scale=alt.Scale(domain=[this, peers], range=[MEAS, "#9AA5B1"]))
    base = alt.Chart(d).encode(x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0, ticks=False)),
                               y=alt.Y("kwh:Q", title="Metered kWh per home", scale=alt.Scale(zero=False)),
                               color=colour)
    return style((base.mark_line(strokeWidth=2)
                  + base.mark_point(filled=True, size=50, opacity=1).encode(
                      tooltip=["who", "year", alt.Tooltip("kwh:Q", title="kWh/home", format=",.0f"),
                               alt.Tooltip("dju:Q", title="heating degree days", format=",.0f")]))
                 .properties(height=270))


# ----------------------------------------------------------------------------------------------- views
def building_view(row: pd.Series, b: pd.DataFrame, groups: pd.DataFrame, info: dict) -> None:
    app = info["app"]
    g, (g_lo, g_hi), sd = app["gamma_kwh_m2"], app["gamma_ci"], app["hetero_signal_sd"]
    ab = info["about"]

    nav = st.container(horizontal=True, gap="medium")
    nav.button("Back to the map", icon=":material/arrow_back:", on_click=go, kwargs={"home": True})
    nav.button(f"Compare with {int(row.peer_n)} similar buildings", icon=":material/compare_arrows:", on_click=go,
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
    if pd.isna(row.realisation):
        heat_txt = ""
    elif row.realisation <= 1:
        heat_txt = (f"In buildings like this one, an estimated <b>{pct(row.realisation)}</b> of the heating the DPE "
                    f"predicts ({row.heat_int:.0f} kWh/m²) actually happens ({share(row.realisation_lo)}–"
                    f"{share(row.realisation_hi)}); this building's own share can differ.")
    else:  # very low predicted heating (A/B/C, often heat pumps): the city-wide rate is above the prediction
        heat_txt = (f"The DPE predicts very little heating here ({row.heat_int:.0f} kWh/m²); in buildings like this "
                    f"one, real heating is an estimated <b>{row.realisation:.1f} times</b> that "
                    f"({share(row.realisation_lo)}–{share(row.realisation_hi)}); this building's own can differ.")
    st.markdown(f"<div class='verdict'>Its homes use <b>{vs_dpe(row.ratio)}</b> electricity than the DPE predicts, "
                f"{peer_txt} (they use {vs_dpe(row.peer_ratio_median)}). {heat_txt}</div>", unsafe_allow_html=True)

    c = st.columns(4)
    c[0].metric("Median flat surface", f"{row.surface_m2:.0f} m²", border=True)
    c[1].metric("DPE prediction / home", kwh(row.pred_kwh), border=True)
    c[2].metric("Metered / home, 2024", kwh(row.meas_kwh), border=True,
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
        lg, pg, sb = row.label_group, row.period_group, row.size_band
        peer_ratios = b.ratio[peer_mask(b, row.peer_level, lg, pg, sb)]
        left, right = st.columns([2.2, 1], vertical_alignment="center")
        with left:
            st.altair_chart(ratio_hist(peer_ratios, row.ratio), width="stretch", height=200)
        with right:
            pctl = row.peer_ratio_pct
            st.metric("Percentile among similar buildings", f"{100 * pctl:.0f}%",
                      help="Share of similar buildings with a lower metered ÷ predicted ratio than this one "
                           "(50% = exactly typical).")
            st.markdown(f"<div class='muted'>{(peer_ratios < 1).mean():.0%} of similar buildings use less than "
                        f"their DPE predicts.<br/>Black line: this building. Dashed line: use exactly as predicted."
                        f"</div>", unsafe_allow_html=True)
        with st.expander("What are “similar buildings”?"):
            st.markdown(f"Same **{row.peer_level}** ({row.peer_group.replace(' | ', ' · ')}), all of Paris, this "
                        f"building included. Bars are medians; the black line is the middle 50% of metered use "
                        f"({kwh(row.peer_meas_q25)} to {kwh(row.peer_meas_q75)}). Enedis meters all electricity "
                        f"of the address (heating, hot water, appliances, cooking); the DPE predicts heating, hot "
                        f"water, lighting, auxiliaries and cooling.")

    with st.container(border=True):
        st.markdown("##### How much of the predicted heating happens in buildings like this?")
        left, right = st.columns([3, 1.3], vertical_alignment="center")
        i, se = row.heat_int, row.heat_int_se
        with left:
            if pd.notna(i):
                st.altair_chart(heating_chart(i, i - 1.96 * se, i + 1.96 * se, g, g_lo, g_hi), width="stretch",
                                height=160)
        with right:
            if pd.notna(row.realisation):
                st.metric("Share realised, buildings like this", share(row.realisation),
                          help="City-wide real heating per m² ÷ this building's DPE-predicted heating per m². An "
                               "estimate for buildings of this size and predicted heating, not a measurement of "
                               "this building.")
                st.markdown(f"<div class='muted'>95% interval {share(row.realisation_lo)}–{share(row.realisation_hi)}: "
                            f"uncertainty of the city-wide rate (and of this building's DPE average)"
                            f"<br/>≈ {kwh(row.real_heat_home)} real vs {kwh(row.pred_heat_home)} predicted per home</div>",
                            unsafe_allow_html=True)
        with st.expander("How is this computed?"):
            st.markdown(f"Across Paris, metered use responds to cold winters by about **{g:.0f} kWh/m²** per "
                        f"normal winter [{g_lo:.0f}, {g_hi:.0f}] **in every label**, whatever heating the DPE "
                        f"predicts. The estimate applies that to this building and divides by its DPE-predicted "
                        f"heating per m². The interval combines the uncertainty of that average with the sampling "
                        f"error of the building's {int(row.n_flats)} flat DPEs. It is the expectation for a "
                        f"*typical* building like this one: real buildings scatter around it (SD ≈ {sd:.0f} kWh/m²), "
                        f"and nothing in the data, including the DPE, predicts which way.\n\n"
                        f"**Why no number for this building itself?** Its own weather response can be estimated "
                        f"from its 2018–2025 meter data, but with annual data such estimates are mostly noise (only "
                        f"{100 * ab['hetero']['signal_share_model']:.0f}–{100 * ab['hetero']['signal_share']:.0f}% "
                        f"of their spread between buildings is real) and unstable (they correlate only "
                        f"{ab['hetero_corr_2020']:.2f} when 2020 is left out). So the app uses the city-wide rate "
                        f"and says so.")

    left, right = st.columns(2)
    with left, st.container(border=True, height="stretch"):
        st.markdown(f"##### Flats of {row.size_band} across labels")
        st.altair_chart(label_chart(groups, row.size_band, row.label_group), width="stretch")
        st.markdown("<div class='muted'>The DPE prediction rises steeply from C to G; metered use barely moves. "
                    "Outlined dot: this building's label. Vertical line: middle 50% of metered use.</div>",
                    unsafe_allow_html=True)
    with right, st.container(border=True, height="stretch"):
        st.markdown("##### This building, 2018–2025")
        gi = groups.set_index("group_id")
        yc = years_chart(row, info["dju"], gi.loc[row.peer_group] if row.peer_group in gi.index else None)
        if yc is not None:
            st.altair_chart(yc, width="stretch")
            st.markdown("<div class='muted'>Grey: median of the similar buildings, so a cold winter or the "
                        "2022–25 drop (energy crisis; cause not identified) shows up in both lines. Hover a point "
                        "for the year's heating degree days.</div>",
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
                f"their DPE predicts (median). Of the predicted heating, an estimated <b>{share(grp.realisation)}</b> "
                f"happens ({share(grp.realisation_lo)}–{share(grp.realisation_hi)}, uncertainty of the city-wide "
                f"rate; single buildings vary much more).</div>", unsafe_allow_html=True)
    c = st.columns(4)
    c[0].metric("DPE-predicted / home (median)", kwh(grp.pred_median), border=True)
    c[1].metric("Metered / home 2024 (median)", kwh(grp.meas_median), border=True)
    c[2].metric("Metered ÷ predicted (median)", f"{grp.ratio_median:.2f}", border=True)
    c[3].metric("Heating realised (est.)", share(grp.realisation), border=True,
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
        building_view(row, b, groups, info)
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
        mask = peer_mask(b, level, lg, pg, sb)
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
