"""Page "About the study": the three findings, the headline chart and the method, all numbers from results.json."""
import altair as alt
import pandas as pd
import streamlit as st

from app_common import DATA, MEAS, PRED, REPO, load, style


def headline_chart(by_label: dict) -> alt.Chart:
    rows = []
    for lab, v in by_label.items():
        rows.append({"label": lab, "what": "DPE-predicted heating", "value": v["pred_heat_intensity_median"],
                     "lo": None, "hi": None})
        rows.append({"label": lab, "what": "Real heating (metered weather response)", "value": v["coef"],
                     "lo": v["ci_lo"], "hi": v["ci_hi"]})
    d = pd.DataFrame(rows)
    domain = ["DPE-predicted heating", "Real heating (metered weather response)"]
    colour = alt.Color("what:N", scale=alt.Scale(domain=domain, range=[PRED, MEAS]))
    x = alt.X("label:N", title="DPE label", axis=alt.Axis(labelAngle=0, ticks=False))
    y = alt.Y("value:Q", title="kWh per m², normal winter")
    line = alt.Chart(d).mark_line(strokeWidth=1.5).encode(x=x, y=y, color=colour)
    pts = alt.Chart(d).mark_point(filled=True, size=90, opacity=1).encode(
        x=x, y=y, color=colour, tooltip=["label", "what", alt.Tooltip("value:Q", format=".0f")])
    err = alt.Chart(d.dropna(subset=["lo"])).mark_rule(color=MEAS, strokeWidth=2).encode(x=x, y="lo:Q", y2="hi:Q")
    return style((line + err + pts).properties(height=300))


def main() -> None:
    if not DATA.exists():
        st.error("data/processed/app_buildings.parquet is missing. Run `python -m src.v3.app_data`.")
        st.stop()
    _, _, info = load()
    a = info["about"]
    g, bl = a["gamma"], a["by_label"]
    labs = list(bl)
    lo_lab, hi_lab = labs[0], labs[-1]
    ratio_pred = bl[hi_lab]["pred_heat_intensity_median"] / bl[lo_lab]["pred_heat_intensity_median"]
    hs, ig = a["heat_share"], a["intensity_given_size"]
    ig_txt = f"{ig['coef']:.2f}".replace("-0.00", "0.00")  # no misleading "-0.00"

    st.title("About the study")
    st.markdown("<div class='lede'>Does the heating that France's energy label (DPE) predicts actually happen? We "
                f"compared the labels of {a['n_buildings']:,} electrically heated Paris apartment buildings with "
                f"their metered electricity: one year (2024) for all of them, and 2018 to 2025 for the "
                f"{a['n_panel']:,} buildings with a long enough meter record.</div>", unsafe_allow_html=True)

    c = st.columns(3)
    c[0].metric("Real heating per m², in every label", f"≈ {g['coef']:.0f} kWh/m²", border=True,
                help=f"Per normal winter, 95% CI {g['ci'][0]:.0f}–{g['ci'][1]:.0f}. By label: "
                     + ", ".join(f"{k} {v['coef']:.0f}" for k, v in bl.items()) + ".")
    c[1].metric(f"Heating share of electricity (DPE: {100 * a['dpe_heat_share']:.0f}%)",
                f"≈ {100 * hs['heating_share']:.0f}%", border=True,
                help=f"Floor-area route {100 * hs['heating_share_ci'][0]:.0f}–{100 * hs['heating_share_ci'][1]:.0f}%; "
                     f"Enedis load curves {100 * a['enedis_share'][0]:.0f}–{100 * a['enedis_share'][1]:.0f}%.")
    c[2].metric("Better prediction than the DPE", f"{100 * a['mae_gain']:.0f}% lower error", border=True,
                help=f"LightGBM on raw building features vs the recalibrated DPE prediction, mean absolute error "
                     f"per home with spatial cross-validation ({a['mae']['spatial_b_building']:,.0f} vs "
                     f"{a['mae']['spatial_a_dpe_calibrated']:,.0f} kWh).")

    with st.container(border=True):
        st.markdown("##### Real heating follows floor area, not the label")
        st.altair_chart(headline_chart(bl), width="stretch")
        st.markdown(f"<div class='muted'>From {lo_lab} to {hi_lab}, the DPE predicts {ratio_pred:.1f}× more heating "
                    f"per m². Metered heating stays flat. Once the size of the flats is known, the DPE's predicted "
                    f"heating adds nothing: the estimated share of it that shows up in the meters is "
                    f"{ig_txt} (95% interval {ig['ci'][0]:.2f} to {ig['ci'][1]:.2f}). Blue is the part "
                    f"of metered use that rises in cold weather, scaled to a normal winter, with 95% intervals. It is "
                    f"a lower bound if some heating is common to all buildings.</div>", unsafe_allow_html=True)

    data_col, approach_col, limits_col = st.columns(3)
    with data_col, st.container(border=True, height="stretch"):
        st.markdown("##### Data")
        st.markdown(
            "Energy labels from ADEME's open DPE data (flats assessed since July 2021), yearly electricity per "
            "address from Enedis, and heating degree days at Paris-Montsouris from Météo-France.\n\n"
            f"The sample is {a['n_buildings']:,} electrically heated apartment buildings with at least three flat "
            f"DPEs. For {a['n_panel']:,} of them the meter record covers enough of 2018 to 2025 to follow them over "
            "time.")
    with approach_col, st.container(border=True, height="stretch"):
        st.markdown("##### Our approach")
        st.markdown(
            "Real heating is the extra electricity a building uses in cold years compared with mild ones. We "
            "measured it for each building against itself, then asked whether it grows with floor area or with "
            "the heating the DPE predicts. It grows with floor area.\n\n"
            "A building's DPE value is the average of only a few flats, which makes the label look weaker than "
            "it is. We corrected for that in four ways (method of moments, our own EM algorithm, SIMEX and an "
            "instrumental variable). All four agree: once floor area is known, the label adds about nothing.\n\n"
            f"A LightGBM model, always tested on parts of Paris it had not seen, predicts electricity use with a "
            f"{100 * a['mae_gain']:.0f}% lower error than the DPE.")
    with limits_col, st.container(border=True, height="stretch"):
        st.markdown("##### Limits")
        st.markdown(
            "The study compares buildings with each other, so it does not say what a renovation would save in a "
            "given building.\n\n"
            "With one meter reading per year, estimates for a single building are too noisy to show. The app "
            "gives the estimate for similar buildings instead.\n\n"
            "The heating estimates rest on eight winters, one of them during the 2020 lockdown. Enedis averages "
            "over all homes at an address, including empty ones.")

    st.markdown(f"<div class='muted' style='margin-top:1rem'><a href='{REPO}'>Code and full results on GitHub</a>. "
                f"Advanced Machine Learning project, DSBA M2, CentraleSupélec. Not an official assessment of any "
                f"building.</div>", unsafe_allow_html=True)


main()
