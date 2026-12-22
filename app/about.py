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
    hs = a["heat_share"]

    st.title("About the study")
    st.markdown("<div class='lede'>Does the heating that France's energy label (DPE) predicts actually happen? We "
                f"compared the labels of {a['n_buildings']:,} electrically heated Paris apartment buildings with "
                f"their metered electricity.</div>", unsafe_allow_html=True)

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
                    f"per m². Metered heating stays flat. Blue is the part of metered use that rises in cold "
                    f"weather, with 95% intervals. It is a lower bound if some heating is common to all "
                    f"buildings.</div>", unsafe_allow_html=True)

    left, right = st.columns(2)
    with left, st.container(border=True, height="stretch"):
        st.markdown("##### How it was measured")
        st.markdown(
            f"The labels come from ADEME, the meter data from Enedis. For {a['n_panel']:,} buildings we compared cold "
            f"and mild years between 2018 and 2025 to see how much more electricity they use when it is cold. We "
            f"corrected for the fact that a building's DPE average rests on only a few flats.\n\n"
            f"The {100 * a['mae_gain']:.0f}% figure comes from a LightGBM model tested on areas of Paris it was not "
            f"trained on.")
    with right, st.container(border=True, height="stretch"):
        st.markdown("##### Limits")
        st.markdown(
            "The study compares buildings with each other, so it does not say what a renovation would save.\n\n"
            "Heating estimates for a single building are too noisy to show. The app gives the estimate for similar "
            "buildings instead.\n\n"
            "The sample only covers electrically heated buildings with at least three flat DPEs.")

    st.markdown(f"<div class='muted' style='margin-top:1rem'><a href='{REPO}'>Code and full results on GitHub</a>. "
                f"Advanced Machine Learning project, DSBA M2, CentraleSupélec. Not an official assessment of any "
                f"building.</div>", unsafe_allow_html=True)


main()
