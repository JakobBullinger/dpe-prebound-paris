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
        st.error("data/processed/app_buildings.parquet is missing. Run `python -m src.report.app_data`.")
        st.stop()
    _, _, info = load()
    a = info["about"]
    g, bl = a["gamma"], a["by_label"]
    labs = list(bl)
    lo_lab, hi_lab = labs[0], labs[-1]
    ratio_pred = bl[hi_lab]["pred_heat_intensity_median"] / bl[lo_lab]["pred_heat_intensity_median"]
    hs, ig = a["heat_share"], a["intensity_given_size"]
    ig_txt = f"{100 * ig['coef']:.0f}%".replace("-0%", "0%")  # no misleading "-0%"
    yo, bw = a["year_out"], a["between_given_size"]

    st.title("About the study")
    st.markdown("<div class='lede'>Does the heating that France's energy label (DPE) predicts actually happen? I "
                f"compared the labels of {a['n_buildings']:,} electrically heated Paris apartment buildings with "
                f"their metered electricity: one year (2024) for all of them, and 2018 to 2025 for the "
                f"{a['n_panel']:,} buildings with a long enough meter record.</div>", unsafe_allow_html=True)

    c = st.columns(3)
    c[0].metric("Real heating per m², no rise with the label", f"roughly {g['coef']:.0f} kWh/m²", border=True,
                help=f"Per normal winter. The level is approximate, because it depends on the years used: "
                     f"{yo['response_per_m2'][0]:.0f} without 2021, {yo['response_per_m2'][1]:.0f} without 2020. By label: "
                     + ", ".join(f"{k} {v['coef']:.0f}" for k, v in bl.items()) + ".")
    c[1].metric(f"Heating share of all electricity (DPE: about {round(100 * a['dpe_heat_share_all'], -1):.0f}%)",
                f"roughly {100 * hs['heating_share']:.0f}%", border=True,
                help=f"The DPE puts heating at {100 * a['dpe_heat_share']:.0f}% of the five uses it covers. With about "
                     f"1,500 kWh for appliances and cooking, that is {100 * a['dpe_heat_share_all']:.0f}% of all electricity. "
                     f"My {100 * hs['heating_share']:.0f}% depends on the years used. Enedis load curves give "
                     f"{100 * a['enedis_share'][0]:.0f}–{100 * a['enedis_share'][1]:.0f}% over 2018–2025.")
    c[2].metric("Better prediction than the DPE total", f"{100 * a['mae_gain']:.0f}% lower error", border=True,
                help=f"LightGBM on building features against one recalibrated number, the DPE's total: mean absolute "
                     f"error {a['mae']['spatial_b_building']:,.0f} vs {a['mae']['spatial_a_dpe_calibrated']:,.0f} kWh per "
                     f"home, spatial cross-validation. The same kind of model on all the DPE's own results reaches "
                     f"{a['fair_mae']['lgbm_dpe_outputs']:,.0f} kWh, so most of the gain comes from using more than the total.")

    with st.container(border=True):
        st.markdown("##### Real heating follows floor area, not the label")
        st.altair_chart(headline_chart(bl), width="stretch")
        st.markdown(f"<div class='muted'>From {lo_lab} to {hi_lab}, the DPE predicts {ratio_pred:.1f}× more heating "
                    f"per m². The meters show no such rise. Between flats of the same size, little of a difference in "
                    f"predicted heating shows up in the meters: about {ig_txt} of it in the response to cold years, and "
                    f"about {100 * bw['coef']:.0f}% when buildings are compared with each other. Blue is the part of metered use "
                    f"that rises in cold weather, scaled to a normal winter. The intervals cover differences between "
                    f"buildings, not the choice of years, which moves the level of all labels together. Blue is a "
                    f"lower bound if some heating is common to all buildings.</div>", unsafe_allow_html=True)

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
        st.markdown("##### My approach")
        st.markdown(
            "Real heating is the extra electricity a building uses in cold years compared with mild ones. I "
            "measured it for each building against itself, then asked whether it grows with floor area or with "
            "the heating the DPE predicts. It grows with floor area.\n\n"
            "A building's DPE value is the average of only a few flats, which makes the label look weaker than "
            "it is. I corrected for that with one error model, estimated in four ways (method of moments, my own EM "
            "algorithm, SIMEX and an instrumental variable). It assumes that the flats with a DPE are a random draw "
            f"from their building. At a given flat size, only {ig_txt} (over time) to {100 * bw['coef']:.0f}% (between "
            "buildings) of a difference in predicted heating shows up in the meters.\n\n"
            f"A LightGBM model, always tested on parts of Paris it had not seen, predicts electricity use with a "
            f"{100 * a['mae_gain']:.0f}% lower error than the DPE's total.")
    with limits_col, st.container(border=True, height="stretch"):
        st.markdown("##### Limits")
        st.markdown(
            "The study compares buildings with each other, so it does not say what a renovation would save in a "
            "given building.\n\n"
            "With one meter reading per year, estimates for a single building are too noisy to show. The app "
            "gives the estimate for similar buildings instead.\n\n"
            "The level of heating rests on eight years, mostly on the mild 2020 against the cold 2021, both COVID "
            f"years. It would be {yo['response_per_m2'][0]:.0f} kWh/m² without 2021 and "
            f"{yo['response_per_m2'][1]:.0f} without 2020. In neither case does it rise with the label, but without 2021 "
            "almost no response is left to compare.\n\n"
            "Enedis averages over all homes at an address, including empty ones, publishes only addresses with at "
            "least ten homes, and does not say whether the values are corrected for weather.")

    st.markdown(f"<div class='muted' style='margin-top:1rem'><a href='{REPO}'>Code and full results on GitHub</a>. "
                f"Advanced Machine Learning project, DSBA M2, CentraleSupélec. Not an official assessment of any "
                f"building.</div>", unsafe_allow_html=True)


main()
