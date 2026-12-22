"""R3 (v3): specification transparency. "Pre-specified vs final" for every headline quantity, with the trigger of
each change (planned in advance vs chosen after seeing a result) and whether it moved the estimate towards or away
from the other route. No new analysis: every number is read from results/results.json.

Outputs: results/spec_table.csv, docs/spec_table.md (generated; do not edit by hand).
"""
import pandas as pd

from src import results_io
from src.config import RESULTS, ROOT

OUT_MD = ROOT / "docs" / "spec_table.md"


def ci(lo, hi) -> str:
    return f"[{lo:.2f}, {hi:.2f}]"


def cip(lo, hi) -> str:
    return f"[{lo:.0%}, {hi:.0%}]"


def build(r: dict) -> pd.DataFrame:
    th, al, tm = r["thermo"]["theta"], r["thermo"]["alternatives"], r["theta_me"]
    st = {k[0]: v["all"] for k, v in tm["steps"].items()}
    e, mx = r["enduse"], r["measerr"]["heat_normal_weather"]
    av, ar = r["thermo"]["average_realisation"], r["avg_robust"]
    mr, mc = r["mixreg"], r["mixreg_corrected"]
    att, tot = r["robust"]["attenuation"], r["measerr"]["total_slope"]
    ht = r["hetero"]
    hc = ht["checks"]
    mrb = [v["beta_heat"] for v in mr["regimes"].values()]
    mcb = [x["beta_heat_normal_weather"] for x in mc["regimes"]["C"]]
    rows = [
        # --- marginal realisation over time (panel theta)
        ("Marginal realisation over time (panel θ)", 0, "V2 plan: building FE + year FE, all 8 years",
         f"{al['naive_building_fe_all_years']['coef']:.2f}", "pre-specified", "", ""),
        ("Marginal realisation over time (panel θ)", 1, "building × period FE (crisis-robust)",
         f"{th['coef']:.2f} {ci(th['coef'] - 1.96 * th['se'], th['coef'] + 1.96 * th['se'])}",
         "after seeing a result", "disagreement with the cross-section (0.06); the crisis cut scaled with the level and "
         "coincided with mild years", "towards"),
        ("Marginal realisation over time (panel θ)", 2, "+ measurement-error correction (FPC)",
         f"{st['3']['theta']:.2f} {ci(*st['3']['ci'])}", "planned",
         "the panel regressor uses the same noisy building mean", "away"),
        ("Marginal realisation over time (panel θ)", 3, "+ surface × DJU (size held fixed)",
         f"{st['7']['theta']:.2f} {ci(*st['7']['ci'])}", "after seeing a result",
         "the corrected panel (0.15) exceeded the cross-section (0.10); the cross-section controls for size-related uses, "
         "the panel did not", "away"),
        # --- marginal realisation between buildings
        ("Marginal realisation between buildings", 0, "V3: end-use EIV, no finite-population correction",
         f"{e['beta_heat_eiv_2024_normal_weather']:.2f} {ci(*e['beta_heat_eiv_2024_ci_normal_weather'])}",
         "pre-specified", "", ""),
        ("Marginal realisation between buildings", 1, "V6: + dedup + finite-population correction (main V6 spec)",
         f"{mx['i_end_uses']['MoM']['coef']:.2f} {ci(*mx['i_end_uses']['MoM']['ci'])}",
         "planned (V6 design fixed before results)", "flats are drawn from a finite building (median coverage 52%)",
         "away"),
        ("Marginal realisation between buildings", 2, "+ construction-period controls",
         f"{mx['iii_end_uses_period']['MoM']['coef']:.2f} {ci(*mx['iii_end_uses_period']['MoM']['ci'])}",
         "after seeing a result", "the coverage diagnostic failed; low-coverage buildings are a different stock",
         "towards"),
        # --- average realisation / heating share
        ("Average realisation of predicted heating", 0, "V2: weather elasticity, 4 pre-crisis years",
         f"{av['pre_crisis']['all']['realisation']:.0%} (without 2020: {av['pre_crisis_without_2020']['all']['realisation']:.0%})",
         "pre-specified", "", ""),
        ("Average realisation of predicted heating", 1, "R2: all identified elasticity specs",
         f"{ar['realisation_identified_range'][0]:.0%}–{ar['realisation_identified_range'][1]:.0%}",
         "planned", "4 annual city-wide points; 2020 = mild + lockdown", "n/a"),
        ("Average realisation of predicted heating", 2, "R2: floor-area route (27 kWh/m², between buildings)",
         f"{ar['surface_route']['all']['realisation']:.0%} {cip(*ar['surface_route']['all']['realisation_ci'])}",
         "after seeing a result", "R1 size finding; immune to year-specific shocks", "n/a"),
        ("Heating share of metered electricity", 0, "V2: weather elasticity, 4 pre-crisis years",
         f"{r['thermo']['crisis']['elasticity_dju_pre_crisis']['coef']:.0%}–"
         f"{r['thermo']['crisis']['elasticity_dju_pre_crisis_without_2020']['coef']:.0%}", "pre-specified", "", ""),
        ("Heating share of metered electricity", 1, "R2: floor-area route",
         f"{ar['surface_route']['all']['heating_share']:.0%} {cip(*ar['surface_route']['all']['heating_share_ci'])}",
         "after seeing a result", "as above", "n/a"),
        ("Heating share of metered electricity", 2, "R2: Enedis load curves, electrically heated homes (heating only)",
         f"{ar['enedis_share_heating_only_pre_crisis_range'][0]:.0%}–{ar['enedis_share_heating_only_pre_crisis_range'][1]:.0%}",
         "planned", "external check, independent data", "n/a"),
        # --- mixture of regressions
        ("Mixture-of-regressions regime slopes", 0, "V4: heat + summed other uses, raw means, pooled",
         f"K = {mr['k_chosen']}, {min(mrb):.2f} to {max(mrb):.2f}", "pre-specified", "", ""),
        ("Mixture-of-regressions regime slopes", 1, "V6 spec ii regressors + period controls + calibration",
         f"K = {mc['selection']['C']['k_chosen']}, {min(mcb):.2f} to {max(mcb):.2f}",
         "planned re-run with V6 inputs + regressor change after seeing a result",
         "the summed 'other' regressor forced one coefficient on hot water, lighting (≈ surface) and auxiliaries",
         "towards"),
        # --- H: does the DPE add to building features in predicting the weather response per m2?
        ("H: DPE's added out-of-fold R² for γ(x) (pp)", 0, "R1b anchor (27 kWh/m²), all buildings",
         f"{100 * hc['prespecified']['delta_r2_dpe']:.2f} {ci(*[100 * x for x in hc['prespecified']['delta_r2_dpe_ci']])}",
         "pre-specified", "", "n/a"),
        ("H: DPE's added out-of-fold R² for γ(x) (pp)", 1, "+ drop unstable buildings (χ² 99.9% bound, variance model "
         "refitted without them)", f"{100 * hc['anchor_r1b']['delta_r2_dpe']:.2f} "
         f"{ci(*[100 * x for x in hc['anchor_r1b']['delta_r2_dpe_ci']])}",
         "after seeing a result (stage-1 tails, before any CV result)",
         "3–5% of buildings with jumping use per home dominated the squared-error fit", "n/a"),
        ("H: DPE's added out-of-fold R² for γ(x) (pp)", 2, "in-sample anchor (WLS slope of the deviations on surface)",
         f"{100 * ht['key_test']['delta_r2_dpe']:.2f} {ci(*[100 * x for x in ht['key_test']['delta_r2_dpe_ci']])}",
         "after seeing a result", "with R1b's anchor, the uncorrected in-sample slope (21 vs 27) divided by surface made "
         "γ fall with size artificially (surface ranked 2nd); DPE intensity tracks small flats. Moved the estimate "
         "towards 'DPE adds nothing'", "n/a"),
        # --- v1 total slope
        ("v1 total slope (measured on predicted total)", 0, "v1: Spearman–Brown on building medians",
         f"{att['ols_slope_corrected']:.2f}", "pre-specified", "", ""),
        ("v1 total slope (measured on predicted total)", 1, "V6 latent model, means + FPC",
         f"{tot['mom_fpc']:.2f} {ci(*tot['mom_fpc_ci'])}", "planned (TASKS V6)", "replace the shortcut", "unchanged"),
    ]
    return pd.DataFrame(rows, columns=["quantity", "step", "specification", "estimate", "trigger", "reason",
                                       "vs other route"])


def to_md(t: pd.DataFrame) -> str:
    lines = ["# Pre-specified vs final specifications (R3)", "",
             "*Generated by `src/v3/spec_table.py` from `results/results.json`; do not edit by hand. Marginal "
             "realisations at normal weather, 95% CIs. Step 0 is the pre-specified estimate; each later row is one "
             "change. \"vs other route\": whether the change moved the estimate towards or away from the other "
             "route's estimate (panel vs cross-section).*", ""]
    for q, g in t.groupby("quantity", sort=False):
        lines += [f"## {q}", "", "| Step | Specification | Estimate | Trigger | Reason | vs other route |",
                  "|---|---|---|---|---|---|"]
        for row in g.itertuples():
            lines.append(f"| {row.step} | {row.specification} | {row.estimate} | {row.trigger} | {row.reason} | "
                         f"{row._7} |")
        lines.append("")
    post = t[t.trigger.str.contains("after seeing")]
    lines += ["## Summary", "",
              f"- {len(post)} of {len(t[t.step > 0])} changes were chosen after seeing a result; each is shown next to "
              "the pre-specified number above.",
              f"- Of the changes that moved an estimate relative to the other route, "
              f"{(t['vs other route'] == 'towards').sum()} moved it towards and {(t['vs other route'] == 'away').sum()} "
              "away. The corrections did not systematically force agreement.", ""]
    return "\n".join(lines)


def main() -> None:
    t = build(results_io.load())
    t.to_csv(RESULTS / "spec_table.csv", index=False)
    OUT_MD.write_text(to_md(t))
    print(to_md(t))


if __name__ == "__main__":
    main()
