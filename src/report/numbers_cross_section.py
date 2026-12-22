"""T6: write report/numbers.tex, one LaTeX macro per number used in the report, read from results/results.json.
The report text uses only these macros, so every number in it comes from the code."""
from src import results_io
from src.config import ROOT

OUT = ROOT / "report" / "numbers.tex"


def n(x) -> str:  # integer with thousands separator
    return f"{round(x):,}".replace(",", "{,}")


def f2(x) -> str:
    return f"{x:.2f}".replace("-", "\\ensuremath{-}")


def pct(x, d=0) -> str:  # share 0-1 -> "83\%"
    return f"{100 * x:.{d}f}\\%"


def chg(x) -> str:  # change 0-1 -> "+296\%"
    return f"{'+' if x >= 0 else '\\ensuremath{-}'}{abs(100 * x):.0f}\\%"


def mwh(x) -> str:
    return f"{x:.1f}"


def build() -> dict[str, str]:
    r = results_io.load()
    j, d, rb, mx, bo = r["join"], r["descriptive"], r["robust"], r["mixture"], r["boosting"]
    m = {}
    # data and join
    m["nEnedis"] = n(j["enedis_addresses"])
    m["nDpeFlats"] = n(j["dpe_flats_downloaded"])
    m["nDpeElec"] = n(j["dpe_elec_flats"])
    m["nDpeMatched"] = n(j["dpe_elec_flats_matched"])
    m["matchRate"] = pct(j["match_rate_elec_dpe"], 1)
    m["nBuildings"] = n(j["n_buildings"])
    m["nFlatDpes"] = n(j["n_flat_dpes_in_sample"])
    m["coverageMedian"] = pct(j["coverage_median"])
    m["nCoverageOk"] = n(j["n_buildings_coverage_ok"])
    m["nCoverageGtOne"] = n(j["n_buildings_coverage_gt_1"])
    m["homesMedian"] = n(j["homes_per_building_median"])
    sb = j["selection_bias"]
    allf, smp = sb["all_electric_paris_flats"], sb["main_sample"]
    m["sbCAll"], m["sbCSample"] = pct(allf["share_label_C"]), pct(smp["share_label_C"])
    m["sbFGAll"] = pct(allf["share_label_F"] + allf["share_label_G"])
    m["sbFGSample"] = pct(smp["share_label_F"] + smp["share_label_G"])
    m["sbOldAll"], m["sbOldSample"] = pct(allf["share_built_before_1948"]), pct(smp["share_built_before_1948"])
    m["sbSurfAll"], m["sbSurfSample"] = f"{allf['surface_m2_median']:.0f}", f"{smp['surface_m2_median']:.0f}"
    m["sbPredAll"], m["sbPredSample"] = n(allf["pred_kwh_median"]), n(smp["pred_kwh_median"])
    # descriptive
    bl = d["by_label"]
    for lab in "ABCDEFG":
        m[f"n{lab}"] = n(bl[lab]["n"])
        m[f"ratio{lab}"] = f2(bl[lab]["ratio_median"])
        m[f"pred{lab}"] = mwh(bl[lab]["pred_kwh_median"] / 1000)
        m[f"meas{lab}"] = mwh(bl[lab]["meas_kwh_median"] / 1000)
        m[f"surf{lab}"] = f"{bl[lab]['surface_m2_median']:.0f}"
        m[f"ratio{lab}lo"], m[f"ratio{lab}hi"] = f2(bl[lab]["ratio_ci_lo"]), f2(bl[lab]["ratio_ci_hi"])
        m[f"ger{lab}"] = f2(bl[lab]["german_ratio_at_median_epr"])
        m[f"epr{lab}"] = f"{bl[lab]['pred_kwh_m2_median']:.0f}"
    m["ratioAll"] = f2(d["ratio_median_all"])
    m["shareBelow"] = pct(d["share_buildings_ratio_lt_1"])
    m["spearmanHome"] = f2(d["spearman_meas_pred_per_home"])
    m["spearmanMsq"] = f2(d["spearman_meas_pred_per_m2"])
    m["eprCross"] = f"{d['epr_where_paris_crosses_1']:.0f}"
    eb = d["epr_bins"]
    m["eprTopBin"] = f"{eb['epr_median'][-1]:.0f}"
    m["ratioTopBin"], m["gerTopBin"] = f2(eb["ratio_median"][-1]), f2(eb["german_ratio"][-1])
    m["ratioLowBin"], m["eprLowBin"] = f2(eb["ratio_median"][0]), f"{eb['epr_median'][0]:.0f}"
    cae = d["cae_comparison"]
    m["nAB"] = n(cae["n_AB"])
    m["caeABPred"] = chg(cae["AB_to_G_pred_final_median_change"])
    m["caeABPredEP"] = chg(cae["AB_to_G_pred_primary_median_change"])
    m["caeABMeas"] = chg(cae["AB_to_G_meas_median_change"])
    m["caeABMeasLo"], m["caeABMeasHi"] = chg(cae["AB_to_G_meas_median_change_ci"][0]), chg(
        cae["AB_to_G_meas_median_change_ci"][1])
    m["caeShareOurs"] = pct(cae["AB_to_G_observed_share_of_predicted_increase"])
    m["caeShareTheirs"] = pct(cae["cae_observed_share_of_predicted_increase"])
    m["caeCPred"] = chg(cae["C_to_G_pred_final_median_change"])
    m["caeCMeas"] = chg(cae["C_to_G_meas_median_change"])
    # robust regression
    for est, key in [("OLS", "Ols"), ("Huber", "Hub"), ("Median", "Med")]:
        m[f"slope{key}"] = f2(rb["slope"][est])
        m[f"icpt{key}"] = f2(rb["intercept_mwh"][est])
        m[f"slopeSurf{key}"] = f2(rb["slope_with_surface"][est])
        m[f"intens{key}"] = f2(rb["intensity_per_100kwh_m2_given_surface_mwh"][est])
        m[f"slopeOk{key}"] = f2(rb["slope_coverage_ok"][est])
    m["surfPerTen"] = f2(rb["surface_per_10m2_given_intensity_mwh"]["Huber"])
    m["rsqPred"], m["rsqSurf"] = f2(rb["ols_r2"]), f2(rb["ols_r2_surface_only"])
    m["rsqBoth"] = f2(rb["ols_r2_surface_and_intensity"])
    m["corrPredSurf"] = f2(rb["corr_pred_surface"])
    m["downHigh"], m["downLow"] = pct(rb["share_downweighted_high"]), pct(rb["share_downweighted_low"])
    m["downHighSurf"], m["notDownSurf"] = (f"{rb['surface_median_downweighted_high']:.0f}",
                                           f"{rb['surface_median_not_downweighted']:.0f}")
    m["downLowCentral"], m["centralAll"] = (pct(rb["share_central_among_downweighted_low"]),
                                            pct(rb["share_central_all"]))
    bs = rb["baseline_sensitivity"]
    m["baseOneC"], m["baseOneG"] = f2(bs["1.5_C"]["ratio_median"]), f2(bs["1.5_G"]["ratio_median"])
    m["baseTwoC"], m["baseTwoG"] = f2(bs["2.5_C"]["ratio_median"]), f2(bs["2.5_G"]["ratio_median"])
    m["baseTwoBelow"] = pct(bs["2.5_all"]["share_meas_below_baseline"])
    tr = rb["trim_sensitivity"]
    m["trimSlopeOls"] = f2(tr["slope_OLS"][-1])
    m["trimPct"] = pct(tr["trim_each_tail"][-1])
    at = rb["attenuation"]
    m["relSplit"], m["relSB"] = f2(at["split_half_corr"]), f2(at["reliability_spearman_brown"])
    m["slopeCorr"] = f2(at["ols_slope_corrected"])
    m["nSplit"] = n(at["n_buildings_split_half"])
    by = at["huber_slope_by_n_dpe"]
    m["slopeFew"], m["slopeMid"], m["slopeMany"] = (f2(by["3-5"]["huber_slope"]), f2(by["6-11"]["huber_slope"]),
                                                    f2(by["12+"]["huber_slope"]))
    m["nMany"] = n(by["12+"]["n"])
    # mixture
    sel = mx["selection"]
    m["kChosen"] = str(mx["k_chosen"])
    m["ariK"] = f"{sel['ari_mean'][mx['k_chosen'] - 1]:.3f}"
    m["ariKfour"] = f2(sel["ari_mean"][3])
    m["dBicTwo"], m["dBicFour"] = f"{sel['delta_bic_vs_best'][1]:.0f}", f"{sel['delta_bic_vs_best'][3]:.0f}"
    m["nTrimmed"] = n(mx["n_trimmed"])
    names = ["One", "Two", "Three"]
    for i, nm in enumerate(names):
        c = mx["components"][str(i)]
        m[f"c{nm}Share"] = pct(c["share"])
        m[f"c{nm}Ratio"] = f2(c["ratio_median"])
        m[f"c{nm}Surf"] = f"{c['surface_m2_median']:.0f}"
        m[f"c{nm}Old"] = pct(c["share_pre1948"])
        m[f"c{nm}Meas"] = mwh(c["meas_kwh_median"] / 1000)
        m[f"c{nm}Central"] = pct(c["share_central"])
        m[f"c{nm}Good"] = pct(c["share_label_C_or_better"])
        m[f"c{nm}Spear"] = f2(mx["spearman_ratio_label_within_component"][f"C{i + 1}"])
        rl = mx["ratio_by_label_within_component"]
        m[f"c{nm}RatioC"] = f2(rl[f"C{i + 1}_C"]["ratio_median"])
        last = "G" if rl[f"C{i + 1}_G"]["ratio_median"] is not None else "F"
        m[f"c{nm}RatioLast"] = f2(rl[f"C{i + 1}_{last}"]["ratio_median"])
        m[f"c{nm}LastLabel"] = last
    m["postShare"] = pct(mx["share_posterior_ge_09_all"])
    sh = mx["share_by_arrondissement"]
    m["mapThreeSixteen"] = pct(sh["16"]["C3"])
    m["mapOneFirst"] = pct(sh["1"]["C1"])
    # boosting
    cv = bo["cv_summary"]
    for key, name in [("spatial_a_dpe_raw", "Raw"), ("spatial_a_dpe_calibrated", "Cal"), ("spatial_ref_surface", "Surf"),
                      ("spatial_b_building", "B"), ("spatial_c_building_location", "C"),
                      ("random_c_building_location", "CRand")]:
        m[f"mae{name}"] = n(cv[key]["mae_kwh_mean"])
        m[f"rsq{name}"] = f2(cv[key]["r2_mean"])
    m["biasRaw"] = "+" + n(cv["spatial_a_dpe_raw"]["bias_kwh_mean"])
    m["redBCal"] = pct(bo["mae_reduction_b_vs_dpe_calibrated"])
    m["redBSurf"] = pct(bo["mae_reduction_b_vs_surface"])
    m["nBlocks"], m["nFolds"], m["nTrials"] = str(bo["n_blocks"]), str(bo["n_folds"]), str(bo["n_trials_per_fold"])
    m["nFeatures"] = str(len(bo["building_features"]))
    m["shapRsq"] = f2(bo["shap_residual_model"]["cv_r2_log_ratio"])
    return m


def main() -> None:
    m = build()
    OUT.parent.mkdir(exist_ok=True)
    lines = ["% Generated by src/report/numbers_cross_section.py from results/results.json. Do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{len(m)} macros -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
