"""V5: write report/numbers.tex = the v0 macros (src/report/numbers_cross_section.build, unchanged) + the v2 macros + the
audit, France and year-set macros of the final report.

Every number in report/main.tex comes from here, i.e. from results/results.json. Macro names are letters only (LaTeX).
"""
from src import results_io
from src.config import ROOT
from src.report.numbers_cross_section import build as build_v0, f2, n, pct

OUT = ROOT / "report" / "numbers.tex"
LABELS = "CDEFG"
WORDS = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}


def f3(x) -> str:
    return f"{x:.3f}".replace("-", "\\ensuremath{-}")


def mwh(x) -> str:
    return f"{x / 1000:.1f}"


def build() -> dict[str, str]:
    r = results_io.load()
    p, w, t, e, mr = r["panel"], r["weather"], r["thermo"], r["enduse"], r["mixreg"]
    m = {}
    # panel
    m["nPanel"] = n(p["n_buildings_panel"])
    m["nPanelObs"] = n(p["n_building_years_panel"])
    m["panelShare"] = pct(p["share_main_sample_in_panel"])
    m["panelAllYears"] = pct(p["share_buildings_all_8_years"])
    m["foundMin"] = pct(min(v["share_found"] for v in p["by_year"].values()), 1)
    m["foundMinNormal"] = pct(min(v["share_found"] for y, v in p["by_year"].items() if y not in ("2022", "2023")), 1)
    m["homesDropped"] = n(p["by_year"]["2021"]["enedis_homes"] - p["by_year"]["2022"]["enedis_homes"])
    dc = p["dropped_homes_check_vs_2021"]["2022"]
    m["dropPerHomeDropped"], m["dropPerHomeOthers"] = f2(dc["dlog_per_home_dropped"]), f2(dc["dlog_per_home_others"])
    mk = p["median_kwh_per_home_by_year_panel"]
    m["medTwentyOne"], m["medTwentyFive"] = mwh(mk["2021"]), mwh(mk["2025"])
    # weather
    m["djuNormal"] = n(w["dju_normal_1991_2020"])
    m["djuRelTwentyFour"] = f2(w["dju_rel_normal_by_year"]["2024"])
    m["djuMin"], m["djuMax"] = n(min(w["dju_by_year"].values())), n(max(w["dju_by_year"].values()))
    m["djuMildYear"], m["djuColdYear"] = str(w["mildest_panel_year"]), str(w["coldest_panel_year"])
    m["corrLux"] = f"{w['corr_montsouris_luxembourg']:.3f}"
    # thermo: average realisation (the headline)
    av, av2 = t["average_realisation"]["pre_crisis"], t["average_realisation"]["pre_crisis_without_2020"]
    m["avgReal"], m["avgRealNoCovid"] = pct(av["all"]["realisation"]), pct(av2["all"]["realisation"])
    m["predHeatAll"] = mwh(av["all"]["predicted_heating_kwh_per_home"])
    m["measHeatAll"], m["measHeatAllNoCovid"] = (mwh(av["all"]["measured_heating_kwh_per_home"]),
                                                 mwh(av2["all"]["measured_heating_kwh_per_home"]))
    for lab in LABELS:
        m[f"avgReal{lab}"], m[f"avgRealNoCovid{lab}"] = pct(av[lab]["realisation"]), pct(av2[lab]["realisation"])
        m[f"predHeat{lab}"] = mwh(av[lab]["predicted_heating_kwh_per_home"])
        m[f"measHeat{lab}"] = mwh(av[lab]["measured_heating_kwh_per_home"])
        m[f"measHeatNoCovid{lab}"] = mwh(av2[lab]["measured_heating_kwh_per_home"])
    cr = t["crisis"]
    m["epsPre"], m["epsPreSe"] = f2(cr["elasticity_dju_pre_crisis"]["coef"]), f"{cr['elasticity_dju_pre_crisis']['se']:.3f}"
    m["epsTrend"] = f2(cr["elasticity_dju_pre_crisis_trend"]["coef"])
    m["epsNoCovid"] = f2(cr["elasticity_dju_pre_crisis_without_2020"]["coef"])
    m["epsAll"] = f2(cr["elasticity_dju_all_years_crisis_terms"]["coef"])
    m["dpeHeatShare"] = pct(t["dpe_heating_share_of_5_uses_median"])
    m["heatShareLo"], m["heatShareHi"] = pct(cr["elasticity_dju_pre_crisis"]["coef"]), pct(
        cr["elasticity_dju_pre_crisis_without_2020"]["coef"])
    # thermo: marginal theta
    th = t["theta"]
    m["thetaAll"], m["thetaSe"] = f2(th["coef"]), f"{th['se']:.3f}"
    m["thetaLo"], m["thetaHi"] = f2(th["coef"] - 1.96 * th["se"]), f2(th["coef"] + 1.96 * th["se"])
    m["thetaHub"] = f2(t["theta_huber"])
    for lab in LABELS:
        tl = t["theta_by_label"][lab]
        m[f"theta{lab}"] = f2(tl["theta"])
        m[f"theta{lab}lo"], m[f"theta{lab}hi"] = f2(tl["ci_lo"]), f2(tl["ci_hi"])
    al = t["alternatives"]
    m["thetaNaive"], m["thetaNaiveSe"] = f2(al["naive_building_fe_all_years"]["coef"]), f"{al['naive_building_fe_all_years']['se']:.3f}"
    m["thetaPre"], m["thetaPreSe"] = f2(al["pre_crisis_2018_2021"]["coef"]), f"{al['pre_crisis_2018_2021']['se']:.3f}"
    m["thetaLvl"], m["thetaLvlSe"] = f2(al["post_x_pre_level_control"]["coef"]), f"{al['post_x_pre_level_control']['se']:.3f}"
    se = t["sensitivity"]
    m["thetaBaseSixteen"] = f2(se["dju_base16"]["theta"])
    m["thetaFlagged"] = f2(se["incl_flagged_years"]["theta"])
    m["thetaRefMean"] = f2(se["dju_ref_panel_mean"]["theta"])
    assert cr["crisis_2022_23_log"]["coef"] < 0 and cr["after_2024_25_log"]["coef"] < 0  # text says "fell by"
    m["crisisCut"], m["afterCut"] = pct(-cr["crisis_2022_23_log"]["coef"]), pct(-cr["after_2024_25_log"]["coef"])
    m["postHeatShare"], m["postHeatShareSe"] = f3(cr["post_x_pred_heat_share_log"]["coef"]), f3(
        cr["post_x_pred_heat_share_log"]["se"])
    pl = cr["post_x_label_log"]
    m["postLabelMin"] = f3(min(v["coef"] for v in pl.values()))
    m["postLabelMax"] = f3(max(v["coef"] for v in pl.values()))
    m["postLabelSeMax"] = f3(max(v["se"] for v in pl.values()))
    # per-building EB
    pb = t["per_building"]
    m["nPerBuilding"] = n(pb["n"])
    m["ebMedian"] = f2(pb["realization_eb_median"])
    m["ebQlo"], m["ebQhi"] = f2(pb["realization_eb_q25_q75"][0]), f2(pb["realization_eb_q25_q75"][1])
    m["ebBelowHalf"] = pct(pb["share_eb_below_half"])
    m["ebWeight"] = f2(pb["mean_shrinkage_weight"])
    for lab in LABELS:
        m[f"eb{lab}"] = f2(pb["realization_eb_median_by_label"][lab])
    ba = pb["realization_eb_median_by_arrondissement"]
    lo, hi = min(ba, key=ba.get), max(ba, key=ba.get)
    m["ebArrMin"], m["ebArrMinName"] = f2(ba[lo]), lo
    m["ebArrMax"], m["ebArrMaxName"] = f2(ba[hi]), hi
    # end uses (cross-section, EIV)
    co = e["coefficients"]
    m["eivHeat"] = f2(e["beta_heat_eiv_2024_normal_weather"])
    m["eivHeatLo"], m["eivHeatHi"] = f2(e["beta_heat_eiv_2024_ci_normal_weather"][0]), f2(
        e["beta_heat_eiv_2024_ci_normal_weather"][1])
    m["eivHeatRaw"] = f2(e["beta_heat_eiv_2024"])
    m["eivHeatSpecTwo"] = f2(e["beta_heat_spec_ii_eiv_normal_weather"])
    m["olsHeat"] = f2(e["beta_heat_ols_2024"])
    m["hubHeat"] = f2(co["i_end_uses_heat"]["huber"])
    m["eivYearLo"], m["eivYearHi"] = f2(e["beta_heat_normal_weather_range_over_years"][0]), f2(
        e["beta_heat_normal_weather_range_over_years"][1])
    m["eivHw"] = f2(co["i_end_uses_hot_water"]["eiv"])
    m["eivHwLo"], m["eivHwHi"] = f2(co["i_end_uses_hot_water"]["eiv_ci_lo"]), f2(co["i_end_uses_hot_water"]["eiv_ci_hi"])
    m["corrLightSurf"], m["corrHwSurf"], m["corrHeatSurf"] = (f2(e["corr_lighting_surface"]),
                                                             f2(e["corr_hot_water_surface"]), f2(e["corr_heat_surface"]))
    m["nBoot"] = str(e["n_boot"])
    # mixture of regressions
    m["mrN"] = n(mr["n_buildings"])
    m["mrK"], m["mrKbic"], m["mrKmax"] = str(mr["k_chosen"]), str(mr["k_lowest_bic"]), str(mr["k_max"])
    m["mrSeeds"] = str(mr["n_seeds"])
    ari = mr["selection"]["ari_mean"]
    m["mrAriK"] = f2(ari[mr["k_chosen"] - 1])
    m["mrAriKbic"] = f2(ari[mr["k_lowest_bic"] - 1])
    m["mrAriThree"] = f2(ari[2])
    regs = mr["regimes"]
    bh = [v["beta_heat"] for v in regs.values()]
    sg = [v["sigma"] for v in regs.values()]
    m["mrBetaMin"], m["mrBetaMax"] = f2(min(bh)), f2(max(bh))
    m["mrSigmaMin"], m["mrSigmaMax"] = f2(min(sg)), f2(max(sg))
    for i, v in regs.items():
        wd = WORDS[int(i) + 1]
        m[f"mr{wd}Share"] = pct(v["share"])
        m[f"mr{wd}Beta"] = f2(v["beta_heat"])
        m[f"mr{wd}Sigma"] = f2(v["sigma"])
        m[f"mr{wd}Meas"] = f"{v['meas_median']:.1f}"
        m[f"mr{wd}Surf"] = f"{v['surface_median']:.0f}"
        m[f"mr{wd}Old"] = pct(v["share_pre1948"])
        m[f"mr{wd}Good"] = pct(v["share_C_or_better"])
    m["mrPost"] = pct(mr["share_posterior_ge_09"])
    ws = mr["with_surface"]
    m["mrSurfK"] = str(ws["k_chosen"])
    m["mrSurfBetaLo"], m["mrSurfBetaHi"] = f2(min(ws["beta_heat"])), f2(max(ws["beta_heat"]))
    val = mr["validation"]
    m["mrSimLo"], m["mrSimHi"] = f"{val['sim_recovered_heat_slopes'][0]:.3f}", f"{val['sim_recovered_heat_slopes'][1]:.3f}"
    sh = mr["share_by_arrondissement"]
    last = f"R{mr['k_chosen']}"
    vals = [row[last] for row in sh.values()]
    m["mrMapLo"], m["mrMapHi"] = pct(min(vals)), pct(max(vals))
    # V6 measurement-error model
    me = r["measerr"]
    m["meReissued"] = n(me["flats"]["n_reissued_dropped"])
    m["meCoverage"], m["meFpc"] = pct(me["coverage_median"]), pct(me["fpc_median"])
    m["meRelHeat"], m["meRelHeatNoFpc"] = f2(me["reliability_spec_i_fpc"]["heat"]), f2(
        me["reliability_spec_i_no_fpc"]["heat"])
    hw = me["heat_normal_weather"]
    names = {"OLS (naive)": "Ols", "MoM, no FPC (V3 + dedup)": "NoFpc", "MoM": "Mom", "ML (EM)": "Ml",
             "SIMEX": "Simex", "Split-half IV": "Iv", "Split-half IV, FPC-adjusted": "IvFpc"}
    for spec, tag in (("i_end_uses", "Pool"), ("iii_end_uses_period", "Per")):
        for est, nm in names.items():
            v = hw[spec][est]
            m[f"me{nm}{tag}"] = f2(v["coef"])
            m[f"me{nm}{tag}lo"], m[f"me{nm}{tag}hi"] = f2(v["ci"][0]), f2(v["ci"][1])
    st = {s["step"]: s for s in me["steps"] if s["spec"] == "i_end_uses"}
    m["meStepVthree"] = f2(st["V3 as published"]["mom_normal_weather"])
    m["meStepDedup"] = f2(st["+ drop re-issued DPEs"]["mom_normal_weather"])
    m["meStepFpc"] = f2(st["+ FPC"]["mom_normal_weather"])
    m["meStepPeriod"] = f2(st["+ FPC + period controls"]["mom_normal_weather"])
    m["meStepOld"] = f2(st["+ FPC, pre-1948 buildings only"]["mom_normal_weather"])
    tot = me["total_slope"]
    m["meTotFpc"], m["meTotNoFpc"] = f2(tot["mom_fpc"]), f2(tot["mom_no_fpc"])
    m["meTotLo"], m["meTotHi"] = f2(tot["mom_fpc_ci"][0]), f2(tot["mom_fpc_ci"][1])
    m["meTotSb"] = f2(tot["v1_spearman_brown"])
    for lab in "CDE":  # F and G: CIs too wide to report a point estimate
        bl = me["heat_by_label_period"][lab]
        m[f"meLab{lab}"] = f2(bl["heat_mom_period"])
        m[f"meLab{lab}lo"], m[f"meLab{lab}hi"] = f2(bl["ci"][0]), f2(bl["ci"][1])
    m["meYearLo"], m["meYearHi"] = f2(me["heat_by_year_period_range"][0]), f2(me["heat_by_year_period_range"][1])
    cc = [c for c in me["coverage_check"] if c["subset"] == "all, period controls" and c["estimator"] == "MoM (FPC)"]
    for c in cc:
        m[f"meCov{c['coverage'].capitalize()}"] = f2(c["heat_normal_weather"])
    # V4 re-run on corrected inputs (mixture of regressions, variant C = calibrated regressors + period controls)
    mc = r["mixreg_corrected"]
    m["mrcN"] = n(mc["n_buildings"])
    m["mrcKOne"], m["mrcMomSame"] = f2(mc["k1_heat_slope"]["C"] / mc["dju_2024_rel_normal"]), f2(
        mc["k1_v6_moments_same_sample"] / mc["dju_2024_rel_normal"])
    sel = mc["selection"]["C"]
    m["mrcK"] = str(sel["k_chosen"])
    m["mrcPost"] = pct(sel["share_posterior_ge_09"])
    for i, reg in enumerate(mc["regimes"]["C"]):
        wd = WORDS[i + 1]
        m[f"mrc{wd}Share"] = pct(reg["share"])
        m[f"mrc{wd}Beta"] = f2(reg["beta_heat_normal_weather"])
        m[f"mrc{wd}Sigma"] = f2(reg["sigma"])
        m[f"mrc{wd}Surf"] = f"{reg['surface_median']:.0f}"
        m[f"mrc{wd}Old"] = pct(reg["share_pre1948"])
    regA = mc["regimes"]["A"]
    m["mrcRawMin"] = f2(min(x["beta_heat_normal_weather"] for x in regA))
    m["mrcRawMax"] = f2(max(x["beta_heat_normal_weather"] for x in regA))
    bf = sel["best_fit_by_k"]
    m["mrcUnstableFourMax"] = f2(max(bf["4"]["beta_heat_normal_weather"]))
    m["mrcUnstableFiveMax"] = f2(max(bf["5"]["beta_heat_normal_weather"]))
    i5 = bf["5"]["beta_heat_normal_weather"].index(max(bf["5"]["beta_heat_normal_weather"]))
    m["mrcUnstableFiveShare"] = pct(bf["5"]["share"][i5], 1)
    # v3 R1: panel theta corrected for measurement error
    tm = r["theta_me"]
    st = {k[0]: v for k, v in tm["steps"].items()}
    for key, tag in (("1", "Pub"), ("2", "Mean"), ("3", "Corr"), ("4", "Rc"), ("6", "Uses"), ("7", "Size")):
        m[f"tme{tag}"] = f2(st[key]["all"]["theta"])
        m[f"tme{tag}lo"], m[f"tme{tag}hi"] = f2(st[key]["all"]["ci"][0]), f2(st[key]["all"]["ci"][1])
    for lab in LABELS:
        m[f"tmeCorr{lab}"], m[f"tmeSize{lab}"] = f2(st["3"][lab]["theta"]), f2(st["7"][lab]["theta"])
    m["tmeRel"] = f2(tm["reliability_eff_all"])
    sz = [v for k, v in tm["other_coefficients"].items() if k.startswith("7")][0]["surface"]
    m["tmeSurf"] = f"{sz['coef']:.0f}"
    m["tmeSurflo"], m["tmeSurfhi"] = f"{sz['ci'][0]:.0f}", f"{sz['ci'][1]:.0f}"
    m["tmeImplied"], m["tmeVtwoHeat"] = n(round(tm["implied_heating_kwh_per_home_at_median_surface"], -1)), n(
        round(tm["v2_measured_heating_kwh_per_home"], -1))
    m["tmeSurfMed"] = f"{tm['surface_median_panel_m2']:.0f}"
    # v3 R1b: checks of the size finding
    sc = r["size_check"]
    ex = sc["heat_surface_surface_exact"]
    m["scHeatSurfExact"], m["scSurfSurfExact"] = f2(ex["heat"]["coef"]), f"{ex['surface']['coef']:.0f}"
    m["scCorr"], m["scVif"] = f2(sc["collinearity"]["corr_fe_residualised"]), f2(sc["collinearity"]["vif"])
    im = sc["intensity_model_corrected"]
    m["scInt"] = f2(im["intensity_realisation"]["coef"])
    m["scIntlo"], m["scInthi"] = f2(im["intensity_realisation"]["ci"][0]), f2(im["intensity_realisation"]["ci"][1])
    m["scIntSurf"] = f"{im['surface_at_mean_intensity']['coef']:.0f}"
    for lab, v in sc["by_label"].items():
        m[f"scResp{lab}"] = f"{v['coef']:.0f}"
        m[f"scResp{lab}lo"], m[f"scResp{lab}hi"] = f"{v['ci_lo']:.0f}", f"{v['ci_hi']:.0f}"
        m[f"scPred{lab}"] = f"{v['pred_heat_intensity_median']:.0f}"
        m[f"scRatio{lab}"] = pct(v["ratio_response_to_predicted"])
    # v3 R2: robustness of the average realisation / heating share, Enedis check
    ar = r["avg_robust"]
    m["arEpsLo"], m["arEpsHi"] = f2(ar["elasticity_identified_range"][0]), f2(ar["elasticity_identified_range"][1])
    m["arPairLo"], m["arPairHi"] = f2(ar["elasticity_identified_pairs_range"][0]), f2(
        ar["elasticity_identified_pairs_range"][1])
    m["arRealLo"], m["arRealHi"] = pct(ar["realisation_identified_range"][0]), pct(ar["realisation_identified_range"][1])
    sr = ar["surface_route"]
    m["arSurfShare"] = pct(sr["all"]["heating_share"])
    m["arSurfSharelo"], m["arSurfSharehi"] = pct(sr["all"]["heating_share_ci"][0]), pct(sr["all"]["heating_share_ci"][1])
    m["arSurfReal"] = pct(sr["all"]["realisation"])
    m["arSurfReallo"], m["arSurfRealhi"] = pct(sr["all"]["realisation_ci"][0]), pct(sr["all"]["realisation_ci"][1])
    m["arSurfHeat"] = n(round(sr["all"]["heating_kwh_per_home"], -1))
    for lab in LABELS:
        m[f"arSurfReal{lab}"] = pct(sr[lab]["realisation"])
    m["arEnLo"], m["arEnHi"] = pct(ar["enedis_share_elec_pre_crisis_range"][0]), pct(ar["enedis_share_elec_pre_crisis_range"][1])
    m["arEnHeatLo"], m["arEnHeatHi"] = pct(ar["enedis_share_heating_only_pre_crisis_range"][0]), pct(
        ar["enedis_share_heating_only_pre_crisis_range"][1])
    m["arEnNonLo"], m["arEnNonHi"] = pct(ar["enedis_share_nonelec_pre_crisis_range"][0]), pct(
        ar["enedis_share_nonelec_pre_crisis_range"][1])
    m["arEnAllLo"], m["arEnAllHi"] = pct(ar["enedis_share_elec_all_years_range"][0]), pct(
        ar["enedis_share_elec_all_years_range"][1])
    m["arEnIris"] = n(ar["enedis_n_iris"])
    # v3 R4: crisis context (drops as positive magnitudes, within-building, net of weather)
    cc = r["crisis_context"]["series"]
    main_, lo_, hi_ = (cc[f"all: {k}"] for k in ("main (all 4 pre-crisis years)", "low (without 2021)",
                                                  "high (without 2020)"))
    bal = cc["balanced: main (all 4 pre-crisis years)"]
    for tag, key in (("Early", "change_2022_23"), ("Late", "change_2024_25")):
        m[f"ccDrop{tag}"] = pct(-main_[key], 1)
        m[f"ccDrop{tag}Lo"], m[f"ccDrop{tag}Hi"] = pct(-hi_[key], 1), pct(-lo_[key], 1)
        m[f"ccDrop{tag}Bal"] = pct(-bal[key], 1)
    for y, word in (("2022", "TwentyTwo"), ("2023", "TwentyThree"), ("2024", "TwentyFour"), ("2025", "TwentyFive")):
        m[f"ccDrop{word}"] = pct(-main_["by_year_pct"][y], 1)
    m["ccDjuPre"] = n(r["crisis_context"]["dju_mean_2018_21"])
    m["ccDjuPost"] = n(r["crisis_context"]["dju_mean_2022_25"])
    # v3 H: heterogeneity of the weather response per m2
    ht = r["hetero"]

    def pp(x, d=2):  # share 0-1 -> signed percentage points / percent number without the % sign
        return f"{100 * x:.{d}f}".replace("-", "\\ensuremath{-}")
    m["htN"], m["htUnstable"] = n(ht["n_buildings"]), n(ht["n_unstable_dropped"])
    m["htAnchor"], m["htAnchorRB"] = f"{ht['anchor_in_sample']:.1f}", f"{ht['anchor_gamma_r1b']:.1f}"
    m["htSignal"], m["htSignalModel"] = pct(ht["target"]["signal_share"]), pct(ht["target"]["signal_share_model"])
    m["htSignalSd"] = f"{ht['target']['signal_sd']:.0f}"
    m["htRBuildLoc"] = pp(ht["cv"]["building + location"]["r2_oof"]) + "\\%"
    m["htRAll"] = pp(ht["cv"]["building + location + DPE"]["r2_oof"]) + "\\%"
    m["htRDpe"] = pp(ht["cv"]["DPE only"]["r2_oof"]) + "\\%"
    kt = ht["key_test"]
    m["htDelta"], m["htDeltaLo"], m["htDeltaHi"] = pp(kt["delta_r2_dpe"]), pp(kt["delta_r2_dpe_ci"][0]), pp(
        kt["delta_r2_dpe_ci"][1])
    m["htCorrNoTwenty"] = f2(ht["checks"]["without_2020"]["corr_gamma_with_main"])
    lc = ht["linear_check"]
    m["htLinInt"], m["htLinIntSe"] = f"{lc['pred_heat_kwh_m2']['coef_per_sd']:.1f}", f"{lc['pred_heat_kwh_m2']['se']:.1f}"
    m["htLinLab"], m["htLinLabSe"] = pp(lc["label_num"]["coef_per_sd"] / 100, 1), f"{lc['label_num']['se']:.1f}"
    # v3 conformal prediction intervals (CV+ in T5's spatial CV)
    cf = r["conformal"]
    words = {"b": "Build", "dpe": "Dpe", "surf": "Surf"}
    for mod, word in words.items():
        for lvl, lw in (("90", "Ninety"), ("80", "Eighty")):
            s = cf["summary"][f"{mod}_{lvl}"]
            m[f"cf{word}Cov{lw}"] = pct(s["coverage"], 1)
            m[f"cf{word}Width{lw}"] = n(s["median_width_kwh"])
        s = cf["summary"][f"{mod}_90"]
        m[f"cf{word}LoRatio"], m[f"cf{word}HiRatio"] = f2(s["median_lo_ratio"]), f2(s["median_hi_ratio"])
        lo, hi = cf["label_coverage_range_90"][mod]
        m[f"cf{word}LabMin"], m[f"cf{word}LabMax"] = pct(lo, 1), pct(hi, 1)
    m["cfWidthCutDpe"] = pct(cf["width_reduction_b_vs_dpe_90"])
    m["cfWidthCutSurf"] = pct(cf["width_reduction_b_vs_surf_90"])
    m["cfDpeCovC"] = pct(cf["by_label_90"]["dpe"]["C"]["coverage"], 1)
    return m


def spct(x) -> str:  # percent with a LaTeX minus sign
    return pct(x).replace("-", "\\ensuremath{-}")


def f0(x) -> str:
    return f"{x:.0f}".replace("-", "\\ensuremath{-}")


def build_audit() -> dict[str, str]:
    """Macros of the final report from the audit checks, the France check and the Paris check by year set."""
    r = results_io.load()
    a = r["audit_checks"]
    m = {}
    # boosting against fair baselines
    bb = a["boosting_baselines"]
    for key, tag in (("dpe_total_and_surface", "TotSurf"), ("lgbm_dpe_outputs", "DpeOut"), ("lgbm_building_and_dpe", "All")):
        m[f"auMae{tag}"], m[f"auRsq{tag}"] = n(bb[key]["mae_kwh"]), f2(bb[key]["r2"])
    m["auFairGain"] = pct(bb["lgbm_dpe_outputs"]["b_building_better_by"])
    m["auAddGain"] = pct(1 - bb["lgbm_building_and_dpe"]["mae_kwh"] / bb["b_building"]["mae_kwh"])
    # label from one half of the flats, prediction from the other
    sh = a["split_half"]
    for lab in LABELS:
        m[f"auSplit{lab}"] = f2(sh["by_label"][lab]["other_half"])
    m["auMech"] = pct(sh["share_of_same_half_drop_that_is_mechanical"])
    # dependence on 2020 and 2021
    wv = a["weather_variance_share_by_year"]
    m["auCovidVar"] = pct(wv["2020"] + wv["2021"])
    for year, tag in (("2020", "Twenty"), ("2021", "TwentyOne")):
        yd = a["year_drops"][f"without {year}"]
        m[f"auRespNo{tag}"] = f0(yd["response_per_m2"])
        m[f"auIntNo{tag}"] = f2(yd["intensity_realisation"])
        m[f"auIntNo{tag}lo"], m[f"auIntNo{tag}hi"] = f2(yd["intensity_ci_lo"]), f2(yd["intensity_ci_hi"])
    # year as the unit of observation
    yl = a["year_level"]["all years"]
    v = yl["response per m2"]
    m["auYrResp"], m["auYrResplo"], m["auYrResphi"] = f0(v["slope"]), f0(v["ci_lo"]), f0(v["ci_hi"])
    v = yl["slope of the label responses on predicted"]
    m["auYrSlope"], m["auYrSlopelo"], m["auYrSlopehi"] = f2(v["slope"]), f2(v["ci_lo"]), f2(v["ci_hi"])
    # heating share: DPE (1.5 MWh per home of other uses), one year left out, Enedis load curves 2018-2025
    m["auDpeShareAll"] = pct(a["heating_share"]["dpe_by_non_dpe_use_kwh"]["1500"]["dpe_heating_share_median"])
    m["auShareLo"], m["auShareHi"] = (spct(x) for x in a["single_year_out_range"]["heating_share"])
    en = [v["share_elec_heating_only"] for y, v in r["avg_robust"]["enedis"].items() if int(y) >= 2018]
    m["auEnLo"], m["auEnHi"] = pct(min(en)), pct(max(en))
    m["auPlanned"] = f2(a["planned_panel_model"]["crisis_dummy_2022_23"]["coef"])
    # between buildings at a fixed flat size (cross-section with surface and period controls)
    v = r["measerr"]["heat_normal_weather"]["iv_heat_aux_surface_period"]["MoM"]
    m["auBetween"], m["auBetweenlo"], m["auBetweenhi"] = f2(v["coef"]), f2(v["ci"][0]), f2(v["ci"][1])
    lo, hi = r["descriptive"]["cae_comparison"]["C_to_G_meas_median_change_ci"]
    m["auCmeasLo"], m["auCmeasHi"] = pct(lo), pct(hi)
    bl = r["size_check"]["by_label"]
    m["auPredRatio"] = f"{bl['G']['pred_heat_intensity_median'] / bl['C']['pred_heat_intensity_median']:.1f}"
    # address change of 2021: corrected response in the buildings with the same number of homes in 2018-2021
    same = next(x for x in a["address_change"] if x["corrected"] and x["sample"] == "same number of homes 2018-2021")
    m["auAddr"] = f0(same["response_per_m2"])
    # sections written by src/france (not part of run_all; the committed results.json has them)
    if "france" in r and "paris_year_check" in r:
        # slope of the label responses on the prediction, worst case over all year sets
        rows = r["paris_year_check"]["rows"].values()
        m["auSlopeMax"] = f2(max(v["slope_ci_hi"] for v in rows))
        m["auSlopeWorst"] = f2(max(v["slope_on_predicted"] for v in rows))
        m["frDeps"], m["frPanel"] = n(r["france"]["n_departments_kept"]), n(r["france"]["n_panel_kept"])
    else:
        print("France sections missing in results.json: the report needs src/france (see README)")
    return m


def main() -> None:
    v0, v2, au = build_v0(), build(), build_audit()
    clash = (set(v0) & set(v2)) | (set(au) & (set(v0) | set(v2)))
    assert not clash, f"macro names used twice: {clash}"
    OUT.parent.mkdir(exist_ok=True)
    lines = ["% Generated by src/report/report_numbers.py from results/results.json. Do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in {**v0, **v2, **au}.items()]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{len(v0)} v0 + {len(v2)} v2 + {len(au)} audit macros -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
