"""R1 (v3): correct the panel theta (V2) for measurement error in the building's predicted heating.

V2's main model:  kWh_bt = alpha_{b,period} + gamma_t + theta * predHeat_b * DJU_t / DJU_ref + e_bt.
With building x period and year fixed effects, theta is identified from predHeat_b * d_bt, d_bt = DJU_t / DJU_ref
demeaned within the building-period. predHeat_b is the same noisy building value as in the cross-section
(xbar_b = xi_b + u_b), so the regressor carries the error u_b * d_bt and theta is attenuated as well.

Steps (one change at a time):
  1. V2 as published: regressor = building MEDIAN of the flats' predicted heating (reproduced exactly).
  2. Regressor = V6 building MEAN (re-issued DPEs dropped), still uncorrected. Needed because the error variance of
     a mean is known (FPC * S_b / n_b), that of a median is not.
  3. Moment correction (main):  theta = sum x~ y~ / (sum x~^2 - sum_b Omega_b sum_t d~_bt^2), x~, y~ = two-way FE
     residuals (within building-period, then year dummies partialled out, Frisch-Waugh). The year-FE projection of the
     error term is O(1/N) and ignored. By label: the same with one column per label (matrix version).
  4. Regression calibration: xbar_b -> mu_g + T / (T + Omega_b) (xbar_b - mu_g) within construction-period groups
     (V6), then the plain FE regression.
CIs: building-cluster bootstrap on per-building sums (FE residuals and the calibration are held fixed).
Caveat for the label split: labels come from the same flats' DPEs, so within a label the error need not be
independent of the true value; the by-label correction is approximate (same caveat as V6's by-label estimates).

Outputs: results/theta_me.csv, figures/additional/v3_triangulation.png (full, appendix), figures/v3_triangulation_report.png
(report variant, P3), section "theta_me" of results/results.json.
"""
import json

import numpy as np
import pandas as pd

from src import results_io
from src.config import RESULTS, SEED
from src.plotstyle import OKABE_ITO, plt, save
from src.explain import measerr as me
from src.explain.thermo import LABELS, add_weather, load_panel

N_BOOT = 1000


def fe_resid(d: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Two-way FE residuals: within building x period, then partial out within-transformed year dummies."""
    Y = d[cols] - d.groupby("bp")[cols].transform("mean")
    D = pd.get_dummies(d.year, prefix="y", drop_first=True, dtype=float)
    D = D - D.groupby(d.bp.to_numpy()).transform("mean")
    Dm, Ym = D.to_numpy(), Y.to_numpy()
    return Ym - Dm @ np.linalg.lstsq(Dm, Ym, rcond=None)[0]


def cluster_sums(d: pd.DataFrame, X: np.ndarray, y: np.ndarray, corr: np.ndarray | None = None):
    """Per-building X'X (k x k), X'y (k) and the error correction (k x k, diagonal blocks)."""
    codes, keys = pd.factorize(d.key)
    k = X.shape[1]
    XX = np.zeros((len(keys), k, k))
    np.add.at(XX, codes, X[:, :, None] * X[:, None, :])
    Xy = np.zeros((len(keys), k))
    np.add.at(Xy, codes, X * y[:, None])
    Cb = np.zeros((len(keys), k, k))
    if corr is not None:
        np.add.at(Cb, codes, corr)
    return XX, Xy, Cb, keys


def solve(XX, Xy, Cb, idx=None):
    if idx is not None:
        XX, Xy, Cb = XX[idx], Xy[idx], Cb[idx]
    return np.linalg.solve(XX.sum(0) - Cb.sum(0), Xy.sum(0))


def boot(XX, Xy, Cb, rng):
    n = len(XX)
    reps = np.array([solve(XX, Xy, Cb, rng.integers(0, n, n)) for _ in range(N_BOOT)])
    return np.percentile(reps, 2.5, axis=0), np.percentile(reps, 97.5, axis=0), reps.std(0)


def fit(d: pd.DataFrame, xcols: dict, omega: np.ndarray | None, labels: bool, rng) -> pd.DataFrame:
    """theta with several end uses x DJU. xcols: {variable: column in d}; heating is split by label if labels=True,
    the other end uses are pooled. omega: per-building error covariance (n_buildings x k x k, same variable order,
    rows aligned with d.key via d['bidx']) or None (uncorrected). Returns the heating coefficients."""
    d = d[d.label.isin(LABELS)].copy() if labels else d.copy()
    dd = (d.dju / d.ref).to_numpy()
    vars_ = list(xcols)
    cols, var_of, grp_of = [], [], []
    for v in vars_:
        groups = LABELS if (labels and v == "heat") else [None]
        for gname in groups:
            ind = np.ones(len(d), bool) if gname is None else (d.label == gname).to_numpy()
            name = f"x_{v}" + ("" if gname is None else f"_{gname}")
            d[name] = d[xcols[v]].to_numpy() * dd * ind
            cols.append(name), var_of.append(vars_.index(v)), grp_of.append(ind)
    R = fe_resid(d, ["kwh_per_home"] + cols)
    y, X = R[:, 0], R[:, 1:]
    corr = None
    if omega is not None:
        dt = pd.Series(dd, index=d.index) - pd.Series(dd, index=d.index).groupby(d.bp).transform("mean")
        Ob = omega[d.bidx.to_numpy()]  # n_rows x k x k
        Gm = np.column_stack(grp_of).astype(float)
        V = np.array(var_of)
        corr = Ob[:, V][:, :, V] * (Gm[:, :, None] * Gm[:, None, :]) * (dt.to_numpy() ** 2)[:, None, None]
    XX, Xy, Cb, _ = cluster_sums(d, X, y, corr)
    est = solve(XX, Xy, Cb)
    lo, hi, sd = boot(XX, Xy, Cb, rng)
    heat_idx = [i for i, c in enumerate(cols) if c.startswith("x_heat")]
    names = LABELS if labels else ["all"]
    out = pd.DataFrame({"group": names, "theta": est[heat_idx], "ci_lo": lo[heat_idx], "ci_hi": hi[heat_idx],
                        "se_boot": sd[heat_idx]})
    if omega is not None:
        out["reliability_eff"] = 1 - np.diag(Cb.sum(0))[heat_idx] / np.diag(XX.sum(0))[heat_idx]
    others = {c[2:]: {"coef": est[i], "ci": [lo[i], hi[i]], "se_boot": sd[i]}
              for i, c in enumerate(cols) if not c.startswith("x_heat")}
    return out, others


def main() -> None:
    rng = np.random.default_rng(SEED)
    r = json.loads((RESULTS / "results.json").read_text())
    w = r["weather"]
    dju = {int(k): v for k, v in w["dju_by_year"].items()}
    ref = w["dju_normal_1991_2020"]
    d = add_weather(load_panel(), dju, ref)
    d["ref"] = ref

    # V6 building table: dedup means of the predicted end uses, their error covariance (FPC), calibrated heating
    flats, _ = me.flats(dedup=True)
    m, S = me.building_table(flats)
    Ssh = me.shrink_cov(m, S)
    U4 = ["heat", "hot_water", "lighting", "aux", "surface"]
    O_raw, O_sh = me.omega(m, S, U4, True), me.omega(m, Ssh, U4, True)
    bad = np.isnan(O_raw).any(axis=(1, 2))
    O4 = np.where(bad[:, None, None], O_sh, O_raw)  # n = 1 after dedup: shrunk value
    g = m.period.map(me.PERIOD_GROUPS)
    mu = m.heat.groupby(g).transform("mean")
    T = ((m.heat - mu) ** 2).sum() / (len(m) - g.nunique()) - O_sh[:, 0, 0].mean()
    cal = mu + T / (T + O_sh[:, 0, 0]) * (m.heat - mu)
    add = m[U4].rename(columns=lambda c: f"{c}_mean").reset_index()  # surface in m2 (coefficient: kWh per m2)
    add["heat_cal"] = cal.to_numpy()
    add["bidx"] = np.arange(len(m))
    d = d.merge(add, on="key", how="inner")
    # every panel building must have a V6 value (inner merge must not drop any)
    assert d.key.nunique() == r["panel"]["n_buildings_panel"], (d.key.nunique(), r["panel"]["n_buildings_panel"])

    H = {"heat": "heat_mean"}
    HS = {"heat": "heat_mean", "surface": "surface_mean"}
    E4 = {"heat": "heat_mean", "hot_water": "hot_water_mean", "lighting": "lighting_mean", "aux": "aux_mean"}
    steps = (("1 V2 as published (median)", {"heat": "pred_heat_kwh"}, None),
             ("2 building mean (dedup), uncorrected", H, None),
             ("3 mean, moment-corrected (pre-specified V2 spec)", H, O4[:, :1, :1]),
             ("4 regression calibration", {"heat": "heat_cal"}, None),
             ("5 + other end uses x DJU, uncorrected", E4, None),
             ("6 + other end uses x DJU, moment-corrected (like the cross-section)", E4, O4[:, :4, :4]),
             ("7 + surface x DJU, moment-corrected (size held fixed)", HS, O4[:, [0, 4]][:, :, [0, 4]]))
    rows, others = [], {}
    for step, xcols, omega in steps:
        for labels in (False, True):
            t, oth = fit(d, xcols, omega, labels, rng)
            t.insert(0, "step", step)
            rows.append(t)
            if not labels and oth:
                others[step] = oth
    tab = pd.concat(rows, ignore_index=True)
    tab.to_csv(RESULTS / "theta_me.csv", index=False)
    pd.set_option("display.width", 200)
    print(tab.round(4).to_string(index=False))

    pub = r["thermo"]["theta"]["coef"]
    rep = tab[(tab.step.str.startswith("1")) & (tab.group == "all")].theta.iat[0]
    assert abs(rep - pub) < 1e-4, f"published theta not reproduced: {rep} vs {pub}"

    def get(step, grp, col="theta"):
        return tab[(tab.step.str.startswith(step)) & (tab.group == grp)][col].iat[0]

    mx = r["measerr"]
    xs = {"naive": mx["heat_normal_weather"]["iii_end_uses_period"]["OLS (naive)"],
          "corrected": mx["heat_normal_weather"]["iii_end_uses_period"]["MoM"]}
    fig(tab, xs, mx["heat_by_label_period"])
    fig_report(tab, xs, mx["heat_normal_weather"]["iv_heat_aux_surface_period"]["MoM"])
    results_io.update("theta_me", {
        "n_buildings": int(d.key.nunique()), "n_building_years": len(d), "n_boot": N_BOOT,
        "reproduced_published_theta": rep, "T_between_heat_kwh2": T,
        "steps": {s: {grp: {"theta": get(s[0], grp), "ci": [get(s[0], grp, "ci_lo"), get(s[0], grp, "ci_hi")],
                            "se_boot": get(s[0], grp, "se_boot")} for grp in ["all"] + LABELS}
                  for s in tab.step.unique()},
        "reliability_eff_all": get("3", "all", "reliability_eff"),
        "reliability_eff_by_label": {lab: get("3", lab, "reliability_eff") for lab in LABELS},
        "theta_corrected": get("3", "all"), "theta_corrected_ci": [get("3", "all", "ci_lo"), get("3", "all", "ci_hi")],
        "theta_rc": get("4", "all"), "other_coefficients": others,
        "corr_heat_surface_building_means": float(m[["heat", "surface"]].corr().iat[0, 1]),
        # plausibility: weather-driven heating per home implied by the surface coefficient, at the panel's median
        # building surface, vs V2's measured average heating (elasticity route)
        "surface_median_panel_m2": float(d.drop_duplicates("key").surface_mean.median()),
        "implied_heating_kwh_per_home_at_median_surface":
            others[[k for k in others if k.startswith("7")][0]]["surface"]["coef"]
            * float(d.drop_duplicates("key").surface_mean.median()),
        "v2_measured_heating_kwh_per_home": r["thermo"]["average_realisation"]["pre_crisis"]["all"][
            "measured_heating_kwh_per_home"],
        "cross_section_corrected_period": xs["corrected"], "cross_section_naive_period": xs["naive"],
    })


def fig(tab: pd.DataFrame, xs: dict, xs_lab: dict) -> None:
    f, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 3.1), gridspec_kw={"width_ratios": [1.15, 1]})
    rows = [("Over time (panel θ)", None, None, None),
            ("  uncorrected, as published", tab, "1", OKABE_ITO["grey"]),
            ("  corrected (moments)", tab, "3", OKABE_ITO["blue"]),
            ("  corrected (calibration)", tab, "4", OKABE_ITO["blue"]),
            ("  + other end uses × DJU", tab, "6", OKABE_ITO["sky"]),
            ("  + surface × DJU", tab, "7", OKABE_ITO["sky"]),
            ("Between buildings (V6, period ctrl.)", None, None, None),
            ("  uncorrected", xs["naive"], None, OKABE_ITO["grey"]),
            ("  corrected (moments)", xs["corrected"], None, OKABE_ITO["vermillion"])]
    yy = np.arange(len(rows))[::-1]
    for y0, (lab, src, step, c) in zip(yy, rows):
        if src is None:
            continue
        if isinstance(src, pd.DataFrame):
            s = src[(src.step.str.startswith(step)) & (src.group == "all")].iloc[0]
            b, lo, hi = s.theta, s.ci_lo, s.ci_hi
        else:
            b, (lo, hi) = src["coef"], src["ci"]
        a1.plot([lo, hi], [y0, y0], color=c, lw=1.4)
        a1.plot(b, y0, "o", color=c, ms=4)
    a1.set_yticks(yy, [r[0] for r in rows])
    for t in a1.get_yticklabels():
        if not t.get_text().startswith("  "):
            t.set_fontweight("bold")
    a1.axvline(0, color="black", lw=0.5)
    a1.set_xlabel("Marginal realisation of predicted heating\n(normal weather, 95% CI)")
    a1.set_title("Both routes corrected", loc="left")
    x = np.arange(len(LABELS))
    for step, c, mk, off, lab in (("3", OKABE_ITO["blue"], "o", -0.2, "over time, corrected"),
                                  ("7", OKABE_ITO["sky"], "D", 0.0, "over time, + surface × DJU")):
        t = tab[tab.step.str.startswith(step)].set_index("group").loc[LABELS]
        a2.errorbar(x + off, t.theta, yerr=[t.theta - t.ci_lo, t.ci_hi - t.theta], fmt=mk, color=c, ms=3.2, lw=1,
                    capsize=0, label=lab)
    cx = np.array([xs_lab[lab]["heat_mom_period"] for lab in LABELS])
    clo = np.array([xs_lab[lab]["ci"][0] for lab in LABELS])
    chi = np.array([xs_lab[lab]["ci"][1] for lab in LABELS])
    a2.errorbar(x + 0.2, cx, yerr=[cx - clo, chi - cx], fmt="s", color=OKABE_ITO["vermillion"], ms=3.2, lw=1,
                capsize=0, label="between buildings, corrected")
    a2.set_ylim(-0.3, 0.65)
    a2.axhline(0, color="black", lw=0.5)
    a2.set_xticks(x, LABELS)
    a2.set_xlabel("DPE label (F, G between buildings: CIs cut off)")
    a2.set_ylabel("Marginal realisation (normal weather)")
    a2.legend(frameon=False, fontsize=6, loc="lower left", bbox_to_anchor=(0, 1.0), title="By label",
               title_fontsize=7, alignment="left")
    f.tight_layout()
    save(f, "v3_triangulation")


def fig_report(tab: pd.DataFrame, xs: dict, xs_size: dict) -> None:
    """Report variant of v3_triangulation (P3): one panel, naive vs corrected for both routes, then size held fixed
    (xs_size: V6 spec iv, heat + aux + surface + period controls; added after the audit, the two routes differ here).
    Over time, 'uncorrected' is step 2 (building mean, no correction), so that the only difference to 'corrected'
    (step 3) is the measurement-error correction; the published step 1 also differs in median vs mean (full figure)."""
    def step(s):
        r = tab[(tab.step.str.startswith(s)) & (tab.group == "all")].iloc[0]
        return r.theta, r.ci_lo, r.ci_hi
    rows = [("Between buildings", None, None),
            ("  uncorrected", (xs["naive"]["coef"], *xs["naive"]["ci"]), OKABE_ITO["grey"]),
            ("  corrected", (xs["corrected"]["coef"], *xs["corrected"]["ci"]), OKABE_ITO["vermillion"]),
            ("Over time (panel)", None, None),
            ("  uncorrected", step("2"), OKABE_ITO["grey"]),
            ("  corrected", step("3"), OKABE_ITO["blue"]),
            ("Size held fixed", None, None),
            ("  between, corrected", (xs_size["coef"], *xs_size["ci"]), OKABE_ITO["vermillion"]),
            ("  over time, corrected", step("7"), OKABE_ITO["blue"])]
    f, ax = plt.subplots(figsize=(3.6, 2.7))
    yy = np.arange(len(rows))[::-1]
    for y0, (lab, est, c) in zip(yy, rows):
        if est is None:
            continue
        b, lo, hi = est
        ax.plot([lo, hi], [y0, y0], color=c, lw=1.6)
        ax.plot(b, y0, "o", color=c, ms=4.5)
        ax.text(hi + 0.01, y0, f"{b:.2f}".replace("-0.00", "0.00"), va="center", fontsize=6.5)
    ax.set_yticks(yy, [r[0] for r in rows])
    for t in ax.get_yticklabels():
        if not t.get_text().startswith("  "):
            t.set_fontweight("bold")
    ax.axvline(0, color="black", lw=0.5)
    ax.set_xlim(-0.1, 0.3)
    ax.set_xlabel("Marginal realisation of predicted heating\n(normal weather, 95% CI)")
    f.tight_layout()
    save(f, "v3_triangulation_report")


if __name__ == "__main__":
    main()
