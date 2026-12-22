"""V2 (A): thermosensitivity, the empirical heating share, from the 2018-2025 panel.

Main model (building x period and year fixed effects, building-clustered SE):
    kWh_bt = alpha_{b,period(t)} + gamma_t + theta * x_bt + e_bt,   x_bt = predHeat_b * DJU_t / DJU_ref
period = before / since 2022. predHeat_b = building median of the DPE's predicted heating (conso_chauffage_ef).
DJU_ref = 1991-2020 normal. theta = MARGINAL realization rate: how much more buildings with more predicted heating
respond to cold years. Year effects absorb anything common (including a heating component that is the same in every
building); the building x period effects absorb each building's own crisis drop.
Why: with building FE only, the crisis cut (uniform in %, so larger in kWh for high-use buildings) coincides with
milder post-2022 years and loads onto theta (0.25 instead of 0.10). That naive estimate is kept, labelled confounded.
theta by label: x interacted with the building label (C..G).

Crisis (log model, building FE, no year FE):  log kWh_bt = alpha_b + eps * log DJU_t + crisis/post terms (x label).
eps = weather elasticity; if heating is proportional to DJU, eps = the AVERAGE heating share of metered electricity.
Main eps from the pre-crisis years 2018-2021 (sensitivity: + linear trend, without 2020 = COVID lockdown).

Per building: kWh_bt = a_b + beta_b * DJU_t + c_b * post_t (>= 6 years), beta_b shrunk by empirical Bayes towards the
pooled prediction theta_label * predHeat_b / DJU_ref. Baseload_b = mean_t(kWh_bt - theta_label * x_bt), the
weather-independent part, regressed on surface (the empirical appliance + hot water baseline).

Sensitivity: DJU base 16 °C, including flagged building-years, Huber (IRLS) on the within-transformed data,
DJU_ref = 2018-2025 mean.
Outputs: results/thermo_theta.csv, results/thermo_weather_normalised.csv, figures/additional/v2_heating_realization.png,
figures/additional/v2_crisis.png, section "thermo" of results/results.json.
"""
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src import results_io
from src.config import PROCESSED, RESULTS
from src.plotstyle import HALF_WIDTH, OKABE_ITO, plt, save
from src.data.weather import annual, load_daily, STATION

LABELS = list("CDEFG")
HUBER_T = 1.345


def load_panel(valid_only: bool = True) -> pd.DataFrame:
    p = pd.read_parquet(PROCESSED / "panel.parquet")
    p = p[p.in_panel & (p.valid if valid_only else True)]
    b = pd.read_parquet(PROCESSED / "buildings.parquet")[["key", "pred_heat_kwh", "pred_ecs_kwh", "pred_kwh",
                                                           "surface_m2", "label", "arrondissement"]]
    return p.merge(b, on="key")


def add_weather(d: pd.DataFrame, dju: dict, ref: float) -> pd.DataFrame:
    d = d.copy()
    d["dju"] = d.year.map(dju)
    d["x"] = d.pred_heat_kwh * d.dju / ref
    d["post"] = (d.year >= 2022).astype(float)
    d["crisis"] = d.year.isin([2022, 2023]).astype(float)
    d["after"] = (d.year >= 2024).astype(float)
    d["bp"] = d.key + "_" + d.post.astype(int).astype(str)  # building x period (before / since 2022)
    return d


def within(d: pd.DataFrame, cols: list[str], group: str = "key") -> pd.DataFrame:
    return d[cols] - d.groupby(group)[cols].transform("mean")


def fe_fit(d: pd.DataFrame, y: str, xcols: list[str], year_fe: bool = True, robust: bool = False,
           group: str = "key"):
    """Within estimator for `group` fixed effects (+ year dummies); SE clustered by building."""
    X = d[xcols].copy()
    if year_fe:
        X = X.join(pd.get_dummies(d.year, prefix="y", drop_first=True, dtype=float))
    W = within(d.assign(**{c: X[c] for c in X.columns}), [y] + list(X.columns), group)
    if robust:
        return sm.RLM(W[y], W[list(X.columns)], M=sm.robust.norms.HuberT(t=HUBER_T)).fit()
    return sm.OLS(W[y], W[list(X.columns)]).fit(cov_type="cluster",
                                                 cov_kwds={"groups": d.key.astype("category").cat.codes})


def theta_models(d: pd.DataFrame, group: str = "bp") -> tuple[dict, pd.DataFrame]:
    out = {}
    m = fe_fit(d, "kwh_per_home", ["x"], group=group)
    out["theta"] = {"coef": m.params["x"], "se": m.bse["x"]}
    out["theta_huber"] = fe_fit(d, "kwh_per_home", ["x"], robust=True, group=group).params["x"]
    dl = d[d.label.isin(LABELS)].copy()
    for lab in LABELS:
        dl[f"x_{lab}"] = dl.x * (dl.label == lab)
    cols = [f"x_{lab}" for lab in LABELS]
    m = fe_fit(dl, "kwh_per_home", cols, group=group)
    mh = fe_fit(dl, "kwh_per_home", cols, robust=True, group=group)
    rows = []
    for lab in LABELS:
        c = f"x_{lab}"
        s = dl[dl.label == lab].drop_duplicates("key")
        rows.append({"label": lab, "n_buildings": len(s), "theta": m.params[c], "se": m.bse[c],
                     "ci_lo": m.params[c] - 1.96 * m.bse[c], "ci_hi": m.params[c] + 1.96 * m.bse[c],
                     "theta_huber": mh.params[c],
                     "pred_heat_median_kwh": s.pred_heat_kwh.median(),
                     "realized_marginal_heat_median_kwh": m.params[c] * s.pred_heat_kwh.median(),
                     "pred_total_median_kwh": s.pred_kwh.median(),
                     "pred_heat_share_median": (s.pred_heat_kwh / s.pred_kwh).median()})
    return out, pd.DataFrame(rows)


def theta_alternatives(d: pd.DataFrame) -> dict:
    """The confounded naive estimate and the other crisis-robust identifications, for the journey."""
    naive = fe_fit(d, "kwh_per_home", ["x"], group="key")
    pre = d[d.year <= 2021]
    m_pre = fe_fit(pre, "kwh_per_home", ["x"], group="key")
    lvl = pre.groupby("key").kwh_per_home.mean()
    dd = d.assign(post_lvl=d.post * d.key.map(lvl)).dropna(subset=["post_lvl"])
    m_lvl = fe_fit(dd, "kwh_per_home", ["x", "post_lvl"], group="key")
    return {"naive_building_fe_all_years": {"coef": naive.params["x"], "se": naive.bse["x"]},
            "pre_crisis_2018_2021": {"coef": m_pre.params["x"], "se": m_pre.bse["x"], "n": len(pre)},
            "post_x_pre_level_control": {"coef": m_lvl.params["x"], "se": m_lvl.bse["x"],
                                         "post_x_pre_level": m_lvl.params["post_lvl"]}}


def crisis_models(d: pd.DataFrame) -> dict:
    d = d.assign(lk=np.log(d.kwh_per_home), ldju=np.log(d.dju))
    m1 = fe_fit(d, "lk", ["ldju", "crisis", "after"], year_fe=False)
    pre = d[d.year <= 2021].assign(trend=lambda x: x.year - 2018)
    e_pre = fe_fit(pre, "lk", ["ldju"], year_fe=False)
    e_pre_trend = fe_fit(pre, "lk", ["ldju", "trend"], year_fe=False)
    e_pre_no2020 = fe_fit(pre[pre.year != 2020], "lk", ["ldju"], year_fe=False)
    dl = d[d.label.isin(LABELS)].copy()
    inter = []
    for lab in LABELS[1:]:
        dl[f"post_{lab}"] = dl.post * (dl.label == lab)
        inter.append(f"post_{lab}")
    m2 = fe_fit(dl, "lk", ["ldju", "post"] + inter, year_fe=False)
    # predicted-heating intensity interaction: did buildings with a higher predicted heating share cut more?
    d["post_heatshare"] = d.post * (d.pred_heat_kwh / d.pred_kwh)
    m3 = fe_fit(d, "lk", ["ldju", "post", "post_heatshare"], year_fe=False)
    return {
        "elasticity_dju_pre_crisis": {"coef": e_pre.params["ldju"], "se": e_pre.bse["ldju"]},
        "elasticity_dju_pre_crisis_trend": {"coef": e_pre_trend.params["ldju"], "se": e_pre_trend.bse["ldju"]},
        "elasticity_dju_pre_crisis_without_2020": {"coef": e_pre_no2020.params["ldju"],
                                                   "se": e_pre_no2020.bse["ldju"]},
        "elasticity_dju_all_years_crisis_terms": {"coef": m1.params["ldju"], "se": m1.bse["ldju"]},
        "crisis_2022_23_log": {"coef": m1.params["crisis"], "se": m1.bse["crisis"]},
        "after_2024_25_log": {"coef": m1.params["after"], "se": m1.bse["after"]},
        "post_log_ref_C": {"coef": m2.params["post"], "se": m2.bse["post"]},
        "post_x_label_log": {c.split("_")[1]: {"coef": m2.params[c], "se": m2.bse[c]} for c in inter},
        "post_x_pred_heat_share_log": {"coef": m3.params["post_heatshare"], "se": m3.bse["post_heatshare"]},
    }


def average_realisation(d: pd.DataFrame) -> dict:
    """Average (not marginal) realisation of predicted heating, pre-crisis years.

    If use = base + b * DJU, the log-elasticity eps = b * DJU / use, so measured heating = eps * use. Compare it with
    predicted heating at that year's weather, pred_heat * DJU_t / DJU_ref: ratio of sums over building-years.
    eps is estimated per label (building FE, log kWh on log DJU), with and without 2020 (COVID).
    """
    out = {}
    for tag, pre in [("pre_crisis", d[d.year <= 2021]), ("pre_crisis_without_2020", d[(d.year <= 2021) & (d.year != 2020)])]:
        pre = pre.assign(lk=np.log(pre.kwh_per_home), ldju=np.log(pre.dju))
        rows = {}
        for lab in ["all"] + LABELS:
            s = pre if lab == "all" else pre[pre.label == lab]
            m = fe_fit(s, "lk", ["ldju"], year_fe=False)
            eps = m.params["ldju"]
            meas_heat = (eps * s.kwh_per_home).sum()
            rows[lab] = {"elasticity": eps, "elasticity_se": m.bse["ldju"],
                         "measured_heating_kwh_per_home": meas_heat / len(s),
                         "predicted_heating_kwh_per_home": s.x.sum() / len(s),
                         "realisation": meas_heat / s.x.sum(), "n_building_years": len(s)}
        out[tag] = rows
    return out


def per_building(d: pd.DataFrame, ref: float) -> pd.DataFrame:
    """Per-building average realisation r_b = beta_b * DJU_ref / predHeat_b, beta_b = kWh per DJU from the building's
    own years (kWh ~ DJU + post). Empirical Bayes: shrink r_b towards its label's precision-weighted mean, with the
    between-building variance tau^2 estimated per label by the method of moments."""
    rows = []
    for k, g in d.groupby("key"):
        if len(g) < 6:
            continue
        m = sm.OLS(g.kwh_per_home, sm.add_constant(g[["dju", "post"]])).fit()
        rows.append((k, m.params["dju"], m.bse["dju"]))
    r = pd.DataFrame(rows, columns=["key", "beta", "se"])
    info = d.drop_duplicates("key").set_index("key")[["pred_heat_kwh", "label", "surface_m2", "arrondissement"]]
    r = r.join(info, on="key")
    r = r[r.label.isin(LABELS)].copy()
    r["real"] = r.beta * ref / r.pred_heat_kwh
    r["real_se"] = r.se * ref / r.pred_heat_kwh
    taus, ws = {}, []
    for lab, g in r.groupby("label"):
        prec = 1 / g.real_se ** 2
        mu = (prec * g.real).sum() / prec.sum()
        tau2 = max(np.var(g.real) - np.mean(g.real_se ** 2), 1e-9)
        w = tau2 / (tau2 + g.real_se ** 2)
        r.loc[g.index, "prior"] = mu
        r.loc[g.index, "w"] = w
        taus[lab] = float(np.sqrt(tau2))
    r["realization_eb"] = r.w * r.real + (1 - r.w) * r.prior
    r.attrs["tau"] = taus
    r.attrs["mean_weight"] = r.w.mean()
    return r


def fig_answer(avg: dict) -> None:
    """Predicted vs measured heating per home by label (pre-crisis weather), measured from the DJU elasticity."""
    a, b = avg["pre_crisis"], avg["pre_crisis_without_2020"]
    labs = LABELS
    x = np.arange(len(labs))
    pred = [a[l]["predicted_heating_kwh_per_home"] / 1000 for l in labs]
    meas = [a[l]["measured_heating_kwh_per_home"] / 1000 for l in labs]
    meas_se = [a[l]["elasticity_se"] / a[l]["elasticity"] * a[l]["measured_heating_kwh_per_home"] / 1000 for l in labs]
    meas2 = [b[l]["measured_heating_kwh_per_home"] / 1000 for l in labs]
    fig, ax = plt.subplots(figsize=HALF_WIDTH)
    ax.bar(x - 0.2, pred, 0.38, color=OKABE_ITO["vermillion"], label="Predicted heating (DPE, at the year's weather)")
    ax.bar(x + 0.2, meas, 0.38, color=OKABE_ITO["blue"], yerr=1.96 * np.array(meas_se), capsize=2,
           error_kw={"lw": 0.8}, label="Measured heating, 2018–21 (weather response)")
    ax.scatter(x + 0.2, meas2, marker="D", s=14, color="black", zorder=3, label="Measured heating, without 2020")
    for i, l in enumerate(labs):
        ax.annotate(f"{a[l]['realisation']:.0%}–{b[l]['realisation']:.0%}", (x[i], max(pred[i], meas2[i]) + 0.12),
                    ha="center", fontsize=6.5)
    ax.set_xticks(x, labs)
    ax.set_xlabel("DPE label (building mode)")
    ax.set_ylabel("Heating electricity per home (MWh/yr)")
    ax.set_ylim(0, max(pred) * 1.6)
    h, lab = ax.get_legend_handles_labels()
    order = [1, 2, 0]  # predicted, measured, without 2020
    ax.legend([h[i] for i in order], [lab[i] for i in order], frameon=False, loc="upper left", fontsize=6.3)
    save(fig, "v2_heating_answer")


def fig_map(pb: pd.DataFrame) -> dict:
    """Median per-building (EB) realisation of predicted heating by arrondissement."""
    from src.report.maps import load_arrondissements
    med = pb.groupby("arrondissement").realization_eb.median()
    arr = load_arrondissements().merge(med.rename("v"), left_on="arrondissement", right_index=True, how="left")
    fig, ax = plt.subplots(figsize=HALF_WIDTH)
    arr.plot(column="v", cmap="viridis", edgecolor="white", linewidth=0.4, ax=ax,
             missing_kwds={"color": OKABE_ITO["grey"]})
    for _, row in arr.iterrows():
        c = row.geometry.representative_point()
        ax.annotate(f"{row.v:.2f}", (c.x, c.y), ha="center", va="center", fontsize=5,
                    color="white" if row.v < med.median() else "black")
    sm_ = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(vmin=med.min(), vmax=med.max()))
    cb = fig.colorbar(sm_, ax=ax, shrink=0.7, pad=0.01, aspect=15)
    cb.set_label("Realised / predicted heating\n(median building, EB)")
    ax.set_axis_off()
    save(fig, "v2_realisation_map")
    return {str(k): v for k, v in med.items()}


def baseload(d: pd.DataFrame, theta_lab: dict) -> tuple[pd.DataFrame, dict]:
    d = d[d.label.isin(LABELS)].copy()
    d["heat_hat"] = d.label.map(theta_lab) * d.x
    bl = d.assign(base=d.kwh_per_home - d.heat_hat).groupby("key").agg(
        base=("base", "mean"), surface_m2=("surface_m2", "first"), pred_ecs_kwh=("pred_ecs_kwh", "first"),
        label=("label", "first"))
    X = sm.add_constant(bl[["surface_m2"]])
    h = sm.RLM(bl.base, X, M=sm.robust.norms.HuberT(t=HUBER_T)).fit()
    # NB: theta is marginal, so `base` still contains the heating component common to all buildings: it is the use
    # NOT explained by predicted-heating differences, not an appliance baseline.
    return bl, {"baseload_median_kwh": bl.base.median(), "baseload_intercept_kwh": h.params["const"],
                "baseload_per_m2_kwh": h.params["surface_m2"], "baseload_at_30m2_kwh": h.params["const"]
                + 30 * h.params["surface_m2"], "pred_ecs_median_kwh": bl.pred_ecs_kwh.median(),
                "baseload_median_by_label": bl.groupby("label").base.median().to_dict()}


def fig_realization(t: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=HALF_WIDTH)
    x = np.arange(len(t))
    ax.bar(x - 0.2, t.pred_heat_median_kwh / 1000, 0.38, color=OKABE_ITO["vermillion"],
           label="Predicted heating (DPE)")
    ax.bar(x + 0.2, t.theta, 0.38, color=OKABE_ITO["blue"], label="Marginal realisation rate θ (right axis)")
    ax.set_ylim(0, 6.2)
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.errorbar(x + 0.2, t.theta, yerr=1.96 * t.se, fmt="none", ecolor=OKABE_ITO["black"], lw=0.8, capsize=2)
    ax2.bar(x + 0.2, t.theta, 0.38, color=OKABE_ITO["blue"])
    ax2.set_ylim(0, 1.24)
    ax2.set_ylabel("θ: realised share of predicted\nheating differences", color=OKABE_ITO["blue"])
    for xi, r in zip(x, t.itertuples()):
        ax2.annotate(f"{r.theta:.2f}", (xi + 0.2, r.theta + 1.96 * r.se + 0.02), ha="center", fontsize=6.5)
    ax.set_xticks(x, t.label)
    ax.set_xlabel("DPE label (building mode)")
    ax.set_ylabel("Predicted heating per home\n(MWh/yr, building median)", color=OKABE_ITO["vermillion"])
    ax.legend(frameon=False, loc="upper left")
    save(fig, "v2_heating_realization")


def fig_crisis(norm: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=HALF_WIDTH)
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.bar(norm.year, norm.dju, color=OKABE_ITO["grey"], alpha=0.3, width=0.6)
    ax2.set_ylabel("Heating degree days (base 18 °C)", color=OKABE_ITO["grey"])
    ax2.set_ylim(0, norm.dju.max() * 1.9)
    ax.plot(norm.year, norm.median_kwh / 1000, "o-", color=OKABE_ITO["vermillion"], ms=3.5, lw=1,
            label="Measured")
    ax.plot(norm.year, norm.median_kwh_weather_normalised / 1000, "s--", color=OKABE_ITO["blue"], ms=3.5, lw=1,
            label="Weather-normalised (1991–2020 normal)")
    ax.axvspan(2021.5, 2025.5, color=OKABE_ITO["orange"], alpha=0.08, lw=0)
    ax.text(2023.5, 0.05, "since the 2022 energy crisis", ha="center", fontsize=6.5, transform=ax.get_xaxis_transform())
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_xlabel("Year")
    ax.set_ylabel("Electricity per home (MWh/yr, median)")
    ax.set_ylim(2.6, 4.2)
    ax.legend(frameon=False, loc="upper right", fontsize=6.5)
    save(fig, "v2_crisis")


def main() -> None:
    w = json.loads((RESULTS / "results.json").read_text())["weather"]
    dju = {int(k): v for k, v in w["dju_by_year"].items()}
    ref = w["dju_normal_1991_2020"]
    d = add_weather(load_panel(), dju, ref)

    theta, t = theta_models(d)
    alt = theta_alternatives(d)
    t.to_csv(RESULTS / "thermo_theta.csv", index=False)
    theta_lab = dict(zip(t.label, t.theta))
    crisis = crisis_models(d)

    # weather-normalised medians: kWh * (DJU_ref / DJU_t) ** elasticity
    eps = crisis["elasticity_dju_pre_crisis"]["coef"]
    norm = d.groupby("year").agg(median_kwh=("kwh_per_home", "median"), dju=("dju", "first")).reset_index()
    norm["median_kwh_weather_normalised"] = d.assign(
        kn=d.kwh_per_home * (ref / d.dju) ** eps).groupby("year").kn.median().to_numpy()
    norm.to_csv(RESULTS / "thermo_weather_normalised.csv", index=False)

    avg = average_realisation(d)
    fig_answer(avg)
    pb = per_building(d, ref)
    by_arr = fig_map(pb)
    bl, bl_info = baseload(d, theta_lab)

    # sensitivity: DJU base 16 °C, all building-years incl. flagged, DJU_ref = panel mean
    a16 = annual(load_daily().assign(dju=lambda x: (16 - x.tmean).clip(lower=0)), STATION)
    dju16 = a16.dju.to_dict()
    ref16 = a16.loc[1991:2020].dju.mean()
    s16, t16 = theta_models(add_weather(load_panel(), dju16, ref16))
    sall, tall = theta_models(add_weather(load_panel(valid_only=False), dju, ref))
    ref_panel = np.mean([dju[y] for y in sorted(dju)])
    sref, _ = theta_models(add_weather(load_panel(), dju, ref_panel))

    fig_realization(t)
    fig_crisis(norm)

    results_io.update("thermo", {
        "n_buildings": int(d.key.nunique()), "n_building_years": len(d), "dju_ref": ref,
        "main_spec": "building x period (before/since 2022) FE + year FE, SE clustered by building",
        **theta,
        "alternatives": alt,
        "theta_by_label": t.set_index("label").to_dict(orient="index"),
        "crisis": crisis,
        "implied_heating_share_of_metered": crisis["elasticity_dju_pre_crisis"]["coef"],
        "average_realisation": avg,
        "dpe_heating_share_of_5_uses_median": (d.drop_duplicates("key").pred_heat_kwh
                                               / d.drop_duplicates("key").pred_kwh).median(),
        "weather_normalised_by_year": norm.set_index("year").to_dict(orient="index"),
        "per_building": {"n": len(pb), "beta_median": pb.beta.median(), "se_median": pb.se.median(),
                         "tau_realisation_by_label": pb.attrs["tau"], "mean_shrinkage_weight": pb.attrs["mean_weight"],
                         "realization_raw_median_by_label": pb.groupby("label").real.median().to_dict(),
                         "realization_eb_median_by_label": pb.groupby("label").realization_eb.median().to_dict(),
                         "realization_eb_median": pb.realization_eb.median(),
                         "realization_eb_q25_q75": [pb.realization_eb.quantile(.25), pb.realization_eb.quantile(.75)],
                         "share_eb_below_half": (pb.realization_eb < 0.5).mean(),
                         "realization_eb_median_by_arrondissement": by_arr},
        "baseload": bl_info,
        "sensitivity": {
            "dju_base16": {"theta": s16["theta"]["coef"], "ref": ref16,
                           "theta_by_label": dict(zip(t16.label, t16.theta))},
            "incl_flagged_years": {"theta": sall["theta"]["coef"], "theta_by_label": dict(zip(tall.label, tall.theta)),
                                   "n_building_years": int(len(add_weather(load_panel(valid_only=False), dju, ref)))},
            "dju_ref_panel_mean": {"theta": sref["theta"]["coef"], "ref": ref_panel},
        },
    })
    pd.set_option("display.width", 200)
    print({k: theta[k] for k in theta})
    print(alt)
    print(t.round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in crisis.items()}, indent=0, default=float)[:1200])
    print(norm.round(0).to_string(index=False))
    print("per building:", round(pb.beta.median(), 3), pb.attrs["tau"], round(pb.attrs["mean_weight"], 3),
          pb.groupby("label").realization_eb.median().round(2).to_dict(), pb.groupby("label").real.median().round(2).to_dict(),
          round(pb.realization_eb.median(), 3), round((pb.realization_eb < 0.5).mean(), 3))
    print("by arrondissement:", {k: round(v, 2) for k, v in by_arr.items()})
    print("baseload:", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in bl_info.items()})
    print("sens base16", round(s16["theta"]["coef"], 3), dict(zip(t16.label, t16.theta.round(3))))
    print("sens all years", round(sall["theta"]["coef"], 3), dict(zip(tall.label, tall.theta.round(3))))
    print("sens ref panel mean", round(sref["theta"]["coef"], 3))
    for tag, rows in avg.items():
        print("average realisation", tag, {k: (round(v["elasticity"], 3), round(v["realisation"], 3),
                                                round(v["measured_heating_kwh_per_home"]),
                                                round(v["predicted_heating_kwh_per_home"])) for k, v in rows.items()})


if __name__ == "__main__":
    main()
