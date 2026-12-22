"""V3 (B): end-use realization rates from the cross-section, with a multivariate measurement-error correction.

    measured_b = a + sum_u beta_u * predUse_{u,b} + e_b      (kWh per home, building level)

predUse = building MEAN of the flats' predicted final energy per use (heating, hot water, lighting, auxiliaries),
flat values winsorised at the 1st/99th percentile. Means (not v0's medians) so that the measurement error of each
building's value has a known covariance: S_b / n_b, with S_b the within-building covariance of its flats.

Errors-in-variables (method of moments): beta = (Sxx - Suu)^-1 Sxy, Suu = mean_b(S_b / n_b) (centred moments).
Bootstrap over buildings for CIs. Huber regression (uncorrected) as a robustness check.

In 3CL, lighting is a deterministic function of surface (r = 1.00) and hot water nearly so (r = 0.88), so only
heating is cleanly separable from size-driven use. Specs: (i) heat + hot water + lighting + aux; (ii) heat + aux
+ surface. Cooling is ~0 for 99 % of flats and is dropped.
Triangulation: beta_heat / (DJU_t / DJU_ref) vs theta (V2), for 2024 and for every panel year.

Outputs: results/enduse_coefficients.csv, results/enduse_by_year.csv, figures/additional/v2_triangulation.png,
section "enduse" of results/results.json.
"""
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src import results_io
from src.config import PROCESSED, RESULTS, SEED
from src.plotstyle import HALF_WIDTH, OKABE_ITO, plt, save

USES = {"conso_chauffage_ef": "heat", "conso_ecs_ef": "hot_water", "conso_eclairage_ef": "lighting",
        "conso_auxiliaires_ef": "aux"}
SPECS = {"i_end_uses": ["heat", "hot_water", "lighting", "aux"], "ii_heat_aux_surface": ["heat", "aux", "surface"]}
N_BOOT = 300
HUBER_T = 1.345


def building_means() -> tuple[pd.DataFrame, dict]:
    d = pd.read_parquet(PROCESSED / "dpe_elec_matched.parquet", columns=["key", "surface_habitable_logement", *USES])
    d = d.rename(columns={**USES, "surface_habitable_logement": "surface"})
    cols = list(USES.values()) + ["surface"]
    lo, hi = d[cols].quantile(0.01), d[cols].quantile(0.99)
    d[cols] = d[cols].clip(lo, hi, axis=1)
    g = d.groupby("key")
    m = g[cols].mean()
    m["n_dpe"] = g.size()
    # measurement-error covariance of each building mean: within-building covariance / n
    err = {}
    for spec, xs in SPECS.items():
        S = np.zeros((len(xs), len(xs)))
        n_used = 0
        for _, grp in g:
            if len(grp) < 2:
                continue
            c = grp[xs].cov().to_numpy()  # pairwise-complete (a few flats have no surface)
            if np.isnan(c).any():
                continue
            S += c / len(grp)
            n_used += 1
        err[spec] = S / n_used
    return m, err


def eiv(X: np.ndarray, y: np.ndarray, Suu: np.ndarray) -> np.ndarray:
    Xc, yc = X - X.mean(0), y - y.mean()
    Sxx = Xc.T @ Xc / len(y)
    Sxy = Xc.T @ yc / len(y)
    beta = np.linalg.solve(Sxx - Suu, Sxy)
    return np.concatenate([[y.mean() - X.mean(0) @ beta], beta])


def fit_spec(df: pd.DataFrame, y: str, xs: list[str], Suu: np.ndarray, rng) -> pd.DataFrame:
    X, yy = df[xs].to_numpy(), df[y].to_numpy()
    ols = sm.OLS(yy, sm.add_constant(X)).fit(cov_type="HC1")
    hub = sm.RLM(yy, sm.add_constant(X), M=sm.robust.norms.HuberT(t=HUBER_T)).fit()
    b_eiv = eiv(X, yy, Suu)
    boots = np.array([eiv(X[i], yy[i], Suu) for i in (rng.integers(0, len(yy), len(yy)) for _ in range(N_BOOT))])
    names = ["const"] + xs
    return pd.DataFrame({"term": names, "ols": ols.params, "ols_se": ols.bse, "huber": hub.params, "eiv": b_eiv,
                         "eiv_ci_lo": np.percentile(boots, 2.5, axis=0),
                         "eiv_ci_hi": np.percentile(boots, 97.5, axis=0)})


def main() -> None:
    rng = np.random.default_rng(SEED)
    r = json.loads((RESULTS / "results.json").read_text())
    dju = {int(k): v for k, v in r["weather"]["dju_by_year"].items()}
    ref = r["weather"]["dju_normal_1991_2020"]
    theta = r["thermo"]["theta"]["coef"]

    m, err = building_means()
    b = pd.read_parquet(PROCESSED / "buildings.parquet")[["key", "meas_kwh", "label"]].set_index("key")
    df = m.join(b, how="inner").dropna(subset=["surface"])

    tabs = []
    for spec, xs in SPECS.items():
        t = fit_spec(df, "meas_kwh", xs, err[spec], rng)
        t.insert(0, "spec", spec)
        tabs.append(t)
    coefs = pd.concat(tabs, ignore_index=True)
    w24 = dju[2024] / ref
    coefs["eiv_heat_normal_weather"] = np.where(coefs.term == "heat", coefs.eiv / w24, np.nan)
    coefs.to_csv(RESULTS / "enduse_coefficients.csv", index=False)

    # every panel year: heating coefficient (spec i) normalised to normal weather
    p = pd.read_parquet(PROCESSED / "panel.parquet")
    p = p[p.in_panel & p.valid]
    rows = []
    for y, g in p.groupby("year"):
        dy = m.join(g.set_index("key").kwh_per_home, how="inner").dropna(subset=["surface"])
        bt = eiv(dy[SPECS["i_end_uses"]].to_numpy(), dy.kwh_per_home.to_numpy(), err["i_end_uses"])
        rows.append({"year": y, "n": len(dy), "beta_heat": bt[1], "dju_rel": dju[y] / ref,
                     "beta_heat_normal_weather": bt[1] / (dju[y] / ref), "beta_hot_water": bt[2]})
    by_year = pd.DataFrame(rows)
    by_year.to_csv(RESULTS / "enduse_by_year.csv", index=False)

    # heating realization by label (Huber, uncorrected, spec i with label-specific heating slopes)
    lab_rows = []
    dl = df[df.label.isin(list("CDEFG"))]
    for lab in "CDEFG":
        dl = dl.assign(**{f"heat_{lab}": dl.heat * (dl.label == lab)})
    Xl = sm.add_constant(dl[[f"heat_{lab}" for lab in "CDEFG"] + ["hot_water", "lighting", "aux"]]
                         .join(pd.get_dummies(dl.label, drop_first=True, dtype=float)))
    hl = sm.RLM(dl.meas_kwh, Xl, M=sm.robust.norms.HuberT(t=HUBER_T)).fit()
    for lab in "CDEFG":
        lab_rows.append({"label": lab, "beta_heat_huber": hl.params[f"heat_{lab}"],
                         "beta_heat_huber_normal_weather": hl.params[f"heat_{lab}"] / w24})

    # triangulation figure: time (theta by label, V2) vs cross-section (beta_heat by year, normalised)
    tl = r["thermo"]["theta_by_label"]
    fig, ax = plt.subplots(figsize=HALF_WIDTH)
    ax.axhline(theta, color=OKABE_ITO["blue"], lw=1.2, label=f"Within buildings over time: θ = {theta:.2f}")
    ax.axhspan(theta - 1.96 * r["thermo"]["theta"]["se"], theta + 1.96 * r["thermo"]["theta"]["se"],
               color=OKABE_ITO["blue"], alpha=0.15, lw=0)
    ax.plot(by_year.year, by_year.beta_heat_normal_weather, "o-", color=OKABE_ITO["vermillion"], ms=3.5, lw=1,
            label="Between buildings, each year (EIV-corrected)")
    ax.set_ylim(0, max(0.6, by_year.beta_heat_normal_weather.max() * 1.25))
    ax.set_xlabel("Enedis year")
    ax.set_ylabel("Realisation rate of predicted heating\n(normal weather)")
    ax.legend(frameon=False, loc="upper left", fontsize=6.5)
    save(fig, "v2_triangulation")

    def get(spec, term, col="eiv"):
        return coefs[(coefs.spec == spec) & (coefs.term == term)][col].iat[0]

    results_io.update("enduse", {
        "n_buildings": len(df), "winsorise": [0.01, 0.99], "n_boot": N_BOOT, "specs": SPECS,
        "corr_lighting_surface": m[["lighting", "surface"]].corr().iat[0, 1],
        "corr_hot_water_surface": m[["hot_water", "surface"]].corr().iat[0, 1],
        "corr_heat_surface": m[["heat", "surface"]].corr().iat[0, 1],
        "mean_pred_by_use_kwh": m[list(USES.values())].mean().to_dict(),
        "coefficients": {f"{row.spec}_{row.term}": {k: getattr(row, k) for k in
                                                    ["ols", "ols_se", "huber", "eiv", "eiv_ci_lo", "eiv_ci_hi"]}
                         for row in coefs.itertuples()},
        "beta_heat_eiv_2024": get("i_end_uses", "heat"),
        "beta_heat_eiv_2024_normal_weather": get("i_end_uses", "heat") / w24,
        "beta_heat_eiv_2024_ci_normal_weather": [get("i_end_uses", "heat", "eiv_ci_lo") / w24,
                                                 get("i_end_uses", "heat", "eiv_ci_hi") / w24],
        "beta_heat_ols_2024": get("i_end_uses", "heat", "ols"),
        "beta_heat_spec_ii_eiv_normal_weather": get("ii_heat_aux_surface", "heat") / w24,
        "beta_hot_water_eiv": get("i_end_uses", "hot_water"),
        "dju_2024_rel_normal": w24,
        "by_year": by_year.set_index("year").to_dict(orient="index"),
        "beta_heat_normal_weather_mean_over_years": by_year.beta_heat_normal_weather.mean(),
        "beta_heat_normal_weather_range_over_years": [by_year.beta_heat_normal_weather.min(),
                                                      by_year.beta_heat_normal_weather.max()],
        "theta_v2": theta,
        "heat_by_label_huber": {row["label"]: row for row in lab_rows},
    })
    pd.set_option("display.width", 200)
    print(coefs.round(3).to_string(index=False))
    print(by_year.round(3).to_string(index=False))
    print(pd.DataFrame(lab_rows).round(3).to_string(index=False))
    print("Suu diag (i):", np.sqrt(np.diag(err["i_end_uses"])).round(1), " sd of X:",
          m[SPECS["i_end_uses"]].std().round(1).to_dict())


if __name__ == "__main__":
    main()
