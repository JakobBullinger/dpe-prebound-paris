"""T3: robust regression of measured on predicted final energy (MWh per home, building level).

    measured = a + b * predicted (+ c * surface)

OLS vs Huber M-estimation (IRLS, statsmodels RLM, t = 1.345, MAD scale) vs median (quantile 0.5) regression.
Slope b < 1 means a prebound at the margin; intercept a approximates the non-DPE baseline (appliances, cooking).
OLS standard errors are clustered by IRIS (neighbouring buildings share occupants and street-level shocks).

Also: which buildings Huber down-weights (vacancy / second homes?), how OLS reacts to trimming the tails, and a
sensitivity check that subtracts a fixed baseline of 1.5 or 2.5 MWh/home before comparing with the prediction.

Outputs: results/robust_coefficients.csv, results/baseline_sensitivity.csv, figures/robust_fit.*,
figures/additional/baseline_sensitivity.*, data/processed/buildings_robust.parquet (Huber weights and residuals, used by T4),
section "robust" of results/results.json.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from src import results_io
from src.config import PROCESSED, RESULTS, SEED
from src.plotstyle import HALF_WIDTH, OKABE_ITO, plt, save

LABELS = list("CDEFG")  # labels with n >= 100 (see T2)
BASELINES = [0.0, 1.5, 2.5]  # MWh/home of electricity outside the DPE's 5 uses
HUBER_T = 1.345
CENTRAL = list(range(1, 9)) + [16]  # arrondissements with many second homes / pied-à-terre (1st-8th, 16th)


def fit_all(b: pd.DataFrame, formula: str) -> dict:
    ols = smf.ols(formula, b).fit(cov_type="cluster", cov_kwds={"groups": b.code_iris.astype("category").cat.codes})
    hub = smf.rlm(formula, b, M=sm.robust.norms.HuberT(t=HUBER_T)).fit()
    med = smf.quantreg(formula, b).fit(q=0.5)
    return {"OLS": ols, "Huber": hub, "Median": med}


def coef_table(fits: dict, spec: str) -> pd.DataFrame:
    rows = []
    for name, f in fits.items():
        ci = f.conf_int()
        for term in f.params.index:
            rows.append({"spec": spec, "estimator": name, "term": term, "coef": f.params[term], "se": f.bse[term],
                         "ci_lo": ci.loc[term, 0], "ci_hi": ci.loc[term, 1]})
    return pd.DataFrame(rows)


def ols_trim_sensitivity(b: pd.DataFrame) -> pd.DataFrame:
    """Slope of each estimator after dropping the q lowest and q highest measured buildings."""
    rows = []
    for q in [0.0, 0.01, 0.025, 0.05]:
        lo, hi = b.meas.quantile([q, 1 - q])
        s = b[b.meas.between(lo, hi)]
        f = {"OLS": smf.ols("meas ~ pred", s).fit(),
             "Huber": smf.rlm("meas ~ pred", s, M=sm.robust.norms.HuberT(t=HUBER_T)).fit(),
             "Median": smf.quantreg("meas ~ pred", s).fit(q=0.5)}
        rows.append({"trim_each_tail": q, "n": len(s), **{f"slope_{k}": v.params["pred"] for k, v in f.items()},
                     **{f"intercept_{k}": v.params["Intercept"] for k, v in f.items()}})
    return pd.DataFrame(rows)


def attenuation_check(b: pd.DataFrame) -> dict:
    """Errors-in-variables check. The building's predicted kWh is the median over the flats that have a DPE, a noisy
    measure of the building's true predicted use, which attenuates the slope towards 0.
    (1) Split-half reliability: split each building's DPEs at random into two halves (buildings with >= 6 DPEs),
        correlate the half-medians across buildings, Spearman-Brown -> reliability lambda of the full-building value;
        corrected OLS slope = slope / lambda (single-regressor errors-in-variables correction).
    (2) Huber slope by number of electric DPEs per building: if noise drove the low slope, it would rise with n."""
    rng = np.random.default_rng(SEED)
    d = pd.read_parquet(PROCESSED / "dpe_elec_matched.parquet", columns=["key", "conso_5_usages_ef"])
    d = d[d.key.isin(b.key[b.n_dpe_elec >= 6])].copy()
    d["half"] = rng.integers(0, 2, len(d))
    h = d.pivot_table(index="key", columns="half", values="conso_5_usages_ef", aggfunc="median").dropna()
    r_half = np.corrcoef(np.log(h[0]), np.log(h[1]))[0, 1]
    r_half_lin = np.corrcoef(h[0], h[1])[0, 1]
    lam = 2 * r_half_lin / (1 + r_half_lin)
    ols_slope = smf.ols("meas ~ pred", b).fit().params["pred"]
    groups = pd.cut(b.n_dpe_elec, [2, 5, 11, 10_000], labels=["3-5", "6-11", "12+"])
    by_n = {}
    for g, s in b.groupby(groups, observed=True):
        f = smf.rlm("meas ~ pred", s, M=sm.robust.norms.HuberT(t=HUBER_T)).fit()
        by_n[str(g)] = {"n": len(s), "huber_slope": f.params["pred"], "huber_slope_se": f.bse["pred"]}
    return {"n_buildings_split_half": len(h), "split_half_corr": r_half_lin, "split_half_corr_log": r_half,
            "reliability_spearman_brown": lam, "ols_slope": ols_slope, "ols_slope_corrected": ols_slope / lam,
            "huber_slope_by_n_dpe": by_n}


def baseline_sensitivity(b: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for base in BASELINES:
        r = (b.meas - base) / b.pred
        for lab in LABELS:
            m = b.label == lab
            rows.append({"baseline_mwh": base, "label": lab, "n": int(m.sum()), "ratio_median": r[m].median(),
                         "share_ratio_lt_1": (r[m] < 1).mean(), "share_meas_below_baseline": (b.meas[m] < base).mean()})
        rows.append({"baseline_mwh": base, "label": "all", "n": len(b), "ratio_median": r.median(),
                     "share_ratio_lt_1": (r < 1).mean(), "share_meas_below_baseline": (b.meas < base).mean()})
    return pd.DataFrame(rows)


def fig_fit(b: pd.DataFrame, fits: dict) -> None:
    fig, ax = plt.subplots(figsize=HALF_WIDTH)
    hb = ax.hexbin(b.pred, b.meas, gridsize=45, extent=(0, 12, 0, 10), bins="log", cmap="Greys", mincnt=1,
                   linewidths=0)
    x = np.linspace(0, 12, 50)
    ax.plot(x, x, ":", color=OKABE_ITO["grey"], lw=1, label="measured = predicted")
    styles = {"OLS": (OKABE_ITO["vermillion"], "-"), "Huber": (OKABE_ITO["blue"], "--"),
              "Median": (OKABE_ITO["green"], "-.")}
    for name, f in fits.items():
        a, s = f.params["Intercept"], f.params["pred"]
        ax.plot(x, a + s * x, styles[name][1], color=styles[name][0], lw=1.3, label=f"{name}: {a:.2f} + {s:.2f}·pred")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.set_xlabel("Predicted final energy, DPE (MWh/home/yr)")
    ax.set_ylabel("Measured electricity, Enedis\n(MWh/home/yr)")
    ax.legend(frameon=False, loc="upper left", fontsize=6.5)
    cb = fig.colorbar(hb, ax=ax, pad=0.02)
    cb.set_label("Buildings", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    save(fig, "robust_fit")


def fig_baseline(sens: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=HALF_WIDTH)
    colours = [OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["vermillion"]]
    markers = ["o", "s", "^"]
    for base, c, mk in zip(BASELINES, colours, markers):
        s = sens[(sens.baseline_mwh == base) & (sens.label != "all")]
        ax.plot(s.label, s.ratio_median, marker=mk, color=c, lw=1, ms=4,
                label="no baseline" if base == 0 else f"minus {base:.1f} MWh/home")
    ax.axhline(1, color=OKABE_ITO["grey"], lw=0.6, ls=":")
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("DPE label (building mode)")
    ax.set_ylabel("(Measured − baseline) / predicted")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "baseline_sensitivity")


def main() -> None:
    b = pd.read_parquet(PROCESSED / "buildings.parquet")
    b = b.assign(meas=b.meas_kwh / 1000, pred=b.pred_kwh / 1000, surface10=b.surface_m2 / 10,
                 int100=b.pred_kwh_m2 / 100)

    fits = fit_all(b, "meas ~ pred")
    fits_s = fit_all(b, "meas ~ pred + surface10")
    fits_ok = fit_all(b[b.coverage_ok], "meas ~ pred")
    # Predicted intensity (kWh/m2, what the label encodes) holding flat size fixed, and size alone
    fits_i = fit_all(b, "meas ~ surface10 + int100")
    fits_size = fit_all(b, "meas ~ surface10")
    fits_int = fit_all(b, "meas ~ int100")
    coefs = pd.concat([coef_table(fits, "meas ~ pred"), coef_table(fits_s, "meas ~ pred + surface/10m2"),
                       coef_table(fits_ok, "meas ~ pred [coverage_ok]"),
                       coef_table(fits_i, "meas ~ surface/10m2 + intensity/100kWh_m2"),
                       coef_table(fits_size, "meas ~ surface/10m2"),
                       coef_table(fits_int, "meas ~ intensity/100kWh_m2")])
    coefs.to_csv(RESULTS / "robust_coefficients.csv", index=False)

    # Who does Huber down-weight?
    hub = fits["Huber"]
    b["huber_weight"] = hub.weights
    b["huber_resid"] = hub.resid
    b["huber_resid_scaled"] = hub.resid / hub.scale
    down = b.huber_weight < 1
    low, high = down & (b.huber_resid < 0), down & (b.huber_resid > 0)
    central = b.arrondissement.isin(CENTRAL)
    b.to_parquet(PROCESSED / "buildings_robust.parquet", index=False)

    atten = attenuation_check(b)
    trim = ols_trim_sensitivity(b)
    trim.to_csv(RESULTS / "robust_trim_sensitivity.csv", index=False)
    sens = baseline_sensitivity(b)
    sens.to_csv(RESULTS / "baseline_sensitivity.csv", index=False)
    fig_fit(b, fits)
    fig_baseline(sens)

    def p(fs, est, term):
        return fs[est].params[term]

    out = {
        "n_buildings": len(b),
        "n_buildings_coverage_ok": int(b.coverage_ok.sum()),
        "huber_t": HUBER_T,
        "coefficients": {spec: {f"{r.estimator}_{r.term}": {"coef": r.coef, "se": r.se, "ci_lo": r.ci_lo,
                                                             "ci_hi": r.ci_hi}
                                for r in g.itertuples()} for spec, g in coefs.groupby("spec")},
        "slope": {k: p(fits, k, "pred") for k in fits},
        "intercept_mwh": {k: p(fits, k, "Intercept") for k in fits},
        "slope_with_surface": {k: p(fits_s, k, "pred") for k in fits_s},
        "surface_per_10m2_mwh": {k: p(fits_s, k, "surface10") for k in fits_s},
        "intercept_with_surface_mwh": {k: p(fits_s, k, "Intercept") for k in fits_s},
        "slope_coverage_ok": {k: p(fits_ok, k, "pred") for k in fits_ok},
        "ols_r2": fits["OLS"].rsquared,
        "ols_r2_with_surface": fits_s["OLS"].rsquared,
        "ols_r2_surface_only": fits_size["OLS"].rsquared,
        "ols_r2_intensity_only": fits_int["OLS"].rsquared,
        "ols_r2_surface_and_intensity": fits_i["OLS"].rsquared,
        "intensity_per_100kwh_m2_given_surface_mwh": {k: p(fits_i, k, "int100") for k in fits_i},
        "surface_per_10m2_given_intensity_mwh": {k: p(fits_i, k, "surface10") for k in fits_i},
        "intensity_per_100kwh_m2_alone_mwh": {k: p(fits_int, k, "int100") for k in fits_int},
        "corr_pred_surface": b[["pred", "surface10"]].corr().iat[0, 1],
        "corr_intensity_surface": b[["int100", "surface10"]].corr().iat[0, 1],
        "huber_scale_mwh": hub.scale,
        "share_downweighted": down.mean(),
        "share_downweighted_low": low.mean(),
        "share_downweighted_high": high.mean(),
        "downweighted_low_median_meas_mwh": b.meas[low].median(),
        "downweighted_high_median_meas_mwh": b.meas[high].median(),
        "not_downweighted_median_meas_mwh": b.meas[~down].median(),
        "share_central_among_downweighted_low": central[low].mean(),
        "share_central_among_downweighted_high": central[high].mean(),
        "share_central_among_not_downweighted": central[~down].mean(),
        "share_central_all": central.mean(),
        "central_arrondissements": CENTRAL,
        "label_mix_downweighted_low": b.label[low].value_counts(normalize=True).to_dict(),
        "label_mix_downweighted_high": b.label[high].value_counts(normalize=True).to_dict(),
        "surface_median_downweighted_high": b.surface_m2[high].median(),
        "surface_median_not_downweighted": b.surface_m2[~down].median(),
        "trim_sensitivity": trim.to_dict(orient="list"),
        "baseline_sensitivity": {f"{r.baseline_mwh}_{r.label}": {"ratio_median": r.ratio_median,
                                                                  "share_ratio_lt_1": r.share_ratio_lt_1,
                                                                  "share_meas_below_baseline":
                                                                      r.share_meas_below_baseline}
                                 for r in sens.itertuples()},
        "baselines_mwh": BASELINES,
    }
    out["attenuation"] = atten
    results_io.update("robust", out)
    print(atten)
    pd.set_option("display.width", 200)
    print(coefs.round(3).to_string(index=False))
    print(trim.round(3).to_string(index=False))
    print(sens.round(3).to_string(index=False))
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()
           if k.startswith(("share", "down", "not_", "surface_median", "label_mix", "ols_r2", "huber_scale"))})


if __name__ == "__main__":
    main()
