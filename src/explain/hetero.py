"""H (v3): heterogeneity of the weather response per m2, gamma(x). Associational, not causal.

After R1/R1b, real heating follows floor area: kWh_bt = alpha_{b,period} + eta_t + gamma * surface_b * d_t + e_bt,
d_t = DJU_t / DJU_normal, gamma ~ 27 kWh/m2 per normal winter, and the DPE's predicted intensity adds nothing given
size. H asks whether gamma varies with building features, gamma = gamma(x_b), and whether the DPE (predicted heating
intensity, label) explains any of that variation once the other features are in.

Method (option (i) of TASKS.md at tag dev-history, gradient-boosted varying coefficient, fitted in two stages):
  1. Per-building weather response. y~ = two-way FE residual of kWh/home (within building x period, year dummies
     partialled out, as in R1); d^ = d_t demeaned within building x period. dev_b = sum d^ y~ / sum d^2 estimates
     beta_b - mean(beta): year effects remove shocks common to all buildings (2020 lockdown, 2022 crisis news), so
     only deviations from the city-wide response are identified. The level is anchored by the proportional
     model beta_b = a * surface_b. Main: a in-sample (WLS of dev_b on surface_b, weights 1/Var(dev_b); beta_b =
     dev_b - c + a * mean(surface)). Why not R1b's 27 kWh/m2 directly: this sample's uncorrected slope is lower
     (surface error, median vs mean), and the mismatch / surface_b creates a spurious size trend in gamma_b. R1b's
     anchor and its CI ends are checks. Then gamma_b = beta_b / surface_b.
     Noise: Var(dev_b) = sigma_e,b^2 / sum d^2, with sigma_e,b^2 smoothed (log residual variance on log homes and
     log use, smearing correction), because a 5-df per-building variance would make the weights noisy.
  2. LightGBM for gamma(x) with weights 1 / Var(gamma_b) = surface_b^2 / Var(dev_b). With these weights, least squares
     on gamma_b is the same as least squares on beta_b = surface_b * gamma(x_b): it fits the varying coefficient of
     surface x DJU. Target noise adds variance, not bias.
Why not (ii) a causal forest or (iii) interaction trees: gamma(x) is a descriptive conditional mean, there is no
treatment; boosting with spatial CV is what T5 uses, so the Predict half of the report stays one method.

Sample: buildings whose residual variance exceeds the 99.9% chi2 bound for their df are dropped as unstable (use per
home jumps, e.g. vacancy); check without this trimming. Within the pre-crisis period the weather contrast comes mostly
from 2020 (mild) vs 2021 (cold), and 2020 was the lockdown year, so building-specific lockdown behaviour can load onto
gamma_b: check with 2020 dropped (correlation of gamma_b with the main version, and the same key test).

Validation: the 20 spatial blocks of T5 (k-means on Lambert-93) -> 5 GroupKFold folds; Optuna nested on a 3-fold
spatial inner CV (weighted MSE). Out-of-fold weighted R2 against a constant gamma (= the R1 model). Ceiling: the
signal share of gamma_b's weighted variance, 1 - (n / sum w) / Var_w(gamma_b).
Key test: building + location features with vs without the DPE (predicted heating intensity, label); difference in
out-of-fold R2 with a spatial block bootstrap CI. Checks: high-coverage buildings (features measured with less
error, coverage >= median), and R1b's anchor with its CI ends (they add a size trend a_diff * mean(surface) / surface).
Interpretation: TreeSHAP of the full model (kWh/m2), and a weighted linear check.

Outputs: results/hetero_cv.csv, results/hetero_shap.csv, figures/additional/v3_hetero.png, section "hetero" of results.json.
"""
import json
import warnings

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import shap
import statsmodels.api as sm
from scipy.stats import chi2
from sklearn.model_selection import GroupKFold

from src import results_io
from src.predict.boosting import NICE, spatial_blocks
from src.config import PROCESSED, RESULTS, SEED
from src.data.features import BUILDING_FEATURES, LOCATION_FEATURES
from src.plotstyle import OKABE_ITO, plt, save
from src.explain.thermo import add_weather, load_panel
from src.explain.theta_me import fe_resid

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

N_FOLDS, N_INNER, N_TRIALS, N_BOOT = 5, 3, 20, 2000
DPE_FEATURES = ["pred_heat_kwh_m2", "label_num"]
NICE_H = {**NICE, "pred_heat_kwh_m2": "DPE predicted heating per m²", "label_num": "DPE label (A=1 … G=7)"}
MODELS = {
    "building + location": BUILDING_FEATURES + LOCATION_FEATURES,
    "building + location + DPE": BUILDING_FEATURES + LOCATION_FEATURES + DPE_FEATURES,
    "DPE only": DPE_FEATURES,
}


# ---------------------------------------------------------------- stage 1: per-building weather response
def building_responses(anchor: float | None, drop_years: tuple = (), trim: bool = True) -> pd.DataFrame:
    r = results_io.load()
    w = r["weather"]
    dju = {int(k): v for k, v in w["dju_by_year"].items()}
    ref = w["dju_normal_1991_2020"]
    d = add_weather(load_panel(), dju, ref)
    d = d[~d.year.isin(drop_years)].reset_index(drop=True)
    d["dd"] = d.dju / ref
    d["yt"] = fe_resid(d, ["kwh_per_home"])[:, 0]
    d["dh"] = d.dd - d.groupby("bp").dd.transform("mean")
    g = d.assign(sxx=d.dh ** 2, sxy=d.dh * d.yt).groupby("key").agg(
        sxx=("sxx", "sum"), sxy=("sxy", "sum"), n=("year", "size"), n_per=("bp", "nunique"),
        surface_m2=("surface_m2", "first"), n_homes=("n_homes", "median"), kwh=("kwh_per_home", "mean"))
    g["dev"] = g.sxy / g.sxx
    d = d.merge(g[["dev"]], left_on="key", right_index=True)
    rss = (d.yt - d.dev * d.dh).pow(2).groupby(d.key).sum()
    g["df"] = g.n - g.n_per - 1
    g = g[(g.df >= 3) & (g.sxx > 0)].copy()
    g["s2"] = rss.loc[g.index] / g.df
    # smoothed residual variance: log s2 ~ log homes + log use (smearing back-transform). Two passes: the model is
    # refitted without the buildings flagged as unstable, because their heavy tails inflate the smearing factor
    # (and hence the noise attributed to every stable building).
    X = sm.add_constant(np.log(g[["n_homes", "kwh"]]))
    keep = pd.Series(True, index=g.index)
    for _ in range(2):
        fit = sm.OLS(np.log(g.s2[keep]), X[keep]).fit()
        g["sigma2_e"] = np.exp(fit.predict(X)) * np.mean(np.exp(fit.resid))
        # unstable: residual variance beyond the 99.9% chi2 bound for its df (use per home jumps, e.g. vacancy or a
        # change of use); such buildings would dominate a squared-error fit through the target's heavy tails
        g["unstable"] = g.s2 / g.sigma2_e > chi2.ppf(0.999, g.df) / g.df
        keep = ~g.unstable
    g["var_dev"] = g.sigma2_e / g.sxx
    g["var_dev_raw"] = g.s2 / g.sxx  # unbiased per building, used for the signal share
    n_unstable = int(g.unstable.sum())
    if trim:
        g = g[~g.unstable].copy()
    s_bar = g.surface_m2.mean()
    if anchor is None:
        # in-sample anchor: WLS dev_b = c + a (surface_b - s_bar), weights 1/Var(dev_b) (the boosting weights on the
        # beta scale); beta_b = dev_b - c + a s_bar, so that beta = a * surface has no residual linear size trend
        ls = sm.WLS(g.dev, sm.add_constant(g.surface_m2 - s_bar), weights=1 / g.var_dev).fit()
        shift, anchor = ls.params["const"], ls.params["surface_m2"]
        g.attrs.update(anchor_se=float(ls.bse["surface_m2"]))
    else:
        shift = 0.0
    g["beta"] = g.dev - shift + anchor * s_bar
    g["gamma"] = g.beta / g.surface_m2
    g["var_gamma"] = g.var_dev / g.surface_m2 ** 2
    g["var_gamma_raw"] = g.var_dev_raw / g.surface_m2 ** 2
    g["w"] = 1 / g.var_gamma
    g.attrs.update(s_bar=s_bar, var_model_r2=fit.rsquared, n_unstable=n_unstable, anchor=float(anchor),
                   shift=float(shift))
    return g


def signal_share(gamma: np.ndarray, w: np.ndarray, var_raw: np.ndarray) -> dict:
    """Share of the weighted variance of gamma_b that is not noise. Main: noise from each building's own residual
    variance (unbiased, E[s2] = sigma2); the smoothed-model version is reported next to it."""
    m = np.average(gamma, weights=w)
    v = np.average((gamma - m) ** 2, weights=w)
    noise = np.average(var_raw, weights=w)
    noise_model = len(w) / w.sum()
    return {"weighted_mean": m, "weighted_var": v, "weighted_noise_var": noise, "signal_share": 1 - noise / v,
            "signal_sd": float(np.sqrt(max(v - noise, 0))), "weighted_noise_var_model": noise_model,
            "signal_share_model": 1 - noise_model / v}


# ---------------------------------------------------------------- stage 2: boosting with spatial CV
def params(trial=None, fixed=None) -> dict:
    p = {"objective": "regression", "n_estimators": 400, "verbose": -1, "random_state": SEED, "deterministic": True,
         "force_row_wise": True, "n_jobs": 4}
    if trial is not None:
        p.update({"learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
                  "num_leaves": trial.suggest_int("num_leaves", 4, 32, log=True),
                  "min_child_samples": trial.suggest_int("min_child_samples", 50, 800, log=True),
                  "subsample": trial.suggest_float("subsample", 0.6, 1.0), "subsample_freq": 1,
                  "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                  "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30, log=True)})
    if fixed:
        p.update(fixed)
    return p


def to_X(f: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    X = f[cols].copy()
    if "arrondissement" in X:
        X["arrondissement"] = X.arrondissement.astype("category")
    return X


def wmse(y, yhat, w) -> float:
    return float(np.average((y - yhat) ** 2, weights=w))


def tune(X, y, w, groups, seed) -> dict:
    def objective(trial):
        p = params(trial)
        errs = []
        for tr, va in GroupKFold(N_INNER).split(X, y, groups):
            m = lgb.LGBMRegressor(**p).fit(X.iloc[tr], y[tr], sample_weight=w[tr])
            errs.append(wmse(y[va], m.predict(X.iloc[va]), w[va]))
        return np.mean(errs)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=N_TRIALS)
    return params(fixed={**study.best_params, "subsample_freq": 1})


def oof_predictions(f: pd.DataFrame, groups: np.ndarray, fixed: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Out-of-fold predictions for the constant and every model. fixed: {model: params} skips the tuning."""
    y, w = f.gamma.to_numpy(), f.w.to_numpy()
    pred = pd.DataFrame(index=f.index)
    pred["constant (R1)"] = np.nan
    used = {m: [] for m in MODELS}
    for k, (tr, te) in enumerate(GroupKFold(N_FOLDS).split(f, y, groups)):
        pred.iloc[te, 0] = np.average(y[tr], weights=w[tr])
        for name, cols in MODELS.items():
            X = to_X(f, cols)
            p = fixed[name] if fixed else tune(X.iloc[tr], y[tr], w[tr], groups[tr], SEED + k)
            used[name].append(p)
            m = lgb.LGBMRegressor(**p).fit(X.iloc[tr], y[tr], sample_weight=w[tr])
            pred.loc[pred.index[te], name] = m.predict(X.iloc[te])
    pred["fold"] = -1
    for k, (_, te) in enumerate(GroupKFold(N_FOLDS).split(f, y, groups)):
        pred.iloc[te, pred.columns.get_loc("fold")] = k
    return pred, used


def r2_table(f: pd.DataFrame, pred: pd.DataFrame, groups: np.ndarray, rng) -> tuple[pd.DataFrame, dict]:
    y, w = f.gamma.to_numpy(), f.w.to_numpy()
    base = (y - pred["constant (R1)"].to_numpy()) ** 2
    rows = []
    for name in MODELS:
        e = (y - pred[name].to_numpy()) ** 2
        folds = [1 - np.average(e[pred.fold == k], weights=w[pred.fold == k])
                 / np.average(base[pred.fold == k], weights=w[pred.fold == k]) for k in range(N_FOLDS)]
        rows.append({"model": name, "r2_oof": 1 - np.average(e, weights=w) / np.average(base, weights=w),
                     "r2_fold_mean": np.mean(folds), "r2_fold_sd": np.std(folds, ddof=1),
                     "wmse": np.average(e, weights=w), "wmse_constant": np.average(base, weights=w)})
    tab = pd.DataFrame(rows)
    # key test: R2(with DPE) - R2(without), spatial block bootstrap (resample the 20 blocks)
    e1 = (y - pred["building + location"].to_numpy()) ** 2
    e2 = (y - pred["building + location + DPE"].to_numpy()) ** 2
    ub = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ub}
    reps = []
    for _ in range(N_BOOT):
        ii = np.concatenate([idx[g] for g in rng.choice(ub, len(ub))])
        b = np.average(base[ii], weights=w[ii])
        reps.append((np.average(e1[ii], weights=w[ii]) - np.average(e2[ii], weights=w[ii])) / b)
    delta = float((np.average(e1, weights=w) - np.average(e2, weights=w)) / np.average(base, weights=w))
    test = {"delta_r2_dpe": delta, "delta_r2_dpe_ci": list(np.percentile(reps, [2.5, 97.5])),
            "folds_dpe_better": int(sum(
                np.average(e2[pred.fold == k], weights=w[pred.fold == k])
                < np.average(e1[pred.fold == k], weights=w[pred.fold == k]) for k in range(N_FOLDS)))}
    return tab, test


def linear_check(f: pd.DataFrame) -> dict:
    """WLS of gamma_b on standardised building features + DPE features (no location); coefficients per SD."""
    cols = BUILDING_FEATURES + DPE_FEATURES
    Z = f[cols].copy()
    Z = Z.fillna(Z.median())
    Z = (Z - Z.mean()) / Z.std(ddof=0).replace(0, 1)
    m = sm.WLS(f.gamma, sm.add_constant(Z), weights=f.w).fit(cov_type="cluster", cov_kwds={"groups": f.block})
    return {c: {"coef_per_sd": m.params[c], "se": m.bse[c]} for c in ["surface_m2", *DPE_FEATURES]} | {
        "r2_in_sample": m.rsquared}


def main() -> None:
    rng = np.random.default_rng(SEED)
    r = results_io.load()
    sc = r["size_check"]["heat_surface_both_error"]["surface"]
    anchor, (a_lo, a_hi) = sc["coef"], sc["ci"]

    feats = pd.read_parquet(PROCESSED / "features.parquet")
    blocks = pd.Series(spatial_blocks(feats), index=feats.key)  # T5's blocks on the full sample
    b = pd.read_parquet(PROCESSED / "buildings.parquet").set_index("key")
    feats = feats.set_index("key")
    feats["pred_heat_kwh_m2"] = b.pred_heat_kwh / b.surface_m2
    feats["label_num"] = b.label_median_num
    feats["coverage"] = b.coverage

    def assemble(a, **kw):
        g = building_responses(a, **kw)
        f = feats.drop(columns=["surface_m2", "n_homes"]).join(g[["gamma", "w", "var_gamma", "var_gamma_raw",
                                                                   "surface_m2"]],
                                                                how="inner")
        f["block"] = blocks.loc[f.index].to_numpy()
        return g, f.sort_index()

    g, f = assemble(None)
    groups = f.block.to_numpy()
    sig = signal_share(f.gamma.to_numpy(), f.w.to_numpy(), f.var_gamma_raw.to_numpy())

    pred, used = oof_predictions(f, groups)
    tab, test = r2_table(f, pred, groups, rng)

    # final model on all data (tuned on the full spatial CV), TreeSHAP in kWh/m2
    cols = MODELS["building + location + DPE"]
    X = to_X(f, cols)
    p_full = tune(X, f.gamma.to_numpy(), f.w.to_numpy(), groups, SEED)
    full = lgb.LGBMRegressor(**p_full).fit(X, f.gamma, sample_weight=f.w)
    sv = shap.TreeExplainer(full).shap_values(X)
    imp = pd.DataFrame({"feature": cols, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values(
        "mean_abs_shap", ascending=False).reset_index(drop=True)
    imp["share"] = imp.mean_abs_shap / imp.mean_abs_shap.sum()
    imp["rank"] = np.arange(1, len(imp) + 1)
    imp.to_csv(RESULTS / "hetero_shap.csv", index=False)
    # direction of the top features: correlation of SHAP value with the feature value
    direction = {c: float(pd.Series(sv[:, i]).corr(pd.Series(X[c].cat.codes if c == "arrondissement"
                                                                 else X[c]).reset_index(drop=True)))
                 for i, c in enumerate(cols)}

    # checks, with the per-fold parameters of the main run held fixed (one tuned set per model and fold)
    def fixed_cv(ff):
        gg = ff.block.to_numpy()
        pr = pd.DataFrame(index=ff.index)
        y, w = ff.gamma.to_numpy(), ff.w.to_numpy()
        pr["constant (R1)"] = np.nan
        pr["fold"] = -1
        for k, (tr, te) in enumerate(GroupKFold(N_FOLDS).split(ff, y, gg)):
            pr.iloc[te, 0] = np.average(y[tr], weights=w[tr])
            pr.iloc[te, pr.columns.get_loc("fold")] = k
            for name, cc in MODELS.items():
                Xc = to_X(ff, cc)
                m = lgb.LGBMRegressor(**used[name][k]).fit(Xc.iloc[tr], y[tr], sample_weight=w[tr])
                pr.loc[pr.index[te], name] = m.predict(Xc.iloc[te])
        t, te_ = r2_table(ff, pr, gg, rng)
        return {"r2": dict(zip(t.model, t.r2_oof)), **te_, "signal_share":
                signal_share(y, w, ff.var_gamma_raw.to_numpy())["signal_share"], "n": len(ff)}

    checks = {"high_coverage": fixed_cv(f[f.coverage >= f.coverage.median()])}
    for tag, a in (("anchor_r1b", anchor), ("anchor_r1b_low", a_lo), ("anchor_r1b_high", a_hi)):
        fa = assemble(a)[1]
        checks[tag] = fixed_cv(fa)
        checks[tag]["linear_surface_per_sd"] = linear_check(fa)["surface_m2"]
    checks["no_trim"] = fixed_cv(assemble(None, trim=False)[1])
    checks["prespecified"] = fixed_cv(assemble(anchor, trim=False)[1])  # R1b anchor, no trimming (first design)
    g20, f20 = assemble(None, drop_years=(2020,))
    checks["without_2020"] = fixed_cv(f20)
    common = f.index.intersection(f20.index)
    checks["without_2020"]["corr_gamma_with_main"] = float(np.corrcoef(f.gamma.loc[common], f20.gamma.loc[common])[0, 1])

    lin = linear_check(f)
    tab.to_csv(RESULTS / "hetero_cv.csv", index=False)
    by_label = f.groupby(b.label.reindex(f.index)).apply(
        lambda x: pd.Series({"gamma_wmean": np.average(x.gamma, weights=x.w), "n": len(x)})).to_dict("index")

    out = {
        "anchor_in_sample": g.attrs["anchor"], "anchor_in_sample_se": g.attrs["anchor_se"],
        "anchor_shift_kwh": g.attrs["shift"], "anchor_gamma_r1b": anchor, "anchor_r1b_ci": [a_lo, a_hi], "surface_mean_m2": g.attrs["s_bar"],
        "variance_model_r2": g.attrs["var_model_r2"], "n_buildings": len(f), "n_unstable_dropped": g.attrs["n_unstable"],
        "gamma_median": float(f.gamma.median()), "target": sig, "cv": tab.set_index("model").to_dict("index"),
        "key_test": test, "checks": checks, "linear_check": lin, "gamma_wmean_by_label": by_label,
        "shap": imp.set_index("feature")[["mean_abs_shap", "share", "rank"]].to_dict("index"),
        "shap_direction_corr": direction, "params_full": {k: v for k, v in p_full.items()
                                                          if k not in ("verbose", "n_jobs")},
    }
    results_io.update("hetero", out)
    fig_hetero(tab, sig, test, imp)
    print(json.dumps({"target": sig, "key_test": test, "checks": checks, "linear": lin}, indent=1, default=float))
    print(tab.round(4).to_string())
    print(imp.head(12).round(4).to_string())


def fig_hetero(tab: pd.DataFrame, sig: dict, test: dict, imp: pd.DataFrame) -> None:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.4, 4.6), gridspec_kw={"height_ratios": [1, 1.7]})
    names = ["DPE only", "building + location", "building + location + DPE"]
    lab = {"DPE only": "DPE only", "building + location": "Building + loc.",
           "building + location + DPE": "Building + loc. + DPE"}
    t = tab.set_index("model")
    vals = [t.loc[n, "r2_oof"] * 100 for n in names]
    cols = [OKABE_ITO["vermillion"], OKABE_ITO["blue"], OKABE_ITO["sky"]]
    a1.barh(range(3), vals, color=cols, height=0.55)
    for k, v in enumerate(vals):
        a1.text(max(v, 0) + 0.5, k, f"{v:.2f}%", va="center", fontsize=6.5)
    ceil = sig["signal_share"] * 100
    a1.axvline(ceil, color=OKABE_ITO["black"], ls="--", lw=0.8)
    a1.text(ceil - 0.5, 1.0, f"ceiling {ceil:.0f}%\n(signal share)", fontsize=6, ha="right", va="center")
    a1.axvline(0, color=OKABE_ITO["grey"], lw=0.6)
    a1.set_xlim(-1, max(30, ceil + 2))
    a1.set_yticks(range(3), [lab[n] for n in names])
    a1.set_xlabel("Out-of-fold R² vs constant γ (%), spatial block CV")
    a1.set_title("(a) Can building features predict γ?", loc="left", fontsize=7)
    top = imp.head(10).iloc[::-1]
    c2 = [OKABE_ITO["vermillion"] if f in DPE_FEATURES else OKABE_ITO["blue"] for f in top.feature]
    a2.barh(range(len(top)), top.mean_abs_shap, color=c2, height=0.65)
    a2.set_yticks(range(len(top)), [NICE_H.get(f, f) for f in top.feature])
    a2.set_xlabel("Mean |SHAP| (kWh/m² per normal winter)")
    a2.set_title(f"(b) What the fitted model uses (red = DPE)\n     out-of-fold R² "
                 f"{t.loc['building + location + DPE', 'r2_oof'] * 100:.1f}%: not stable drivers", loc="left",
                 fontsize=7)
    fig.tight_layout()
    save(fig, "v3_hetero")


if __name__ == "__main__":
    main()
