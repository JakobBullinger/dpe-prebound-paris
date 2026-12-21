"""T5: what predicts measured electricity per home? 3-way ablation with spatial block cross-validation.

Models (target: measured kWh/home; LightGBM is trained on log kWh and predictions are exp-transformed):
  (a)  DPE prediction alone: raw `conso_5_usages_ef` (building median), and a calibrated version
       (Huber fit measured ~ predicted on the training folds).
  ref  surface only (Huber fit measured ~ surface on the training folds), the T3 finding.
  (b)  LightGBM on raw building features (size, period, insulation, heating generator; no DPE consumption output).
  (c)  (b) + location (arrondissement as categorical, Lambert-93 x/y).

CV: 20 spatial blocks (k-means on Lambert-93 coordinates) -> 5 GroupKFold folds. Random 5-fold CV is run once
for (c) to show the leakage. Optuna: nested, N_TRIALS per outer fold, tuned on a 3-fold spatial inner CV.

SHAP: LightGBM on log(measured/predicted) from raw building features only (which features does the DPE mis-weight?),
tuned with the same spatial CV, then TreeSHAP on all buildings.

Outputs: results/boosting_cv.csv, results/boosting_folds.csv, results/shap_importance.csv, figures/boosting_ablation.png,
figures/shap_residual.png, section "boosting" of results/results.json.
"""
import warnings

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import shap
import statsmodels.api as sm
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold

from src import results_io
from src.config import PROCESSED, RESULTS, SEED
from src.features import BUILDING_FEATURES, LOCATION_FEATURES
from src.plotstyle import HALF_WIDTH, OKABE_ITO, plt, save

N_BLOCKS = 20
N_FOLDS = 5
N_INNER = 3
N_TRIALS = 20
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)

NICE = {"surface_m2": "Flat surface", "log_n_homes": "Homes in building (log)", "period_ord": "Construction period",
        "share_pre1948": "Share built before 1948", "ins_envelope": "Insulation: envelope",
        "ins_walls": "Insulation: walls", "ins_windows": "Insulation: windows", "ins_floor": "Insulation: floor",
        "ins_roof": "Insulation: roof", "ubat": "U-value (Ubat)", "inertia": "Thermal inertia",
        "share_vent_post2012": "Ventilation after 2012", "ceiling_height": "Ceiling height",
        "gen_convector": "Heating: convectors", "gen_radiator": "Heating: NFC radiators",
        "gen_storage": "Heating: storage heaters", "gen_radiant_panel": "Heating: radiant panels",
        "gen_heat_pump": "Heating: heat pump", "gen_underfloor": "Heating: underfloor",
        "arrondissement": "Arrondissement", "x_l93": "x (L93)", "y_l93": "y (L93)"}


def spatial_blocks(f: pd.DataFrame) -> np.ndarray:
    return KMeans(N_BLOCKS, n_init=10, random_state=SEED).fit_predict(f[["x_l93", "y_l93"]])


def lgb_params(trial: optuna.Trial | None = None, fixed: dict | None = None) -> dict:
    base = {"objective": "regression", "n_estimators": 400, "verbose": -1, "random_state": SEED,
            "deterministic": True, "force_row_wise": True, "n_jobs": 4}
    if trial is not None:
        base.update({
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 64, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 200, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0), "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        })
    if fixed:
        base.update(fixed)
    return base


def to_X(f: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    X = f[cols].copy()
    if "arrondissement" in X:
        X["arrondissement"] = X.arrondissement.astype("category")
    return X


def tune(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, seed: int) -> dict:
    """Optuna on a spatial inner CV; returns the best LightGBM parameters (MAE on the log target)."""
    inner = GroupKFold(N_INNER)

    def objective(trial):
        p = lgb_params(trial)
        errs = []
        for tr, va in inner.split(X, y, groups):
            m = lgb.LGBMRegressor(**p).fit(X.iloc[tr], y[tr])
            errs.append(mean_absolute_error(y[va], m.predict(X.iloc[va])))
        return np.mean(errs)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=N_TRIALS)
    return lgb_params(fixed={**study.best_params, "subsample_freq": 1})


def huber_predict(x_tr, y_tr, x_te) -> np.ndarray:
    fit = sm.RLM(y_tr, sm.add_constant(x_tr), M=sm.robust.norms.HuberT()).fit()
    return fit.predict(sm.add_constant(x_te))


def metrics(y, yhat) -> dict:
    return {"mae_kwh": mean_absolute_error(y, yhat), "r2": r2_score(y, yhat),
            "spearman": spearmanr(y, yhat).statistic, "bias_kwh": float(np.mean(yhat - y))}


def cross_validate(f: pd.DataFrame, splitter, groups, tag: str, models: list[str]) -> pd.DataFrame:
    y = f.meas_kwh.to_numpy()
    ylog = np.log(y)
    rows = []
    for k, (tr, te) in enumerate(splitter.split(f, y, groups)):
        preds = {}
        if "a_dpe_raw" in models:
            preds["a_dpe_raw"] = f.pred_kwh.to_numpy()[te]
        if "a_dpe_calibrated" in models:
            preds["a_dpe_calibrated"] = huber_predict(f.pred_kwh.to_numpy()[tr], y[tr], f.pred_kwh.to_numpy()[te])
        if "ref_surface" in models:
            preds["ref_surface"] = huber_predict(f.surface_m2.to_numpy()[tr], y[tr], f.surface_m2.to_numpy()[te])
        for name, cols in [("b_building", BUILDING_FEATURES), ("c_building_location",
                                                                BUILDING_FEATURES + LOCATION_FEATURES)]:
            if name not in models:
                continue
            X = to_X(f, cols)
            p = tune(X.iloc[tr], ylog[tr], groups[tr], seed=SEED + k)
            m = lgb.LGBMRegressor(**p).fit(X.iloc[tr], ylog[tr])
            preds[name] = np.exp(m.predict(X.iloc[te]))
        for name, yhat in preds.items():
            rows.append({"cv": tag, "fold": k, "model": name, "n_test": len(te), **metrics(y[te], yhat)})
        print(f"  {tag} fold {k}: " + ", ".join(f"{n} {r['mae_kwh']:.0f}" for n, r in
                                                 zip(preds, rows[-len(preds):])), flush=True)
    return pd.DataFrame(rows)


def shap_residual(f: pd.DataFrame, groups: np.ndarray) -> tuple[pd.DataFrame, dict, object, pd.DataFrame]:
    """Which raw building features explain log(measured/predicted), i.e. what the DPE calculation mis-weights."""
    X = to_X(f, BUILDING_FEATURES)
    y = np.log(f.ratio.to_numpy())
    p = tune(X, y, groups, seed=SEED)
    # spatial CV R2 of the residual model (is the gap predictable from building features at all?)
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(N_FOLDS).split(X, y, groups):
        oof[te] = lgb.LGBMRegressor(**p).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    m = lgb.LGBMRegressor(**p).fit(X, y)
    sv = shap.TreeExplainer(m)(X)
    imp = pd.DataFrame({"feature": X.columns, "mean_abs_shap": np.abs(sv.values).mean(axis=0)})
    # direction: correlation between feature value and its SHAP value
    imp["direction"] = [pd.Series(X[c].to_numpy()).corr(pd.Series(sv.values[:, i]), method="spearman")
                        for i, c in enumerate(X.columns)]
    imp = imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    info = {"params": {k: v for k, v in p.items() if k not in ("verbose", "n_jobs")},
            "cv_r2_log_ratio": r2_score(y, oof), "cv_mae_log_ratio": mean_absolute_error(y, oof),
            "sd_log_ratio": float(np.std(y))}
    return imp, info, sv, X


def fig_ablation(summary: pd.DataFrame) -> None:
    order = [("a_dpe_raw", "spatial", "(a) DPE prediction, raw"),
             ("a_dpe_calibrated", "spatial", "(a) DPE prediction, recalibrated"),
             ("ref_surface", "spatial", "Surface only (linear)"),
             ("b_building", "spatial", "(b) LightGBM: building features"),
             ("c_building_location", "spatial", "(c) (b) + location"),
             ("c_building_location", "random", "(c) with random CV (comparison)")]
    rows = [summary[(summary.model == m) & (summary.cv == c)].iloc[0] for m, c, _ in order]
    colours = [OKABE_ITO["vermillion"], OKABE_ITO["vermillion"], OKABE_ITO["grey"], OKABE_ITO["blue"],
               OKABE_ITO["blue"], OKABE_ITO["sky"]]
    fig, ax = plt.subplots(figsize=(HALF_WIDTH[0], 2.3))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r.mae_kwh_mean for r in rows], xerr=[r.mae_kwh_sd for r in rows], color=colours, height=0.6,
            error_kw={"lw": 0.8, "capsize": 2})
    for yi, r in zip(y, rows):
        ax.text(r.mae_kwh_mean + r.mae_kwh_sd + 40, yi, f"{r.mae_kwh_mean:,.0f}  (R² {r.r2_mean:.2f})", va="center",
                fontsize=6.5)
    ax.set_yticks(y, [lab for *_, lab in order])
    ax.set_xlabel("Mean absolute error, spatial-block CV (kWh/home/yr)")
    ax.set_xlim(0, max(r.mae_kwh_mean for r in rows) * 1.45)
    save(fig, "boosting_ablation")


def fig_shap(sv, X: pd.DataFrame) -> None:
    sv.feature_names = [NICE.get(c, c) for c in X.columns]
    plt.figure()
    shap.plots.beeswarm(sv, max_display=10, show=False, plot_size=(HALF_WIDTH[0] * 1.15, 3.0),
                        color=plt.get_cmap("viridis"))
    fig = plt.gcf()
    for ax in fig.axes:
        ax.tick_params(labelsize=6.5)
        ax.xaxis.label.set_size(7)
    fig.axes[0].set_xlabel("SHAP value: effect on log(measured / predicted)")
    if len(fig.axes) > 1:
        fig.axes[1].set_ylabel("Feature value", fontsize=7)
        fig.axes[1].tick_params(labelsize=6)
    save(fig, "shap_residual")


def main() -> None:
    f = pd.read_parquet(PROCESSED / "features.parquet")
    groups = spatial_blocks(f)
    all_models = ["a_dpe_raw", "a_dpe_calibrated", "ref_surface", "b_building", "c_building_location"]
    folds = pd.concat([
        cross_validate(f, GroupKFold(N_FOLDS), groups, "spatial", all_models),
        cross_validate(f, KFold(N_FOLDS, shuffle=True, random_state=SEED), groups, "random",
                       ["a_dpe_calibrated", "c_building_location"]),
    ])
    folds.to_csv(RESULTS / "boosting_folds.csv", index=False)
    summary = folds.groupby(["cv", "model"]).agg(
        mae_kwh_mean=("mae_kwh", "mean"), mae_kwh_sd=("mae_kwh", "std"), r2_mean=("r2", "mean"),
        r2_sd=("r2", "std"), spearman_mean=("spearman", "mean"), bias_kwh_mean=("bias_kwh", "mean")).reset_index()
    summary.to_csv(RESULTS / "boosting_cv.csv", index=False)
    fig_ablation(summary)

    imp, shap_info, sv, X = shap_residual(f, groups)
    imp.to_csv(RESULTS / "shap_importance.csv", index=False)
    fig_shap(sv, X)

    def get(m, cv="spatial", col="mae_kwh_mean"):
        return summary[(summary.model == m) & (summary.cv == cv)][col].iat[0]

    results_io.update("boosting", {
        "n_buildings": len(f), "n_blocks": N_BLOCKS, "n_folds": N_FOLDS, "n_inner_folds": N_INNER,
        "n_trials_per_fold": N_TRIALS, "building_features": BUILDING_FEATURES, "location_features": LOCATION_FEATURES,
        "block_sizes": pd.Series(groups).value_counts().describe()[["min", "50%", "max"]].to_dict(),
        "cv_summary": {f"{r.cv}_{r.model}": {k: getattr(r, k) for k in ["mae_kwh_mean", "mae_kwh_sd", "r2_mean",
                                                                          "r2_sd", "spearman_mean", "bias_kwh_mean"]}
                       for r in summary.itertuples()},
        "mae_reduction_b_vs_dpe_calibrated": 1 - get("b_building") / get("a_dpe_calibrated"),
        "mae_reduction_c_vs_b": 1 - get("c_building_location") / get("b_building"),
        "mae_reduction_b_vs_surface": 1 - get("b_building") / get("ref_surface"),
        "random_vs_spatial_mae_c": get("c_building_location", "random") / get("c_building_location") - 1,
        "random_vs_spatial_r2_c": get("c_building_location", "random", "r2_mean")
        - get("c_building_location", "spatial", "r2_mean"),
        "shap_residual_model": shap_info,
        "shap_top": imp.head(10).to_dict(orient="list"),
    })
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))
    print(shap_info)
    print(imp.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
