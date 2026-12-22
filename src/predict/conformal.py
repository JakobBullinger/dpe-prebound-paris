"""Conformal prediction intervals for T5 (optional add-on to the Predict half). Distribution-free, finite-sample.

Question: T5 shows that raw building features predict a building's measured electricity per home 35% better (MAE)
than the calibrated DPE. How wide is the honest uncertainty of such a prediction, and is the data model's interval
narrower than one built around the DPE at the same coverage?

Method: CV+ (Barber, Candes, Ramdas, Tibshirani 2021) inside T5's spatial outer CV.
  - Outer: T5's 20 k-means blocks on Lambert-93 -> 5 GroupKFold folds (identical splits). Test folds are never used
    for fitting, tuning or calibration; their empirical coverage is the check.
  - Inner (calibration): the outer training part is split into 3 GroupKFold folds by block. Each inner model mu_j is
    fitted without fold j; R_i = |log y_i - mu_j(i)(x_i)| are out-of-fold residuals (blocked, so calibration buildings
    are spatially separated from the models that score them, as the test fold is).
  - CV+ interval for a test building x at level 1 - alpha:
      [ q_alpha^-{ mu_j(i)(x) - R_i },  q_{1-alpha}^+{ mu_j(i)(x) + R_i } ]   (i over the calibration buildings),
    with q^- the floor(alpha (n+1))-th smallest and q^+ the ceil((1-alpha)(n+1))-th smallest value. Guarantee:
    coverage >= 1 - 2 alpha under exchangeability; in practice ~ 1 - alpha. Spatial blocks make exchangeability
    approximate (blocks differ), so the empirical test-fold coverage is what I report.
  - Scores on the log scale, so intervals are multiplicative (width grows with the predicted level) and back-transformed
    with exp (the interval for log y maps exactly to an interval for y).
Models (all fitted on log kWh/home, so the three scores are comparable):
  b   LightGBM on raw building features, hyperparameters from T5's nested Optuna (same call and seed per outer fold,
      reproduced exactly: assert on T5's fold MAE). The inner models reuse the outer fold's parameters: tuning used
      only the outer training part, never the test fold.
  dpe Huber fit log y ~ log(DPE prediction) (the calibrated DPE on the log scale).
  surf Huber fit log y ~ log(surface) (T5's "surface alone" reference on the log scale).
Reported: test-fold coverage at 80% and 90%, median width (kWh/home) and relative width, interval (Winkler) score,
coverage by DPE label (conditional coverage check) and by fold. Associational prediction, nothing causal.

Outputs: results/conformal_summary.csv, results/conformal_by_label.csv, figures/additional/v3_conformal.png,
section "conformal" of results.json.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import GroupKFold

from src import results_io
from src.predict.boosting import N_FOLDS, spatial_blocks, to_X, tune
from src.config import PROCESSED, RESULTS, SEED
from src.data.features import BUILDING_FEATURES
from src.plotstyle import OKABE_ITO, plt, save

N_CAL = 3
ALPHAS = (0.2, 0.1)
LABELS = ["C", "D", "E", "F", "G"]  # A (6) and B (57) too few for a coverage estimate
MODELS = {"b": "Building features (LightGBM)", "dpe": "Calibrated DPE", "surf": "Surface alone"}
COLORS = {"b": OKABE_ITO["blue"], "dpe": OKABE_ITO["vermillion"], "surf": OKABE_ITO["grey"]}


def huber_log(x_tr, y_tr):
    fit = sm.RLM(y_tr, sm.add_constant(np.log(x_tr)), M=sm.robust.norms.HuberT()).fit()
    return lambda x: fit.predict(sm.add_constant(np.log(x)))


def fitters(f: pd.DataFrame, params: dict):
    """name -> function(train index) -> predictor(index) on the log scale."""
    X = to_X(f, BUILDING_FEATURES)
    ylog = np.log(f.meas_kwh.to_numpy())
    pred, surf = f.pred_kwh.to_numpy(), f.surface_m2.to_numpy()

    def fit_b(tr):
        m = lgb.LGBMRegressor(**params).fit(X.iloc[tr], ylog[tr])
        return lambda idx: m.predict(X.iloc[idx])

    def fit_h(x):
        def fit(tr):
            h = huber_log(x[tr], ylog[tr])
            return lambda idx: h(x[idx])
        return fit
    return {"b": fit_b, "dpe": fit_h(pred), "surf": fit_h(surf)}


def cv_plus(mu_te: np.ndarray, R: np.ndarray, j_of_i: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """mu_te: n_cal_folds x n_test predictions of the inner models; R: calibration residuals; j_of_i: inner fold of
    each calibration building. Returns lower and upper CV+ bounds (log scale)."""
    n = len(R)
    lo_vals = mu_te[j_of_i] - R[:, None]  # n x n_test
    hi_vals = mu_te[j_of_i] + R[:, None]
    k_lo = int(np.floor(alpha * (n + 1)))
    k_hi = int(np.ceil((1 - alpha) * (n + 1)))
    assert 1 <= k_lo and k_hi <= n, (k_lo, k_hi, n)
    lo = np.partition(lo_vals, k_lo - 1, axis=0)[k_lo - 1]
    hi = np.partition(hi_vals, k_hi - 1, axis=0)[k_hi - 1]
    return lo, hi


def winkler(y, lo, hi, alpha):
    return (hi - lo) + 2 / alpha * ((lo - y) * (y < lo) + (y - hi) * (y > hi))


def main() -> None:
    f = pd.read_parquet(PROCESSED / "features.parquet")
    groups = spatial_blocks(f)
    y = f.meas_kwh.to_numpy()
    ylog = np.log(y)
    X = to_X(f, BUILDING_FEATURES)
    t5 = pd.read_csv(RESULTS / "boosting_folds.csv")
    t5 = t5[(t5.cv == "spatial") & (t5.model == "b_building")].set_index("fold").mae_kwh

    out = []  # one row per test building x model x alpha
    for k, (tr, te) in enumerate(GroupKFold(N_FOLDS).split(f, y, groups)):
        params = tune(X.iloc[tr], ylog[tr], groups[tr], seed=SEED + k)  # = T5's call for model (b)
        fit = fitters(f, params)
        # reproduce T5's out-of-fold MAE for (b): same splits, same tuning, same model
        mae = np.mean(np.abs(y[te] - np.exp(fit["b"](tr)(te))))
        assert abs(mae - t5[k]) < 1e-6, f"fold {k}: T5 (b) not reproduced: {mae} vs {t5[k]}"
        cal = list(GroupKFold(N_CAL).split(tr, groups=groups[tr]))
        j_of_i = np.empty(len(tr), int)
        for j, (_, va) in enumerate(cal):
            j_of_i[va] = j
        for name, fitter in fit.items():
            R = np.empty(len(tr))
            mu_te = np.empty((N_CAL, len(te)))
            for j, (itr, iva) in enumerate(cal):
                mu = fitter(tr[itr])
                R[iva] = np.abs(ylog[tr[iva]] - mu(tr[iva]))
                mu_te[j] = mu(te)
            center = fitter(tr)(te)  # full-training-part model: point prediction only (CV+ does not use it)
            for alpha in ALPHAS:
                lo, hi = cv_plus(mu_te, R, j_of_i, alpha)
                out.append(pd.DataFrame({
                    "fold": k, "model": name, "alpha": alpha, "idx": te, "y": y[te], "label": f.label.to_numpy()[te],
                    "pred": np.exp(center), "lo": np.exp(lo), "hi": np.exp(hi),
                    "covered": (ylog[te] >= lo) & (ylog[te] <= hi), "score_log": winkler(ylog[te], lo, hi, alpha)}))
        print(f"fold {k}: done (T5 MAE reproduced {mae:.1f})", flush=True)
    d = pd.concat(out, ignore_index=True)
    d["width"] = d.hi - d.lo
    d["rel_width"] = d.width / d.pred

    by_fold = d.groupby(["model", "alpha", "fold"]).agg(coverage=("covered", "mean")).reset_index()
    summ = d.groupby(["model", "alpha"]).agg(
        n=("covered", "size"), coverage=("covered", "mean"), median_width_kwh=("width", "median"),
        mean_width_kwh=("width", "mean"), median_rel_width=("rel_width", "median"),
        median_lo_ratio=("lo", lambda s: np.median(s / d.loc[s.index, "pred"])),
        median_hi_ratio=("hi", lambda s: np.median(s / d.loc[s.index, "pred"])),
        winkler_log=("score_log", "mean")).reset_index()
    cov_sd = by_fold.groupby(["model", "alpha"]).coverage.agg(["min", "max"]).reset_index()
    summ = summ.merge(cov_sd.rename(columns={"min": "coverage_fold_min", "max": "coverage_fold_max"}),
                      on=["model", "alpha"])
    summ["target"] = 1 - summ.alpha
    summ.to_csv(RESULTS / "conformal_summary.csv", index=False)
    lab = (d[d.label.isin(LABELS)].groupby(["model", "alpha", "label"])
           .agg(n=("covered", "size"), coverage=("covered", "mean"), median_width_kwh=("width", "median"))
           .reset_index())
    lab.to_csv(RESULTS / "conformal_by_label.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string(index=False))
    print(lab[lab.alpha == 0.1].round(3).to_string(index=False))

    fig(summ, lab)

    def s(m, a, col):
        return summ[(summ.model == m) & (summ.alpha == a)][col].iat[0]
    results_io.update("conformal", {
        "method": "CV+ inside T5 spatial outer CV; 3 blocked calibration folds; log-scale absolute residuals",
        "n_buildings": len(f), "n_outer_folds": N_FOLDS, "n_cal_folds": N_CAL, "t5_b_reproduced": True,
        "summary": {f"{m}_{int(round(100 * (1 - a)))}": {c: s(m, a, c) for c in [
            "coverage", "coverage_fold_min", "coverage_fold_max", "median_width_kwh", "mean_width_kwh",
            "median_rel_width", "median_lo_ratio", "median_hi_ratio", "winkler_log"]}
            for m in MODELS for a in ALPHAS},
        "width_reduction_b_vs_dpe_90": 1 - s("b", 0.1, "median_width_kwh") / s("dpe", 0.1, "median_width_kwh"),
        "width_reduction_b_vs_surf_90": 1 - s("b", 0.1, "median_width_kwh") / s("surf", 0.1, "median_width_kwh"),
        "by_label_90": {m: lab[(lab.model == m) & (lab.alpha == 0.1)].set_index("label")[
            ["n", "coverage", "median_width_kwh"]].to_dict(orient="index") for m in MODELS},
        "label_coverage_range_90": {m: [float(lab[(lab.model == m) & (lab.alpha == 0.1)].coverage.min()),
                                        float(lab[(lab.model == m) & (lab.alpha == 0.1)].coverage.max())]
                                    for m in MODELS},
    })


def fig(summ: pd.DataFrame, lab: pd.DataFrame) -> None:
    f, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw={"width_ratios": [1, 1.15]})
    order = ["b", "surf", "dpe"]
    for i, m in enumerate(order):
        for a, hatch, off in ((0.2, None, -0.2), (0.1, "///", 0.2)):
            r = summ[(summ.model == m) & (summ.alpha == a)].iloc[0]
            a1.barh(i + off, r.median_width_kwh, 0.38, color=COLORS[m], alpha=0.55 if a == 0.2 else 0.95,
                    hatch=hatch, edgecolor="white", lw=0)
            a1.text(r.median_width_kwh + 40, i + off, f"{r.median_width_kwh:,.0f} kWh · cov. {r.coverage:.0%}",
                    va="center", fontsize=6)
    a1.set_yticks(range(len(order)), [MODELS[m] for m in order])
    a1.invert_yaxis()
    a1.set_xlim(0, summ.median_width_kwh.max() * 1.6)
    a1.set_xlabel("Median interval width (kWh per home and year)")
    a1.set_title("(a) Width: 80% (light), 90% (hatched)", loc="left", fontsize=8)
    x = np.arange(len(LABELS))
    for m, off, mk in (("b", -0.12, "o"), ("dpe", 0.12, "s")):
        t = lab[(lab.model == m) & (lab.alpha == 0.1)].set_index("label").reindex(LABELS)
        a2.plot(x + off, t.coverage, mk, color=COLORS[m], ms=4, label=MODELS[m])
    a2.axhline(0.9, color="black", lw=0.6, ls="--")
    a2.text(len(LABELS) - 0.5, 0.902, "target 90%", ha="right", va="bottom", fontsize=6)
    a2.set_xticks(x, LABELS)
    a2.set_ylim(0.70, 1.0)
    a2.set_xlabel("DPE label of the building")
    a2.set_ylabel("Coverage on spatial test folds")
    a2.set_title("(b) 90% coverage by label", loc="left", fontsize=8)
    a2.legend(frameon=False, fontsize=6, loc="lower right")
    f.tight_layout()
    save(f, "v3_conformal")


if __name__ == "__main__":
    main()
