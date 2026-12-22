"""V4 (D): mixture of linear regressions fitted by EM (own numpy implementation).

    measured_b ~ sum_k pi_k N( x_b' beta_k , sigma_k^2 ),   x_b = (1, predHeat_b, predOther_b)   [MWh per home]

predHeat = building mean of the flats' predicted heating, predOther = hot water + lighting + auxiliaries (V3 means).
Cross-section 2024, the 0.5 % tails of measured and predHeat trimmed (as for the v0 GMM).
EM: E-step responsibilities r_ik; M-step weighted least squares per regime, sigma_k^2 = weighted residual variance
(floored), pi_k = mean r_ik. Initialisation: random responsibilities (Dirichlet). K = 1..K_MAX, N_SEEDS seeds each;
K chosen by BIC among seed-stable solutions (mean pairwise ARI of hard assignments >= 0.9), as for the v0 GMM.
Validation: K = 1 reproduces OLS; a simulated 2-regime dataset is recovered.

Outputs: results/mixreg_selection.csv, results/mixreg_regimes.csv, data/processed/buildings_mixreg.parquet,
figures/additional/v2_mixreg.png, figures/additional/v2_mixreg_map.png, section "mixreg" of results/results.json.
"""
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src import results_io
from src.config import PROCESSED, RESULTS, SEED
from src.report.maps import choropleths
from src.plotstyle import HALF_WIDTH, OKABE_ITO, plt, save

K_MAX = 5
N_SEEDS = 10
ARI_MIN = 0.9
TRIM = 0.005
MAX_ITER = 500
TOL = 1e-8
SIGMA_FLOOR = 0.05  # MWh, avoids collapsing a regime onto a few points
COLOURS = [OKABE_ITO["vermillion"], OKABE_ITO["blue"], OKABE_ITO["green"], OKABE_ITO["orange"], OKABE_ITO["purple"]]


def _wls(X, y, w):
    Xw = X * w[:, None]
    return np.linalg.solve(X.T @ Xw + 1e-10 * np.eye(X.shape[1]), Xw.T @ y)


def _log_norm(y, mu, s):
    return -0.5 * np.log(2 * np.pi * s ** 2) - 0.5 * ((y - mu) / s) ** 2


def em(X: np.ndarray, y: np.ndarray, k: int, seed: int) -> dict:
    """EM for a K-regime mixture of linear regressions. Returns parameters, responsibilities, log-likelihood."""
    rng = np.random.default_rng(seed)
    n, p = X.shape
    r = rng.dirichlet(np.ones(k), size=n)
    ll_old, lls = -np.inf, []
    for it in range(MAX_ITER):
        # M-step
        pi = r.mean(0)
        beta = np.array([_wls(X, y, r[:, j]) for j in range(k)])
        mu = X @ beta.T
        sig = np.sqrt(np.maximum((r * (y[:, None] - mu) ** 2).sum(0) / r.sum(0), SIGMA_FLOOR ** 2))
        # E-step
        logp = np.log(pi) + _log_norm(y[:, None], mu, sig)
        mx = logp.max(1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(logp - mx).sum(1))
        r = np.exp(logp - lse[:, None])
        ll = lse.sum()
        lls.append(ll)
        if ll - ll_old < TOL * abs(ll):
            break
        ll_old = ll
    # EM never decreases the likelihood (up to float noise); the sigma floor keeps this true in practice
    assert all(b - a >= -1e-6 * abs(a) for a, b in zip(lls, lls[1:])), "log-likelihood decreased"
    n_par = k * p + k + (k - 1)
    return {"k": k, "beta": beta, "sigma": sig, "pi": pi, "r": r, "ll": ll, "bic": -2 * ll + n_par * np.log(n),
            "iter": it + 1}


def validate() -> dict:
    """K=1 equals OLS; a simulated two-regime mixture is recovered."""
    rng = np.random.default_rng(SEED)
    n = 4000
    X = np.column_stack([np.ones(n), rng.uniform(1, 6, n), rng.uniform(1, 3, n)])
    y1 = X @ np.array([1.0, 0.1, 0.5]) + rng.normal(0, 0.3, n)
    y2 = X @ np.array([0.5, 0.8, 0.4]) + rng.normal(0, 0.6, n)
    z = rng.random(n) < 0.6
    y = np.where(z, y1, y2)
    ols = np.linalg.lstsq(X, y, rcond=None)[0]
    m1 = em(X, y, 1, 0)
    fits = [em(X, y, 2, s) for s in range(5)]
    best = min(fits, key=lambda f: f["bic"])
    order = np.argsort(best["beta"][:, 1])
    return {"k1_max_abs_diff_vs_ols": float(np.abs(m1["beta"][0] - ols).max()),
            "sim_true_heat_slopes": [0.1, 0.8], "sim_recovered_heat_slopes": best["beta"][order, 1].tolist(),
            "sim_true_pi": [0.6, 0.4], "sim_recovered_pi": best["pi"][order].tolist(),
            "sim_true_sigma": [0.3, 0.6], "sim_recovered_sigma": best["sigma"][order].tolist()}


def design() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    from src.explain.enduse import building_means
    m, _ = building_means()
    b = pd.read_parquet(PROCESSED / "buildings.parquet")[["key", "meas_kwh", "label", "surface_m2", "arrondissement",
                                                           "period", "pred_kwh"]].set_index("key")
    df = m.join(b.drop(columns=["surface_m2"]), how="inner").join(b[["surface_m2"]])
    df["pred_heat"] = df.heat / 1000
    df["pred_other"] = (df.hot_water + df.lighting + df.aux) / 1000
    df["meas"] = df.meas_kwh / 1000
    lo, hi = df[["meas", "pred_heat"]].quantile(TRIM), df[["meas", "pred_heat"]].quantile(1 - TRIM)
    keep = ((df[["meas", "pred_heat"]] >= lo) & (df[["meas", "pred_heat"]] <= hi)).all(axis=1)
    df = df[keep].copy()
    df = df.dropna(subset=["surface_m2"])
    X = np.column_stack([np.ones(len(df)), df.pred_heat, df.pred_other])
    return df, X, df.meas.to_numpy()


def select(X, y) -> tuple[pd.DataFrame, dict, int, int]:
    rows, fits = [], {}
    for k in range(1, K_MAX + 1):
        fs = [em(X, y, k, s) for s in range(N_SEEDS)]
        labs = [f["r"].argmax(1) for f in fs]
        ari = np.mean([adjusted_rand_score(a, c) for a, c in itertools.combinations(labs, 2)]) if k > 1 else 1.0
        best = min(fs, key=lambda f: f["bic"])
        fits[k] = best
        rows.append({"K": k, "bic_best": best["bic"], "bic_mean": np.mean([f["bic"] for f in fs]),
                     "bic_sd": np.std([f["bic"] for f in fs]), "ari_mean": ari, "ll_best": best["ll"],
                     "iter_best": best["iter"]})
    sel = pd.DataFrame(rows)
    sel["delta_bic_vs_best"] = sel.bic_best - sel.bic_best.min()
    stable = sel[sel.ari_mean >= ARI_MIN]
    return sel, fits, int(stable.loc[stable.bic_best.idxmin(), "K"]), int(sel.loc[sel.bic_best.idxmin(), "K"])


def surface_spec(df: pd.DataFrame) -> dict:
    """Robustness: add flat surface (per 10 m2) as a regressor; are the heating slopes still ~0 in every regime?"""
    X = np.column_stack([np.ones(len(df)), df.pred_heat, df.pred_other, df.surface_m2 / 10])
    sel, fits, k_star, k_bic = select(X, df.meas.to_numpy())
    f = fits[k_star]
    o = np.argsort(f["beta"][:, 1])
    return {"k_chosen": k_star, "k_lowest_bic": k_bic, "selection": sel.to_dict(orient="list"),
            "beta_heat": f["beta"][o, 1].tolist(), "beta_surface_per10m2": f["beta"][o, 3].tolist(),
            "share": f["pi"][o].tolist(), "sigma": f["sigma"][o].tolist()}


def fig_regimes(df: pd.DataFrame, reg: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=HALF_WIDTH)
    for k, r in reg.iterrows():
        s = df[df.regime == k]
        ax.scatter(s.pred_heat, s.meas, s=1.2, color=COLOURS[k], alpha=0.3, lw=0, rasterized=True)
        xs = np.linspace(df.pred_heat.quantile(0.01), df.pred_heat.quantile(0.99), 20)
        ax.plot(xs, r.intercept + r.beta_heat * xs + r.beta_other * df.pred_other.median(), color=COLOURS[k], lw=1.6,
                label=f"{r['name']} ({r.share:.0%}): β_heat {r.beta_heat:.2f}, σ {r.sigma:.2f}")
    ax.set_xlabel("Predicted heating, DPE (MWh/home/yr, building mean)")
    ax.set_ylabel("Measured electricity, 2024 (MWh/home/yr)")
    ax.legend(frameon=False, loc="upper left", fontsize=6.2, markerscale=3)
    ax.set_ylim(0, df.meas.quantile(0.995) * 1.25)
    save(fig, "v2_mixreg")


def main() -> None:
    val = validate()
    df, X, y = design()
    sel, fits, k_star, k_bic = select(X, y)
    sel.to_csv(RESULTS / "mixreg_selection.csv", index=False)
    surf = surface_spec(df)

    f = fits[k_star]
    order = np.argsort(f["beta"][:, 1])  # regimes ordered by heating slope (lowest first)
    remap = {old: new for new, old in enumerate(order)}
    df["regime"] = [remap[c] for c in f["r"].argmax(1)]
    df["posterior_max"] = f["r"].max(1)
    reg = pd.DataFrame({"intercept": f["beta"][order, 0], "beta_heat": f["beta"][order, 1],
                        "beta_other": f["beta"][order, 2], "sigma": f["sigma"][order], "share": f["pi"][order]})
    reg["name"] = [f"R{i + 1}" for i in range(k_star)]
    prof = df.groupby("regime").agg(n=("meas", "size"), meas_median=("meas", "median"),
                                    pred_heat_median=("pred_heat", "median"), surface_median=("surface_m2", "median"),
                                    share_pre1948=("period", lambda p: (p == "avant 1948").mean()),
                                    share_FG=("label", lambda l: l.isin(["F", "G"]).mean()),
                                    share_C_or_better=("label", lambda l: l.isin(["A", "B", "C"]).mean()),
                                    posterior_median=("posterior_max", "median"))
    reg = reg.join(prof)
    reg.to_csv(RESULTS / "mixreg_regimes.csv", index_label="regime")
    df.reset_index().to_parquet(PROCESSED / "buildings_mixreg.parquet", index=False)

    fig_regimes(df, reg)
    share = pd.crosstab(df.arrondissement, df.regime, normalize="index")
    share.columns = [reg.loc[c, "name"] for c in share.columns]
    titles = [f"{r['name']} ({r.share:.0%})\nβ_heat {r.beta_heat:.2f}" for _, r in reg.iterrows()]
    fig = choropleths(share, titles, "Share of buildings\nin the arrondissement", vmin=0, vmax=None)
    save(fig, "v2_mixreg_map")

    ols = fits[1]["beta"][0]
    results_io.update("mixreg", {
        "n_buildings": len(df), "trim_each_tail": TRIM, "k_max": K_MAX, "n_seeds": N_SEEDS, "ari_min": ARI_MIN,
        "sigma_floor_mwh": SIGMA_FLOOR, "validation": val,
        "selection": sel.to_dict(orient="list"), "k_chosen": k_star, "k_lowest_bic": k_bic,
        "ols_k1": {"intercept": ols[0], "beta_heat": ols[1], "beta_other": ols[2]},
        "regimes": reg.to_dict(orient="index"),
        "label_mix_by_regime": pd.crosstab(df.regime, df.label, normalize="index").to_dict(orient="index"),
        "share_posterior_ge_09": (df.posterior_max >= 0.9).mean(),
        "share_by_arrondissement": share.to_dict(orient="index"),
        "with_surface": surf,
        "max_regime_beta_heat": float(reg.beta_heat.max()),
    })
    pd.set_option("display.width", 220)
    print("validation:", {k: (np.round(v, 3) if not isinstance(v, str) else v) for k, v in val.items()})
    print(sel.round(2).to_string(index=False))
    print(f"K chosen {k_star} (lowest BIC {k_bic}); K=1 OLS: {np.round(ols, 3)}")
    print(reg.round(3).to_string())
    print("posterior >= 0.9:", round((df.posterior_max >= 0.9).mean(), 3))
    print("with surface:", {k: (np.round(v, 3) if isinstance(v, list) else v) for k, v in surf.items() if k != "selection"})
    print(pd.DataFrame(surf["selection"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
