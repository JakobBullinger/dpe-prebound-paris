"""V4 re-run with V6's corrected inputs: mixture of linear regressions on error-corrected regressors + period controls.

V4 (src/explain/mixreg.py, unchanged) fitted measured ~ predHeat + predOther on the raw building means, pooled over
construction periods. V6 showed that both matter for the heating slope (raw means attenuate it; the pooled
cross-section is confounded by construction period). Here the same EM (mixreg.em / mixreg.select, same K rule) is
re-run in three variants that differ by one change each, on the same buildings:

  V4 V4's regressors (heat, other = hot water + lighting + aux), raw means  (reference)
  A  V6 spec ii regressors (heat, aux, surface per 10 m2), raw means, no period controls
  B  A + construction-period dummies in every regime                       (regime-specific period effects)
  C  B with regression calibration: xbar_b replaced by E[xi_b | xbar_b, period]   (main)
Why spec ii and not V4's "other": summing hot water, lighting and aux forces one shared coefficient on them; since
lighting is a function of surface, the heating slope then absorbs part of the size effect (V6 moments with period
controls: 0.18 with heat + other vs 0.10 with spec i or ii, same sample). See DECISIONS.md.

Regression calibration (RC). V6's latent model: xbar_b = xi_b + u_b, Cov(u_b) = Omega_b (dedup + FPC, shrunk S_b),
xi_b | period g ~ N(mu_g, T). Then E[xi_b | xbar_b] = mu_g + T (T + Omega_b)^-1 (xbar_b - mu_g) with posterior
covariance C_b = T - T (T + Omega_b)^-1 T. If regime membership is independent of the error u_b, then
y | xbar_b, regime k ~ N(beta_k' xhat_b, sigma_k^2 + beta_k' C_b beta_k): the mixture on xhat is the right model
up to the small extra variance term beta_k' C_b beta_k (ignored; with beta_heat ~ 0.1 it is < 1 % of sigma_k^2).
T is estimated by moments (pooled within-period covariance of xbar minus mean Omega).

Checks: K = 1 of variant C vs V6's moment estimator on the same sample and regressors; a simulated two-regime
mixture with noisy regressors (naive EM attenuates, EM on RC regressors recovers the slopes).

Outputs: results/mixreg_corrected_selection.csv, results/mixreg_corrected_regimes.csv,
figures/additional/v6_mixreg_corrected.png, section "mixreg_corrected" of results/results.json.
"""
import json

import numpy as np
import pandas as pd

from src import results_io
from src.config import RESULTS, SEED
from src.plotstyle import OKABE_ITO, plt, save
from src.explain import measerr as me
from src.explain.mixreg import ARI_MIN, TRIM, em, select

USES4 = ["heat", "hot_water", "lighting", "aux"]
A_MAP = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 1.0]])  # (heat, hw, light, aux) -> (heat, other)
XS = ["heat", "aux", "surface"]  # V6 spec ii
SCALE = np.array([1e-3, 1e-3, 0.1])  # kWh -> MWh, m2 -> per 10 m2
VARIANTS = {"V4": "V4 regressors (heat, other), raw means", "A": "heat + aux + surface, raw means",
            "B": "A + period controls", "C": "B with error-corrected regressors (main)"}


def calibrate(Xbar: np.ndarray, O: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Regression calibration within groups: E[xi | xbar] and the posterior covariance C_b; T by moments."""
    g = pd.Series(groups)
    mu = pd.DataFrame(Xbar).groupby(g.to_numpy()).transform("mean").to_numpy()
    R = Xbar - mu
    T = R.T @ R / (len(R) - g.nunique()) - O.mean(0)
    assert np.all(np.linalg.eigvalsh(T) > 0), "between-building covariance not positive definite"
    V = T + O
    z = np.linalg.solve(V, (Xbar - mu)[:, :, None])[:, :, 0]
    xhat = mu + z @ T  # T symmetric
    C = T - T @ np.linalg.solve(V, np.broadcast_to(T, V.shape))
    return xhat, C, T


def wls_se(X, y, f, j):
    """Approximate SE of regime coefficients from the final weighted LS (ignores uncertainty in the weights)."""
    out = []
    for k in range(f["k"]):
        w = f["r"][:, k]
        XtWX = X.T @ (X * w[:, None])
        out.append(np.sqrt(f["sigma"][k] ** 2 * np.linalg.inv(XtWX)[j, j]))
    return np.array(out)


def validate(rng) -> dict:
    """Two regimes (heating slopes 0.1 / 0.8), regressor observed with heteroscedastic error (reliability ~0.7)."""
    n = 6000
    xi = rng.normal(3.0, 1.0, n)
    o = rng.uniform(0, 0.85, n)  # error variance per building, MWh^2
    xbar = xi + rng.normal(0, np.sqrt(o))
    z = rng.random(n) < 0.6
    y = np.where(z, 1.0 + 0.1 * xi, 0.5 + 0.8 * xi) + np.where(z, rng.normal(0, 0.3, n), rng.normal(0, 0.6, n))
    xhat, _, _ = calibrate(xbar[:, None], o[:, None, None], np.zeros(n))
    res = {"true_slopes": [0.1, 0.8], "reliability": float(1 / (1 + o.mean()))}
    for name, x in (("naive", xbar), ("calibrated", xhat[:, 0])):
        X = np.column_stack([np.ones(n), x])
        best = min((em(X, y, 2, s) for s in range(5)), key=lambda f: f["bic"])
        o_ = np.argsort(best["beta"][:, 1])
        res[f"{name}_slopes"] = best["beta"][o_, 1].tolist()
        res[f"{name}_pi"] = best["pi"][o_].tolist()
    return res


def main() -> None:
    rng = np.random.default_rng(SEED)
    r = json.loads((RESULTS / "results.json").read_text())
    w24 = r["weather"]["dju_by_year"]["2024"] / r["weather"]["dju_normal_1991_2020"]
    val = validate(rng)
    print("validation:", val)

    d, _ = me.flats(dedup=True)
    m, S = me.building_table(d)
    Ssh = me.shrink_cov(m, S)
    m["pred_heat"] = m.heat / 1000
    m["pred_other"] = (m.hot_water + m.lighting + m.aux) / 1000
    m["meas"] = m.meas_kwh / 1000
    m["pgroup"] = m.period.map(me.PERIOD_GROUPS)
    sc = SCALE[:, None] * SCALE[None, :]
    O = me.omega(m, Ssh, XS, True) * sc        # shrunk, PSD: for calibration
    Oraw = me.omega(m, S, XS, True) * sc       # unbiased: for the moments check
    # same trimming rule as V4 (0.5 % tails of measured and raw predicted heating)
    lo, hi = m[["meas", "pred_heat"]].quantile(TRIM), m[["meas", "pred_heat"]].quantile(1 - TRIM)
    keep = ((m[["meas", "pred_heat"]] >= lo) & (m[["meas", "pred_heat"]] <= hi)).all(axis=1).to_numpy()
    m, O, Oraw = m[keep].copy(), O[keep], Oraw[keep]
    xbar = m[XS].to_numpy() * SCALE
    xhat, C, T = calibrate(xbar, O, m.pgroup.to_numpy())
    W = me.period_dummies(m)
    y = m.meas.to_numpy()
    one = np.ones((len(m), 1))
    designs = {"V4": np.column_stack([one, m[["pred_heat", "pred_other"]].to_numpy()]),
               "A": np.column_stack([one, xbar]), "B": np.column_stack([one, xbar, W]),
               "C": np.column_stack([one, xhat, W])}

    # K = 1 check: variant C (OLS on calibrated x + period) vs V6 moments on the same sample and regressors
    mom = me.mom(me.resid(xbar, W), me.resid(y, W), Oraw)[1]
    k1 = {v: em(X, y, 1, 0)["beta"][0, 1] for v, X in designs.items()}
    print(f"K=1 heat slope: {k1}; V6 moments same sample: {mom:.4f}")

    sels, regs, out = [], [], {}
    for v, X in designs.items():
        sel, fits, k_star, k_bic = select(X, y)
        sel.insert(0, "variant", v)
        sels.append(sel)
        f = fits[k_star]
        order = np.argsort(f["beta"][:, 1])
        se = wls_se(X, y, f, 1)
        hard = np.array([dict(zip(order, range(k_star)))[c] for c in f["r"].argmax(1)])
        for i, k in enumerate(order):
            s = m[hard == i]
            regs.append({"variant": v, "regime": f"R{i + 1}", "k_chosen": k_star, "share": f["pi"][k],
                         "beta_heat": f["beta"][k, 1], "beta_heat_se_approx": se[k],
                         "beta_heat_normal_weather": f["beta"][k, 1] / w24, "beta_2": f["beta"][k, 2],
                         "sigma": f["sigma"][k], "n_hard": len(s), "meas_median": s.meas.median(),
                         "pred_heat_median": s.pred_heat.median(), "surface_median": s.surface.median(),
                         "share_pre1948": (s.pgroup == "pre-1948").mean(),
                         "share_C_or_better": s.label.isin(list("ABC")).mean(),
                         "share_FG": s.label.isin(["F", "G"]).mean()})
        out[v] = {"k_chosen": k_star, "k_lowest_bic": k_bic, "share_posterior_ge_09": float((f["r"].max(1) >= 0.9).mean()),
                  "ari": dict(zip(sel.K, sel.ari_mean)),
                  # best-BIC solution for every K, stable or not: is there ANY regime with a high heating slope?
                  "best_fit_by_k": {int(kk): {"beta_heat_normal_weather": sorted((fk["beta"][:, 1] / w24).tolist()),
                                              "share": [float(fk["pi"][j]) for j in np.argsort(fk["beta"][:, 1])]}
                                    for kk, fk in fits.items()}}
        if v == "C":
            m["regime"] = hard
            arr = pd.crosstab(m.index.map(lambda k: k.split("|")[0]), m.regime, normalize="index")
            out[v]["regime_share_range_by_arrondissement"] = {f"R{c + 1}": [arr[c].min(), arr[c].max()]
                                                              for c in arr.columns}
    sel = pd.concat(sels, ignore_index=True)
    reg = pd.DataFrame(regs)
    sel.to_csv(RESULTS / "mixreg_corrected_selection.csv", index=False)
    reg.to_csv(RESULTS / "mixreg_corrected_regimes.csv", index=False)
    pd.set_option("display.width", 250)
    print(sel.round(3).to_string(index=False))
    print(reg.round(3).to_string(index=False))
    print(out)

    fig(reg, out["C"]["best_fit_by_k"], out["C"]["ari"], r["thermo"]["theta"], w24)
    results_io.update("mixreg_corrected", {
        "n_buildings": len(m), "trim_each_tail": TRIM, "variants": VARIANTS, "validation": val,
        "regressors": XS, "T_between_scaled": T.tolist(), "mean_posterior_var_heat_mwh2": float(C[:, 0, 0].mean()),
        "reliability_heat_within_period": float(T[0, 0] / (T[0, 0] + O[:, 0, 0].mean())),
        "k1_heat_slope": k1, "k1_v6_moments_same_sample": mom, "dju_2024_rel_normal": w24,
        "selection": {v: out[v] for v in VARIANTS},
        "regimes": {v: reg[reg.variant == v].drop(columns="variant").to_dict(orient="records") for v in VARIANTS},
        "max_beta_heat_normal_weather": {v: float(reg[reg.variant == v].beta_heat_normal_weather.max())
                                         for v in VARIANTS},
        "v4_published_beta_heat_range": [min(x["beta_heat"] for x in r["mixreg"]["regimes"].values()),
                                         max(x["beta_heat"] for x in r["mixreg"]["regimes"].values())],
    })


def fig(reg: pd.DataFrame, best_c: dict, ari_c: dict, theta: dict, w24: float) -> None:
    f, (ax, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.8), gridspec_kw={"width_ratios": [1.25, 1]}, sharey=True)
    lo, hi = theta["coef"] - 1.96 * theta["se"], theta["coef"] + 1.96 * theta["se"]
    cols = [OKABE_ITO["vermillion"], OKABE_ITO["orange"], OKABE_ITO["green"], OKABE_ITO["purple"], OKABE_ITO["sky"]]
    for a in (ax, ax2):
        a.axhspan(lo, hi, color=OKABE_ITO["blue"], alpha=0.15, lw=0)
        a.axhline(theta["coef"], color=OKABE_ITO["blue"], lw=1)
        a.axhline(0, color="black", lw=0.5)
    ax.text(-0.45, theta["coef"] + 0.005, f"panel θ = {theta['coef']:.2f}", color=OKABE_ITO["blue"], fontsize=6.5,
            va="bottom")
    for x, v in enumerate(VARIANTS):
        s = reg[reg.variant == v].reset_index(drop=True)
        offs = np.linspace(-0.18, 0.18, len(s)) if len(s) > 1 else [0.0]
        for i, row in s.iterrows():
            b, e = row.beta_heat_normal_weather, 1.96 * row.beta_heat_se_approx / w24
            ax.errorbar(x + offs[i], b, yerr=e, fmt="o", color=cols[i], ms=2 + 8 * np.sqrt(row.share), lw=1,
                        capsize=0)
            ax.annotate(f"{row.share:.0%}", (x + offs[i], b + e), fontsize=5.5, ha="center", va="bottom",
                        textcoords="offset points", xytext=(0, 1))
    ax.set_xticks(range(len(VARIANTS)), ["V4\nregressors", "A: heat +\naux + surface", "B: + period\ncontrols",
                                         "C: + error\ncorrection"])
    ax.set_xlim(-0.5, len(VARIANTS) - 0.5)
    ax.set_ylabel("Heating slope per regime\n(normal weather)")
    ax.set_title("Chosen K (seed-stable); bars ±1.96 approx. SE", loc="left")
    for k, fk in best_c.items():
        bs, sh = fk["beta_heat_normal_weather"], fk["share"]
        ax2.scatter([k] * len(bs), bs, s=[4 + 60 * x for x in sh], color=OKABE_ITO["grey"], edgecolor="black",
                    lw=0.3, zorder=3)
    ax2.set_xticks(list(best_c))
    unstable = [k for k, a in ari_c.items() if a < ARI_MIN]
    ax2.set_xlabel(f"K (best-BIC fit; K ≥ {min(unstable)} not seed-stable)" if unstable else "K (best-BIC fit)")
    ax2.set_title("Variant C, all K (size = share)", loc="left")
    f.tight_layout()
    save(f, "v6_mixreg_corrected")


if __name__ == "__main__":
    main()
