"""R1b (v3): check the R1 size finding (weather response scales with floor area, not with DPE predicted heating).

Same panel, same two-way FE (building x period + year) and the same moment correction as src/explain/theta_me.py.
  (i)   error model: R1's "heat + surface x DJU" with surface error-free vs with surface error (FPC), as in R1.
  (ii)  collinearity: correlation of the FE-residualised regressors heat x DJU and surface x DJU, VIF.
  (iii) the label's information tested directly:
        a. continuous:  kWh_bt = ... + (a + b * intensity_c,b) * surface_b * d_t, intensity = building mean of the
           flats' predicted heating per m2 (centred). a = weather response per m2 at mean intensity; b = how much of a
           difference in predicted intensity shows up in the per-m2 weather response (1 = fully, 0 = not at all).
           Error of the product term: delta method, Var(s*i) ~ s^2 Var(i) + i^2 Var(s) + 2 s i Cov(s, i), with
           plug-in building means (FPC included).
        b. by label: weather response per m2 for each label (surface x d x 1[label]), next to the DPE's predicted
           heating per m2 for that label. If the label carried real information, the response would scale with it.
  (iv)  logged as a post-hoc specification (R3 table), see DECISIONS.md.
Outputs: results/size_check_by_label.csv, figures/v3_size_by_label.png, section "size_check" of results.json.
"""
import json

import numpy as np
import pandas as pd

from src import results_io
from src.config import RESULTS, SEED
from src.plotstyle import OKABE_ITO, plt, save
from src.explain import measerr as me
from src.explain.thermo import LABELS, add_weather, load_panel
from src.explain.theta_me import boot, cluster_sums, fe_resid, solve


def building_stats(flats: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """Means and within-building covariance (ddof 1) of `cols`, as in measerr.building_table."""
    codes, keys = pd.factorize(flats.key, sort=True)
    X = flats[cols].to_numpy()
    n = np.bincount(codes)
    mean = np.zeros((len(keys), len(cols)))
    np.add.at(mean, codes, X)
    mean /= n[:, None]
    dev = X - mean[codes]
    S = np.zeros((len(keys), len(cols), len(cols)))
    np.add.at(S, codes, dev[:, :, None] * dev[:, None, :])
    with np.errstate(invalid="ignore", divide="ignore"):
        S /= (n - 1)[:, None, None]
    return pd.DataFrame(mean, columns=cols, index=pd.Index(keys, name="key")).assign(n=n), S


def fit_general(d: pd.DataFrame, regs: list[tuple[str, np.ndarray, int, np.ndarray]], omega: np.ndarray | None, rng):
    """regs: (name, building value per row, error variable index, row indicator). Regressor = value * d_t * indicator.
    omega: per-row error covariance of the error variables (n_rows x k x k) or None. Returns a coefficient table."""
    dd = (d.dju / d.ref).to_numpy()
    X0 = np.column_stack([v * dd * g for _, v, _, g in regs])
    R = fe_resid(d.assign(**{f"r{j}": X0[:, j] for j in range(X0.shape[1])}),
                 ["kwh_per_home"] + [f"r{j}" for j in range(X0.shape[1])])
    y, X = R[:, 0], R[:, 1:]
    corr = None
    if omega is not None:
        dt = (pd.Series(dd, index=d.index) - pd.Series(dd, index=d.index).groupby(d.bp).transform("mean")).to_numpy()
        V = np.array([r[2] for r in regs])
        G = np.column_stack([r[3] for r in regs]).astype(float)
        corr = omega[:, V][:, :, V] * (G[:, :, None] * G[:, None, :]) * (dt ** 2)[:, None, None]
    XX, Xy, Cb, _ = cluster_sums(d, X, y, corr)
    est = solve(XX, Xy, Cb)
    lo, hi, sd = boot(XX, Xy, Cb, rng)
    tab = pd.DataFrame({"term": [r[0] for r in regs], "coef": est, "ci_lo": lo, "ci_hi": hi, "se_boot": sd})
    return tab, X


def prepare(r: dict) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Panel rows with the building means (heat_m, surf_m, prod_m = surface x centred intensity), the error covariance
    per building (heat, surface, intensity, product; index = d.bidx) and the building table. Also used by avg_robust
    (year drops in the figure) and audit_checks."""
    w = r["weather"]
    d = add_weather(load_panel(), {int(k): v for k, v in w["dju_by_year"].items()}, w["dju_normal_1991_2020"])
    d["ref"] = w["dju_normal_1991_2020"]

    flats, _ = me.flats(dedup=True)  # winsorised heat and surface, re-issued DPEs dropped
    flats["intensity"] = flats.heat / flats.surface
    lo, hi = flats.intensity.quantile([0.01, 0.99])
    flats["intensity"] = flats.intensity.clip(lo, hi)
    cols = ["heat", "surface", "intensity"]
    m, S = building_stats(flats, cols)
    b = pd.read_parquet(me.PROCESSED / "buildings.parquet")[["key", "n_homes"]].set_index("key")
    m = m.join(b)
    fpc = np.clip(1 - m.n / m.n_homes, 0, 1).to_numpy()
    O = S * (fpc / m.n.to_numpy())[:, None, None]
    # n = 1 after dedup: pooled within-covariance (no per-building estimate possible)
    bad = np.isnan(O).any(axis=(1, 2))
    ok = ~bad & (m.n.to_numpy() > 1)
    pooled = np.einsum("i,ijk->jk", (m.n.to_numpy() - 1)[ok], S[ok]) / (m.n.to_numpy() - 1)[ok].sum()
    O[bad] = pooled[None] * (fpc[bad] / m.n.to_numpy()[bad])[:, None, None]
    ic = m.intensity - m.intensity.mean()
    # product term s * i_c: error variance by the delta method, appended as a 4th error variable
    s, i = m.surface.to_numpy(), ic.to_numpy()
    var_p = s ** 2 * O[:, 2, 2] + i ** 2 * O[:, 1, 1] + 2 * s * i * O[:, 1, 2]
    cov_ps = s * O[:, 1, 2] + i * O[:, 1, 1]  # Cov(s*i, s) ~ s Cov(i, s) + i Var(s)
    cov_ph = s * O[:, 0, 2] + i * O[:, 0, 1]
    O4 = np.zeros((len(m), 4, 4))
    O4[:, :3, :3] = O
    O4[:, 3, 3], O4[:, 3, 1], O4[:, 1, 3], O4[:, 3, 0], O4[:, 0, 3] = var_p, cov_ps, cov_ps, cov_ph, cov_ph
    add = pd.DataFrame({"key": m.index, "bidx": np.arange(len(m)), "heat_m": m.heat.to_numpy(),
                        "surf_m": s, "prod_m": s * i})
    d = d.merge(add, on="key", how="inner")
    assert d.key.nunique() == r["panel"]["n_buildings_panel"]
    return d, O4, m


def floor_area_by_year_set(d: pd.DataFrame, O4: np.ndarray, year_sets: dict[str, list[int]]) -> pd.DataFrame:
    """The floor-area route's model ("heat + surface, both with error") on subsets of years. Both coefficients are kept:
    with all years the heating term is 0 and the route is surface alone, but not on every subset, so weather-driven use is
    heat_coef x predicted heating + surface_coef x surface. Own generator: callers' random streams do not change."""
    rows = []
    for name, years in year_sets.items():
        dd = d[d.year.isin(years)].reset_index(drop=True)
        one = np.ones(len(dd), bool)
        t, _ = fit_general(dd, [("heat", dd.heat_m.to_numpy(), 0, one), ("surface", dd.surf_m.to_numpy(), 1, one)],
                           O4[dd.bidx.to_numpy()], np.random.default_rng(SEED))
        rows.append({"years": name, **{f"{x.term}_{c}": getattr(x, c) for x in t.itertuples()
                                       for c in ("coef", "ci_lo", "ci_hi")}})
    return pd.DataFrame(rows)


def single_year_out(years) -> dict[str, list[int]]:
    return {f"without {y}": [x for x in years if x != y] for y in years}


def main() -> None:
    rng = np.random.default_rng(SEED)
    r = json.loads((RESULTS / "results.json").read_text())
    d, O4, m = prepare(r)
    Orow = O4[d.bidx.to_numpy()]
    one = np.ones(len(d), bool)
    H, Sf, P = d.heat_m.to_numpy(), d.surf_m.to_numpy(), d.prod_m.to_numpy()

    # (i) error model for surface: none vs FPC (R1's step 7)
    t_both, X = fit_general(d, [("heat", H, 0, one), ("surface", Sf, 1, one)], Orow, rng)
    O_heat_only = Orow.copy()
    O_heat_only[:, 1, :] = O_heat_only[:, :, 1] = 0
    t_heatonly, _ = fit_general(d, [("heat", H, 0, one), ("surface", Sf, 1, one)], O_heat_only, rng)
    # (ii) collinearity after the fixed effects
    c = np.corrcoef(X[:, 0], X[:, 1])[0, 1]
    coll = {"corr_fe_residualised": c, "vif": 1 / (1 - c ** 2),
            "corr_building_means": float(np.corrcoef(m.heat, m.surface)[0, 1])}
    # (iii a) continuous intensity x surface
    t_int, _ = fit_general(d, [("surface", Sf, 1, one), ("surface_x_intensity", P, 3, one)], Orow, rng)
    t_int_raw, _ = fit_general(d, [("surface", Sf, 1, one), ("surface_x_intensity", P, 3, one)], None, rng)
    # (iii b) per-m2 weather response by label
    dl_mask = d.label.isin(LABELS).to_numpy()
    dl = d[dl_mask].reset_index(drop=True)
    regs = [(f"surface_{lab}", dl.surf_m.to_numpy(), 1, (dl.label == lab).to_numpy()) for lab in LABELS]
    t_lab, _ = fit_general(dl, regs, Orow[dl_mask], rng)
    pred_int = (m.join(pd.read_parquet(me.PROCESSED / "buildings.parquet")[["key", "label"]].set_index("key"))
                .groupby("label").intensity.median())
    t_lab["label"] = LABELS
    t_lab["pred_heat_intensity_median"] = t_lab.label.map(pred_int).to_numpy()
    t_lab["ratio_response_to_predicted"] = t_lab.coef / t_lab.pred_heat_intensity_median
    t_lab["n_buildings"] = [dl[dl.label == lab].key.nunique() for lab in LABELS]
    t_lab.to_csv(RESULTS / "size_check_by_label.csv", index=False)

    pd.set_option("display.width", 200)
    for name, t in (("heat+surface, both with error", t_both), ("heat+surface, surface exact", t_heatonly),
                    ("surface + surface x intensity (corrected)", t_int), ("same, uncorrected", t_int_raw),
                    ("per-m2 response by label", t_lab)):
        print(name)
        print(t.round(4).to_string(index=False))
    print("collinearity:", coll)

    fig(t_lab)

    def row(t, term):
        x = t[t.term == term].iloc[0]
        return {"coef": x.coef, "ci": [x.ci_lo, x.ci_hi], "se_boot": x.se_boot}
    results_io.update("size_check", {
        "heat_surface_both_error": {"heat": row(t_both, "heat"), "surface": row(t_both, "surface")},
        "heat_surface_surface_exact": {"heat": row(t_heatonly, "heat"), "surface": row(t_heatonly, "surface")},
        "collinearity": coll,
        "intensity_model_corrected": {"surface_at_mean_intensity": row(t_int, "surface"),
                                      "intensity_realisation": row(t_int, "surface_x_intensity")},
        "intensity_model_uncorrected": {"surface_at_mean_intensity": row(t_int_raw, "surface"),
                                        "intensity_realisation": row(t_int_raw, "surface_x_intensity")},
        "mean_intensity_kwh_m2": float(m.intensity.mean()),
        "by_label": t_lab.set_index("label").drop(columns="term").to_dict(orient="index"),
    })


def fig(t: pd.DataFrame) -> None:
    f, ax = plt.subplots(figsize=(3.6, 2.7))
    x = np.arange(len(t))
    ax.bar(x - 0.2, t.pred_heat_intensity_median, 0.38, color=OKABE_ITO["vermillion"], alpha=0.85,
           label="DPE: predicted heating per m²")
    ax.bar(x + 0.2, t.coef, 0.38, color=OKABE_ITO["blue"], label="Measured: weather-driven use per m²,\nscaled to a normal winter (95% CI)")
    ax.errorbar(x + 0.2, t.coef, yerr=[t.coef - t.ci_lo, t.ci_hi - t.coef], fmt="none", ecolor="black", lw=0.8,
                capsize=2)
    ax.set_ylim(0, t.pred_heat_intensity_median.max() * 1.2)  # room for the legend
    ax.set_xticks(x, t.label)
    ax.set_xlabel("DPE label of the building")
    ax.set_ylabel("kWh per m² per normal winter")
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    save(f, "v3_size_by_label")


if __name__ == "__main__":
    main()
