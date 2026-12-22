"""Checks added after the independent audit (docs/AUDIT.md, tag dev-history). Post-hoc: they qualify the published numbers and change none.

a. Year-level uncertainty. Weather varies only by year, so the building bootstrap treats any year shock that scales with
   the regressor as known. Two steps instead: (1) the coefficient of each building value in every year (building x
   period and year FE; the first year of each period is the reference), (2) the yearly coefficients on DJU/normal with
   one intercept per period; t-based CI with (years - 3) degrees of freedom. Not corrected for measurement error.
   Quantities: response per m2 and surface x centred intensity (one model), theta (heating only), and the slope of the
   five label responses on the DPE's predicted heating per m2 (0 = flat, 1 = the response follows the DPE).
   Next to it, the published corrected estimators on subsets of years (building bootstrap), and the panel model that
   was planned for V2 (building FE + crisis dummy, no year FE), needed for step 0 of docs/spec_table.md.
b. Fair boosting baselines, in T5's spatial folds with T5's nested tuning: DPE total + surface (Huber), LightGBM on the
   DPE's own outputs, LightGBM on building features + DPE outputs. The DPE outputs are building medians of the flats
   (total, total per m2, heating, hot water, numeric label), as everywhere in the cross-section. T5's own models are
   refitted and must reproduce results/boosting_folds.csv.
c. Split-half label gradient. Label and prediction come from the same few flats, so a building with a high prediction by
   chance gets a worse label and a lower ratio. Label (mode) from one random half of a building's flats, prediction
   (median) from the other half, N_SPLITS seeded splits, averaged.
d. 2021 address change. Enedis changed its address reference in 2021, the year that drives the level. The response per m2
   and the intensity term on buildings whose number of homes is identical in 2018-2021.
e. Same denominator for the heating share. DPE heating over the five DPE uses + an assumed other use, and my floor-area
   share with heating at the weather of the years in the denominator instead of at normal weather.

Outputs: results/audit_{year_level,year_drops,boosting_baselines,split_half,address_change,heating_share}.csv, section
"audit_checks" of results/results.json.
"""
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.model_selection import GroupKFold

from src import results_io
from src.predict import boosting
from src.predict.boosting import N_FOLDS, huber_predict, metrics, spatial_blocks, tune
from src.config import ENEDIS_YEARS, PROCESSED, RESULTS, SEED
from src.data.features import BUILDING_FEATURES
from src.explain.thermo import LABELS, fe_fit
from src.checks.avg_robust import PRE
from src.explain.size_check import fit_general, floor_area_by_year_set, prepare, single_year_out
from src.explain.theta_me import fe_resid

DPE_OUTPUTS = ["pred_kwh", "pred_kwh_m2", "pred_heat_kwh", "pred_ecs_kwh", "label_median_num"]
N_SPLITS = 20
OTHER_USE_KWH = [1000, 1500, 2000]
YEARS = list(ENEDIS_YEARS)


# ----------------------------------------------------------------------------------------------- a. year level
def year_path(d: pd.DataFrame, cols: list[str], years: list[int]) -> pd.DataFrame:
    """Coefficient of each building value in each year (rows: years, columns: cols); 0 in the first year of a period."""
    ref = {min(y for y in years if (y >= 2022) == post) for post in {y >= 2022 for y in years}}
    free = [y for y in years if y not in ref]
    X = {f"{c}_{y}": d[c].to_numpy() * (d.year == y).to_numpy() for c in cols for y in free}
    R = fe_resid(d.assign(**X), ["kwh_per_home", *X])
    b = pd.Series(np.linalg.lstsq(R[:, 1:], R[:, 0], rcond=None)[0], index=list(X))
    return pd.DataFrame({c: [b.get(f"{c}_{y}", 0.0) for y in years] for c in cols}, index=years)


def on_weather(path: pd.Series, dn: dict[int, float]) -> dict:
    """Yearly coefficients on DJU/normal, one intercept per period; the year is the unit of observation."""
    years = list(path.index)
    post = np.array([y >= 2022 for y in years], float)
    X = np.column_stack([1 - post, post, [dn[y] for y in years]])
    y = path.to_numpy()
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    df = len(y) - X.shape[1]
    e = y - X @ b
    se = np.sqrt(e @ e / df * np.linalg.inv(X.T @ X)[2, 2])
    q = stats.t.ppf(0.975, df)
    return {"slope": b[2], "se_year": se, "ci_lo": b[2] - q * se, "ci_hi": b[2] + q * se, "df": df,
            "p": 2 * stats.t.sf(abs(b[2] / se), df)}


def year_level(d: pd.DataFrame, pred: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    dn = (d.groupby("year").dju.first() / d.ref.iat[0]).to_dict()
    dl = d[d.label.isin(LABELS)].reset_index(drop=True)
    dl = dl.assign(**{f"s_{x}": dl.surf_m * (dl.label == x) for x in LABELS})
    pc = pred - pred.mean()
    rows, paths = [], {}
    for name, years in {"all years": YEARS, **{k: v for k, v in single_year_out(YEARS).items()
                                               if k in ("without 2020", "without 2021")}}.items():
        s, sl = d[d.year.isin(years)].reset_index(drop=True), dl[dl.year.isin(years)].reset_index(drop=True)
        p = year_path(s, ["surf_m", "prod_m"], years)
        lab = year_path(sl, [f"s_{x}" for x in LABELS], years)
        series = {"response per m2": p.surf_m, "surface x centred intensity": p.prod_m,
                  "theta (heating only)": year_path(s, ["heat_m"], years).heat_m,
                  "slope of the label responses on predicted": lab @ pc / (pc @ pc)}
        rows += [{"years": name, "quantity": q, **on_weather(x, dn)} for q, x in series.items()]
        paths[name] = pd.DataFrame(series)
    # which years carry the weather contrast: squared deviations of DJU/normal from their period's mean
    x = pd.Series({y: dn[y] for y in YEARS})
    dev = (x - x.groupby(x.index >= 2022).transform("mean")) ** 2
    return pd.DataFrame(rows), paths["all years"].rename_axis("year").assign(dju_rel=x), (dev / dev.sum()).to_dict()


def year_drops(d: pd.DataFrame, O4: np.ndarray) -> pd.DataFrame:
    """Published corrected estimators on subsets of years (building bootstrap, as published), and the heating share of
    pre-crisis use they imply (floor-area route; the published 25 % leaves out its heating term, which is 0 there)."""
    sets = {"all years": YEARS, **single_year_out(YEARS), "without 2020 and 2021": [y for y in YEARS if y not in (2020, 2021)],
            "2018-2021 only": [y for y in YEARS if y <= 2021], "2022-2025 only": [y for y in YEARS if y >= 2022]}
    rows = []
    for name, years in sets.items():
        t = intensity_model(d[d.year.isin(years)].reset_index(drop=True), O4)
        rows.append({"years": name, **t})
    fl = floor_area_by_year_set(d, O4, sets).set_index("years").add_prefix("route_")
    g = pre_crisis(d)
    fl["heating_share"] = (fl.route_heat_coef * g.heat.sum() + fl.route_surface_coef * g.surface.sum()) / g.use.sum()
    return pd.DataFrame(rows).join(fl, on="years")


def pre_crisis(d: pd.DataFrame) -> pd.DataFrame:
    """Per building: mean use and DJU/normal over its valid pre-crisis years, predicted heating and surface."""
    return d[d.year.isin(PRE)].assign(dn=lambda x: x.dju / x.ref).groupby("key").agg(
        use=("kwh_per_home", "mean"), dn=("dn", "mean"), surface=("surf_m", "first"), heat=("heat_m", "first"))


def intensity_model(d: pd.DataFrame, O4: np.ndarray | None) -> dict:
    """size_check's model (iii a): response per m2 at mean intensity and realisation of the predicted intensity."""
    one = np.ones(len(d), bool)
    t, _ = fit_general(d, [("surface", d.surf_m.to_numpy(), 1, one), ("surface_x_intensity", d.prod_m.to_numpy(), 3, one)],
                       None if O4 is None else O4[d.bidx.to_numpy()], np.random.default_rng(SEED))
    s, i = t.iloc[0], t.iloc[1]
    return {"response_per_m2": s.coef, "response_ci_lo": s.ci_lo, "response_ci_hi": s.ci_hi,
            "intensity_realisation": i.coef, "intensity_ci_lo": i.ci_lo, "intensity_ci_hi": i.ci_hi}


def planned_panel(d: pd.DataFrame) -> dict:
    """V2 as planned (TASKS.md, tag dev-history): building FE + crisis dummy, no year FE, V2's regressor (building median x DJU)."""
    out = {}
    for name, dummy in (("crisis_dummy_2022_23", "crisis"), ("post_2022_dummy", "post")):
        m = fe_fit(d, "kwh_per_home", ["x", dummy], year_fe=False, group="key")
        out[name] = {"coef": m.params["x"], "se": m.bse["x"]}
    return out


# ----------------------------------------------------------------------------------------------- b. boosting baselines
def one_thread() -> None:
    """Worker set-up: one LightGBM thread per fold (T5 uses 4). LightGBM runs in deterministic mode, so the results do
    not depend on the number of threads (checked: T5's fold MAEs are reproduced below)."""
    params = boosting.lgb_params
    boosting.lgb_params = lambda *a, **k: {**params(*a, **k), "n_jobs": 1}


def boosting_fold(k: int) -> list[dict]:
    f = pd.read_parquet(PROCESSED / "features.parquet")
    b = pd.read_parquet(PROCESSED / "buildings.parquet").set_index("key")[DPE_OUTPUTS]
    f = f.drop(columns=[c for c in DPE_OUTPUTS if c in f]).join(b, on="key")
    groups = spatial_blocks(f)
    y = f.meas_kwh.to_numpy()
    tr, te = list(GroupKFold(N_FOLDS).split(f, y, groups))[k]
    two = sm.add_constant(f[["pred_kwh", "surface_m2"]].to_numpy())
    preds = {"a_dpe_calibrated": huber_predict(f.pred_kwh.to_numpy()[tr], y[tr], f.pred_kwh.to_numpy()[te]),
             "ref_surface": huber_predict(f.surface_m2.to_numpy()[tr], y[tr], f.surface_m2.to_numpy()[te]),
             "dpe_total_and_surface": sm.RLM(y[tr], two[tr], M=sm.robust.norms.HuberT()).fit().predict(two[te])}
    for name, cols in (("b_building", BUILDING_FEATURES), ("lgbm_dpe_outputs", DPE_OUTPUTS),
                       ("lgbm_building_and_dpe", BUILDING_FEATURES + DPE_OUTPUTS)):
        X, ylog = f[cols], np.log(y)
        p = tune(X.iloc[tr], ylog[tr], groups[tr], seed=SEED + k)
        preds[name] = np.exp(lgb.LGBMRegressor(**p).fit(X.iloc[tr], ylog[tr]).predict(X.iloc[te]))
    return [{"fold": k, "model": m, "n_test": len(te), **metrics(y[te], yhat)} for m, yhat in preds.items()]


def boosting_baselines() -> tuple[pd.DataFrame, pd.DataFrame]:
    with ProcessPoolExecutor(N_FOLDS, initializer=one_thread) as ex:
        t = pd.DataFrame([row for rows in ex.map(boosting_fold, range(N_FOLDS)) for row in rows])
    pub = pd.read_csv(RESULTS / "boosting_folds.csv")
    pub = pub[pub.cv == "spatial"].set_index(["fold", "model"]).mae_kwh
    for r in t[t.model.isin(["a_dpe_calibrated", "ref_surface", "b_building"])].itertuples():
        assert abs(r.mae_kwh - pub[r.fold, r.model]) < 1e-6, f"T5 not reproduced: {r}"
    s = t.groupby("model").agg(mae_kwh=("mae_kwh", "mean"), mae_sd=("mae_kwh", "std"), r2=("r2", "mean"))
    s["b_building_better_by"] = 1 - s.mae_kwh["b_building"] / s.mae_kwh
    return t, s.sort_values("mae_kwh", ascending=False)


# ----------------------------------------------------------------------------------------------- c. split halves
def split_half() -> tuple[pd.DataFrame, dict]:
    b = pd.read_parquet(PROCESSED / "buildings.parquet").set_index("key")
    d = pd.read_parquet(PROCESSED / "dpe_elec_matched.parquet", columns=["key", "etiquette_dpe", "conso_5_usages_ef"])
    d = d[d.key.isin(b.index)].dropna().reset_index(drop=True)
    letters = list("ABCDEFG")
    codes, keys = pd.factorize(d.key, sort=True)
    lab = d.etiquette_dpe.map(letters.index).to_numpy()
    meas = b.meas_kwh.reindex(keys).to_numpy()

    def label(sel):  # mode, ties to the better label, as in src/data/join.py
        c = np.zeros((len(keys), len(letters)))
        np.add.at(c, (codes[sel], lab[sel]), 1)
        return np.where(c.sum(1) > 0, c.argmax(1), -1)

    def prediction(sel):
        return d.conso_5_usages_ef[sel].groupby(codes[sel]).median().reindex(range(len(keys))).to_numpy()

    def by_label(lb, pred):
        return pd.Series(meas / pred).groupby(lb).median().reindex([letters.index(x) for x in LABELS]).to_numpy()

    everything = np.ones(len(d), bool)
    full = by_label(label(everything), prediction(everything))
    rng = np.random.default_rng(SEED)
    same, other, n = [], [], []
    for _ in range(N_SPLITS):
        order = np.lexsort((rng.random(len(d)), codes))  # random order within each building
        first = np.r_[0, np.flatnonzero(np.diff(codes[order])) + 1]
        rank = np.empty(len(d), int)
        rank[order] = np.arange(len(d)) - np.repeat(first, np.diff(np.r_[first, len(d)]))
        A = rank % 2 == 0
        lb = label(A)
        same.append(by_label(lb, prediction(A)))
        other.append(by_label(lb, prediction(~A)))
        n.append([(lb == letters.index(x)).sum() for x in LABELS])
    t = pd.DataFrame({"label": LABELS, "all_flats": full, "same_half": np.mean(same, axis=0),
                      "other_half": np.mean(other, axis=0), "other_half_sd_splits": np.std(other, axis=0, ddof=1),
                      "n_buildings_mean": np.mean(n, axis=0)})
    drop = {c: t[c].iat[0] - t[c].iat[-1] for c in ("all_flats", "same_half", "other_half")}
    return t, {"drop_C_to_G": drop, "share_of_same_half_drop_that_is_mechanical": 1 - drop["other_half"] / drop["same_half"]}


# ----------------------------------------------------------------------------------------------- d. address change
def address_change(d: pd.DataFrame, O4: np.ndarray) -> pd.DataFrame:
    w = d[d.year <= 2021].pivot(index="key", columns="year", values="n_homes")
    stable = w.index[w.notna().all(axis=1) & (w.nunique(axis=1) == 1)]
    rows = []
    for name, s in (("all panel buildings", d), ("same number of homes 2018-2021", d[d.key.isin(stable)])):
        s = s.reset_index(drop=True)
        for corrected in (False, True):
            rows.append({"sample": name, "corrected": corrected, "n_buildings": s.key.nunique(),
                         **intensity_model(s, O4 if corrected else None)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- e. heating share
def heating_share(d: pd.DataFrame, r: dict) -> tuple[pd.DataFrame, dict]:
    b = d.drop_duplicates("key")
    pub = r["thermo"]["dpe_heating_share_of_5_uses_median"]
    rows = [{"non_dpe_use_kwh": o, "dpe_heating_share_median": (b.pred_heat_kwh / (b.pred_kwh + o)).median(),
             "dpe_heating_share_aggregate": b.pred_heat_kwh.sum() / (b.pred_kwh + o).sum()} for o in [0, *OTHER_USE_KWH]]
    assert abs(rows[0]["dpe_heating_share_median"] - pub) < 1e-3, (rows[0], pub)
    # floor-area route: gamma x surface over pre-crisis use; heating at normal weather (published) or at those years'
    sr = r["avg_robust"]["surface_route"]["all"]
    g = pre_crisis(d)
    normal = sr["gamma"] * g.surface.sum() / g.use.sum()
    assert abs(normal - sr["heating_share"]) < 2e-3, (normal, sr["heating_share"])
    actual = sr["gamma"] * (g.surface * g.dn).sum() / g.use.sum()
    return pd.DataFrame(rows), {"floor_area_share_normal_weather": normal, "floor_area_share_same_weather": actual,
                                "mean_dju_rel_pre_crisis": g.dn.mean()}


def main() -> None:
    r = results_io.load()
    pd.set_option("display.width", 220)
    d, O4, m = prepare(r)
    pred = np.array([r["size_check"]["by_label"][x]["pred_heat_intensity_median"] for x in LABELS])

    yl, path, weights = year_level(d, pred)
    yl.to_csv(RESULTS / "audit_year_level.csv", index=False)
    yd = year_drops(d, O4)
    base = yd.set_index("years").loc["all years"]
    sc = r["size_check"]
    assert abs(base.response_per_m2 - sc["intensity_model_corrected"]["surface_at_mean_intensity"]["coef"]) < 1e-5
    assert abs(base.route_surface_coef - sc["heat_surface_both_error"]["surface"]["coef"]) < 1e-5
    assert abs(base.heating_share - r["avg_robust"]["surface_route"]["all"]["heating_share"]) < 2e-3
    yd.to_csv(RESULTS / "audit_year_drops.csv", index=False)
    planned = planned_panel(d)
    print(yl.round(3).to_string(index=False), path.round(3).to_string(), yd.round(3).to_string(index=False),
          {k: round(v, 3) for k, v in weights.items()}, planned, sep="\n\n")

    ac = address_change(d, O4)
    ac.to_csv(RESULTS / "audit_address_change.csv", index=False)
    hs, own = heating_share(d, r)
    hs.to_csv(RESULTS / "audit_heating_share.csv", index=False)
    sh, sh_info = split_half()
    sh.to_csv(RESULTS / "audit_split_half.csv", index=False)
    print(ac.round(3).to_string(index=False), hs.round(3).to_string(index=False), own, sh.round(3).to_string(index=False),
          sh_info, sep="\n\n")

    _, bs = boosting_baselines()
    bs.to_csv(RESULTS / "audit_boosting_baselines.csv")
    print(bs.round(3).to_string())

    single = yd[yd.years.str.fullmatch(r"without \d{4}")]
    results_io.update("audit_checks", {
        "post_hoc": True,
        "year_level": {n: g.drop(columns="years").set_index("quantity").to_dict(orient="index")
                       for n, g in yl.groupby("years", sort=False)},
        "yearly_coefficients": path.to_dict(orient="index"), "weather_variance_share_by_year": weights,
        "year_drops": yd.set_index("years").to_dict(orient="index"),
        "single_year_out_range": {c: [single[c].min(), single[c].max()] for c in
                                  ("response_per_m2", "intensity_realisation", "heating_share")},
        "planned_panel_model": planned,
        "boosting_baselines": bs.to_dict(orient="index"), "dpe_outputs": DPE_OUTPUTS,
        "split_half": {"n_splits": N_SPLITS, "by_label": sh.set_index("label").to_dict(orient="index"), **sh_info},
        "address_change": [x for x in ac.to_dict(orient="records")],
        "heating_share": {"dpe_by_non_dpe_use_kwh": hs.set_index("non_dpe_use_kwh").to_dict(orient="index"), **own},
    })


if __name__ == "__main__":
    main()
