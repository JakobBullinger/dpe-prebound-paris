"""V7 steps 3-5: the final Paris models (theta_me, size_check) per climate zone, the zone table and the department map.

Per department, the Paris functions run unchanged on the department's files (measerr.flats, thermo.load_panel,
size_check.building_stats, theta_me.fe_resid / cluster_sums / solve) with its own DJU and 1991-2020 normal. Year effects are
thus department x year. The per-building sums are additive, so a zone estimate is `solve` on the stacked sums.
Tests, department rule and thresholds were fixed before any result: docs/DECISIONS.md, "V7 France, tests fixed".

Regressors (x d_t = DJU_t / normal): heat, surface, surface x intensity. The intensity is centred per group by a linear
map of the sums; the delta-method error of size_check.py is exact under it. `prepare` and `sums` are shared with the
post-hoc checks in src/france/checks.py (other time series than d_t, e.g. cooling degree days or a trend).
Average realisation (V2's elasticity route, thermo.average_realisation) pooled by zone, pre-crisis years.
Checks: department 75 must reproduce the size_check section and the V2 average realisation of results.json.

Outputs: results/france_zones.csv, results/france_by_label.csv, results/france_departments.csv,
results/france_zone_table.csv, figures/additional/v7_france_map.png, section "france" of results.json.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd

from src import results_io
from src.config import PROCESSED, RAW, RESULTS, SEED
from src.plotstyle import plt, save
from src.explain import measerr as me
from src.explain import thermo
from src.explain.thermo import LABELS
from src.france.join import zone as zone_of
from src.explain.size_check import building_stats
from src.explain.theta_me import N_BOOT, cluster_sums, fe_resid, solve

DATA = PROCESSED / "france"
MIN_SHARE, MIN_PANEL, MIN_PANEL_MAP = 0.60, 30, 100
WEATHER = RAW / "france" / "weather"
CDD_BASE = 18.0  # cooling degree days, same base as the DJU (Meteo-France convention)
NEW_PERIODS = ("2006-2012", "2013-2021", "après 2021")  # RT2005 and later
L93 = 2154


def weather() -> tuple[dict, dict, dict]:
    """DJU per department and year, the 1991-2020 normal, and cooling degree days (base 18 C, same station)."""
    wy = pd.read_csv(WEATHER / "dju_annual_2018_2025.csv", dtype={"dep": str, "station": str})
    wn = pd.read_csv(WEATHER / "dju_normal_1991_2020.csv", dtype={"dep": str, "station": str})
    assert wy.complete.all()
    dju = {k: dict(zip(g.year.astype(int), g.dju.astype(float))) for k, g in wy.groupby("dep")}
    ref = dict(zip(wn.dep, wn.dju_normal_1991_2020.astype(float)))
    w = pd.read_parquet(WEATHER / "daily_reference_stations.parquet", columns=["dep", "date", "tmean"])
    w = w[w.date.dt.year.between(2018, 2025)]
    c = (w.tmean - CDD_BASE).clip(lower=0).groupby([w.dep, w.date.dt.year]).sum()
    cdd = {k: {int(y): float(v) for (_, y), v in g.items()} for k, g in c.groupby(level=0)}
    return dju, ref, cdd


def prepare(dep: str, dju: dict, ref: float, cdd: dict | None = None):
    """One department: panel rows with the building means, and the per-building error covariance of
    (heat, surface, surface x intensity) from the flats (FPC, pooled for n = 1), exactly as in size_check.py."""
    me.PROCESSED = thermo.PROCESSED = DATA / dep  # the Paris loaders read this department
    b = pd.read_parquet(DATA / dep / "buildings.parquet").set_index("key")
    flats, _ = me.flats(dedup=True)
    flats["intensity"] = flats.heat / flats.surface
    flats["intensity"] = flats.intensity.clip(*flats.intensity.quantile([0.01, 0.99]))
    m, S = building_stats(flats, ["heat", "surface", "intensity"])
    m = m.join(b[["n_homes", "label", "coverage_ok", "period"]])
    n = m.n.to_numpy()
    fpc = np.clip(1 - n / m.n_homes, 0, 1).to_numpy()
    O = S * (fpc / n)[:, None, None]
    bad = np.isnan(O).any(axis=(1, 2))
    ok = ~bad & (n > 1)
    pooled = np.einsum("i,ijk->jk", (n - 1)[ok], S[ok]) / (n - 1)[ok].sum()
    O[bad] = pooled[None] * (fpc[bad] / n[bad])[:, None, None]
    s, i = m.surface.to_numpy(), m.intensity.to_numpy()
    J = np.zeros((len(m), 3, 3))  # delta method: (heat, surface, surface x intensity) from (heat, surface, intensity)
    J[:, 0, 0] = J[:, 1, 1] = 1
    J[:, 2, 1], J[:, 2, 2] = i, s
    O3 = J @ O @ J.transpose(0, 2, 1)
    gen = pd.read_parquet(DATA / dep / "dpe_elec_matched.parquet", columns=["key", "type_generateur_n1_installation_n1"])
    pac = gen.type_generateur_n1_installation_n1.fillna("").str.startswith("PAC").groupby(gen.key).mean()

    d = thermo.add_weather(thermo.load_panel(), dju, ref)
    d["ref"] = ref
    d["dn"] = d.dju / ref
    d["trend"] = d.year - 2021.5
    d["covid"] = d.year.isin([2020, 2021]).astype(float)
    for y in d.year.unique():
        d[f"y{y}"] = (d.year == y).astype(float)
    if cdd is not None:
        d["cdd"] = d.year.map(cdd) / 100  # per 100 cooling degree days
    add = pd.DataFrame({"key": m.index, "bidx": np.arange(len(m)), "heat_m": m.heat.to_numpy(), "surf_m": s,
                        "prod_m": s * i, "cov_ok": m.coverage_ok.to_numpy(), "new": m.period.isin(NEW_PERIODS).to_numpy(),
                        "pac": m.index.map(pac).fillna(0).to_numpy() >= 0.5})
    d = d.merge(add, on="key", how="inner")
    return d, O3, m


def sums(d: pd.DataFrame, O3: np.ndarray, regs: list[tuple]) -> list[np.ndarray]:
    """Per-building corrected moment sums. regs: (building column, error variable 0/1/2 = heat/surface/product,
    time-series column, row indicator or None). Regressor = value x series x indicator; its measurement error after the
    building-period demeaning is u_b x (series demeaned within building-period), so the correction for columns j, k is
    Omega_b[v_j, v_k] x sum_t z~_jt z~_kt (year-FE projection of the error ignored, O(1/N), as in theta_me.py)."""
    k = len(regs)
    if len(d) == 0:
        return [np.zeros((0, k, k)), np.zeros((0, k)), np.zeros((0, k, k))]
    G = np.column_stack([np.ones(len(d)) if g is None else np.asarray(g, float) for *_, g in regs])
    X0 = np.column_stack([d[c].to_numpy() * d[z].to_numpy() for c, _, z, _ in regs]) * G
    names = [f"r{j}" for j in range(k)]
    R = fe_resid(d.assign(**dict(zip(names, X0.T))), ["kwh_per_home"] + names)
    Z = np.column_stack([(d[z] - d.groupby("bp")[z].transform("mean")).to_numpy() for _, _, z, _ in regs]) * G
    V = np.array([v for _, v, _, _ in regs])
    corr = O3[d.bidx.to_numpy()][:, V][:, :, V] * (Z[:, :, None] * Z[:, None, :])
    return list(cluster_sums(d, R[:, 1:], R[:, 0], corr)[:3])


MAIN = [("heat_m", 0, "dn", None), ("surf_m", 1, "dn", None), ("prod_m", 2, "dn", None)]


def department(args) -> dict:
    dep, dju, ref = args
    d, O3, m = prepare(dep, dju, ref)
    dl = d[d.label.isin(LABELS)].reset_index(drop=True)
    lab_regs = [("surf_m", 1, "dn", (dl.label == x).to_numpy()) for x in LABELS]
    lk = dl.drop_duplicates("key").label.value_counts()
    return {"dep": dep, "ref": ref, "main": sums(d, O3, MAIN), "cov": sums(d[d.cov_ok], O3, MAIN),
            "lab": sums(dl, O3, lab_regs),
            "intensity": m.intensity.to_numpy(), "lab_n": lk.to_dict(),
            "intensity_by_label": pd.DataFrame({"label": m.label.to_numpy(), "intensity": m.intensity.to_numpy()}),
            "panel": d[["key", "year", "kwh_per_home", "dju", "x", "label"]].assign(dep=dep)}


def stack(parts, which, scale=False):
    """Stacked sums of several departments; scale=True: regressors per 1,000 degree days instead of per normal winter."""
    out = [[], [], []]
    for p in parts:
        f = p["ref"] / 1000 if scale else 1.0
        for o, a, k in zip(out, p[which], (f * f, f, f * f)):
            o.append(a * k)
    return [np.concatenate(o) for o in out]


def lin(sums_, A):
    """Sums for the regressors X A (A: old x new)."""
    XX, Xy, Cb = sums_
    return [A.T @ XX @ A, Xy @ A, A.T @ Cb @ A]


HEAT, SURF = np.array([[1.], [0], [0]]), np.array([[0], [1.], [0]])
HEAT_SURF = np.array([[1., 0], [0, 1], [0, 0]])


def centring(c: float, k: int = 3, heat: bool = True) -> np.ndarray:
    """Map (heat?, surface, surface x intensity, extras...) -> (surface, surface x (intensity - c), extras...)."""
    off = int(heat)
    A = np.zeros((k, k - off))
    A[off, 0], A[off, 1], A[off + 1, 1] = 1.0, -c, 1.0
    for j in range(off + 2, k):
        A[j, j - off] = 1.0
    return A


def intensity_map(parts):
    c = np.concatenate([p["intensity"] for p in parts]).mean()
    return centring(c), c


def reps(sums_, rng, groups=None):
    """Bootstrap replicates of `solve`, by building or by department (groups = department index per building)."""
    if groups is not None:
        g = np.unique(groups, return_inverse=True)[1]
        agg = []
        for a in sums_:
            t = np.zeros((g.max() + 1, *a.shape[1:]))
            np.add.at(t, g, a)
            agg.append(t)
        sums_ = agg
    n = len(sums_[0])
    return np.array([solve(*sums_, rng.integers(0, n, n)) for _ in range(N_BOOT)])


def est(sums_, rng, groups=None):
    r = reps(sums_, rng, groups)
    b = solve(*sums_)
    return b, np.percentile(r, 2.5, axis=0), np.percentile(r, 97.5, axis=0), r


def own_response(parts, c):
    """Test 2 check: each department gets its own per-m2 response; one common intensity coefficient."""
    tot = [[a.sum(0) for a in lin(p["main"], centring(c))] for p in parts]
    num = den = 0.0
    for XX, Xy, Cb in tot:
        M = XX - Cb
        num += Xy[1] - M[1, 0] / M[0, 0] * Xy[0]
        den += M[1, 1] - M[1, 0] ** 2 / M[0, 0]
    return num / den


def average_realisation(panel: pd.DataFrame) -> dict:
    """thermo.average_realisation, pooled over departments (each building with its department's DJU), all labels."""
    out = {}
    for tag, pre in (("pre_crisis", panel[panel.year <= 2021]),
                     ("pre_crisis_without_2020", panel[(panel.year <= 2021) & (panel.year != 2020)])):
        pre = pre.assign(lk=np.log(pre.kwh_per_home), ldju=np.log(pre.dju))
        f = thermo.fe_fit(pre, "lk", ["ldju"], year_fe=False)
        eps = f.params["ldju"]
        meas, predh = (eps * pre.kwh_per_home).sum() / len(pre), pre.x.sum() / len(pre)
        out[tag] = {"elasticity": eps, "elasticity_se": f.bse["ldju"], "measured_heating_kwh_per_home": meas,
                    "predicted_heating_kwh_per_home": predh, "realisation": meas / predh, "n_building_years": len(pre)}
    return out


def kept_departments() -> tuple[pd.DataFrame, list[str]]:
    j = pd.read_csv(RESULTS / "france_join_by_department.csv", dtype={"dep": str})
    j["kept"] = (j.enedis_share_with_dpe >= MIN_SHARE) & (j.n_panel >= MIN_PANEL)
    return j, j[j.kept].dep.tolist()


def zone_groups(j: pd.DataFrame, kept: list[str]) -> dict[str, list[str]]:
    zone = j.set_index("dep").zone
    g = {"Paris": ["75"], "H1 outside Paris": [k for k in kept if zone[k] == "H1" and k != "75"],
         "H2": [k for k in kept if zone[k] == "H2"], "H3": [k for k in kept if zone[k] == "H3"]}
    g["France outside Paris"] = [k for k in kept if k != "75"]
    return g


def main() -> None:
    j, kept = kept_departments()
    dju, ref, _ = weather()
    with ProcessPoolExecutor(6) as ex:
        full = list(ex.map(department, [(k, dju[k], ref[k]) for k in kept]))
    P = {p["dep"]: p for p in full}
    zone = j.set_index("dep").zone
    groups = zone_groups(j, kept)

    rows, lab_rows, draws, avg = [], [], {}, {}
    for name, deps in groups.items():
        rng = np.random.default_rng(SEED)
        parts = [P[k] for k in deps]
        A, c = intensity_map(parts)
        ms = stack(parts, "main")
        gid = np.repeat(np.arange(len(parts)), [len(p["main"][0]) for p in parts])
        specs = {"theta_heat_only": (HEAT, 0), "theta_given_surface": (HEAT_SURF, 0), "surface_given_heat": (HEAT_SURF, 1),
                 "surface_only": (SURF, 0), "response_per_m2": (A, 0), "intensity_realisation": (A, 1)}
        fits, dfits = {}, {}
        for sname, (M, k) in specs.items():
            if id(M) not in fits:
                fits[id(M)] = est(lin(ms, M), rng)
                dfits[id(M)] = est(lin(ms, M), rng, gid) if len(parts) > 1 else None
            b, lo, hi, r = fits[id(M)]
            row = {"group": name, "quantity": sname, "coef": b[k], "ci_lo": lo[k], "ci_hi": hi[k], "se": r[:, k].std()}
            if dfits[id(M)]:
                row |= {"dep_ci_lo": dfits[id(M)][1][k], "dep_ci_hi": dfits[id(M)][2][k]}
                draws[name, sname, "dep"] = dfits[id(M)][3][:, k]
            draws[name, sname, "bld"] = r[:, k]
            rows.append(row)
        b, lo, hi, r = est(lin(stack(parts, "main", scale=True), A), rng)
        rows.append({"group": name, "quantity": "response_per_m2_per_1000_dju", "coef": b[0], "ci_lo": lo[0],
                     "ci_hi": hi[0], "se": r[:, 0].std()})
        draws[name, "per_1000", "bld"] = r[:, 0]
        b, lo, hi, r = est(lin(stack(parts, "cov"), A), rng)  # same evaluation point as the main estimate
        for k, q in enumerate(("coverage_ok_response_per_m2", "coverage_ok_intensity_realisation")):
            rows.append({"group": name, "quantity": q, "coef": b[k], "ci_lo": lo[k], "ci_hi": hi[k], "se": r[:, k].std()})
        rows.append({"group": name, "quantity": "own_department_response_intensity_realisation",
                     "coef": own_response(parts, c)})
        for x in rows:
            if x["group"] == name:
                x |= {"n_panel": len(ms[0]), "n_departments": len(parts), "mean_intensity": c,
                      "dju_normal": float(np.average([p["ref"] for p in parts], weights=[len(p["main"][0]) for p in parts]))}
        # by label, with a Wald test of equal responses C-G
        b, lo, hi, r = est(stack(parts, "lab"), rng)
        D = np.eye(5)[1:] - np.eye(5)[:1]
        w = float((D @ b) @ np.linalg.solve(D @ np.cov(r.T) @ D.T, D @ b))
        il = pd.concat([p["intensity_by_label"] for p in parts]).groupby("label").intensity.median()
        for k, lab in enumerate(LABELS):
            lab_rows.append({"group": name, "label": lab, "coef": b[k], "ci_lo": lo[k], "ci_hi": hi[k],
                             "pred_heat_intensity_median": il[lab], "n_buildings": sum(p["lab_n"].get(lab, 0) for p in parts),
                             "wald_equal_chi2_4": w})
        avg[name] = average_realisation(pd.concat([p["panel"] for p in parts], ignore_index=True))
    z, lt = pd.DataFrame(rows), pd.DataFrame(lab_rows)

    # Paris must be reproduced
    res = json.loads((RESULTS / "results.json").read_text())
    pub = res["size_check"]
    got = z[z.group == "Paris"].set_index("quantity").coef
    for q, want in (("theta_heat_only", res["theta_me"]["theta_corrected"]),
                    ("theta_given_surface", pub["heat_surface_both_error"]["heat"]["coef"]),
                    ("surface_given_heat", pub["heat_surface_both_error"]["surface"]["coef"]),
                    ("response_per_m2", pub["intensity_model_corrected"]["surface_at_mean_intensity"]["coef"]),
                    ("intensity_realisation", pub["intensity_model_corrected"]["intensity_realisation"]["coef"])):
        assert abs(got[q] - want) < 1e-3, f"Paris {q}: {got[q]} vs {want}"
    for lab in LABELS:
        x = lt[(lt.group == "Paris") & (lt.label == lab)].coef.iat[0]
        assert abs(x - pub["by_label"][lab]["coef"]) < 1e-3, (lab, x)
    want = res["thermo"]["average_realisation"]["pre_crisis"]["all"]["realisation"]
    assert abs(avg["Paris"]["pre_crisis"]["realisation"] - want) < 1e-6, (avg["Paris"], want)

    # departments: surface x DJU alone, corrected
    rng = np.random.default_rng(SEED)
    dr = []
    for k in kept:
        p = P[k]
        b, lo, hi, r = est(lin(p["main"], SURF), rng)
        dr.append({"dep": k, "zone": zone[k], "n_panel": len(p["main"][0]), "dju_normal": p["ref"], "response": b[0],
                   "ci_lo": lo[0], "ci_hi": hi[0], "se": r[:, 0].std(), "on_map": len(p["main"][0]) >= MIN_PANEL_MAP})
    dt = pd.DataFrame(dr)

    def diff(a, b, q, kind):
        x = draws[a, q, kind] - draws[b, q, kind]
        qq = "response_per_m2_per_1000_dju" if q == "per_1000" else q
        pt = [z[(z.group == g) & (z.quantity == qq)].coef.iat[0] for g in (a, b)]
        return {"diff": pt[0] - pt[1], "ci": list(np.percentile(x, [2.5, 97.5]))}
    test1 = {"H1_minus_H3": diff("H1 outside Paris", "H3", "response_per_m2", "bld"),
             "H1_minus_H3_department_bootstrap": diff("H1 outside Paris", "H3", "response_per_m2", "dep"),
             "H1_minus_H3_per_1000_dju": diff("H1 outside Paris", "H3", "per_1000", "bld")}
    # meta-regression of the department estimates on the normal DJU (moment estimate of the between-department variance)
    q = dt[dt.on_map & (dt.dep != "75")]
    X, y, v = np.column_stack([np.ones(len(q)), q.dju_normal / 1000]), q.response.to_numpy(), q.se.to_numpy() ** 2
    W = np.diag(1 / v)
    H = W - W @ X @ np.linalg.solve(X.T @ W @ X, X.T @ W)
    tau2 = max(0.0, (y @ H @ y - (len(q) - 2)) / np.trace(H))
    w = 1 / (v + tau2)
    V = np.linalg.inv((X.T * w) @ X)
    bm = V @ ((X.T * w) @ y)
    test1["department_slope_per_1000_dju"] = {"coef": bm[1], "se": V[1, 1] ** 0.5, "n": len(q), "tau": tau2 ** 0.5}

    # Test 2 verdict (pre-specified rule), per zone
    def verdict(g):
        r = z[(z.group == g) & (z.quantity == "intensity_realisation")].iloc[0]
        if r.ci_lo <= 0 <= r.ci_hi:
            return "holds (CI includes 0)"
        return "weakly informative (CI excludes 0, below 0.25)" if r.coef < 0.25 else "does not generalise (>= 0.25)"
    test2 = {g: verdict(g) for g in groups}

    zt = zone_table(z, avg, j, groups)
    z.to_csv(RESULTS / "france_zones.csv", index=False)
    lt.to_csv(RESULTS / "france_by_label.csv", index=False)
    dt.to_csv(RESULTS / "france_departments.csv", index=False)
    zt.to_csv(RESULTS / "france_zone_table.csv", index=False)
    fig_map(dt)
    results_io.update("france", {
        "rule": {"min_enedis_share_with_dpe": MIN_SHARE, "min_panel": MIN_PANEL, "min_panel_map": MIN_PANEL_MAP},
        "n_departments_joined": len(j), "n_departments_kept": len(kept), "dropped": j[~j.kept].dep.tolist(),
        "n_buildings_kept": int(j[j.kept].n_buildings.sum()), "n_panel_kept": int(j[j.kept].n_panel.sum()),
        "n_departments_on_map": int(dt.on_map.sum()), "test1": test1, "test2": test2, "average_realisation": avg,
        "zone_table": zt.set_index("group").to_dict(orient="index"),
        "zones": {g: x.drop(columns="group").set_index("quantity").to_dict(orient="index") for g, x in z.groupby("group")},
        "by_label": {g: x.drop(columns="group").set_index("label").to_dict(orient="index") for g, x in lt.groupby("group")}})
    pd.set_option("display.width", 220)
    print(zt.round(3).to_string(index=False)), print(json.dumps(test1, indent=1)), print(test2)
    print(dt.round(1).to_string(index=False)), print("dropped", j[~j.kept].dep.tolist())


def zone_table(z: pd.DataFrame, avg: dict, j: pd.DataFrame, groups: dict) -> pd.DataFrame:
    """The one V7 table: n, theta (R1-corrected), response per m2, intensity realisation, average realisation."""
    def g(name, q):
        r = z[(z.group == name) & (z.quantity == q)].iloc[0]
        return r.coef, r.ci_lo, r.ci_hi
    rows = []
    for name, deps in groups.items():
        t, tl, th = g(name, "theta_heat_only")
        s, sl, sh = g(name, "response_per_m2")
        i, il, ih = g(name, "intensity_realisation")
        a = avg[name]
        rows.append({"group": name, "n_departments": len(deps), "n_buildings_panel": int(j[j.dep.isin(deps)].n_panel.sum()),
                     "dju_normal": z[z.group == name].dju_normal.iat[0],
                     "theta": t, "theta_ci_lo": tl, "theta_ci_hi": th,
                     "response_per_m2": s, "response_ci_lo": sl, "response_ci_hi": sh,
                     "intensity_realisation": i, "intensity_ci_lo": il, "intensity_ci_hi": ih,
                     "average_realisation": a["pre_crisis"]["realisation"],
                     "average_realisation_without_2020": a["pre_crisis_without_2020"]["realisation"]})
    return pd.DataFrame(rows)


def fig_map(dt: pd.DataFrame) -> None:
    """Department map of the weather response per m2 (surface x DJU alone, corrected; >= 100 panel buildings)."""
    g = gpd.read_file(RAW / "france" / "departements-100m.geojson").to_crs(L93)
    g = g[~g.code.str.len().gt(2) & ~g.code.isin(["2A", "2B"])]  # metropolitan France without Corsica (no Enedis data)
    g = g.merge(dt, left_on="code", right_on="dep", how="left")
    g["z"] = g.code.map(zone_of)
    shown = g.on_map.fillna(False).astype(bool)
    f, ax = plt.subplots(figsize=(3.6, 3.5))
    g[~shown].plot(ax=ax, color="#dddddd", edgecolor="white", lw=0.2)
    vals = g[shown].response.clip(-10, 40)
    g[shown].assign(v=vals).plot(ax=ax, column="v", cmap="cividis", vmin=-10, vmax=40, edgecolor="white", lw=0.2,
                                 legend=True, legend_kwds={"shrink": 0.6, "label": "kWh per m² per normal winter",
                                                           "extend": "both"})
    noisy = shown & (g.ci_lo <= 0) & (g.ci_hi >= 0)
    g[noisy].plot(ax=ax, facecolor="none", edgecolor="black", hatch="////", lw=0)
    g.dissolve("z").boundary.plot(ax=ax, color="black", lw=0.6)
    ax.set_axis_off()
    ins = ax.inset_axes([-0.02, 0.06, 0.3, 0.3])  # Paris and the inner suburbs (75, 92, 93, 94)
    pc = g[g.code.isin(["75", "92", "93", "94"])]
    pc.assign(v=pc.response.clip(-10, 40)).plot(ax=ins, column="v", cmap="cividis", vmin=-10, vmax=40,
                                                 edgecolor="white", lw=0.4)
    for _, r in pc.iterrows():
        pt = r.geometry.representative_point()
        ins.text(pt.x, pt.y, f"{r.response:.0f}", ha="center", va="center", fontsize=5, color="black")
    ins.set_xticks([]), ins.set_yticks([]), ins.set_xlabel(""), ins.set_ylabel("")
    for sp in ins.spines.values():
        sp.set_visible(True), sp.set_linewidth(0.4)
    ins.set_title("Paris + inner suburbs", fontsize=5, pad=1)
    ax.set_title("Weather response per m² by department", loc="left", fontsize=8)
    ax.text(0.0, -0.02, "Grey: < 100 panel buildings or dropped. Hatched: 95% CI includes 0.\n"
            "Black lines: climate zones H1 (north), H2, H3 (Mediterranean).", transform=ax.transAxes, fontsize=5.5,
            va="top")
    save(f, "v7_france_map")


if __name__ == "__main__":
    main()
