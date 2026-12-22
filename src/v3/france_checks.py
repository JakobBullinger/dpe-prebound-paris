"""V7 post-hoc checks (NOT pre-specified): why is the weather response per m2 so low in H2 (and negative in Toulouse)?

Pre-specified result (src/v3/france_model.py): response per m2 per normal winter 28 in H1 outside Paris, 9 in H2, 16 in H3,
although H2 is colder than H3; Toulouse (31) is significantly negative. Here the same corrected model
(surface x d_t + surface x centred intensity x d_t, building x period and department x year FE, FPC moment correction) is
re-estimated with one change at a time:
  - leave one year out (2020 = COVID lockdowns, 2022 = mild winter + crisis);
  - + surface x cooling degree days (base 18 C, same station): summer air conditioning that scales with the flat;
  - + surface x linear trend: size-specific drift (e.g. AC adoption, occupancy change) that a warming trend could absorb;
  - 2018-2021 only vs 2022-2025 only (the two periods of the building x period FE);
  - buildings built 2006 or later vs before;
  - buildings where >= 50% of the flat DPEs report a heat pump vs the rest (added: heat pumps are common in H3).
Added after the first run, which showed that leaving out 2020 or 2021 moves every zone (Paris too):
  - without 2020 and 2021, and + surface x COVID years (2020-21): size-specific lockdown / home-working effects;
  - national design: + surface x year dummies common to all departments, one response per zone (Paris, H1 outside Paris,
    H2, H3). Any national shock that scales with flat size (COVID, the 2022-23 crisis) is absorbed; the response is then
    identified only from departments with different weather anomalies in the same year. CIs by building and by department.
The extra regressors carry the surface error, corrected like the main ones (france_model.sums).
The intensity is centred at the group's mean (as in france_model), so every row is the response at the same intensity.
Outputs: results/france_checks.csv, section "france_checks" of results.json.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import results_io
from src.config import RESULTS, SEED
from src.v2.config import ENEDIS_YEARS
from src.v3.theta_me import N_BOOT
from src.v3.france_model import centring, est, kept_departments, lin, prepare, sums, weather, zone_groups

BASE = [("surf_m", 1, "dn", None), ("prod_m", 2, "dn", None)]
CDD = [("surf_m", 1, "cdd", None)]
TREND = [("surf_m", 1, "trend", None)]
COVID = [("surf_m", 1, "covid", None)]
EXTRA_NAMES = {"cdd": "surface_x_cdd_per_100", "trend": "surface_x_trend", "covid": "surface_x_covid"}
ZONES = ["Paris", "H1 outside Paris", "H2", "H3"]
NATIONAL = {"national: all years": (), "national: without 2020": (2020,), "national: without 2021": (2021,),
            "national: without 2020 and 2021": (2020, 2021)}


def year_dummies(drop: tuple) -> list[int]:
    """Years kept, minus the first year of each FE period (absorbed by the building x period effect)."""
    ys = [y for y in ENEDIS_YEARS if y not in drop]
    return [y for y in ys if y != min(x for x in ys if (x >= 2022) == (y >= 2022))]


def variants(d: pd.DataFrame) -> dict[str, tuple[pd.Series, list]]:
    """name -> (row mask, regressors)."""
    allrows = pd.Series(True, index=d.index)
    v = {"baseline": (allrows, BASE)}
    for y in ENEDIS_YEARS:
        v[f"without {y}"] = (d.year != y, BASE)
    v |= {"+ surface x CDD": (allrows, BASE + CDD), "+ surface x trend": (allrows, BASE + TREND),
          "+ surface x CDD + trend": (allrows, BASE + CDD + TREND),
          "without 2020 and 2021": (~d.year.isin([2020, 2021]), BASE), "+ surface x COVID": (allrows, BASE + COVID),
          "2018-2021 only": (d.year <= 2021, BASE), "2022-2025 only": (d.year >= 2022, BASE),
          "built 2006 or later": (d.new, BASE), "built before 2006": (~d.new, BASE),
          "heat pump buildings": (d.pac, BASE), "no heat pump": (~d.pac, BASE)}
    return v


def department(args) -> dict:
    dep, dju, ref, cdd = args
    d, O3, m = prepare(dep, dju, ref, cdd)
    out = {}
    for name, (mask, regs) in variants(d).items():
        dd = d[mask.to_numpy()].reset_index(drop=True)
        out[name] = (sums(dd, O3, regs), [r[2] for r in regs[2:]], int(dd.key.nunique()))
    nat = {}
    for name, drop in NATIONAL.items():
        dd = d[~d.year.isin(drop)].reset_index(drop=True)
        nat[name] = sums(dd, O3, BASE + [("surf_m", 1, f"y{y}", None) for y in year_dummies(drop)])
    return {"dep": dep, "intensity": m.intensity.to_numpy(), "v": out, "nat": nat,
            "share_new": float(d.drop_duplicates("key").new.mean()), "share_pac": float(d.drop_duplicates("key").pac.mean())}


def strat_boot(L: list, gid: np.ndarray, dep_zone: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Department bootstrap stratified by zone (departments resampled within their zone); Paris is one department,
    so its buildings are resampled instead."""
    rng = np.random.default_rng(SEED)
    agg = []
    for a in L:
        t = np.zeros((gid.max() + 1, *a.shape[1:]))
        np.add.at(t, gid, a)
        agg.append(t)
    paris = np.flatnonzero(gid == np.flatnonzero(dep_zone == "Paris")[0])
    others = [np.flatnonzero(dep_zone == z) for z in ZONES if z != "Paris"]
    reps = []
    for _ in range(N_BOOT):
        dsel = np.concatenate([rng.choice(o, len(o)) for o in others])
        bsel = rng.choice(paris, len(paris))
        M = agg[0][dsel].sum(0) - agg[2][dsel].sum(0) + L[0][bsel].sum(0) - L[2][bsel].sum(0)
        reps.append(np.linalg.solve(M, agg[1][dsel].sum(0) + L[1][bsel].sum(0)))
    reps = np.array(reps)
    return np.percentile(reps, 2.5, axis=0), np.percentile(reps, 97.5, axis=0)


def national(P: dict, groups: dict) -> list[dict]:
    """One response per zone, surface x year dummies common to all kept departments. Each department's sums
    (surface, product, its year columns) are embedded in the full design: 2 columns per zone, then the year columns."""
    zone_of = {k: z for z in ZONES for k in groups[z]}
    rows = []
    for name, drop in NATIONAL.items():
        ny = len(year_dummies(drop))
        K = 2 * len(ZONES) + ny
        S, gid = [[], [], []], []
        for g, (k, z) in enumerate(sorted(zone_of.items())):
            idx = np.r_[2 * ZONES.index(z), 2 * ZONES.index(z) + 1, 2 * len(ZONES) + np.arange(ny)]
            XX, Xy, Cb = P[k]["nat"][name]
            n = len(XX)
            full = [np.zeros((n, K, K)), np.zeros((n, K)), np.zeros((n, K, K))]
            full[0][:, idx[:, None], idx[None, :]] = XX
            full[1][:, idx] = Xy
            full[2][:, idx[:, None], idx[None, :]] = Cb
            for o, a in zip(S, full):
                o.append(a)
            gid.append(np.full(n, g))
        S, gid = [np.concatenate(o) for o in S], np.concatenate(gid)
        A = np.zeros((K, K))  # centre the intensity at each zone's mean
        for zi, z in enumerate(ZONES):
            A[2 * zi:2 * zi + 2, 2 * zi:2 * zi + 2] = centring(
                np.concatenate([P[k]["intensity"] for k in groups[z]]).mean(), 2, heat=False)
        A[2 * len(ZONES):, 2 * len(ZONES):] = np.eye(ny)
        L = lin(S, A)
        b, lo, hi, _ = est(L, np.random.default_rng(SEED))
        dlo, dhi = strat_boot(L, gid, np.array([zone_of[k] for k in sorted(zone_of)]))
        for zi, z in enumerate(ZONES):
            rows.append({"group": z, "check": name, "n_buildings": int(sum(len(P[k]["nat"][name][0]) for k in groups[z])),
                         "response_per_m2": b[2 * zi], "ci_lo": lo[2 * zi], "ci_hi": hi[2 * zi],
                         "dep_ci_lo": dlo[2 * zi], "dep_ci_hi": dhi[2 * zi], "intensity_realisation": b[2 * zi + 1],
                         "intensity_ci_lo": lo[2 * zi + 1], "intensity_ci_hi": hi[2 * zi + 1]})
    return rows


def main() -> None:
    j, kept = kept_departments()
    dju, ref, cdd = weather()
    with ProcessPoolExecutor(6) as ex:
        P = {p["dep"]: p for p in ex.map(department, [(k, dju[k], ref[k], cdd[k]) for k in kept])}
    groups = zone_groups(j, kept)
    del groups["France outside Paris"]
    groups["Toulouse (31)"] = ["31"]
    groups["H2 without 31"] = [k for k in groups["H2"] if k != "31"]
    zones = pd.read_csv(RESULTS / "france_zones.csv").set_index(["group", "quantity"]).coef

    rows = []
    for gname, deps in groups.items():
        parts = [P[k] for k in deps]
        c = np.concatenate([p["intensity"] for p in parts]).mean()
        for vname in parts[0]["v"]:
            rng = np.random.default_rng(SEED)
            extras = parts[0]["v"][vname][1]
            S = [np.concatenate([p["v"][vname][0][i] for p in parts]) for i in range(3)]
            n = sum(p["v"][vname][2] for p in parts)
            row = {"group": gname, "check": vname, "n_buildings": n}
            if n < 30:
                rows.append(row)
                continue
            b, lo, hi, r = est(lin(S, centring(c, 2 + len(extras), heat=False)), rng)
            row |= {"response_per_m2": b[0], "ci_lo": lo[0], "ci_hi": hi[0], "intensity_realisation": b[1],
                    "intensity_ci_lo": lo[1], "intensity_ci_hi": hi[1]}
            for k, e in enumerate(extras):
                row |= {EXTRA_NAMES[e]: b[2 + k], f"{EXTRA_NAMES[e]}_ci_lo": lo[2 + k], f"{EXTRA_NAMES[e]}_ci_hi": hi[2 + k]}
            rows.append(row)
        if gname in zones.index.get_level_values(0):  # baseline must equal the pre-specified estimate
            base = [x for x in rows if x["group"] == gname and x["check"] == "baseline"][0]
            assert abs(base["response_per_m2"] - zones[gname, "response_per_m2"]) < 1e-6, gname
    t = pd.DataFrame(rows + national(P, groups))
    stock = pd.DataFrame([{"group": g, "share_new": np.average([P[k]["share_new"] for k in deps],
                                                               weights=[P[k]["v"]["baseline"][2] for k in deps]),
                           "share_heat_pump": np.average([P[k]["share_pac"] for k in deps],
                                                         weights=[P[k]["v"]["baseline"][2] for k in deps])}
                          for g, deps in groups.items()])
    cdd_tab = pd.DataFrame(cdd).T.loc[kept]
    t.to_csv(RESULTS / "france_checks.csv", index=False)
    results_io.update("france_checks", {
        "post_hoc": True, "cdd_base_c": 18.0,
        "rows": {g: x.drop(columns="group").set_index("check").to_dict(orient="index") for g, x in t.groupby("group")},
        "stock": stock.set_index("group").to_dict(orient="index"),
        "cdd_mean_2018_2025": {g: float(cdd_tab.loc[deps].mean(axis=1).mean()) for g, deps in groups.items()}})
    pd.set_option("display.width", 250)
    cols = ["group", "check", "n_buildings", "response_per_m2", "ci_lo", "ci_hi", "intensity_realisation"]
    print(t[cols + [c for c in t if c.startswith("surface_x") and not c.endswith(("lo", "hi"))]].round(2).to_string(index=False))
    print(stock.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
