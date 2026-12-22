"""R2 (v3): robustness of the average realisation / heating share, and an external check against Enedis.

V2's average realisation rests on the weather elasticity of metered use (log kWh on log DJU, building FE), identified
only from city-wide DJU over the pre-crisis years 2018-2021 (34 % with 2020, 52 % without). Here, one metric for every
route, the heating share of metered electricity (and the implied average realisation of predicted heating):

  1. Elasticity route, varied: all 4 pre-crisis years; leave one year out (with / without a linear trend); every pair
     of years (Delta mean log kWh / Delta log DJU within buildings), pre-crisis and within the post-crisis periods.
     Shows which contrast drives the estimate.
  2. Surface route (R1/R1b): the weather response per m2 (gamma, kWh/m2 per normal winter) is identified BETWEEN
     buildings relative to the common year effects. That removes year shocks common to all buildings, not shocks that
     scale with flat size: leaving out 2020 or 2021 moves it far beyond its CI (light bar in the figure; numbers in
     src/checks/audit_checks.py). Heating = gamma * surface. It misses any heating component common to all buildings (absorbed by the year effects), so
     it is a lower bound under proportionality to surface.
  3. External: Enedis' own thermosensitive share by IRIS (residential, from daily load curves). Mixing model across
     IRIS, weighted by number of sites: mean per home = (1 - r) m0 + r m1, r = share of homes with electric heating
     (census, given for 2018-2020, constant per IRIS). Extrapolated to r = 1: thermosensitive and total use of an
     electrically heated home -> Enedis heating share for electrically heated homes. Bootstrap over IRIS.
     Caveat: ecological inference (assumes m0, m1 do not vary with r), Enedis' DJU convention differs from mine
     (shares are compared, not kWh/DJU), all electrically heated homes vs my selected buildings.

Outputs: results/avg_robust_elasticities.csv, results/avg_robust_enedis.csv, figures/additional/v3_heating_share_check.png,
section "avg_robust" of results/results.json.
"""
import itertools
import json

import numpy as np
import pandas as pd

from src import results_io
from src.config import RAW, RESULTS, SEED
from src.plotstyle import OKABE_ITO, plt, save
from src.explain import measerr as me
from src.explain.thermo import LABELS, add_weather, fe_fit, load_panel
from src.explain.size_check import floor_area_by_year_set, prepare, single_year_out

ENEDIS_CSV = RAW / "enedis_iris_thermo" / "paris_residential_2011_2025.csv"
PRE = [2018, 2019, 2020, 2021]
MIN_DLOG_DJU = 0.05  # pairs of years with a smaller weather contrast do not identify an elasticity
N_BOOT = 500


def elasticity(d: pd.DataFrame, years: list[int], trend: bool = False) -> dict:
    s = d[d.year.isin(years)].assign(lk=lambda x: np.log(x.kwh_per_home), ldju=lambda x: np.log(x.dju),
                                     trend=lambda x: x.year - 2018)
    m = fe_fit(s, "lk", ["ldju"] + (["trend"] if trend else []), year_fe=False)
    eps = m.params["ldju"]
    # average realisation as in V2: measured heating = eps * use, vs predicted heating at that year's weather
    return {"elasticity": eps, "se": m.bse["ldju"], "heating_share": eps,
            "realisation": eps * s.kwh_per_home.sum() / s.x.sum(), "n": len(s)}


def pair_elasticity(d: pd.DataFrame, a: int, b: int) -> dict:
    w = d[d.year.isin([a, b])].pivot_table(index="key", columns="year", values="kwh_per_home").dropna()
    dl = np.log(w[b]) - np.log(w[a])
    dj = np.log(d.loc[d.year == b, "dju"].iat[0]) - np.log(d.loc[d.year == a, "dju"].iat[0])
    return {"pair": f"{a}-{b}", "n": len(w), "dlog_kwh": dl.mean(), "dlog_dju": dj, "elasticity": dl.mean() / dj,
            "se": dl.std() / np.sqrt(len(w)) / abs(dj)}


def enedis_mixing(rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    e = pd.read_csv(ENEDIS_CSV, dtype={"code_iris": str})
    rate = e.groupby("code_iris").taux_de_chauffage_electrique.mean() / 100  # census rate, 2018-2020 rows
    e = e.assign(r=e.code_iris.map(rate)).dropna(subset=["r", "part_thermosensible", "nb_sites",
                                                       "conso_moyenne_usages_thermosensibles_mwh",
                                                       "conso_moyenne_mwh"])
    e = e[e.nb_sites >= 50]  # tiny IRIS: unstable means
    rows = []
    for yr, g in e.groupby("annee"):
        def est(idx):
            s = g.iloc[idx]
            W = s.nb_sites.to_numpy()
            X = np.column_stack([np.ones(len(s)), s.r.to_numpy()])
            out = []
            for col in ("conso_moyenne_usages_thermosensibles_mwh", "conso_moyenne_mwh"):
                beta = np.linalg.lstsq(X * np.sqrt(W)[:, None], s[col].to_numpy() * np.sqrt(W), rcond=None)[0]
                out.append(beta)
            (t0, t1), (c0, c1) = out
            # heating-only variant: subtract the thermosensitive use that homes without electric heating also have
            return np.array([t0 + t1, c0 + c1, (t0 + t1) / (c0 + c1), t0, c0, t0 / c0, t1 / (c0 + c1)])
        pt = est(np.arange(len(g)))
        bs = np.array([est(rng.integers(0, len(g), len(g))) for _ in range(N_BOOT)])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        rows.append({"year": int(yr), "n_iris": len(g), "median_rate_elec": float(g.r.median()),
                     "thermo_mwh_elec_home": pt[0], "total_mwh_elec_home": pt[1], "share_elec": pt[2],
                     "share_elec_ci": [lo[2], hi[2]], "thermo_mwh_nonelec_home": pt[3],
                     "total_mwh_nonelec_home": pt[4], "share_nonelec": pt[5],
                     "share_elec_heating_only": pt[6], "share_elec_heating_only_ci": [lo[6], hi[6]],
                     "share_observed_median": float(g.part_thermosensible.median() / 100),
                     "dju_tr": float(g.dju_a_tr.median()), "dju_tn": float(g.dju_a_tn.median())})
    return pd.DataFrame(rows), e


def main() -> None:
    rng = np.random.default_rng(SEED)
    r = json.loads((RESULTS / "results.json").read_text())
    w = r["weather"]
    dju = {int(k): v for k, v in w["dju_by_year"].items()}
    ref = w["dju_normal_1991_2020"]
    d = add_weather(load_panel(), dju, ref)

    # 1. elasticity route
    rows = [{"spec": "all 4 pre-crisis years", **elasticity(d, PRE)},
            {"spec": "all 4 + trend", **elasticity(d, PRE, trend=True)}]
    for y in PRE:
        yrs = [x for x in PRE if x != y]
        rows.append({"spec": f"without {y}", **elasticity(d, yrs)})
        rows.append({"spec": f"without {y} + trend", **elasticity(d, yrs, trend=True)})
    el = pd.DataFrame(rows)
    # a linear trend with 3 years, building FE and log DJU leaves 1 df per building: not identified in practice
    el["identified"] = ~(el.spec.str.contains("trend") & el.spec.str.startswith("without"))
    pairs = [pair_elasticity(d, a, b) for a, b in itertools.combinations(PRE, 2)]
    pairs += [pair_elasticity(d, 2022, 2023), pair_elasticity(d, 2024, 2025)]
    pr = pd.DataFrame(pairs)
    pr["identified"] = pr.dlog_dju.abs() >= MIN_DLOG_DJU
    el.to_csv(RESULTS / "avg_robust_elasticities.csv", index=False)
    pd.set_option("display.width", 200)
    print(el.round(3).to_string(index=False))
    print(pr.round(3).to_string(index=False))
    print("DJU:", {y: dju[y] for y in range(2018, 2026)})

    # 2. surface route: gamma (R1b) x surface vs metered use (pre-crisis) and vs predicted heating (normal weather)
    sc = r["size_check"]
    flats, _ = me.flats(dedup=True)
    m, _ = me.building_table(flats)
    pre = d[d.year.isin(PRE)]
    use = pre.groupby("key").kwh_per_home.mean()
    b = m.join(use.rename("use"), how="inner")
    gam = sc["heat_surface_both_error"]["surface"]
    surf_rows = {}
    for lab in ["all"] + LABELS:
        s = b if lab == "all" else b[b.label == lab]
        g = gam if lab == "all" else {"coef": sc["by_label"][lab]["coef"],
                                      "ci": [sc["by_label"][lab]["ci_lo"], sc["by_label"][lab]["ci_hi"]]}
        heat = g["coef"] * s.surface.sum()
        surf_rows[lab] = {"n": len(s), "gamma": g["coef"], "heating_kwh_per_home": heat / len(s),
                          "heating_share": heat / s.use.sum(),
                          "heating_share_ci": [g["ci"][0] * s.surface.sum() / s.use.sum(),
                                               g["ci"][1] * s.surface.sum() / s.use.sum()],
                          "realisation": heat / s.heat.sum(),
                          "realisation_ci": [g["ci"][0] * s.surface.sum() / s.heat.sum(),
                                             g["ci"][1] * s.surface.sum() / s.heat.sum()]}
    print(pd.DataFrame(surf_rows).T)

    # 3. Enedis external check
    en, e = enedis_mixing(rng)
    en.to_csv(RESULTS / "avg_robust_enedis.csv", index=False)
    print(en.round(3).to_string(index=False))

    # figure only: the floor-area route with one year left out (stored by src/checks/audit_checks.py)
    pan, O4, _ = prepare(r)
    yo = floor_area_by_year_set(pan, O4, single_year_out(sorted(pan.year.unique())))
    yo_share = (yo.heat_coef * b.heat.sum() + yo.surface_coef * b.surface.sum()) / b.use.sum()
    fig(el, pr, surf_rows["all"], en, (yo_share.min(), yo_share.max()))
    loo = el[el.spec.str.startswith("without") & ~el.spec.str.contains("trend")]
    ide, pid = el[el.identified], pr[pr.identified]
    results_io.update("avg_robust", {
        "elasticity_specs": el.set_index("spec").to_dict(orient="index"),
        "elasticity_loo_range": [loo.elasticity.min(), loo.elasticity.max()],
        "elasticity_identified_range": [ide.elasticity.min(), ide.elasticity.max()],
        "realisation_identified_range": [ide.realisation.min(), ide.realisation.max()],
        "elasticity_identified_pairs_range": [pid.elasticity.min(), pid.elasticity.max()],
        "min_dlog_dju_pair": MIN_DLOG_DJU,
        "pairs": pr.set_index("pair").to_dict(orient="index"),
        "dju": {y: dju[y] for y in range(2018, 2026)},
        "surface_route": surf_rows,
        "enedis": en.set_index("year").to_dict(orient="index"),
        "enedis_share_elec_pre_crisis_range": [en[en.year.isin(PRE)].share_elec.min(),
                                               en[en.year.isin(PRE)].share_elec.max()],
        "enedis_share_elec_all_years_range": [en.share_elec.min(), en.share_elec.max()],
        "enedis_share_heating_only_pre_crisis_range": [en[en.year.isin(PRE)].share_elec_heating_only.min(),
                                                       en[en.year.isin(PRE)].share_elec_heating_only.max()],
        "enedis_share_nonelec_pre_crisis_range": [en[en.year.isin(PRE)].share_nonelec.min(),
                                                  en[en.year.isin(PRE)].share_nonelec.max()],
        "enedis_n_iris": int(e.code_iris.nunique()),
    })


def fig(el, pr, surf, en, year_out) -> None:
    """year_out: (min, max) of the floor-area route's heating share when one single year is left out."""
    f, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw={"width_ratios": [1, 1.2]})
    # left: elasticity from each pair of years with a real weather contrast (what drives the 4-year estimate)
    p = pr[pr.identified].reset_index(drop=True)
    for i, row in p.iterrows():
        a1.errorbar(i, row.elasticity, yerr=1.96 * row.se, fmt="o", color=OKABE_ITO["blue"], ms=3.5, lw=1, capsize=0)
        a1.annotate(f"ΔDJU {np.expm1(row.dlog_dju):+.0%}", (i, row.elasticity + 1.96 * row.se), fontsize=5.5,
                    ha="center", va="bottom", textcoords="offset points", xytext=(0, 1))
    a1.set_xticks(range(len(p)), [x.replace("-", "–") for x in p.pair], fontsize=6.5)
    allr = el[el.spec == "all 4 pre-crisis years"].iloc[0]
    a1.axhline(allr.elasticity, color=OKABE_ITO["blue"], lw=0.8, ls="--")
    a1.text(3.0, allr.elasticity + 0.01, f"all 4 years: {allr.elasticity:.2f}", fontsize=6, color=OKABE_ITO["blue"],
            ha="center")
    a1.axhline(0, color="black", lw=0.5)
    a1.set_ylim(0, 0.62)
    a1.set_ylabel("Weather elasticity of metered use\n(= heating share if heating ∝ DJU)")
    a1.set_xlabel(f"Pair of pre-crisis years (|ΔDJU| ≥ {np.expm1(MIN_DLOG_DJU):.0%})")
    a1.set_title("Which years drive the elasticity", loc="left")
    # right: heating share of metered electricity, three routes
    ide = el[el.identified]
    a2.plot([0, 0], [ide.heating_share.min(), ide.heating_share.max()], color=OKABE_ITO["blue"], lw=7, alpha=0.45,
            solid_capstyle="butt")
    a2.plot([1.45, 1.45], year_out, color=OKABE_ITO["vermillion"], lw=7, alpha=0.35, solid_capstyle="butt")
    a2.plot(1.15, surf["heating_share"], "o", color=OKABE_ITO["vermillion"], ms=4)
    a2.plot([1.15, 1.15], surf["heating_share_ci"], color=OKABE_ITO["vermillion"], lw=1.4)
    x0 = 2.7
    for j, row in en.reset_index(drop=True).iterrows():
        c = OKABE_ITO["green"] if row.year in PRE else OKABE_ITO["grey"]
        x = x0 + j * 0.3
        a2.plot(x, row.share_elec, "s", color=c, ms=3)
        a2.plot(x, row.share_elec_heating_only, "s", mfc="white", mec=c, ms=3)
    a2.set_xticks([0, 1.3, x0 + 0.3 * (len(en) - 1) / 2],
                  ["This study:\nelasticity\n(range)", "This study:\nfloor area\n(line: CI; bar:\n1 year left out)",
                   f"Enedis load curves, electrically\nheated homes {en.year.min()}–{en.year.max()}\n"
                   "(open: minus non-heating part)"], fontsize=6)
    a2.axhline(0.66, color="black", lw=0.8, ls=":")
    a2.axhline(0, color="black", lw=0.5)
    a2.text(-0.4, 0.67, "DPE: heating = 66% of its five uses (no appliances)", fontsize=6, va="bottom")
    a2.set_ylim(-0.1, 0.8)
    a2.set_xlim(-0.6, x0 + 0.3 * len(en))
    a2.set_ylabel("Heating share of metered electricity")
    a2.set_title("Three routes (Enedis: green = pre-crisis)", loc="left")
    f.tight_layout()
    save(f, "v3_heating_share_check")


if __name__ == "__main__":
    main()
