"""S (v3): per-building table for the Streamlit app "check a building" (app/streamlit_app.py).

The app does no modelling at startup; everything it shows per building is computed here, deterministically, from
outputs the pipeline already has.

1. Peer group ("similar buildings"): same DPE label x construction period group x flat-size band (median flat surface).
   If that cell has fewer than MIN_PEERS buildings, fall back to label x size band, then to label alone. Peer
   statistics are Paris-wide (location adds nothing to the prediction, T5) and include the building itself.
   Per group: median and quartiles of metered kWh/home (Enedis 2024), median DPE-predicted kWh/home, median ratio.
2. Estimated realisation of the DPE's predicted heating, from the R1b headline: real heating ~ gamma kWh/m2 per
   normal winter in every label (gamma = surface coefficient of R1b's "heat + surface x DJU, both with error"; its
   heat coefficient is -0.00, so given size the DPE intensity adds nothing). For building b:
       realisation_b = gamma / i_b,   i_b = mean over the building's flat DPEs of predicted heating per m2.
   Uncertainty (log-scale delta method, 95%): Var(log r) = (se_gamma / gamma)^2 + (se_i / i)^2, where se_i is the
   sampling error of the flats' mean with the finite-population correction (1 - n/N) as in V6; flats are
   deduplicated and clipped exactly as in src/explain/measerr.flats. Buildings with one remaining flat get their
   label's median within-building SD. This is the realisation for a *typical* building of this size and predicted
   intensity: individual buildings' weather responses scatter around gamma (H: signal SD ~32 kWh/m2), and nothing
   observed predicts which way, so the app states that next to the interval.
3. Map coordinates: Lambert-93 -> WGS84 (pyproj). Panel: kWh/home per year 2018-2025 (valid years only).
4. Context: the building's percentile of metered/predicted within its peer group (mid-rank, ties averaged), and per
   peer group the median kWh/home of each year (valid years only), for the app's 2018-2025 chart.

Outputs: data/processed/app_buildings.parquet (the only data file the app reads, besides results/), results/
app_peer_groups.csv, section "app" of results.json. The parquet is whitelisted in .gitignore so that a deployed
app has its data (DECISIONS.md, S).
"""
import numpy as np
import pandas as pd
from pyproj import Transformer

from src import results_io
from src.config import PROCESSED, RESULTS
from src.explain import measerr as me

MIN_PEERS = 30
SIZE_EDGES = [0, 22, 27, 34, 45, np.inf]  # ~ quintiles of the building median flat surface, rounded
SIZE_BANDS = ["under 22 m²", "22–27 m²", "27–34 m²", "34–45 m²", "45 m² and more"]
PERIOD_GROUPS = {"avant 1948": "before 1948", "1948-1974": "1948–1974", "1975-1977": "1975–1988",
                 "1978-1982": "1975–1988", "1983-1988": "1975–1988", "1989-2000": "1989–2005",
                 "2001-2005": "1989–2005", "2006-2012": "2006 and later", "2013-2021": "2006 and later",
                 "après 2021": "2006 and later"}
LABEL_GROUPS = {"A": "A–B", "B": "A–B"}  # A and B have 6 and 57 buildings
YEARS = range(2018, 2026)
Z = 1.959964


def heat_intensity() -> pd.DataFrame:
    """Per building: mean predicted heating per m2 over its flat DPEs, and the FPC standard error of that mean."""
    flats, _ = me.flats()
    flats = flats.assign(i=flats.heat / flats.surface)
    g = flats.groupby("key", sort=True).i
    out = pd.DataFrame({"heat_int": g.mean(), "heat_int_sd": g.std(ddof=1), "n_flats": g.size(),
                        "surface_flats": flats.groupby("key", sort=True).surface.mean()})
    return out


LEVELS = [("label × period × size", ["label_group", "period_group", "size_band"]),
          ("label × size", ["label_group", "size_band"]),
          ("label", ["label_group"])]


def peer_groups(b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    levels = LEVELS
    tables, assigned = [], pd.Series(pd.NA, index=b.index, dtype="object")
    level_of = pd.Series(pd.NA, index=b.index, dtype="object")
    for name, cols in levels:
        grp = b.groupby(cols, observed=True, sort=True)
        t = grp.agg(n=("key", "size"), meas_median=("meas_kwh", "median"),
                    meas_q25=("meas_kwh", lambda s: s.quantile(0.25)),
                    meas_q75=("meas_kwh", lambda s: s.quantile(0.75)),
                    pred_median=("pred_kwh", "median"), ratio_median=("ratio", "median"),
                    heat_int_median=("heat_int", "median"), surface_median=("surface_m2", "median")).reset_index()
        t = t.join(grp[[f"kwh_{y}" for y in YEARS]].median().reset_index(drop=True))
        t["level"] = name
        t["group_id"] = t[cols].astype(str).agg(" | ".join, axis=1)
        tables.append(t)
        gid = b[cols].astype(str).agg(" | ".join, axis=1)
        n = gid.map(t.set_index("group_id").n)
        take = level_of.isna() & (n >= MIN_PEERS) if name != "label" else level_of.isna()
        assigned[take], level_of[take] = gid[take], name
    groups = pd.concat(tables, ignore_index=True)
    cols = ["level", "group_id", "label_group", "period_group", "size_band", "n", "meas_median", "meas_q25",
            "meas_q75", "pred_median", "ratio_median", "heat_int_median", "surface_median",
            *[f"kwh_{y}" for y in YEARS]]
    return groups[cols], pd.DataFrame({"peer_level": level_of, "peer_group": assigned})


def main() -> None:
    r = results_io.load()
    gam = r["size_check"]["heat_surface_both_error"]["surface"]
    g, g_se = gam["coef"], gam["se_boot"]
    h_sd = r["hetero"]["target"]["signal_sd"]

    b = pd.read_parquet(PROCESSED / "buildings.parquet").sort_values("key").reset_index(drop=True)
    b = b.join(heat_intensity(), on="key")
    b["label_group"] = b.label.replace(LABEL_GROUPS)
    b["period_group"] = b.period.map(PERIOD_GROUPS)
    assert b.period_group.notna().all(), set(b.period[b.period_group.isna()])
    b["size_band"] = pd.cut(b.surface_m2, SIZE_EDGES, right=False, labels=SIZE_BANDS).astype(str)

    # sampling error of the building's mean predicted heating intensity (FPC as in V6)
    sd_fill = b.groupby("label_group").heat_int_sd.transform("median")
    n_single = int((b.heat_int_sd.isna() & b.heat_int.notna()).sum())
    sd = b.heat_int_sd.fillna(sd_fill)
    fpc = np.clip(1 - b.n_flats / b.n_homes, 0, 1)
    b["heat_int_se"] = sd * np.sqrt(fpc / b.n_flats)
    b["realisation"] = g / b.heat_int
    se_log = np.sqrt((g_se / g) ** 2 + (b.heat_int_se / b.heat_int) ** 2)
    b["realisation_lo"] = b.realisation * np.exp(-Z * se_log)
    b["realisation_hi"] = b.realisation * np.exp(Z * se_log)
    b["pred_heat_home"] = b.heat_int * b.surface_flats
    b["real_heat_home"] = g * b.surface_flats

    p = pd.read_parquet(PROCESSED / "panel.parquet")
    b["in_panel"] = b.key.isin(p.loc[p.in_panel, "key"])
    p = p[p.valid].pivot(index="key", columns="year", values="kwh_per_home")
    p.columns = [f"kwh_{y}" for y in p.columns]
    b = b.join(p.reindex(columns=[f"kwh_{y}" for y in YEARS]), on="key")

    groups, peers = peer_groups(b)
    b = b.join(peers)
    # percentile against all members of the building's peer group (the same set as the peer medians)
    b["peer_ratio_pct"] = np.nan
    for level, cols in LEVELS:
        pct = b.groupby(cols, observed=True).ratio.rank(method="average", pct=True)
        take = b.peer_level == level
        b.loc[take, "peer_ratio_pct"] = pct[take]
    gi = groups.set_index("group_id")
    for c in ["n", "meas_median", "meas_q25", "meas_q75", "pred_median", "ratio_median"]:
        b[f"peer_{c}"] = b.peer_group.map(gi[c])
    groups["realisation"] = g / groups.heat_int_median
    groups["realisation_lo"] = gam["ci"][0] / groups.heat_int_median
    groups["realisation_hi"] = gam["ci"][1] / groups.heat_int_median

    lon, lat = Transformer.from_crs("EPSG:2154", "EPSG:4326", always_xy=True).transform(b.x_l93, b.y_l93)
    b["lon"], b["lat"] = np.round(lon, 6), np.round(lat, 6)

    keep = ["key", "adresse", "arrondissement", "nom_iris", "code_iris", "lat", "lon", "label", "label_group",
            "period", "period_group", "size_band", "surface_m2", "n_homes", "n_dpe_elec", "n_flats", "coverage",
            "coverage_ok", "pred_kwh", "meas_kwh", "ratio", "heat_int", "heat_int_se", "pred_heat_home",
            "real_heat_home", "realisation", "realisation_lo", "realisation_hi", "peer_level", "peer_group",
            "peer_n", "peer_meas_median", "peer_meas_q25", "peer_meas_q75", "peer_pred_median",
            "peer_ratio_median", "peer_ratio_pct", *[f"kwh_{y}" for y in YEARS], "in_panel"]
    out = b[keep]
    num = out.select_dtypes("float").columns
    out = out.assign(**{c: out[c].round(6) for c in num})
    out.to_parquet(PROCESSED / "app_buildings.parquet", index=False)
    groups.round(6).to_csv(RESULTS / "app_peer_groups.csv", index=False)

    results_io.update("app", {
        "n_buildings": len(out),
        "n_without_heat_intensity": int(out.heat_int.isna().sum()),
        "n_single_flat_sd_filled": n_single,
        "gamma_kwh_m2": g, "gamma_se": g_se, "gamma_ci": gam["ci"], "hetero_signal_sd": h_sd,
        "min_peers": MIN_PEERS, "size_edges_m2": SIZE_EDGES[1:-1],
        "peer_level_counts": out.peer_level.value_counts().sort_index().to_dict(),
        "realisation_median": float(out.realisation.median()),
        "realisation_median_by_label": out.groupby("label_group").realisation.median().to_dict(),
        "share_realisation_ci_above_1": float((out.realisation_lo > 1).mean()),
    })
    print(f"app_buildings: {len(out)} buildings; peer levels {out.peer_level.value_counts().to_dict()}; "
          f"median realisation {out.realisation.median():.2f}")


if __name__ == "__main__":
    main()
