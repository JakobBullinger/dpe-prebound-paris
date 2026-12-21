"""V0: multi-year Enedis panel (2018-2025) for the 2024 main-sample buildings.

The 2024 join key (arrondissement + house number + normalised street) is rebuilt for every year with the same code
(src.v2.panel.load_enedis, the same steps as src.join.load_enedis). Per year we report the share of main-sample buildings found and the share with a stable number of
homes (within +-10 % of 2024). A building-year is valid if its number of homes is within +-10 % of the building's
median over the years it appears; a building enters the panel if it has >= MIN_VALID_YEARS valid years.

Outputs: data/processed/panel.parquet (key x year, all years, with the `valid` flag and `in_panel`),
results/panel_join_by_year.csv, section "panel" of results/results.json.
"""
import numpy as np
import pandas as pd

from src import results_io
from src.config import PROCESSED, RAW, RESULTS
from src.join import house_number, norm
from src.v2.config import ENEDIS_YEARS

def load_enedis(year: int) -> pd.DataFrame:
    """Enedis addresses of one year with the v0 join key (same steps as src.join.load_enedis, for any year)."""
    e = pd.read_parquet(RAW / f"enedis75_{year}.parquet")
    e = e[e.segment_de_client.fillna("RESIDENTIEL").str.upper().str.startswith("RESIDENTIEL")].copy()
    e["insee"] = e.code_iris.astype(str).str[:5]
    rep = e.indice_de_repetition.fillna("").astype(str).str.upper().str.strip()
    num = house_number(e.numero_de_voie.astype(str).str.strip() + rep)
    e["key"] = (e.insee + "|" + num + "|"
                + (e.type_de_voie.fillna("") + " " + e.libelle_de_voie.fillna("")).map(norm))
    return e.rename(columns={"nombre_de_logements": "n_homes",
                             "consommation_annuelle_totale_de_ladresse_mwh": "mwh_total",
                             "consommation_annuelle_moyenne_par_site_de_ladresse_mwh": "mwh_per_home"})


HOMES_TOL = 0.10
MIN_VALID_YEARS = 6


def main() -> None:
    from src.join import load_enedis as load_enedis_v0  # guard: v2 keys must equal v0 keys for the v0 year
    assert load_enedis(2024).key.equals(load_enedis_v0().key), "v2 join key differs from v0"
    b = pd.read_parquet(PROCESSED / "buildings.parquet")[["key", "n_homes", "code_iris"]]
    rows, by_year = [], []
    for y in ENEDIS_YEARS:
        e = load_enedis(y)
        n_addr, n_homes_all = len(e), int(e.n_homes.sum())
        dup = int(e.key.duplicated(keep=False).sum())
        e = e.drop_duplicates("key", keep=False).set_index("key")
        m = b.join(e[["n_homes", "mwh_per_home", "mwh_total", "code_iris"]].add_suffix("_y"), on="key")
        found = m.n_homes_y.notna()
        ratio = m.n_homes_y / m.n_homes
        by_year.append({"year": y, "enedis_addresses": n_addr, "enedis_homes": n_homes_all, "ambiguous_keys": dup,
                        "share_found": found.mean(), "share_homes_within_10pct_of_2024": (found & (ratio - 1).abs()
                                                                                         .le(HOMES_TOL)).mean(),
                        "share_homes_more_than_10pct_lower": (ratio < 1 - HOMES_TOL).mean(),
                        "share_same_iris": (m.code_iris == m.code_iris_y)[found].mean(),
                        "median_mwh_per_home_found": m.mwh_per_home_y[found].median()})
        rows.append(m[found].assign(year=y)[["key", "year", "n_homes_y", "mwh_per_home_y", "mwh_total_y"]]
                    .rename(columns={"n_homes_y": "n_homes", "mwh_per_home_y": "mwh_per_home", "mwh_total_y": "mwh_total"}))
    p = pd.concat(rows, ignore_index=True)
    med = p.groupby("key").n_homes.transform("median")
    p["valid"] = (p.n_homes / med - 1).abs() <= HOMES_TOL
    n_valid = p[p.valid].groupby("key").size()
    p["in_panel"] = p.key.map(n_valid).fillna(0).ge(MIN_VALID_YEARS)
    p["kwh_per_home"] = p.mwh_per_home * 1000
    p.to_parquet(PROCESSED / "panel.parquet", index=False)

    # 2022-23: Enedis published fewer homes. Does the per-home average of the affected buildings move differently?
    w = p.pivot_table(index="key", columns="year", values=["kwh_per_home", "n_homes"])
    dropped_check = {}
    for y in (2022, 2023):
        drop = w["n_homes"][y] / w["n_homes"][2021] < 1 - HOMES_TOL
        dl = np.log(w["kwh_per_home"][y] / w["kwh_per_home"][2021])
        dt = np.log(w["kwh_per_home"][y] * w["n_homes"][y] / (w["kwh_per_home"][2021] * w["n_homes"][2021]))
        dropped_check[y] = {"n_dropped": int(drop.sum()), "dlog_per_home_dropped": dl[drop].median(),
                            "dlog_per_home_others": dl[~drop & dl.notna()].median(),
                            "dlog_total_dropped": dt[drop].median(), "dlog_total_others": dt[~drop & dt.notna()].median()}

    t = pd.DataFrame(by_year)
    t.to_csv(RESULTS / "panel_join_by_year.csv", index=False)
    pan = p[p.in_panel & p.valid]
    valid_by_year = p[p.in_panel].groupby("year").valid.mean()
    results_io.update("panel", {
        "years": ENEDIS_YEARS, "homes_tolerance": HOMES_TOL, "min_valid_years": MIN_VALID_YEARS,
        "n_main_sample": len(b),
        "by_year": t.set_index("year").to_dict(orient="index"),
        "n_buildings_panel": int(pan.key.nunique()),
        "share_main_sample_in_panel": pan.key.nunique() / len(b),
        "n_building_years_panel": len(pan),
        "years_per_building_median": pan.groupby("key").size().median(),
        "share_buildings_all_8_years": (pan.groupby("key").size() == len(ENEDIS_YEARS)).mean(),
        "share_valid_by_year_in_panel": valid_by_year.to_dict(),
        "median_kwh_per_home_by_year_panel": pan.groupby("year").kwh_per_home.median().to_dict(),
        "dropped_homes_check_vs_2021": dropped_check,
    })
    pd.set_option("display.width", 200)
    print(t.round(3).to_string(index=False))
    print(f"panel: {pan.key.nunique():,} buildings, {len(pan):,} building-years")
    print(valid_by_year.round(3).to_dict())
    print(pan.groupby("year").kwh_per_home.median().round(0).to_dict())


if __name__ == "__main__":
    main()
