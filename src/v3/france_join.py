"""V7 step 2: join, building table and 2018-2025 panel for all departments with Enedis data (Paris rules unchanged).

Per department, exactly the steps of src/join.py (key, aggregation, building filter) and src/v2/panel.py (valid years,
panel rule), on the national files of src/v3/france_download.py. The helper functions are imported, not copied.

Match quality. Enedis lists addresses with >= 10 homes only, so outside Paris many flats cannot match by construction.
The raw match rate of electric flat DPEs (Paris 80.5 %) therefore mixes address quality with building size. Two extra
rates separate them: the match rate among flats whose DPE reports >= 10 flats in the building, and the share of Enedis
addresses with at least one flat DPE.

Outputs: data/processed/france/<dept>/{buildings,dpe_elec_matched,panel}.parquet (same names as Paris, so that the Paris
loaders read them), results/france_join_by_department.csv
"""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from src.config import PROCESSED, RAW, RESULTS
from src.join import (COVERAGE_OK, ELEC, MIN_ELEC_DPE, MIN_ELEC_SHARE, MIN_INDIV_ECS, aggregate, house_number, norm)
from src.v2.config import ENEDIS_YEARS
from src.v2.panel import HOMES_TOL, MIN_VALID_YEARS

SRC = RAW / "france"
OUT = PROCESSED / "france"
MIN_HOMES = 10  # Enedis publishes addresses with at least 10 homes
# Climate zones by department (RE2020 / DPE zoning)
H1 = ("01 02 03 05 08 10 14 15 19 21 23 25 27 28 38 39 42 43 45 51 52 54 55 57 58 59 60 61 62 63 67 68 69 70 71 73 74 "
      "75 76 77 78 80 87 88 89 90 91 92 93 94 95").split()
H3 = "06 11 13 30 34 66 83".split()


def zone(dep: str) -> str:
    return "H1" if dep in H1 else "H3" if dep in H3 else "H2"


def norm_col(s: pd.Series) -> pd.Series:
    u = pd.Series(s.unique())
    return s.map(dict(zip(u, u.map(norm))))


def load_enedis(year: int) -> pd.DataFrame:
    """National version of src.v2.panel.load_enedis (same key)."""
    e = pd.read_parquet(SRC / "enedis" / f"enedis_{year}.parquet")
    e["insee"] = e.code_iris.astype(str).str[:5]
    rep = e.indice_de_repetition.fillna("").astype(str).str.upper().str.strip()
    num = house_number(e.numero_de_voie.astype(str).str.strip() + rep)
    e["key"] = e.insee + "|" + num + "|" + norm_col(e.type_de_voie.fillna("") + " " + e.libelle_de_voie.fillna(""))
    return e.rename(columns={"nombre_de_logements": "n_homes", "consommation_annuelle_totale_de_ladresse_mwh": "mwh_total",
                             "consommation_annuelle_moyenne_par_site_de_ladresse_mwh": "mwh_per_home"})


def load_dpe(dep: str) -> pd.DataFrame:
    """National version of src.join.load_dpe."""
    d = pd.read_parquet(SRC / "dpe" / f"code_departement={dep}" / "part-0.parquet")
    d = d[d.type_batiment == "appartement"]
    replaced = set(d.numero_dpe_remplace.dropna().astype(str))
    d = d[~d.numero_dpe.astype(str).isin(replaced)].copy()
    ok = d.numero_voie_ban.notna() & d.nom_rue_ban.notna()
    d["key"] = (d.code_insee_ban.astype(str) + "|" + house_number(d.numero_voie_ban) + "|" + norm_col(d.nom_rue_ban)).where(ok)
    d["is_elec"] = d.type_energie_principale_chauffage == ELEC
    return d


def department(args) -> dict:
    dep, years = args
    e = years[2024]
    n_addr = len(e)
    n_ambiguous = int(e.key.duplicated(keep=False).sum())
    e = e.drop_duplicates("key", keep=False)
    d = load_dpe(dep)
    elec = d[d.is_elec]
    matched = elec[elec.key.isin(e.key)]
    big = elec[elec.nombre_appartement >= MIN_HOMES]
    row = {"dep": dep, "zone": zone(dep), "zone_dpe_mode": d.zone_climatique.str[:2].mode().iat[0],
           "enedis_addresses": n_addr, "ambiguous": n_ambiguous, "dpe_flats": len(d), "dpe_elec": len(elec),
           "matched_elec": len(matched), "match_rate": len(matched) / len(elec),
           "n_elec_in_10plus": len(big), "match_rate_10plus": big.key.isin(e.key).mean(),
           "enedis_share_with_dpe": e.key.isin(d.key).mean()}

    g = aggregate(matched).join(d.groupby("key").size().rename("n_dpe_all"))
    g["elec_share"] = g.n_dpe_elec / g.n_dpe_all
    g = g.join(e.set_index("key")[["insee", "code_iris", "n_homes", "mwh_total", "mwh_per_home"]])
    g["coverage"] = g.n_dpe_all / g.n_homes
    b = g[(g.n_dpe_elec >= MIN_ELEC_DPE) & (g.share_indiv >= MIN_INDIV_ECS) & (g.share_ecs_elec >= MIN_INDIV_ECS)
          & (g.elec_share >= MIN_ELEC_SHARE)].copy()
    b["meas_kwh"] = b.mwh_per_home * 1000
    b["ratio"] = b.meas_kwh / b.pred_kwh
    b["coverage_ok"] = b.coverage.between(*COVERAGE_OK)
    b["arrondissement"] = b.insee  # commune; column expected by thermo.load_panel
    out = OUT / dep
    out.mkdir(parents=True, exist_ok=True)
    b = b.reset_index()
    b.to_parquet(out / "buildings.parquet", index=False)
    matched[matched.key.isin(b.key)].to_parquet(out / "dpe_elec_matched.parquet", index=False)

    rows = []
    for y in ENEDIS_YEARS:
        ey = years[y].drop_duplicates("key", keep=False)
        rows.append(ey[ey.key.isin(b.key)][["key", "n_homes", "mwh_per_home"]].assign(year=y))
    p = pd.concat(rows, ignore_index=True)
    p["valid"] = (p.n_homes / p.groupby("key").n_homes.transform("median") - 1).abs() <= HOMES_TOL
    p["in_panel"] = p.key.map(p[p.valid].groupby("key").size()).fillna(0).ge(MIN_VALID_YEARS)
    p["kwh_per_home"] = p.mwh_per_home * 1000
    p.to_parquet(out / "panel.parquet", index=False)
    row |= {"n_buildings": len(b), "n_panel": p[p.in_panel].key.nunique(),
            "share_coverage_gt_1p5": (b.coverage > COVERAGE_OK[1]).mean() if len(b) else float("nan"),
            "found_2018": b.key.isin(years[2018].key).mean() if len(b) else float("nan")}
    return row


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    by_dep: dict[str, dict] = {}
    for y in ENEDIS_YEARS:
        e = load_enedis(y)
        for dep, x in e.groupby(e.insee.str[:2]):
            by_dep.setdefault(dep, {})[y] = x
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(department, sorted(by_dep.items())))
    t = pd.DataFrame(rows)
    assert (t.zone == t.zone_dpe_mode).all(), t[t.zone != t.zone_dpe_mode][["dep", "zone", "zone_dpe_mode"]]
    t.to_csv(RESULTS / "france_join_by_department.csv", index=False)
    pd.set_option("display.width", 220)
    print(t.drop(columns="zone_dpe_mode").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
