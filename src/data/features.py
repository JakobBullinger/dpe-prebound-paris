"""Building-level features for T5, aggregated from the flat DPEs of each building in the main sample.

Raw building features only: no DPE consumption output (conso_*, labels) enters, so model (b) learns from what a
diagnostician observes, not from the 3CL calculation. Location (arrondissement, Lambert-93 x/y) is kept separate
for model (c). Output: data/processed/features.parquet (one row per building, keyed like buildings.parquet).
"""
import numpy as np
import pandas as pd

from src.config import PROCESSED

QUALITY = {"insuffisante": 0, "moyenne": 1, "bonne": 2, "très bonne": 3}
INERTIA = {"Légère": 0, "Moyenne": 1, "Lourde": 2, "Très lourde": 3}
PERIODS = ["avant 1948", "1948-1974", "1975-1977", "1978-1982", "1983-1988", "1989-2000", "2001-2005",
           "2006-2012", "2013-2021", "après 2021"]
INSULATION = {"qualite_isolation_enveloppe": "ins_envelope", "qualite_isolation_murs": "ins_walls",
              "qualite_isolation_menuiseries": "ins_windows", "qualite_isolation_plancher_bas": "ins_floor",
              "qualite_isolation_plancher_haut_comble_perdu": "ins_roof"}
# heating generator families (substring match on type_generateur_n1_installation_n1, case-insensitive)
GENERATORS = {"gen_convector": "convecteur", "gen_radiator": "^radiateur électrique nfc", "gen_storage": "accumulation",
              "gen_radiant_panel": "panneau rayonnant", "gen_heat_pump": "pac ", "gen_underfloor": "plancher ou plafond"}

BUILDING_FEATURES = ["surface_m2", "log_n_homes", "period_ord", "share_pre1948", *INSULATION.values(), "ubat",
                     "inertia", "share_vent_post2012", "ceiling_height", *GENERATORS.keys()]
LOCATION_FEATURES = ["arrondissement", "x_l93", "y_l93"]


def build() -> pd.DataFrame:
    d = pd.read_parquet(PROCESSED / "dpe_elec_matched.parquet")
    b = pd.read_parquet(PROCESSED / "buildings.parquet")
    f = pd.DataFrame(index=d.key.unique())
    g = d.groupby("key")
    f["period_ord"] = g.periode_construction.agg(
        lambda s: np.median([PERIODS.index(p) for p in s.dropna() if p in PERIODS]) if s.notna().any() else np.nan)
    f["share_pre1948"] = g.periode_construction.agg(lambda s: (s == "avant 1948").mean())
    for col, name in INSULATION.items():
        f[name] = d[col].map(QUALITY).groupby(d.key).mean()
    f["ubat"] = g.ubat_w_par_m2_k.median()
    f["inertia"] = d.classe_inertie_batiment.map(INERTIA).groupby(d.key).mean()
    f["share_vent_post2012"] = g.ventilation_posterieure_2012.mean()
    # ceiling height: values outside 2-5 m are data-entry errors (0.3 m, 274 m)
    f["ceiling_height"] = d.hauteur_sous_plafond.where(d.hauteur_sous_plafond.between(2, 5)).groupby(d.key).median()
    gen = d.type_generateur_n1_installation_n1.fillna("").str.lower()
    for name, pat in GENERATORS.items():
        f[name] = gen.str.contains(pat, regex=True).groupby(d.key).mean()
    f = f.rename_axis("key").reset_index()
    out = b[["key", "surface_m2", "n_homes", "arrondissement", "x_l93", "y_l93", "code_iris", "pred_kwh",
             "meas_kwh", "ratio", "label"]].merge(f, on="key", how="left")
    out["log_n_homes"] = np.log(out.n_homes)
    return out


def main() -> None:
    f = build()
    f.to_parquet(PROCESSED / "features.parquet", index=False)
    print(f"{len(f):,} buildings, {len(BUILDING_FEATURES)} building + {len(LOCATION_FEATURES)} location features")
    print(f[BUILDING_FEATURES].describe().T[["count", "mean", "min", "max"]].round(2).to_string())


if __name__ == "__main__":
    main()
