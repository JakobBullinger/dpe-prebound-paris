"""T1: join Paris flat DPEs to Enedis 2024 addresses and build the building table.

Join key (from feasibility/join.py, tag dev-history): arrondissement INSEE code + house number with repetition index (bis/ter)
+ normalised "street type + street name". Enedis has no BAN id or coordinates, so the join is on address text.

Building filter (from feasibility/join2.py, tag dev-history), applied to Enedis addresses:
  - >= 3 electrically heated flat DPEs at the address,
  - >= 80 % of those have individual heating and electric hot water,
  - >= 90 % of all flat DPEs at the address (any energy) are electrically heated.

Outputs
  data/processed/dpe_elec_matched.parquet  flat-level electric DPEs in the main sample (for later features)
  data/processed/buildings.parquet         one row per building of the main sample
  results/join_funnel.csv, results/selection_bias.csv, section "join" of results/results.json
"""
import re
import unicodedata

import numpy as np
import pandas as pd

from src import results_io
from src.config import ENEDIS_YEAR, PROCESSED, RAW, RESULTS

MIN_ELEC_DPE = 3
MIN_INDIV_ECS = 0.8
MIN_ELEC_SHARE = 0.9
COVERAGE_OK = (0.3, 1.5)  # robustness subset: enough DPEs, and not more DPEs than homes (address mismatch / repeats)
LABELS = list("ABCDEFG")
ELEC = "Électricité"


def norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().upper()
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    s = re.sub(r"\bBD\b", "BOULEVARD", s)
    return re.sub(r"\s+", " ", s).strip()


def house_number(s: pd.Series) -> pd.Series:
    """Canonical house number: digits + one-letter repetition index (BIS->B, TER->T, QUATER->Q).
    Enedis stores B/T/Q in a separate column; the DPE BAN number carries it as '76B' (rarely '76BIS')."""
    s = s.astype(str).str.replace(r"\.0$", "", regex=True).str.upper().str.replace(" ", "", regex=False)
    return s.str.replace(r"(\d+)(BIS|TER|QUATER)$", lambda m: m.group(1) + m.group(2)[0], regex=True)


def load_enedis() -> pd.DataFrame:
    e = pd.read_parquet(RAW / f"enedis75_{ENEDIS_YEAR}.parquet")
    e = e[e.segment_de_client.fillna("RESIDENTIEL").str.upper().str.startswith("RESIDENTIEL")].copy()
    e["insee"] = e.code_iris.astype(str).str[:5]
    rep = e.indice_de_repetition.fillna("").astype(str).str.upper().str.strip()
    num = house_number(e.numero_de_voie.astype(str).str.strip() + rep)
    e["key"] = (e.insee + "|" + num + "|"
                + (e.type_de_voie.fillna("") + " " + e.libelle_de_voie.fillna("")).map(norm))
    e = e.rename(columns={"nombre_de_logements": "n_homes",
                          "consommation_annuelle_totale_de_ladresse_mwh": "mwh_total",
                          "consommation_annuelle_moyenne_par_site_de_ladresse_mwh": "mwh_per_home"})
    return e


def load_dpe() -> tuple[pd.DataFrame, dict]:
    d = pd.read_parquet(RAW / "dpe75_flats.parquet")
    info = {"dpe_flats_downloaded": len(d)}
    d = d[d.type_batiment == "appartement"]
    # A DPE that was replaced by a later one describes the same flat twice: keep only the newest.
    replaced = set(d.numero_dpe_remplace.dropna().astype(str))
    d = d[~d.numero_dpe.astype(str).isin(replaced)].copy()
    info["dpe_flats_after_dropping_replaced"] = len(d)
    ok = d.numero_voie_ban.notna() & d.nom_rue_ban.notna()  # no house number or street -> cannot match
    info["dpe_flats_without_ban_number_or_street"] = int((~ok).sum())
    d["key"] = (d.code_insee_ban.astype(str) + "|" + house_number(d.numero_voie_ban) + "|"
                + d.nom_rue_ban.map(norm)).where(ok)
    d["is_elec"] = d.type_energie_principale_chauffage == ELEC
    return d, info


def mode_or_nan(s: pd.Series):
    m = s.dropna().mode()
    return m.iat[0] if len(m) else np.nan


def aggregate(m: pd.DataFrame) -> pd.DataFrame:
    """One row per Enedis address from its electric flat DPEs."""
    lab = m.etiquette_dpe.map({k: i for i, k in enumerate(LABELS)})
    m = m.assign(label_num=lab)
    g = m.groupby("key").agg(
        n_dpe_elec=("numero_dpe", "size"),
        pred_kwh=("conso_5_usages_ef", "median"),
        pred_kwh_m2=("conso_5_usages_par_m2_ef", "median"),
        pred_ep_m2=("conso_5_usages_par_m2_ep", "median"),
        pred_heat_kwh=("conso_chauffage_ef", "median"),
        pred_ecs_kwh=("conso_ecs_ef", "median"),
        surface_m2=("surface_habitable_logement", "median"),
        label=("etiquette_dpe", mode_or_nan),
        label_median_num=("label_num", "median"),
        period=("periode_construction", mode_or_nan),
        share_indiv=("type_installation_chauffage", lambda s: (s == "individuel").mean()),
        share_ecs_elec=("type_energie_principale_ecs", lambda s: (s == ELEC).mean()),
        x_l93=("coordonnee_cartographique_x_ban", "median"),
        y_l93=("coordonnee_cartographique_y_ban", "median"),
    )
    return g


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    e = load_enedis()
    d, info = load_dpe()
    n_enedis = len(e)
    dup = int(e.key.duplicated(keep=False).sum())
    e = e.drop_duplicates("key", keep=False)  # ambiguous addresses cannot be matched reliably

    elec = d[d.is_elec]
    all_counts = d.groupby("key").size().rename("n_dpe_all")
    matched = elec[elec.key.isin(e.key)]
    match_rate = len(matched) / len(elec)

    g = aggregate(matched).join(all_counts)
    g["elec_share"] = g.n_dpe_elec / g.n_dpe_all
    g = g.join(e.set_index("key")[["insee", "code_iris", "nom_iris", "adresse", "n_homes", "mwh_total",
                                   "mwh_per_home"]])
    g["coverage"] = g.n_dpe_all / g.n_homes

    f1 = g.n_dpe_elec >= MIN_ELEC_DPE
    f2 = f1 & (g.share_indiv >= MIN_INDIV_ECS) & (g.share_ecs_elec >= MIN_INDIV_ECS)
    f3 = f2 & (g.elec_share >= MIN_ELEC_SHARE)
    b = g[f3].copy()
    b["meas_kwh"] = b.mwh_per_home * 1000
    b["ratio"] = b.meas_kwh / b.pred_kwh
    b["arrondissement"] = b.insee.str[-2:].astype(int)
    b["coverage_ok"] = b.coverage.between(*COVERAGE_OK)
    b = b.reset_index()
    b.to_parquet(PROCESSED / "buildings.parquet", index=False)
    sample_flats = matched[matched.key.isin(b.key)]
    sample_flats.to_parquet(PROCESSED / "dpe_elec_matched.parquet", index=False)

    funnel = pd.DataFrame([
        ("Enedis 2024 Paris addresses (residential)", n_enedis, "addresses"),
        ("…with a unique join key", len(e), "addresses"),
        ("Paris flat DPEs (after dropping replaced DPEs)", len(d), "DPEs"),
        ("…electrically heated", len(elec), "DPEs"),
        ("…matched to an Enedis address", len(matched), "DPEs"),
        ("Enedis addresses with >=1 electric flat DPE", len(g), "addresses"),
        (f">={MIN_ELEC_DPE} electric DPEs", int(f1.sum()), "addresses"),
        (f"…and >={MIN_INDIV_ECS:.0%} individual heating and electric hot water", int(f2.sum()), "addresses"),
        (f"…and >={MIN_ELEC_SHARE:.0%} of flat DPEs electric (main sample)", int(f3.sum()), "addresses"),
    ], columns=["step", "n", "unit"])
    funnel.to_csv(RESULTS / "join_funnel.csv", index=False)

    # Selection bias: flat DPEs in the main sample vs all electric flat DPEs in Paris
    def profile(x: pd.DataFrame) -> dict:
        p = {"n_dpe": len(x),
             "surface_m2_median": x.surface_habitable_logement.median(),
             "pred_kwh_median": x.conso_5_usages_ef.median(),
             "pred_kwh_m2_median": x.conso_5_usages_par_m2_ef.median(),
             "share_individual_heating": (x.type_installation_chauffage == "individuel").mean(),
             "share_elec_hot_water": (x.type_energie_principale_ecs == ELEC).mean(),
             "share_built_before_1948": x.periode_construction.isin(["avant 1948"]).mean()}
        lab = x.etiquette_dpe.value_counts(normalize=True)
        p.update({f"share_label_{k}": lab.get(k, 0.0) for k in LABELS})
        return p

    sb = pd.DataFrame({"all_electric_paris_flats": profile(elec),
                       "matched_any_enedis": profile(matched),
                       "main_sample": profile(sample_flats)})
    sb.to_csv(RESULTS / "selection_bias.csv")

    by_label = (b.groupby("label").agg(n=("ratio", "size"), pred_kwh_median=("pred_kwh", "median"),
                                      meas_kwh_median=("meas_kwh", "median"), ratio_median=("ratio", "median"))
                .reindex(LABELS).dropna(how="all"))
    results_io.update("join", {
        **info,
        "enedis_year": ENEDIS_YEAR,
        "enedis_addresses": n_enedis,
        "enedis_addresses_with_ambiguous_key_dropped": dup,
        "dpe_flats": len(d),
        "dpe_elec_flats": len(elec),
        "dpe_elec_flats_matched": len(matched),
        "match_rate_elec_dpe": match_rate,
        "addresses_with_elec_dpe": len(g),
        "share_enedis_addresses_with_elec_dpe": len(g) / len(e),
        "filters": {"min_elec_dpe": MIN_ELEC_DPE, "min_share_indiv_and_ecs_elec": MIN_INDIV_ECS,
                    "min_elec_share": MIN_ELEC_SHARE},
        "funnel": dict(zip(funnel.step, funnel.n)),
        "n_buildings": len(b),
        "n_buildings_coverage_ge_30pct": int((b.coverage >= 0.3).sum()),
        "n_buildings_coverage_gt_1": int((b.coverage > 1).sum()),
        "coverage_ok_range": list(COVERAGE_OK),
        "n_buildings_coverage_ok": int(b.coverage_ok.sum()),
        "ratio_by_label_coverage_ok": b[b.coverage_ok].groupby("label").ratio.median().to_dict(),
        "n_flat_dpes_in_sample": len(sample_flats),
        "coverage_median": b.coverage.median(),
        "homes_per_building_median": b.n_homes.median(),
        "spearman_meas_pred": b[["meas_kwh", "pred_kwh"]].corr("spearman").iat[0, 1],
        "ratio_median": b.ratio.median(),
        "ratio_by_label_first_look": by_label.to_dict(orient="index"),
        "selection_bias": sb.to_dict(),
    })
    print(funnel.to_string(index=False))
    print(f"match rate {match_rate:.1%}")
    print(sb.round(3).to_string())
    print(by_label.round(2).to_string())


if __name__ == "__main__":
    main()
