"""Download Paris DPE flats (all heating energies) and Enedis 2024 Paris addresses.

The pager is the one from feasibility/dl.py (data-fair `/lines` CSV export, 10k rows per page, follow the
`Link: rel=next` header), wrapped as a function. Raw CSVs are cached in data/raw and converted to parquet;
a second run skips the download.
"""
import ssl
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import certifi
import pandas as pd

from src.config import ENEDIS_YEARS, RAW

DPE_API = "https://data.ademe.fr/data-fair/api/v1/datasets/dpe03existant"
# python.org macOS builds ship without CA certificates: verify against certifi's bundle instead
SSL_CTX = ssl.create_default_context(cafile=certifi.where())

ENEDIS_API = "https://opendata.enedis.fr/data-fair/api/v1/datasets/consommation-annuelle-residentielle-par-adresse"

DPE_COLS = [
    # identifiers, dates, method
    "numero_dpe", "numero_dpe_remplace", "date_etablissement_dpe", "modele_dpe", "methode_application_dpe",
    "version_dpe", "appartement_non_visite", "type_batiment",
    # address (BAN)
    "code_insee_ban", "numero_voie_ban", "nom_rue_ban", "identifiant_ban", "score_ban", "statut_geocodage",
    "coordonnee_cartographique_x_ban", "coordonnee_cartographique_y_ban", "complement_adresse_logement",
    # labels and consumption
    "etiquette_dpe", "etiquette_ges", "conso_5_usages_ef", "conso_5_usages_par_m2_ef", "conso_5_usages_ep",
    "conso_5_usages_par_m2_ep", "conso_chauffage_ef", "conso_ecs_ef", "conso_eclairage_ef",
    "conso_refroidissement_ef", "conso_auxiliaires_ef", "besoin_chauffage",
    # systems
    "type_energie_principale_chauffage", "type_energie_principale_ecs", "type_installation_chauffage",
    "type_installation_ecs", "type_energie_n1", "type_energie_n2", "type_generateur_n1_installation_n1",
    "type_emetteur_installation_chauffage_n1",
    # building
    "surface_habitable_logement", "periode_construction", "nombre_appartement", "nombre_niveau_immeuble",
    "numero_etage_appartement", "hauteur_sous_plafond", "classe_inertie_batiment", "ubat_w_par_m2_k",
    "qualite_isolation_enveloppe", "qualite_isolation_menuiseries", "qualite_isolation_murs",
    "qualite_isolation_plancher_bas", "qualite_isolation_plancher_haut_comble_perdu",
    "ventilation_posterieure_2012", "zone_climatique",
]

ENEDIS_COLS = [
    "annee", "code_iris", "nom_iris", "numero_de_voie", "indice_de_repetition", "type_de_voie", "libelle_de_voie",
    "adresse", "code_commune", "segment_de_client", "nombre_de_logements",
    "consommation_annuelle_totale_de_ladresse_mwh", "consommation_annuelle_moyenne_par_site_de_ladresse_mwh",
]


def fetch_csv(base: str, qs: str, select: list[str], out: Path) -> None:
    """Page through a data-fair dataset and write one CSV (same logic as feasibility/dl.py)."""
    url = base + "/lines?" + urllib.parse.urlencode(
        {"size": 10000, "qs": qs, "select": ",".join(select), "format": "csv"})
    n, first = 0, True
    tmp = out.with_suffix(".part")
    with open(tmp, "w") as f:
        while url:
            r = urllib.request.urlopen(url, timeout=300, context=SSL_CTX)
            lines = r.read().decode().splitlines(True)
            link = r.headers.get("Link", "")
            f.writelines(lines if first else lines[1:])
            first = False
            n += len(lines) - 1
            url = None
            for part in link.split(","):
                if "rel=next" in part.replace('"', ""):
                    url = part.split(";")[0].strip().strip("<>")
            print(f"  {out.name}: {n:,} rows", file=sys.stderr, flush=True)
    tmp.rename(out)


def get(name: str, base: str, qs: str, select: list[str], dtype=None) -> Path:
    csv, pq = RAW / f"{name}.csv", RAW / f"{name}.parquet"
    if pq.exists():
        print(f"  {pq.name} cached")
        return pq
    if not csv.exists():
        fetch_csv(base, qs, select, csv)
    # The CSV export may use display labels as headers (Enedis: "Code IRIS", "Numéro de voie", ...) or spell
    # keys with a space (ADEME: "conso_5 usages_ef"). Columns come back in `select` order, so rename by position.
    header = pd.read_csv(csv, nrows=0).columns
    if len(header) != len(select):
        raise ValueError(f"{name}: expected {len(select)} columns, got {len(header)}")
    df = pd.read_csv(csv, header=0, names=select, dtype=dtype, low_memory=False)
    df.to_parquet(pq, index=False)
    csv.unlink()
    print(f"  {pq.name}: {len(df):,} rows")
    return pq


ARRONDISSEMENTS_URL = ("https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/arrondissements/"
                       "exports/geojson")


def get_arrondissements() -> Path:
    out = RAW / "arrondissements.geojson"
    if out.exists():
        print(f"  {out.name} cached")
        return out
    r = urllib.request.urlopen(ARRONDISSEMENTS_URL, timeout=120, context=SSL_CTX)
    out.write_bytes(r.read())
    print(f"  {out.name} downloaded")
    return out


METEO_BASE = "https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/QUOT/"
METEO_FILES = ["Q_75_previous-1950-2024_RR-T-Vent.csv.gz", "Q_75_latest-2025-2026_RR-T-Vent.csv.gz"]


def get_meteo() -> list[Path]:
    """Météo-France daily climatological data, department 75 (meteo.data.gouv.fr), raw gzip CSVs."""
    out = []
    for name in METEO_FILES:
        f = RAW / name
        if f.exists():
            print(f"  {name} cached")
        else:
            f.write_bytes(urllib.request.urlopen(METEO_BASE + name, timeout=300, context=SSL_CTX).read())
            print(f"  {name} downloaded")
        out.append(f)
    return out


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for year in ENEDIS_YEARS:
        get(f"enedis75_{year}", ENEDIS_API, f"annee:{year} AND code_departement:75", ENEDIS_COLS,
            dtype={"code_iris": str, "numero_de_voie": str, "code_commune": str, "annee": str})
    get("dpe75_flats", DPE_API, "code_departement_ban:75 AND type_batiment:appartement", DPE_COLS,
        dtype={"code_insee_ban": str, "numero_voie_ban": str, "numero_dpe": str, "numero_dpe_remplace": str})
    get_arrondissements()
    get_meteo()


if __name__ == "__main__":
    main()
