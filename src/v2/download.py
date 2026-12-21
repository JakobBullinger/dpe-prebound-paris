"""v2 downloads: Enedis 2018-2025 for Paris and Météo-France daily climate data (department 75).

Reuses the v0 pager and SSL context from src.download (unchanged); files go to data/raw like v0's."""
import urllib.request
from pathlib import Path

from src.config import RAW
from src.download import ENEDIS_API, ENEDIS_COLS, SSL_CTX, get
from src.v2.config import ENEDIS_YEARS

METEO_BASE = "https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/QUOT/"
METEO_FILES = ["Q_75_previous-1950-2024_RR-T-Vent.csv.gz", "Q_75_latest-2025-2026_RR-T-Vent.csv.gz"]


def get_meteo() -> list[Path]:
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
    get_meteo()


if __name__ == "__main__":
    main()
