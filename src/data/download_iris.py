"""R2 (v3): download Enedis "Consommation et thermosensibilité d'électricité à la maille IRIS de 2011 à 2025 (par
secteur d'activité)", residential sector, Paris (département 75). Enedis estimates the thermosensitive part of each
IRIS's consumption from daily load curves; I use it as an external check of my heating share.

Source: opendata.enedis.fr (data-fair API), dataset id txnh2fnglp8mi2-mbudsu96u. Cached in data/raw/enedis_iris_thermo/.
"""
import json
import urllib.parse
import urllib.request

import pandas as pd

from src.config import RAW
from src.data.download import SSL_CTX  # certifi-based context (python.org macOS builds lack CA certificates)

DATASET = "txnh2fnglp8mi2-mbudsu96u"
API = f"https://opendata.enedis.fr/data-fair/api/v1/datasets/{DATASET}/lines"
OUT = RAW / "enedis_iris_thermo" / "paris_residential_2011_2025.csv"
PAGE = 1000


def fetch() -> pd.DataFrame:
    rows, after, total = [], None, None
    while True:
        params = {"size": PAGE, "code_departement_eq": "75", "code_grand_secteur_eq": "RESIDENTIEL", "sort": "_i"}
        if after:
            params["after"] = after
        url = f"{API}?{urllib.parse.urlencode(params)}"
        with urllib.request.urlopen(url, timeout=120, context=SSL_CTX) as resp:
            page = json.load(resp)
        total = page.get("total", total)  # only the first page carries the total
        rows += page["results"]
        nxt = page.get("next")
        if not nxt or not page["results"]:
            break
        after = urllib.parse.parse_qs(urllib.parse.urlparse(nxt).query).get("after", [None])[0]
        if after is None:
            break
    df = pd.DataFrame(rows).drop(columns=["_score", "_rand", "_id"], errors="ignore")
    assert len(df) == total, (len(df), total)
    return df


def main() -> None:
    if OUT.exists():
        print(f"cached: {OUT}")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df = fetch()
    df.to_csv(OUT, index=False)
    print(f"{len(df)} rows -> {OUT}")


if __name__ == "__main__":
    main()
