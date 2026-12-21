"""V1: annual heating degree days (DJU, base 18 °C) for Paris, calendar years, from Météo-France daily data.

Source: Météo-France "Données climatologiques de base - quotidiennes", department 75 (meteo.data.gouv.fr),
station PARIS-MONTSOURIS (75114001). Daily mean T = TNTXM ((TN+TX)/2), falling back to (TN+TX)/2 if missing.
DJU_day = max(0, 18 - T_mean) ("méthode météo"); annual DJU = sum over the calendar year (Enedis years are calendar years).
Reference: the 1991-2020 climate normal of the same station (the WMO standard period); the 2018-2025 mean is also stored.
Cross-check: LUXEMBOURG station (75106001), where available.

Outputs: results/dju_paris.csv, section "weather" of results/results.json.
"""
import pandas as pd

from src import results_io
from src.config import RAW, RESULTS
from src.v2.config import ENEDIS_YEARS
from src.v2.download import METEO_FILES

STATION, STATION_NAME = "75114001", "PARIS-MONTSOURIS"
CHECK_STATION = "75106001"  # Luxembourg
BASE_T = 18.0
NORMAL = (1991, 2020)
MIN_DAYS = 350  # a year needs >= 350 days with a mean temperature to count


def load_daily() -> pd.DataFrame:
    d = pd.concat([pd.read_csv(RAW / f, sep=";", dtype={"NUM_POSTE": str},
                               usecols=["NUM_POSTE", "AAAAMMJJ", "TN", "TX", "TNTXM"]) for f in METEO_FILES])
    d["date"] = pd.to_datetime(d.AAAAMMJJ.astype(str), format="%Y%m%d")
    d["tmean"] = d.TNTXM.fillna((d.TN + d.TX) / 2)
    d["dju"] = (BASE_T - d.tmean).clip(lower=0)
    d["year"] = d.date.dt.year
    return d.drop_duplicates(["NUM_POSTE", "date"])


def annual(d: pd.DataFrame, station: str) -> pd.DataFrame:
    s = d[(d.NUM_POSTE == station) & d.tmean.notna()]
    a = s.groupby("year").agg(dju=("dju", "sum"), days=("dju", "size"), tmean=("tmean", "mean"))
    return a[a.days >= MIN_DAYS]


def main() -> None:
    d = load_daily()
    a = annual(d, STATION)
    normal = a.loc[NORMAL[0]:NORMAL[1]]
    dju_ref = normal.dju.mean()
    t = a.loc[ENEDIS_YEARS[0]:ENEDIS_YEARS[-1]].copy()
    missing = sorted(set(ENEDIS_YEARS) - set(t.index))
    t["dju_rel_normal"] = t.dju / dju_ref
    chk = annual(d, CHECK_STATION).loc[ENEDIS_YEARS[0]:ENEDIS_YEARS[-1]]
    t["dju_luxembourg"] = chk.dju
    t.index.name = "year"
    t.to_csv(RESULTS / "dju_paris.csv")
    results_io.update("weather", {
        "source": "Météo-France, Données climatologiques de base quotidiennes (meteo.data.gouv.fr), dept 75",
        "station": f"{STATION_NAME} ({STATION})", "base_temperature_c": BASE_T, "method": "max(0, 18 - TNTXM)",
        "normal_period": list(NORMAL), "dju_normal_1991_2020": dju_ref, "n_normal_years": len(normal),
        "dju_mean_panel_years": t.dju.mean(), "missing_years": missing,
        "dju_by_year": t.dju.to_dict(), "days_by_year": t.days.to_dict(), "tmean_by_year": t.tmean.to_dict(),
        "dju_rel_normal_by_year": t.dju_rel_normal.to_dict(),
        "corr_montsouris_luxembourg": t[["dju", "dju_luxembourg"]].dropna().corr().iat[0, 1]
        if t.dju_luxembourg.notna().sum() > 2 else None,
        "coldest_panel_year": int(t.dju.idxmax()), "mildest_panel_year": int(t.dju.idxmin()),
    })
    print(f"normal {NORMAL}: {dju_ref:.0f} DJU ({len(normal)} years)")
    print(t.round(2).to_string())
    print("missing:", missing)


if __name__ == "__main__":
    main()
