"""V7 France, download only (no analysis): DPE flats, Enedis 2018-2025 and Météo-France DJU for all departments.

Run from the project root, one stage at a time or all of them:
    python -m src.france.download dpe | enedis | weather | all
The weather stage needs the DPE stage (it places each department's reference point at the flats).

Sources and choices (details and numbers in docs/france_download_log.md at tag dev-history):
- DPE: ADEME "DPE Logements existants (depuis juillet 2021)" (data-fair id dpe03existant), the API, paged as in
  src/data/download.py (10k rows a page, follow `Link: rel=next`), one query per department:
  `code_departement_ban:<d> AND type_batiment:appartement`, the same 52 columns (src.data.download.DPE_COLS),
  renamed by position. ADEME's bulk alternative is a 73 GB PostgreSQL dump of the raw DPE tables (another data
  model, needs a database to restore), so the API is both smaller and gives the Paris columns directly.
  Departments run in parallel and pages are requested gzip-compressed (about 4x less data over the network).
  -> data/raw/france/dpe/code_departement=<d>/part-0.parquet (hive partitions, one fixed schema).
- Enedis: "consommation annuelle résidentielle par adresse", one query per year (`annee:<y>`), the Paris fields
  (src.data.download.ENEDIS_COLS) renamed by position. -> data/raw/france/enedis/enedis_<year>.parquet
- Weather: Météo-France "Données climatologiques de base quotidiennes" (one file per department, all stations).
  One reference station per DPE department (rule in choose_station, reference point in flats_point), DJU base 18 °C as in src/data/weather.py:
  DJU_day = max(0, 18 - TNTXM), TNTXM falling back to (TN+TX)/2; a year counts if >= 350 days have a mean.
  Calendar years 2018-2025 and the 1991-2020 normal. Only the reference stations' daily rows are kept, the
  department files are deleted after use. -> data/raw/france/weather/

Every stage is resumable (finished files are skipped) and writes its row counts, sizes and runtimes to
data/raw/france/<source>/_stats.json; every row count is checked against the API's total.
"""
import gzip
import json
import shutil
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import RAW
from src.data.download import DPE_API, DPE_COLS, ENEDIS_API, ENEDIS_COLS, SSL_CTX
from src.data.weather import BASE_T, MIN_DAYS, NORMAL

FRANCE = RAW / "france"
DPE_DIR, ENEDIS_DIR, WEATHER_DIR = FRANCE / "dpe", FRANCE / "enedis", FRANCE / "weather"
YEARS = list(range(2018, 2026))
DPE_QS = "type_batiment:appartement"
# 6 parallel workers made ADEME's server drop connections (~80 s per page in total vs 11-14 s for a single
# request); override with the environment variable DPE_WORKERS.
DPE_WORKERS = int(__import__("os").environ.get("DPE_WORKERS", 2))

# Fixed schema for every DPE partition: the dtypes pandas inferred for Paris (data/raw/dpe75_flats.parquet),
# except that every numeric column is float64 so that a department with missing values keeps the same type.
DPE_STR = {
    "numero_dpe", "numero_dpe_remplace", "date_etablissement_dpe", "modele_dpe", "methode_application_dpe",
    "type_batiment", "code_insee_ban", "numero_voie_ban", "nom_rue_ban", "identifiant_ban", "statut_geocodage",
    "complement_adresse_logement", "etiquette_dpe", "etiquette_ges", "type_energie_principale_chauffage",
    "type_energie_principale_ecs", "type_installation_chauffage", "type_installation_ecs", "type_energie_n1",
    "type_energie_n2", "type_generateur_n1_installation_n1", "type_emetteur_installation_chauffage_n1",
    "periode_construction", "classe_inertie_batiment", "qualite_isolation_enveloppe",
    "qualite_isolation_menuiseries", "qualite_isolation_murs", "qualite_isolation_plancher_bas",
    "qualite_isolation_plancher_haut_comble_perdu", "zone_climatique",
}
DPE_DTYPE = {c: (str if c in DPE_STR else "float64") for c in DPE_COLS}
ENEDIS_DTYPE = {c: str for c in ENEDIS_COLS[:10]} | {
    "nombre_de_logements": "float64", "consommation_annuelle_totale_de_ladresse_mwh": "float64",
    "consommation_annuelle_moyenne_par_site_de_ladresse_mwh": "float64"}

METEO_BASE = "https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/QUOT/"
METEO_PERIODS = ["previous-1950-2024", "latest-2025-2026"]
# DPE department -> Météo-France file: Corsica is one file (20), Mayotte's stations are 985xxxxx,
# Saint-Martin's stations sit in the Guadeloupe file.
METEO_FILE = {"2A": "20", "2B": "20", "976": "985", "978": "971"}
# Projection of the DPE's BAN coordinates (metropolitan France: Lambert-93).
EPSG = {"971": 5490, "972": 5490, "978": 5490, "973": 2972, "974": 2975, "975": 4467, "976": 4471, "988": 3163}
# Paris keeps the station of the Paris analysis (src/data/weather.py), whatever the rule picks.
OVERRIDE = {"75": "75114001"}
# Inner Paris suburbs: none of the 12 stations of Hauts-de-Seine is complete for 2018-2025, and Seine-Saint-Denis's
# nearest complete station is 16 km from Saint-Denis while Le Bourget (Val-d'Oise file) is next to it: add neighbours.
EXTRA_FILES = {"92": ["75"], "93": ["75", "95"]}
ALT_GUARD_M = 300  # see choose_station


# ---------------------------------------------------------------- shared helpers
def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, file=sys.stderr, flush=True)


def urlopen(url: str, timeout: int = 300, tries: int = 10) -> tuple[bytes, dict]:
    """GET with gzip and retries; returns the decoded body and the headers. Backoff 5 s, 10 s, ... capped at 5 min;
    on HTTP 429 (ADEME rate-limits after a few hours of paging) wait at least what Retry-After asks."""
    req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as r:
                body = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
                return body, dict(r.headers)
        except Exception as e:  # network errors and 429/5xx: wait and retry
            if i == tries - 1:
                raise
            wait = min(5 * 2 ** i, 300)
            retry_after = getattr(e, "headers", None) and e.headers.get("Retry-After")
            if retry_after and str(retry_after).isdigit():
                wait = max(wait, int(retry_after))
            log(f"  retry {i + 1} in {wait}s ({type(e).__name__}: {e}) {url[:120]}")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def api_total(base: str, qs: str) -> int:
    body, _ = urlopen(base + "/lines?" + urllib.parse.urlencode({"size": 0, "qs": qs}))
    return json.loads(body)["total"]


def fetch_csv(base: str, qs: str, select: list[str], out: Path) -> int:
    """Page through a data-fair dataset into one CSV (the pager of src/data/download.py, plus gzip and retries)."""
    url = base + "/lines?" + urllib.parse.urlencode(
        {"size": 10000, "qs": qs, "select": ",".join(select), "format": "csv"})
    n, first = 0, True
    tmp = out.with_suffix(".part")
    with open(tmp, "w") as f:
        while url:
            body, headers = urlopen(url)
            lines = body.decode().splitlines(True)
            f.writelines(lines if first else lines[1:])
            first = False
            n += len(lines) - 1
            if n // 10000 % 10 == 0:
                log(f"  {out.stem}: {n:,} rows")
            url = None
            for part in headers.get("Link", "").split(","):
                if "rel=next" in part.replace('"', ""):
                    url = part.split(";")[0].strip().strip("<>")
    tmp.rename(out)
    return n


def read_by_position(csv: Path, select: list[str], dtype: dict) -> pd.DataFrame:
    """The CSV headers may be display labels or keys spelled with a space: rename by position, as for Paris."""
    header = pd.read_csv(csv, nrows=0).columns
    if len(header) != len(select):
        raise ValueError(f"{csv.name}: expected {len(select)} columns, got {len(header)}")
    return pd.read_csv(csv, header=0, names=select, dtype=dtype, low_memory=False)


def size_mb(p: Path) -> float:
    files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file() and not f.name.startswith("_")]
    return sum(f.stat().st_size for f in files) / 1e6


def write_stats(d: Path, stats: dict, downloaded: bool = True) -> None:
    """Write the stage's stats; a run that downloaded nothing (everything cached) keeps the stats of the run that did."""
    f = d / "_stats.json"
    if not downloaded and f.exists():
        log(f"  nothing downloaded: {f} kept")
        return
    f.write_text(json.dumps(stats, indent=1, ensure_ascii=False, default=str))


# ---------------------------------------------------------------- DPE
def dpe_departments() -> dict[str, int]:
    """Department codes and flat counts from the API's own aggregation (so no department is forgotten)."""
    url = DPE_API + "/values_agg?" + urllib.parse.urlencode(
        {"field": "code_departement_ban", "agg_size": 200, "size": 0, "qs": DPE_QS})
    aggs = json.loads(urlopen(url)[0])["aggs"]
    return {a["value"]: a["total"] for a in aggs}


def dpe_one(dep: str, expected: int) -> dict:
    out = DPE_DIR / f"code_departement={dep}" / "part-0.parquet"
    if out.exists():
        return {"dep": dep, "rows": pq.read_metadata(out).num_rows, "expected": expected,
                "seconds": None, "cached": True, "mb": size_mb(out)}
    t0 = time.time()
    out.parent.mkdir(parents=True, exist_ok=True)
    csv = DPE_DIR / "_tmp" / f"dpe_{dep}.csv"
    csv.parent.mkdir(exist_ok=True)
    fetch_csv(DPE_API, f"code_departement_ban:{dep} AND {DPE_QS}", DPE_COLS, csv)
    df = read_by_position(csv, DPE_COLS, DPE_DTYPE)
    if len(df) != expected:
        raise ValueError(f"DPE {dep}: {len(df)} rows, API says {expected}")
    tmp = out.with_suffix(".part")
    df.to_parquet(tmp, index=False)
    tmp.rename(out)
    csv.unlink()
    s = {"dep": dep, "rows": len(df), "expected": expected, "seconds": round(time.time() - t0, 1),
         "cached": False, "mb": size_mb(out), "dup_numero_dpe": int(df.numero_dpe.duplicated().sum())}
    log(f"  DPE {dep}: {len(df):,} rows, {s['mb']:.1f} MB, {s['seconds']:.0f}s")
    return s


def run_dpe() -> None:
    t0 = time.time()
    DPE_DIR.mkdir(parents=True, exist_ok=True)
    deps = dpe_departments()
    total = api_total(DPE_API, DPE_QS)
    log(f"DPE: {len(deps)} departments, {sum(deps.values()):,} flats with a BAN department "
        f"({total:,} flats in all)")
    order = sorted(deps, key=lambda d: -deps[d])  # largest first, so the pool ends with the short ones
    res = []
    with ThreadPoolExecutor(DPE_WORKERS) as ex:
        futs = {ex.submit(dpe_one, d, deps[d]): d for d in order}
        for f in as_completed(futs):
            res.append(f.result())
    shutil.rmtree(DPE_DIR / "_tmp", ignore_errors=True)
    res.sort(key=lambda r: r["dep"])
    write_stats(DPE_DIR, {
        "query": f"code_departement_ban:<d> AND {DPE_QS}", "columns": len(DPE_COLS),
        "flats_total_api": total, "flats_with_ban_department": sum(deps.values()),
        "flats_without_ban_department": total - sum(deps.values()),
        "rows_written": sum(r["rows"] for r in res), "mb_on_disk": round(size_mb(DPE_DIR), 1),
        "seconds_this_run": round(time.time() - t0, 1), "workers": DPE_WORKERS, "departments": res},
        downloaded=not all(r["cached"] for r in res))
    log(f"DPE done: {sum(r['rows'] for r in res):,} rows, {size_mb(DPE_DIR):.0f} MB, {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- Enedis
def run_enedis() -> None:
    t0 = time.time()
    ENEDIS_DIR.mkdir(parents=True, exist_ok=True)
    res = []
    for y in YEARS:
        out = ENEDIS_DIR / f"enedis_{y}.parquet"
        expected = api_total(ENEDIS_API, f"annee:{y}")
        if out.exists():
            res.append({"year": y, "rows": pq.read_metadata(out).num_rows, "expected": expected,
                        "seconds": None, "cached": True, "mb": size_mb(out)})
            continue
        t1 = time.time()
        csv = ENEDIS_DIR / f"enedis_{y}.csv"
        fetch_csv(ENEDIS_API, f"annee:{y}", ENEDIS_COLS, csv)
        df = read_by_position(csv, ENEDIS_COLS, ENEDIS_DTYPE)
        if len(df) != expected:
            raise ValueError(f"Enedis {y}: {len(df)} rows, API says {expected}")
        df.to_parquet(out, index=False)
        csv.unlink()
        res.append({"year": y, "rows": len(df), "expected": expected, "seconds": round(time.time() - t1, 1),
                    "cached": False, "mb": size_mb(out), "departments": int(df.code_commune.str[:2].nunique())})
        log(f"  Enedis {y}: {len(df):,} rows, {size_mb(out):.1f} MB, {time.time() - t1:.0f}s")
    write_stats(ENEDIS_DIR, {"query": "annee:<year>", "columns": len(ENEDIS_COLS),
                             "rows_written": sum(r["rows"] for r in res), "mb_on_disk": round(size_mb(ENEDIS_DIR), 1),
                             "seconds_this_run": round(time.time() - t0, 1), "years": res},
                downloaded=not all(r["cached"] for r in res))
    log(f"Enedis done: {sum(r['rows'] for r in res):,} rows, {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- weather
def flats_point(dep: str) -> dict:
    """Reference point of a department: the median BAN coordinates of the flat DPEs in its commune with the most
    flat DPEs (its main housing market). The median over all flats of a department with two cities can fall in
    between, in the hills (Haute-Savoie: between Annecy and Annemasse), which is why the first version was replaced."""
    from pyproj import Transformer
    f = pd.read_parquet(DPE_DIR / f"code_departement={dep}" / "part-0.parquet",
                        columns=["code_insee_ban", "coordonnee_cartographique_x_ban",
                                 "coordonnee_cartographique_y_ban"]).dropna()
    # Paris, Lyon and Marseille are split into arrondissements in the BAN codes: count each city as one commune
    city = f.code_insee_ban.str[:3].map({"751": "75056", "693": "69123", "132": "13055"})
    f["commune"] = city.fillna(f.code_insee_ban)
    counts = f.commune.value_counts()
    commune = counts.index[0]
    x, y = f.loc[f.commune == commune, ["coordonnee_cartographique_x_ban", "coordonnee_cartographique_y_ban"]].median()
    lon, lat = Transformer.from_crs(EPSG.get(dep, 2154), 4326, always_xy=True).transform(x, y)
    return {"lat": lat, "lon": lon, "commune": commune, "commune_flats": int(counts.iat[0]),
            "commune_share": float(counts.iat[0] / len(f))}


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def load_meteo_file(code: str) -> tuple[pd.DataFrame, float, float]:
    """Download one department file pair, keep the temperature columns from 1991 on, delete the raw files."""
    cache = WEATHER_DIR / "_tmp" / f"daily_{code}.parquet"
    if cache.exists():
        return pd.read_parquet(cache), 0.0, 0.0
    t0, mb, parts = time.time(), 0.0, []
    cache.parent.mkdir(parents=True, exist_ok=True)
    for period in METEO_PERIODS:
        raw = WEATHER_DIR / "_tmp" / f"Q_{code}_{period}_RR-T-Vent.csv.gz"
        body, _ = urlopen(f"{METEO_BASE}Q_{code}_{period}_RR-T-Vent.csv.gz")
        raw.write_bytes(body)
        mb += len(body) / 1e6
        parts.append(pd.read_csv(raw, sep=";", dtype={"NUM_POSTE": str},
                                 usecols=["NUM_POSTE", "NOM_USUEL", "LAT", "LON", "ALTI", "AAAAMMJJ", "TN", "TX",
                                          "TNTXM"]))
        raw.unlink()
    d = pd.concat(parts, ignore_index=True)
    d["date"] = pd.to_datetime(d.AAAAMMJJ.astype(str), format="%Y%m%d")
    d = d[d.date.dt.year >= NORMAL[0]].drop(columns="AAAAMMJJ").drop_duplicates(["NUM_POSTE", "date"])
    d["tmean"] = d.TNTXM.fillna((d.TN + d.TX) / 2)
    d["dju"] = (BASE_T - d.tmean).clip(lower=0)
    d["year"] = d.date.dt.year
    d.to_parquet(cache, index=False)
    return d, mb, time.time() - t0


def station_coverage(d: pd.DataFrame) -> pd.DataFrame:
    """Per station: name, position, altitude and the number of complete years (>= 350 days with a daily mean)."""
    days = d[d.tmean.notna()].groupby(["NUM_POSTE", "year"]).size().unstack(fill_value=0)
    days = days.reindex(columns=range(NORMAL[0], YEARS[-1] + 1), fill_value=0)
    meta = d.groupby("NUM_POSTE")[["NOM_USUEL", "LAT", "LON", "ALTI"]].last()
    meta["panel_years"] = (days[YEARS] >= MIN_DAYS).sum(axis=1).reindex(meta.index, fill_value=0)
    meta["normal_years"] = (days.loc[:, NORMAL[0]:NORMAL[1]] >= MIN_DAYS).sum(axis=1).reindex(meta.index,
                                                                                               fill_value=0)
    return meta.dropna(subset=["LAT"])


def choose_station(dep: str, cov: pd.DataFrame, point: dict) -> pd.DataFrame:
    """Rule, in tiers: tier 1 = complete in all 8 panel years (2018-2025) and in >= 20 of the 30 normal years;
    tier 2 = >= 7 panel years and >= 10 normal years; tier 3 = the most panel years, then normal years. Within the
    best non-empty tier, the station nearest to the reference point (flats_point), excluding stations more than
    300 m above or below the reference altitude = the median altitude of the 3 stations nearest to the reference
    point, whatever their coverage (a proxy for the town's altitude; without the guard Mende, ~730 m, got Le Bleymard
    at 1418 m). If the guard empties the pool it is dropped. Scoring distance + altitude (100 m = 10 km) was tried
    and dropped: the proxy is noisy in hilly coastal cities and moved Nice to Menton and Marseille to Aubagne.
    The panel years come first because they carry V7's identification; a 20-year mean is still a usable normal.
    Paris keeps Montsouris (OVERRIDE), the station of the Paris analysis."""
    c = cov.copy()
    c["dist_km"] = haversine_km(point["lat"], point["lon"], c.LAT.values, c.LON.values)
    ref_alt = float(c.nsmallest(3, "dist_km").ALTI.median())
    c["ref_alt"] = ref_alt
    c["alt_ok"] = (c.ALTI - ref_alt).abs() <= ALT_GUARD_M
    c["tier"] = np.select([(c.panel_years == 8) & (c.normal_years >= 20),
                           (c.panel_years >= 7) & (c.normal_years >= 10)], [1, 2], 3)
    best = c.tier.min()
    pool = c[c.tier == best]
    if pool.alt_ok.any():
        pool = pool[pool.alt_ok]
    if best == 3:
        pool = pool[(pool.panel_years == pool.panel_years.max())]
        pool = pool[(pool.normal_years == pool.normal_years.max())]
    rule = pool.dist_km.idxmin()
    c["rule_pick"] = c.index == rule
    c["chosen"] = c.index == OVERRIDE.get(dep, rule)
    c["dep"] = dep
    for k, v in point.items():
        c[f"ref_{k}"] = v
    return c


def run_weather() -> None:
    """Resumable: station coverage per Météo-France file is cached in station_coverage.csv and the daily rows of
    chosen stations in daily_reference_stations.parquet, so a rerun downloads only files it has not seen or whose
    newly chosen station has no daily rows yet."""
    t0 = time.time()
    WEATHER_DIR.mkdir(parents=True, exist_ok=True)
    deps = sorted(p.name.split("=")[1] for p in DPE_DIR.glob("code_departement=*")
                  if (p / "part-0.parquet").exists())
    if not deps:
        raise RuntimeError("run the dpe stage first")
    cov_path, day_path = WEATHER_DIR / "station_coverage.csv", WEATHER_DIR / "daily_reference_stations.parquet"
    cov_all = pd.read_csv(cov_path, dtype={"NUM_POSTE": str, "file": str}) if cov_path.exists() else None
    prev_day = pd.read_parquet(day_path) if day_path.exists() else None
    loaded, dl = {}, {"mb": 0.0, "s": 0.0, "files": 0}

    def daily_of(code: str) -> pd.DataFrame:
        if code not in loaded:
            d, mb, s = load_meteo_file(code)
            loaded[code] = d
            dl["mb"], dl["s"], dl["files"] = dl["mb"] + mb, dl["s"] + s, dl["files"] + (mb > 0)
            log(f"  Météo-France {code}: {d.NUM_POSTE.nunique()} stations, {mb:.1f} MB, {s:.0f}s")
        return loaded[code]

    def coverage_of(code: str) -> pd.DataFrame:
        nonlocal cov_all
        if cov_all is None or not (cov_all.file == code).any():
            c = station_coverage(daily_of(code)).reset_index().assign(file=code)
            cov_all = c if cov_all is None else pd.concat([cov_all, c], ignore_index=True)
        return cov_all[cov_all.file == code].set_index("NUM_POSTE")

    cands, daily = [], []
    for dep in deps:
        files = [METEO_FILE.get(dep, dep)] + EXTRA_FILES.get(dep, [])
        c = choose_station(dep, pd.concat([coverage_of(f) for f in files]), flats_point(dep))
        cands.append(c)
        st, f = c.index[c.chosen][0], c.file[c.chosen].iat[0]
        if prev_day is not None and (prev_day.NUM_POSTE == st).any():
            rows = prev_day[prev_day.NUM_POSTE == st].drop(columns="dep").drop_duplicates("date")
        else:
            rows = daily_of(f)
            rows = rows[rows.NUM_POSTE == st]
        daily.append(rows.assign(dep=dep))
        for code in list(loaded):  # free memory: files are needed only by nearby departments
            if code not in files:
                loaded.pop(code)
    cov_all.drop_duplicates(["file", "NUM_POSTE"]).to_csv(cov_path, index=False)
    cand = pd.concat(cands).reset_index().rename(columns={"index": "NUM_POSTE"})
    cand.to_csv(WEATHER_DIR / "station_candidates.csv", index=False)
    ref = cand[cand.chosen].set_index("dep")
    ref.to_csv(WEATHER_DIR / "reference_stations.csv")
    day = pd.concat(daily, ignore_index=True)[["dep", "NUM_POSTE", "NOM_USUEL", "date", "TN", "TX", "TNTXM",
                                                "tmean", "dju"]]
    day.to_parquet(day_path, index=False)
    s = day[day.tmean.notna()]
    s = s.assign(year=s.date.dt.year)
    a = s.groupby(["dep", "year"]).agg(dju=("dju", "sum"), days=("dju", "size"), tmean=("tmean", "mean")).reset_index()
    a["complete"] = a.days >= MIN_DAYS
    a.insert(1, "station", a.dep.map(ref.NUM_POSTE))
    a[a.year.isin(YEARS)].to_csv(WEATHER_DIR / "dju_annual_2018_2025.csv", index=False)
    n = a[a.year.between(*NORMAL) & a.complete].groupby("dep").agg(dju_normal_1991_2020=("dju", "mean"),
                                                                    n_years=("dju", "size"))
    n.insert(0, "station", n.index.map(ref.NUM_POSTE))
    n.to_csv(WEATHER_DIR / "dju_normal_1991_2020.csv")
    shutil.rmtree(WEATHER_DIR / "_tmp", ignore_errors=True)
    write_stats(WEATHER_DIR, {
        "departments": len(deps), "files_downloaded_this_run": dl["files"],
        "mb_downloaded_this_run": round(dl["mb"], 1), "download_seconds_this_run": round(dl["s"], 1),
        "daily_rows_kept": len(day), "mb_on_disk": round(size_mb(WEATHER_DIR), 1),
        "tiers": ref.tier.value_counts().sort_index().to_dict(),
        "max_dist_km": round(float(ref.dist_km.max()), 1), "seconds_this_run": round(time.time() - t0, 1),
        "override_vs_rule": {d: str(cand[(cand.dep == d) & cand.rule_pick].NUM_POSTE.iat[0]) for d in OVERRIDE}},
        downloaded=dl["files"] > 0)
    log(f"weather done: {len(deps)} departments, {dl['files']} files / {dl['mb']:.0f} MB downloaded, "
        f"{time.time() - t0:.0f}s")


GEO_URL = ("https://etalab-datasets.geo.data.gouv.fr/contours-administratifs/2024/geojson/"
           "departements-100m.geojson")  # Etalab administrative boundaries (from IGN Admin Express), 100 m


def run_geo() -> None:
    """Department outlines for the V7 map (resumable: skipped if present)."""
    out = FRANCE / "departements-100m.geojson"
    if out.exists():
        log(f"geo: {out.name} exists, skipped")
        return
    data, _ = urlopen(GEO_URL)
    out.write_bytes(data)
    log(f"geo: {len(data) / 2 ** 20:.1f} MB")


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    free = shutil.disk_usage(RAW.parent if RAW.exists() else RAW.parents[1]).free / 2 ** 30
    log(f"free disk: {free:.0f} GiB")
    if free < 10:
        raise SystemExit("less than 10 GiB free: stopping")
    for name, fn in [("dpe", run_dpe), ("enedis", run_enedis), ("weather", run_weather), ("geo", run_geo)]:
        if stage in (name, "all"):
            fn()


if __name__ == "__main__":
    main()
