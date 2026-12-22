# Do French energy labels predict real consumption? The prebound effect in Paris apartment buildings

Advanced Machine Learning project (DSBA M2, CentraleSupélec).

**60-second pitch.** France's energy label (DPE) is used to ban F/G flats from the rental market and to size
renovation subsidies. Does the heating it predicts actually happen? I join ~10,000 electrically heated Paris
apartment buildings' DPEs with Enedis metered electricity (2018–2025) and daily weather. Answer: the DPE says heating
is two thirds of electricity and rises 2.8× per m² from label C to G; in the meters, heating is about a quarter of
electricity and follows **floor area (~27 kWh/m² per normal winter) in every label**. Once size is known, the label
carries no information about real heating. A boosting model on raw building features beats the official prediction
by 35% (spatial block CV), and its 90% conformal prediction intervals are 39% narrower than the DPE's; which buildings
respond more to the weather, however, nothing I observe predicts at the resolution of annual data. Methods: robust
regression, measurement error as estimator bias (moments, own EM, SIMEX), mixtures fitted with my own EM, LightGBM +
SHAP with spatial cross-validation, conformal (CV+) prediction intervals.

**Current state (v3, final numbers and report plan):** [`docs/snapshots/v3_paris.md`](docs/snapshots/v3_paris.md).
Earlier iterations: [`v2_paris.md`](docs/snapshots/v2_paris.md), [`v6_measurement_error.md`](docs/snapshots/v6_measurement_error.md);
every decision and dead end: [`docs/DECISIONS.md`](docs/DECISIONS.md); pre-specified vs final specifications:
[`docs/spec_table.md`](docs/spec_table.md). The final report is written at the end of the project.

**v1 results** (frozen at tag `v0-paris-baseline`; 10,571 buildings, Enedis 2024; v1 report in [`report/main.pdf`](report/main.pdf)):
- Measured/predicted falls from 0.99 (label C) to 0.53 (G); measured use is flat at ~3 MWh per home from D to G.
  From A/B to G the DPE predicts +296% per m², metered use rises +37%.
- Robust regression slope ≈ 0.35 (≈ 0.49 after correcting for attenuation); once flat size is controlled, the
  DPE's predicted intensity carries no positive signal.
- The mixture model finds three groups that differ by building age and flat size (not vacancy); the prebound holds in each.
- LightGBM on raw building features beats the recalibrated DPE prediction by 35% (MAE, spatial block CV);
  SHAP: the DPE over-predicts most in old, poorly insulated, high-ceilinged buildings.

Every number comes from `results/results.json`; the report reads them through `report/numbers.tex`.

## Check a building (Streamlit app)

![The app for 311 Rue de Vaugirard (15e)](docs/app_screenshot.png)

```bash
streamlit run app/streamlit_app.py   # from the repository root, in the environment above
```

Pick an address (or an arrondissement + label, construction period and flat size) and the app shows:
1. the building's DPE label, its DPE-predicted electricity per home next to the metered use (Enedis 2024), the same
   for similar buildings (same label × period × flat-size band, all of Paris), and where the building sits among
   them (percentile of metered ÷ predicted);
2. how much of the DPE's predicted heating happens **in buildings like this one**: the city-wide real heating rate
   (≈ 27 kWh/m² per normal winter in every label, the v3 headline) divided by the building's predicted heating per
   m², with a 95% interval for the uncertainty of the city-wide rate and of the building's flat-DPE average. It is
   not a measurement of this building's own heating: per-building weather responses are mostly noise with annual
   data (H);
3. metered use per home of flats of the same size by label, and the building's use 2018–2025 next to the median of
   its similar buildings;
4. a map coloured by metered ÷ predicted use.

A second page, *About the study*, gives the three findings, the headline chart and the method in brief (all numbers
read from `results/results.json`). Navigation: click a dot on any map or a row in the building-type table to open
that building; "All similar buildings" jumps from a building to its peer group; links are shareable
(`?b=<building key>` opens a building directly).

The app does no modelling: every number comes from `data/processed/app_buildings.parquet`,
`results/app_peer_groups.csv` and `results/results.json`, written by `src/v3/app_data.py` (a step of `run_all`) and
the analysis steps. That one parquet file (~2 MB of open-data aggregates) is committed, unlike the rest of `data/`,
so the app also runs from a fresh clone or a deployment (e.g. Streamlit Community Cloud with entry point
`app/streamlit_app.py`; `app/requirements.txt` lists its few dependencies). Smoke tests: `python -m pytest tests/`.
Not an official assessment of any building.

## Data
- ADEME `dpe03existant`: DPEs of existing homes since July 2021 (open data, data-fair API).
- Enedis "consommation annuelle résidentielle par adresse", 2018–2025 (open data, data-fair API).
- Enedis "consommation et thermosensibilité d'électricité à la maille IRIS" (external check of the heating share).
- Météo-France daily climatology, Paris-Montsouris (heating degree days).

Raw and processed data are not committed (except the small table the app reads); the pipeline downloads them.

## Reproduce
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.run_all          # ~16 min: download (cached after the first run) -> ... -> report/numbers.tex
cd report && tectonic -X compile main.tex   # or pdflatex main.tex
```

## Layout
| Path | Content |
|---|---|
| `src/` | pipeline modules (`download`, `join`, `descriptive`, `features`, `robust`, `mixture`, `boosting`, `maps`, `report_numbers`, `run_all`) |
| `src/v2/` | Paris v2 modules (multi-year panel, weather, measurement-error model, mixtures, ...); v0 modules in `src/` are frozen at tag `v0-paris-baseline` |
| `src/v3/` | Paris v3 modules (corrected panel θ, size check, heating-share routes, crisis context, heterogeneity, conformal intervals, spec table, app table) |
| `app/` | Streamlit app: entry `streamlit_app.py`, pages `check.py` and `about.py`, helpers `app_common.py`, own `requirements.txt`; theme in `.streamlit/config.toml` |
| `tests/` | smoke tests of the app (`python -m pytest tests/`) |
| `docs/snapshots/` | one Markdown results snapshot per iteration (the log the final report is built from) |
| `report/v0/`, `figures/v0/` | copies of the frozen v1 report and figures; the source of truth is tag `v0-paris-baseline` (`git checkout v0-paris-baseline`) |
| `feasibility/` | original feasibility scripts and report (kept unchanged) |
| `data/raw`, `data/processed` | downloaded and derived data (git-ignored, except the app's `app_buildings.parquet`) |
| `results/` | `results.json` (every number in the report) and small CSVs |
| `figures/` | PNG figures (300 dpi) |
| `report/` | LaTeX report (`main.tex`, generated `numbers.tex`, `main.pdf`) |
| `docs/` | research plan, decision log, spec table, snapshots |
