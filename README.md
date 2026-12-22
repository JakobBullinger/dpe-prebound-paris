# Do French energy labels predict real consumption? The prebound effect in Paris apartment buildings

Advanced Machine Learning project (DSBA M2, CentraleSupélec).

**60-second pitch.** France's energy label (DPE) is used to ban F/G flats from the rental market and to size
renovation subsidies. Does the heating it predicts actually happen? I join ~10,000 electrically heated Paris
apartment buildings' DPEs with Enedis metered electricity (2018–2025) and daily weather. Answer: the DPE says heating
is two thirds of the five uses it covers (about half of all electricity) and rises 2.8× per m² from label C to G. In the
meters, heating is roughly a quarter of electricity and **follows floor area, with no sign of a rise with the label**; the
rise the DPE predicts is ruled out. The level, roughly 27 kWh/m² per normal winter, is not pinned down by eight years of
data. A boosting model on raw building features beats one recalibrated DPE number by 35% (spatial block CV), but the
same model on all of the DPE's own outputs by only 3%. Which buildings respond more to the weather, nothing I observe
predicts at the resolution of annual data. Methods: robust
regression, measurement error as estimator bias (moments, own EM, SIMEX), mixtures fitted with my own EM, LightGBM +
SHAP with spatial cross-validation, conformal (CV+) prediction intervals.

**Current state (v3, final numbers and report plan):** [`docs/snapshots/v3_paris.md`](docs/snapshots/v3_paris.md).
Earlier iterations: [`v2_paris.md`](docs/snapshots/v2_paris.md), [`v6_measurement_error.md`](docs/snapshots/v6_measurement_error.md);
every decision and dead end: [`docs/DECISIONS.md`](docs/DECISIONS.md); pre-specified vs final specifications:
[`docs/spec_table.md`](docs/spec_table.md); independent audit of data, models and claims:
[`docs/AUDIT.md`](docs/AUDIT.md). The final report is written at the end of the project.

**Main results (v3, Paris; numbers from `results/results.json`):**
- **No sign that real heating rises with the label** (weather response per m² C 27 … G 26 kWh), while the DPE predicts
  ×2.8 from C to G. The rise the DPE predicts is ruled out, also with the year as the unit of observation (slope −0.01
  [−0.13, 0.11]; 1 = as predicted).
- At a fixed flat size, a difference in predicted heating shows up in the meters at **about 0 over time and about 0.10
  between buildings**, both far below 1. The estimate over time is 0.19 without 2020.
- **The level is approximate:** roughly 27 kWh/m² per normal winter, not pinned down by eight years (60 without 2020, −6
  without 2021; 95% CI [−9, 56] with the year as the unit).
- Heating is **roughly a quarter of metered electricity** (−5% to 54% when one year is left out), against about half
  according to the DPE (66% of its five uses). Enedis load curves by IRIS: 20–40% over 2018–2025 (28–40% before the
  crisis), an order of magnitude.
- Naive estimates were biased by measurement error in the building DPE (a noisy average of a few flats) and by
  confounding with building age. I corrected this with one error model in four implementations (method of moments, own
  EM, SIMEX, split-half IV). Key assumption: the flats with a DPE are a random draw from their building.
- *Predict* (MAE per home, spatial block CV): LightGBM on raw building features 571 kWh, one recalibrated DPE number 880
  (35% better), DPE total + flat size 638, the same LightGBM on the DPE's own outputs 586 (3% better), features and DPE
  outputs together 554. Its 90% conformal intervals cover 88.5–91.4% of held-out buildings in every label. They are 39%
  narrower than those around the one recalibrated DPE number (which cover only 74% in label C) and 16% narrower than those
  around flat size.
- No hidden group of buildings where the DPE works (own-EM mixture of regressions); per-building weather responses
  differ, but nothing observed predicts them at the resolution of annual data.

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
   (roughly 27 kWh/m² per normal winter, no rise with the label) divided by the building's predicted heating per
   m², with a 95% interval for the uncertainty of the city-wide rate between buildings and of the building's flat-DPE
   average. The interval does not cover the choice of years, which matters more (the app says so). It is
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

## Versions
- Tag **`v0-paris-baseline`**: the first iteration (v1 report, Enedis 2024 cross-section, 10,571 buildings):
  measured/predicted falls from 0.99 (C) to 0.53 (G), robust slope ≈ 0.35, GMM with three age/size groups, LightGBM
  35% better than the DPE. Report: `report/main.pdf` (still the v1 report) or `git checkout v0-paris-baseline`.
  Its modules in `src/` are frozen; later work is in `src/v2/` and `src/v3/`.
- `main`: v2 (multi-year panel with weather, measurement-error model) and v3 (size decomposition, heating share,
  heterogeneity, conformal intervals, app). Snapshots of each iteration in `docs/snapshots/`.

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
python -m src.run_all          # ~17 min: download (cached after the first run) -> ... -> report/numbers.tex
cd report && tectonic -X compile main.tex   # or pdflatex main.tex
```

`run_all` covers Paris only. The France results (sections `france` and `france_checks` of `results.json`,
`results/france_*.csv`, `figures/additional/v7_france_map.png`) and the Paris check by year set (`paris_year_check`,
`figures/v7_paris_by_label_years.png`, which reads department 75 of the France files) need the national data and are run
separately, after `run_all`:
```bash
python -m src.v3.france_download all   # about 5 h, 3 GB: DPEs, Enedis and one weather station per department
python -m src.v3.france_join
python -m src.v3.france_model          # pre-specified tests
python -m src.v3.france_checks         # post-hoc checks
python -m src.v3.paris_year_check      # post-hoc, Paris by label
```
Without them, one test is skipped (`test_paris_labels_flat_in_every_single_year_out_set`).

## Layout
| Path | Content |
|---|---|
| `src/` | pipeline modules (`download`, `join`, `descriptive`, `features`, `robust`, `mixture`, `boosting`, `maps`, `report_numbers`, `run_all`) |
| `src/v2/` | Paris v2 modules (multi-year panel, weather, measurement-error model, mixtures, ...); v0 modules in `src/` are frozen at tag `v0-paris-baseline` |
| `src/v3/` | Paris v3 modules (corrected panel θ, size check, heating-share routes, crisis context, heterogeneity, conformal intervals, audit checks, spec table, app table) and the France modules (`france_*`, `paris_year_check`; not in `run_all`) |
| `app/` | Streamlit app: entry `streamlit_app.py`, pages `check.py` and `about.py`, helpers `app_common.py`, own `requirements.txt`; theme in `.streamlit/config.toml` |
| `tests/` | smoke tests of the app (`python -m pytest tests/`) |
| `docs/snapshots/` | one Markdown results snapshot per iteration (the log the final report is built from) |
| `feasibility/` | original feasibility scripts and report (kept unchanged) |
| `data/raw`, `data/processed` | downloaded and derived data (git-ignored, except the app's `app_buildings.parquet`) |
| `results/` | `results.json` (every number in the report) and small CSVs |
| `figures/` | PNG figures (300 dpi); the report plan in `docs/snapshots/v3_paris.md` says which are main text and appendix |
| `report/` | LaTeX report (`main.tex`, `main.pdf`: still the v1 report until the final one replaces it) and the generated macros `numbers.tex` |
| `docs/` | research plan, decision log, spec table, independent audit, snapshots |
