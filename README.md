# Do French energy labels predict real consumption?

Individual project, Advanced Machine Learning (DSBA M2, CentraleSupélec). **[Read the report (PDF)](report/main.pdf)**

**Question.** The French energy label (DPE) decides which flats may still be rented out and how renovation subsidies are
sized. Does the heating it predicts actually happen? I compared the labels of 10,571 electrically heated apartment
buildings in Paris with their metered electricity (Enedis, 2018–2025) and the weather.

**Main result.** From label C to G, the DPE predicts 2.8 times more heating per m². The meters show no sign of such a rise.

<img src="figures/v3_size_by_label.png" width="480" alt="Predicted heating per m² rises from 58 (C) to 164 kWh (G); measured weather-driven use stays between 24 and 32 kWh in every label">

- **Label:** the weather-driven use per m² is 27 kWh in C and 26 kWh in G. The rise the DPE predicts is ruled out, also when
  the year is the unit of observation (slope −0.01 [−0.13, 0.11]; 1 = as predicted).
- **Level:** roughly 27 kWh/m² per normal winter, but eight years do not pin it down (60 without 2020, −6 without 2021).
- **Prediction:** LightGBM on raw building features has a 35% lower error than one recalibrated DPE number (spatial
  cross-validation), but only 3% lower than the same model on the DPE's own outputs.

Every number comes from [`results/results.json`](results/results.json), which the code writes. What I decided and why, including
what failed and what I chose after seeing a result: [`docs/DECISIONS.md`](docs/DECISIONS.md) and
[`docs/spec_table.md`](docs/spec_table.md). Hypotheses written before the analysis:
[`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md).

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.12
pip install -r requirements.txt
python -m src.run_all                                # about 17 min, plus the first download
python -m pytest tests/
cd report && tectonic -X compile main.tex            # or pdflatex main.tex (twice)
```

**France (separate).** `run_all` covers Paris only. The modules in `src/france/` need the data of all departments (about 5 h and
3 GB to download). One figure of the report depends on them, `v7_paris_by_label_years`: it is about Paris, but it reads
department 75 of the national files. After `run_all`:

```bash
python -m src.france.download all
python -m src.france.join
python -m src.france.model               # tests fixed before the results
python -m src.france.checks              # checks added afterwards
python -m src.france.paris_year_check    # figures/v7_paris_by_label_years.png
```

**App.** `streamlit run app/streamlit_app.py` looks up a Paris building and compares its label with its metered use
([screenshot](docs/app_screenshot.png)). It works from a fresh clone, because its small data table is committed.

## Folders

| Path | Content |
|---|---|
| `src/data/` | downloads, address join, multi-year panel, weather, building features |
| `src/predict/` | LightGBM against the DPE, prediction intervals |
| `src/explain/` | robust regression, mixtures, weather response, measurement error, size decomposition |
| `src/checks/` | robustness checks, planned against final specifications |
| `src/report/` | maps, LaTeX numbers, table for the app |
| `src/france/` | national check, not part of `run_all` |
| `figures/` | the six figures of the report; all others in `figures/additional/` |
| `results/`, `report/`, `docs/` | numbers and tables, LaTeX report, plan and decision log |
| `app/`, `tests/` | Streamlit app and its tests |

The tag `dev-history` keeps the full development history (iteration notes, audit, feasibility study), the tag
`v0-paris-baseline` the first version.

## Data and licences

| Source | Used for | Licence |
|---|---|---|
| [ADEME, DPE of existing homes since July 2021](https://data.ademe.fr/datasets/dpe03existant) | labels, predicted use, building features | Licence Ouverte 2.0 |
| [Enedis, yearly residential electricity by address](https://opendata.enedis.fr/datasets/consommation-annuelle-residentielle-par-adresse) and by IRIS | metered use, external check | Licence Ouverte 2.0 |
| [Météo-France, daily climate data](https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-quotidiennes/) | heating degree days | Licence Ouverte 2.0 |
| [Ville de Paris, arrondissements](https://opendata.paris.fr/explore/dataset/arrondissements/) | maps | ODbL |

The pipeline downloads the data. Only the app's table (`data/processed/app_buildings.parquet`) is committed.

## Use of AI

I used AI assistants (Anthropic's Claude and Claude Code) for research (literature and data sources), for mathematics and code,
for the analysis, and for drafting and rephrasing the texts. I chose the topic and the direction, decided on the main steps, and
take responsibility for the content. This is the same declaration as in the report.
