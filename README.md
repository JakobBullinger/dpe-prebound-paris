# Do French energy labels predict real consumption?

**[Report (PDF, 5 pages)](report/main.pdf)** · [Method notes](docs/METHODS.md) · [App](#check-a-building) · [Run the code](#run-it)

Individual project, Advanced Machine Learning (DSBA M2, CentraleSupélec)

**Question.** The French energy label (DPE) decides which flats may still be rented out and how renovation subsidies are
sized. Does the heating it predicts actually happen? I compared the labels of 10,571 electrically heated apartment
buildings in Paris with their electricity meters (2018–2025) and the weather.

**Answer.** Not in the way the label suggests. From label C to G, the DPE predicts 2.8 times more heating per m². The meters show
no sign of such a rise.

<p align="center"><img src="figures/v3_size_by_label.png" width="500" alt="Predicted heating per m² rises from 58 (C) to 164 kWh (G); measured weather-driven use stays between 24 and 32 kWh in every label"></p>

| What I asked | What I found |
|---|---|
| **Does real heating rise with the label?** | No sign of it: 27 kWh/m² in C, 26 in G. The predicted rise is ruled out (slope −0.01 [−0.13, 0.11]; 1 = as predicted). |
| **Can data beat the DPE?** | LightGBM on building features has a 35% lower error than the recalibrated DPE, but only 3% lower than the same model on the DPE's own outputs. |
| **Why does the prediction fail?** | Not because of outliers, noisy DPE averages or a hidden group of buildings. The response to cold winters follows floor area. |
| **What stays open?** | The level of heating. Roughly 27 kWh/m² per normal winter, but 60 without 2020 and −6 without 2021. |

**Methods.** Robust regression, measurement-error correction (method of moments, own EM), mixture of regressions (own EM), panel
model with weather, LightGBM with spatial cross-validation, SHAP, conformal intervals. The hypotheses, written before the analysis,
are in the [research plan](docs/RESEARCH_PLAN.md). The [specification table](docs/spec_table.md) shows how the central estimates
moved. Every number comes from [`results/results.json`](results/results.json), which the code writes.

## Check a building

The Streamlit app compares the label of a Paris building with its metered use and with similar buildings.

| All 10,571 buildings | One building |
|---|---|
| ![Map of Paris, one dot per building, coloured by metered divided by predicted use](docs/app_map.png) | ![311 Rue de Vaugirard, label E: 42% less electricity than the DPE predicts](docs/app_building.png) |

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py    # works from a fresh clone, the app's data table is included
```

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.12
pip install -r requirements.txt
python -m src.run_all                                # about 17 min, plus the first download
python -m pytest tests/
cd report && tectonic -X compile main.tex            # or pdflatex main.tex (twice)
```

<details>
<summary><b>France modules</b> (separate, needed for one figure of the report)</summary>

`run_all` covers Paris only. The modules in `src/france/` need the data of all departments (about 5 h and 3 GB to download). The
figure `v7_paris_by_label_years` depends on them: it is about Paris, but it reads department 75 of the national files. After
`run_all`:

```bash
python -m src.france.download all
python -m src.france.join
python -m src.france.model               # zone models
python -m src.france.checks              # additional checks
python -m src.france.paris_year_check    # figures/v7_paris_by_label_years.png
```
</details>

<details>
<summary><b>Folders</b></summary>

| Path | Content |
|---|---|
| `src/data/` | downloads, address join, multi-year panel, weather, building features |
| `src/predict/` | LightGBM against the DPE, prediction intervals |
| `src/explain/` | robust regression, mixtures, weather response, measurement error, size decomposition |
| `src/checks/` | robustness checks, planned against final specifications |
| `src/report/` | maps, LaTeX numbers, table for the app |
| `src/france/` | national check, not part of `run_all` |
| `figures/` | the six figures of the report; all others in `figures/additional/` |
| `results/`, `report/`, `docs/` | numbers and tables, LaTeX report, plan and method notes |
| `app/`, `tests/` | Streamlit app and its tests |

The tag `v0-paris-baseline` marks the first version.
</details>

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
