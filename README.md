# Do French energy labels predict real consumption? The prebound effect in Paris apartment buildings

Advanced Machine Learning project (DSBA M2, CentraleSupélec).

**60-second pitch.** France's energy label (DPE) is now used to ban F/G flats from the rental market and to size
renovation subsidies. But is the label's predicted consumption close to what people actually use? We join ~10,000
electrically heated Paris apartment buildings' DPEs with Enedis metered electricity (kWh per home) and test the
*prebound effect*: bad labels using far less than predicted. Methods: robust regression (OLS vs Huber vs median),
a Gaussian mixture model (K by BIC) to separate normal from low-occupancy buildings, and LightGBM with
arrondissement-grouped CV + SHAP to see what the label misses.

**Current state (v2, Paris 2018–2025):** see the iteration snapshot [`docs/snapshots/v2_paris.md`](docs/snapshots/v2_paris.md).
On average only about a third to a half of the heating the DPE predicts shows up in the meters (G buildings: a sixth to
a fifth), and only 5–10% of *differences* in predicted heating between buildings materialise. The report is written at
the end of the project; iterations are logged as snapshots plus `docs/DECISIONS.md`.

**v1 results** (10,571 buildings, Enedis 2024; v1 report in [`report/main.pdf`](report/main.pdf)):
- Measured/predicted falls from 0.99 (label C) to 0.53 (G); measured use is flat at ~3 MWh per home from D to G.
  From A/B to G the DPE predicts +296% per m², metered use rises +37%.
- Robust regression slope ≈ 0.35 (≈ 0.49 after correcting for attenuation); once flat size is controlled, the
  DPE's predicted intensity carries no positive signal.
- The mixture model finds three groups that differ by building age and flat size (not vacancy); the prebound holds in each.
- LightGBM on raw building features beats the recalibrated DPE prediction by 35% (MAE, spatial block CV);
  SHAP: the DPE over-predicts most in old, poorly insulated, high-ceilinged buildings.

Every number comes from `results/results.json`; the report reads them through `report/numbers.tex`.

## Data
- ADEME `dpe03existant`: DPEs of existing homes since July 2021 (open data, data-fair API).
- Enedis "consommation annuelle résidentielle par adresse", 2024 (open data, data-fair API).

Raw and processed data are not committed; the pipeline downloads them.

## Reproduce
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.run_all          # ~7 min: download (cached after the first run) -> ... -> report/numbers.tex
cd report && tectonic -X compile main.tex   # or pdflatex main.tex
```

## Layout
| Path | Content |
|---|---|
| `src/` | pipeline modules (`download`, `join`, `descriptive`, `features`, `robust`, `mixture`, `boosting`, `maps`, `report_numbers`, `run_all`) |
| `src/v2/` | Paris v2 modules (multi-year panel, weather, ...); v0 modules in `src/` are frozen at tag `v0-paris-baseline` |
| `docs/snapshots/` | one Markdown results snapshot per iteration (the log the final report is built from) |
| `report/v0/`, `figures/v0/` | frozen v0 report and figures (tag `v0-paris-baseline`) |
| `feasibility/` | original feasibility scripts and report (kept unchanged) |
| `data/raw`, `data/processed` | downloaded and derived data (git-ignored) |
| `results/` | `results.json` (every number in the report) and small CSVs |
| `figures/` | PNG figures (300 dpi) |
| `report/` | LaTeX report (`main.tex`, generated `numbers.tex`, `main.pdf`) |
| `docs/` | research plan and decision log |
