# Do French energy labels predict real consumption? The prebound effect in Paris apartment buildings

Advanced Machine Learning project (DSBA M2, CentraleSupélec).

**60-second pitch.** France's energy label (DPE) is now used to ban F/G flats from the rental market and to size
renovation subsidies. But is the label's predicted consumption close to what people actually use? We join ~10,000
electrically heated Paris apartment buildings' DPEs with Enedis metered electricity (kWh per home) and test the
*prebound effect*: bad labels using far less than predicted. Methods: robust regression (OLS vs Huber vs median),
a Gaussian mixture model (K by BIC) to separate normal from low-occupancy buildings, and LightGBM with
arrondissement-grouped CV + SHAP to see what the label misses.

> Status: work in progress. Results and report will follow.

## Data
- ADEME `dpe03existant`: DPEs of existing homes since July 2021 (open data, data-fair API).
- Enedis "consommation annuelle résidentielle par adresse", 2024 (open data, data-fair API).

Raw and processed data are not committed; the pipeline downloads them.

## Reproduce
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.run_all
```

## Layout
| Path | Content |
|---|---|
| `src/` | pipeline modules (`download`, `join`, `descriptive`, `features`, `robust`, `mixture`, `boosting`, `maps`, `run_all`) |
| `feasibility/` | original feasibility scripts and report (kept unchanged) |
| `data/raw`, `data/processed` | downloaded and derived data (git-ignored) |
| `results/` | `results.json` (every number in the report) and small CSVs |
| `figures/` | PNG figures (300 dpi) |
| `report/` | LaTeX report |
| `docs/` | research plan and decision log |
