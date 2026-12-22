# Research plan: Do French energy labels predict real consumption in apartment buildings?

Advanced Machine Learning (DSBA M2, CentraleSupélec), individual project.

## 1. Research question

**Main question:** Does the *prebound effect* (homes with bad energy labels use far less energy than their label predicts)
also hold in **electrically heated apartment buildings in Paris**, measured directly in **kWh** (Enedis meters)
rather than inferred from bank spending?

**Why it matters:** Since July 2021 the DPE is calculation-only (3CL) and drives policy: F/G flats are being banned
from the rental market, and renovation subsidies are sized on DPE savings. If real use does not follow the label,
renovation savings and rental-ban impacts are overstated.

**Positioning (prior work):**
- Sunikka-Blank & Galvin (2012), ~3,400 German homes: on average 30% below the calculated demand; the gap grows with
  the rating (17% at 150, 40% at 300, 60% at 500 kWh/m²a); rebound (above the calculation) for very efficient homes.
- CAE Focus n°103 (Astier, Fack, Salem et al., Jan 2024): 178,110 Crédit Mutuel households × post-2021 DPEs. The DPE predicts
  +560% consumption from A/B to G, observed only +86% (at most +127% in the addendum of May 2024). About 2/3 of the gap is behaviour and 1/3 is DPE error. The gradient
  is steeper in collective (+110%) than in individual homes (+27%).
  **Gaps I fill:** (a) they converted euros to kWh with average prices; I use metered kWh; (b) they
  match single homes by address, which the authors name as a source of possible errors in collective buildings; I use the
  metered total of whole buildings (10+ homes). *Corrected later: about three quarters of their homes are in collective housing (137,310 of 178,110);
  the first version of this plan said that they relied on individual homes.*
- CAE Focus n°105 (2024): bunching of DPE scores just below label thresholds (~3–4% of pre-2021 DPEs nudged).

## 2. Hypotheses (written before the analysis)

- **H1 (prebound):** The ratio measured/predicted (final energy) falls with the label from C to G; in a regression of
  measured on predicted consumption, the slope is clearly < 1.
- **H2 (rebound / baseline):** For good labels the measured use exceeds the prediction, partly because Enedis also counts
  appliances and cooking (not in the DPE's 5 uses). After subtracting a plausible baseline, does a prebound remain?
- **H3 (heterogeneity):** The buildings are not one population: a mixture model will separate "normal" buildings from
  low-occupancy/vacant and over-consuming groups, and the prebound is partly a vacancy effect.
- **H4 (what the label misses):** A boosting model on DPE building features predicts measured kWh better than the DPE's
  own prediction; SHAP shows which features the DPE mis-weights (flat size, construction period, insulation, arrondissement).
- **H5 (optional):** Label bunching at the E/F and F/G thresholds is small in Paris electric flats (the feasibility check
  suggests this). One figure, reported honestly even if null.

## 3. Data

| Source | What | Access |
|---|---|---|
| ADEME `dpe03existant` (DPE existing homes since July 2021) | one certificate per flat: label, `conso_5_usages_ef` (final kWh/yr), per m², heating energy & installation type, surface, construction period, insulation, BAN address + Lambert-93 coordinates | data-fair API, Paris = 874,781 DPEs (372k electric heating) |
| Enedis "consommation annuelle résidentielle par adresse" | per address (≥10 homes): number of homes, total and mean MWh per home, IRIS code | data-fair API, 2018–2025, ~50k Paris addresses per year |

**Unit of analysis:** the building (Enedis address). DPEs of its flats are aggregated (median per-flat final kWh, label mode,
shares of electric heating, individual installation, electric hot water, DPE coverage = n_DPE / n_homes).

**Main sample (feasibility):** Enedis 2024 × electric flat DPEs, ≥3 DPEs, individual electric heating and hot water,
≥90% of the DPEs at the address electric → **10,173 buildings**. First look: measured/predicted 0.98 (C) → 0.53 (G);
measured flat at ~3,000 kWh/home from D to G; Spearman 0.50.

## 4. Analysis pipeline

1. **Data and join quality:** Rebuild the join from the feasibility scripts for all Enedis years. Report the match rate,
   the filters, and how the matched sample differs from all Paris DPEs (selection bias). *Decision point: filter thresholds.*
2. **Descriptive prebound:** Ratio by label, measured vs predicted scatter, comparison with the German curve and CAE numbers.
3. **Robust regression:** measured ~ predicted (+ covariates), OLS vs Huber/IRLS vs
   quantile (median) regression. Show how vacancy/second-home outliers pull OLS. The intercept is the appliance baseline.
   Sensitivity to an external baseline of 1.5–2.5 MWh/home.
4. **Mixture model:** A GMM on (log ratio, log measured per home)
   or on the robust-regression residuals; number of components by BIC + stability across seeds. Interpret the components
   (vacancy? under-heating? over-consumers?). Map where they are.
5. **Boosting:** LightGBM/XGBoost predicting measured kWh/home from DPE
   features, **spatially grouped CV by arrondissement/IRIS**, Optuna tuning.
   Compare with the DPE prediction alone (MAE, Spearman). SHAP for what the label misses.
6. **(Optional) Robustness:** Other years (2022–23 energy-crisis winter, "sobriété"), coverage ≥30%, 100% electric only,
   baseline assumptions.
7. **(Optional) Bunching:** Score histogram around the thresholds, excess mass just below.
8. **Visuals:** Arrondissement/IRIS maps of measured/predicted and of mixture components; optional Streamlit
   "check a building" page (address → label vs what similar buildings use).

## 5. Likely critical-analysis points

- 5 uses vs total electricity: the "true" ratio is not 1. The baseline is an assumption, so I report a sensitivity analysis.
- Primary vs final energy; the electricity coefficient changes (2.3 → 1.9 on 1 Jan 2026 → 1.7 on 1 Jan 2027). ADEME
  recalculated the DPEs with 1.9; final energy is unaffected.
- Selection: DPEs exist only for flats sold or let since 2021 (median coverage 47%, small rentals over-represented).
- Enedis averages include empty homes and second homes; there is no information on occupants.
- Ecological inference: building averages, not individual flats.
- Correlation, not causation: the label does not "cause" consumption; building and occupant types co-vary.
