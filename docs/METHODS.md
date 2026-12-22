# Method notes

The main choices behind the results, and what did not work. How each central estimate moved is in
[`spec_table.md`](spec_table.md). All numbers come from `results/results.json`.

## Data
- **Final energy, not primary.** Meters record final energy, so I compare them with the DPE's final energy for its five uses.
- **Join by address.** Enedis has no building identifier, so I match on district, house number and cleaned street name. A first
  version lost all addresses with "bis" or "ter". After the fix, 80.5% of the electrically heated flats match.
- **Sample.** Buildings with at least three electric DPEs in which almost all flats heat with electricity. They have better labels
  and fewer old buildings than all electric flats in Paris, so the results do not describe every Paris flat.
- **Use per home.** Enedis published fewer homes in 2022 and 2023. Use per home is stable against this, total use is not.

## Predict
- **Fair baselines.** The raw DPE over-predicts, so I also recalibrate it. LightGBM on building features beats the recalibrated
  DPE by 35%, but the same model on the DPE's own outputs by only 3%.
- **Spatial cross-validation.** I expected random folds to leak location. They hardly do, because location adds nothing here.
- **Mixture model.** A Gaussian mixture gave three groups by age and size, and no group of empty homes. It also grouped buildings by
  level, not by how they respond to the prediction, so I replaced it with a mixture of regressions.

## Explain
- **Trimming was misleading.** Cutting the tails of measured use lowers every slope, because it selects on the outcome. I do not
  interpret it and use robust losses instead.
- **Noisy DPE averages.** A building's DPE is the mean of a few flats, which pulls slopes towards zero. My first correction ignored
  that these flats are a large share of the building and corrected too much. The final one accounts for it.
- **The energy crisis looked like weather.** Use fell by about the same percentage everywhere after 2022, when winters were also
  milder. In kWh the drop is larger where predicted heating is higher, so the first panel models overstated the response (0.56 and
  0.25). Separate building levels before and after 2022 give 0.10, and 0.15 after the noise correction.
- **Size, not label.** With flat surface in the model, the response to predicted heating falls to about 0 over time and stays at 0.10
  between buildings. The response to cold winters follows floor area.

## What remains uncertain
- **The level of heating.** 2020 and 2021 carry 88% of the usable weather variation. The estimate of 27 kWh/m² becomes 60 without
  2020 and −6 without 2021. The missing rise with the label holds in every set of years I tried.
- **France.** The north looks like Paris, but the west responds less than the Mediterranean, which heating cannot explain. I
  therefore do not rank climate zones, and the app covers Paris only.
- **Choices after a result.** 12 of 17 specification choices were made after seeing a result. The two largest brought the two
  routes closer together, so their agreement is not independent proof.
