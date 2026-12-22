"""Post-hoc check (after V7): is the Paris by-label pattern (R1b, figure v3_size_by_label) robust to the set of years?

V7's checks showed that the Paris intensity realisation given size is ~0 with all years but 0.19 [0.08, 0.31] without
2020. Here the R1b by-label model (weather response per m2 for each label C-G, surface x d_t x 1[label], same FE and FPC
moment correction) is re-estimated with one change at a time: each year left out, without 2020 and 2021, 2018-2021
only, 2022-2025 only, + surface x COVID (2020-21).
Summary per variant: slope of the five label responses on the DPE's median predicted heating per m2 of the label
(kWh/m2 of response per kWh/m2 predicted; 0 = flat, 1 = the response scales fully with the DPE), CI from the same
building bootstrap replicates. Paris = department 75 of the France files, asserted to reproduce size_check.by_label.
Outputs: results/paris_year_check.csv, figures/v7_paris_by_label_years.png, section "paris_year_check".
"""
import json

import numpy as np
import pandas as pd

from src import results_io
from src.config import RESULTS, SEED
from src.plotstyle import OKABE_ITO, plt, save
from src.v2.config import ENEDIS_YEARS
from src.v2.thermo import LABELS
from src.v3.france_model import est, prepare, sums, weather


def variants(d: pd.DataFrame) -> dict:
    allrows = np.ones(len(d), bool)
    v = {"all years": (allrows, False)}
    for y in ENEDIS_YEARS:
        v[f"without {y}"] = ((d.year != y).to_numpy(), False)
    v |= {"without 2020 and 2021": ((~d.year.isin([2020, 2021])).to_numpy(), False),
          "2018-2021 only": ((d.year <= 2021).to_numpy(), False), "2022-2025 only": ((d.year >= 2022).to_numpy(), False),
          "+ surface x COVID": (allrows, True)}
    return v


def main() -> None:
    dju, ref, _ = weather()
    d, O3, m = prepare("75", dju["75"], ref["75"])
    d = d[d.label.isin(LABELS)].reset_index(drop=True)
    pred = m.groupby("label").intensity.median().loc[LABELS].to_numpy()
    pub = json.loads((RESULTS / "results.json").read_text())["size_check"]["by_label"]
    pc = pred - pred.mean()
    rows = []
    for name, (mask, covid) in variants(d).items():
        dd = d[mask].reset_index(drop=True)
        regs = [("surf_m", 1, "dn", (dd.label == x).to_numpy()) for x in LABELS]
        if covid:
            regs.append(("surf_m", 1, "covid", None))
        b, lo, hi, r = est(sums(dd, O3, regs), np.random.default_rng(SEED))
        slope = lambda c: float(pc @ c[:5] / (pc @ pc))  # OLS slope of the label responses on predicted intensity
        sr = np.array([slope(x) for x in r])
        row = {"check": name, "slope_on_predicted": slope(b), "slope_ci_lo": np.percentile(sr, 2.5),
               "slope_ci_hi": np.percentile(sr, 97.5), "G_minus_C": b[4] - b[0],
               "G_minus_C_ci_lo": np.percentile(r[:, 4] - r[:, 0], 2.5),
               "G_minus_C_ci_hi": np.percentile(r[:, 4] - r[:, 0], 97.5)}
        for k, lab in enumerate(LABELS):
            row |= {lab: b[k], f"{lab}_ci_lo": lo[k], f"{lab}_ci_hi": hi[k]}
        rows.append(row)
    t = pd.DataFrame(rows)
    for k, lab in enumerate(LABELS):
        assert abs(t.loc[0, lab] - pub[lab]["coef"]) < 1e-3, (lab, t.loc[0, lab], pub[lab]["coef"])
    t.to_csv(RESULTS / "paris_year_check.csv", index=False)
    fig(t, pred)
    results_io.update("paris_year_check", {
        "post_hoc": True, "pred_heat_intensity_median": dict(zip(LABELS, pred.tolist())),
        "rows": t.set_index("check").to_dict(orient="index")})
    pd.set_option("display.width", 220)
    print(t[["check", *LABELS, "slope_on_predicted", "slope_ci_lo", "slope_ci_hi", "G_minus_C"]].round(2).to_string(index=False))


def fig(t: pd.DataFrame, pred: np.ndarray) -> None:
    f, ax = plt.subplots(figsize=(3.6, 2.7))
    x = np.arange(len(LABELS))
    for (name, c, mk, off) in (("all years", OKABE_ITO["blue"], "o", -0.2), ("without 2020", OKABE_ITO["vermillion"], "s", 0.0),
                               ("without 2021", OKABE_ITO["green"], "D", 0.2)):
        r = t[t.check == name].iloc[0]
        b = np.array([r[lab] for lab in LABELS])
        e = [b - np.array([r[f"{lab}_ci_lo"] for lab in LABELS]), np.array([r[f"{lab}_ci_hi"] for lab in LABELS]) - b]
        ax.errorbar(x + off, b, yerr=e, fmt=mk, color=c, ms=3, lw=0.9, capsize=0,
                    label=f"{name} (slope {r.slope_on_predicted:.2f})")
    ax.plot(x, pred, "_", color="black", ms=10, mew=1.2, label="DPE: predicted heating per m²")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xticks(x, LABELS)
    ax.set_xlabel("DPE label of the building")
    ax.set_ylabel("kWh per m² per normal winter")
    ax.legend(frameon=False, fontsize=5.5, loc="upper left")
    save(f, "v7_paris_by_label_years")


if __name__ == "__main__":
    main()
