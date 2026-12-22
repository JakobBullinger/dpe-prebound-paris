"""R4 (v3): context and caveats for the 2022-2025 drop in electricity use. Descriptive only, no causal claim.

V2 found that use per home fell 10% (2022-23) and 13% (2024-25) net of weather, uniformly across labels. This module
puts that drop next to what else happened in those years, so the report can name the alternative explanations
instead of reading the drop as "households saved":
  (i)   the year-by-year drop within buildings: for each building, log(kWh/home) net of weather at a fixed elasticity
        eps (log kWh - eps * log(DJU_t / DJU_normal)), minus the building's own 2018-21 mean, then averaged by year.
        Each building is compared with itself, so changes in which buildings are valid in 2022-23 (Enedis home-count
        anomaly) cannot move it through composition. Check: the same on buildings valid in all 8 years.
  (ii)  sensitivity to the weather correction: eps over the identified range from R2 (0.17 / 0.25 / 0.39). Post-2022
        winters were milder than 2021, so a larger eps attributes more of the drop to weather.
  (iii) the regulated tariff (TRVE Bleu, residential) and the sobriete plan as a dated timeline (external facts,
        sources below), drawn against (i) at their actual dates. Calendar-year data sit at mid-year.
Outputs: results/crisis_context_by_year.csv, figures/additional/v3_crisis_context.png, section "crisis_context" of results.json.
"""
import json

import numpy as np
import pandas as pd

from src import results_io
from src.config import RESULTS
from src.plotstyle import HALF_WIDTH, OKABE_ITO, plt, save
from src.explain.thermo import add_weather, load_panel

PRE = [2018, 2019, 2020, 2021]

# External timeline (not estimated; amounts as published, average TTC movement of the residential TRVE Bleu).
# Sources: CRE deliberations on the TRVE (2022-01-18, 2023-01-19 press release, 2024-01-18, 2025-01-15);
# economie.gouv.fr / info.gouv.fr (bouclier tarifaire, Jan 2022); ecologie.gouv.fr dossier de presse "plan de
# sobriete energetique" (2022-10-06); impots.gouv.fr (accise 2025); vie-publique.fr (prix de l'electricite).
TIMELINE = [
    {"date": "2022-02-01", "event": "TRVE +4% (bouclier tarifaire: rise capped, electricity excise cut to 1 EUR/MWh; "
                                    "about +35% without it)", "trve_change_pct": 4.0, "kind": "tariff"},
    {"date": "2022-10-06", "event": "Plan de sobriete energetique: -10% energy use by 2024 vs 2019, 19 degC heating; "
                                    "public campaign from 10 Oct 2022", "trve_change_pct": None, "kind": "sobriete"},
    {"date": "2023-02-01", "event": "TRVE +15% (bouclier continued)", "trve_change_pct": 15.0, "kind": "tariff"},
    {"date": "2023-08-01", "event": "TRVE +10% (gradual exit from the bouclier)", "trve_change_pct": 10.0,
     "kind": "tariff"},
    {"date": "2024-02-01", "event": "TRVE +8.6% (Base) / +9.8% (Heures creuses); excise partly restored",
     "trve_change_pct": 8.6, "kind": "tariff"},
    {"date": "2025-02-01", "event": "TRVE about -15% (excise back to 33.70 EUR/MWh)", "trve_change_pct": -15.0,
     "kind": "tariff"},
]


def year_frac(date: str) -> float:
    t = pd.Timestamp(date)
    return t.year + (t.day_of_year - 1) / (366 if t.is_leap_year else 365)


def within_building_change(d: pd.DataFrame, eps: float) -> pd.Series:
    """Mean over buildings of log use net of weather, relative to the building's own 2018-21 mean, by year."""
    ln = np.log(d.kwh_per_home) - eps * np.log(d.dju / d.ref)
    pre_mean = ln.where(d.year.isin(PRE)).groupby(d.key).transform("mean")
    dev = (ln - pre_mean)[pre_mean.notna()]
    return dev.groupby(d.year[pre_mean.notna()]).mean()


def main() -> None:
    r = results_io.load()
    w = r["weather"]
    dju = {int(k): v for k, v in w["dju_by_year"].items()}
    ref = w["dju_normal_1991_2020"]
    d = add_weather(load_panel(), dju, ref).assign(ref=ref)
    d = d[d.kwh_per_home > 0]

    specs = r["avg_robust"]["elasticity_specs"]
    eps = {"low (without 2021)": specs["without 2021"]["elasticity"],
           "main (all 4 pre-crisis years)": specs["all 4 pre-crisis years"]["elasticity"],
           "high (without 2020)": specs["without 2020"]["elasticity"]}

    n_years = d.groupby("key").year.nunique()
    balanced = d[d.key.isin(n_years[n_years == len(dju)].index)]

    rows = {}
    for name, e in eps.items():
        rows[f"all: {name}"] = within_building_change(d, e)
    rows["balanced: main (all 4 pre-crisis years)"] = within_building_change(
        balanced, eps["main (all 4 pre-crisis years)"])
    tab = pd.DataFrame(rows)
    pct = (np.exp(tab) - 1).round(6)
    pct.index.name = "year"
    pct.to_csv(RESULTS / "crisis_context_by_year.csv")

    def block(s: pd.Series, years: list[int]) -> float:
        return float(np.exp(s.loc[years].mean()) - 1)

    summary = {name: {"by_year_pct": {int(y): float(v) for y, v in pct[name].items()},
                      "change_2022_23": block(tab[name], [2022, 2023]),
                      "change_2024_25": block(tab[name], [2024, 2025])} for name in tab.columns}

    pre_dju = np.mean([dju[y] for y in PRE])
    post_dju = np.mean([dju[y] for y in range(2022, 2026)])
    out = {
        "method": "within-building log change net of weather vs own 2018-21 mean; exp(mean)-1",
        "elasticities": eps,
        "series": summary,
        "n_buildings_all": int(d.key.nunique()),
        "n_buildings_balanced": int(balanced.key.nunique()),
        "dju_mean_2018_21": pre_dju,
        "dju_mean_2022_25": post_dju,
        "dju_2021": dju[2021],
        "timeline": TIMELINE,
    }
    results_io.update("crisis_context", out)
    fig_context(pct, eps)
    print(json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items() if kk != "by_year_pct"}
                      for k, v in summary.items()}, indent=1))
    print(pct.round(4).to_string())


def fig_context(pct: pd.DataFrame, eps: dict) -> None:
    fig, ax = plt.subplots(figsize=HALF_WIDTH)
    x = pct.index.to_numpy() + 0.5  # calendar-year data at mid-year
    lo, main, hi = (pct[f"all: {k}"] * 100 for k in eps)
    band_lo, band_hi = np.minimum.reduce([lo, main, hi]), np.maximum.reduce([lo, main, hi])
    ax.fill_between(x, band_lo, band_hi, color=OKABE_ITO["blue"], alpha=0.18, lw=0,
                    label="Range over weather elasticity 0.17–0.39")
    ax.plot(x, main, "o-", color=OKABE_ITO["blue"], ms=3.5, lw=1, label="Use per home net of weather (ε = 0.25)")
    ax.axhline(0, color=OKABE_ITO["grey"], lw=0.6)
    for i, ev in enumerate(TIMELINE):
        t = year_frac(ev["date"])
        if ev["kind"] == "tariff":
            ax.axvline(t, color=OKABE_ITO["vermillion"], lw=0.7, ls=":")
            c = ev["trve_change_pct"]
            lab = f"{c:+.0f}%" if c == round(c) else f"{c:+.1f}%"
            ax.text(t + 0.04, 0.97 if i % 2 == 0 else 0.89, lab.replace("-", "−"), color=OKABE_ITO["vermillion"],
                    fontsize=6, va="top", transform=ax.get_xaxis_transform())
        else:
            ax.axvline(t, color=OKABE_ITO["green"], lw=0.9, ls="--")
            ax.text(t + 0.04, 0.74, "sobriété\nplan", color=OKABE_ITO["green"], fontsize=6, va="top",
                    transform=ax.get_xaxis_transform())
    ax.plot([], [], color=OKABE_ITO["vermillion"], lw=0.7, ls=":", label="Regulated tariff change (TRVE Bleu)")
    ax.set_xlim(2018, 2026)
    ax.set_ylim(-20, 6)
    ax.set_xticks(np.arange(2018, 2027), [""] * 9)  # year boundaries; labels centred on each calendar year
    ax.set_xticks(np.arange(2018, 2026) + 0.5, [str(y) for y in range(2018, 2026)], minor=True)
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_xlabel("Year")
    ax.set_ylabel("Change vs own 2018–21 level (%)\n(building mean, log points → %)")
    ax.legend(frameon=False, loc="lower left", fontsize=6)
    save(fig, "v3_crisis_context")


if __name__ == "__main__":
    main()
