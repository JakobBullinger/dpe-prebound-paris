"""T2: descriptive prebound. Measured (Enedis) vs predicted (DPE final energy) kWh per home by label, and the
measured/predicted ratio next to the German prebound curve (Sunikka-Blank & Galvin 2012):

    P% = 100 [1.2 - 1.3 / (1 + EPR/500)],   ratio = measured / calculated = 1 - P/100,

with EPR the calculated energy in kWh/m2/yr. My EPR is the DPE's final 5-use energy per m2 (building median).
Note that Enedis also meters appliances and cooking, which the DPE's 5 uses leave out (H2, see T3).

Outputs: results/prebound_by_label.csv, results/ratio_by_epr_bin.csv, figures/additional/prebound_by_label.*,
figures/ratio_vs_german_curve.*, section "descriptive" of results/results.json.
"""
import numpy as np
import pandas as pd

from src import results_io
from src.config import PROCESSED, RESULTS, SEED
from src.plotstyle import HALF_WIDTH, OKABE_ITO, plt, save

LABELS = list("ABCDEFG")
MIN_N_LABEL = 100  # labels with fewer buildings (A, B) are shown in the table but not interpreted
N_BOOT = 2000
N_EPR_BINS = 20


def german_ratio(epr):
    return 1 - (1.2 - 1.3 / (1 + np.asarray(epr, dtype=float) / 500))


def boot_median_ci(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    meds = np.median(x[idx], axis=1)
    return tuple(np.percentile(meds, [2.5, 97.5]))


def by_label(b: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for lab in LABELS:
        s = b[b.label == lab]
        if s.empty:
            continue
        lo, hi = boot_median_ci(s.ratio.to_numpy(), rng)
        rows.append({
            "label": lab, "n": len(s),
            "pred_kwh_median": s.pred_kwh.median(), "meas_kwh_median": s.meas_kwh.median(),
            "meas_kwh_q25": s.meas_kwh.quantile(.25), "meas_kwh_q75": s.meas_kwh.quantile(.75),
            "pred_kwh_q25": s.pred_kwh.quantile(.25), "pred_kwh_q75": s.pred_kwh.quantile(.75),
            "pred_kwh_m2_median": s.pred_kwh_m2.median(),
            "meas_kwh_m2_median": (s.meas_kwh / s.surface_m2).median(),
            "ratio_median": s.ratio.median(), "ratio_ci_lo": lo, "ratio_ci_hi": hi,
            "german_ratio_at_median_epr": float(german_ratio(s.pred_kwh_m2.median())),
            "surface_m2_median": s.surface_m2.median(),
        })
    return pd.DataFrame(rows).set_index("label")


def cae_comparison(b: pd.DataFrame, rng: np.random.Generator) -> dict:
    """CAE Focus 103 headline: % increase in consumption per m2 from A/B to G, predicted vs observed.
    CAE: +560% predicted vs ~+86% observed (collective +110%, individual +27%; January 2024;
    at most +127% observed in the May 2024 addendum), from bank spending in euros
    converted to primary kWh (electricity coefficient 2.3). Mine: metered final kWh per m2 (Enedis per home /
    median DPE surface) vs the DPE's final (and, for reference, primary) kWh per m2. A and B are pooled (few buildings)."""
    b = b.assign(meas_m2=b.meas_kwh / b.surface_m2)
    groups = {"AB": b[b.label.isin(["A", "B"])], "C": b[b.label == "C"], "G": b[b.label == "G"]}
    out = {f"n_{k}": len(v) for k, v in groups.items()}
    for ref in ["AB", "C"]:
        lo_g, hi_g = groups[ref], groups["G"]
        for col, name in [("pred_kwh_m2", "pred_final"), ("pred_ep_m2", "pred_primary"), ("meas_m2", "meas")]:
            for stat in ["median", "mean"]:
                out[f"{ref}_to_G_{name}_{stat}_change"] = getattr(hi_g[col], stat)() / getattr(lo_g[col], stat)() - 1
                out[f"{ref}_{name}_{stat}_kwh_m2"] = getattr(lo_g[col], stat)()
                out[f"G_{name}_{stat}_kwh_m2"] = getattr(hi_g[col], stat)()
        # bootstrap CI of the change in medians (resample buildings within each group)
        x, y = lo_g.meas_m2.to_numpy(), hi_g.meas_m2.to_numpy()
        bx = np.median(x[rng.integers(0, len(x), (N_BOOT, len(x)))], axis=1)
        by = np.median(y[rng.integers(0, len(y), (N_BOOT, len(y)))], axis=1)
        out[f"{ref}_to_G_meas_median_change_ci"] = list(np.percentile(by / bx - 1, [2.5, 97.5]))
    out["AB_to_G_observed_share_of_predicted_increase"] = (out["AB_to_G_meas_median_change"]
                                                           / out["AB_to_G_pred_final_median_change"])
    out["cae_observed_share_of_predicted_increase"] = 0.86 / 5.60
    out["cae_reference"] = {"pred_change": 5.60, "obs_change": 0.86, "obs_change_collective": 1.10,
                            "obs_change_individual": 0.27, "source": "CAE Focus 103 (Jan 2024)"}
    return out


def by_epr_bin(b: pd.DataFrame) -> pd.DataFrame:
    b = b.assign(bin=pd.qcut(b.pred_kwh_m2, N_EPR_BINS))
    t = b.groupby("bin", observed=True).agg(n=("ratio", "size"), epr_median=("pred_kwh_m2", "median"),
                                            ratio_median=("ratio", "median"),
                                            ratio_q25=("ratio", lambda r: r.quantile(.25)),
                                            ratio_q75=("ratio", lambda r: r.quantile(.75)))
    t["german_ratio"] = german_ratio(t.epr_median)
    return t.reset_index(drop=True)


def fig_by_label(t: pd.DataFrame) -> None:
    t = t[t.n >= MIN_N_LABEL]
    x = np.arange(len(t))
    fig, ax = plt.subplots(figsize=HALF_WIDTH)
    for col, name, colour, dx, marker in [("pred", "Predicted (DPE, final energy)", OKABE_ITO["vermillion"], -0.12, "s"),
                                          ("meas", "Measured (Enedis)", OKABE_ITO["blue"], 0.12, "o")]:
        med = t[f"{col}_kwh_median"]
        err = [med - t[f"{col}_kwh_q25"], t[f"{col}_kwh_q75"] - med]
        ax.errorbar(x + dx, med / 1000, yerr=np.array(err) / 1000, fmt=marker, color=colour, ms=4, capsize=2,
                    lw=1, label=name)
    for xi, (_, r) in zip(x, t.iterrows()):
        ax.annotate(f"{r.ratio_median:.2f}", (xi, 0.35), ha="center", fontsize=7, color=OKABE_ITO["black"])
    ax.text(x.mean(), 0.85, "median measured / predicted", ha="center", fontsize=6.5, color=OKABE_ITO["grey"])
    ax.set_xticks(x, t.index)
    ax.set_ylim(0, None)
    ax.set_xlabel("DPE label (building mode)")
    ax.set_ylabel("Final energy per home (MWh/yr)")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "prebound_by_label")


def fig_vs_german(tb: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=HALF_WIDTH)
    ax.fill_between(tb.epr_median, tb.ratio_q25, tb.ratio_q75, color=OKABE_ITO["sky"], alpha=0.35, lw=0,
                    label="Paris: interquartile range")
    ax.plot(tb.epr_median, tb.ratio_median, "o-", color=OKABE_ITO["blue"], ms=3, lw=1,
            label="Paris: median (20 bins)")
    e = np.linspace(50, 260, 200)
    ax.plot(e, german_ratio(e), "--", color=OKABE_ITO["vermillion"], lw=1.2,
            label="Germany (Sunikka-Blank & Galvin 2012)")
    ax.axhline(1, color=OKABE_ITO["grey"], lw=0.6, ls=":")
    ax.set_xlabel("Predicted final energy, DPE (kWh/m²/yr)")
    ax.set_ylabel("Measured / predicted")
    ax.set_xlim(50, 260)
    ax.set_ylim(0, 1.6)
    ax.legend(frameon=False, loc="upper right")
    save(fig, "ratio_vs_german_curve")


def main() -> None:
    rng = np.random.default_rng(SEED)
    b = pd.read_parquet(PROCESSED / "buildings.parquet")
    t = by_label(b, rng)
    cae = cae_comparison(b, rng)
    tb = by_epr_bin(b)
    t.to_csv(RESULTS / "prebound_by_label.csv")
    tb.to_csv(RESULTS / "ratio_by_epr_bin.csv", index=False)
    fig_by_label(t)
    fig_vs_german(tb)

    main_labels = t[t.n >= MIN_N_LABEL]
    first, last = main_labels.index[0], main_labels.index[-1]
    pred_change = main_labels.pred_kwh_median[last] / main_labels.pred_kwh_median[first] - 1
    meas_change = main_labels.meas_kwh_median[last] / main_labels.meas_kwh_median[first] - 1
    pred_change_m2 = main_labels.pred_kwh_m2_median[last] / main_labels.pred_kwh_m2_median[first] - 1
    meas_change_m2 = main_labels.meas_kwh_m2_median[last] / main_labels.meas_kwh_m2_median[first] - 1
    gap_to_german = (tb.ratio_median - tb.german_ratio)

    # Robustness subset from T1 (0.3 <= DPE coverage <= 1.5)
    ok = b[b.coverage_ok]
    results_io.update("descriptive", {
        "n_buildings": len(b),
        "min_n_label_interpreted": MIN_N_LABEL,
        "by_label": t.to_dict(orient="index"),
        "labels_compared": [first, last],
        "pred_change_first_to_last_label": pred_change,
        "meas_change_first_to_last_label": meas_change,
        "pred_change_per_m2_first_to_last_label": pred_change_m2,
        "meas_change_per_m2_first_to_last_label": meas_change_m2,
        "spearman_meas_pred_per_home": b[["meas_kwh", "pred_kwh"]].corr("spearman").iat[0, 1],
        "spearman_meas_pred_per_m2": pd.concat([b.meas_kwh / b.surface_m2, b.pred_kwh_m2], axis=1)
        .corr("spearman").iat[0, 1],
        "share_buildings_ratio_lt_1": (b.ratio < 1).mean(),
        "ratio_median_all": b.ratio.median(),
        "epr_bins": tb.to_dict(orient="list"),
        "epr_where_paris_crosses_1": float(np.interp(1, tb.ratio_median[::-1], tb.epr_median[::-1])),
        "german_curve_crosses_1_at_epr": 500 * (1.3 / 1.2 - 1),
        "mean_gap_paris_minus_german_ratio": gap_to_german.mean(),
        "gap_paris_minus_german_low_epr_bin": gap_to_german.iloc[0],
        "gap_paris_minus_german_high_epr_bin": gap_to_german.iloc[-1],
        "ratio_median_by_label_coverage_ok": ok.groupby("label").ratio.median().to_dict(),
        "cae_comparison": cae,
    })
    pd.set_option("display.width", 200)
    print(t.round(2).to_string())
    print(tb.round(2).to_string())
    print(f"{first}->{last}: predicted {pred_change:+.0%}, measured {meas_change:+.0%} per home; "
          f"per m2 predicted {pred_change_m2:+.0%}, measured {meas_change_m2:+.0%}")
    for k, v in cae.items():
        print(k, np.round(v, 3) if not isinstance(v, dict) else v)


if __name__ == "__main__":
    main()
