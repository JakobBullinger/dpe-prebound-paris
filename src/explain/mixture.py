"""T4: Gaussian mixture on (log predicted, log measured) kWh per home, building level.

- Trim the extreme 0.5 % tails of each axis (trimmed buildings stay in the data as component -1).
- Standardise, fit full-covariance GMMs for K = 1..K_MAX with N_SEEDS seeds each (EM, n_init = 3 per seed).
- Choose K: lowest mean BIC among the K whose solutions are stable across seeds (mean pairwise ARI >= ARI_MIN).
- Refit the chosen K (n_init = 10), order components by median measured/predicted ratio and describe them.
- Key question: does the prebound (ratio falling with the label) remain inside each component?
  Caveat: components are defined partly by measured use, so within-component gradients are descriptive.

Outputs: results/gmm_selection.csv, results/gmm_components.csv, results/gmm_ratio_by_label.csv,
data/processed/buildings_gmm.parquet, figures/additional/gmm_selection.*, figures/additional/gmm_components.*, figures/additional/gmm_map.*,
section "mixture" of results/results.json.
"""
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from src import results_io
from src.config import PROCESSED, RESULTS, SEED
from src.report.maps import choropleths
from src.plotstyle import HALF_WIDTH, OKABE_ITO, plt, save

TRIM = 0.005
K_MAX = 7
N_SEEDS = 10
ARI_MIN = 0.9
LABELS = list("CDEFG")
MIN_N_CELL = 50
CENTRAL = list(range(1, 9)) + [16]
COLOURS = [OKABE_ITO["vermillion"], OKABE_ITO["orange"], OKABE_ITO["blue"], OKABE_ITO["green"],
           OKABE_ITO["purple"], OKABE_ITO["sky"], OKABE_ITO["yellow"]]


def design(b: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = pd.DataFrame({"log_pred": np.log(b.pred_kwh), "log_meas": np.log(b.meas_kwh)})
    lo, hi = X.quantile(TRIM), X.quantile(1 - TRIM)
    keep = ((X >= lo) & (X <= hi)).all(axis=1)
    return X, keep


def select_k(Z: np.ndarray) -> pd.DataFrame:
    rows = []
    for k in range(1, K_MAX + 1):
        bics, labs = [], []
        for s in range(N_SEEDS):
            g = GaussianMixture(k, covariance_type="full", n_init=3, random_state=s).fit(Z)
            bics.append(g.bic(Z))
            labs.append(g.predict(Z))
        ari = np.mean([adjusted_rand_score(a, c) for a, c in itertools.combinations(labs, 2)]) if k > 1 else 1.0
        rows.append({"K": k, "bic_mean": np.mean(bics), "bic_sd": np.std(bics), "bic_min": np.min(bics),
                     "ari_mean": ari})
    t = pd.DataFrame(rows)
    t["delta_bic_vs_best"] = t.bic_mean - t.bic_mean.min()
    return t


def fig_selection(sel: pd.DataFrame, k_star: int) -> None:
    fig, ax = plt.subplots(figsize=HALF_WIDTH)
    ax.plot(sel.K, sel.bic_mean / 1000, "o-", color=OKABE_ITO["blue"], ms=3.5, lw=1)
    ax.set_xlabel("Number of components K")
    ax.set_ylabel("BIC (thousands, mean of 10 seeds)", color=OKABE_ITO["blue"])
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(sel.K, sel.ari_mean, "s--", color=OKABE_ITO["vermillion"], ms=3.5, lw=1)
    ax2.axhline(ARI_MIN, color=OKABE_ITO["vermillion"], lw=0.6, ls=":")
    ax2.set_ylabel("Seed stability (mean pairwise ARI)", color=OKABE_ITO["vermillion"])
    ax2.set_ylim(0, 1.05)
    ax.axvline(k_star, color=OKABE_ITO["grey"], lw=0.8, ls=":")
    ax.annotate(f"chosen K = {k_star}", (k_star + 0.1, ax.get_ylim()[1]), va="top", fontsize=7)
    save(fig, "gmm_selection")


def fig_components(b: pd.DataFrame, comp: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=HALF_WIDTH)
    t = b[b.component == -1]
    ax.scatter(t.pred_kwh / 1000, t.meas_kwh / 1000, s=1.5, color=OKABE_ITO["grey"], alpha=0.5, lw=0,
               label="trimmed (0.5% tails)")
    for c, r in comp.iterrows():
        s = b[b.component == c]
        ax.scatter(s.pred_kwh / 1000, s.meas_kwh / 1000, s=1.5, color=COLOURS[c], alpha=0.35, lw=0, rasterized=True)
        ax.scatter([], [], s=12, color=COLOURS[c],
                   label=f"{r['name']}: n={r.n:,}, ratio {r.ratio_median:.2f}, {r.surface_m2_median:.0f} m²")
    x = np.array([0.8, 20])
    ax.plot(x, x, ":", color=OKABE_ITO["black"], lw=0.8, label="measured = predicted")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 20)
    ax.set_ylim(0.8, 15)
    ax.set_xlabel("Predicted final energy, DPE (MWh/home/yr)")
    ax.set_ylabel("Measured electricity (MWh/home/yr)")
    ax.legend(frameon=False, loc="upper left", fontsize=6, markerscale=1, handletextpad=0.2)
    save(fig, "gmm_components")


def fig_map(b: pd.DataFrame, comp: pd.DataFrame) -> pd.DataFrame:
    s = b[b.component >= 0]
    share = pd.crosstab(s.arrondissement, s.component, normalize="index")
    share.columns = [comp.loc[c, "name"] for c in share.columns]
    titles = [f"{n} ({comp.loc[c, 'ratio_median']:.2f}, {comp.loc[c, 'surface_m2_median']:.0f} m²)"
              for c, n in zip(comp.index, comp.name)]
    fig = choropleths(share, titles, "Share of buildings\nin the arrondissement", cmap="Blues", vmin=0, vmax=0.7)
    save(fig, "gmm_map")
    return share


def main() -> None:
    b = pd.read_parquet(PROCESSED / "buildings.parquet")
    X, keep = design(b)
    mu, sd = X[keep].mean(), X[keep].std()
    Z = ((X[keep] - mu) / sd).to_numpy()

    sel = select_k(Z)
    sel.to_csv(RESULTS / "gmm_selection.csv", index=False)
    stable = sel[sel.ari_mean >= ARI_MIN]
    k_star = int(stable.loc[stable.bic_mean.idxmin(), "K"])
    k_bic = int(sel.loc[sel.bic_mean.idxmin(), "K"])

    g = GaussianMixture(k_star, covariance_type="full", n_init=10, random_state=SEED).fit(Z)
    raw = g.predict(Z)
    post = g.predict_proba(Z).max(axis=1)
    # order components by median ratio (strongest prebound first)
    med_ratio = pd.Series(b.ratio[keep].to_numpy()).groupby(raw).median().sort_values()
    order = {old: new for new, old in enumerate(med_ratio.index)}
    b["component"] = -1
    b.loc[keep, "component"] = [order[c] for c in raw]
    b["posterior_max"] = np.nan
    b.loc[keep, "posterior_max"] = post
    b["central"] = b.arrondissement.isin(CENTRAL)
    b.to_parquet(PROCESSED / "buildings_gmm.parquet", index=False)

    s = b[b.component >= 0]
    comp = s.groupby("component").agg(
        n=("ratio", "size"), ratio_median=("ratio", "median"), pred_kwh_median=("pred_kwh", "median"),
        meas_kwh_median=("meas_kwh", "median"), surface_m2_median=("surface_m2", "median"),
        pred_kwh_m2_median=("pred_kwh_m2", "median"), n_homes_median=("n_homes", "median"),
        coverage_median=("coverage", "median"), share_central=("central", "mean"),
        share_pre1948=("period", lambda p: (p == "avant 1948").mean()),
        share_label_FG=("label", lambda l: l.isin(["F", "G"]).mean()),
        share_label_C_or_better=("label", lambda l: l.isin(["A", "B", "C"]).mean()),
        posterior_median=("posterior_max", "median"),
        share_posterior_ge_09=("posterior_max", lambda p: (p >= 0.9).mean()))
    comp["share"] = comp.n / comp.n.sum()
    comp["name"] = [f"C{c + 1}" for c in comp.index]
    # component means back on the original scale (kWh)
    means = g.means_ * sd.to_numpy() + mu.to_numpy()
    for old, new in order.items():
        comp.loc[new, "gmm_mean_pred_kwh"] = np.exp(means[old, 0])
        comp.loc[new, "gmm_mean_meas_kwh"] = np.exp(means[old, 1])
    comp.to_csv(RESULTS / "gmm_components.csv")

    # prebound within components: median ratio by label, and Spearman of ratio with label rank
    rows = []
    for c in comp.index:
        sc = s[s.component == c]
        for lab in LABELS:
            m = sc.label == lab
            rows.append({"component": comp.loc[c, "name"], "label": lab, "n": int(m.sum()),
                         "ratio_median": sc.ratio[m].median() if m.sum() >= MIN_N_CELL else np.nan})
    rbl = pd.DataFrame(rows)
    rbl.to_csv(RESULTS / "gmm_ratio_by_label.csv", index=False)
    lab_rank = s.label.map({k: i for i, k in enumerate("ABCDEFG")})
    spear = {comp.loc[c, "name"]: pd.concat([s.ratio[s.component == c], lab_rank[s.component == c]], axis=1)
             .corr("spearman").iat[0, 1] for c in comp.index}

    fig_selection(sel, k_star)
    fig_components(b, comp)
    share = fig_map(b, comp)

    results_io.update("mixture", {
        "axes": ["log predicted kWh/home", "log measured kWh/home"],
        "trim_each_tail": TRIM, "n_fitted": int(keep.sum()), "n_trimmed": int((~keep).sum()),
        "k_max": K_MAX, "n_seeds": N_SEEDS, "ari_min": ARI_MIN,
        "selection": sel.to_dict(orient="list"),
        "k_chosen": k_star, "k_lowest_bic": k_bic,
        "components": comp.to_dict(orient="index"),
        "ratio_by_label_within_component": {f"{r.component}_{r.label}": {"n": r.n, "ratio_median": r.ratio_median}
                                            for r in rbl.itertuples()},
        "spearman_ratio_label_within_component": spear,
        "spearman_ratio_label_all": pd.concat([s.ratio, lab_rank], axis=1).corr("spearman").iat[0, 1],
        "share_by_arrondissement": share.to_dict(orient="index"),
        "share_posterior_ge_09_all": (s.posterior_max >= 0.9).mean(),
    })
    pd.set_option("display.width", 220)
    print(sel.round(3).to_string(index=False))
    print(f"K chosen {k_star} (lowest BIC {k_bic})")
    print(comp.round(3).T.to_string())
    print(rbl.pivot(index="label", columns="component", values="ratio_median").round(2).to_string())
    print({k: round(v, 3) for k, v in spear.items()})


if __name__ == "__main__":
    main()
