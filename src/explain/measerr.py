"""V6 (C): measurement-error model for the building's DPE prediction.

Latent-variable view. Each building b has a true DPE prediction xi_b (vector of end uses, kWh per home): the mean
over ALL its N_b homes. I only see the n_b flats that have a DPE, so the observed building mean is

    xbar_b = xi_b + u_b,   E[u_b] = 0,   Cov(u_b) = Omega_b = (1 - n_b / N_b) * S_b / n_b,
    y_b    = alpha + beta' xi_b + e_b                       (y = metered kWh per home, 2024)

S_b = within-building covariance of the flats' predictions; (1 - n/N) = finite-population correction (FPC): flats
are drawn without replacement from a finite building (median DPE coverage ~50 %). V3 used S_b / n_b (no FPC).

Data cleaning: DPEs re-issued for the same flat (same building, heating, surface and door/floor text) are kept once
(latest), since copies are not independent draws. Flats generated from a building DPE are kept: identical values
on different floors are distinct flats.

Estimators of beta (all for spec i = heat + hot water + lighting + aux, and spec ii = heat + aux + surface):
  1. MoM   (primary, fewest assumptions): beta = (Sxx - mean_b Omega_b)^-1 Sxy (as V3), bootstrap CIs.
  2. ML    structural Gaussian model, xi_b ~ N(mu, T), fitted by EM (written here; validated on simulated data).
  3. SIMEX add noise lambda * Omega_b, refit OLS, extrapolate (quadratic) to lambda = -1.
  4. IV    split each building's flats into random halves, instrument one half-mean by the other (no Omega needed;
           under FPC the halves' errors are slightly negatively correlated, so IV over-corrects a little).
Diagnostic: if the error model is right, the corrected slope does not depend on DPE coverage (naive OLS should).
Also: the v1 total slope (Spearman-Brown corrected 0.49) redone with the same model; heating slope by label.

Outputs: results/measerr_estimators.csv, results/measerr_coverage.csv, figures/additional/v6_measurement_error.png,
section "measerr" of results/results.json.
"""
import json

import numpy as np
import pandas as pd

from src import results_io
from src.config import PROCESSED, RESULTS, SEED
from src.plotstyle import OKABE_ITO, plt, save
from src.explain import enduse
from src.explain.enduse import SPECS, USES

TOTAL = {"conso_5_usages_ef": "total"}
COLS = list(USES.values()) + ["surface", "total"]
N_BOOT = 300
N_BOOT_ML = 100
NU = 5  # prior weight (pseudo-flats) when shrinking each building's within-covariance towards its label's pooled one
SIMEX_LAMBDAS = (0.0, 0.5, 1.0, 1.5, 2.0)
SIMEX_B = 50
IV_SPLITS = 20


# ----------------------------------------------------------------------------------------------- data
def flats(dedup: bool = True) -> tuple[pd.DataFrame, dict]:
    d = pd.read_parquet(PROCESSED / "dpe_elec_matched.parquet",
                        columns=["key", "date_etablissement_dpe", "complement_adresse_logement",
                                 "methode_application_dpe", "surface_habitable_logement", *USES, *TOTAL])
    d = d.rename(columns={**USES, **TOTAL, "surface_habitable_logement": "surface"})
    info = {"n_flats_raw": len(d), "n_flats_no_surface": int(d.surface.isna().sum())}
    d = d.dropna(subset=["surface"])
    if dedup:
        d = d.sort_values(["key", "date_etablissement_dpe"])
        # NaN door text counts as equal: same value, same building, no door info -> treated as the same flat
        n0 = len(d)
        d = d.drop_duplicates(["key", "heat", "surface", "complement_adresse_logement"], keep="last")
        info["n_reissued_dropped"] = n0 - len(d)
    lo, hi = d[COLS].quantile(0.01), d[COLS].quantile(0.99)
    d[COLS] = d[COLS].clip(lo, hi, axis=1)
    info["n_flats_used"] = len(d)
    info["share_generated_from_building_dpe"] = float(d.methode_application_dpe.str.contains("immeuble").mean())
    return d.reset_index(drop=True), info


def building_table(d: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Building means, n, and the within-building covariance S_b (ddof 1; NaN if n = 1) of all COLS."""
    codes, keys = pd.factorize(d.key, sort=True)
    X = d[COLS].to_numpy()
    k = X.shape[1]
    n = np.bincount(codes)
    sums = np.zeros((len(keys), k))
    np.add.at(sums, codes, X)
    mean = sums / n[:, None]
    dev = X - mean[codes]
    S = np.zeros((len(keys), k, k))
    np.add.at(S, codes, dev[:, :, None] * dev[:, None, :])
    with np.errstate(invalid="ignore", divide="ignore"):
        S = S / (n - 1)[:, None, None]
    S[n < 2] = np.nan
    m = pd.DataFrame(mean, columns=COLS, index=pd.Index(keys, name="key"))
    m["n"] = n
    b = pd.read_parquet(PROCESSED / "buildings.parquet")[["key", "meas_kwh", "label", "n_homes", "period"]].set_index("key")
    m = m.join(b, how="inner")
    S = S[pd.Index(keys).get_indexer(m.index)]
    m["fpc"] = np.clip(1 - m.n / m.n_homes, 0, 1)
    return m, S


def shrink_cov(m: pd.DataFrame, S: np.ndarray) -> np.ndarray:
    """Each building's within-covariance, shrunk towards its label's pooled within-covariance with NU pseudo-flats.
    Used where a per-building Omega must be PSD and not too noisy (ML, SIMEX); MoM uses the unbiased raw S_b."""
    out = np.empty_like(S)
    df_b = (m.n.to_numpy() - 1).astype(float)
    for lab in m.label.unique():
        idx = np.where((m.label == lab).to_numpy())[0]
        ok = idx[df_b[idx] > 0]
        pooled = np.einsum("i,ijk->jk", df_b[ok], S[ok]) / df_b[ok].sum()
        Sb = np.nan_to_num(S[idx])
        out[idx] = (df_b[idx, None, None] * Sb + NU * pooled) / (df_b[idx, None, None] + NU)
    return out


def omega(m: pd.DataFrame, S: np.ndarray, cols: list[str], fpc: bool) -> np.ndarray:
    j = [COLS.index(c) for c in cols]
    f = m.fpc.to_numpy() if fpc else np.ones(len(m))
    O = S[:, j][:, :, j] * (f / m.n.to_numpy())[:, None, None]
    return O


# ----------------------------------------------------------------------------------------------- estimators
def ols(X, y):
    Z = np.column_stack([np.ones(len(y)), X])
    return np.linalg.lstsq(Z, y, rcond=None)[0]


def mom(X, y, O_raw):
    """V3's moment estimator; Suu = mean over buildings with n >= 2 of the (unbiased) per-building Omega."""
    Suu = np.nanmean(O_raw, axis=0)
    return enduse.eiv(X, y, Suu)


def em_ml(X, y, O, init=None, tol=1e-9, max_iter=20000):
    """Structural errors-in-variables model by EM. xi ~ N(mu, T); xbar | xi ~ N(xi, O_b) (O_b known, may be 0);
    y | xi ~ N(a + b'xi, s2). E-step: Gaussian posterior of xi_b given (xbar_b, y_b), by conditioning on the joint
    normal of (xi, z = (xbar, y)), so O_b need not be invertible. M-step: closed form."""
    n, k = X.shape
    Z = np.column_stack([X, y])
    if init is None:
        mu = X.mean(0)
        T = np.cov(X.T) - O.mean(0)
        w, V = np.linalg.eigh(T)
        T = (V * np.maximum(w, 1e-3 * w.max())) @ V.T
        coef = enduse.eiv(X, y, O.mean(0))
        a, b = coef[0], coef[1:]
        s2 = max(np.var(y - a - X @ b) - b @ O.mean(0) @ b, 0.05 * np.var(y))
    else:
        mu, T, a, b, s2 = (np.array(v, dtype=float) if np.ndim(v) else float(v) for v in init)
    lls = []
    for it in range(max_iter):
        G = np.column_stack([T, T @ b])  # Cov(xi, z): k x (k+1)
        V = np.empty((n, k + 1, k + 1))
        V[:, :k, :k] = T + O
        V[:, :k, k] = V[:, k, :k] = T @ b
        V[:, k, k] = b @ T @ b + s2
        r = Z - np.concatenate([mu, [a + b @ mu]])
        L = np.linalg.cholesky(V)
        Vr = np.linalg.solve(V, r[:, :, None])[:, :, 0]
        ll = -0.5 * (np.sum(r * Vr) + 2 * np.log(np.diagonal(L, axis1=1, axis2=2)).sum() + n * (k + 1) * np.log(2 * np.pi))
        if lls and ll < lls[-1] - 1e-6 * abs(lls[-1]) * 1e-3:
            raise AssertionError(f"EM log-likelihood decreased at iteration {it}: {lls[-1]} -> {ll}")
        lls.append(ll)
        if it > 0 and abs(lls[-1] - lls[-2]) < tol * abs(lls[-1]):
            break
        mpost = mu + Vr @ G.T
        C = T - G @ np.linalg.solve(V, np.broadcast_to(G.T, (n, k + 1, k)))
        # M-step
        mu = mpost.mean(0)
        dm = mpost - mu
        T = (dm.T @ dm) / n + C.mean(0)
        A = np.zeros((k + 1, k + 1))
        A[0, 0] = n
        A[0, 1:] = A[1:, 0] = mpost.sum(0)
        A[1:, 1:] = mpost.T @ mpost + C.sum(0)
        c = np.concatenate([[y.sum()], mpost.T @ y])
        coef = np.linalg.solve(A, c)
        a, b = coef[0], coef[1:]
        res = y - a - mpost @ b
        s2 = np.mean(res ** 2 + np.einsum("i,nij,j->n", b, C, b))
    return {"coef": np.concatenate([[a], b]), "mu": mu, "T": T, "s2": s2, "ll": lls[-1], "n_iter": len(lls),
            "converged": len(lls) < max_iter, "init": (mu, T, a, b, s2)}


def psd_sqrt(O):
    w, V = np.linalg.eigh(O)
    return V * np.sqrt(np.clip(w, 0, None))[:, None, :]


def simex(X, y, O, rng):
    R = psd_sqrt(O)
    means = []
    for lam in SIMEX_LAMBDAS:
        if lam == 0:
            means.append(ols(X, y))
            continue
        reps = [ols(X + np.sqrt(lam) * np.einsum("nij,nj->ni", R, rng.standard_normal(X.shape)), y)
                for _ in range(SIMEX_B)]
        means.append(np.mean(reps, axis=0))
    means = np.array(means)
    lam = np.array(SIMEX_LAMBDAS)
    quad = np.array([np.polyval(np.polyfit(lam, means[:, j], 2), -1.0) for j in range(means.shape[1])])
    return quad, means


def half_means(d: pd.DataFrame, keys: pd.Index, cols: list[str], rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random within-building split into two halves (balanced); returns half means and a mask of usable buildings."""
    u = rng.random(len(d))
    rank = pd.Series(u).groupby(d.key.to_numpy()).rank(method="first").to_numpy()
    half = (rank % 2).astype(int)
    g = d[cols].groupby([d.key.to_numpy(), half]).mean()
    A = g.xs(0, level=1).reindex(keys)
    B = g.xs(1, level=1).reindex(keys)
    ok = A.notna().all(1).to_numpy() & B.notna().all(1).to_numpy()
    return A.to_numpy(), B.to_numpy(), ok


def iv(XA, XB, y, W=None):
    """2SLS of y on XA instrumented by XB (and the reverse, averaged); error-free controls W enter both sets."""
    k = XA.shape[1]
    Wc = np.ones((len(y), 1)) if W is None else np.column_stack([np.ones(len(y)), W])
    out = []
    for P, Q in ((XA, XB), (XB, XA)):
        c = np.linalg.solve(np.column_stack([Wc, Q]).T @ np.column_stack([Wc, P]), np.column_stack([Wc, Q]).T @ y)
        out.append(np.concatenate([[c[0]], c[-k:]]))
    return np.mean(out, axis=0)


def iv_fpc(XA, XB, y, SN, W=None):
    """Split-half moment estimator with the finite-population term added back: under sampling without replacement
    Cov(u_A, u_B) = -S_b / N_b, so Cov(xbar_A, xbar_B) = T - mean(S_b / N_b)."""
    A, B, yy = resid(XA, W), resid(XB, W), resid(y, W)
    A, B, yy = A - A.mean(0), B - B.mean(0), yy - yy.mean()
    n = len(yy)
    C = (B.T @ A + A.T @ B) / (2 * n)
    c = (B.T @ yy + A.T @ yy) / (2 * n)
    beta = np.linalg.solve(C + SN, c)
    return np.concatenate([[np.nan], beta])


def resid(A, W):
    """Residuals of A after OLS on (1, W); W = error-free controls. Frisch-Waugh: errors in X are unaffected."""
    if W is None:
        return A
    Wc = np.column_stack([np.ones(len(A)), W])
    return A - Wc @ np.linalg.lstsq(Wc, A, rcond=None)[0]


# ----------------------------------------------------------------------------------------------- validation
def simulate(rng, n=40_000):
    mu, T = np.array([3000.0, 600.0]), np.array([[1.2e6, 1.0e5], [1.0e5, 4.0e4]])
    xi = rng.multivariate_normal(mu, T, n)
    scale = rng.uniform(0, 2, n)
    scale[: n // 20] = 0.0  # some buildings fully covered (Omega = 0), as with FPC
    O = scale[:, None, None] * np.array([[1.5e6, 5.0e4], [5.0e4, 3.0e4]])
    X = xi + np.einsum("nij,nj->ni", psd_sqrt(O), rng.standard_normal((n, 2)))
    y = 1500 + xi @ VAL_BETA + rng.normal(0, 600, n)
    return X, y, O


VAL_BETA = np.array([0.08, 0.9])


def validate(rng, n_sims: int = 5) -> dict:
    """Simulated structural model with heteroscedastic known errors (5 % zero): EM and MoM must recover beta on
    average; with O = 0 EM must equal OLS; the EM log-likelihood must not decrease (asserted inside em_ml)."""
    em_b, mom_b, ols_b, iters = [], [], [], []
    for _ in range(n_sims):
        X, y, O = simulate(rng)
        f = em_ml(X, y, O)
        em_b.append(f["coef"][1:]), mom_b.append(mom(X, y, O)[1:]), ols_b.append(ols(X, y)[1:])
        iters.append(f["n_iter"])
    f0 = em_ml(X, y, np.zeros_like(O))
    return {"true_beta": VAL_BETA, "n_per_sim": len(y), "n_sims": n_sims, "em_beta_mean": np.mean(em_b, 0),
            "em_beta_sd": np.std(em_b, 0), "mom_beta_mean": np.mean(mom_b, 0), "ols_beta_mean": np.mean(ols_b, 0),
            "em_zero_error_vs_ols_max_abs_diff": float(np.abs(f0["coef"] - ols(X, y)).max()),
            "em_iterations_max": max(iters)}


# ----------------------------------------------------------------------------------------------- analysis
PERIOD_GROUPS = {"avant 1948": "pre-1948", "1948-1974": "1948-1974", "1975-1977": "1975-1988",
                 "1978-1982": "1975-1988", "1983-1988": "1975-1988", "1989-2000": "1989-2000",
                 "2001-2005": "2001+", "2006-2012": "2001+", "2013-2021": "2001+", "après 2021": "2001+"}
# spec name -> (regressors with error, error-free construction-period controls?)
SPECS6 = {"i_end_uses": (SPECS["i_end_uses"], False), "ii_heat_aux_surface": (SPECS["ii_heat_aux_surface"], False),
          "iii_end_uses_period": (SPECS["i_end_uses"], True),
          "iv_heat_aux_surface_period": (SPECS["ii_heat_aux_surface"], True)}
MAIN_SPEC = "i_end_uses"            # fixed before seeing V6 results (= V3's spec)
PERIOD_SPEC = "iii_end_uses_period"  # added after the coverage diagnostic (see docs/METHODS.md)


def period_dummies(m: pd.DataFrame) -> np.ndarray:
    g = m.period.map(PERIOD_GROUPS)
    assert g.notna().all(), m.period[g.isna()].unique()
    return pd.get_dummies(g, dtype=float).drop(columns="pre-1948").to_numpy()


def boot_ci(stat, n, rng, B):
    reps = np.array([stat(rng.integers(0, n, n)) for _ in range(B)])
    return np.percentile(reps, 2.5, axis=0), np.percentile(reps, 97.5, axis=0)


def fitter(X, y, W, est):
    """Return f(idx) -> coefficients of estimator `est` on rows idx, with W partialled out inside the resample."""
    def f(i, O=None):
        Wi = None if W is None else W[i]
        return est(resid(X[i], Wi), resid(y[i], Wi), i)
    return f


def estimators(d, m, S, Ssh, xs, W, rng) -> tuple[pd.DataFrame, dict]:
    """All estimators (main error model: dedup + FPC) for one spec; coefficient rows with 95 % bootstrap CIs."""
    X, y = m[xs].to_numpy(), m.meas_kwh.to_numpy()
    O_raw, O_sh, O_nofpc = omega(m, S, xs, True), omega(m, Ssh, xs, True), omega(m, S, xs, False)
    n, allr = len(y), np.arange(len(y))
    out = {}
    f = fitter(X, y, W, lambda Xr, yr, i: ols(Xr, yr))
    out["OLS (naive)"] = (f(allr), boot_ci(f, n, rng, N_BOOT))
    f = fitter(X, y, W, lambda Xr, yr, i: mom(Xr, yr, O_nofpc[i]))
    out["MoM, no FPC (V3 + dedup)"] = (f(allr), boot_ci(f, n, rng, N_BOOT))
    f = fitter(X, y, W, lambda Xr, yr, i: mom(Xr, yr, O_raw[i]))
    out["MoM"] = (f(allr), boot_ci(f, n, rng, N_BOOT))
    ml = em_ml(resid(X, W), resid(y, W), O_sh)
    f = fitter(X, y, W, lambda Xr, yr, i: em_ml(Xr, yr, O_sh[i], init=ml["init"])["coef"])
    out["ML (EM)"] = (ml["coef"], boot_ci(f, n, rng, N_BOOT_ML))
    sx, sx_means = simex(resid(X, W), resid(y, W), O_sh, rng)
    f = fitter(X, y, W, lambda Xr, yr, i: simex(Xr, yr, O_sh[i], rng)[0])
    out["SIMEX"] = (sx, boot_ci(f, n, rng, 30))
    # split-half: point = mean over IV_SPLITS random splits; CI = bootstrap of buildings with a fresh split each
    halves = [half_means(d, m.index, xs, rng) for _ in range(IV_SPLITS)]
    SN = np.nanmean(S[:, [COLS.index(c) for c in xs]][:, :, [COLS.index(c) for c in xs]]
                    / m.n_homes.to_numpy()[:, None, None], axis=0)
    Wo = (lambda ok: None) if W is None else (lambda ok: W[ok])
    for name, g in (("Split-half IV", lambda A, B, yy, Ww: iv(A, B, yy, Ww)),
                    ("Split-half IV, FPC-adjusted", lambda A, B, yy, Ww: iv_fpc(A, B, yy, SN, Ww))):
        pt = np.mean([g(A[ok], B[ok], y[ok], Wo(ok)) for A, B, ok in halves], axis=0)

        def iv_boot(i, g=g):
            A, B, ok = halves[rng.integers(IV_SPLITS)]
            i = i[ok[i]]
            return g(A[i], B[i], y[i], None if W is None else W[i])
        out[name] = (pt, boot_ci(iv_boot, n, rng, N_BOOT))
    rows = []
    for est, (coef, (lo, hi)) in out.items():
        for j, term in enumerate(["const"] + xs):
            rows.append({"estimator": est, "term": term, "coef": coef[j], "ci_lo": lo[j], "ci_hi": hi[j]})
    jh = 1 + xs.index("heat")
    extra = {"ml_n_iter": ml["n_iter"], "ml_converged": ml["converged"], "ml_sigma": float(np.sqrt(ml["s2"])),
             "simex_lambdas": list(SIMEX_LAMBDAS), "simex_heat_path": sx_means[:, jh].tolist(),
             "iv_n_buildings": int(np.mean([ok.sum() for _, _, ok in halves])),
             "iv_half_corr_heat": float(np.mean([np.corrcoef(A[ok, 0], B[ok, 0])[0, 1] for A, B, ok in halves]))}
    return pd.DataFrame(rows), extra


def reliability(m, S, xs, fpc) -> dict:
    """Per-variable reliability var(xi) / var(xbar) implied by the error model (diagonal)."""
    O = np.nanmean(omega(m, S, xs, fpc), axis=0)
    v = m[xs].var().to_numpy()
    return dict(zip(xs, 1 - np.diag(O) / v))


def coverage_check(m, S, xs, rng, subset: str) -> pd.DataFrame:
    """Heating coefficient by DPE-coverage tercile (buildings with n <= N): naive OLS, MoM without and with FPC.
    If the error model is right, the corrected coefficient should not trend with coverage."""
    keep = (m.n <= m.n_homes).to_numpy().copy()
    if subset == "pre-1948":
        keep &= (m.period == "avant 1948").to_numpy()
    mm, SS = m[keep].copy(), S[keep]
    mm["cov_bin"] = pd.qcut(mm.n / mm.n_homes, 3, labels=["low", "mid", "high"])
    j = 1 + xs.index("heat")
    rows = []
    for lab, idx in mm.groupby("cov_bin", observed=True).indices.items():
        sub, Ssub = mm.iloc[idx], SS[idx]
        X, y = sub[xs].to_numpy(), sub.meas_kwh.to_numpy()
        W = period_dummies(sub) if subset == "all, period controls" else None
        for est, f in (("OLS (naive)", fitter(X, y, W, lambda Xr, yr, i: ols(Xr, yr))),
                       ("MoM, no FPC", fitter(X, y, W, lambda Xr, yr, i: mom(Xr, yr, omega(sub, Ssub, xs, False)[i]))),
                       ("MoM (FPC)", fitter(X, y, W, lambda Xr, yr, i: mom(Xr, yr, omega(sub, Ssub, xs, True)[i])))):
            lo, hi = boot_ci(f, len(y), rng, 200)
            rows.append({"subset": subset, "coverage": lab, "n": len(y),
                         "coverage_median": float((sub.n / sub.n_homes).median()), "estimator": est,
                         "heat": f(np.arange(len(y)))[j], "ci_lo": lo[j], "ci_hi": hi[j]})
    return pd.DataFrame(rows)


def main() -> None:
    rng = np.random.default_rng(SEED)
    r = json.loads((RESULTS / "results.json").read_text())
    dju = {int(k): v for k, v in r["weather"]["dju_by_year"].items()}
    ref = r["weather"]["dju_normal_1991_2020"]
    w24 = dju[2024] / ref
    val = validate(rng)
    print("validation:", val)

    # V3 reproduced exactly, then one assumption at a time
    m3, err3 = enduse.building_means()
    b3 = pd.read_parquet(PROCESSED / "buildings.parquet")[["key", "meas_kwh"]].set_index("key")
    df3 = m3.join(b3, how="inner").dropna(subset=["surface"])
    v3 = enduse.eiv(df3[SPECS["i_end_uses"]].to_numpy(), df3.meas_kwh.to_numpy(), err3["i_end_uses"])[1]
    d_all, info_all = flats(dedup=False)
    d, info = flats(dedup=True)
    m_all, S_all = building_table(d_all)
    m, S = building_table(d)
    Ssh = shrink_cov(m, S)
    W = period_dummies(m)
    rows = [{"spec": "i_end_uses", "step": "V3 as published", "n": len(df3), "ols": np.nan, "mom": v3}]
    lowcov = (m.n <= m.n_homes).to_numpy()
    for spec, xs in SPECS.items():
        for name, mm, SS, fpc, Wx in (("own table, no dedup, no FPC", m_all, S_all, False, None),
                                      ("+ drop re-issued DPEs", m, S, False, None), ("+ FPC", m, S, True, None),
                                      ("+ FPC, coverage <= 1 only", m[lowcov], S[lowcov], True, None),
                                      ("+ FPC + period controls", m, S, True, W),
                                      ("+ FPC, pre-1948 buildings only", m[m.period == "avant 1948"],
                                       S[(m.period == "avant 1948").to_numpy()], True, None)):
            X, y = resid(mm[xs].to_numpy(), Wx), resid(mm.meas_kwh.to_numpy(), Wx)
            rows.append({"spec": spec, "step": name, "n": len(y), "ols": ols(X, y)[1],
                         "mom": mom(X, y, omega(mm, SS, xs, fpc))[1]})
    steps = pd.DataFrame(rows)
    steps["mom_normal_weather"] = steps.mom / w24
    steps.to_csv(RESULTS / "measerr_steps.csv", index=False)
    print(steps.round(4).to_string(index=False))

    # main comparison of estimators, four specs
    tabs, extras = [], {}
    for spec, (xs, per) in SPECS6.items():
        t, ex = estimators(d, m, S, Ssh, xs, W if per else None, rng)
        t.insert(0, "spec", spec)
        tabs.append(t)
        extras[spec] = ex
    est = pd.concat(tabs, ignore_index=True)
    for c in ["coef", "ci_lo", "ci_hi"]:
        est[c + "_normal_weather"] = np.where(est.term == "heat", est[c] / w24, np.nan)
    est.to_csv(RESULTS / "measerr_estimators.csv", index=False)
    print(est[est.term == "heat"].drop(columns=["coef", "ci_lo", "ci_hi"]).round(4).to_string(index=False))

    # diagnostic: does the corrected slope depend on coverage? (all; all with period controls; pre-1948 only)
    xs = SPECS["i_end_uses"]
    cov = pd.concat([coverage_check(m, S, xs, rng, s) for s in ("all", "all, period controls", "pre-1948")],
                    ignore_index=True)
    cov["heat_normal_weather"] = cov.heat / w24
    for c in ("ci_lo", "ci_hi"):
        cov[c + "_normal_weather"] = cov[c] / w24
    cov.to_csv(RESULTS / "measerr_coverage.csv", index=False)
    print(cov.drop(columns=["heat", "ci_lo", "ci_hi"]).round(4).to_string(index=False))

    # v1 total slope (single regressor) with the same error model, vs Spearman-Brown on medians
    Xt, yt = m[["total"]].to_numpy(), m.meas_kwh.to_numpy()
    tot = {"ols_means": ols(Xt, yt)[1], "mom_no_fpc": mom(Xt, yt, omega(m, S, ["total"], False))[1],
           "mom_fpc": mom(Xt, yt, omega(m, S, ["total"], True))[1],
           "ml_fpc": em_ml(Xt, yt, omega(m, Ssh, ["total"], True))["coef"][1],
           "mom_fpc_period": mom(resid(Xt, W), resid(yt, W), omega(m, S, ["total"], True))[1],
           "reliability_no_fpc": reliability(m, S, ["total"], False)["total"],
           "reliability_fpc": reliability(m, S, ["total"], True)["total"]}
    lo, hi = boot_ci(lambda i: mom(Xt[i], yt[i], omega(m, S, ["total"], True)[i]), len(yt), rng, N_BOOT)
    tot["mom_fpc_ci"] = [lo[1], hi[1]]
    tot["v1_spearman_brown"] = r["robust"]["attenuation"]["ols_slope_corrected"]
    tot["v1_reliability_spearman_brown"] = r["robust"]["attenuation"]["reliability_spearman_brown"]
    tot["v1_ols_medians"] = r["robust"]["attenuation"]["ols_slope"]
    # by number of DPEs (v1: Huber slope rising 0.22 -> 0.47): does the corrected slope still rise?
    nb = pd.cut(m.n, [0, 5, 11, 10_000], labels=["<=5", "6-11", "12+"])
    tot["by_n_dpe"] = {}
    for g, idx in m.groupby(nb, observed=True).indices.items():
        sub, Ssub = m.iloc[idx], S[idx]
        x, yy = sub[["total"]].to_numpy(), sub.meas_kwh.to_numpy()
        tot["by_n_dpe"][str(g)] = {"n": len(yy), "ols": ols(x, yy)[1],
                                   "mom_fpc": mom(x, yy, omega(sub, Ssub, ["total"], True))[1]}
    print("total:", {k: v for k, v in tot.items()})

    # heating realisation by label (MoM + FPC, spec i, within-label, with period controls)
    by_label = {}
    for lab in "CDEFG":
        idx = np.where((m.label == lab).to_numpy())[0]
        sub, Ssub = m.iloc[idx], S[idx]
        X, y = sub[xs].to_numpy(), sub.meas_kwh.to_numpy()
        f = fitter(X, y, period_dummies(sub), lambda Xr, yr, i: mom(Xr, yr, omega(sub, Ssub, xs, True)[i]))
        lo, hi = boot_ci(f, len(y), rng, N_BOOT)
        by_label[lab] = {"n": len(y), "heat_mom_period": f(np.arange(len(y)))[1] / w24,
                         "ci": [lo[1] / w24, hi[1] / w24], "heat_ols_no_period": ols(X, y)[1] / w24,
                         "reliability_heat": reliability(sub, Ssub, xs, True)["heat"],
                         "theta_v2": r["thermo"]["theta_by_label"][lab]["theta"]}
    print(pd.DataFrame(by_label).T)

    # every panel year (MoM + FPC, spec i; with and without period controls), normal weather
    pnl = pd.read_parquet(PROCESSED / "panel.parquet")
    pnl = pnl[pnl.in_panel & pnl.valid]
    yrs = {}
    for yr, g in pnl.groupby("year"):
        mk = m.join(g.set_index("key").kwh_per_home, how="inner")
        Sy, Wy = S[m.index.get_indexer(mk.index)], period_dummies(mk)
        X, y, O = mk[xs].to_numpy(), mk.kwh_per_home.to_numpy(), omega(mk, Sy, xs, True)
        rel = dju[yr] / ref
        yrs[int(yr)] = {"n": len(y), "heat": mom(X, y, O)[1] / rel,
                        "heat_period": mom(resid(X, Wy), resid(y, Wy), O)[1] / rel}
    print("by year:", pd.DataFrame(yrs).T.round(3))

    fig_main(est, cov, r["thermo"]["theta"])

    def h(spec, e, col="coef_normal_weather"):
        return est[(est.spec == spec) & (est.estimator == e) & (est.term == "heat")][col].iat[0]
    results_io.update("measerr", {
        "validation": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in val.items()},
        "flats": info, "flats_no_dedup": info_all, "n_buildings": len(m), "nu_shrinkage": NU,
        "main_spec": MAIN_SPEC, "period_spec": PERIOD_SPEC, "period_groups_n": m.period.map(PERIOD_GROUPS)
        .value_counts().to_dict(),
        "coverage_median": float((m.n / m.n_homes).median()), "fpc_median": float(m.fpc.median()),
        "share_coverage_gt_1": float((m.n > m.n_homes).mean()),
        "reliability_spec_i_no_fpc": reliability(m, S, xs, False), "reliability_spec_i_fpc": reliability(m, S, xs, True),
        "steps": steps.to_dict(orient="records"),
        "heat_normal_weather": {spec: {e: {"coef": h(spec, e), "ci": [h(spec, e, "ci_lo_normal_weather"),
                                                                      h(spec, e, "ci_hi_normal_weather")]}
                                       for e in est.estimator.unique()} for spec in SPECS6},
        "estimator_extras": extras, "coverage_check": cov.to_dict(orient="records"), "total_slope": tot,
        "heat_by_label_period": by_label, "heat_by_year_normal_weather": yrs,
        "heat_by_year_range": [min(v["heat"] for v in yrs.values()), max(v["heat"] for v in yrs.values())],
        "heat_by_year_period_range": [min(v["heat_period"] for v in yrs.values()),
                                      max(v["heat_period"] for v in yrs.values())],
        "dju_2024_rel_normal": w24, "theta_v2": r["thermo"]["theta"]["coef"],
        "theta_v2_ci": [r["thermo"]["theta"]["coef"] - 1.96 * r["thermo"]["theta"]["se"],
                        r["thermo"]["theta"]["coef"] + 1.96 * r["thermo"]["theta"]["se"]],
        "enduse_v3_normal_weather": r["enduse"]["beta_heat_eiv_2024_normal_weather"],
    })


def fig_main(est, cov, theta) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw={"width_ratios": [1.35, 1]})
    order = ["OLS (naive)", "MoM, no FPC (V3 + dedup)", "MoM", "ML (EM)", "SIMEX", "Split-half IV",
             "Split-half IV, FPC-adjusted"]
    labels = ["OLS, no correction", "V3 correction (no FPC)", "Moments + FPC (main)", "Latent model, ML (EM)",
              "SIMEX", "Split-half IV (no FPC)", "Split-half IV + FPC"]
    lo_t, hi_t = theta["coef"] - 1.96 * theta["se"], theta["coef"] + 1.96 * theta["se"]
    a1.axvspan(lo_t, hi_t, color=OKABE_ITO["blue"], alpha=0.15, lw=0)
    a1.axvline(theta["coef"], color=OKABE_ITO["blue"], lw=1)
    a1.text(theta["coef"], len(order) - 0.55, f" over time (V2): θ = {theta['coef']:.2f}", color=OKABE_ITO["blue"],
            fontsize=6.5, va="bottom")
    a1.axvline(0, color="black", lw=0.5)
    yy = np.arange(len(order))[::-1]
    for spec, c, mk, off, lab in ((MAIN_SPEC, OKABE_ITO["grey"], "o", 0.17, "all buildings, pooled"),
                                  (PERIOD_SPEC, OKABE_ITO["vermillion"], "o", -0.17, "+ construction-period controls")):
        e = est[(est.spec == spec) & (est.term == "heat")].set_index("estimator").loc[order]
        for i, (y0, (_, row)) in enumerate(zip(yy, e.iterrows())):
            a1.plot([row.ci_lo_normal_weather, row.ci_hi_normal_weather], [y0 + off] * 2, color=c, lw=1.3)
            a1.plot(row.coef_normal_weather, y0 + off, mk, color=c, ms=3.5, label=lab if i == 0 else None)
    a1.set_yticks(yy, labels)
    a1.set_ylim(-0.6, len(order) + 1.3)
    a1.set_xlabel("Heating realisation between buildings\n(metered kWh per predicted kWh, normal weather)")
    a1.set_title("Estimators (95% CI)", loc="left")
    a1.legend(frameon=False, fontsize=6.5, loc="upper left")
    c2 = cov[cov.subset == "all, period controls"]
    styles = {"OLS (naive)": (OKABE_ITO["grey"], "s", "no correction"),
              "MoM, no FPC": (OKABE_ITO["sky"], "^", "corrected, no FPC"),
              "MoM (FPC)": (OKABE_ITO["vermillion"], "o", "corrected with FPC (main)")}
    xpos = {"low": 0, "mid": 1, "high": 2}
    for k, (name, (c, mk, lab)) in enumerate(styles.items()):
        s = c2[c2.estimator == name]
        x = np.array([xpos[v] for v in s.coverage]) + (k - 1) * 0.14
        a2.errorbar(x, s.heat_normal_weather, yerr=[s.heat_normal_weather - s.ci_lo_normal_weather,
                                                    s.ci_hi_normal_weather - s.heat_normal_weather],
                    fmt=mk, color=c, ms=3.5, lw=1, capsize=0, label=lab)
    med = c2.drop_duplicates("coverage").set_index("coverage").coverage_median
    a2.set_xticks([0, 1, 2], [f"{k}\n(median {med[k]:.0%})" for k in ["low", "mid", "high"]])
    a2.axhline(0, color="black", lw=0.5)
    a2.set_xlabel("Share of the building's homes with a DPE (tercile)")
    a2.set_ylabel("Heating realisation (normal weather)")
    a2.set_title("Check: corrected slope vs DPE coverage", loc="left")
    a2.legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout()
    save(fig, "v6_measurement_error")


if __name__ == "__main__":
    main()
