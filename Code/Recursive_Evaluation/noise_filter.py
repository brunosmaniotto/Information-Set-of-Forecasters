"""Sampling noise in survey statistics, and a filter that removes it.

A published survey median is the median of a few hundred answers, so it moves
from month to month even when the population it describes does not.  This
module measures that sampling error from the individual answers (bootstrap)
and uses it as the known measurement variance of a state-space model:

    published_t = signal_t + noise_t,          noise_t ~ N(0, r_t), r_t known
    signal_t    = signal_{t-1} + c + beta_t * pump_t + shock_t, shock_t ~ N(0, q)
    beta_t      = beta_{t-1} + drift_t,        drift_t ~ N(0, q_beta)

Specification, written down on 2026-12-13 before any result of this module was
computed (an exploratory script had tried eleven variants on the two Michigan
medians; none of its choices of windows is used here):

1. r_t is the mean of the bootstrap sampling variances of the twelve months
   before t, so it does not use the answers of month t.
2. c and beta are states with a diffuse start, so they are estimated
   recursively; q (and q_beta) are estimated by Gaussian maximum likelihood on
   all data before t, re-estimated every month.  No rolling windows.
3. Three variants, all reported: "level" (no pump term), "pump" (constant
   beta, q_beta = 0), "pump_tv" (beta a random walk).
4. The first forecast is for 2002-01; the sample starts with the individual
   answers in 1992-01.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

try:  # numba makes the recursive estimation about a hundred times faster
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def wrap(f):
            return f
        return wrap(args[0]) if args and callable(args[0]) else wrap

VARIANTS = ("level", "pump", "pump_tv")
BURN = 12            # first observations left out of the likelihood (diffuse start)
LOG_Q_BOUNDS = (-14.0, 1.0)


# --------------------------------------------------------------------------
# Individual answers and statistics of the monthly distribution
# --------------------------------------------------------------------------

def load_michigan_micro(raw_dir: str) -> pd.DataFrame:
    """Individual answers of the Michigan survey: month, PX1, PX5, weight."""
    m = pd.read_csv(f"{raw_dir}/surveys/michigan/michigan_individual.csv", low_memory=False)
    m.columns = [c.strip() for c in m.columns]
    for c in ("YYYYMM", "WT", "PX1", "PX5"):
        m[c] = pd.to_numeric(m[c], errors="coerce")
    m = m.dropna(subset=["YYYYMM"])
    m["month"] = pd.PeriodIndex(pd.to_datetime(m.YYYYMM.astype(int).astype(str), format="%Y%m"), freq="M")
    return m[["month", "WT", "PX1", "PX5"]]


def valid_answers(micro: pd.DataFrame, var: str) -> pd.DataFrame:
    """Rows with a numerical answer (codes of 96 and above and of -97 and below are not answers)."""
    v = micro[(micro[var] > -90) & (micro[var] < 96) & (micro["WT"] > 0)]
    return v[["month", "WT", var]].rename(columns={var: "x", "WT": "w"})


def weighted_quantile(x: np.ndarray, w: np.ndarray, p: float = 0.5) -> float:
    """Quantile of integer answers, interpolated within the answer as the survey does.

    An answer of 3 stands for the interval 2.5 to 3.5 and its weight is spread
    evenly over it.
    """
    vals, idx = np.unique(x, return_inverse=True)
    wk = np.bincount(idx, weights=w)
    cum = np.cumsum(wk)
    target = p * cum[-1]
    j = min(int(np.searchsorted(cum, target)), len(vals) - 1)
    below = cum[j - 1] if j > 0 else 0.0
    return float(vals[j] - 0.5 + (target - below) / wk[j])


def _share(lo: float, hi: float) -> Callable[[np.ndarray, np.ndarray], float]:
    def f(x, w):
        return float(100.0 * w[(x >= lo) & (x <= hi)].sum() / w.sum())
    return f


def _trimmed_mean(x: np.ndarray, w: np.ndarray) -> float:
    keep = (x >= -5) & (x <= 15)
    return float(np.average(x[keep], weights=w[keep]))


STATISTICS: Dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "median": lambda x, w: weighted_quantile(x, w, 0.5),
    "p25": lambda x, w: weighted_quantile(x, w, 0.25),
    "p75": lambda x, w: weighted_quantile(x, w, 0.75),
    "share_no_rise": _share(-np.inf, 0),      # prices will not rise, or will fall
    "share_1_to_3": _share(1, 3),
    "share_6_up": _share(6, np.inf),
    "trimmed_mean": _trimmed_mean,
}


def bootstrap_monthly(answers: pd.DataFrame, statistic: str = "median", draws: int = 300,
                      seed: int = 0) -> pd.DataFrame:
    """Value and bootstrap standard error of a statistic, month by month.

    Respondents are resampled with replacement within the month, which treats
    the month's sample as independent draws.
    """
    stat = STATISTICS[statistic]
    rng = np.random.default_rng(seed)
    rows = []
    for month, g in answers.groupby("month", sort=True):
        x, w = g["x"].to_numpy(float), g["w"].to_numpy(float)
        n = len(x)
        if n < 30:
            continue
        boot = np.empty(draws)
        for b in range(draws):
            i = rng.integers(0, n, n)
            boot[b] = stat(x[i], w[i])
        rows.append((month, n, stat(x, w), boot.std(ddof=1)))
    return pd.DataFrame(rows, columns=["month", "n", "value", "se"]).set_index("month")


def split_halves(answers: pd.DataFrame, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split each month's respondents at random into two halves."""
    rng = np.random.default_rng(seed)
    u = rng.random(len(answers))
    rank = pd.Series(u, index=answers.index).groupby(answers["month"]).rank(method="first")
    size = answers.groupby("month")["x"].transform("size")
    first = rank <= size / 2
    return answers[first], answers[~first]


def trailing_variance(se: pd.Series, months: int = 12) -> pd.Series:
    """Mean sampling variance of the `months` months before each month."""
    return (se ** 2).shift(1).rolling(months, min_periods=3).mean()


# --------------------------------------------------------------------------
# The filter
# --------------------------------------------------------------------------

@njit(cache=True)
def _run(y, g, r, q, q_beta, use_pump, n_use):
    """Kalman filter for the state (signal, beta, c).  Returns the one-step
    forecasts of y, the filtered signal, its variance, the gain, the filtered
    beta and the log-likelihood of observations BURN..n_use-1."""
    n = len(y)
    pred = np.full(n, np.nan)
    filt = np.full(n, np.nan)
    filt_var = np.full(n, np.nan)
    gain = np.full(n, np.nan)
    beta = np.full(n, np.nan)
    x = np.zeros(3)
    P = np.zeros((3, 3))
    first = 0
    while first < n and np.isnan(y[first]):
        first += 1
    if first >= n:
        return pred, filt, filt_var, gain, beta, 0.0
    x[0] = y[first]
    P[0, 0] = r[first] if not np.isnan(r[first]) else 0.05
    P[1, 1] = 1.0 if use_pump else 0.0
    P[2, 2] = 1.0
    filt[first] = x[0]
    filt_var[first] = P[0, 0]
    T = np.eye(3)
    T[0, 2] = 1.0
    loglik = 0.0
    seen = 1
    for t in range(first + 1, n):
        gt = g[t] if (use_pump and not np.isnan(g[t])) else 0.0
        T[0, 1] = gt
        x = T @ x
        P = T @ P @ T.T
        P[0, 0] += q
        P[1, 1] += q_beta
        pred[t] = x[0]
        if not np.isnan(y[t]):
            rt = r[t] if not np.isnan(r[t]) else 0.05
            F = P[0, 0] + rt
            v = y[t] - x[0]
            K = P[:, 0] / F
            if seen >= BURN and t < n_use:
                loglik += -0.5 * (np.log(2 * np.pi * F) + v * v / F)
            x = x + K * v
            P = P - np.outer(K, P[0, :])
            gain[t] = K[0]
            seen += 1
        filt[t] = x[0]
        filt_var[t] = P[0, 0]
        beta[t] = x[1]
    return pred, filt, filt_var, gain, beta, loglik


def estimate(y: np.ndarray, g: np.ndarray, r: np.ndarray, variant: str, n_use: int,
             start: Optional[Tuple[float, float]] = None) -> Tuple[float, float]:
    """Maximum-likelihood q (and q_beta) on observations before n_use."""
    use_pump = variant != "level"
    if variant != "pump_tv":
        def nll(lq):
            return -_run(y, g, r, np.exp(lq), 0.0, use_pump, n_use)[5]
        res = minimize_scalar(nll, bounds=LOG_Q_BOUNDS, method="bounded", options={"xatol": 1e-3})
        return float(np.exp(res.x)), 0.0

    def nll2(p):
        return -_run(y, g, r, np.exp(p[0]), np.exp(p[1]), True, n_use)[5]
    starts = [start] if start is not None else []
    starts += [(-4.0, -12.0), (-4.0, -8.0)]
    best = None
    for s in starts:
        res = minimize(nll2, np.array(s), method="L-BFGS-B", bounds=[LOG_Q_BOUNDS, (-20.0, -2.0)])
        if best is None or res.fun < best.fun:
            best = res
    return float(np.exp(best.x[0])), float(np.exp(best.x[1]))


def recursive_filter(y: pd.Series, pump: Optional[pd.Series], variance: pd.Series,
                     variant: str = "pump", first_forecast: str = "2002-01",
                     refit_every: int = 1) -> pd.DataFrame:
    """Real-time filter: for each month from `first_forecast`, parameters are
    estimated on earlier months only.

    Columns: forecast (of the published value, made before it is seen),
    filtered (signal after seeing it), filtered_sd, gain, beta, q, q_beta.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    idx = y.index
    yv = y.to_numpy(float)
    gv = (pump.reindex(idx).to_numpy(float) if pump is not None else np.zeros(len(yv)))
    rv = variance.reindex(idx).to_numpy(float)
    use_pump = variant != "level"
    out = pd.DataFrame(index=idx, columns=["forecast", "filtered", "filtered_sd", "gain", "beta", "q", "q_beta"],
                       dtype=float)
    t0 = int(np.searchsorted(idx, pd.Period(first_forecast, freq=idx.freq)))
    q = q_beta = np.nan
    last_fit = -10 ** 9
    for t in range(t0, len(yv)):
        if t - last_fit >= refit_every:
            warm = (np.log(q), np.log(max(q_beta, 1e-9))) if np.isfinite(q) and variant == "pump_tv" else None
            q, q_beta = estimate(yv, gv, rv, variant, n_use=t, start=warm)
            last_fit = t
        pred, filt, fvar, gain, beta, _ = _run(yv[: t + 1], gv[: t + 1], rv[: t + 1], q, q_beta, use_pump, t)
        out.iloc[t] = (pred[t], filt[t], np.sqrt(fvar[t]), gain[t], beta[t], q, q_beta)
    return out


def pump_rule(y: pd.Series, pump: pd.Series, first_forecast: str = "2002-01") -> pd.Series:
    """Benchmark without filtering: change in y regressed on the pump-price change, recursively."""
    idx = y.index
    yv, gv = y.to_numpy(float), pump.reindex(idx).to_numpy(float)
    out = pd.Series(np.nan, index=idx)
    t0 = int(np.searchsorted(idx, pd.Period(first_forecast, freq=idx.freq)))
    for t in range(t0, len(yv)):
        dy, gg = np.diff(yv[:t]), gv[1:t]
        ok = ~np.isnan(dy) & ~np.isnan(gg)
        A = np.column_stack([np.ones(ok.sum()), gg[ok]])
        c = np.linalg.lstsq(A, dy[ok], rcond=None)[0]
        out.iloc[t] = yv[t - 1] + c[0] + c[1] * gv[t]
    return out


def own_past_rule(y: pd.Series, first_forecast: str = "2002-01") -> pd.Series:
    """Benchmark: change in y regressed on its own last change, recursively."""
    idx = y.index
    yv = y.to_numpy(float)
    out = pd.Series(np.nan, index=idx)
    t0 = int(np.searchsorted(idx, pd.Period(first_forecast, freq=idx.freq)))
    for t in range(t0, len(yv)):
        dy = np.diff(yv[:t])
        A = np.column_stack([np.ones(len(dy) - 1), dy[:-1]])
        ok = ~np.isnan(A).any(axis=1) & ~np.isnan(dy[1:])
        c = np.linalg.lstsq(A[ok], dy[1:][ok], rcond=None)[0]
        out.iloc[t] = yv[t - 1] + c[0] + c[1] * dy[-1]
    return out
