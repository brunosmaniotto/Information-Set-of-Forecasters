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

Added after the first results were seen (the filter lagged behind the rise of
early 2025): variant "pump_jump", in which the shock to the signal is a
mixture of two normals, a usual one with variance q and a rare large one with
variance kappa * q that arrives with probability pi.  q, kappa and pi are
estimated by maximum likelihood on earlier data; the two branches are merged
into one normal after each observation.  It is reported beside the others,
not instead of them.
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

VARIANTS = ("level", "pump", "pump_tv", "pump_jump")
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
def _run(y, g, r, q, q_beta, use_pump, n_use, drift=True):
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
    P[2, 2] = 1.0 if drift else 0.0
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


@njit(cache=True)
def _run_ar(y, g, r, rho, q, use_pump, n_use, drift=True):
    """As _run with a constant pump response, for a panel survey: the sampling
    error is persistent because most respondents answer again the next month,
    error_t = rho * error_{t-1} + u_t with variance r_t.  The state is
    (signal, beta, c, error).  With rho = 0 this is _run."""
    n = len(y)
    pred = np.full(n, np.nan)
    filt = np.full(n, np.nan)
    filt_var = np.full(n, np.nan)
    gain = np.full(n, np.nan)
    beta = np.full(n, np.nan)
    x = np.zeros(4)
    P = np.zeros((4, 4))
    first = 0
    while first < n and np.isnan(y[first]):
        first += 1
    if first >= n:
        return pred, filt, filt_var, gain, beta, 0.0
    r0 = r[first] if not np.isnan(r[first]) else 0.05
    x[0] = y[first]
    P[0, 0] = r0
    P[3, 3] = r0
    P[0, 3] = -r0
    P[3, 0] = -r0
    P[1, 1] = 1.0 if use_pump else 0.0
    P[2, 2] = 1.0 if drift else 0.0
    filt[first] = x[0]
    filt_var[first] = P[0, 0]
    T = np.eye(4)
    T[0, 2] = 1.0
    T[3, 3] = rho
    loglik = 0.0
    seen = 1
    for t in range(first + 1, n):
        rt = r[t] if not np.isnan(r[t]) else 0.05
        T[0, 1] = g[t] if (use_pump and not np.isnan(g[t])) else 0.0
        x = T @ x
        P = T @ P @ T.T
        P[0, 0] += q
        P[3, 3] += rt * (1.0 - rho * rho)
        pred[t] = x[0] + x[3]
        if not np.isnan(y[t]):
            F = P[0, 0] + 2.0 * P[0, 3] + P[3, 3]
            v = y[t] - x[0] - x[3]
            col = P[:, 0] + P[:, 3]
            K = col / F
            if seen >= BURN and t < n_use:
                loglik += -0.5 * (np.log(2 * np.pi * F) + v * v / F)
            x = x + K * v
            P = P - np.outer(K, col)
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


@njit(cache=True)
def _run_mix(y, g, r, q, kappa, pi, n_use):
    """As _run with a constant pump response, but the signal shock has variance
    q with probability 1 - pi and kappa * q with probability pi.  After each
    observation the two branches are merged into one normal with the same mean
    and variance.  Also returns the probability that the month's shock was a
    large one."""
    n = len(y)
    pred = np.full(n, np.nan)
    filt = np.full(n, np.nan)
    filt_var = np.full(n, np.nan)
    gain = np.full(n, np.nan)
    beta = np.full(n, np.nan)
    jump = np.full(n, np.nan)
    x = np.zeros(3)
    P = np.zeros((3, 3))
    first = 0
    while first < n and np.isnan(y[first]):
        first += 1
    if first >= n:
        return pred, filt, filt_var, gain, beta, 0.0, jump
    x[0] = y[first]
    P[0, 0] = r[first] if not np.isnan(r[first]) else 0.05
    P[1, 1] = 1.0
    P[2, 2] = 1.0
    filt[first] = x[0]
    filt_var[first] = P[0, 0]
    T = np.eye(3)
    T[0, 2] = 1.0
    loglik = 0.0
    seen = 1
    qs = np.array([q, kappa * q])
    ws = np.array([1.0 - pi, pi])
    for t in range(first + 1, n):
        T[0, 1] = g[t] if not np.isnan(g[t]) else 0.0
        x = T @ x
        P = T @ P @ T.T
        pred[t] = x[0]
        if np.isnan(y[t]):
            P[0, 0] += (1.0 - pi) * q + pi * kappa * q
        else:
            rt = r[t] if not np.isnan(r[t]) else 0.05
            v = y[t] - x[0]
            xs = np.zeros((2, 3))
            Ps = np.zeros((2, 3, 3))
            lik = np.zeros(2)
            ks = np.zeros(2)
            for k in range(2):
                Pk = P.copy()
                Pk[0, 0] += qs[k]
                F = Pk[0, 0] + rt
                K = Pk[:, 0] / F
                xs[k] = x + K * v
                Ps[k] = Pk - np.outer(K, Pk[0, :])
                lik[k] = ws[k] * np.exp(-0.5 * v * v / F) / np.sqrt(2 * np.pi * F)
                ks[k] = K[0]
            total = lik[0] + lik[1]
            if total <= 0.0:
                w1 = 1.0
                total = 1e-300
            else:
                w1 = lik[1] / total
            if seen >= BURN and t < n_use:
                loglik += np.log(total)
            x = (1.0 - w1) * xs[0] + w1 * xs[1]
            d0 = xs[0] - x
            d1 = xs[1] - x
            P = (1.0 - w1) * (Ps[0] + np.outer(d0, d0)) + w1 * (Ps[1] + np.outer(d1, d1))
            gain[t] = (1.0 - w1) * ks[0] + w1 * ks[1]
            jump[t] = w1
            seen += 1
        filt[t] = x[0]
        filt_var[t] = P[0, 0]
        beta[t] = x[1]
    return pred, filt, filt_var, gain, beta, loglik, jump


def estimate_mix(y: np.ndarray, g: np.ndarray, r: np.ndarray, n_use: int,
                 start: Optional[Tuple[float, float, float]] = None) -> Tuple[float, float, float]:
    """Maximum-likelihood q, kappa and pi of the mixture on observations before n_use."""
    def nll(p):
        return -_run_mix(y, g, r, np.exp(p[0]), np.exp(p[1]), 1.0 / (1.0 + np.exp(-p[2])), n_use)[5]
    bounds = [LOG_Q_BOUNDS, (np.log(4.0), np.log(400.0)), (-5.3, -0.85)]   # pi between 0.005 and 0.3
    starts = ([start] if start is not None else []) + [(-5.0, np.log(20.0), -3.0), (-3.5, np.log(8.0), -2.0)]
    best = None
    for s0 in starts:
        res = minimize(nll, np.array(s0), method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    return float(np.exp(best.x[0])), float(np.exp(best.x[1])), float(1.0 / (1.0 + np.exp(-best.x[2])))


def recursive_filter(y: pd.Series, pump: Optional[pd.Series], variance: pd.Series,
                     variant: str = "pump", first_forecast: str = "2002-01",
                     refit_every: int = 1, rho: float = 0.0, drift: bool = True) -> pd.DataFrame:
    """Real-time filter: for each month from `first_forecast`, parameters are
    estimated on earlier months only.

    Columns: forecast (of the published value, made before it is seen),
    filtered (signal after seeing it), filtered_sd, gain, beta, q, q_beta;
    for "pump_jump" also kappa, pi and the probability of a large shock.
    `rho` is the month-to-month correlation of the sampling error (zero for
    independent monthly samples, positive for a panel survey).  `drift=False`
    drops the constant c from the signal, which matters in a short sample.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    if rho and variant not in ("level", "pump"):
        raise ValueError("persistent sampling error is available for the variants level and pump")
    idx = y.index
    yv = y.to_numpy(float)
    gv = (pump.reindex(idx).to_numpy(float) if pump is not None else np.zeros(len(yv)))
    rv = variance.reindex(idx).to_numpy(float)
    use_pump = variant != "level"
    out = pd.DataFrame(index=idx, columns=["forecast", "filtered", "filtered_sd", "gain", "beta", "q", "q_beta"],
                       dtype=float)
    t0 = int(np.searchsorted(idx, pd.Period(first_forecast, freq=idx.freq)))
    if variant == "pump_jump":
        out["kappa"], out["pi"], out["jump_probability"] = np.nan, np.nan, np.nan
        mix, last_fit = None, -10 ** 9
        for t in range(t0, len(yv)):
            if t - last_fit >= refit_every:
                warm = None if mix is None else (np.log(mix[0]), np.log(mix[1]), np.log(mix[2] / (1 - mix[2])))
                mix = estimate_mix(yv, gv, rv, n_use=t, start=warm)
                last_fit = t
            pred, filt, fvar, gain, beta, _, jump = _run_mix(yv[: t + 1], gv[: t + 1], rv[: t + 1], *mix, t)
            out.iloc[t] = (pred[t], filt[t], np.sqrt(fvar[t]), gain[t], beta[t], mix[0], 0.0,
                           mix[1], mix[2], jump[t])
        return out
    if rho or not drift:
        if variant not in ("level", "pump"):
            raise ValueError("no drift is available for the variants level and pump")
        q, last_fit = np.nan, -10 ** 9
        for t in range(t0, len(yv)):
            if t - last_fit >= refit_every:
                res = minimize_scalar(lambda lq: -_run_ar(yv, gv, rv, rho, np.exp(lq), use_pump, t, drift)[5],
                                      bounds=LOG_Q_BOUNDS, method="bounded", options={"xatol": 1e-3})
                q, last_fit = float(np.exp(res.x)), t
            pred, filt, fvar, gain, beta, _ = _run_ar(yv[: t + 1], gv[: t + 1], rv[: t + 1], rho, q, use_pump, t, drift)
            out.iloc[t] = (pred[t], filt[t], np.sqrt(fvar[t]), gain[t], beta[t], q, 0.0)
        return out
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


# --------------------------------------------------------------------------
# Signal with a variance that moves over time (no parameter to estimate)
# --------------------------------------------------------------------------

# Stock and Watson (2007) fix the variance of the quarterly innovation to the
# log variance at 0.2; a third of it a month.
GAMMA_MONTHLY = float(np.sqrt(0.2 / 3.0))


@njit(cache=True)
def _ucsv(y, g, r, rho, gamma, use_pump, n_particles, seed, h0_mean, h0_sd):
    """Filter for a signal whose shock variance follows a random walk in logs:

        signal_t = signal_{t-1} + beta * pump_t + shock_t,  shock_t ~ N(0, exp(h_t))
        h_t      = h_{t-1} + gamma * z_t
        y_t      = signal_t + error_t,  error_t = rho * error_{t-1} + u_t, var r_t known

    Given a path of h the model is linear, so each particle carries a path of
    h and a Kalman filter for (signal, beta, error).  Nothing is estimated:
    gamma is fixed and r_t is known.  One pass gives real-time output."""
    np.random.seed(seed)
    n = len(y)
    N = n_particles
    pred = np.full(n, np.nan)
    filt = np.full(n, np.nan)
    filt_var = np.full(n, np.nan)
    gain = np.full(n, np.nan)
    beta = np.full(n, np.nan)
    vol = np.full(n, np.nan)
    first = 0
    while first < n and np.isnan(y[first]):
        first += 1
    if first >= n:
        return pred, filt, filt_var, gain, beta, vol, 0.0
    r0 = r[first] if not np.isnan(r[first]) else 0.05
    h = h0_mean + h0_sd * np.random.randn(N)
    xs = np.zeros((N, 3))
    Ps = np.zeros((N, 3, 3))
    for i in range(N):
        xs[i, 0] = y[first]
        Ps[i, 0, 0] = r0
        Ps[i, 2, 2] = r0
        Ps[i, 0, 2] = -r0
        Ps[i, 2, 0] = -r0
        Ps[i, 1, 1] = 1.0 if use_pump else 0.0
    filt[first] = y[first]
    filt_var[first] = r0
    w = np.zeros(N)
    ks = np.zeros(N)
    x_new = np.zeros((N, 3))
    P_new = np.zeros((N, 3, 3))
    h_new = np.zeros(N)
    loglik = 0.0
    for t in range(first + 1, n):
        rt = r[t] if not np.isnan(r[t]) else 0.05
        gt = g[t] if (use_pump and not np.isnan(g[t])) else 0.0
        observed = not np.isnan(y[t])
        m = 0.0
        for i in range(N):
            h[i] += gamma * np.random.randn()
            # predict: s += beta * g ; e = rho * e
            x0 = xs[i, 0] + gt * xs[i, 1]
            x1 = xs[i, 1]
            x2 = rho * xs[i, 2]
            P = Ps[i]
            p00 = P[0, 0] + 2 * gt * P[0, 1] + gt * gt * P[1, 1] + np.exp(h[i])
            p01 = P[0, 1] + gt * P[1, 1]
            p02 = rho * (P[0, 2] + gt * P[1, 2])
            p11 = P[1, 1]
            p12 = rho * P[1, 2]
            p22 = rho * rho * P[2, 2] + rt * (1.0 - rho * rho)
            mi = x0 + x2
            m += mi
            if observed:
                F = p00 + 2 * p02 + p22
                v = y[t] - mi
                c0 = p00 + p02
                c1 = p01 + p12
                c2 = p02 + p22
                k0, k1, k2 = c0 / F, c1 / F, c2 / F
                w[i] = np.exp(-0.5 * v * v / F) / np.sqrt(2 * np.pi * F)
                ks[i] = k0
                xs[i, 0] = x0 + k0 * v
                xs[i, 1] = x1 + k1 * v
                xs[i, 2] = x2 + k2 * v
                P[0, 0] = p00 - k0 * c0
                P[0, 1] = p01 - k0 * c1
                P[0, 2] = p02 - k0 * c2
                P[1, 1] = p11 - k1 * c1
                P[1, 2] = p12 - k1 * c2
                P[2, 2] = p22 - k2 * c2
            else:
                xs[i, 0], xs[i, 1], xs[i, 2] = x0, x1, x2
                P[0, 0], P[0, 1], P[0, 2], P[1, 1], P[1, 2], P[2, 2] = p00, p01, p02, p11, p12, p22
            P[1, 0] = P[0, 1]
            P[2, 0] = P[0, 2]
            P[2, 1] = P[1, 2]
        pred[t] = m / N
        if observed:
            total = w.sum()
            if total <= 0.0:
                w[:] = 1.0 / N
            else:
                loglik += np.log(total / N)
                w /= total
            mean = 0.0
            b = 0.0
            k = 0.0
            hv = 0.0
            for i in range(N):
                mean += w[i] * xs[i, 0]
                b += w[i] * xs[i, 1]
                k += w[i] * ks[i]
                hv += w[i] * np.exp(h[i])
            var = 0.0
            for i in range(N):
                var += w[i] * (Ps[i, 0, 0] + (xs[i, 0] - mean) ** 2)
            filt[t], filt_var[t], gain[t], beta[t], vol[t] = mean, var, k, b, hv
            # systematic resampling
            u = np.random.rand() / N
            cum = w[0]
            j = 0
            for i in range(N):
                target = u + i / N
                while cum < target and j < N - 1:
                    j += 1
                    cum += w[j]
                x_new[i] = xs[j]
                P_new[i] = Ps[j]
                h_new[i] = h[j]
            xs[:] = x_new
            Ps[:] = P_new
            h[:] = h_new
        else:
            mean = 0.0
            for i in range(N):
                mean += xs[i, 0]
            filt[t] = mean / N
    return pred, filt, filt_var, gain, beta, vol, loglik


def ucsv_filter(y: pd.Series, pump: Optional[pd.Series], variance: pd.Series, rho: float = 0.0,
                gamma: float = GAMMA_MONTHLY, n_particles: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Real-time filter with a moving signal variance.  No parameter is
    estimated, so one pass over the series gives, for every month, the
    forecast made before the month is seen and the filtered signal after it.

    The starting distribution of the log variance is centred on the variance
    of the first twelve monthly changes less the sampling variance, with a
    standard deviation of one, so it is wide and uses only the first year.
    """
    idx = y.index
    yv = y.to_numpy(float)
    gv = pump.reindex(idx).to_numpy(float) if pump is not None else np.zeros(len(yv))
    rv = variance.reindex(idx).to_numpy(float)
    d = np.diff(yv)
    d = d[~np.isnan(d)][:12]
    r_start = np.nanmean(rv[:13]) if np.isfinite(np.nanmean(rv[:13])) else 0.05
    q0 = max(np.mean(d ** 2) - 2 * (1 - rho) * r_start, 0.05 * np.mean(d ** 2), 1e-6)
    pred, filt, fvar, gain, beta, vol, _ = _ucsv(yv, gv, rv, rho, gamma, pump is not None, n_particles, seed,
                                                 np.log(q0), 1.0)
    return pd.DataFrame({"forecast": pred, "filtered": filt, "filtered_sd": np.sqrt(fvar), "gain": gain,
                         "beta": beta, "signal_variance": vol}, index=idx)
