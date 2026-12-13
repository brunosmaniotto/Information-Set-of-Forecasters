"""Year-ahead CPI inflation in real time: the surveys against model benchmarks.

Every forecast is dated to the survey (the Michigan survey on day 21 of its
month, the SPF at its deadline) and uses the data and the vintages of that
date. The benchmarks:

    past-year inflation      inflation of the last twelve months
    smoothed inflation       exponential smoothing of monthly inflation, the
                             reduced form of a trend model; gain chosen on the
                             last ten years
    Phillips curves          four direct regressions on inflation and a measure
                             of slack, averaged
    small VAR                monthly inflation, unemployment, industrial
                             production and employment, six lags, Minnesota
                             prior, iterated
    glide path               last three months of inflation decaying toward the
                             latest SPF ten-year forecast at the rate of Faust
                             and Wright (2013), nothing estimated
    machine learning         all variables of the survey date, without the survey

The module holds the pieces; run_inflation_race.py runs the comparison.
"""
from typing import Sequence

import numpy as np
import pandas as pd

from . import survey_date as sd

PHILLIPS = {"headline, unemployment": ["cpi_yoy", "unrate_level"],
            "core, unemployment": ["core_yoy", "unrate_level"],
            "headline, change in unemployment": ["cpi_yoy", "unrate_chg_12m"],
            "headline, unemployment and employment": ["cpi_yoy", "cpi_3m_ann", "unrate_level", "emp_yoy"]}
GLIDE_RHO = 0.46                                       # quarterly persistence of the inflation gap
GLIDE_WEIGHT = float(np.mean([GLIDE_RHO ** h for h in range(1, 5)]))   # average over the next four quarters


def monthly_data(raw_dir: str, asof: pd.Timestamp, start: str = "1985-01"):
    """Log CPI and the VAR's variables as they stood on `asof`."""
    cpi = np.log(sd._vintage(sd._rtdsm(raw_dir, "rtdsm_pcpimvmd.xlsx"), "PCPI", asof, False))
    ip = np.log(sd._vintage(sd._rtdsm(raw_dir, "rtdsm_iptmvmd.xlsx"), "IPT", asof, False))
    emp = np.log(sd._vintage(sd._rtdsm(raw_dir, "rtdsm_employmvmd.xlsx"), "EMPLOY", asof, False))
    u = sd._alfred_asof(raw_dir, "UNRATE", asof)
    d = pd.DataFrame({"infl": 1200 * cpi.diff(), "u": u, "ip": 1200 * ip.diff(), "emp": 1200 * emp.diff()}).dropna()
    return cpi, d[start:]


def bvar_path(d: pd.DataFrame, steps: int, lags: int = 6, lam: float = 0.2, theta: float = 0.5,
              random_walk: Sequence[int] = (1,)) -> np.ndarray:
    """Forecast path of the first column from a VAR with a Minnesota prior.

    Posterior mean equation by equation. The prior mean of the first own lag
    is one for the columns in `random_walk` (the unemployment rate) and zero
    for the others (growth rates); `lam` is the overall tightness and `theta`
    the extra tightness on other variables' lags.
    """
    Y = d.to_numpy(float); n, k = Y.shape
    X = np.column_stack([np.ones(n - lags)] + [Y[lags - l:n - l] for l in range(1, lags + 1)]); T = Y[lags:]
    sig = np.array([np.std(np.diff(Y[:, j])) if j in random_walk else np.std(Y[1:, j] - np.polyval(np.polyfit(Y[:-1, j], Y[1:, j], 1), Y[:-1, j])) for j in range(k)])
    B = np.zeros((X.shape[1], k))
    for i in range(k):
        b0 = np.zeros(X.shape[1]); prec = np.zeros(X.shape[1]); prec[0] = 1e-8
        if i in random_walk:
            b0[1 + i] = 1.0
        for l in range(1, lags + 1):
            for j in range(k):
                sdv = lam / l if j == i else lam * theta * sig[i] / sig[j] / l
                prec[1 + (l - 1) * k + j] = 1 / sdv ** 2
        A = X.T @ X / sig[i] ** 2 + np.diag(prec)
        B[:, i] = np.linalg.solve(A, X.T @ T[:, i] / sig[i] ** 2 + prec * b0)
    hist = list(Y[-lags:]); out = []
    for _ in range(steps):
        x = np.concatenate([[1.0]] + [hist[-l] for l in range(1, lags + 1)]); y = x @ B
        out.append(y); hist.append(y)
    return np.array(out)[:, 0]


def smoothed_level(x: pd.Series) -> float:
    """Exponential smoothing of monthly inflation, gain chosen on the last ten years (reduced form of the trend model)."""
    best = None
    for g in (0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.24, 0.32):
        lev = x.iloc[:24].mean()
        err = []
        for v in x.iloc[24:]:
            err.append(v - lev)
            lev += g * (v - lev)
        sse = np.sum(np.square(err[-120:]))
        if best is None or sse < best[0]:
            best = (sse, lev)
    return best[1]


def year_ahead(cpi_log, monthly_forecast, period):
    """Inflation of the survey's target period from known log prices and forecast monthly inflation (annual rate)."""
    last = cpi_log.index[-1]
    path = cpi_log.copy()
    lv = path.iloc[-1]
    for h, v in enumerate(monthly_forecast, 1):
        lv += v / 1200
        path.loc[last + h] = lv
    P = np.exp(path)
    if period.freqstr.startswith("M"):
        return 100 * (P[period + 12] / P[period] - 1)
    a = P[(period + 4).asfreq("M", how="start"):(period + 4).asfreq("M", how="end")].mean()
    b = P[period.asfreq("M", how="start"):period.asfreq("M", how="end")].mean()
    return 100 * (a / b - 1)


def glide_path(last_quarter_inflation: float, anchor: float) -> float:
    """Average inflation of the next four quarters when the gap to the anchor decays at GLIDE_RHO."""
    return anchor + GLIDE_WEIGHT * (last_quarter_inflation - anchor)


def trailing_bias(survey: pd.Series, realized: pd.Series, delay: int, window: int) -> pd.Series:
    """Mean error of the survey over the last `window` forecasts whose outcome was known at each date."""
    return (survey - realized).shift(delay).rolling(window, min_periods=window).mean()


def newey_west(y: np.ndarray, X: np.ndarray, lags: int):
    """Least squares coefficients and Newey-West standard errors."""
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, lags + 1):
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None])
        S += (1 - L / (lags + 1)) * (G + G.T)
    V = np.linalg.inv(X.T @ X) @ S @ np.linalg.inv(X.T @ X)
    return b, np.sqrt(np.diag(V))
