"""Accuracy measures and tests for recursive forecasts."""

from typing import Dict

import numpy as np
from scipy import stats as sps


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def oos_r2(y: np.ndarray, p: np.ndarray, p_bench: np.ndarray) -> float:
    """1 - MSE(model) / MSE(benchmark). Positive means the model is more accurate."""
    num = np.mean((y - p) ** 2)
    den = np.mean((y - p_bench) ** 2)
    return float(1.0 - num / den)


def _long_run_variance(x: np.ndarray, lags: int) -> float:
    x = x - x.mean()
    n = len(x)
    v = np.dot(x, x) / n
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1.0)
        v += 2.0 * w * np.dot(x[k:], x[:-k]) / n
    return float(v)


def diebold_mariano(y: np.ndarray, p: np.ndarray, p_bench: np.ndarray, horizon: int = 1) -> Dict[str, float]:
    """One-sided Diebold-Mariano test that the model beats the benchmark.

    Squared-error loss, Newey-West variance with max(horizon - 1, n^(1/3))
    lags, and the Harvey-Leybourne-Newbold small-sample correction with
    Student-t critical values. A small p-value favours the model.
    """
    d = (y - p_bench) ** 2 - (y - p) ** 2
    n = len(d)
    lags = int(max(horizon - 1, np.floor(n ** (1 / 3))))
    lags = min(lags, n - 2)
    v = _long_run_variance(d, lags)
    if v <= 0:
        return {"stat": np.nan, "p_value": np.nan}
    stat = d.mean() / np.sqrt(v / n)
    h = min(horizon, n - 1)
    correction = np.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-12))
    stat *= correction
    return {"stat": float(stat), "p_value": float(1 - sps.t.cdf(stat, df=n - 1))}


def clark_west(y: np.ndarray, p: np.ndarray, p_bench: np.ndarray, horizon: int = 1) -> Dict[str, float]:
    """Clark-West (2007) test for a model that nests the benchmark.

    Adjusts the loss differential for the noise the larger model adds when
    the benchmark is true. One-sided; a small p-value favours the model.
    """
    f = (y - p_bench) ** 2 - ((y - p) ** 2 - (p_bench - p) ** 2)
    n = len(f)
    lags = int(max(horizon - 1, np.floor(n ** (1 / 3))))
    lags = min(lags, n - 2)
    v = _long_run_variance(f, lags)
    if v <= 0:
        return {"stat": np.nan, "p_value": np.nan}
    stat = f.mean() / np.sqrt(v / n)
    return {"stat": float(stat), "p_value": float(1 - sps.norm.cdf(stat))}
