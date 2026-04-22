"""Giacomini-White Test for Conditional Predictive Ability.

Tests whether forecast performance varies with economic conditions.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from scipy import stats


@dataclass
class GWTestResult:
    """Result of Giacomini-White test."""

    model1: str
    model2: str
    gw_statistic: float
    p_value: float
    df: int
    significant: bool
    instruments: List[str]


def _gw_wald_from_d(
    d: np.ndarray,
    instruments: np.ndarray,
    hac_lags: int,
) -> tuple[float, float, int]:
    """Core GW Wald computation from an already-formed loss differential.

    Returns (statistic, p-value, dof). instruments may have 0 columns
    (constant-only test).
    """
    n = len(d)
    if instruments.ndim == 1:
        instruments = instruments.reshape(-1, 1)
    h = np.column_stack([np.ones(n), instruments]) if instruments.shape[1] > 0 \
        else np.ones((n, 1))
    q = h.shape[1]

    f = h * d.reshape(-1, 1)
    f_bar = np.mean(f, axis=0)
    f_centered = f - f_bar

    S = (f_centered.T @ f_centered) / (n - 1)
    for ell in range(1, hac_lags + 1):
        if ell >= n:
            break
        gamma = (f_centered[ell:].T @ f_centered[:-ell]) / (n - 1)
        w = 1 - ell / (hac_lags + 1)
        S = S + w * (gamma + gamma.T)

    try:
        S_inv = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        S_inv = np.linalg.inv(S + np.eye(q) * 1e-6)

    stat = float(n * f_bar @ S_inv @ f_bar)
    p = float(1 - stats.chi2.cdf(stat, df=q))
    return stat, p, q


def gw_test_from_d(
    d: np.ndarray,
    instruments: np.ndarray,
    hac_lags: int = 0,
    model1_name: str = "model1",
    model2_name: str = "model2",
    instrument_names: Optional[List[str]] = None,
    alpha: float = 0.05,
) -> GWTestResult:
    """GW test entry point that takes the loss differential d directly.

    Convenient when d is already in hand (e.g., when running multiple
    instrument variants on the same pair without recomputing d each time).
    """
    if instruments.ndim == 1:
        instruments = instruments.reshape(-1, 1)
    if instrument_names is None:
        instrument_names = [f"z_{i}" for i in range(instruments.shape[1])]
    instrument_names = ["const"] + list(instrument_names)

    stat, p, q = _gw_wald_from_d(d, instruments, hac_lags)
    return GWTestResult(
        model1=model1_name,
        model2=model2_name,
        gw_statistic=stat,
        p_value=p,
        df=q,
        significant=p < alpha,
        instruments=instrument_names,
    )


def gw_test(
    y_true: np.ndarray,
    pred1: np.ndarray,
    pred2: np.ndarray,
    instruments: np.ndarray,
    model1_name: str = "model1",
    model2_name: str = "model2",
    instrument_names: Optional[List[str]] = None,
    alpha: float = 0.05,
    hac_lags: int = 0,
) -> GWTestResult:
    """Perform Giacomini-White conditional predictive ability test.

    Tests H0: E[h_t * d_t] = 0 for all instrument functions h_t, where
    h_t = (1, z_t) and d_t = (y - pred1)^2 - (y - pred2)^2.

    Implementation follows the standard GW Wald form:
        Wald = n * f_bar' * S^{-1} * f_bar  ~  chi^2(q)
    where f_t = h_t * d_t and S is the long-run variance of f_t (NOT the
    variance of f_bar). With ``hac_lags = k > 0`` the LRV uses a Bartlett
    kernel with truncation lag k; with ``hac_lags = 0`` it uses the iid
    sample covariance.

    Args:
        y_true: True values.
        pred1: Predictions from model 1.
        pred2: Predictions from model 2.
        instruments: Instrument matrix (n_samples, n_instruments).
        model1_name: Name of model 1.
        model2_name: Name of model 2.
        instrument_names: Names of instruments.
        alpha: Significance level.
        hac_lags: Newey-West/Bartlett truncation lag for the LRV
            (default 0 = iid).

    Returns:
        GWTestResult with test statistics.
    """
    d = (y_true - pred1) ** 2 - (y_true - pred2) ** 2
    if instruments.ndim == 1:
        instruments = instruments.reshape(-1, 1)
    if instrument_names is None:
        instrument_names = [f"z_{i}" for i in range(instruments.shape[1])]
    instrument_names = ["const"] + list(instrument_names)

    stat, p_value, q = _gw_wald_from_d(d, instruments, hac_lags)
    return GWTestResult(
        model1=model1_name,
        model2=model2_name,
        gw_statistic=stat,
        p_value=p_value,
        df=q,
        significant=p_value < alpha,
        instruments=instrument_names,
    )


def gw_test_simple(
    y_true: np.ndarray,
    pred1: np.ndarray,
    pred2: np.ndarray,
    model1_name: str = "model1",
    model2_name: str = "model2",
    alpha: float = 0.05,
    hac_lags: int = 0,
) -> GWTestResult:
    """Simple GW test with constant only (chi-squared form of DM test).

    Args:
        y_true: True values.
        pred1: Predictions from model 1.
        pred2: Predictions from model 2.
        model1_name: Name of model 1.
        model2_name: Name of model 2.
        alpha: Significance level.
        hac_lags: Bartlett truncation for the LRV (default 0 = iid).

    Returns:
        GWTestResult.
    """
    # No instruments (just constant)
    n = len(y_true)
    instruments = np.zeros((n, 0))

    return gw_test(
        y_true, pred1, pred2, instruments,
        model1_name, model2_name,
        instrument_names=[],
        alpha=alpha,
        hac_lags=hac_lags,
    )


def gw_test_recession(
    y_true: np.ndarray,
    pred1: np.ndarray,
    pred2: np.ndarray,
    recession_indicator: np.ndarray,
    model1_name: str = "model1",
    model2_name: str = "model2",
    alpha: float = 0.05,
) -> GWTestResult:
    """GW test with recession indicator as instrument.

    Tests whether relative forecast accuracy differs in recessions.

    Args:
        y_true: True values.
        pred1: Predictions from model 1.
        pred2: Predictions from model 2.
        recession_indicator: Binary recession indicator.
        model1_name: Name of model 1.
        model2_name: Name of model 2.
        alpha: Significance level.

    Returns:
        GWTestResult.
    """
    instruments = recession_indicator.reshape(-1, 1)

    return gw_test(
        y_true, pred1, pred2, instruments,
        model1_name, model2_name,
        instrument_names=["recession"],
        alpha=alpha,
    )
