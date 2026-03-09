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


def gw_test(
    y_true: np.ndarray,
    pred1: np.ndarray,
    pred2: np.ndarray,
    instruments: np.ndarray,
    model1_name: str = "model1",
    model2_name: str = "model2",
    instrument_names: Optional[List[str]] = None,
    alpha: float = 0.05,
) -> GWTestResult:
    """Perform Giacomini-White conditional predictive ability test.

    Tests H0: E[h_t * d_t] = 0 for all instrument functions h_t.

    Args:
        y_true: True values.
        pred1: Predictions from model 1.
        pred2: Predictions from model 2.
        instruments: Instrument matrix (n_samples, n_instruments).
        model1_name: Name of model 1.
        model2_name: Name of model 2.
        instrument_names: Names of instruments.
        alpha: Significance level.

    Returns:
        GWTestResult with test statistics.
    """
    # Compute loss differential (squared error)
    e1 = y_true - pred1
    e2 = y_true - pred2
    d = e1 ** 2 - e2 ** 2
    n = len(d)

    # Ensure instruments is 2D
    if instruments.ndim == 1:
        instruments = instruments.reshape(-1, 1)

    # Add constant
    h = np.column_stack([np.ones(n), instruments])
    q = h.shape[1]  # Number of instruments including constant

    if instrument_names is None:
        instrument_names = [f"z_{i}" for i in range(instruments.shape[1])]
    instrument_names = ["const"] + instrument_names

    # Compute moments
    # f = h * d
    f = h * d.reshape(-1, 1)

    # Sample mean of moments
    f_bar = np.mean(f, axis=0)

    # HAC variance of f_bar
    # Using simple variance for now (could extend to Newey-West)
    S = np.cov(f.T, ddof=1) / n

    # Handle degenerate cases
    try:
        S_inv = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        # Regularize
        S_inv = np.linalg.inv(S + np.eye(q) * 1e-6)

    # GW statistic (chi-squared)
    gw_stat = n * f_bar @ S_inv @ f_bar

    # P-value
    p_value = 1 - stats.chi2.cdf(gw_stat, df=q)

    return GWTestResult(
        model1=model1_name,
        model2=model2_name,
        gw_statistic=float(gw_stat),
        p_value=float(p_value),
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
) -> GWTestResult:
    """Simple GW test with constant only (equivalent to DM test).

    Args:
        y_true: True values.
        pred1: Predictions from model 1.
        pred2: Predictions from model 2.
        model1_name: Name of model 1.
        model2_name: Name of model 2.
        alpha: Significance level.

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
