"""Diebold-Mariano Test for Forecast Comparison.

Tests whether two forecasts have equal predictive accuracy.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from scipy import stats


@dataclass
class DMTestResult:
    """Result of Diebold-Mariano test."""

    model1: str
    model2: str
    dm_statistic: float
    p_value: float
    loss_diff_mean: float
    significant: bool
    better_model: Optional[str]


def compute_loss_differential(
    y_true: np.ndarray,
    pred1: np.ndarray,
    pred2: np.ndarray,
    loss_type: str = "squared",
) -> np.ndarray:
    """Compute loss differential between two forecasts.

    Args:
        y_true: True values.
        pred1: Predictions from model 1.
        pred2: Predictions from model 2.
        loss_type: Loss function ('squared' or 'absolute').

    Returns:
        Array of loss differentials (d_t = L(e1) - L(e2)).
    """
    e1 = y_true - pred1
    e2 = y_true - pred2

    if loss_type == "squared":
        L1 = e1 ** 2
        L2 = e2 ** 2
    elif loss_type == "absolute":
        L1 = np.abs(e1)
        L2 = np.abs(e2)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    return L1 - L2


def dm_test(
    y_true: np.ndarray,
    pred1: np.ndarray,
    pred2: np.ndarray,
    model1_name: str = "model1",
    model2_name: str = "model2",
    h: int = 1,
    loss_type: str = "squared",
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> DMTestResult:
    """Perform Diebold-Mariano test.

    Tests H0: E[d_t] = 0 (equal predictive accuracy).

    Args:
        y_true: True values.
        pred1: Predictions from model 1.
        pred2: Predictions from model 2.
        model1_name: Name of model 1.
        model2_name: Name of model 2.
        h: Forecast horizon (for HAC variance).
        loss_type: Loss function type.
        alternative: 'two-sided', 'greater', or 'less'.
        alpha: Significance level.

    Returns:
        DMTestResult with test statistics.
    """
    # Compute loss differential
    d = compute_loss_differential(y_true, pred1, pred2, loss_type)
    n = len(d)

    # Mean loss differential
    d_bar = np.mean(d)

    # HAC variance (Newey-West)
    # Autocovariance up to h-1 lags
    gamma_0 = np.var(d, ddof=1)
    var_d_bar = gamma_0

    for k in range(1, h):
        gamma_k = np.cov(d[k:], d[:-k])[0, 1]
        # Newey-West weights
        weight = 1 - k / h
        var_d_bar += 2 * weight * gamma_k

    var_d_bar = var_d_bar / n

    # DM statistic
    if var_d_bar <= 0:
        dm_stat = 0.0
        p_value = 1.0
    else:
        dm_stat = d_bar / np.sqrt(var_d_bar)

        # P-value
        if alternative == "two-sided":
            p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
        elif alternative == "greater":
            p_value = 1 - stats.norm.cdf(dm_stat)
        else:  # less
            p_value = stats.norm.cdf(dm_stat)

    # Determine better model
    significant = p_value < alpha
    if significant:
        better_model = model2_name if d_bar > 0 else model1_name
    else:
        better_model = None

    return DMTestResult(
        model1=model1_name,
        model2=model2_name,
        dm_statistic=float(dm_stat),
        p_value=float(p_value),
        loss_diff_mean=float(d_bar),
        significant=significant,
        better_model=better_model,
    )


def pairwise_dm_tests(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    h: int = 1,
    alpha: float = 0.05,
) -> List[DMTestResult]:
    """Run pairwise DM tests for all model pairs.

    Args:
        y_true: True values.
        predictions: Dict mapping model names to predictions.
        h: Forecast horizon.
        alpha: Significance level.

    Returns:
        List of DMTestResults for all pairs.
    """
    model_names = list(predictions.keys())
    results = []

    for i, m1 in enumerate(model_names):
        for m2 in model_names[i + 1:]:
            result = dm_test(
                y_true,
                predictions[m1],
                predictions[m2],
                model1_name=m1,
                model2_name=m2,
                h=h,
                alpha=alpha,
            )
            results.append(result)

    return results


def holm_bonferroni_correction(
    results: List[DMTestResult],
    alpha: float = 0.05,
) -> List[DMTestResult]:
    """Apply Holm-Bonferroni correction to multiple tests.

    Args:
        results: List of DM test results.
        alpha: Family-wise error rate.

    Returns:
        Updated results with corrected significance.
    """
    # Sort by p-value
    sorted_results = sorted(results, key=lambda r: r.p_value)
    n = len(sorted_results)

    corrected = []
    for i, result in enumerate(sorted_results):
        # Holm-Bonferroni threshold
        threshold = alpha / (n - i)
        is_significant = result.p_value < threshold

        # Create new result with corrected significance
        corrected_result = DMTestResult(
            model1=result.model1,
            model2=result.model2,
            dm_statistic=result.dm_statistic,
            p_value=result.p_value,
            loss_diff_mean=result.loss_diff_mean,
            significant=is_significant,
            better_model=result.better_model if is_significant else None,
        )
        corrected.append(corrected_result)

    return corrected
