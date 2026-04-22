"""Diebold-Mariano Test for Forecast Comparison.

Tests whether two forecasts have equal predictive accuracy.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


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

    Notes:
        HAC truncation is q = h (inclusive) with Bartlett weights
        1 - k/(h+1) for k = 1, ..., h. At h=1 this includes the lag-1
        autocovariance of the loss differential, providing a robustness
        hedge over the theoretical MA(h-1) textbook choice q = h-1 for
        optimal h-step-ahead forecasts. See HLN (1997) and Clark-West
        for the robustness argument.
    """
    # Compute loss differential
    d = compute_loss_differential(y_true, pred1, pred2, loss_type)
    n = len(d)

    # Mean loss differential
    d_bar = np.mean(d)

    # HAC variance (Newey-West) with truncation q = h (inclusive).
    # Weights are Bartlett: 1 - k/(q+1) for k = 1, ..., q.
    gamma_0 = np.var(d, ddof=1)
    var_d_bar = gamma_0

    for k in range(1, h + 1):
        if k >= n:
            break
        gamma_k = np.cov(d[k:], d[:-k])[0, 1]
        weight = 1 - k / (h + 1)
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


def dm_test_from_errors(
    errors1: np.ndarray,
    errors2: np.ndarray,
    h: int = 1,
    loss_type: str = "squared",
) -> tuple[float, float]:
    """Thin wrapper around dm_test that accepts forecast errors directly.

    Returns (dm_statistic, p_value) matching the legacy signature used by
    Factor_Pipeline and Section_Specific.private_info call sites.

    Under squared loss, (y - p1)^2 - (y - p2)^2 = e1^2 - e2^2 when we set
    y = 0, p1 = -e1, p2 = -e2. This identity lets us delegate to dm_test
    without reimplementing the HAC variance.

    Args:
        errors1: Forecast errors from model 1 (y - pred1).
        errors2: Forecast errors from model 2 (y - pred2).
        h: Forecast horizon (for HAC variance).
        loss_type: 'squared' or 'absolute'.

    Returns:
        (dm_statistic, p_value). Returns (nan, nan) when n < 10.
    """
    errors1 = np.asarray(errors1)
    errors2 = np.asarray(errors2)
    n = len(errors1)
    if n < 10:
        return float("nan"), float("nan")

    y = np.zeros(n)
    pred1 = -errors1
    pred2 = -errors2
    result = dm_test(y, pred1, pred2, h=h, loss_type=loss_type)
    return result.dm_statistic, result.p_value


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
    """Apply Holm-Bonferroni correction to a list of DM test results.

    Delegates to ``statsmodels.stats.multitest.multipletests`` with
    method='holm'. Returns a list of updated DMTestResults with ``significant``
    reflecting the Holm decision at the given family-wise alpha. The returned
    list preserves the input order (not the sorted order).

    Args:
        results: List of DM test results.
        alpha: Family-wise error rate.

    Returns:
        List of DMTestResult with corrected significance flags.
    """
    if not results:
        return []

    pvals = [r.p_value for r in results]
    reject, _pvals_adj, _, _ = multipletests(pvals, alpha=alpha, method="holm")

    corrected = []
    for result, is_sig in zip(results, reject):
        corrected.append(
            DMTestResult(
                model1=result.model1,
                model2=result.model2,
                dm_statistic=result.dm_statistic,
                p_value=result.p_value,
                loss_diff_mean=result.loss_diff_mean,
                significant=bool(is_sig),
                better_model=result.better_model if is_sig else None,
            )
        )
    return corrected


def _adjust_pvalue_matrix(M: pd.DataFrame, method: str) -> pd.DataFrame:
    """Adjust the upper-triangle p-values of a symmetric pairwise matrix.

    The matrix is expected to be square with matching row/column labels and
    1.0 on the diagonal. Unique pairs are taken from the upper triangle,
    adjusted via ``statsmodels.stats.multitest.multipletests`` with the
    specified method, and written back symmetrically. The diagonal remains 1.0.

    Args:
        M: Symmetric pairwise p-value DataFrame.
        method: Any method string accepted by ``multipletests`` (e.g. "holm",
            "fdr_bh", "bonferroni").

    Returns:
        A new DataFrame with adjusted p-values; same shape and labels.
    """
    names = list(M.index)
    n = len(names)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if not pairs:
        return M.copy()

    pvals = np.array([M.iloc[i, j] for i, j in pairs])
    _reject, pvals_adj, _, _ = multipletests(pvals, method=method)

    out = np.ones((n, n))
    for (i, j), p_adj in zip(pairs, pvals_adj):
        out[i, j] = p_adj
        out[j, i] = p_adj
    return pd.DataFrame(out, index=names, columns=names)


def holm_adjust_pvalue_matrix(M: pd.DataFrame) -> pd.DataFrame:
    """Holm-Bonferroni adjust the upper-triangle p-values of a symmetric matrix.

    Controls the family-wise error rate (FWER) across the unique pairs.
    See _adjust_pvalue_matrix for details.
    """
    return _adjust_pvalue_matrix(M, method="holm")


def bh_adjust_pvalue_matrix(M: pd.DataFrame) -> pd.DataFrame:
    """Benjamini-Hochberg adjust the upper-triangle p-values of a symmetric matrix.

    Controls the false discovery rate (FDR) across the unique pairs. Less
    conservative than Holm when there are many true effects.
    """
    return _adjust_pvalue_matrix(M, method="fdr_bh")
