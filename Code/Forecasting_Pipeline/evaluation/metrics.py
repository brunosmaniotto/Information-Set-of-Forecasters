"""Evaluation Metrics.

RMSE, MAE, R² for model evaluation.
"""

from typing import Dict, List, Tuple

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error.

    Args:
        y_true: Actual values.
        y_pred: Predicted values.

    Returns:
        RMSE value.
    """
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error.

    Args:
        y_true: Actual values.
        y_pred: Predicted values.

    Returns:
        MAE value.
    """
    return float(np.mean(np.abs(y_true - y_pred)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Out-of-sample R² (coefficient of determination).

    Note: Can be negative if model is worse than predicting the mean.

    Args:
        y_true: Actual values.
        y_pred: Predicted values.

    Returns:
        R² value.
    """
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_tot == 0:
        return 0.0

    return float(1 - (ss_res / ss_tot))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error.

    Args:
        y_true: Actual values.
        y_pred: Predicted values.

    Returns:
        MAPE value (as percentage).
    """
    # Avoid division by zero
    mask = y_true != 0
    if not mask.any():
        return float("inf")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute all evaluation metrics.

    Args:
        y_true: Actual values.
        y_pred: Predicted values.

    Returns:
        Dictionary with RMSE, MAE, R², MAPE.
    """
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "r2": r2(y_true, y_pred),
        "mape": mape(y_true, y_pred),
    }


def compare_models(
    results: Dict[str, Dict[str, float]],
    metric: str = "rmse",
    ascending: bool = True,
) -> List[Tuple[str, float]]:
    """Rank models by a metric.

    Args:
        results: Dictionary mapping model names to metric dictionaries.
        metric: Metric to rank by ('rmse', 'mae', 'r2').
        ascending: If True, lower is better (for RMSE, MAE).

    Returns:
        List of (model_name, metric_value) tuples, sorted.
    """
    items = [(name, metrics[metric]) for name, metrics in results.items()]
    return sorted(items, key=lambda x: x[1], reverse=not ascending)


def select_top_k(
    results: Dict[str, Dict[str, float]],
    k: int = 5,
    metric: str = "rmse",
) -> List[str]:
    """Select top k models by metric.

    Args:
        results: Dictionary mapping model names to metrics.
        k: Number of models to select.
        metric: Metric to rank by.

    Returns:
        List of top k model names.
    """
    ascending = metric in ["rmse", "mae", "mape"]
    ranked = compare_models(results, metric=metric, ascending=ascending)
    return [name for name, _ in ranked[:k]]


def relative_rmse(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_benchmark: np.ndarray,
) -> float:
    """RMSE relative to benchmark (e.g., random walk).

    Args:
        y_true: Actual values.
        y_pred: Model predictions.
        y_benchmark: Benchmark predictions.

    Returns:
        Relative RMSE (< 1 means better than benchmark).
    """
    rmse_model = rmse(y_true, y_pred)
    rmse_bench = rmse(y_true, y_benchmark)

    if rmse_bench == 0:
        return float("inf") if rmse_model > 0 else 1.0

    return rmse_model / rmse_bench
