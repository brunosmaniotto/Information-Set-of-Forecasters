"""Hansen's Superior Predictive Ability (SPA) Test.

Tests whether any model beats a benchmark.
"""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class SPAResult:
    """Result of Superior Predictive Ability test."""

    benchmark: str
    spa_statistic: float
    p_value: float
    significant: bool
    superior_models: List[str]
    all_t_stats: Dict[str, float]


def spa_test(
    y_true: np.ndarray,
    benchmark_pred: np.ndarray,
    other_predictions: Dict[str, np.ndarray],
    benchmark_name: str = "benchmark",
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    loss_type: str = "squared",
    random_state: int = 42,
) -> SPAResult:
    """Perform Hansen's SPA test.

    Tests H0: No model has lower expected loss than benchmark.

    Args:
        y_true: True values.
        benchmark_pred: Benchmark model predictions.
        other_predictions: Dict of other model predictions.
        benchmark_name: Name of benchmark.
        n_bootstrap: Number of bootstrap samples.
        alpha: Significance level.
        loss_type: Loss function type.
        random_state: Random seed.

    Returns:
        SPAResult with test statistics.
    """
    np.random.seed(random_state)

    model_names = list(other_predictions.keys())
    n = len(y_true)
    m = len(model_names)

    if m == 0:
        return SPAResult(
            benchmark=benchmark_name,
            spa_statistic=0.0,
            p_value=1.0,
            significant=False,
            superior_models=[],
            all_t_stats={},
        )

    # Compute loss differentials relative to benchmark
    e_bench = y_true - benchmark_pred
    if loss_type == "squared":
        L_bench = e_bench ** 2
    else:
        L_bench = np.abs(e_bench)

    d = np.zeros((n, m))
    for j, name in enumerate(model_names):
        e = y_true - other_predictions[name]
        if loss_type == "squared":
            L = e ** 2
        else:
            L = np.abs(e)
        d[:, j] = L_bench - L  # Positive if model is better

    # Mean loss differentials
    d_bar = np.mean(d, axis=0)

    # Standard errors (HAC)
    se = np.std(d, axis=0, ddof=1) / np.sqrt(n)
    se = np.maximum(se, 1e-10)  # Avoid division by zero

    # Individual t-statistics
    t_stats = d_bar / se
    all_t_stats = dict(zip(model_names, t_stats))

    # SPA statistic (max t-stat)
    T_spa = np.max(t_stats)

    # Bootstrap for p-value
    T_spa_boot = np.zeros(n_bootstrap)

    for b in range(n_bootstrap):
        boot_idx = np.random.randint(0, n, size=n)
        d_boot = d[boot_idx]
        d_bar_boot = np.mean(d_boot, axis=0)

        # Center
        d_centered = d_bar_boot - d_bar
        se_boot = np.std(d_boot, axis=0, ddof=1) / np.sqrt(n)
        se_boot = np.maximum(se_boot, 1e-10)

        t_boot = d_centered / se_boot
        T_spa_boot[b] = np.max(t_boot)

    # P-value (one-sided: any model better?)
    p_value = np.mean(T_spa_boot >= T_spa)

    # Identify superior models (individual tests at alpha level)
    critical_value = np.percentile(T_spa_boot, 100 * (1 - alpha))
    superior_models = [
        name for name, t in all_t_stats.items()
        if t > critical_value
    ]

    return SPAResult(
        benchmark=benchmark_name,
        spa_statistic=float(T_spa),
        p_value=float(p_value),
        significant=p_value < alpha,
        superior_models=superior_models,
        all_t_stats=all_t_stats,
    )


def reality_check(
    y_true: np.ndarray,
    benchmark_pred: np.ndarray,
    other_predictions: Dict[str, np.ndarray],
    benchmark_name: str = "benchmark",
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    loss_type: str = "squared",
    random_state: int = 42,
) -> SPAResult:
    """White's Reality Check test.

    Similar to SPA but uses studentized statistic differently.
    This is a simplified version using same procedure as SPA.

    Args:
        Same as spa_test.

    Returns:
        SPAResult.
    """
    # For this implementation, use same procedure as SPA
    return spa_test(
        y_true, benchmark_pred, other_predictions,
        benchmark_name, n_bootstrap, alpha, loss_type, random_state
    )
