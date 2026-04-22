"""Hansen's Superior Predictive Ability (SPA) test.

Hansen (2005), "A Test for Superior Predictive Ability", Journal of
Business and Economic Statistics. Tests whether any model has lower
expected loss than a designated benchmark, with proper handling of
nuisance parameters under the constrained null.

Implementation details:

- **Bootstrap:** Politis-Romano (1994) stationary bootstrap with mean
  block length ``max(2, n**(1/3))``, preserving temporal dependence in
  loss differentials.

- **Standard errors:** Newey-West HAC with truncation lag
  ``round(n**(1/3))``.

- **Re-studentization:** each bootstrap replicate computes its own HAC
  LRV and uses it in the denominator. Without this the bootstrap
  under-disperses and the test over-rejects.

- **Hansen's recentering:** models with ``d_bar_i < -A_n * sqrt(omega_ii/n)``
  (where ``A_n = sqrt(2 log log n)``) are treated as "clearly inferior" to
  the benchmark and excluded from the max statistic in the bootstrap.
  This is the key difference from White (2000) Reality Check and gives
  the SPA test its improved power.
"""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from ._bootstrap import (
    default_block_length,
    default_hac_lags,
    newey_west_lrv,
    stationary_bootstrap_indices,
)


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
    """Perform Hansen's (2005) SPA test.

    Tests H0: mu_i := E[L(benchmark) - L(model_i)] <= 0 for all i, i.e.
    no alternative has lower expected loss than the benchmark.

    Rejection of H0 means at least one model is a superior predictor.

    Args:
        y_true: True values.
        benchmark_pred: Benchmark model predictions.
        other_predictions: Dict of alternative model predictions.
        benchmark_name: Name of benchmark.
        n_bootstrap: Number of stationary-bootstrap replicates.
        alpha: Significance level.
        loss_type: 'squared' or 'absolute'.
        random_state: Random seed.

    Returns:
        SPAResult. ``superior_models`` lists alternatives with per-model
        t-statistics exceeding the (1-alpha) quantile of the bootstrap
        null distribution.
    """
    rng = np.random.default_rng(random_state)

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

    # Loss differentials: d_{t,i} = L(benchmark_t) - L(model_i, t).
    # Positive values mean the alternative is better than the benchmark.
    e_bench = y_true - benchmark_pred
    L_bench = e_bench ** 2 if loss_type == "squared" else np.abs(e_bench)

    d = np.zeros((n, m))
    for j, name in enumerate(model_names):
        e = y_true - other_predictions[name]
        L = e ** 2 if loss_type == "squared" else np.abs(e)
        d[:, j] = L_bench - L

    # Sample statistics.
    d_bar = d.mean(axis=0)
    hac_lags = default_hac_lags(n)
    omega = np.array([newey_west_lrv(d[:, j], hac_lags) for j in range(m)])
    se = np.sqrt(omega / n)
    se = np.maximum(se, 1e-12)

    t_stats = d_bar / se
    all_t_stats = dict(zip(model_names, t_stats))
    T_spa = float(np.max(t_stats))

    # Hansen's recentering: any model whose in-sample mean loss
    # differential falls far below zero is "clearly inferior" and gets
    # zeroed out in the max statistic under H0. A_n = sqrt(2 log log n)
    # is the threshold scale from Hansen (2005).
    A_n = float(np.sqrt(2.0 * np.log(np.log(max(3, n)))))
    include = d_bar >= -A_n * se  # keep models not clearly inferior

    # Stationary-bootstrap null distribution of T_spa.
    block_len = default_block_length(n)
    T_spa_boot = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = stationary_bootstrap_indices(n, block_len, rng)
        d_b = d[idx]
        d_bar_b = d_b.mean(axis=0)
        omega_b = np.array([newey_west_lrv(d_b[:, j], hac_lags) for j in range(m)])
        se_b = np.sqrt(np.maximum(omega_b, 1e-12) / n)
        # (d_bar_b - d_bar) / se_b mimics (d_bar - mu) / se under H0: mu = 0.
        t_b = (d_bar_b - d_bar) / se_b
        # Apply Hansen recentering.
        t_b_kept = np.where(include, t_b, -np.inf)
        T_spa_boot[b] = float(np.max(t_b_kept)) if include.any() else 0.0

    p_value = float(np.mean(T_spa_boot >= T_spa))

    # Per-model critical value for identifying which alternatives are
    # individually superior.
    critical_value = float(np.percentile(T_spa_boot, 100 * (1 - alpha)))
    superior_models = [name for name, t in all_t_stats.items() if t > critical_value]

    return SPAResult(
        benchmark=benchmark_name,
        spa_statistic=T_spa,
        p_value=p_value,
        significant=p_value < alpha,
        superior_models=superior_models,
        all_t_stats={k: float(v) for k, v in all_t_stats.items()},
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
    """White's (2000) Reality Check: same bootstrap as SPA but no recentering.

    Returned as a genuinely distinct test (not an alias of ``spa_test``).
    The only difference is that all alternatives contribute to the max
    statistic regardless of their sample mean loss differential.
    """
    rng = np.random.default_rng(random_state)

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

    e_bench = y_true - benchmark_pred
    L_bench = e_bench ** 2 if loss_type == "squared" else np.abs(e_bench)
    d = np.zeros((n, m))
    for j, name in enumerate(model_names):
        e = y_true - other_predictions[name]
        L = e ** 2 if loss_type == "squared" else np.abs(e)
        d[:, j] = L_bench - L

    d_bar = d.mean(axis=0)
    hac_lags = default_hac_lags(n)
    omega = np.array([newey_west_lrv(d[:, j], hac_lags) for j in range(m)])
    se = np.sqrt(omega / n)
    se = np.maximum(se, 1e-12)

    t_stats = d_bar / se
    all_t_stats = dict(zip(model_names, t_stats))
    T_rc = float(np.max(t_stats))

    block_len = default_block_length(n)
    T_rc_boot = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = stationary_bootstrap_indices(n, block_len, rng)
        d_b = d[idx]
        d_bar_b = d_b.mean(axis=0)
        omega_b = np.array([newey_west_lrv(d_b[:, j], hac_lags) for j in range(m)])
        se_b = np.sqrt(np.maximum(omega_b, 1e-12) / n)
        t_b = (d_bar_b - d_bar) / se_b
        T_rc_boot[b] = float(np.max(t_b))

    p_value = float(np.mean(T_rc_boot >= T_rc))
    critical_value = float(np.percentile(T_rc_boot, 100 * (1 - alpha)))
    superior_models = [name for name, t in all_t_stats.items() if t > critical_value]

    return SPAResult(
        benchmark=benchmark_name,
        spa_statistic=T_rc,
        p_value=p_value,
        significant=p_value < alpha,
        superior_models=superior_models,
        all_t_stats={k: float(v) for k, v in all_t_stats.items()},
    )
