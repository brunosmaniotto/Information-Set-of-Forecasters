"""Model Confidence Set (MCS) test.

Hansen, Lunde & Nason (2011), "The Model Confidence Set", Econometrica.
Iteratively eliminates the worst model until the remaining set has
equal predictive ability under a specified confidence level.

Implementation uses the T_R range statistic and a Politis-Romano (1994)
stationary bootstrap for the null distribution, with mean block length
``max(2, n**(1/3))`` to preserve serial correlation in loss differentials.
"""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from ._bootstrap import default_block_length, stationary_bootstrap_indices


@dataclass
class MCSResult:
    """Result of Model Confidence Set test."""

    mcs_models: List[str]
    excluded_models: List[str]
    elimination_order: List[str]
    p_values: Dict[str, float]
    confidence_level: float


def compute_relative_loss(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    loss_type: str = "squared",
) -> np.ndarray:
    """Compute loss matrix for all models.

    Returns:
        (n_samples, n_models) loss matrix.
    """
    model_names = list(predictions.keys())
    n = len(y_true)
    m = len(model_names)
    losses = np.zeros((n, m))
    for j, name in enumerate(model_names):
        e = y_true - predictions[name]
        losses[:, j] = e ** 2 if loss_type == "squared" else np.abs(e)
    return losses


def mcs_test(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    alpha: float = 0.10,
    n_bootstrap: int = 1000,
    loss_type: str = "squared",
    random_state: int = 42,
) -> MCSResult:
    """Perform Model Confidence Set (HLN 2011) test with stationary bootstrap.

    Iteratively tests equal predictive ability across the currently-active
    models via a range test statistic, resampling loss trajectories with a
    block-preserving bootstrap. If rejected, the worst model is dropped
    and the test is repeated.

    Args:
        y_true: True values.
        predictions: Dict mapping model names to predictions.
        alpha: Significance level (1-alpha = confidence level for the MCS).
        n_bootstrap: Number of stationary-bootstrap replicates.
        loss_type: 'squared' or 'absolute'.
        random_state: Random seed.

    Returns:
        MCSResult.
    """
    rng = np.random.default_rng(random_state)

    model_names = list(predictions.keys())
    n = len(y_true)
    m = len(model_names)

    if m < 2:
        return MCSResult(
            mcs_models=model_names,
            excluded_models=[],
            elimination_order=[],
            p_values={name: 1.0 for name in model_names},
            confidence_level=1 - alpha,
        )

    losses = compute_relative_loss(y_true, predictions, loss_type)
    block_len = default_block_length(n)

    active_models = set(model_names)
    active_indices = {name: i for i, name in enumerate(model_names)}
    elimination_order: List[str] = []
    p_values: Dict[str, float] = {}

    while len(active_models) > 1:
        active_list = sorted(active_models)
        active_idx = [active_indices[name] for name in active_list]
        active_losses = losses[:, active_idx]

        # Sample statistics: model-level mean loss and deviations from mean-of-means.
        d_bar = active_losses.mean(axis=0)          # (m_active,)
        d_bar_avg = d_bar.mean()
        d_i = d_bar - d_bar_avg
        T_R = float(np.max(d_i) - np.min(d_i))

        # Bootstrap null distribution of T_R via stationary bootstrap.
        T_R_boot = np.empty(n_bootstrap)
        for b in range(n_bootstrap):
            idx = stationary_bootstrap_indices(n, block_len, rng)
            losses_b = active_losses[idx]
            d_bar_b = losses_b.mean(axis=0)
            # Center so the bootstrap null has d_i = 0.
            d_i_b = (d_bar_b - d_bar_b.mean()) - d_i
            T_R_boot[b] = float(np.max(d_i_b) - np.min(d_i_b))

        p_value = float(np.mean(T_R_boot >= T_R))

        worst_model = active_list[int(np.argmax(d_i))]
        p_values[worst_model] = p_value

        if p_value < alpha:
            active_models.remove(worst_model)
            elimination_order.append(worst_model)
        else:
            break

    mcs_models = sorted(active_models)
    for name in mcs_models:
        p_values.setdefault(name, 1.0)

    return MCSResult(
        mcs_models=mcs_models,
        excluded_models=elimination_order,
        elimination_order=elimination_order,
        p_values=p_values,
        confidence_level=1 - alpha,
    )
