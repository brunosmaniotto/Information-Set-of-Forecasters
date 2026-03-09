"""Model Confidence Set (MCS) Test.

Hansen, Lunde, Nason (2011) procedure for identifying the set of
best models with equal predictive ability.
"""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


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

    Args:
        y_true: True values.
        predictions: Dict of model predictions.
        loss_type: Loss function type.

    Returns:
        Loss matrix (n_samples, n_models).
    """
    model_names = list(predictions.keys())
    n = len(y_true)
    m = len(model_names)

    losses = np.zeros((n, m))
    for j, name in enumerate(model_names):
        e = y_true - predictions[name]
        if loss_type == "squared":
            losses[:, j] = e ** 2
        else:
            losses[:, j] = np.abs(e)

    return losses


def mcs_test(
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    alpha: float = 0.10,
    n_bootstrap: int = 1000,
    loss_type: str = "squared",
    random_state: int = 42,
) -> MCSResult:
    """Perform Model Confidence Set test.

    Iteratively eliminates worst model until all remaining models
    have equal predictive ability.

    Args:
        y_true: True values.
        predictions: Dict mapping model names to predictions.
        alpha: Significance level.
        n_bootstrap: Number of bootstrap samples.
        loss_type: Loss function type.
        random_state: Random seed.

    Returns:
        MCSResult with set of best models.
    """
    np.random.seed(random_state)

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

    # Compute loss matrix
    losses = compute_relative_loss(y_true, predictions, loss_type)

    # Current set of models
    active_models = set(model_names)
    active_indices = {name: i for i, name in enumerate(model_names)}
    elimination_order = []
    p_values = {}

    while len(active_models) > 1:
        active_list = sorted(active_models)
        active_idx = [active_indices[name] for name in active_list]
        m_active = len(active_list)

        # Compute pairwise loss differentials
        d_ij = np.zeros((n, m_active, m_active))
        for i in range(m_active):
            for j in range(m_active):
                if i != j:
                    d_ij[:, i, j] = losses[:, active_idx[i]] - losses[:, active_idx[j]]

        # Compute mean loss relative to average
        d_bar = np.mean(losses[:, active_idx], axis=0)
        d_bar_avg = np.mean(d_bar)
        d_i = d_bar - d_bar_avg

        # T_R statistic (range)
        T_R = np.max(d_i) - np.min(d_i)

        # Bootstrap
        T_R_boot = np.zeros(n_bootstrap)
        for b in range(n_bootstrap):
            boot_idx = np.random.randint(0, n, size=n)
            losses_boot = losses[boot_idx][:, active_idx]
            d_bar_boot = np.mean(losses_boot, axis=0)
            d_bar_avg_boot = np.mean(d_bar_boot)
            d_i_boot = d_bar_boot - d_bar_avg_boot

            # Center bootstrap statistic
            d_i_centered = d_i_boot - d_i
            T_R_boot[b] = np.max(d_i_centered) - np.min(d_i_centered)

        # P-value
        p_value = np.mean(T_R_boot >= T_R)

        # Find worst model
        worst_idx = np.argmax(d_i)
        worst_model = active_list[worst_idx]

        p_values[worst_model] = p_value

        if p_value < alpha:
            # Reject H0: remove worst model
            active_models.remove(worst_model)
            elimination_order.append(worst_model)
        else:
            # Cannot reject: stop
            break

    # Remaining models are the MCS
    mcs_models = sorted(active_models)

    # Assign p-value of 1 to models in MCS
    for name in mcs_models:
        if name not in p_values:
            p_values[name] = 1.0

    return MCSResult(
        mcs_models=mcs_models,
        excluded_models=elimination_order,
        elimination_order=elimination_order,
        p_values=p_values,
        confidence_level=1 - alpha,
    )
