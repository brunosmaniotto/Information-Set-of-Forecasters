"""Accumulated Local Effects (ALE) Plots.

More robust alternative to PDP that handles correlated features.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class ALEResult:
    """Result of ALE analysis."""

    feature_name: str
    bin_edges: np.ndarray
    ale_values: np.ndarray  # ALE at each bin center


def compute_ale(
    model: Any,
    X: np.ndarray,
    feature_idx: int,
    feature_name: Optional[str] = None,
    n_bins: int = 20,
) -> ALEResult:
    """Compute Accumulated Local Effects.

    ALE avoids issues with correlated features by computing local effects.

    Args:
        model: Fitted model with predict method.
        X: Feature matrix.
        feature_idx: Index of feature to analyze.
        feature_name: Name of feature.
        n_bins: Number of bins for discretization.

    Returns:
        ALEResult with ALE values.
    """
    if feature_name is None:
        feature_name = f"feature_{feature_idx}"

    feature_values = X[:, feature_idx]
    n_samples = X.shape[0]

    # Create bins using quantiles
    percentiles = np.linspace(0, 100, n_bins + 1)
    bin_edges = np.percentile(feature_values, percentiles)
    # Ensure unique edges
    bin_edges = np.unique(bin_edges)
    n_bins = len(bin_edges) - 1

    if n_bins < 2:
        # Not enough unique values
        return ALEResult(
            feature_name=feature_name,
            bin_edges=bin_edges,
            ale_values=np.zeros(len(bin_edges) - 1),
        )

    # Compute local effects
    local_effects = np.zeros(n_bins)
    counts = np.zeros(n_bins)

    for i in range(n_bins):
        lower, upper = bin_edges[i], bin_edges[i + 1]

        # Find samples in this bin
        in_bin = (feature_values >= lower) & (feature_values < upper)
        if i == n_bins - 1:  # Include upper bound in last bin
            in_bin = (feature_values >= lower) & (feature_values <= upper)

        n_in_bin = np.sum(in_bin)
        if n_in_bin == 0:
            continue

        X_bin = X[in_bin]

        # Compute effect: f(upper) - f(lower)
        X_lower = X_bin.copy()
        X_lower[:, feature_idx] = lower
        X_upper = X_bin.copy()
        X_upper[:, feature_idx] = upper

        pred_lower = model.predict(X_lower)
        pred_upper = model.predict(X_upper)

        # Average local effect
        local_effects[i] = np.mean(pred_upper - pred_lower)
        counts[i] = n_in_bin

    # Accumulate effects
    ale_values = np.cumsum(local_effects)

    # Center ALE (mean zero)
    weights = counts / counts.sum()
    ale_values = ale_values - np.sum(ale_values * weights)

    return ALEResult(
        feature_name=feature_name,
        bin_edges=bin_edges,
        ale_values=ale_values,
    )


def compute_ale_2d(
    model: Any,
    X: np.ndarray,
    feature_idx_1: int,
    feature_idx_2: int,
    feature_name_1: Optional[str] = None,
    feature_name_2: Optional[str] = None,
    n_bins: int = 10,
) -> Dict:
    """Compute 2D ALE.

    Args:
        model: Fitted model.
        X: Feature matrix.
        feature_idx_1: Index of first feature.
        feature_idx_2: Index of second feature.
        feature_name_1: Name of first feature.
        feature_name_2: Name of second feature.
        n_bins: Number of bins per dimension.

    Returns:
        Dict with bin edges and 2D ALE values.
    """
    if feature_name_1 is None:
        feature_name_1 = f"feature_{feature_idx_1}"
    if feature_name_2 is None:
        feature_name_2 = f"feature_{feature_idx_2}"

    f1 = X[:, feature_idx_1]
    f2 = X[:, feature_idx_2]

    # Create bins
    bins_1 = np.unique(np.percentile(f1, np.linspace(0, 100, n_bins + 1)))
    bins_2 = np.unique(np.percentile(f2, np.linspace(0, 100, n_bins + 1)))

    n_bins_1 = len(bins_1) - 1
    n_bins_2 = len(bins_2) - 1

    # Compute 2D local effects
    ale_2d = np.zeros((n_bins_1, n_bins_2))

    for i in range(n_bins_1):
        for j in range(n_bins_2):
            # Find samples in this cell
            in_cell = (
                (f1 >= bins_1[i]) & (f1 < bins_1[i + 1]) &
                (f2 >= bins_2[j]) & (f2 < bins_2[j + 1])
            )

            if np.sum(in_cell) == 0:
                continue

            X_cell = X[in_cell]

            # Four corners
            X_ll = X_cell.copy()
            X_ll[:, feature_idx_1] = bins_1[i]
            X_ll[:, feature_idx_2] = bins_2[j]

            X_lu = X_cell.copy()
            X_lu[:, feature_idx_1] = bins_1[i]
            X_lu[:, feature_idx_2] = bins_2[j + 1]

            X_ul = X_cell.copy()
            X_ul[:, feature_idx_1] = bins_1[i + 1]
            X_ul[:, feature_idx_2] = bins_2[j]

            X_uu = X_cell.copy()
            X_uu[:, feature_idx_1] = bins_1[i + 1]
            X_uu[:, feature_idx_2] = bins_2[j + 1]

            # Second-order effect
            effect = (
                model.predict(X_uu) - model.predict(X_ul) -
                model.predict(X_lu) + model.predict(X_ll)
            )
            ale_2d[i, j] = np.mean(effect)

    # Accumulate
    ale_2d = np.cumsum(np.cumsum(ale_2d, axis=0), axis=1)

    # Center
    ale_2d = ale_2d - np.mean(ale_2d)

    return {
        "feature_name_1": feature_name_1,
        "feature_name_2": feature_name_2,
        "bins_1": bins_1,
        "bins_2": bins_2,
        "ale_values": ale_2d,
    }


def compute_all_ales(
    model: Any,
    X: np.ndarray,
    feature_names: List[str],
    top_k: int = 10,
    n_bins: int = 20,
) -> Dict[str, ALEResult]:
    """Compute ALE for top k features.

    Args:
        model: Fitted model.
        X: Feature matrix.
        feature_names: List of all feature names.
        top_k: Number of features to analyze.
        n_bins: Number of bins per feature.

    Returns:
        Dict mapping feature name to ALEResult.
    """
    # Get feature importance if available
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
        top_idx = np.argsort(importance)[-top_k:][::-1]
    elif hasattr(model, "coef_"):
        importance = np.abs(model.coef_).flatten()
        top_idx = np.argsort(importance)[-top_k:][::-1]
    else:
        top_idx = range(min(top_k, X.shape[1]))

    results = {}
    for idx in top_idx:
        name = feature_names[idx] if idx < len(feature_names) else f"feature_{idx}"
        results[name] = compute_ale(model, X, idx, name, n_bins=n_bins)

    return results
