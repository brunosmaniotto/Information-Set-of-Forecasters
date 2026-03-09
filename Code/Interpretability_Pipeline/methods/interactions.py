"""Feature Interaction Analysis using H-statistic.

Measures interaction strength between features using Friedman's H-statistic.

Reference:
    Friedman, J. H., & Popescu, B. E. (2008).
    Predictive learning via rule ensembles.
    The Annals of Applied Statistics, 2(3), 916-954.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class InteractionResult:
    """Result of interaction analysis."""

    # Pairwise H-statistics
    pairwise_h: Dict[Tuple[str, str], float]  # (feat_i, feat_j) -> H^2

    # Overall interaction strength per feature
    overall_h: Dict[str, float]  # feat -> H^2

    # Top interacting pairs
    top_pairs: List[Tuple[str, str, float]]  # [(feat_i, feat_j, H^2), ...]

    feature_names: List[str]


def _compute_partial_dependence(
    model: Any,
    X: np.ndarray,
    feature_indices: List[int],
    grid_resolution: int = 20,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Compute partial dependence for given features.

    Args:
        model: Fitted model.
        X: Data matrix.
        feature_indices: Indices of features.
        grid_resolution: Number of grid points.

    Returns:
        Tuple of (pd_values, grid_values_list).
    """
    n_samples = X.shape[0]
    n_features = len(feature_indices)

    # Create grid for each feature
    grids = []
    for idx in feature_indices:
        feature_values = X[:, idx]
        grid = np.linspace(
            np.percentile(feature_values, 5),
            np.percentile(feature_values, 95),
            grid_resolution
        )
        grids.append(grid)

    # For single feature
    if n_features == 1:
        grid = grids[0]
        pd_values = np.zeros(len(grid))

        for i, val in enumerate(grid):
            X_temp = X.copy()
            X_temp[:, feature_indices[0]] = val
            pd_values[i] = np.mean(model.predict(X_temp))

        return pd_values, grids

    # For two features
    elif n_features == 2:
        grid1, grid2 = grids
        pd_values = np.zeros((len(grid1), len(grid2)))

        for i, val1 in enumerate(grid1):
            for j, val2 in enumerate(grid2):
                X_temp = X.copy()
                X_temp[:, feature_indices[0]] = val1
                X_temp[:, feature_indices[1]] = val2
                pd_values[i, j] = np.mean(model.predict(X_temp))

        return pd_values, grids

    else:
        raise ValueError("Only 1 or 2 features supported")


def compute_h_statistic_pairwise(
    model: Any,
    X: np.ndarray,
    feature_i: int,
    feature_j: int,
    grid_resolution: int = 20,
) -> float:
    """Compute pairwise H-statistic between two features.

    H^2_{ij} measures the proportion of variance in f_{ij}(x_i, x_j)
    not captured by f_i(x_i) + f_j(x_j).

    Args:
        model: Fitted model.
        X: Data matrix.
        feature_i: First feature index.
        feature_j: Second feature index.
        grid_resolution: Grid resolution for PD.

    Returns:
        H^2 statistic (0 = no interaction, 1 = pure interaction).
    """
    # Compute individual partial dependences
    pd_i, grids_i = _compute_partial_dependence(
        model, X, [feature_i], grid_resolution
    )
    pd_j, grids_j = _compute_partial_dependence(
        model, X, [feature_j], grid_resolution
    )

    # Compute joint partial dependence
    pd_ij, grids_ij = _compute_partial_dependence(
        model, X, [feature_i, feature_j], grid_resolution
    )

    grid_i, grid_j = grids_ij

    # Center the partial dependences
    pd_i_centered = pd_i - np.mean(pd_i)
    pd_j_centered = pd_j - np.mean(pd_j)
    pd_ij_centered = pd_ij - np.mean(pd_ij)

    # Compute H-statistic
    # H^2 = sum((f_ij - f_i - f_j)^2) / sum(f_ij^2)
    numerator = 0.0
    denominator = 0.0

    for i in range(len(grid_i)):
        for j in range(len(grid_j)):
            # f_ij - f_i - f_j
            interaction = pd_ij_centered[i, j] - pd_i_centered[i] - pd_j_centered[j]
            numerator += interaction ** 2
            denominator += pd_ij_centered[i, j] ** 2

    if denominator < 1e-10:
        return 0.0

    h_squared = numerator / denominator
    return float(np.clip(h_squared, 0, 1))


def compute_h_statistic_overall(
    model: Any,
    X: np.ndarray,
    feature_idx: int,
    grid_resolution: int = 20,
    n_other_features: int = 5,
) -> float:
    """Compute overall H-statistic for a single feature.

    Measures total interaction strength of feature with all others.

    Args:
        model: Fitted model.
        X: Data matrix.
        feature_idx: Feature to analyze.
        grid_resolution: Grid resolution.
        n_other_features: Number of other features to consider.

    Returns:
        Overall H^2 statistic.
    """
    n_features = X.shape[1]

    # Select other features by variance/correlation
    other_indices = [i for i in range(n_features) if i != feature_idx]

    if len(other_indices) > n_other_features:
        # Select features with highest variance
        variances = np.var(X[:, other_indices], axis=0)
        top_idx = np.argsort(variances)[-n_other_features:]
        other_indices = [other_indices[i] for i in top_idx]

    # Compute average pairwise H-statistic
    h_values = []
    for other_idx in other_indices:
        try:
            h = compute_h_statistic_pairwise(
                model, X, feature_idx, other_idx, grid_resolution
            )
            h_values.append(h)
        except Exception:
            continue

    if not h_values:
        return 0.0

    return float(np.mean(h_values))


def analyze_interactions(
    model: Any,
    X: np.ndarray,
    feature_names: Optional[List[str]] = None,
    top_k_features: int = 10,
    grid_resolution: int = 15,
    random_state: int = 42,
) -> InteractionResult:
    """Analyze feature interactions using H-statistic.

    Args:
        model: Fitted model.
        X: Data matrix.
        feature_names: Names of features.
        top_k_features: Number of top features to analyze for interactions.
        grid_resolution: Grid resolution for partial dependence.
        random_state: Random seed.

    Returns:
        InteractionResult with pairwise and overall H-statistics.
    """
    np.random.seed(random_state)
    n_samples, n_features = X.shape

    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(n_features)]

    # Subsample if too many samples (PD computation is expensive)
    if n_samples > 500:
        indices = np.random.choice(n_samples, 500, replace=False)
        X = X[indices]

    # Select top features by variance
    variances = np.var(X, axis=0)
    top_indices = np.argsort(variances)[-top_k_features:]

    # Compute pairwise H-statistics
    pairwise_h = {}
    for i, idx_i in enumerate(top_indices):
        for idx_j in top_indices[i + 1:]:
            try:
                h = compute_h_statistic_pairwise(
                    model, X, idx_i, idx_j, grid_resolution
                )
                pair = (feature_names[idx_i], feature_names[idx_j])
                pairwise_h[pair] = h
            except Exception:
                continue

    # Compute overall H-statistics
    overall_h = {}
    for idx in top_indices:
        try:
            h = compute_h_statistic_overall(
                model, X, idx, grid_resolution,
                n_other_features=min(5, top_k_features - 1)
            )
            overall_h[feature_names[idx]] = h
        except Exception:
            overall_h[feature_names[idx]] = 0.0

    # Sort overall by interaction strength
    overall_h = dict(sorted(overall_h.items(), key=lambda x: x[1], reverse=True))

    # Get top interacting pairs
    top_pairs = sorted(
        [(k[0], k[1], v) for k, v in pairwise_h.items()],
        key=lambda x: x[2],
        reverse=True
    )[:10]

    return InteractionResult(
        pairwise_h=pairwise_h,
        overall_h=overall_h,
        top_pairs=top_pairs,
        feature_names=feature_names,
    )


def interaction_summary(result: InteractionResult) -> Dict:
    """Convert interaction result to summary dictionary.

    Args:
        result: InteractionResult.

    Returns:
        Summary dictionary for JSON serialization.
    """
    return {
        "method": "h_statistic",
        "overall_interaction_strength": result.overall_h,
        "top_interacting_pairs": [
            {"feature_1": p[0], "feature_2": p[1], "h_squared": p[2]}
            for p in result.top_pairs
        ],
        "pairwise_h_statistics": {
            f"{k[0]}__x__{k[1]}": v for k, v in result.pairwise_h.items()
        },
    }
