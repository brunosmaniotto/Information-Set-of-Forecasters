"""Partial Dependence Plots (PDP) and Individual Conditional Expectation (ICE).

Visualize marginal effect of features on predictions.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class PDPResult:
    """Result of PDP/ICE analysis."""

    feature_name: str
    grid_values: np.ndarray
    pdp_values: np.ndarray  # Mean prediction at each grid point
    ice_values: Optional[np.ndarray]  # (n_samples, n_grid_points)


def compute_pdp(
    model: Any,
    X: np.ndarray,
    feature_idx: int,
    feature_name: Optional[str] = None,
    n_grid_points: int = 50,
    percentiles: Tuple[float, float] = (0.05, 0.95),
    include_ice: bool = False,
) -> PDPResult:
    """Compute Partial Dependence Plot.

    Args:
        model: Fitted model with predict method.
        X: Feature matrix.
        feature_idx: Index of feature to analyze.
        feature_name: Name of feature.
        n_grid_points: Number of grid points.
        percentiles: Range of feature values to use.
        include_ice: Whether to include ICE curves.

    Returns:
        PDPResult with PDP values.
    """
    if feature_name is None:
        feature_name = f"feature_{feature_idx}"

    # Create grid
    feature_values = X[:, feature_idx]
    grid_min = np.percentile(feature_values, percentiles[0] * 100)
    grid_max = np.percentile(feature_values, percentiles[1] * 100)
    grid = np.linspace(grid_min, grid_max, n_grid_points)

    n_samples = X.shape[0]
    predictions = np.zeros((n_samples, n_grid_points))

    # For each grid value, replace feature and predict
    for i, val in enumerate(grid):
        X_modified = X.copy()
        X_modified[:, feature_idx] = val
        predictions[:, i] = model.predict(X_modified)

    # PDP is mean across samples
    pdp_values = np.mean(predictions, axis=0)

    # ICE is individual curves
    ice_values = predictions if include_ice else None

    return PDPResult(
        feature_name=feature_name,
        grid_values=grid,
        pdp_values=pdp_values,
        ice_values=ice_values,
    )


def compute_pdp_2d(
    model: Any,
    X: np.ndarray,
    feature_idx_1: int,
    feature_idx_2: int,
    feature_name_1: Optional[str] = None,
    feature_name_2: Optional[str] = None,
    n_grid_points: int = 20,
) -> Dict:
    """Compute 2D Partial Dependence Plot.

    Args:
        model: Fitted model.
        X: Feature matrix.
        feature_idx_1: Index of first feature.
        feature_idx_2: Index of second feature.
        feature_name_1: Name of first feature.
        feature_name_2: Name of second feature.
        n_grid_points: Number of grid points per dimension.

    Returns:
        Dict with grid and PDP values.
    """
    if feature_name_1 is None:
        feature_name_1 = f"feature_{feature_idx_1}"
    if feature_name_2 is None:
        feature_name_2 = f"feature_{feature_idx_2}"

    # Create grids
    f1_min, f1_max = np.percentile(X[:, feature_idx_1], [5, 95])
    f2_min, f2_max = np.percentile(X[:, feature_idx_2], [5, 95])

    grid_1 = np.linspace(f1_min, f1_max, n_grid_points)
    grid_2 = np.linspace(f2_min, f2_max, n_grid_points)

    pdp_values = np.zeros((n_grid_points, n_grid_points))

    for i, v1 in enumerate(grid_1):
        for j, v2 in enumerate(grid_2):
            X_modified = X.copy()
            X_modified[:, feature_idx_1] = v1
            X_modified[:, feature_idx_2] = v2
            pdp_values[i, j] = np.mean(model.predict(X_modified))

    return {
        "feature_name_1": feature_name_1,
        "feature_name_2": feature_name_2,
        "grid_1": grid_1,
        "grid_2": grid_2,
        "pdp_values": pdp_values,
    }


def compute_all_pdps(
    model: Any,
    X: np.ndarray,
    feature_names: List[str],
    top_k: int = 10,
    n_grid_points: int = 50,
    include_ice: bool = False,
) -> Dict[str, PDPResult]:
    """Compute PDPs for top k features.

    Args:
        model: Fitted model.
        X: Feature matrix.
        feature_names: List of all feature names.
        top_k: Number of features to analyze.
        n_grid_points: Grid points per feature.
        include_ice: Whether to include ICE curves.

    Returns:
        Dict mapping feature name to PDPResult.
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
        results[name] = compute_pdp(
            model, X, idx, name,
            n_grid_points=n_grid_points,
            include_ice=include_ice,
        )

    return results
