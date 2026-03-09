"""Permutation Importance.

Model-agnostic feature importance via permutation.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class PermutationResult:
    """Result of permutation importance analysis."""

    importance_mean: Dict[str, float]
    importance_std: Dict[str, float]
    feature_names: List[str]
    n_repeats: int


def permutation_importance(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Optional[List[str]] = None,
    scoring: Callable = None,
    n_repeats: int = 10,
    random_state: int = 42,
) -> PermutationResult:
    """Compute permutation importance.

    Args:
        model: Fitted model with predict method.
        X: Feature matrix.
        y: True target values.
        feature_names: Names of features.
        scoring: Scoring function (higher is better).
        n_repeats: Number of permutation repeats.
        random_state: Random seed.

    Returns:
        PermutationResult with importance scores.
    """
    np.random.seed(random_state)

    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]

    if scoring is None:
        # Default: negative RMSE (higher is better)
        def scoring(y_true, y_pred):
            return -np.sqrt(np.mean((y_true - y_pred) ** 2))

    n_features = X.shape[1]

    # Baseline score
    y_pred_baseline = model.predict(X)
    baseline_score = scoring(y, y_pred_baseline)

    # Permutation importance
    importances = np.zeros((n_features, n_repeats))

    for j in range(n_features):
        for r in range(n_repeats):
            X_permuted = X.copy()
            np.random.shuffle(X_permuted[:, j])

            y_pred_permuted = model.predict(X_permuted)
            permuted_score = scoring(y, y_pred_permuted)

            # Importance = drop in score
            importances[j, r] = baseline_score - permuted_score

    # Compute mean and std
    importance_mean = dict(zip(feature_names, np.mean(importances, axis=1)))
    importance_std = dict(zip(feature_names, np.std(importances, axis=1)))

    return PermutationResult(
        importance_mean=importance_mean,
        importance_std=importance_std,
        feature_names=feature_names,
        n_repeats=n_repeats,
    )


def grouped_permutation_importance(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    feature_groups: Dict[str, List[int]],
    scoring: Callable = None,
    n_repeats: int = 10,
    random_state: int = 42,
) -> PermutationResult:
    """Compute permutation importance for feature groups.

    Useful when features are correlated (e.g., multiple lags of same variable).

    Args:
        model: Fitted model.
        X: Feature matrix.
        y: True target values.
        feature_groups: Dict mapping group name to list of feature indices.
        scoring: Scoring function.
        n_repeats: Number of repeats.
        random_state: Random seed.

    Returns:
        PermutationResult with group importance.
    """
    np.random.seed(random_state)

    if scoring is None:
        def scoring(y_true, y_pred):
            return -np.sqrt(np.mean((y_true - y_pred) ** 2))

    group_names = list(feature_groups.keys())
    n_groups = len(group_names)

    # Baseline score
    y_pred_baseline = model.predict(X)
    baseline_score = scoring(y, y_pred_baseline)

    # Group permutation importance
    importances = np.zeros((n_groups, n_repeats))

    for g, group_name in enumerate(group_names):
        feature_indices = feature_groups[group_name]

        for r in range(n_repeats):
            X_permuted = X.copy()
            # Shuffle all features in group together
            perm_idx = np.random.permutation(X.shape[0])
            for j in feature_indices:
                X_permuted[:, j] = X[perm_idx, j]

            y_pred_permuted = model.predict(X_permuted)
            permuted_score = scoring(y, y_pred_permuted)

            importances[g, r] = baseline_score - permuted_score

    importance_mean = dict(zip(group_names, np.mean(importances, axis=1)))
    importance_std = dict(zip(group_names, np.std(importances, axis=1)))

    return PermutationResult(
        importance_mean=importance_mean,
        importance_std=importance_std,
        feature_names=group_names,
        n_repeats=n_repeats,
    )


def get_top_features(
    result: PermutationResult,
    k: int = 10,
) -> List[Tuple[str, float, float]]:
    """Get top k most important features.

    Args:
        result: Permutation importance result.
        k: Number of top features.

    Returns:
        List of (feature_name, mean, std) tuples.
    """
    sorted_features = sorted(
        result.importance_mean.items(),
        key=lambda x: x[1],
        reverse=True,
    )

    return [
        (name, mean, result.importance_std.get(name, 0.0))
        for name, mean in sorted_features[:k]
    ]
