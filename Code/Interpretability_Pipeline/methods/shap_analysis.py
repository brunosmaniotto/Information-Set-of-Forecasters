"""SHAP Analysis for Model Interpretability.

Provides TreeSHAP, LinearSHAP, and interaction analysis.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np


@dataclass
class SHAPResult:
    """Result of SHAP analysis."""

    shap_values: np.ndarray  # (n_samples, n_features)
    feature_names: List[str]
    base_value: float
    feature_importance: Dict[str, float]


def compute_shap_values(
    model: Any,
    X: np.ndarray,
    feature_names: Optional[List[str]] = None,
    model_type: str = "auto",
    sample_size: Optional[int] = None,
    random_state: int = 42,
) -> SHAPResult:
    """Compute SHAP values for a fitted model.

    Args:
        model: Fitted model (must have predict method).
        X: Feature matrix.
        feature_names: Names of features.
        model_type: Type of model ('tree', 'linear', 'auto').
        sample_size: Number of samples to use (for speed).
        random_state: Random seed.

    Returns:
        SHAPResult with SHAP values.
    """
    try:
        import shap
    except ImportError:
        raise ImportError("Install shap: pip install shap")

    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]

    # Subsample if needed
    if sample_size is not None and X.shape[0] > sample_size:
        np.random.seed(random_state)
        idx = np.random.choice(X.shape[0], sample_size, replace=False)
        X_sample = X[idx]
    else:
        X_sample = X

    # Determine model type
    if model_type == "auto":
        if hasattr(model, "feature_importances_"):
            model_type = "tree"
        elif hasattr(model, "coef_"):
            model_type = "linear"
        else:
            model_type = "kernel"

    # Create explainer
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        if model_type == "tree":
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)
        elif model_type == "linear":
            explainer = shap.LinearExplainer(model, X_sample)
            shap_values = explainer.shap_values(X_sample)
        else:
            # Kernel SHAP (slower but works for any model)
            background = shap.sample(X_sample, min(100, X_sample.shape[0]))
            explainer = shap.KernelExplainer(model.predict, background)
            shap_values = explainer.shap_values(X_sample[:min(100, X_sample.shape[0])])

    # Handle different SHAP return types
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    # Get base value
    if hasattr(explainer, "expected_value"):
        base_value = explainer.expected_value
        if isinstance(base_value, (list, np.ndarray)):
            base_value = base_value[0] if len(base_value) > 0 else 0.0
    else:
        base_value = 0.0

    # Compute feature importance (mean absolute SHAP)
    importance = np.mean(np.abs(shap_values), axis=0)
    feature_importance = dict(zip(feature_names, importance))

    return SHAPResult(
        shap_values=shap_values,
        feature_names=feature_names,
        base_value=float(base_value),
        feature_importance=feature_importance,
    )


def get_top_features(
    shap_result: SHAPResult,
    k: int = 10,
) -> List[Tuple[str, float]]:
    """Get top k most important features by SHAP.

    Args:
        shap_result: SHAP analysis result.
        k: Number of top features.

    Returns:
        List of (feature_name, importance) tuples.
    """
    sorted_features = sorted(
        shap_result.feature_importance.items(),
        key=lambda x: x[1],
        reverse=True,
    )
    return sorted_features[:k]


def compute_shap_interactions(
    model: Any,
    X: np.ndarray,
    feature_names: Optional[List[str]] = None,
    sample_size: int = 100,
    random_state: int = 42,
) -> np.ndarray:
    """Compute SHAP interaction values (TreeSHAP only).

    Args:
        model: Fitted tree model.
        X: Feature matrix.
        feature_names: Names of features.
        sample_size: Number of samples.
        random_state: Random seed.

    Returns:
        Interaction matrix (n_samples, n_features, n_features).
    """
    try:
        import shap
    except ImportError:
        raise ImportError("Install shap: pip install shap")

    # Subsample
    if X.shape[0] > sample_size:
        np.random.seed(random_state)
        idx = np.random.choice(X.shape[0], sample_size, replace=False)
        X_sample = X[idx]
    else:
        X_sample = X

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explainer = shap.TreeExplainer(model)
        interactions = explainer.shap_interaction_values(X_sample)

    return interactions


def aggregate_shap_ensemble(
    shap_results: Dict[str, SHAPResult],
    weights: Optional[Dict[str, float]] = None,
) -> SHAPResult:
    """Aggregate SHAP values across ensemble members.

    Args:
        shap_results: Dict of model name -> SHAPResult.
        weights: Optional weights for each model.

    Returns:
        Aggregated SHAPResult.
    """
    model_names = list(shap_results.keys())

    if weights is None:
        weights = {name: 1.0 / len(model_names) for name in model_names}

    # Normalize weights
    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}

    # Get reference result
    ref = shap_results[model_names[0]]
    feature_names = ref.feature_names
    n_samples = ref.shap_values.shape[0]
    n_features = ref.shap_values.shape[1]

    # Aggregate SHAP values
    agg_shap = np.zeros((n_samples, n_features))
    agg_base = 0.0

    for name in model_names:
        result = shap_results[name]
        w = weights[name]
        agg_shap += w * result.shap_values
        agg_base += w * result.base_value

    # Compute aggregated importance
    importance = np.mean(np.abs(agg_shap), axis=0)
    feature_importance = dict(zip(feature_names, importance))

    return SHAPResult(
        shap_values=agg_shap,
        feature_names=feature_names,
        base_value=agg_base,
        feature_importance=feature_importance,
    )
