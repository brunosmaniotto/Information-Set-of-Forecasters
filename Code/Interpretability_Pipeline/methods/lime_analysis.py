"""LIME (Local Interpretable Model-agnostic Explanations).

Explains individual predictions by fitting local linear models.

Reference:
    Ribeiro, M. T., Singh, S., & Guestrin, C. (2016).
    "Why should I trust you?" Explaining the predictions of any classifier.
    KDD 2016.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class LIMEResult:
    """Result of LIME analysis for a single instance."""

    instance_idx: int
    prediction: float
    intercept: float
    feature_weights: Dict[str, float]  # feature_name -> weight
    local_r_squared: float  # How well the local model fits
    feature_names: List[str]


@dataclass
class LIMEAggregateResult:
    """Aggregated LIME results across multiple instances."""

    mean_weights: Dict[str, float]
    std_weights: Dict[str, float]
    feature_importance: Dict[str, float]  # |mean| for ranking
    n_instances: int
    feature_names: List[str]


def _generate_neighborhood(
    instance: np.ndarray,
    X_train: np.ndarray,
    n_samples: int = 500,
    kernel_width: float = None,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate neighborhood samples around an instance.

    Args:
        instance: The instance to explain (1D array).
        X_train: Training data for computing statistics.
        n_samples: Number of neighborhood samples.
        kernel_width: Width of exponential kernel (default: sqrt(n_features) * 0.75).
        random_state: Random seed.

    Returns:
        Tuple of (neighborhood_samples, kernel_weights).
    """
    np.random.seed(random_state)
    n_features = len(instance)

    if kernel_width is None:
        kernel_width = np.sqrt(n_features) * 0.75

    # Compute feature statistics from training data
    means = np.mean(X_train, axis=0)
    stds = np.std(X_train, axis=0)
    stds[stds < 1e-10] = 1.0  # Avoid division by zero

    # Generate samples by perturbing the instance
    # Use normal distribution centered at the instance
    neighborhood = np.random.normal(
        loc=instance,
        scale=stds,
        size=(n_samples, n_features)
    )

    # Compute distances and kernel weights
    # Standardize for distance computation
    instance_scaled = (instance - means) / stds
    neighborhood_scaled = (neighborhood - means) / stds

    distances = np.sqrt(np.sum((neighborhood_scaled - instance_scaled) ** 2, axis=1))
    weights = np.exp(-(distances ** 2) / (kernel_width ** 2))

    return neighborhood, weights


def explain_instance(
    model: Any,
    instance: np.ndarray,
    X_train: np.ndarray,
    instance_idx: int = 0,
    feature_names: Optional[List[str]] = None,
    n_samples: int = 500,
    kernel_width: float = None,
    random_state: int = 42,
) -> LIMEResult:
    """Explain a single prediction using LIME.

    Fits a weighted linear model in the neighborhood of the instance.

    Args:
        model: Fitted model with predict() method.
        instance: Instance to explain (1D array).
        X_train: Training data for neighborhood generation.
        instance_idx: Index of this instance (for tracking).
        feature_names: Names of features.
        n_samples: Number of neighborhood samples.
        kernel_width: Kernel width for weighting.
        random_state: Random seed.

    Returns:
        LIMEResult with local explanation.
    """
    from sklearn.linear_model import Ridge

    n_features = len(instance)
    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(n_features)]

    # Generate neighborhood
    neighborhood, weights = _generate_neighborhood(
        instance, X_train, n_samples, kernel_width, random_state
    )

    # Get model predictions on neighborhood
    try:
        neighborhood_preds = model.predict(neighborhood)
    except Exception:
        # Flatten if needed
        neighborhood_preds = model.predict(neighborhood.reshape(n_samples, -1))

    # Fit weighted linear model
    # Use Ridge to handle potential collinearity
    local_model = Ridge(alpha=1.0)
    local_model.fit(neighborhood, neighborhood_preds, sample_weight=weights)

    # Compute local R-squared
    weighted_preds = local_model.predict(neighborhood)
    ss_res = np.sum(weights * (neighborhood_preds - weighted_preds) ** 2)
    ss_tot = np.sum(weights * (neighborhood_preds - np.average(neighborhood_preds, weights=weights)) ** 2)
    local_r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    # Get the actual prediction for the instance
    instance_pred = model.predict(instance.reshape(1, -1))[0]

    # Build feature weights dictionary
    feature_weights = {
        name: float(coef)
        for name, coef in zip(feature_names, local_model.coef_)
    }

    return LIMEResult(
        instance_idx=instance_idx,
        prediction=float(instance_pred),
        intercept=float(local_model.intercept_),
        feature_weights=feature_weights,
        local_r_squared=float(local_r_squared),
        feature_names=feature_names,
    )


def lime_importance(
    model: Any,
    X: np.ndarray,
    feature_names: Optional[List[str]] = None,
    n_instances: int = 100,
    n_samples: int = 500,
    random_state: int = 42,
) -> LIMEAggregateResult:
    """Compute aggregate LIME importance across multiple instances.

    Args:
        model: Fitted model with predict() method.
        X: Data matrix to explain.
        feature_names: Names of features.
        n_instances: Number of instances to explain.
        n_samples: Neighborhood samples per instance.
        random_state: Random seed.

    Returns:
        LIMEAggregateResult with aggregated importance.
    """
    np.random.seed(random_state)
    n_total, n_features = X.shape

    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(n_features)]

    # Sample instances to explain
    if n_instances >= n_total:
        instance_indices = np.arange(n_total)
    else:
        instance_indices = np.random.choice(n_total, n_instances, replace=False)

    # Collect weights from all explanations
    all_weights = {name: [] for name in feature_names}

    for idx in instance_indices:
        try:
            result = explain_instance(
                model=model,
                instance=X[idx],
                X_train=X,
                instance_idx=idx,
                feature_names=feature_names,
                n_samples=n_samples,
                random_state=random_state + idx,
            )

            for name, weight in result.feature_weights.items():
                all_weights[name].append(weight)

        except Exception:
            # Skip failed explanations
            continue

    # Aggregate
    mean_weights = {}
    std_weights = {}
    feature_importance = {}

    for name in feature_names:
        weights = all_weights[name]
        if weights:
            mean_weights[name] = float(np.mean(weights))
            std_weights[name] = float(np.std(weights))
            feature_importance[name] = float(np.abs(np.mean(weights)))
        else:
            mean_weights[name] = 0.0
            std_weights[name] = 0.0
            feature_importance[name] = 0.0

    # Sort by importance
    feature_importance = dict(
        sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    )

    return LIMEAggregateResult(
        mean_weights=mean_weights,
        std_weights=std_weights,
        feature_importance=feature_importance,
        n_instances=len(instance_indices),
        feature_names=feature_names,
    )


def lime_summary(result: LIMEAggregateResult) -> Dict:
    """Convert LIME result to summary dictionary.

    Args:
        result: LIMEAggregateResult.

    Returns:
        Summary dictionary for JSON serialization.
    """
    return {
        "method": "lime",
        "n_instances": result.n_instances,
        "feature_importance": result.feature_importance,
        "mean_weights": result.mean_weights,
        "std_weights": result.std_weights,
        "top_features": list(result.feature_importance.keys())[:10],
    }
