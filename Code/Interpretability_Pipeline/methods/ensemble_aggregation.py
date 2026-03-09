"""SHAP Aggregation for Ensemble Models.

When an ensemble is the best model, we aggregate SHAP values from
component models using ensemble-specific weighting schemes.

Aggregation formulas:
- Mean/Median: φⱼ = (1/K) Σₖ φⱼ⁽ᵏ⁾
- Inverse RMSE: φⱼ = Σₖ wₖ φⱼ⁽ᵏ⁾ where wₖ ∝ 1/RMSEₖ
- BMA: φⱼ = Σₖ P(Mₖ|Data) φⱼ⁽ᵏ⁾
- Stacking: φⱼ = Σₖ βₖ φⱼ⁽ᵏ⁾ (meta-learner coefficients)
- Top-K: φⱼ = (1/K) Σₖ∈top_k φⱼ⁽ᵏ⁾
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass
class AggregatedSHAPResult:
    """Result of aggregated SHAP analysis for ensemble."""

    # Aggregated SHAP values (n_samples, n_features)
    shap_values: np.ndarray

    # Feature importance (mean |SHAP|)
    feature_importance: Dict[str, float]

    # Component contributions
    component_weights: Dict[str, float]

    # Metadata
    ensemble_type: str
    n_components: int
    feature_names: List[str]


def aggregate_shap_mean(
    component_shap: Dict[str, np.ndarray],
    feature_names: List[str],
) -> AggregatedSHAPResult:
    """Aggregate SHAP values using simple mean.

    Used for: Mean ensemble, Median ensemble.

    Args:
        component_shap: Dict of model_name -> SHAP values (n_samples, n_features).
        feature_names: Feature names.

    Returns:
        AggregatedSHAPResult.
    """
    model_names = list(component_shap.keys())
    n_models = len(model_names)

    if n_models == 0:
        raise ValueError("No component SHAP values provided")

    # Stack and average
    shap_stack = np.stack([component_shap[m] for m in model_names], axis=0)
    aggregated = np.mean(shap_stack, axis=0)

    # Equal weights
    weights = {m: 1.0 / n_models for m in model_names}

    # Feature importance
    importance = {}
    for i, name in enumerate(feature_names):
        importance[name] = float(np.mean(np.abs(aggregated[:, i])))

    # Sort by importance
    importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))

    return AggregatedSHAPResult(
        shap_values=aggregated,
        feature_importance=importance,
        component_weights=weights,
        ensemble_type="mean",
        n_components=n_models,
        feature_names=feature_names,
    )


def aggregate_shap_inverse_rmse(
    component_shap: Dict[str, np.ndarray],
    component_rmse: Dict[str, float],
    feature_names: List[str],
) -> AggregatedSHAPResult:
    """Aggregate SHAP values weighted by inverse RMSE.

    φⱼ = Σₖ wₖ φⱼ⁽ᵏ⁾ where wₖ ∝ 1/RMSEₖ

    Args:
        component_shap: Dict of model_name -> SHAP values.
        component_rmse: Dict of model_name -> RMSE.
        feature_names: Feature names.

    Returns:
        AggregatedSHAPResult.
    """
    model_names = list(component_shap.keys())

    # Compute inverse RMSE weights
    inv_rmse = {m: 1.0 / component_rmse[m] for m in model_names if m in component_rmse}
    total_inv = sum(inv_rmse.values())
    weights = {m: inv_rmse[m] / total_inv for m in inv_rmse}

    # Weighted average
    aggregated = np.zeros_like(list(component_shap.values())[0])
    for m, w in weights.items():
        if m in component_shap:
            aggregated += w * component_shap[m]

    # Feature importance
    importance = {}
    for i, name in enumerate(feature_names):
        importance[name] = float(np.mean(np.abs(aggregated[:, i])))

    importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))

    return AggregatedSHAPResult(
        shap_values=aggregated,
        feature_importance=importance,
        component_weights=weights,
        ensemble_type="inverse_rmse",
        n_components=len(weights),
        feature_names=feature_names,
    )


def aggregate_shap_bma(
    component_shap: Dict[str, np.ndarray],
    posterior_probs: Dict[str, float],
    feature_names: List[str],
) -> AggregatedSHAPResult:
    """Aggregate SHAP values using BMA posterior probabilities.

    φⱼ = Σₖ P(Mₖ|Data) φⱼ⁽ᵏ⁾

    Args:
        component_shap: Dict of model_name -> SHAP values.
        posterior_probs: Dict of model_name -> posterior probability.
        feature_names: Feature names.

    Returns:
        AggregatedSHAPResult.
    """
    model_names = list(component_shap.keys())

    # Normalize posterior probs
    total_prob = sum(posterior_probs.get(m, 0) for m in model_names)
    if total_prob < 1e-10:
        # Fall back to equal weights
        weights = {m: 1.0 / len(model_names) for m in model_names}
    else:
        weights = {m: posterior_probs.get(m, 0) / total_prob for m in model_names}

    # Weighted average
    aggregated = np.zeros_like(list(component_shap.values())[0])
    for m, w in weights.items():
        if m in component_shap and w > 0:
            aggregated += w * component_shap[m]

    # Feature importance
    importance = {}
    for i, name in enumerate(feature_names):
        importance[name] = float(np.mean(np.abs(aggregated[:, i])))

    importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))

    return AggregatedSHAPResult(
        shap_values=aggregated,
        feature_importance=importance,
        component_weights=weights,
        ensemble_type="bma",
        n_components=len([w for w in weights.values() if w > 0]),
        feature_names=feature_names,
    )


def aggregate_shap_stacking(
    component_shap: Dict[str, np.ndarray],
    meta_coefficients: Dict[str, float],
    feature_names: List[str],
) -> AggregatedSHAPResult:
    """Aggregate SHAP values using stacking meta-learner coefficients.

    φⱼ = Σₖ βₖ φⱼ⁽ᵏ⁾

    Args:
        component_shap: Dict of model_name -> SHAP values.
        meta_coefficients: Dict of model_name -> stacking coefficient.
        feature_names: Feature names.

    Returns:
        AggregatedSHAPResult.
    """
    model_names = list(component_shap.keys())

    # Normalize coefficients to sum to 1 (for interpretability)
    total_coef = sum(abs(meta_coefficients.get(m, 0)) for m in model_names)
    if total_coef < 1e-10:
        weights = {m: 1.0 / len(model_names) for m in model_names}
    else:
        weights = {m: meta_coefficients.get(m, 0) / total_coef for m in model_names}

    # Weighted average (using absolute weights for aggregation)
    aggregated = np.zeros_like(list(component_shap.values())[0])
    for m in model_names:
        if m in component_shap:
            # Use original coefficient (can be negative)
            coef = meta_coefficients.get(m, 0)
            aggregated += coef * component_shap[m]

    # Normalize by total coefficient magnitude
    if total_coef > 1e-10:
        aggregated /= total_coef

    # Feature importance
    importance = {}
    for i, name in enumerate(feature_names):
        importance[name] = float(np.mean(np.abs(aggregated[:, i])))

    importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))

    return AggregatedSHAPResult(
        shap_values=aggregated,
        feature_importance=importance,
        component_weights=weights,
        ensemble_type="stacking",
        n_components=len(model_names),
        feature_names=feature_names,
    )


def aggregate_shap_topk(
    component_shap: Dict[str, np.ndarray],
    component_rmse: Dict[str, float],
    feature_names: List[str],
    k: int = 5,
) -> AggregatedSHAPResult:
    """Aggregate SHAP values from top-K models by RMSE.

    φⱼ = (1/K) Σₖ∈top_k φⱼ⁽ᵏ⁾

    Args:
        component_shap: Dict of model_name -> SHAP values.
        component_rmse: Dict of model_name -> RMSE.
        feature_names: Feature names.
        k: Number of top models.

    Returns:
        AggregatedSHAPResult.
    """
    # Sort by RMSE and take top k
    sorted_models = sorted(
        [(m, r) for m, r in component_rmse.items() if m in component_shap],
        key=lambda x: x[1]
    )
    top_models = [m for m, _ in sorted_models[:k]]

    if not top_models:
        raise ValueError("No valid models for top-k aggregation")

    # Equal weights among top-k
    weights = {m: 1.0 / len(top_models) if m in top_models else 0.0
               for m in component_shap.keys()}

    # Average
    aggregated = np.mean(
        np.stack([component_shap[m] for m in top_models], axis=0),
        axis=0
    )

    # Feature importance
    importance = {}
    for i, name in enumerate(feature_names):
        importance[name] = float(np.mean(np.abs(aggregated[:, i])))

    importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))

    return AggregatedSHAPResult(
        shap_values=aggregated,
        feature_importance=importance,
        component_weights=weights,
        ensemble_type=f"top_{k}",
        n_components=len(top_models),
        feature_names=feature_names,
    )


def aggregate_ensemble_shap(
    ensemble_type: str,
    component_shap: Dict[str, np.ndarray],
    feature_names: List[str],
    component_rmse: Optional[Dict[str, float]] = None,
    posterior_probs: Optional[Dict[str, float]] = None,
    meta_coefficients: Optional[Dict[str, float]] = None,
) -> AggregatedSHAPResult:
    """Main entry point for SHAP aggregation based on ensemble type.

    Args:
        ensemble_type: Type of ensemble (mean, median, inverse_rmse, bma, stacking, top_5).
        component_shap: Dict of model_name -> SHAP values.
        feature_names: Feature names.
        component_rmse: RMSE values (for inverse_rmse, top_k).
        posterior_probs: BMA posterior probabilities.
        meta_coefficients: Stacking coefficients.

    Returns:
        AggregatedSHAPResult.
    """
    ensemble_type = ensemble_type.lower()

    if ensemble_type in ("mean", "median"):
        return aggregate_shap_mean(component_shap, feature_names)

    elif ensemble_type == "inverse_rmse":
        if component_rmse is None:
            raise ValueError("component_rmse required for inverse_rmse aggregation")
        return aggregate_shap_inverse_rmse(component_shap, component_rmse, feature_names)

    elif ensemble_type == "bma":
        if posterior_probs is None:
            # Fall back to inverse RMSE weights
            if component_rmse is not None:
                return aggregate_shap_inverse_rmse(component_shap, component_rmse, feature_names)
            return aggregate_shap_mean(component_shap, feature_names)
        return aggregate_shap_bma(component_shap, posterior_probs, feature_names)

    elif ensemble_type == "stacking":
        if meta_coefficients is None:
            # Fall back to mean
            return aggregate_shap_mean(component_shap, feature_names)
        return aggregate_shap_stacking(component_shap, meta_coefficients, feature_names)

    elif ensemble_type.startswith("top_"):
        k = int(ensemble_type.split("_")[1])
        if component_rmse is None:
            raise ValueError("component_rmse required for top_k aggregation")
        return aggregate_shap_topk(component_shap, component_rmse, feature_names, k)

    else:
        # Default to mean
        return aggregate_shap_mean(component_shap, feature_names)


def aggregation_summary(result: AggregatedSHAPResult) -> Dict:
    """Convert aggregation result to summary dictionary.

    Args:
        result: AggregatedSHAPResult.

    Returns:
        Summary dictionary for JSON serialization.
    """
    return {
        "method": "ensemble_shap_aggregation",
        "ensemble_type": result.ensemble_type,
        "n_components": result.n_components,
        "component_weights": result.component_weights,
        "feature_importance": result.feature_importance,
        "top_features": list(result.feature_importance.keys())[:10],
    }
