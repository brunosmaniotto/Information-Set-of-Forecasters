"""Interpretability methods.

Available methods:
- SHAP: Shapley values for feature attribution
- LIME: Local linear explanations
- Permutation: Feature importance via shuffling
- PDP: Partial Dependence Plots
- ALE: Accumulated Local Effects
- H-statistic: Feature interaction strength
- Ensemble Aggregation: Aggregate SHAP for ensembles
"""

from .shap_analysis import compute_shap_values, SHAPResult
from .lime_analysis import lime_importance, explain_instance, LIMEResult, LIMEAggregateResult
from .permutation import permutation_importance, PermutationResult
from .pdp import compute_pdp, PDPResult
from .ale import compute_ale, ALEResult
from .interactions import analyze_interactions, InteractionResult
from .ensemble_aggregation import aggregate_ensemble_shap, AggregatedSHAPResult

__all__ = [
    # SHAP
    "compute_shap_values",
    "SHAPResult",
    # LIME
    "lime_importance",
    "explain_instance",
    "LIMEResult",
    "LIMEAggregateResult",
    # Permutation
    "permutation_importance",
    "PermutationResult",
    # PDP
    "compute_pdp",
    "PDPResult",
    # ALE
    "compute_ale",
    "ALEResult",
    # Interactions
    "analyze_interactions",
    "InteractionResult",
    # Ensemble aggregation
    "aggregate_ensemble_shap",
    "AggregatedSHAPResult",
]
