"""Interpretability Pipeline - SHAP, permutation, PDP, ALE."""

from .methods.shap_analysis import (
    compute_shap_values,
    get_top_features as get_top_shap_features,
    compute_shap_interactions,
    aggregate_shap_ensemble,
    SHAPResult,
)
from .methods.permutation import (
    permutation_importance,
    grouped_permutation_importance,
    get_top_features as get_top_permutation_features,
    PermutationResult,
)
from .methods.pdp import (
    compute_pdp,
    compute_pdp_2d,
    compute_all_pdps,
    PDPResult,
)
from .methods.ale import (
    compute_ale,
    compute_ale_2d,
    compute_all_ales,
    ALEResult,
)

__all__ = [
    # SHAP
    "compute_shap_values",
    "get_top_shap_features",
    "compute_shap_interactions",
    "aggregate_shap_ensemble",
    "SHAPResult",
    # Permutation
    "permutation_importance",
    "grouped_permutation_importance",
    "get_top_permutation_features",
    "PermutationResult",
    # PDP
    "compute_pdp",
    "compute_pdp_2d",
    "compute_all_pdps",
    "PDPResult",
    # ALE
    "compute_ale",
    "compute_ale_2d",
    "compute_all_ales",
    "ALEResult",
]
