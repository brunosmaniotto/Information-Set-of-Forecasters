"""Factor Interpretability Tools.

Utilities for interpreting factor loadings and naming factors.
"""

from .loadings import (
    LoadingInterpretation,
    get_signed_loadings,
    compute_category_loadings,
    interpret_factor,
    create_loadings_table,
    create_summary_table,
    compute_communalities,
)

from .factor_naming import (
    CATEGORY_PATTERNS,
    categorize_feature,
    auto_categorize_features,
    suggest_factor_name,
    FactorNaming,
    name_all_factors,
    create_factor_naming_report,
)

__all__ = [
    # Loadings
    "LoadingInterpretation",
    "get_signed_loadings",
    "compute_category_loadings",
    "interpret_factor",
    "create_loadings_table",
    "create_summary_table",
    "compute_communalities",
    # Naming
    "CATEGORY_PATTERNS",
    "categorize_feature",
    "auto_categorize_features",
    "suggest_factor_name",
    "FactorNaming",
    "name_all_factors",
    "create_factor_naming_report",
]
